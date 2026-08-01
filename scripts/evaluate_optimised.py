"""L2b contrastive-fleet sanity gate — per-step 3D eval + summary report.

Given an object trained via configs/{obj}_{setting}.yaml (setting in
{optimised}) with max_train_steps=30 and checkpointing_steps=10 /
validation_steps=10, this script walks the 3 per-step vis dumps (step 10, 20,
30 — step 0 is NOT regenerated for l2b), materialises a NeuS-consumable
ARM_DIR per step, runs the same NeuS + Blender + iou_v12 + fscore + pgr_3d/NVS
pipeline that scripts/slurm_f4_gen_chain.sh runs zero-shot, then writes:

  runs/<obj>/adaptation/{setting}/eval_<step>/           per-step ARM_DIR
  runs/<obj>/adaptation/{setting}/step_<step>_metrics.json
  runs/<obj>/adaptation/{setting}/grid_{setting}.png     2x3 visual grid
  runs/<obj>/adaptation/{setting}/optimised_report.json        full aggregated report

Step 0 is shared with the L2a run — the report's delta-vs-step0 comparison
loads runs/<obj>/adaptation/l2a/step_0_metrics.json. If that file is
missing (L2a hasn't landed step 0 for this object yet), the delta fields are
marked "L2A_STEP0_PENDING" and the step0-referencing gates report pending.

Metric-based PASS/FAIL only; visual-clean / burn-in flags are stubbed for human
review. Never auto-decides visually.

Usage:
  python scripts/evaluate_optimised.py --object grandfather --setting optimised
  python scripts/evaluate_optimised.py --object turtle       --setting optimised
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# --- paths (resolved at import time from env vars / repo layout) ------------
def _repo_root():
    return Path(os.environ.get("ASV3D_ROOT", str(Path(__file__).resolve().parents[1])))
TAS3D_ROOT   = _repo_root()
LEGACY_DIR   = TAS3D_ROOT / "third_party" / "adaptation_trainer"
INSTANT_NSR  = Path(os.environ.get("INSTANT_NSR_PL_DIR",  str(TAS3D_ROOT / "third_party" / "instant_nsr_pl")))
BLENDER_BIN  = os.environ.get("BLENDER_BIN", "/usr/bin/blender")
BLENDER_SCR  = str(TAS3D_ROOT / "third_party" / "blender" / "blender_script_v2.py")
FSCORE_MOD   = str(TAS3D_ROOT / "third_party" / "eval")
IOU_MOD_DIR  = str(TAS3D_ROOT / "third_party" / "eval")
PGR3D_EVAL   = str(TAS3D_ROOT / "third_party" / "pgr_3d" / "evaluate_method_v2.py")
GT_MESH_ROOT     = os.environ.get("GSO_GT_MESH_ROOT", "/path/to/gso")
GT_MESH_ROOT_PGR = os.environ.get("GSO_GT_MESH_ROOT", "/path/to/gso")
GT_NVS_ROOT      = os.environ.get("GSO_GT_NVS_ROOT",  "/path/to/gso_nvs")
AGG_SCRIPT   = TAS3D_ROOT / "scripts" / "build_combined_loss_results.py"

VIEWS = ["front", "front_right", "right", "back", "left", "front_left"]
STEPS = [10, 20, 30]

# Same object -> GT-yaw table as slurm_f4_gen_chain.sh:get_angle_deg().
GT_ROT_TABLE = {
    # base angle in degrees; used as pre_rot_gt "z:${90-base}"
    "sofa": 270, "blocks": 270, "alarm": 270, "backpack": 270, "chicken": 270,
    "soap": 270, "grandfather": 270, "grandmother": 270, "lion": 270,
    "lunch_bag": 270, "mario": 270, "oil": 270,
    "elephant": 180, "school_bus1": 180,
    "school_bus2": 225, "shoe": 225, "train": 225, "turtle": 225,
    "sorter": 112.5,
}


# --- utils -------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip().splitlines()[0].strip()
    except Exception:
        return "unknown"


def get_angle(obj: str) -> float:
    base = GT_ROT_TABLE.get(obj, 0.0)
    return 90.0 - float(base)


def run_cmd(cmd, log_path: Path, cwd: Path | None = None, extra_env: dict | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    with open(log_path, "w") as lf:
        lf.write(f"# cmd: {' '.join(str(x) for x in cmd)}\n# cwd: {cwd or os.getcwd()}\n\n")
        lf.flush()
        return subprocess.call(cmd, cwd=str(cwd) if cwd else None, env=env,
                               stdout=lf, stderr=subprocess.STDOUT)


# --- per-step layout ---------------------------------------------------------
def locate_step_vis(obj: str, setting: str, step: int) -> Path:
    """Return the directory that holds the 6 rgb_000_<view>.png (root or
    masked_colors/) and 6 normals_000_<view>.png (root) for this step.

    Step 0  -> runs/<obj>/adaptation/{setting}/vis_0/         (test_mvdiffusion dump)
    Step >0 -> runs/<obj>/adaptation/{setting}/vis_finetune/{step}/  (trainer dump)
    """
    root = TAS3D_ROOT / "runs" / obj / "legacy_phase3" / setting
    if step == 0:
        return root / "vis_0"
    # Trainer writes to output_dir/vis_finetune/{step}/, per
    # trainer_new_B_plus_2.py L1257: vis_dir = os.path.join(cfg.output_dir, "vis_finetune", str(global_step))
    return root / "vis_finetune" / str(step)


def stage_arm_dir(obj: str, setting: str, step: int, src_vis: Path) -> Path:
    """Materialise runs/<obj>/adaptation/{setting}/eval_<step>/ with the
    NeuS-expected layout, then symlink the 12 assets in from src_vis/."""
    arm_dir = TAS3D_ROOT / "runs" / obj / "legacy_phase3" / setting / f"eval_{step}"
    (arm_dir / "vis").mkdir(parents=True, exist_ok=True)
    (arm_dir / "masked_colors").mkdir(parents=True, exist_ok=True)

    # Copy the 12 assets into <arm>/vis/ (raw + masked_colors + normals subdir),
    # replicating the F4 layout expected by NeuS ortho dataset.
    for sub in ("masked_colors", "normals"):
        (arm_dir / "vis" / sub).mkdir(parents=True, exist_ok=True)

    for v in VIEWS:
        # source candidates (test / trainer both use log_validation_joint layout):
        #   {src}/rgb_000_<v>.png            unmasked
        #   {src}/masked_colors/rgb_000_<v>.png   rembg-masked RGBA
        #   {src}/normals_000_<v>.png        rembg-masked normals RGBA
        #   {src}/normals/normals_000_<v>.png     unmasked normals
        rgb_raw = src_vis / f"rgb_000_{v}.png"
        rgb_msk = src_vis / "masked_colors" / f"rgb_000_{v}.png"
        nrm_msk = src_vis / f"normals_000_{v}.png"
        nrm_raw = src_vis / "normals" / f"normals_000_{v}.png"
        for src, dst in [
            (rgb_raw, arm_dir / "vis" / f"rgb_000_{v}.png"),
            (rgb_msk, arm_dir / "vis" / "masked_colors" / f"rgb_000_{v}.png"),
            (nrm_msk, arm_dir / "vis" / f"normals_000_{v}.png"),
            (nrm_raw, arm_dir / "vis" / "normals" / f"normals_000_{v}.png"),
        ]:
            if src.is_file() and not dst.exists():
                try:
                    os.symlink(src, dst)
                except FileExistsError:
                    pass

        # NeuS ortho dataset (see slurm_f4_gen_chain.sh comment): needs
        #   arm/rgb_000_<v>.png            (unmasked)
        #   arm/masked_colors/rgb_000_<v>.png (masked RGBA)
        #   arm/normals_000_<v>.png        (masked RGBA)
        for src, dst in [
            (rgb_raw, arm_dir / f"rgb_000_{v}.png"),
            (rgb_msk, arm_dir / "masked_colors" / f"rgb_000_{v}.png"),
            (nrm_msk, arm_dir / f"normals_000_{v}.png"),
        ]:
            if src.is_file() and not dst.exists():
                try:
                    os.symlink(src, dst)
                except FileExistsError:
                    pass
    return arm_dir


# --- NeuS --------------------------------------------------------------------
def run_neus(arm_dir: Path, obj: str, setting: str, step: int, job_tag: str, log_dir: Path) -> tuple[int, Path | None]:
    """Mirror slurm_f4_gen_chain.sh Stage 2: launch instant-nsr-pl, convert the
    tmp .obj into mesh.obj + mesh.ply at ARM_DIR root."""
    tmp_obj = Path(f"/tmp/tas3d_{setting}_{obj}_step{step}_{job_tag}.obj")
    exp_dir = arm_dir / "_nsr_exp"
    runs_dir = arm_dir / "_nsr_runs"
    exp_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "NEUS_TEMP_OBJ": str(tmp_obj),
        "NEUS_EXP_DIR": str(exp_dir),
        "NEUS_RUNS_DIR": str(runs_dir),
    }

    cmd = [
        sys.executable, str(INSTANT_NSR / "launch.py"),
        "--config", "configs/neuralangelo-ortho-wmask.yaml",
        "--gpu", "0", "--train",
        "--exp_dir", str(exp_dir),
        "--runs_dir", str(runs_dir),
        f'dataset.root_dir="{arm_dir}"',
        'dataset.scene=""',
        f"trial_name={setting}_{obj}_step{step}_{job_tag}",
    ]
    rc = run_cmd(cmd, log_dir / f"neus_step{step}.log", cwd=INSTANT_NSR, extra_env=env)
    if rc != 0 or not tmp_obj.is_file():
        return rc if rc != 0 else 21, None

    # Convert tmp .obj -> ARM_DIR/mesh.obj + mesh.ply, invert to F4 convention.
    import numpy as np
    import trimesh
    mesh = trimesh.load(str(tmp_obj), force="mesh", process=False)
    n_v = int(getattr(mesh.vertices, "shape", (0,))[0])
    if n_v == 0:
        return 22, None
    mesh.apply_scale(np.array([-1.0, 1.0, 1.0]))
    mesh.invert()
    dst_obj = arm_dir / "mesh.obj"
    dst_ply = arm_dir / "mesh.ply"
    mesh.export(str(dst_obj))
    mesh.export(str(dst_ply))

    # Clean up NeuS scratch.
    for p in (exp_dir, runs_dir):
        shutil.rmtree(p, ignore_errors=True)
    try:
        tmp_obj.unlink()
    except FileNotFoundError:
        pass
    return 0, dst_ply


# --- Blender + iou_v12 + fscore ---------------------------------------------
def run_geometry_eval(arm_dir: Path, obj: str, setting: str, log_dir: Path) -> dict:
    """Mirror F4 Stages 3+4: Blender 16-view render, iou_v12 (both norms),
    fscore@0.01. Returns geometry metrics dict."""
    metrics = {"cd_sphere": None, "cd_diag": None, "iou_sphere": None,
               "iou_diag": None, "fscore_at_0p01": None}
    mesh_ply = arm_dir / "mesh.ply"
    mesh_obj = arm_dir / "mesh.obj"
    gt_mesh  = f"{GT_MESH_ROOT}/{obj}/meshes/model.obj"
    angle    = get_angle(obj)

    # Stage 3: Blender 16-view render (produces nvs_renders/000.png..015.png).
    nvs_dir = arm_dir / "nvs_renders"
    nvs_dir.mkdir(parents=True, exist_ok=True)
    render_cmd = [
        BLENDER_BIN, "-b", "-P", BLENDER_SCR, "--",
        "--object_path", str(mesh_ply), "--object_name", ".",
        "--output_dir", str(nvs_dir),
        "--engine", "CYCLES", "--camera_type", "fixed",
        "--num_images", "16", "--elevation", "20.0", "--camera_dist", "1.35",
        "--resolution", "256", "--rotate_x", "90.0", "--rotate_y", "0.0",
        "--rotate_z", "-90.0",
    ]
    rc = run_cmd(render_cmd, log_dir / "blender.log")
    if rc != 0:
        metrics["blender_rc"] = rc
        return metrics
    for i in range(16):
        src = nvs_dir / f"{i:03d}.png"
        dst = arm_dir / f"view_{i:02d}.png"
        if src.is_file() and not dst.exists():
            try:
                os.symlink(f"nvs_renders/{i:03d}.png", dst)
            except FileExistsError:
                pass

    # Stage 4a: iou_v12 (both normalizations).
    mev12_csv = arm_dir / "mesh_eval_v12.csv"
    if mev12_csv.exists():
        mev12_csv.unlink()
    for norm in ("unit-sphere", "unit-diag"):
        iou_cmd = [
            sys.executable, "evaluation/iou.py",
            "--pred", str(mesh_obj), "--gt", gt_mesh,
            "--object", obj, "--setup", f"tas3d_{setting}",
            "--name", f"{obj}_{setting}",
            "--pre_rot_pred", "x:90,y:0,z:0",
            "--pre_rot_gt", f"x:0,y:0,z:{angle}",
            "--normalize", norm,
            "--eval_space", "gt_bbox", "--vox_res", "256", "--pad_vox", "0",
            "--icp_iters", "400", "--csv_out", str(mev12_csv),
        ]
        run_cmd(iou_cmd, log_dir / f"iou_{norm}.log", cwd=Path(IOU_MOD_DIR))

    # Stage 4b: fscore@0.01.
    fscore_json = arm_dir / "fscore.json"
    fscore_helper = arm_dir / "_fscore_run.py"
    fscore_helper.write_text(
        "import sys, json\n"
        f"sys.path.insert(0, {FSCORE_MOD!r})\n"
        "from fscore_compute import process_pair\n"
        f"m = process_pair({str(mesh_obj)!r}, {gt_mesh!r},\n"
        f"                 pre_rot_pred='x:90,y:0,z:0', pre_rot_gt='x:0,y:0,z:{angle}')\n"
        f"open({str(fscore_json)!r}, 'w').write(json.dumps(m, indent=2))\n"
    )
    run_cmd([sys.executable, str(fscore_helper)], log_dir / "fscore.log")
    try:
        fscore_helper.unlink()
    except FileNotFoundError:
        pass

    # Parse both artefacts back.
    from_ = _parse_mev12(mev12_csv)
    metrics.update(from_)
    if fscore_json.is_file():
        try:
            metrics["fscore_at_0p01"] = float(json.loads(fscore_json.read_text())["fscore"])
        except Exception as e:
            metrics["fscore_error"] = str(e)
    return metrics


def _parse_mev12(csv_path: Path) -> dict:
    out = {"cd_sphere": None, "cd_diag": None, "iou_sphere": None, "iou_diag": None}
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return out
    HEADER = ["timestamp", "object", "setup", "name", "cd_l1", "cd_l2", "iou",
              "variant", "normalize", "vox_res", "icp_iters", "try_yaw180",
              "pred", "gt"]
    with open(csv_path) as fh:
        first_line = fh.readline().rstrip("\n").split(",")
    rows = []
    if first_line and first_line[0] == "timestamp":
        with open(csv_path) as fh:
            rows = list(csv.DictReader(fh))
    else:
        with open(csv_path) as fh:
            for parts in csv.reader(fh):
                if len(parts) < len(HEADER):
                    continue
                rows.append(dict(zip(HEADER, parts)))
    for r in rows:
        try:
            iou_v = float(r["iou"]) if r.get("iou") not in (None, "") else None
        except ValueError:
            iou_v = None
        try:
            cd_v = float(r["cd_l2"]) if r.get("cd_l2") not in (None, "") else None
        except ValueError:
            cd_v = None
        if r.get("normalize") == "unit-sphere":
            out["iou_sphere"] = iou_v
            out["cd_sphere"] = cd_v
        elif r.get("normalize") == "unit-diag":
            out["iou_diag"] = iou_v
            out["cd_diag"] = cd_v
    return out


# --- pgr_3d NVS metric (PSNR/SSIM/LPIPS) -------------------------------------
def run_nvs_metric(arm_dir: Path, obj: str, setting: str, log_dir: Path) -> dict:
    """Mimic nvs_arm_worker.py Stage 5: symlink mesh + view_NN.png into a
    scratch tree of the shape {obj}/{view,mesh}, then call evaluate_method_v2."""
    out = {"psnr": None, "ssim": None, "lpips": None}
    pgr_scratch = arm_dir / "pgr_scratch"
    obj_dir = pgr_scratch / obj
    obj_dir.mkdir(parents=True, exist_ok=True)
    # mesh links.
    for name in ("mesh.obj", "mesh.ply"):
        src = arm_dir / name
        if src.is_file():
            link = obj_dir / name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src)
    # view links.
    for i in range(16):
        src = arm_dir / f"view_{i:02d}.png"
        if not src.is_file():
            src_alt = arm_dir / "nvs_renders" / f"{i:03d}.png"
            if src_alt.is_file():
                src = src_alt
            else:
                return {**out, "error": f"missing render view_{i:02d}"}
        link = obj_dir / f"view_{i:02d}.png"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(src)

    objects_txt = pgr_scratch / f"{obj}_objects.txt"
    objects_txt.write_text(f"{obj}\n")
    out_csv = arm_dir / "pgr3d_eval.csv"
    cmd = [
        sys.executable, PGR3D_EVAL,
        "--method_name", f"tas3d_{setting}_{obj}",
        "--pred_dir", str(pgr_scratch),
        "--gt_mesh_dir", GT_MESH_ROOT_PGR,
        "--gt_novelview_dir", GT_NVS_ROOT,
        "--output_csv", str(out_csv),
        "--object_file", str(objects_txt),
        "--normalization", "both",
        "--n_views", "16",
        "--skip_missing",
    ]
    rc = run_cmd(cmd, log_dir / "pgr3d_eval.log")
    if rc != 0 or not out_csv.is_file():
        out["error"] = f"evaluator rc={rc}"
        return out
    with open(out_csv) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        out["error"] = "evaluator emitted no rows"
        return out
    r = rows[0]
    for k in ("psnr", "ssim", "lpips"):
        try:
            out[k] = float(r[k])
        except (KeyError, ValueError, TypeError):
            out[k] = None
    return out


# --- grid --------------------------------------------------------------------
def build_grid(obj: str, setting: str, per_step_records: dict, out_path: Path,
               baseline_step0_vis: Path | None = None,
               baseline_step0_metrics: dict | None = None) -> None:
    """2 rows x 3 cols (RGB / normals across steps 10/20/30). If the L2a
    step-0 vis dir exists, prepend it as an optional column labelled
    'L2a step 0' (giving a 2x4 grid). Column tag = step + condensed metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    # Optional leading column from L2a step 0.
    include_baseline0 = bool(baseline_step0_vis and baseline_step0_vis.is_dir())
    col_specs: list[tuple[str, Path | None, dict]] = []
    if include_baseline0:
        col_specs.append(("L2a step 0", baseline_step0_vis, baseline_step0_metrics or {}))
    for step in STEPS:
        rec = per_step_records.get(step, {})
        vis = Path(rec.get("vis_dir", "")) if rec.get("vis_dir") else None
        col_specs.append((f"step {step}", vis, rec.get("metrics", {}) or {}))

    ncols = len(col_specs)
    fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 8))
    # axes is 1-D if ncols==1; force 2-D indexing safety.
    if ncols == 1:
        import numpy as _np
        axes = _np.array([[axes[0]], [axes[1]]])

    for j, (label, vis, m) in enumerate(col_specs):
        rgb_p = vis / f"rgb_000_front.png" if vis else None
        nrm_p = vis / f"normals_000_front.png" if vis else None
        for row, p in ((0, rgb_p), (1, nrm_p)):
            ax = axes[row, j]
            if p and p.is_file():
                try:
                    ax.imshow(Image.open(p))
                except Exception as e:
                    ax.text(0.5, 0.5, f"load err\n{e}", ha="center", va="center",
                            transform=ax.transAxes, fontsize=8)
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        transform=ax.transAxes, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

        tag_lines = [label]
        for k in ("psnr", "ssim", "lpips"):
            v = m.get(k)
            if isinstance(v, (int, float)):
                tag_lines.append(f"{k}={v:.3f}")
        for k in ("iou_sphere", "fscore_at_0p01", "cd_sphere"):
            v = m.get(k)
            if isinstance(v, (int, float)):
                tag_lines.append(f"{k[:3]}={v:.3f}")
        axes[0, j].set_title("\n".join(tag_lines), fontsize=8)
    axes[0, 0].set_ylabel("RGB",     fontsize=10)
    axes[1, 0].set_ylabel("Normals", fontsize=10)
    fig.suptitle(f"L2b sanity gate ({setting}) — {obj}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --- report gate -------------------------------------------------------------
def evaluate_pass_fail(per_step: dict, step0_metrics: dict | None) -> dict:
    """Metric-only pass/fail (visual burn/clean is human-flagged, per brief).

    Criteria implemented:
      no_collapse : PSNR at every step > 0.5 * PSNR_step0 (or step 0 missing).
      no_regression : between adjacent steps, no metric drop > 20% for PSNR /
                      IoU_sphere / fscore.
      any_improves : at least one step's PSNR OR iou_sphere exceeds step 0 by any
                     margin (nudge/no-worse suffices; positive is preferred).
      visual_clean : STUB — needs human eyes on grid.png. Reported as "review".
      no_burn      : STUB — needs human eyes on grid.png. Reported as "review".

    step0_metrics comes from the L2a step_0_metrics.json file; when it is None,
    the step0-referencing gates are marked pending rather than pass/fail.
    """
    def _get(step, key):
        m = (per_step.get(step, {}) or {}).get("metrics", {}) or {}
        v = m.get(key)
        return v if isinstance(v, (int, float)) else None

    def _get0(key):
        if not step0_metrics:
            return None
        v = step0_metrics.get(key)
        return v if isinstance(v, (int, float)) else None

    psnrs = {s: _get(s, "psnr") for s in STEPS}
    ious  = {s: _get(s, "iou_sphere") for s in STEPS}
    fs    = {s: _get(s, "fscore_at_0p01") for s in STEPS}

    checks = {}
    # no_collapse
    p0 = _get0("psnr")
    if step0_metrics is None:
        checks["no_collapse"] = {"pass": None, "notes": ["L2A_STEP0_PENDING"]}
    else:
        coll_flags = []
        for s in STEPS:
            ps = psnrs.get(s)
            if p0 is not None and ps is not None and ps < 0.5 * p0:
                coll_flags.append(f"psnr_step{s}={ps:.3f}<0.5*step0({p0:.3f})")
        checks["no_collapse"] = {"pass": len(coll_flags) == 0, "notes": coll_flags}

    # no_regression: >20% drop across any adjacent pair for any tracked metric.
    reg_flags = []
    ordered = STEPS
    for k, name in ((psnrs, "psnr"), (ious, "iou_sphere"), (fs, "fscore_at_0p01")):
        for a, b in zip(ordered[:-1], ordered[1:]):
            va, vb = k.get(a), k.get(b)
            if va is None or vb is None or va <= 0:
                continue
            drop = (va - vb) / va
            if drop > 0.20:
                reg_flags.append(f"{name}: step{a}={va:.3f} -> step{b}={vb:.3f} (drop {drop*100:.1f}%)")
    checks["no_regression"] = {"pass": len(reg_flags) == 0, "notes": reg_flags}

    # any_improves
    if step0_metrics is None:
        checks["any_improves"] = {"pass": None, "notes": ["L2A_STEP0_PENDING"]}
    else:
        improved = False
        imp_notes = []
        for s in STEPS:
            for k, name in ((psnrs, "psnr"), (ious, "iou_sphere")):
                v0 = _get0("psnr" if name == "psnr" else "iou_sphere")
                vs = k.get(s)
                if v0 is not None and vs is not None and vs > v0:
                    improved = True
                    imp_notes.append(f"{name} step{s}={vs:.3f} > step0={v0:.3f}")
        checks["any_improves"] = {"pass": improved, "notes": imp_notes}

    # Human-review stubs.
    checks["visual_clean"] = {"pass": None, "notes": ["review grid.png by hand"]}
    checks["no_burn"]      = {"pass": None, "notes": ["review grid.png by hand"]}

    metric_gate_results = [checks[k]["pass"] for k in ("no_collapse", "no_regression", "any_improves")]
    if any(v is None for v in metric_gate_results):
        overall = "PENDING"
    else:
        overall = "PASS" if all(bool(v) for v in metric_gate_results) else "FAIL"
    return {"checks": checks, "overall_metric_only": overall,
            "note": "visual_clean / no_burn require human review of grid.png"}


# --- main --------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True)
    ap.add_argument("--setting", default="optimised", choices=["optimised"])
    args = ap.parse_args()
    obj = args.object
    setting = args.setting

    setting_root = TAS3D_ROOT / "runs" / obj / "optimised"
    setting_root.mkdir(parents=True, exist_ok=True)
    log_root = setting_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)

    cfg_path = TAS3D_ROOT / "configs" / f"{obj}_{setting}.yaml"
    cfg_sha  = sha256_file(cfg_path)
    job_tag  = os.environ.get("SLURM_JOB_ID", "0") + "_" + os.environ.get("SLURM_ARRAY_TASK_ID", "0")

    trainer_cmd = (
        f"accelerate launch --config_file configs/1gpu.yaml trainer_new_B_plus_2.py "
        f"--config {cfg_path} --object_name {obj}"
    )
    infer_cmd = (
        f"accelerate launch --config_file configs/1gpu.yaml test_mvdiffusion_seq_add_joint.py "
        f"--config {cfg_path} save_dir={setting_root/'vis_0'} "
        f"validation_dataset.root_dir={setting_root/'vis_0'}"
    )

    # Reference: L2a step_0_metrics.json (shared step 0 across L2a/L2b runs).
    l2a_root = TAS3D_ROOT / "runs" / obj / "legacy_phase3" / "l2a"
    baseline_step0_path = l2a_root / "step_0_metrics.json"
    baseline_step0_rec: dict | None = None
    baseline_step0_metrics: dict | None = None
    if baseline_step0_path.is_file():
        try:
            baseline_step0_rec = json.loads(baseline_step0_path.read_text())
            baseline_step0_metrics = (baseline_step0_rec.get("metrics") or {}) if isinstance(baseline_step0_rec, dict) else None
        except Exception:
            baseline_step0_rec = None
            baseline_step0_metrics = None

    per_step: dict[int, dict] = {}
    for step in STEPS:
        step_start = time.time()
        vis = locate_step_vis(obj, setting, step)
        if not vis.is_dir():
            per_step[step] = {
                "error": f"vis dir missing: {vis}",
                "vis_dir": str(vis),
                "runtime_sec": 0.0,
            }
            continue

        # Sentinel: skip if step_<step>_metrics.json already exists AND valid.
        sentinel = setting_root / f"step_{step}_metrics.json"
        arm_dir  = stage_arm_dir(obj, setting, step, vis)
        log_dir  = log_root / f"step_{step}"
        log_dir.mkdir(parents=True, exist_ok=True)

        if sentinel.is_file() and (arm_dir / "mesh.ply").is_file():
            try:
                per_step[step] = json.loads(sentinel.read_text())
                per_step[step]["vis_dir"] = str(vis)
                per_step[step]["cached"] = True
                continue
            except Exception:
                pass

        step_rec = {"vis_dir": str(vis), "arm_dir": str(arm_dir),
                    "config_sha256": cfg_sha, "config_path": str(cfg_path),
                    "trainer_cmd": trainer_cmd, "inference_cmd": infer_cmd,
                    "gpu": gpu_name(), "hostname": socket.gethostname(),
                    "checkpoint_path": str(setting_root / f"unet-{step}"),
                    "metrics": {}}

        # 1. NeuS (skip if mesh already there).
        if not (arm_dir / "mesh.ply").is_file():
            rc, mesh = run_neus(arm_dir, obj, setting, step, job_tag, log_dir)
            if rc != 0:
                step_rec["error"] = f"neus rc={rc}"
                per_step[step] = step_rec
                sentinel.write_text(json.dumps(step_rec, indent=2))
                continue
        step_rec["mesh_sha256"] = sha256_file(arm_dir / "mesh.ply")

        # 2. Geometry eval (Blender + iou_v12 + fscore).
        step_rec["metrics"].update(run_geometry_eval(arm_dir, obj, setting, log_dir))

        # 3. NVS metric (PSNR/SSIM/LPadaptation-trainer via pgr_3d).
        step_rec["metrics"].update(run_nvs_metric(arm_dir, obj, setting, log_dir))

        step_rec["runtime_sec"] = round(time.time() - step_start, 1)
        sentinel.write_text(json.dumps(step_rec, indent=2))
        per_step[step] = step_rec

    # 2x3 visual grid (with optional L2a step-0 column if available).
    grid_path = setting_root / f"grid_{setting}.png"
    baseline_step0_vis = l2a_root / "vis_0"
    try:
        build_grid(obj, setting, per_step, grid_path,
                   baseline_step0_vis=baseline_step0_vis if baseline_step0_vis.is_dir() else None,
                   baseline_step0_metrics=baseline_step0_metrics)
    except Exception as e:
        (setting_root / "grid_error.txt").write_text(f"grid build failed: {e}\n")

    # Metric gates (referenced against L2a step 0, per brief).
    gates = evaluate_pass_fail(per_step, baseline_step0_metrics)

    # Delta-vs-step0 table (per-metric deltas from the L2a step 0 baseline).
    tracked_keys = ("psnr", "ssim", "lpips", "iou_sphere", "iou_diag",
                    "fscore_at_0p01", "cd_sphere", "cd_diag")
    if baseline_step0_metrics is None:
        delta_vs_step0: dict = {"status": "L2A_STEP0_PENDING",
                                "baseline_step0_path": str(baseline_step0_path)}
        for s in STEPS:
            delta_vs_step0[str(s)] = {k: "L2A_STEP0_PENDING" for k in tracked_keys}
    else:
        delta_vs_step0 = {"status": "ok", "baseline_step0_path": str(baseline_step0_path)}
        for s in STEPS:
            m = (per_step.get(s, {}) or {}).get("metrics", {}) or {}
            row: dict = {}
            for k in tracked_keys:
                v0 = baseline_step0_metrics.get(k)
                vs = m.get(k)
                if isinstance(v0, (int, float)) and isinstance(vs, (int, float)):
                    row[k] = {"step0": v0, "step": vs, "delta": vs - v0}
                else:
                    row[k] = {"step0": v0, "step": vs, "delta": None}
            delta_vs_step0[str(s)] = row

    report = {
        "object": obj,
        "setting": setting,
        "config_path": str(cfg_path),
        "config_sha256": cfg_sha,
        "steps": {str(s): per_step.get(s, {}) for s in STEPS},
        "baseline_step0_reference": {
            "path": str(baseline_step0_path),
            "present": baseline_step0_rec is not None,
            "metrics": baseline_step0_metrics if baseline_step0_metrics is not None else "L2A_STEP0_PENDING",
        },
        "delta_vs_step0": delta_vs_step0,
        "gates": gates,
        "grid_png": str(grid_path),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": gpu_name(),
        "hostname": socket.gethostname(),
    }
    (setting_root / "optimised_report.json").write_text(json.dumps(report, indent=2))

    # Also stamp the docs stub with the aggregate verdict.
    stub = TAS3D_ROOT / "docs" / "l2b_provenance_stub.md"
    if stub.is_file():
        try:
            body = stub.read_text()
            body = body.replace("{{OBJECT}}", obj)
            body = body.replace("{{SETTING}}", setting)
            body = body.replace("{{OVERALL}}", str(gates["overall_metric_only"]))
            body = body.replace("{{CFG_SHA}}", cfg_sha)
            body = body.replace("{{GENERATED_UTC}}", report["generated_utc"])
            (setting_root / "l2b_provenance.md").write_text(body)
        except Exception:
            pass

    print(f"[l2b:{setting}] {obj} overall_metric_only={gates['overall_metric_only']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
