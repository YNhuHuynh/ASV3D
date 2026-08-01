#!/usr/bin/env python3
"""
evaluate_method_v2.py — adaptation-trainer-aligned evaluation for PGR-3D.

Uses metrics_v2.evaluate_object_v2:
  - GT-referenced normalization (unit-sphere AND unit-diag)
  - Pre-rotation + coarse ZX search + rigid ICP (400 iters, 70K pts)
  - Open3D SDF 256³ IoU
  - alpha-composite-on-white NVS metrics

Output CSV columns:
  object_name, cd_l2_sphere, cd_l2_diag, iou_sphere, iou_diag,
  psnr, ssim, lpips, method_name

Usage:
    python scripts/evaluate_method_v2.py \\
        --method_name wonder3d_baseline \\
        --pred_dir outputs/baseline_runs/wonder3d/ \\
        --gt_mesh_dir <GSO_GT_MESH_ROOT>/ \\
        --gt_novelview_dir data/gso30_eval_novelviews/ \\
        --output_csv outputs/eval/wonder3d_baseline_metrics_v2.csv

    python scripts/evaluate_method_v2.py \\
        --method_name pgr_caption_v2 \\
        --pred_dir outputs/pgr_runs/caption_v1_test/ \\
        --gt_mesh_dir <GSO_GT_MESH_ROOT>/ \\
        --gt_novelview_dir data/gso30_eval_novelviews/ \\
        --output_csv outputs/eval/pgr_caption_v2_metrics_v2.csv \\
        --object_file configs/gso30_objects.txt \\
        --skip_missing
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from metrics_v2 import evaluate_object_v2


GSO_OBJECTS_30 = [
    "alarm", "backpack", "bell", "blocks", "chicken",
    "cream", "elephant", "grandfather", "grandmother", "hat",
    "leather", "lion", "lunch_bag", "mario", "oil",
    "school_bus1", "school_bus2", "shoe", "shoe1", "shoe2",
    "shoe3", "soap", "sofa", "sorter", "sorting_board",
    "stucking_cups", "teapot", "toaster", "train", "turtle",
]

_COLS_SPHERE = ["object_name", "method_name", "cd_l2_sphere", "iou_sphere", "psnr", "ssim", "lpips"]
_COLS_DIAG   = ["object_name", "method_name", "cd_l2_diag",   "iou_diag",   "psnr", "ssim", "lpips"]
_COLS_BOTH   = ["object_name", "method_name",
                "cd_l2_sphere", "cd_l2_diag", "iou_sphere", "iou_diag",
                "psnr", "ssim", "lpips"]

_NORM_COLS = {"sphere": _COLS_SPHERE, "diag": _COLS_DIAG, "both": _COLS_BOTH}


def _write_row(csv_path: Path, row: dict, normalization: str = "sphere") -> None:
    cols = _NORM_COLS[normalization]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method_name",      required=True)
    ap.add_argument("--pred_dir",         required=True, type=Path)
    ap.add_argument("--gt_mesh_dir",      required=True, type=Path,
                    help="Root containing {obj}/meshes/model.obj")
    ap.add_argument("--gt_novelview_dir", required=True, type=Path,
                    help="Root containing {obj}/view_00.png … view_15.png")
    ap.add_argument("--output_csv",       required=True, type=Path)
    ap.add_argument("--object_file",      type=Path, default=None,
                    help="Text file with one object name per line (default: all 30 GSO)")
    ap.add_argument("--skip_missing",     action="store_true")
    ap.add_argument("--n_views",          type=int, default=16)
    ap.add_argument("--vox_res",          type=int, default=256)
    ap.add_argument("--n_pts",            type=int, default=70_000)
    ap.add_argument("--icp_iters",        type=int, default=400)
    ap.add_argument("--symmetry_robust",  action="store_true",
                    help="Omni v3: per-object seed + ICP-refined yaw candidates (min final CD). GSO leaves this OFF.")
    ap.add_argument("--dry_run",          action="store_true")
    ap.add_argument("--normalization",    choices=["sphere", "diag", "both"], default="sphere",
                    help="Which normalization(s) to compute and write (default: sphere)")
    args = ap.parse_args()

    if args.object_file:
        objects = [l.strip() for l in args.object_file.read_text().splitlines()
                   if l.strip() and not l.startswith("#")]
    else:
        objects = GSO_OBJECTS_30

    print(f"\n=== PGR-3D Evaluation v2: {args.method_name} ===")
    print(f"Objects:    {len(objects)}")
    print(f"Pred dir:   {args.pred_dir}")
    print(f"GT mesh:    {args.gt_mesh_dir}")
    print(f"GT NV dir:  {args.gt_novelview_dir}")
    print(f"Output CSV: {args.output_csv}")
    print(f"IoU res:    {args.vox_res}³   ICP iters: {args.icp_iters}   pts: {args.n_pts}   norm: {args.normalization}")
    print()

    if args.dry_run:
        print("[dry_run] No evaluation performed.")
        return 0

    n_ok = n_fail = n_skip = 0

    for i, obj in enumerate(objects, 1):
        gt_mesh  = args.gt_mesh_dir  / obj / "meshes" / "model.obj"
        pred_mesh = args.pred_dir    / obj / "mesh.obj"
        gt_nv    = args.gt_novelview_dir / obj
        pred_nv  = args.pred_dir     / obj

        gt_views   = [str(gt_nv   / f"view_{k:02d}.png") for k in range(args.n_views)]
        pred_views = [str(pred_nv / f"view_{k:02d}.png") for k in range(args.n_views)]

        missing_gt_mesh  = not gt_mesh.exists()
        missing_pred_mesh = not pred_mesh.exists()
        missing_gt_nv    = sum(1 for p in gt_views   if not Path(p).exists())
        missing_pred_nv  = sum(1 for p in pred_views if not Path(p).exists())

        if missing_gt_mesh or missing_pred_mesh:
            msg = []
            if missing_gt_mesh:   msg.append(f"GT mesh missing: {gt_mesh}")
            if missing_pred_mesh: msg.append(f"pred mesh missing: {pred_mesh}")
            if args.skip_missing:
                print(f"  [{i:2d}/{len(objects)}] {obj}  SKIP — {'; '.join(msg)}", flush=True)
                n_skip += 1
                continue
            else:
                print(f"  [{i:2d}/{len(objects)}] {obj}  FAIL — {'; '.join(msg)}", flush=True)
                n_fail += 1
                continue

        # Allow partial NV (NVS metrics will be nan if views are missing)
        if missing_gt_nv > 0 or missing_pred_nv > 0:
            print(f"  [{i:2d}/{len(objects)}] {obj}  WARN — "
                  f"GT NV missing {missing_gt_nv}/16, pred NV missing {missing_pred_nv}/16 "
                  f"(NVS metrics will be nan)", flush=True)
            if missing_gt_nv > 0:
                gt_views = []
            if missing_pred_nv > 0:
                pred_views = []

        t0 = time.perf_counter()
        try:
            m = evaluate_object_v2(
                str(gt_mesh), str(pred_mesh),
                gt_views, pred_views,
                object_name=obj,
                icp_iters=args.icp_iters,
                vox_res=args.vox_res,
                n_pts=args.n_pts,
                verbose=False,
                normalization=args.normalization,
                symmetry_robust=args.symmetry_robust,
            )
            elapsed = time.perf_counter() - t0
            row = {"object_name": obj, "method_name": args.method_name, **m}
            _write_row(args.output_csv, row, normalization=args.normalization)
            geo_str = ""
            if args.normalization in ("sphere", "both"):
                geo_str += f"cd_sphere={m['cd_l2_sphere']:.4f}  iou_sphere={m['iou_sphere']:.4f}  "
            if args.normalization in ("diag", "both"):
                geo_str += f"cd_diag={m['cd_l2_diag']:.4f}  iou_diag={m['iou_diag']:.4f}  "
            print(f"  [{i:2d}/{len(objects)}] {obj:16s}  {geo_str}psnr={m['psnr']:.2f}  [{elapsed:.0f}s]", flush=True)
            n_ok += 1
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            print(f"  [{i:2d}/{len(objects)}] {obj}  ERROR — {exc}  [{elapsed:.0f}s]", flush=True)
            n_fail += 1

    # Summary
    print(f"\nCSV: {args.output_csv}  ({n_ok} ok, {n_fail} fail, {n_skip} skip)")

    if n_ok > 0:
        import numpy as np
        rows = list(csv.DictReader(open(args.output_csv)))
        rows = [r for r in rows if r.get("method_name") == args.method_name]
        print(f"\n{'─'*66}")
        print(f"  Summary — {args.method_name}  ({len(rows)} objects)")
        print(f"{'─'*66}")
        summary_cols = _NORM_COLS[args.normalization][2:]  # skip object_name, method_name
        for col in summary_cols:
            vals = [float(r[col]) for r in rows if r.get(col) not in ("", "nan")]
            if vals:
                print(f"  {col:18s}  mean={np.mean(vals):.4f}  std={np.std(vals):.4f}  n={len(vals)}")
        print(f"{'─'*66}\n")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
