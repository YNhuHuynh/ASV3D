"""End-to-end Phase-0 smoke + determinism check.

Design references:
- §1 all subsections (proxy + mixed).
- §2 determinism invariants.
- §6 output layout.

CLI entry points at ``TAS3D/scripts/run_smoke.py`` and
``TAS3D/scripts/run_determinism.py`` are thin wrappers over this module.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch

from tas3d import io as tas_io
from tas3d import pipeline_loader
from tas3d import proxy as tas_proxy
from tas3d import mixed_generation as tas_mixed


TAS3D_ROOT = Path("${ASV3D_ROOT}")


def set_deterministic(seed: int = 42) -> None:
    """Design §2 invariants."""
    import numpy as np
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only=True — Wonder3D's attention has non-deterministic ops
    # we can't replace; §2 accepts this with a warn note.
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        # Older torch: still deterministic via cudnn flags.
        pass


def _git_head(repo_root: Path) -> Optional[str]:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return head
    except Exception:
        return None


def _run_config(object_name: str, seed: int) -> dict:
    return {
        "object": object_name,
        "seed": seed,
        "steps_full": tas_proxy.T_STEPS,
        "steps_half": tas_proxy.T_STEPS // 2,
        "eta": 0.0,
        "guidance_scale": tas_proxy.GUIDANCE_SCALE,  # 2.0 = CFG OFF
        "num_views": tas_proxy.N_VIEWS,
        "cfg_note": "guidance_scale=2.0 means CFG-off per pipeline "
                    "inverted convention (design §3).",
        "tas3d_git_head": _git_head(TAS3D_ROOT),
        "hostname": socket.gethostname(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "pipeline_source": pipeline_loader.pipeline_source_info(),
    }


def smoke_object(
    object_name: str,
    out_dir: Optional[str] = None,
    seed: int = 42,
    pipeline=None,
    print_first_shapes: bool = False,
) -> dict:
    """End-to-end for one object; writes all Phase-0 artefacts.

    Returns a dict summarising per-view results (for the report).
    """
    if out_dir is None:
        out_dir = str(TAS3D_ROOT / "runs" / object_name)
    os.makedirs(out_dir, exist_ok=True)

    set_deterministic(seed)

    if pipeline is None:
        pipeline = pipeline_loader.load_wonder3d(device="cuda", dtype=torch.float16)

    front_pil, aux_pil, meta = tas_io.load_object_inputs(object_name)

    device = pipeline._execution_device
    dtype = pipeline.vae.dtype

    # x_T: sampled ONCE per object, reused across all 5 pipeline calls.
    x_T = tas_proxy._sample_x_T(device=str(device), dtype=dtype, seed=seed)

    torch.save(x_T.cpu(), os.path.join(out_dir, "x_T.pt"))

    # ---- proxy (Variants A + B) ----
    t0 = time.time()
    proxy_result = tas_proxy.run_proxy(
        pipeline, front_pil, aux_pil, x_T, seed,
        out_dir=out_dir, print_first_shapes=print_first_shapes,
    )
    t_proxy = time.time() - t0

    # Persist artefacts.
    torch.save(proxy_result.x0_full_y.cpu(), os.path.join(out_dir, "x0_full_y.pt"))
    torch.save(proxy_result.x0_full_z.cpu(), os.path.join(out_dir, "x0_full_z.pt"))
    torch.save(proxy_result.x0_half_y.cpu(), os.path.join(out_dir, "x0_half_y.pt"))
    torch.save(proxy_result.x0_half_z.cpu(), os.path.join(out_dir, "x0_half_z.pt"))

    proxy_csv = str(TAS3D_ROOT / "proxy_out" / f"{object_name}.csv")
    tas_proxy.write_proxy_csv(proxy_result, proxy_csv)

    # ---- mixed generation ----
    t0 = time.time()
    x0_mixed, px_mixed, mixed_csv_path = tas_mixed.generate_mixed(
        pipeline, front_pil, aux_pil, proxy_result.f_tworun, x_T, seed,
        out_dir=out_dir,
    )
    t_mixed = time.time() - t0

    torch.save(x0_mixed.cpu(), os.path.join(out_dir, "x0_mixed.pt"))
    tas_mixed.save_view_grid(px_mixed, os.path.join(out_dir, "mixed_views.png"))

    # ---- config.json ----
    cfg = _run_config(object_name, seed)
    cfg.update({
        "front_path": meta["front_path"],
        "aux_path": meta["aux_path"],
        "t_proxy_seconds": t_proxy,
        "t_mixed_seconds": t_mixed,
        "proxy_csv": proxy_csv,
        "rank_csvs": {
            **proxy_result.csv_paths,
            "mixed": mixed_csv_path,
        },
        "f_tworun": proxy_result.f_tworun,
        "f_mid": proxy_result.f_mid,
    })
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, default=str)

    return {
        "object": object_name,
        "f_tworun": proxy_result.f_tworun,
        "f_mid": proxy_result.f_mid,
        "D_y_latent": proxy_result.D_y_latent,
        "D_z_latent": proxy_result.D_z_latent,
        "Dmid_y_latent": proxy_result.Dmid_y_latent,
        "Dmid_z_latent": proxy_result.Dmid_z_latent,
        "t_proxy_seconds": t_proxy,
        "t_mixed_seconds": t_mixed,
        "rank_csvs": proxy_result.csv_paths,
        "mixed_csv": mixed_csv_path,
        "out_dir": out_dir,
        "proxy_csv": proxy_csv,
    }


def determinism_check(
    object_name: str,
    seed: int = 42,
    pipeline=None,
    threshold: float = 1e-5,
) -> dict:
    """Run the proxy twice in the same process, assert equality.

    Two separate processes with the same object + seed are exercised by
    running this function once and running ``smoke_object`` once in a
    different Python invocation (via the script wrapper), then comparing
    ``x0_full_y.pt`` on disk. For in-process the check is straightforward.
    """
    set_deterministic(seed)
    if pipeline is None:
        pipeline = pipeline_loader.load_wonder3d(device="cuda", dtype=torch.float16)

    front_pil, aux_pil, _ = tas_io.load_object_inputs(object_name)
    device = pipeline._execution_device
    dtype = pipeline.vae.dtype

    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td1, TemporaryDirectory() as td2:
        x_T_a = tas_proxy._sample_x_T(device=str(device), dtype=dtype, seed=seed)
        r_a = tas_proxy.run_proxy(pipeline, front_pil, aux_pil, x_T_a, seed, out_dir=td1)
        x0_mixed_a, _, _ = tas_mixed.generate_mixed(
            pipeline, front_pil, aux_pil, r_a.f_tworun, x_T_a, seed, out_dir=td1
        )

        # Reset determinism for the second pass — same seed.
        set_deterministic(seed)
        x_T_b = tas_proxy._sample_x_T(device=str(device), dtype=dtype, seed=seed)
        r_b = tas_proxy.run_proxy(pipeline, front_pil, aux_pil, x_T_b, seed, out_dir=td2)
        x0_mixed_b, _, _ = tas_mixed.generate_mixed(
            pipeline, front_pil, aux_pil, r_b.f_tworun, x_T_b, seed, out_dir=td2
        )

    dmax = {}
    for name in ("x0_full_y", "x0_full_z", "x0_half_y", "x0_half_z",
                 "x0_hat_mid_y", "x0_hat_mid_z"):
        ta = getattr(r_a, name).float().cpu()
        tb = getattr(r_b, name).float().cpu()
        dmax[name] = float((ta - tb).abs().max().item())
    dmax["x0_mixed"] = float(
        (x0_mixed_a.float().cpu() - x0_mixed_b.float().cpu()).abs().max().item()
    )

    xT_diff = float((x_T_a.float().cpu() - x_T_b.float().cpu()).abs().max().item())

    f_match = (r_a.f_tworun == r_b.f_tworun) and (r_a.f_mid == r_b.f_mid)
    latent_match = all(v <= threshold for v in dmax.values())

    verdict = "PASS" if (f_match and latent_match) else "FAIL"
    return {
        "verdict": verdict,
        "f_tworun_match": r_a.f_tworun == r_b.f_tworun,
        "f_mid_match": r_a.f_mid == r_b.f_mid,
        "x_T_max_abs_diff": xT_diff,
        "latent_max_abs_diff": dmax,
        "threshold": threshold,
        "f_tworun_a": r_a.f_tworun,
        "f_tworun_b": r_b.f_tworun,
        "f_mid_a": r_a.f_mid,
        "f_mid_b": r_b.f_mid,
    }
