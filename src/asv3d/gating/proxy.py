"""Variant A (4-run) + Variant B (midpoint-capture) proxies.

Design references:
- §1.1 conditioning mechanism (IG-routing via rank CSV).
- §1.2 Variant A — two-run protocol.
- §1.3 Variant B — free midpoint variant.
- §1.5 persisted proxy CSV columns.
- §2 determinism invariants.

Every pipeline call:
- passes ``guidance_scale=2.0`` (pipeline's inverted convention: CFG-off).
- passes ``eta=0.0``, ``output_type='latent'``.
- passes an explicit ``generator = torch.Generator('cuda').manual_seed(seed)``.
- reuses the same ``x_T`` via ``latents=x_T``.
- routes through IG-routing with a synthesised 6-row rank CSV.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image

from tas3d.routing import write_rank_csv


T_STEPS = 50
N_VIEWS = 6
GUIDANCE_SCALE = 2.0  # pipeline inverted convention: 2.0 == CFG OFF (design §3)


# ---------- helpers ----------


def _build_image_list(front_pil: Image.Image, aux_pil: Image.Image) -> List[Image.Image]:
    """Build the length-12 PIL list per design §1.1.

    Slot 0 = PIL(front), slot 1 = PIL(aux); slots 2..5 = PIL(front) as
    harmless placeholders. Doubled for RGB + normal domains.
    """
    per_domain = [front_pil, aux_pil, front_pil, front_pil, front_pil, front_pil]
    return per_domain * 2


def _uniform_assignment(c: str) -> Dict[int, str]:
    """Return `{0..5: c}`. Caller uses this for 'all-y' / 'all-z' runs."""
    if c not in ("y", "z"):
        raise ValueError(f"c must be 'y' or 'z', got {c!r}")
    return {v: c for v in range(N_VIEWS)}


def _configure_routing(
    pipeline, csv_path: str, use_progressive_2stage: bool = False
) -> None:
    pipeline.use_ig_routing = True
    pipeline.ig_rank_csv_path = csv_path
    pipeline.ig_margin_thr = 0.0
    pipeline.ig_use_progressive_2stage = use_progressive_2stage
    # Bust the pipeline's per-CSV-path cache so a re-used path with new
    # contents (e.g. proxy_out being overwritten) doesn't hit stale rows.
    if hasattr(pipeline, "_ig_rank_cache"):
        pipeline._ig_rank_cache = {}


def _clear_routing(pipeline) -> None:
    pipeline.use_ig_routing = False
    pipeline.ig_rank_csv_path = None
    if hasattr(pipeline, "_ig_rank_cache"):
        pipeline._ig_rank_cache = {}


def _sample_x_T(device: str, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """Sample the initial latent noise ``(12, 4, 32, 32)`` on ``device``.

    Uses a fresh CUDA ``Generator`` seeded from ``seed`` — the design §2
    invariant. Multiplied by ``init_noise_sigma == 1.0`` for DDIM (default).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    x_T = torch.randn(
        (N_VIEWS * 2, 4, 32, 32), generator=gen, device=device, dtype=dtype
    )
    return x_T


def _sample_once(
    pipeline,
    front_pil: Image.Image,
    aux_pil: Image.Image,
    f: Dict[int, str],
    x_T: torch.Tensor,
    steps: int,
    seed: int,
    csv_path: str,
    capture_midpoint: bool = False,
    print_shapes: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one pipeline call, return ``(x0_latent_N6, x0_hat_mid_or_None)``.

    ``x0_latent_N6`` is sliced to the first 6 (RGB) rows.

    If ``capture_midpoint=True``, a per-step monkey-patched capture on
    ``pipeline.scheduler.step`` records ``(z_τ, ε_θ_τ, τ)`` at the
    ``⌊steps/2⌋``-th inference step and reconstructs
    ``x0_hat = (z_τ - sqrt(1 - ᾱ_τ) · ε_θ) / sqrt(ᾱ_τ)``. Design §1.3
    prescribes the monkey-patch approach.
    """
    write_rank_csv(f, csv_path)
    _configure_routing(pipeline, csv_path)

    captured: Dict[str, torch.Tensor] = {}
    mid_index = steps // 2  # inference-step index at which to capture

    original_step = None
    if capture_midpoint:
        original_step = pipeline.scheduler.step
        counter = {"i": 0}

        def _step_wrap(model_output, timestep, sample, *args, **kwargs):
            i = counter["i"]
            if i == mid_index:
                # ᾱ_τ from the scheduler for the current timestep.
                alphas_cumprod = pipeline.scheduler.alphas_cumprod.to(sample.device)
                # timestep might be Tensor scalar or int.
                t_idx = int(timestep) if not isinstance(timestep, torch.Tensor) else int(timestep.item())
                a_bar = alphas_cumprod[t_idx].to(sample.dtype)
                sqrt_a = a_bar.sqrt()
                sqrt_om = (1 - a_bar).sqrt()
                x0_hat = (sample - sqrt_om * model_output) / sqrt_a
                captured["x0_hat_mid"] = x0_hat.detach().clone()
                captured["timestep"] = torch.tensor(t_idx)
            counter["i"] = i + 1
            return original_step(model_output, timestep, sample, *args, **kwargs)

        pipeline.scheduler.step = _step_wrap

    try:
        gen = torch.Generator(device=x_T.device.type).manual_seed(seed)
        image_list = _build_image_list(front_pil, aux_pil)
        out = pipeline(
            image=image_list,
            latents=x_T,
            num_inference_steps=steps,
            eta=0.0,
            guidance_scale=GUIDANCE_SCALE,
            generator=gen,
            output_type="latent",
        )
        latents = out.images if hasattr(out, "images") else out["images"]
    finally:
        if original_step is not None:
            pipeline.scheduler.step = original_step
        _clear_routing(pipeline)

    # latents comes back as [12, 4, 32, 32] (RGB rows 0..5, normal rows 6..11).
    x0_full = latents[: N_VIEWS].detach()
    if print_shapes:
        print(f"[proxy] latents.shape={tuple(latents.shape)} x0[0:6].shape={tuple(x0_full.shape)}")

    x0_mid = None
    if capture_midpoint:
        cap = captured.get("x0_hat_mid", None)
        if cap is None:
            raise RuntimeError(
                f"midpoint capture failed at inference step {mid_index}; "
                f"scheduler.step was called {counter.get('i', -1)} times."
            )
        x0_mid = cap[: N_VIEWS].detach()

    return x0_full, x0_mid


def _decode_to_pixel(pipeline, latent: torch.Tensor) -> torch.Tensor:
    """VAE-decode a ``[N,4,32,32]`` latent to ``[N,3,256,256]`` in ``[0,1]``.

    Uses the same convention as the pipeline: divide by scaling_factor,
    decode, ``(x/2 + 0.5).clamp(0,1)``.
    """
    with torch.no_grad():
        z = latent.to(pipeline.vae.dtype).to(pipeline.vae.device)
        img = pipeline.vae.decode(z / pipeline.vae.config.scaling_factor).sample
    img = (img / 2 + 0.5).clamp(0, 1).float()
    return img


def _mse_per_view(a: torch.Tensor, b: torch.Tensor) -> List[float]:
    """Elementwise MSE per view (dim 0)."""
    assert a.shape == b.shape and a.dim() >= 2
    a = a.float()
    b = b.float()
    diff = (a - b) ** 2
    return [float(diff[i].mean().item()) for i in range(a.shape[0])]


# ---------- main entry ----------


@dataclass
class ProxyResult:
    x_T: torch.Tensor
    x0_full_y: torch.Tensor
    x0_full_z: torch.Tensor
    x0_half_y: torch.Tensor
    x0_half_z: torch.Tensor
    x0_hat_mid_y: torch.Tensor
    x0_hat_mid_z: torch.Tensor
    D_y_latent: List[float]
    D_z_latent: List[float]
    D_y_pixel: List[float]
    D_z_pixel: List[float]
    Dmid_y_latent: List[float]
    Dmid_z_latent: List[float]
    Dmid_y_pixel: List[float]
    Dmid_z_pixel: List[float]
    f_tworun: Dict[int, str]
    f_mid: Dict[int, str]
    csv_paths: Dict[str, str] = field(default_factory=dict)  # per-run rank-CSV paths
    shape_notes: Dict[str, str] = field(default_factory=dict)


def _argmin_yz(dy: List[float], dz: List[float]) -> Dict[int, str]:
    """Per-view argmin over ``{y, z}``. ``f[0] = 'y'`` invariant. Ties → 'y'."""
    f = {0: "y"}
    for v in range(1, N_VIEWS):
        f[v] = "y" if dy[v] <= dz[v] else "z"
    return f


def run_proxy(
    pipeline,
    front_pil: Image.Image,
    aux_pil: Image.Image,
    x_T: torch.Tensor,
    seed: int,
    out_dir: str,
    print_first_shapes: bool = False,
) -> ProxyResult:
    """Run Variants A + B on one object; return per-view results.

    Writes the four routing rank CSVs into ``out_dir`` (as
    ``rank_full_y.csv``, ``rank_half_y.csv``, ...) so the reader can
    verify the mechanism used.
    """
    os.makedirs(out_dir, exist_ok=True)
    f_ally = _uniform_assignment("y")
    f_allz = _uniform_assignment("z")

    csv_full_y = os.path.join(out_dir, "rank_full_y.csv")
    csv_half_y = os.path.join(out_dir, "rank_half_y.csv")
    csv_full_z = os.path.join(out_dir, "rank_full_z.csv")
    csv_half_z = os.path.join(out_dir, "rank_half_z.csv")

    # (a) full-T y, capture midpoint for Variant B.
    x0_full_y, x0_mid_y = _sample_once(
        pipeline, front_pil, aux_pil, f_ally, x_T,
        steps=T_STEPS, seed=seed, csv_path=csv_full_y,
        capture_midpoint=True, print_shapes=print_first_shapes,
    )
    # (b) half-T y.
    x0_half_y, _ = _sample_once(
        pipeline, front_pil, aux_pil, f_ally, x_T,
        steps=T_STEPS // 2, seed=seed, csv_path=csv_half_y,
    )
    # (c) full-T z, capture midpoint for Variant B.
    x0_full_z, x0_mid_z = _sample_once(
        pipeline, front_pil, aux_pil, f_allz, x_T,
        steps=T_STEPS, seed=seed, csv_path=csv_full_z,
        capture_midpoint=True,
    )
    # (d) half-T z.
    x0_half_z, _ = _sample_once(
        pipeline, front_pil, aux_pil, f_allz, x_T,
        steps=T_STEPS // 2, seed=seed, csv_path=csv_half_z,
    )

    # ---- latent-space MSE (primary) ----
    D_y_latent = _mse_per_view(x0_full_y, x0_half_y)
    D_z_latent = _mse_per_view(x0_full_z, x0_half_z)
    Dmid_y_latent = _mse_per_view(x0_full_y, x0_mid_y)
    Dmid_z_latent = _mse_per_view(x0_full_z, x0_mid_z)

    # ---- pixel-space MSE (secondary) ----
    px_full_y = _decode_to_pixel(pipeline, x0_full_y)
    px_half_y = _decode_to_pixel(pipeline, x0_half_y)
    px_full_z = _decode_to_pixel(pipeline, x0_full_z)
    px_half_z = _decode_to_pixel(pipeline, x0_half_z)
    px_mid_y = _decode_to_pixel(pipeline, x0_mid_y)
    px_mid_z = _decode_to_pixel(pipeline, x0_mid_z)

    D_y_pixel = _mse_per_view(px_full_y, px_half_y)
    D_z_pixel = _mse_per_view(px_full_z, px_half_z)
    Dmid_y_pixel = _mse_per_view(px_full_y, px_mid_y)
    Dmid_z_pixel = _mse_per_view(px_full_z, px_mid_z)

    f_tworun = _argmin_yz(D_y_latent, D_z_latent)
    f_mid = _argmin_yz(Dmid_y_latent, Dmid_z_latent)

    return ProxyResult(
        x_T=x_T,
        x0_full_y=x0_full_y, x0_full_z=x0_full_z,
        x0_half_y=x0_half_y, x0_half_z=x0_half_z,
        x0_hat_mid_y=x0_mid_y, x0_hat_mid_z=x0_mid_z,
        D_y_latent=D_y_latent, D_z_latent=D_z_latent,
        D_y_pixel=D_y_pixel, D_z_pixel=D_z_pixel,
        Dmid_y_latent=Dmid_y_latent, Dmid_z_latent=Dmid_z_latent,
        Dmid_y_pixel=Dmid_y_pixel, Dmid_z_pixel=Dmid_z_pixel,
        f_tworun=f_tworun, f_mid=f_mid,
        csv_paths={
            "full_y": csv_full_y, "half_y": csv_half_y,
            "full_z": csv_full_z, "half_z": csv_half_z,
        },
    )


def write_proxy_csv(result: ProxyResult, out_path: str) -> None:
    """Persist the per-view proxy CSV per design §1.5."""
    import csv as _csv
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow([
            "view", "D_y_latent", "D_z_latent", "D_y_pixel", "D_z_pixel",
            "Dmid_y_latent", "Dmid_z_latent", "Dmid_y_pixel", "Dmid_z_pixel",
            "f_tworun", "f_mid",
        ])
        for v in range(N_VIEWS):
            w.writerow([
                v,
                result.D_y_latent[v], result.D_z_latent[v],
                result.D_y_pixel[v], result.D_z_pixel[v],
                result.Dmid_y_latent[v], result.Dmid_z_latent[v],
                result.Dmid_y_pixel[v], result.Dmid_z_pixel[v],
                result.f_tworun[v], result.f_mid[v],
            ])
