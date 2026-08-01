"""Load the Wonder3D ``MVDiffusionImagePipeline`` used by TAS3D.

Uses the ``pipeline_mvdiffusion_image_true_joint_2`` variant — the same
one adaptation-trainer's ``trainer_new_B_plus_2.py`` and third-party evaluator's IG-routing scripts
target. TAS3D depends on this pipeline's ``_encode_image_joint_concat2``
routing hook (design §1.1).

The pipeline is imported live from ``<repo-relative third_party/adaptation_trainer>`` — not
copied into TAS3D — because it's ~50k LOC and constantly re-tuned
upstream. Its git state at load time is captured in the per-run
``config.json`` for provenance.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch


_TRAINER_ROOT = Path(__file__).resolve().parents[3] / 'third_party' / 'adaptation_trainer'
_WONDER3D_WEIGHTS = Path("${WONDER3D_MODEL_ROOT}")

_UNET_KWARGS = dict(
    camera_embedding_type="e_de_da_sincos",
    projection_class_embeddings_input_dim=10,
    num_views=6,
    sample_size=32,
    cd_attention_mid=True,
    zero_init_conv_in=False,
    zero_init_camera_projection=False,
)


def _ensure_trainer_on_path() -> None:
    if str(_TRAINER_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRAINER_ROOT))


def load_wonder3d(device: str = "cuda", dtype: torch.dtype = torch.float16):
    """Load ``MVDiffusionImagePipeline`` at ``dtype`` on ``device``.

    Returns
    -------
    pipeline : MVDiffusionImagePipeline
        With ``.use_ig_routing`` set to False initially. The caller must
        set the IG-routing attributes explicitly per call (design §1.1).
    """
    _ensure_trainer_on_path()

    from mvdiffusion.pipelines.pipeline_mvdiffusion_image_true_joint_2 import (
        MVDiffusionImagePipeline,
    )
    from mvdiffusion.models.unet_mv2d_condition import UNetMV2DConditionModel

    # Load UNet AT `dtype`. `from_pretrained_2d` accepts torch_dtype and
    # calls `model.to(torch_dtype)` (see adaptation-trainer unet_mv2d_condition.py
    # around lines 1184/1378). Without this, the UNet loads at fp32 while
    # x_T + text-encoder + VAE are fp16 → mat1 Half vs mat2 Float in the
    # first time_embedding call (design §2.5 dtype invariant).
    unet = UNetMV2DConditionModel.from_pretrained_2d(
        str(_WONDER3D_WEIGHTS), subfolder="unet",
        torch_dtype=dtype,
        **_UNET_KWARGS,
    )
    pipeline = MVDiffusionImagePipeline.from_pretrained(
        str(_WONDER3D_WEIGHTS),
        unet=unet,
        camera_embedding_type="e_de_da_sincos",
        num_views=6,
        torch_dtype=dtype,
    ).to(device)
    # Belt-and-suspenders: force every pipeline submodule to `dtype`. A
    # pre-instantiated `unet=` bypasses diffusers' own dtype cast, and
    # any future submodule the pipeline adds could otherwise slip through
    # at fp32. `DiffusionPipeline.to` in diffusers 0.19 uses the
    # ``torch_dtype=`` kwarg, not ``dtype=``.
    pipeline.to(torch_dtype=dtype)

    # Default: routing off. Every proxy / mixed-generation call sets these
    # explicitly and clears them afterwards (design §1.1).
    pipeline.use_ig_routing = False
    pipeline.ig_rank_csv_path = None
    pipeline.ig_margin_thr = 0.0
    pipeline.ig_use_progressive_2stage = False

    try:
        pipeline.unet.enable_xformers_memory_efficient_attention()
    except Exception:
        # xformers unavailable: fall through — deterministic path uses
        # the vanilla attention anyway. Not a failure.
        pass

    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def pipeline_source_info() -> dict:
    """Return dict describing what got loaded (for run config.json)."""
    _ensure_trainer_on_path()
    from mvdiffusion.pipelines import pipeline_mvdiffusion_image_true_joint_2 as _mod

    file = Path(_mod.__file__)
    return {
        "module_file": str(file),
        "module_mtime": file.stat().st_mtime,
        "wonder3d_weights": str(_WONDER3D_WEIGHTS),
        "trainer_root": str(_TRAINER_ROOT),
    }
