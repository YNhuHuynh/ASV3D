# ASV3D — Third-party components

Every third-party component vendored here is documented below with its
upstream source, version/commit if pinnable, and licence.

## `adaptation_trainer/` — adaptation trainer (derived)

- **Purpose**: The K=5 gradient-tail denoising + contrastive trainer used by
  the Baseline (denoising only) and Optimised (denoising + hard contrastive
  λ=0.2) methods. Also contains the Wonder3D custom pipeline
  (`mvdiffusion/pipelines/pipeline_mvdiffusion_image_true_joint_2.py`) and the
  inference driver `test_mvdiffusion_seq_add_joint.py`.
- **Upstream**: private adaptation-trainer codebase (not publicly released).
  The trainer + pipeline modules used here are a frozen subset.
- **Licence**: The Wonder3D-derived `mvdiffusion/` code is MIT (see
  `adaptation_trainer/LICENSE-Wonder3D`). The trainer wrappers do not have a
  published upstream licence; source-only inclusion for reproducibility.
- **Modifications**: Path hygiene only. Two hard-coded `/scratch/...` paths in
  `trainer_new_B_plus_2.py` (a debug output dir + shared-CSV fallbacks that
  never fire in the local pipeline) were replaced with `/tmp/...` fallbacks
  and `<repo>/...` placeholders. The two obsolete driver scripts
  (`scripts/run_3d_pipeline_finetune_dual.py`, one-shot pose generator
  `mvdiffusion/data/fixed_poses/multi_views/rotate_pose_save_add.py`) were
  removed. No scientific behaviour was altered.

## `instant_nsr_pl/` — NeuS reconstruction

- **Purpose**: NeuS mesh extraction from the multi-view generation (called by
  `scripts/evaluate_optimised.py::run_neus`).
- **Upstream**: <https://github.com/bennyguo/instant-nsr-pl>.
- **Included subset**: `configs/`, `datasets/`, `models/`, `systems/`,
  `utils/`, `launch.py`, `requirements.txt`, `README.md`. Not included: `exp/`,
  `runs/` (empty upstream), any user-trained checkpoints.
- **Licence**: check the upstream repo (`LICENSE` at repo root as of the
  commit used); Apache-2.0 in the version we depend on.
- **Modifications**: `launch.py:127` `--temp_target` default changed from a
  hard-coded `/scratch/...` path to `/tmp/asv3d_neus_tmp.obj`. No behaviour change.

## `eval/iou.py` — IoU_v12

- **Purpose**: Voxel IoU + Chamfer-L2 evaluation (called by
  `scripts/evaluate_optimised.py` twice per checkpoint, once for `unit-sphere` and
  once for `unit-diag` normalisation).
- **Upstream**: private 3DRAV research codebase (not publicly released).
- **Licence**: no upstream LICENSE published; source-only inclusion for reproducibility.
- **Modifications**: none.

## `eval/fscore_compute.py` — F-score @ 0.01

- **Purpose**: F-score evaluation (called by `scripts/evaluate_optimised.py`).
- **Upstream**: private third-party evaluator research codebase (not publicly released).
- **Licence**: no upstream LICENSE published; source-only inclusion for reproducibility.
- **Modifications**: none.

## `blender/blender_script_v2.py` — 16-view CYCLES render

- **Purpose**: Fixed-camera 16-view render of any input mesh, used for NVS
  metric computation and for regenerating the GSO NVS ground truth.
- **Upstream**: adapted from the adaptation-trainer `16views/` helper directory.
- **Licence**: source-only inclusion.
- **Modifications**: none.
- **Runtime dependency**: Blender 3.3.0 CYCLES binary — download from
  <https://download.blender.org/release/Blender3.3/> (GPLv2/3).

## `pgr_3d/` — NVS metric evaluator

- **Purpose**: PSNR / SSIM / LPadaptation-trainer on the 16-view render vs the GSO NVS GT.
- **Upstream**: private pgr_3d research codebase (not publicly released).
  Only `scripts/evaluate_method_v2.py` + `src/metrics_v2.py` are used at runtime;
  the rest of `pgr_3d/src/` (34 files of unrelated training/inference code) was
  stripped.
- **Licence**: no upstream LICENSE published; source-only inclusion for reproducibility.
- **Modifications**: Hard-coded demo paths in the `__main__` block of
  `metrics_v2.py` and in the docstring header of `evaluate_method_v2.py` were
  replaced with `<GSO_GT_MESH_ROOT>` / `<GSO_GT_NVS_ROOT>` placeholders.
  No behaviour change.
