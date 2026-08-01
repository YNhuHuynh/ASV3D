# ASV3D — Adapting Single-View 3D Reconstruction with Extra Imagery

Anonymous AAAI 2027 submission.

## 1. Overview

ASV3D adapts a pretrained multi-view diffusion model to a single input image
by (i) using a lightweight per-view consistency-score gate that decides
whether to condition on the primary (anchor) image or an auxiliary reference
image, and (ii) optionally refining the diffusion model with a short
denoising + hard-contrastive training pass. Downstream 3D reconstruction
uses NeuS; evaluation uses the standard Chamfer-Distance / IoU / F-score /
PSNR / SSIM / LPIPS suite.

## 2. Method

Three methods are supported:

| Name       | Loss                                     | Adaptation steps |
|------------|------------------------------------------|-----------------:|
| Baseline   | `L_denoise`                              | 30               |
| Zero-shot  | (frozen model, consistency-gated routing) | 0                |
| Optimised  | `L_denoise + 0.2 · L_contrast_hard`      | 30               |

**Optimised uses hard contrastive loss with λ = 0.2** (K = 5 gradient-tail
InfoNCE, temperature 0.07). All method knobs live in `configs/paths.yaml`,
`configs/phase3_recipe.json`, and the per-object YAMLs.

## 3. Repository structure

```
ASV3D/
├── README.md
├── LICENSE                      Apache-2.0 (source code)
├── DATA_LICENSE                 CC BY 4.0 (real-world dataset)
├── requirements.txt
├── environment.yml
├── configs/                     paths + accelerate + 90 per-object YAMLs
├── scripts/                     entry points (baseline / zero-shot / optimised)
├── src/asv3d/                   path loader + gating package
├── data/                        routing CSVs, metadata, real-world images
├── docs/                        DATASET.md, REPRODUCIBILITY.md, FILE_MANIFEST.md
└── third_party/                 adaptation trainer + NeuS + eval helpers
```

## 4. Installation

```bash
conda env create -f environment.yml
conda activate asv3d
export ASV3D_ROOT=$(pwd)
```

Alternative: `pip install -r requirements.txt`.

## 5. Data preparation

Edit `configs/paths.yaml` or export env vars:

```bash
export IMAGES_ROOT=$ASV3D_ROOT/data/real_world
export GSO_GT_MESH_ROOT=/path/to/gso
export GSO_GT_NVS_ROOT=/path/to/gso_nvs
```

The 10-object real-world dataset shipped under `data/real_world/` (CC BY 4.0)
uses `<object>/primary.<ext>` + `<object>/auxiliary.<ext>` layout with a
per-object `metadata.json` and a master `metadata.csv`. See `docs/DATASET.md`
for the GSO download procedure.

## 6. Pretrained models

```bash
export WONDER3D_MODEL_ROOT=/path/to/wonder3d-v1.0
export BLENDER_BIN=/path/to/blender-3.3.0/blender
```

LPIPS + rembg weights are fetched automatically on first use.

## 7. Running Baseline

```bash
scripts/run_baseline.sh <object>
# or SLURM:
sbatch --array=0-<N-1> scripts/slurm_baseline.sh
```

Outputs land in `runs/<object>/baseline/`.

## 8. Running Zero-shot

```bash
scripts/run_zero_shot.sh <object>
```

Uses the frozen diffusion model with consistency-gated per-view routing.
No adaptation is performed. Outputs land in `runs/<object>/zero_shot/`.

## 9. Running Optimised

```bash
scripts/run_optimised.sh <object>
# or SLURM:
sbatch --array=0-<N-1> scripts/slurm_optimised_train.sh
```

Runs `L_denoise + 0.2 · L_contrast_hard` for 30 steps. Outputs land in
`runs/<object>/optimised/`.

## 10. 3D Reconstruction

Reconstruction (NeuS) is invoked as part of each evaluation script and by
`slurm_reconstruct_evaluate.sh`. To run reconstruction + metrics standalone:

```bash
python scripts/evaluate_optimised.py --object <obj>
# or evaluate_baseline.py for the Baseline method
```

## 11. Evaluation

```bash
scripts/run_baseline.sh   <obj>   # trains + reconstructs + evaluates
scripts/run_zero_shot.sh  <obj>   # infers  + reconstructs + evaluates
scripts/run_optimised.sh  <obj>   # trains + reconstructs + evaluates
```

Metrics written per-checkpoint into
`runs/<obj>/<method>/step_<step>_metrics.json` plus a combined
`<method>_report.json` per object.

## 12. Data and Code Licences

- Source code: **Apache-2.0** — see `LICENSE`.
- Real-world dataset (`data/real_world/`): **CC BY 4.0** — see `DATA_LICENSE`.
- GSO meshes, novel-view renders, Wonder3D checkpoint, and vendored
  third-party modules retain their upstream licences — see
  `third_party/README.md` and `docs/DATASET.md`.
