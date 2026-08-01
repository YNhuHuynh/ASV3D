# ASV3D — File manifest

Complete per-file table (path × size × sha256 × category) is at
`ASV3D_file_manifest.csv` alongside the package.

## Top-level layout

```
ASV3D/
├── README.md                                       (project overview + commands)
├── LICENSE                                         Apache-2.0 (source code)
├── DATA_LICENSE                                    CC BY 4.0 (real-world dataset)
├── requirements.txt / environment.yml              Python deps
├── configs/
│   ├── paths.yaml                                  machine-specific paths
│   ├── accelerate_1gpu.yaml                        accelerate config
│   ├── phase3_recipe.json                          Optimised loss recipe
│   ├── <obj>_baseline.yaml  (30 files)             Baseline configs
│   ├── <obj>_optimised.yaml (30 files)             Optimised configs (λ = 0.2)
│   └── <obj>_zero_shot.yaml (30 files)             Zero-shot configs
├── scripts/
│   ├── run_baseline.sh, run_zero_shot.sh, run_optimised.sh
│   ├── slurm_baseline.sh, slurm_optimised_train.sh, slurm_reconstruct_evaluate.sh
│   ├── evaluate_baseline.py, evaluate_optimised.py
│   ├── preflight_stage_csvs.py
│   └── producer_tasklist.txt                       one object per line
├── src/asv3d/
│   ├── utils/paths.py                              portable path loader
│   └── gating/                                     proxy computation modules
├── data/
│   ├── metadata/objects_30.txt                     canonical 30-object list
│   ├── routing/<obj>/routing.csv                   per-view routing (input)
│   ├── routing/<obj>/routing_stage2.csv            stage-2 variant
│   ├── proxy_scores/<obj>_variantC_dual.csv        per-view consistency proxy
│   └── real_world/                                 10-object real-world dataset
├── results (removed — not shipped in the code package)
├── docs/
│   ├── DATASET.md                                  data licences + download
│   ├── REPRODUCIBILITY.md                          hyperparameters
│   └── FILE_MANIFEST.md                            this file
└── third_party/
    ├── adaptation_trainer/                         diffusion trainer + pipeline
    ├── instant_nsr_pl/                             NeuS source (source-subset)
    ├── eval/                                       IoU + F-score helpers
    ├── blender/                                    16-view render helper
    └── pgr_3d/                                     NVS-metric evaluator
```

## Provenance notes

- All source files were authored or cleaned for this package.
- Third-party components retain their upstream licences; see
  `third_party/README.md` for per-component provenance.
- The real-world dataset was captured by the paper authors; each
  `data/real_world/<obj>/metadata.json` documents the object's provenance
  and any trademark / copyright review flag.
