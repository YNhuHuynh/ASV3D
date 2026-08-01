# third_party/adaptation_trainer — adaptation trainer (vendored subset)

Contents used at runtime by ASV3D:
- `trainer_new_B_plus_2.py` — the K=5 gradient-tail contrastive/denoise trainer
  used by the **Baseline** and **Optimised** methods.
- `test_mvdiffusion_seq_add_joint.py` — Wonder3D inference driver used to
  produce the anchor / zero-shot multi-view generation.
- `mvdiffusion/` — the custom joint UNet, pipeline, and multi-image dataset.
- `scripts/contrastive_weight.py` — helper for the contrastive-loss weighting.
- `utils/misc.py` — YAML+CLI config merge helper.
- `configs/1gpu.yaml` — accelerate config.
- `uncertainty/proxy_ranks_dir_noisevar_selected/rank_<obj>.csv` +
  `uncertainty/proxy_ranks_dir_noisevar_stage2_selected/rank_<obj>.csv` —
  local copies of the ASV3D routing CSVs (also under `data/routing/<obj>/`),
  present here because the trainer resolves rank CSVs relative to its own
  file location.

Derived from adaptation-trainer research code (upstream not publicly released). Included
verbatim aside from path hygiene: runtime `/scratch/...` paths were replaced
with `/tmp/` fallbacks or `<repo>/…` placeholders. See `LICENSE-Wonder3D` for
the Wonder3D upstream license (MIT) that `mvdiffusion/` derives from.
