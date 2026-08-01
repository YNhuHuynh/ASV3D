# ASV3D — Reproducibility

## Method hyperparameters

Defined in `configs/<obj>_{baseline,optimised,zero_shot}.yaml` and
`configs/phase3_recipe.json`.

### Adaptation training (Baseline + Optimised)
- `max_train_steps`: 30
- checkpoints at steps 10, 20, 30
- `learning_rate`: 2.0e-5
- optimiser: AdamW (β1=0.9, β2=0.999, weight_decay=1e-2)
- scheduler: cosine with 20-step warmup
- trainable modules: attn1 + attn2
- EMA: enabled, decay 0.9999
- precision: fp16 mixed
- seed: 42
- image resolution: 256 × 256 (crop 192)
- max_grad_norm: 0.5

### Optimised only (contrastive branch)
- **λ (contrastive weight): 0.2**
- **contrastive temperature (τ): 0.07**
- **K (gradient tail): 5** (last 5 of 50 DDIM steps carry gradients)
- positive latent: L2-normalised mean of VAE-encoded auxiliary views at the
  routed bins
- negative bank: latents of other color views this step + 11 persistent
  fixed random unit vectors
- per-bin loss: `CE(logits, target=0) / log(1 + n_neg)`
- routing: `data/routing/<obj>/routing.csv` (bin 0 = front → ctrl always;
  non-front bins → ctrl or auxonly per the per-view consistency proxy)

### Diffusion inference
- T = 50 DDIM steps, guidance 2.0, eta 1.0
- late-window consistency score = last 5 of 50 timesteps

### Reconstruction (NeuS via instant-nsr-pl)
- config: `third_party/instant_nsr_pl/configs/neuralangelo-ortho-wmask.yaml`
- post-processing: `mesh.apply_scale([-1, 1, 1]); mesh.invert()`

### Metric evaluation
- Blender 3.3.0 CYCLES, 16 fixed cameras, elevation 20°,
  distance 1.35, resolution 256, `rotate_z = -90°`
- IoU: two normalisations (unit-sphere, unit-diag);
  eval_space = gt_bbox; vox_res = 256; icp_iters = 400
- F-score threshold: 0.01
- NVS metrics: PSNR / SSIM / LPIPS

## Randomness

Global seed 42 for both the diffusion adaptation and inference. NeuS
reconstruction (instant-nsr-pl) is inherently stochastic.
