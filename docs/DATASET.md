# ASV3D — Datasets and licences

Three sources of data.

## 1. Real-world dataset (redistributed, CC BY 4.0)

- **Location**: `data/real_world/<object>/`
- **Objects (10)**: `baby, car, centaphil, chess, cocowater, jbl, lotso,
  luggage, sneaker, toothpaste`
- **Per-object layout**: `primary.<jpg|png>` + `auxiliary.<jpg|png>` +
  `metadata.json`
- **Master metadata**: `data/real_world/metadata.csv`
- **Licence**: CC BY 4.0 — see `DATA_LICENSE`. Some objects carry a
  `review_flag` field for trademark / character-copyright awareness — see the
  per-object `metadata.json`.

## 2. GSO input images (redistributed, CC BY 4.0)

- **Location**: `data/gso/<object>/{primary.png, auxiliary.png}`
- **Objects (30)**: see `data/metadata/objects_30.txt`
- **Master metadata**: `data/gso/metadata.csv`
- **Licence**: CC BY 4.0 (Google Scanned Objects upstream); these are the
  exact input images used for the paper's 30-object quantitative results,
  produced via rembg + fixed-camera front-view rendering of the GSO meshes.

## 3. Ground-truth meshes (NOT redistributed)

- **Purpose**: Chamfer / IoU / F-score ground truth for the 30-object
  synthetic split.
- **Download**: Google Scanned Objects dataset
  (research.google — CC BY 4.0 upstream).
- **Expected layout**: `${GSO_GT_MESH_ROOT}/<obj>/meshes/model.obj`.

## 4. Novel-view GT renders (NOT redistributed)

- **Purpose**: NVS metrics (PSNR / SSIM / LPIPS) for the 30-object split.
- **Regenerate** with `third_party/blender/blender_script_v2.py`:
  ```bash
  ${BLENDER_BIN} -b -P third_party/blender/blender_script_v2.py -- \
      --object_path ${GSO_GT_MESH_ROOT}/<obj>/meshes/model.obj \
      --object_name . \
      --output_dir  ${GSO_GT_NVS_ROOT}/<obj> \
      --engine CYCLES --camera_type fixed --num_images 16 \
      --elevation 20.0 --camera_dist 1.35 --resolution 256 \
      --rotate_x 90.0 --rotate_y 0.0 --rotate_z -90.0
  ```
- **Expected layout**: `${GSO_GT_NVS_ROOT}/<obj>/000.png .. 015.png`

## 5. Pretrained model (NOT redistributed)

- **Wonder3D v1**: HuggingFace `flamehaze1115/wonder3d-v1.0` (MIT).
- **Layout**: `${WONDER3D_MODEL_ROOT}/{model_index.json, unet/, vae/, image_encoder/, feature_extractor/, scheduler/}`.

## 6. Routing CSVs (redistributed, `data/routing/`)

Per-object binary routing decisions for the 30-object synthetic split. Two
files per object: `routing.csv` and `routing_stage2.csv` (same content plus
an extra parser column). Bin 0 = front-anchor; non-front bins select
`ctrl` (front) or `auxonly` (auxiliary) based on the per-view consistency
proxy.
