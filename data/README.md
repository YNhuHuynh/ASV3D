# ASV3D — Data directory

```
data/
├── metadata/
│   └── objects_30.txt                canonical 30-object list
├── routing/
│   └── <object>/                     30 objects × 2 files
│       ├── routing.csv               per-view routing (input to trainer + inference)
│       └── routing_stage2.csv        stage-2 variant (adds `Var_gate` column)
├── proxy_scores/
│   └── <object>_variantC_dual.csv    per-view consistency proxy (30 files)
├── gso/                              30-object GSO input images (primary + auxiliary, CC BY 4.0)
│   ├── metadata.csv
│   └── <object>/
│       ├── primary.png
│       └── auxiliary.png
└── real_world/                       10-object real-world dataset (author-captured; CC BY 4.0)
    ├── metadata.csv                  master 10-row table
    └── <object>/
        ├── primary.<jpg|png>
        ├── auxiliary.<jpg|png>
        └── metadata.json             per-object provenance + review flag
```

## `routing/<obj>/routing.csv` schema

6 rows + header (one per view bin; bin 0 = front, then front_right, right,
back, left, front_left).

| column       | meaning                                                    |
|--------------|------------------------------------------------------------|
| bin_id       | 0..5                                                       |
| best_mode    | `ctrl` (front-anchored) or `auxonly` (auxiliary-anchored) |
| best_var     | per-view consistency variance for the selected mode        |
| margin_pct   | margin over the losing mode                                |
| Var_ctrl     | consistency variance under front-anchor conditioning       |
| Var_auxonly  | consistency variance under auxiliary-anchor conditioning   |

Bin 0 is always `ctrl`. Non-front bins select `ctrl` or `auxonly` based on
which conditioning gives the lower late-window consistency variance.

`routing_stage2.csv` adds a `Var_gate` column so the trainer's stage-2
parser reaches its default branch. Otherwise identical to `routing.csv`.

## `real_world/metadata.csv` columns

`object_id`, `primary_image`, `auxiliary_image`, `captured_by_authors`,
`camera_pose_available`, `licence`, `paper_usage`, `review_flag`,
`primary_sha256_16`, `auxiliary_sha256_16`, `primary_size_bytes`,
`auxiliary_size_bytes`, `notes`.

## Ground-truth data (not redistributed)

GSO meshes and 16-view NVS renders live outside this repository —
see `../docs/DATASET.md`.
