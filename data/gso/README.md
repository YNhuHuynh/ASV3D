# ASV3D — GSO input images

These are the two input images used per object for the 30-object GSO
evaluation split. **Primary** is the front reference view; **auxiliary** is
a second reference view used by the consistency-gated routing when the
proxy prefers the auxiliary conditioning.

```
data/gso/
├── metadata.csv                   30-row master table (obj × 2 sha256 + sizes)
└── <object>/
    ├── primary.png
    └── auxiliary.png
```

Objects (30): see `../metadata/objects_30.txt`.

## `metadata.csv` columns
`object_id`, `primary_image`, `auxiliary_image`, `primary_sha256_16`,
`auxiliary_sha256_16`, `primary_size_bytes`, `auxiliary_size_bytes`.

## Licence

These images are derived from the Google Scanned Objects (GSO) dataset via
rembg + fixed-camera front-view rendering. GSO is upstream-licensed under
**CC BY 4.0** (see `../../docs/DATASET.md` §2). The `primary.png` /
`auxiliary.png` pairs shipped here are the exact inputs used in the paper —
included to make the qualitative and quantitative comparisons reproducible.

## Ground-truth meshes / novel-view renders

Not shipped here. See `../../docs/DATASET.md` for the download procedure
and the Blender command that regenerates the 16-view NVS ground truth.
