"""Image preprocessing + input loading for TAS3D.

Preprocessing follows third-party evaluator's ``scripts/run_zero_shot.py::_load_image``,
which is the pattern third-party evaluator used against the Wonder3D pipeline. It
composites over white (foreground alpha), then resizes to 256x256 with
BICUBIC. Kept in one place so TAS3D and any downstream Phase-1 code use
identical preprocessing.

For aux selection, TAS3D re-uses third-party evaluator Path B's stage-1 rank CSV (the
same aux the previous method used, so numbers are directly comparable).
For Phase 0 smoke on ``alarm`` and ``oil`` we resolve the cand_path from
adaptation-trainer's rank CSV.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Tuple

from PIL import Image


def _sha256_file(path: str) -> str:
    """SHA-256 of a file's bytes (65 KiB chunks). Returns full hex digest."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_adaptation-trainer_DATA_EXPB = Path("${IMAGES_ROOT}")
_adaptation-trainer_RANK_DIR_S1 = Path(
    "<ASV3D_ROOT>/data/routing"
)


def preprocess_image(pil: Image.Image, side: int = 256) -> Image.Image:
    """Composite RGBA over white, resize to ``side x side``. Returns RGB PIL.

    Copied verbatim in behaviour from
    ``third-party evaluator/scripts/run_zero_shot.py::_load_image`` (up to the ToTensor).
    We keep this at PIL level (not tensor) so the pipeline's feature
    extractor and VAE encoder path see the exact same object third-party evaluator fed.
    """
    if pil.mode != "RGBA":
        pil = pil.convert("RGBA")
    bg = Image.new("RGB", pil.size, (255, 255, 255))
    bg.paste(pil, mask=pil.split()[3])
    out = bg
    if out.size != (side, side):
        out = out.resize((side, side), Image.BICUBIC)
    return out


def front_path_for(object_name: str) -> str:
    return str(_adaptation-trainer_DATA_EXPB / object_name / "B_plus_2" / "front.png")


def aux_path_for(object_name: str) -> str:
    """Return third-party evaluator Path B's stage-1 chosen aux for ``object_name``.

    Mirrors ``third-party evaluator/scripts/_aux_select.py::aux_path_for`` — reads the
    first row's ``cand_path`` from
    ``proxy_ranks_dir_noisevar/rank_<obj>.csv``.
    """
    csv_path = _adaptation-trainer_RANK_DIR_S1 / f"rank_{object_name}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"No stage-1 rank CSV for {object_name}: {csv_path}")
    with open(csv_path, newline="") as fh:
        row = next(csv.DictReader(fh), None)
        if row is None:
            raise ValueError(f"Empty rank CSV: {csv_path}")
        cand = (row.get("cand_path") or "").strip()
        if not cand:
            raise ValueError(f"rank CSV {csv_path} first row has no cand_path")
        return cand


def load_object_inputs(object_name: str) -> Tuple[Image.Image, Image.Image, dict]:
    """Return ``(front_pil, aux_pil, meta)``.

    Both images are preprocessed to 256x256 RGB. ``meta`` carries the
    resolved absolute paths AND sha256 digests of the raw source files
    (pre-preprocess) for run-record provenance. Every downstream config
    writer that snapshots ``meta`` therefore auto-captures the image
    identities.
    """
    fp = front_path_for(object_name)
    ap = aux_path_for(object_name)
    front = preprocess_image(Image.open(fp))
    aux = preprocess_image(Image.open(ap))
    return front, aux, {
        "front_path": fp,
        "aux_path": ap,
        "front_sha256": _sha256_file(fp),
        "aux_sha256": _sha256_file(ap),
    }
