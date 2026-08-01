"""ASV3D path loader.

Load `configs/paths.yaml`, apply `${ENV_VAR:-default}` substitutions and
`~` → asv3d_root expansion, and expose a small typed accessor.

Usage:
    from asv3d.utils.paths import load
    paths = load()  # or load(config="/path/to/paths.yaml")
    print(paths.wonder3d_model_root)

Env-var overrides: any UPPER_SNAKE version of a key is honored, e.g.
`WONDER3D_MODEL_ROOT`, `IMAGES_ROOT`, `BLENDER_BIN`.
"""
from __future__ import annotations
import os, re
from pathlib import Path
from dataclasses import dataclass


ENV_INTERP = re.compile(r"\$\{([A-Z_][A-Z0-9_]*):-([^}]*)\}")


def _repo_root() -> Path:
    # this file is at src/asv3d/utils/paths.py
    return Path(__file__).resolve().parents[3]


def _substitute(val: str, asv3d_root: Path) -> str:
    def _sub(m):
        var, default = m.group(1), m.group(2)
        return os.environ.get(var, default)
    val = ENV_INTERP.sub(_sub, val)
    # bare $VAR expansion (no default)
    val = os.path.expandvars(val)
    # ~ = ASV3D root
    if val.startswith("~"):
        val = str(asv3d_root) + val[1:]
    return val


@dataclass
class Paths:
    asv3d_root: str
    wonder3d_model_root: str
    blender_bin: str
    instant_nsr_pl_dir: str
    images_root: str
    gso_gt_mesh_root: str
    gso_gt_nvs_root: str
    eval_dir: str
    blender_script: str
    pgr3d_evaluator: str
    runs_root: str
    results_root: str
    hf_cache_dir: str


def load(config: str | os.PathLike | None = None) -> Paths:
    import yaml
    root = _repo_root()
    cfg_path = Path(config) if config else (root / "configs" / "paths.yaml")
    raw = yaml.safe_load(open(cfg_path))
    # asv3d_root is treated specially (~ means "root itself")
    asv3d_root_str = raw.get("asv3d_root", "~")
    if asv3d_root_str == "~":
        asv3d_root = root
    else:
        asv3d_root = Path(_substitute(asv3d_root_str, root))
    out = {}
    for k in Paths.__dataclass_fields__:
        v = raw.get(k)
        if v is None:
            out[k] = ""
        elif k == "asv3d_root":
            out[k] = str(asv3d_root)
        else:
            out[k] = _substitute(str(v), asv3d_root)
    return Paths(**out)


if __name__ == "__main__":
    p = load()
    for f in Paths.__dataclass_fields__:
        print(f"{f:<25} = {getattr(p, f)}")
