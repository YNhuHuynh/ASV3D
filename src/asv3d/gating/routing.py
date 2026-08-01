"""Rank-CSV writer for TAS3D's use of the pipeline's IG-routing hook.

The Wonder3D pipeline (`pipeline_mvdiffusion_image_true_joint_2.py`)
consumes a per-view assignment via a CSV read by ``_load_rank_modes`` and
``_load_aux_viewset_by_binid``. TAS3D synthesises this CSV per call so
that all pipeline invocations (proxy runs + mixed generation) route
through the exact same conditioning mechanism (§1.1 of docs/design.md).

Alphabet:
- ``"y"`` → pipeline mode ``"ctrl"``    (CLIP [E_front,E_front], VAE(front))
- ``"z"`` → pipeline mode ``"auxonly"`` (CLIP [E_aux,E_aux],     VAE(aux))

The composite ``"gate"`` mode is never used by TAS3D.
"""

from __future__ import annotations

import csv
import os


_ALPHABET_TO_MODE = {
    "y": "ctrl",
    "z": "auxonly",
}


def write_rank_csv(f: dict, out_path: str) -> None:
    """Write a 6-row rank CSV encoding the per-view assignment ``f``.

    Parameters
    ----------
    f : dict[int, str]
        Mapping ``view_index -> {"y","z"}`` for views 0..5. Every key in
        0..5 must be present.
    out_path : str
        Where to write the CSV. Overwritten if it exists.

    Notes
    -----
    View 0's assignment is written as-is per the caller, but the pipeline
    hard-forces view 0 to front-VAE (``aux_set.discard(0)`` at
    pipeline_mvdiffusion_image_true_joint_2.py:237) and TAS3D's invariant
    is ``f(0) == "y"``. Callers should always pass ``f[0] == "y"``.

    Schema:
        bin_id, best_mode, best_var, margin_pct, Var_ctrl, Var_auxonly

    - ``best_mode`` in ``{"ctrl","auxonly"}`` (never ``"gate"``).
    - ``best_var = 0.0`` (schema slot, unused for our threshold path).
    - ``margin_pct = 1.0`` — exceeds pipeline default ``ig_margin_thr = 0.0``.
    - ``(Var_ctrl, Var_auxonly)`` — encodes VAE-side choice via the
      inequality ``Var_auxonly < Var_ctrl`` at pipeline line 234:
        - ``"auxonly"`` → ``(1.0, 0.0)`` so aux VAE is picked.
        - ``"ctrl"``    → ``(0.0, 1.0)`` so front VAE is picked.
    """
    if not isinstance(f, dict):
        raise TypeError(f"f must be dict, got {type(f)}")
    missing = [v for v in range(6) if v not in f]
    if missing:
        raise ValueError(f"assignment missing views: {missing}")
    for v, c in f.items():
        if c not in _ALPHABET_TO_MODE:
            raise ValueError(
                f"view {v}: expected 'y' or 'z', got {c!r}. Binary alphabet only."
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)

    with open(out_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["bin_id", "best_mode", "best_var", "margin_pct", "Var_ctrl", "Var_auxonly"]
        )
        for v in range(6):
            mode = _ALPHABET_TO_MODE[f[v]]
            if mode == "auxonly":
                var_ctrl, var_aux = 1.0, 0.0
            else:  # ctrl
                var_ctrl, var_aux = 0.0, 1.0
            writer.writerow([v, mode, 0.0, 1.0, var_ctrl, var_aux])


def read_rank_csv_text(path: str) -> str:
    """Return the raw text of ``path`` (for report / provenance dumps)."""
    with open(path) as fh:
        return fh.read()
