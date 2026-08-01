"""Preflight routing-fix assertions.

Verifies that the stage-1 and stage-2 rank CSVs the pipeline WILL load
match the intended routing.csv EXACTLY (bin ids, best_mode per bin,
sha256). Fails LOUDLY before any GPU-heavy step runs.

Usage:
    python scripts/preflight_stage_csvs.py --object <obj>

Exit code: 0 on pass, non-zero on any assertion failure.
"""
from __future__ import annotations
import os
import argparse, csv, hashlib, sys
from pathlib import Path

TAS3D = Path(os.environ.get("ASV3D_ROOT", str(Path(__file__).resolve().parents[1])))
LEGACY_UNC = TAS3D / "third_party/adaptation_trainer/uncertainty"
# The soft-weighted trainer resolves its rank CSVs relative to its own file
# location (/trainers/), NOT /third_party/adaptation_trainer/. If this tree is
# missing, the trainer silently falls through to the shared adaptation-trainer CSVs which
# have the routing bug. Assert both trees.
TRAINERS_UNC = TAS3D / "trainers/uncertainty"


def sha256(p: Path) -> str:
    if not p.is_file(): return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def modes(csv_path: Path) -> dict[int, str]:
    """Mirror pipeline._load_rank_rows: keep lowest-best_var row per bin_id."""
    if not csv_path.is_file(): return {}
    rows = list(csv.DictReader(open(csv_path)))
    m = {}
    for r in rows:
        v = int(r["bin_id"]); bv = float(r["best_var"])
        if v not in m or bv < float(m[v]["best_var"]): m[v] = r
    return {v: r["best_mode"].strip().lower() for v, r in m.items()}


def resolve(p: Path) -> Path:
    """Resolve to the concrete file the symlink chain points at."""
    return p.resolve() if p.is_symlink() else p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True)
    args = ap.parse_args()

    intended = TAS3D / "runs" / args.object / "routing.csv"
    if not intended.is_file():
        print(f"[preflight] FAIL: intended {intended} missing"); return 2
    intended_modes = modes(intended)
    intended_sha = sha256(intended)

    # Trainer fallback chain resolves to _selected first (highest priority).
    # Assert BOTH the adaptation_trainer tree (used by hard-contrastive trainer) AND
    # the trainers/ tree (used by the soft weighted trainer) — either broken
    # would silently re-introduce the routing bug for its respective mode.
    stage1_path_legacy   = LEGACY_UNC   / "proxy_ranks_dir_noisevar_selected"        / f"rank_{args.object}.csv"
    stage2_path_legacy   = LEGACY_UNC   / "proxy_ranks_dir_noisevar_stage2_selected" / f"rank_{args.object}.csv"
    stage1_path_trainers = TRAINERS_UNC / "proxy_ranks_dir_noisevar_selected"        / f"rank_{args.object}.csv"
    stage2_path_trainers = TRAINERS_UNC / "proxy_ranks_dir_noisevar_stage2_selected" / f"rank_{args.object}.csv"

    # Stage 2 targets routing_stage2.csv (Var_gate column added so
    # the trainer's stage2 parser doesn't KeyError). Bin_id+best_mode still
    # match zs_norm exactly.
    intended_s2 = TAS3D / "runs" / args.object / "routing_stage2.csv"
    intended_s2_sha = sha256(intended_s2)

    for tag, p, expected_target, expected_sha in (
        ("stage1[legacy]",   stage1_path_legacy,   intended.resolve(),    intended_sha),
        ("stage2[legacy]",   stage2_path_legacy,   intended_s2.resolve(), intended_s2_sha),
        ("stage1[trainers]", stage1_path_trainers, intended.resolve(),    intended_sha),
        ("stage2[trainers]", stage2_path_trainers, intended_s2.resolve(), intended_s2_sha),
    ):
        if not p.is_file():
            print(f"[preflight] FAIL: {tag} CSV missing: {p}"); return 3
        actual_target = resolve(p)
        if actual_target != expected_target:
            print(f"[preflight] FAIL: {tag} symlink target mismatch");
            print(f"           got: {actual_target}");
            print(f"      expected: {expected_target}"); return 4
        actual_sha = sha256(p)
        if actual_sha != expected_sha:
            print(f"[preflight] FAIL: {tag} sha256 mismatch");
            print(f"           got: {actual_sha}");
            print(f"      expected: {expected_sha}"); return 5
        actual_modes = modes(p)
        if actual_modes != intended_modes:
            print(f"[preflight] FAIL: {tag} mode-per-bin mismatch (vs zs_norm)");
            print(f"           got: {actual_modes}");
            print(f"      expected: {intended_modes}"); return 6
        if intended_modes.get(0) != "ctrl":
            print(f"[preflight] FAIL: bin 0 not ctrl (got {intended_modes.get(0)})"); return 7

    print(f"[preflight] {args.object}: stage1 + stage2 both match zs_norm  "
          f"sha256={intended_sha[:12]}  pattern={list(intended_modes.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
