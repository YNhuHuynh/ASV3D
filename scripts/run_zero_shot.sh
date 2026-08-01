#!/bin/bash
# ASV3D — Zero-shot inference (frozen model, consistency-gated per-view routing).
# No adaptation is performed; runs multi-view inference + reconstruction + evaluation.
#
# Usage:
#   scripts/run_zero_shot.sh <object>
#
# Env: ASV3D_ROOT, WONDER3D_MODEL_ROOT, IMAGES_ROOT, GSO_GT_MESH_ROOT,
#      GSO_GT_NVS_ROOT, BLENDER_BIN.
set -euo pipefail
OBJ=${1:?"Usage: $0 <object>"}
: "${ASV3D_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${ASV3D_RUNS_ROOT:=$ASV3D_ROOT/runs}"

CFG=$ASV3D_ROOT/configs/${OBJ}_zero_shot.yaml
[[ -f "$CFG" ]] || { echo "config missing: $CFG"; exit 3; }
OUT=$ASV3D_RUNS_ROOT/${OBJ}/zero_shot
mkdir -p "$OUT/vis_0"

cd "$ASV3D_ROOT"/third_party/adaptation_trainer
export OBJ="$OBJ"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
accelerate launch --config_file "$ASV3D_ROOT"/configs/accelerate_1gpu.yaml \
    test_mvdiffusion_seq_add_joint.py \
    --config "$CFG" \
    save_dir="$OUT/vis_0" \
    validation_dataset.root_dir="$OUT/vis_0"

cd "$ASV3D_ROOT"
python scripts/evaluate_baseline.py --object "$OBJ" --step 0
echo "[zero_shot] $OBJ complete → $OUT/"
