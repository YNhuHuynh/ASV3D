#!/bin/bash
# ASV3D — Optimised (denoising + hard contrastive, λ=0.2) for one object.
# End-to-end wrapper: preflight → training → reconstruction → evaluation.
#
# Usage:
#   scripts/run_optimised.sh <object>
#
# Env: ASV3D_ROOT, WONDER3D_MODEL_ROOT, IMAGES_ROOT, GSO_GT_MESH_ROOT,
#      GSO_GT_NVS_ROOT, BLENDER_BIN.
set -euo pipefail
OBJ=${1:?"Usage: $0 <object>"}
: "${ASV3D_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${ASV3D_RUNS_ROOT:=$ASV3D_ROOT/runs}"

CFG=$ASV3D_ROOT/configs/${OBJ}_optimised.yaml
[[ -f "$CFG" ]] || { echo "config missing: $CFG"; exit 3; }
OUT=$ASV3D_RUNS_ROOT/${OBJ}/optimised
mkdir -p "$OUT/vis_0"

python3 "$ASV3D_ROOT"/scripts/preflight_stage_csvs.py --object "$OBJ"

ANCHOR=$ASV3D_RUNS_ROOT/${OBJ}/baseline/vis_0
if [[ -d "$ANCHOR" ]]; then
    for V in front front_right right back left front_left; do
        ln -sf "$ANCHOR/rgb_000_${V}.png"     "$OUT/vis_0/rgb_000_${V}.png"
        ln -sf "$ANCHOR/normals_000_${V}.png" "$OUT/vis_0/normals_000_${V}.png"
    done
fi

cd "$ASV3D_ROOT"/third_party/adaptation_trainer
export OBJ="$OBJ"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
accelerate launch --config_file "$ASV3D_ROOT"/configs/accelerate_1gpu.yaml \
    trainer_new_B_plus_2.py \
    --config "$CFG" \
    --object_name "$OBJ" \
    save_dir="$OUT/vis" \
    output_dir="$OUT" \
    validation_dataset.root_dir="$OUT/vis_0"

cd "$ASV3D_ROOT"
python scripts/evaluate_optimised.py --object "$OBJ"
echo "[optimised] $OBJ complete → $OUT/"
