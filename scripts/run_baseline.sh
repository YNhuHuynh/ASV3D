#!/bin/bash
# ASV3D — Baseline (denoising-only adaptation)
# Runs one object end-to-end (training + inference + reconstruction + eval).
#
# Usage:
#   scripts/run_baseline.sh <object>
# or via SLURM array:
#   sbatch --array=0-29%3 scripts/slurm_baseline.sh
#
# Requires env: ASV3D_ROOT, WONDER3D_MODEL_ROOT, IMAGES_ROOT,
#              GSO_GT_MESH_ROOT, GSO_GT_NVS_ROOT, BLENDER_BIN.
set -euo pipefail
OBJ=${1:?"Usage: $0 <object>"}
: "${ASV3D_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${ASV3D_RUNS_ROOT:=$ASV3D_ROOT/runs}"

CFG=$ASV3D_ROOT/configs/${OBJ}_baseline.yaml
[[ -f "$CFG" ]] || { echo "config missing: $CFG"; exit 3; }

OUT=$ASV3D_RUNS_ROOT/${OBJ}/baseline
mkdir -p "$OUT/vis_0"

cd $ASV3D_ROOT/third_party/adaptation_trainer
export OBJ="$OBJ"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

accelerate launch --config_file $ASV3D_ROOT/configs/accelerate_1gpu.yaml \
    trainer_new_B_plus_2.py \
    --config "$CFG" \
    --object_name "$OBJ" \
    save_dir="$OUT/vis" \
    output_dir="$OUT" \
    validation_dataset.root_dir="$OUT/vis_0"

# Reconstruction + evaluation for each checkpoint step
cd "$ASV3D_ROOT"
python scripts/evaluate_baseline.py --object "$OBJ"

echo "[baseline] $OBJ complete → $OUT/baseline_report.json"
