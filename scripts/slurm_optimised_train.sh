#!/bin/bash
# ASV3D — Optimised adaptation trainer (denoising + hard contrastive, λ = 0.2).
# Runs the K = 5 gradient-tail contrastive/denoising loop for one object.
#
# Usage:
#   sbatch --array=0-<N-1> scripts/slurm_optimised_train.sh
#   scripts/slurm_optimised_train.sh <object>
#
# Env: ASV3D_ROOT, WONDER3D_MODEL_ROOT, IMAGES_ROOT.
# SLURM arrays read <object> from scripts/producer_tasklist.txt.
#
#SBATCH --job-name=asv3d_optimised
#SBATCH --output=runs/logs/opt_%A_%a.out
#SBATCH --error=runs/logs/opt_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
: "${ASV3D_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${ASV3D_RUNS_ROOT:=$ASV3D_ROOT/runs}"
: "${TASK_LIST_FILE:=$ASV3D_ROOT/scripts/producer_tasklist.txt}"

if [[ $# -ge 1 ]]; then
    OBJ="$1"
else
    T=${SLURM_ARRAY_TASK_ID:?"pass <object> or set SLURM_ARRAY_TASK_ID"}
    LINE_NO=$((T + 1))
    read -r OBJ    < <(sed -n "${LINE_NO}p" "$TASK_LIST_FILE")
fi
[[ -n "$OBJ" ]] || { echo "[optimised] no object resolved"; exit 5; }

CFG=$ASV3D_ROOT/configs/${OBJ}_optimised.yaml
[[ -f "$CFG" ]] || { echo "[optimised] MISSING $CFG"; exit 3; }
OUT=$ASV3D_RUNS_ROOT/${OBJ}/optimised
mkdir -p "$OUT/vis_0" runs/logs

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

[[ -d "$OUT/unet-30" ]]                              || { echo "unet-30 missing";  exit 21; }
[[ -f "$OUT/vis_finetune/30/rgb_000_front.png" ]]    || { echo "vis_finetune/30 missing"; exit 22; }
touch "$OUT/.optimised_done"
echo "[optimised] $OBJ complete → $OUT/"
