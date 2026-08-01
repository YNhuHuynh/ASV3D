#!/bin/bash
# ASV3D — 3D reconstruction (NeuS) + metrics for one object.
# Runs against a completed Baseline or Optimised output.
#
# Usage:
#   sbatch --array=0-<N-1> scripts/slurm_reconstruct_evaluate.sh
#   scripts/slurm_reconstruct_evaluate.sh <object> <method>    # method ∈ {baseline, optimised, zero_shot}
#
# Env: ASV3D_ROOT, BLENDER_BIN, GSO_GT_MESH_ROOT, GSO_GT_NVS_ROOT.
# SLURM arrays read (object, method) pairs from the same producer_tasklist.txt.
#
#SBATCH --job-name=asv3d_evaluate
#SBATCH --output=runs/logs/eval_%A_%a.out
#SBATCH --error=runs/logs/eval_%A_%a.err
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail
: "${ASV3D_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${TASK_LIST_FILE:=$ASV3D_ROOT/scripts/producer_tasklist.txt}"

if [[ $# -ge 2 ]]; then
    OBJ="$1"; METHOD="$2"
else
    T=${SLURM_ARRAY_TASK_ID:?"pass <object> <method> or set SLURM_ARRAY_TASK_ID"}
    LINE_NO=$((T + 1))
    read -r OBJ  < <(sed -n "${LINE_NO}p" "$TASK_LIST_FILE")
    METHOD=${2:-optimised}
fi

case "$METHOD" in
    baseline)  SCRIPT=evaluate_baseline.py  ;;
    optimised) SCRIPT=evaluate_optimised.py ;;
    zero_shot) SCRIPT=evaluate_optimised.py; ARGS_EXTRA="--setting optimised" ;;   # zero-shot reuses the optimised evaluator with step-0 output
    *) echo "[eval] unknown method: $METHOD (want baseline / optimised / zero_shot)"; exit 6 ;;
esac

cd "$ASV3D_ROOT"
mkdir -p runs/logs
python3 scripts/$SCRIPT --object "$OBJ" ${ARGS_EXTRA:-}
echo "[eval] $OBJ ($METHOD) complete"
