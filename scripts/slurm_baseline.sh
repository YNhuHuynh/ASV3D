#!/bin/bash
# ASV3D — Baseline (denoising-only adaptation) for one object.
#SBATCH --job-name=asv3d_baseline
#SBATCH --output=runs/logs/base_%A_%a.out
#SBATCH --error=runs/logs/base_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -euo pipefail
: "${ASV3D_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${TASK_LIST_FILE:=$ASV3D_ROOT/scripts/producer_tasklist.txt}"
if [[ $# -ge 1 ]]; then OBJ="$1"; else
    T=${SLURM_ARRAY_TASK_ID:?"pass <object> or set SLURM_ARRAY_TASK_ID"}
    read -r OBJ _ < <(sed -n "$((T+1))p" "$TASK_LIST_FILE")
fi
"$ASV3D_ROOT"/scripts/run_baseline.sh "$OBJ"
