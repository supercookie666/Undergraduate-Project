#!/usr/bin/env bash
#SBATCH --job-name=ovod06_fl_medium
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
exec bash ${YOLOE_FRAMEWORK_ROOT}/OVOD/scripts/run_fl_condition.sh 06 medium
