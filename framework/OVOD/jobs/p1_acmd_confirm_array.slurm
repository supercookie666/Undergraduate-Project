#!/usr/bin/env bash
#SBATCH --job-name=p1_acmd_confirm
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --time=2-00:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
umask 027

readonly RUNNER=${YOLOE_FRAMEWORK_ROOT}/OVOD/scripts/run_p1_acmd_confirm.sh
[[ -s "${RUNNER}" ]] || { echo "Missing P1 runner: ${RUNNER}" >&2; exit 1; }
exec bash "${RUNNER}" "${SLURM_ARRAY_TASK_ID}"
