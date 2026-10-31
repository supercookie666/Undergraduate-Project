#!/usr/bin/env bash
#SBATCH --job-name=ovod08_fl_owner_extreme
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=48
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
umask 027

RUNNER=${YOLOE_FRAMEWORK_ROOT}/OVOD/scripts/run_fl_owner_extreme.sh
EXPECTED_RUNNER_SHA256=1e9e9630ed243ad356ed2b0d424c1834b19670f4c607f42aaeb3170e82d4d6be
ACTUAL_RUNNER_SHA256="$(sha256sum "${RUNNER}" | awk '{print $1}')"
if [[ "${ACTUAL_RUNNER_SHA256}" != "${EXPECTED_RUNNER_SHA256}" ]]; then
    echo "EXP08 runner SHA256 mismatch: expected=${EXPECTED_RUNNER_SHA256} actual=${ACTUAL_RUNNER_SHA256}" >&2
    exit 2
fi

exec bash "${RUNNER}"
