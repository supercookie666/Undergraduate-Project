#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../config/paths.example.sh"
: "${SLURM_ACCOUNT:?Set SLURM_ACCOUNT to your own allocation}"
mkdir -p "${PROJECT_ROOT}/logs"
cd "${PROJECT_ROOT}"
exec sbatch --account="${SLURM_ACCOUNT}" "$@"
