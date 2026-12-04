#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cfg_sweep
#BSUB -n 4
#BSUB -gpu "num=1:mode=shared:j_exclusive=yes"
#BSUB -W 0:20
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o hpc/logs/cfg_sweep.%J.out
#BSUB -e hpc/logs/cfg_sweep.%J.err

# run from voltash: bash hpc/cfg_sweep.sh --out-dir results/cfg_sweep/my_run
set -euo pipefail
CFG_SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$CFG_SCRIPT_ROOT/pyproject.toml" ]]; then
  cd "$CFG_SCRIPT_ROOT"
else
  cd "${LS_SUBCWD:?Submit from the repository root}"
fi
if [[ "$(hostname)" == hpclogin* ]]; then
  echo "Enter voltash before running this experiment." >&2
  exit 1
fi
source hpc/env.sh

uv run --no-sync python eval/cfg_sweep.py \
  --out-dir results/cfg_sweep/full_HU_seed42_cuda "$@"
