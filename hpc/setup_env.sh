#!/usr/bin/env bash
# One-time setup on the cluster login node:  bash hpc/setup_env.sh
# Installs uv (if missing), the evaluation environment and downloads the ESMFold weights.
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/env.sh

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "Installing the environment (uv sync --group eval) ..."
uv sync --group eval

# LSF opens the job's output files before the script runs, so a missing directory fails the job
# rather than being created by it. The .out/.err files themselves are gitignored.
mkdir -p hpc/logs

# Download only: loading the 8 GB model needs more memory than a login node allows. Going through
# weights_dir() fills exactly the directory folding reads.
echo "Downloading the ESMFold weights (about 8 GB, only the first time) ..."
uv run --group eval python - <<'PY'
from protgen.metrics.fold import weights_dir

print("ESMFold weights are in", weights_dir())
PY

echo
echo "Setup done. Score a set of samples on a GPU with either of:"
echo "    bsub < hpc/eval.sh                                       # one set, as a batch job"
echo "    bash hpc/run_eval.sh results/sequences/mock_data.csv     # one set, in a GPU session"
