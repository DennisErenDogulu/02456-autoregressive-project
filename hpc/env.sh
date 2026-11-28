# Sourced by the other scripts in hpc/; not run directly.

# Optional modules to load, e.g. EVAL_MODULES="python3/3.12.4". Usually none: uv installs Python
# and the torch wheels ship their own CUDA libraries.
EVAL_MODULES="${EVAL_MODULES:-}"

# Queue, walltime, cores and memory are the #BSUB lines in each job script: LSF reads them before
# any shell runs, so they cannot use variables. Torch is the CUDA 12.6 build (see pyproject.toml),
# which runs on every Nvidia queue.

for module_name in $EVAL_MODULES; do
    module load "$module_name"
done

export PATH="$HOME/.local/bin:$PATH"  # where the uv installer puts uv

# Keep the big caches (ESMFold weights ~8 GB, uv's wheel cache) out of the home quota: under
# $BLACKHOLE on the DTU HPC, otherwise .cache/ in the repository. HF_HOME and UV_CACHE_DIR override.
# fold.py chooses the weights directory the same way from Python; UV_CACHE_DIR has no such
# fallback, so uv outside these scripts needs `source hpc/env.sh`.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"  # -P: resolve symlinks
# `set -u` in the sourcing scripts would abort on a bare $BLACKHOLE.
if [ -d "${BLACKHOLE:-}" ]; then
    CACHE_ROOT="$BLACKHOLE"
else
    CACHE_ROOT="$REPO_DIR/.cache"
    # A job that did not inherit the login shell's environment is the usual reason $BLACKHOLE is missing.
    if [ "$(uname -s)" = "Linux" ]; then
        echo "note: \$BLACKHOLE is not set, so the caches go to $CACHE_ROOT instead" >&2
    fi
fi
export HF_HOME="${HF_HOME:-$CACHE_ROOT/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$CACHE_ROOT/uv}"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"

# Stops transformers re-downloading a converted copy of the ESMFold .bin weights on every run; see
# `weights_dir` in src/protgen/metrics/fold.py.
export DISABLE_SAFETENSORS_CONVERSION="${DISABLE_SAFETENSORS_CONVERSION:-1}"

# Hardlink instead of copying wheels from the cache into .venv (the copy would add ~9 GB). Needs the
# cache and the repository on one filesystem; pyproject.toml asks for copies for laptop checkouts.
if [ "$(uname -s)" != "Linux" ]; then
    :
elif [ "$(df -P "$UV_CACHE_DIR" | awk 'NR==2 {print $1}')" \
     = "$(df -P "$REPO_DIR"    | awk 'NR==2 {print $1}')" ]; then
    export UV_LINK_MODE="${UV_LINK_MODE:-hardlink}"
else
    echo "note: $UV_CACHE_DIR and $REPO_DIR are on different filesystems, so .venv will be a" >&2
    echo "      full copy of the cache (~9 GB extra). Clone under $CACHE_ROOT to avoid it, or" >&2
    echo "      run 'uv cache clean' once the environment is installed." >&2
fi
