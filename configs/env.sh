# Environment of the pipeline. Set D, the data root, then source this file from the root of the
# repository before each command and in each job script:
#
#   export D=/path/to/data
#   source configs/env.sh
#
# Slides, labels, model weights, caches and every output are below $D. Nothing large is written to
# the repository.

: "${D:?Set D to the data root before sourcing configs/env.sh}"
export W="$D/aim1"

# The code of this repository, without installing it.
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

# `uv run` must not replace the editable Trident install (README, "Environment").
export UV_NO_SYNC=1

# Model weights and tool caches.
export HF_HOME="${HF_HOME:-$D/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$D/cache/torch}"
export TRIDENT_HOME="${TRIDENT_HOME:-$D/cache/trident}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$D/cache/matplotlib}"
export TMPDIR="${TMPDIR:-$D/tmp}"

# The R packages of the statistics scripts (scripts/install_r_packages.R, configs/r_lock.tsv).
export R_LIBS="$D/envs/aim1_r/lib"

mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
