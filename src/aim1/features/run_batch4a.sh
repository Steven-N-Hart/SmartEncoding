#!/usr/bin/env bash
# Run one encoder-cohort pair: extract, audit and pack.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"
source configs/env.sh
export PYTHONDONTWRITEBYTECODE=1
export UV_NO_SYNC=1
exec uv run python -m aim1.features.run_batch4a "$@"
