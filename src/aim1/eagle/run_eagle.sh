#!/usr/bin/env bash
# Run from the clone root. --help and --dry-run never start GPU processing.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"
source configs/env.sh
export PYTHONDONTWRITEBYTECODE=1
exec uv run python -m aim1.eagle.launch "$@"
