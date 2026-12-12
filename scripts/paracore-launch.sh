#!/usr/bin/env bash
set -euo pipefail

release=$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")
export PARACORE_PYTHON="${PARACORE_PYTHON:-${LOCAL_AI_PYTHON:-$release/venv/bin/python}}"
export PATH="$release/venv/bin:$PATH"
if [[ -f $release/dashboard/index.html ]]; then
    export PARACORE_DASHBOARD="${PARACORE_DASHBOARD:-${LOCAL_AI_DASHBOARD:-$release/dashboard}}"
fi
exec "$release/bin/paracore" "$@"
