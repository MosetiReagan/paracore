#!/usr/bin/env bash
set -euo pipefail

release=$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")
export LOCAL_AI_PYTHON="${LOCAL_AI_PYTHON:-$release/venv/bin/python}"
export PATH="$release/venv/bin:$PATH"
if [[ -f $release/dashboard/index.html ]]; then
    export LOCAL_AI_DASHBOARD="${LOCAL_AI_DASHBOARD:-$release/dashboard}"
fi
exec "$release/bin/local-ai" "$@"
