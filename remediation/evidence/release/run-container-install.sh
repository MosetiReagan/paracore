#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
    printf '%s\n' 'Usage: run-container-install.sh matrix-scratch key image' >&2
    exit 2
fi
release_scratch=$(realpath -e -- "$1")
release_key=$2
release_image=$3
release_probe=$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")/container-install-probe.sh
mkdir -p -- "$release_scratch/$release_key"
release_cache=$(cat "$release_scratch/cache-path")
docker run --rm --cpus=2 --cpu-shares=128 \
    --mount "type=bind,source=$release_scratch/$release_key,target=/scratch" \
    --mount "type=bind,source=$release_cache,target=/cache" \
    --mount "type=bind,source=$release_scratch/packages,target=/packages,readonly" \
    --mount "type=bind,source=$release_probe,target=/probe.sh,readonly" \
    --mount "type=bind,source=/home/boxd/.cargo/bin,target=/tools/rust-bin,readonly" \
    --mount "type=bind,source=/home/boxd/.rustup/toolchains/1.100.1-x86_64-unknown-linux-gnu,target=/tools/pinned-rust,readonly" \
    --mount "type=bind,source=$(dirname "$(dirname "$(command -v node)")"),target=/tools/node,readonly" \
    --mount "type=bind,source=$(dirname "$(command -v uv)"),target=/tools/uv,readonly" \
    "$release_image" bash /probe.sh
