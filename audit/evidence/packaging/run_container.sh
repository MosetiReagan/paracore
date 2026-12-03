#!/usr/bin/env bash
set -euo pipefail
repo=/home/boxd/local_ai
evidence=$repo/audit/evidence/packaging
scratch=$(cat "$evidence/scratch-location.txt")
key=$1
image=$2
shift 2
docker run --rm --cpus=2 --cpu-shares=128 \
 --mount "type=bind,source=$scratch/${key},target=/scratch" \
 --mount "type=bind,source=$scratch/cache,target=/cache" \
 --mount "type=bind,source=$scratch/packages,target=/packages,readonly" \
 --mount "type=bind,source=$evidence/container_install_probe_v2.sh,target=/probe.sh,readonly" \
 --mount "type=bind,source=$HOME/.cargo/bin,target=/tools/rust-bin,readonly" \
 --mount "type=bind,source=$HOME/.rustup/toolchains/1.100.1-x86_64-unknown-linux-gnu,target=/tools/pinned-rust,readonly" \
 --mount "type=bind,source=$(dirname "$(dirname "$(command -v node)")"),target=/tools/node,readonly" \
 --mount "type=bind,source=$(dirname "$(command -v uv)"),target=/tools/uv,readonly" \
 "$@" "${image}" bash /probe.sh
