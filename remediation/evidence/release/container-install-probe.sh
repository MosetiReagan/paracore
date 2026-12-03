#!/usr/bin/env bash
set -euxo pipefail
cat /etc/os-release
uname -m
getconf LONG_BIT
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    build-essential ca-certificates curl git libssl-dev openssl pkg-config util-linux
if ! getent passwd 1000 >/dev/null; then
    useradd --uid 1000 --home-dir /scratch/home --shell /bin/bash release-test
fi
release_user=$(getent passwd 1000 | cut -d: -f1)
usermod --home /scratch/home "$release_user"
mkdir -p /scratch/{home,run,rustup/toolchains,tmp,cargo/bin}
cp -a /tools/rust-bin/. /scratch/cargo/bin/
ln -s /cache/cargo/registry /scratch/cargo/registry
ln -s /tools/pinned-rust /scratch/rustup/toolchains/1.100.1-x86_64-unknown-linux-gnu
chown -R 1000:1000 /scratch
export PATH="/scratch/cargo/bin:/tools/node/bin:/tools/uv:$PATH"
export TMPDIR=/scratch/tmp
export RUSTUP_HOME=/scratch/rustup
export CARGO_HOME=/scratch/cargo
export CARGO_BUILD_JOBS=2
export UV_CACHE_DIR=/cache/uv
export UV_PYTHON_INSTALL_DIR=/cache/uv-python
cp /packages/*.tar.gz /packages/*.sha256 /scratch/run/
chown -R 1000:1000 /scratch/run
cd /scratch/run
sha256sum --check -- *.sha256
runuser -u "$release_user" -- env PATH="$PATH" TMPDIR="$TMPDIR" \
    RUSTUP_HOME="$RUSTUP_HOME" CARGO_HOME="$CARGO_HOME" CARGO_BUILD_JOBS="$CARGO_BUILD_JOBS" \
    UV_CACHE_DIR="$UV_CACHE_DIR" UV_PYTHON_INSTALL_DIR="$UV_PYTHON_INSTALL_DIR" bash -exs <<'NATIVE'
    rustup set auto-self-update disable
    cd /scratch/run
    tar -xzf ./*.tar.gz
    release_source=$(find . -mindepth 1 -maxdepth 1 -type d -name "local-ai-*" -print -quit)
    cd "$release_source"
    sha256sum --check --strict --quiet SOURCE_MANIFEST.sha256
    ./scripts/test-install.sh "$PWD"
NATIVE
printf '%s\n' 'PASS native x86 distro install, numerical workflows, failed upgrade, rollback and data-preserving uninstall'
