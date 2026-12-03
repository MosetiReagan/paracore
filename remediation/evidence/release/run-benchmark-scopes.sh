#!/usr/bin/env bash
set -euxo pipefail
if (( $# != 1 )); then
    printf '%s\n' 'Usage: run-benchmark-scopes.sh extracted-release-directory' >&2
    exit 2
fi
release_source=$(realpath -e -- "$1")
cd -- "$release_source"
sha256sum --check --strict --quiet SOURCE_MANIFEST.sha256
release_revision=$(<RELEASE)
export PATH="/home/boxd/.cargo/bin:$PATH"
uv sync --locked --python 3.12
cargo build --locked --release -j 6 --target-dir /home/boxd/remediation-benchmark/target
mkdir -p scratch benchmark-results
release_binary=/home/boxd/remediation-benchmark/target/release/local-ai
release_scope_check=/home/boxd/assert-benchmark-scope.py
{
    date -u '+start_utc=%FT%TZ'
    uname -a
    cat /etc/os-release
    lscpu
    free -b
    uptime
    uv --version
    cargo --version
    .venv/bin/python -c 'import platform,torch; print(platform.platform(), platform.python_version(), torch.__version__, torch.__config__.show())'
    sha256sum "$release_binary" SOURCE_MANIFEST.sha256 uv.lock Cargo.lock
} > benchmark-results/environment.log
for release_tier in 4 8; do
    if [[ $release_tier == 4 ]]; then
        release_memory=8589934592
        release_affinity=0-3
        release_threads=(4)
    else
        release_memory=17179869184
        release_affinity=0-7
        release_threads=(4 8)
    fi
    env TMPDIR="$PWD/scratch" systemd-run --user --scope --quiet \
        -p "CPUQuota=$((release_tier * 100))%" -p "MemoryMax=$release_memory" -p MemorySwapMax=0 \
        taskset -c "$release_affinity" .venv/bin/python "$release_scope_check" \
        "$release_tier" "$release_memory" .venv/bin/python tests/e2e/benchmark_cli.py \
        --binary "$release_binary" --revision "$release_revision" --threads "${release_threads[@]}" \
        --repeats 3 --with-evaluation --with-inference \
        > "benchmark-results/${release_tier}cpu-transcript.log"
done
printf '%s\n' 'PASS benchmark scopes with verified live kernel CPU/memory/swap controls'
