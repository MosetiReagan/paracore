#!/usr/bin/env bash
set -euo pipefail
if (( $# != 1 )); then
    printf '%s\n' 'Usage: run-contention-scope.sh extracted-release-directory' >&2
    exit 2
fi
release_source=$(realpath -e -- "$1")
cd -- "$release_source"
sha256sum --check --strict --quiet SOURCE_MANIFEST.sha256
release_revision=$(<RELEASE)
release_binary=/home/boxd/remediation-benchmark/target/release/local-ai
release_load_unit="local-ai-contention-$$"
release_ready="$PWD/scratch/contention-ready.json"
release_stop="$PWD/scratch/contention-stop"
mkdir -p scratch benchmark-results
rm -f -- "$release_ready" "$release_stop"
cleanup_load() {
    touch -- "$release_stop"
    if [[ -n ${release_load_pid:-} ]]; then
        wait "$release_load_pid" || true
    fi
}
trap cleanup_load EXIT
systemd-run --user --scope --quiet --unit="$release_load_unit" \
    -p CPUQuota=400% -p MemoryMax=128M -p MemorySwapMax=0 \
    taskset -c 0-3 .venv/bin/python /home/boxd/cpu-contention-load.py \
    --ready-file "$release_ready" --stop-file "$release_stop" --seconds 180 \
    > benchmark-results/contention-load.log 2>&1 &
release_load_pid=$!
for (( release_attempt=0; release_attempt<100; release_attempt++ )); do
    [[ -s $release_ready ]] && break
    kill -0 "$release_load_pid"
    sleep 0.1
done
[[ -s $release_ready ]]
env TMPDIR="$PWD/scratch" systemd-run --user --scope --quiet \
    -p CPUQuota=400% -p MemoryMax=8589934592 -p MemorySwapMax=0 \
    taskset -c 0-3 .venv/bin/python /home/boxd/assert-benchmark-scope.py \
    4 8589934592 .venv/bin/python tests/e2e/benchmark_cli.py \
    --binary "$release_binary" --revision "$release_revision" --threads 4 \
    --repeats 3 --with-evaluation --with-inference \
    > benchmark-results/4cpu-contended-transcript.log 2>&1
touch -- "$release_stop"
wait "$release_load_pid"
release_load_pid=
printf '%s\n' 'PASS repeated four-core benchmark under bounded sibling CPU contention'
