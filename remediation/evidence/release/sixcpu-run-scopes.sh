#!/usr/bin/env bash
set -euo pipefail
if (( $# != 1 )); then
    printf '%s\n' 'Usage: sixcpu-run-scopes.sh extracted-source-directory' >&2
    exit 2
fi
sixcpu_source=$(realpath -e -- "$1")
cd -- "$sixcpu_source"
sha256sum --check --strict --quiet SOURCE_MANIFEST.sha256
sixcpu_revision=$(<RELEASE)
[[ $sixcpu_revision == 6dcb3a0b74ca27a1877140e5d001f94bdf8ae72d ]]
sixcpu_binary=/home/boxd/sixcpu-build/target/release/local-ai
sixcpu_scope_check=/home/boxd/assert-benchmark-scope.py
mkdir -p scratch sixcpu-results
{
    date -u '+start_utc=%FT%TZ'
    cat RELEASE
    uname -a
    cat /etc/os-release
    lscpu
    free -b
    uv --version
    cargo --version
    .venv/bin/python -c 'import platform,torch; assert torch.version.cuda is None and torch.version.hip is None; print(platform.python_version(),torch.__version__,torch.__config__.show())'
    sha256sum "$sixcpu_binary" SOURCE_MANIFEST.sha256 Cargo.lock uv.lock python/local_ai_worker/*.py
} > sixcpu-results/environment.log

env TMPDIR="$PWD/scratch" systemd-run --user --scope --quiet \
    -p CPUQuota=600% -p MemoryMax=34359738368 -p MemorySwapMax=0 \
    taskset -c 0-5 .venv/bin/python "$sixcpu_scope_check" \
    6 34359738368 .venv/bin/python tests/e2e/benchmark_cli.py \
    --binary "$sixcpu_binary" --revision "$sixcpu_revision" --threads 6 \
    --repeats 3 --with-evaluation --with-inference \
    > sixcpu-results/normal.log

sixcpu_load_unit="local-ai-sixcpu-contention-$$"
sixcpu_ready="$PWD/scratch/sixcpu-load-ready.json"
sixcpu_stop="$PWD/scratch/sixcpu-load-stop"
rm -f -- "$sixcpu_ready" "$sixcpu_stop"
cleanup_load() {
    touch -- "$sixcpu_stop"
    if [[ -n ${sixcpu_load_pid:-} ]]; then
        wait "$sixcpu_load_pid" || true
    fi
}
trap cleanup_load EXIT
systemd-run --user --scope --quiet --unit="$sixcpu_load_unit" \
    -p CPUQuota=600% -p MemoryMax=128M -p MemorySwapMax=0 \
    taskset -c 0-5 .venv/bin/python /home/boxd/sixcpu-contention-load.py \
    --ready-file "$sixcpu_ready" --stop-file "$sixcpu_stop" --seconds 300 \
    > sixcpu-results/contention-load.log 2>&1 &
sixcpu_load_pid=$!
for (( sixcpu_attempt=0; sixcpu_attempt<100; sixcpu_attempt++ )); do
    [[ -s $sixcpu_ready ]] && break
    kill -0 "$sixcpu_load_pid"
    sleep 0.1
done
[[ -s $sixcpu_ready ]]
env TMPDIR="$PWD/scratch" systemd-run --user --scope --quiet \
    -p CPUQuota=600% -p MemoryMax=34359738368 -p MemorySwapMax=0 \
    taskset -c 0-5 .venv/bin/python "$sixcpu_scope_check" \
    6 34359738368 .venv/bin/python tests/e2e/benchmark_cli.py \
    --binary "$sixcpu_binary" --revision "$sixcpu_revision" --threads 6 \
    --repeats 3 --with-evaluation --with-inference \
    > sixcpu-results/contended.log

touch -- "$sixcpu_stop"
wait "$sixcpu_load_pid"
sixcpu_load_pid=
printf '%s\n' 'PASS three normal and three contended six-core/six-thread benchmark repetitions'
