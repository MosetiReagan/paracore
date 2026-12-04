#!/usr/bin/env bash
set -euo pipefail
release_log=$(mktemp)
trap 'rm -f -- "$release_log"' EXIT
release_scope_status=0
# Keep the observer alive when systemd handles the allocating child's OOM.
systemd-run --user --scope --quiet -p MemoryMax=64M -p MemorySwapMax=0 -p OOMPolicy=continue bash -s > "$release_log" 2>&1 <<'PROBE' || release_scope_status=$?
set -u
release_control=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
release_control="/sys/fs/cgroup$release_control"
cat "$release_control/memory.max" "$release_control/memory.swap.max"
python3 -c 'block = bytearray(128 * 1024 * 1024); print(len(block))'
release_status=$?
printf 'allocation_exit_status=%s\n' "$release_status"
cat "$release_control/memory.events"
[[ $release_status == 137 ]]
awk '$1 == "oom_kill" { if ($2 < 1) exit 1; found=1 } END { if (!found) exit 1 }' "$release_control/memory.events"
PROBE
cat "$release_log"
printf 'scope_exit_status=%s\n' "$release_scope_status"
awk '/allocation_exit_status=137/ { killed=1 } $1 == "oom_kill" && $2 >= 1 { counted=1 } END { exit !(killed && counted) }' "$release_log"
printf '%s\n' 'PASS live cgroup memory enforcement: 128MiB allocation killed under 64MiB cap with no swap'
