#!/usr/bin/env bash
# Run an audit command and retain its exact arguments, combined output and status.
set -u
destination=$1
shift
if [[ -e "$destination" ]]; then
    echo "Refusing to overwrite $destination" >&2
    exit 2
fi
{
    printf '$'
    printf ' %q' "$@"
    printf '\nworking_directory=%s\nstart_utc=%s\n' "$PWD" "$(date -u +%FT%TZ)"
    "$@"
    status=$?
    printf '\nexit_code=%s\nend_utc=%s\n' "$status" "$(date -u +%FT%TZ)"
    exit "$status"
} > "$destination" 2>&1
