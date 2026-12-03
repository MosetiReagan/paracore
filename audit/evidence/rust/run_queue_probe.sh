#!/usr/bin/env bash
set -euo pipefail
binary=$1
source_tree=$2
scratch=$(mktemp -d "$3/pg-XXXXXX")
pg=/usr/lib/postgresql/16/bin
export TMPDIR="$scratch"
trap 'if [[ -f "$scratch/db/postmaster.pid" ]]; then "$pg/pg_ctl" -D "$scratch/db" -m immediate -w stop; fi' EXIT
set -x
"$pg/initdb" -D "$scratch/db" -A trust --no-instructions
"$pg/pg_ctl" -D "$scratch/db" -l "$scratch/server.log" -o "-h '' -k '$scratch' -p 54987" -w start
"$pg/createdb" -h "$scratch" -p 54987 localai_audit
DATABASE_URL="postgresql:///localai_audit?host=$scratch&port=54987&user=$(id -un)" LOCAL_AI_AUDIT_SENTINEL=dummy OMP_NUM_THREADS=1 "$source_tree/.venv/bin/python" audit/evidence/rust/check_queue_transition.py "$binary" "$source_tree"
