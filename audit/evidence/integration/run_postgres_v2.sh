#!/usr/bin/env bash
set -euo pipefail
set -x
root=/home/boxd/.cache/local-ai-independent-audit
source_dir="$root/source"
pg=/usr/lib/postgresql/16/bin
private=$(mktemp -d "$root/postgres.XXXXXXXX")
trap '"$pg/pg_ctl" -D "$private/db" -m fast -w stop || true' EXIT
"$pg/initdb" -D "$private/db" -A trust --no-instructions
"$pg/pg_ctl" -D "$private/db" -o "-h '' -k $private -p 55481" -l "$private/postgres.log" -w start
for db in standard corpus; do
  "$pg/createdb" -h "$private" -p 55481 "$db"
done
cd "$source_dir"
export OMP_NUM_THREADS=1
DATABASE_URL="postgresql:///standard?host=$private&port=55481&user=$(id -un)" .venv/bin/python tests/e2e/verify_api.py --binary target/debug/local-ai --verify-tls
DATABASE_URL="postgresql:///corpus?host=$private&port=55481&user=$(id -un)" .venv/bin/python /home/boxd/local_ai/audit/evidence/integration/verify_real_v2.py "$source_dir" "$root/data/austen-emma.txt" "$private"
"$pg/psql" -h "$private" -p 55481 -d corpus -X -c 'SELECT version,success FROM _sqlx_migrations ORDER BY version' -c 'SELECT action,count(*) FROM audit_log GROUP BY action ORDER BY action'
