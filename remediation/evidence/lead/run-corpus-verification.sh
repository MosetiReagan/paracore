#!/usr/bin/env bash
set -euo pipefail

source_dir=$(realpath -e -- "${1:?usage: run-corpus-verification.sh CHECKOUT EMMA_TXT}")
corpus=$(realpath -e -- "${2:?supply the SHA-256-pinned NLTK Emma text}")
pg_bin=${POSTGRES_BIN:-/usr/lib/postgresql/16/bin}
: "${LOCAL_AI_LLAMA_SERVER:?supply the pinned CPU llama-server executable}"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/local-ai-corpus-cert.XXXXXXXX")
cleanup() {
    local status=$?
    "$pg_bin/pg_ctl" -D "$scratch/db" -m immediate -w stop > "$scratch/stop.log" 2>&1 || true
    if (( status != 0 )) && [[ -f $scratch/postgres.log ]]; then
        tail -n 100 "$scratch/postgres.log" >&2
    fi
    rm -rf -- "$scratch"
    exit "$status"
}
trap cleanup EXIT

"$pg_bin/initdb" -D "$scratch/db" -A trust --no-locale -E UTF8 --no-instructions > "$scratch/init.log"
"$pg_bin/pg_ctl" -D "$scratch/db" -o "-h '' -k $scratch -p 55487" -l "$scratch/postgres.log" -w start
for database in standard corpus; do
    "$pg_bin/createdb" -h "$scratch" -p 55487 "$database"
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
os_user=$(id -un)
date -u '+%Y-%m-%dT%H:%M:%SZ'
git -C "$source_dir" rev-parse HEAD
sha256sum "$source_dir/target/debug/local-ai" "$source_dir"/python/local_ai_worker/*.py
DATABASE_URL="postgresql:///standard?host=$scratch&port=55487&user=$os_user" \
    "$source_dir/.venv/bin/python" "$source_dir/tests/e2e/verify_api.py" \
    --binary "$source_dir/target/debug/local-ai" --verify-tls
DATABASE_URL="postgresql:///corpus?host=$scratch&port=55487&user=$os_user" \
    "$source_dir/.venv/bin/python" "$source_dir/remediation/evidence/lead/verify_real_corpus.py" \
    "$source_dir" "$corpus" "$scratch"
"$pg_bin/psql" -h "$scratch" -p 55487 -d corpus -X -v ON_ERROR_STOP=1 \
    -c 'SELECT version,success FROM _sqlx_migrations ORDER BY version' \
    -c 'SELECT action,count(*) FROM audit_log GROUP BY action ORDER BY action' \
    -c 'SELECT state,count(*) FROM source_uploads GROUP BY state'
