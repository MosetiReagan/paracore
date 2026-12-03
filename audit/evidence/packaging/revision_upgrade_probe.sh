#!/usr/bin/env bash
set -euo pipefail
repo=$1
base=$2
directory=$(mktemp -d /home/boxd/.cache/local-ai-independent-audit/u.XXXXXXXX)
mkdir -p "$directory"/{pgsock,tmp,older,newer,cargo/bin,rustup/toolchains}
printf 'work_root=%s\n' "$directory"
old=$(git -C "$repo" rev-parse 8dd268a)
new=$(git -C "$repo" rev-parse 37e31c3)
printf 'old_revision=%s\nnew_revision=%s\n' "$old" "$new"
git -C "$repo" archive "$old" | tar -x -C "$directory/older"
printf '%s\n' "$old" > "$directory/older/RELEASE"
tar -xzf "$base/packages/local-ai-$new.tar.gz" --strip-components=1 -C "$directory/newer"
cp -a "$HOME/.cargo/bin/." "$directory/cargo/bin/"
ln -s "$HOME/.rustup/toolchains/1.100.1-x86_64-unknown-linux-gnu" "$directory/rustup/toolchains/"
ln -s "$base/cache/cargo/registry" "$directory/cargo/registry"
export CARGO_HOME="$directory/cargo" CARGO_BUILD_JOBS=1
export RUSTUP_HOME="$directory/rustup" PATH="$directory/cargo/bin:$PATH"
export CARGO_TARGET_DIR="$directory/target"
export UV_CACHE_DIR="$base/cache/uv"
export UV_PYTHON_INSTALL_DIR="$base/cache/uv-python" TMPDIR="$directory/tmp"
export LOCAL_AI_INSTALL_ROOT="$directory/install" LOCAL_AI_BIN_DIR="$directory/bin"
export PGHOST="$directory/pgsock" PGPORT=55484
export DATABASE_URL="postgresql:///audit_package?host=$PGHOST&port=$PGPORT"
pg=/usr/lib/postgresql/16/bin
service_pid=
pg_started=no
cleanup() {
    if [[ -n $service_pid ]]; then kill -TERM "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true; fi
    if [[ $pg_started == yes ]]; then "$pg/pg_ctl" -D "$directory/pgdata" -m fast stop || true; fi
}
trap cleanup EXIT

rustup set auto-self-update disable
printf '$ older/scripts/install.sh install --without-dashboard\n'
"$directory/older/scripts/install.sh" install --without-dashboard
old_active=$(realpath "$LOCAL_AI_INSTALL_ROOT/active/current")
test "$(cat "$old_active/.complete")" = "$old dashboard=no"

"$pg/initdb" --pgdata="$directory/pgdata" --no-locale --encoding=UTF8 --auth-local=trust --auth-host=reject >/dev/null
"$pg/pg_ctl" -D "$directory/pgdata" -l "$directory/postgres.log" -o "-h '' -k '$PGHOST' -p $PGPORT" start
pg_started=yes
"$pg/createdb" audit_package

(
    umask 077
    openssl rand -hex 32 > "$directory/token"
)
mkdir -m 700 "$directory/workspace"
cat > "$directory/verify.py" <<'PY'
import hashlib, json, pathlib, sys, time, urllib.error, urllib.request
root = pathlib.Path(sys.argv[1])
base = "http://127.0.0.1:18045/"
token = (root / "token").read_text().strip()
step = sys.argv[2]
def req(route, method="GET", data=None, expected=200, contenttype=None, auth=True):
    headers = {"Authorization": f"Bearer {token}"} if auth else {}
    if contenttype:
        headers["Content-Type"] = contenttype
    response = urllib.request.urlopen(urllib.request.Request(base + route, method=method, data=data, headers=headers), timeout=3)
    assert response.status == expected, (route, response.status)
    return response.read()
def get(route):
    return json.loads(req(route))
if step == "health":
    for _ in range(100):
        try:
            print("health:", req("healthz", auth=False).decode())
            break
        except (urllib.error.URLError, urllib.error.HTTPError):
            time.sleep(0.1)
    else:
        raise SystemExit("Installed API did not become healthy")
elif step == "dashboard":
    assert b'<div id="root">' in req("", auth=False), "missing built React dashboard"
    print("installed dashboard served by upgraded executable")
elif step == "write":
    project = json.loads(req("api/v1/projects", "POST", b'{"name":"Revision upgrade audit"}',
                            expected=201, contenttype="application/json"))
    (root/"project.json").write_text(json.dumps(project))
    path = f'api/v1/projects/{project["id"]}/sources/kept.txt'
    result = req(path, "PUT", b'Revision upgrade data fixture.\n', expected=201,
                 contenttype="application/octet-stream")
    print("persisted initial project and source", project["id"], result.decode())
else:
    project = json.loads((root/"project.json").read_text())
    assert any(entry["id"] == project["id"] and entry["name"] == project["name"] for entry in get("api/v1/projects"))
    artifact = root/"workspace"/"projects"/project["id"]/"sources"/"kept.txt"
    assert artifact.read_bytes() == b'Revision upgrade data fixture.\n'
    print("persisted PostgreSQL project and source checksum", project["id"], hashlib.sha256(artifact.read_bytes()).hexdigest())
    if step == "new":
        assert get(f'api/v1/projects/{project["id"]}/deployments') == []
PY
api_check() {
    python3 "$directory/verify.py" "$directory" "$1"
}
start_api() {
    local phase=$1
    printf '$ local-ai serve --workspace %q --token-file [private] --bind 127.0.0.1:18045\n' "$directory/workspace"
    "$LOCAL_AI_BIN_DIR/local-ai" serve --workspace "$directory/workspace" --token-file "$directory/token" --bind 127.0.0.1:18045 > "$directory/api-$phase.log" 2>&1 &
    service_pid=$!
}
stop_api() {
    kill -TERM "$service_pid"
    wait "$service_pid"
    service_pid=
}
migrations() {
    "$pg/psql" -At -d audit_package -c 'select version from _sqlx_migrations order by version' | paste -sd,
}

start_api old
api_check health
api_check write
stop_api
test "$(migrations)" = 1,2
"$pg/pg_dump" -Fc audit_package > "$directory/pre-upgrade.dump"
printf 'pre_upgrade_migrations=%s\n' "$(migrations)"
printf '$ newer/scripts/install.sh install\n'
"$directory/newer/scripts/install.sh" install
new_active=$(realpath "$LOCAL_AI_INSTALL_ROOT/active/current")
test "$new_active" != "$old_active"
test "$(cat "$new_active/.complete")" = "$new dashboard=yes"

start_api new
api_check health
api_check dashboard
api_check new
stop_api
test "$(migrations)" = 1,2,3
printf 'post_upgrade_migrations=%s\n' "$(migrations)"

printf '$ local-ai-manage rollback\n'
"$LOCAL_AI_BIN_DIR/local-ai-manage" rollback
test "$(realpath "$LOCAL_AI_INSTALL_ROOT/active/current")" = "$old_active"
start_api rollback-current-db
for _ in {1..30}; do
    if ! kill -0 "$service_pid" 2>/dev/null; then break; fi
    sleep .1
done
if kill -0 "$service_pid" 2>/dev/null; then
    api_check health
    api_check old
    stop_api
else
    if wait "$service_pid"; then
        printf 'Unexpected clean exit on older database API\n' >&2
        exit 1
    fi
    service_pid=
    cat "$directory/api-rollback-current-db.log"
    grep -Ei 'migration.*(missing|previously applied)' "$directory/api-rollback-current-db.log"
fi

"$pg/dropdb" audit_package
"$pg/createdb" audit_package
"$pg/pg_restore" -e -d audit_package "$directory/pre-upgrade.dump"
test "$(migrations)" = 1,2
start_api restored
api_check health
api_check old
stop_api
printf '$ local-ai-manage uninstall\n'
"$LOCAL_AI_BIN_DIR/local-ai-manage" uninstall
test ! -e "$LOCAL_AI_BIN_DIR/local-ai"
test ! -L "$LOCAL_AI_BIN_DIR/local-ai"
test ! -d "$new_active"
test ! -d "$old_active"
grep -qxF 'Revision upgrade data fixture.' "$directory"/workspace/projects/*/sources/kept.txt
test "$(migrations)" = 1,2
printf 'PASS independently built cross-revision migration, activation, rollback with database restoration, and persistent workspace/database on uninstall\n'
