#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    printf '%s\n' 'Usage: scripts/test-install.sh extracted-release-directory' >&2
    exit 2
fi
source=$(realpath -e -- "$1")
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

export LOCAL_AI_INSTALL_ROOT="$stage/install with spaces"
export LOCAL_AI_BIN_DIR="$stage/launchers"
export CARGO_TARGET_DIR="$stage/cargo-target"
installer="$source/scripts/install.sh"
command="$LOCAL_AI_BIN_DIR/paracore"
manager="$LOCAL_AI_BIN_DIR/paracore-manage"
legacy_command="$LOCAL_AI_BIN_DIR/local-ai"
legacy_manager="$LOCAL_AI_BIN_DIR/local-ai-manage"

mkdir -p -- "$LOCAL_AI_BIN_DIR"
printf '%s\n' 'preexisting executable' > "$command"
if "$installer" install --without-dashboard; then
    printf '%s\n' 'The installer accepted an unrelated launcher.' >&2
    exit 1
fi
[[ $(<"$command") == 'preexisting executable' ]]
rm -- "$command"

"$installer" install --without-dashboard
unset LOCAL_AI_INSTALL_ROOT LOCAL_AI_BIN_DIR
export PARACORE_INSTALL_ROOT="$stage/install with spaces"
export PARACORE_BIN_DIR="$stage/launchers"
old_release=$(realpath -e -- "$PARACORE_INSTALL_ROOT/active/current")
env -u PARACORE_INSTALL_ROOT -u PARACORE_BIN_DIR "$manager" doctor
"$command" hardware > "$stage/hardware.json"
"$legacy_command" hardware >/dev/null
env -u PARACORE_INSTALL_ROOT -u PARACORE_BIN_DIR "$legacy_manager" doctor >/dev/null
"$old_release/venv/bin/python" -m json.tool "$stage/hardware.json" >/dev/null
[[ ! -e $old_release/dashboard ]]
[[ ! -e $old_release/venv/bin/pytest ]]
"$installer" install --without-dashboard
[[ $(realpath -e -- "$PARACORE_INSTALL_ROOT/active/current") == "$old_release" ]]

workspace="$PARACORE_INSTALL_ROOT/workspace"
mkdir -- "$workspace"
env -u PARACORE_PYTHON LOCAL_AI_PYTHON="$old_release/venv/bin/python" \
    "$legacy_command" run create_model --workspace "$workspace" --spec - <<'JSON'
{"output":"models/test","seed":17,"config":{"vocab_size":260,"block_size":16,"d_model":16,"n_heads":2,"n_layers":1,"d_ff":32,"dropout":0.0}}
JSON
[[ -f $workspace/models/test/model.safetensors ]]
printf '%s\n' 'keep this project' > "$workspace/project.txt"
for index in {1..24}; do
    printf 'Retained operator dataset record %02d. Preserve every checkpoint and source document.\n' "$index"
done > "$workspace/retained.txt"
env -u PARACORE_PYTHON "$command" run prepare_dataset --workspace "$workspace" --spec - <<'JSON'
{"sources":["retained.txt"],"output":"datasets/retained","vocab_size":260,"block_size":16,"validation_fraction":0.25,"seed":17}
JSON
env -u PARACORE_PYTHON "$command" run train --workspace "$workspace" --spec - <<'JSON'
{"dataset":"datasets/retained","model":"models/test","output":"runs/retained","mode":"full","steps":4,"batch_size":2,"checkpoint_every":2,"seed":17}
JSON
[[ -f $workspace/runs/retained/model/model.safetensors ]]
[[ -f $workspace/runs/retained/checkpoints/step-00000004/manifest.json ]]
(
    cd -- "$workspace"
    find . -type f -print0 | sort -z | xargs -0 sha256sum > "$stage/user-data.sha256"
)
verify_user_data() {
    (cd -- "$workspace"; sha256sum --check --strict --quiet "$stage/user-data.sha256")
}

# Exercise numerical work using only the installed worker, including corruption
# rejection and checkpoint replay. This runs natively on every matrix runner.
env -u PARACORE_PYTHON "$old_release/venv/bin/python" \
    "$source/tests/e2e/verify_cli.py" --binary "$command" \
    --python "$old_release/venv/bin/python"

broken="$stage/broken-release"
cp -a -- "$source" "$broken"
printf '%s\n' 'Invalid Cargo lock' > "$broken/Cargo.lock"
if "$broken/scripts/install.sh" install; then
    printf '%s\n' 'The installer accepted an invalid lockfile.' >&2
    exit 1
fi
[[ $(realpath -e -- "$PARACORE_INSTALL_ROOT/active/current") == "$old_release" ]]
verify_user_data
[[ -z $(find "$PARACORE_INSTALL_ROOT/releases" -mindepth 1 -maxdepth 1 ! -samefile "$old_release" -print -quit) ]]
"$installer" install
new_release=$(realpath -e -- "$PARACORE_INSTALL_ROOT/active/current")
[[ $new_release != "$old_release" && -f $new_release/dashboard/index.html ]]
verify_user_data
"$manager" doctor
# Model a pre-rename release as the previous build. It only contains the old
# executable name and its launcher invokes that name.
mv -- "$old_release/bin/paracore" "$old_release/bin/local-ai"
cat > "$old_release/launch" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
release=$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")
exec "$release/bin/local-ai" "$@"
SH
chmod 0755 -- "$old_release/launch"
env -u PARACORE_INSTALL_ROOT -u PARACORE_BIN_DIR "$manager" rollback
[[ $(realpath -e -- "$PARACORE_INSTALL_ROOT/active/current") == "$old_release" ]]
[[ ! -e $command && ! -L $command && ! -e $manager && ! -L $manager ]]
[[ -L $legacy_command && -L $legacy_manager ]]
verify_user_data
"$legacy_command" hardware >/dev/null
env -u PARACORE_INSTALL_ROOT -u PARACORE_BIN_DIR "$legacy_manager" uninstall
[[ ! -e $command && ! -L $command && ! -e $manager && ! -L $manager ]]
[[ ! -e $legacy_command && ! -L $legacy_command && ! -e $legacy_manager && ! -L $legacy_manager ]]
[[ ! -e $old_release && ! -e $new_release ]]
[[ $(<"$workspace/project.txt") == 'keep this project' && -f $workspace/models/test/model.safetensors ]]
verify_user_data
printf '%s\n' 'PASS native installed CPU workflows, failed upgrade, rollback and data-preserving uninstall'
