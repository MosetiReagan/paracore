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
command="$LOCAL_AI_BIN_DIR/local-ai"
manager="$LOCAL_AI_BIN_DIR/local-ai-manage"

mkdir -p -- "$LOCAL_AI_BIN_DIR"
printf '%s\n' 'preexisting executable' > "$command"
if "$installer" install --without-dashboard; then
    printf '%s\n' 'The installer accepted an unrelated launcher.' >&2
    exit 1
fi
[[ $(<"$command") == 'preexisting executable' ]]
rm -- "$command"

"$installer" install --without-dashboard
old_release=$(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current")
env -u LOCAL_AI_INSTALL_ROOT -u LOCAL_AI_BIN_DIR "$manager" doctor
"$command" hardware > "$stage/hardware.json"
"$old_release/venv/bin/python" -m json.tool "$stage/hardware.json" >/dev/null
[[ ! -e $old_release/dashboard ]]
[[ ! -e $old_release/venv/bin/pytest ]]
"$installer" install --without-dashboard
[[ $(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current") == "$old_release" ]]

workspace="$LOCAL_AI_INSTALL_ROOT/workspace"
mkdir -- "$workspace"
env -u LOCAL_AI_PYTHON "$command" run create_model --workspace "$workspace" --spec - <<'JSON'
{"output":"models/test","seed":17,"config":{"vocab_size":260,"block_size":16,"d_model":16,"n_heads":2,"n_layers":1,"d_ff":32,"dropout":0.0}}
JSON
[[ -f $workspace/models/test/model.safetensors ]]
printf '%s\n' 'keep this project' > "$workspace/project.txt"

# Exercise numerical work using only the installed worker, including corruption
# rejection and checkpoint replay. This runs natively on every matrix runner.
env -u LOCAL_AI_PYTHON "$old_release/venv/bin/python" \
    "$source/tests/e2e/verify_cli.py" --binary "$command" \
    --python "$old_release/venv/bin/python"

broken="$stage/broken-release"
cp -a -- "$source" "$broken"
printf '%s\n' 'Invalid Cargo lock' > "$broken/Cargo.lock"
if "$broken/scripts/install.sh" install; then
    printf '%s\n' 'The installer accepted an invalid lockfile.' >&2
    exit 1
fi
[[ $(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current") == "$old_release" ]]
[[ -z $(find "$LOCAL_AI_INSTALL_ROOT/releases" -mindepth 1 -maxdepth 1 ! -samefile "$old_release" -print -quit) ]]
"$installer" install
new_release=$(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current")
[[ $new_release != "$old_release" && -f $new_release/dashboard/index.html ]]
"$manager" doctor
env -u LOCAL_AI_INSTALL_ROOT -u LOCAL_AI_BIN_DIR "$manager" rollback
[[ $(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current") == "$old_release" ]]
"$command" hardware >/dev/null
env -u LOCAL_AI_INSTALL_ROOT -u LOCAL_AI_BIN_DIR "$manager" uninstall
[[ ! -e $command && ! -L $command && ! -e $manager && ! -L $manager ]]
[[ ! -e $old_release && ! -e $new_release ]]
[[ $(<"$workspace/project.txt") == 'keep this project' && -f $workspace/models/test/model.safetensors ]]
printf '%s\n' 'PASS native installed CPU workflows, failed upgrade, rollback and data-preserving uninstall'
