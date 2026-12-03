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
"$manager" doctor
"$command" hardware > "$stage/hardware.json"
"$old_release/venv/bin/python" -m json.tool "$stage/hardware.json" >/dev/null
[[ ! -e $old_release/dashboard ]]
[[ ! -e $old_release/venv/bin/pytest ]]
"$installer" install --without-dashboard
[[ $(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current") == "$old_release" ]]

workspace="$LOCAL_AI_INSTALL_ROOT/workspace"
mkdir -- "$workspace"
printf '%s\n' 'keep this project' > "$workspace/project.txt"
"$installer" install
new_release=$(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current")
[[ $new_release != "$old_release" && -f $new_release/dashboard/index.html ]]
"$manager" doctor
"$manager" rollback
[[ $(realpath -e -- "$LOCAL_AI_INSTALL_ROOT/active/current") == "$old_release" ]]
"$command" hardware >/dev/null
"$manager" uninstall
[[ ! -e $command && ! -L $command && ! -e $manager && ! -L $manager ]]
[[ ! -e $old_release && ! -e $new_release ]]
[[ $(<"$workspace/project.txt") == 'keep this project' ]]
