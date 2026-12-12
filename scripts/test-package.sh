#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    printf '%s\n' 'Usage: scripts/test-package.sh clean-repository' >&2
    exit 2
fi
source=$(realpath -e -- "$1")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
git clone --quiet --local --no-hardlinks -- "$source" "$scratch/source"
revision=$(git -C "$source" rev-parse HEAD)
git -C "$scratch/source" checkout --quiet --detach "$revision"
package="paracore-$revision"
repo="$scratch/source"

# Ignored operator files must never enter an archive.
mkdir -p -- "$repo/workspace" "$repo/.venv"
printf '%s\n' 'private operator data' > "$repo/workspace/keep.txt"
printf '%s\n' 'not a release credential' > "$repo/.env"
printf '%s\n' 'not a source file' > "$repo/.venv/marker"
for mask in 022 077 000; do
    (umask "$mask"; "$repo/scripts/package.sh" "$scratch/$mask")
    (cd -- "$scratch/$mask"; sha256sum --check -- "$package.tar.gz.sha256")
done
cmp -- "$scratch/022/$package.tar.gz" "$scratch/077/$package.tar.gz"
cmp -- "$scratch/022/$package.tar.gz" "$scratch/000/$package.tar.gz"
cmp -- "$scratch/022/$package.tar.gz.sha256" "$scratch/077/$package.tar.gz.sha256"
# User Git/archive configuration must not leak audit evidence, strip executable
# bits or otherwise change the emitted source archive.
git -C "$repo" config tar.umask 0177
printf '%s\n' '/audit -export-ignore' '/remediation -export-ignore' > "$repo/.git/info/attributes"
(umask 077; TAR_OPTIONS=--mode=000 GZIP=-9 "$repo/scripts/package.sh" "$scratch/configured")
cmp -- "$scratch/022/$package.tar.gz" "$scratch/configured/$package.tar.gz"
printf '%s\n' 'Cargo.lock export-ignore' >> "$repo/.git/info/attributes"
if "$repo/scripts/package.sh" "$scratch/incomplete"; then
    printf '%s\n' 'An archive omitting required source was released.' >&2
    exit 1
fi
printf '%s\n' '/audit -export-ignore' '/remediation -export-ignore' > "$repo/.git/info/attributes"
mkdir -- "$scratch/extracted"
(umask 077; tar --same-permissions -xzf "$scratch/022/$package.tar.gz" -C "$scratch/extracted")
extracted="$scratch/extracted/$package"
(cd -- "$extracted"; sha256sum --check --quiet SOURCE_MANIFEST.sha256)
[[ $(<"$extracted/RELEASE") == "$revision" ]]
[[ $(stat -c '%a' -- "$extracted") == 755 ]]
[[ $(stat -c '%a' -- "$extracted/Cargo.toml") == 644 ]]
[[ $(stat -c '%a' -- "$extracted/RELEASE") == 644 ]]
[[ $(stat -c '%a' -- "$extracted/scripts/install.sh") == 755 ]]
for required in Cargo.toml Cargo.lock rust-toolchain.toml pyproject.toml uv.lock \
    README.md LICENSE crates/paracore/src/main.rs python/local_ai_worker/__main__.py \
    dashboard/package-lock.json scripts/test-install.sh; do
    [[ -f $extracted/$required ]]
done
[[ ! -e $extracted/audit && ! -e $extracted/remediation && ! -e $extracted/.git ]]
[[ ! -e $extracted/workspace && ! -e $extracted/.env && ! -e $extracted/.venv ]]
tar -tzf "$scratch/022/$package.tar.gz" > "$scratch/actual"
git -C "$repo" archive --prefix="$package/" "$revision" -- \
    ':(exclude)audit' ':(exclude)remediation' | tar -tf - > "$scratch/expected"
printf '%s\n' "$package/RELEASE" "$package/SOURCE_MANIFEST.sha256" >> "$scratch/expected"
sort "$scratch/actual" > "$scratch/actual.sorted"
sort "$scratch/expected" > "$scratch/expected.sorted"
cmp -- "$scratch/actual.sorted" "$scratch/expected.sorted"
tar --numeric-owner -tvzf "$scratch/022/$package.tar.gz" | \
    awk '$2 != "0/0" { exit 1 }'

# Byte modification must be caught by the extracted manifest.
printf '%s\n' 'altered' >> "$extracted/README.md"
if (cd -- "$extracted"; sha256sum --check --quiet SOURCE_MANIFEST.sha256 2>/dev/null); then
    printf '%s\n' 'Modified source passed manifest verification.' >&2
    exit 1
fi
printf '%s\n' 'uncommitted change' >> "$repo/README.md"
if "$repo/scripts/package.sh" "$scratch/dirty"; then
    printf '%s\n' 'Dirty tracked source was packaged.' >&2
    exit 1
fi
git -C "$repo" restore README.md

# A mistakenly committed credential, model or escaping symlink must fail closed.
git -C "$repo" config user.name 'Packaging regression'
git -C "$repo" config user.email 'packaging-regression@localhost'
for fixture in .env model.safetensors escape; do
    if [[ $fixture == escape ]]; then
        ln -s /etc/passwd "$repo/escape"
    elif [[ $fixture == model.safetensors ]]; then
        printf '%s\n' 'model artifact fixture' > "$repo/$fixture"
    fi
    git -C "$repo" add -f -- "$fixture"
    git -C "$repo" commit --quiet -m 'Deliberately unsafe packaging fixture'
    if "$repo/scripts/package.sh" "$scratch/rejected-$fixture"; then
        printf 'Unsafe tracked source was packaged: %s\n' "$fixture" >&2
        exit 1
    fi
    git -C "$repo" reset --hard --quiet "$revision"
done
printf '%s\n' 'PASS identical archives across 022/077/000 and local archive overrides, exact source inventory, modes, checksums, tamper detection and unsafe-input rejection'
