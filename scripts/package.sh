#!/usr/bin/env bash
set -euo pipefail

root=$(dirname -- "$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")")
output_dir=${1:-"$root/dist"}
if (( $# > 1 )); then
    printf '%s\n' 'Usage: scripts/package.sh [output-directory]' >&2
    exit 2
fi
if [[ -n $(git -C "$root" status --porcelain) ]]; then
    printf '%s\n' 'Commit source changes before packaging a release.' >&2
    exit 1
fi
revision=$(git -C "$root" rev-parse HEAD)
timestamp=$(git -C "$root" show -s --format=%ct "$revision")
package="local-ai-$revision"
mkdir -p -- "$output_dir"
output_dir=$(realpath -e -- "$output_dir")
stage=$(mktemp -d -- "$output_dir/.package.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT

git -C "$root" archive --prefix="$package/" "$revision" | tar -x -C "$stage"
printf '%s\n' "$revision" > "$stage/$package/RELEASE"
tar --format=gnu --sort=name --mtime="@$timestamp" --owner=0 --group=0 --numeric-owner \
    -C "$stage" -cf - "$package" | gzip -n > "$stage/$package.tar.gz"
(
    cd -- "$stage"
    sha256sum "$package.tar.gz" > "$package.tar.gz.sha256"
)
mv -- "$stage/$package.tar.gz" "$stage/$package.tar.gz.sha256" "$output_dir/"
printf '%s\n' "$output_dir/$package.tar.gz"
