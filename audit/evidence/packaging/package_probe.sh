#!/usr/bin/env bash
set -euo pipefail
repo=$1
scratch=$2
revision=$(git -C "$repo" rev-parse HEAD)
git clone --quiet --local --no-hardlinks "$repo" "$scratch/repository"
git -C "$scratch/repository" checkout --quiet --detach "$revision"
git -C "$scratch/repository" status --porcelain=v1
"$scratch/repository/scripts/package.sh" "$scratch/packages"
"$scratch/repository/scripts/package.sh" "$scratch/repeat"
p="local-ai-$revision.tar.gz"
cmp "$scratch/packages/$p" "$scratch/repeat/$p"
cmp "$repo/dist/$p" "$scratch/packages/$p"
diff -r "$scratch/packages" "$scratch/repeat"
(cd "$scratch/packages" && sha256sum --check -- "$p.sha256")
tar -xOf "$scratch/packages/$p" "local-ai-$revision/RELEASE"
tar -tzf "$scratch/packages/$p" | tee "$scratch/archive-entries.txt"
git -C "$repo" ls-tree -r --name-only "$revision" | sort > "$scratch/expected.txt"
tar tf "$scratch/packages/$p" | sed -e '/\/$/d' -e "s|^local-ai-$revision/||" -e '/^RELEASE$/d' | sort > "$scratch/actual.txt"
cmp "$scratch/expected.txt" "$scratch/actual.txt"
! grep -E '(^|/)(\.git/|\.env$|audit/|target/|node_modules/|\.venv/)' "$scratch/actual.txt"
shellcheck "$scratch/repository"/scripts/{install,local-ai-launch,package,test-install}.sh
printf 'PASS byte-identical package, all tracked files, checksum, existing release parity, and shellcheck\n'
