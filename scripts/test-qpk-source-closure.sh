#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# #1784: quickdevice installs from source at one commit of this repository, without a package tag:
# 1. `qpk add` takes the package and its neighbours, and keeps the folders of the repository.
# 2. The installed files are enough to build the library and the command.
# 3. A second machine installs the same files from the lock, and the lock does not change.
# 4. qpk builds the library.
# 5. A later commit brings its own list of neighbours; one that leaves out the package is refused.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-$repo_root/zig-out/bin/qpk}
[ -x "$qpk" ] || { echo "Missing executable $qpk" >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/qpk-source-closure.XXXXXX")
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

# A repository whose one commit holds the tracked files as they are now, with uncommitted edits.
source_repo=$work/source
mkdir "$source_repo"
while IFS= read -r -d '' rel; do
  [ -f "$repo_root/$rel" ] || continue
  mkdir -p "$source_repo/$(dirname "$rel")"
  cp -p "$repo_root/$rel" "$source_repo/$rel"
done < <(git -C "$repo_root" ls-files -z -- packages LICENSE THIRD-PARTY-MLX.txt quickpack.yaml)
git -C "$source_repo" init -q -b main
git -C "$source_repo" add -A
git -C "$source_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m tested
commit=$(git -C "$source_repo" rev-parse HEAD)

export ZIG_GLOBAL_CACHE_DIR=${ZIG_GLOBAL_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/zig}
export QPK_NO_MODIFY_PATH=1 QPK_GITHUB_API_URL=off
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.file://$source_repo.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/quicksilver-ai/quicksilver.git"

use_machine() {
  export HOME=$work/$1/home QUICKPACK_HOME=$work/$1/qpk
  mkdir -p "$HOME" "$QUICKPACK_HOME" "$work/$1/app"
  cd "$work/$1/app"
}

use_machine one
printf 'package:\n  name: app\n  version: 0.1.0\n  license: Apache-2.0\n' > quickpack.yaml
"$qpk" add --no-install --kind lib "github:quicksilver-ai/quicksilver//packages/quickdevice@$commit"
"$qpk" lock
"$qpk" install --no-build
tree=.quickpack/libs/quickdevice
for dir in quickdevice fsopen qsenv qsgate qsyaml; do
  [ -f "$tree/packages/$dir/build.zig" ] || { echo "FAIL: $tree/packages/$dir is missing" >&2; exit 1; }
done
if [ -e "$tree/packages/quickpack" ]; then
  echo "FAIL: a package that quickdevice does not need was installed" >&2
  exit 1
fi
echo "PASS 1: quickdevice and its neighbours come from one commit"

cp -R "$tree" "$work/build"
chmod -R u+w "$work/build"
(cd "$work/build/packages/quickdevice" && ZIG_LOCAL_CACHE_DIR="$work/zig-cache" zig build shared cli -Doptimize=ReleaseFast)
"$work/build/packages/quickdevice/zig-out/bin/quickdevice" --version
echo "PASS 2: the installed files build the library and the command"

use_machine two
cp "$work/one/app/quickpack.yaml" "$work/one/app/quickpack.lock" .
"$qpk" install --no-build
cmp "$work/one/app/quickpack.lock" quickpack.lock
diff -r "$work/one/app/$tree" "$tree"
echo "PASS 3: a second machine installs the same files from the lock"

"$qpk" approve quickdevice
"$qpk" install --allow-builds
library=$(find "$tree/packages/quickdevice/zig-out/lib" -name 'libquickdevice.*' | head -n 1)
[ -n "$library" ] || { echo "FAIL: qpk built no library" >&2; exit 1; }
"$qpk" verify
# A build sets build_mode in the lock. The source that the lock pins must stay the same.
pins() { grep -E '^ *(- )?(commit|sha256|source_sha256|prepared_sha256|adapter):' "$1"; }
pins "$work/one/app/quickpack.lock" > "$work/pins-before"
pins quickpack.lock > "$work/pins-after"
grep -q 'monorepo_closure' "$work/pins-before"
grep -q 'prepared_sha256' "$work/pins-before"
diff "$work/pins-before" "$work/pins-after"
echo "PASS 4: qpk builds the library, and the lock pins the same source"

# A later commit needs one more package and has lost one of the old paths. The project still has the
# list of the first commit in quickpack.yaml; the list in the new commit counts. The table lies in scripts/,
# as in the commits up to qpk 0.7.2. test-qpk-backend-list.sh has its current place.
mkdir "$source_repo/scripts"
{
  printf 'section_of_a_newer_qpk\tpackages/unknown\n'
  for path in LICENSE packages/fsopen packages/qsenv packages/qsgate packages/qslifecycle packages/qsyaml packages/quickdevice; do
    printf 'quickdevice_files\t%s\n' "$path"
  done
} > "$source_repo/scripts/qpk-paths.tsv"
rm "$source_repo/THIRD-PARTY-MLX.txt"
git -C "$source_repo" add -A
git -C "$source_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m later
later=$(git -C "$source_repo" rev-parse HEAD)
use_machine three
# The user adds the path "docs" to files:.
awk -v from="$commit" -v to="$later" '{ sub(from, to); print } /THIRD-PARTY-MLX.txt/ { sub(/THIRD-PARTY-MLX.txt/, "docs"); print }' \
  "$work/one/app/quickpack.yaml" > quickpack.yaml
grep -q "$later" quickpack.yaml
grep -q 'THIRD-PARTY-MLX.txt' quickpack.yaml
grep -q '^ *- .*docs' quickpack.yaml
"$qpk" lock 2>&1 | tee log
grep -q "'docs' under files: is not installed" log
if grep -q "'THIRD-PARTY-MLX.txt' under files:" log; then
  echo "FAIL: qpk names a path that the user did not add" >&2
  exit 1
fi
"$qpk" install --no-build
[ -f "$tree/packages/qslifecycle/build.zig" ] || { echo "FAIL: the list of the new commit was not used" >&2; exit 1; }
"$qpk" verify
echo "PASS 5: a later commit brings its own list"

printf 'quickdevice_files\tpackages/fsopen\n' > "$source_repo/scripts/qpk-paths.tsv"
git -C "$source_repo" add -A
git -C "$source_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m broken
broken=$(git -C "$source_repo" rev-parse HEAD)
sed "s/$later/$broken/" quickpack.yaml > next.yaml
mv next.yaml quickpack.yaml
if "$qpk" lock > log 2>&1; then
  echo "FAIL: a list without the package itself was accepted" >&2
  exit 1
fi
grep -q "does not list 'packages/quickdevice'" log
echo "PASS 6: a list without the package itself is refused"
