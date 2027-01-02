#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# #1785: `backend:<name>` installs the paths that packages/quickpack/qpk-paths.tsv lists in the fetched commit.
# The list compiled into qpk, which `qpk add` writes under `files:`, may be older than that commit.
# No network, no build and no GPU. Every case runs, also after a failure.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-$repo_root/zig-out/bin/qpk}
[ -x "$qpk" ] || { echo "Missing executable $qpk" >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/qpk-backend-list.XXXXXX")
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

table=packages/quickpack/qpk-paths.tsv
source_repo=$work/source
mkdir -p "$source_repo"
git -C "$source_repo" init -q -b main

commit_all() {
  git -C "$source_repo" add -A
  git -C "$source_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m "$1"
  git -C "$source_repo" rev-parse HEAD
}

# Small stand-ins for every path that this qpk has in its compiled list.
while IFS=$'\t' read -r section rel; do
  case "$section" in metal_files | cuda_files) ;; *) continue ;; esac
  if [ -d "$repo_root/$rel" ]; then
    mkdir -p "$source_repo/$rel"
    echo 'pub const ok = true;' > "$source_repo/$rel/mod.zig"
  else
    mkdir -p "$source_repo/$(dirname "$rel")"
    printf '// %s\n' "$rel" > "$source_repo/$rel"
  fi
done < "$repo_root/$table"
echo '.{}' > "$source_repo/build.zig.zon"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$source_repo/LICENSE"
for name in quickmetal quickcuda; do
  printf 'package:\n  name: %s\n  version: 0.1.0\n  kind: backend\n  license: MIT\n' "$name" \
    > "$source_repo/packages/backends/$name/quickpack.yaml"
done
no_table=$(commit_all "the layout of the compiled list, without a table")

# The backends move, and only the table of the new commit names their new folders.
mkdir -p "$(dirname "$source_repo/$table")"
grep -E '^(metal|cuda)_files' "$repo_root/$table" | sed 's|packages/backends/|packages/|' > "$source_repo/$table"
for name in quickmetal quickcuda; do
  git -C "$source_repo" mv "packages/backends/$name" "packages/$name"
done
moved=$(commit_all "moved backends")

# Commits up to qpk 0.7.2 have the table in scripts/.
old_table=scripts/qpk-paths.tsv
mkdir -p "$source_repo/scripts"
git -C "$source_repo" mv "$table" "$old_table"
moved_old_table=$(commit_all "the same list in its former place")

# Broken tables. Every path that the compiled list needs is there, so only the table can be the reason.
broken_commit() {
  git -C "$source_repo" checkout -q --detach "$no_table"
  mkdir -p "$(dirname "$source_repo/$table")"
  printf 'cuda_files\t%s\n' "$@" > "$source_repo/$table"
  commit_all "$*"
}
backend_dir=packages/backends/quickcuda
core_dir=packages/quicksilver-core
no_build_file=$(broken_commit build.zig.zon "$backend_dir" "$core_dir")
no_zon_file=$(broken_commit build.zig "$backend_dir" "$core_dir")
no_backend=$(broken_commit build.zig build.zig.zon packages/backends/quickmetal "$core_dir")
unsafe_path=$(broken_commit ../x build.zig build.zig.zon "$backend_dir" "$core_dir")
bad_row=$(broken_commit build.zig build.zig.zon "$backend_dir" "$core_dir"$'\ncuda_files packages/quickgroup-common')

export HOME=$work/home QUICKPACK_HOME=$work/qpk QPK_NO_MODIFY_PATH=1 QPK_GITHUB_API_URL=off
mkdir -p "$HOME" "$QUICKPACK_HOME"
export GIT_ALLOW_PROTOCOL=file GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0="url.file://$source_repo.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/quicksilver-ai/quicksilver.git"
export GIT_CONFIG_KEY_1="url.file://$source_repo.insteadOf"
export GIT_CONFIG_VALUE_1="https://github.com/fixture/copy.git"

cat > "$work/cuda-device.yaml" <<'YAML'
schema_version: 1
device_id: nvidia-rtx-3090
vendor: nvidia
os: linux
arch: x86_64
gpu_family: sm86
endpoints: [cuda, cpu]
YAML

new_project() {
  mkdir "$work/$1"
  cd "$work/$1"
  printf 'package:\n  name: app\n  version: 0.1.0\n  license: Apache-2.0\n' > quickpack.yaml
}

use_cuda() { export QPK_DEVICE=$work/cuda-device.yaml; }

install_cuda() {
  use_cuda
  "$qpk" lock --endpoint cuda
  "$qpk" install --no-build --endpoint cuda
}

# Expects a refusal of commit $1 with a message that names the table and the reason $2.
refuse_cuda() {
  use_cuda
  if "$qpk" add "backend:cuda@$1" --endpoint cuda > log 2>&1; then
    echo "a broken table was accepted" >&2
    return 1
  fi
  cat log
  local line
  line=$(grep -F "$table" log)
  [[ "$line" == *"$2"* ]]
  test ! -e .quickpack/backends/quickcuda
}

moved_cuda() {
  new_project moved-cuda
  use_cuda
  "$qpk" add "backend:cuda@$moved" --endpoint cuda
  install_cuda
  test -f .quickpack/backends/quickcuda/packages/quickcuda/quickpack.yaml
  test -f .quickpack/backends/quickcuda/build.zig
  test ! -e .quickpack/backends/quickcuda/packages/quickmetal
  "$qpk" verify --endpoint cuda
}

former_table() {
  new_project former-table
  use_cuda
  "$qpk" add "backend:cuda@$moved_old_table" --endpoint cuda
  install_cuda
  test -f .quickpack/backends/quickcuda/packages/quickcuda/quickpack.yaml
  test ! -e .quickpack/backends/quickcuda/packages/quickmetal
  test ! -e ".quickpack/backends/quickcuda/$old_table"
  "$qpk" verify --endpoint cuda
}

moved_metal() {
  new_project moved-metal
  export QPK_DEVICE=apple-m4
  "$qpk" add "backend:metal@$moved" --endpoint metal
  "$qpk" lock --endpoint metal
  "$qpk" install --no-build --endpoint metal
  test -f .quickpack/backends/quickmetal/packages/quickmetal/quickpack.yaml
  test ! -e .quickpack/backends/quickmetal/packages/quickcuda
  "$qpk" verify --endpoint metal
}

second_machine() {
  new_project one
  use_cuda
  "$qpk" add "backend:cuda@$moved" --endpoint cuda
  install_cuda
  new_project two
  cp "$work/one/quickpack.yaml" "$work/one/quickpack.lock" .
  export QUICKPACK_HOME=$work/qpk-two
  mkdir "$QUICKPACK_HOME"
  "$qpk" install --no-build --endpoint cuda
  cmp "$work/one/quickpack.lock" quickpack.lock
  diff -r "$work/one/.quickpack/backends/quickcuda" .quickpack/backends/quickcuda
}

# The project has the compiled list and one path of the user from an older commit.
old_project() {
  new_project old-project
  use_cuda
  "$qpk" add "backend:cuda@$no_table" --endpoint cuda
  awk -v from="$no_table" -v to="$moved" \
    '{ sub(from, to); print } /packages\/backends\/quickcuda/ { sub(/packages\/backends\/quickcuda/, "docs"); print }' \
    quickpack.yaml > next.yaml
  mv next.yaml quickpack.yaml
  grep -q "$moved" quickpack.yaml
  grep -q '^ *- .*docs' quickpack.yaml
  install_cuda > log 2>&1 || { cat log; return 1; }
  test -d .quickpack/backends/quickcuda/packages/quickcuda
  grep -q "'docs' under files: is not installed" log
  if grep -q "'packages/backends/quickcuda' under files:" log; then
    echo "qpk names a path that the user did not add" >&2
    return 1
  fi
}

no_table_in_commit() {
  new_project no-table
  use_cuda
  "$qpk" add "backend:cuda@$no_table" --endpoint cuda
  install_cuda
  test -f .quickpack/backends/quickcuda/packages/backends/quickcuda/quickpack.yaml
  test ! -e .quickpack/backends/quickcuda/packages/backends/quickmetal
}

# The same commit from another repository: its table says nothing about the files: of the user.
other_repository() {
  new_project other-repository
  use_cuda
  cat >> quickpack.yaml <<YAML
backends:
  quickcuda:
    source: github
    repo: fixture/copy
    rev: "$moved"
    files: [build.zig, scripts]
    entrypoints:
      cuda:
        library: "zig-out/lib/libquickcuda{ext}"
        symbol: qs_backend_plugin_init_v3
YAML
  install_cuda
  test -d .quickpack/backends/quickcuda/scripts
  test ! -e .quickpack/backends/quickcuda/packages
}

without_build_file() { new_project no-build-file; refuse_cuda "$no_build_file" "'build.zig'"; }
without_zon_file() { new_project no-zon-file; refuse_cuda "$no_zon_file" "'build.zig.zon'"; }
without_backend() { new_project no-backend; refuse_cuda "$no_backend" "'quickcuda'"; }
with_unsafe_path() { new_project unsafe-path; refuse_cuda "$unsafe_path" "'../x'"; }
with_bad_row() { new_project bad-row; refuse_cuda "$bad_row" "is not valid"; }

failed=0
check() {
  local rc=0
  # `set -e` has no effect in a command after `if` or before `||`, so the status is read on its own line.
  set +e
  (set -e; "$1") > "$work/$1.log" 2>&1
  rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    echo "PASS $1: $2"
  else
    failed=$((failed + 1))
    echo "FAIL $1: $2"
    sed 's/^/  | /' "$work/$1.log"
  fi
}

check moved_cuda "backend:cuda takes the folder that the commit lists"
check former_table "backend:cuda finds the list of an older commit in scripts/"
check moved_metal "backend:metal@<commit> takes the folder that the commit lists"
check second_machine "a second machine installs the same files from the lock"
check old_project "an old list in quickpack.yaml does not matter, and a path of the user gets a note"
check without_build_file "a list without build.zig is refused"
check without_zon_file "a list without build.zig.zon is refused"
check without_backend "a list without the folder of the backend itself is refused"
check with_unsafe_path "a list with an unsafe path is refused"
check with_bad_row "a malformed list is refused"
check no_table_in_commit "a commit without the table installs the paths under files:"
check other_repository "another repository installs the paths under files:"

[ "$failed" -eq 0 ] || { echo "$failed cases failed" >&2; exit 1; }
