#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# The license check on every file of this repository, and `qpk publish --check` on the real source of each of its
# packages that can be published (#2011). quickpack has a source archive with its libraries. qpk packs the others
# itself and takes their libraries from the commit (#1291).
# test-qpk-release-dry-run.sh uses a small stand-in for quickpack, which hides a finding in a real file.
#
# Usage: scripts/test-qpk-own-archives.sh
# Packs the last commit. Needs zig-out/bin/qpk, Zig, and the network.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

[[ $# -eq 0 ]] || { echo "usage: scripts/test-qpk-own-archives.sh" >&2; exit 2; }
qpk="$root/zig-out/bin/qpk"
[[ -x "$qpk" ]] || { echo "test-qpk-own-archives: missing executable qpk: $qpk" >&2; exit 1; }
slug_url=https://github.com/quicksilver-ai/quicksilver.git
work=$(mktemp -d "${TMPDIR:-/tmp}/test-qpk-own-archives.XXXXXX")
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

fail() {
  echo "FAIL: $1" >&2
  exit 1
}

# copy <name> <repository>: its last commit without tags, because the check also tries the tag of the release.
copy() {
  git clone -q --no-tags "$2" "$work/$1"
  git -C "$work/$1" remote set-url origin "$slug_url"
}

# field <manifest> <name>: a field of its `package:` section, or nothing
field() {
  awk -v key="$2:" '/^[^ #]/ {section = $1} section == "package:" && $1 == key {print $2; exit}' "$1"
}

# check <package> <copy> <folder>: the output goes to $work/<package>-<copy>.txt, the exit code to the .rc beside it
check() {
  local package="$1" repo="$work/$2" folder="$3" dir="$work/$1-$2" archive args=(--package "$1") rc=0
  # qpk finds a package by its name only under packages/.
  [[ "$folder" == packages/* ]] || args=(--folder "$folder")
  if [[ "$package" == quickpack ]]; then
    archive="$dir/$package-$(field "$repo/$folder/quickpack.yaml" version)-source.tar.gz"
    mkdir -p "$dir"
    "$repo/scripts/qpk-source-archive.sh" "$archive" >"$dir.txt" 2>&1 || { echo 1 >"$dir.rc"; return; }
    args+=(--source-archive "$archive")
  fi
  (cd "$repo" && "$qpk" publish --check "${args[@]}") >"$dir.txt" 2>&1 || rc=$?
  echo "$rc" >"$dir.rc"
}

copy real "$root"
(cd "$work/real" && "$qpk" licenses) || fail "a file of this repository is not clean for qpk licenses. If it only quotes a license line, write the line in two parts, as MARKER_ASCII in packages/quickpack/src/license.zig"
echo "PASS: qpk licenses accepts every file of this repository"

# The same commit, without the tokenizer code that quicktok takes from another repository.
copy bare "$work/real"
bash "$work/real/scripts/quicktok/prepare-publish.sh" "$qpk" >"$work/adapter.txt" 2>&1 || {
  cat "$work/adapter.txt" >&2
  fail "cannot install the tokenizer code"
}

packages=()
folders=()
tags=()
while IFS= read -r path; do
  manifest="$work/real/$path"
  [[ "$(field "$manifest" publish)" != false ]] || continue
  name=$(field "$manifest" name)
  prefix=$(field "$manifest" tag_prefix)
  packages+=("$name")
  folders+=("${path%/quickpack.yaml}")
  tags+=("${prefix:-$name}-v$(field "$manifest" version)")
done < <(git -C "$work/real" ls-files '*/quickpack.yaml')
[[ " ${packages[*]} " == *" quickpack "* && " ${packages[*]} " == *" quickserve "* ]] || fail "the list of packages is not complete: ${packages[*]}"

# Four at a time, because most of them start a build.
export -f check field
export qpk work
# shellcheck disable=SC2016 # the inner bash expands them
{
  for i in "${!packages[@]}"; do echo "${packages[$i]} real ${folders[$i]}"; done
  echo "quickserve bare packages/quickserve"
} | xargs -P 4 -L 1 bash -euo pipefail -c 'check "$1" "$2" "$3"' check

refused=()
for i in "${!packages[@]}"; do
  package="${packages[$i]}"
  out="$work/$package-real.txt"
  if [[ "$(cat "$work/$package-real.rc")" -eq 0 ]] && grep -Fq "ok ${tags[$i]}" "$out"; then
    echo "PASS: qpk publish --check accepts the source of $package (${tags[$i]})"
  else
    cat "$out" >&2
    refused+=("$package")
  fi
done
[[ ${#refused[@]} -eq 0 ]] || fail "qpk publish --check refuses the source of: ${refused[*]}"

out="$work/quickserve-bare.txt"
[[ "$(cat "$work/quickserve-bare.rc")" -ne 0 ]] || fail "quickserve passed without the tokenizer code"
grep -Fq "that is about 'quicktok', in '" "$out" || { cat "$out" >&2; fail "the message does not name the package whose code is missing"; }
if grep -Fq "'zig build' failed" "$out"; then fail "missing code looks like a failed build"; fi
echo "PASS: code that quicktok takes from elsewhere and that is not installed stops the check before the build"
echo "test-qpk-own-archives: ALL CHECKS PASSED"
