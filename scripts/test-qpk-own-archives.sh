#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# `qpk publish --check` on the real source of this repository's released packages (#2011). quickpack has a
# source archive with its libraries. qpk packs quickserve itself and takes its libraries from the commit (#1291).
# test-qpk-release-dry-run.sh uses a small stand-in for quickpack, which hides a finding in a real file.
#
# An outdated waiver hash is a notice, because every change of a waived file outdates it. It is an error
# with --strict (the release workflow), and when the version in quickpack.yaml has no tag yet, as in the
# version PR. A finding in a file without a waiver is always an error.
#
# Usage: scripts/test-qpk-own-archives.sh [--strict]
# Packs the last commit. Needs zig-out/bin/qpk, Zig, and the network.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

strict=0
if [[ "${1:-}" == "--strict" ]]; then
  strict=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: scripts/test-qpk-own-archives.sh [--strict]" >&2; exit 2; }
qpk="$root/zig-out/bin/qpk"
[[ -x "$qpk" ]] || { echo "test-qpk-own-archives: missing executable qpk: $qpk" >&2; exit 1; }
slug_url=https://github.com/quicksilver-ai/quicksilver.git
work=$(mktemp -d "${TMPDIR:-/tmp}/test-qpk-own-archives.XXXXXX")
pids=()
trap 'for p in ${pids[@]+"${pids[@]}"}; do kill "$p" 2>/dev/null || true; done; wait || true; chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

fail() {
  echo "FAIL: $1" >&2
  exit 1
}

# copy <name> [<repository>]: its last commit without tags, because the check also tries the tag of the release.
copy() {
  git clone -q --no-tags "${2:-$root}" "$work/$1"
  git -C "$work/$1" remote set-url origin "$slug_url"
  git -C "$work/$1" config user.name Test
  git -C "$work/$1" config user.email test@example.invalid
  git -C "$work/$1" config commit.gpgsign false
}

# check <package> <copy>: the output goes to $work/<package>-<copy>.txt
check() {
  local package="$1" repo="$work/$2" dir="$work/$1-$2" archive source=()
  if [[ "$package" == quickpack ]]; then
    archive="$dir/$package-$(awk '/^  version: / {print $2; exit}' "$repo/packages/$package/quickpack.yaml")-source.tar.gz"
    mkdir -p "$dir"
    "$repo/scripts/qpk-source-archive.sh" "$archive"
    source=(--source-archive "$archive")
  fi
  (cd "$repo" && "$qpk" publish --check --package "$package" ${source[@]+"${source[@]}"}) >"$dir.txt" 2>&1
}

tag_of() {
  local manifest="$root/packages/$1/quickpack.yaml"
  echo "$(awk '/^  tag_prefix: / {print $2; exit}' "$manifest")-v$(awk '/^  version: / {print $2; exit}' "$manifest")"
}

copy real
for package in quickserve quickpack; do
  tag=$(tag_of "$package")
  qs_run_python_block python3 - "$work/real" "$package" >"$work/outdated.txt" <<'PY'
import hashlib
import pathlib
import re
import sys

root, package = pathlib.Path(sys.argv[1]), sys.argv[2]
manifest = root / "packages" / package / "quickpack.yaml"


def refresh(m):
    path = root / m[2]
    now = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "no such file"
    if now == m[4]:
        return m[0]
    print(f"{m[2]} (now {now})")
    return m[1] + m[2] + m[3] + now + m[5]


text = manifest.read_text()
manifest.write_text(re.sub(r'(?m)^(\s+(?:- )?path: )(\S+)(\n\s+sha256: ")([0-9a-f]{64})(")$', refresh, text))
PY
  [[ -s "$work/outdated.txt" ]] || continue
  released=$(git ls-remote --tags "$slug_url" "refs/tags/$tag") || fail "cannot ask GitHub for the tag $tag"
  if [[ "$strict" -eq 1 || -z "$released" ]]; then
    cat "$work/outdated.txt" >&2
    fail "$tag is to be released with outdated waiver hashes. Read the findings and copy the hashes: scripts/prepare-qpk-release.sh --print-waivers"
  fi
  echo "NOTICE: outdated waiver hashes in packages/$package/quickpack.yaml, to refresh in the next version PR:"
  cat "$work/outdated.txt"
done
git -C "$work/real" commit -q --allow-empty -am "current waiver hashes"

# The same commit, without the tokenizer code that quicktok takes from another repository.
copy bare "$work/real"
bash "$work/real/scripts/quicktok/prepare-publish.sh" "$qpk" >"$work/adapter.txt" 2>&1 || {
  cat "$work/adapter.txt" >&2
  fail "cannot install the tokenizer code"
}

check quickserve real & pids+=("$!")
check quickpack real & pids+=("$!")
check quickserve bare & pids+=("$!")
rcs=()
for p in "${pids[@]}"; do
  rc=0
  wait "$p" || rc=$?
  rcs+=("$rc")
done
pids=()

i=0
for package in quickserve quickpack; do
  tag=$(tag_of "$package")
  out="$work/$package-real.txt"
  [[ "${rcs[$i]}" -eq 0 ]] || { cat "$out" >&2; fail "qpk publish --check refuses the source of $package"; }
  grep -Fq "ok $tag" "$out" || { cat "$out" >&2; fail "no 'ok $tag' for $package"; }
  echo "PASS: qpk publish --check accepts the source of $package ($tag)"
  i=$((i + 1))
done

out="$work/quickserve-bare.txt"
[[ "${rcs[2]}" -ne 0 ]] || fail "quickserve passed without the tokenizer code"
grep -Fq "that is about 'quicktok', in '" "$out" || { cat "$out" >&2; fail "the message does not name the package whose code is missing"; }
if grep -Fq "'zig build' failed" "$out"; then fail "missing code looks like a failed build"; fi
echo "PASS: code that quicktok takes from elsewhere and that is not installed stops the check before the build"
echo "test-qpk-own-archives: ALL CHECKS PASSED"
