#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# `qpk publish --check` on the real source archives of this repository's released packages (#2011).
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

# copy <name>: the last commit without tags, because the check also tries the tag of the release.
copy() {
  git clone -q --no-tags "$root" "$work/$1"
  git -C "$work/$1" remote set-url origin "$slug_url"
  git -C "$work/$1" config user.name Test
  git -C "$work/$1" config user.email test@example.invalid
  git -C "$work/$1" config commit.gpgsign false
}

# check <package> <copy>: the output goes to $work/<package>-<copy>.txt
check() {
  local package="$1" repo="$work/$2" dir="$work/$1-$2" archive
  archive="$dir/$package-$(awk '/^  version: / {print $2; exit}' "$repo/packages/$package/quickpack.yaml")-source.tar.gz"
  mkdir -p "$dir"
  "$repo/scripts/qpk-source-archive.sh" --package="$package" "$archive"
  (cd "$repo" && "$qpk" publish --check --package "$package" --source-archive "$archive") >"$dir.txt" 2>&1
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

# A copy whose tokenizer pin names a commit that does not exist.
copy unreachable
qs_run_python_block python3 - "$work/unreachable/packages/quicktok/quickpack.yaml" <<'PY'
import re
import sys

path = sys.argv[1]
text, n = re.subn(r'(?m)^    rev: "[0-9a-f]{40}"$', '    rev: "' + "0" * 39 + '1"', open(path).read())
assert n == 1, f"expected one pinned commit in {path}, found {n}"
open(path, "w").write(text)
PY
git -C "$work/unreachable" commit -q -am "unreachable pin"

check quickserve real & pids+=("$!")
check quickpack real & pids+=("$!")
check quickserve unreachable & pids+=("$!")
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
  [[ "${rcs[$i]}" -eq 0 ]] || { cat "$out" >&2; fail "qpk publish --check refuses the source archive of $package"; }
  grep -Fq "ok $tag" "$out" || { cat "$out" >&2; fail "no 'ok $tag' for $package"; }
  echo "PASS: qpk publish --check accepts the source archive of $package ($tag)"
  i=$((i + 1))
done

# An installation from the commit has the same files as the archive, so both ways to get qsrv from source agree.
# Only the manifest that qpk writes into the root of an installed closure is not in the archive.
app="$work/app"
mkdir -p "$app" "$work/home" "$work/archive-tree"
(
  cd "$app"
  export HOME="$work/home" QUICKPACK_HOME="$work/home/qpk" QPK_NO_MODIFY_PATH=1 QPK_GITHUB_API_URL=off
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$work/real.insteadOf" GIT_CONFIG_VALUE_0="$slug_url"
  printf 'package:\n  name: app\n  version: 0.1.0\n  license: Apache-2.0\n' >quickpack.yaml
  "$qpk" add --no-install "github:quicksilver-ai/quicksilver//packages/quickserve@$(git -C "$work/real" rev-parse HEAD)"
  "$qpk" lock
  "$qpk" install --no-build
  # Into the log at once: a run that is stopped while this hangs must show the last line.
) 2>&1 | tee "$work/app.txt" || fail "quickserve does not install from its commit"
installed=$(find "$app/.quickpack" -maxdepth 2 -type d -name quickserve)
[[ -d "$installed" ]] || { cat "$work/app.txt" >&2; fail "no installed quickserve in $app/.quickpack"; }
[[ -f "$installed/.quickpack-adapted.yaml" ]] || fail "the installed closure has no root manifest"
tar -xzf "$work"/quickserve-real/quickserve-*-source.tar.gz -C "$work/archive-tree"
diff -r --exclude=.quickpack-adapted.yaml "$work/archive-tree" "$installed" >"$work/diff.txt" || {
  head -n 20 "$work/diff.txt" >&2
  fail "the archive of quickserve and an installation from the same commit differ"
}
echo "PASS: an installation of quickserve from the commit has the files of its source archive"

out="$work/quickserve-unreachable.txt"
[[ "${rcs[2]}" -ne 0 ]] || fail "a pinned commit that does not exist was accepted"
grep -Fq "cannot fetch 'mlx_serve_text', which its source needs" "$out" || { cat "$out" >&2; fail "the message does not name the package that cannot be fetched"; }
if grep -Fq "'zig build' failed" "$out"; then fail "a failed fetch looks like a failed build"; fi
echo "PASS: a pinned commit that cannot be fetched stops the check before the build"
echo "test-qpk-own-archives: ALL CHECKS PASSED"
