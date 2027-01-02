#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# check-license.sh reads only the manifests that git knows: one that a test left in a cache does not count.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
repo="$PWD"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/qs-check-license.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

stray="packages/a/.zig-cache/tmp/x/quickpack.yaml"
mkdir -p "$tmp/scripts/ci" "$(dirname "$tmp/$stray")"
cp scripts/check-license.sh "$tmp/scripts/"
cp scripts/ci/test-lib.sh "$tmp/scripts/ci/"
cp LICENSE "$tmp/LICENSE"
printf 'package:\n  name: a\n  license: Apache-2.0\n' > "$tmp/packages/a/quickpack.yaml"
printf 'package:\n  name: stray\n' > "$tmp/$stray"
git -C "$tmp" init -q
git -C "$tmp" add LICENSE scripts packages/a/quickpack.yaml

# The manifest in the cache is not tracked, so it does not count.
"$repo/scripts/ci/run-test" "$tmp/scripts/check-license.sh"

# Once git knows it, its missing license is refused.
git -C "$tmp" add -f "$stray"
if "$repo/scripts/ci/run-test" "$tmp/scripts/check-license.sh" 2> "$tmp/err"; then
  echo "FAIL: a tracked quickpack.yaml without a license passed" >&2
  exit 1
fi
grep -Fq "in the package block of $stray" "$tmp/err"

# No tracked manifest at all is refused, not passed.
git -C "$tmp" rm -q -r --cached packages
if "$repo/scripts/ci/run-test" "$tmp/scripts/check-license.sh" 2> "$tmp/err"; then
  echo "FAIL: a tree without any tracked quickpack.yaml passed" >&2
  exit 1
fi
grep -Fq "git knows no quickpack.yaml" "$tmp/err"
