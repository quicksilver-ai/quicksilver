#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# check-license.sh gives the license rule only the files that git knows, and every package. The cases of the rule
# itself are in packages/quickpack/src/license.zig.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
repo="$PWD"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/qs-check-license.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

# expect_refused <what> <message>
expect_refused() {
  if "$repo/scripts/ci/run-test" "$repo/scripts/check-license.sh" "$tmp/repo" 2> "$tmp/err"; then
    echo "FAIL: $1 passed" >&2
    exit 1
  fi
  grep -Fq "$2" "$tmp/err" || {
    cat "$tmp/err" >&2
    echo "FAIL: $1: no message '$2'" >&2
    exit 1
  }
}

stray="packages/a/.zig-cache/tmp/x/quickpack.yaml"
mkdir -p "$tmp/repo/packages/a/src" "$(dirname "$tmp/repo/$stray")"
cp LICENSE "$tmp/repo/LICENSE"
printf 'package:\n  name: top\n  license: Apache-2.0\n' > "$tmp/repo/quickpack.yaml"
printf 'package:\n  name: a\n  license: Apache-2.0\n' > "$tmp/repo/packages/a/quickpack.yaml"
printf 'package:\n  name: stray\n' > "$tmp/repo/$stray"
# In two parts, so that the license check does not read it as the license of this script.
printf '// SPDX-License-%s\n' 'Identifier: MIT' > "$tmp/repo/packages/a/src/mit.zig"
git -C "$tmp/repo" init -q
git -C "$tmp/repo" add LICENSE quickpack.yaml packages/a/quickpack.yaml

# The manifest in the cache and the file with MIT are not tracked, so they do not count.
"$repo/scripts/ci/run-test" "$repo/scripts/check-license.sh" "$tmp/repo"

# Once git knows the file with MIT, the package must say MIT.
git -C "$tmp/repo" add packages/a/src/mit.zig
expect_refused "a file with MIT in a package without MIT" \
  "packages/a: src/mit.zig has the license MIT, but package.license does not say it"
git -C "$tmp/repo" rm -q --cached packages/a/src/mit.zig

# Once git knows the manifest, its missing license is refused.
git -C "$tmp/repo" add -f "$stray"
expect_refused "a tracked quickpack.yaml without a license" "$(dirname "$stray"): package.license must have Apache-2.0"

# No tracked manifest at all is refused, not passed.
git -C "$tmp/repo" rm -q -r --cached packages quickpack.yaml
expect_refused "a tree without any tracked quickpack.yaml" "git knows no quickpack.yaml"
