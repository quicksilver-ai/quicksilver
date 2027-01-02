#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The files of each package, its `package.license` and its NOTICE name the same licenses (#2459).
# The rule is `checkOwnPackage` in packages/quickpack/src/license.zig. This script only gives it the files.
#
# Usage: scripts/check-license.sh [repository]
# A quickpack.yaml at the top of the repository gets only a check of its `license:` line and of LICENSE, because
# here the top holds all the packages. So for a repository that is one package itself, this does not show what
# `qpk publish --check` refuses.
# It is stricter than `qpk publish` in one point: it does not read the license waivers of a manifest. No package
# here needs one.
# Needs Zig 0.17.1.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
repo="${1:-$root}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/qs-license.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

# Only the files that git knows: a test or a build can leave others in a package.
manifests="$(git -C "$repo" ls-files -- ':(glob)**/quickpack.yaml' | LC_ALL=C sort)"
if [[ -z "$manifests" ]]; then
  echo "git knows no quickpack.yaml" >&2
  exit 1
fi
folders=()
while IFS= read -r manifest; do
  folders+=("$(dirname "$manifest")")
done <<< "$manifests"
git -C "$repo" checkout-index --all --prefix="$tmp/files/"

(cd "$root" && zig build qpk-own-license-check -Dprecompile-metal=false --prefix "$tmp/tool")
"$tmp/tool/bin/qpk-own-license-check" "$tmp/files" "${folders[@]}"
