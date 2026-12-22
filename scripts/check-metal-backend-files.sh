#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single-owner check for scripts/qpk-paths.tsv (#1114):
# 1. Regenerates the metal_files / qpk_packages / qpk_archive lists from the live build graph
#    and build.zig.zon closures and fails closed on any byte diff vs scripts/qpk-paths.tsv.
# 2. Verifies .github/workflows/release-qpk.yml on.push.paths matches scripts/qpk-paths.tsv.
# 3. Stages ONLY the metal_files subset (+ root LICENSE) into a clean temporary directory and
#    configures it with the real quickmetal flags (-Dtarget=aarch64-macos -Dprecompile-metal=true
#    -Doptimize=ReleaseFast) to prove build.zig top-level imports and eager .zon deps resolve.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

ZIG="${ZIG:-zig}"
paths_tsv="$root/scripts/qpk-paths.tsv"
[[ -f "$paths_tsv" ]] || { echo "check-metal-backend-files: missing $paths_tsv" >&2; exit 1; }

# 1. Regenerate and diff against scripts/qpk-paths.tsv (error message names exact regen command).
(cd "$root" && "$ZIG" build qpk-paths-check -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast)

# 2. Verify release-qpk.yml on.push.paths matches scripts/qpk-paths.tsv.
"$root/scripts/qpk-source-archive.sh" --check-workflow

# 3. Stage ONLY metal_files (+ LICENSE) into a clean directory and configure with real macOS flags.
metal_files=()
while IFS=$'\t' read -r sec rel extra; do
  [[ -z "$sec" || "$sec" == \#* ]] && continue
  if [[ -z "$rel" || -n "$extra" ]]; then
    echo "check-metal-backend-files: malformed row in $paths_tsv: $sec" >&2
    exit 1
  fi
  case "$sec" in
    metal_files) metal_files+=("$rel") ;;
    qpk_packages|qpk_archive) ;;
    *)
      echo "check-metal-backend-files: unknown section '$sec' in $paths_tsv" >&2
      exit 1
      ;;
  esac
done < "$paths_tsv"
[[ "${#metal_files[@]}" -gt 0 ]] || { echo "check-metal-backend-files: no metal_files rows in $paths_tsv" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
stage="$tmp/staged-quickmetal"
mkdir -p "$stage"

tar --exclude=.zig-cache --exclude=zig-out -C "$root" -cf - "${metal_files[@]}" LICENSE | tar -C "$stage" -xf -
test ! -e "$stage/packages/quickpack"
test ! -e "$stage/.git"

(cd "$stage" && "$ZIG" build --help -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast > "$tmp/help.txt")
grep -Fq "quickmetal" "$tmp/help.txt"

echo "PASS check-metal-backend-files (${#metal_files[@]} metal_files verified + staged configure ok)"
