#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single-owner check for scripts/qpk-paths.tsv (#1114, #787):
# 1. Regenerates the <backend>_files / qpk_packages / qpk_archive lists from the live build graph
#    and build.zig.zon closures and fails closed on any byte diff vs scripts/qpk-paths.tsv.
# 2. Verifies .github/workflows/release-qpk.yml on.push.paths matches scripts/qpk-paths.tsv.
# 3. Stages ONLY each backend's *_files subset (+ root LICENSE) into a clean temporary directory
#    and configures it with real target flags to prove build.zig top-level imports and eager
#    .zon deps resolve.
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

# 3. Stage ONLY each backend's *_files subset (+ LICENSE) into a clean directory and configure
#    with real target flags to prove build.zig top-level imports and eager .zon deps resolve.
metal_files=()
cuda_files=()
hip_files=()
rdna4_files=()
while IFS=$'\t' read -r sec rel extra; do
  [[ -z "$sec" || "$sec" == \#* ]] && continue
  if [[ -z "$rel" || -n "$extra" ]]; then
    echo "check-metal-backend-files: malformed row in $paths_tsv: $sec" >&2
    exit 1
  fi
  case "$sec" in
    metal_files) metal_files+=("$rel") ;;
    cuda_files) cuda_files+=("$rel") ;;
    hip_files) hip_files+=("$rel") ;;
    rdna4_files) rdna4_files+=("$rel") ;;
    qpk_packages|qpk_archive|quickdevice_files|qsrv_files) ;;
    *)
      echo "check-metal-backend-files: unknown section '$sec' in $paths_tsv" >&2
      exit 1
      ;;
  esac
done < "$paths_tsv"
[[ "${#metal_files[@]}" -gt 0 ]] || { echo "check-metal-backend-files: no metal_files rows in $paths_tsv" >&2; exit 1; }
[[ "${#cuda_files[@]}" -gt 0 ]] || { echo "check-metal-backend-files: no cuda_files rows in $paths_tsv" >&2; exit 1; }
[[ "${#hip_files[@]}" -gt 0 ]] || { echo "check-metal-backend-files: no hip_files rows in $paths_tsv" >&2; exit 1; }
[[ "${#rdna4_files[@]}" -gt 0 ]] || { echo "check-metal-backend-files: no rdna4_files rows in $paths_tsv" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

stage_and_check() {
  local name="$1"
  local step="$2"
  local target="$3"
  local precompile="$4"
  shift 4
  local stage="$tmp/staged-$name"
  mkdir -p "$stage"
  tar --exclude=.zig-cache --exclude=zig-out -C "$root" -cf - "$@" | tar -C "$stage" -xf -
  test -f "$stage/LICENSE"
  test -f "$stage/THIRD-PARTY-MLX.txt"
  test ! -e "$stage/packages/quickpack"
  test ! -e "$stage/.git"
  (cd "$stage" && "$ZIG" build --help "-Dtarget=$target" "-Dprecompile-metal=$precompile" -Doptimize=ReleaseFast > "$tmp/help-$name.txt")
  grep -Fq "$step" "$tmp/help-$name.txt"
}

stage_and_check metal quickmetal aarch64-macos true "${metal_files[@]}"
stage_and_check cuda quickcuda x86_64-linux-gnu false "${cuda_files[@]}"
stage_and_check hip quickhip x86_64-linux-gnu false "${hip_files[@]}"
stage_and_check rdna4 quickrdna4 x86_64-linux-gnu false "${rdna4_files[@]}"

echo "PASS check-metal-backend-files (metal=${#metal_files[@]} cuda=${#cuda_files[@]} hip=${#hip_files[@]} rdna4=${#rdna4_files[@]} verified + staged configure ok)"
