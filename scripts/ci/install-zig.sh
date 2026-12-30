#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Puts the pinned Zig on PATH for the next steps of a job, and on a Mac selects the pinned Metal compiler.
#
# usage: scripts/ci/install-zig.sh <darwin-arm64|linux-arm64|linux-x86_64>
# CONFIGURED_PIN, if set, is the checksum from the repository settings. It must be the one in pins.tsv.
set -euo pipefail

case "${1:-}" in
  darwin-arm64) host=Darwin-arm64 dist=zig-aarch64-macos-0.17.1 ;;
  linux-arm64) host=Linux-aarch64 dist=zig-aarch64-linux-0.17.1 ;;
  linux-x86_64) host=Linux-x86_64 dist=zig-x86_64-linux-0.17.1 ;;
  *) echo "usage: scripts/ci/install-zig.sh <darwin-arm64|linux-arm64|linux-x86_64>" >&2; exit 2 ;;
esac
[[ "$(uname -s)-$(uname -m)" == "$host" ]] || { echo "::error::expected a $host runner, got $(uname -s)-$(uname -m)"; exit 1; }

fetch="$(cd "$(dirname "$0")" && pwd)/fetch-pinned.sh"
sha=$(bash "$fetch" --sha256 zig)
if [[ -n "${CONFIGURED_PIN:-}" && "$CONFIGURED_PIN" != "$sha" ]]; then
  echo "::error::Repository Zig pin disagrees with reviewed distribution checksum"
  exit 1
fi
dir=$(mktemp -d "$RUNNER_TEMP/zig.XXXXXX")
bash "$fetch" zig "$dir/zig.tar.xz"
tar -xf "$dir/zig.tar.xz" -C "$dir"
[[ "$("$dir/$dist/zig" version)" == 0.17.1 ]] || { echo "::error::$dist is not Zig 0.17.1"; exit 1; }
echo "$dir/$dist" >> "$GITHUB_PATH"
if [[ "$host" == Darwin-arm64 ]]; then
  bash "$fetch" --verify metal-toolchain
fi
