#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of the Quickpack (qpk) release source-archive path list.
# Called by .github/workflows/release-qpk.yml, scripts/test-qpk-installer.sh,
# and scripts/test-qpk-source-build.sh (--print-packages) so every release and
# isolation check uses the exact same package closure.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)

paths=(
  build.zig
  build.zig.zon
  packages/quickpack
  packages/quickdevice
  packages/qsyaml
  packages/fsopen
  packages/qsenv
  scripts/install-qpk.sh
)

arg=${1:?usage: scripts/qpk-source-archive.sh <out.tar.gz> | --print-packages}
if [[ "$arg" == "--print-packages" ]]; then
  for p in "${paths[@]}"; do
    if [[ "$p" == packages/* ]]; then
      printf '%s\n' "${p#packages/}"
    fi
  done
  exit 0
fi

git -C "$repo_root" archive --format=tar.gz HEAD -- "${paths[@]}" > "$arg"
