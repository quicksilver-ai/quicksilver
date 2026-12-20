#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of the Quickpack (qpk) release source-archive path list.
# Called by both .github/workflows/release-qpk.yml and scripts/test-qpk-installer.sh
# so the native staging rehearsal tests the exact source tarball that releases ship.
set -euo pipefail

out=${1:?usage: scripts/qpk-source-archive.sh <out.tar.gz> [rev]}
rev=${2:-HEAD}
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

git -C "$repo_root" archive --format=tar.gz "$rev" -- "${paths[@]}" > "$out"
