#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Materialize the pinned `mlx_serve_text` vendor adapter for `packages/quicktok`
# into repo-root `.quickpack/quicktok/.quickpack/libs/mlx_serve_text` via `qpk`,
# verifying exact lockfile and tree-hash integrity (`qpk install --frozen && qpk verify`).

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
qpk="${1:-$repo_root/zig-out/bin/qpk}"

if [ ! -x "$qpk" ]; then
  echo "fetch-adapter.sh: qpk binary not found or not executable at: $qpk" >&2
  echo "Build it first with: zig build qpk -Doptimize=ReleaseFast" >&2
  exit 1
fi

case "$qpk" in
  /*) ;;
  *) qpk="$(cd -- "$(dirname -- "$qpk")" && pwd)/$(basename -- "$qpk")" ;;
esac

staging="$repo_root/.quickpack/quicktok"
mkdir -p "$staging"
cp "$repo_root/packages/quicktok/quickpack.yaml" "$staging/quickpack.yaml"
cp "$repo_root/packages/quicktok/quickpack.lock" "$staging/quickpack.lock"

(
  cd "$staging"
  "$qpk" install --frozen
  "$qpk" verify
)
