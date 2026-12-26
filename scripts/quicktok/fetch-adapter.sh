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
# Stage only the external `mlx_serve_text` vendor adapter for frozen `qpk`
# verification: in-tree sibling `quicksilver-ai/quicksilver` entries (e.g.
# `quickformats`) are wired directly by Zig from the monorepo checkout and are
# intentionally absent from the external adapter lockfile.
awk '
  /^libs:[[:space:]]*$/ { in_libs = 1; print; next }
  in_libs && /^[^[:space:]]/ { in_libs = 0; skip = 0; print; next }
  in_libs && /^  [A-Za-z0-9_-]+:[[:space:]]*$/ {
    if ($1 == "mlx_serve_text:") {
      skip = 0
      saw_mlx = 1
      print
    } else {
      skip = 1
      skipped_name = $1
      saw_in_tree_repo = 0
    }
    next
  }
  in_libs && skip {
    if ($0 ~ /^[[:space:]]+repo:[[:space:]]*quicksilver-ai\/quicksilver[[:space:]]*$/) {
      saw_in_tree_repo = 1
    }
    next
  }
  { print }
  END {
    if (!saw_mlx) {
      print "fetch-adapter.sh: mlx_serve_text entry missing from packages/quicktok/quickpack.yaml" > "/dev/stderr"
      exit 1
    }
    if (skipped_name != "" && !saw_in_tree_repo) {
      print "fetch-adapter.sh: unexpected non-monorepo lib entry " skipped_name " in packages/quicktok/quickpack.yaml" > "/dev/stderr"
      exit 1
    }
  }
' "$repo_root/packages/quicktok/quickpack.yaml" > "$staging/quickpack.yaml"
cp "$repo_root/packages/quicktok/quickpack.lock" "$staging/quickpack.lock"

(
  cd "$staging"
  if ! "$qpk" verify >/dev/null 2>&1; then
    rm -f .verified.lock
    "$qpk" clean
    "$qpk" install --frozen
    "$qpk" verify
  fi
  cp quickpack.lock .verified.lock.tmp
  mv .verified.lock.tmp .verified.lock
)
