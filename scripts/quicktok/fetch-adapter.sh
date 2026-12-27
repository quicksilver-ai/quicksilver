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
    # Without --offline qpk asks GitHub for a package with an adapter each time, also when its
    # shared store has the locked tree, and a slow answer has no time limit. So the stored copy
    # comes first. It must match the lock's digest, and the verify below checks it again.
    if ! "$qpk" install --frozen --offline; then
      echo "fetch-adapter.sh: no usable stored copy, fetching the adapter" >&2
      if ! "$qpk" install --frozen; then
        # qpk also refuses to install beside a damaged stored copy. A store of its own for this one
        # call fetches the adapter anew; the user's store is left as it is, for `qpk store gc`.
        echo "fetch-adapter.sh: fetching once more without the shared store" >&2
        fresh_home="$(mktemp -d "${TMPDIR:-/tmp}/qpk-home.XXXXXX")"
        QUICKPACK_HOME="$fresh_home" "$qpk" install --frozen
      fi
    fi
    "$qpk" verify
  fi
  cp quickpack.lock .verified.lock.tmp
  mv .verified.lock.tmp .verified.lock
)
