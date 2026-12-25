#!/usr/bin/env bash
# Thin wrapper delegating --check or --apply to this checkout's zig-out/bin/qpk.
set -euo pipefail

if [ "$#" -ne 1 ] || { [ "$1" != "--check" ] && [ "$1" != "--apply" ]; }; then
  echo "usage: scripts/tag-qpk-packages.sh --check | --apply" >&2
  exit 2
fi

checkout_top="$(cd "$(dirname "$0")/.." && pwd)"
qpk_bin="${checkout_top}/zig-out/bin/qpk"
if [ ! -x "$qpk_bin" ]; then
  echo "error: ${qpk_bin} not found (run: zig build qpk)" >&2
  exit 1
fi

cd "$checkout_top"
if [ "$1" = "--apply" ]; then
  exec "$qpk_bin" publish --apply --tag-only
fi
exec "$qpk_bin" publish "$1"
