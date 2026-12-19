#!/usr/bin/env bash
# PG-0Q (#531): Metal plugins and the `backend:metal` shorthand are refused until the
# versioned backend vtable lands (PG-V3 / PG-Q). Verify clean refusal and zero side effects.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
qpk="$root/zig-out/bin/qpk"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export QUICKPACK_HOME="$tmp/home" GIT_TERMINAL_PROMPT=0

if grep -Fq 'quickmetal' "$root/quickpack.yaml" || grep -Fq 'backend:metal' "$root/quickpack.yaml"; then
  echo "root quickpack.yaml still declares quickmetal / backend:metal" >&2
  exit 1
fi

mkdir "$tmp/consumer"
cd "$tmp/consumer"
"$qpk" init consumer
cp quickpack.yaml quickpack.yaml.before
if "$qpk" add backend:metal >log 2>&1; then
  echo "expected backend:metal to be refused until PG-V3 (#531)" >&2
  exit 1
fi
grep -Fq "UnsupportedBackendMetal" log
cmp quickpack.yaml quickpack.yaml.before
test ! -e quickpack.lock
test ! -e .quickpack/backends/quickmetal
echo "PASS PG-0Q backend:metal refused cleanly"
