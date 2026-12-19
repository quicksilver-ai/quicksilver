#!/usr/bin/env bash
# PG-0Q (#531): Metal plugins and the `backend:metal` shorthand are refused until the
# versioned backend vtable lands (PG-V3 / PG-Q). Verify clean refusal and zero side effects.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
qpk="$root/zig-out/bin/qpk"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export QUICKPACK_HOME="$tmp/home" GIT_TERMINAL_PROMPT=0

if grep -Fq 'quickmetal' "$root/quickpack.yaml" || grep -Fq 'backend:metal' "$root/quickpack.yaml"; then
  echo "root quickpack.yaml still declares quickmetal / backend:metal" >&2
  exit 1
fi

# PG-0Q / #587: no shipped consumer quickpack.yaml anywhere in the repo may declare
# quickmetal or backend:metal (only packages/backends/quickmetal/quickpack.yaml owns itself).
checked=0
while IFS= read -r manifest_path; do
  case "$manifest_path" in
    "$root/packages/backends/quickmetal/quickpack.yaml") continue ;;
  esac
  if grep -Fq 'quickmetal' "$manifest_path" || grep -Fq 'backend:metal' "$manifest_path"; then
    echo "consumer manifest still declares quickmetal / backend:metal: $manifest_path" >&2
    exit 1
  fi
  checked=$((checked + 1))
done < <(find "$root/packages" \
  \( -name .git -o -name .zig-cache -o -name zig-out -o -name .quickpack -o -name node_modules \) -prune -o \
  -name quickpack.yaml -type f -print | sort)
if [ "$checked" -lt 10 ]; then
  echo "expected >=10 consumer package manifests, checked $checked" >&2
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
