#!/usr/bin/env bash
# QuickMetal install fixture. Default mode builds the backend and dispatches a
# kernel on an Apple Silicon host. --headless runs the same install, resolve,
# verify, remove and rollback path with a synthetic mirror and a fake zig; it
# needs no GPU, network or compiler.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
qpk="$root/zig-out/bin/qpk"
headless=false
mirror_arg=""
if [[ $# -eq 1 && $1 == --headless ]]; then
  headless=true
elif [[ $# -gt 1 ]]; then
  echo "usage: $0 [--headless | MIRROR_DIR]" >&2
  exit 2
elif [[ $# -eq 1 ]]; then
  mirror_arg=$1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export QUICKPACK_HOME="$tmp/home" GIT_TERMINAL_PROMPT=0
if $headless; then
  mirror="$tmp/mirror"
  mkdir -p "$mirror/include" "$mirror/src" "$mirror/scripts" "$mirror/packages/backends/quickmetal/src"
  printf 'MIT License\nCopyright (c) 2026 Fixture Authors\nPermission is hereby granted, free of charge, without restriction.\n' > "$mirror/LICENSE"
  echo '// fixture build root' > "$mirror/build.zig"
  echo '.{}' > "$mirror/build.zig.zon"
  echo '/* fixture header */' > "$mirror/include/quicksilver.h"
  echo 'pub const ok = true;' > "$mirror/src/root.zig"
  printf '#!/bin/sh\nexit 0\n' > "$mirror/scripts/precompile_metallibs.sh"
  chmod 755 "$mirror/scripts/precompile_metallibs.sh"
  echo 'notices' > "$mirror/THIRD-PARTY-MLX.txt"
  printf 'package:\n  name: quickmetal\n  version: 0.1.0\n  kind: backend\n  license: MIT\n' > "$mirror/packages/backends/quickmetal/quickpack.yaml"
  echo 'pub const plugin = true;' > "$mirror/packages/backends/quickmetal/src/plugin.zig"
  (
    export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
    export GIT_AUTHOR_NAME="Quickpack Fixture" GIT_AUTHOR_EMAIL="fixture@example.invalid" GIT_AUTHOR_DATE="2026-01-01T00:00:00Z"
    export GIT_COMMITTER_NAME="Quickpack Fixture" GIT_COMMITTER_EMAIL="fixture@example.invalid" GIT_COMMITTER_DATE="2026-01-01T00:00:00Z"
    git -C "$mirror" init -q -b main
    git -C "$mirror" add .
    git -C "$mirror" -c commit.gpgsign=false -c core.autocrlf=false commit -q -m "fixture: quicksilver layout"
    git -C "$mirror" config uploadpack.allowAnySHA1InWant true
  )
  mirror_sha=$(git -C "$mirror" rev-parse HEAD)
  export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
  export GIT_CONFIG_KEY_0="url.file://$mirror.insteadOf"
  export GIT_CONFIG_VALUE_0=https://github.com/quicksilver-ai/quicksilver.git
  mkdir "$tmp/fakebin"
  cat > "$tmp/fakebin/zig" <<'SH'
#!/bin/sh
set -eu
mkdir -p zig-out/lib
printf 'fixture quickmetal library\n' > zig-out/lib/libquickmetal.dylib
SH
  chmod 755 "$tmp/fakebin/zig"
  export PATH="$tmp/fakebin:$PATH"
elif [[ -n $mirror_arg ]]; then
  mirror=$(cd "$mirror_arg" && pwd)
  export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
  export GIT_CONFIG_KEY_0="url.file://$mirror.insteadOf"
  export GIT_CONFIG_VALUE_0=https://github.com/quicksilver-ai/quicksilver.git
fi
# The root project must resolve QuickMetal independently of untagged siblings.
mkdir "$tmp/root"
cd "$tmp/root"
if $headless; then
  # Pin the fixture's own commit so the run never depends on moving-ref resolution.
  sed "s|source: \"backend:metal\"|source: \"backend:metal@$mirror_sha\"|" "$root/quickpack.yaml" > quickpack.yaml
  grep -Fq "source: \"backend:metal@$mirror_sha\"" quickpack.yaml
else
  cp "$root/quickpack.yaml" .
fi
"$qpk" install quickmetal --endpoint metal
"$qpk" approve quickmetal --endpoint metal
"$qpk" verify
test ! -d .quickpack/backends/quickhip
mkdir "$tmp/consumer"
cd "$tmp/consumer"
"$qpk" init consumer
if $headless; then
  "$qpk" add "backend:metal@$mirror_sha" --endpoint metal
else
  "$qpk" add backend:metal
fi
"$qpk" resolve quickmetal --endpoint metal >plan 2>&1
cat plan
grep -Fq libquickmetal.dylib plan
"$qpk" approve quickmetal --endpoint metal
"$qpk" install --endpoint metal --allow-builds
"$qpk" install --endpoint metal --allow-builds --offline
"$qpk" verify
case "$(uname -s)" in
  Darwin) cmp .quickpack/backends/quickmetal/zig-out/lib/libquickmetal.dylib .quickpack/backends/libquickmetal.dylib ;;
  *)
    # The backend:metal shorthand entrypoint is a .dylib, so on Linux nothing is wired
    # into .quickpack/backends; state that explicitly instead of a vacuous remove check.
    echo "test-qpk-metal: Darwin-only wiring check skipped on $(uname -s)"
    test ! -e .quickpack/backends/libquickmetal.so
    ;;
esac
if ! $headless; then
  cc -Wall -Werror -std=c11 -I"$root/include" "$root/scripts/qpk-quickmetal.c" -o "$tmp/probe"
  "$tmp/probe" "$PWD/.quickpack/backends/libquickmetal.dylib"
fi
"$qpk" remove quickmetal
test ! -e .quickpack/backends/libquickmetal.dylib
test ! -e .quickpack/backends/libquickmetal.so
"$qpk" rollback
"$qpk" verify
if ! $headless; then
  "$tmp/probe" "$PWD/.quickpack/backends/libquickmetal.dylib"
fi
