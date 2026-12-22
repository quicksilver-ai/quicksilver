#!/usr/bin/env bash
# G-fixture gate: proves Quicksilver's exported modules (`dep.module("quicksilver")` and every
# named module exported by `quicksilverModules`) compile cleanly for external consumers both via
# path dependency (Run 1) and via a `.paths`-filtered hash archive created with `git archive HEAD`
# + `zig fetch` with macOS precompile ON (Run 2).
# Note: Run 2 archives `HEAD`, so local uncommitted `build.zig.zon` `.paths` changes are not
# visible to Run 2 until committed.
# All cache, global-cache, and output directories live strictly outside the repository so
# `zigcheck` never walks fetched copies of core.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-consumer-fixture.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

CONSUMER="$ROOT/tests/consumer"
for stray in .zig-cache zig-out zig-pkg; do
  if [ -e "$CONSUMER/$stray" ]; then
    echo "FAIL: stray $CONSUMER/$stray exists before run (would pollute zigcheck)" >&2
    exit 1
  fi
done

# Forward materialized quicktok adapter when present so `quicktok` and `quickserve` exports
# are also compiled and checked against root `build.zig.zon` `.paths` (#905 E2).
QT_ARGS=()
if [ -f "$ROOT/.quickpack/quicktok/.quickpack/libs/mlx_serve_text/src/sdk/tokenizer/load.zig" ]; then
  QT_ARGS+=("-Dquicktok-mlx-serve-dir=$ROOT/.quickpack/quicktok/.quickpack/libs/mlx_serve_text")
fi

# Run 1: local path dependency (`.quicksilver = .{ .path = "../.." }`), zero network.
mkdir -p "$TMP/gc-path" "$TMP/cache-path" "$TMP/out-path"
(
  cd "$CONSUMER"
  ZIG_LOCAL_CACHE_DIR="$TMP/cache-path" \
  ZIG_GLOBAL_CACHE_DIR="$TMP/gc-path" \
    zig build \
      --cache-dir "$TMP/cache-path" \
      --prefix "$TMP/out-path" \
      -Dprecompile-metal=false \
      ${QT_ARGS[@]+"${QT_ARGS[@]}"}
)
echo "PASS G-fixture Run 1: path dependency compiles broad consumer surface"

# Run 2: `git archive HEAD` + `zig fetch` (applies build.zig.zon `.paths`), default precompile
# (enabled on macOS, gating core's precompile script in dependency mode).
mkdir -p "$TMP/gc-hash" "$TMP/cache-hash" "$TMP/out-hash" "$TMP/hash-consumer"
git -C "$ROOT" archive --format=tar.gz -o "$TMP/quicksilver.tar.gz" HEAD
qs_hash="$(ZIG_GLOBAL_CACHE_DIR="$TMP/gc-hash" zig fetch "$TMP/quicksilver.tar.gz")"
if [ -z "$qs_hash" ]; then
  echo "FAIL: zig fetch returned empty hash" >&2
  exit 1
fi
cp "$CONSUMER/build.zig" "$CONSUMER/main.zig" "$TMP/hash-consumer/"
awk -v hash="$qs_hash" '
  /\.path = "\.\.\/\.\.",/ {
    print "            .url = \"https://example.invalid/quicksilver.tar.gz\","
    print "            .hash = \"" hash "\","
    next
  }
  { print }
' "$CONSUMER/build.zig.zon" > "$TMP/hash-consumer/build.zig.zon"
if ! grep -Fq ".hash = \"$qs_hash\"" "$TMP/hash-consumer/build.zig.zon" || grep -Fq ".path =" "$TMP/hash-consumer/build.zig.zon"; then
  echo "FAIL: Run 2 zon rewrite did not replace .path with .hash (refusing silent path fallback)" >&2
  exit 1
fi

(
  cd "$TMP/hash-consumer"
  ZIG_LOCAL_CACHE_DIR="$TMP/cache-hash" \
  ZIG_GLOBAL_CACHE_DIR="$TMP/gc-hash" \
    zig build \
      --cache-dir "$TMP/cache-hash" \
      --prefix "$TMP/out-hash" \
      ${QT_ARGS[@]+"${QT_ARGS[@]}"}
  ZIG_LOCAL_CACHE_DIR="$TMP/cache-hash" \
  ZIG_GLOBAL_CACHE_DIR="$TMP/gc-hash" \
    zig build test \
      --cache-dir "$TMP/cache-hash" \
      --prefix "$TMP/out-hash" \
      ${QT_ARGS[@]+"${QT_ARGS[@]}"}
)
echo "PASS G-fixture Run 2: .paths-filtered archive dependency compiles and passes B-T4 with default precompile"

# Assert repository working tree stayed spotless (no cache/pkg artifacts under tests/consumer/).
for stray in .zig-cache zig-out zig-pkg; do
  if [ -e "$CONSUMER/$stray" ]; then
    echo "FAIL: G-fixture left stray $CONSUMER/$stray inside repo" >&2
    exit 1
  fi
done
echo "PASS G-fixture: repository tree clean (zero stray cache/pkg artifacts)"
