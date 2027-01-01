#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regression test for #1591: Zig 0.17.1 configure cache invalidation on
# directory-listing changes under `packages/quickgroup-*` and `recipes` (both root
# `build.zig` and standalone `packages/quickserve/build.zig`).
#
# Runs on an isolated copy of the working tree with a single persistent
# `.zig-cache` (never cleared between builds).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-build-dir-watch.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

TMP_REAL="$(cd "$TMP" && pwd -P)"
WORK="$TMP_REAL/repo"
mkdir -p "$WORK"

# Copy working tree sources needed to configure `build.zig` and run `metal-flatten`
# without mutating `$ROOT`.
tar -C "$ROOT" \
  --exclude='.zig-cache' \
  --exclude='zig-out' \
  --exclude='.git' \
  --exclude='.quickpack' \
  -cf - build.zig build.zig.zon LICENSE README.md THIRD-PARTY-MLX.txt docs/ENVIRONMENT.md include scripts tools packages tests | tar -xf - -C "$WORK"

# Create the quicktok adapter sentinel files and verified lock stamp so
# `createMlxServeTextModule` does not call `b.graph.poisonCache()`; this exercises
# the real cached-configure path.
adapter_root="$WORK/.quickpack/quicktok/.quickpack/libs/mlx_serve_text"
for rel in \
  src/sdk/tokenizer/load.zig \
  src/sdk/tokenizer/tokenizer.zig \
  src/sdk/tokenizer/nfc.zig \
  src/sdk/tokenizer/unicode_cat.zig \
  src/sdk/util/log.zig \
  src/host/chat/template/template.zig \
  src/host/chat/tools/parse.zig \
  src/host/chat/tools/schema.zig \
  src/host/chat/tools/tool_choice.zig \
  src/host/chat/tools/json_infer.zig \
  src/host/chat/tools/markup_trim.zig \
  src/host/chat/reasoning/stream_gate.zig \
  src/host/chat/reasoning/think_tags.zig \
  src/host/chat/reasoning/muse.zig \
  src/host/chat/reasoning/inkling.zig
do
  mkdir -p "$adapter_root/$(dirname "$rel")"
  printf 'pub const sentinel = true;\n' > "$adapter_root/$rel"
done
cp "$WORK/packages/quicktok/quickpack.lock" "$WORK/.quickpack/quicktok/.verified.lock"

cd "$WORK"

# ── T0: Warm configure cache is active (not poisoned) ─────────────────────────
zig build precompile-metallibs -Dprecompile-metal=false
cfg0="$(zig build --print-configuration-path -Dprecompile-metal=false)"
case "$cfg0" in
  .zig-cache/c/*|*/.zig-cache/c/*) ;;
  *)
    echo "FAIL T0: expected cached configuration under .zig-cache/c/, got: $cfg0" >&2
    exit 1
    ;;
esac
cfg0b="$(zig build --print-configuration-path -Dprecompile-metal=false)"
if [ "$cfg0" != "$cfg0b" ]; then
  echo "FAIL T0: unchanged tree missed configure cache ($cfg0 vs $cfg0b)" >&2
  exit 1
fi
echo "PASS T0: configure cache is active and hits on unchanged tree ($cfg0)"

# ── T1: Add new kernel + .unit in a kernel group with warm .zig-cache ────────
cat > "$WORK/packages/quickgroup-elem/kernels/qs_probe_1591.metal" <<'METAL'
#include <metal_stdlib>
using namespace metal;
kernel void probe_1591_fn(device float* a [[buffer(0)]]) { a[0] = 1.0f; }
METAL
printf 'id = probe_1591\nbackends = metal\nmodes = precise\nmetal_std = metal3_2\nsource = flatten\nbf16_allow = probe_1591_fn\tnative_only\t#1591\n' \
  > "$WORK/packages/quickgroup-elem/kernels/qs_probe_1591.metal.unit"

zig build precompile-metallibs -Dprecompile-metal=false
allowlist="$WORK/zig-out/precompiled_metallibs/bf16-fptrunc-allowlist.tsv"
if ! grep -Fq "probe_1591_fn" "$allowlist"; then
  echo "FAIL T1: added kernel + .unit was silently missed by warm configure cache" >&2
  exit 1
fi
echo "PASS T1: added kernel + .unit invalidated configure cache and appeared in metal-flatten output"

# ── T2: Delete added kernel + .unit AND a nested existing kernel + .unit ─────
rm -f \
  "$WORK/packages/quickgroup-elem/kernels/qs_probe_1591.metal" \
  "$WORK/packages/quickgroup-elem/kernels/qs_probe_1591.metal.unit" \
  "$WORK/packages/quickgroup-rdna-attn/kernels/gfx1201/qsa_score.s" \
  "$WORK/packages/quickgroup-rdna-attn/kernels/gfx1201/qsa_score.s.unit"

zig build precompile-metallibs -Dprecompile-metal=false
if grep -Fq "probe_1591_fn" "$allowlist"; then
  echo "FAIL T2: deleted kernel still appeared in allowlist output" >&2
  exit 1
fi
echo "PASS T2: deleted kernels + .unit files invalidated configure cache and rebuilt cleanly"

# ── T3: In-place file edit keeps configure cache hit (not poisonCache) ───────
cfg_before_edit="$(zig build --print-configuration-path -Dprecompile-metal=false)"
printf '\n// #1591 in-place edit check\n' >> "$WORK/packages/quickgroup-llm/kernels/qs_llm_argmax_partials.qk.hpp"
cfg_after_edit="$(zig build --print-configuration-path -Dprecompile-metal=false)"
if [ "$cfg_before_edit" != "$cfg_after_edit" ]; then
  echo "FAIL T3: in-place file edit unexpectedly invalidated configure cache ($cfg_before_edit vs $cfg_after_edit)" >&2
  exit 1
fi
echo "PASS T3: in-place kernel file edit preserved configure cache hit"

# ── T4: Root build.zig recipes/ add & delete (existing + new backend subdir) ─
printf 'recipe:\n  schema: 2\n' > "$WORK/packages/quickserve/recipes/metal/probe_1591.yaml"
mkdir -p "$WORK/packages/quickserve/recipes/hip"
printf 'recipe:\n  schema: 2\n' > "$WORK/packages/quickserve/recipes/hip/probe_1591_hip.yaml"

zig build --print-configuration -Dprecompile-metal=false > "$TMP_REAL/cfg_recipes_add.zon"
if ! grep -Fq "recipes/metal/probe_1591.yaml" "$TMP_REAL/cfg_recipes_add.zon"; then
  echo "FAIL T4: root build.zig missed added recipes/metal/probe_1591.yaml" >&2
  exit 1
fi
if ! grep -Fq "recipes/hip/probe_1591_hip.yaml" "$TMP_REAL/cfg_recipes_add.zon"; then
  echo "FAIL T4: root build.zig missed added new backend dir recipes/hip/probe_1591_hip.yaml" >&2
  exit 1
fi

rm -rf "$WORK/packages/quickserve/recipes/metal/probe_1591.yaml" "$WORK/packages/quickserve/recipes/hip"
zig build --print-configuration -Dprecompile-metal=false > "$TMP_REAL/cfg_recipes_del.zon"
if grep -Fq "probe_1591" "$TMP_REAL/cfg_recipes_del.zon"; then
  echo "FAIL T4: root build.zig retained deleted recipes in cached configuration" >&2
  exit 1
fi
echo "PASS T4: root build.zig invalidated configure cache on recipes add/delete (existing & new backend dir)"

# ── T5: Standalone packages/quickserve/build.zig recipes/ add & delete ───────
checkout_adapter="-Dquicktok-mlx-serve-dir=../../.quickpack/quicktok/.quickpack/libs/mlx_serve_text"
cd "$WORK/packages/quickserve"
cfg_qs0="$(zig build "$checkout_adapter" --print-configuration-path)"
case "$cfg_qs0" in
  .zig-cache/c/*|*/.zig-cache/c/*) ;;
  *)
    echo "FAIL T5: expected cached quickserve configuration under .zig-cache/c/, got: $cfg_qs0" >&2
    exit 1
    ;;
esac

printf 'recipe:\n  schema: 2\n' > "$WORK/packages/quickserve/recipes/metal/probe_1591_qs.yaml"
mkdir -p "$WORK/packages/quickserve/recipes/hip"
printf 'recipe:\n  schema: 2\n' > "$WORK/packages/quickserve/recipes/hip/probe_1591_qs_hip.yaml"

zig build "$checkout_adapter" --print-configuration > "$TMP_REAL/cfg_qs_add.zon"
if ! grep -Fq "recipes/metal/probe_1591_qs.yaml" "$TMP_REAL/cfg_qs_add.zon"; then
  echo "FAIL T5: quickserve build.zig missed added recipes/metal/probe_1591_qs.yaml" >&2
  exit 1
fi
if ! grep -Fq "recipes/hip/probe_1591_qs_hip.yaml" "$TMP_REAL/cfg_qs_add.zon"; then
  echo "FAIL T5: quickserve build.zig missed added new backend dir recipes/hip/probe_1591_qs_hip.yaml" >&2
  exit 1
fi

rm -rf "$WORK/packages/quickserve/recipes/metal/probe_1591_qs.yaml" "$WORK/packages/quickserve/recipes/hip"
zig build "$checkout_adapter" --print-configuration > "$TMP_REAL/cfg_qs_del.zon"
if grep -Fq "probe_1591_qs" "$TMP_REAL/cfg_qs_del.zon"; then
  echo "FAIL T5: quickserve build.zig retained deleted recipes in cached configuration" >&2
  exit 1
fi
echo "PASS T5: quickserve build.zig invalidated configure cache on recipes add/delete"

# ── T6: Adapter lockfile freshness across root, quicktok, and quickserve ─────
printf '\n# stale-lock-probe\n' >> "$WORK/packages/quicktok/quickpack.lock"
out_root="$(cd "$WORK" && zig build quicktok-test -Dprecompile-metal=false 2>&1 || true)"
if ! grep -Fq "mlx_serve_text adapter is out of date; run scripts/quicktok/fetch-adapter.sh" <<< "$out_root"; then
  echo "FAIL T6: expected out-of-date adapter message in root build.zig, got: $out_root" >&2
  exit 1
fi
for pair in \
  "$WORK/packages/quicktok:test" \
  "$WORK/packages/quickserve:test"
do
  dir="${pair%%:*}"
  step="${pair##*:}"
  out="$(cd "$dir" && zig build "$step" "$checkout_adapter" 2>&1 || true)"
  if ! grep -Fq "mlx_serve_text adapter is out of date; run scripts/quicktok/fetch-adapter.sh" <<< "$out"; then
    echo "FAIL T6: expected out-of-date adapter message in $dir ($step), got: $out" >&2
    exit 1
  fi
done
rm -rf "$WORK/.quickpack/quicktok"
out_missing="$(cd "$WORK/packages/quicktok" && zig build test "$checkout_adapter" 2>&1 || true)"
if ! grep -Fq "mlx_serve_text adapter not fetched; run scripts/quicktok/fetch-adapter.sh" <<< "$out_missing"; then
  echo "FAIL T6: expected not-fetched adapter message, got: $out_missing" >&2
  exit 1
fi
echo "PASS T6: root, quicktok, and quickserve build.zig all detect stale and missing adapters"
echo "test-build-dir-watch: ALL CHECKS PASSED"
