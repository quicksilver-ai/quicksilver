#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Headless macOS CI guard for `qpk add backend:metal`:
# 1. Verifies `backend:metal` derives its default revision from the host checkout (no static pin).
# 2. Installs and builds `libquickmetal.dylib` offline from the declared `files:` layout via `qpk`.
# 3. Loads the built plugin into the HEAD host via `metal-plugin-abi-guard` (zero GPU calls).
# 4. Proves ABI-mismatch refusal by compiling a synthetic legacy ABI-2 Metal plugin.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

qpk="$root/zig-out/bin/qpk"
test -x "$qpk"

host_head=$(git -C "$root" rev-parse HEAD)
os_name=$(uname -s)
if [ "$os_name" = "Darwin" ]; then
  dylib_ext=".dylib"
else
  dylib_ext=".so"
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

ZIG="${ZIG:-zig}"
CC="${CC:-cc}"

(cd "$root" && "$ZIG" build metal-plugin-abi-guard -Doptimize=ReleaseFast -Dprecompile-metal=false --prefix "$tmp/guard-out")
guard="$tmp/guard-out/bin/metal-plugin-abi-guard"
test -x "$guard"

export QUICKPACK_HOME="$tmp/home"
export GIT_TERMINAL_PROMPT=0
export GIT_CONFIG_COUNT=1
export GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_KEY_0="url.file://$root.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/quicksilver-ai/quicksilver.git"

# 1. Consumer project uses `backend:metal` with no explicit @rev; verify it resolves to host HEAD.
# Single target setting for every qpk call in this consumer block (#1048).
export QUICKSILVER_ENDPOINT=metal
export QPK_DEVICE=apple-m4

mkdir "$tmp/consumer"
cd "$tmp/consumer"
"$qpk" init consumer
# Reject non-backend --kind up front for backend:* shorthands.
if "$qpk" add backend:metal --kind lib >/dev/null 2>&1; then
  echo "qpk add backend:metal --kind lib unexpectedly succeeded" >&2
  exit 1
fi
"$qpk" add backend:metal
grep -Fq "rev: $host_head" quickpack.yaml
grep -Fq "commit: $host_head" quickpack.lock

"$qpk" resolve quickmetal > plan 2>&1
grep -Fq "libquickmetal.dylib" plan

active_lib=".quickpack/backends/libquickmetal.dylib"
if [ "$os_name" = "Darwin" ]; then
  if bash "$root/scripts/ci/fetch-pinned.sh" --verify metal-toolchain >/dev/null 2>&1; then
    # 2. Approve and build `libquickmetal.dylib` with AOT precompilation from the filtered `dep.files` subset.
    "$qpk" approve quickmetal
    "$qpk" install --allow-builds
    "$qpk" verify

    built_lib=".quickpack/backends/quickmetal/zig-out/lib/libquickmetal.dylib"
    test -f "$built_lib"
    test -f "$active_lib"
    cmp "$built_lib" "$active_lib"

    # 3. Load the qpk-built plugin into the HEAD host with zero GPU calls.
    #    Running from the project root (with `.quickpack/backends/libquickmetal.dylib` present)
    #    proves `isDynamicallyLoaded(.metal)` does not trigger ambient discovery (`AlreadyLoaded`).
    guard_out="$(env -u QUICKSILVER_BACKEND_PATH -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$guard" "$PWD/$active_lib" 2>&1)"
    printf '%s\n' "$guard_out"
    if grep -Fq "AlreadyLoaded" <<< "$guard_out"; then
      echo "metal-plugin-abi-guard unexpectedly triggered ambient discovery: $guard_out" >&2
      exit 1
    fi
  elif [ "${GITHUB_JOB:-}" = "build-and-test-macos" ]; then
    echo "FAIL T10: pinned Metal toolchain missing in build-and-test-macos" >&2
    exit 1
  else
    echo "SKIP T10 plugin build: pinned Metal toolchain absent"
  fi
fi

# 4. Negative checks: a real legacy 2-arg ABI-2 Metal plugin exporting only the old unversioned
#    `qs_backend_plugin_init` symbol must be refused with PluginAbiMismatch without ever calling it,
#    and `--expect-abi-mismatch` must reject other load errors (e.g. missing file).
cat > "$tmp/fake_abi2_metal.c" <<'EOF'
#include <stdint.h>
typedef struct LegacyVTable {
    uint32_t struct_size;
    uint8_t kind;
    const char *name;
    const char *version;
} LegacyVTable;
static const LegacyVTable g_vt = {
    .struct_size = sizeof(LegacyVTable),
    .kind = 0,
    .name = "fake_abi2_metal",
    .version = "0.0.2",
};
/* Exact 2-argument ABI-2 signature from origin/main:include/quicksilver_backend.h.
 * If the ABI-3 host ever called this with 4 args (passing out_cap as arg 2), writing
 * `*out_abi_version = 2` would dereference out_cap (~0x1c0) and SIGSEGV. */
int qs_backend_plugin_init(const LegacyVTable **out_vtable, uint32_t *out_abi_version) {
    *out_vtable = &g_vt;
    *out_abi_version = 2;
    return 0;
}
EOF
"$CC" -shared -fPIC -std=c11 -Wall -Wextra -Werror \
  "$tmp/fake_abi2_metal.c" -o "$tmp/libfake_abi2_metal$dylib_ext"
env -u QUICKSILVER_BACKEND_PATH -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$guard" --expect-abi-mismatch "$tmp/libfake_abi2_metal$dylib_ext"
# Verify `--` end-of-options separator works (fails with exit 2 without `--` handling).
env -u QUICKSILVER_BACKEND_PATH -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$guard" --expect-abi-mismatch -- "$tmp/libfake_abi2_metal$dylib_ext"
if env -u QUICKSILVER_BACKEND_PATH -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$guard" --expect-abi-mismatch "$tmp/does-not-exist$dylib_ext" >/dev/null 2>&1; then
  echo "metal-plugin-abi-guard --expect-abi-mismatch accepted a non-PluginAbiMismatch error" >&2
  exit 1
fi
# Solo unknown flag must exit 2 (without strict flag parsing, it was treated as a path and exited 1).
set +e
unknown_err="$(env -u QUICKSILVER_BACKEND_PATH -u QUICKSILVER_ENDPOINT -u QPK_DEVICE "$guard" --unknown-flag 2>&1 >/dev/null)"
unknown_rc=$?
set -e
if [ "$unknown_rc" -ne 2 ] || ! grep -Fq "unknown option" <<< "$unknown_err"; then
  echo "metal-plugin-abi-guard --unknown-flag exited $unknown_rc (want 2 with 'unknown option'): $unknown_err" >&2
  exit 1
fi

# 5. Remove cleans the installed plugin copy and package directory.
"$qpk" remove quickmetal
test ! -e "$active_lib"
test ! -e .quickpack/backends/quickmetal

echo "PASS test-qpk-metal (host_rev=$host_head, os=$os_name)"
