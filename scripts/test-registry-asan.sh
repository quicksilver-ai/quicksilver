#!/usr/bin/env bash
set -euo pipefail
# ASan/UBSan harness for Rev 4 saved `*host` lifetime and permanent Closed after shutdown (7b).
# Requires `zig-out/lib/libquicksilver.{dylib,so}` (build with `zig build lib`).

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNAME="$(uname -s)"
if [[ "$UNAME" == "Darwin" ]]; then
    EXT=".dylib"
    LIB_PATH="${QUICKSILVER_LIB:-$ROOT/zig-out/lib/libquicksilver.dylib}"
    RPATH_FLAG="-Wl,-rpath,$(dirname "$LIB_PATH")"
else
    EXT=".so"
    LIB_PATH="${QUICKSILVER_LIB:-$ROOT/zig-out/lib/libquicksilver.so}"
    RPATH_FLAG="-Wl,-rpath,$(dirname "$LIB_PATH")"
fi

if [[ ! -f "$LIB_PATH" ]]; then
    echo "ERROR: libquicksilver not found at $LIB_PATH (run 'zig build lib' first)" >&2
    exit 1
fi

TMPDIR_ASAN="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_ASAN"' EXIT

cat >"$TMPDIR_ASAN/plugin.c" <<'EOF'
#include <stdbool.h>
#include <stddef.h>
#include "quicksilver_ext.h"

static QsHostApi g_saved_host;
static int g_invoke_count = 0;

static int asan_op_invoke(QsOpContext* ctx, void* ud) {
    (void)ctx;
    (void)ud;
    g_invoke_count += 1;
    return 0;
}

int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
    g_saved_host = *host;

    QsOpDesc d = {0};
    d.abi_version = QS_PLUGIN_ABI_VERSION;
    d.backends_mask = QS_BACKEND_MASK_ALL;
    d.flags = QS_OP_FLAG_DETERMINISTIC;
    d.name = "asan.saved_op";
    d.invoke = asan_op_invoke;
    if (host->register_op(host->registry, &d) != 0) return -1;

    info->abi_version = QS_PLUGIN_ABI_VERSION;
    info->name = "asan_saved_host_plugin";
    return 0;
}

bool qs_asan_saved_has(const char* name) {
    return g_saved_host.has_op(g_saved_host.registry, name);
}

int qs_asan_saved_invoke(void) {
    QsOpContext ctx = {0};
    ctx.abi_version = QS_PLUGIN_ABI_VERSION;
    ctx.backend_kind = 0;
    return g_saved_host.invoke_op(g_saved_host.registry, "asan.saved_op", &ctx);
}

int qs_asan_saved_register_late(void) {
    QsOpDesc d = {0};
    d.abi_version = QS_PLUGIN_ABI_VERSION;
    d.backends_mask = QS_BACKEND_MASK_ALL;
    d.flags = QS_OP_FLAG_DETERMINISTIC;
    d.name = "asan.late_op";
    d.invoke = asan_op_invoke;
    return g_saved_host.register_op(g_saved_host.registry, &d);
}

int qs_asan_invoke_count(void) {
    return g_invoke_count;
}
EOF

cat >"$TMPDIR_ASAN/driver.c" <<'EOF'
#include <assert.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "quicksilver.h"

__attribute__((noinline))
static unsigned char clobber_stack(void) {
    volatile unsigned char junk[16384];
    for (size_t i = 0; i < sizeof(junk); ++i) junk[i] = 0xCC;
    return junk[sizeof(junk) - 1];
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const char* plugin_path = argv[1];

    assert(qs_ext_load_plugin(plugin_path) == 0);
    (void)clobber_stack();

    void* h = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    assert(h != NULL);

    bool (*saved_has)(const char*) = (bool (*)(const char*))dlsym(h, "qs_asan_saved_has");
    int (*saved_invoke)(void) = (int (*)(void))dlsym(h, "qs_asan_saved_invoke");
    int (*saved_reg_late)(void) = (int (*)(void))dlsym(h, "qs_asan_saved_register_late");
    int (*invoke_count)(void) = (int (*)(void))dlsym(h, "qs_asan_invoke_count");
    assert(saved_has && saved_invoke && saved_reg_late && invoke_count);

    // After init returns (still building): has_op works, invoke fails NotFrozen.
    assert(saved_has("asan.saved_op") == true);
    assert(saved_invoke() == -1);

    // After freeze: invoke runs through saved *host, late register fails Frozen.
    assert(qs_ext_freeze() == 0);
    assert(saved_invoke() == 0);
    assert(invoke_count() == 1);
    assert(saved_reg_late() == -1);

    // After shutdown: global registry stays permanently Closed (7b); saved *host sees Closed.
    assert(qs_ext_shutdown() == 0);
    assert(saved_has("asan.saved_op") == false);
    assert(saved_invoke() == -1);
    assert(saved_reg_late() == -1);
    assert(qs_ext_shutdown() == -1);

    printf("OK: ASan/UBSan saved-*host + permanent-Closed harness passed.\n");
    return 0;
}
EOF

cc -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer \
    -shared -fPIC -O1 -I"$ROOT/include" \
    "$TMPDIR_ASAN/plugin.c" -o "$TMPDIR_ASAN/libasan_saved_host$EXT"

cc -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer \
    -O1 -I"$ROOT/include" \
    "$TMPDIR_ASAN/driver.c" "$LIB_PATH" "$RPATH_FLAG" -ldl -o "$TMPDIR_ASAN/driver"

ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0}" \
    "$TMPDIR_ASAN/driver" "$TMPDIR_ASAN/libasan_saved_host$EXT"
