#!/usr/bin/env bash
set -euo pipefail
# C ASan/UBSan harness for the public `qs_ext_*` C ABI lifecycle:
# - Busy `qs_ext_shutdown()` while a reader holds the registry returns -1 leaving both the frozen
#   registry and active runtime untouched so the live reader's op finishes and returns its result.
# - Successful `qs_ext_shutdown()` leaves the global registry permanently Closed (rev 4 addendum 7b).
#
# Note: the C driver is compiled with `-fsanitize=address,undefined` and linked against the
# prebuilt `libquicksilver.{dylib,so}` (uninstrumented ReleaseFast). ASan/UBSan instruments the C
# caller/callback boundary, while runtime assertions verify the lifecycle state transitions.
# Requires `zig-out/lib/libquicksilver.{dylib,so}` (build with `zig build lib`).

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"
UNAME="$(uname -s)"
if [[ "$UNAME" == "Darwin" ]]; then
    LIB_PATH="${QUICKSILVER_LIB:-$ROOT/zig-out/lib/libquicksilver.dylib}"
    RPATH_FLAG="-Wl,-rpath,$(dirname "$LIB_PATH")"
else
    LIB_PATH="${QUICKSILVER_LIB:-$ROOT/zig-out/lib/libquicksilver.so}"
    RPATH_FLAG="-Wl,-rpath,$(dirname "$LIB_PATH")"
fi

if [[ ! -f "$LIB_PATH" ]]; then
    echo "ERROR: libquicksilver not found at $LIB_PATH (run 'zig build lib' first)" >&2
    exit 1
fi

TMPDIR_ASAN="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_ASAN"' EXIT

cat >"$TMPDIR_ASAN/driver.c" <<'EOF'
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "quicksilver.h"

static atomic_int g_entered = 0;
static atomic_int g_shutdown_attempted = 0;
static atomic_int g_worker_result = 0;
static atomic_int g_deinit_calls = 0;
static int g_ud_token = 77;
static void* g_live_arena = NULL;

static void op_deinit(void* ud) {
    assert(ud == &g_ud_token);
    atomic_fetch_add(&g_deinit_calls, 1);
}

static int worker_invoke(QsOpContext* ctx, void* ud) {
    (void)ctx;
    assert(ud == &g_ud_token);
    // If an arena was created on a GPU host, it must remain usable across the Busy shutdown.
    if (g_live_arena != NULL) {
        qs_ext_arena_reset(g_live_arena);
        assert(qs_ext_arena_used(g_live_arena) == 0);
    }
    atomic_store(&g_worker_result, 42);
    return 0;
}

static int holder_invoke(QsOpContext* ctx, void* ud) {
    assert(ud == &g_ud_token);
    atomic_store(&g_entered, 1);
    while (atomic_load(&g_shutdown_attempted) == 0) {
        usleep(1000);
    }
    // After Busy qs_ext_shutdown() returned -1, invoking another op through the live reader
    // must still succeed and return its result.
    int rc = qs_ext_invoke_op("asan.worker", ctx);
    assert(rc == 0);
    return 0;
}

static void* reader_thread(void* arg) {
    (void)arg;
    QsOpContext ctx = {0};
    ctx.abi_version = QS_PLUGIN_ABI_VERSION;
    ctx.backend_kind = QS_BACKEND_METAL;
    int rc = qs_ext_invoke_op("asan.holder", &ctx);
    assert(rc == 0);
    return NULL;
}

int main(void) {
    assert(qs_abi_version() == QUICKSILVER_ABI_VERSION);

    // Optional GPU runtime check: if Metal initializes on this host, hold an arena across Busy
    // shutdown and log which path ran (macOS GPU hosts expect Metal to initialize).
    bool metal_path_ran = false;
    if (qs_ext_init_backend(QS_BACKEND_METAL) == 0) {
        g_live_arena = qs_ext_arena_create(65536);
        assert(g_live_arena != NULL);
        metal_path_ran = true;
    }
    printf("ASan harness: Metal arena path = %s\n", metal_path_ran ? "ACTIVE" : "SKIPPED (no Metal device)");

    QsOpDesc d_worker = {0};
    d_worker.abi_version = QS_PLUGIN_ABI_VERSION;
    d_worker.backends_mask = QS_BACKEND_MASK_ALL;
    d_worker.flags = QS_OP_FLAG_DETERMINISTIC;
    d_worker.name = "asan.worker";
    d_worker.userdata = &g_ud_token;
    d_worker.invoke = worker_invoke;
    d_worker.deinit = op_deinit;
    assert(qs_ext_register_op(&d_worker) == 0);

    QsOpDesc d_holder = d_worker;
    d_holder.name = "asan.holder";
    d_holder.invoke = holder_invoke;
    d_holder.deinit = NULL; // P21 borrower hold on same userdata
    assert(qs_ext_register_op(&d_holder) == 0);

    // Rev 4 addendum 7c: deinit != NULL with userdata == NULL is refused.
    QsOpDesc d_bad = d_worker;
    d_bad.name = "asan.bad_null_ud";
    d_bad.userdata = NULL;
    assert(qs_ext_register_op(&d_bad) == -1);

    assert(qs_ext_freeze() == 0);

    pthread_t th;
    assert(pthread_create(&th, NULL, reader_thread, NULL) == 0);
    while (atomic_load(&g_entered) == 0) {
        usleep(1000);
    }

    // Owners-audit blocker: Busy shutdown must return -1 without touching registry or runtime.
    assert(qs_ext_shutdown() == -1);
    assert(strstr(qs_ext_last_error(), "busy") != NULL);
    assert(atomic_load(&g_deinit_calls) == 0);

    atomic_store(&g_shutdown_attempted, 1);
    assert(pthread_join(th, NULL) == 0);
    assert(atomic_load(&g_worker_result) == 42);

    if (g_live_arena != NULL) {
        qs_ext_arena_destroy(g_live_arena);
        g_live_arena = NULL;
    }

    // Retry succeeds now that all readers exited; deduped userdata deinit runs once.
    assert(qs_ext_shutdown() == 0);
    assert(atomic_load(&g_deinit_calls) == 1);

    // Rev 4 addendum 7b + closed-registry last-error contract: global registry stays permanently
    // Closed after shutdown and every registry read/write call returns -1 with a "closed" error.
    assert(qs_ext_shutdown() == -1);
    assert(strstr(qs_ext_last_error(), "closed") != NULL);
    assert(qs_ext_freeze() == -1);
    assert(strstr(qs_ext_last_error(), "closed") != NULL);
    assert(qs_ext_has_op("asan.worker") == -1);
    assert(strstr(qs_ext_last_error(), "closed") != NULL);
    size_t op_cnt = 999;
    assert(qs_ext_op_count(&op_cnt) == -1);
    assert(op_cnt == 0);
    assert(strstr(qs_ext_last_error(), "closed") != NULL);
    size_t cnt = 0, req = 0;
    assert(qs_ext_list_ops(NULL, 0, &cnt, &req) == -1);
    assert(strstr(qs_ext_last_error(), "closed") != NULL);
    assert(qs_ext_register_op(&d_worker) == -1);
    assert(strstr(qs_ext_last_error(), "closed") != NULL);
    QsOpContext ctx = {0};
    ctx.abi_version = QS_PLUGIN_ABI_VERSION;
    ctx.backend_kind = QS_BACKEND_METAL;
    assert(qs_ext_invoke_op("asan.worker", &ctx) == -1);
    assert(strstr(qs_ext_last_error(), "closed") != NULL);

    printf("OK: ASan/UBSan Busy-shutdown + permanent-Closed C ABI harness passed.\n");
    return 0;
}
EOF

cc -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer \
    -O1 -pthread -I"$ROOT/include" \
    "$TMPDIR_ASAN/driver.c" "$LIB_PATH" "$RPATH_FLAG" -o "$TMPDIR_ASAN/driver"

ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0}" "$TMPDIR_ASAN/driver"
