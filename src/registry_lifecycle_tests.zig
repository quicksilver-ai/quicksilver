//! Lifecycle, concurrency, and failure-mode tests for `quicksilver.ext.Registry` and
//! write-once `BackendRegistry` slots (Epic #263, Step 1 #264).
//!
//! Every test below targets a defect path from the 40-path lifecycle audit:
//! - Phase discipline (`NotFrozen`, `Frozen`, duplicate/override refusal, `unregister_op == -1`)
//! - P19 / P20 / P24 / P29: 8-reader / 1-deinit kill race (designed to run under ThreadSanitizer)
//! - P21: deduplicated `(deinit_fn, userdata)` LIFO callbacks
//! - P23: rollback on failed plugin init and ABI mismatch
//! - P26: helper-thread registration of plugin code into another registry -> `WrongRegistry`
//! - P27: self-shutdown from inside `invokeOp` -> `Busy`
//! - P29: `listOpNames` copies into caller buffer and survives `deinit()`
//! - P38: write-once backend plugin slot -> `AlreadyLoaded` on second load

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const ext = qs.ext;

comptime {
    _ = ext.plugin_registry;
}

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = if (builtin.os.tag == .macos) 0x4 else 0x0;

fn dylibSuffix() []const u8 {
    return if (builtin.os.tag == .macos) ".dylib" else ".so";
}

fn compileSharedC(
    allocator: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    root: []const u8,
    stem: []const u8,
    c_src: []const u8,
) ![:0]u8 {
    const src_rel = try std.fmt.allocPrint(allocator, "{s}.c", .{stem});
    defer allocator.free(src_rel);
    const out_rel = try std.fmt.allocPrint(allocator, "lib{s}{s}", .{ stem, dylibSuffix() });
    defer allocator.free(out_rel);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = src_rel, .data = c_src });

    const src_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, src_rel });
    defer allocator.free(src_path);
    const out_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, out_rel }, 0);
    errdefer allocator.free(out_path);

    const res = try std.process.run(allocator, std.testing.io, .{
        .argv = &.{ "cc", "-shared", "-fPIC", "-O2", "-pthread", "-Iinclude", src_path, "-o", out_path },
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) {
        std.debug.print("cc failed compiling {s}:\n{s}\n", .{ src_rel, res.stderr });
        return error.CompileFailed;
    }
    return out_path;
}

test "registry_lifecycle: phase discipline, override refusal, duplicate refusal, and unregister_op stub" {
    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    const reg = try ext.Registry.create(std.testing.allocator);
    defer reg.deinit() catch unreachable;

    try std.testing.expectEqual(ext.RegistryPhase.building, reg.phase());

    // Forbidden legacy override flag bit (1 << 3) must be refused.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC | (1 << 3),
        .name = "lc.override_bad",
        .invoke = Dummy.invoke,
    }));

    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "lc.op1",
        .invoke = Dummy.invoke,
    });

    // Duplicate registration must fail.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "lc.op1",
        .invoke = Dummy.invoke,
    }));

    // Value queries work during `.building`.
    try std.testing.expect(reg.hasOp("lc.op1"));
    try std.testing.expectEqual(@as(usize, 1), reg.opCount());

    // Host `unregister_op` stub always returns -1.
    const host = reg.hostApi();
    try std.testing.expectEqual(@as(c_int, -1), host.unregister_op(host.registry, "lc.op1"));
    try std.testing.expect(reg.hasOp("lc.op1"));

    // Invoking while `.building` returns `Error.NotFrozen`.
    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try std.testing.expectError(qs.Error.NotFrozen, reg.invokeOp("lc.op1", &ctx));

    // Explicit freeze transitions one-way to `.frozen`.
    try reg.freeze();
    try std.testing.expectEqual(ext.RegistryPhase.frozen, reg.phase());
    // Idempotent second freeze succeeds.
    try reg.freeze();

    // Registering or loading after freeze returns `Error.Frozen`.
    try std.testing.expectError(qs.Error.Frozen, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "lc.op2",
        .invoke = Dummy.invoke,
    }));
    try std.testing.expectError(qs.Error.Frozen, reg.loadPlugin("/nonexistent/plugin.dylib"));
    try std.testing.expectError(qs.Error.Frozen, reg.loadPluginsFromDir("/nonexistent/dir"));
    try std.testing.expectError(qs.Error.Frozen, reg.loadFromEnv());

    // Host `register_op` after freeze returns -1.
    const post_desc: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "lc.op3",
        .invoke = Dummy.invoke,
    };
    try std.testing.expectEqual(@as(c_int, -1), host.register_op(host.registry, &post_desc));

    // Invoking after freeze succeeds.
    try reg.invokeOp("lc.op1", &ctx);
}

test "registry_lifecycle: P21 deduped (deinit_fn, userdata) LIFO and P27 self-shutdown returns Busy" {
    const State = struct {
        deinit_a_calls: usize = 0,
        deinit_b_calls: usize = 0,
        deinit_order: [4]u8 = .{ 0, 0, 0, 0 },
        deinit_order_len: usize = 0,
        self_shutdown_err: ?qs.Error = null,
        invoke_calls: usize = 0,
        reg: *ext.Registry = undefined,

        fn deinitA(ud: ?*anyopaque) callconv(.c) void {
            const st: *@This() = @ptrCast(@alignCast(ud.?));
            st.deinit_a_calls += 1;
            if (st.deinit_order_len < st.deinit_order.len) {
                st.deinit_order[st.deinit_order_len] = 'A';
                st.deinit_order_len += 1;
            }
        }

        fn deinitB(ud: ?*anyopaque) callconv(.c) void {
            const st: *@This() = @ptrCast(@alignCast(ud.?));
            st.deinit_b_calls += 1;
            if (st.deinit_order_len < st.deinit_order.len) {
                st.deinit_order[st.deinit_order_len] = 'B';
                st.deinit_order_len += 1;
            }
        }

        fn invokeSelfShutdown(_: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const st: *@This() = @ptrCast(@alignCast(ud.?));
            st.invoke_calls += 1;
            if (st.reg.deinit()) |_| {
                st.self_shutdown_err = null;
            } else |err| {
                st.self_shutdown_err = err;
            }
            return 0;
        }
    };

    const reg = try ext.Registry.create(std.testing.allocator);
    var st: State = .{ .reg = reg };

    // Two ops share the exact (deinitA, &st) pair; a third uses (deinitB, &st).
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p21.first",
        .userdata = @ptrCast(&st),
        .invoke = State.invokeSelfShutdown,
        .deinit = State.deinitA,
    });
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p21.second_same_pair",
        .userdata = @ptrCast(&st),
        .invoke = State.invokeSelfShutdown,
        .deinit = State.deinitA,
    });
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p21.third_distinct_fn",
        .userdata = @ptrCast(&st),
        .invoke = State.invokeSelfShutdown,
        .deinit = State.deinitB,
    });
    try reg.freeze();

    // P27: self-shutdown from inside invoke must return Error.Busy without freeing anything.
    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try reg.invokeOp("p21.first", &ctx);
    try std.testing.expectEqual(@as(usize, 1), st.invoke_calls);
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.Busy), st.self_shutdown_err);
    try std.testing.expectEqual(@as(usize, 0), st.deinit_a_calls);
    try std.testing.expectEqual(@as(usize, 0), st.deinit_b_calls);

    // Entry remains live and invocable after failed Busy deinit.
    try reg.invokeOp("p21.second_same_pair", &ctx);
    try std.testing.expectEqual(@as(usize, 2), st.invoke_calls);

    // Explicit reader pin also makes deinit return Busy.
    try reg.enterReader();
    try std.testing.expectError(qs.Error.Busy, reg.deinit());
    reg.leaveReader();

    // Final deinit succeeds and invokes each unique (deinit_fn, userdata) pair ONCE in LIFO order.
    try reg.deinit();
    try std.testing.expectEqual(@as(usize, 1), st.deinit_a_calls);
    try std.testing.expectEqual(@as(usize, 1), st.deinit_b_calls);
    try std.testing.expectEqualStrings("BA", st.deinit_order[0..st.deinit_order_len]);
}

test "registry_lifecycle: P29 listOpNames copies bytes into caller buffer and survives deinit" {
    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    const reg = try ext.Registry.create(std.testing.allocator);
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p29.alpha",
        .invoke = Dummy.invoke,
    });
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p29.beta",
        .invoke = Dummy.invoke,
    });
    try reg.freeze();

    var total_count: usize = 0;
    const req = try reg.listOpNames(&.{}, &total_count);
    try std.testing.expectEqual(@as(usize, 2), total_count);
    try std.testing.expectEqual(@as(usize, "p29.alpha".len + 1 + "p29.beta".len + 1), req);

    // Small buffer copies as many complete NUL-terminated names as fit and reports full requirement.
    var small_buf: [12]u8 = @splat(0xAA);
    var small_count: usize = 0;
    const small_req = try reg.listOpNames(&small_buf, &small_count);
    try std.testing.expectEqual(req, small_req);
    try std.testing.expectEqual(@as(usize, 1), small_count);
    try std.testing.expectEqualStrings("p29.alpha", std.mem.sliceTo(&small_buf, 0));

    // Full copy into caller-owned buffer.
    var full_buf: [64]u8 = @splat(0);
    var full_count: usize = 0;
    const got_req = try reg.listOpNames(&full_buf, &full_count);
    try std.testing.expectEqual(req, got_req);
    try std.testing.expectEqual(@as(usize, 2), full_count);

    // Destroy registry; caller-owned buffer stays completely valid (zero dangling pointers).
    try reg.deinit();

    const first = std.mem.sliceTo(full_buf[0..req], 0);
    const second = std.mem.sliceTo(full_buf[first.len + 1 .. req], 0);
    try std.testing.expectEqualStrings("p29.alpha", first);
    try std.testing.expectEqualStrings("p29.beta", second);
}

test "registry_lifecycle: fake plugin dylib counters, init host callbacks, deduped deinit, LIFO shutdown, and rollback" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const good_src =
        \\#include <stdint.h>
        \\#include <stdatomic.h>
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\
        \\typedef struct Counters {
        \\    int init_calls;
        \\    int shutdown_calls;
        \\    int invoke_calls;
        \\    int deinit_calls;
        \\    int has_before;
        \\    int has_after;
        \\    int init_invoke_rc;
        \\    int init_unreg_rc;
        \\} Counters;
        \\
        \\static Counters g_c = {0};
        \\static int g_ud1 = 1;
        \\static int g_ud2 = 2;
        \\
        \\const Counters* qs_test_counters(void) { return &g_c; }
        \\
        \\static int fake_invoke(QsOpContext* ctx, void* ud) {
        \\    (void)ctx; (void)ud;
        \\    g_c.invoke_calls += 1;
        \\    return 0;
        \\}
        \\
        \\static void fake_deinit(void* ud) {
        \\    (void)ud;
        \\    g_c.deinit_calls += 1;
        \\}
        \\
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* out_info) {
        \\    g_c.init_calls += 1;
        \\    g_c.has_before = host->has_op(host->registry, "fake.op_a") ? 1 : 0;
        \\
        \\    QsOpDesc d1 = {0};
        \\    d1.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d1.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d1.min_inputs = 0; d1.max_inputs = 1; d1.num_outputs = 0;
        \\    d1.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d1.name = "fake.op_a";
        \\    d1.userdata = &g_ud1;
        \\    d1.invoke = fake_invoke;
        \\    d1.deinit = fake_deinit;
        \\    if (host->register_op(host->registry, &d1) != 0) return -10;
        \\
        \\    g_c.has_after = host->has_op(host->registry, "fake.op_a") ? 1 : 0;
        \\
        \\    // Same (fake_deinit, &g_ud1) pair -> must be deduped to 1 deinit call (P21).
        \\    QsOpDesc d2 = d1;
        \\    d2.name = "fake.op_b";
        \\    if (host->register_op(host->registry, &d2) != 0) return -11;
        \\
        \\    // Distinct userdata -> must be called once separately.
        \\    QsOpDesc d3 = d1;
        \\    d3.name = "fake.op_c";
        \\    d3.userdata = &g_ud2;
        \\    if (host->register_op(host->registry, &d3) != 0) return -12;
        \\
        \\    // Calling invoke_op during init must fail (NotFrozen).
        \\    QsOpContext dummy = {0};
        \\    dummy.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    dummy.backend_kind = 0;
        \\    g_c.init_invoke_rc = host->invoke_op(host->registry, "fake.op_a", &dummy);
        \\
        \\    // Calling unregister_op stub must fail with -1.
        \\    g_c.init_unreg_rc = host->unregister_op(host->registry, "fake.op_a");
        \\
        \\    out_info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    out_info->supported_backends_mask = QS_BACKEND_MASK_ALL;
        \\    out_info->name = "fake_good";
        \\    out_info->version = "1.0.0";
        \\    out_info->vendor = "test";
        \\    return 0;
        \\}
        \\
        \\void qs_plugin_shutdown(void) {
        \\    g_c.shutdown_calls += 1;
        \\}
    ;

    const bad_init_src =
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\typedef struct BadCounters { int deinit_calls; int shutdown_calls; } BadCounters;
        \\static BadCounters g_bc = {0};
        \\static int g_ud = 7;
        \\const BadCounters* qs_bad_counters(void) { return &g_bc; }
        \\static int inv(QsOpContext* ctx, void* ud) { (void)ctx; (void)ud; return 0; }
        \\static void dei(void* ud) { (void)ud; g_bc.deinit_calls += 1; }
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "badinit.a"; d.userdata = &g_ud; d.invoke = inv; d.deinit = dei;
        \\    if (host->register_op(host->registry, &d) != 0) return -2;
        \\    d.name = "badinit.b";
        \\    if (host->register_op(host->registry, &d) != 0) return -3;
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    return -1;
        \\}
        \\void qs_plugin_shutdown(void) { g_bc.shutdown_calls += 1; }
    ;

    const bad_abi_src =
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\typedef struct AbiCounters { int deinit_calls; int shutdown_calls; } AbiCounters;
        \\static AbiCounters g_ac = {0};
        \\static int g_ud = 9;
        \\const AbiCounters* qs_abi_counters(void) { return &g_ac; }
        \\static int inv(QsOpContext* ctx, void* ud) { (void)ctx; (void)ud; return 0; }
        \\static void dei(void* ud) { (void)ud; g_ac.deinit_calls += 1; }
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "badabi.a"; d.userdata = &g_ud; d.invoke = inv; d.deinit = dei;
        \\    if (host->register_op(host->registry, &d) != 0) return -2;
        \\    info->abi_version = 99;
        \\    return 0;
        \\}
        \\void qs_plugin_shutdown(void) { g_ac.shutdown_calls += 1; }
    ;

    const good_path = try compileSharedC(allocator, &tmp, root, "fake_good_plugin", good_src);
    defer allocator.free(good_path);
    const bad_init_path = try compileSharedC(allocator, &tmp, root, "fake_bad_init_plugin", bad_init_src);
    defer allocator.free(bad_init_path);
    const bad_abi_path = try compileSharedC(allocator, &tmp, root, "fake_bad_abi_plugin", bad_abi_src);
    defer allocator.free(bad_abi_path);

    const Counters = extern struct {
        init_calls: c_int,
        shutdown_calls: c_int,
        invoke_calls: c_int,
        deinit_calls: c_int,
        has_before: c_int,
        has_after: c_int,
        init_invoke_rc: c_int,
        init_unreg_rc: c_int,
    };
    const PairCounters = extern struct {
        deinit_calls: c_int,
        shutdown_calls: c_int,
    };

    const reg = try ext.Registry.create(allocator);

    // 1. Bad init rolls back both ops (with deduped deinit == 1) and does NOT call shutdown.
    try std.testing.expectError(qs.Error.PluginOpFailed, reg.loadPlugin(bad_init_path));
    try std.testing.expectEqual(@as(usize, 0), reg.opCount());
    try std.testing.expectEqual(@as(usize, 0), reg.pluginCount());
    const bad_init_h = dlopen(bad_init_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const getBadInit: *const fn () callconv(.c) *const PairCounters = @ptrCast(@alignCast(dlsym(bad_init_h, "qs_bad_counters").?));
    try std.testing.expectEqual(@as(c_int, 1), getBadInit().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 0), getBadInit().shutdown_calls);

    // 2. Bad ABI rolls back ops (deinit == 1) and calls shutdown (since init returned 0).
    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadPlugin(bad_abi_path));
    try std.testing.expectEqual(@as(usize, 0), reg.opCount());
    try std.testing.expectEqual(@as(usize, 0), reg.pluginCount());
    const bad_abi_h = dlopen(bad_abi_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const getBadAbi: *const fn () callconv(.c) *const PairCounters = @ptrCast(@alignCast(dlsym(bad_abi_h, "qs_abi_counters").?));
    try std.testing.expectEqual(@as(c_int, 1), getBadAbi().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 1), getBadAbi().shutdown_calls);

    // 3. Good plugin loads cleanly, host->has_op succeeds during init, invoke_op & unregister_op fail.
    try reg.loadPlugin(good_path);
    try std.testing.expectEqual(@as(usize, 1), reg.pluginCount());
    try std.testing.expectEqual(@as(usize, 3), reg.opCount());

    const good_h = dlopen(good_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const getGood: *const fn () callconv(.c) *const Counters = @ptrCast(@alignCast(dlsym(good_h, "qs_test_counters").?));
    try std.testing.expectEqual(@as(c_int, 1), getGood().init_calls);
    try std.testing.expectEqual(@as(c_int, 0), getGood().has_before);
    try std.testing.expectEqual(@as(c_int, 1), getGood().has_after);
    try std.testing.expectEqual(@as(c_int, -1), getGood().init_invoke_rc);
    try std.testing.expectEqual(@as(c_int, -1), getGood().init_unreg_rc);
    try std.testing.expectEqual(@as(c_int, 0), getGood().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 0), getGood().shutdown_calls);

    // Duplicate load into the same registry is refused.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.loadPlugin(good_path));

    // Loading the same plugin image into a second registry while reg owns it returns WrongRegistry.
    const other = try ext.Registry.create(allocator);
    defer other.deinit() catch unreachable;
    try std.testing.expectError(qs.Error.WrongRegistry, other.loadPlugin(good_path));

    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try std.testing.expectError(qs.Error.NotFrozen, reg.invokeOp("fake.op_a", &ctx));

    try reg.freeze();
    try reg.invokeOp("fake.op_a", &ctx);
    try std.testing.expectEqual(@as(c_int, 1), getGood().invoke_calls);

    // Live reader makes deinit return Busy without calling deinit/shutdown.
    try reg.enterReader();
    try std.testing.expectError(qs.Error.Busy, reg.deinit());
    try std.testing.expectEqual(@as(c_int, 0), getGood().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 0), getGood().shutdown_calls);
    try reg.invokeOp("fake.op_b", &ctx);
    try std.testing.expectEqual(@as(c_int, 2), getGood().invoke_calls);
    reg.leaveReader();

    // Clean deinit runs deduped deinit (2 distinct pairs, NOT 3) and shutdown (1).
    try reg.deinit();
    try std.testing.expectEqual(@as(c_int, 2), getGood().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 1), getGood().shutdown_calls);
}

test "registry_lifecycle: failing plugin in directory reports error naming its path" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    try tmp.dir.createDirPath(std.testing.io, "scan_dir");
    const broken_name = try std.fmt.allocPrint(allocator, "scan_dir/99_broken{s}", .{dylibSuffix()});
    defer allocator.free(broken_name);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = broken_name,
        .data = "not a valid shared object",
    });

    const scan_dir_path = try std.fmt.allocPrint(allocator, "{s}/scan_dir", .{root});
    defer allocator.free(scan_dir_path);

    const reg = try ext.Registry.create(allocator);
    defer reg.deinit() catch unreachable;

    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadPluginsFromDir(scan_dir_path));
    const msg = ext.lastRegistryError();
    try std.testing.expect(std.mem.indexOf(u8, msg, "99_broken") != null);
}

test "registry_lifecycle: P26 helper-thread plugin registration into another registry returns WrongRegistry" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const helper_src =
        \\#include <pthread.h>
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\
        \\typedef int (*TargetRegFn)(void* target, const QsOpDesc* desc);
        \\static TargetRegFn g_target_fn = NULL;
        \\static void* g_target_reg = NULL;
        \\static int g_helper_rc = 0;
        \\
        \\void qs_test_set_foreign_target(TargetRegFn fn, void* target) {
        \\    g_target_fn = fn;
        \\    g_target_reg = target;
        \\    g_helper_rc = 0;
        \\}
        \\
        \\int qs_test_helper_rc(void) { return g_helper_rc; }
        \\
        \\static int plugin_code_invoke(QsOpContext* ctx, void* ud) {
        \\    (void)ctx; (void)ud;
        \\    return 0;
        \\}
        \\
        \\static void* helper_thread_main(void* arg) {
        \\    (void)arg;
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "p26.foreign_from_helper";
        \\    d.invoke = plugin_code_invoke;
        \\    if (g_target_fn && g_target_reg) {
        \\        g_helper_rc = g_target_fn(g_target_reg, &d);
        \\    }
        \\    return NULL;
        \\}
        \\
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc own = {0};
        \\    own.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    own.backends_mask = QS_BACKEND_MASK_ALL;
        \\    own.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    own.name = "p26.own_op";
        \\    own.invoke = plugin_code_invoke;
        \\    if (host->register_op(host->registry, &own) != 0) return -1;
        \\
        \\    pthread_t th;
        \\    if (pthread_create(&th, NULL, helper_thread_main, NULL) != 0) return -2;
        \\    pthread_join(th, NULL);
        \\
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    info->name = "p26_helper";
        \\    return 0;
        \\}
    ;

    const helper_path = try compileSharedC(allocator, &tmp, root, "fake_p26_helper", helper_src);
    defer allocator.free(helper_path);

    const Bridge = struct {
        fn registerWrongCheck(target_raw: ?*anyopaque, desc: ?*const ext.QsOpDesc) callconv(.c) c_int {
            const target: *ext.Registry = @ptrCast(@alignCast(target_raw.?));
            if (target.registerOp(desc.?.*)) |_| {
                return 0;
            } else |err| {
                return if (err == qs.Error.WrongRegistry) 42 else -1;
            }
        }
    };

    const reg_owner = try ext.Registry.create(allocator);
    defer reg_owner.deinit() catch unreachable;
    const reg_foreign = try ext.Registry.create(allocator);
    defer reg_foreign.deinit() catch unreachable;

    // Pre-open to wire the foreign target callback before loadPlugin invokes qs_plugin_init.
    const h = dlopen(helper_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const TargetFn = *const fn (?*anyopaque, ?*const ext.QsOpDesc) callconv(.c) c_int;
    const setTarget: *const fn (TargetFn, ?*anyopaque) callconv(.c) void =
        @ptrCast(@alignCast(dlsym(h, "qs_test_set_foreign_target").?));
    const getRc: *const fn () callconv(.c) c_int =
        @ptrCast(@alignCast(dlsym(h, "qs_test_helper_rc").?));

    setTarget(Bridge.registerWrongCheck, @ptrCast(reg_foreign));

    try reg_owner.loadPlugin(helper_path);
    try std.testing.expectEqual(@as(c_int, 42), getRc());
    try std.testing.expect(reg_owner.hasOp("p26.own_op"));
    try std.testing.expect(!reg_foreign.hasOp("p26.foreign_from_helper"));
}

test "registry_lifecycle: P38 write-once backend plugin slot returns AlreadyLoaded on second load" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const backend_a_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\static const char* dummy_err(void) { return ""; }
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "fake_hip_first",
        \\    .version = "0.1.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = &g_vt;
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;

    const backend_b_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\static const char* dummy_err(void) { return ""; }
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "fake_hip_second",
        \\    .version = "0.2.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = &g_vt;
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;

    const path_a = try compileSharedC(allocator, &tmp, root, "fake_backend_hip_a", backend_a_src);
    defer allocator.free(path_a);
    const path_b = try compileSharedC(allocator, &tmp, root, "fake_backend_hip_b", backend_b_src);
    defer allocator.free(path_b);

    const first_kind = try qs.BackendRegistry.loadBackendPlugin(path_a);
    try std.testing.expectEqual(qs.BackendKind.hip, first_kind);
    try std.testing.expectEqualStrings("fake_hip_first", qs.BackendRegistry.loadedBackendName(.hip).?);

    // Second load of the same backend kind must fail with AlreadyLoaded and preserve first slot.
    try std.testing.expectError(qs.Error.AlreadyLoaded, qs.BackendRegistry.loadBackendPlugin(path_b));
    try std.testing.expectError(qs.Error.AlreadyLoaded, qs.BackendRegistry.loadBackendPlugin(path_a));
    try std.testing.expectEqualStrings("fake_hip_first", qs.BackendRegistry.loadedBackendName(.hip).?);
}

test "registry_lifecycle: P19/P20/P24/P29 8-reader vs 1-deinit kill race" {
    const Race = struct {
        reg: *ext.Registry,
        stop: std.atomic.Value(bool) = .init(false),
        invoke_ok: std.atomic.Value(usize) = .init(0),
        list_ok: std.atomic.Value(usize) = .init(0),
        closed_or_not_frozen: std.atomic.Value(usize) = .init(0),
        busy_seen: std.atomic.Value(usize) = .init(0),
        unexpected_err: std.atomic.Value(usize) = .init(0),

        fn opInvoke(_: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const counter: *std.atomic.Value(usize) = @ptrCast(@alignCast(ud.?));
            _ = counter.fetchAdd(1, .monotonic);
            return 0;
        }

        fn readerThread(self: *@This()) void {
            var ctx: ext.QsOpContext = .{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backend_kind = 0,
            };
            var buf: [128]u8 = undefined;
            var cnt: usize = 0;

            while (!self.stop.load(.acquire)) {
                if (self.reg.invokeOp("race.op", &ctx)) |_| {
                    _ = self.invoke_ok.fetchAdd(1, .monotonic);
                } else |err| switch (err) {
                    qs.Error.Closed, qs.Error.NotFrozen => {
                        _ = self.closed_or_not_frozen.fetchAdd(1, .monotonic);
                    },
                    else => {
                        _ = self.unexpected_err.fetchAdd(1, .monotonic);
                    },
                }

                if (self.reg.listOpNames(&buf, &cnt)) |_| {
                    _ = self.list_ok.fetchAdd(1, .monotonic);
                } else |err| switch (err) {
                    qs.Error.Closed => {
                        _ = self.closed_or_not_frozen.fetchAdd(1, .monotonic);
                    },
                    else => {
                        _ = self.unexpected_err.fetchAdd(1, .monotonic);
                    },
                }

                _ = self.reg.hasOp("race.op");
                _ = self.reg.opCount();
            }
        }
    };

    // Part A: Heap Registry 8-reader vs 1-deinit contention (busy while live, clean after release).
    {
        const reg = try ext.Registry.create(std.testing.allocator);
        var counter: std.atomic.Value(usize) = .init(0);
        try reg.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = "race.op",
            .userdata = @ptrCast(&counter),
            .invoke = Race.opInvoke,
        });
        try reg.freeze();

        // Keep one sentinel reader pinned during contention so heap `reg` cannot be destroyed
        // before the 8 worker threads finish, while hammering `deinit()` concurrently.
        try reg.enterReader();
        var state: Race = .{ .reg = reg };
        var threads: [8]std.Thread = undefined;
        for (&threads) |*t| {
            t.* = try std.Thread.spawn(.{}, Race.readerThread, .{&state});
        }

        for (0..500) |_| {
            if (reg.deinit()) |_| {
                _ = state.unexpected_err.fetchAdd(1, .monotonic);
            } else |err| {
                if (err == qs.Error.Busy) {
                    _ = state.busy_seen.fetchAdd(1, .monotonic);
                } else {
                    _ = state.unexpected_err.fetchAdd(1, .monotonic);
                }
            }
        }

        state.stop.store(true, .release);
        for (&threads) |*t| t.join();
        reg.leaveReader();

        try std.testing.expectEqual(@as(usize, 0), state.unexpected_err.load(.acquire));
        try std.testing.expectEqual(@as(usize, 500), state.busy_seen.load(.acquire));
        try std.testing.expect(state.invoke_ok.load(.acquire) > 0);
        try std.testing.expect(state.list_ok.load(.acquire) > 0);

        try reg.deinit();
    }

    // Part B: True unguarded 8-reader vs 1-deinit kill race on static globalRegistry() across rounds.
    // Every round races 8 readers doing invokeOp + listOpNames against 1 killer calling
    // shutdownGlobalRegistry() until CAS 0 -> CLOSED_BIT wins (zero UAF / zero TSan race).
    {
        try ext.shutdownGlobalRegistry();
        defer ext.shutdownGlobalRegistry() catch unreachable;

        const g = ext.globalRegistry();
        var counter: std.atomic.Value(usize) = .init(0);

        for (0..8) |_| {
            try g.registerOp(.{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backends_mask = ext.QS_BACKEND_MASK_ALL,
                .min_inputs = 0,
                .max_inputs = 0,
                .num_outputs = 0,
                .flags = ext.QS_OP_FLAG_DETERMINISTIC,
                .name = "race.op",
                .userdata = @ptrCast(&counter),
                .invoke = Race.opInvoke,
            });
            try g.freeze();

            var state: Race = .{ .reg = g };
            var threads: [8]std.Thread = undefined;
            for (&threads) |*t| {
                t.* = try std.Thread.spawn(.{}, Race.readerThread, .{&state});
            }

            // Hammer shutdownGlobalRegistry until it either wins mid-race or after readers stop.
            var killed = false;
            var attempts: usize = 0;
            while (attempts < 4000 and !killed) : (attempts += 1) {
                if (ext.shutdownGlobalRegistry()) |_| {
                    killed = true;
                } else |err| {
                    if (err == qs.Error.Busy) {
                        _ = state.busy_seen.fetchAdd(1, .monotonic);
                    } else {
                        _ = state.unexpected_err.fetchAdd(1, .monotonic);
                    }
                }
            }

            state.stop.store(true, .release);
            for (&threads) |*t| t.join();

            if (!killed) {
                try ext.shutdownGlobalRegistry();
            }

            try std.testing.expectEqual(@as(usize, 0), state.unexpected_err.load(.acquire));
            try std.testing.expectEqual(ext.RegistryPhase.building, g.phase());
            try std.testing.expectEqual(@as(usize, 0), g.opCount());
        }
    }
}
