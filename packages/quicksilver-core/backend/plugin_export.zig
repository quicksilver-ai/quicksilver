// SPDX-License-Identifier: Apache-2.0
//! Quicksilver-internal C ABI backend plugin exporter (`#1747` PR 2, B1).
//!
//! This module is NEVER exported via `b.addModule` or `packages/quicksilver-core/root.zig` (`quicksilver`), so external
//! packages importing `quicksilver` cannot construct callable C ABI compute-encoder function
//! pointers (`enc_set_kernel`, `enc_launch_blocks`, `enc_replay_batch`, ...) from any Zig
//! `hal.VTable`. It is wired strictly into the 4 standalone backend plugin shared-library builds
//! (`quickmetal`, `quickcuda`, `quickrdna4`, `quickhip`) and internal Quicksilver tests.

const std = @import("std");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");

const hal = qs.backend;
const reg = qs.BackendRegistry;
const Error = qs.Error;
const MathMode = qs.MathMode;
const BackendKind = hal.BackendKind;
const DeviceInfo = hal.DeviceInfo;
const MemoryDomain = hal.MemoryDomain;
const KernelLanguage = hal.KernelLanguage;
const ReplayCmd = hal.ReplayCmd;
const ReplayBind = hal.ReplayBind;
const ReplayPatchTensor = hal.ReplayPatchTensor;
const CmdCompletedFn = hal.CmdCompletedFn;
const VTable = hal.VTable;
const RawEncVt = raw_enc.Table(Error, ReplayCmd, ReplayBind, ReplayPatchTensor);

const QsBackendConfig = reg.QsBackendConfig;
const QsBackendDeviceInfo = reg.QsBackendDeviceInfo;
const QsBackendRawBuffer = reg.QsBackendRawBuffer;
const QsBackendCompiledKernel = reg.QsBackendCompiledKernel;
const QsBackendFnConstant = reg.QsBackendFnConstant;
const QsBackendPrecompiledEntry = reg.QsBackendPrecompiledEntry;
const QsBackendTiming = reg.QsBackendTiming;
const QsBackendVTable = reg.QsBackendVTable;
const SlotMapping = reg.SlotMapping;
const SLOT_MAP = reg.SLOT_MAP;

/// Single-owner C ABI plugin entry point exporter (#787).
/// Exports `INIT_SYMBOL_V3` (`backend_catalog.PLUGIN_INIT_SYMBOL`) via `@export`, forwarding
/// directly to `copyOutPluginInit` so backend packages never duplicate the symbol name or body.
pub fn exportPluginInit(comptime c_vtable_ptr: *const QsBackendVTable) void {
    const Exported = struct {
        fn init(
            out_vt_opt: ?*QsBackendVTable,
            out_cap: u32,
            out_written_opt: ?*u32,
            out_abi_version_opt: ?*u32,
        ) callconv(.c) c_int {
            return reg.copyOutPluginInit(c_vtable_ptr, out_vt_opt, out_cap, out_written_opt, out_abi_version_opt);
        }
    };
    comptime {
        if (!std.mem.eql(u8, reg.INIT_SYMBOL_V3, "qs_backend_plugin_init_v3")) {
            @compileError("exportPluginInit symbol literal drifted from backend_catalog.PLUGIN_INIT_SYMBOL");
        }
    }
    @export(&Exported.init, .{ .name = "qs_backend_plugin_init_v3" });
}

/// Generates the single C ABI exporter function for `row`, bound exclusively to
/// `hal.VTable.<row.hal_name>` (or `RawEncVt.<row.hal_name>`) so cross-wiring same-signature
/// slots is impossible.
fn expSlotAdapter(comptime vt: *const VTable, comptime row: SlotMapping) @FieldType(QsBackendVTable, row.c_name) {
    const raw_field = if (comptime reg.isRawEncSlot(row))
        @field(RawEncVt.unwrap(vt._raw_enc_vt), row.hal_name)
    else
        @field(vt, row.hal_name);
    const hal_fn = if (comptime reg.isOptionalHalSlot(row))
        raw_field orelse return null
    else
        raw_field;
    const S = struct {
        fn callDeviceInitDefault(cfg_opt: ?*const QsBackendConfig, out_info_opt: ?*QsBackendDeviceInfo, out_dev_opt: ?*?*anyopaque) callconv(.c) c_int {
            const c_cfg = cfg_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            const out_info = out_info_opt orelse return reg.QS_BACKEND_INIT_ERR_DEVICE_INFO;
            const out_dev = out_dev_opt orelse return reg.QS_BACKEND_INIT_ERR_NO_DEVICE;
            var di: DeviceInfo = .{};
            const raw = hal_fn(.{
                .flags = c_cfg.flags,
                .metal_language_version = c_cfg.metal_language_version,
            }, &di) catch |err| return reg.mapInitErr(err);
            var safe_name = di.name_buf;
            safe_name[safe_name.len - 1] = 0;
            var safe_arch = di.arch_name_buf;
            safe_arch[safe_arch.len - 1] = 0;
            const obs = di.observation;
            out_info.* = .{
                .backend = @backingInt(vt.kind),
                .name = safe_name,
                .arch_name = safe_arch,
                .max_buffer_bytes = if (vt.kind == .metal) obs.max_buffer_length else di.max_buffer_bytes,
                .recommended_working_set_bytes = if (vt.kind == .metal) obs.recommended_working_set_size else di.recommended_working_set_bytes,
                .memory_size_bytes = di.memory_size_bytes,
                .shared_mem_per_block_bytes = di.shared_mem_per_block_bytes,
                .max_threads_per_block = di.max_threads_per_block,
                .warp_size = di.warp_size,
                .api_version = di.api_version,
                .iogpu_resource_limit = if (vt.kind == .metal) obs.iogpu_resource_limit else di.resource_limit,
                .gpu_core_count = di.gpu_core_count,
                .os_major = obs.os_major,
                .os_minor = obs.os_minor,
                .os_patch = obs.os_patch,
                .has_unified_memory = if (di.has_unified_memory) 1 else 0,
                .matrix_accel = @backingInt(di.matrix_accel),
                .supports_apple7 = obs.supports_apple7,
                .supports_apple8 = obs.supports_apple8,
                .supports_apple9 = obs.supports_apple9,
                .supports_apple10 = obs.supports_apple10,
                .supports_metal3 = obs.supports_metal3,
                .supports_residency_sets = obs.supports_residency_sets,
                .os_at_least_macos_15 = obs.os_at_least_macos_15,
                .os_at_least_macos_26 = obs.os_at_least_macos_26,
                .os_at_least_macos_26_2 = obs.os_at_least_macos_26_2,
                .os_at_least_macos_27 = obs.os_at_least_macos_27,
            };
            out_dev.* = raw;
            return reg.QS_BACKEND_INIT_OK;
        }
        fn callVoid1(a_opt: ?*anyopaque) callconv(.c) void {
            const a = a_opt orelse return;
            hal_fn(a);
        }
        fn callDeviceArchName(d_opt: ?*anyopaque, out_buf_opt: ?[*]u8, cap: usize) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const out_buf = out_buf_opt orelse return -1;
            if (cap == 0) return -1;
            const s = hal_fn(d, out_buf[0..cap]);
            if (s.len == 0) {
                out_buf[0] = 0;
                return 0;
            }
            const n = @min(s.len, cap - 1);
            if (s.ptr != out_buf) {
                @memcpy(out_buf[0..n], s[0..n]);
            }
            out_buf[n] = 0;
            return @intCast(@min(n, @as(usize, std.math.maxInt(c_int))));
        }
        fn callCaptureStart(d_opt: ?*anyopaque, path_opt: ?[*:0]const u8) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const path_slice: [:0]const u8 = if (path_opt) |p| std.mem.span(p) else "";
            hal_fn(d, path_slice) catch return -1;
            return 0;
        }
        fn callCreateHandle(parent_opt: ?*anyopaque, out_h_opt: ?*?*anyopaque) callconv(.c) c_int {
            const parent = parent_opt orelse return -1;
            const out_h = out_h_opt orelse return -1;
            out_h.* = hal_fn(parent) catch return -1;
            return 0;
        }
        fn callVoid2(a_opt: ?*anyopaque, b_opt: ?*anyopaque) callconv(.c) void {
            const a = a_opt orelse return;
            const b = b_opt orelse return;
            hal_fn(a, b);
        }
        fn callBufferAlloc(d_opt: ?*anyopaque, len: usize, dom: u8, out_b_opt: ?*QsBackendRawBuffer) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const out_b = out_b_opt orelse return -1;
            const md = std.enums.fromInt(MemoryDomain, dom) orelse return -1;
            const rb = hal_fn(d, len, md) catch return -1;
            out_b.* = .{ .raw = rb.raw, .host_ptr = rb.host_ptr, .len = rb.len, .domain = @backingInt(rb.domain) };
            return 0;
        }
        fn callBufferWrap(d_opt: ?*anyopaque, ptr_opt: ?*anyopaque, len: usize, out_b_opt: ?*?*anyopaque) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const ptr = ptr_opt orelse return -1;
            const out_b = out_b_opt orelse return -1;
            out_b.* = hal_fn(d, ptr, len) catch return -1;
            return 0;
        }
        fn callBufferRetain(b_opt: ?*anyopaque) callconv(.c) ?*anyopaque {
            const b = b_opt orelse return null;
            return hal_fn(b);
        }
        fn callCopyH2D(s_opt: ?*anyopaque, dst_opt: ?*anyopaque, dst_host_ptr: ?[*]u8, dst_len: usize, off: usize, src_opt: ?[*]const u8, len: usize) callconv(.c) c_int {
            if (len == 0) return 0;
            const s = s_opt orelse return -1;
            const dst = dst_opt orelse return -1;
            const src = src_opt orelse return -1;
            hal_fn(s, dst, dst_host_ptr, dst_len, off, src[0..len]) catch return -1;
            return 0;
        }
        fn callCopyD2H(s_opt: ?*anyopaque, dst_opt: ?[*]u8, len: usize, src_opt: ?*anyopaque, src_host_ptr: ?[*]const u8, src_len: usize, off: usize) callconv(.c) c_int {
            if (len == 0) return 0;
            const s = s_opt orelse return -1;
            const src = src_opt orelse return -1;
            const dst = dst_opt orelse return -1;
            hal_fn(s, dst[0..len], src, src_host_ptr, src_len, off) catch return -1;
            return 0;
        }
        fn callKernelCompile(d_opt: ?*anyopaque, lang_u: u8, src_opt: ?[*]const u8, src_len: usize, fn_z_opt: ?[*:0]const u8, mm_i: i32, out_k_opt: ?*QsBackendCompiledKernel) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const fn_z = fn_z_opt orelse return -1;
            const out_k = out_k_opt orelse return -1;
            const src_slice: []const u8 = if (src_len == 0)
                ""
            else
                (src_opt orelse return -1)[0..src_len];
            const lang = std.enums.fromInt(KernelLanguage, lang_u) orelse return -1;
            const mm = std.enums.fromInt(MathMode, mm_i) orelse return -1;
            const ck = hal_fn(d, lang, src_slice, std.mem.span(fn_z), mm) catch return -1;
            out_k.* = .{
                .raw = ck.raw,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
                .written_slots = ck.written_slots orelse 0,
                .has_written_slots = if (ck.written_slots != null) 1 else 0,
                ._pad = @splat(0),
            };
            return 0;
        }
        fn callKernelCompileFc(d_opt: ?*anyopaque, lang_u: u8, src_opt: ?[*]const u8, src_len: usize, fn_z_opt: ?[*:0]const u8, mm_i: i32, cs_opt: ?[*]const QsBackendFnConstant, n_cs: u32, out_k_opt: ?*QsBackendCompiledKernel) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const fn_z = fn_z_opt orelse return -1;
            const out_k = out_k_opt orelse return -1;
            const src_slice: []const u8 = if (src_len == 0)
                ""
            else
                (src_opt orelse return -1)[0..src_len];
            const lang = std.enums.fromInt(KernelLanguage, lang_u) orelse return -1;
            const mm = std.enums.fromInt(MathMode, mm_i) orelse return -1;
            const cs = cs_opt orelse return -1;
            if (n_cs == 0) return -1;
            var fc: hal.FnConstants = .{};
            for (cs[0..n_cs]) |c| {
                const c_kind = std.enums.fromInt(hal.FnConstantKind, c.kind) orelse return -1;
                fc.put(.{ .index = c.index, .kind = c_kind, .value = c.value }) catch return -1;
            }
            const ck = hal_fn(d, lang, src_slice, std.mem.span(fn_z), mm, &fc) catch return -1;
            out_k.* = .{
                .raw = ck.raw,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
                .written_slots = ck.written_slots orelse 0,
                .has_written_slots = if (ck.written_slots != null) 1 else 0,
                ._pad = @splat(0),
            };
            return 0;
        }
        fn callKernelRegisterPrecompiled(d_opt: ?*anyopaque, bytes_opt: ?[*]const u8, len: usize, entries_opt: ?[*]const QsBackendPrecompiledEntry, n_entries: usize) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const bytes = if (len == 0) "" else (bytes_opt orelse return -1)[0..len];
            const entries: []const hal.PrecompiledEntry = if (n_entries == 0)
                &.{}
            else
                (entries_opt orelse return -1)[0..n_entries];
            hal_fn(d, bytes, entries) catch return -1;
            return 0;
        }
        fn callKernelRuntimeCompileEntry(d_opt: ?*anyopaque, index: u64, out_total_opt: ?*u64, out_buf_opt: ?[*]u8, cap: usize) callconv(.c) usize {
            const d = d_opt orelse {
                if (out_total_opt) |ot| ot.* = 0;
                return 0;
            };
            var total: u64 = 0;
            const buf: []u8 = if (out_buf_opt) |b| b[0..cap] else &.{};
            const name = hal_fn(d, index, &total, buf);
            if (out_total_opt) |ot| ot.* = total;
            if (out_buf_opt) |b| {
                if (cap > 0) {
                    const n = @min(name.len, cap - 1);
                    if (n > 0 and name.ptr != b) @memcpy(b[0..n], name[0..n]);
                    b[n] = 0;
                    return n;
                }
            }
            return name.len;
        }
        fn callEventValue(e_opt: ?*anyopaque) callconv(.c) u64 {
            const e = e_opt orelse return 0;
            return hal_fn(e);
        }
        fn callEventSignalCpu(e_opt: ?*anyopaque, v: u64) callconv(.c) void {
            const e = e_opt orelse return;
            hal_fn(e, v);
        }
        fn callCmdBegin(s_opt: ?*anyopaque, unret: c_int, out_c_opt: ?*?*anyopaque) callconv(.c) c_int {
            const s = s_opt orelse return -1;
            const out_c = out_c_opt orelse return -1;
            out_c.* = hal_fn(s, unret != 0) catch return -1;
            return 0;
        }
        fn callCmdEventOp(c_opt: ?*anyopaque, e_opt: ?*anyopaque, v: u64) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            const e = e_opt orelse return -1;
            hal_fn(c, e, v) catch return -1;
            return 0;
        }
        fn callEncSetBuffer(e_opt: ?*anyopaque, b_opt: ?*anyopaque, off: usize, slot: u32) callconv(.c) void {
            const e = e_opt orelse return;
            const b = b_opt orelse return;
            hal_fn(e, b, off, slot);
        }
        fn callEncSetBuffers(e_opt: ?*anyopaque, bufs_opt: ?[*]const ?*anyopaque, offs_opt: ?[*]const usize, start_slot: u32, count: u32) callconv(.c) c_int {
            const e = e_opt orelse return reg.QS_BACKEND_RC_BAD_ARG;
            if (count == 0) {
                var empty_bufs: [1]*anyopaque = undefined;
                var empty_offs: [1]usize = undefined;
                hal_fn(e, &empty_bufs, &empty_offs, start_slot, 0) catch |err| return reg.mapReplayErr(err);
                return reg.QS_BACKEND_RC_OK;
            }
            const bufs = bufs_opt orelse return reg.QS_BACKEND_RC_BAD_ARG;
            const offs = offs_opt orelse return reg.QS_BACKEND_RC_BAD_ARG;
            for (bufs[0..count]) |b_opt| {
                if (b_opt == null) return reg.QS_BACKEND_RC_BAD_ARG;
            }
            hal_fn(e, @ptrCast(bufs), offs, start_slot, count) catch |err| return reg.mapReplayErr(err);
            return reg.QS_BACKEND_RC_OK;
        }
        fn callEncReplayBatch(
            e_opt: ?*anyopaque,
            cmds_opt: ?[*]const ReplayCmd,
            n_cmds: u32,
            binds_opt: ?[*]const ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) callconv(.c) c_int {
            const e = e_opt orelse return reg.QS_BACKEND_RC_BAD_ARG;
            if (barrier_mode > reg.QS_BACKEND_BARRIER_ALL) return reg.QS_BACKEND_RC_BAD_SHAPE;
            if (n_cmds == 0) return reg.QS_BACKEND_RC_OK;
            const cmds = cmds_opt orelse return reg.QS_BACKEND_RC_BAD_ARG;
            var empty_bind: [1]ReplayBind = undefined;
            const binds: [*]const ReplayBind = if (n_binds == 0)
                &empty_bind
            else
                binds_opt orelse return reg.QS_BACKEND_RC_BAD_ARG;
            hal_fn(e, cmds, n_cmds, binds, n_binds, bytes_pool, bytes_pool_len, patches, n_patches, barrier_mode) catch |err| return reg.mapReplayErr(err);
            return reg.QS_BACKEND_RC_OK;
        }
        fn callEncSetBytes(e_opt: ?*anyopaque, ptr_opt: ?*const anyopaque, len: usize, slot: u32) callconv(.c) void {
            const e = e_opt orelse return;
            const ptr = ptr_opt orelse return;
            hal_fn(e, ptr, len, slot);
        }
        fn callEncSetSharedMem(e_opt: ?*anyopaque, len: usize, slot: u32) callconv(.c) void {
            const e = e_opt orelse return;
            hal_fn(e, len, slot);
        }
        fn callEncLaunch(e_opt: ?*anyopaque, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32) callconv(.c) void {
            const e = e_opt orelse return;
            hal_fn(e, .{ gx, gy, gz }, .{ bx, by, bz });
        }
        fn callCmdAddCompletedHandler(c_opt: ?*anyopaque, fn_ptr_opt: ?CmdCompletedFn, ctx: ?*anyopaque) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            const fn_ptr = fn_ptr_opt orelse return -1;
            hal_fn(c, fn_ptr, ctx) catch return -1;
            return 0;
        }
        fn callCmdCommitAsync(c_opt: ?*anyopaque) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            hal_fn(c) catch return -1;
            return 0;
        }
        fn callCmdTiming(c_opt: ?*anyopaque, spin_ns: u64, out_t_opt: ?*QsBackendTiming) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            const t = hal_fn(c, spin_ns) catch return -1;
            if (out_t_opt) |out_t| {
                out_t.* = .{ .start_s = t.start_s, .end_s = t.end_s };
            }
            return 0;
        }
        fn callLastError(buf_opt: ?[*]u8, cap: usize) callconv(.c) usize {
            const msg = hal_fn();
            if (buf_opt) |buf| {
                if (cap > 0) {
                    const n = @min(msg.len, cap - 1);
                    if (n > 0) @memcpy(buf[0..n], msg[0..n]);
                    buf[n] = 0;
                }
            }
            return msg.len;
        }
    };
    return switch (row.shape) {
        .device_init_default => S.callDeviceInitDefault,
        .void_1 => S.callVoid1,
        .device_arch_name => S.callDeviceArchName,
        .capture_start => S.callCaptureStart,
        .create_handle => S.callCreateHandle,
        .void_2 => S.callVoid2,
        .buffer_alloc => S.callBufferAlloc,
        .buffer_wrap => S.callBufferWrap,
        .buffer_retain => S.callBufferRetain,
        .copy_h2d => S.callCopyH2D,
        .copy_d2h => S.callCopyD2H,
        .kernel_compile => S.callKernelCompile,
        .kernel_compile_fc => S.callKernelCompileFc,
        .kernel_register_precompiled => S.callKernelRegisterPrecompiled,
        .kernel_runtime_compile_entry => S.callKernelRuntimeCompileEntry,
        .event_value => S.callEventValue,
        .event_signal_cpu => S.callEventSignalCpu,
        .cmd_begin => S.callCmdBegin,
        .cmd_event_op => S.callCmdEventOp,
        .enc_set_buffer => S.callEncSetBuffer,
        .enc_set_buffers => S.callEncSetBuffers,
        .enc_replay_batch => S.callEncReplayBatch,
        .enc_set_bytes => S.callEncSetBytes,
        .enc_set_shared_mem => S.callEncSetSharedMem,
        .enc_launch => S.callEncLaunch,
        .cmd_add_completed_handler => S.callCmdAddCompletedHandler,
        .cmd_commit_async => S.callCmdCommitAsync,
        .cmd_timing => S.callCmdTiming,
        .last_error => S.callLastError,
    };
}

/// Build a C ABI `QsBackendVTable` exporter from any Zig `hal.VTable` (used by all 4
/// standalone backend extension `.dylib`/`.so` packages: `quickmetal`, `quickcuda`, `quickrdna4`, `quickhip`).
/// Derived solely from `SLOT_MAP`, with `out.name` derived directly from `vt.kind` via
/// `hal.catalog` so exported plugin names cannot drift from the single-owner catalog (#787).
pub fn exportZigVTable(
    comptime vt: *const VTable,
    comptime pkg_version: [:0]const u8,
) QsBackendVTable {
    @setEvalBranchQuota(10_000);
    var out: QsBackendVTable = undefined;
    out.struct_size = @sizeOf(QsBackendVTable);
    out.kind = @backingInt(vt.kind);
    const lib_name = comptime hal.catalog.byKind(vt.kind.toCatalogKind()).lib_name;
    comptime {
        if (lib_name.len >= @typeInfo(@FieldType(QsBackendVTable, "name")).array.len) {
            @compileError("backend lib_name exceeds QsBackendVTable.name[64]");
        }
        if (pkg_version.len >= @typeInfo(@FieldType(QsBackendVTable, "version")).array.len) {
            @compileError("backend version exceeds QsBackendVTable.version[32]");
        }
    }
    out.name = @splat(0);
    @memcpy(out.name[0..lib_name.len], lib_name);
    out.version = @splat(0);
    @memcpy(out.version[0..pkg_version.len], pkg_version);
    inline for (SLOT_MAP) |row| {
        @field(out, row.c_name) = expSlotAdapter(vt, row);
    }
    return out;
}

// Comptime proof: `exportZigVTable` forwards every slot in `SLOT_MAP` when populated (T1).
comptime {
    @setEvalBranchQuota(100_000);
    const Full = struct {
        fn archName(_: *anyopaque, _: []u8) []const u8 {
            return "";
        }
        fn capStart(_: *anyopaque, _: [:0]const u8) Error!void {}
        fn noop1(_: *anyopaque) void {}
        fn noop2(_: *anyopaque, _: *anyopaque) void {}
        fn compileFc(_: *anyopaque, _: KernelLanguage, _: []const u8, _: [:0]const u8, _: MathMode, _: *const hal.FnConstants) Error!hal.CompiledKernel {
            return Error.UnsupportedOperation;
        }
        fn regPre(_: *anyopaque, _: []const u8, _: []const hal.PrecompiledEntry) Error!void {}
        fn rtEntry(_: *anyopaque, _: u64, out_total: *u64, _: []u8) []const u8 {
            out_total.* = 0;
            return "";
        }
        fn beginConc(_: *anyopaque) Error!*anyopaque {
            return Error.UnsupportedOperation;
        }
        fn setBufs(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) Error!void {}
        fn replayBatch(_: *anyopaque, _: [*]const ReplayCmd, _: u32, _: [*]const ReplayBind, _: u32, _: ?[*]const u8, _: usize, _: ?[*]const ReplayPatchTensor, _: u32, _: u8) Error!void {}

        const raw_enc_full: RawEncVt = blk: {
            var r = RawEncVt.unwrap(hal.stubVTable(.metal)._raw_enc_vt).*;
            r.encSetBuffers = setBufs;
            r.encReplayBatch = replayBatch;
            break :blk r;
        };

        const vt_full: VTable = blk: {
            var v = hal.stubVTable(.metal);
            v.deviceArchName = archName;
            v.captureStart = capStart;
            v.captureStop = noop1;
            v.residencyAdd = noop2;
            v.residencyRemove = noop2;
            v.residencyCommit = noop1;
            v.kernelCompileFc = compileFc;
            v.kernelRegisterPrecompiled = regPre;
            v.kernelRuntimeCompileEntry = rtEntry;
            v.cmdBeginComputeConcurrent = beginConc;
            v._raw_enc_vt = raw_enc_full.erase();
            break :blk v;
        };
    };
    const full_c = exportZigVTable(&Full.vt_full, "0.0.0");
    for (SLOT_MAP) |row| {
        if (@field(full_c, row.c_name) == null) {
            @compileError("exportZigVTable dropped slot QsBackendVTable." ++ row.c_name);
        }
    }
}
