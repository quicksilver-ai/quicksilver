// SPDX-License-Identifier: Apache-2.0
//! Counting mock backend for the headless `op_contract` tests.

const std = @import("std");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");

const Error = qs.Error;
const Tensor = qs.Tensor;
const DType = qs.DType;
const hal = qs.backend;
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);

/// Counting mock HAL backend that records kernel compilations, bound pipeline names,
/// and dispatch counts across all backends without touching GPU hardware.
pub const CountingMock = struct {
    const MAX_KERNELS = 256;
    const MAX_BOUND = 64;
    const KERNEL_TAG_BASE: usize = 0x100000;

    pub var compile_calls: usize = 0;
    pub var last_compile_math_mode: ?qs.types.MathMode = null;
    pub var set_kernel_calls: usize = 0;
    pub var dispatch_calls: usize = 0;
    pub var mock_max_threads_per_block: u32 = 1024;
    pub var mock_cap_kernel_name: ?[]const u8 = null;
    pub var mock_cap_max_tg: u32 = 1024;
    pub var last_block_dims: [3]u32 = .{ 0, 0, 0 };
    var last_bytes_slot2: [64]u8 = @splat(0);
    var last_bytes_slot2_len: usize = 0;

    var kernel_names: [MAX_KERNELS][]const u8 = @splat("");
    var kernel_count: usize = 0;

    var bound_names: [MAX_BOUND][]const u8 = @splat("");
    var bound_count: usize = 0;

    pub var last_bound_name: []const u8 = "";
    var dispatched_names: [MAX_BOUND][]const u8 = @splat("");
    var dispatched_count: usize = 0;

    const MAX_SLOTS = 16;
    pub var bound_bufs: [MAX_SLOTS]?*anyopaque = @splat(null);
    pub var bound_buf_offsets: [MAX_SLOTS]usize = @splat(0);
    var next_buf_addr: usize = 0x3000_0000;
    pub var pending_cb_fn: ?hal.CmdCompletedFn = null;
    pub var pending_cb_ctx: ?*anyopaque = null;

    pub fn resetAll() void {
        compile_calls = 0;
        last_compile_math_mode = null;
        set_kernel_calls = 0;
        dispatch_calls = 0;
        mock_max_threads_per_block = 1024;
        mock_cap_kernel_name = null;
        mock_cap_max_tg = 1024;
        last_block_dims = .{ 0, 0, 0 };
        last_bytes_slot2 = @splat(0);
        last_bytes_slot2_len = 0;
        kernel_count = 0;
        bound_count = 0;
        last_bound_name = "";
        dispatched_count = 0;
        bound_bufs = @splat(null);
        bound_buf_offsets = @splat(0);
        next_buf_addr = 0x3000_0000;
        pending_cb_fn = null;
        pending_cb_ctx = null;
    }

    pub fn resetCounts() void {
        compile_calls = 0;
        last_compile_math_mode = null;
        set_kernel_calls = 0;
        dispatch_calls = 0;
        last_block_dims = .{ 0, 0, 0 };
        last_bytes_slot2 = @splat(0);
        last_bytes_slot2_len = 0;
        bound_count = 0;
        dispatched_count = 0;
        bound_bufs = @splat(null);
        bound_buf_offsets = @splat(0);
    }

    pub fn boundPipelines() []const []const u8 {
        return bound_names[0..bound_count];
    }

    pub fn dispatchedPipelines() []const []const u8 {
        return dispatched_names[0..dispatched_count];
    }

    fn deviceInitDefault(_: hal.BackendConfig, _: *hal.DeviceInfo) Error!*anyopaque {
        return @ptrFromInt(0x1000);
    }
    fn deviceRelease(_: *anyopaque) void {}
    fn streamCreate(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x2000);
    }
    fn streamRelease(_: *anyopaque) void {}
    fn bufferAlloc(_: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
        const addr = next_buf_addr;
        next_buf_addr += std.mem.alignForward(usize, @max(len, 4096), 4096);
        return .{ .raw = @ptrFromInt(addr), .host_ptr = null, .len = len, .domain = domain };
    }
    fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
        return @ptrFromInt(0x3100);
    }
    fn bufferRetain(buf: *anyopaque) ?*anyopaque {
        return buf;
    }
    fn bufferRelease(_: *anyopaque) void {}
    fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) Error!void {}
    fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) Error!void {}

    pub fn kernelCompile(
        dev: *anyopaque,
        lang: hal.KernelLanguage,
        src: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: qs.types.MathMode,
    ) Error!hal.CompiledKernel {
        _ = dev;
        _ = lang;
        _ = src;
        compile_calls += 1;
        last_compile_math_mode = math_mode;
        if (kernel_count >= MAX_KERNELS) return Error.OutOfMemory;
        const idx = kernel_count;
        kernel_names[idx] = fn_name_z;
        kernel_count += 1;
        const max_tg: u32 = if (mock_cap_kernel_name) |cap_nm|
            (if (std.mem.eql(u8, fn_name_z, cap_nm)) mock_cap_max_tg else mock_max_threads_per_block)
        else
            mock_max_threads_per_block;
        return .{
            .raw = @ptrFromInt(KERNEL_TAG_BASE + idx),
            .max_threads_per_block = max_tg,
            .warp_size = 32,
            .static_tg_memory_bytes = null,
            .written_slots = 0,
        };
    }

    fn kernelCompileFc(
        dev: *anyopaque,
        lang: hal.KernelLanguage,
        src: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: qs.types.MathMode,
        _: *const hal.FnConstants,
    ) Error!hal.CompiledKernel {
        return kernelCompile(dev, lang, src, fn_name_z, math_mode);
    }

    fn kernelRelease(_: *anyopaque) void {}
    fn eventCreate(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x4000);
    }
    fn eventRelease(_: *anyopaque) void {}
    fn eventValue(_: *anyopaque) u64 {
        return 0;
    }
    fn eventSignalCpu(_: *anyopaque, _: u64) void {}
    fn cmdBegin(_: *anyopaque, _: bool) Error!*anyopaque {
        return @ptrFromInt(0x5000);
    }
    fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) Error!void {}
    fn cmdSignalEvent(_: *anyopaque, _: *anyopaque, _: u64) Error!void {}
    fn cmdBeginCompute(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x6000);
    }

    fn encSetKernel(_: *anyopaque, kernel: *anyopaque) void {
        set_kernel_calls += 1;
        const addr = @intFromPtr(kernel);
        if (addr >= KERNEL_TAG_BASE) {
            const idx = addr - KERNEL_TAG_BASE;
            if (idx < kernel_count) {
                last_bound_name = kernel_names[idx];
                if (bound_count < MAX_BOUND) {
                    bound_names[bound_count] = kernel_names[idx];
                    bound_count += 1;
                }
            }
        }
    }

    fn encSetBuffer(_: *anyopaque, buf: *anyopaque, offset: usize, index: u32) void {
        if (index < MAX_SLOTS) {
            bound_bufs[index] = buf;
            bound_buf_offsets[index] = offset;
        }
    }
    fn encSetBytes(_: *anyopaque, ptr: *const anyopaque, len: usize, index: u32) void {
        if (index == 2 and len <= last_bytes_slot2.len) {
            const src: [*]const u8 = @ptrCast(ptr);
            @memcpy(last_bytes_slot2[0..len], src[0..len]);
            last_bytes_slot2_len = len;
        }
    }
    fn lastReduceParamsOp() u32 {
        std.debug.assert(last_bytes_slot2_len >= 16);
        return std.mem.readInt(u32, last_bytes_slot2[12..16], .little);
    }
    fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
    fn encBarrier(_: *anyopaque) void {}
    fn encLaunchBlocks(_: *anyopaque, _: [3]u32, block_dims: [3]u32) void {
        if (dispatched_count < MAX_BOUND) {
            dispatched_names[dispatched_count] = last_bound_name;
            dispatched_count += 1;
        }
        last_block_dims = block_dims;
        dispatch_calls += 1;
    }
    fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {
        if (dispatched_count < MAX_BOUND) {
            dispatched_names[dispatched_count] = last_bound_name;
            dispatched_count += 1;
        }
        dispatch_calls += 1;
    }
    fn encEnd(_: *anyopaque) void {}
    fn cmdCommitAsync(_: *anyopaque) Error!void {}
    fn cmdWait(_: *anyopaque, _: u64) Error!hal.Timing {
        return .{};
    }
    fn cmdAddCompletedHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) Error!void {
        return Error.UnsupportedOperation;
    }
    fn cmdCommitAndWait(_: *anyopaque, _: u64) Error!hal.Timing {
        return .{};
    }
    fn cmdRelease(_: *anyopaque) void {}
    fn lastError() []const u8 {
        return "";
    }

    pub const default_raw_enc_vt: RawEncVt = .{
        .encSetKernel = encSetKernel,
        .encSetBuffer = encSetBuffer,
        .encSetBuffers = null,
        .encReplayBatch = null,
        .encSetBytes = encSetBytes,
        .encSetSharedMem = encSetSharedMem,
        .encBarrier = encBarrier,
        .encLaunchBlocks = encLaunchBlocks,
        .encLaunchThreads = encLaunchThreads,
        .encEnd = encEnd,
    };

    pub fn makeVTable(kind: hal.BackendKind) hal.VTable {
        return .{
            .kind = kind,
            .deviceInitDefault = deviceInitDefault,
            .deviceRelease = deviceRelease,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferRelease = bufferRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernelCompile,
            .kernelCompileFc = kernelCompileFc,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = kernelRelease,
            .eventCreate = eventCreate,
            .eventRelease = eventRelease,
            .eventValue = eventValue,
            .eventSignalCpu = eventSignalCpu,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEvent,
            .cmdSignalEvent = cmdSignalEvent,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = null,
            ._raw_enc_vt = default_raw_enc_vt.erase(),
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .lastError = lastError,
        };
    }

    pub fn makeVTableWithEnc(kind: hal.BackendKind, enc_vt: *const hal.OpaqueEncoderVTable) hal.VTable {
        var vt = makeVTable(kind);
        vt._raw_enc_vt = enc_vt;
        return vt;
    }
};

pub fn makeBufTensor(buf_addr: usize, offset: usize, dims: []const i32, dtype: DType) Tensor {
    return Tensor.initContiguous(@ptrFromInt(buf_addr), offset, null, dims, dtype) catch unreachable;
}

pub fn makeStridedTensor(buf_addr: usize, offset: usize, dims: []const i32, strides: []const i64, dtype: DType) Tensor {
    var t = makeBufTensor(buf_addr, offset, dims, dtype);
    for (strides, 0..) |s, i| t.strides[i] = s;
    return t;
}

/// Discovers and probes every `pub const` `OpContract` declaration in `Mod` regardless of name.
pub fn probeAllModuleContracts(comptime Mod: type) !usize {
    comptime @setEvalBranchQuota(2_000_000);
    var count: usize = 0;
    inline for (@typeInfo(Mod).@"struct".decl_names) |decl_name| {
        if (comptime qs.op_contract.isOpContractType(@TypeOf(@field(Mod, decl_name)))) {
            try qs.op_contract.probeContractAlignment(&@field(Mod, decl_name));
            count += 1;
        }
    }
    return count;
}
