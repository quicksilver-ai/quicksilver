//! AMD ROCm / HIP Backend VTable contract for Quicksilver.
//!
//! Architectural mapping (1-to-1 with `backend/backend.zig` VTable):
//!   - Device       -> `hipDevice_t` (`hipGetDeviceProperties` — CDNA3 MI300X / RDNA4 / Strix Halo APU)
//!   - Stream       -> `hipStream_t` (`hipStreamCreateWithFlags(..., hipStreamNonBlocking)`)
//!   - Buffer       -> `hipDeviceptr_t` (`hipMalloc` for `.device_local`, `hipHostMalloc` / SVM zero-copy
//!                     for `.unified_shared` on AMD APUs like Ryzen AI Max / Strix Halo!)
//!   - Kernel       -> AOT-compiled HSACO only (runtime `hiprtc` source compilation is unsupported
//!                     and explicitly refused by `preflightCompile` / `vtable.kernelCompile`)
//!   - Event        -> `hipEvent_t` (`hipStreamWaitEvent` / `hipEventRecord`)
//!   - Encoder      -> `hipStream_t` launch staging (`hipModuleLaunchKernel`)
//!   - ReplayGraph  -> Native `hipGraph_t` + `hipGraphExec_t` (`hipGraphLaunch` + `hipGraphExecKernelNodeSetParams`)
//!
//! Note on warp size: AMD CDNA GPUs use `warp_size = 64` (wave64), while RDNA GPUs support wave32/wave64;
//! high-level kernels query `DeviceInfo.warp_size` cleanly instead of hardcoding 32.

const types = @import("../types.zig");
const hal = @import("backend.zig");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const Error = types.Error;
const MathMode = types.MathMode;

/// HIP runtime source compilation (`hip_c` / `hiprtc`) is not implemented yet: AMD kernels
/// must be AOT-compiled with Clang (`-ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee
/// -DQS_REQUIRE_PRECISE=1`) into audited HSACO binaries. Preflight refuses runtime HIP compile.
pub fn preflightCompile(lang: hal.KernelLanguage) Error!void {
    _ = lang;
    return Error.UnsupportedOperation;
}

fn unimplDevice(cfg: hal.BackendConfig, _: *hal.DeviceInfo) Error!*anyopaque {
    try hal.validateBackendConfig(cfg);
    return Error.UnsupportedOperation;
}
fn noopRelease(_: *anyopaque) void {}
fn unimplStream(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn unimplBufAlloc(_: *anyopaque, _: usize, _: hal.MemoryDomain) Error!hal.RawBuffer {
    return Error.UnsupportedOperation;
}
fn unimplWrap(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn nullRetain(_: *anyopaque) ?*anyopaque {
    return null;
}
fn unimplCopyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplCopyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplCompile(_: *anyopaque, lang: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: MathMode) Error!hal.CompiledKernel {
    try preflightCompile(lang);
    return Error.UnsupportedOperation;
}
fn unimplEvent(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn zeroEventVal(_: *anyopaque) u64 {
    return 0;
}
fn noopEventSig(_: *anyopaque, _: u64) void {}
fn unimplCmd(_: *anyopaque, _: bool) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn unimplCmdEv(_: *anyopaque, _: *anyopaque, _: u64) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplEncBegin(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn noopSetKernel(_: *anyopaque, _: *anyopaque) void {}
fn noopSetBuf(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
fn noopSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
fn noopSetShared(_: *anyopaque, _: usize, _: u32) void {}
fn noopBarrier(_: *anyopaque) void {}
fn noopLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
fn unimplCommit(_: *anyopaque) Error!void {
    return Error.UnsupportedOperation;
}
fn unimplWait(_: *anyopaque, _: u64) Error!hal.Timing {
    return Error.UnsupportedOperation;
}
fn unimplAddCompletedHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) Error!void {
    // no completion hook (#295)
    return Error.UnsupportedOperation;
}
fn lastError() []const u8 {
    return "ROCm/HIP backend is not enabled in this build (compile on AMD ROCm host with libamdhip64 + libhiprtc)";
}

pub const vtable: hal.VTable = .{
    .kind = .hip,
    .deviceInitDefault = unimplDevice,
    .deviceRelease = noopRelease,
    .deviceArchName = null,
    .captureStart = null,
    .captureStop = null,
    .streamCreate = unimplStream,
    .streamRelease = noopRelease,
    .residencyAdd = null,
    .residencyRemove = null,
    .residencyCommit = null,
    .bufferAlloc = unimplBufAlloc,
    .bufferWrapHostNoCopy = unimplWrap,
    .bufferRetain = nullRetain,
    .bufferRelease = noopRelease,
    .copyH2D = unimplCopyH2D,
    .copyD2H = unimplCopyD2H,
    .kernelCompile = unimplCompile,
    .kernelCompileFc = null,
    .kernelRegisterPrecompiled = null,
    .kernelRuntimeCompileEntry = null,
    .kernelRelease = noopRelease,
    .eventCreate = unimplEvent,
    .eventRelease = noopRelease,
    .eventValue = zeroEventVal,
    .eventSignalCpu = noopEventSig,
    .cmdBegin = unimplCmd,
    .cmdWaitEvent = unimplCmdEv,
    .cmdSignalEvent = unimplCmdEv,
    .cmdBeginCompute = unimplEncBegin,
    .cmdBeginComputeConcurrent = null,
    ._raw_enc_vt = (&RawEncVt{
        .encSetKernel = noopSetKernel,
        .encSetBuffer = noopSetBuf,
        .encSetBuffers = null,
        .encReplayBatch = null,
        .encSetBytes = noopSetBytes,
        .encSetSharedMem = noopSetShared,
        .encBarrier = noopBarrier,
        .encLaunchBlocks = noopLaunch,
        .encLaunchThreads = noopLaunch,
        .encEnd = noopRelease,
    }).erase(),
    .cmdAddCompletedHandler = unimplAddCompletedHandler,
    .cmdCommitAsync = unimplCommit,
    .cmdWait = unimplWait,
    .cmdCommitAndWait = unimplWait,
    .cmdRelease = noopRelease,
    .lastError = lastError,
};
