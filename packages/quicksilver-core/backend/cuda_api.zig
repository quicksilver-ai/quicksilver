//! Runtime-only Linux CUDA bindings. No CUDA headers, SDK or link-time dependencies.
const std = @import("std");
const Error = @import("../types.zig").Error;
const H = *anyopaque;
const Z = [*:0]const u8;
pub const Driver = struct {
    cuGetErrorName: *const fn (c_int, *?Z) callconv(.c) c_int,
    cuInit: *const fn (u32) callconv(.c) c_int,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) c_int,
    cuDriverGetVersion: *const fn (*c_int) callconv(.c) c_int,
    cuDeviceGetName: *const fn ([*]u8, c_int, c_int) callconv(.c) c_int,
    cuDeviceGetPCIBusId: *const fn ([*]u8, c_int, c_int) callconv(.c) c_int,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) c_int,
    cuDeviceTotalMem_v2: *const fn (*usize, c_int) callconv(.c) c_int,
    cuDevicePrimaryCtxRetain: *const fn (*H, c_int) callconv(.c) c_int,
    cuDevicePrimaryCtxRelease_v2: *const fn (c_int) callconv(.c) c_int,
    cuCtxPushCurrent_v2: *const fn (H) callconv(.c) c_int,
    cuCtxPopCurrent_v2: *const fn (*H) callconv(.c) c_int,
    cuCtxGetStreamPriorityRange: *const fn (*c_int, *c_int) callconv(.c) c_int,
    cuStreamCreate: *const fn (*H, u32) callconv(.c) c_int,
    cuStreamCreateWithPriority: *const fn (*H, u32, c_int) callconv(.c) c_int,
    cuStreamDestroy_v2: *const fn (H) callconv(.c) c_int,
    cuStreamSynchronize: *const fn (H) callconv(.c) c_int,
    cuMemGetInfo_v2: *const fn (*usize, *usize) callconv(.c) c_int,
    cuMemAlloc_v2: *const fn (*u64, usize) callconv(.c) c_int,
    cuMemAllocManaged: *const fn (*u64, usize, u32) callconv(.c) c_int,
    cuMemFree_v2: *const fn (u64) callconv(.c) c_int,
    cuMemHostAlloc: *const fn (*?*anyopaque, usize, u32) callconv(.c) c_int,
    cuMemFreeHost: *const fn (*anyopaque) callconv(.c) c_int,
    cuMemHostRegister_v2: *const fn (*anyopaque, usize, u32) callconv(.c) c_int,
    cuMemHostUnregister: *const fn (*anyopaque) callconv(.c) c_int,
    cuMemHostGetDevicePointer_v2: *const fn (*u64, *anyopaque, u32) callconv(.c) c_int,
    cuMemcpyHtoDAsync_v2: *const fn (u64, [*]const u8, usize, H) callconv(.c) c_int,
    cuMemcpyDtoHAsync_v2: *const fn ([*]u8, u64, usize, H) callconv(.c) c_int,
    cuMemsetD8Async: *const fn (u64, u8, usize, H) callconv(.c) c_int,
    cuModuleLoadData: *const fn (*H, [*]const u8) callconv(.c) c_int,
    cuModuleUnload: *const fn (H) callconv(.c) c_int,
    cuModuleGetFunction: *const fn (*H, H, Z) callconv(.c) c_int,
    cuFuncGetAttribute: *const fn (*c_int, c_int, H) callconv(.c) c_int,
    cuFuncSetAttribute: *const fn (H, c_int, c_int) callconv(.c) c_int,
    cuFuncGetParamInfo: *const fn (H, usize, *usize, *usize) callconv(.c) c_int,
    cuEventCreate: *const fn (*H, u32) callconv(.c) c_int,
    cuEventDestroy_v2: *const fn (H) callconv(.c) c_int,
    cuEventRecord: *const fn (H, H) callconv(.c) c_int,
    cuEventSynchronize: *const fn (H) callconv(.c) c_int,
    cuEventQuery: *const fn (H) callconv(.c) c_int,
    cuStreamWaitEvent: *const fn (H, H, u32) callconv(.c) c_int,
    cuLaunchKernel: *const fn (H, u32, u32, u32, u32, u32, u32, u32, H, [*]const *const anyopaque, ?H) callconv(.c) c_int,
    cuLaunchKernelEx: *const fn (*const LaunchConfig, H, [*]const *const anyopaque, ?H) callconv(.c) c_int,
    cuTensorMapEncodeTiled: *const fn (*TensorMap, c_int, u32, u64, [*]const u64, [*]const u64, [*]const u32, [*]const u32, c_int, c_int, c_int, c_int) callconv(.c) c_int,
    cuStreamBeginCapture_v2: *const fn (H, c_int) callconv(.c) c_int,
    cuStreamEndCapture: *const fn (H, *H) callconv(.c) c_int,
    cuGraphInstantiateWithFlags: *const fn (*H, H, u64) callconv(.c) c_int,
    cuGraphUpload: *const fn (H, H) callconv(.c) c_int,
    cuGraphLaunch: *const fn (H, H) callconv(.c) c_int,
    cuGraphDestroy: *const fn (H) callconv(.c) c_int,
    cuGraphExecDestroy: *const fn (H) callconv(.c) c_int,
};

pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY: u64 = 8;

pub const TensorMap = extern struct {
    opaque_words: [16]u64 align(64) = @splat(0),
};
pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: c_int = 0;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT16: c_int = 1;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT32: c_int = 2;
pub const CU_TENSOR_MAP_DATA_TYPE_INT32: c_int = 3;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT64: c_int = 4;
pub const CU_TENSOR_MAP_DATA_TYPE_INT64: c_int = 5;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT16: c_int = 6;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32: c_int = 7;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT64: c_int = 8;
pub const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: c_int = 9;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ: c_int = 10;
pub const CU_TENSOR_MAP_DATA_TYPE_TFLOAT32: c_int = 11;
pub const CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ: c_int = 12;
pub const CU_TENSOR_MAP_INTERLEAVE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_SWIZZLE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_SWIZZLE_32B: c_int = 1;
pub const CU_TENSOR_MAP_SWIZZLE_64B: c_int = 2;
pub const CU_TENSOR_MAP_SWIZZLE_128B: c_int = 3;
pub const CU_TENSOR_MAP_L2_PROMOTION_NONE: c_int = 0;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B: c_int = 3;
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: c_int = 0;

pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED: c_int = 14;
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: c_int = 4;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

pub const LaunchAttribute = extern struct {
    id: c_int = 0,
    _pad: c_int = 0,
    value: [64]u8 align(8) = @splat(0),
};

pub const LaunchConfig = extern struct {
    grid: [3]u32,
    block: [3]u32,
    shared_mem_bytes: u32,
    _pad0: u32 = 0,
    stream: H,
    attrs: ?[*]const LaunchAttribute,
    num_attrs: u32,
    _pad1: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(TensorMap) == 128);
    std.debug.assert(@alignOf(TensorMap) == 64);
    std.debug.assert(@sizeOf(LaunchAttribute) == 72);
    std.debug.assert(@alignOf(LaunchAttribute) == 8);
    std.debug.assert(@offsetOf(LaunchAttribute, "value") == 8);
    std.debug.assert(@sizeOf(LaunchConfig) == 56);
    std.debug.assert(@offsetOf(LaunchConfig, "stream") == 32);
    std.debug.assert(@offsetOf(LaunchConfig, "attrs") == 40);
    std.debug.assert(@offsetOf(LaunchConfig, "num_attrs") == 48);
}

pub const Compiler = struct {
    nvrtcCreateProgram: *const fn (*H, Z, Z, c_int, ?H, ?H) callconv(.c) c_int,
    nvrtcDestroyProgram: *const fn (*H) callconv(.c) c_int,
    nvrtcCompileProgram: *const fn (H, c_int, [*]const Z) callconv(.c) c_int,
    nvrtcGetProgramLogSize: *const fn (H, *usize) callconv(.c) c_int,
    nvrtcGetProgramLog: *const fn (H, [*]u8) callconv(.c) c_int,
    nvrtcGetPTXSize: *const fn (H, *usize) callconv(.c) c_int,
    nvrtcGetPTX: *const fn (H, [*]u8) callconv(.c) c_int,
};

pub const CubinCompiler = struct {
    nvrtcCreateProgram: *const fn (*H, Z, Z, c_int, ?H, ?H) callconv(.c) c_int,
    nvrtcDestroyProgram: *const fn (*H) callconv(.c) c_int,
    nvrtcCompileProgram: *const fn (H, c_int, [*]const Z) callconv(.c) c_int,
    nvrtcGetCUBINSize: *const fn (H, *usize) callconv(.c) c_int,
    nvrtcGetCUBIN: *const fn (H, [*]u8) callconv(.c) c_int,
};

pub const elf_ei_class: usize = 4;
pub const elf_ei_data: usize = 5;
pub const elf_class_64: u8 = 2;
pub const elf_data_2lsb: u8 = 1;
pub const elf_machine_cuda: u16 = 190;
pub const elf_sht_progbits: u32 = 1;
pub const elf_sht_nobits: u32 = 8;

pub const Elf64Header = extern struct {
    e_ident: [16]u8,
    e_type: u16,
    e_machine: u16,
    e_version: u32,
    e_entry: u64,
    e_phoff: u64,
    e_shoff: u64,
    e_flags: u32,
    e_ehsize: u16,
    e_phentsize: u16,
    e_phnum: u16,
    e_shentsize: u16,
    e_shnum: u16,
    e_shstrndx: u16,
};

pub const Elf64ProgramHeader = extern struct {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
};

pub const Elf64SectionHeader = extern struct {
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
};

comptime {
    std.debug.assert(@sizeOf(Elf64Header) == 64);
    std.debug.assert(@sizeOf(Elf64ProgramHeader) == 56);
    std.debug.assert(@sizeOf(Elf64SectionHeader) == 64);
}

threadlocal var message: [2048]u8 = @splat(0);
pub fn lastError() []const u8 {
    return std.mem.sliceTo(&message, 0);
}
pub fn fail(err: Error, comptime fmt: []const u8, args: anytype) Error {
    _ = std.fmt.bufPrintSentinel(&message, fmt, args, 0) catch {
        message[message.len - 1] = 0;
    };
    return err;
}
pub fn check(status: c_int, comptime name: []const u8, err: Error) Error!void {
    if (status != 0) return fail(err, "{s} failed ({d})", .{name,status});
}

pub fn open(names: []const Z) Error!H {
    if (comptime @import("builtin").os.tag == .linux and @sizeOf(usize) == 8) {
        for (names) |name| {
            if (std.c.dlopen(name, .{ .LAZY = true })) |lib| return lib;
        }
    }
    return fail(error.UnsupportedOperation, "CUDA library unavailable: {s}", .{names[0]});
}
pub fn close(lib: H) void {
    if (comptime @import("builtin").os.tag == .linux) _ = std.c.dlclose(lib);
}
pub fn bind(comptime T: type, lib: H) Error!T {
    if (comptime @import("builtin").os.tag != .linux) return error.UnsupportedOperation;
    var result: T = undefined;
    inline for (comptime std.meta.fieldNames(T)) |name| {
        const symbol = std.c.dlsym(lib, name) orelse return fail(error.UnsupportedOperation, "Missing CUDA symbol {s}", .{name});
        @field(result, name) = @ptrCast(@alignCast(symbol));
    }
    return result;
}
