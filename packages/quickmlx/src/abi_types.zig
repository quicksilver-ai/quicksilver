// SPDX-License-Identifier: Apache-2.0
//! Public `mlx-c` ABI structs, enums, and callback typedefs matching pinned `mlx/c/*.h`.
//!
//! Single owner of the C-ABI type layouts for `packages/quickmlx/src/mlx.zig`. Every `pub const mlx_*`
//! declaration here is reflected by `scripts/abi/mlx_layout_probe.zig` and compared against
//! `scripts/abi/mlx-c-layout.c` (compiled with the pinned `mlx-c` headers) in
//! `scripts/check-mlx-abi.sh`.

pub const mlx_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_stream = extern struct { ctx: ?*anyopaque = null };
pub const mlx_stream_thread_local = extern struct { ctx: ?*anyopaque = null };
pub const mlx_device = extern struct { ctx: ?*anyopaque = null };
pub const mlx_device_info = extern struct { ctx: ?*anyopaque = null };
pub const mlx_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_vector_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_vector_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_closure = extern struct { ctx: ?*anyopaque = null };
pub const mlx_compile_cache = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_array_iterator = extern struct { ctx: ?*anyopaque = null, map_ctx: ?*anyopaque = null };
pub const mlx_map_string_to_string_iterator = extern struct { ctx: ?*anyopaque = null, map_ctx: ?*anyopaque = null };
pub const mlx_fast_metal_kernel = extern struct { ctx: ?*anyopaque = null };
pub const mlx_fast_metal_kernel_config = extern struct { ctx: ?*anyopaque = null };
pub const mlx_fast_cuda_kernel = extern struct { ctx: ?*anyopaque = null };
pub const mlx_fast_cuda_kernel_config = extern struct { ctx: ?*anyopaque = null };
pub const mlx_io_gguf = extern struct { ctx: ?*anyopaque = null };
pub const mlx_io_reader = extern struct { ctx: ?*anyopaque = null };
pub const mlx_io_writer = extern struct { ctx: ?*anyopaque = null };
pub const mlx_io_vtable = extern struct {
    is_open: *const fn (?*anyopaque) callconv(.c) bool,
    good: *const fn (?*anyopaque) callconv(.c) bool,
    tell: *const fn (?*anyopaque) callconv(.c) usize,
    seek: *const fn (?*anyopaque, i64, c_int) callconv(.c) c_int,
    read: *const fn (?*anyopaque, [*]u8, usize) callconv(.c) usize,
    read_at_offset: *const fn (?*anyopaque, [*]u8, usize, usize) callconv(.c) usize,
    write: *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) usize,
    label: *const fn (?*anyopaque) callconv(.c) [*:0]const u8,
    free: *const fn (?*anyopaque) callconv(.c) void,
};

pub const mlx_error_handler_func = ?*const fn ([*:0]const u8, ?*anyopaque) callconv(.c) void;

pub const mlx_device_type = enum(c_int) {
    cpu = 0,
    gpu = 1,
};

pub const mlx_dtype = enum(c_int) {
    bool_ = 0,
    uint8 = 1,
    uint16 = 2,
    uint32 = 3,
    uint64 = 4,
    int8 = 5,
    int16 = 6,
    int32 = 7,
    int64 = 8,
    float16 = 9,
    float32 = 10,
    float64 = 11,
    bfloat16 = 12,
    complex64 = 13,
};

pub const mlx_fft_norm = enum(c_int) {
    backward = 0,
    ortho = 1,
    forward = 2,
    _,
};

pub const mlx_optional_int = extern struct {
    value: c_int = 0,
    has_value: bool = false,

    pub fn none() mlx_optional_int {
        return .{ .value = 0, .has_value = false };
    }
    pub fn some(v: c_int) mlx_optional_int {
        return .{ .value = v, .has_value = true };
    }
};

pub const mlx_optional_float = extern struct {
    value: f32 = 0,
    has_value: bool = false,

    pub fn none() mlx_optional_float {
        return .{ .value = 0, .has_value = false };
    }
    pub fn some(v: f32) mlx_optional_float {
        return .{ .value = v, .has_value = true };
    }
};

pub const mlx_optional_dtype = extern struct {
    value: mlx_dtype = .float32,
    has_value: bool = false,

    pub fn none() mlx_optional_dtype {
        return .{ .value = .float32, .has_value = false };
    }
    pub fn some(v: mlx_dtype) mlx_optional_dtype {
        return .{ .value = v, .has_value = true };
    }
};
