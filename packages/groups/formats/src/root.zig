// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-formats` — Portable `.qk.hpp` BF16 decode kernels for weight formats with no prior GPU kernel.
//!
//! All entries in this package are bit-exact against `packages/quickformats` CPU reference codecs.
//! Support-matrix rule: CUDA and RDNA decode entries stay `pending_hardware` (never `supported`)
//! until physical hardware parity runs pass on CUDA and RDNA hardware.

const std = @import("std");
const kg_common = @import("quickgroup_common");
const qf = @import("quickformats");

pub const FORMATS_DECODE_SOURCE = @embedFile("qs_formats_decode.qk.hpp");

pub const DECODE_ENTRIES = [_][]const u8{
    "qs_fmt_decode_fp8_e5m2_bf16",
    "qs_fmt_decode_gguf_q4_0_bf16",
    "qs_fmt_decode_gguf_q8_0_bf16",
    "qs_fmt_decode_gguf_q4_k_bf16",
};

pub const DECODE_ENTRIES_CSV =
    "qs_fmt_decode_fp8_e5m2_bf16," ++
    "qs_fmt_decode_gguf_q4_0_bf16," ++
    "qs_fmt_decode_gguf_q8_0_bf16," ++
    "qs_fmt_decode_gguf_q4_k_bf16";

/// Minimal ABI parameter block for `qs_fmt_decode_fp8_e5m2_bf16` (zero dead fields).
pub const Fp8E5M2DecodeParams = extern struct {
    num_elems: u32,
    group_size: u32,
};

/// Minimal ABI parameter block for GGUF Q4_0 / Q8_0 / Q4_K decode kernels (zero dead fields).
pub const GgufDecodeParams = extern struct {
    num_elems: u32,
};

comptime {
    if (@sizeOf(Fp8E5M2DecodeParams) != 8) @compileError("Fp8E5M2DecodeParams ABI size mismatch");
    if (@offsetOf(Fp8E5M2DecodeParams, "num_elems") != 0) @compileError("Fp8E5M2DecodeParams.num_elems offset mismatch");
    if (@offsetOf(Fp8E5M2DecodeParams, "group_size") != 4) @compileError("Fp8E5M2DecodeParams.group_size offset mismatch");
    if (@sizeOf(GgufDecodeParams) != 4) @compileError("GgufDecodeParams ABI size mismatch");
    if (@offsetOf(GgufDecodeParams, "num_elems") != 0) @compileError("GgufDecodeParams.num_elems offset mismatch");
}

pub const BackendStatus = enum {
    supported,
    pending_hardware,
    unsupported,
};

pub const KernelOrigin = enum {
    new,
    moved_from_production,
};

pub const LaunchError = error{
    InvalidShape,
    InvalidGroupSize,
};

pub const LaunchGeometry = struct {
    kind: enum { threads, threadgroups },
    grid_x: u32,
    tg_x: u32,
};

/// Single-owner launch geometry for OCP FP8 E5M2 -> BF16 (4 elements per thread).
/// Preconditions: `group_size > 0`; `raw` and `out` buffer bindings must be 4-byte aligned.
pub fn launchGeometryFp8E5M2(num_elems: u32, group_size: u32) LaunchError!LaunchGeometry {
    if (group_size == 0) return error.InvalidGroupSize;
    const threads = (num_elems + 3) / 4;
    return .{ .kind = .threads, .grid_x = threads, .tg_x = @min(@max(threads, 1), 256) };
}

/// Single-owner launch geometry for GGUF Q4_0 -> BF16 (16 threads per 32-weight block).
/// Precondition: `num_elems % 32 == 0` (fails closed on partial blocks).
pub fn launchGeometryGgufQ4_0(num_elems: u32) LaunchError!LaunchGeometry {
    if (num_elems % 32 != 0) return error.InvalidShape;
    const blocks = num_elems / 32;
    const threads = blocks * 16;
    return .{ .kind = .threads, .grid_x = threads, .tg_x = @min(@max(threads, 1), 256) };
}

/// Single-owner launch geometry for GGUF Q8_0 -> BF16 (8 threads per 32-weight block).
/// Preconditions: `num_elems % 32 == 0`; `out` buffer binding must be 4-byte aligned.
pub fn launchGeometryGgufQ8_0(num_elems: u32) LaunchError!LaunchGeometry {
    if (num_elems % 32 != 0) return error.InvalidShape;
    const blocks = num_elems / 32;
    const threads = blocks * 8;
    return .{ .kind = .threads, .grid_x = threads, .tg_x = @min(@max(threads, 1), 256) };
}

/// Single-owner launch geometry for GGUF Q4_K -> BF16 (1 warp = 32 lanes per 256-weight super-block).
/// Preconditions: `num_elems % 256 == 0`; `blocks` buffer binding must be 4-byte aligned.
pub fn launchGeometryGgufQ4K(num_elems: u32) LaunchError!LaunchGeometry {
    if (num_elems % 256 != 0) return error.InvalidShape;
    const super_blocks = num_elems / 256;
    return .{ .kind = .threadgroups, .grid_x = super_blocks, .tg_x = 32 };
}

pub const SupportRow = struct {
    format: qf.QuantFormat,
    entry: []const u8,
    origin: KernelOrigin,
    consumer: []const u8,
    metal: BackendStatus,
    cuda_ptx: BackendStatus,
    rdna_hsaco: BackendStatus,
};

/// Single-source decode support matrix: CUDA and RDNA stay `.pending_hardware` until
/// physical hardware parity runs pass on CUDA and RDNA hardware.
pub const FORMAT_SUPPORT_MATRIX = [_]SupportRow{
    .{
        .format = .fp8_e5m2,
        .entry = "qs_fmt_decode_fp8_e5m2_bf16",
        .origin = .new,
        .consumer = "quickformats.float_fp8 + safetensors f8_e5m2 weight loader",
        .metal = .supported,
        .cuda_ptx = .pending_hardware,
        .rdna_hsaco = .pending_hardware,
    },
    .{
        .format = .gguf_q4_0,
        .entry = "qs_fmt_decode_gguf_q4_0_bf16",
        .origin = .new,
        .consumer = "quickformats.gguf_codecs + GGUF WeightPlan weight loader",
        .metal = .supported,
        .cuda_ptx = .pending_hardware,
        .rdna_hsaco = .pending_hardware,
    },
    .{
        .format = .gguf_q8_0,
        .entry = "qs_fmt_decode_gguf_q8_0_bf16",
        .origin = .new,
        .consumer = "quickformats.gguf_codecs + GGUF WeightPlan weight loader",
        .metal = .supported,
        .cuda_ptx = .pending_hardware,
        .rdna_hsaco = .pending_hardware,
    },
    .{
        .format = .gguf_q4_k,
        .entry = "qs_fmt_decode_gguf_q4_k_bf16",
        .origin = .new,
        .consumer = "quickformats.gguf_codecs + quickquant gguf_q4_k_m_rules + GGUF WeightPlan weight loader",
        .metal = .supported,
        .cuda_ptx = .pending_hardware,
        .rdna_hsaco = .pending_hardware,
    },
};

pub fn assembleFormatsMsl(allocator: std.mem.Allocator) ![]u8 {
    return kg_common.assemblePortableMsl(allocator, kg_common.QS_KERNEL_HEADER, FORMATS_DECODE_SOURCE);
}

test "quickgroup-formats: support matrix, exact Metal attrs, and fail-closed launch geometry" {
    try std.testing.expectEqual(DECODE_ENTRIES.len, FORMAT_SUPPORT_MATRIX.len);
    // Zero unused 6-arg QS_METAL_ATTRS in format decode kernels.
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, "QS_METAL_ATTRS") == null);
    for (FORMAT_SUPPORT_MATRIX) |row| {
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.cuda_ptx);
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.rdna_hsaco);
        try std.testing.expect(row.consumer.len > 0);
        try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, row.entry) != null);
    }

    // Valid launch geometries
    const g_fp8 = try launchGeometryFp8E5M2(515, 128);
    try std.testing.expectEqual(@as(u32, 129), g_fp8.grid_x);
    try std.testing.expectEqual(@as(u32, 129), g_fp8.tg_x);

    const g_q4_0 = try launchGeometryGgufQ4_0(8192);
    try std.testing.expectEqual(@as(u32, 4096), g_q4_0.grid_x);
    try std.testing.expectEqual(@as(u32, 256), g_q4_0.tg_x);

    const g_q8_0 = try launchGeometryGgufQ8_0(8192);
    try std.testing.expectEqual(@as(u32, 2048), g_q8_0.grid_x);
    try std.testing.expectEqual(@as(u32, 256), g_q8_0.tg_x);

    const g_q4_k = try launchGeometryGgufQ4K(8192);
    try std.testing.expectEqual(@as(u32, 32), g_q4_k.grid_x);
    try std.testing.expectEqual(@as(u32, 32), g_q4_k.tg_x);

    // Fail-closed refusals on violated preconditions
    try std.testing.expectError(error.InvalidGroupSize, launchGeometryFp8E5M2(128, 0));
    try std.testing.expectError(error.InvalidShape, launchGeometryGgufQ4_0(33));
    try std.testing.expectError(error.InvalidShape, launchGeometryGgufQ8_0(33));
    try std.testing.expectError(error.InvalidShape, launchGeometryGgufQ4K(257));
}
