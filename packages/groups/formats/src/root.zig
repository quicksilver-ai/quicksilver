// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-formats` — Portable `.qk.hpp` BF16 decode kernels for weight formats with no prior GPU kernel.
//!
//! All entries in this package are bit-exact against `packages/quickformats` CPU reference codecs.
//! Support-matrix rule: CUDA and RDNA decode entries stay `pending_hardware` (never `supported`)
//! until physical hardware parity runs pass on CUDA and RDNA hardware.

const std = @import("std");
const kg_common = @import("quickgroup_common");
const formats_msl = @import("quickgroup_formats_msl");
const qf = @import("quickformats");

pub const FORMATS_DECODE_SOURCE = formats_msl.FORMATS_DECODE_SOURCE;
pub const FORMATS_MSL = formats_msl.FORMATS_MSL;
pub const FORMATS_QUANT_SOURCE = formats_msl.FORMATS_QUANT_SOURCE;
pub const FORMATS_QUANT_MSL = formats_msl.FORMATS_QUANT_MSL;

pub const DECODE_ENTRIES = [_][]const u8{
    "qs_fmt_decode_fp8_e5m2_bf16",
    "qs_fmt_decode_gguf_q4_0_bf16",
    "qs_fmt_decode_gguf_q8_0_bf16",
    "qs_fmt_decode_gguf_q4_k_bf16",
};

pub const QUANT_ENTRIES = [_][]const u8{
    "qs_fmt_quant_q8_1_f32",
};

/// Minimal ABI parameter block for `qs_fmt_decode_fp8_e5m2_bf16` (zero dead fields).
pub const Fp8E5M2DecodeParams = extern struct {
    num_elems: u32,
    group_size: u32,
};

/// Minimal ABI parameter block for GGUF Q4_0 / Q8_0 / Q4_K decode kernels (zero dead fields).
pub const GgufDecodeParams = extern struct {
    num_elems: u32,
};

/// Minimal ABI parameter block for `qs_fmt_quant_q8_1_f32` (zero dead fields).
pub const Q8_1F32QuantParams = extern struct {
    num_elems: u32,
};

comptime {
    if (@sizeOf(Fp8E5M2DecodeParams) != 8) @compileError("Fp8E5M2DecodeParams ABI size mismatch");
    if (@offsetOf(Fp8E5M2DecodeParams, "num_elems") != 0) @compileError("Fp8E5M2DecodeParams.num_elems offset mismatch");
    if (@offsetOf(Fp8E5M2DecodeParams, "group_size") != 4) @compileError("Fp8E5M2DecodeParams.group_size offset mismatch");
    if (@sizeOf(GgufDecodeParams) != 4) @compileError("GgufDecodeParams ABI size mismatch");
    if (@offsetOf(GgufDecodeParams, "num_elems") != 0) @compileError("GgufDecodeParams.num_elems offset mismatch");
    if (@sizeOf(Q8_1F32QuantParams) != 4) @compileError("Q8_1F32QuantParams ABI size mismatch");
    if (@offsetOf(Q8_1F32QuantParams, "num_elems") != 0) @compileError("Q8_1F32QuantParams.num_elems offset mismatch");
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

pub const LaunchGeometry = struct {
    kind: enum { threads, threadgroups },
    grid_x: u32,
    tg_x: u32,
};

/// Single-owner launch geometry for OCP FP8 E5M2 -> BF16 (4 elements per thread).
/// Preconditions (enforced by caller `op_contract`): `group_size > 0`; `raw` and `out` bindings 4-byte aligned.
pub fn launchGeometryFp8E5M2(num_elems: u32) LaunchGeometry {
    const threads = (num_elems + 3) / 4;
    return .{ .kind = .threads, .grid_x = threads, .tg_x = @min(@max(threads, 1), 256) };
}

/// Single-owner launch geometry for GGUF Q4_0 -> BF16 (16 threads per 32-weight block).
/// Precondition (enforced by caller `op_contract`): `num_elems % 32 == 0`.
pub fn launchGeometryGgufQ4_0(num_elems: u32) LaunchGeometry {
    const blocks = num_elems / 32;
    const threads = blocks * 16;
    return .{ .kind = .threads, .grid_x = threads, .tg_x = @min(@max(threads, 1), 256) };
}

/// Single-owner launch geometry for GGUF Q8_0 -> BF16 (8 threads per 32-weight block).
/// Preconditions (enforced by caller `op_contract`): `num_elems % 32 == 0`; `out` binding 4-byte aligned.
pub fn launchGeometryGgufQ8_0(num_elems: u32) LaunchGeometry {
    const blocks = num_elems / 32;
    const threads = blocks * 8;
    return .{ .kind = .threads, .grid_x = threads, .tg_x = @min(@max(threads, 1), 256) };
}

/// Single-owner launch geometry for GGUF Q4_K -> BF16 (1 warp = 32 lanes per 256-weight super-block).
/// Preconditions (enforced by caller `op_contract`): `num_elems % 256 == 0`; `blocks` binding 4-byte aligned.
pub fn launchGeometryGgufQ4K(num_elems: u32) LaunchGeometry {
    const super_blocks = num_elems / 256;
    return .{ .kind = .threadgroups, .grid_x = super_blocks, .tg_x = 32 };
}

/// Single-owner launch geometry for F32 -> Q8_1 F32 (1 threadgroup of 32 threads per 32-element 40-byte block).
/// Preconditions (enforced by caller): `num_elems % 32 == 0`; `out` binding 4-byte aligned.
pub fn launchGeometryQ8_1F32(num_elems: u32) LaunchGeometry {
    std.debug.assert(num_elems % 32 == 0);
    const blocks = num_elems / 32;
    return .{ .kind = .threadgroups, .grid_x = blocks, .tg_x = 32 };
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

/// Single-source activation quantize support matrix: CUDA and RDNA stay `.pending_hardware`
/// until physical hardware parity runs pass on CUDA and RDNA hardware.
pub const QUANT_SUPPORT_MATRIX = [_]SupportRow{
    .{
        .format = .q8_1_f32,
        .entry = "qs_fmt_quant_q8_1_f32",
        .origin = .new,
        .consumer = "quickformats.gguf_codecs.quantizeQ8_1F32 + RDNA quantized GEMM/GEMV activation path (#207)",
        .metal = .supported,
        .cuda_ptx = .pending_hardware,
        .rdna_hsaco = .pending_hardware,
    },
};

pub fn assembleFormatsMsl(allocator: std.mem.Allocator) ![]u8 {
    return allocator.dupe(u8, FORMATS_MSL);
}

pub fn assembleFormatsQuantMsl(allocator: std.mem.Allocator) ![]u8 {
    return allocator.dupe(u8, FORMATS_QUANT_MSL);
}

test "quickgroup-formats: support matrix, exact Metal attrs, and launch geometry invariants" {
    try std.testing.expectEqual(DECODE_ENTRIES.len, FORMAT_SUPPORT_MATRIX.len);
    try std.testing.expectEqual(QUANT_ENTRIES.len, QUANT_SUPPORT_MATRIX.len);
    // Zero unused 6-arg QS_METAL_ATTRS in format decode/quantize kernels.
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, "QS_METAL_ATTRS") == null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "QS_METAL_ATTRS") == null);
    // Single-owner GGUF Q4_0 / Q8_0 decode helpers live in qs_kernel.h (zero local redefinition).
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_gguf_q4_0_decode_pair(") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_gguf_q8_0_decode_val(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, "qs_gguf_q4_0_decode_pair(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, "qs_gguf_q8_0_decode_val(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, "qs_u16 qs_fmt_read_u16_le(") == null);
    // Single-owner Q8_1 F32 quantize helpers live in qs_kernel.h (zero local scale/inv duplication, #1120/#922).
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_q8_1_f32_sanitize_lane(") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_q8_1_f32_compute_scale(") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_q8_1_f32_compute_sum(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "qs_q8_1_f32_sanitize_lane(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "qs_q8_1_f32_compute_scale(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "qs_q8_1_f32_compute_sum(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "0x3C010204") == null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "precise_div_f32(") == null);
    for (FORMAT_SUPPORT_MATRIX) |row| {
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.cuda_ptx);
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.rdna_hsaco);
        try std.testing.expect(row.consumer.len > 0);
        try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, row.entry) != null);
    }
    for (QUANT_SUPPORT_MATRIX) |row| {
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.cuda_ptx);
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.rdna_hsaco);
        try std.testing.expect(row.consumer.len > 0);
        try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, row.entry) != null);
    }

    const g_fp8 = launchGeometryFp8E5M2(515);
    try std.testing.expectEqual(@as(u32, 129), g_fp8.grid_x);
    try std.testing.expectEqual(@as(u32, 129), g_fp8.tg_x);

    const g_q4_0 = launchGeometryGgufQ4_0(8192);
    try std.testing.expectEqual(@as(u32, 4096), g_q4_0.grid_x);
    try std.testing.expectEqual(@as(u32, 256), g_q4_0.tg_x);

    const g_q8_0 = launchGeometryGgufQ8_0(8192);
    try std.testing.expectEqual(@as(u32, 2048), g_q8_0.grid_x);
    try std.testing.expectEqual(@as(u32, 256), g_q8_0.tg_x);

    const g_q4_k = launchGeometryGgufQ4K(8192);
    try std.testing.expectEqual(@as(u32, 32), g_q4_k.grid_x);
    try std.testing.expectEqual(@as(u32, 32), g_q4_k.tg_x);

    const g_q8_1 = launchGeometryQ8_1F32(8192);
    try std.testing.expectEqual(@as(u32, 256), g_q8_1.grid_x);
    try std.testing.expectEqual(@as(u32, 32), g_q8_1.tg_x);
}
