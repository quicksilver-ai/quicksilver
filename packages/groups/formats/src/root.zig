// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-formats` — Portable `.qk.hpp` activation quantization kernels (`qs_fmt_quant_q8_1_f32`).
//!
//! All entries in this package are bit-exact against `packages/quickformats` CPU reference codecs.
//! Support-matrix rule: CUDA and RDNA entries stay `pending_hardware` (never `supported`)
//! until physical hardware parity runs pass on CUDA and RDNA hardware.

const std = @import("std");
const kg_common = @import("quickgroup_common");
const formats_msl = @import("quickgroup_formats_msl");
const qf = @import("quickformats");

pub const FORMATS_QUANT_SOURCE = formats_msl.FORMATS_QUANT_SOURCE;
pub const FORMATS_QUANT_MSL = formats_msl.FORMATS_QUANT_MSL;
pub const FORMATS_HINT_V2_UNPACK_SOURCE = formats_msl.FORMATS_HINT_V2_UNPACK_SOURCE;
pub const FORMATS_HINT_V2_UNPACK_MSL = formats_msl.FORMATS_HINT_V2_UNPACK_MSL;

pub const QUANT_ENTRIES = [_][]const u8{
    "qs_fmt_quant_q8_1_f32",
};

pub const HINT_V2_UNPACK_ENTRIES = [_][]const u8{
    "qs_fmt_hint_v2_unpack_b2_i8",
    "qs_fmt_hint_v2_unpack_b3_i8",
    "qs_fmt_hint_v2_unpack_b4_i8",
    "qs_fmt_hint_v2_unpack_b5_i8",
    "qs_fmt_hint_v2_unpack_b6_i8",
};

pub const formats_abi = formats_msl.formats_abi;
pub const hint_v2 = formats_msl.hint_v2;
pub const Q8_1F32QuantParams = formats_abi.Q8_1F32QuantParams;
pub const HintV2UnpackParams = hint_v2.HintV2UnpackParams;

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

/// Single-owner launch geometry for F32 -> Q8_1 F32 (1 threadgroup of 32 threads per 32-element 40-byte block).
/// Preconditions (enforced by caller): `num_elems % 32 == 0`; `out` binding 4-byte aligned.
pub fn launchGeometryQ8_1F32(num_elems: u32) LaunchGeometry {
    std.debug.assert(num_elems % 32 == 0);
    const blocks = num_elems / 32;
    return .{ .kind = .threadgroups, .grid_x = blocks, .tg_x = 32 };
}

/// Single-owner launch geometry for HINT2–HINT6 v2 -> INT8 unpack (128 threads = 8 blocks of 256 weights).
pub fn launchGeometryHintV2Unpack(num_blocks: u32) LaunchGeometry {
    return .{ .kind = .threadgroups, .grid_x = (num_blocks + 7) / 8, .tg_x = 128 };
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

pub fn assembleFormatsQuantMsl(allocator: std.mem.Allocator) ![]u8 {
    return allocator.dupe(u8, FORMATS_QUANT_MSL);
}

test "quickgroup-formats: support matrix, exact Metal attrs, and launch geometry invariants" {
    try std.testing.expectEqual(QUANT_ENTRIES.len, QUANT_SUPPORT_MATRIX.len);
    // Zero unused 6-arg QS_METAL_ATTRS in format quantize kernels.
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "QS_METAL_ATTRS") == null);
    // Single-owner Q8_1 F32 quantize helpers live in qs_kernel.h (zero local scale/inv or loop duplication, #1120/#922).
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_q8_1_f32_sanitize_lane(") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_q8_1_f32_compute_scale(") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_q8_1_f32_compute_sum(") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_common.QS_KERNEL_HEADER, "qs_tg_store_q8_1_f32_block_last_use(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "qs_tg_store_q8_1_f32_block_last_use(") != null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, ">>= 1u") == null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "qs_q8_1_f32_compute_scale(") == null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "0x3C010204") == null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "precise_div_f32(") == null);
    for (QUANT_SUPPORT_MATRIX) |row| {
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.cuda_ptx);
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.rdna_hsaco);
        try std.testing.expect(row.consumer.len > 0);
        try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, row.entry) != null);
    }

    const g_q8_1 = launchGeometryQ8_1F32(8192);
    try std.testing.expectEqual(@as(u32, 256), g_q8_1.grid_x);
    try std.testing.expectEqual(@as(u32, 32), g_q8_1.tg_x);

    try std.testing.expectEqualStrings(formats_abi.PORTABLE_HEADER, formats_msl.FORMATS_ABI_HEADER_DISK);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_SOURCE, "struct QsQ8_1F32QuantParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_QUANT_MSL, formats_abi.PORTABLE_HEADER) != null);

    try std.testing.expectEqualStrings(hint_v2.PORTABLE_HEADER, formats_msl.HINT_V2_PARAMS_HEADER_DISK);
    for (HINT_V2_UNPACK_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, FORMATS_HINT_V2_UNPACK_SOURCE, entry) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, FORMATS_HINT_V2_UNPACK_MSL, hint_v2.PORTABLE_HEADER) != null);
    const g_hv2 = launchGeometryHintV2Unpack(17);
    try std.testing.expectEqual(@as(u32, 3), g_hv2.grid_x);
    try std.testing.expectEqual(@as(u32, 128), g_hv2.tg_x);
}

test {
    _ = hint_v2;
}
