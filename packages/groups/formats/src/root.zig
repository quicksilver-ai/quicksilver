// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-formats` — Portable `.qk.hpp` BF16 and scaled-INT8 decode kernels for `quickformats`
//! for all supported quantization families.
//!
//! Support-matrix rule: CUDA and RDNA decode entries stay `pending_hardware` (never
//! `supported`) until Phase 3 physical hardware parity runs pass on GB10 / Strix Halo.

const std = @import("std");
const kg_common = @import("quickgroup_common");
const qf = @import("quickformats");

pub const FORMATS_DECODE_SOURCE = @embedFile("qs_formats_decode.qk.hpp");

pub const DECODE_ENTRIES = [_][]const u8{
    "qs_fmt_decode_fp8_e4m3_bf16",
    "qs_fmt_decode_fp8_e4m3_i8",
    "qs_fmt_decode_fp8_e5m2_bf16",
    "qs_fmt_decode_mlx_q4_g64_bf16",
    "qs_fmt_decode_mlx_q8_g64_bf16",
    "qs_fmt_decode_gguf_q4_0_bf16",
    "qs_fmt_decode_gguf_q8_0_bf16",
    "qs_fmt_decode_gguf_q4_k_bf16",
    "qs_fmt_decode_hint8_h256_bf16",
    "qs_fmt_decode_hint4l_g16_i8",
};

pub const DECODE_ENTRIES_CSV =
    "qs_fmt_decode_fp8_e4m3_bf16,qs_fmt_decode_fp8_e4m3_i8,qs_fmt_decode_fp8_e5m2_bf16," ++
    "qs_fmt_decode_mlx_q4_g64_bf16,qs_fmt_decode_mlx_q8_g64_bf16,qs_fmt_decode_gguf_q4_0_bf16," ++
    "qs_fmt_decode_gguf_q8_0_bf16,qs_fmt_decode_gguf_q4_k_bf16,qs_fmt_decode_hint8_h256_bf16," ++
    "qs_fmt_decode_hint4l_g16_i8";

pub const FormatDecodeParams = extern struct {
    num_elems: u32,
    cols: u32,
    group_size: u32,
    num_experts: u32,
};

comptime {
    if (@sizeOf(FormatDecodeParams) != 16) @compileError("FormatDecodeParams ABI size mismatch");
    if (@offsetOf(FormatDecodeParams, "num_elems") != 0) @compileError("FormatDecodeParams.num_elems offset mismatch");
    if (@offsetOf(FormatDecodeParams, "cols") != 4) @compileError("FormatDecodeParams.cols offset mismatch");
    if (@offsetOf(FormatDecodeParams, "group_size") != 8) @compileError("FormatDecodeParams.group_size offset mismatch");
    if (@offsetOf(FormatDecodeParams, "num_experts") != 12) @compileError("FormatDecodeParams.num_experts offset mismatch");
}

pub const BackendStatus = enum {
    supported,
    pending_hardware,
    unsupported,
};

pub const SupportRow = struct {
    format: qf.QuantFormat,
    entry: []const u8,
    metal: BackendStatus,
    cuda_ptx: BackendStatus,
    rdna_hsaco: BackendStatus,
};

/// Single-source decode support matrix: CUDA and RDNA stay `.pending_hardware` until
/// Phase 3 hardware parity runs pass on physical GB10 and Strix Halo hardware.
pub const FORMAT_SUPPORT_MATRIX = [_]SupportRow{
    .{ .format = .fp8_e4m3, .entry = "qs_fmt_decode_fp8_e4m3_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .fp8_e4m3, .entry = "qs_fmt_decode_fp8_e4m3_i8", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .fp8_e5m2, .entry = "qs_fmt_decode_fp8_e5m2_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .mlx_q4_g64, .entry = "qs_fmt_decode_mlx_q4_g64_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .mlx_q8_g64, .entry = "qs_fmt_decode_mlx_q8_g64_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .gguf_q4_0, .entry = "qs_fmt_decode_gguf_q4_0_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .gguf_q8_0, .entry = "qs_fmt_decode_gguf_q8_0_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .gguf_q4_k, .entry = "qs_fmt_decode_gguf_q4_k_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .hint8_h256, .entry = "qs_fmt_decode_hint8_h256_bf16", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
    .{ .format = .hint4l_g16_h256, .entry = "qs_fmt_decode_hint4l_g16_i8", .metal = .supported, .cuda_ptx = .pending_hardware, .rdna_hsaco = .pending_hardware },
};

pub fn assembleFormatsMsl(allocator: std.mem.Allocator) ![]u8 {
    return kg_common.assemblePortableMsl(allocator, kg_common.QS_KERNEL_HEADER, FORMATS_DECODE_SOURCE);
}

test "quickgroup-formats: CUDA and RDNA entries remain pending_hardware until Phase 3 parity" {
    try std.testing.expectEqual(DECODE_ENTRIES.len, FORMAT_SUPPORT_MATRIX.len);
    for (FORMAT_SUPPORT_MATRIX) |row| {
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.cuda_ptx);
        try std.testing.expectEqual(BackendStatus.pending_hardware, row.rdna_hsaco);
        try std.testing.expect(std.mem.indexOf(u8, FORMATS_DECODE_SOURCE, row.entry) != null);
    }
}
