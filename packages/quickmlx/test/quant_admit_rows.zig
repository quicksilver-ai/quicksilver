// SPDX-License-Identifier: Apache-2.0
//! Quantized mlx_* admission rows (#579, quantAdmit). Every row runs in its own process, so a
//! row that panics on a build without quantAdmit fails alone instead of aborting the table.
//! Row ids are the condition ids of the quant-admission map (paths.tsv) where one exists.
//!
//! `qs-quant-admit-rows [substring]` runs every row whose id contains the substring and exits 1
//! if any row fails. `qs-quant-admit-rows --row <id>` runs one row in this process.

const std = @import("std");
const qs = @import("quicksilver");
const m = @import("quickmlx").mlx;

const alloc = std.heap.page_allocator;

const Op = enum { quantize, dequantize, qmm, gather };

const Idx = struct {
    dt: m.mlx_dtype = .int32,
    shape: []const c_int,
    vals: []const f64,
};

/// One call. The quantized problem (codes, scales, biases) has w.shape[:-1] = `lead` and an
/// unpacked group axis `K`; every other field breaks or changes one argument.
const Case = struct {
    op: Op,
    bits: c_int = 4,
    gs: c_int = 64,
    mode: ?[*:0]const u8 = "affine",
    lead: []const c_int = &.{8},
    K: c_int = 64,
    w_dt: ?m.mlx_dtype = null,
    w_shape: ?[]const c_int = null,
    s_shape: ?[]const c_int = null,
    b_shape: ?[]const c_int = null,
    s_dt: m.mlx_dtype = .bfloat16,
    b_dt: m.mlx_dtype = .bfloat16,
    s_val: ?f64 = null,
    b_val: ?f64 = null,
    x_shape: ?[]const c_int = null,
    x_dt: m.mlx_dtype = .bfloat16,
    transpose: bool = true,
    lhs: ?Idx = null,
    rhs: ?Idx = null,
    dtype: ?m.mlx_dtype = null,
    /// Result dtype of a known-answer row; null means the call must be refused.
    want: ?m.mlx_dtype = null,
};

const Row = struct {
    id: []const u8,
    case: ?Case = null,
    func: ?*const fn (m.mlx_stream) anyerror!void = null,
};

fn c(id: []const u8, case: Case) Row {
    return .{ .id = id, .case = case };
}

const rows = [_]Row{
    // quantize
    c("Q2 bits < 0", .{ .op = .quantize, .bits = -4 }),
    .{ .id = "Q3 bits 3/5/6 x gs 32/64/128 pack stock's bitstream", .func = quantizeBits356 },
    c("Q4 bits 7", .{ .op = .quantize, .bits = 7 }),
    c("Q5 group_size < 0", .{ .op = .quantize, .gs = -64 }),
    c("Q6 group_size 0", .{ .op = .quantize, .gs = 0 }),
    c("Q7 group_size 16", .{ .op = .quantize, .gs = 16, .K = 256, .lead = &.{4} }),
    c("Q8 group_size 8 with bits 2", .{ .op = .quantize, .gs = 8, .bits = 2 }),
    c("Q9 K % group_size", .{ .op = .quantize, .K = 96, .lead = &.{4} }),
    c("Q10 1-D w", .{ .op = .quantize, .w_shape = &.{64} }),
    c("Q11 integer w", .{ .op = .quantize, .w_dt = .int32, .lead = &.{4} }),
    c("Q-mode mxfp4", .{ .op = .quantize, .mode = "mxfp4" }),
    c("Q-mode empty", .{ .op = .quantize, .mode = "" }),
    .{ .id = "Q-roundtrip 2/4/8 x gs 32/64/128", .func = quantizeRoundTrip },
    .{ .id = "Q12 K * bits >= 2^32", .func = quantizeKBitsOverI32 },
    .{ .id = "Q-stock f16, bf16 and f32 w against stock's bytes", .func = quantizeAgainstStock },

    // dequantize
    c("D1 mode mxfp4", .{ .op = .dequantize, .mode = "mxfp4" }),
    c("D1 mode empty", .{ .op = .dequantize, .mode = "" }),
    c("D2 bits < 0", .{ .op = .dequantize, .bits = -4 }),
    c("D4 bits 7", .{ .op = .dequantize, .bits = 7 }),
    c("D4 bits 7, w [8,14] unpacks to K 64", .{ .op = .dequantize, .bits = 7, .w_shape = &.{ 8, 14 } }),
    c("D3 bits 1, w [8,2] unpacks to K 64", .{ .op = .dequantize, .bits = 1, .w_shape = &.{ 8, 2 }, .want = .bfloat16 }),
    c("D5 group_size < 0", .{ .op = .dequantize, .gs = -64 }),
    c("D6 group_size 0", .{ .op = .dequantize, .gs = 0 }),
    c("D7 group_size 16", .{ .op = .dequantize, .gs = 16 }),
    c("D8 uint16 w", .{ .op = .dequantize, .w_dt = .uint16 }),
    c("D9a int32 w", .{ .op = .dequantize, .w_dt = .int32 }),
    c("D9b int64 w", .{ .op = .dequantize, .w_dt = .int64 }),
    c("D10 1-D w", .{ .op = .dequantize, .w_shape = &.{8}, .s_shape = &.{1}, .b_shape = &.{1} }),
    c("D11 scales [1,1]", .{ .op = .dequantize, .s_shape = &.{ 1, 1 }, .b_shape = &.{ 1, 1 } }),
    c("D11 scales [1,1], biases exact", .{ .op = .dequantize, .s_shape = &.{ 1, 1 } }),
    c("D12 scales last dim short", .{ .op = .dequantize, .gs = 32, .s_shape = &.{ 8, 1 }, .b_shape = &.{ 8, 1 } }),
    c("D13 biases shape differs", .{ .op = .dequantize, .b_shape = &.{ 1, 1 } }),
    c("D14 K % group_size", .{ .op = .dequantize, .K = 96, .lead = &.{2} }),
    c("D15 group_size > K", .{ .op = .dequantize, .gs = 128, .lead = &.{4}, .s_shape = &.{ 4, 1 }, .b_shape = &.{ 4, 1 } }),
    c("D16 integer output dtype", .{ .op = .dequantize, .dtype = .int32 }),
    c("D17 integer scales and biases", .{ .op = .dequantize, .s_dt = .int32, .b_dt = .int32 }),
    .{ .id = "D20 w.shape[-1] * 32 / bits overflows u32 to 64", .func = dequantizeOverflow },
    c("D21 flattened scales", .{ .op = .dequantize, .K = 128, .s_shape = &.{16}, .b_shape = &.{16} }),
    .{ .id = "D22 K > maxInt(i32)", .func = dequantizeKOverI32 },
    .{ .id = "D23 w.shape[-1] = 2^27 at 8 bits wraps the decode kernels", .func = dequantizeDecodeWrap },
    c("D24 biases dtype differs from scales", .{ .op = .dequantize, .bits = 4, .b_dt = .float32 }),
    .{ .id = "D-stock scales x out dtype against stock's bytes", .func = dequantizeAgainstStock },
    .{ .id = "D-stock A6 f32 scales 1.005 to bf16", .func = dequantizeA6 },
    .{ .id = "D-stock A9 f16 fused", .func = dequantizeA9 },
    .{ .id = "D-stock f16 rounds once (two f16 midpoint cases)", .func = dequantizeF16RoundsOnce },
    c("D-ok b2", .{ .op = .dequantize, .bits = 2, .want = .bfloat16 }),
    c("D-ok b3", .{ .op = .dequantize, .bits = 3, .want = .bfloat16 }),
    c("D-ok b4", .{ .op = .dequantize, .bits = 4, .want = .bfloat16 }),
    c("D-ok b5", .{ .op = .dequantize, .bits = 5, .want = .bfloat16 }),
    c("D-ok b6", .{ .op = .dequantize, .bits = 6, .want = .bfloat16 }),
    c("D-ok b8", .{ .op = .dequantize, .bits = 8, .want = .bfloat16 }),
    c("D-ok b3 gs32 3-D w", .{ .op = .dequantize, .bits = 3, .gs = 32, .lead = &.{ 2, 4 }, .want = .bfloat16 }),
    c("D-ok b6 gs128", .{ .op = .dequantize, .bits = 6, .gs = 128, .K = 128, .want = .bfloat16 }),
    c("D-ok dtype f32", .{ .op = .dequantize, .bits = 5, .dtype = .float32, .want = .float32 }),
    c("D-ok f16 scales", .{ .op = .dequantize, .bits = 8, .s_dt = .float16, .b_dt = .float16, .want = .float16 }),

    // quantized_matmul, transpose
    c("M1 mode mxfp4", .{ .op = .qmm, .mode = "mxfp4" }),
    c("M1 mode empty", .{ .op = .qmm, .mode = "" }),
    c("M3 bits < 0", .{ .op = .qmm, .bits = -4 }),
    c("M4 bits 0", .{ .op = .qmm, .bits = 0 }),
    c("M6 bits 1", .{ .op = .qmm, .bits = 1, .want = .bfloat16 }),
    c("M6 bits 1, w [8,2] unpacks to K 64", .{ .op = .qmm, .bits = 1, .w_shape = &.{ 8, 2 }, .want = .bfloat16 }),
    c("M7 bits 7", .{ .op = .qmm, .bits = 7 }),
    c("M7 bits 7, w [8,14] unpacks to K 64", .{ .op = .qmm, .bits = 7, .w_shape = &.{ 8, 14 } }),
    c("M7 bits 16", .{ .op = .qmm, .bits = 16 }),
    c("M8 bits 64", .{ .op = .qmm, .bits = 64 }),
    c("M9 group_size < 0", .{ .op = .qmm, .gs = -32, .bits = 8 }),
    c("M10 group_size 0", .{ .op = .qmm, .gs = 0, .bits = 8 }),
    c("M11 group_size 16", .{ .op = .qmm, .gs = 16 }),
    c("M12 x last dim > K, generic", .{ .op = .qmm, .bits = 8, .x_shape = &.{ 2, 129 } }),
    c("M12 x last dim < K, generic", .{ .op = .qmm, .bits = 8, .gs = 32, .x_shape = &.{ 2, 63 } }),
    c("M14 bf16 w", .{ .op = .qmm, .bits = 8, .w_dt = .bfloat16 }),
    c("M16 scales last dim short", .{ .op = .qmm, .bits = 8, .gs = 32, .s_shape = &.{ 8, 1 }, .b_shape = &.{ 8, 1 } }),
    c("M17 flattened scales, fast path", .{ .op = .qmm, .K = 128, .s_shape = &.{16}, .b_shape = &.{16} }),
    c("M17 gs32 scales layout, fast path", .{ .op = .qmm, .K = 128, .s_shape = &.{ 8, 4 }, .b_shape = &.{ 8, 4 } }),
    c("M18 scales [1,1]", .{ .op = .qmm, .bits = 8, .s_shape = &.{ 1, 1 }, .b_shape = &.{ 1, 1 } }),
    c("M19 K % group_size", .{ .op = .qmm, .bits = 8, .gs = 128, .K = 192 }),
    c("M20 group_size > K", .{ .op = .qmm, .bits = 8, .gs = 128, .s_shape = &.{ 8, 1 }, .b_shape = &.{ 8, 1 } }),
    c("M24 3-D w", .{ .op = .qmm, .lead = &.{ 2, 8 }, .want = .bfloat16 }),
    c("M25 1-D x", .{ .op = .qmm, .x_shape = &.{64}, .want = .bfloat16 }),
    c("M22 K 0", .{ .op = .qmm, .bits = 8, .gs = 32, .w_shape = &.{ 8, 0 }, .s_shape = &.{ 8, 0 }, .b_shape = &.{ 8, 0 }, .x_shape = &.{ 2, 0 } }),
    c("M27 f32 x, scales [1,1]", .{ .op = .qmm, .x_dt = .float32, .s_shape = &.{ 1, 1 }, .b_shape = &.{ 1, 1 } }),
    c("M28 int32 x with f32 scales gives f32", .{ .op = .qmm, .x_dt = .int32, .s_dt = .float32, .b_dt = .float32, .want = .float32 }),
    c("M29 f16 x with f32 scales gives f32", .{ .op = .qmm, .x_dt = .float16, .s_dt = .float32, .b_dt = .float32, .K = 32, .gs = 32, .want = .float32 }),
    c("M35 int8 scales and biases with f32 x", .{ .op = .qmm, .x_dt = .float32, .s_dt = .int8, .b_dt = .int8 }),
    .{ .id = "M36 K > maxInt(i32)", .func = qmmKOverI32 },
    c("M-ok fast q4 gs64", .{ .op = .qmm, .K = 128, .want = .bfloat16 }),
    c("M-ok fast q2 gs64", .{ .op = .qmm, .bits = 2, .K = 128, .want = .bfloat16 }),
    c("M-ok generic b2 gs32", .{ .op = .qmm, .bits = 2, .gs = 32, .want = .bfloat16 }),
    c("M-ok generic b4 gs32", .{ .op = .qmm, .bits = 4, .gs = 32, .want = .bfloat16 }),
    c("M-ok generic b8 gs32", .{ .op = .qmm, .bits = 8, .gs = 32, .want = .bfloat16 }),
    c("M-ok generic b2 gs128", .{ .op = .qmm, .bits = 2, .gs = 128, .K = 128, .want = .bfloat16 }),
    c("M-ok generic b4 gs128", .{ .op = .qmm, .bits = 4, .gs = 128, .K = 128, .want = .bfloat16 }),
    c("M-ok generic b8 gs128", .{ .op = .qmm, .bits = 8, .gs = 128, .K = 128, .want = .bfloat16 }),
    c("M5 b3 generic", .{ .op = .qmm, .bits = 3, .want = .bfloat16 }),
    c("M5 b5 generic", .{ .op = .qmm, .bits = 5, .want = .bfloat16 }),
    c("M5 b6 generic gs32", .{ .op = .qmm, .bits = 6, .gs = 32, .want = .bfloat16 }),
    c("M-ok non-bf16 f32 x, bf16 scales gives f32", .{ .op = .qmm, .bits = 3, .x_dt = .float32, .want = .float32 }),
    c("M-ok non-bf16 f16 x, f16 scales gives f16", .{ .op = .qmm, .x_dt = .float16, .s_dt = .float16, .b_dt = .float16, .K = 32, .gs = 32, .want = .float16 }),
    c("M-ok non-bf16 bf16 x, f32 scales gives f32", .{ .op = .qmm, .bits = 8, .s_dt = .float32, .b_dt = .float32, .want = .float32 }),
    c("M-ok batched x [2,3,K]", .{ .op = .qmm, .bits = 5, .x_shape = &.{ 2, 3, 64 }, .want = .bfloat16 }),

    // quantized_matmul, transpose=false
    c("M31 NT scales [1,1]", .{ .op = .qmm, .transpose = false, .s_shape = &.{ 1, 1 }, .b_shape = &.{ 1, 1 } }),
    c("M32 NT bits < 0", .{ .op = .qmm, .transpose = false, .bits = -4 }),
    c("M32 non-bf16 bits < 0", .{ .op = .qmm, .x_dt = .float32, .bits = -4 }),
    c("M30 NT x last dim != N", .{ .op = .qmm, .transpose = false, .x_shape = &.{ 3, 7 } }),
    c("M33 NT b3", .{ .op = .qmm, .transpose = false, .bits = 3, .want = .bfloat16 }),
    c("M-ok NT b4", .{ .op = .qmm, .transpose = false, .want = .bfloat16 }),
    c("M-ok NT b8 f32 x", .{ .op = .qmm, .transpose = false, .bits = 8, .x_dt = .float32, .want = .float32 }),
    // M34: the result dtype is affineQmmDType(x, result_type(scales, biases)), and the biases are
    // not rounded to the scales dtype first.
    c("M34 A NT bf16 x, bf16 scales, f32 biases gives f32", .{ .op = .qmm, .transpose = false, .gs = 32, .lead = &.{32}, .K = 32, .b_dt = .float32, .want = .float32 }),
    c("M34 B NT f16 x, bf16 scales 1/16, f32 biases -1-2^-10", .{ .op = .qmm, .transpose = false, .gs = 32, .lead = &.{32}, .K = 32, .x_dt = .float16, .b_dt = .float32, .s_val = 1.0 / 16.0, .b_val = -1.0 - 1.0 / 1024.0, .want = .float32 }),

    // gather_qmm (w [E, N, Kw]; x [.., 1, K])
    c("G1 mode mxfp4", .{ .op = .gather, .lead = &.{ 2, 8 }, .mode = "mxfp4" }),
    c("G1 mode empty", .{ .op = .gather, .lead = &.{ 2, 8 }, .mode = "" }),
    c("G2 transpose=false", .{ .op = .gather, .lead = &.{ 2, 32 }, .transpose = false, .x_shape = &.{ 2, 1, 32 }, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 0 } }, .want = .bfloat16 }),
    c("G2 transpose=false, 5 rows, f16", .{ .op = .gather, .lead = &.{ 2, 32 }, .transpose = false, .x_dt = .float16, .s_dt = .float16, .b_dt = .float16, .x_shape = &.{ 2, 5, 32 }, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 0 } }, .want = .float16 }),
    c("G2 x.shape[-1] is not w.shape[-2]", .{ .op = .gather, .lead = &.{ 2, 32 }, .transpose = false, .x_shape = &.{ 2, 1, 64 } }),
    c("G3 bits < 0", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = -4 }),
    c("G5 bits 7", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 7 }),
    c("G5 bits 7, w [2,8,14] unpacks to K 64", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 7, .w_shape = &.{ 2, 8, 14 } }),
    c("G6 group_size < 0", .{ .op = .gather, .lead = &.{ 2, 8 }, .gs = -64 }),
    c("G7 group_size 0", .{ .op = .gather, .lead = &.{ 2, 8 }, .gs = 0 }),
    c("G8 group_size 16", .{ .op = .gather, .lead = &.{ 2, 8 }, .gs = 16 }),
    c("G9 K % group_size", .{ .op = .gather, .lead = &.{ 2, 8 }, .K = 96 }),
    c("G10 group_size > K", .{ .op = .gather, .lead = &.{ 2, 8 }, .gs = 128, .s_shape = &.{ 2, 8, 1 }, .b_shape = &.{ 2, 8, 1 } }),
    c("G11 bf16 w", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 8, .w_dt = .bfloat16 }),
    c("G12 scales batch short", .{ .op = .gather, .lead = &.{ 4, 8 }, .s_shape = &.{ 1, 8, 1 }, .b_shape = &.{ 1, 8, 1 }, .rhs = .{ .shape = &.{3}, .vals = &.{ 3, 1, 2 } }, .x_shape = &.{ 3, 1, 64 } }),
    c("G13 scales row dim short", .{ .op = .gather, .lead = &.{ 2, 8 }, .s_shape = &.{ 2, 1, 1 }, .b_shape = &.{ 2, 1, 1 } }),
    c("G14 2-D w", .{ .op = .gather, .lead = &.{8}, .x_shape = &.{ 2, 1, 64 }, .rhs = .{ .shape = &.{2}, .vals = &.{ 0, 0 } }, .want = .bfloat16 }),
    c("G14 4-D w", .{ .op = .gather, .lead = &.{ 2, 3, 8 }, .x_shape = &.{ 2, 1, 64 }, .rhs = .{ .shape = &.{2}, .vals = &.{ 5, 2 } }, .want = .bfloat16 }),
    c("G17 empty x gives zeros", .{ .op = .gather, .lead = &.{ 2, 8 }, .x_shape = &.{ 0, 1, 64 }, .lhs = .{ .shape = &.{2}, .vals = &.{ 0, 0 } }, .want = .bfloat16 }),
    c("G16 E 0 with indices", .{ .op = .gather, .lead = &.{ 0, 8 }, .s_shape = &.{ 0, 8, 1 }, .b_shape = &.{ 0, 8, 1 }, .rhs = .{ .shape = &.{2}, .vals = &.{ 0, 0 } } }),
    c("G18 no indices, x rows > 1", .{ .op = .gather, .lead = &.{ 2, 8 }, .x_shape = &.{ 2, 3, 64 }, .want = .bfloat16 }),
    c("G27 indices with x rows > 1", .{ .op = .gather, .lead = &.{ 2, 8 }, .x_shape = &.{ 2, 3, 64 }, .rhs = .{ .shape = &.{2}, .vals = &.{ 0, 1 } }, .want = .bfloat16 }),
    c("G27 40 rows, f32", .{ .op = .gather, .lead = &.{ 2, 8 }, .x_dt = .float32, .x_shape = &.{ 2, 40, 64 }, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 1 } }, .want = .float32 }),
    c("G23 f32 indices", .{ .op = .gather, .lead = &.{ 2, 8 }, .rhs = .{ .dt = .float32, .shape = &.{2}, .vals = &.{ 1, 0 } } }),
    c("G31 integer scales", .{ .op = .gather, .lead = &.{ 2, 8 }, .s_dt = .int32, .b_dt = .int32 }),
    c("G4 b3", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 3, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 0 } }, .want = .bfloat16 }),
    c("G-ok b5 gs32", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 5, .gs = 32, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 1 } }, .want = .bfloat16 }),
    c("G-ok b6", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 6, .rhs = .{ .shape = &.{2}, .vals = &.{ 0, 1 } }, .want = .bfloat16 }),
    c("G-ok b2 gs128", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 2, .gs = 128, .K = 128, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 0 } }, .want = .bfloat16 }),
    c("G-ok b8", .{ .op = .gather, .lead = &.{ 2, 8 }, .bits = 8, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 0 } }, .want = .bfloat16 }),
    c("G-ok no indices", .{ .op = .gather, .lead = &.{ 2, 8 }, .want = .bfloat16 }),
    c("G-ok lhs only", .{ .op = .gather, .lead = &.{ 2, 8 }, .lhs = .{ .shape = &.{2}, .vals = &.{ 1, 0 } }, .want = .bfloat16 }),
    c("G19 rhs only, MoE x [T,1,1,K], T != E", .{ .op = .gather, .lead = &.{ 4, 8 }, .x_shape = &.{ 3, 1, 1, 64 }, .rhs = .{ .shape = &.{ 3, 2 }, .vals = &.{ 0, 3, 2, 1, 3, 0 } }, .want = .bfloat16 }),
    c("G20 lhs [1] with rhs [4]", .{ .op = .gather, .lead = &.{ 4, 8 }, .lhs = .{ .shape = &.{1}, .vals = &.{1} }, .rhs = .{ .shape = &.{4}, .vals = &.{ 3, 0, 2, 1 } }, .want = .bfloat16 }),
    c("G21 lhs only, more indices than x rows", .{ .op = .gather, .lead = &.{ 4, 8 }, .lhs = .{ .shape = &.{4}, .vals = &.{ 0, 1, 0, 1 } }, .want = .bfloat16 }),
    c("G22 lhs only, fewer indices than x rows", .{ .op = .gather, .lead = &.{ 1, 8 }, .x_shape = &.{ 4, 1, 64 }, .lhs = .{ .shape = &.{2}, .vals = &.{ 3, 1 } }, .want = .bfloat16 }),
    c("G24 uint8 indices", .{ .op = .gather, .lead = &.{ 4, 8 }, .x_shape = &.{ 4, 1, 64 }, .rhs = .{ .dt = .uint8, .shape = &.{4}, .vals = &.{ 2, 3, 0, 1 } }, .want = .bfloat16 }),
    c("G25 int64 indices", .{ .op = .gather, .lead = &.{ 4, 8 }, .x_shape = &.{ 4, 1, 64 }, .rhs = .{ .dt = .int64, .shape = &.{4}, .vals = &.{ 1, 3, 2, 0 } }, .want = .bfloat16 }),
    c("G29 int32 x gives bf16", .{ .op = .gather, .lead = &.{ 2, 8 }, .x_dt = .int32, .rhs = .{ .shape = &.{2}, .vals = &.{ 1, 0 } }, .want = .bfloat16 }),
    c("G30 f32 x, bf16 scales gives f32 (count >= E dequantizes every expert once)", .{ .op = .gather, .lead = &.{ 4, 8 }, .bits = 3, .x_dt = .float32, .x_shape = &.{ 3, 1, 1, 64 }, .rhs = .{ .shape = &.{ 3, 2 }, .vals = &.{ 0, 3, 2, 1, 3, 0 } }, .want = .float32 }),
    c("G-ok f32 x, E=16 with 2 indices dequantizes only the 2 experts", .{ .op = .gather, .lead = &.{ 16, 8 }, .x_dt = .float32, .rhs = .{ .shape = &.{2}, .vals = &.{ 13, 5 } }, .want = .float32 }),
    c("G-ok f32 x, f32 scales gives f32 (#585 bug 3)", .{ .op = .gather, .lead = &.{ 3, 8 }, .x_dt = .float32, .s_dt = .float32, .b_dt = .float32, .x_shape = &.{ 2, 1, 1, 64 }, .rhs = .{ .shape = &.{ 2, 2 }, .vals = &.{ 0, 1, 2, 0 } }, .want = .float32 }),
    c("G-ok MoE b4 T=4 topk=4 E=6 (#585 bug 1)", .{ .op = .gather, .lead = &.{ 6, 16 }, .x_shape = &.{ 4, 1, 1, 64 }, .rhs = .{ .dt = .uint32, .shape = &.{ 4, 4 }, .vals = &.{ 0, 1, 2, 3, 3, 4, 5, 0, 0, 1, 2, 3, 3, 4, 5, 0 } }, .want = .bfloat16 }),
};

// ── Driver ──────────────────────────────────────────────────────────────────

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var args: std.ArrayListUnmanaged([]const u8) = .empty;
    var it = try init.minimal.args.iterateAllocator(alloc);
    while (it.next()) |a| try args.append(alloc, a);

    if (args.items.len == 3 and std.mem.eql(u8, args.items[1], "--row")) {
        const row = for (rows) |r| {
            if (std.mem.eql(u8, r.id, args.items[2])) break r;
        } else {
            std.debug.print("no row '{s}'\n", .{args.items[2]});
            std.process.exit(2);
        };
        runRow(row) catch |err| {
            std.debug.print("[quant-admit] FAIL '{s}': {t}\n", .{ row.id, err });
            std.process.exit(1);
        };
        std.process.exit(0);
    }

    const filter: []const u8 = if (args.items.len > 1) args.items[1] else "";
    var failed: usize = 0;
    var ran: usize = 0;
    for (rows) |r| {
        if (std.mem.indexOf(u8, r.id, filter) == null) continue;
        ran += 1;
        var child = try std.process.spawn(io, .{
            .argv = &.{ args.items[0], "--row", r.id },
            .stdin = .ignore,
            .stdout = .inherit,
            .stderr = .inherit,
        });
        const term = try child.wait(io);
        const ok = switch (term) {
            .exited => |code| code == 0,
            else => false,
        };
        if (!ok) {
            failed += 1;
            switch (term) {
                .exited => |code| std.debug.print("[quant-admit] row '{s}' exited {d}\n", .{ r.id, code }),
                .signal => |sig| std.debug.print("[quant-admit] row '{s}' crashed: signal {d}\n", .{ r.id, @backingInt(sig) }),
                else => std.debug.print("[quant-admit] row '{s}' stopped abnormally\n", .{r.id}),
            }
        }
    }
    std.debug.print("[quant-admit] {d}/{d} rows passed\n", .{ ran - failed, ran });
    if (ran == 0 or failed != 0) std.process.exit(1);
}

fn runRow(row: Row) !void {
    const s = m.mlx_default_gpu_stream_new();
    if (row.func) |f| return f(s);
    return runCase(row.case.?, row.id, s);
}

// ── Inputs ──────────────────────────────────────────────────────────────────

/// The quantized problem behind w, scales and biases: weight(r, k) = scale * code + bias.
const Problem = struct {
    bits: u32,
    gs: usize,
    rows: usize,
    K: usize,
    codes: []u32,
    scales: []f64,
    biases: []f64,

    fn ng(p: Problem) usize {
        return @max(p.K / p.gs, 1);
    }

    fn weight(p: Problem, r: usize, k: usize) f64 {
        const i = r * p.ng() + @min(k / p.gs, p.ng() - 1);
        return p.scales[i] * @as(f64, @floatFromInt(p.codes[r * p.K + k])) + p.biases[i];
    }

    fn wordsPerRow(p: Problem) usize {
        return (p.K * p.bits + 31) / 32;
    }

    /// Codes packed as MLX's contiguous LSB-first bitstream, one row after another.
    fn packWords(p: Problem) []u32 {
        const wpr = p.wordsPerRow();
        const out = alloc.alloc(u32, @max(p.rows * wpr, 1)) catch @panic("oom");
        @memset(out, 0);
        for (0..p.rows) |r| {
            const row = out[r * wpr ..];
            for (0..p.K) |k| {
                const q = p.codes[r * p.K + k];
                const bit = k * p.bits;
                const off: u5 = @intCast(bit & 31);
                row[bit >> 5] |= q << off;
                if (@as(u32, off) + p.bits > 32) row[(bit >> 5) + 1] |= q >> @intCast(32 - @as(u32, off));
            }
        }
        return out;
    }
};

fn seedOf(id: []const u8) u64 {
    return std.hash.Wyhash.hash(0x579, id);
}

/// Dyadic scales {1, 1/2, 1/4} and biases -2^(bits-1) * scale keep every weight exact in bf16
/// and every partial sum exact in f32, so a correct kernel rounds only once, at the output.
fn makeProblem(cs: Case, seed: u64) Problem {
    const bits: u32 = switch (cs.bits) {
        1, 2, 3, 4, 5, 6, 8 => @intCast(cs.bits),
        else => 4,
    };
    const gs: usize = switch (cs.gs) {
        16, 32, 64, 128 => @intCast(cs.gs),
        else => 64,
    };
    var nrows: usize = 1;
    for (cs.lead) |d| nrows *= @intCast(d);
    const K: usize = @intCast(cs.K);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const codes = alloc.alloc(u32, @max(nrows * K, 1)) catch @panic("oom");
    for (codes) |*q| q.* = rnd.uintLessThan(u32, @as(u32, 1) << @intCast(bits));
    const ng = @max(K / gs, 1);
    const scales = alloc.alloc(f64, nrows * ng) catch @panic("oom");
    const biases = alloc.alloc(f64, nrows * ng) catch @panic("oom");
    const mid: f64 = @floatFromInt(@as(u32, 1) << @intCast(bits - 1));
    for (scales, biases) |*sc, *bi| {
        sc.* = cs.s_val orelse ([_]f64{ 1.0, 0.5, 0.25 })[rnd.uintLessThan(usize, 3)];
        bi.* = cs.b_val orelse -mid * sc.*;
    }
    return .{ .bits = bits, .gs = gs, .rows = nrows, .K = K, .codes = codes, .scales = scales, .biases = biases };
}

fn count(shape: []const c_int) usize {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    return n;
}

fn elemSize(dt: m.mlx_dtype) usize {
    return switch (dt) {
        .bool_, .uint8, .int8 => 1,
        .uint16, .int16, .float16, .bfloat16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64, .complex64 => 8,
    };
}

/// An array of dtype `dt` holding `vals` (cycled to fill `shape`).
fn newArray(dt: m.mlx_dtype, shape: []const c_int, vals: []const f64) m.mlx_array {
    const n = count(shape);
    const bytes = alloc.alloc(u8, @max(n * elemSize(dt), 1)) catch @panic("oom");
    for (0..n) |i| {
        const v = vals[i % vals.len];
        const at = bytes[i * elemSize(dt) ..];
        switch (dt) {
            .float32 => std.mem.writeInt(u32, at[0..4], @bitCast(@as(f32, @floatCast(v))), .little),
            .float16 => std.mem.writeInt(u16, at[0..2], @bitCast(@as(f16, @floatCast(v))), .little),
            .bfloat16 => std.mem.writeInt(u16, at[0..2], qs.f32ToBf16(@floatCast(v)), .little),
            .int8 => at[0] = @bitCast(@as(i8, @intFromFloat(v))),
            .uint8 => at[0] = @intFromFloat(v),
            .int16 => std.mem.writeInt(i16, at[0..2], @intFromFloat(v), .little),
            .uint16 => std.mem.writeInt(u16, at[0..2], @intFromFloat(v), .little),
            .int32 => std.mem.writeInt(i32, at[0..4], @intFromFloat(v), .little),
            .uint32 => std.mem.writeInt(u32, at[0..4], @intFromFloat(v), .little),
            .int64 => std.mem.writeInt(i64, at[0..8], @intFromFloat(v), .little),
            .uint64 => std.mem.writeInt(u64, at[0..8], @intFromFloat(v), .little),
            else => @panic("unsupported test dtype"),
        }
    }
    return m.mlx_array_new_data(bytes.ptr, shape.ptr, @intCast(shape.len), dt);
}

/// An array of dtype `dt` whose bytes are the packed words, cycled to fill `shape`.
fn newPackedArray(dt: m.mlx_dtype, shape: []const c_int, words: []const u32) m.mlx_array {
    const nbytes = count(shape) * elemSize(dt);
    const src = std.mem.sliceAsBytes(words);
    const bytes = alloc.alloc(u8, @max(nbytes, 1)) catch @panic("oom");
    for (bytes, 0..) |*b, i| b.* = src[i % src.len];
    return m.mlx_array_new_data(bytes.ptr, shape.ptr, @intCast(shape.len), dt);
}

fn concat(a: []const c_int, b: []const c_int) []c_int {
    const out = alloc.alloc(c_int, a.len + b.len) catch @panic("oom");
    @memcpy(out[0..a.len], a);
    @memcpy(out[a.len..], b);
    return out;
}

fn xValues(n: usize, dt: m.mlx_dtype, seed: u64) []f64 {
    var prng = std.Random.DefaultPrng.init(seed ^ 0x9e37_79b9);
    const rnd = prng.random();
    const out = alloc.alloc(f64, @max(n, 1)) catch @panic("oom");
    const int_x = dt == .int32 or dt == .int8 or dt == .int16 or dt == .int64;
    for (out) |*v| {
        const k: f64 = @floatFromInt(@as(i32, @intCast(rnd.uintLessThan(u32, 5))) - 2);
        v.* = if (int_x) k else k * 0.5;
    }
    return out;
}

// ── One case ────────────────────────────────────────────────────────────────

fn fail(comptime fmt: []const u8, args: anytype) error{RowFailed} {
    std.debug.print("[quant-admit] " ++ fmt ++ "\n", args);
    return error.RowFailed;
}

fn runCase(cs: Case, id: []const u8, s: m.mlx_stream) !void {
    const seed = seedOf(id);
    const p = makeProblem(cs, seed);
    const ng: c_int = @intCast(p.ng());
    const N: c_int = cs.lead[cs.lead.len - 1];
    const none = m.mlx_array_new();
    const gs = m.mlx_optional_int.some(cs.gs);
    const bits = m.mlx_optional_int.some(cs.bits);

    var w: m.mlx_array = undefined;
    var w_shape: []const c_int = undefined;
    if (cs.op == .quantize) {
        w_shape = cs.w_shape orelse concat(cs.lead, &.{cs.K});
        const vals = alloc.alloc(f64, p.rows * p.K) catch @panic("oom");
        for (0..p.rows) |r| for (0..p.K) |k| {
            vals[r * p.K + k] = p.weight(r, k);
        };
        w = newArray(cs.w_dt orelse .bfloat16, w_shape, vals);
    } else {
        w_shape = cs.w_shape orelse concat(cs.lead, &.{@intCast(p.wordsPerRow())});
        w = newPackedArray(cs.w_dt orelse .uint32, w_shape, p.packWords());
    }
    const sb_default = concat(cs.lead, &.{ng});
    const sc = newArray(cs.s_dt, cs.s_shape orelse sb_default, p.scales);
    const bi = newArray(cs.b_dt, cs.b_shape orelse sb_default, p.biases);

    const x_shape: []const c_int = cs.x_shape orelse switch (cs.op) {
        .qmm => if (cs.transpose) &[_]c_int{ 3, cs.K } else &[_]c_int{ 3, N },
        .gather => &[_]c_int{ 2, 1, cs.K },
        else => &[_]c_int{},
    };
    const x_vals = xValues(count(x_shape), cs.x_dt, seed);
    const x = newArray(cs.x_dt, x_shape, x_vals);
    const lhs = if (cs.lhs) |ix| newArray(ix.dt, ix.shape, ix.vals) else none;
    const rhs = if (cs.rhs) |ix| newArray(ix.dt, ix.shape, ix.vals) else none;

    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    var out = m.mlx_array_new();
    const before = out.ctx;
    var vec = m.mlx_vector_array_new();
    const vec_before = vec.ctx;
    const rc = switch (cs.op) {
        .quantize => m.mlx_quantize(&vec, w, gs, bits, cs.mode, none, s),
        .dequantize => m.mlx_dequantize(&out, w, sc, bi, gs, bits, cs.mode, none, if (cs.dtype) |d| m.mlx_optional_dtype.some(d) else m.mlx_optional_dtype.none(), s),
        .qmm => m.mlx_quantized_matmul(&out, x, w, sc, bi, cs.transpose, gs, bits, cs.mode, s),
        .gather => m.mlx_gather_qmm(&out, x, w, sc, bi, lhs, rhs, cs.transpose, gs, bits, cs.mode, none, false, s),
    };

    const want = cs.want orelse {
        if (rc == 0) return fail("'{s}': rc 0, want a refusal", .{id});
        if (out.ctx != before or vec.ctx != vec_before) return fail("'{s}': refused but *res changed", .{id});
        if (m.takeError(&err_buf) == null) return fail("'{s}': refused with no diagnostic", .{id});
        return;
    };
    if (rc != 0) return fail("'{s}': rc {d}: {s}", .{ id, rc, m.takeError(&err_buf) orelse "(no diagnostic)" });
    if (m.mlx_array_eval(out) != 0) return fail("'{s}': eval failed", .{id});

    // Host reference in f64; the inputs make it exact, so it rounds once to the result dtype.
    var ref_shape: std.ArrayListUnmanaged(c_int) = .empty;
    var ref: std.ArrayListUnmanaged(f64) = .empty;
    switch (cs.op) {
        .quantize => unreachable,
        .dequantize => {
            try ref_shape.appendSlice(alloc, w_shape[0 .. w_shape.len - 1]);
            try ref_shape.append(alloc, cs.K);
            for (0..p.rows) |r| for (0..p.K) |k| try ref.append(alloc, p.weight(r, k));
        },
        .qmm => if (x_shape.len > 2 and cs.lead.len > 1)
            try gatherReference(cs, p, x_shape, x_vals, &ref_shape, &ref)
        else {
            const inner: usize = @intCast(x_shape[x_shape.len - 1]);
            const outer = count(x_shape) / @max(inner, 1);
            const n_out: usize = if (cs.transpose) @intCast(N) else p.K;
            try ref_shape.appendSlice(alloc, x_shape[0 .. x_shape.len - 1]);
            try ref_shape.append(alloc, @intCast(n_out));
            for (0..outer) |i| for (0..n_out) |o| {
                var acc: f64 = 0;
                for (0..inner) |j| {
                    const wv = if (cs.transpose) p.weight(o, j) else p.weight(j, o);
                    acc += x_vals[i * inner + j] * wv;
                }
                try ref.append(alloc, acc);
            };
        },
        .gather => try gatherReference(cs, p, x_shape, x_vals, &ref_shape, &ref),
    }

    if (m.mlx_array_dtype(out) != want) return fail("'{s}': dtype {t}, want {t}", .{ id, m.mlx_array_dtype(out), want });
    const got_shape = m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)];
    if (!std.mem.eql(c_int, got_shape, ref_shape.items)) return fail("'{s}': shape {any}, want {any}", .{ id, got_shape, ref_shape.items });
    for (ref.items, 0..) |r, i| {
        const got = readAt(out, want, i);
        const exp = roundTo(r, want);
        if (got != exp) return fail("'{s}': element {d} got {d}, want {d}", .{ id, i, got, exp });
    }
}

/// out[i] = x[lhs[i]] times w[rhs[i]] (transposed or not), with lhs and rhs broadcast as stock does
/// (lhs defaults to arange(x batch) in x's batch shape, rhs to arange(E)).
fn gatherReference(cs: Case, p: Problem, x_shape: []const c_int, x_vals: []const f64, ref_shape: *std.ArrayListUnmanaged(c_int), ref: *std.ArrayListUnmanaged(f64)) !void {
    const w_batch = cs.lead[0 .. cs.lead.len - 1];
    const E = count(w_batch);
    const N: usize = @intCast(cs.lead[cs.lead.len - 1]);
    const M: usize = @intCast(x_shape[x_shape.len - 2]);
    const K: usize = @intCast(x_shape[x_shape.len - 1]);
    const n_out = if (cs.transpose) N else p.K;
    const x_batch = x_shape[0 .. x_shape.len - 2];
    const x_rows = count(x_batch);
    var lhs_vals = std.ArrayListUnmanaged(f64).empty;
    var rhs_vals = std.ArrayListUnmanaged(f64).empty;
    const lhs_shape: []const c_int = if (cs.lhs) |ix| ix.shape else x_batch;
    const rhs_shape: []const c_int = if (cs.rhs) |ix| ix.shape else w_batch;
    if (cs.lhs) |ix| try lhs_vals.appendSlice(alloc, ix.vals) else for (0..x_rows) |i| try lhs_vals.append(alloc, @floatFromInt(i));
    if (cs.rhs) |ix| try rhs_vals.appendSlice(alloc, ix.vals) else for (0..E) |i| try rhs_vals.append(alloc, @floatFromInt(i));

    const nd = @max(lhs_shape.len, rhs_shape.len);
    var bshape: [8]c_int = undefined;
    for (0..nd) |d| {
        const l = dimAt(lhs_shape, nd, d);
        const r = dimAt(rhs_shape, nd, d);
        bshape[d] = if (l == 1) r else l;
    }
    try ref_shape.appendSlice(alloc, bshape[0..nd]);
    try ref_shape.appendSlice(alloc, &.{ @intCast(M), @intCast(n_out) });
    for (0..count(bshape[0..nd])) |flat| {
        const li: usize = @intFromFloat(lhs_vals.items[bcastOffset(flat, bshape[0..nd], lhs_shape)]);
        const ri: usize = @intFromFloat(rhs_vals.items[bcastOffset(flat, bshape[0..nd], rhs_shape)]);
        for (0..M) |row| for (0..n_out) |o| {
            var acc: f64 = 0;
            if (x_rows > 0) for (0..K) |k| {
                const wv = if (cs.transpose) p.weight(ri * N + o, k) else p.weight(ri * N + k, o);
                acc += x_vals[(li * M + row) * K + k] * wv;
            };
            try ref.append(alloc, acc);
        };
    }
}

fn dimAt(shape: []const c_int, nd: usize, d: usize) c_int {
    const pad = nd - shape.len;
    return if (d < pad) 1 else shape[d - pad];
}

/// Offset into a row-major array of `shape` for element `flat` of the broadcast shape `bshape`.
fn bcastOffset(flat: usize, bshape: []const c_int, shape: []const c_int) usize {
    var rem = flat;
    var off: usize = 0;
    var stride: usize = 1;
    var d = bshape.len;
    while (d > 0) {
        d -= 1;
        const bd: usize = @intCast(bshape[d]);
        const coord = rem % bd;
        rem /= bd;
        const sd = dimAt(shape, bshape.len, d);
        if (sd != 1) off += coord * stride;
        stride *= @intCast(sd);
    }
    return off;
}

fn readAt(out: m.mlx_array, dt: m.mlx_dtype, i: usize) f64 {
    return switch (dt) {
        .float32 => m.mlx_array_data_float32(out).?[i],
        .float16 => m.mlx_array_data_float16(out).?[i],
        .bfloat16 => qs.bf16ToF32(m.mlx_array_data_bfloat16(out).?[i]),
        else => std.math.nan(f64),
    };
}

fn roundTo(v: f64, dt: m.mlx_dtype) f64 {
    return switch (dt) {
        .float32 => @as(f32, @floatCast(v)),
        .float16 => @as(f16, @floatCast(v)),
        .bfloat16 => qs.bf16ToF32(qs.f32ToBf16(@floatCast(v))),
        else => std.math.nan(f64),
    };
}

// ── Rows that are not one call ──────────────────────────────────────────────

fn quantizeRoundTrip(s: m.mlx_stream) !void {
    return quantizeKnownAnswer(s, &.{ 2, 4, 8 });
}

fn quantizeBits356(s: m.mlx_stream) !void {
    return quantizeKnownAnswer(s, &.{ 3, 5, 6 });
}

/// Quantize then dequantize returns w exactly when every group spans 0 to 2^bits - 1 steps of
/// 1/4: stock's affine quantize then picks scale -1/4 and bias max, stores value c / 4 as code
/// 2^bits - 1 - c, and no rounding happens. For f32 and bf16 w at each width and group size the
/// row checks the codes word for word against Problem.packWords (stock's contiguous LSB-first
/// bitstream), the exact scales and biases, and the round trip. At 3, 5 and 6 bits the first code
/// of each group that crosses a word boundary is pinned to 2^bits - 1, so both words hold its bits.
fn quantizeKnownAnswer(s: m.mlx_stream, widths: []const c_int) !void {
    const none = m.mlx_array_new();
    const R = 4;
    const K = 128;
    const shape = [_]c_int{ R, K };
    for ([_]m.mlx_dtype{ .float32, .bfloat16 }) |dt| for (widths) |b| for ([_]c_int{ 32, 64, 128 }) |g| {
        const nbits: u32 = @intCast(b);
        const gsz: usize = @intCast(g);
        const nbins: u32 = (@as(u32, 1) << @intCast(nbits)) - 1;
        const straddle: ?usize = for (0..32) |k| {
            if (k * nbits % 32 + nbits > 32) break k;
        } else null;
        const pinned = straddle orelse gsz; // gsz: no code to pin
        var prng = std.Random.DefaultPrng.init(@intCast(b * 1000 + g));
        const vals = alloc.alloc(f64, R * K) catch @panic("oom");
        const codes = alloc.alloc(u32, R * K) catch @panic("oom");
        for (vals, codes, 0..) |*v, *q, i| {
            const at = i % gsz;
            const c_val: u32 = if (at == 0 or at == pinned) 0 else if (at == 1) nbins else prng.random().uintAtMost(u32, nbins);
            v.* = @as(f64, @floatFromInt(c_val)) * 0.25;
            q.* = nbins - c_val;
        }
        const gs = m.mlx_optional_int.some(g);
        const bits = m.mlx_optional_int.some(b);
        var vec = m.mlx_vector_array_new();
        if (m.mlx_quantize(&vec, newArray(dt, &shape, vals), gs, bits, "affine", none, s) != 0) {
            var err_buf: [512]u8 = undefined;
            return fail("{t} b{d} gs{d}: quantize refused: {s}", .{ dt, b, g, m.takeError(&err_buf) orelse "(no diagnostic)" });
        }
        var wq = m.mlx_array_new();
        var sc = m.mlx_array_new();
        var bi = m.mlx_array_new();
        _ = m.mlx_vector_array_get(&wq, vec, 0);
        _ = m.mlx_vector_array_get(&sc, vec, 1);
        _ = m.mlx_vector_array_get(&bi, vec, 2);
        if (m.mlx_array_eval(wq) != 0 or m.mlx_array_eval(sc) != 0 or m.mlx_array_eval(bi) != 0) return fail("eval failed", .{});

        var no_sb = [_]f64{};
        const p: Problem = .{ .bits = nbits, .gs = gsz, .rows = R, .K = K, .codes = codes, .scales = &no_sb, .biases = &no_sb };
        const want_words = p.packWords();
        if (m.mlx_array_dtype(wq) != .uint32 or m.mlx_array_size(wq) != want_words.len) return fail("{t} b{d} gs{d}: w_q is {t} of {d} words, want uint32 of {d}", .{ dt, b, g, m.mlx_array_dtype(wq), m.mlx_array_size(wq), want_words.len });
        const words = m.mlx_array_data_uint32(wq).?[0..want_words.len];
        for (words, want_words, 0..) |got, want, i| {
            if (got != want) return fail("{t} b{d} gs{d} word {d}: 0x{x:0>8}, stock's bitstream 0x{x:0>8}", .{ dt, b, g, i, got, want });
        }
        if (straddle) |k| {
            const bit = k * nbits;
            const off: u5 = @intCast(bit % 32);
            const q = ((words[bit / 32] >> off) | (words[bit / 32 + 1] << @intCast(32 - @as(u32, off)))) & nbins;
            if (q != nbins) return fail("{t} b{d} gs{d}: code {d} across words {d} and {d} reads {d}, want {d}", .{ dt, b, g, k, bit / 32, bit / 32 + 1, q, nbins });
        }
        const n_groups = R * K / gsz;
        if (m.mlx_array_dtype(sc) != dt or m.mlx_array_dtype(bi) != dt or m.mlx_array_size(sc) != n_groups or m.mlx_array_size(bi) != n_groups) return fail("{t} b{d} gs{d}: scales/biases are not {t} of {d}", .{ dt, b, g, dt, n_groups });
        for (0..n_groups) |i| {
            const want_b = @as(f64, @floatFromInt(nbins)) * 0.25;
            if (readAt(sc, dt, i) != -0.25 or readAt(bi, dt, i) != want_b) return fail("{t} b{d} gs{d} group {d}: scale {d} bias {d}, want -0.25 and {d}", .{ dt, b, g, i, readAt(sc, dt, i), readAt(bi, dt, i), want_b });
        }

        var deq = m.mlx_array_new();
        if (m.mlx_dequantize(&deq, wq, sc, bi, gs, bits, "affine", none, m.mlx_optional_dtype.none(), s) != 0) return fail("{t} b{d} gs{d}: dequantize refused", .{ dt, b, g });
        if (m.mlx_array_eval(deq) != 0) return fail("eval failed", .{});
        if (m.mlx_array_dtype(deq) != dt) return fail("{t} b{d} gs{d}: dequantize gives {t}", .{ dt, b, g, m.mlx_array_dtype(deq) });
        for (vals, 0..) |want, i| {
            const got = readAt(deq, dt, i);
            if (got != want) return fail("{t} b{d} gs{d} element {d}: {d}, want {d}", .{ dt, b, g, i, got, want });
        }
    };
}

/// One value broadcast to `shape`: a huge argument that allocates nothing.
fn broadcastView(dt: m.mlx_dtype, v: f64, shape: []const c_int, s: m.mlx_stream) !m.mlx_array {
    var out = m.mlx_array_new();
    if (m.mlx_broadcast_to(&out, newArray(dt, &.{ 1, 1 }, &.{v}), shape.ptr, shape.len, s) != 0) return fail("broadcast_to failed", .{});
    return out;
}

fn expectRefused(id: []const u8, rc: c_int, out: m.mlx_array, before: @TypeOf(out.ctx), err_buf: []u8) !void {
    if (rc == 0) return fail("'{s}': rc 0, want a refusal", .{id});
    if (out.ctx != before) return fail("'{s}': refused but *res changed", .{id});
    if (m.takeError(err_buf) == null) return fail("'{s}': refused with no diagnostic", .{id});
}

/// w [1, 2^29] uint32 at 8 bits unpacks to K = 2^31, which fits u32 but not the i32 of a shape.
/// scales and biases have the matching shape [1, 2^25], so only the i32 range check can refuse.
const k_over_i32_w = [_]c_int{ 1, 1 << 29 };
const k_over_i32_sb = [_]c_int{ 1, 1 << 25 };

fn dequantizeKOverI32(s: m.mlx_stream) !void {
    const w = try broadcastView(.uint32, 0, &k_over_i32_w, s);
    const sb = try broadcastView(.bfloat16, 1.0, &k_over_i32_sb, s);
    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    var out = m.mlx_array_new();
    const before = out.ctx;
    const rc = m.mlx_dequantize(&out, w, sb, sb, m.mlx_optional_int.some(64), m.mlx_optional_int.some(8), "affine", m.mlx_array_new(), m.mlx_optional_dtype.none(), s);
    try expectRefused("D22", rc, out, before, &err_buf);
}

fn qmmKOverI32(s: m.mlx_stream) !void {
    const w = try broadcastView(.uint32, 0, &k_over_i32_w, s);
    const sb = try broadcastView(.bfloat16, 1.0, &k_over_i32_sb, s);
    const x = newArray(.bfloat16, &.{ 1, 64 }, &.{1.0});
    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    var out = m.mlx_array_new();
    const before = out.ctx;
    const rc = m.mlx_quantized_matmul(&out, x, w, sb, sb, true, m.mlx_optional_int.some(64), m.mlx_optional_int.some(8), "affine", s);
    try expectRefused("M36", rc, out, before, &err_buf);
}

/// quantize w [1, 2^29] at 8 bits: K * bits = 2^32 (u32 overflow on d8b66bf). The K * bits bound
/// refuses it before w is made contiguous, so nothing is allocated.
fn quantizeKBitsOverI32(s: m.mlx_stream) !void {
    const w = try broadcastView(.float32, 0.5, &k_over_i32_w, s);
    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    var vec = m.mlx_vector_array_new();
    const before = vec.ctx;
    const rc = m.mlx_quantize(&vec, w, m.mlx_optional_int.some(64), m.mlx_optional_int.some(8), "affine", m.mlx_array_new(), s);
    if (rc == 0) return fail("'Q12': rc 0, want a refusal", .{});
    if (vec.ctx != before) return fail("'Q12': refused but *res changed", .{});
    if (m.takeError(&err_buf) == null) return fail("'Q12': refused with no diagnostic", .{});
}

/// w [1, 2^27] at 8 bits: K = 2^29 fits u32 and i32, but the decode kernels' (K * bits) >> 5 in
/// u32 wraps to 0 and d8b66bf returns wrong rows with rc 0. The K * bits bound refuses it.
fn dequantizeDecodeWrap(s: m.mlx_stream) !void {
    const w = try broadcastView(.uint32, 0, &.{ 1, 1 << 27 }, s);
    const sb = try broadcastView(.bfloat16, 1.0, &.{ 1, 1 << 23 }, s);
    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    var out = m.mlx_array_new();
    const before = out.ctx;
    const rc = m.mlx_dequantize(&out, w, sb, sb, m.mlx_optional_int.some(64), m.mlx_optional_int.some(8), "affine", m.mlx_array_new(), m.mlx_optional_dtype.none(), s);
    try expectRefused("D23", rc, out, before, &err_buf);
}

// ── Rows against stock mlx-c's bytes ────────────────────────────────────────
//
// Each hash below is the FNV-1a 64 of stock's output bytes for the same input, recorded by
// running stock mlx-c (MLX 0.33.0, mlx-c 3a68346) on it. Scales, biases and w are non-dyadic, so
// any rounding to a narrower dtype changes the bytes.

fn fnv1a(a: m.mlx_array) u64 {
    const p: [*]const u8 = @ptrCast(m.mlx_array_data_float32(a).?);
    var h: u64 = 1469598103934665603;
    for (p[0..m.mlx_array_nbytes(a)]) |b| h = (h ^ b) *% 1099511628211;
    return h;
}

fn expectStock(id: []const u8, a: m.mlx_array, want_dt: m.mlx_dtype, want: u64) !void {
    if (m.mlx_array_eval(a) != 0) return fail("'{s}': eval failed", .{id});
    if (m.mlx_array_dtype(a) != want_dt) return fail("'{s}': dtype {t}, stock {t}", .{ id, m.mlx_array_dtype(a), want_dt });
    const got = fnv1a(a);
    if (got != want) return fail("'{s}': bytes differ from stock (fnv {x:0>16}, stock {x:0>16})", .{ id, got, want });
}

/// probe_dtype's dequantize problem: w [16, 8] at 4 bits (gs 32), scales and biases [16, 2].
fn probeDequantize(s: m.mlx_stream, sdt: m.mlx_dtype, out_dt: ?m.mlx_dtype) !m.mlx_array {
    var words: [16 * 8]f64 = undefined;
    for (0..16) |r| for (0..8) |w| {
        var word: u32 = 0;
        for (0..8) |j| word |= @as(u32, @intCast((r * 7 + (w * 8 + j) * 5 + 3) & 15)) << @intCast(4 * j);
        words[r * 8 + w] = @floatFromInt(word);
    };
    var sv: [32]f64 = undefined;
    var bv: [32]f64 = undefined;
    for (&sv, &bv, 0..) |*sc, *bi, i| {
        sc.* = 0.0123456789 * (1.0 + @as(f64, @floatFromInt(i % 7)) / 13.0);
        bi.* = -0.0987654321 * (1.0 + @as(f64, @floatFromInt(i % 5)) / 11.0);
    }
    var out = m.mlx_array_new();
    const dt = if (out_dt) |d| m.mlx_optional_dtype.some(d) else m.mlx_optional_dtype.none();
    const rc = m.mlx_dequantize(&out, newArray(.uint32, &.{ 16, 8 }, &words), newArray(sdt, &.{ 16, 2 }, &sv), newArray(sdt, &.{ 16, 2 }, &bv), m.mlx_optional_int.some(32), m.mlx_optional_int.some(4), "affine", m.mlx_array_new(), dt, s);
    if (rc != 0) {
        var err_buf: [512]u8 = undefined;
        return fail("dequantize refused: {s}", .{m.takeError(&err_buf) orelse "(no diagnostic)"});
    }
    return out;
}

fn dequantizeAgainstStock(s: m.mlx_stream) !void {
    const StockCase = struct { sdt: m.mlx_dtype, out: ?m.mlx_dtype, want_dt: m.mlx_dtype, fnv: u64 };
    const cases = [_]StockCase{
        .{ .sdt = .bfloat16, .out = null, .want_dt = .bfloat16, .fnv = 0xdcd6637e93b92da3 },
        .{ .sdt = .bfloat16, .out = .bfloat16, .want_dt = .bfloat16, .fnv = 0xdcd6637e93b92da3 },
        .{ .sdt = .bfloat16, .out = .float16, .want_dt = .float16, .fnv = 0xfe7d5707bdab9873 },
        .{ .sdt = .bfloat16, .out = .float32, .want_dt = .float32, .fnv = 0xc8a073a4f3d9ac03 },
        .{ .sdt = .float16, .out = null, .want_dt = .float16, .fnv = 0x774bd5707ba13c4b },
        .{ .sdt = .float16, .out = .bfloat16, .want_dt = .bfloat16, .fnv = 0x136fe6bee90ced3b },
        .{ .sdt = .float16, .out = .float16, .want_dt = .float16, .fnv = 0x774bd5707ba13c4b },
        .{ .sdt = .float16, .out = .float32, .want_dt = .float32, .fnv = 0xc452065f9ac192a7 },
        .{ .sdt = .float32, .out = null, .want_dt = .float32, .fnv = 0x28e7a223333cd993 },
        .{ .sdt = .float32, .out = .bfloat16, .want_dt = .bfloat16, .fnv = 0x49a39c00fbd1ddfb },
        .{ .sdt = .float32, .out = .float16, .want_dt = .float16, .fnv = 0xad8d6d74b2829253 },
        .{ .sdt = .float32, .out = .float32, .want_dt = .float32, .fnv = 0x28e7a223333cd993 },
    };
    var failed: usize = 0;
    for (cases) |cs| {
        var buf: [64]u8 = undefined;
        const id = std.fmt.bufPrint(&buf, "scales {t} to {t}", .{ cs.sdt, cs.want_dt }) catch "case";
        const out = try probeDequantize(s, cs.sdt, cs.out);
        expectStock(id, out, cs.want_dt, cs.fnv) catch {
            failed += 1;
        };
    }
    if (failed != 0) return fail("{d}/{d} dequantize cases differ from stock", .{ failed, cases.len });
}

/// probe_rev4's words8: w [4, 8] at 8 bits with every code q.
fn words8(q: u32) m.mlx_array {
    const word: f64 = @floatFromInt(q | q << 8 | q << 16 | q << 24);
    return newArray(.uint32, &.{ 4, 8 }, &.{word});
}

/// Map A6: f32 scales 1.005 and q 15 to a bf16 result. Stock computes in f32 (15.075) and rounds
/// once to 15.0625; rounding the scale to bf16 first gives 15.125.
fn dequantizeA6(s: m.mlx_stream) !void {
    var out = m.mlx_array_new();
    if (m.mlx_dequantize(&out, words8(15), newArray(.float32, &.{ 4, 1 }, &.{1.005}), newArray(.float32, &.{ 4, 1 }, &.{0}), m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "affine", m.mlx_array_new(), m.mlx_optional_dtype.some(.bfloat16), s) != 0) return fail("A6 refused", .{});
    try expectStock("A6", out, .bfloat16, 0x6d356bb78972f083);
}

/// Map A9: f16 scale 1.0009765625, bias -3, q 3. Stock gives 0.0029296875 (one rounding).
fn dequantizeA9(s: m.mlx_stream) !void {
    var out = m.mlx_array_new();
    if (m.mlx_dequantize(&out, words8(3), newArray(.float16, &.{ 4, 1 }, &.{1.0009765625}), newArray(.float16, &.{ 4, 1 }, &.{-3}), m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "affine", m.mlx_array_new(), m.mlx_optional_dtype.none(), s) != 0) return fail("A9 refused", .{});
    try expectStock("A9", out, .float16, 0xee57e6802d980f83);
}

/// f16 scales and biases compute in half and round once, as stock's affine_dequantize with
/// T = half does. Computing in f32 and then rounding to f16 lands on a midpoint in both cases:
/// case 1 (s 0x0421, q 31, b 0x3bff) gives 1.001953125 instead of 1.0009765625, and case 2
/// (s 16.03125, q 40, b 2^-24) gives 641.0 instead of 641.5.
fn dequantizeF16RoundsOnce(s: m.mlx_stream) !void {
    const Dr = struct { q: u32, s: f64, b: f64, fnv_f16: u64, fnv_f32: u64 };
    const cases = [_]Dr{
        .{ .q = 31, .s = 1057.0 / 16777216.0, .b = 2047.0 / 2048.0, .fnv_f16 = 0x63e10c45bfa08783, .fnv_f32 = 0x6c15192ea22d9783 },
        .{ .q = 40, .s = 16.03125, .b = 1.0 / 16777216.0, .fnv_f16 = 0xce769307d9d2fb83, .fnv_f32 = 0x2714936f01fbcb83 },
    };
    for (cases, 1..) |cs, n| {
        for ([_]?m.mlx_dtype{ null, .float32 }) |out_dt| {
            var out = m.mlx_array_new();
            const dt = if (out_dt) |d| m.mlx_optional_dtype.some(d) else m.mlx_optional_dtype.none();
            if (m.mlx_dequantize(&out, words8(cs.q), newArray(.float16, &.{ 4, 1 }, &.{cs.s}), newArray(.float16, &.{ 4, 1 }, &.{cs.b}), m.mlx_optional_int.some(32), m.mlx_optional_int.some(8), "affine", m.mlx_array_new(), dt, s) != 0) return fail("case {d} refused", .{n});
            var buf: [48]u8 = undefined;
            const id = std.fmt.bufPrint(&buf, "f16 case {d} to {t}", .{ n, out_dt orelse .float16 }) catch "case";
            try expectStock(id, out, out_dt orelse .float16, if (out_dt == null) cs.fnv_f16 else cs.fnv_f32);
        }
    }
}

/// Map A1/A2: quantize w [4, 64] (gs 64, 4 bits) of each float dtype. Stock computes in f32 and
/// stores scales and biases in w.dtype; the codes are the same for every dtype.
fn quantizeAgainstStock(s: m.mlx_stream) !void {
    var wv: [256]f64 = undefined;
    for (&wv, 0..) |*v, i| v.* = 0.7071067811865476 * @as(f64, @floatFromInt(@as(i64, @intCast(i * 37 % 23)) - 11)) / 7.0;
    const StockCase = struct { dt: m.mlx_dtype, fnv: [3]u64 };
    const cases = [_]StockCase{
        .{ .dt = .float16, .fnv = .{ 0xf42fd51a9613781f, 0x73bfbe02bdba36c3, 0xa197680a579aee83 } },
        .{ .dt = .bfloat16, .fnv = .{ 0xf42fd51a9613781f, 0x3f2ffd22c9e3c223, 0x770c22ac75bd22cb } },
        .{ .dt = .float32, .fnv = .{ 0xf42fd51a9613781f, 0xfde6bb02947a9973, 0xd6c896e8ee244e8b } },
    };
    for (cases) |cs| {
        var vec = m.mlx_vector_array_new();
        if (m.mlx_quantize(&vec, newArray(cs.dt, &.{ 4, 64 }, &wv), m.mlx_optional_int.some(64), m.mlx_optional_int.some(4), "affine", m.mlx_array_new(), s) != 0) return fail("quantize {t} refused", .{cs.dt});
        const parts = [3][]const u8{ "wq", "scales", "biases" };
        for (parts, cs.fnv, 0..) |name, want, i| {
            var part = m.mlx_array_new();
            if (m.mlx_vector_array_get(&part, vec, i) != 0) return fail("quantize {t}: {s} missing", .{ cs.dt, name });
            var buf: [64]u8 = undefined;
            const id = std.fmt.bufPrint(&buf, "quantize {t} {s}", .{ cs.dt, name }) catch name;
            try expectStock(id, part, if (i == 0) .uint32 else cs.dt, want);
        }
    }
}

/// w [1, 2^28 + 4] uint32 at 2 bits unpacks to 2^32 + 64 codes per row, which truncates to 64 in
/// u32, so scales [1, 1] would match a truncated K. Only the overflow check can refuse it. w is a
/// broadcast view of one word, so the test allocates no 1 GiB buffer.
fn dequantizeOverflow(s: m.mlx_stream) !void {
    const none = m.mlx_array_new();
    const one = newPackedArray(.uint32, &.{ 1, 1 }, &.{0});
    const wide = [_]c_int{ 1, (1 << 28) + 4 };
    var w = m.mlx_array_new();
    if (m.mlx_broadcast_to(&w, one, &wide, 2, s) != 0) return fail("broadcast_to failed", .{});
    const sc = newArray(.bfloat16, &.{ 1, 1 }, &.{1.0});
    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    var out = m.mlx_array_new();
    const before = out.ctx;
    const rc = m.mlx_dequantize(&out, w, sc, sc, m.mlx_optional_int.some(64), m.mlx_optional_int.some(2), "affine", none, m.mlx_optional_dtype.none(), s);
    if (rc == 0) return fail("rc 0, want a refusal", .{});
    if (out.ctx != before) return fail("refused but *res changed", .{});
    if (m.takeError(&err_buf) == null) return fail("refused with no diagnostic", .{});
}
