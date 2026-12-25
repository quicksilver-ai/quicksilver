// SPDX-License-Identifier: Apache-2.0
//! Graphs that fuse stock MLX 0.33.0 operations and promise MLX's exact output bits.
//! Rule 6 (`tree.zig`) admits `MathOrder.mlx` strictly for graphs listed in `TABLE`.
//!
//! Each entry names the flattened MLX header prelude that `qs-fusion-gen` prepends before
//! `qs_kernel.h` and the reference description against which GPU parity tests verify 0-ULP
//! equality with stock MLX 0.33.0.

const std = @import("std");

/// Flattened stock MLX 0.33.0 header prelude prepended to a fusion unit at build time.
pub const Prelude = enum {
    /// Stock MLX `utils.h`, `unary_ops.h`, `binary_ops.h`, `ternary_ops.h` (`compiled_jit_preamble.metal`).
    compiled,
    /// Stock MLX quantized SIMT (`quantized.h`) + `unary_ops.h` + `binary_ops.h`.
    quantized,
    /// Stock MLX quantized NAX (`quantized_nax.h`) + `unary_ops.h` + `binary_ops.h`.
    quantized_nax,

    /// Unit name as `qs-fusion-gen` receives it via `unitIncludeName`.
    pub fn unitName(self: Prelude) []const u8 {
        return switch (self) {
            .compiled => "fusion/compiled_jit_preamble.metal",
            .quantized => "fusion/mlx_prelude_quantized.metal",
            .quantized_nax => "fusion/mlx_prelude_quantized_nax.metal",
        };
    }
};

pub const Q4PairRef = struct {
    graph_id: []const u8,
    prelude: Prelude,
    matmul: []const u8,
    compiled_tape: []const u8,
};

pub const Q4_PAIR_REFS = [_]Q4PairRef{
    .{
        .graph_id = "mlx_q4_swiglu_nax_bf16",
        .prelude = .quantized_nax,
        .matmul = "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
        .compiled_tape = "Sigmoid Multiply Multiply",
    },
    .{
        .graph_id = "mlx_q4_swiglu_nax_f16",
        .prelude = .quantized_nax,
        .matmul = "affine_qmm_t_nax_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
        .compiled_tape = "Sigmoid Multiply Multiply",
    },
    .{
        .graph_id = "mlx_q4_swiglu_qmv_bf16",
        .prelude = .quantized,
        .matmul = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
        .compiled_tape = "Sigmoid Multiply Multiply",
    },
    .{
        .graph_id = "mlx_q4_swiglu_qmv_f16",
        .prelude = .quantized,
        .matmul = "affine_qmv_fast_float16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
        .compiled_tape = "Sigmoid Multiply Multiply",
    },
};

pub const Reference = struct {
    graph_id: []const u8,
    prelude: Prelude,
    /// Human-readable MLX 0.33.0 compiled chain or kernel reference.
    ref_desc: []const u8,
};

/// Single-owner catalog of 1-input compiled activation chains (small-model hot chains first).
pub const UnaryChain = struct {
    id: []const u8,
    cpp_name: []const u8,
    ref_desc: []const u8,
};

pub const UNARY_CHAINS = [_]UnaryChain{
    // Priority chains for Qwen4 35B, Muse Glimmer, and Inkling 2
    .{ .id = "silu", .cpp_name = "Silu", .ref_desc = "Sigmoid Multiply" },
    .{ .id = "gelu_approx", .cpp_name = "GeluApprox", .ref_desc = "Maximum Minimum Power Multiply Add Multiply Tanh Add Multiply Multiply Multiply Subtract Multiply Add" },
    .{ .id = "hc_act", .cpp_name = "HcAct", .ref_desc = "Divide Sigmoid Multiply" },
    .{ .id = "gelu", .cpp_name = "Gelu", .ref_desc = "Divide Erf Add Multiply Divide" },
    // Remaining standard nn activations
    .{ .id = "gelu_approx_plain", .cpp_name = "GeluApproxPlain", .ref_desc = "Power Multiply Add Multiply Tanh Add Multiply Multiply" },
    .{ .id = "gelu_fast_approx", .cpp_name = "GeluFastApprox", .ref_desc = "Multiply Sigmoid Multiply" },
    .{ .id = "relu", .cpp_name = "Relu", .ref_desc = "Maximum" },
    .{ .id = "relu2", .cpp_name = "Relu2", .ref_desc = "Maximum Square" },
    .{ .id = "relu6", .cpp_name = "Relu6", .ref_desc = "Maximum Minimum" },
    .{ .id = "softplus", .cpp_name = "Softplus", .ref_desc = "LogAddExp" },
    .{ .id = "log_sigmoid", .cpp_name = "LogSigmoid", .ref_desc = "Negative LogAddExp Negative" },
    .{ .id = "softsign", .cpp_name = "Softsign", .ref_desc = "Abs Add Divide" },
    .{ .id = "mish", .cpp_name = "Mish", .ref_desc = "LogAddExp Tanh Multiply" },
    .{ .id = "hardswish", .cpp_name = "Hardswish", .ref_desc = "Add Maximum Minimum Multiply Divide" },
    .{ .id = "hard_tanh", .cpp_name = "HardTanh", .ref_desc = "Maximum Minimum" },
    .{ .id = "celu1", .cpp_name = "Celu1", .ref_desc = "Maximum Minimum Divide Exp Subtract Multiply Add" },
};

/// Single-owner catalog of 2-input gated activation chains (`act(gate) * x`).
pub const BinaryGatedChain = struct {
    id: []const u8,
    /// C++ prefix of the 1-input activation hook reused before `MlxMulB*Hook`.
    act_cpp_name: []const u8,
    ref_desc: []const u8,
};

pub const BINARY_GATED_CHAINS = [_]BinaryGatedChain{
    // Priority chains for Qwen4 35B, Muse Glimmer, Inkling 2, Gemma 3/4
    .{ .id = "swiglu", .act_cpp_name = "Silu", .ref_desc = "Sigmoid Multiply Multiply" },
    .{ .id = "geglu", .act_cpp_name = "GeluApprox", .ref_desc = "Maximum Minimum Power Multiply Add Multiply Tanh Add Multiply Multiply Multiply Subtract Multiply Add Multiply" },
    .{ .id = "geglu_plain", .act_cpp_name = "GeluApproxPlain", .ref_desc = "Power Multiply Add Multiply Tanh Add Multiply Multiply Multiply" },
    .{ .id = "geglu_exact", .act_cpp_name = "Gelu", .ref_desc = "Divide Erf Add Multiply Divide Multiply" },
    .{ .id = "geglu_fast", .act_cpp_name = "GeluFastApprox", .ref_desc = "Multiply Sigmoid Multiply Multiply" },
};

pub const FloatDTypeTag = enum {
    bf16,
    f16,
    f32,

    pub fn suffix(self: FloatDTypeTag) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .f16 => "f16",
            .f32 => "f32",
        };
    }

    pub fn cppSuffix(self: FloatDTypeTag) []const u8 {
        return switch (self) {
            .bf16 => "Bf16",
            .f16 => "F16",
            .f32 => "F32",
        };
    }
};

pub const FLOAT_DTYPES = [_]FloatDTypeTag{ .bf16, .f16, .f32 };
pub const HALF_DTYPES = [_]FloatDTypeTag{ .bf16, .f16 };

pub const ContigVariant = enum {
    v,
    vn,

    pub fn suffix(self: ContigVariant) []const u8 {
        return switch (self) {
            .v => "v",
            .vn => "vn",
        };
    }

    pub fn binSuffix(self: ContigVariant) []const u8 {
        return switch (self) {
            .v => "vv",
            .vn => "vvn",
        };
    }
};

pub const CONTIG_VARIANTS = [_]ContigVariant{ .v, .vn };

pub const GdnDTypePair = struct {
    a_dt: FloatDTypeTag,
    a_log_dt: FloatDTypeTag,

    pub fn suffix(self: GdnDTypePair) []const u8 {
        return self.a_dt.suffix() ++ "_" ++ self.a_log_dt.suffix();
    }

    pub fn cppSuffix(self: GdnDTypePair) []const u8 {
        return self.a_dt.cppSuffix() ++ self.a_log_dt.cppSuffix();
    }
};

pub const GDN_DTYPE_PAIRS = [_]GdnDTypePair{
    .{ .a_dt = .bf16, .a_log_dt = .bf16 },
    .{ .a_dt = .bf16, .a_log_dt = .f32 },
    .{ .a_dt = .f16, .a_log_dt = .f16 },
    .{ .a_dt = .f16, .a_log_dt = .f32 },
    .{ .a_dt = .f32, .a_log_dt = .f32 },
};

pub fn unaryContigGraphId(
    comptime chain: UnaryChain,
    comptime variant: ContigVariant,
    comptime dt: FloatDTypeTag,
) []const u8 {
    return "mlx_u1_" ++ chain.id ++ "_" ++ variant.suffix() ++ "_" ++ dt.suffix();
}

pub fn unaryStridedGraphId(
    comptime chain: UnaryChain,
    comptime dt: FloatDTypeTag,
) []const u8 {
    return "mlx_u1_" ++ chain.id ++ "_g_" ++ dt.suffix();
}

pub fn binaryContigGraphId(
    comptime chain_id: []const u8,
    comptime variant: ContigVariant,
    comptime dt: FloatDTypeTag,
) []const u8 {
    return "mlx_b2_" ++ chain_id ++ "_" ++ variant.binSuffix() ++ "_" ++ dt.suffix();
}

pub fn binaryStridedGraphId(
    comptime chain_id: []const u8,
    comptime dt: FloatDTypeTag,
) []const u8 {
    return "mlx_b2_" ++ chain_id ++ "_g_" ++ dt.suffix();
}

pub fn gdnGGraphId(comptime pair: GdnDTypePair) []const u8 {
    return "mlx_gdn_g_" ++ pair.suffix();
}

pub fn gdnGBetaGraphId(comptime pair: GdnDTypePair) []const u8 {
    return "mlx_gdn_g_beta_" ++ pair.suffix();
}

pub const COMPILED_TABLE_LEN: usize =
    (GDN_DTYPE_PAIRS.len * 2) +
    (BINARY_GATED_CHAINS.len * (CONTIG_VARIANTS.len + 1) * FLOAT_DTYPES.len) +
    (HALF_DTYPES.len * (CONTIG_VARIANTS.len + 1)) +
    (FLOAT_DTYPES.len * (CONTIG_VARIANTS.len + 1)) +
    (UNARY_CHAINS.len * (CONTIG_VARIANTS.len + 1) * FLOAT_DTYPES.len);

pub const TABLE_LEN: usize = Q4_PAIR_REFS.len + COMPILED_TABLE_LEN;

pub const TABLE: [TABLE_LEN]Reference = blk: {
    @setEvalBranchQuota(300_000);
    var out: [TABLE_LEN]Reference = undefined;
    var idx: usize = 0;

    for (Q4_PAIR_REFS) |qref| {
        out[idx] = .{
            .graph_id = qref.graph_id,
            .prelude = qref.prelude,
            .ref_desc = qref.compiled_tape,
        };
        idx += 1;
    }

    for (GDN_DTYPE_PAIRS) |pair| {
        out[idx] = .{
            .graph_id = gdnGGraphId(pair),
            .prelude = .compiled,
            .ref_desc = "AsType Exp Negative Add LogAddExp AsType Multiply Exp",
        };
        idx += 1;
    }
    for (GDN_DTYPE_PAIRS) |pair| {
        out[idx] = .{
            .graph_id = gdnGBetaGraphId(pair),
            .prelude = .compiled,
            .ref_desc = "AsType Exp Negative Add LogAddExp AsType Multiply Exp Sigmoid",
        };
        idx += 1;
    }
    for (BINARY_GATED_CHAINS) |chain| {
        for (CONTIG_VARIANTS) |variant| {
            for (FLOAT_DTYPES) |dt| {
                out[idx] = .{
                    .graph_id = binaryContigGraphId(chain.id, variant, dt),
                    .prelude = .compiled,
                    .ref_desc = chain.ref_desc,
                };
                idx += 1;
            }
        }
        for (FLOAT_DTYPES) |dt| {
            out[idx] = .{
                .graph_id = binaryStridedGraphId(chain.id, dt),
                .prelude = .compiled,
                .ref_desc = chain.ref_desc,
            };
            idx += 1;
        }
    }
    for (CONTIG_VARIANTS) |variant| {
        for (HALF_DTYPES) |dt| {
            out[idx] = .{
                .graph_id = binaryContigGraphId("swiglu_f32", variant, dt),
                .prelude = .compiled,
                .ref_desc = "AsType Sigmoid Multiply AsType Multiply AsType",
            };
            idx += 1;
        }
    }
    for (HALF_DTYPES) |dt| {
        out[idx] = .{
            .graph_id = binaryStridedGraphId("swiglu_f32", dt),
            .prelude = .compiled,
            .ref_desc = "AsType Sigmoid Multiply AsType Multiply AsType",
        };
        idx += 1;
    }
    for (CONTIG_VARIANTS) |variant| {
        for (FLOAT_DTYPES) |dt| {
            out[idx] = .{
                .graph_id = binaryContigGraphId("swiglu_oai", variant, dt),
                .prelude = .compiled,
                .ref_desc = "Maximum Minimum Add Minimum Multiply Sigmoid Multiply Multiply",
            };
            idx += 1;
        }
    }
    for (FLOAT_DTYPES) |dt| {
        out[idx] = .{
            .graph_id = binaryStridedGraphId("swiglu_oai", dt),
            .prelude = .compiled,
            .ref_desc = "Maximum Minimum Add Minimum Multiply Sigmoid Multiply Multiply",
        };
        idx += 1;
    }
    for (UNARY_CHAINS) |chain| {
        for (CONTIG_VARIANTS) |variant| {
            for (FLOAT_DTYPES) |dt| {
                out[idx] = .{
                    .graph_id = unaryContigGraphId(chain, variant, dt),
                    .prelude = .compiled,
                    .ref_desc = chain.ref_desc,
                };
                idx += 1;
            }
        }
        for (FLOAT_DTYPES) |dt| {
            out[idx] = .{
                .graph_id = unaryStridedGraphId(chain, dt),
                .prelude = .compiled,
                .ref_desc = chain.ref_desc,
            };
            idx += 1;
        }
    }
    if (idx != TABLE_LEN) @compileError("mlx_references.TABLE length mismatch");
    break :blk out;
};

pub fn find(graph_id: []const u8) ?Reference {
    for (TABLE) |r| {
        if (std.mem.eql(u8, r.graph_id, graph_id)) return r;
    }
    return null;
}
