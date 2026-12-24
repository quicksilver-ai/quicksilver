// SPDX-License-Identifier: Apache-2.0
//! Graphs that fuse vendored MLX kernels and promise MLX's bits. Rule 6 allows the `.mlx` math order only for these.
//!
//! An entry names the MLX kernels whose separate dispatches the graph replaces, and the MLX headers its core calls.
//! `src/gpu_tests/fusion_mlx.zig` walks this table and compares every entry with those kernels bit for bit, so an entry
//! without a test case fails there.

const std = @import("std");

/// Vendored MLX headers put in front of a unit, flattened at build time (`build.zig`).
pub const Prelude = enum {
    quantized,
    quantized_nax,

    /// Name of the flattened unit as `qs-fusion-gen` sees it.
    pub fn unitName(self: Prelude) []const u8 {
        return switch (self) {
            .quantized => "fusion/mlx_prelude_quantized.metal",
            .quantized_nax => "fusion/mlx_prelude_quantized_nax.metal",
        };
    }
};

pub const Reference = struct {
    graph_id: []const u8,
    prelude: Prelude,
    /// MLX's kernel for each matmul, by its name in the metallib.
    matmul: []const u8,
    /// Operations of MLX's compiled kernel that follows, in tape order.
    compiled_tape: []const u8,
};

pub const TABLE = [_]Reference{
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

pub fn find(graph_id: []const u8) ?Reference {
    for (TABLE) |r| {
        if (std.mem.eql(u8, r.graph_id, graph_id)) return r;
    }
    return null;
}
