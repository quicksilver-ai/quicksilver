// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-elem`:
//! - Every declared entry is unique across all 5 units, matches `kernel void <name>(` in its
//!   own `.qk.hpp` unit, and routes back to that exact unit via `sourceFor`.
//! - Every `.qk.hpp` unit's `kernel void` count matches its entry list length (bijection).
//! - `backends.tsv` declares each unit's Metal-only math mode (`.precise` for `qs_elem_reduce_tile`, `.mlx_safe` for the other 4).
//! - Deleted dead kernels (`qs_elem_softmax_axis_{f32,bf16}`) are absent.

const std = @import("std");
const kg_elem = @import("quickgroup_elem");

const UnitSpec = struct {
    rel_path: []const u8,
    math_mode: []const u8,
    msl: []const u8,
    entries: []const [:0]const u8,
};

const ALL_UNITS = [_]UnitSpec{
    .{
        .rel_path = "kernels/qs_elem_unary_binary.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.UNARY_BINARY_MSL,
        .entries = &kg_elem.UNARY_BINARY_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_movement.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.MOVEMENT_MSL,
        .entries = &kg_elem.MOVEMENT_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_reduce_tile.qk.hpp",
        .math_mode = "precise",
        .msl = kg_elem.REDUCE_TILE_MSL,
        .entries = &kg_elem.REDUCE_TILE_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_index_sort_quant.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.INDEX_SORT_QUANT_MSL,
        .entries = &kg_elem.INDEX_SORT_QUANT_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_nn_sdpa.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.NN_SDPA_MSL,
        .entries = &kg_elem.NN_SDPA_ENTRIES,
    },
};

fn countKernelDecls(src: []const u8) usize {
    var count: usize = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "kernel void ") and !std.mem.startsWith(u8, line, "kernel void NAME(")) {
            count += 1;
        }
    }
    return count;
}

fn hasKernelDecl(src: []const u8, entry: []const u8, sig_buf: *[128]u8) !bool {
    const direct = try std.fmt.bufPrint(sig_buf, "kernel void {s}(", .{entry});
    return std.mem.indexOf(u8, src, direct) != null;
}

test "quickgroup-elem: manifests, bijection, uniqueness, sourceFor routing, and dead-kernel absence" {
    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "name: quickgroup-elem") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "test: zig build quickgroup-elem-test") != null);

    var row_buf: [160]u8 = undefined;
    var sig_buf: [128]u8 = undefined;
    var total_entries: usize = 0;

    for (ALL_UNITS, 0..) |unit, ui| {
        const row = try std.fmt.bufPrint(&row_buf, "{s}\tmetal\t{s}", .{ unit.rel_path, unit.math_mode });
        try std.testing.expect(std.mem.indexOf(u8, kg_elem.BACKENDS_MANIFEST, row) != null);

        // Exact bijection: number of kernel definitions (direct + macro-instantiated) equals entry list length.
        try std.testing.expectEqual(unit.entries.len, countKernelDecls(unit.msl));
        total_entries += unit.entries.len;

        for (unit.entries, 0..) |entry, ei| {
            // Unique within unit and across all subsequent units.
            for (unit.entries[ei + 1 ..]) |other| {
                try std.testing.expect(!std.mem.eql(u8, entry, other));
            }
            for (ALL_UNITS[ui + 1 ..]) |other_unit| {
                for (other_unit.entries) |other| {
                    try std.testing.expect(!std.mem.eql(u8, entry, other));
                }
            }

            // Defined in its unit MSL and routed back to this exact unit by sourceFor.
            try std.testing.expect(try hasKernelDecl(unit.msl, entry, &sig_buf));
            const routed = kg_elem.sourceFor(entry) orelse return error.MissingSourceForEntry;
            try std.testing.expectEqual(unit.msl.ptr, routed.ptr);
            try std.testing.expectEqual(unit.msl.len, routed.len);
        }
    }

    // 119 live kernels moved (5 dead/unreachable kernels deleted from legacy qs_elem_ops.metal,
    // qs_matmul_gen_{bf16,f32,f16} with #1369 and qs_elem_rope_{bf16,f32} with #1371),
    // plus 5 binary kernels for
    // bool, uint8, int8, uint16 and int16 (stock computes binary ops in the output dtype), plus 6
    // integer unary kernels for uint8, int8, uint16, int16, int64 and uint64, 4 64-bit sort kernels for int64/uint64, the clear and claim passes of
    // put_along_axis, 4 single-dispatch gather kernels by element width (qs_gather_{u8,u16,u32,u64}),
    // and 2 direct affine quantize kernels (qs_quantize_affine_{bf16,f16}, #1313), plus 1 native
    // bfloat sort gather kernel (qs_take_along_bf16, #1190), minus 4 legacy hand-written
    // reduction kernels replaced by stock MLX v0.33.0 reductions (#1362, #1369), minus
    // 15 legacy copy/cast/fill/slice kernels replaced by stock MLX v0.33.0 copy.h (#1369),
    // 9 legacy bitonic/argsort kernels replaced by stock MLX v0.33.0 sort.metal (#1369), and minus
    // 3 quantize, 2 legacy conv1d and 20 indexing kernels replaced by stock MLX v0.33.0 (#1369), minus 4 qs_where and 5
    // qs_arange kernels replaced by its ternary and arange kernels, and minus the random sampler and
    // categorical kernels, composed from MLX's own as stock does, and minus the
    // 5 qs_cum_axis kernels replaced by its scan.metal (#1369), and minus the 4
    // qs_dyn_slice_update kernels replaced by its copy.metal + compute_dynamic_offset (#1369).
    try std.testing.expectEqual(@as(usize, 28), total_entries);
    try std.testing.expect(kg_elem.sourceFor("qs_dyn_slice_update_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_where_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_arange_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_threefry_gen") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_random_categorical") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argsort_small") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bitonic_init") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bitonic_step_global") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bitonic_local_block") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bitonic_extract") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argsort_small_64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bitonic_init_64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bitonic_step_global_64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bitonic_local_block_64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_cast_any") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_copy_strided_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_fill_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_fill_u16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_fill_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_fill_u128x4") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_slice_update_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_slice_update_u16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_slice_update_u32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_slice_update_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_copy_into_slice_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_copy_into_slice_u16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_copy_into_slice_u16x4") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_copy_into_slice_u32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_copy_into_slice_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_quantize_affine_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_quantize_affine_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_quantize_affine_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_conv1d_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_conv1d_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_axis_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_axis_u16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_axis_u32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_axis_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_along_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_along_u16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_along_u32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_take_along_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_gather_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_gather_u16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_gather_u32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_gather_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_put_along_clear") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_put_along_claim") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_put_along_u8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_put_along_u16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_put_along_u32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_scatter_add_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_scatter_add_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_scatter_add_i32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_cum_axis_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_ln_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_ln_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_ln_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argmax_axis_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argmax_axis_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argmax_axis_i32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_dequantize_affine_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_dequantize_affine_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_dequantize_affine_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_rope_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_rope_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_unary_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_unary_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_unary_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_bf16_bcast_v8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_softmax_axis_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_softmax_axis_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_reduce_axis_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_reduce_axis_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_reduce_axis_i32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_reduce_axis_bool") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_reduce_axis_u32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_reduce_axis_i64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_reduce_axis_u64") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_matmul_gen_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_matmul_gen_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_matmul_gen_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_nonexistent_elem_kernel") == null);

    // Single-owner header tracking (#1364): every static unit records its inlined headers at assembly time.
    try std.testing.expectEqual(@as(usize, 1), kg_elem.UNARY_BINARY_HEADERS.len);
    try std.testing.expectEqualStrings("packages/groups/common/include/qs_kernel.h", kg_elem.UNARY_BINARY_HEADERS[0].path);
    try std.testing.expectEqual(@as(usize, 1), kg_elem.INDEX_SORT_QUANT_HEADERS.len);
    try std.testing.expectEqualStrings("packages/groups/common/include/qs_kernel.h", kg_elem.INDEX_SORT_QUANT_HEADERS[0].path);
}
