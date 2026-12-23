// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-elem` — Single-owner Metal elementwise kernel group.

const std = @import("std");
const common_header = @import("quickgroup_common_header");

const ERFINV_HEADER: []const u8 = @embedFile("kernels/qs_erfinv.h");
const ERFINV_HEADER_PATH: []const u8 = "packages/groups/elem/kernels/qs_erfinv.h";
const ERFINV_INCLUDE_MARKER: []const u8 = "#include \"qs_erfinv.h\"";

fn inlineErfinv(comptime unit: common_header.StaticUnit) common_header.StaticUnit {
    return common_header.inlineHeaderStatic(unit, .{
        .marker = ERFINV_INCLUDE_MARKER,
        .path = ERFINV_HEADER_PATH,
        .source = ERFINV_HEADER,
    });
}

pub const HeaderInput = common_header.HeaderInput;

pub const UNARY_BINARY_SOURCE: []const u8 = @embedFile("kernels/qs_elem_unary_binary.qk.hpp");
const UNARY_BINARY_UNIT = common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, UNARY_BINARY_SOURCE);
pub const UNARY_BINARY_MSL: []const u8 = UNARY_BINARY_UNIT.source;
pub const UNARY_BINARY_HEADERS: []const HeaderInput = UNARY_BINARY_UNIT.headers;

pub const MOVEMENT_SOURCE: []const u8 = @embedFile("kernels/qs_elem_movement.qk.hpp");
const MOVEMENT_UNIT = common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, MOVEMENT_SOURCE);
pub const MOVEMENT_MSL: []const u8 = MOVEMENT_UNIT.source;
pub const MOVEMENT_HEADERS: []const HeaderInput = MOVEMENT_UNIT.headers;

pub const REDUCE_TILE_SOURCE: []const u8 = @embedFile("kernels/qs_elem_reduce_tile.qk.hpp");
const REDUCE_TILE_UNIT = common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, REDUCE_TILE_SOURCE);
pub const REDUCE_TILE_MSL: []const u8 = REDUCE_TILE_UNIT.source;
pub const REDUCE_TILE_HEADERS: []const HeaderInput = REDUCE_TILE_UNIT.headers;

pub const INDEX_SORT_QUANT_SOURCE: []const u8 = @embedFile("kernels/qs_elem_index_sort_quant.qk.hpp");
const INDEX_SORT_QUANT_UNIT = inlineErfinv(common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, INDEX_SORT_QUANT_SOURCE));
pub const INDEX_SORT_QUANT_MSL: []const u8 = INDEX_SORT_QUANT_UNIT.source;
pub const INDEX_SORT_QUANT_HEADERS: []const HeaderInput = INDEX_SORT_QUANT_UNIT.headers;

pub const NN_SDPA_SOURCE: []const u8 = @embedFile("kernels/qs_elem_nn_sdpa.qk.hpp");
const NN_SDPA_UNIT = common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, NN_SDPA_SOURCE);
pub const NN_SDPA_MSL: []const u8 = NN_SDPA_UNIT.source;
pub const NN_SDPA_HEADERS: []const HeaderInput = NN_SDPA_UNIT.headers;
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

pub const UNARY_BINARY_ENTRIES = [_][:0]const u8{
    "qs_isfinite_bf16",
    "qs_isfinite_f32",
    "qs_isfinite_f16",
};

pub const MOVEMENT_ENTRIES = [_][:0]const u8{
    "qs_where_u8",
    "qs_where_u16",
    "qs_where_u32",
    "qs_where_u64",
    "qs_arange_f32",
    "qs_arange_bf16",
    "qs_arange_f16",
    "qs_arange_i8",
    "qs_arange_i16",
    "qs_arange_i32",
    "qs_arange_i64",
    "qs_arange_u8",
    "qs_arange_u16",
    "qs_arange_u32",
    "qs_arange_u64",
    "qs_pad_u8",
    "qs_pad_u16",
    "qs_pad_u32",
    "qs_pad_u64",
    "qs_dyn_slice_update_u8",
    "qs_dyn_slice_update_u16",
    "qs_dyn_slice_update_u32",
    "qs_dyn_slice_update_u64",
};

pub const REDUCE_TILE_ENTRIES = [_][:0]const u8{
    "qs_tile_general_u8",
    "qs_tile_general_u16",
    "qs_tile_general_u32",
    "qs_tile_general_u64",
    "qs_tile_vec16",
    "qs_cum_axis_f32",
    "qs_cum_axis_bf16",
    "qs_cum_axis_f16",
    "qs_cum_axis_i32",
    "qs_cum_axis_u64",
};

pub const INDEX_SORT_QUANT_ENTRIES = [_][:0]const u8{
    "qs_take_axis_u8",
    "qs_take_axis_u16",
    "qs_take_axis_u32",
    "qs_take_axis_u64",
    "qs_take_along_u8",
    "qs_take_along_u16",
    "qs_take_along_bf16",
    "qs_take_along_u32",
    "qs_take_along_u64",
    "qs_gather_u8",
    "qs_gather_u16",
    "qs_gather_u32",
    "qs_gather_u64",
    "qs_put_along_clear",
    "qs_put_along_claim",
    "qs_put_along_u8",
    "qs_put_along_u16",
    "qs_put_along_u32",
    "qs_scatter_add_f32",
    "qs_scatter_add_bf16",
    "qs_scatter_add_i32",
    "qs_quantize_affine_f32",
    "qs_quantize_affine_bf16",
    "qs_quantize_affine_f16",
    "qs_threefry_gen",
    "qs_random_categorical",
    "qs_gather_mm_bf16",
    "qs_gather_qmm_affine_bf16",
    "qs_qmm_affine_gen_bf16",
};

pub const NN_SDPA_ENTRIES = [_][:0]const u8{
    "qs_sdpa_masked_bf16",
    "qs_sdpa_masked_f32",
    "qs_sdpa_masked_mlx_bf16",
    "qs_sdpa_masked_mlx_f32",
    "qs_sdpa_masked_mlx_2pass_1_bf16",
    "qs_sdpa_masked_mlx_2pass_2_bf16",
    "qs_encode_fp8",
    "qs_decode_fp8",
    "qs_gated_delta",
    "qs_interval_mm",
    "qs_mask_mm",
    "qs_qq_groups",
    "qs_qq_dot",
};

/// Returns the single-owner MSL translation unit for an elementwise kernel,
/// or `null` if `fn_name` is not registered in `quickgroup-elem`.
pub fn sourceFor(fn_name: []const u8) ?[]const u8 {
    for (UNARY_BINARY_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return UNARY_BINARY_MSL;
    }
    for (MOVEMENT_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return MOVEMENT_MSL;
    }
    for (REDUCE_TILE_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return REDUCE_TILE_MSL;
    }
    for (INDEX_SORT_QUANT_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return INDEX_SORT_QUANT_MSL;
    }
    for (NN_SDPA_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return NN_SDPA_MSL;
    }
    return null;
}
