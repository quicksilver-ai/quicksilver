// SPDX-License-Identifier: Apache-2.0
//! Row family `fus` (FUS-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    // Only the files that build or walk fusion trees: names like `prologue` have other meanings elsewhere.
    .{
        .id = "FUS-1",
        .added_by = "ZC1b",
        .scope = &.{
            "packages/quickgroup-fusion/src/",
            "packages/quickgroup-nax-int8/src/graphs.zig",
            "packages/quickgroup-nax-bf16/src/graphs.zig",
            "packages/quickgroup-catalog/src/fusion_gen_main.zig",
        },
        .owners = &.{
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "KernelNode" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "GemvCore" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "MatmulCore" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "MapCore" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "RopeSlots" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "RopeSlotContracts" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "RopeCore" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "walkNode" },
            .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "walk" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "file-scope comptime proof verifying slot_contracts field parity via @FieldType",
                .remover = "none: fusion traversal owner comptime proof",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "" },
                .name = "slots",
                .count = 1,
                .reason = "file-scope comptime proof verifying slots field parity via @FieldType",
                .remover = "none: fusion traversal owner comptime proof",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_hint8_loader" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_hint8_loader" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_fwht_block" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_fwht_block" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_dequant_f32" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_dequant_f32" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_bf16_weight_loader" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_bf16_weight_loader" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_rms_scale_prologue" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_rms_scale_prologue" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_residual_add" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_residual_add" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_store_bf16_elem" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_store_bf16_elem" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_store_bf16" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_store_bf16" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_append_kv" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_append_kv" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_down_proj_hint8_residual" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_down_proj_hint8_residual" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_map_hint8_to_bf16" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_map_hint8_to_bf16" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_linear_rms_scale" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_linear_rms_scale" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_linear_down_residual" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_linear_down_residual" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_rope_append_kv" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_rope_append_kv" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_rope_append_kv" },
                .name = "epilogue",
                .count = 2,
                .reason = "static Graph literal initializing Rope .slots.epilogue and .slot_contracts.epilogue fields",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_bf16_elem_loader" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_bf16_elem_loader" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_scale_f32_hook" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_scale_f32_hook" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_smoke_map_identity" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_smoke_map_identity" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_smoke_map_scaled" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_smoke_map_scaled" },
                .name = "slot_contracts",
                .count = 2,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_smoke_rope_empty" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_smoke_rope_empty" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_smoke_rope_empty" },
                .name = "epilogue",
                .count = 2,
                .reason = "static Graph literal initializing Rope .slots.epilogue and .slot_contracts.epilogue fields",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_split_gate_up_swiglu" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_split_gate_up_swiglu" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_store_bf16_hw_elem" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_store_bf16_hw_elem" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_packed_head_loader" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_packed_head_loader" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_qkv_split_store" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "node_qkv_split_store" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_drf04_swiglu" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_drf04_swiglu" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_drf05_qkv_norm_rope" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_drf05_qkv_norm_rope" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_drf05_qkv_norm_rope_mlx" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-fusion/src/graphs.zig", .decl = "graph_drf05_qkv_norm_rope_mlx" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_int8_tile_weight_loader" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_int8_tile_weight_loader" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_b256f_scale_fold" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_b256f_scale_fold" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_w8a16_int8_weight_loader" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_w8a16_int8_weight_loader" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_w8a16_b256f_scale_fold" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_w8a16_b256f_scale_fold" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_nax_store_bf16" },
                .name = "prologue",
                .count = 1,
                .reason = "static KernelNode literal initializing .prologue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "node_nax_store_bf16" },
                .name = "epilogue",
                .count = 1,
                .reason = "static KernelNode literal initializing .epilogue field",
                .remover = "none: static fusion node declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "graph_nax_gemm_i8_b256f_bf16" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "graph_nax_gemm_i8_b256f_bf16" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "graph_nax_w8a16_b256f_bf16" },
                .name = "slots",
                .count = 1,
                .reason = "static Graph literal initializing .slots field",
                .remover = "none: static fusion graph declaration",
            },
            .{
                .site = .{ .path = "packages/quickgroup-nax-int8/src/graphs.zig", .decl = "graph_nax_w8a16_b256f_bf16" },
                .name = "slot_contracts",
                .count = 1,
                .reason = "static Graph literal initializing .slot_contracts field",
                .remover = "none: static fusion graph declaration",
            },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "prologue" },
                .{ .exact = "epilogue" },
                .{ .exact = "slots" },
                .{ .exact = "slot_contracts" },
                .{ .exact = "walkNode" },
            },
        } },
    },
};

test "live row FUS-1: kill unauthorized KernelNode traversal" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const fus = findLiveRow("FUS-1") orelse return error.MissingFusRow;
    // FUS-1: unauthorized traversal in codegen.zig, in graphs.zig outside static node_*/graph_*
    // decls, AND in tree.zig outside the traversal owner functions ALL fail.
    {
        const fus_rows = [_]zc.Row{fus};
        var state = try zc.rules.RunState.init(a, &fus_rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);

        try zc.rules.checkBytes(
            a,
            "packages/quickgroup-fusion/src/tree.zig",
            "pub const KernelNode = struct { prologue: u32, epilogue: u32 };\n" ++
                "pub const GemvCore = struct { slots: u32, slot_contracts: u32 };\n" ++
                "pub const MapCore = struct { slots: u32, slot_contracts: u32 };\n" ++
                "pub const RopeSlots = struct { epilogue: u32 };\n" ++
                "pub const RopeSlotContracts = struct { epilogue: u32 };\n" ++
                "pub const RopeCore = struct { slots: u32, slot_contracts: u32 };\n" ++
                "fn walkNode(n: KernelNode) u32 { return n.prologue + n.epilogue; }\n" ++
                "pub fn walk(c: GemvCore) u32 { return c.slots; }\n" ++
                "pub fn rogueTreeHelper(n: KernelNode) u32 { return n.prologue; }\n",
            &fus_rows,
            NO_ALLOW,
            &state,
            &report,
        );
        try zc.rules.checkBytes(
            a,
            "packages/quickgroup-fusion/src/graphs.zig",
            "pub fn rogueGraphWalk(n: anytype) void { _ = n.epilogue; }\n",
            &fus_rows,
            NO_ALLOW,
            &state,
            &report,
        );
        try zc.rules.checkBytes(
            a,
            "packages/quickgroup-fusion/src/codegen.zig",
            "pub fn walkBad(n: anytype) void {\n    _ = n.prologue;\n    _ = @field(n, \"epilogue\");\n    _ = n.slots;\n}\n",
            &fus_rows,
            NO_ALLOW,
            &state,
            &report,
        );

        // Expect 5 FUS-1 findings: 1 in tree.zig (rogueTreeHelper), 1 in graphs.zig (rogueGraphWalk),
        // and 3 in codegen.zig (walkBad).
        try std.testing.expectEqual(@as(usize, 5), report.findings.items.len);
        for (report.findings.items) |f| {
            try std.testing.expectEqualStrings("FUS-1", f.row_id);
        }
        try std.testing.expectEqualStrings("rogueTreeHelper", report.findings.items[0].decl);
        try std.testing.expectEqualStrings("rogueGraphWalk", report.findings.items[1].decl);
        try std.testing.expectEqualStrings("walkBad", report.findings.items[2].decl);
    }
}
