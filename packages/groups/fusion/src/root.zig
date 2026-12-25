// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-fusion` — Comptime KernelGroup binary tree, named core slots, single
//! `tree.walk(root, Visitor)` traversal owner, 6-rule comptime validator, single-source
//! host `Params` (`@Struct`), and C++14 header generator (FUS-1, #221 / #223 / #249).

const std = @import("std");
const qs = @import("quicksilver");
const qf = @import("quickformats");

pub const contract = @import("contract.zig");
pub const tree = @import("tree.zig");
pub const params = @import("params.zig");
pub const codegen = @import("codegen.zig");
pub const graphs = @import("graphs.zig");
pub const gen_table = @import("gen_table.zig");
pub const mlx_references = @import("mlx_references.zig");
pub const mlx_graphs = @import("mlx_graphs.zig");
pub const mlx_compiled_graphs = @import("mlx_compiled_graphs.zig");
pub const wave2_ops = @import("wave2_ops.zig");
pub const wave2b_ops = @import("wave2b_ops.zig");
pub const rdna_routing_ref = @import("rdna_routing_ref.zig");
pub const rdna_decode_ops_ref = @import("rdna_decode_ops_ref.zig");
pub const rdna_qwen4_aux_ref = @import("rdna_qwen4_aux_ref.zig");

test {
    _ = contract;
    _ = tree;
    _ = params;
    _ = codegen;
    _ = graphs;
    _ = gen_table;
    _ = mlx_references;
    _ = mlx_graphs;
    _ = mlx_compiled_graphs;
    _ = wave2_ops;
    _ = wave2b_ops;
    _ = rdna_routing_ref;
    _ = rdna_decode_ops_ref;
    _ = rdna_qwen4_aux_ref;
}

fn isFusionLocalType(comptime T: type) bool {
    @setEvalBranchQuota(10_000);
    const tn = @typeName(T);
    const prefixes = [_][]const u8{
        "contract.",
        "tree.",
        "params.",
        "codegen.",
        "graphs.",
    };
    inline for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, tn, pfx)) return true;
    }
    return false;
}

fn assertTypeZeroDefaults(comptime T: type, comptime depth: usize) !void {
    if (depth >= 12) return;
    switch (@typeInfo(T)) {
        .@"struct" => |si| {
            inline for (si.field_attrs, 0..) |fa, idx| {
                if (fa.default_value_ptr != null) {
                    std.debug.print("unexpected default value on {s}.{s}\n", .{
                        @typeName(T),
                        si.field_names[idx],
                    });
                    return error.DefaultValueForbidden;
                }
            }
            inline for (si.field_types) |FT| {
                if (comptime isFusionLocalType(FT)) {
                    try assertTypeZeroDefaults(FT, depth + 1);
                }
            }
            inline for (si.decl_names) |decl_name| {
                const decl = @field(T, decl_name);
                if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
                    try assertTypeZeroDefaults(decl, depth + 1);
                }
            }
        },
        .@"union" => |ui| {
            inline for (ui.field_types) |FT| {
                if (comptime isFusionLocalType(FT)) {
                    try assertTypeZeroDefaults(FT, depth + 1);
                }
            }
            inline for (ui.decl_names) |decl_name| {
                const decl = @field(T, decl_name);
                if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
                    try assertTypeZeroDefaults(decl, depth + 1);
                }
            }
        },
        .@"enum" => |ei| {
            inline for (ei.decl_names) |decl_name| {
                const decl = @field(T, decl_name);
                if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
                    try assertTypeZeroDefaults(decl, depth + 1);
                }
            }
        },
        else => {},
    }
}

fn assertModuleZeroDefaults(comptime M: type) !void {
    inline for (@typeInfo(M).@"struct".decl_names) |decl_name| {
        const decl = @field(M, decl_name);
        if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
            try assertTypeZeroDefaults(decl, 0);
        }
    }
}

test "fusion: recursive zero-default check across all pub structs, nested types, and unions" {
    try assertModuleZeroDefaults(contract);
    try assertModuleZeroDefaults(tree);
    try assertModuleZeroDefaults(params);
    try assertModuleZeroDefaults(codegen);
    try assertModuleZeroDefaults(graphs);
}

test "fusion: single-owner type identity for MathOrder, BackendKind, DType, TransformKind, QuantFormat" {
    try std.testing.expect(contract.MathOrder == qs.types.MathOrder);
    try std.testing.expect(contract.BackendKind == qs.BackendKind);
    try std.testing.expect(contract.DType == qs.types.DType);
    try std.testing.expect(contract.TransformKind == qf.manifest.TransformKind);
    try std.testing.expect(contract.QuantFormat == qf.QuantFormat);
    try std.testing.expectEqual(@as(u8, @intCast(qs.types.MAX_METAL_BUFFERS)), contract.MAX_METAL_BUFFERS);
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.metal));
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.cuda));
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.hip));
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.rdna4_hsa));
}

fn parseKernelHeaderUsizeDefine(src: []const u8, macro_name: []const u8) !usize {
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (!std.mem.startsWith(u8, line, "#define ")) continue;
        const rest = std.mem.trimStart(u8, line["#define ".len..], " \t");
        if (!std.mem.startsWith(u8, rest, macro_name)) continue;
        const after_name = rest[macro_name.len..];
        if (after_name.len == 0 or (after_name[0] != ' ' and after_name[0] != '\t')) continue;
        const tok_raw = std.mem.trimStart(u8, after_name, " \t");
        const tok_end = std.mem.indexOfAny(u8, tok_raw, " \t/") orelse tok_raw.len;
        const val_tok = std.mem.trimEnd(u8, tok_raw[0..tok_end], "uUlL");
        return try std.fmt.parseInt(usize, val_tok, 10);
    }
    return error.MissingKernelHeaderDefine;
}

test "#922 PR 5: qs_kernel.h QS_BLOCK_BYTES_* and QS_FP8_BLOCK128_* match quickformats.registry" {
    const hdr = @import("quickgroup_common_header").QS_KERNEL_HEADER;
    try std.testing.expectEqual(qf.QuantFormat.gguf_q4_0.blockBytes(), try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_GGUF_Q4_0"));
    try std.testing.expectEqual(qf.QuantFormat.gguf_q8_0.blockBytes(), try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_GGUF_Q8_0"));
    try std.testing.expectEqual(qf.QuantFormat.q8_1_f32.blockBytes(), try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_Q8_1_F32"));
    try std.testing.expectEqual(qf.QuantFormat.mxfp4.blockBytes(), try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_MXFP4"));
    try std.testing.expectEqual(qf.QuantFormat.gguf_q4_k.blockBytes(), try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_GGUF_Q4_K"));
    try std.testing.expectEqual(qf.QuantFormat.nvfp4.blockBytes(), try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_NVFP4"));
    try std.testing.expectEqual(qf.QuantFormat.hint8_h256.blockBytes(), try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_HINT8_H256"));
    try std.testing.expectEqual(qf.registry.HINT4XL_RECORD_BYTES, try parseKernelHeaderUsizeDefine(hdr, "QS_BLOCK_BYTES_HINT4XL_REC"));
    try std.testing.expectEqual(qf.registry.FP8_E4M3_BLOCK128X128.block_n, try parseKernelHeaderUsizeDefine(hdr, "QS_FP8_BLOCK128_N"));
    try std.testing.expectEqual(qf.registry.FP8_E4M3_BLOCK128X128.block_k, try parseKernelHeaderUsizeDefine(hdr, "QS_FP8_BLOCK128_K"));
    try std.testing.expectEqual(@as(usize, 128 * 128 + 4), qf.registry.FP8_E4M3_BLOCK128X128.blockBytes());
}

test "fusion: slotKindForField pins every (core, field) mapping" {
    try std.testing.expectEqual(contract.SlotKind.act_prepass, comptime tree.slotKindForField(.gemv, "act_prepass"));
    try std.testing.expectEqual(contract.SlotKind.act, comptime tree.slotKindForField(.gemv, "act"));
    try std.testing.expectEqual(contract.SlotKind.weight, comptime tree.slotKindForField(.gemv, "weight"));
    try std.testing.expectEqual(contract.SlotKind.k_fold, comptime tree.slotKindForField(.gemv, "k_fold"));
    try std.testing.expectEqual(contract.SlotKind.store, comptime tree.slotKindForField(.gemv, "store"));
    try std.testing.expectEqual(contract.SlotKind.map_in, comptime tree.slotKindForField(.map, "in"));
    try std.testing.expectEqual(contract.SlotKind.store, comptime tree.slotKindForField(.map, "store"));
    try std.testing.expectEqual(contract.SlotKind.rope_epilogue, comptime tree.slotKindForField(.rope, "epilogue"));
}

test "fusion: core-to-slot TypePair compatibility checked independently for every slot kind" {
    const f32_vt: contract.ValueType = .{ .dtype = .float32 };
    const bf16_vt: contract.ValueType = .{ .dtype = .bfloat16 };
    const f16_vt: contract.ValueType = .{ .dtype = .float16 };

    // 1. `.act` mismatch only (act outputs f32, core expects bf16 in; weight & store match f32).
    {
        var act_f32 = graphs.node_rms_scale_prologue;
        act_f32.contract.type_pairs = &.{.{ .in = bf16_vt, .out = f32_vt }};
        var g = graphs.graph_linear_rms_scale;
        g.single.gemv.slot_contracts.act.accepted_type_pairs = &.{.{ .in = bf16_vt, .out = f32_vt }};
        g.single.gemv.slots.act = &act_f32;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.act, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // 2. `.map_in` mismatch only (map `.in` outputs f16, core takes f32 -> f32; store matches f32).
    {
        var in_f16 = graphs.node_bf16_weight_loader;
        in_f16.contract.type_pairs = &.{.{ .in = bf16_vt, .out = f16_vt }};
        var g = graphs.graph_map_hint8_to_bf16;
        g.single.map.slot_contracts.in.accepted_type_pairs = &.{.{ .in = bf16_vt, .out = f16_vt }};
        g.single.map.slots.in = &in_f16;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.map_in, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // 3. `.act_prepass` mismatch only (prepass expects f16 in, core expects bf16 in; weight & store match).
    {
        var prepass_node = graphs.node_rms_scale_prologue;
        prepass_node.id = "rms_prepass";
        prepass_node.contract.cpp_symbol = "RmsPrepass";
        prepass_node.contract.role = .prepass_reduce;
        prepass_node.contract.granularity = .row_segment;
        prepass_node.contract.needs_context.row_len = true;
        prepass_node.contract.operands = &.{};
        prepass_node.contract.type_pairs = &.{.{ .in = f16_vt, .out = f32_vt }};
        var g = graphs.graph_linear_rms_scale;
        g.single.gemv.slots.act = null;
        g.single.gemv.slot_contracts.act_prepass.accepted_type_pairs = &.{.{ .in = f16_vt, .out = f32_vt }};
        g.single.gemv.slots.act_prepass = &prepass_node;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.act_prepass, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // 4. `.weight` mismatch only (weight outputs f16, core outputs f32; store expects f32 so ONLY weight fails).
    {
        var w_f16 = graphs.node_bf16_weight_loader;
        w_f16.contract.type_pairs = &.{.{ .in = bf16_vt, .out = f16_vt }};
        var g = graphs.graph_linear_rms_scale;
        g.single.gemv.slots.act = null;
        g.single.gemv.slot_contracts.weight.accepted_type_pairs = &.{.{ .in = bf16_vt, .out = f16_vt }};
        g.single.gemv.slots.weight = &w_f16;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.weight, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // 5. `.k_fold` mismatch only (k_fold takes/outputs f16 while core outputs f32; weight & store match f32).
    {
        var kf_node = graphs.node_rms_scale_prologue;
        kf_node.id = "k_fold_scale";
        kf_node.contract.cpp_symbol = "KFoldScale";
        kf_node.contract.role = .k_fold;
        kf_node.contract.granularity = .block_1d;
        kf_node.contract.operands = &.{};
        kf_node.contract.type_pairs = &.{.{ .in = f16_vt, .out = f16_vt }};
        var g = graphs.graph_linear_rms_scale;
        g.single.gemv.slots.act = null;
        g.single.gemv.slot_contracts.k_fold.accepted_type_pairs = &.{.{ .in = f16_vt, .out = f16_vt }};
        g.single.gemv.slots.k_fold = &kf_node;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.k_fold, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // 6. `.store` mismatch only (store expects f16 in while core outputs f32; weight matches f32).
    {
        var st_f16 = graphs.node_store_bf16_elem;
        st_f16.contract.type_pairs = &.{.{ .in = f16_vt, .out = bf16_vt }};
        var g = graphs.graph_linear_rms_scale;
        g.single.gemv.slots.act = null;
        g.single.gemv.slot_contracts.store.accepted_type_pairs = &.{.{ .in = f16_vt, .out = bf16_vt }};
        g.single.gemv.slots.store = &st_f16;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.store, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // 7. `.rope_epilogue` mismatch only (epilogue expects f32 in while rope core outputs bf16).
    {
        var epi_f32 = graphs.node_append_kv;
        epi_f32.contract.type_pairs = &.{.{ .in = f32_vt, .out = bf16_vt }};
        var g = graphs.graph_rope_append_kv;
        g.single.rope.slot_contracts.epilogue.accepted_type_pairs = &.{.{ .in = f32_vt, .out = bf16_vt }};
        g.single.rope.slots.epilogue = &epi_f32;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.rope_epilogue, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }
}

test "fusion: PHASE1_AOT_MATRIX has .mlx entries only with an MLX reference and covers all four backends" {
    var seen_metal = false;
    var seen_cuda = false;
    var seen_hip = false;
    var seen_rdna4 = false;
    for (graphs.PHASE1_AOT_MATRIX) |entry| {
        try std.testing.expectEqual(mlx_references.find(graphs.graphRootId(entry.graph)) != null, entry.math_order == .mlx);
        switch (entry.backend) {
            .metal => seen_metal = true,
            .cuda => seen_cuda = true,
            .hip => seen_hip = true,
            .rdna4_hsa => seen_rdna4 = true,
        }
    }
    try std.testing.expect(seen_metal);
    try std.testing.expect(seen_cuda);
    try std.testing.expect(seen_hip);
    try std.testing.expect(seen_rdna4);
}

test "fusion: composition-order trace visits prologue -> node -> core -> epilogue" {
    const res = tree.validateGraph(graphs.graph_down_proj_hint8_residual, .fast_lossless, .metal);
    switch (res) {
        .err => |f| {
            std.debug.print("unexpected failure: {s} -> {s} ({s})\n", .{ f.parent, f.child, f.reason });
            return error.UnexpectedValidationFailure;
        },
        .ok => |s| {
            try std.testing.expectEqual(@as(usize, 5), s.node_count);
            try std.testing.expectEqual(@as(u8, 1), s.stage_count);
            try std.testing.expect(s.available_backends.metal);
            try std.testing.expect(s.available_backends.cuda);
            try std.testing.expect(s.available_backends.hip);
            try std.testing.expect(s.available_backends.rdna4_hsa);
        },
    }

    var trace: std.ArrayList([]const u8) = .empty;
    defer trace.deinit(std.testing.allocator);
    var vals = [_]f32{ 2.0, 3.0 };
    const weights = [_]f32{ 4.0, 5.0 };
    const residual = [_]f32{ 1.0, -1.0 };
    var ctx: tree.CpuRefContext = .{
        .trace = &trace,
        .allocator = std.testing.allocator,
        .values = &vals,
        .aux = &residual,
        .weights = &weights,
        .rows = 1,
        .cols = 2,
        .math_order = .fast_lossless,
    };
    try tree.runComposedCpuRef(graphs.graph_down_proj_hint8_residual, &ctx);
    try std.testing.expectEqual(@as(usize, 5), trace.items.len);
    try std.testing.expectEqualStrings("hint8_loader_16x16", trace.items[0]);
    try std.testing.expectEqualStrings("fwht_block_16x16", trace.items[1]);
    try std.testing.expectEqualStrings("dequant_f32", trace.items[2]);
    try std.testing.expectEqualStrings("gemv_core", trace.items[3]);
    try std.testing.expectEqualStrings("residual_add", trace.items[4]);
}

test "fusion: single-check refusal tests for every rule, root role/arity, identifiers, and buffer dtypes" {
    const base_gemv = graphs.graph_linear_rms_scale.single.gemv;
    const act_slot = base_gemv.slot_contracts.act;
    const weight_slot = base_gemv.slot_contracts.weight;
    const store_slot = base_gemv.slot_contracts.store;

    // ── Rule 1: role, arity, root role/in_arity, out_arity, identifiers & named slots ──

    // Epilogue node placed into .act slot.
    {
        const fail = tree.validateEdge("gemv", .act, act_slot, &graphs.node_residual_add, .fast_lossless) orelse
            return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, fail.rule);
    }

    // Source loader placed into .act slot.
    {
        const fail = tree.validateEdge("gemv", .act, act_slot, &graphs.node_bf16_weight_loader, .fast_lossless) orelse
            return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, fail.rule);
    }

    // Hook in .weight slot with no source_loader terminator (prologue == null).
    {
        var dangling_dequant = graphs.node_dequant_f32;
        dangling_dequant.prologue = null;
        var g_bad_weight = graphs.graph_down_proj_hint8_residual;
        g_bad_weight.single.gemv.slots.weight = &dangling_dequant;
        switch (tree.validateGraph(g_bad_weight, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // Source loader (in_arity == 0) cannot have a prologue child.
    {
        var bad_src = graphs.node_bf16_weight_loader;
        bad_src.prologue = &graphs.node_hint8_loader;
        var g_bad_src = graphs.graph_linear_down_residual;
        g_bad_src.single.gemv.slots.weight = &bad_src;
        switch (tree.validateGraph(g_bad_src, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // out_arity != 1 refused in Phase 1.
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.out_arity = 2;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, fail.rule);
    }

    // Root role mismatch (source_loader on GemvCore) and root in_arity mismatch (9 on GemvCore).
    {
        var g_bad_role = graphs.graph_linear_rms_scale;
        g_bad_role.single.gemv.contract.role = .source_loader;
        switch (tree.validateGraph(g_bad_role, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }

        var g_bad_arity = graphs.graph_linear_rms_scale;
        g_bad_arity.single.gemv.contract.in_arity = 9;
        switch (tree.validateGraph(g_bad_arity, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // Malformed node ids, cpp_symbols, duplicate cpp_symbols, and invalid/colliding operand names.
    {
        var bad_id = graphs.node_rms_scale_prologue;
        bad_id.id = "x\", \"); int injected; //";
        const f_id = tree.validateEdge("gemv", .act, act_slot, &bad_id, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f_id.rule);

        const bad_syms = [_][]const u8{
            "A-B",
            "QsChain",
            "qs_u32",
            "QS_DEVICE",
            "QsRmsScalePrologue_Ctx",
            "RmsScalePrologue__Ctx",
            "RmsScalePrologue__CheckSig",
        };
        for (bad_syms) |bsym| {
            var bad_sym = graphs.node_rms_scale_prologue;
            bad_sym.contract.cpp_symbol = bsym;
            const f_sym = tree.validateEdge("gemv", .act, act_slot, &bad_sym, .fast_lossless) orelse return error.ExpectedFailure;
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f_sym.rule);
        }

        var dup_sym_store = graphs.node_store_bf16_elem;
        dup_sym_store.contract.cpp_symbol = graphs.node_rms_scale_prologue.contract.cpp_symbol;
        var g_dup_sym = graphs.graph_linear_rms_scale;
        g_dup_sym.single.gemv.slots.store = &dup_sym_store;
        switch (tree.validateGraph(g_dup_sym, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
            .ok => return error.ExpectedFailure,
        }

        const bad_names = [_][]const u8{
            "",
            "my-buf",
            "class",
            "const",
            "QsChain",
            "qs_u32",
            "QS_DEVICE",
            "RmsScalePrologue__Ctx",
            "__bad",
        };
        for (bad_names) |bname| {
            var bad_op = graphs.node_rms_scale_prologue;
            bad_op.contract.operands = &.{
                .{ .name = bname, .spec = .scalar_u32, .required = true },
            };
            const f_op = tree.validateEdge("gemv", .act, act_slot, &bad_op, .fast_lossless) orelse return error.ExpectedFailure;
            try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f_op.rule);
        }

        // Duplicate operand name within a single node.
        var dup_same_node = graphs.node_rms_scale_prologue;
        dup_same_node.contract.operands = &.{
            .{ .name = "dup_x", .spec = .scalar_u32, .required = true },
            .{ .name = "dup_x", .spec = .scalar_u32, .required = true },
        };
        const f_dup_same = tree.validateEdge("gemv", .act, act_slot, &dup_same_node, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f_dup_same.rule);

        // Duplicate scalar name across root and child node.
        var dup_scalar = graphs.node_rms_scale_prologue;
        dup_scalar.contract.operands = &.{
            .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        };
        var g_dup_sc = graphs.graph_linear_rms_scale;
        g_dup_sc.single.gemv.slots.act = &dup_scalar;
        switch (tree.validateGraph(g_dup_sc, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
            .ok => return error.ExpectedFailure,
        }

        // Duplicate buffer name across root and child node.
        var dup_buf = graphs.node_rms_scale_prologue;
        dup_buf.contract.operands = &.{
            .{ .name = "act_in", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        };
        var g_dup_buf = graphs.graph_linear_rms_scale;
        g_dup_buf.single.gemv.slots.act = &dup_buf;
        switch (tree.validateGraph(g_dup_buf, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // ── Rule 2: granularity, tile intersection, loader block divisibility ──

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.granularity = .tile_2d;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    {
        var bad = graphs.node_rms_scale_prologue;
        const disjoint_tiles = [_]contract.TileShape{.{ .m = 8, .n = 8, .k = 8 }};
        bad.contract.supported_tiles = &disjoint_tiles;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    {
        var bad = graphs.node_bf16_weight_loader;
        bad.contract.block_k = 7;
        const fail = tree.validateEdge("gemv", .weight, weight_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    {
        var bad = graphs.node_hint8_loader;
        bad.contract.block_m = 5;
        const fail = tree.validateEdge("gemv", .weight, weight_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    // ── Rule 3: TypePair, core-to-slot TypePair, buffer_rw output dtype, width_ratio, output_transform ──

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.type_pairs = &.{.{ .in = .{ .dtype = .bfloat16 }, .out = .{ .dtype = .float16 } }};
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, fail.rule);
    }

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.width_ratio = .{ .in_width = 2, .out_width = 1 };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, fail.rule);
    }

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.output_transform = .fwht_256;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, fail.rule);
    }

    {
        var bad_pro = graphs.node_hint8_loader;
        bad_pro.contract.type_pairs = &.{.{ .in = .{ .quant = .hint8_h256 }, .out = .{ .dtype = .float16 } }};
        var bad_fwht = graphs.node_fwht_block;
        bad_fwht.prologue = &bad_pro;
        var bad_dq = graphs.node_dequant_f32;
        bad_dq.prologue = &bad_fwht;
        var g_bad_pro = graphs.graph_down_proj_hint8_residual;
        g_bad_pro.single.gemv.slots.weight = &bad_dq;
        switch (tree.validateGraph(g_bad_pro, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // Core type_pairs incompatible with attached store slot (GEMV bf16 out vs store f32 in).
    {
        var g_bad_core_tp = graphs.graph_linear_down_residual;
        g_bad_core_tp.single.gemv.contract.type_pairs = &.{.{
            .in = .{ .dtype = .bfloat16 },
            .out = .{ .dtype = .bfloat16 },
        }};
        switch (tree.validateGraph(g_bad_core_tp, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // Core buffer_rw output dtype disagrees with core declared output type (bf16 buffer on f32-output GEMV).
    {
        var g_bad_core_rw = graphs.graph_linear_rms_scale;
        g_bad_core_rw.single.gemv.contract.operands = &.{
            .{ .name = "act_in", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .bfloat16 }, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "core_wrong_out", .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .bfloat16 }, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        };
        switch (tree.validateGraph(g_bad_core_rw, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // Child node buffer_rw output dtype disagrees with child matched output type (f32 buffer on bf16-output store).
    {
        var bad_store = graphs.node_store_bf16_elem;
        bad_store.contract.operands = &.{
            .{ .name = "wrong_out_f32", .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        };
        const fail = tree.validateEdge("gemv", .store, store_slot, &bad_store, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, fail.rule);
    }

    // Chained epilogue multi-TypePair node: type_pairs[0] (bf16->bf16) matches buffer_rw bf16 in
    // validateEdge, but the chained parent outputs f32 so onNodeEnter selects type_pairs[1] (f32->f32)
    // and must refuse the mismatched bf16 buffer_rw.
    {
        const bf16_vt: contract.ValueType = .{ .dtype = .bfloat16 };
        const f32_vt: contract.ValueType = .{ .dtype = .float32 };
        var chain_epi = graphs.node_store_bf16_elem;
        chain_epi.id = "chain_store_multi";
        chain_epi.contract.cpp_symbol = "ChainStoreMulti";
        chain_epi.contract.type_pairs = &.{
            .{ .in = bf16_vt, .out = bf16_vt },
            .{ .in = f32_vt, .out = f32_vt },
        };
        chain_epi.contract.operands = &.{
            .{ .name = "chain_out_bf16", .spec = .{ .buffer_rw = .{ .value_type = bf16_vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        };

        var parent_store = graphs.node_store_bf16_elem;
        parent_store.id = "parent_store_f32";
        parent_store.contract.cpp_symbol = "ParentStoreF32";
        parent_store.contract.type_pairs = &.{.{ .in = f32_vt, .out = f32_vt }};
        parent_store.contract.operands = &.{};
        parent_store.epilogue = &chain_epi;

        var g_chain = graphs.graph_linear_rms_scale;
        g_chain.single.gemv.slots.act = null;
        g_chain.single.gemv.slot_contracts.store.accepted_type_pairs = &.{
            .{ .in = bf16_vt, .out = bf16_vt },
            .{ .in = f32_vt, .out = f32_vt },
        };
        g_chain.single.gemv.slots.store = &parent_store;
        switch (tree.validateGraph(g_chain, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.epilogue_chain, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    // ── Rule 4: context availability ──

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.needs_context.head_idx = true;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule4_context_availability, fail.rule);
    }

    // ── Rule 5: every non-.none buffer operand checked on roots and children regardless of required ──

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.operands = &.{
            .{ .name = "sneaky_i64", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .int64 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.operands = &.{
            .{ .name = "sneaky_tg", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .threadgroup, .index_domain = .row } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    {
        var restricted_slot = act_slot;
        restricted_slot.operand_constraints.allowed_index_domains.tile = false;
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.operands = &.{
            .{ .name = "sneaky_tile", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .tile } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, restricted_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    {
        var bad = graphs.node_rms_scale_prologue;
        const five_bufs = [_]contract.OperandDecl{
            .{ .name = "b0", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b1", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b2", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b3", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b4", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
        };
        bad.contract.operands = &five_bufs;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    // buffer_rw in .constant address space refused on both children and roots; root .threadgroup refused.
    {
        var bad_child = graphs.node_rms_scale_prologue;
        bad_child.contract.operands = &.{
            .{ .name = "bad_rw_const", .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .bfloat16 }, .addr_space = .constant, .index_domain = .row } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad_child, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);

        var g_bad_root = graphs.graph_linear_down_residual;
        g_bad_root.single.gemv.contract.operands = &.{
            .{ .name = "out_const_rw", .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .constant, .index_domain = .element } }, .required = true },
        };
        switch (tree.validateGraph(g_bad_root, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }

        var g_root_tg = graphs.graph_linear_down_residual;
        g_root_tg.single.gemv.contract.operands = &.{
            .{ .name = "scratch_tg", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .threadgroup, .index_domain = .element } }, .required = true },
        };
        switch (tree.validateGraph(g_root_tg, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }

        // Root core operands also enforce Rule 5 operand_constraints (value_type, index_domain, max_buffers).
        var g_root_i64 = graphs.graph_linear_down_residual;
        g_root_i64.single.gemv.contract.operands = &.{
            .{ .name = "bad_root_i64", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .int64 }, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        };
        switch (tree.validateGraph(g_root_i64, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }

        var g_root_dom = graphs.graph_linear_down_residual;
        g_root_dom.single.gemv.operand_constraints.allowed_index_domains.row = false;
        g_root_dom.single.gemv.contract.operands = &.{
            .{ .name = "bad_root_row", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        };
        switch (tree.validateGraph(g_root_dom, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }

        var g_root_max = graphs.graph_linear_down_residual;
        g_root_max.single.gemv.operand_constraints.max_buffers = 0;
        switch (tree.validateGraph(g_root_max, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule);
                try std.testing.expectEqual(contract.SlotKind.root_core, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }

        // T-P1-U64-BAN: `.scalar_u64` is structurally omitted from fusion's `OperandSpec`
        // (64-bit GPU device pointers are unrepresentable at the type level in fusion `Params`)
        // and `op_contract.OperandRole.scalar_u64` is explicitly refused by `checkFusionOperandRole`.
        {
            comptime std.debug.assert(!@hasField(contract.OperandSpec, "scalar_u64"));
            const u64_role = try contract.OperandRole.fromInt(6);
            try std.testing.expectEqual(contract.OperandRole.scalar_u64, u64_role);
            try std.testing.expectError(
                contract.FusionRoleError.ScalarU64UnsupportedInFusion,
                contract.checkFusionOperandRole(u64_role),
            );
            try contract.checkFusionOperandRole(.scalar_u32);
            try contract.checkFusionOperandRole(.scalar_i32);
            try contract.checkFusionOperandRole(.scalar_f32);
            try contract.checkFusionOperandRole(.buffer_ro);
            try contract.checkFusionOperandRole(.buffer_rw);
            try contract.checkFusionOperandRole(.buffer_wo);
        }
    }

    // ── Rule 6: load_schedule and structural .mlx refusal ──

    {
        var bad = graphs.node_residual_add;
        bad.contract.load_schedule = .load_before_prologue;
        const fail = tree.validateEdge("gemv", .store, store_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule6_schedule_and_math_order, fail.rule);
    }

    // Structural .mlx refusal without reading any node flag.
    {
        var f32_edge_node = graphs.node_rms_scale_prologue;
        f32_edge_node.contract.type_pairs = &.{.{ .in = .{ .dtype = .bfloat16 }, .out = .{ .dtype = .float32 } }};
        var f32_slot = act_slot;
        f32_slot.accepted_type_pairs = &.{.{ .in = .{ .dtype = .bfloat16 }, .out = .{ .dtype = .float32 } }};

        try std.testing.expect(tree.validateEdge("gemv", .act, f32_slot, &f32_edge_node, .fast_lossless) == null);
        const fail = tree.validateEdge("gemv", .act, f32_slot, &f32_edge_node, .mlx) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule6_schedule_and_math_order, fail.rule);

        switch (tree.validateGraph(graphs.graph_linear_rms_scale, .mlx, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule6_schedule_and_math_order, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }
}

test "fusion: runtime 31-binding limit across backends and fail-closed availability + depth overflow" {
    // 29 core buffers + 1 weight buffer + 1 store buffer + 1 Params = 32 > 31 (MAX_METAL_BUFFERS).
    var many_ops: [29]contract.OperandDecl = undefined;
    for (&many_ops, 0..) |*op, idx| {
        const names = [_][]const u8{
            "b00", "b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08", "b09",
            "b10", "b11", "b12", "b13", "b14", "b15", "b16", "b17", "b18", "b19",
            "b20", "b21", "b22", "b23", "b24", "b25", "b26", "b27", "b28",
        };
        op.* = .{
            .name = names[idx],
            .spec = .{ .buffer_ro = .{
                .value_type = .{ .dtype = .bfloat16 },
                .addr_space = .device_global,
                .index_domain = .element,
            } },
            .required = true,
        };
    }
    var g_32 = graphs.graph_linear_rms_scale;
    g_32.single.gemv.slots.act = null;
    g_32.single.gemv.operand_constraints.max_buffers = 30;
    g_32.single.gemv.contract.operands = &many_ops;

    switch (tree.validateGraph(g_32, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
        .ok => return error.ExpectedMetalBufferLimitFailure,
    }
    switch (tree.validateGraph(g_32, .fast_lossless, .cuda)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
        .ok => return error.ExpectedCudaBufferLimitFailure,
    }

    // 28 core buffers + 1 weight + 1 store + 1 Params = 31 passes cleanly.
    var g_31 = g_32;
    g_31.single.gemv.contract.operands = many_ops[0..28];
    switch (tree.validateGraph(g_31, .fast_lossless, .metal)) {
        .ok => |s| try std.testing.expectEqual(@as(usize, 31), s.buffer_count),
        .err => return error.ExpectedMetal31BindingPass,
    }
    switch (tree.validateGraph(g_31, .fast_lossless, .cuda)) {
        .ok => |s| try std.testing.expectEqual(@as(usize, 31), s.buffer_count),
        .err => return error.ExpectedCuda31BindingPass,
    }

    // Backend availability is an intersection and names the exact missing node.
    var no_rdna_node = graphs.node_residual_add;
    no_rdna_node.impls.rdna4_hsa = null;
    var g_missing = graphs.graph_linear_down_residual;
    g_missing.single.gemv.slots.store = &no_rdna_node;
    switch (tree.validateGraph(g_missing, .fast_lossless, .metal)) {
        .ok => |s| {
            try std.testing.expect(s.available_backends.metal);
            try std.testing.expect(s.available_backends.cuda);
            try std.testing.expect(s.available_backends.hip);
            try std.testing.expect(!s.available_backends.rdna4_hsa);
        },
        .err => return error.UnexpectedValidationFailure,
    }
    switch (tree.checkBackendAvailability(g_missing, .rdna4_hsa)) {
        .missing => |m| {
            try std.testing.expectEqualStrings("linear_down_residual", m.graph_id);
            try std.testing.expectEqualStrings("residual_add", m.missing_node_id);
            try std.testing.expectEqual(contract.BackendKind.rdna4_hsa, m.backend);
        },
        .ok => return error.ExpectedMissingBackend,
    }

    // Depth overflow at MAX_CHAIN_DEPTH fails closed in both checkBackendAvailability and validateGraph.
    const chain_syms = [_][]const u8{
        "ChainStep00", "ChainStep01", "ChainStep02", "ChainStep03",
        "ChainStep04", "ChainStep05", "ChainStep06", "ChainStep07",
        "ChainStep08", "ChainStep09", "ChainStep10", "ChainStep11",
        "ChainStep12", "ChainStep13", "ChainStep14", "ChainStep15",
        "ChainStep16",
    };
    var chain: [tree.MAX_CHAIN_DEPTH + 1]tree.KernelNode = undefined;
    for (&chain, 0..) |*n, i| {
        n.* = graphs.node_fwht_block;
        n.contract.cpp_symbol = chain_syms[i];
        n.prologue = if (i == 0) &graphs.node_hint8_loader else &chain[i - 1];
    }
    var g_deep = graphs.graph_down_proj_hint8_residual;
    g_deep.single.gemv.slots.weight = &chain[tree.MAX_CHAIN_DEPTH];
    switch (tree.checkBackendAvailability(g_deep, .metal)) {
        .missing => |m| {
            try std.testing.expectEqualStrings("down_proj_hint8_residual", m.graph_id);
            try std.testing.expectEqual(contract.BackendKind.metal, m.backend);
        },
        .ok => return error.ExpectedDepthOverflowFailure,
    }
    switch (tree.validateGraph(g_deep, .fast_lossless, .metal)) {
        .err => |f| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule);
            try std.testing.expect(std.mem.indexOf(u8, f.reason, "MAX_CHAIN_DEPTH") != null);
        },
        .ok => return error.ExpectedDepthOverflowFailure,
    }
}

test "fusion: codegen refuses threadgroup and writable-constant buffers even on unvalidated layouts" {
    const root = graphs.graph_linear_rms_scale.single;
    const base_abi = comptime params.deriveRootAbiLayout(root, .metal);

    var tg_bufs: [base_abi.buffers.len]params.BufferBinding = undefined;
    @memcpy(&tg_bufs, base_abi.buffers);
    tg_bufs[0].addr_space = .threadgroup;
    var tg_abi = base_abi;
    tg_abi.buffers = &tg_bufs;
    try std.testing.expectError(
        error.ThreadgroupBufferUnsupportedInHostBindings,
        codegen.emitRootHeader(std.testing.allocator, root, tg_abi, .fast_lossless, .metal),
    );

    var wc_bufs: [base_abi.buffers.len]params.BufferBinding = undefined;
    @memcpy(&wc_bufs, base_abi.buffers);
    wc_bufs[0].addr_space = .constant;
    wc_bufs[0].role = .buffer_rw;
    var wc_abi = base_abi;
    wc_abi.buffers = &wc_bufs;
    try std.testing.expectError(
        error.WritableConstantBuffer,
        codegen.emitRootHeader(std.testing.allocator, root, wc_abi, .fast_lossless, .metal),
    );
    wc_bufs[0].role = .buffer_wo;
    try std.testing.expectError(
        error.WritableConstantBuffer,
        codegen.emitRootHeader(std.testing.allocator, root, wc_abi, .fast_lossless, .metal),
    );

    // MAX_INLINE_BYTES guard (from runtime owner `qs.types.MAX_INLINE_BYTES`): boundary passes, +1 fails closed.
    comptime std.debug.assert(contract.MAX_INLINE_BYTES == qs.types.MAX_INLINE_BYTES);
    try params.checkParamsInlineBytes(contract.MAX_INLINE_BYTES);
    try std.testing.expectError(
        error.ParamsExceedMaxInlineBytes,
        params.checkParamsInlineBytes(contract.MAX_INLINE_BYTES + 1),
    );
    var big_abi = base_abi;
    big_abi.params_size = contract.MAX_INLINE_BYTES + 1;
    try std.testing.expectError(
        error.ParamsExceedMaxInlineBytes,
        codegen.emitRootHeader(std.testing.allocator, root, big_abi, .fast_lossless, .metal),
    );
}

test "fusion: single-source Zig HostParams layout matches C++ ABI expectations" {
    // RopeAppendKvParams has u32 head_dim, u32 seq_len, i32 pos_offset -> 12 bytes, 4-byte aligned.
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.RopeAppendKvParams));
    try std.testing.expectEqual(@as(usize, 4), @alignOf(graphs.RopeAppendKvParams));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(graphs.RopeAppendKvParams, "head_dim"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(graphs.RopeAppendKvParams, "seq_len"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(graphs.RopeAppendKvParams, "pos_offset"));

    // SmokeMapIdentityParams (u32 total_elems -> 4B) and SmokeMapScaledParams (u32 total_elems, f32 scale -> 8B).
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(graphs.SmokeMapIdentityParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(graphs.SmokeMapScaledParams));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(graphs.SmokeMapScaledParams, "total_elems"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(graphs.SmokeMapScaledParams, "scale"));
}

test "fusion: single-owner op_contract.OperandRole identity and exhaustive buffer_wo handling" {
    // 1. Exact comptime type identity with single owners (zero copied enums).
    comptime {
        std.debug.assert(contract.OperandRole == qs.op_contract.OperandRole);
        std.debug.assert(contract.DType == qs.op_contract.DType);
        std.debug.assert(contract.MathOrder == qs.types.MathOrder);
        std.debug.assert(contract.BackendKind == qs.BackendKind);
    }

    const wo_role = try contract.OperandRole.fromInt(7);
    try std.testing.expectEqual(contract.OperandRole.buffer_wo, wo_role);
    try std.testing.expect(wo_role.isBuffer());
    try std.testing.expect(wo_role.isWritten());
    try std.testing.expect(!wo_role.isScalar());

    // 2. Valid buffer_wo store node: passes validation, preserves exact role on BufferBinding, derives writable ABI & codegen.
    const wo_store_ops = [_]contract.OperandDecl{
        .{
            .name = "out_buf",
            .spec = .{ .buffer_wo = .{
                .value_type = .{ .dtype = .bfloat16 },
                .addr_space = .device_global,
                .index_domain = .element,
            } },
            .required = true,
        },
    };
    const wo_store_node = comptime blk: {
        var n = graphs.node_store_bf16_elem;
        n.contract.operands = &wo_store_ops;
        break :blk n;
    };
    const wo_graph = comptime blk: {
        var g = graphs.graph_smoke_map_identity;
        g.single.map.slots.store = &wo_store_node;
        break :blk g;
    };
    switch (tree.validateGraph(wo_graph, .fast_lossless, .metal)) {
        .ok => |s| try std.testing.expectEqual(@as(usize, 3), s.buffer_count), // x_in, out_buf, Params
        .err => return error.UnexpectedValidationFailure,
    }
    const wo_abi = comptime params.deriveRootAbiLayout(wo_graph.single, .metal);
    try std.testing.expectEqual(@as(usize, 2), wo_abi.buffers.len);
    try std.testing.expectEqual(contract.OperandRole.buffer_ro, wo_abi.buffers[0].role);
    try std.testing.expect(wo_abi.buffers[0].isConst());
    try std.testing.expectEqual(contract.OperandRole.buffer_wo, wo_abi.buffers[1].role);
    try std.testing.expect(!wo_abi.buffers[1].isConst());

    const hdr = try codegen.emitRootHeader(std.testing.allocator, wo_graph.single, wo_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(hdr);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_BUF_OUT(qs_bf16, qs__op_out_buf, 1)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_GLOBAL_PTR(qs_bf16) qs__op_out_buf;") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "out_buf: buffer_wo must be writable") != null);

    // 3. buffer_wo in .constant address space refused (Rule 5).
    var wo_const_node = wo_store_node;
    wo_const_node.contract.operands = &.{
        .{
            .name = "out_buf",
            .spec = .{ .buffer_wo = .{
                .value_type = .{ .dtype = .bfloat16 },
                .addr_space = .constant,
                .index_domain = .element,
            } },
            .required = true,
        },
    };
    var g_const = graphs.graph_smoke_map_identity;
    g_const.single.map.slots.store = &wo_const_node;
    switch (tree.validateGraph(g_const, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
        .ok => return error.ExpectedBufferWoConstantRefusal,
    }

    // 4. buffer_wo with value_type != node output type refused (Rule 3).
    var wo_bad_dt_node = wo_store_node;
    wo_bad_dt_node.contract.operands = &.{
        .{
            .name = "out_buf",
            .spec = .{ .buffer_wo = .{
                .value_type = .{ .dtype = .float32 },
                .addr_space = .device_global,
                .index_domain = .element,
            } },
            .required = true,
        },
    };
    var g_bad_dt = graphs.graph_smoke_map_identity;
    g_bad_dt.single.map.slots.store = &wo_bad_dt_node;
    switch (tree.validateGraph(g_bad_dt, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule),
        .ok => return error.ExpectedBufferWoDTypeMismatchRefusal,
    }
}

test "fusion: emitRootHeaderBody, collectUniqueHeaders, and emitDeviceKernelBody are unit-ready" {
    const root = graphs.graph_smoke_map_scaled.single;
    const abi = comptime params.deriveRootAbiLayout(root, .metal);

    const abi_body = try codegen.emitRootHeaderBody(std.testing.allocator, root, abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(abi_body);
    try std.testing.expect(abi_body.len > 0 and abi_body[abi_body.len - 1] == '\n');
    try std.testing.expect(std.mem.indexOf(u8, abi_body, "#include \"") == null);
    try std.testing.expect(std.mem.indexOf(u8, abi_body, "#pragma once") == null);

    const headers = try codegen.collectUniqueHeaders(std.testing.allocator, root);
    defer std.testing.allocator.free(headers);
    try std.testing.expectEqual(@as(usize, 2), headers.len);
    try std.testing.expectEqualStrings("fusion/map_core.qkh.hpp", headers[0]);
    try std.testing.expectEqualStrings("fusion/smoke_bf16_hooks.qkh.hpp", headers[1]);

    const dev_body = try codegen.emitDeviceKernelBody(std.testing.allocator, root, abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(dev_body);
    try std.testing.expect(dev_body.len > 0 and dev_body[dev_body.len - 1] == '\n');
    try std.testing.expect(std.mem.indexOf(u8, dev_body, "#include \"") == null);
    try std.testing.expect(std.mem.indexOf(u8, dev_body, "#pragma once") == null);
    try std.testing.expect(std.mem.indexOf(u8, dev_body, "QS_KERNEL qs_fus__smoke_map_scaled(") != null);

    var big_abi = abi;
    big_abi.params_size = contract.MAX_INLINE_BYTES + 1;
    try std.testing.expectError(
        error.ParamsExceedMaxInlineBytes,
        codegen.emitRootHeaderBody(std.testing.allocator, root, big_abi, .fast_lossless, .metal),
    );
    try std.testing.expectError(
        error.ParamsExceedMaxInlineBytes,
        codegen.emitDeviceKernelBody(std.testing.allocator, root, big_abi, .fast_lossless, .metal),
    );
}

test "fusion: MatmulTileConfig.isValid refuses invalid tile configurations" {
    const bad_tiles = [_]contract.MatmulTileConfig{
        .{ .bm = 0, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 0, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 0, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 0, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 0, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 0, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 5, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 30, .bn = 30, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null }, // 900 % 256 != 0
        .{ .bm = 256, .bn = 256, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null }, // CAP=256 > 64
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 128, .bf16_layout = null }, // comptime_k % fg != 0
        .{ .bm = 32, .bn = 256, .fg = 256, .nsg = 8, .sg_b = 4, .mode2_pipe = false, .paired_n = true, .split_k = 1, .swz = 0, .comptime_n = 128, .comptime_k = 2048, .bf16_layout = null }, // paired_n comptime_n < 256
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 0, .wn = 4 } }, // wm == 0
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 4, .wn = 0 } }, // wn == 0
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 1 } }, // wm * wn != nsg
        .{ .bm = 30, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 4, .wn = 1 } }, // bm % wm != 0
        .{ .bm = 64, .bn = 30, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 1, .wn = 4 } }, // bn % wn != 0
    };
    for (bad_tiles) |tc| {
        try std.testing.expect(!tc.isValid());
    }
}

test "D4/D5 single-owner pipelineMathMode: derived from KernelGroup table across BOTH matrices (no name heuristic)" {
    // Single-owner groupMathMode table.
    try std.testing.expectEqual(@as(?contract.MathMode, null), contract.groupMathMode(.smoke));
    try std.testing.expectEqual(@as(?contract.MathMode, .mlx_safe), contract.groupMathMode(.qwen4));
    try std.testing.expectEqual(@as(?contract.MathMode, null), contract.groupMathMode(.nax_bf16));
    try std.testing.expectEqual(@as(?contract.MathMode, .mlx_safe), contract.groupMathMode(.nax_int8));
    try std.testing.expectEqual(@as(?contract.MathMode, .mlx_safe), contract.groupMathMode(.attn));
    try std.testing.expectEqual(@as(?contract.MathMode, .precise), contract.groupMathMode(.attn_precise));
    try std.testing.expectEqual(@as(?contract.MathMode, .mlx_safe), contract.groupMathMode(.mlx_abi));

    // Global MathOrder default unchanged (D5/MM-2 owns any global fast_lossless flip).
    try std.testing.expectEqual(contract.MathMode.fast, contract.pipelineMathMode(.fast_lossless, .smoke));
    try std.testing.expectEqual(contract.MathMode.precise, contract.pipelineMathMode(.mlx, .smoke));
    try std.testing.expectEqual(contract.MathMode.fast, contract.pipelineMathMode(.fast_lossless, .nax_bf16));
    try std.testing.expectEqual(contract.MathMode.precise, contract.pipelineMathMode(.mlx, .nax_bf16));
    try std.testing.expectEqual(contract.MathMode.mlx_safe, contract.pipelineMathMode(.fast_lossless, .nax_int8));
    try std.testing.expectEqual(contract.MathMode.mlx_safe, contract.pipelineMathMode(.mlx, .nax_int8));
    try std.testing.expectEqual(contract.MathMode.mlx_safe, contract.pipelineMathMode(.fast_lossless, .qwen4));
    try std.testing.expectEqual(contract.MathMode.mlx_safe, contract.pipelineMathMode(.mlx, .qwen4));

    // Single-owner graphGroup lookup for every smoke entry.
    try std.testing.expectEqual(contract.KernelGroup.smoke, graphs.graphGroup("smoke_map_identity"));
    try std.testing.expectEqual(contract.KernelGroup.smoke, graphs.graphGroup("smoke_map_scaled"));
    try std.testing.expectEqual(contract.KernelGroup.smoke, graphs.graphGroup("smoke_rope_empty"));

    // Iterate BOTH DEVICE_SMOKE_GRAPHS and PHASE1_AOT_MATRIX with zero name heuristic.
    var dev_qwen4: usize = 0;
    var dev_smoke: usize = 0;
    var dev_nax_bf16: usize = 0;
    var dev_nax_int8: usize = 0;
    var dev_attn: usize = 0;
    var dev_native_precise: usize = 0;
    var dev_mlx_abi: usize = 0;
    for (graphs.DEVICE_SMOKE_GRAPHS) |entry| {
        const mode = contract.pipelineMathMode(entry.math_order, entry.group);
        const want = contract.groupMathMode(entry.group) orelse switch (entry.math_order) {
            .fast_lossless => contract.MathMode.fast,
            .mlx => contract.MathMode.precise,
        };
        try std.testing.expectEqual(want, mode);
        switch (entry.group) {
            .qwen4 => dev_qwen4 += 1,
            .smoke => dev_smoke += 1,
            .nax_bf16 => dev_nax_bf16 += 1,
            .nax_int8 => dev_nax_int8 += 1,
            .attn, .attn_precise => dev_attn += 1,
            .native_precise => dev_native_precise += 1,
            .mlx_abi => dev_mlx_abi += 1,
        }
    }
    try std.testing.expectEqual(@as(usize, 98), dev_qwen4);
    try std.testing.expectEqual(@as(usize, 18), dev_smoke);
    try std.testing.expectEqual(@as(usize, 0), dev_nax_bf16);
    try std.testing.expectEqual(@as(usize, 0), dev_nax_int8);
    try std.testing.expectEqual(@as(usize, 0), dev_attn);
    try std.testing.expectEqual(@as(usize, 0), dev_native_precise);
    try std.testing.expectEqual(mlx_references.TABLE.len, dev_mlx_abi);
    try std.testing.expectEqual(graphs.DEVICE_SMOKE_GRAPHS.len, dev_qwen4 + dev_smoke + dev_nax_bf16 + dev_nax_int8 + dev_attn + dev_native_precise + dev_mlx_abi);

    var aot_qwen4: usize = 0;
    var aot_smoke: usize = 0;
    var aot_nax_bf16: usize = 0;
    var aot_nax_int8: usize = 0;
    var aot_attn: usize = 0;
    var aot_native_precise: usize = 0;
    var aot_mlx_abi: usize = 0;
    for (graphs.PHASE1_AOT_MATRIX) |entry| {
        const mode = contract.pipelineMathMode(entry.math_order, entry.group);
        const want = contract.groupMathMode(entry.group) orelse switch (entry.math_order) {
            .fast_lossless => contract.MathMode.fast,
            .mlx => contract.MathMode.precise,
        };
        try std.testing.expectEqual(want, mode);
        switch (entry.group) {
            .qwen4 => aot_qwen4 += 1,
            .smoke => aot_smoke += 1,
            .nax_bf16 => aot_nax_bf16 += 1,
            .nax_int8 => aot_nax_int8 += 1,
            .attn, .attn_precise => aot_attn += 1,
            .native_precise => aot_native_precise += 1,
            .mlx_abi => aot_mlx_abi += 1,
        }
    }
    try std.testing.expectEqual(@as(usize, 98), aot_qwen4);
    try std.testing.expectEqual(@as(usize, 40), aot_smoke);
    try std.testing.expectEqual(@as(usize, 0), aot_nax_bf16);
    try std.testing.expectEqual(@as(usize, 0), aot_nax_int8);
    try std.testing.expectEqual(@as(usize, 0), aot_attn);
    try std.testing.expectEqual(@as(usize, 0), aot_native_precise);
    try std.testing.expectEqual(mlx_references.TABLE.len, aot_mlx_abi);
    try std.testing.expectEqual(graphs.PHASE1_AOT_MATRIX.len, aot_qwen4 + aot_smoke + aot_nax_bf16 + aot_nax_int8 + aot_attn + aot_native_precise + aot_mlx_abi);
}

test "fusion Class-B extensions X1-X5: fail-closed contract refusals and Horizontal validation" {
    // X1: block_encoder requires block_k == 256 and granularity == .block_1d.
    var bad_x1 = graphs.node_x1_fwht_scale;
    bad_x1.contract.block_k = 128;
    const x1_store_slot = graphs.graph_x1_fwht256_quant_i8.single.map.slot_contracts.store;
    const x1_err = tree.validateEdge("x1_test", .store, x1_store_slot, &bad_x1, .fast_lossless) orelse
        return error.ExpectedX1Non256Refusal;
    try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, x1_err.rule);

    // X2: prepass_reduce requires needs_context.row_len == true.
    var bad_x2 = graphs.node_x2_rms_inv_prepass;
    bad_x2.contract.needs_context.row_len = false;
    const x2_err = tree.validateEdge("x2_test", .store, graphs.graph_x2_row_prepass_rmsnorm.single.map.slot_contracts.store, &bad_x2, .fast_lossless) orelse
        return error.ExpectedX2MissingRowLenRefusal;
    try std.testing.expectEqual(tree.RuleId.rule4_context_availability, x2_err.rule);

    // X3 TeeStore: out_arity outside 2..=8 (1 or 9) and fewer than out_arity writable buffers must fail closed.
    var bad_tee_arity_lo = graphs.node_x3_bf16_tee_store;
    bad_tee_arity_lo.contract.out_arity = 1;
    const tee_arity_lo_err = tree.validateEdge("x3_test", .store, graphs.graph_x3_tee_store.single.map.slot_contracts.store, &bad_tee_arity_lo, .fast_lossless) orelse
        return error.ExpectedX3TeeArityLoRefusal;
    try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, tee_arity_lo_err.rule);

    var bad_tee_arity_hi = graphs.node_x3_bf16_tee_store;
    bad_tee_arity_hi.contract.out_arity = 9;
    const tee_arity_hi_err = tree.validateEdge("x3_test", .store, graphs.graph_x3_tee_store.single.map.slot_contracts.store, &bad_tee_arity_hi, .fast_lossless) orelse
        return error.ExpectedX3TeeArityHiRefusal;
    try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, tee_arity_hi_err.rule);

    var bad_tee_bufs = graphs.node_x3_bf16_tee_store;
    bad_tee_bufs.contract.operands = graphs.node_x3_bf16_tee_store.contract.operands[0..1];
    const tee_bufs_err = tree.validateEdge("x3_test", .store, graphs.graph_x3_tee_store.single.map.slot_contracts.store, &bad_tee_bufs, .fast_lossless) orelse
        return error.ExpectedX3TeeBufferCountRefusal;
    try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, tee_bufs_err.rule);

    // X3 Horizontal: < 2 branches, overlapping TG partitions, duplicate branch IDs, and writable aliasing fail closed.
    const single_br = [_]tree.HorizontalBranch{graphs.graph_x3_horizontal_sibling.horizontal.branches[0]};
    const bad_h_len: tree.Graph = .{ .horizontal = .{ .id = "bad_h_len", .branches = &single_br } };
    switch (tree.validateGraph(bad_h_len, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
        .ok => return error.ExpectedHorizontalMinBranchRefusal,
    }

    var overlap_brs = [_]tree.HorizontalBranch{
        graphs.graph_x3_horizontal_sibling.horizontal.branches[0],
        graphs.graph_x3_horizontal_sibling.horizontal.branches[1],
    };
    overlap_brs[1].tg_offset = 0;
    const bad_h_overlap: tree.Graph = .{ .horizontal = .{ .id = "bad_h_overlap", .branches = &overlap_brs } };
    switch (tree.validateGraph(bad_h_overlap, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedHorizontalOverlapRefusal,
    }

    var alias_brs = [_]tree.HorizontalBranch{
        graphs.graph_x3_horizontal_sibling.horizontal.branches[0],
        graphs.graph_x3_horizontal_sibling.horizontal.branches[0],
    };
    alias_brs[1].tg_offset = 1;
    alias_brs[1].root.map.id = "x3_horiz_branch_alias";
    const bad_h_alias: tree.Graph = .{ .horizontal = .{ .id = "bad_h_alias", .branches = &alias_brs } };
    switch (tree.validateGraph(bad_h_alias, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
        .ok => return error.ExpectedHorizontalWritableAliasRefusal,
    }

    // X4: indexed_gather without .indexed_list i32 operand (missing or u32) fails closed; slot with indexed_list = false refuses it.
    var bad_x4 = graphs.node_x4_indexed_gather;
    bad_x4.contract.operands = graphs.node_x4_indexed_gather.contract.operands[0..1];
    const x4_err = tree.validateEdge("x4_test", .map_in, graphs.graph_x4_indexed_gather_scatter.single.map.slot_contracts.in, &bad_x4, .fast_lossless) orelse
        return error.ExpectedX4MissingIndexListRefusal;
    try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, x4_err.rule);

    const bad_x4_u32_ops = [_]contract.OperandDecl{
        graphs.node_x4_indexed_gather.contract.operands[0],
        .{
            .name = "gather_idx",
            .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .uint32 }, .addr_space = .device_global, .index_domain = .indexed_list } },
            .required = true,
        },
        graphs.node_x4_indexed_gather.contract.operands[2],
    };
    var bad_x4_u32 = graphs.node_x4_indexed_gather;
    bad_x4_u32.contract.operands = &bad_x4_u32_ops;
    const x4_u32_err = tree.validateEdge("x4_u32_test", .map_in, graphs.graph_x4_indexed_gather_scatter.single.map.slot_contracts.in, &bad_x4_u32, .fast_lossless) orelse
        return error.ExpectedX4U32IndexListRefusal;
    try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, x4_u32_err.rule);

    const x4_slot_err = tree.validateEdge("x4_slot_deny", .map_in, graphs.graph_smoke_map_identity.single.map.slot_contracts.in, &graphs.node_x4_indexed_gather, .fast_lossless) orelse
        return error.ExpectedX4DisallowedDomainRefusal;
    try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, x4_slot_err.rule);

    // X5: grouped_reduce without needs_context.group_idx or .group weight buffer fails closed.
    var bad_x5_ctx = graphs.node_x5_grouped_combine;
    bad_x5_ctx.contract.needs_context.group_idx = false;
    const x5_ctx_err = tree.validateEdge("x5_test", .store, graphs.graph_x5_grouped_combine.single.map.slot_contracts.store, &bad_x5_ctx, .fast_lossless) orelse
        return error.ExpectedX5MissingGroupIdxRefusal;
    try std.testing.expectEqual(tree.RuleId.rule4_context_availability, x5_ctx_err.rule);

    // X3 Horizontal deduplicates shared read-only `x_in` across siblings (4 buffers: x_in, out_buf, out_primary, out_secondary + 1 Params = 5).
    const h_abi = comptime params.deriveHorizontalAbiLayout(graphs.graph_x3_horizontal_sibling.horizontal, .metal);
    try std.testing.expectEqual(@as(usize, 4), h_abi.buffers.len);
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(graphs.X3HorizontalSiblingParams));
    try std.testing.expectEqual(@as(u32, 0), graphs.x3HorizontalSiblingGridX(0, 64));
    try std.testing.expectEqual(@as(u32, 0), graphs.x3HorizontalSiblingGridX(64, 0));
    try std.testing.expectEqual(@as(u32, 2), graphs.x3HorizontalSiblingGridX(1, 64));
    try std.testing.expectEqual(@as(u32, 2), graphs.x3HorizontalSiblingGridX(63, 64));
    try std.testing.expectEqual(@as(u32, 2), graphs.x3HorizontalSiblingGridX(64, 64));
    try std.testing.expectEqual(@as(u32, 4), graphs.x3HorizontalSiblingGridX(65, 64));
    try std.testing.expectEqual(@as(u32, 4), graphs.x3HorizontalSiblingGridX(128, 64));

    // X1 SplitMix64 sign + FWHT256 CPU reference: applying FWHT256 twice on signed inputs recovers signed input.
    var fwht_vals: [256]f32 = undefined;
    var fwht_signed: [256]f32 = undefined;
    for (0..256) |i| {
        const v = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 0.125;
        fwht_vals[i] = v;
        fwht_signed[i] = v * graphs.splitmix64Sign(@intCast(i));
    }
    var ctx: tree.CpuRefContext = .{
        .trace = null,
        .allocator = null,
        .values = &fwht_vals,
        .aux = &.{},
        .weights = &.{},
        .rows = 1,
        .cols = 256,
        .math_order = .fast_lossless,
    };
    try tree.runComposedCpuRef(graphs.graph_x1_fwht256_quant_i8, &ctx);
    // Applying FWHT-256 again (without re-signing) recovers `fwht_signed`.
    var stride: usize = 1;
    while (stride < 256) : (stride <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += stride * 2) {
            for (0..stride) |j| {
                const a = fwht_vals[i + j];
                const b = fwht_vals[i + j + stride];
                fwht_vals[i + j] = a + b;
                fwht_vals[i + j + stride] = a - b;
            }
        }
    }
    for (0..256) |i| {
        try std.testing.expectApproxEqAbs(fwht_signed[i], fwht_vals[i] * 0.0625, 1e-4);
    }

    // Multi-block X1 SplitMix64 block sign parity (`blocks_per_row = 3` and `blocks_per_row = 0` fallback).
    {
        const bpr: u32 = 3;
        var multi: [2 * 3 * 256]f32 = @splat(1.0);
        graphs.applyX1SplitmixBlockSign(&multi, bpr);
        // Row 1 (blocks 3..5) matches Row 0 (blocks 0..2) bit-for-bit.
        try std.testing.expectEqualSlices(f32, multi[0 .. 3 * 256], multi[3 * 256 .. 6 * 256]);
        // Distinct blocks within a row use distinct k_in_row indices, not repeating block 0.
        try std.testing.expect(!std.mem.eql(f32, multi[0..256], multi[256..512]));
        try std.testing.expect(!std.mem.eql(f32, multi[256..512], multi[512..768]));
        // `blocks_per_row == 0` pins `blk_in_row = 0` for every block (matching SplitmixBlockSignHook).
        var zero_bpr: [2 * 256]f32 = @splat(1.0);
        graphs.applyX1SplitmixBlockSign(&zero_bpr, 0);
        try std.testing.expectEqualSlices(f32, multi[0..256], zero_bpr[0..256]);
        try std.testing.expectEqualSlices(f32, multi[0..256], zero_bpr[256..512]);
        // Non-multiple-of-256 width fails closed in `refX1SplitmixSign`.
        var odd_vals: [300]f32 = @splat(1.0);
        var odd_ctx: tree.CpuRefContext = .{
            .trace = null,
            .allocator = null,
            .values = &odd_vals,
            .aux = &.{},
            .weights = &.{},
            .rows = 1,
            .cols = 300,
            .math_order = .fast_lossless,
        };
        try std.testing.expectError(error.InvalidShape, tree.runComposedCpuRef(graphs.graph_x1_fwht256_quant_i8, &odd_ctx));
    }

    // Verify all new X1/X2/X5 cores emit minimal Metal attributes (zero 6-arg QS_METAL_ATTRS).
    try std.testing.expectEqual(contract.MetalAttrProfile.minimal, graphs.graph_x1_fwht256_quant_i8.single.map.metal_attrs);
    try std.testing.expectEqual(contract.MetalAttrProfile.minimal, graphs.graph_x2_row_prepass_rmsnorm.single.map.metal_attrs);
    try std.testing.expectEqual(contract.MetalAttrProfile.minimal, graphs.graph_x5_grouped_combine.single.map.metal_attrs);
    inline for (.{
        graphs.graph_x1_fwht256_quant_i8.single,
        graphs.graph_x2_row_prepass_rmsnorm.single,
        graphs.graph_x5_grouped_combine.single,
    }) |min_root| {
        const min_abi = comptime params.deriveRootAbiLayout(min_root, .metal);
        const min_body = try codegen.emitDeviceKernelBody(std.testing.allocator, min_root, min_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(min_body);
        try std.testing.expect(std.mem.indexOf(u8, min_body, "QS_METAL_MIN_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, min_body, "QS_METAL_ATTRS") == null);
    }

    // Verify `MetalAttrProfile.minimal_u16` emits `QS_METAL_MIN_U16_ATTRS` / `QS_METAL_MIN_U16_PASS_ATTRS`.
    {
        var u16_root = graphs.graph_x1_fwht256_quant_i8.single;
        u16_root.map.metal_attrs = .minimal_u16;
        const u16_abi = comptime params.deriveRootAbiLayout(graphs.graph_x1_fwht256_quant_i8.single, .metal);
        const u16_body = try codegen.emitDeviceKernelBody(std.testing.allocator, u16_root, u16_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(u16_body);
        try std.testing.expect(std.mem.indexOf(u8, u16_body, "QS_METAL_MIN_U16_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, u16_body, "QS_METAL_MIN_U16_PASS_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, u16_body, "QS_METAL_MIN_ATTRS") == null);
    }
}

test "MapCore smem_bytes and smem_decls enforce alignment, uniqueness, naming, mutual exclusion, and 32KiB cap" {
    var bad_align = graphs.graph_smoke_map_identity;
    bad_align.single.map.smem_bytes = 10;
    switch (tree.validateGraph(bad_align, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedUnalignedSmemRefusal,
    }
    var bad_size = graphs.graph_smoke_map_identity;
    bad_size.single.map.smem_bytes = 32784;
    switch (tree.validateGraph(bad_size, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedOversizedSmemRefusal,
    }

    // Valid typed smem_decls with minimal_tidx passes validation.
    const valid_decls = [_]contract.SmemArrayDecl{
        .{ .name = "sg_cnt", .elem_type = .atomic_u32, .count = 4096 },
        .{ .name = "sort_cnt", .elem_type = .u32, .count = 256 },
        .{ .name = "sort_ex", .elem_type = .u32, .count = 256 },
        .{ .name = "warp_e", .elem_type = .u32, .count = 8 },
        .{ .name = "warp_t", .elem_type = .u32, .count = 8 },
    };
    var ok_typed = graphs.graph_smoke_map_identity;
    ok_typed.single.map.smem_decls = &valid_decls;
    ok_typed.single.map.metal_attrs = .minimal_tidx;
    switch (tree.validateGraph(ok_typed, .fast_lossless, .metal)) {
        .ok => {},
        .err => return error.ExpectedValidTypedSmem,
    }

    // Mutual exclusion: smem_bytes > 0 and smem_decls non-empty must fail.
    var both_set = ok_typed;
    both_set.single.map.smem_bytes = 64;
    switch (tree.validateGraph(both_set, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedMutualExclusionRefusal,
    }

    // Zero count must fail.
    const zero_cnt = [_]contract.SmemArrayDecl{.{ .name = "a", .elem_type = .u32, .count = 0 }};
    var bad_zero = graphs.graph_smoke_map_identity;
    bad_zero.single.map.smem_decls = &zero_cnt;
    switch (tree.validateGraph(bad_zero, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedZeroCountRefusal,
    }

    // Invalid C++ identifiers (reserved prefix, keyword, double underscore, empty) must fail.
    for ([_][]const u8{ "", "qs_reserved", "QS_MACRO", "int", "a__b", "1bad" }) |bad_name| {
        const bad_id_arr = [_]contract.SmemArrayDecl{.{ .name = bad_name, .elem_type = .u32, .count = 4 }};
        var g = graphs.graph_smoke_map_identity;
        g.single.map.smem_decls = &bad_id_arr;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
            .ok => return error.ExpectedInvalidIdentRefusal,
        }
    }

    // Duplicate array name must fail.
    const dup_decls = [_]contract.SmemArrayDecl{
        .{ .name = "buf", .elem_type = .u32, .count = 8 },
        .{ .name = "buf", .elem_type = .f32, .count = 8 },
    };
    var bad_dup = graphs.graph_smoke_map_identity;
    bad_dup.single.map.smem_decls = &dup_decls;
    switch (tree.validateGraph(bad_dup, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedDuplicateNameRefusal,
    }

    // Exact 32768-byte cap MUST pass (catches `>` -> `>=` cap mutant).
    const exact_cap = [_]contract.SmemArrayDecl{
        .{ .name = "full", .elem_type = .u32, .count = 8192 },
    };
    var ok_exact_cap = graphs.graph_smoke_map_identity;
    ok_exact_cap.single.map.smem_decls = &exact_cap;
    switch (tree.validateGraph(ok_exact_cap, .fast_lossless, .metal)) {
        .ok => {},
        .err => return error.ExpectedExactCapPass,
    }

    // Exact 32768-byte cap WITH 16-byte inter-array padding (`1 B -> 16 B + 32752 B = 32768 B`) MUST pass.
    const exact_padded_cap = [_]contract.SmemArrayDecl{
        .{ .name = "flag", .elem_type = .u8, .count = 1 },
        .{ .name = "body", .elem_type = .u32, .count = 8188 },
    };
    var ok_exact_padded = graphs.graph_smoke_map_identity;
    ok_exact_padded.single.map.smem_decls = &exact_padded_cap;
    switch (tree.validateGraph(ok_exact_padded, .fast_lossless, .metal)) {
        .ok => {},
        .err => return error.ExpectedExactPaddedCapPass,
    }

    // Padding-only overflow (`u8 x1 + u32 x8191 + u8 x3` = 32768 B raw, > 32768 B with padding)
    // MUST be refused (catches deleting the alignment round-up line).
    const pad_only_overflow = [_]contract.SmemArrayDecl{
        .{ .name = "lead", .elem_type = .u8, .count = 1 },
        .{ .name = "mid", .elem_type = .u32, .count = 8191 },
        .{ .name = "tail", .elem_type = .u8, .count = 3 },
    };
    var bad_pad_only = graphs.graph_smoke_map_identity;
    bad_pad_only.single.map.smem_decls = &pad_only_overflow;
    switch (tree.validateGraph(bad_pad_only, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedPaddingOverflowRefusal,
    }

    // 16-byte alignment overflow (`u8 x1 + u32 x8190` = 32761 B raw, 32764 B at 4-byte align,
    // 32776 B at 16-byte align) MUST be refused (catches weakening 16-byte alignment to 4-byte).
    const align16_overflow = [_]contract.SmemArrayDecl{
        .{ .name = "flag", .elem_type = .u8, .count = 1 },
        .{ .name = "big", .elem_type = .u32, .count = 8190 },
    };
    var bad_ovf = graphs.graph_smoke_map_identity;
    bad_ovf.single.map.smem_decls = &align16_overflow;
    switch (tree.validateGraph(bad_ovf, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedOversizedTypedSmemRefusal,
    }

    // Exceeding MAX_SMEM_DECLS (16) must fail.
    const too_many = [_]contract.SmemArrayDecl{
        .{ .name = "a0", .elem_type = .u32, .count = 1 },  .{ .name = "a1", .elem_type = .u32, .count = 1 },
        .{ .name = "a2", .elem_type = .u32, .count = 1 },  .{ .name = "a3", .elem_type = .u32, .count = 1 },
        .{ .name = "a4", .elem_type = .u32, .count = 1 },  .{ .name = "a5", .elem_type = .u32, .count = 1 },
        .{ .name = "a6", .elem_type = .u32, .count = 1 },  .{ .name = "a7", .elem_type = .u32, .count = 1 },
        .{ .name = "a8", .elem_type = .u32, .count = 1 },  .{ .name = "a9", .elem_type = .u32, .count = 1 },
        .{ .name = "a10", .elem_type = .u32, .count = 1 }, .{ .name = "a11", .elem_type = .u32, .count = 1 },
        .{ .name = "a12", .elem_type = .u32, .count = 1 }, .{ .name = "a13", .elem_type = .u32, .count = 1 },
        .{ .name = "a14", .elem_type = .u32, .count = 1 }, .{ .name = "a15", .elem_type = .u32, .count = 1 },
        .{ .name = "a16", .elem_type = .u32, .count = 1 },
    };
    var bad_many = graphs.graph_smoke_map_identity;
    bad_many.single.map.smem_decls = &too_many;
    switch (tree.validateGraph(bad_many, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedTooManyDeclsRefusal,
    }
}

test "composable NAX DAG contracts: K-quantum guard" {
    // General K-quantum guard accepts valid multiples across 16/32/64/256 and refuses 0 / non-multiples.
    for ([_]u32{ 16, 32, 64, 256 }) |q| {
        try contract.validateNaxKQuantum(q, q);
        try contract.validateNaxKQuantum(q * 3, q);
        try std.testing.expectError(error.InvalidNaxKDim, contract.validateNaxKQuantum(0, q));
        try std.testing.expectError(error.InvalidNaxKDim, contract.validateNaxKQuantum(q + 1, q));
    }
    try std.testing.expectError(error.InvalidNaxKDim, contract.validateNaxKQuantum(256, 0));
}

test "fusion Class-B extensions X8, X9, X11-X16: fail-closed contract refusals" {
    // X8: route_histogram without i32 indexed_list route_ids (missing or u32) fails closed.
    var bad_x8 = graphs.node_x8_route_histogram_loader;
    bad_x8.contract.operands = &.{};
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x8", .map_in, graphs.graph_x8_route_histogram.single.map.slot_contracts.in, &bad_x8, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );
    const bad_x8_u32_ops = [_]contract.OperandDecl{
        .{
            .name = "route_ids",
            .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .uint32 }, .addr_space = .device_global, .index_domain = .indexed_list } },
            .required = true,
        },
    };
    var bad_x8_u32 = graphs.node_x8_route_histogram_loader;
    bad_x8_u32.contract.operands = &bad_x8_u32_ops;
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x8_u32", .map_in, graphs.graph_x8_route_histogram.single.map.slot_contracts.in, &bad_x8_u32, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // X9: fixed_point_scatter without dst_row_ovf/n_out, with u32 index, or with i32 accumulator fails closed.
    var bad_x9 = graphs.node_x9_fixed_point_scatter;
    bad_x9.contract.operands = graphs.node_x9_fixed_point_scatter.contract.operands[0..4];
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x9", .store, graphs.graph_x9_fixed_point_scatter.single.map.slot_contracts.store, &bad_x9, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );
    const bad_x9_u32_idx_ops = [_]contract.OperandDecl{
        .{
            .name = "scatter_idx",
            .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .uint32 }, .addr_space = .device_global, .index_domain = .indexed_list } },
            .required = true,
        },
        graphs.node_x9_fixed_point_scatter.contract.operands[1],
        graphs.node_x9_fixed_point_scatter.contract.operands[2],
        graphs.node_x9_fixed_point_scatter.contract.operands[3],
        graphs.node_x9_fixed_point_scatter.contract.operands[4],
        graphs.node_x9_fixed_point_scatter.contract.operands[5],
        graphs.node_x9_fixed_point_scatter.contract.operands[6],
    };
    var bad_x9_u32_idx = graphs.node_x9_fixed_point_scatter;
    bad_x9_u32_idx.contract.operands = &bad_x9_u32_idx_ops;
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x9_u32_idx", .store, graphs.graph_x9_fixed_point_scatter.single.map.slot_contracts.store, &bad_x9_u32_idx, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );
    const bad_x9_i32_acc_ops = [_]contract.OperandDecl{
        graphs.node_x9_fixed_point_scatter.contract.operands[0],
        .{
            .name = "dst_fp_acc",
            .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .int32 }, .addr_space = .device_global, .index_domain = .element } },
            .required = true,
        },
        graphs.node_x9_fixed_point_scatter.contract.operands[2],
        graphs.node_x9_fixed_point_scatter.contract.operands[3],
        graphs.node_x9_fixed_point_scatter.contract.operands[4],
        graphs.node_x9_fixed_point_scatter.contract.operands[5],
        graphs.node_x9_fixed_point_scatter.contract.operands[6],
    };
    var bad_x9_i32_acc = graphs.node_x9_fixed_point_scatter;
    bad_x9_i32_acc.contract.operands = &bad_x9_i32_acc_ops;
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x9_i32_acc", .store, graphs.graph_x9_fixed_point_scatter.single.map.slot_contracts.store, &bad_x9_i32_acc, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // X11: mask_hook without row_idx or without .mask domain buffer fails closed; standard slot denies .mask domain.
    var bad_x11_ctx = graphs.node_x11_tree_window_mask;
    bad_x11_ctx.contract.needs_context.row_idx = false;
    try std.testing.expectEqual(
        tree.RuleId.rule4_context_availability,
        (tree.validateEdge("x11", .map_in, graphs.graph_x11_tree_window_mask.single.map.slot_contracts.in, &bad_x11_ctx, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );
    var x11_no_mask_slot = graphs.graph_x11_tree_window_mask.single.map.slot_contracts.in;
    x11_no_mask_slot.operand_constraints.allowed_index_domains.mask = false;
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x11_deny", .map_in, x11_no_mask_slot, &graphs.node_x11_tree_window_mask, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // X12: stencil_conv without writable .stencil_state buffer OR with f32 .stencil_state buffer fails closed.
    var bad_x12 = graphs.node_x12_causal_conv_stencil;
    bad_x12.contract.operands = graphs.node_x12_causal_conv_stencil.contract.operands[0..2];
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x12", .map_in, graphs.graph_x12_causal_conv_stencil.single.map.slot_contracts.in, &bad_x12, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );
    const bad_x12_f32_ops = [_]contract.OperandDecl{
        graphs.node_x12_causal_conv_stencil.contract.operands[0],
        graphs.node_x12_causal_conv_stencil.contract.operands[1],
        .{
            .name = "conv_state",
            .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .stencil_state } },
            .required = true,
        },
    };
    var bad_x12_f32 = graphs.node_x12_causal_conv_stencil;
    bad_x12_f32.contract.operands = &bad_x12_f32_ops;
    try std.testing.expectEqual(
        tree.RuleId.rule3_type_pair_width_transform,
        (tree.validateEdge("x12_f32_state", .map_in, graphs.graph_x12_causal_conv_stencil.single.map.slot_contracts.in, &bad_x12_f32, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // X13: dual_loader with < 2 read-only buffers fails closed.
    var bad_x13 = graphs.node_x13_dual_stream_loader;
    bad_x13.contract.operands = graphs.node_x13_dual_stream_loader.contract.operands[0..1];
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x13", .map_in, graphs.graph_x13_dual_stream_loader.single.map.slot_contracts.in, &bad_x13, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // X14: row_select_epilogue without row_len fails closed.
    var bad_x14 = graphs.node_x14_row_argmax;
    bad_x14.contract.needs_context.row_len = false;
    try std.testing.expectEqual(
        tree.RuleId.rule4_context_availability,
        (tree.validateEdge("x14", .store, graphs.graph_x14_row_argmax.single.map.slot_contracts.store, &bad_x14, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // X15: bounded_topk without per-row bound buffer fails closed.
    var bad_x15 = graphs.node_x15_bounded_topk;
    bad_x15.contract.operands = graphs.node_x15_bounded_topk.contract.operands[1..];
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x15", .store, graphs.graph_x15_bounded_topk.single.map.slot_contracts.store, &bad_x15, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // X16: int8_attn_quant without per-channel scale buffer fails closed.
    var bad_x16 = graphs.node_x16_int8_dequant;
    bad_x16.contract.operands = graphs.node_x16_int8_dequant.contract.operands[0..1];
    try std.testing.expectEqual(
        tree.RuleId.rule5_operands_and_bindings,
        (tree.validateEdge("x16", .map_in, graphs.graph_x16_int8_per_channel.single.map.slot_contracts.in, &bad_x16, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // Verify all new X8/X11/X14/X15 cores emit minimal Metal attributes (zero 6-arg QS_METAL_ATTRS).
    inline for (.{
        graphs.graph_x8_route_histogram.single,
        graphs.graph_x11_tree_window_mask.single,
        graphs.graph_x14_row_argmax.single,
        graphs.graph_x15_bounded_topk.single,
    }) |min_root| {
        try std.testing.expectEqual(contract.MetalAttrProfile.minimal, min_root.map.metal_attrs);
        const min_abi = comptime params.deriveRootAbiLayout(min_root, .metal);
        const min_body = try codegen.emitDeviceKernelBody(std.testing.allocator, min_root, min_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(min_body);
        try std.testing.expect(std.mem.indexOf(u8, min_body, "QS_METAL_MIN_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, min_body, "QS_METAL_ATTRS") == null);
    }

    // Verify `MetalAttrProfile.minimal_u16` emits `QS_METAL_MIN_U16_ATTRS` / `QS_METAL_MIN_U16_PASS_ATTRS`.
    {
        var u16_root = graphs.graph_x1_fwht256_quant_i8.single;
        u16_root.map.metal_attrs = .minimal_u16;
        const u16_abi = comptime params.deriveRootAbiLayout(graphs.graph_x1_fwht256_quant_i8.single, .metal);
        const u16_body = try codegen.emitDeviceKernelBody(std.testing.allocator, u16_root, u16_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(u16_body);
        try std.testing.expect(std.mem.indexOf(u8, u16_body, "QS_METAL_MIN_U16_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, u16_body, "QS_METAL_MIN_U16_PASS_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, u16_body, "QS_METAL_MIN_ATTRS") == null);
    }
}

test "fusion: GemvCore refuses mismatched weight loader even when slot contract permits it" {
    const i8_vt: contract.ValueType = .{ .dtype = .int8 };

    // GemvCore (`bf16 -> f32`) refuses an int8 weight loader even if its slot contract allows `i8 -> i8`.
    {
        var w_i8 = graphs.node_bf16_weight_loader;
        w_i8.contract.type_pairs = &.{.{ .in = i8_vt, .out = i8_vt }};
        var g = graphs.graph_linear_rms_scale;
        g.single.gemv.slots.act = null;
        g.single.gemv.slot_contracts.weight.accepted_type_pairs = &.{.{ .in = i8_vt, .out = i8_vt }};
        g.single.gemv.slots.weight = &w_i8;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.weight, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }
}

test "fusion Wave 2A: all 27 KGDAG model-op graphs validate on Metal and emit clean C++14" {
    const a = std.testing.allocator;
    const w2 = graphs.wave2;
    try std.testing.expectEqual(@as(usize, 27), w2.ALL_WAVE2_GRAPHS.len);

    inline for (w2.ALL_WAVE2_GRAPHS) |g| {
        // 1. Validate on Metal (METAL_ONLY_BACKEND until freestanding NVPTX/AMDGCN math-library bring-up).
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .ok => |summary| {
                try std.testing.expect(summary.available_backends.metal);
                try std.testing.expect(!summary.available_backends.cuda);
                try std.testing.expect(!summary.available_backends.hip);
                try std.testing.expect(!summary.available_backends.rdna4_hsa);
                try std.testing.expect(summary.node_count >= 3);
            },
            .err => |f| {
                std.debug.print("Wave 2A validation failed for {s}: {s} -> {s} ({s})\n", .{
                    g.id(),
                    f.parent,
                    f.child,
                    f.reason,
                });
                return error.UnexpectedValidationFailure;
            },
        }

        // 2. Verify KernelGroup.qwen4 (.mlx_safe) registration in single-source graphGroup table.
        try std.testing.expectEqual(contract.KernelGroup.qwen4, graphs.graphGroup(g.id()));

        // 3. Emit C++14 host ABI header + Metal device kernel body.
        {
            const abi = comptime params.deriveRootAbiLayout(g.single, .metal);
            const hdr = try codegen.emitRootHeader(a, g.single, abi, .fast_lossless, .metal);
            defer a.free(hdr);
            const dev = try codegen.emitDeviceKernelBody(a, g.single, abi, .fast_lossless, .metal);
            defer a.free(dev);
            try std.testing.expect(std.mem.indexOf(u8, hdr, "struct Params") != null);
            try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_ASSERT") != null);
            try std.testing.expect(std.mem.indexOf(u8, dev, "QS_KERNEL qs_fus__") != null);
        }

        // 4. Verify composition-order CPU trace runs cleanly.
        var trace: std.ArrayList([]const u8) = .empty;
        defer trace.deinit(a);
        var vals = [_]f32{ 1.0, 2.0 };
        var ctx: tree.CpuRefContext = .{
            .trace = &trace,
            .allocator = a,
            .values = &vals,
            .aux = &.{},
            .weights = &.{},
            .rows = 1,
            .cols = 2,
            .math_order = .fast_lossless,
        };
        try tree.runComposedCpuRef(g, &ctx);
        try std.testing.expect(trace.items.len >= 3);
    }

    // 5. Verify composed chain order on SiluBf16 (Bf16ElemLoader -> ScaleF32Hook -> Wave2SiluF32Hook -> MapCore -> StoreBf16Elem).
    {
        var trace: std.ArrayList([]const u8) = .empty;
        defer trace.deinit(a);
        var vals = [_]f32{1.0};
        var ctx: tree.CpuRefContext = .{
            .trace = &trace,
            .allocator = a,
            .values = &vals,
            .aux = &.{},
            .weights = &.{},
            .rows = 1,
            .cols = 1,
            .math_order = .fast_lossless,
        };
        try tree.runComposedCpuRef(w2.graph_wave2_silu_bf16, &ctx);
        try std.testing.expectEqual(@as(usize, 5), trace.items.len);
        try std.testing.expectEqualStrings("bf16_elem_loader", trace.items[0]);
        try std.testing.expectEqualStrings("scale_f32_hook", trace.items[1]);
        try std.testing.expectEqualStrings("wave2_silu_f32_hook", trace.items[2]);
        try std.testing.expectEqualStrings("wave2_silu_bf16", trace.items[3]);
        try std.testing.expectEqualStrings("store_bf16_elem", trace.items[4]);
    }

    // 6. Verify H256RotateBf16 chains Wave2Row2DLoadF32 -> Wave2SplitmixRowSignHook -> RowNormQuantCore -> Wave2Row2DStoreBf16.
    {
        var trace: std.ArrayList([]const u8) = .empty;
        defer trace.deinit(a);
        var vals = [_]f32{1.0};
        var ctx: tree.CpuRefContext = .{
            .trace = &trace,
            .allocator = a,
            .values = &vals,
            .aux = &.{},
            .weights = &.{},
            .rows = 1,
            .cols = 1,
            .math_order = .fast_lossless,
        };
        try tree.runComposedCpuRef(w2.graph_wave2_h256_rotate_bf16, &ctx);
        try std.testing.expectEqual(@as(usize, 4), trace.items.len);
        try std.testing.expectEqualStrings("wave2_row2d_load_f32", trace.items[0]);
        try std.testing.expectEqualStrings("wave2_splitmix_row_sign_hook", trace.items[1]);
        try std.testing.expectEqualStrings("wave2_h256_rotate_bf16", trace.items[2]);
        try std.testing.expectEqualStrings("wave2_row2d_store_bf16", trace.items[3]);
    }
}

test "fusion Wave 2A: CPU reference oracle self-checks (involution, roundtrips, exact quant/norm)" {
    const ref = wave2_ops.cpu_ref;

    // 1. Orthonormal FWHT-256 is an exact involution: H256(H256(x)) == x.
    var v: [256]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.25;
    const orig = v;
    ref.fwht256InPlace(&v);
    ref.fwht256InPlace(&v);
    for (orig, v) |a_val, b_val| {
        try std.testing.expectApproxEqAbs(a_val, b_val, 1e-5);
    }

    // 2. Transpose BSHD -> BHSD -> BSHD is an exact bit-for-bit identity.
    var bshd = [_]u16{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var bhsd: [12]u16 = undefined;
    var back: [12]u16 = undefined;
    ref.transposeBshdToBhsd(&bshd, &bhsd, 2, 3, 2);
    ref.transposeBhsdToBshd(&bhsd, &back, 2, 3, 2);
    try std.testing.expectEqualSlices(u16, &bshd, &back);

    // 3. HC4 expand -> collapse is an exact identity on bf16 values.
    var h_src = [_]u16{ qs.f32ToBf16(1.5), qs.f32ToBf16(-2.25), qs.f32ToBf16(0.5), qs.f32ToBf16(4.0) };
    var h_exp: [16]u16 = undefined;
    var h_col: [4]u16 = undefined;
    ref.hc4ExpandBf16(&h_src, &h_exp, 2, 4, 2);
    ref.hc4CollapseBf16(&h_exp, &h_col, 2, 4, 2);
    try std.testing.expectEqualSlices(u16, &h_src, &h_col);
}

test "fusion Wave 2B: all 23 remaining KGDAG model-op graphs validate on Metal (50 Wave 2 graphs)" {
    const a = std.testing.allocator;
    const w2 = graphs.wave2;
    const w2b = graphs.wave2b;
    try std.testing.expectEqual(@as(usize, 23), w2b.ALL_WAVE2B_GRAPHS.len);
    // 27 Wave 2A graphs + 23 Wave 2B graphs = 50 graphs covering 52/52 legacy helpers + deterministic zero-atomic MoE gather-reduce!
    try std.testing.expectEqual(@as(usize, 50), w2.ALL_WAVE2_GRAPHS.len + w2b.ALL_WAVE2B_GRAPHS.len);

    inline for (w2b.ALL_WAVE2B_GRAPHS) |g| {
        // 1. Validate on Metal (METAL_ONLY_BACKEND until freestanding NVPTX/AMDGCN math-library bring-up).
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .ok => |summary| {
                try std.testing.expect(summary.available_backends.metal);
                try std.testing.expect(!summary.available_backends.cuda);
                try std.testing.expect(!summary.available_backends.hip);
                try std.testing.expect(!summary.available_backends.rdna4_hsa);
                try std.testing.expect(summary.node_count >= 3);
            },
            .err => |f| {
                std.debug.print("Wave 2B validation failed for {s}: {s} -> {s} ({s})\n", .{
                    g.id(),
                    f.parent,
                    f.child,
                    f.reason,
                });
                return error.UnexpectedValidationFailure;
            },
        }

        // 2. Verify KernelGroup.qwen4 (.mlx_safe) registration in single-source graphGroup table.
        try std.testing.expectEqual(contract.KernelGroup.qwen4, graphs.graphGroup(g.id()));

        // 3. Emit C++14 host ABI header + Metal device kernel body.
        {
            const abi = comptime params.deriveRootAbiLayout(g.single, .metal);
            const hdr = try codegen.emitRootHeader(a, g.single, abi, .fast_lossless, .metal);
            defer a.free(hdr);
            const dev = try codegen.emitDeviceKernelBody(a, g.single, abi, .fast_lossless, .metal);
            defer a.free(dev);
            try std.testing.expect(std.mem.indexOf(u8, hdr, "struct Params") != null);
            try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_ASSERT") != null);
            try std.testing.expect(std.mem.indexOf(u8, dev, "QS_KERNEL qs_fus__") != null);
        }

        // 4. Verify composition-order CPU trace runs cleanly.
        var trace: std.ArrayList([]const u8) = .empty;
        defer trace.deinit(a);
        var vals = [_]f32{ 1.0, 2.0 };
        var ctx: tree.CpuRefContext = .{
            .trace = &trace,
            .allocator = a,
            .values = &vals,
            .aux = &.{},
            .weights = &.{},
            .rows = 1,
            .cols = 2,
            .math_order = .fast_lossless,
        };
        try tree.runComposedCpuRef(g, &ctx);
        try std.testing.expect(trace.items.len >= 3);
    }

    // 5. Verify AttnGateMulH256RotBf16 chains Wave2AttnGateRotLoadF32 -> Wave2SplitmixRowSignHook -> RowNormQuantCore -> Wave2Row2DStoreBf16.
    {
        var trace: std.ArrayList([]const u8) = .empty;
        defer trace.deinit(a);
        var vals = [_]f32{1.0};
        var ctx: tree.CpuRefContext = .{
            .trace = &trace,
            .allocator = a,
            .values = &vals,
            .aux = &.{},
            .weights = &.{},
            .rows = 1,
            .cols = 1,
            .math_order = .fast_lossless,
        };
        try tree.runComposedCpuRef(w2b.graph_wave2_attn_gate_mul_h256_rot_bf16, &ctx);
        try std.testing.expectEqual(@as(usize, 4), trace.items.len);
        try std.testing.expectEqualStrings("wave2_attn_gate_rot_load_f32", trace.items[0]);
        try std.testing.expectEqualStrings("wave2_attn_gate_splitmix_hook", trace.items[1]);
        try std.testing.expectEqualStrings("wave2_attn_gate_mul_h256_rot_bf16", trace.items[2]);
        try std.testing.expectEqualStrings("wave2_row2d_store_bf16", trace.items[3]);
    }
}

test "fusion Wave 2B: CPU reference oracle self-checks (MLA pack/unpack roundtrip, RoPE norm preservation, CSR invariants)" {
    const refb = wave2b_ops.cpu_ref;

    // 1. PackQMla -> UnpackOMla recovers q_absorb bit-for-bit.
    const qa = [_]u16{ 1, 2, 3, 4, 5, 6, 7, 8 }; // M=2, H=2, kvr=2
    const qp = [_]u16{ 9, 10, 11, 12 }; // M=2, H=2, dr=1
    var q_mla: [12]u16 = undefined;
    var o_lat: [8]u16 = @splat(0);
    refb.ds41PackQMla(&qa, &qp, &q_mla, 2, 2, 0, 2, 1);
    refb.ds41UnpackOMla(&q_mla, &o_lat, 2, 2, 0, 2, 3);
    try std.testing.expectEqualSlices(u16, &qa, &o_lat);

    // 2. DS41 sqrtsoftplus is finite, strictly positive, and accurate for extreme negative logits (y < 0.25).
    const sp_neg = refb.ds41SqrtSoftplus(-10.0);
    const sp_neg_exact: f32 = @floatCast(@sqrt(@log(1.0 + @exp(@as(f64, -10.0)))));
    try std.testing.expect(std.math.isFinite(sp_neg) and sp_neg > 0.0);
    try std.testing.expectApproxEqRel(sp_neg_exact, sp_neg, 1e-6);

    // 3. Q4 MoE router CSR offsets sum to M * K with normalized weights summing to 1.0 per token,
    //    and token-major `tok_sorted_slots` + `tok_route_weights` feed `moeWeightedGatherReduce` deterministically.
    const probs = [_]u16{
        qs.f32ToBf16(0.1), qs.f32ToBf16(0.5), qs.f32ToBf16(0.3), qs.f32ToBf16(0.5),
        qs.f32ToBf16(0.2), qs.f32ToBf16(0.2), qs.f32ToBf16(0.2), qs.f32ToBf16(0.2),
    };
    var eo: [5]u32 = undefined;
    var ti: [4]u32 = undefined;
    var di: [4]u32 = undefined;
    var si: [4]u32 = undefined;
    var rw: [4]f32 = undefined;
    var tss: [4]u32 = undefined;
    var trw: [4]f32 = undefined;
    refb.q4MoeTopkCsrPack(&probs, &eo, &ti, &di, &si, &rw, &tss, &trw, 2, 4, 2);
    try std.testing.expectEqual(@as(u32, 0), eo[0]);
    try std.testing.expectEqual(@as(u32, 4), eo[4]);
    try std.testing.expectEqualSlices(u32, &ti, &si);
    for (0..2) |m| {
        for (0..2) |ki| {
            const slot = tss[m * 2 + ki];
            try std.testing.expectEqual(@as(u32, @intCast(m)), ti[slot]);
            try std.testing.expectEqual(rw[slot], trw[m * 2 + ki]);
        }
    }
    const down_out = [_]u16{
        qs.f32ToBf16(1.0),  qs.f32ToBf16(-2.0),
        qs.f32ToBf16(3.0),  qs.f32ToBf16(4.0),
        qs.f32ToBf16(-5.0), qs.f32ToBf16(6.0),
        qs.f32ToBf16(7.0),  qs.f32ToBf16(-8.0),
    };
    var gathered: [4]u16 = undefined;
    refb.moeWeightedGatherReduce(&down_out, &tss, &trw, &gathered, 2, 2, 2, 4);
    var scattered_f32: [4]f32 = undefined;
    refb.ds41WeightedScatterAdd(&down_out, &si, &rw, &scattered_f32, 2, 2, 4);
    for (0..4) |idx| {
        try std.testing.expectEqual(qs.f32ToBf16(scattered_f32[idx]), gathered[idx]);
    }
}

test "fusion #1335: granularity-gated CheckSig emits strict apply on .element and optional-checked apply on non-.element (Metal + CUDA)" {
    const a = std.testing.allocator;
    inline for ([_]contract.BackendKind{ .metal, .cuda }) |be| {
        // .element graph (`smoke_map_scaled`) keeps strict scalar `HookT::apply` requirement.
        const elem_root = graphs.graph_smoke_map_scaled.single;
        const elem_abi = comptime params.deriveRootAbiLayout(elem_root, be);
        const elem_hdr = try codegen.emitRootHeader(a, elem_root, elem_abi, .fast_lossless, be);
        defer a.free(elem_hdr);
        try std.testing.expect(std.mem.indexOf(u8, elem_hdr, "(granularity=.element)") != null);
        try std.testing.expect(std.mem.indexOf(u8, elem_hdr, "QS_STATIC_ASSERT(qs__sig_ok, \"bf16_elem_loader: HookT::apply signature mismatch vs matched TypePair\")") != null);
        try std.testing.expect(std.mem.indexOf(u8, elem_hdr, "qs__has_apply") == null);

        // .tile_2d graph (`map_hint8_to_bf16`) allows omitting `apply()` while checking signature if defined.
        const tile_root = graphs.graph_map_hint8_to_bf16.single;
        const tile_abi = comptime params.deriveRootAbiLayout(tile_root, be);
        const tile_hdr = try codegen.emitRootHeader(a, tile_root, tile_abi, .fast_lossless, be);
        defer a.free(tile_hdr);
        try std.testing.expect(std.mem.indexOf(u8, tile_hdr, "(granularity=.tile_2d)") != null);
        try std.testing.expect(std.mem.indexOf(u8, tile_hdr, "QS_STATIC_ASSERT(qs__complete, \"hint8_loader_16x16: non-element HookT must be a complete type\")") != null);
        try std.testing.expect(std.mem.indexOf(u8, tile_hdr, "QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, \"hint8_loader_16x16: non-element HookT::apply signature mismatch vs matched TypePair\")") != null);
    }
}

test "fusion mlx_graphs: q4-swiglu pair cores fail closed on unconsumed slots" {
    // Both NAX MatmulCore and QMV GemvCore declare `direct_matmul` consumed_slots:
    // attaching `act_prepass`, `k_fold`, `lhs_index`, or a `store` prologue chain must fail validation.
    const c = contract;
    const vt_f32: c.ValueType = .{ .dtype = .float32 };
    const vt_u32: c.ValueType = .{ .dtype = .uint32 };
    const vt_i32: c.ValueType = .{ .dtype = .int32 };

    inline for (.{ mlx_graphs.graph_q4_swiglu_nax_bf16, mlx_graphs.graph_q4_swiglu_qmv_bf16 }) |base_graph| {
        switch (tree.validateGraph(base_graph, .mlx, .metal)) {
            .ok => {},
            .err => return error.UnexpectedValidationFailure,
        }
        const core_contract = switch (base_graph.single) {
            .matmul => |m| m.contract,
            .gemv => |gv| gv.contract,
            else => unreachable,
        };
        const noop_ref = switch (base_graph.single) {
            .matmul => |m| m.cpu_ref,
            .gemv => |gv| gv.cpu_ref,
            else => unreachable,
        };
        const dummy_prepass = tree.KernelNode.init("neg_act_prepass", .{
            .role = .hook_prologue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = core_contract.supported_tiles,
            .type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "NegActPrepassHook",
            .cpp_header = "fusion/mlx_q4_pair_hooks.qkh.hpp",
        }, noop_ref, graphs.METAL_ONLY_BACKEND, null, null);
        const dummy_kfold = tree.KernelNode.init("neg_k_fold", .{
            .role = .k_fold,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = core_contract.supported_tiles,
            .type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "NegKFoldHook",
            .cpp_header = "fusion/mlx_q4_pair_hooks.qkh.hpp",
        }, noop_ref, graphs.METAL_ONLY_BACKEND, null, null);
        const dummy_idx = tree.KernelNode.init("neg_lhs_idx", .{
            .role = .index_map,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = core_contract.supported_tiles,
            .type_pairs = &.{.{ .in = vt_u32, .out = vt_i32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "NegLhsIdxHook",
            .cpp_header = "fusion/mlx_q4_pair_hooks.qkh.hpp",
        }, noop_ref, graphs.METAL_ONLY_BACKEND, null, null);

        // 1. Populated `act_prepass` refused
        {
            var g = base_graph;
            switch (g.single) {
                .matmul => |*m| m.slots.act_prepass = &dummy_prepass,
                .gemv => |*gv| gv.slots.act_prepass = &dummy_prepass,
                else => unreachable,
            }
            switch (tree.validateGraph(g, .mlx, .metal)) {
                .ok => return error.ExpectedFailure,
                .err => |e| {
                    try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
                    try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume act_prepass") != null);
                },
            }
        }
        // 2. Populated `k_fold` refused
        {
            var g = base_graph;
            switch (g.single) {
                .matmul => |*m| m.slots.k_fold = &dummy_kfold,
                .gemv => |*gv| gv.slots.k_fold = &dummy_kfold,
                else => unreachable,
            }
            switch (tree.validateGraph(g, .mlx, .metal)) {
                .ok => return error.ExpectedFailure,
                .err => |e| {
                    try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
                    try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume k_fold") != null);
                },
            }
        }
        // 3. Populated `lhs_index` refused
        {
            var g = base_graph;
            switch (g.single) {
                .matmul => |*m| m.index_slots.lhs_index = &dummy_idx,
                .gemv => |*gv| gv.index_slots.lhs_index = &dummy_idx,
                else => unreachable,
            }
            switch (tree.validateGraph(g, .mlx, .metal)) {
                .ok => return error.ExpectedFailure,
                .err => |e| {
                    try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
                    try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume lhs_index") != null);
                },
            }
        }
        // 4. Store prologue chain refused
        {
            var g = base_graph;
            var chained_store = switch (g.single) {
                .matmul => |m| m.slots.store.*,
                .gemv => |gv| gv.slots.store.*,
                else => unreachable,
            };
            chained_store.prologue = &graphs.node_scale_f32_hook;
            switch (g.single) {
                .matmul => |*m| m.slots.store = &chained_store,
                .gemv => |*gv| gv.slots.store = &chained_store,
                else => unreachable,
            }
            switch (tree.validateGraph(g, .mlx, .metal)) {
                .ok => return error.ExpectedFailure,
                .err => |e| {
                    try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
                    try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume store") != null);
                },
            }
        }
    }
}
