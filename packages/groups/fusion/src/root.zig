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

test {
    _ = contract;
    _ = tree;
    _ = params;
    _ = codegen;
    _ = graphs;
}

fn isFusionLocalType(comptime T: type) bool {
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

fn checkSingleTraversalAst(allocator: std.mem.Allocator, file_label: []const u8, src: [:0]const u8) !void {
    var ast = try std.zig.Ast.parse(allocator, src, .{ .mode = .zig });
    defer ast.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), ast.errors.len);

    const tags = ast.nodes.items(.tag);
    const datas = ast.nodes.items(.data);
    const main_tokens = ast.nodes.items(.main_token);

    // Map every AST node index to its enclosing `fn_decl` name (if any) via token-span containment.
    const FnSpan = struct {
        name: []const u8,
        start_tok: u32,
        end_tok: u32,
    };
    var fn_spans: std.ArrayList(FnSpan) = .empty;
    defer fn_spans.deinit(allocator);

    for (tags, 0..) |tag, idx| {
        if (tag != .fn_decl) continue;
        const node: std.zig.Ast.Node.Index = @enumFromInt(idx);
        const proto_node, _ = datas[idx].node_and_node;
        var buf: [1]std.zig.Ast.Node.Index = undefined;
        const proto = ast.fullFnProto(&buf, proto_node) orelse continue;
        const name_tok = proto.name_token orelse continue;
        const fn_name = ast.tokenSlice(name_tok);
        try fn_spans.append(allocator, .{
            .name = fn_name,
            .start_tok = ast.firstToken(node),
            .end_tok = ast.lastToken(node),
        });
    }

    const is_tree_file = std.mem.eql(u8, file_label, "tree.zig");

    for (tags, 0..) |tag, idx| {
        const tok = main_tokens[idx];
        // Find innermost enclosing `fn_decl` (smallest span containing `tok`).
        var enclosing: ?[]const u8 = null;
        var best_len: u32 = std.math.maxInt(u32);
        for (fn_spans.items) |sp| {
            if (tok >= sp.start_tok and tok <= sp.end_tok) {
                const span_len = sp.end_tok - sp.start_tok;
                if (span_len < best_len) {
                    best_len = span_len;
                    enclosing = sp.name;
                }
            }
        }
        const fn_name = enclosing orelse continue;

        // 1. Only `tree.zig:walk` may access `.slots`/`.slot_contracts`, and only `tree.zig:walkNode`
        //    may access `.prologue`/`.epilogue`.
        if (tag == .field_access) {
            _, const field_tok = datas[idx].node_and_token;
            const field_name = ast.tokenSlice(field_tok);
            if (std.mem.eql(u8, field_name, "prologue") or std.mem.eql(u8, field_name, "epilogue")) {
                if (!(is_tree_file and std.mem.eql(u8, fn_name, "walkNode"))) {
                    std.debug.print("AST check failed: {s}:{s} accesses `.{s}` outside tree.walkNode\n", .{
                        file_label,
                        fn_name,
                        field_name,
                    });
                    return error.DuplicateTreeTraversal;
                }
            }
            if (std.mem.eql(u8, field_name, "slots") or std.mem.eql(u8, field_name, "slot_contracts")) {
                if (!(is_tree_file and std.mem.eql(u8, fn_name, "walk"))) {
                    std.debug.print("AST check failed: {s}:{s} accesses `.{s}` outside tree.walk\n", .{
                        file_label,
                        fn_name,
                        field_name,
                    });
                    return error.DuplicateTreeTraversal;
                }
            }
        }

        // 2. Refuse any other self-recursive function across the fusion implementation files.
        if (tag == .call or tag == .call_comma or tag == .call_one or tag == .call_one_comma) {
            const node: std.zig.Ast.Node.Index = @enumFromInt(idx);
            var call_buf: [1]std.zig.Ast.Node.Index = undefined;
            const call = ast.fullCall(&call_buf, node) orelse continue;
            const fn_expr_idx: usize = @intFromEnum(call.ast.fn_expr);
            if (tags[fn_expr_idx] == .identifier) {
                const callee = ast.tokenSlice(main_tokens[fn_expr_idx]);
                if (std.mem.eql(u8, callee, fn_name)) {
                    if (!(is_tree_file and std.mem.eql(u8, fn_name, "walkNode"))) {
                        std.debug.print("AST check failed: {s}:{s} is recursive outside tree.walkNode\n", .{
                            file_label,
                            fn_name,
                        });
                        return error.DuplicateTreeTraversal;
                    }
                }
            }
        }
    }
}

test "fusion: single tree traversal owner enforced via std.zig.Ast" {
    try checkSingleTraversalAst(std.testing.allocator, "tree.zig", @embedFile("tree.zig"));
    try checkSingleTraversalAst(std.testing.allocator, "params.zig", @embedFile("params.zig"));
    try checkSingleTraversalAst(std.testing.allocator, "codegen.zig", @embedFile("codegen.zig"));
    try checkSingleTraversalAst(std.testing.allocator, "graphs.zig", @embedFile("graphs.zig"));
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
        prepass_node.contract.cpp_symbol = "QsRmsPrepass";
        prepass_node.contract.role = .prepass_reduce;
        prepass_node.contract.granularity = .row_segment;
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
        kf_node.contract.cpp_symbol = "QsKFoldScale";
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

test "fusion: PHASE1_AOT_MATRIX has no .mlx entries and covers all four backends" {
    var seen_metal = false;
    var seen_cuda = false;
    var seen_hip = false;
    var seen_rdna4 = false;
    for (graphs.PHASE1_AOT_MATRIX) |entry| {
        try std.testing.expect(entry.math_order != .mlx);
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

        var bad_sym = graphs.node_rms_scale_prologue;
        bad_sym.contract.cpp_symbol = "A-B";
        const f_sym = tree.validateEdge("gemv", .act, act_slot, &bad_sym, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f_sym.rule);

        var dup_sym_store = graphs.node_store_bf16_elem;
        dup_sym_store.contract.cpp_symbol = graphs.node_rms_scale_prologue.contract.cpp_symbol;
        var g_dup_sym = graphs.graph_linear_rms_scale;
        g_dup_sym.single.gemv.slots.store = &dup_sym_store;
        switch (tree.validateGraph(g_dup_sym, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
            .ok => return error.ExpectedFailure,
        }

        const bad_names = [_][]const u8{ "", "my-buf", "params", "class", "const", "__bad" };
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

    // Depth overflow at MAX_CHAIN_DEPTH fails closed in checkBackendAvailability.
    var chain: [tree.MAX_CHAIN_DEPTH + 1]tree.KernelNode = undefined;
    for (&chain, 0..) |*n, i| {
        n.* = graphs.node_fwht_block;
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
}

test "fusion: single-source Zig HostParams layout matches C++ ABI expectations" {
    // RopeAppendKvParams has u32 head_dim, u32 seq_len, i32 pos_offset, [4B pad], u64 slot_mapping_ptr -> 24 bytes, 8-byte aligned.
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(graphs.RopeAppendKvParams));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(graphs.RopeAppendKvParams));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(graphs.RopeAppendKvParams, "head_dim"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(graphs.RopeAppendKvParams, "seq_len"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(graphs.RopeAppendKvParams, "pos_offset"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(graphs.RopeAppendKvParams, "slot_mapping_ptr"));
}
