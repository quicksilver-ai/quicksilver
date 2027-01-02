// SPDX-License-Identifier: Apache-2.0
//! Host conformance tests for `quickgroup-llm`:
//! - Verifies compile-time `CORE_MSL` matches `quickgroup_common.assemblePortableMsl` byte-for-byte.
//! - Verifies every declared entry exists in `CORE_SOURCE` with zero `metal::` usage.
//! - Exercises the single-owner CPU reference oracle (`qs_test_support.llm_ref`) for every moved op
//!   (`greedyArgmax` BF16/F32, `gdnStep`, `combine`) on the host in `zig build test`.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const kg_common = @import("quickgroup_common");
const kg_llm = @import("quickgroup_llm");
const fusion = @import("quickgroup_fusion");
const llm_graphs = @import("llm_graphs");
const llm = @import("quickgroup_llm_host").llm;
const llm_ref = @import("qs_test_support").llm_ref;

test {
    _ = @import("op_contract_tests.zig");
}

test "quickgroup_llm_host: kernel bundles have the declared math modes and the source bytes of the unit table" {
    // `llm` bundles resolve generated KGDAG Metal units in their declared math modes,
    // and fall back to `.precise` on non-Metal backends (with CUDA `fused_gate_up` keeping its `.cu` entry).
    const core_metal = try llm.groupLlmCoreBundle(.metal, "qs_fus__llm_combine_bf16");
    try std.testing.expectEqual(qs.types.MathMode.precise, core_metal.math_mode);
    try core_metal.preflight(.metal);
    const trans_metal = try llm.groupLlmTranscendentalBundle(.metal, "qs_fus__llm_fused_gate_up_bf16");
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, trans_metal.math_mode);
    try trans_metal.preflight(.metal);
    const trans_cuda = try llm.groupLlmTranscendentalBundle(.cuda, "qs_llm_fused_gate_up_bf16");
    try std.testing.expectEqual(qs.types.MathMode.precise, trans_cuda.math_mode);
    try trans_cuda.preflight(.cuda);
    try std.testing.expectError(qs.Error.FunctionNotFound, llm.groupLlmCoreBundle(.metal, "qs_nonexistent_llm_core"));
    try std.testing.expectError(qs.Error.FunctionNotFound, llm.groupLlmTranscendentalBundle(.metal, "qs_nonexistent_llm_trans"));

    // Runtime kernel-group bundle bytes match the table byte-for-byte (KGDAG llm core/transcendental, argmax_partials).
    const mu = catalog.metal_units;
    const llm_core_b = try llm.groupLlmCoreBundle(.metal, "qs_fus__llm_greedy_argmax_bf16");
    try std.testing.expectEqualStrings(mu.getFusion("qs_fus__llm_greedy_argmax_bf16").source, llm_core_b.msl_source.?);
    const llm_ap_b = llm.groupLlmArgmaxPartialsBundle(.metal, "qs_llm_argmax_partials_f32");
    try std.testing.expectEqualStrings(mu.get(.kg_llm_argmax_partials).source, llm_ap_b.msl_source.?);
    const llm_tr_b = try llm.groupLlmTranscendentalBundle(.metal, "qs_fus__llm_fused_gate_up_bf16");
    try std.testing.expectEqualStrings(mu.getFusion("qs_fus__llm_fused_gate_up_bf16").source, llm_tr_b.msl_source.?);
}

fn expectParamsMatch(comptime HostT: type, comptime GenT: type) !void {
    try std.testing.expectEqual(@sizeOf(GenT), @sizeOf(HostT));
    try std.testing.expectEqual(@alignOf(GenT), @alignOf(HostT));
    const hs = @typeInfo(HostT).@"struct";
    const gs = @typeInfo(GenT).@"struct";
    try std.testing.expectEqual(gs.layout, hs.layout);
    try std.testing.expectEqual(gs.field_names.len, hs.field_names.len);
    inline for (hs.field_names, gs.field_names, hs.field_types, gs.field_types) |hn, gn, ht, gt| {
        try std.testing.expectEqualStrings(gn, hn);
        try std.testing.expectEqual(gt, ht);
    }
}

test "quickgroup-llm: static argmax_partials unit, KGDAG entries, ABI layout, and manifest invariants" {
    try std.testing.expect(!@hasDecl(kg_llm, "CORE_MSL"));
    try std.testing.expect(!@hasDecl(kg_llm, "TRANSCENDENTAL_MSL"));

    // Generated portable header on disk matches the Zig leaf byte-for-byte (#519 D1).
    try std.testing.expectEqualStrings(kg_llm.llm_abi.PORTABLE_HEADER, kg_llm.ABI_HEADER_FILE);
    try std.testing.expect(std.mem.indexOf(u8, kg_llm.ARGMAX_PARTIALS_SOURCE, "struct QsArgmaxPartialsParams") == null);

    const extra = [_]kg_common.InlineHeader{.{
        .marker = kg_llm.llm_abi.HEADER_MARKER,
        .path = kg_llm.llm_abi.HEADER_PATH,
        .source = kg_llm.llm_abi.PORTABLE_HEADER,
    }};
    const argmax_partials_assembled = try kg_common.assemblePortableMslWithHeaders(
        std.testing.allocator,
        kg_common.QS_KERNEL_HEADER,
        kg_llm.ARGMAX_PARTIALS_SOURCE,
        &extra,
    );
    defer std.testing.allocator.free(argmax_partials_assembled);
    try std.testing.expectEqualStrings(argmax_partials_assembled, kg_llm.ARGMAX_PARTIALS_MSL);

    try std.testing.expect(std.mem.indexOf(u8, kg_llm.ARGMAX_PARTIALS_SOURCE, "metal::") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_llm.ARGMAX_PARTIALS_SOURCE, "define QS_FP_CONTRACT_ON") == null);
    for (kg_llm.ARGMAX_PARTIALS_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.ARGMAX_PARTIALS_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.ARGMAX_PARTIALS_MSL, entry) != null);
    }

    // All 6 core + 9 transcendental KGDAG entries are precompiled in metal_units with exact modes.
    var sig_buf: [160]u8 = undefined;
    for (kg_llm.CORE_ENTRIES) |entry| {
        const fu = catalog.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(fu.is_generated);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, fu.metal_std);
        try std.testing.expectEqual(@as(usize, 1), fu.modes.len);
        try std.testing.expectEqual(qs.MathMode.precise, fu.modes[0]);
        const sig = try std.fmt.bufPrint(&sig_buf, "QS_KERNEL {s}(", .{entry});
        try std.testing.expect(std.mem.indexOf(u8, fu.source, sig) != null);
    }
    for (kg_llm.TRANSCENDENTAL_ENTRIES) |entry| {
        const fu = catalog.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(fu.is_generated);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, fu.metal_std);
        try std.testing.expectEqual(@as(usize, 1), fu.modes.len);
        try std.testing.expectEqual(qs.MathMode.mlx_safe, fu.modes[0]);
        const sig = try std.fmt.bufPrint(&sig_buf, "QS_KERNEL {s}(", .{entry});
        try std.testing.expect(std.mem.indexOf(u8, fu.source, sig) != null);
    }

    // Pin build-generated KGDAG Params structs and key buffer slot layouts to the graph ABIs.
    try expectParamsMatch(catalog.metal_units.LlmArgmaxParams, llm_graphs.LlmArgmaxParams);
    try expectParamsMatch(catalog.metal_units.LlmGdnStepParams, llm_graphs.LlmGdnStepParams);
    try expectParamsMatch(catalog.metal_units.LlmCombineParams, llm_graphs.LlmCombineParams);
    try expectParamsMatch(catalog.metal_units.LlmPagedAppendParams, llm_graphs.LlmPagedAppendParams);
    try expectParamsMatch(catalog.metal_units.LlmKvCowCopyParams, llm_graphs.LlmKvCowCopyParams);
    try expectParamsMatch(catalog.metal_units.LlmGateUpParams, llm_graphs.LlmGateUpParams);
    try expectParamsMatch(catalog.metal_units.LlmMoeRouteF32Params, llm_graphs.LlmMoeRouteF32Params);
    try expectParamsMatch(catalog.metal_units.LlmMoeRouteBf16Params, llm_graphs.LlmMoeRouteBf16Params);
    try expectParamsMatch(catalog.metal_units.LlmRopePagedKvParams, llm_graphs.LlmRopePagedKvParams);
    try expectParamsMatch(catalog.metal_units.LlmRopePositionsParams, llm_graphs.LlmRopePositionsParams);
    try expectParamsMatch(catalog.metal_units.LlmPagedGqaAttnParams, llm_graphs.LlmPagedGqaAttnParams);
    try expectParamsMatch(catalog.metal_units.LlmDenseGqaAttnParams, llm_graphs.LlmDenseGqaAttnParams);
    try expectParamsMatch(catalog.metal_units.LlmRmsNormResidualParams, llm_graphs.LlmRmsNormResidualParams);

    const pa_abi = comptime fusion.params.deriveRootAbiLayout(llm_graphs.graph_llm_paged_kv_append_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 5), pa_abi.buffers.len);
    try std.testing.expectEqualStrings("slot_mapping", pa_abi.buffers[0].name);
    try std.testing.expectEqualStrings("k_in", pa_abi.buffers[1].name);
    try std.testing.expectEqualStrings("v_in", pa_abi.buffers[2].name);
    try std.testing.expectEqualStrings("k_cache", pa_abi.buffers[3].name);
    try std.testing.expectEqualStrings("v_cache", pa_abi.buffers[4].name);
    try std.testing.expectEqual(@as(u8, 5), pa_abi.params_buffer_index);

    // Verify `backends.tsv` declares the remaining static unit (argmax_partials) with explicit math mode.
    var seen_argmax_partials = false;
    var rows = kg_common.backends_tsv.Iterator.init(kg_llm.BACKENDS_MANIFEST);
    while (try rows.next()) |row| {
        if (std.mem.eql(u8, row.rel_path, "kernels/qs_llm_argmax_partials.qk.hpp")) {
            seen_argmax_partials = true;
            try std.testing.expectEqualStrings("metal,cuda,hip,rdna4_hsa", row.backends_raw);
            try std.testing.expectEqual(kg_llm.UnitMathMode.precise, row.math_mode);
        }
    }
    try std.testing.expect(seen_argmax_partials);
    try std.testing.expectEqual(kg_llm.UnitMathMode.precise, kg_llm.ARGMAX_PARTIALS_MATH_MODE);

    // Single-owner header tracking (#1364).
    try std.testing.expectEqual(@as(usize, 2), kg_llm.ARGMAX_PARTIALS_HEADERS.len);
    try std.testing.expectEqualStrings("packages/quickgroup-common/include/qs_kernel.h", kg_llm.ARGMAX_PARTIALS_HEADERS[0].path);
    try std.testing.expectEqualStrings(kg_llm.llm_abi.HEADER_PATH, kg_llm.ARGMAX_PARTIALS_HEADERS[1].path);

    // Negative manifest checks: parser fails closed on malformed, unknown, duplicate, missing, or non-Metal mlx_safe rows.
    try std.testing.expectError(error.MalformedManifest, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.MalformedManifest, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tprecise\textra\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.UnknownMathMode, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tfast\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.NonMetalMlxSafe, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal,cuda\tmlx_safe\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(
        error.DuplicateManifestEntry,
        kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tprecise\nkernels/a.qk.hpp\tmetal\tprecise\n", "kernels/a.qk.hpp"),
    );
    try std.testing.expectError(error.MissingManifestEntry, kg_llm.lookupManifestMathMode("kernels/a.qk.hpp\tmetal\tprecise\n", "kernels/b.qk.hpp"));
}

test "quickgroup-llm: KGDAG MapCores fail closed on unconsumed index and store-chain slots" {
    const c = fusion.contract;
    const tree = fusion.tree;
    const vt_f32: c.ValueType = .{ .dtype = .float32 };
    const vt_u32: c.ValueType = .{ .dtype = .uint32 };
    const vt_i32: c.ValueType = .{ .dtype = .int32 };

    const base_m = llm_graphs.graph_llm_combine_bf16.single.map;
    const idx_node: tree.KernelNode = tree.KernelNode.init("neg_llm_src_idx", .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &.{.{ .m = 1, .n = 64, .k = 16 }},
        .type_pairs = &.{.{ .in = vt_u32, .out = vt_i32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "NegLlmSrcIdxHook",
        .cpp_header = "llm/llm_core.qkh.hpp",
    }, base_m.cpu_ref, base_m.impls, null, null);

    var m_src = base_m;
    m_src.index_slots.src_index = &idx_node;
    switch (tree.validateGraph(.{ .single = .{ .map = m_src } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule),
    }

    var m_dst = base_m;
    m_dst.index_slots.dst_index = &idx_node;
    switch (tree.validateGraph(.{ .single = .{ .map = m_dst } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule),
    }

    const pro_node: tree.KernelNode = tree.KernelNode.init("neg_llm_store_pro", .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = base_m.contract.supported_tiles,
        .type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "NegLlmStoreProHook",
        .cpp_header = "llm/llm_core.qkh.hpp",
    }, base_m.cpu_ref, base_m.impls, null, null);

    var store_with_pro = base_m.slots.store.*;
    store_with_pro.prologue = &pro_node;
    var m_pro = base_m;
    m_pro.slots.store = &store_with_pro;
    switch (tree.validateGraph(.{ .single = .{ .map = m_pro } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule),
    }

    // LlmPagedKvCopyCore consumes dst_index, but refuses unconsumed src_index.
    var kv_src = llm_graphs.graph_llm_paged_kv_append_bf16.single.map;
    kv_src.index_slots.src_index = &idx_node;
    switch (tree.validateGraph(.{ .single = .{ .map = kv_src } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule),
    }
}

test "quickgroup-llm: host CPU reference greedyArgmax (bf16 & f32, tie-breaking, negatives, multi-batch)" {
    // BF16: row 0 ties at index 3 and 7 -> lowest index (3) wins; row 1 all negative -> max is -0.25 at index 5.
    var logits_bf16: [2 * 8]u16 = undefined;
    for (&logits_bf16) |*v| v.* = qs.f32ToBf16(-2.0);
    logits_bf16[3] = qs.f32ToBf16(4.5);
    logits_bf16[7] = qs.f32ToBf16(4.5);
    logits_bf16[8 + 5] = qs.f32ToBf16(-0.25);

    var ids: [2]i32 = undefined;
    var vals: [2]f32 = undefined;
    try llm_ref.greedyArgmax(u16, &logits_bf16, &ids, &vals, 2, 8);
    try std.testing.expectEqual(@as(i32, 3), ids[0]);
    try std.testing.expectEqual(@as(f32, 4.5), vals[0]);
    try std.testing.expectEqual(@as(i32, 5), ids[1]);
    try std.testing.expectEqual(@as(f32, -0.25), vals[1]);

    // F32: distinct fine-grained float32 values with exact tie at indices 1 and 6.
    const logits_f32 = [_]f32{
        -10.0, 3.1415925, 3.1415920, -1.0, 0.0,  2.5,  3.1415925, 1.0,
        -5.0,  -4.0,      -3.0,      -2.0, -1.5, -6.0, -7.0,      -8.0,
    };
    try llm_ref.greedyArgmax(f32, &logits_f32, &ids, &vals, 2, 8);
    try std.testing.expectEqual(@as(i32, 1), ids[0]);
    try std.testing.expectEqual(@as(f32, 3.1415925), vals[0]);
    try std.testing.expectEqual(@as(i32, 4), ids[1]);
    try std.testing.expectEqual(@as(f32, -1.5), vals[1]);
}

test "quickgroup-llm: host CPU reference gdnStep updates [B, H, DV, DK] state and output" {
    const B: usize = 2;
    const H: usize = 2;
    const DK: usize = 4;
    const DV: usize = 3;

    var q: [B * H * DK]u16 = undefined;
    var k: [B * H * DK]u16 = undefined;
    var v: [B * H * DV]u16 = undefined;
    var state: [B * H * DV * DK]f32 = @splat(0.0);
    var out: [B * H * DV]u16 = undefined;

    for (&q) |*x| x.* = qs.f32ToBf16(1.0);
    for (&k) |*x| x.* = qs.f32ToBf16(0.5);
    for (&v, 0..) |*x, i| x.* = qs.f32ToBf16(@floatFromInt((i % DV) + 1));
    const decay = [_]f32{ 0.5, 0.25, 0.75, 1.0 };
    const beta = [_]f32{ 1.0, 0.5, 1.0, 0.25 };

    // Step 1 from zero state: pred = 0, delta = beta * v, s_new = 0.5 * delta, out = DK * s_new = 2 * beta * v.
    try llm_ref.gdnStep(&q, &k, &v, &decay, &beta, &state, &out, B, H, DK, DV);
    for (0..B * H) |bh| {
        for (0..DV) |dv| {
            const expected: f32 = 2.0 * beta[bh] * @as(f32, @floatFromInt(dv + 1));
            try std.testing.expectEqual(qs.f32ToBf16(expected), out[bh * DV + dv]);
        }
    }

    // Step 2 with updated V verifies in-place state decay and recurrence (`s_dec = 0.25`, `pred = 0.5`, `delta = 1.5`, `s_new = 1.0`).
    v[0] = qs.f32ToBf16(2.0);
    try llm_ref.gdnStep(&q, &k, &v, &decay, &beta, &state, &out, B, H, DK, DV);
    try std.testing.expectEqual(@as(f32, 1.0), state[0]);
    try std.testing.expectEqual(qs.f32ToBf16(4.0), out[0]);
}

test "quickgroup-llm: host CPU reference combine accumulates in route order" {
    const tokens: usize = 2;
    const routes: usize = 3;
    const width: usize = 5;

    var x: [tokens * routes * width]u16 = undefined;
    for (&x, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
    const weights = [_]f32{
        0.5, 0.25, 0.25,
        0.1, 0.6,  0.3,
    };
    var out: [tokens * width]u16 = undefined;
    try llm_ref.combine(&x, &weights, &out, tokens, routes, width);

    for (0..tokens) |t| {
        for (0..width) |c| {
            var acc: f32 = 0.0;
            for (0..routes) |r| {
                const route_idx = t * routes + r;
                acc = @mulAdd(f32, qs.bf16ToF32(x[route_idx * width + c]), weights[route_idx], acc);
            }
            try std.testing.expectEqual(qs.f32ToBf16(acc), out[t * width + c]);
        }
    }
}

test "quickgroup-llm: host CPU reference rmsNormResidual (weighted, unweighted, in-place)" {
    const M: usize = 2;
    const H: usize = 4;
    const x = [_]u16{
        qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0),
        qs.f32ToBf16(2.0), qs.f32ToBf16(0.0), qs.f32ToBf16(2.0), qs.f32ToBf16(0.0),
    };
    const res = [_]u16{
        qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0), qs.f32ToBf16(1.0),
        qs.f32ToBf16(0.0), qs.f32ToBf16(2.0), qs.f32ToBf16(0.0), qs.f32ToBf16(2.0),
    };
    const w = [_]u16{
        qs.f32ToBf16(2.0), qs.f32ToBf16(0.5), qs.f32ToBf16(1.0), qs.f32ToBf16(4.0),
    };
    var x_out: [M * H]u16 = undefined;
    var normed: [M * H]u16 = undefined;

    // Both rows sum to all-2.0 -> rms = 2.0, inv_rms = 0.5 -> normed[h] = 1.0 * w[h].
    try llm_ref.rmsNormResidual(&x, &res, &w, &x_out, &normed, M, H, 0.0);
    for (0..M) |m| {
        for (0..H) |h| {
            try std.testing.expectEqual(qs.f32ToBf16(2.0), x_out[m * H + h]);
            try std.testing.expectEqual(w[h], normed[m * H + h]);
        }
    }

    // Unweighted in-place (`x_out` aliases `x`).
    var x_ip = x;
    try llm_ref.rmsNormResidual(&x_ip, &res, null, &x_ip, &normed, M, H, 0.0);
    for (0..M * H) |i| {
        try std.testing.expectEqual(qs.f32ToBf16(2.0), x_ip[i]);
        try std.testing.expectEqual(qs.f32ToBf16(1.0), normed[i]);
    }
}

test "quickgroup-llm: host CPU reference gated (SwiGLU & GeGLU)" {
    const M: usize = 1;
    const I: usize = 3;
    // split [gate | up]: gate = [0.0, 2.0, -90.0], up = [1.0, 2.0, 3.0]
    const pair = [_]u16{
        qs.f32ToBf16(0.0), qs.f32ToBf16(2.0), qs.f32ToBf16(-90.0),
        qs.f32ToBf16(1.0), qs.f32ToBf16(2.0), qs.f32ToBf16(3.0),
    };
    var out_sw: [M * I]u16 = undefined;
    var out_ge: [M * I]u16 = undefined;
    try llm_ref.gated(&pair, &out_sw, M, I, .silu);
    try llm_ref.gated(&pair, &out_ge, M, I, .geglu);

    // g=0 -> 0; g=-90 -> -0.0 (Stock MLX: sigmoid(-90)=+0.0, (-90)*+0.0=-0.0); g=2 -> positive and finite.
    try std.testing.expectEqual(qs.f32ToBf16(0.0), out_sw[0]);
    try std.testing.expect(qs.bf16ToF32(out_sw[1]) > 3.0);
    try std.testing.expectEqual(@as(u16, 0x8000), out_sw[2]);
    try std.testing.expectEqual(qs.f32ToBf16(0.0), out_ge[0]);
    try std.testing.expect(qs.bf16ToF32(out_ge[1]) > 3.5);
    try std.testing.expectEqual(@as(f32, 0.0), qs.bf16ToF32(out_ge[2]));
}

test "quickgroup-llm: host CPU reference moeRouteTopK (softmax, sigmoid+bias, bf16 weights)" {
    const M: usize = 1;
    const E: usize = 6;
    const K: usize = 2;
    // Exact tie at indices 1 and 4 -> lowest index (1) wins first, then 4.
    const logits = [_]u16{
        qs.f32ToBf16(-1.0), qs.f32ToBf16(3.0), qs.f32ToBf16(0.5),
        qs.f32ToBf16(-2.0), qs.f32ToBf16(3.0), qs.f32ToBf16(1.0),
    };
    var ids: [M * K]i32 = undefined;
    var wf32: [M * K]f32 = undefined;
    var wbf16: [M * K]u16 = undefined;

    try llm_ref.moeRouteTopK(&logits, null, &ids, &wf32, M, E, .{
        .top_k = K,
        .use_sigmoid = false,
        .renorm = true,
        .route_scale = 1.0,
    });
    try std.testing.expectEqual(@as(i32, 1), ids[0]);
    try std.testing.expectEqual(@as(i32, 4), ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), wf32[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), wf32[1], 1e-5);

    // Sigmoid + bias promoting expert 2 to rank 0.
    const bias = [_]f32{ 0.0, 0.0, 5.0, 0.0, 0.0, 0.0 };
    try llm_ref.moeRouteTopK(&logits, &bias, &ids, &wf32, M, E, .{
        .top_k = K,
        .use_sigmoid = true,
        .renorm = true,
        .route_scale = 2.0,
    });
    try std.testing.expectEqual(@as(i32, 2), ids[0]);
    try std.testing.expectEqual(@as(i32, 1), ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), wf32[0] + wf32[1], 1e-5);

    try llm_ref.moeRouteTopKBf16Weights(&logits, null, &ids, &wbf16, M, E, .{
        .top_k = K,
        .use_sigmoid = false,
        .renorm = true,
        .route_scale = 1.0,
    });
    try std.testing.expectEqual(@as(i32, 1), ids[0]);
    try std.testing.expectEqual(@as(i32, 4), ids[1]);
    try std.testing.expectEqual(qs.f32ToBf16(0.5), wbf16[0]);
    try std.testing.expectEqual(qs.f32ToBf16(0.5), wbf16[1]);
}

test "quickgroup-llm: host CPU reference ropePagedKvAppend (partial RoPE, QK-norm, negative slot skip)" {
    const M: usize = 2;
    const HQ: usize = 2;
    const HKV: usize = 1;
    const D: usize = 8;
    const total_slots: usize = 4;
    const row_stride = (HQ + 2 * HKV) * D;

    var qkv: [M * row_stride]u16 = undefined;
    for (&qkv, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 5) + 1)) * 0.25);
    var qw: [D]u16 = undefined;
    var kw: [D]u16 = undefined;
    for (&qw) |*v| v.* = qs.f32ToBf16(1.0);
    for (&kw) |*v| v.* = qs.f32ToBf16(1.0);
    const positions = [_]i32{ 0, 3 };
    const slots = [_]i32{ 2, -1 }; // token 1 skips KV write

    var q_out: [M * HQ * D]u16 = @splat(0);
    var k_cache: [total_slots * HKV * D]u16 = @splat(qs.f32ToBf16(9.0));
    var v_cache: [total_slots * HKV * D]u16 = @splat(qs.f32ToBf16(9.0));

    try llm_ref.ropePagedKvAppend(
        &qkv,
        &qw,
        &kw,
        &positions,
        &slots,
        &q_out,
        &k_cache,
        &v_cache,
        M,
        total_slots,
        .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = 4, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 },
    );

    // Slot 2 V matches token 0's V verbatim; slot 0/1/3 remain untouched sentinel 9.0.
    const v0_off = (HQ + HKV) * D;
    try std.testing.expectEqualSlices(u16, qkv[v0_off .. v0_off + D], v_cache[2 * D .. 3 * D]);
    try std.testing.expectEqual(qs.f32ToBf16(9.0), k_cache[0]);
    try std.testing.expectEqual(qs.f32ToBf16(9.0), v_cache[3 * D]);
}

test "quickgroup-llm: host CPU reference pagedGqaAttention sanity (seq_len=0 zeroing and value range)" {
    const B: usize = 2;
    const SQ: usize = 2;
    const HQ: usize = 2;
    const HKV: usize = 1;
    const D: usize = 4;
    const page_size: usize = 2;
    const num_pages: usize = 3;
    const max_pages: usize = 2;

    var q: [B * SQ * HQ * D]u16 = undefined;
    for (&q, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 3) + 1)) * 0.25);
    var kc: [num_pages * page_size * HKV * D]u16 = undefined;
    var vc: [num_pages * page_size * HKV * D]u16 = undefined;
    for (&kc, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 5) + 1)) * 0.2);
    for (&vc, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 4) + 1)) * 0.5);
    const bt = [_]i32{ 2, 0, 1, -1 };
    const seq_lens = [_]i32{ 3, 0 }; // batch 1 has seq_len=0 -> zeroed output
    var out: [B * SQ * HQ * D]u16 = @splat(qs.f32ToBf16(9.0));

    try llm_ref.pagedGqaAttention(
        &q,
        &kc,
        &vc,
        &bt,
        &seq_lens,
        &out,
        B,
        SQ,
        HQ,
        HKV,
        D,
        num_pages,
        max_pages,
        .{ .page_size = page_size, .scale = 0.5, .is_causal = true, .window_size = 2, .softcap = 30.0 },
    );

    // Batch 1 (seq_len == 0) must be zeroed.
    const b1_off = SQ * HQ * D;
    for (out[b1_off..]) |v| try std.testing.expectEqual(qs.f32ToBf16(0.0), v);
    // Batch 0 outputs must be finite and within V range [0.5, 2.0].
    for (out[0..b1_off]) |v| {
        const fv = qs.bf16ToF32(v);
        try std.testing.expect(fv >= 0.45 and fv <= 2.05);
    }
}

/// Exact 256-thread TG reduction simulation mirroring `qs_llm_argmax_partials_f32`.
fn simulateArgmaxPartialsTg256(
    pval: []const f32,
    pid: []const u32,
    out_id: []u32,
    out_val: []f32,
    b: usize,
    n: usize,
) void {
    for (0..b) |bi| {
        const base = bi * n;
        var tg_ord: [256]u32 = undefined;
        var tg_id: [256]u32 = undefined;
        var tg_bits: [256]u32 = undefined;

        for (0..256) |tid| {
            if (tid < n) {
                var best_bits: u32 = @bitCast(pval[base + tid]);
                var best_ord: u32 = llm_ref.argmaxPartialsOrd(best_bits);
                var best_id: u32 = pid[base + tid];
                var i: usize = tid + 256;
                while (i < n) : (i += 256) {
                    const bits: u32 = @bitCast(pval[base + i]);
                    const ord: u32 = llm_ref.argmaxPartialsOrd(bits);
                    const id: u32 = pid[base + i];
                    if (llm_ref.argmaxPartialsBeats(ord, id, bits, best_ord, best_id, best_bits)) {
                        best_ord = ord;
                        best_id = id;
                        best_bits = bits;
                    }
                }
                tg_ord[tid] = best_ord;
                tg_id[tid] = best_id;
                tg_bits[tid] = best_bits;
            }
        }

        var stride: usize = 128;
        while (stride > 0) : (stride >>= 1) {
            for (0..stride) |tid| {
                if (tid + stride < n) {
                    const o_ord = tg_ord[tid + stride];
                    const o_id = tg_id[tid + stride];
                    const o_bits = tg_bits[tid + stride];
                    if (llm_ref.argmaxPartialsBeats(o_ord, o_id, o_bits, tg_ord[tid], tg_id[tid], tg_bits[tid])) {
                        tg_ord[tid] = o_ord;
                        tg_id[tid] = o_id;
                        tg_bits[tid] = o_bits;
                    }
                }
            }
        }

        out_id[bi] = tg_id[0];
        out_val[bi] = @bitCast(tg_bits[0]);
    }
}

/// Planted-wrong mutant #1: breaks value ties to highest `id` instead of lowest `id`.
fn plantedWrongArgmaxPartialsHighestId(
    pval: []const f32,
    pid: []const u32,
    out_id: []u32,
    out_val: []f32,
    b: usize,
    n: usize,
) void {
    for (0..b) |bi| {
        const base = bi * n;
        var best_bits: u32 = @bitCast(pval[base]);
        var best_ord: u32 = llm_ref.argmaxPartialsOrd(best_bits);
        var best_id: u32 = pid[base];
        for (1..n) |ni| {
            const bits: u32 = @bitCast(pval[base + ni]);
            const ord: u32 = llm_ref.argmaxPartialsOrd(bits);
            const id: u32 = pid[base + ni];
            if (ord > best_ord or (ord == best_ord and id > best_id)) {
                best_ord = ord;
                best_id = id;
                best_bits = bits;
            }
        }
        out_id[bi] = best_id;
        out_val[bi] = @bitCast(best_bits);
    }
}

/// Planted-wrong mutant #2: naive `val > best_val` makes a leading NaN sticky.
fn plantedWrongArgmaxPartialsNaiveNan(
    pval: []const f32,
    pid: []const u32,
    out_id: []u32,
    out_val: []f32,
    b: usize,
    n: usize,
) void {
    for (0..b) |bi| {
        const base = bi * n;
        var best_val: f32 = pval[base];
        var best_id: u32 = pid[base];
        for (1..n) |ni| {
            const v = pval[base + ni];
            const id = pid[base + ni];
            if (v > best_val or (v == best_val and id < best_id)) {
                best_val = v;
                best_id = id;
            }
        }
        out_id[bi] = best_id;
        out_val[bi] = best_val;
    }
}

test "quickgroup-llm: greedyArgmaxPartials total order (ties, -0/+0, NaN, +/-inf, subnormals, 0xffffffff id)" {
    const fbits = struct {
        fn f(bits: u32) f32 {
            return @bitCast(bits);
        }
        fn u(val: f32) u32 {
            return @bitCast(val);
        }
    };

    const pos_zero = fbits.f(0x0000_0000);
    const neg_zero = fbits.f(0x8000_0000);
    const pos_sub = fbits.f(0x0000_0001);
    const neg_sub = fbits.f(0x8000_0001);
    const pos_inf = fbits.f(0x7f80_0000);
    const neg_inf = fbits.f(0xff80_0000);
    const qnan_a = fbits.f(0x7fc0_0001);
    const qnan_b = fbits.f(0xffc0_0007);
    const snan = fbits.f(0x7f80_0001);

    // 1. Exact value tie with unsorted IDs (including 0xffffffff) -> lowest id wins.
    {
        const pv = [_]f32{ 3.5, 4.25, 4.25, 4.25, -1.0 };
        const pi = [_]u32{ 0, 0xffff_ffff, 42, 7, 1 };
        var oid: [1]u32 = undefined;
        var oval: [1]f32 = undefined;
        try llm_ref.greedyArgmaxPartials(&pv, &pi, &oid, &oval, 1, pv.len);
        try std.testing.expectEqual(@as(u32, 7), oid[0]);
        try std.testing.expectEqual(fbits.u(4.25), fbits.u(oval[0]));

        // Planted-wrong highest-id mutant MUST disagree on tie.
        var mid: [1]u32 = undefined;
        var mval: [1]f32 = undefined;
        plantedWrongArgmaxPartialsHighestId(&pv, &pi, &mid, &mval, 1, pv.len);
        try std.testing.expect(mid[0] != oid[0]);
    }

    // 2. -0.0 vs +0.0: equal value -> lowest id wins preserving its sign bits;
    //    duplicate id -> +0.0 (0x00000000) beats -0.0 (0x80000000) regardless of order.
    {
        const pv1 = [_]f32{ neg_zero, pos_zero, -1.0 };
        const pi1 = [_]u32{ 2, 5, 0 };
        var oid: [1]u32 = undefined;
        var oval: [1]f32 = undefined;
        try llm_ref.greedyArgmaxPartials(&pv1, &pi1, &oid, &oval, 1, pv1.len);
        try std.testing.expectEqual(@as(u32, 2), oid[0]);
        try std.testing.expectEqual(@as(u32, 0x8000_0000), fbits.u(oval[0]));

        const pv2 = [_]f32{ pos_zero, neg_zero, -1.0 };
        const pi2 = [_]u32{ 2, 5, 0 };
        try llm_ref.greedyArgmaxPartials(&pv2, &pi2, &oid, &oval, 1, pv2.len);
        try std.testing.expectEqual(@as(u32, 2), oid[0]);
        try std.testing.expectEqual(@as(u32, 0x0000_0000), fbits.u(oval[0]));

        // Duplicate id: (-0.0, 9) before (+0.0, 9) and (+0.0, 9) before (-0.0, 9) both pick +0.0.
        const pv3a = [_]f32{ neg_zero, pos_zero };
        const pv3b = [_]f32{ pos_zero, neg_zero };
        const pi3 = [_]u32{ 9, 9 };
        var oid_a: [1]u32 = undefined;
        var oval_a: [1]f32 = undefined;
        var oid_b: [1]u32 = undefined;
        var oval_b: [1]f32 = undefined;
        try llm_ref.greedyArgmaxPartials(&pv3a, &pi3, &oid_a, &oval_a, 1, 2);
        try llm_ref.greedyArgmaxPartials(&pv3b, &pi3, &oid_b, &oval_b, 1, 2);
        try std.testing.expectEqual(@as(u32, 9), oid_a[0]);
        try std.testing.expectEqual(@as(u32, 0x0000_0000), fbits.u(oval_a[0]));
        try std.testing.expectEqual(oid_a[0], oid_b[0]);
        try std.testing.expectEqual(fbits.u(oval_a[0]), fbits.u(oval_b[0]));
    }

    // 3. NaN loses to every non-NaN (including -inf and negative subnormals);
    //    all-NaN row breaks to lowest id (and lowest raw bits on duplicate id).
    {
        const pv = [_]f32{ qnan_a, neg_inf, snan, qnan_b };
        const pi = [_]u32{ 0, 0xffff_ffff, 1, 2 };
        var oid: [1]u32 = undefined;
        var oval: [1]f32 = undefined;
        try llm_ref.greedyArgmaxPartials(&pv, &pi, &oid, &oval, 1, pv.len);
        try std.testing.expectEqual(@as(u32, 0xffff_ffff), oid[0]);
        try std.testing.expectEqual(fbits.u(neg_inf), fbits.u(oval[0]));

        // Planted-wrong naive-NaN mutant keeps leading qnan_a at id=0 -> MUST disagree.
        var mid: [1]u32 = undefined;
        var mval: [1]f32 = undefined;
        plantedWrongArgmaxPartialsNaiveNan(&pv, &pi, &mid, &mval, 1, pv.len);
        try std.testing.expect(mid[0] != oid[0]);

        // All-NaN row -> lowest id wins, preserving exact NaN payload.
        const pv_all_nan = [_]f32{ qnan_b, snan, qnan_a };
        const pi_all_nan = [_]u32{ 10, 5, 5 };
        try llm_ref.greedyArgmaxPartials(&pv_all_nan, &pi_all_nan, &oid, &oval, 1, pv_all_nan.len);
        try std.testing.expectEqual(@as(u32, 5), oid[0]);
        try std.testing.expectEqual(fbits.u(snan), fbits.u(oval[0])); // 0x7f800001 < 0x7fc00001
    }

    // 4. +/-inf and subnormals ordering: +inf > +sub > +0.0 == -0.0 > -sub > -inf > NaN.
    {
        const pv_inf = [_]f32{ std.math.floatMax(f32), pos_inf, pos_inf, qnan_a };
        const pi_inf = [_]u32{ 0, 100, 3, 1 };
        var oid: [1]u32 = undefined;
        var oval: [1]f32 = undefined;
        try llm_ref.greedyArgmaxPartials(&pv_inf, &pi_inf, &oid, &oval, 1, pv_inf.len);
        try std.testing.expectEqual(@as(u32, 3), oid[0]);
        try std.testing.expectEqual(fbits.u(pos_inf), fbits.u(oval[0]));

        const pv_sub = [_]f32{ neg_inf, neg_sub, neg_zero, pos_zero, pos_sub };
        const pi_sub = [_]u32{ 0, 1, 2, 3, 4 };
        try llm_ref.greedyArgmaxPartials(&pv_sub, &pi_sub, &oid, &oval, 1, pv_sub.len);
        try std.testing.expectEqual(@as(u32, 4), oid[0]);
        try std.testing.expectEqual(fbits.u(pos_sub), fbits.u(oval[0]));

        const pv_neg_sub = [_]f32{ neg_inf, neg_sub, qnan_a };
        const pi_neg_sub = [_]u32{ 0, 77, 1 };
        try llm_ref.greedyArgmaxPartials(&pv_neg_sub, &pi_neg_sub, &oid, &oval, 1, pv_neg_sub.len);
        try std.testing.expectEqual(@as(u32, 77), oid[0]);
        try std.testing.expectEqual(fbits.u(neg_sub), fbits.u(oval[0]));
    }

    // 5. Parallel 256-thread TG halving tree matches serial reference bit-identically across
    //    N = 1, 2, 3, 31, 32, 33, 255, 256, 257, 515, 3157, multi-batch B = 3, and reversed rows.
    const sizes = [_]usize{ 1, 2, 3, 31, 32, 33, 255, 256, 257, 515, 3157 };
    const specials = [_]f32{
        qnan_a,   qnan_b,  snan, neg_inf, -1000.0, -1.25,   neg_sub, neg_zero,
        pos_zero, pos_sub, 1.25, 1.25,    1000.0,  pos_inf,
    };
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5153_4152_474d_4158);
    const rng = prng.random();

    for (sizes) |n| {
        const b: usize = 3;
        const pv = try alloc.alloc(f32, b * n);
        defer alloc.free(pv);
        const pi = try alloc.alloc(u32, b * n);
        defer alloc.free(pi);
        const pv_rev = try alloc.alloc(f32, b * n);
        defer alloc.free(pv_rev);
        const pi_rev = try alloc.alloc(u32, b * n);
        defer alloc.free(pi_rev);

        for (0..b) |bi| {
            for (0..n) |ni| {
                const idx = bi * n + ni;
                if (bi == 0) {
                    // Dense edge-case mix: NaN, +/-inf, +/-0, subnormals, ties, 0xffffffff IDs.
                    pv[idx] = specials[rng.intRangeLessThan(usize, 0, specials.len)];
                    pi[idx] = if (ni % 17 == 0) 0xffff_ffff else rng.intRangeLessThan(u32, 0, 16);
                } else if (bi == 1) {
                    // All-NaN row with random payloads and IDs.
                    pv[idx] = if (ni % 2 == 0) qnan_a else qnan_b;
                    pi[idx] = rng.int(u32);
                } else {
                    // Tied -0.0 / +0.0 row with random IDs.
                    pv[idx] = if (ni % 2 == 0) neg_zero else pos_zero;
                    pi[idx] = rng.intRangeLessThan(u32, 0, 32);
                }
            }
            for (0..n) |ni| {
                pv_rev[bi * n + ni] = pv[bi * n + (n - 1 - ni)];
                pi_rev[bi * n + ni] = pi[bi * n + (n - 1 - ni)];
            }
        }

        var ref_id: [3]u32 = undefined;
        var ref_val: [3]f32 = undefined;
        var rev_id: [3]u32 = undefined;
        var rev_val: [3]f32 = undefined;
        var tg_id: [3]u32 = undefined;
        var tg_val: [3]f32 = undefined;

        try llm_ref.greedyArgmaxPartials(pv, pi, &ref_id, &ref_val, b, n);
        try llm_ref.greedyArgmaxPartials(pv_rev, pi_rev, &rev_id, &rev_val, b, n);
        simulateArgmaxPartialsTg256(pv, pi, &tg_id, &tg_val, b, n);

        for (0..b) |bi| {
            try std.testing.expectEqual(ref_id[bi], rev_id[bi]);
            try std.testing.expectEqual(fbits.u(ref_val[bi]), fbits.u(rev_val[bi]));
            try std.testing.expectEqual(ref_id[bi], tg_id[bi]);
            try std.testing.expectEqual(fbits.u(ref_val[bi]), fbits.u(tg_val[bi]));
        }
    }

    // 6. Error-path validation: N == 0, short slices, B * N overflow, and B == 0 no-op.
    var oid_s: [1]u32 = undefined;
    var oval_s: [1]f32 = undefined;
    const one_v = [_]f32{1.0};
    const one_i = [_]u32{0};
    try std.testing.expectError(error.InvalidShape, llm_ref.greedyArgmaxPartials(&one_v, &one_i, &oid_s, &oval_s, 1, 0));
    try std.testing.expectError(error.InvalidShape, llm_ref.greedyArgmaxPartials(&one_v, &one_i, &oid_s, &oval_s, 1, 2));
    try std.testing.expectError(error.InvalidShape, llm_ref.greedyArgmaxPartials(&one_v, &one_i, &.{}, &oval_s, 1, 1));
    try std.testing.expectError(error.InvalidShape, llm_ref.greedyArgmaxPartials(&one_v, &one_i, &oid_s, &.{}, 1, 1));
    try std.testing.expectError(error.InvalidShape, llm_ref.greedyArgmaxPartials(&one_v, &one_i, &oid_s, &oval_s, std.math.maxInt(usize), 2));
    try llm_ref.greedyArgmaxPartials(&.{}, &.{}, &.{}, &.{}, 0, 1);
}
