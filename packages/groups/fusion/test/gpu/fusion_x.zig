//! quickgroup-fusion X1-X5 and X8-X16 Metal parity.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const llm = @import("quickgroup_llm_host").llm;
const llm_ref = @import("qs_test_support").llm_ref;
const test_operands = @import("qs_test_support").test_operands;

fn rneClampI8(x: f32) i8 {
    const lower = @floor(x);
    const frac = x - lower;
    const base_i: i32 = @intFromFloat(lower);
    const rne_i: i32 = if (frac > 0.5 or (frac == 0.5 and (@mod(base_i, 2) != 0))) base_i + 1 else base_i;
    return @intCast(std.math.clamp(rne_i, -127, 127));
}

fn greedyArgmaxRowRef(row: []const u16) struct { id: i32, val: f32 } {
    var ids: [1]i32 = undefined;
    var vals: [1]f32 = undefined;
    llm_ref.greedyArgmax(u16, row, &ids, &vals, 1, row.len) catch unreachable;
    return .{ .id = ids[0], .val = vals[0] };
}

test "fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. X1: Declared SplitMix64 sign (`(blk % blocks_per_row) * 256 + k_idx`) + single-owner FWHT-256
    // + served absmax scale (`inv = 1/sv`, qNaN on non-finite) + RNE int8 store.
    // Directly verifies host `applyX1SplitmixBlockSign` (via `runComposedCpuRef`) vs device parity across 3-block rows.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6101 });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .n_rows = 2, .blocks_per_row = 3, .blk_len = 256, .ONE = 1 }, .{ .one = &.{.ONE} });
        const n_rows: usize = @intCast(d.n_rows);
        const blocks_per_row: usize = @intCast(d.blocks_per_row);
        const row_stride: usize = blocks_per_row * 256;
        const n_blocks: usize = n_rows * blocks_per_row;
        const n: usize = n_blocks * 256;
        const floor_s: f32 = 1e-6;

        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x1_fwht256_quant_i8_metal_fn,
            .msl_source = fusion_gen.x1_fwht256_quant_i8_metal_msl,
            .math_mode = fusion_gen.x1_fwht256_quant_i8_metal_math_mode,
        });

        var rng = test_operands.Rng.init(0x5d9a_6102);
        const x_host = try std.testing.allocator.alloc(u16, n);
        defer std.testing.allocator.free(x_host);
        const ref_f32 = try std.testing.allocator.alloc(f32, n);
        defer std.testing.allocator.free(ref_f32);
        for (0..row_stride) |c_idx| {
            const bf = qs.f32ToBf16(rng.nextUnitF32() * 4.0);
            // Row 0 and Row 1 share identical input values so column-within-row modulo sign indexing
            // (`(blk % blocks_per_row) * 256 + k_idx`) must produce 0-ULP bit-identical rows.
            x_host[c_idx] = bf;
            x_host[row_stride + c_idx] = bf;
            ref_f32[c_idx] = qs.bf16ToF32(bf);
            ref_f32[row_stride + c_idx] = qs.bf16ToF32(bf);
        }

        var ref_ctx: kg_fusion.tree.CpuRefContext = .{
            .trace = null,
            .allocator = null,
            .values = ref_f32,
            .aux = &.{},
            .weights = &.{},
            .rows = n_rows,
            .cols = row_stride,
            .math_order = .fast_lossless,
        };
        try kg_fusion.tree.runComposedCpuRef(g.graph_x1_fwht256_quant_i8, &ref_ctx);

        const x_op = try case.input("x_in", .bfloat16, &.{@intCast(n)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_host },
        });
        const s_op = try case.output("out_scales", .float32, &.{@intCast(n_blocks)}, .{ .layout = .packed_no_contract });
        const o_op = try case.output("out_q", .int8, &.{@intCast(n)}, .{ .layout = .packed_no_contract });

        // Non-finite 1-block dispatch: one +Inf (0x7F80) must emit qNaN scale (`0x7FC0_0000`).
        var x_nan_host: [256]u16 = @splat(qs.f32ToBf16(1.0));
        x_nan_host[137] = 0x7F80;
        const x_nan_op = try case.input("x_nan", .bfloat16, &.{256}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &x_nan_host },
        });
        const s_nan_op = try case.output("s_nan", .float32, &.{d.ONE}, .{ .layout = .packed_no_contract });
        // `o_nan` is a scratch operand: Metal `clamp(rint(NaN), -127, 127)` is hardware-unspecified for NaN,
        // so only `s_nan` (canonical qNaN `0x7FC0_0000`) and `o_nan`'s `0xA5` pad bytes (checked by `case.finish()`) are contracted.
        const o_nan_op = try case.scratch("o_nan", .int8, &.{256}, .{ .layout = .packed_no_contract });

        const p: g.X1Fwht256QuantI8Params = .{
            .total_elems = @intCast(n),
            .floor_s = floor_s,
            .blocks_per_row = @intCast(blocks_per_row),
        };
        const p_nan: g.X1Fwht256QuantI8Params = .{
            .total_elems = 256,
            .floor_s = floor_s,
            .blocks_per_row = 1,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(s_op.tensor, 0);
        try enc.setTensorReadOnly(x_op.tensor, 1);
        try enc.setTensor(o_op.tensor, 2);
        try enc.setValue(g.X1Fwht256QuantI8Params, &p, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(n_blocks), 1, 1 }, .{ 32, 1, 1 });

        try enc.setTensor(s_nan_op.tensor, 0);
        try enc.setTensorReadOnly(x_nan_op.tensor, 1);
        try enc.setTensor(o_nan_op.tensor, 2);
        try enc.setValue(g.X1Fwht256QuantI8Params, &p_nan, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want_s = try std.testing.allocator.alloc(f32, n_blocks);
        defer std.testing.allocator.free(want_s);
        const want_q = try std.testing.allocator.alloc(i8, n);
        defer std.testing.allocator.free(want_q);
        for (0..n_blocks) |b| {
            var amax: f32 = 0.0;
            for (0..256) |j| amax = @max(amax, @abs(ref_f32[b * 256 + j]));
            const sv: f32 = @max(amax / 127.0, floor_s);
            const inv: f32 = 1.0 / sv;
            want_s[b] = sv;
            for (0..256) |j| {
                want_q[b * 256 + j] = rneClampI8(ref_f32[b * 256 + j] * inv);
            }
        }
        try s_op.expectEqual(f32, want_s);
        try o_op.expectEqual(i8, want_q);
        // Row 1 (blocks 3..5) must be bit-identical to Row 0 (blocks 0..2).
        const got_o = try o_op.logical(i8);
        const got_s = try s_op.logical(f32);
        try std.testing.expectEqualSlices(i8, got_o[0..row_stride], got_o[row_stride .. 2 * row_stride]);
        for (0..blocks_per_row) |bi| {
            try std.testing.expectEqual(@as(u32, @bitCast(got_s[bi])), @as(u32, @bitCast(got_s[blocks_per_row + bi])));
        }
        // Non-finite block produces canonical qNaN scale (`0x7FC0_0000`); `o_nan` is a `.scratch` operand
        // whose `0xA5` pad bytes are verified intact by `case.finish()` (int8 payload is unspecified for NaN).
        const qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
        try s_nan_op.expectEqual(f32, &.{qnan});
        try case.finish();
    }

    // 2. X2: O(row_len) 256-thread (8x32) warp-tree RMSNorm prepass on wide rows (4 rows x 2048 cols).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6201 });
        defer case.deinit();

        const d = try case.dims(.{ .rows = 4, .row_len = 2048 });
        const rows: usize = @intCast(d.rows);
        const row_len: usize = @intCast(d.row_len);
        const eps: f32 = 1e-6;
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x2_row_prepass_rmsnorm_metal_fn,
            .msl_source = fusion_gen.x2_row_prepass_rmsnorm_metal_msl,
            .math_mode = fusion_gen.x2_row_prepass_rmsnorm_metal_math_mode,
        });

        const x_op = try case.input("x_in", .bfloat16, &.{ d.rows, d.row_len }, .{ .layout = .packed_no_contract });
        const w_op = try case.input("w_in", .bfloat16, &.{d.row_len}, .{ .layout = .packed_no_contract });
        const o_op = try case.output("out", .bfloat16, &.{ d.rows, d.row_len }, .{ .layout = .packed_no_contract });

        const p: g.X2RowPrepassRmsNormParams = .{ .num_rows = @intCast(rows), .row_len = @intCast(row_len), .rms_eps = eps };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(x_op.tensor, 0);
        try enc.setTensorReadOnly(w_op.tensor, 1);
        try enc.setTensor(o_op.tensor, 2);
        try enc.setValue(g.X2RowPrepassRmsNormParams, &p, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // Exact 8x32 XOR-butterfly tree reduction reference matching GPU threadgroup order.
        const x_h = try x_op.logical(u16);
        const w_h = try w_op.logical(u16);
        const want = try std.testing.allocator.alloc(u16, rows * row_len);
        defer std.testing.allocator.free(want);
        for (0..rows) |r| {
            var lane_ss: [256]f32 = @splat(0.0);
            for (0..256) |tid| {
                var s: f32 = 0.0;
                var c: usize = tid;
                while (c < row_len) : (c += 256) {
                    const xv = qs.bf16ToF32(x_h[r * row_len + c]);
                    s += xv * xv;
                }
                lane_ss[tid] = s;
            }
            var warp_ss: [8]f32 = undefined;
            for (0..8) |sg| {
                var wv: [32]f32 = undefined;
                for (0..32) |l| wv[l] = lane_ss[sg * 32 + l];
                for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
                    var nxt: [32]f32 = undefined;
                    for (0..32) |l| nxt[l] = wv[l] + wv[l ^ mask];
                    wv = nxt;
                }
                warp_ss[sg] = wv[0];
            }
            var top: [32]f32 = @splat(0.0);
            for (0..8) |sg| top[sg] = warp_ss[sg];
            for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
                var nxt: [32]f32 = undefined;
                for (0..32) |l| nxt[l] = top[l] + top[l ^ mask];
                top = nxt;
            }
            const inv_rms: f32 = 1.0 / @sqrt(top[0] / @as(f32, @floatFromInt(row_len)) + eps);
            for (0..row_len) |c| {
                want[r * row_len + c] = qs.f32ToBf16((qs.bf16ToF32(x_h[r * row_len + c]) * inv_rms) * qs.bf16ToF32(w_h[c]));
            }
        }
        try o_op.expectEqual(u16, want);
        try case.finish();
    }

    // 3. X3 part 1: Multi-output TeeStore writes both `out_primary` and `out_secondary` bit-exact.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6301 });
        defer case.deinit();

        const d = try case.dims(.{ .N = 64 });
        const n: usize = @intCast(d.N);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x3_tee_store_metal_fn,
            .msl_source = fusion_gen.x3_tee_store_metal_msl,
            .math_mode = fusion_gen.x3_tee_store_metal_math_mode,
        });
        const x_op = try case.input("x_in", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
        const o1_op = try case.output("out_primary", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
        const o2_op = try case.output("out_secondary", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
        const p: g.X3TeeStoreParams = .{ .total_elems = @intCast(n), .scale = 1.5 };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(x_op.tensor, 0);
        try enc.setTensor(o1_op.tensor, 1);
        try enc.setTensor(o2_op.tensor, 2);
        try enc.setValue(g.X3TeeStoreParams, &p, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const x_h = try x_op.logical(u16);
        const want = try std.testing.allocator.alloc(u16, n);
        defer std.testing.allocator.free(want);
        for (0..n) |i| want[i] = qs.f32ToBf16(qs.bf16ToF32(x_h[i]) * 1.5);
        try o1_op.expectEqual(u16, want);
        try o2_op.expectEqual(u16, want);
        try o2_op.expectSameAs(u16, o1_op);
        try case.finish();
    }

    // 4. X3 part 2: Horizontal sibling fusion — 1 launch, 2 disjoint runtime-partitioned TG branches sharing `x_in`.
    // Exercises sub-TG (n=1, 63), single-TG (n=64), partial multi-TG (n=65), and multi-TG (n=128) with sentinel prefill.
    {
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x3_horizontal_sibling_metal_fn,
            .msl_source = fusion_gen.x3_horizontal_sibling_metal_msl,
            .math_mode = fusion_gen.x3_horizontal_sibling_metal_math_mode,
        });
        const sentinel: u16 = qs.f32ToBf16(123.0);
        for ([_]usize{ 1, 63, 64, 65, 128 }, 0..) |n, idx| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6310 + @as(u64, idx) });
            defer case.deinit();

            const dn = if (n == 1)
                (try case.dimsAllow(.{ .N = 1 }, .{ .one = &.{.N} })).N
            else
                (try case.dims(.{ .N = @as(i32, @intCast(n)) })).N;
            const sent_init = try std.testing.allocator.alloc(u16, n);
            defer std.testing.allocator.free(sent_init);
            @memset(sent_init, sentinel);

            const x_op = try case.input("x_in", .bfloat16, &.{dn}, .{ .layout = .packed_no_contract });
            const o_sc = try case.inout("out_scaled", .bfloat16, &.{dn}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = sent_init },
            });
            const o_p1 = try case.inout("out_p1", .bfloat16, &.{dn}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = sent_init },
            });
            const o_p2 = try case.inout("out_p2", .bfloat16, &.{dn}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = sent_init },
            });

            const p: g.X3HorizontalSiblingParams = .{ .total_elems = @intCast(n), .scale = 2.0 };
            const grid_x = g.x3HorizontalSiblingGridX(@intCast(n), 64);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(x_op.tensor, 0);
            try enc.setTensor(o_sc.tensor, 1);
            try enc.setTensor(o_p1.tensor, 2);
            try enc.setTensor(o_p2.tensor, 3);
            try enc.setValue(g.X3HorizontalSiblingParams, &p, 4);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ grid_x, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const x_h = try x_op.logical(u16);
            const want_sc = try std.testing.allocator.alloc(u16, n);
            defer std.testing.allocator.free(want_sc);
            for (0..n) |i| want_sc[i] = qs.f32ToBf16(qs.bf16ToF32(x_h[i]) * 2.0);
            try o_sc.expectEqual(u16, want_sc);
            try o_p1.expectEqual(u16, x_h);
            try o_p2.expectEqual(u16, x_h);
            try case.finish();
        }
    }

    // 5. X4: Bounds-checked IndexedGather + IndexedScatter (in-bounds permutation + exact boundary == table_len + negative OOB safety).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6401 });
        defer case.deinit();

        const d = try case.dims(.{ .N = 64 });
        const n: usize = @intCast(d.N);
        const sentinel: u16 = qs.f32ToBf16(99.0);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x4_indexed_gather_scatter_metal_fn,
            .msl_source = fusion_gen.x4_indexed_gather_scatter_metal_msl,
            .math_mode = fusion_gen.x4_indexed_gather_scatter_metal_math_mode,
        });

        // Case pads provide deterministic non-zero sentinels past `n` in both `src` and `dst`,
        // catching off-by-one `<=` gather reads and OOB scatter writes automatically.
        const src_op = try case.input("src", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
        var gidx_lit: [64]i32 = undefined;
        var sidx_lit: [64]i32 = undefined;
        var dst_init: [64]u16 = @splat(sentinel);
        for (0..n) |i| {
            gidx_lit[i] = @intCast((i * 7 + 3) % n);
            sidx_lit[i] = @intCast(n - 1 - i);
        }
        // Inject exact boundary (== table_len) & negative OOB cases:
        sidx_lit[63] = -1; // dst[0] stays sentinel
        sidx_lit[62] = @intCast(n); // dst[1] and trailing pad stay sentinel
        gidx_lit[0] = -5; // dst[63] becomes 0.0
        gidx_lit[1] = @intCast(n); // dst[62] becomes 0.0 (not src pad)

        const gidx_op = try case.input("gidx", .int32, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &gidx_lit },
        });
        const sidx_op = try case.input("sidx", .int32, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &sidx_lit },
        });
        const dst_op = try case.inout("dst", .bfloat16, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &dst_init },
        });

        const p: g.X4IndexedGatherScatterParams = .{
            .total_elems = @intCast(n),
            .src_table_len = @intCast(n),
            .dst_table_len = @intCast(n),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(src_op.tensor, 0);
        try enc.setTensorReadOnly(gidx_op.tensor, 1);
        try enc.setTensorReadOnly(sidx_op.tensor, 2);
        try enc.setTensor(dst_op.tensor, 3);
        try enc.setValue(g.X4IndexedGatherScatterParams, &p, 4);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const src_h = try src_op.logical(u16);
        var want_dst: [64]u16 = @splat(sentinel);
        want_dst[63] = qs.f32ToBf16(0.0);
        want_dst[62] = qs.f32ToBf16(0.0);
        for (2..62) |i| {
            want_dst[@intCast(sidx_lit[i])] = src_h[@intCast(gidx_lit[i])];
        }
        try dst_op.expectEqual(u16, &want_dst);
        try case.finish();
    }

    // 6. X5: GroupedWeightedCombineBf16 — 0-ULP bit-exact vs CPU FMA AND live production `ext.llm.combine`.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6501 });
        defer case.deinit();

        const d = try case.dims(.{ .rows = 4, .k_groups = 8, .hidden = 256 });
        const rows: usize = @intCast(d.rows);
        const k_groups: usize = @intCast(d.k_groups);
        const hidden: usize = @intCast(d.hidden);
        const total_out: usize = rows * hidden;
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x5_grouped_combine_metal_fn,
            .msl_source = fusion_gen.x5_grouped_combine_metal_msl,
            .math_mode = fusion_gen.x5_grouped_combine_metal_math_mode,
        });

        const gin_op = try case.input("gin", .bfloat16, &.{ d.rows, d.k_groups, d.hidden }, .{ .layout = .packed_no_contract });
        const gw_op = try case.input("gw", .float32, &.{ d.rows, d.k_groups }, .{ .layout = .packed_no_contract });
        const out_op = try case.output("out", .bfloat16, &.{ d.rows, d.hidden }, .{ .layout = .packed_no_contract });
        const prod_op = try case.output("prod_out", .bfloat16, &.{ d.rows, d.hidden }, .{ .layout = .packed_no_contract });

        const p: g.X5GroupedCombineParams = .{
            .num_rows = @intCast(rows),
            .hidden_dim = @intCast(hidden),
            .num_groups = @intCast(k_groups),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(gin_op.tensor, 0);
        try enc.setTensorReadOnly(gw_op.tensor, 1);
        try enc.setTensor(out_op.tensor, 2);
        try enc.setValue(g.X5GroupedCombineParams, &p, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast((total_out + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
        try llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc, gin_op.tensor, gw_op.tensor, prod_op.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        const gin_h = try gin_op.logical(u16);
        const gw_h = try gw_op.logical(f32);
        const want = try std.testing.allocator.alloc(u16, total_out);
        defer std.testing.allocator.free(want);
        for (0..rows) |r| {
            for (0..hidden) |c| {
                var acc: f32 = 0.0;
                for (0..k_groups) |gr| {
                    acc = @mulAdd(f32, qs.bf16ToF32(gin_h[(r * k_groups + gr) * hidden + c]), gw_h[r * k_groups + gr], acc);
                }
                want[r * hidden + c] = qs.f32ToBf16(acc);
            }
        }
        try out_op.expectEqual(u16, want);
        try prod_op.expectEqual(u16, want);
        try out_op.expectSameAs(u16, prod_op);

        // Empty-shape safety: hidden_dim == 0 and num_rows == 0 must early-return without touching output.
        const empty_sentinel: u16 = qs.f32ToBf16(-77.0);
        const sent_buf = try std.testing.allocator.alloc(u16, total_out);
        defer std.testing.allocator.free(sent_buf);
        @memset(sent_buf, empty_sentinel);
        for ([_]g.X5GroupedCombineParams{
            .{ .num_rows = @intCast(rows), .hidden_dim = 0, .num_groups = @intCast(k_groups) },
            .{ .num_rows = 0, .hidden_dim = 16, .num_groups = @intCast(k_groups) },
        }) |empty_p| {
            const empty_out = try case.inout("empty_out", .bfloat16, &.{ d.rows, d.hidden }, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u16 = sent_buf },
            });
            var cb_e = try ctx.beginCommandBuffer(true);
            var enc_e = try cb_e.beginCompute();
            try enc_e.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc_e.setTensorReadOnly(gin_op.tensor, 0);
            try enc_e.setTensorReadOnly(gw_op.tensor, 1);
            try enc_e.setTensor(empty_out.tensor, 2);
            try enc_e.setValue(g.X5GroupedCombineParams, &empty_p, 3);
            try enc_e.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc_e.end();
            _ = try cb_e.commitAndWait();
            try empty_out.expectEqual(u16, sent_buf);
        }
        try case.finish();
    }
}

test "fusion X8-X16: Metal GPU parity for RouteHistogram, FixedPointScatter, MaskedSoftmax, CausalConv, DualLoader, Argmax, BoundedTopK, Int8PerChannel" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // X8: O(N) atomic per-expert route histogram (8 experts, 18 routes incl. negative & OOB route IDs).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6801 });
        defer case.deinit();

        const d = try case.dims(.{ .n_experts = 8, .n_routes = 18 });
        const n_experts: usize = @intCast(d.n_experts);
        const n_routes: usize = @intCast(d.n_routes);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x8_route_histogram_metal_fn,
            .msl_source = fusion_gen.x8_route_histogram_metal_msl,
            .math_mode = fusion_gen.x8_route_histogram_metal_math_mode,
        });
        const sample = [_]i32{ -1, 0, 2, 2, 5, 0, 7, 2, 1, 5, 5, 5, 3, 0, 6, 2, 7, 8 };
        const zero_counts: [8]u32 = @splat(0);
        const routes_op = try case.input("routes", .int32, &.{d.n_routes}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &sample },
        });
        const counts_op = try case.inout("counts", .uint32, &.{d.n_experts}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &zero_counts },
        });

        const p: g.X8RouteHistogramParams = .{ .total_elems = @intCast(n_routes), .num_experts = @intCast(n_experts) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(routes_op.tensor, 0);
        try enc.setTensor(counts_op.tensor, 1);
        try enc.setValue(g.X8RouteHistogramParams, &p, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want = [_]u32{ 3, 1, 4, 1, 0, 4, 1, 2 };
        try counts_op.expectEqual(u32, &want);
        try case.finish();
    }

    // X9: Served DET_I32_MODE == 2 Q31.22 fixed-point atomic scatter (RNE vs trunc/half-up in separate buckets,
    // |v|>=32 hi/lo split, +inf clamp, per-row dst_row_ovf bitmask, OOB guard).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6901 });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .N = 10, .n_out = 4, .buckets = 8, .ONE = 1 }, .{ .one = &.{.ONE} });
        const n: usize = @intCast(d.N);
        const n_out: usize = @intCast(d.n_out);
        const buckets: usize = @intCast(d.buckets);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x9_fixed_point_scatter_metal_fn,
            .msl_source = fusion_gen.x9_fixed_point_scatter_metal_msl,
            .math_mode = fusion_gen.x9_fixed_point_scatter_metal_math_mode,
        });

        const x_lit = [_]u16{
            qs.f32ToBf16(5.0), // OOB (-1)
            qs.f32ToBf16(6.0), // OOB (buckets)
            qs.f32ToBf16(0.375), // bucket 1
            qs.f32ToBf16(-1.125), // bucket 1
            0x3400, // 2^-23 -> *2^22 = 0.5 -> rint = 0
            0x3440, // 1.5*2^-23 -> *2^22 = 0.75 -> rint = 1
            0x34C0, // 1.5*2^-22 -> *2^22 = 1.5 -> rint = 2
            qs.f32ToBf16(65.5), // bucket 5 hi=+2, lo=+1.5*2^22
            qs.f32ToBf16(-100.0), // bucket 5 hi=-3, lo=-4.0*2^22
            0x7F80, // +inf -> clamped hi=67108864, lo=0
        };
        const idx_lit = [_]i32{ -1, @intCast(buckets), 1, 1, 2, 3, 4, 5, 5, 6 };
        var acc_init: [8]u32 = @splat(0);
        acc_init[0] = 777;
        const hi_init: [8]u32 = @splat(0);
        const z1 = [_]u32{0};

        const x_op = try case.input("x_in", .bfloat16, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &x_lit },
        });
        const idx_op = try case.input("idx", .int32, &.{d.N}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_i32 = &idx_lit },
        });
        const acc_op = try case.inout("acc", .uint32, &.{d.buckets}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &acc_init },
        });
        const hi_op = try case.inout("hi", .uint32, &.{d.buckets}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &hi_init },
        });
        const ovf_op = try case.inout("ovf", .uint32, &.{d.ONE}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &z1 },
        });
        const row_ovf_op = try case.inout("row_ovf", .uint32, &.{d.ONE}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &z1 },
        });

        const p: g.X9FixedPointScatterParams = .{
            .total_elems = @intCast(n),
            .dst_table_len = @intCast(buckets),
            .n_out = @intCast(n_out),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(x_op.tensor, 0);
        try enc.setTensorReadOnly(idx_op.tensor, 1);
        try enc.setTensor(acc_op.tensor, 2);
        try enc.setTensor(hi_op.tensor, 3);
        try enc.setTensor(ovf_op.tensor, 4);
        try enc.setTensor(row_ovf_op.tensor, 5);
        try enc.setValue(g.X9FixedPointScatterParams, &p, 6);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want_acc = [_]u32{
            777,
            @bitCast(@as(i32, -3145728)),
            0,
            1,
            2,
            @bitCast(@as(i32, -10485760)),
            0,
            0,
        };
        const want_hi = [_]u32{
            0,
            0,
            0,
            0,
            0,
            @bitCast(@as(i32, -1)),
            @bitCast(@as(i32, 67108864)),
            0,
        };
        try acc_op.expectEqual(u32, &want_acc);
        try hi_op.expectEqual(u32, &want_hi);
        try ovf_op.expectEqual(u32, &.{1});
        try row_ovf_op.expectEqual(u32, &.{0b10});
        try case.finish();
    }

    // X11: 2-D MaskedRowSoftmaxCore with TreeWindowMaskHook at width=2048 (multi-stride > 256 exposes smem races):
    // finite sub-case: row 0 partial mask, row 1 all active, row 2 fully masked -> exact 0.0f;
    // NaN sub-case: unmasked NaN propagates to the row output.
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6B01 });
        defer case.deinit();

        const d = try case.dims(.{ .rows_fin = 3, .rows_nan = 2, .width = 2048 });
        const rows_fin: usize = @intCast(d.rows_fin);
        const rows_nan: usize = @intCast(d.rows_nan);
        const width: usize = @intCast(d.width);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x11_tree_window_mask_metal_fn,
            .msl_source = fusion_gen.x11_tree_window_mask_metal_msl,
            .math_mode = fusion_gen.x11_tree_window_mask_metal_math_mode,
        });

        var rng = test_operands.Rng.init(0x5d9a_6B02);
        const x_fin_host = try std.testing.allocator.alloc(u16, rows_fin * width);
        defer std.testing.allocator.free(x_fin_host);
        const m_fin_host = try std.testing.allocator.alloc(u8, rows_fin * width);
        defer std.testing.allocator.free(m_fin_host);
        for (0..rows_fin) |r| {
            for (0..width) |c| {
                // Keep logits in [-4, 4] across 2048 cols so softmax weights stay well-conditioned in bf16.
                x_fin_host[r * width + c] = qs.f32ToBf16(rng.nextUnitF32() * 4.0);
                m_fin_host[r * width + c] = switch (r) {
                    0 => if ((c % 3) == 0) 1 else 0,
                    1 => 1,
                    else => 0,
                };
            }
        }
        const x_nan_host = try std.testing.allocator.alloc(u16, rows_nan * width);
        defer std.testing.allocator.free(x_nan_host);
        const m_nan_host = try std.testing.allocator.alloc(u8, rows_nan * width);
        defer std.testing.allocator.free(m_nan_host);
        for (0..rows_nan * width) |i| {
            x_nan_host[i] = qs.f32ToBf16(rng.nextUnitF32() * 2.0);
            m_nan_host[i] = 1;
        }
        x_nan_host[0 * width + 777] = 0x7FC0;
        x_nan_host[1 * width + 13] = 0x7FC0;

        const x_fin = try case.input("x_fin", .bfloat16, &.{ d.rows_fin, d.width }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_fin_host },
        });
        const m_fin = try case.input("m_fin", .uint8, &.{ d.rows_fin, d.width }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = m_fin_host },
        });
        const o_fin = try case.output("o_fin", .bfloat16, &.{ d.rows_fin, d.width }, .{ .layout = .packed_no_contract });

        const x_nan = try case.input("x_nan", .bfloat16, &.{ d.rows_nan, d.width }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_nan_host },
        });
        const m_nan = try case.input("m_nan", .uint8, &.{ d.rows_nan, d.width }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u8 = m_nan_host },
        });
        const o_nan = try case.output("o_nan", .bfloat16, &.{ d.rows_nan, d.width }, .{ .layout = .packed_no_contract });

        const p_fin: g.X11TreeWindowMaskParams = .{ .num_rows = @intCast(rows_fin), .row_width = @intCast(width) };
        const p_nan: g.X11TreeWindowMaskParams = .{ .num_rows = @intCast(rows_nan), .row_width = @intCast(width) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(x_fin.tensor, 0);
        try enc.setTensorReadOnly(m_fin.tensor, 1);
        try enc.setTensor(o_fin.tensor, 2);
        try enc.setValue(g.X11TreeWindowMaskParams, &p_fin, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(rows_fin), 1, 1 }, .{ 256, 1, 1 });

        try enc.setTensorReadOnly(x_nan.tensor, 0);
        try enc.setTensorReadOnly(m_nan.tensor, 1);
        try enc.setTensor(o_nan.tensor, 2);
        try enc.setValue(g.X11TreeWindowMaskParams, &p_nan, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(rows_nan), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want_fin = try std.testing.allocator.alloc(u16, rows_fin * width);
        defer std.testing.allocator.free(want_fin);
        const floors_fin = try std.testing.allocator.alloc(f32, rows_fin * width);
        defer std.testing.allocator.free(floors_fin);
        for (0..rows_fin) |r| {
            var row_max: f64 = -std.math.inf(f64);
            var active_cnt: usize = 0;
            for (0..width) |c| {
                if (m_fin_host[r * width + c] != 0) {
                    const v: f64 = qs.bf16ToF32(x_fin_host[r * width + c]);
                    if (active_cnt == 0 or v > row_max) row_max = v;
                    active_cnt += 1;
                }
            }
            var sum_exp: f64 = 0.0;
            if (active_cnt > 0) {
                for (0..width) |c| {
                    if (m_fin_host[r * width + c] != 0) {
                        sum_exp += @exp(@as(f64, qs.bf16ToF32(x_fin_host[r * width + c])) - row_max);
                    }
                }
            }
            const rel_softmax: f64 = @as(f64, test_operands.fp32Gamma(@max(active_cnt, 1))) + 16.0 * test_operands.FP32_U;
            for (0..width) |c| {
                if (active_cnt == 0 or m_fin_host[r * width + c] == 0) {
                    want_fin[r * width + c] = 0x0000;
                    floors_fin[r * width + c] = 0.0;
                } else {
                    const ref = @exp(@as(f64, qs.bf16ToF32(x_fin_host[r * width + c])) - row_max) / sum_exp;
                    want_fin[r * width + c] = qs.f32ToBf16(@floatCast(ref));
                    floors_fin[r * width + c] = @floatCast(rel_softmax * ref);
                }
            }
        }
        try o_fin.expectBf16Floors(want_fin, floors_fin, test_operands.BF16_1ULP_REL);
        // Pin exact 0x0000 on every masked element and fully masked row.
        const got_fin = try o_fin.logical(u16);
        for (0..rows_fin) |r| {
            for (0..width) |c| {
                if (r == 2 or m_fin_host[r * width + c] == 0) {
                    try std.testing.expectEqual(@as(u16, 0x0000), got_fin[r * width + c]);
                }
            }
        }
        try o_nan.expectAllNan();
        try case.finish();
    }

    // X12: Causal-conv k=4 stencil with channel-major [C, 4] weights + time-major BF16 [3, C] state carry (P139).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6C01 });
        defer case.deinit();

        const d = try case.dims(.{ .C = 32, .TAPS = 4, .STATE = 3 });
        const ch: usize = @intCast(d.C);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x12_causal_conv_stencil_metal_fn,
            .msl_source = fusion_gen.x12_causal_conv_stencil_metal_msl,
            .math_mode = fusion_gen.x12_causal_conv_stencil_metal_math_mode,
        });

        // Seeded per-channel non-uniform weights kill `w_base = ch * 4 -> 0` (P139).
        const x_op = try case.input("x_in", .bfloat16, &.{d.C}, .{ .layout = .packed_no_contract });
        const w_op = try case.input("conv_w", .bfloat16, &.{ d.C, d.TAPS }, .{ .layout = .packed_no_contract });
        const st_op = try case.inout("conv_state", .bfloat16, &.{ d.STATE, d.C }, .{ .layout = .packed_no_contract });
        const o_op = try case.output("out", .bfloat16, &.{d.C}, .{ .layout = .packed_no_contract });

        const orig_st = try std.testing.allocator.dupe(u16, try st_op.logical(u16));
        defer std.testing.allocator.free(orig_st);

        const p: g.X12CausalConvStencilParams = .{ .total_elems = @intCast(ch) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(x_op.tensor, 0);
        try enc.setTensorReadOnly(w_op.tensor, 1);
        try enc.setTensor(st_op.tensor, 2);
        try enc.setTensor(o_op.tensor, 3);
        try enc.setValue(g.X12CausalConvStencilParams, &p, 4);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const x_h = try x_op.logical(u16);
        const w_h = try w_op.logical(u16);
        const want_out = try std.testing.allocator.alloc(u16, ch);
        defer std.testing.allocator.free(want_out);
        const want_st = try std.testing.allocator.alloc(u16, 3 * ch);
        defer std.testing.allocator.free(want_st);
        for (0..ch) |c| {
            var acc: f32 = 0.0;
            acc = qs.bf16ToF32(orig_st[0 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 0]) + acc;
            acc = qs.bf16ToF32(orig_st[1 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 1]) + acc;
            acc = qs.bf16ToF32(orig_st[2 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 2]) + acc;
            acc = qs.bf16ToF32(x_h[c]) * qs.bf16ToF32(w_h[c * 4 + 3]) + acc;
            want_out[c] = qs.f32ToBf16(acc);
            want_st[0 * ch + c] = orig_st[1 * ch + c];
            want_st[1 * ch + c] = orig_st[2 * ch + c];
            want_st[2 * ch + c] = x_h[c];
        }
        try o_op.expectEqual(u16, want_out);
        try st_op.expectEqual(u16, want_st);
        try case.finish();
    }

    // X13: Dual-stream loader in one launch (non-multiple-of-32 count).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6D01 });
        defer case.deinit();

        const d = try case.dims(.{ .N = 37 });
        const n: usize = @intCast(d.N);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x13_dual_stream_loader_metal_fn,
            .msl_source = fusion_gen.x13_dual_stream_loader_metal_msl,
            .math_mode = fusion_gen.x13_dual_stream_loader_metal_math_mode,
        });
        const a_op = try case.input("stream_a", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
        const b_op = try case.input("stream_b", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });
        const o_op = try case.output("out", .bfloat16, &.{d.N}, .{ .layout = .packed_no_contract });

        const p: g.X13DualStreamLoaderParams = .{ .total_elems = @intCast(n), .alpha = 0.75, .beta = 0.25 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(a_op.tensor, 0);
        try enc.setTensorReadOnly(b_op.tensor, 1);
        try enc.setTensor(o_op.tensor, 2);
        try enc.setValue(g.X13DualStreamLoaderParams, &p, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast((n + 31) / 32), 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const a_h = try a_op.logical(u16);
        const b_h = try b_op.logical(u16);
        const want = try std.testing.allocator.alloc(u16, n);
        defer std.testing.allocator.free(want);
        for (0..n) |i| want[i] = qs.f32ToBf16(qs.bf16ToF32(a_h[i]) * 0.75 + qs.bf16ToF32(b_h[i]) * 0.25);
        try o_op.expectEqual(u16, want);
        try case.finish();
    }

    // X14: 256-thread shared-memory tree Argmax verified bit-exact against CPU reference and production `llm.greedyArgmax`
    // across ties, tail index, negative rows, leading-NaN row, mid-row NaN (col 137), all-NaN row,
    // and same-thread finite-before-NaN (col 137 finite max, col 393 = 137+256 NaN -> 393).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6E01 });
        defer case.deinit();

        const d = try case.dims(.{ .rows = 8, .width = 2047 });
        const rows: usize = @intCast(d.rows);
        const width: usize = @intCast(d.width);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x14_row_argmax_metal_fn,
            .msl_source = fusion_gen.x14_row_argmax_metal_msl,
            .math_mode = fusion_gen.x14_row_argmax_metal_math_mode,
        });

        var rng = test_operands.Rng.init(0x5d9a_6E02);
        const lg_host = try std.testing.allocator.alloc(u16, rows * width);
        defer std.testing.allocator.free(lg_host);
        for (lg_host) |*v| v.* = qs.f32ToBf16(-3.0 + (rng.nextUnitF32() + 1.0) * 1.0); // in [-3, -1]
        // Row 0: tie across warps (37 vs 1500) -> lowest = 37
        lg_host[0 * width + 37] = qs.f32ToBf16(9.5);
        lg_host[0 * width + 1500] = qs.f32ToBf16(9.5);
        // Row 1: unique max at non-multiple tail index 2046
        lg_host[1 * width + 2046] = qs.f32ToBf16(12.0);
        // Row 2: tie across warps at 512, 768, 1024 -> lowest = 512
        lg_host[2 * width + 512] = qs.f32ToBf16(6.0);
        lg_host[2 * width + 768] = qs.f32ToBf16(6.0);
        lg_host[2 * width + 1024] = qs.f32ToBf16(6.0);
        // Row 3: all negative values, max at 0
        lg_host[3 * width + 0] = qs.f32ToBf16(-0.5);
        // Row 4: leading NaN at col 0 with finite peak at col 500
        lg_host[4 * width + 0] = 0x7FC0;
        lg_host[4 * width + 500] = qs.f32ToBf16(7.0);
        // Row 5: all-NaN row
        for (0..width) |c| lg_host[5 * width + c] = 0x7FC0;
        // Row 6: mid-row NaN at col 137 (non-warp-0) with finite peak at col 500
        lg_host[6 * width + 137] = 0x7FC0;
        lg_host[6 * width + 500] = qs.f32ToBf16(7.0);
        // Row 7: same thread (tid=137) visits finite max at col 137 before NaN at col 393 (137+256) -> 393
        lg_host[7 * width + 137] = qs.f32ToBf16(10.0);
        lg_host[7 * width + 393] = 0x7FC0;

        const logits_op = try case.input("logits", .bfloat16, &.{ d.rows, d.width }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = lg_host },
        });
        const ids_op = try case.output("ids", .int32, &.{d.rows}, .{ .layout = .packed_no_contract });
        const ref_ids_op = try case.output("ref_ids", .int32, &.{d.rows}, .{ .layout = .packed_no_contract });
        const ref_vals_op = try case.output("ref_vals", .float32, &.{d.rows}, .{ .layout = .packed_no_contract });

        const p: g.X14RowArgmaxParams = .{ .num_rows = @intCast(rows), .row_width = @intCast(width) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(logits_op.tensor, 0);
        try enc.setTensor(ids_op.tensor, 1);
        try enc.setValue(g.X14RowArgmaxParams, &p, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 });
        try llm.greedyArgmax(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            logits_op.tensor,
            ref_ids_op.tensor,
            ref_vals_op.tensor,
        );
        enc.end();
        _ = try cb.commitAndWait();

        var want_ids: [8]i32 = undefined;
        var want_vals: [8]f32 = undefined;
        for (0..rows) |r| {
            const ref = greedyArgmaxRowRef(lg_host[r * width ..][0..width]);
            want_ids[r] = ref.id;
            want_vals[r] = ref.val;
        }
        try std.testing.expectEqualSlices(i32, &.{ 37, 2046, 512, 0 }, want_ids[0..4]);
        try std.testing.expectEqual(@as(i32, 393), want_ids[7]);
        try ids_op.expectEqual(i32, &want_ids);
        try ref_ids_op.expectEqual(i32, &want_ids);
        try ids_op.expectSameAs(i32, ref_ids_op);
        try ref_vals_op.expectEqual(f32, &want_vals);
        try case.finish();
    }

    // X15: 256-thread parallel IEEE order-key bounded top-k per row (edge cases: +inf, -inf skipped matching SMP-05, NaN, ties, mixed-sign ordering + kMaxBoundedK=64 cap).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_6F01 });
        defer case.deinit();

        const d = try case.dims(.{ .rows = 6, .width = 7, .max_k = 5, .cap_rows = 2, .cap_width = 80, .cap_max_k = 72 });
        const rows: usize = @intCast(d.rows);
        const width: usize = @intCast(d.width);
        const max_k: usize = @intCast(d.max_k);
        const cap_rows: usize = @intCast(d.cap_rows);
        const cap_width: usize = @intCast(d.cap_width);
        const cap_max_k: usize = @intCast(d.cap_max_k);
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x15_bounded_topk_metal_fn,
            .msl_source = fusion_gen.x15_bounded_topk_metal_msl,
            .math_mode = fusion_gen.x15_bounded_topk_metal_math_mode,
        });

        const bf_pinf: u16 = 0x7F80;
        const bf_ninf: u16 = 0xFF80;
        const bf_nan: u16 = 0x7FC0;
        const scores_lit = [_]u16{
            // Row 0 (bound=3): ties [1, 5, 3, 5, 2, 0, -4] -> [1, 3, 2, -1, -1]
            qs.f32ToBf16(1.0), qs.f32ToBf16(5.0), qs.f32ToBf16(3.0), qs.f32ToBf16(5.0), qs.f32ToBf16(2.0), qs.f32ToBf16(0.0), qs.f32ToBf16(-4.0),
            // Row 1 (bound=2): [-1, 0.5, 4, 2, 8, 3, -9] -> [4, 2, -1, -1, -1]
            qs.f32ToBf16(-1.0), qs.f32ToBf16(0.5), qs.f32ToBf16(4.0), qs.f32ToBf16(2.0), qs.f32ToBf16(8.0), qs.f32ToBf16(3.0), qs.f32ToBf16(-9.0),
            // Row 2 (bound=3): +inf first -> [0, 1, 2, -1, -1]
            bf_pinf, qs.f32ToBf16(2.0), qs.f32ToBf16(1.0), qs.f32ToBf16(-5.0), qs.f32ToBf16(-6.0), qs.f32ToBf16(-7.0), qs.f32ToBf16(-8.0),
            // Row 3 (bound=4): -inf and NaN skipped -> [1, -1, -1, -1, -1]
            bf_ninf, qs.f32ToBf16(1.0), bf_nan, bf_nan, bf_nan, bf_nan, bf_ninf,
            // Row 4 (bound=4): [NaN, 1, NaN, 2, NaN, NaN, NaN] -> [3, 1, -1, -1, -1]
            bf_nan, qs.f32ToBf16(1.0), bf_nan, qs.f32ToBf16(2.0), bf_nan, bf_nan, bf_nan,
            // Row 5 (bound=5): small positives vs negatives and zero -> [0, 2, 5, 3, 1]
            qs.f32ToBf16(0.5), qs.f32ToBf16(-1.0), qs.f32ToBf16(0.25), qs.f32ToBf16(-0.5), qs.f32ToBf16(-2.0), qs.f32ToBf16(0.0), qs.f32ToBf16(-3.0),
        };
        const bounds_lit = [_]u32{ 3, 2, 3, 4, 4, 5 };
        const scores_op = try case.input("scores", .bfloat16, &.{ d.rows, d.width }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &scores_lit },
        });
        const bounds_op = try case.input("bounds", .uint32, &.{d.rows}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &bounds_lit },
        });
        const ids_op = try case.output("topk_ids", .int32, &.{ d.rows, d.max_k }, .{ .layout = .packed_no_contract });

        // Cap check: width=80, max_k=72, row_k_bounds=[72, 72] -> slots 0..63 return top 64, 64..71 pad -1.
        const sc_cap_host = try std.testing.allocator.alloc(u16, cap_rows * cap_width);
        defer std.testing.allocator.free(sc_cap_host);
        for (0..cap_width) |j| {
            sc_cap_host[0 * cap_width + j] = qs.f32ToBf16(@floatFromInt(j));
            sc_cap_host[1 * cap_width + j] = qs.f32ToBf16(@floatFromInt(cap_width - 1 - j));
        }
        const bnd_cap_lit = [_]u32{ @intCast(cap_max_k), @intCast(cap_max_k) };
        const sc_cap_op = try case.input("sc_cap", .bfloat16, &.{ d.cap_rows, d.cap_width }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = sc_cap_host },
        });
        const bnd_cap_op = try case.input("bnd_cap", .uint32, &.{d.cap_rows}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &bnd_cap_lit },
        });
        const ids_cap_op = try case.output("ids_cap", .int32, &.{ d.cap_rows, d.cap_max_k }, .{ .layout = .packed_no_contract });

        const p: g.X15BoundedTopKParams = .{ .num_rows = @intCast(rows), .row_width = @intCast(width), .max_k = @intCast(max_k) };
        const p_cap: g.X15BoundedTopKParams = .{ .num_rows = @intCast(cap_rows), .row_width = @intCast(cap_width), .max_k = @intCast(cap_max_k) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(scores_op.tensor, 0);
        try enc.setTensorReadOnly(bounds_op.tensor, 1);
        try enc.setTensor(ids_op.tensor, 2);
        try enc.setValue(g.X15BoundedTopKParams, &p, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 });

        try enc.setTensorReadOnly(sc_cap_op.tensor, 0);
        try enc.setTensorReadOnly(bnd_cap_op.tensor, 1);
        try enc.setTensor(ids_cap_op.tensor, 2);
        try enc.setValue(g.X15BoundedTopKParams, &p_cap, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast(cap_rows), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try ids_op.expectEqual(i32, &.{
            1, 3, 2, -1, -1,
            4, 2, -1, -1, -1,
            0, 1, 2, -1, -1,
            1, -1, -1, -1, -1,
            3, 1, -1, -1, -1,
            0, 2, 5, 3, 1,
        });
        const want_cap = try std.testing.allocator.alloc(i32, cap_rows * cap_max_k);
        defer std.testing.allocator.free(want_cap);
        for (0..64) |slot| {
            want_cap[0 * cap_max_k + slot] = @intCast(cap_width - 1 - slot);
            want_cap[1 * cap_max_k + slot] = @intCast(slot);
        }
        for (64..cap_max_k) |slot| {
            want_cap[0 * cap_max_k + slot] = -1;
            want_cap[1 * cap_max_k + slot] = -1;
        }
        try ids_cap_op.expectEqual(i32, want_cap);
        try case.finish();
    }

    // X16: int8 attention operand with per-head per-channel scales and means (distinct non-power-of-two dims).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_7001 });
        defer case.deinit();

        const d = try case.dims(.{ .tokens = 5, .num_heads = 3, .head_dim = 11 });
        const tokens: usize = @intCast(d.tokens);
        const num_heads: usize = @intCast(d.num_heads);
        const head_dim: usize = @intCast(d.head_dim);
        const n: usize = tokens * num_heads * head_dim;
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = fusion_gen.x16_int8_per_channel_metal_fn,
            .msl_source = fusion_gen.x16_int8_per_channel_metal_msl,
            .math_mode = fusion_gen.x16_int8_per_channel_metal_math_mode,
        });

        const q_op = try case.input("q_in", .int8, &.{@intCast(n)}, .{ .layout = .packed_no_contract });
        const s_op = try case.input("scales", .float32, &.{ d.num_heads, d.head_dim }, .{ .layout = .packed_no_contract });
        const m_op = try case.input("means", .float32, &.{ d.num_heads, d.head_dim }, .{ .layout = .packed_no_contract });
        const o_op = try case.output("out", .bfloat16, &.{@intCast(n)}, .{ .layout = .packed_no_contract });

        const p: g.X16Int8PerChannelParams = .{
            .total_elems = @intCast(n),
            .head_dim = @intCast(head_dim),
            .num_heads = @intCast(num_heads),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(q_op.tensor, 0);
        try enc.setTensorReadOnly(s_op.tensor, 1);
        try enc.setTensorReadOnly(m_op.tensor, 2);
        try enc.setTensor(o_op.tensor, 3);
        try enc.setValue(g.X16Int8PerChannelParams, &p, 4);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ @intCast((n + 31) / 32), 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const q_h = try q_op.logical(i8);
        const s_h = try s_op.logical(f32);
        const m_h = try m_op.logical(f32);
        const want = try std.testing.allocator.alloc(u16, n);
        defer std.testing.allocator.free(want);
        for (0..n) |i| {
            const ch = i % head_dim;
            const head = (i / head_dim) % num_heads;
            const si = head * head_dim + ch;
            want[i] = qs.f32ToBf16(@as(f32, @floatFromInt(q_h[i])) * s_h[si] + m_h[si]);
        }
        try o_op.expectEqual(u16, want);
        try case.finish();
    }
}
