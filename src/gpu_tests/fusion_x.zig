//! quickgroup-fusion X1-X5 and X8-X16 Metal parity.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");

test "fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. X1: Declared SplitMix64 sign (`(blk % blocks_per_row) * 256 + k_idx`) + single-owner FWHT-256 + served absmax scale (`inv = 1/sv`, qNaN on non-finite) + RNE int8 store.
    {
        const blocks_per_row: usize = 2;
        const row_stride: usize = blocks_per_row * 256; // 2 identical rows (blocks 0..1 == blocks 2..3) + 1 non-finite block 4.
        const n_blocks: usize = 5;
        const n: usize = n_blocks * 256;
        const floor_s: f32 = 1e-6;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x1_fwht256_quant_i8_metal_fn,
            .msl_source = fusion_gen.x1_fwht256_quant_i8_metal_msl,
            .math_mode = fusion_gen.x1_fwht256_quant_i8_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bx.deinit();
        var bs = try qs.Buffer.alloc(ctx.dev, n_blocks * 4);
        defer bs.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, n);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, n).?;
        var ref_f32: [4 * 256]f32 = undefined;
        for (0..row_stride) |c_idx| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(c_idx % 29)) - 14)) * 0.25;
            const bf = qs.f32ToBf16(v);
            // Row 0 and Row 1 carry identical input values; with column-within-row sign indexing
            // (`col_idx % row_stride`), both rows must produce 0-ULP bit-identical output codes & scales.
            x_h[c_idx] = bf;
            x_h[row_stride + c_idx] = bf;
            ref_f32[c_idx] = qs.bf16ToF32(bf);
            ref_f32[row_stride + c_idx] = qs.bf16ToF32(bf);
        }
        // Block 4: finite elements except one +Inf (bf16 0x7F80) -> served policy must emit qNaN scale.
        for (4 * 256..n) |i| x_h[i] = qs.f32ToBf16(1.0);
        x_h[4 * 256 + 137] = 0x7F80;

        var ref_ctx: kg_fusion.tree.CpuRefContext = .{
            .trace = null,
            .allocator = null,
            .values = &ref_f32,
            .aux = &.{},
            .weights = &.{},
            .rows = 2,
            .cols = row_stride,
            .math_order = .fast_lossless,
        };
        try kg_fusion.tree.runComposedCpuRef(g.graph_x1_fwht256_quant_i8, &ref_ctx);

        // Zero output scale buffer before GPU launch to prove the kernel computes & writes `out_scales`.
        const s_h = bs.sliceAs(f32, n_blocks).?;
        for (s_h) |*sv_slot| sv_slot.* = 0.0;

        const p: g.X1Fwht256QuantI8Params = .{ .total_elems = n, .floor_s = floor_s, .blocks_per_row = blocks_per_row };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bs.raw, bs.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X1Fwht256QuantI8Params, &p, 3);
        try enc.dispatchThreadgroups(.{ n_blocks, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // Check BOTH GPU-computed `out_scales` and served `inv = 1/sv`, `clamp(rint(v * inv), -127, 127)` bit-for-bit.
        const o_h = bo.sliceAs(i8, n).?;
        for (0..4) |b| {
            var amax: f32 = 0.0;
            for (0..256) |j| amax = @max(amax, @abs(ref_f32[b * 256 + j]));
            const want_s: f32 = @max(amax / 127.0, floor_s);
            const inv: f32 = 1.0 / want_s;
            try std.testing.expectEqual(@as(u32, @bitCast(want_s)), @as(u32, @bitCast(s_h[b])));
            for (0..256) |j| {
                const scaled = ref_f32[b * 256 + j] * inv;
                const lower = @floor(scaled);
                const frac = scaled - lower;
                const base_i: i32 = @intFromFloat(lower);
                const rne_i: i32 = if (frac > 0.5 or (frac == 0.5 and (@mod(base_i, 2) != 0))) base_i + 1 else base_i;
                const want_q: i8 = @intCast(std.math.clamp(rne_i, -127, 127));
                try std.testing.expectEqual(want_q, o_h[b * 256 + j]);
            }
        }
        // Row 1 (blocks 2..3) must be 0-ULP bit-identical to Row 0 (blocks 0..1) — catches flat-index sign regression.
        try std.testing.expectEqualSlices(i8, o_h[0..row_stride], o_h[row_stride .. 2 * row_stride]);
        try std.testing.expectEqual(@as(u32, @bitCast(s_h[0])), @as(u32, @bitCast(s_h[2])));
        try std.testing.expectEqual(@as(u32, @bitCast(s_h[1])), @as(u32, @bitCast(s_h[3])));
        // Block 4 non-finite row must produce qNaN scale (`0x7fc00000`).
        try std.testing.expect(std.math.isNan(s_h[4]));
    }

    // 2. X2: O(row_len) 256-thread (8x32) warp-tree RMSNorm prepass on wide rows (4 rows x 2048 cols).
    {
        const rows: usize = 4;
        const row_len: usize = 2048;
        const eps: f32 = 1e-6;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x2_row_prepass_rmsnorm_metal_fn,
            .msl_source = fusion_gen.x2_row_prepass_rmsnorm_metal_msl,
            .math_mode = fusion_gen.x2_row_prepass_rmsnorm_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, rows * row_len * 2);
        defer bx.deinit();
        var bw = try qs.Buffer.alloc(ctx.dev, row_len * 2);
        defer bw.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, rows * row_len * 2);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, rows * row_len).?;
        const w_h = bw.sliceAs(u16, row_len).?;
        for (0..row_len) |c| w_h[c] = qs.f32ToBf16(0.5 + @as(f32, @floatFromInt(c % 17)) * 0.0625);
        for (0..rows) |r| {
            for (0..row_len) |c| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast((r * 131 + c * 7) % 63)) - 31)) * 0.125;
                x_h[r * row_len + c] = qs.f32ToBf16(v);
            }
        }

        const p: g.X2RowPrepassRmsNormParams = .{ .num_rows = rows, .row_len = row_len, .rms_eps = eps };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bw.raw, bw.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X2RowPrepassRmsNormParams, &p, 3);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // Exact 8x32 XOR-butterfly tree reduction reference matching GPU threadgroup order.
        // Note: inputs are normal-range bf16 values; Metal GPU float32 arithmetic flushes subnormals to zero (FTZ).
        const out_h = bo.sliceAs(u16, rows * row_len).?;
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
                const want = qs.f32ToBf16((qs.bf16ToF32(x_h[r * row_len + c]) * inv_rms) * qs.bf16ToF32(w_h[c]));
                try std.testing.expectEqual(want, out_h[r * row_len + c]);
            }
        }
    }

    // 3. X3 part 1: Multi-output TeeStore writes both `out_primary` and `out_secondary` bit-exact.
    {
        const n: usize = 64;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x3_tee_store_metal_fn,
            .msl_source = fusion_gen.x3_tee_store_metal_msl,
            .math_mode = fusion_gen.x3_tee_store_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bx.deinit();
        var bo1 = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo1.deinit();
        var bo2 = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo2.deinit();

        const x_h = bx.sliceAs(u16, n).?;
        for (0..n) |i| x_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) * 0.5 - 8.0);
        const p: g.X3TeeStoreParams = .{ .total_elems = n, .scale = 1.5 };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bo1.raw, bo1.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo2.raw, bo2.ownerHold().?, 0, 2);
        try enc.setValue(g.X3TeeStoreParams, &p, 3);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o1 = bo1.sliceAs(u16, n).?;
        const o2 = bo2.sliceAs(u16, n).?;
        for (0..n) |i| {
            const want = qs.f32ToBf16(qs.bf16ToF32(x_h[i]) * 1.5);
            try std.testing.expectEqual(want, o1[i]);
            try std.testing.expectEqual(want, o2[i]);
        }
    }

    // 4. X3 part 2: Horizontal sibling fusion — 1 launch, 2 disjoint runtime-partitioned TG branches sharing `x_in`.
    // Exercises sub-TG (n=1, 63), single-TG (n=64), partial multi-TG (n=65), and multi-TG (n=128) with sentinel prefill.
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x3_horizontal_sibling_metal_fn,
            .msl_source = fusion_gen.x3_horizontal_sibling_metal_msl,
            .math_mode = fusion_gen.x3_horizontal_sibling_metal_math_mode,
        });
        const sentinel: u16 = qs.f32ToBf16(123.0);
        for ([_]usize{ 1, 63, 64, 65, 128 }) |n| {
            var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer bx.deinit();
            var b_scaled = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer b_scaled.deinit();
            var b_p1 = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer b_p1.deinit();
            var b_p2 = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer b_p2.deinit();

            const x_h = bx.sliceAs(u16, n).?;
            const o_sc = b_scaled.sliceAs(u16, n).?;
            const o_p1 = b_p1.sliceAs(u16, n).?;
            const o_p2 = b_p2.sliceAs(u16, n).?;
            for (0..n) |i| {
                x_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) * 0.25 - 4.0);
                o_sc[i] = sentinel;
                o_p1[i] = sentinel;
                o_p2[i] = sentinel;
            }
            const p: g.X3HorizontalSiblingParams = .{ .total_elems = @intCast(n), .scale = 2.0 };
            const grid_x = g.x3HorizontalSiblingGridX(@intCast(n), 64);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
            try enc.setBufferHeld(b_scaled.raw, b_scaled.ownerHold().?, 0, 1);
            try enc.setBufferHeld(b_p1.raw, b_p1.ownerHold().?, 0, 2);
            try enc.setBufferHeld(b_p2.raw, b_p2.ownerHold().?, 0, 3);
            try enc.setValue(g.X3HorizontalSiblingParams, &p, 4);
            try enc.dispatchThreadgroups(.{ grid_x, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            for (0..n) |i| {
                try std.testing.expectEqual(qs.f32ToBf16(qs.bf16ToF32(x_h[i]) * 2.0), o_sc[i]);
                try std.testing.expectEqual(x_h[i], o_p1[i]);
                try std.testing.expectEqual(x_h[i], o_p2[i]);
            }
        }
    }

    // 5. X4: Bounds-checked IndexedGather + IndexedScatter (in-bounds permutation + exact boundary == table_len + negative OOB safety).
    {
        const n: usize = 64;
        const sentinel: u16 = qs.f32ToBf16(99.0);
        const guard_src_val: u16 = qs.f32ToBf16(77.0);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x4_indexed_gather_scatter_metal_fn,
            .msl_source = fusion_gen.x4_indexed_gather_scatter_metal_msl,
            .math_mode = fusion_gen.x4_indexed_gather_scatter_metal_math_mode,
        });
        // Allocate 1 extra guard element past `n` in both `b_src` and `b_dst` so an off-by-one `<=`
        // boundary bug at index == table_len is caught deterministically without relying on unmapped memory.
        var b_src = try qs.Buffer.alloc(ctx.dev, (n + 1) * 2);
        defer b_src.deinit();
        var b_gidx = try qs.Buffer.alloc(ctx.dev, n * 4);
        defer b_gidx.deinit();
        var b_sidx = try qs.Buffer.alloc(ctx.dev, n * 4);
        defer b_sidx.deinit();
        var b_dst = try qs.Buffer.alloc(ctx.dev, (n + 1) * 2);
        defer b_dst.deinit();

        const src_h = b_src.sliceAs(u16, n + 1).?;
        const gidx_h = b_gidx.sliceAs(i32, n).?;
        const sidx_h = b_sidx.sliceAs(i32, n).?;
        const dst_h = b_dst.sliceAs(u16, n + 1).?;
        for (0..n) |i| {
            src_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) + 1.0);
            gidx_h[i] = @intCast((i * 7 + 3) % n);
            sidx_h[i] = @intCast(n - 1 - i);
            dst_h[i] = sentinel;
        }
        src_h[n] = guard_src_val;
        dst_h[n] = sentinel;
        // Inject exact boundary (== table_len) & negative OOB cases:
        // - i = 63 normally scatters to dst[0]; make sidx[63] = -1 so dst[0] MUST remain `sentinel`!
        sidx_h[63] = -1;
        // - i = 62 normally scatters to dst[1]; make sidx[62] = n (exact == dst_table_len) so dst[1] AND guard dst[n] MUST remain `sentinel`!
        sidx_h[62] = @intCast(n);
        // - i = 0 scatters to dst[63]; make gidx[0] = -5 (negative gather) -> dst[63] MUST be 0.0!
        gidx_h[0] = -5;
        // - i = 1 scatters to dst[62]; make gidx[1] = n (exact == src_table_len; guard src[n] = 77.0) -> dst[62] MUST be 0.0!
        gidx_h[1] = @intCast(n);

        const p: g.X4IndexedGatherScatterParams = .{
            .total_elems = n,
            .src_table_len = n,
            .dst_table_len = n,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_src.raw, b_src.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_gidx.raw, b_gidx.ownerHold().?, 0, 1);
        try enc.setBufferHeld(b_sidx.raw, b_sidx.ownerHold().?, 0, 2);
        try enc.setBufferHeld(b_dst.raw, b_dst.ownerHold().?, 0, 3);
        try enc.setValue(g.X4IndexedGatherScatterParams, &p, 4);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(sentinel, dst_h[0]);
        try std.testing.expectEqual(sentinel, dst_h[1]);
        try std.testing.expectEqual(sentinel, dst_h[n]);
        try std.testing.expectEqual(qs.f32ToBf16(0.0), dst_h[63]);
        try std.testing.expectEqual(qs.f32ToBf16(0.0), dst_h[62]);
        for (2..62) |i| {
            const want = src_h[@intCast(gidx_h[i])];
            try std.testing.expectEqual(want, dst_h[@intCast(sidx_h[i])]);
        }
    }

    // 6. X5: GroupedWeightedCombineBf16 — 0-ULP bit-exact vs CPU FMA AND live production `ext.llm.combine`.
    {
        const rows: usize = 4;
        const k_groups: usize = 8;
        const hidden: usize = 256;
        const total_out: usize = rows * hidden;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x5_grouped_combine_metal_fn,
            .msl_source = fusion_gen.x5_grouped_combine_metal_msl,
            .math_mode = fusion_gen.x5_grouped_combine_metal_math_mode,
        });
        var b_gin = try qs.Buffer.alloc(ctx.dev, rows * k_groups * hidden * 2);
        defer b_gin.deinit();
        var b_gw = try qs.Buffer.alloc(ctx.dev, rows * k_groups * 4);
        defer b_gw.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, total_out * 2);
        defer b_out.deinit();

        const gin_h = b_gin.sliceAs(u16, rows * k_groups * hidden).?;
        const gw_h = b_gw.sliceAs(f32, rows * k_groups).?;
        for (0..rows) |r| {
            for (0..k_groups) |gr| {
                gw_h[r * k_groups + gr] = 0.07 * @as(f32, @floatFromInt(gr + 1 + r));
                for (0..hidden) |c| {
                    gin_h[(r * k_groups + gr) * hidden + c] = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((r * 17 + gr * 11 + c * 3) % 41)) - 20)) * 0.125);
                }
            }
        }
        const p: g.X5GroupedCombineParams = .{
            .num_rows = rows,
            .hidden_dim = hidden,
            .num_groups = k_groups,
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_gin.raw, b_gin.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_gw.raw, b_gw.ownerHold().?, 0, 1);
        try enc.setBufferHeld(b_out.raw, b_out.ownerHold().?, 0, 2);
        try enc.setValue(g.X5GroupedCombineParams, &p, 3);
        try enc.dispatchThreadgroups(.{ (total_out + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        var arena_p = try qs.Arena.init(ctx.dev, 256 * 1024);
        defer arena_p.deinit();
        const t_in = try arena_p.allocTensor(&.{ @intCast(rows), @intCast(k_groups), @intCast(hidden) }, .bfloat16);
        const t_w = try arena_p.allocTensor(&.{ @intCast(rows), @intCast(k_groups) }, .float32);
        const t_prod = try arena_p.allocTensor(&.{ @intCast(rows), @intCast(hidden) }, .bfloat16);
        @memcpy(t_in.hostSlice(u16).?, gin_h);
        @memcpy(t_w.hostSlice(f32).?, gw_h);
        var cb_p = try ctx.beginCommandBuffer(true);
        var enc_p = try cb_p.beginCompute();
        try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc_p, t_in, t_w, t_prod);
        enc_p.end();
        _ = try cb_p.commitAndWait();

        const out_h = b_out.sliceAs(u16, total_out).?;
        const prod_h = t_prod.hostSlice(u16).?;
        for (0..rows) |r| {
            for (0..hidden) |c| {
                var acc: f32 = 0.0;
                for (0..k_groups) |gr| {
                    acc = @mulAdd(f32, qs.bf16ToF32(gin_h[(r * k_groups + gr) * hidden + c]), gw_h[r * k_groups + gr], acc);
                }
                const want = qs.f32ToBf16(acc);
                try std.testing.expectEqual(want, out_h[r * hidden + c]);
                try std.testing.expectEqual(prod_h[r * hidden + c], out_h[r * hidden + c]);
            }
        }

        // Empty-shape safety: hidden_dim == 0 and num_rows == 0 must early-return without touching output.
        const empty_sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.X5GroupedCombineParams{
            .{ .num_rows = 4, .hidden_dim = 0, .num_groups = k_groups },
            .{ .num_rows = 0, .hidden_dim = 16, .num_groups = k_groups },
        }) |empty_p| {
            @memset(out_h, empty_sentinel);
            var cb_e = try ctx.beginCommandBuffer(true);
            var enc_e = try cb_e.beginCompute();
            enc_e.setPipeline(pso);
            try enc_e.setBufferHeld(b_gin.raw, b_gin.ownerHold().?, 0, 0);
            try enc_e.setBufferHeld(b_gw.raw, b_gw.ownerHold().?, 0, 1);
            try enc_e.setBufferHeld(b_out.raw, b_out.ownerHold().?, 0, 2);
            try enc_e.setValue(g.X5GroupedCombineParams, &empty_p, 3);
            try enc_e.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc_e.end();
            _ = try cb_e.commitAndWait();
            for (out_h) |v| try std.testing.expectEqual(empty_sentinel, v);
        }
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
        const n_experts: usize = 8;
        const n_routes: usize = 18;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x8_route_histogram_metal_fn,
            .msl_source = fusion_gen.x8_route_histogram_metal_msl,
            .math_mode = fusion_gen.x8_route_histogram_metal_math_mode,
        });
        var b_routes = try qs.Buffer.alloc(ctx.dev, n_routes * 4);
        defer b_routes.deinit();
        var b_counts = try qs.Buffer.alloc(ctx.dev, (n_experts + 1) * 4);
        defer b_counts.deinit();

        const routes_h = b_routes.sliceAs(i32, n_routes).?;
        const sample = [_]i32{ -1, 0, 2, 2, 5, 0, 7, 2, 1, 5, 5, 5, 3, 0, 6, 2, 7, 8 };
        @memcpy(routes_h, &sample);
        const counts_h = b_counts.sliceAs(u32, n_experts + 1).?;
        @memset(counts_h, 0);
        counts_h[n_experts] = 0xCAFE; // guard sentinel past num_experts

        const p: g.X8RouteHistogramParams = .{ .total_elems = n_routes, .num_experts = n_experts };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_routes.raw, b_routes.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_counts.raw, b_counts.ownerHold().?, 0, 1);
        try enc.setValue(g.X8RouteHistogramParams, &p, 2);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want = [_]u32{ 3, 1, 4, 1, 0, 4, 1, 2 };
        try std.testing.expectEqualSlices(u32, &want, counts_h[0..n_experts]);
        try std.testing.expectEqual(@as(u32, 0xCAFE), counts_h[n_experts]);
    }

    // X9: Served DET_I32_MODE == 2 Q31.22 fixed-point atomic scatter (RNE vs trunc/half-up in separate buckets,
    // |v|>=32 hi/lo split, +inf clamp, per-row dst_row_ovf bitmask, OOB guard).
    {
        const n: usize = 10;
        const n_out: usize = 4; // row 0 = buckets 0..3, row 1 = buckets 4..7
        const buckets: usize = 8;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x9_fixed_point_scatter_metal_fn,
            .msl_source = fusion_gen.x9_fixed_point_scatter_metal_msl,
            .math_mode = fusion_gen.x9_fixed_point_scatter_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bx.deinit();
        var bidx = try qs.Buffer.alloc(ctx.dev, n * 4);
        defer bidx.deinit();
        var bacc = try qs.Buffer.alloc(ctx.dev, (buckets + 1) * 4);
        defer bacc.deinit();
        var bhi = try qs.Buffer.alloc(ctx.dev, (buckets + 1) * 4);
        defer bhi.deinit();
        var bovf = try qs.Buffer.alloc(ctx.dev, 4);
        defer bovf.deinit();
        var brow_ovf = try qs.Buffer.alloc(ctx.dev, 4);
        defer brow_ovf.deinit();

        const x_h = bx.sliceAs(u16, n).?;
        const idx_h = bidx.sliceAs(i32, n).?;
        const acc_h = bacc.sliceAs(u32, buckets + 1).?;
        const hi_h = bhi.sliceAs(u32, buckets + 1).?;
        const ovf_h = bovf.sliceAs(u32, 1).?;
        const row_ovf_h = brow_ovf.sliceAs(u32, 1).?;
        @memset(acc_h, 0);
        @memset(hi_h, 0);
        ovf_h[0] = 0;
        row_ovf_h[0] = 0;
        acc_h[0] = 777;
        acc_h[buckets] = 777;
        hi_h[buckets] = 777;

        // OOB entries (-1, buckets) -> untouched.
        x_h[0] = qs.f32ToBf16(5.0);
        idx_h[0] = -1;
        x_h[1] = qs.f32ToBf16(6.0);
        idx_h[1] = @intCast(buckets);
        // Bucket 1 (row 0): signed fractional sum (0.375 - 1.125) * 2^22 = -3145728.
        x_h[2] = qs.f32ToBf16(0.375);
        idx_h[2] = 1;
        x_h[3] = qs.f32ToBf16(-1.125);
        idx_h[3] = 1;
        // Separate buckets pinning RNE vs trunc vs half-up:
        //   0x3400 = 2^-23 -> * 2^22 = 0.5  -> rint_rne = 0 (distinguishes RNE from half-up = 1)
        //   0x3440 = 1.5*2^-23 -> * 2^22 = 0.75 -> rint_rne = 1 (distinguishes RNE from trunc = 0)
        //   0x34C0 = 1.5*2^-22 -> * 2^22 = 1.5  -> rint_rne = 2 (distinguishes RNE from trunc = 1)
        x_h[4] = 0x3400;
        idx_h[4] = 2;
        x_h[5] = 0x3440;
        idx_h[5] = 3;
        x_h[6] = 0x34C0;
        idx_h[6] = 4;
        // Bucket 5 (row 1): |v| >= 32 hi/lo split (65.5 -> hi=+2, lo=+1.5*2^22; -100.0 -> hi=-3, lo=-4.0*2^22).
        x_h[7] = qs.f32ToBf16(65.5);
        idx_h[7] = 5;
        x_h[8] = qs.f32ToBf16(-100.0);
        idx_h[8] = 5;
        // Bucket 6 (row 1): +inf -> clamped to 2^31 -> hi = 67108864, lo = 0.
        x_h[9] = 0x7F80;
        idx_h[9] = 6;

        const p: g.X9FixedPointScatterParams = .{ .total_elems = n, .dst_table_len = buckets, .n_out = n_out };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bidx.raw, bidx.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bacc.raw, bacc.ownerHold().?, 0, 2);
        try enc.setBufferHeld(bhi.raw, bhi.ownerHold().?, 0, 3);
        try enc.setBufferHeld(bovf.raw, bovf.ownerHold().?, 0, 4);
        try enc.setBufferHeld(brow_ovf.raw, brow_ovf.ownerHold().?, 0, 5);
        try enc.setValue(g.X9FixedPointScatterParams, &p, 6);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 777), acc_h[0]);
        try std.testing.expectEqual(@as(u32, 777), acc_h[buckets]);
        try std.testing.expectEqual(@as(u32, 777), hi_h[buckets]);
        try std.testing.expectEqual(@as(i32, -3145728), @as(i32, @bitCast(acc_h[1])));
        try std.testing.expectEqual(@as(i32, 0), @as(i32, @bitCast(acc_h[2]))); // rint(0.5) == 0
        try std.testing.expectEqual(@as(i32, 1), @as(i32, @bitCast(acc_h[3]))); // rint(0.75) == 1
        try std.testing.expectEqual(@as(i32, 2), @as(i32, @bitCast(acc_h[4]))); // rint(1.5) == 2
        try std.testing.expectEqual(@as(i32, -10485760), @as(i32, @bitCast(acc_h[5]))); // (1.5 - 4.0) * 2^22
        try std.testing.expectEqual(@as(i32, -1), @as(i32, @bitCast(hi_h[5]))); // +2 + -3 = -1
        try std.testing.expectEqual(@as(i32, 0), @as(i32, @bitCast(acc_h[6])));
        try std.testing.expectEqual(@as(i32, 67108864), @as(i32, @bitCast(hi_h[6])));
        try std.testing.expectEqual(@as(u32, 1), ovf_h[0]); // pure mode-2 overflow flag bit 0
        try std.testing.expectEqual(@as(u32, 0b10), row_ovf_h[0]); // row 1 overflowed, row 0 clean
    }

    // X11: 2-D MaskedRowSoftmaxCore with TreeWindowMaskHook at width=2048 (multi-stride > 256 exposes smem races):
    // row 0 partial mask, row 1 all active, row 2 fully masked -> exact 0.0f, row 3 unmasked NaN propagates.
    {
        const rows: usize = 4;
        const width: usize = 2048;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x11_tree_window_mask_metal_fn,
            .msl_source = fusion_gen.x11_tree_window_mask_metal_msl,
            .math_mode = fusion_gen.x11_tree_window_mask_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer bx.deinit();
        var bm = try qs.Buffer.alloc(ctx.dev, rows * width);
        defer bm.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, rows * width).?;
        const m_h = bm.sliceAs(u8, rows * width).?;
        for (0..rows) |r| {
            for (0..width) |c| {
                // Keep logits in [-4, 4] across 2048 cols so softmax sums stay well-conditioned in bf16.
                x_h[r * width + c] = qs.f32ToBf16(@as(f32, @floatFromInt(c % 32)) * 0.25 - 4.0);
                m_h[r * width + c] = switch (r) {
                    0 => if ((c % 3) == 0) 1 else 0, // partially masked
                    1 => 1, // all active
                    2 => 0, // fully masked -> exact 0.0f, never NaN
                    else => 1, // unmasked NaN propagates (matching production SDPA)
                };
            }
        }
        x_h[3 * width + 777] = 0x7FC0; // unmasked qNaN in row 3

        const p: g.X11TreeWindowMaskParams = .{ .num_rows = rows, .row_width = width };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bm.raw, bm.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X11TreeWindowMaskParams, &p, 3);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, rows * width).?;
        for (0..3) |r| {
            var row_max: f32 = -std.math.inf(f32);
            var any_active = false;
            for (0..width) |c| {
                if (m_h[r * width + c] != 0) {
                    const v = qs.bf16ToF32(x_h[r * width + c]);
                    if (!any_active or v > row_max) row_max = v;
                    any_active = true;
                }
            }
            var sum_exp: f32 = 0.0;
            if (any_active) {
                for (0..width) |c| {
                    if (m_h[r * width + c] != 0) {
                        sum_exp += @exp(qs.bf16ToF32(x_h[r * width + c]) - row_max);
                    }
                }
            }
            for (0..width) |c| {
                const got_bf = o_h[r * width + c];
                if (!any_active or m_h[r * width + c] == 0) {
                    try std.testing.expectEqual(@as(u16, 0x0000), got_bf);
                } else {
                    const ref = @exp(qs.bf16ToF32(x_h[r * width + c]) - row_max) / sum_exp;
                    const got = qs.bf16ToF32(got_bf);
                    try std.testing.expectApproxEqAbs(ref, got, 1e-3);
                }
            }
        }
        // Row 3: unmasked NaN propagates to output (not silently treated as masked).
        try std.testing.expect(std.math.isNan(qs.bf16ToF32(o_h[3 * width + 777])));
    }

    // X12: Causal-conv k=4 stencil with channel-major [C, 4] weights + time-major BF16 [3, C] state carry.
    {
        const ch: usize = 32;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x12_causal_conv_stencil_metal_fn,
            .msl_source = fusion_gen.x12_causal_conv_stencil_metal_msl,
            .math_mode = fusion_gen.x12_causal_conv_stencil_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, ch * 2);
        defer bx.deinit();
        var bw = try qs.Buffer.alloc(ctx.dev, ch * 4 * 2);
        defer bw.deinit();
        var bst = try qs.Buffer.alloc(ctx.dev, 3 * ch * 2);
        defer bst.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, ch * 2);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, ch).?;
        const w_h = bw.sliceAs(u16, ch * 4).?;
        const st_h = bst.sliceAs(u16, 3 * ch).?;
        var orig_st: [3 * ch]u16 = undefined;
        for (0..ch) |c| {
            x_h[c] = qs.f32ToBf16(@as(f32, @floatFromInt(c + 1)) * 0.25);
            for (0..4) |t| w_h[c * 4 + t] = qs.f32ToBf16(0.5 * @as(f32, @floatFromInt(t + 1)));
            for (0..3) |t| {
                const bf = qs.f32ToBf16(@as(f32, @floatFromInt(t * 2 + c)) * 0.125);
                st_h[t * ch + c] = bf;
                orig_st[t * ch + c] = bf;
            }
        }

        const p: g.X12CausalConvStencilParams = .{ .total_elems = ch };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bw.raw, bw.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bst.raw, bst.ownerHold().?, 0, 2);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 3);
        try enc.setValue(g.X12CausalConvStencilParams, &p, 4);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, ch).?;
        for (0..ch) |c| {
            var acc: f32 = 0.0;
            acc = qs.bf16ToF32(orig_st[0 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 0]) + acc;
            acc = qs.bf16ToF32(orig_st[1 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 1]) + acc;
            acc = qs.bf16ToF32(orig_st[2 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 2]) + acc;
            acc = qs.bf16ToF32(x_h[c]) * qs.bf16ToF32(w_h[c * 4 + 3]) + acc;
            try std.testing.expectEqual(qs.f32ToBf16(acc), o_h[c]);
            try std.testing.expectEqual(orig_st[1 * ch + c], st_h[0 * ch + c]);
            try std.testing.expectEqual(orig_st[2 * ch + c], st_h[1 * ch + c]);
            try std.testing.expectEqual(x_h[c], st_h[2 * ch + c]);
        }
    }

    // X13: Dual-stream loader in one launch.
    {
        const n: usize = 32;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x13_dual_stream_loader_metal_fn,
            .msl_source = fusion_gen.x13_dual_stream_loader_metal_msl,
            .math_mode = fusion_gen.x13_dual_stream_loader_metal_math_mode,
        });
        var ba = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer ba.deinit();
        var bb = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bb.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo.deinit();

        const a_h = ba.sliceAs(u16, n).?;
        const b_h = bb.sliceAs(u16, n).?;
        for (0..n) |i| {
            a_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) * 0.5);
            b_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(n - i)) * 0.25);
        }
        const p: g.X13DualStreamLoaderParams = .{ .total_elems = n, .alpha = 0.75, .beta = 0.25 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(ba.raw, ba.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bb.raw, bb.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X13DualStreamLoaderParams, &p, 3);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, n).?;
        for (0..n) |i| {
            const want = qs.f32ToBf16(qs.bf16ToF32(a_h[i]) * 0.75 + qs.bf16ToF32(b_h[i]) * 0.25);
            try std.testing.expectEqual(want, o_h[i]);
        }
    }

    // X14: 256-thread shared-memory tree Argmax verified bit-exact against production `qs.ext.llm.greedyArgmax`
    // across ties, tail index, negative rows, leading-NaN row, mid-row NaN (col 137), and all-NaN row.
    {
        const rows: usize = 7;
        const width: usize = 2047; // non-multiple of 256 tail width
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x14_row_argmax_metal_fn,
            .msl_source = fusion_gen.x14_row_argmax_metal_msl,
            .math_mode = fusion_gen.x14_row_argmax_metal_math_mode,
        });
        var b_logits = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer b_logits.deinit();
        var b_ids = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_ids.deinit();
        var b_ref_ids = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_ref_ids.deinit();
        var b_ref_vals = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_ref_vals.deinit();

        const lg = b_logits.sliceAs(u16, rows * width).?;
        for (0..rows * width) |i| lg[i] = qs.f32ToBf16(-2.0);
        // Row 0: tie across warps (37 vs 1500) -> lowest = 37
        lg[0 * width + 37] = qs.f32ToBf16(9.5);
        lg[0 * width + 1500] = qs.f32ToBf16(9.5);
        // Row 1: unique max at non-multiple tail index 2046
        lg[1 * width + 2046] = qs.f32ToBf16(12.0);
        // Row 2: tie across warps at 512, 768, 1024 -> lowest = 512
        lg[2 * width + 512] = qs.f32ToBf16(6.0);
        lg[2 * width + 768] = qs.f32ToBf16(6.0);
        lg[2 * width + 1024] = qs.f32ToBf16(6.0);
        // Row 3: all negative values, max at 0
        lg[3 * width + 0] = qs.f32ToBf16(-0.5);
        // Row 4: leading NaN at col 0 with finite peak at col 500
        lg[4 * width + 0] = 0x7FC0;
        lg[4 * width + 500] = qs.f32ToBf16(7.0);
        // Row 5: all-NaN row
        for (0..width) |c| lg[5 * width + c] = 0x7FC0;
        // Row 6: mid-row NaN at col 137 (non-warp-0) with finite peak at col 500
        lg[6 * width + 137] = 0x7FC0;
        lg[6 * width + 500] = qs.f32ToBf16(7.0);

        const p: g.X14RowArgmaxParams = .{ .num_rows = rows, .row_width = width };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_logits.raw, b_logits.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_ids.raw, b_ids.ownerHold().?, 0, 1);
        try enc.setValue(g.X14RowArgmaxParams, &p, 2);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        // Run production owner `qs.ext.llm.greedyArgmax` on the exact same GPU logits buffer.
        try qs.ext.llm.greedyArgmax(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            try b_logits.asTensor(&.{ rows, width }, .bfloat16),
            try b_ref_ids.asTensor(&.{rows}, .int32),
            try b_ref_vals.asTensor(&.{rows}, .float32),
        );
        enc.end();
        _ = try cb.commitAndWait();

        const got_ids = b_ids.sliceAs(i32, rows).?;
        const ref_ids = b_ref_ids.sliceAs(i32, rows).?;
        // Must match production `qs_llm_greedy_argmax_bf16` on ALL 7 rows including NaN rows!
        try std.testing.expectEqualSlices(i32, ref_ids, got_ids);
        try std.testing.expectEqualSlices(i32, &.{ 37, 2046, 512, 0 }, got_ids[0..4]);
    }

    // X15: 256-thread parallel IEEE order-key bounded top-k per row (edge cases: +inf, -inf skipped matching SMP-05, NaN, ties, mixed-sign ordering).
    {
        const rows: usize = 6;
        const width: usize = 6;
        const max_k: usize = 5;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x15_bounded_topk_metal_fn,
            .msl_source = fusion_gen.x15_bounded_topk_metal_msl,
            .math_mode = fusion_gen.x15_bounded_topk_metal_math_mode,
        });
        var b_scores = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer b_scores.deinit();
        var b_bounds = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_bounds.deinit();
        var b_ids = try qs.Buffer.alloc(ctx.dev, rows * max_k * 4);
        defer b_ids.deinit();

        const sc = b_scores.sliceAs(u16, rows * width).?;
        const bf_pinf: u16 = 0x7F80;
        const bf_ninf: u16 = 0xFF80;
        const bf_nan: u16 = 0x7FC0;
        // Row 0 (bound=3): ties [1, 5, 3, 5, 2, 0] -> [1, 3, 2, -1, -1]
        const r0 = [_]u16{ qs.f32ToBf16(1.0), qs.f32ToBf16(5.0), qs.f32ToBf16(3.0), qs.f32ToBf16(5.0), qs.f32ToBf16(2.0), qs.f32ToBf16(0.0) };
        // Row 1 (bound=2): [-1, 0.5, 4, 2, 8, 3] -> [4, 2, -1, -1, -1]
        const r1 = [_]u16{ qs.f32ToBf16(-1.0), qs.f32ToBf16(0.5), qs.f32ToBf16(4.0), qs.f32ToBf16(2.0), qs.f32ToBf16(8.0), qs.f32ToBf16(3.0) };
        // Row 2 (bound=3): +inf MUST be selected first: [+inf, 2, 1, -5, -6, -7] -> [0, 1, 2, -1, -1]
        const r2 = [_]u16{ bf_pinf, qs.f32ToBf16(2.0), qs.f32ToBf16(1.0), qs.f32ToBf16(-5.0), qs.f32ToBf16(-6.0), qs.f32ToBf16(-7.0) };
        // Row 3 (bound=4): -inf and NaN skipped (matching SMP-05): [-inf, 1, NaN, NaN, NaN, NaN] -> [1, -1, -1, -1, -1]
        const r3 = [_]u16{ bf_ninf, qs.f32ToBf16(1.0), bf_nan, bf_nan, bf_nan, bf_nan };
        // Row 4 (bound=4): [NaN, 1, NaN, 2, NaN, NaN] -> [3, 1, -1, -1, -1]
        const r4 = [_]u16{ bf_nan, qs.f32ToBf16(1.0), bf_nan, qs.f32ToBf16(2.0), bf_nan, bf_nan };
        // Row 5 (bound=5): small positives vs negatives and zero [0.5, -1, 0.25, -0.5, -2, 0] -> [0, 2, 5, 3, 1]
        const r5 = [_]u16{ qs.f32ToBf16(0.5), qs.f32ToBf16(-1.0), qs.f32ToBf16(0.25), qs.f32ToBf16(-0.5), qs.f32ToBf16(-2.0), qs.f32ToBf16(0.0) };
        @memcpy(sc[0 * width .. 1 * width], &r0);
        @memcpy(sc[1 * width .. 2 * width], &r1);
        @memcpy(sc[2 * width .. 3 * width], &r2);
        @memcpy(sc[3 * width .. 4 * width], &r3);
        @memcpy(sc[4 * width .. 5 * width], &r4);
        @memcpy(sc[5 * width .. 6 * width], &r5);
        const bnd = b_bounds.sliceAs(u32, rows).?;
        bnd[0] = 3;
        bnd[1] = 2;
        bnd[2] = 3;
        bnd[3] = 4;
        bnd[4] = 4;
        bnd[5] = 5;

        const p: g.X15BoundedTopKParams = .{ .num_rows = rows, .row_width = width, .max_k = max_k };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_scores.raw, b_scores.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_bounds.raw, b_bounds.ownerHold().?, 0, 1);
        try enc.setBufferHeld(b_ids.raw, b_ids.ownerHold().?, 0, 2);
        try enc.setValue(g.X15BoundedTopKParams, &p, 3);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(i32, &.{
            1, 3, 2, -1, -1,
            4, 2, -1, -1, -1,
            0, 1, 2, -1, -1,
            1, -1, -1, -1, -1,
            3, 1, -1, -1, -1,
            0, 2, 5, 3, 1,
        }, b_ids.sliceAs(i32, rows * max_k).?);

        // Enforce kMaxBoundedK = 64 cap: with width = 80, max_k = 80, row_k_bounds[0] = 80,
        // slots 0..63 return the top 64 indices (79..16) and slots 64..79 pad with -1.
        {
            const cap_width: usize = 80;
            const cap_max_k: usize = 80;
            var b_sc_cap = try qs.Buffer.alloc(ctx.dev, cap_width * 2);
            defer b_sc_cap.deinit();
            var b_bnd_cap = try qs.Buffer.alloc(ctx.dev, 4);
            defer b_bnd_cap.deinit();
            var b_ids_cap = try qs.Buffer.alloc(ctx.dev, cap_max_k * 4);
            defer b_ids_cap.deinit();

            const sc_cap = b_sc_cap.sliceAs(u16, cap_width).?;
            for (0..cap_width) |j| {
                sc_cap[j] = qs.f32ToBf16(@floatFromInt(j));
            }
            b_bnd_cap.sliceAs(u32, 1).?[0] = cap_max_k;
            @memset(b_ids_cap.sliceAs(i32, cap_max_k).?, -99);

            const p_cap: g.X15BoundedTopKParams = .{ .num_rows = 1, .row_width = cap_width, .max_k = cap_max_k };
            var cb_cap = try ctx.beginCommandBuffer(true);
            var enc_cap = try cb_cap.beginCompute();
            enc_cap.setPipeline(pso);
            try enc_cap.setBufferHeld(b_sc_cap.raw, b_sc_cap.ownerHold().?, 0, 0);
            try enc_cap.setBufferHeld(b_bnd_cap.raw, b_bnd_cap.ownerHold().?, 0, 1);
            try enc_cap.setBufferHeld(b_ids_cap.raw, b_ids_cap.ownerHold().?, 0, 2);
            try enc_cap.setValue(g.X15BoundedTopKParams, &p_cap, 3);
            try enc_cap.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc_cap.end();
            _ = try cb_cap.commitAndWait();

            const got_cap = b_ids_cap.sliceAs(i32, cap_max_k).?;
            for (0..64) |slot| {
                try std.testing.expectEqual(@as(i32, @intCast(cap_width - 1 - slot)), got_cap[slot]);
            }
            for (64..cap_max_k) |slot| {
                try std.testing.expectEqual(@as(i32, -1), got_cap[slot]);
            }
        }
    }

    // X16: int8 attention operand with per-head per-channel scales and means (num_heads=2, head_dim=8).
    {
        const num_heads: usize = 2;
        const head_dim: usize = 8;
        const n: usize = 32; // 2 tokens x 2 heads x 8 channels
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x16_int8_per_channel_metal_fn,
            .msl_source = fusion_gen.x16_int8_per_channel_metal_msl,
            .math_mode = fusion_gen.x16_int8_per_channel_metal_math_mode,
        });
        var bq = try qs.Buffer.alloc(ctx.dev, n);
        defer bq.deinit();
        var bs = try qs.Buffer.alloc(ctx.dev, num_heads * head_dim * 4);
        defer bs.deinit();
        var bm = try qs.Buffer.alloc(ctx.dev, num_heads * head_dim * 4);
        defer bm.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo.deinit();

        const q_h = bq.sliceAs(i8, n).?;
        const s_h = bs.sliceAs(f32, num_heads * head_dim).?;
        const m_h = bm.sliceAs(f32, num_heads * head_dim).?;
        for (0..num_heads) |h| {
            for (0..head_dim) |c| {
                s_h[h * head_dim + c] = 0.0625 * @as(f32, @floatFromInt((h + 1) * 10 + c + 1));
                m_h[h * head_dim + c] = 0.125 * @as(f32, @floatFromInt(@as(i32, @intCast(h * 4 + c)) - 5));
            }
        }
        for (0..n) |i| q_h[i] = @as(i8, @intCast(@as(i32, @intCast(i % 15)) - 7));

        const p: g.X16Int8PerChannelParams = .{ .total_elems = n, .head_dim = head_dim, .num_heads = num_heads };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bq.raw, bq.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bs.raw, bs.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bm.raw, bm.ownerHold().?, 0, 2);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 3);
        try enc.setValue(g.X16Int8PerChannelParams, &p, 4);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, n).?;
        for (0..n) |i| {
            const ch = i % head_dim;
            const head = (i / head_dim) % num_heads;
            const si = head * head_dim + ch;
            const want = qs.f32ToBf16(@as(f32, @floatFromInt(q_h[i])) * s_h[si] + m_h[si]);
            try std.testing.expectEqual(want, o_h[i]);
        }
    }
}
