// SPDX-License-Identifier: Apache-2.0
//! Live Metal GPU 0-ULP parity tests for `quickgroup-elem` KGDAG kernels
//! (`qs_fus__elem_gather_mm_bf16`, `qs_fus__elem_gather_qmm_affine_bf16`)
//! across `.mlx_safe` and `.mlx_stock`, including odd `N`, `transpose_w=0`,
//! signed negative indices, `has_lhs_idx`/`has_rhs_idx` modes, and `bits=6`.
//! `gpu_tests.zig` imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const test_operands = @import("qs_test_support").test_operands;

fn resolveIdxRef(buf: []const u32, pos: u32, axis_len: u32, is_u32: u32) u32 {
    if (is_u32 != 0) {
        const v = buf[pos];
        return if (v < axis_len) v else 0;
    } else {
        var v: i32 = @bitCast(buf[pos]);
        if (v < 0) v += @as(i32, @intCast(axis_len));
        return if (v >= 0 and @as(u32, @intCast(v)) < axis_len) @as(u32, @intCast(v)) else 0;
    }
}

fn reduceButterfly8(lanes: [8]f32) f32 {
    var s1: [8]f32 = undefined;
    for (0..8) |i| s1[i] = lanes[i] + lanes[i ^ 4];
    var s2: [8]f32 = undefined;
    for (0..8) |i| s2[i] = s1[i] + s1[i ^ 2];
    return s2[0] + s2[1];
}

fn unpackBitsRef(w_row: []const u32, k: u32, bits: u32, mask: u32) u32 {
    const bit_pos = k * bits;
    const word_idx = bit_pos >> 5;
    const bit_off: u5 = @intCast(bit_pos & 31);
    var q: u32 = (w_row[word_idx] >> bit_off) & mask;
    if (@as(u32, bit_off) + bits > 32) {
        const sh: u5 = @intCast(32 - @as(u32, bit_off));
        q |= (w_row[word_idx + 1] << sh) & mask;
    }
    return q;
}

test "gpu: quickgroup-elem KGDAG gather_mm_bf16 0-ULP parity (.mlx_safe + .mlx_stock, transpose_w=0/1, odd N, signed neg idx)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const u = catalog.metal_units.elemUnitFor("qs_fus__elem_gather_mm_bf16") orelse return error.MissingElemUnit;
    const modes = [_]qs.MathMode{ .mlx_safe, .mlx_stock };

    const CaseSpec = struct {
        m: u32,
        n: u32,
        k: u32,
        e: u32,
        lhs_rows: u32,
        has_lhs_idx: u32,
        lhs_is_u32: u32,
        has_rhs_idx: u32,
        rhs_is_u32: u32,
        transpose_w: u32,
        seed: u64,
    };
    const specs = [_]CaseSpec{
        // Standard transposed gather with u32 indices
        .{ .m = 12, .n = 64, .k = 128, .e = 5, .lhs_rows = 6, .has_lhs_idx = 1, .lhs_is_u32 = 1, .has_rhs_idx = 1, .rhs_is_u32 = 1, .transpose_w = 1, .seed = 0x1756_0001 },
        // Non-transposed, odd N=131, broadcast lhs (has_lhs_idx=2), signed negative + OOB rhs_idx
        .{ .m = 12, .n = 131, .k = 96, .e = 5, .lhs_rows = 4, .has_lhs_idx = 2, .lhs_is_u32 = 0, .has_rhs_idx = 1, .rhs_is_u32 = 0, .transpose_w = 0, .seed = 0x1756_0002 },
        // Modulo wrap (has_lhs_idx=0, has_rhs_idx=0), odd N=37, signed negative lhs fallback check
        .{ .m = 9, .n = 37, .k = 64, .e = 4, .lhs_rows = 5, .has_lhs_idx = 0, .lhs_is_u32 = 0, .has_rhs_idx = 0, .rhs_is_u32 = 0, .transpose_w = 1, .seed = 0x1756_0003 },
    };

    for (modes) |mode| {
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_fus__elem_gather_mm_bf16",
            .msl_source = u.source,
            .math_mode = mode,
        });

        for (specs) |sp| {
            var rng = test_operands.Rng.init(sp.seed);
            const x_len: usize = @as(usize, sp.lhs_rows) * sp.k;
            const w_len: usize = @as(usize, sp.e) * sp.n * sp.k;
            const y_len: usize = @as(usize, sp.m) * sp.n;

            const x_h = try allocator.alloc(u16, x_len);
            defer allocator.free(x_h);
            const w_h = try allocator.alloc(u16, w_len);
            defer allocator.free(w_h);
            const lhs_h = try allocator.alloc(u32, sp.m);
            defer allocator.free(lhs_h);
            const rhs_h = try allocator.alloc(u32, sp.m);
            defer allocator.free(rhs_h);
            const y_ref = try allocator.alloc(u16, y_len);
            defer allocator.free(y_ref);

            for (x_h) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32());
            for (w_h) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32());
            for (0..sp.m) |mi| {
                if (sp.lhs_is_u32 != 0) {
                    lhs_h[mi] = if (mi == sp.m - 1) sp.lhs_rows + 3 else @intCast((mi * 3 + 1) % sp.lhs_rows);
                } else {
                    const s: i32 = if (mi == sp.m - 1) -@as(i32, @intCast(sp.lhs_rows + 2)) else -1 - @as(i32, @intCast(mi % sp.lhs_rows));
                    lhs_h[mi] = @bitCast(s);
                }
                if (sp.rhs_is_u32 != 0) {
                    rhs_h[mi] = if (mi == sp.m - 1) sp.e + 5 else @intCast((mi * 5 + 2) % sp.e);
                } else {
                    const s: i32 = if (mi == sp.m - 1) -@as(i32, @intCast(sp.e + 4)) else -1 - @as(i32, @intCast(mi % sp.e));
                    rhs_h[mi] = @bitCast(s);
                }
            }

            // Exact 8-lane butterfly FMA reference matching Metal `.mlx_safe`/`.mlx_stock`.
            for (0..sp.m) |mi| {
                const m32: u32 = @intCast(mi);
                const xr: u32 = if (sp.has_lhs_idx == 2)
                    m32 / (sp.m / sp.lhs_rows)
                else if (sp.has_lhs_idx != 0)
                    resolveIdxRef(lhs_h, m32, sp.lhs_rows, sp.lhs_is_u32)
                else
                    m32 % sp.lhs_rows;
                const e: u32 = if (sp.has_rhs_idx != 0)
                    resolveIdxRef(rhs_h, m32, sp.e, sp.rhs_is_u32)
                else
                    m32 % sp.e;
                const x_row = x_h[@as(usize, xr) * sp.k ..][0..sp.k];
                const w_e = w_h[@as(usize, e) * sp.k * sp.n ..][0 .. @as(usize, sp.k) * sp.n];
                for (0..sp.n) |ni| {
                    var lanes: [8]f32 = @splat(0.0);
                    for (0..8) |lk| {
                        var acc: f32 = 0.0;
                        var k: usize = lk;
                        while (k < sp.k) : (k += 8) {
                            const xv = qs.bf16ToF32(x_row[k]);
                            const wv = if (sp.transpose_w != 0)
                                qs.bf16ToF32(w_e[ni * sp.k + k])
                            else
                                qs.bf16ToF32(w_e[k * sp.n + ni]);
                            acc = @mulAdd(f32, xv, wv, acc);
                        }
                        lanes[lk] = acc;
                    }
                    y_ref[mi * sp.n + ni] = qs.f32ToBf16(reduceButterfly8(lanes));
                }
            }

            var case = try test_operands.Case.init(&ctx, allocator, .{
                .seed = sp.seed ^ (@as(u64, @intCast(@intFromEnum(mode))) << 32),
            });
            defer case.deinit();

            const lhs_op = try case.input("lhs_idx", .uint32, &.{@intCast(sp.m)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = lhs_h } });
            const rhs_op = try case.input("rhs_idx", .uint32, &.{@intCast(sp.m)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = rhs_h } });
            const x_op = try case.input("x_in", .bfloat16, &.{@intCast(x_len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x_h } });
            const w_op = try case.input("w_in", .bfloat16, &.{@intCast(w_len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = w_h } });
            const y_op = try case.output("y_out", .bfloat16, &.{@intCast(y_len)}, .{ .layout = .packed_no_contract });

            const p: catalog.metal_units.ElemGatherMmParams = .{
                .m_dim = sp.m,
                .n_dim = sp.n,
                .k_dim = sp.k,
                .lhs_rows = sp.lhs_rows,
                .has_lhs_idx = sp.has_lhs_idx,
                .lhs_is_u32 = sp.lhs_is_u32,
                .num_experts = sp.e,
                .has_rhs_idx = sp.has_rhs_idx,
                .rhs_is_u32 = sp.rhs_is_u32,
                .transpose_w = sp.transpose_w,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setBufferHeld(lhs_op.gpu_buf.?.raw, lhs_op.gpu_buf.?.ownerHold().?, lhs_op.layout.byte_offset, 0);
            try enc.setBufferHeld(rhs_op.gpu_buf.?.raw, rhs_op.gpu_buf.?.ownerHold().?, rhs_op.layout.byte_offset, 1);
            try enc.setBufferHeld(x_op.gpu_buf.?.raw, x_op.gpu_buf.?.ownerHold().?, x_op.layout.byte_offset, 2);
            try enc.setBufferHeld(w_op.gpu_buf.?.raw, w_op.gpu_buf.?.ownerHold().?, w_op.layout.byte_offset, 3);
            try enc.setBufferHeld(y_op.gpu_buf.?.raw, y_op.gpu_buf.?.ownerHold().?, y_op.layout.byte_offset, 4);
            try enc.setValue(catalog.metal_units.ElemGatherMmParams, &p, 5);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ sp.m, (sp.n + 7) / 8, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try y_op.expectEqual(u16, y_ref);
            try case.finish();
        }
    }
}

test "gpu: quickgroup-elem KGDAG gather_qmm_affine_bf16 0-ULP parity (.mlx_safe + .mlx_stock, bits=4/6, odd N, guard tail)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const u = catalog.metal_units.elemUnitFor("qs_fus__elem_gather_qmm_affine_bf16") orelse return error.MissingElemUnit;
    const modes = [_]qs.MathMode{ .mlx_safe, .mlx_stock };

    const CaseSpec = struct {
        m: u32,
        n: u32,
        k: u32,
        e: u32,
        lhs_rows: u32,
        has_lhs_idx: u32,
        lhs_is_u32: u32,
        has_rhs_idx: u32,
        rhs_is_u32: u32,
        group_size: u32,
        bits: u32,
        seed: u64,
    };
    const specs = [_]CaseSpec{
        // Standard 4-bit g64 affine QMM
        .{ .m = 12, .n = 64, .k = 128, .e = 5, .lhs_rows = 6, .has_lhs_idx = 1, .lhs_is_u32 = 1, .has_rhs_idx = 1, .rhs_is_u32 = 1, .group_size = 64, .bits = 4, .seed = 0x1756_1001 },
        // 6-bit word-straddling unpack, odd N=131, broadcast lhs (has_lhs_idx=2), signed negative rhs_idx
        .{ .m = 8, .n = 131, .k = 128, .e = 5, .lhs_rows = 4, .has_lhs_idx = 2, .lhs_is_u32 = 0, .has_rhs_idx = 1, .rhs_is_u32 = 0, .group_size = 64, .bits = 6, .seed = 0x1756_1002 },
    };

    for (modes) |mode| {
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_fus__elem_gather_qmm_affine_bf16",
            .msl_source = u.source,
            .math_mode = mode,
        });

        for (specs) |sp| {
            var rng = test_operands.Rng.init(sp.seed);
            const wpr: u32 = (sp.k * sp.bits) >> 5;
            const ng: u32 = sp.k / sp.group_size;
            const mask: u32 = (@as(u32, 1) << @intCast(sp.bits)) - 1;
            const x_len: usize = @as(usize, sp.lhs_rows) * sp.k;
            const wq_len: usize = @as(usize, sp.e) * sp.n * wpr;
            const sb_len: usize = @as(usize, sp.e) * sp.n * ng;
            const y_len: usize = @as(usize, sp.m) * sp.n;

            const x_h = try allocator.alloc(u16, x_len);
            defer allocator.free(x_h);
            const wq_h = try allocator.alloc(u32, wq_len);
            defer allocator.free(wq_h);
            const sc_h = try allocator.alloc(u16, sb_len);
            defer allocator.free(sc_h);
            const bi_h = try allocator.alloc(u16, sb_len);
            defer allocator.free(bi_h);
            const lhs_h = try allocator.alloc(u32, sp.m);
            defer allocator.free(lhs_h);
            const rhs_h = try allocator.alloc(u32, sp.m);
            defer allocator.free(rhs_h);
            const y_ref = try allocator.alloc(u16, y_len);
            defer allocator.free(y_ref);

            for (x_h) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32());
            for (wq_h) |*v| v.* = @truncate(rng.nextU64());
            for (sc_h) |*v| v.* = qs.f32ToBf16(0.01 + @abs(rng.nextUnitF32()) * 0.24);
            for (bi_h) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 0.5);
            for (0..sp.m) |mi| {
                lhs_h[mi] = @intCast((mi * 3 + 1) % sp.lhs_rows);
                if (sp.rhs_is_u32 != 0) {
                    rhs_h[mi] = @intCast((mi * 5 + 2) % sp.e);
                } else {
                    const s: i32 = -1 - @as(i32, @intCast(mi % sp.e));
                    rhs_h[mi] = @bitCast(s);
                }
            }

            for (0..sp.m) |mi| {
                const m32: u32 = @intCast(mi);
                const xr: u32 = if (sp.has_lhs_idx == 2)
                    m32 / (sp.m / sp.lhs_rows)
                else if (sp.has_lhs_idx != 0)
                    resolveIdxRef(lhs_h, m32, sp.lhs_rows, sp.lhs_is_u32)
                else
                    m32 % sp.lhs_rows;
                const e: u32 = if (sp.has_rhs_idx != 0)
                    resolveIdxRef(rhs_h, m32, sp.e, sp.rhs_is_u32)
                else
                    m32 % sp.e;
                const x_row = x_h[@as(usize, xr) * sp.k ..][0..sp.k];
                for (0..sp.n) |ni| {
                    const en: usize = @as(usize, e) * sp.n + ni;
                    const w_row = wq_h[en * wpr ..][0..wpr];
                    const s_row = sc_h[en * ng ..][0..ng];
                    const b_row = bi_h[en * ng ..][0..ng];
                    var lanes: [8]f32 = @splat(0.0);
                    for (0..8) |lk| {
                        var acc: f32 = 0.0;
                        var k: u32 = @intCast(lk);
                        while (k < sp.k) : (k += 8) {
                            const g = k / sp.group_size;
                            const q = unpackBitsRef(w_row, k, sp.bits, mask);
                            const wv = @mulAdd(f32, qs.bf16ToF32(s_row[g]), @floatFromInt(q), qs.bf16ToF32(b_row[g]));
                            acc = @mulAdd(f32, qs.bf16ToF32(x_row[k]), wv, acc);
                        }
                        lanes[lk] = acc;
                    }
                    y_ref[mi * sp.n + ni] = qs.f32ToBf16(reduceButterfly8(lanes));
                }
            }

            var case = try test_operands.Case.init(&ctx, allocator, .{
                .seed = sp.seed ^ (@as(u64, @intCast(@intFromEnum(mode))) << 32),
            });
            defer case.deinit();

            const lhs_op = try case.input("lhs_idx", .uint32, &.{@intCast(sp.m)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = lhs_h } });
            const rhs_op = try case.input("rhs_idx", .uint32, &.{@intCast(sp.m)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = rhs_h } });
            const x_op = try case.input("x_in", .bfloat16, &.{@intCast(x_len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = x_h } });
            const wq_op = try case.input("w_q", .uint32, &.{@intCast(wq_len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = wq_h } });
            const sc_op = try case.input("w_scales", .bfloat16, &.{@intCast(sb_len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = sc_h } });
            const bi_op = try case.input("w_biases", .bfloat16, &.{@intCast(sb_len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = bi_h } });
            const y_op = try case.output("y_out", .bfloat16, &.{@intCast(y_len)}, .{ .layout = .packed_no_contract });

            const p: catalog.metal_units.ElemGatherQmmAffineParams = .{
                .m_dim = sp.m,
                .n_dim = sp.n,
                .k_dim = sp.k,
                .lhs_rows = sp.lhs_rows,
                .has_lhs_idx = sp.has_lhs_idx,
                .lhs_is_u32 = sp.lhs_is_u32,
                .num_experts = sp.e,
                .has_rhs_idx = sp.has_rhs_idx,
                .rhs_is_u32 = sp.rhs_is_u32,
                .group_size = sp.group_size,
                .bits = sp.bits,
            };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setBufferHeld(lhs_op.gpu_buf.?.raw, lhs_op.gpu_buf.?.ownerHold().?, lhs_op.layout.byte_offset, 0);
            try enc.setBufferHeld(rhs_op.gpu_buf.?.raw, rhs_op.gpu_buf.?.ownerHold().?, rhs_op.layout.byte_offset, 1);
            try enc.setBufferHeld(x_op.gpu_buf.?.raw, x_op.gpu_buf.?.ownerHold().?, x_op.layout.byte_offset, 2);
            try enc.setBufferHeld(wq_op.gpu_buf.?.raw, wq_op.gpu_buf.?.ownerHold().?, wq_op.layout.byte_offset, 3);
            try enc.setBufferHeld(sc_op.gpu_buf.?.raw, sc_op.gpu_buf.?.ownerHold().?, sc_op.layout.byte_offset, 4);
            try enc.setBufferHeld(bi_op.gpu_buf.?.raw, bi_op.gpu_buf.?.ownerHold().?, bi_op.layout.byte_offset, 5);
            try enc.setBufferHeld(y_op.gpu_buf.?.raw, y_op.gpu_buf.?.ownerHold().?, y_op.layout.byte_offset, 6);
            try enc.setValue(catalog.metal_units.ElemGatherQmmAffineParams, &p, 7);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ sp.m, (sp.n + 7) / 8, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try y_op.expectEqual(u16, y_ref);
            try case.finish();
        }
    }
}
