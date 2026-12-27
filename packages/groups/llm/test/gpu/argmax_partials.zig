//! `qs_llm_argmax_partials_f32` of quickgroup-llm on Metal against its CPU reference.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const test_operands = @import("qs_test_support").test_operands;

test "gpu: quickgroup-llm qs_llm_argmax_partials_f32 bit-exact parity vs llm_ref (ties, -0/+0, NaN, +/-inf, subnormals, 0xffffffff)" {
    const allocator = std.testing.allocator;
    const kg_llm = @import("quickgroup_llm");
    const fbits = struct {
        fn f(bits: u32) f32 {
            return @bitCast(bits);
        }
        fn u(val: f32) u32 {
            return @bitCast(val);
        }
    };

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_llm_argmax_partials_f32",
        .msl_source = kg_llm.ARGMAX_PARTIALS_MSL,
        .math_mode = .precise,
    });

    const pos_zero = fbits.f(0x0000_0000);
    const neg_zero = fbits.f(0x8000_0000);
    const pos_sub = fbits.f(0x0000_0001);
    const neg_sub = fbits.f(0x8000_0001);
    const pos_inf = fbits.f(0x7f80_0000);
    const neg_inf = fbits.f(0xff80_0000);
    const qnan_a = fbits.f(0x7fc0_0001);
    const qnan_b = fbits.f(0xffc0_0007);
    const snan = fbits.f(0x7f80_0001);

    const runCase = struct {
        fn call(
            c: *qs.Context,
            p_pso: qs.Pipeline,
            alloc: std.mem.Allocator,
            pval: []const f32,
            pid: []const u32,
            b: u32,
            n: u32,
        ) !void {
            const total: usize = @as(usize, b) * @as(usize, n);
            const ref_id = try alloc.alloc(u32, b);
            defer alloc.free(ref_id);
            const ref_val = try alloc.alloc(f32, b);
            defer alloc.free(ref_val);
            try @import("qs_test_support").llm_ref.greedyArgmaxPartials(pval, pid, ref_id, ref_val, b, n);

            var case = try test_operands.Case.init(c, alloc, .{
                .seed = 0x6172_6700 ^ (@as(u64, b) << 16) ^ @as(u64, n),
            });
            defer case.deinit();
            if (b == 1 or total == 1) {
                _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            }

            const val_op = try case.input("pval", .float32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = pval[0..total] },
            });
            const id_op = try case.input("pid", .uint32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = pid[0..total] },
            });
            const out_id_op = try case.output("out_id", .uint32, &.{@intCast(b)}, .{ .layout = .packed_no_contract });
            const out_val_op = try case.output("out_val", .float32, &.{@intCast(b)}, .{ .layout = .packed_no_contract });

            const params: kg_llm.ArgmaxPartialsParams = .{ .B = b, .N = n };
            var cb = try c.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), p_pso);
            try enc.setBufferHeld(val_op.gpu_buf.?.raw, val_op.gpu_buf.?.ownerHold().?, val_op.layout.byte_offset, 0);
            try enc.setBufferHeld(id_op.gpu_buf.?.raw, id_op.gpu_buf.?.ownerHold().?, id_op.layout.byte_offset, 1);
            try enc.setBufferHeld(out_id_op.gpu_buf.?.raw, out_id_op.gpu_buf.?.ownerHold().?, out_id_op.layout.byte_offset, 2);
            try enc.setBufferHeld(out_val_op.gpu_buf.?.raw, out_val_op.gpu_buf.?.ownerHold().?, out_val_op.layout.byte_offset, 3);
            try enc.setValue(kg_llm.ArgmaxPartialsParams, &params, 4);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ b, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try out_id_op.expectEqual(u32, ref_id);
            try out_val_op.expectEqual(f32, ref_val);
            try case.finish();
        }
    }.call;

    // 1. Deterministic edge-case batch (B=8, N=6):
    //    row 0: exact finite ties with unsorted IDs incl. 0xffffffff -> lowest id wins
    //    row 1: -0.0 (id=2) vs +0.0 (id=5) -> id=2 wins with -0.0 bits
    //    row 2: +0.0 (id=2) vs -0.0 (id=5) -> id=2 wins with +0.0 bits
    //    row 3: duplicate id=9 (-0.0 before +0.0) -> +0.0 wins
    //    row 4: duplicate id=9 (+0.0 before -0.0) -> +0.0 wins
    //    row 5: NaN (id=0) vs -inf (id=0xffffffff) -> -inf beats NaN
    //    row 6: all-NaN with duplicate id=5 -> lowest id, lowest raw bits
    //    row 7: +inf tie vs +subnormal vs -subnormal -> lowest id +inf wins
    {
        const pval = [_]f32{
            3.5,      4.25,     4.25,    4.25,    -1.0,   4.25,
            neg_zero, pos_zero, -1.0,    neg_inf, qnan_a, neg_sub,
            pos_zero, neg_zero, -1.0,    neg_inf, qnan_a, neg_sub,
            neg_zero, pos_zero, neg_sub, neg_inf, qnan_a, -10.0,
            pos_zero, neg_zero, neg_sub, neg_inf, qnan_a, -10.0,
            qnan_a,   neg_inf,  snan,    qnan_b,  qnan_a, snan,
            qnan_b,   snan,     qnan_a,  qnan_b,  qnan_a, snan,
            pos_sub,  pos_inf,  neg_sub, pos_inf, qnan_a, std.math.floatMax(f32),
        };
        const pid = [_]u32{
            0,  0xffff_ffff, 42, 7, 1, 99,
            2,  5,           0,  1, 3, 4,
            2,  5,           0,  1, 3, 4,
            9,  9,           1,  2, 3, 4,
            9,  9,           1,  2, 3, 4,
            0,  0xffff_ffff, 1,  2, 3, 4,
            10, 5,           5,  8, 9, 6,
            0,  100,         1,  3, 2, 4,
        };
        try runCase(&ctx, pso, allocator, &pval, &pid, 8, 6);
    }

    // 2. Boundary & full-scale sizes N = 1, 2, 3, 31, 32, 33, 255, 256, 257, 515, 3157
    //    plus reversed-row order invariance on GPU.
    const sizes = [_]u32{ 1, 2, 3, 31, 32, 33, 255, 256, 257, 515, 3157 };
    const specials = [_]f32{
        qnan_a,   qnan_b,   snan,    neg_inf, -1000.0, -1.25,  neg_sub,
        neg_zero, pos_zero, pos_sub, 1.25,    1.25,    1000.0, pos_inf,
    };
    var rng = test_operands.Rng.init(0x5153_4750_5541_5247);

    for (sizes) |n| {
        const b: u32 = 3;
        const total: usize = @as(usize, b) * @as(usize, n);
        const pv = try allocator.alloc(f32, total);
        defer allocator.free(pv);
        const pi = try allocator.alloc(u32, total);
        defer allocator.free(pi);
        const pv_rev = try allocator.alloc(f32, total);
        defer allocator.free(pv_rev);
        const pi_rev = try allocator.alloc(u32, total);
        defer allocator.free(pi_rev);

        for (0..b) |bi| {
            for (0..n) |ni| {
                const idx = bi * @as(usize, n) + ni;
                if (bi == 0) {
                    pv[idx] = specials[@intCast(rng.nextU64() % specials.len)];
                    pi[idx] = if (ni % 17 == 0) 0xffff_ffff else @intCast(rng.nextU64() % 16);
                } else if (bi == 1) {
                    pv[idx] = if (ni % 2 == 0) qnan_a else qnan_b;
                    pi[idx] = @truncate(rng.nextU64());
                } else {
                    pv[idx] = if (ni % 2 == 0) neg_zero else pos_zero;
                    pi[idx] = @intCast(rng.nextU64() % 32);
                }
            }
            for (0..n) |ni| {
                pv_rev[bi * @as(usize, n) + ni] = pv[bi * @as(usize, n) + (@as(usize, n) - 1 - ni)];
                pi_rev[bi * @as(usize, n) + ni] = pi[bi * @as(usize, n) + (@as(usize, n) - 1 - ni)];
            }
        }

        try runCase(&ctx, pso, allocator, pv, pi, b, n);
        try runCase(&ctx, pso, allocator, pv_rev, pi_rev, b, n);
    }
}
