// SPDX-License-Identifier: Apache-2.0
//! Shared baseline (`origin/main:src/metal/qs_llm.metal`) vs `quickgroup-llm` Slice 2/3/4
//! dispatch pairs and 0-ULP bit-exact comparators (zero timing code).

const std = @import("std");
const qs = @import("quicksilver");
const kg_llm = @import("quickgroup_llm");

pub const BASELINE_MAIN_MSL: []const u8 = @embedFile("baseline_main_qs_llm.metal");

pub const BitCmp = struct {
    same: bool,
    diff_count: usize,
};

pub fn randUniform(rng: *std.Random.DefaultPrng, lo: f32, hi: f32) f32 {
    return lo + rng.random().float(f32) * (hi - lo);
}

fn compileBaseline(dev: qs.Device, cache: *qs.PipelineCache, fn_name_z: [:0]const u8) !qs.Pipeline {
    return cache.getOrCompileBundle(dev, .{
        .fn_name_z = fn_name_z,
        .msl_source = BASELINE_MAIN_MSL,
        .math_mode = .precise,
    });
}

fn compileCandidate(dev: qs.Device, cache: *qs.PipelineCache, msl: []const u8, fn_name_z: [:0]const u8) !qs.Pipeline {
    return cache.getOrCompileBundle(dev, .{
        .fn_name_z = fn_name_z,
        .msl_source = msl,
        .math_mode = .precise,
    });
}

fn cmpBytes(a: []const u8, b: []const u8) BitCmp {
    if (a.len != b.len) return .{ .same = false, .diff_count = @max(a.len, b.len) };
    var diffs: usize = 0;
    for (a, b) |x, y| {
        if (x != y) diffs += 1;
    }
    return .{ .same = diffs == 0, .diff_count = diffs };
}

fn combineCmp(a: BitCmp, b: BitCmp) BitCmp {
    return .{ .same = a.same and b.same, .diff_count = a.diff_count + b.diff_count };
}

pub fn runSlice2RmsOnly(comptime Runner: type, allocator: std.mem.Allocator) !void {
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 256 * 1024 * 1024);
    defer arena.deinit();
    var rng = std.Random.DefaultPrng.init(0x5152_0002);

    // 1. qs_llm_rmsnorm_residual_bf16 (vec8 H=2048 <=2048 fast path, vec8 H=4096 >2048 path, scalar H=300 path)
    inline for ([_]struct { key: []const u8, M: u32, H: u32, has_w: bool }{
        .{ .key = "s2_rmsnorm_res_m1_h4096_w", .M = 1, .H = 4096, .has_w = true },
        .{ .key = "s2_rmsnorm_res_m64_h4096_w", .M = 64, .H = 4096, .has_w = true },
        .{ .key = "s2_rmsnorm_res_m64_h2048_w", .M = 64, .H = 2048, .has_w = true },
        .{ .key = "s2_rmsnorm_res_m16_h300_now", .M = 16, .H = 300, .has_w = false },
    }) |cfg| {
        arena.reset();
        const x = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.H) }, .bfloat16);
        const res = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.H) }, .bfloat16);
        const w = try arena.allocTensor(&.{@intCast(cfg.H)}, .bfloat16);
        const xo_a = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.H) }, .bfloat16);
        const no_a = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.H) }, .bfloat16);
        const xo_b = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.H) }, .bfloat16);
        const no_b = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.H) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (res.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.25, 2.0));

        const pso_a = try compileBaseline(ctx.dev, &ctx.pipelines, "qs_llm_rmsnorm_residual_bf16");
        const pso_b = try compileCandidate(ctx.dev, &ctx.pipelines, kg_llm.CORE_MSL, "qs_llm_rmsnorm_residual_bf16");
        const params: kg_llm.RmsResParams = .{ .M = cfg.M, .H = cfg.H, .eps = 1e-6, .has_weight = if (cfg.has_w) 1 else 0 };

        const Ctx = struct {
            ctx: *qs.Context,
            pso_a: qs.Pipeline,
            pso_b: qs.Pipeline,
            x: qs.Tensor,
            res: qs.Tensor,
            w: qs.Tensor,
            xo_a: qs.Tensor,
            no_a: qs.Tensor,
            xo_b: qs.Tensor,
            no_b: qs.Tensor,
            params: kg_llm.RmsResParams,
            fn runCtrl(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_a);
                try enc.setTensorReadOnly(self.x, 0);
                try enc.setTensorReadOnly(self.res, 1);
                try enc.setTensorReadOnly(self.w, 2);
                try enc.setTensor(self.xo_a, 3);
                try enc.setTensor(self.no_a, 4);
                try enc.setValue(kg_llm.RmsResParams, &self.params, 5);
                try enc.dispatchThreadgroups(.{ self.params.M, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runCand(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_b);
                try enc.setTensorReadOnly(self.x, 0);
                try enc.setTensorReadOnly(self.res, 1);
                try enc.setTensorReadOnly(self.w, 2);
                try enc.setTensor(self.xo_b, 3);
                try enc.setTensor(self.no_b, 4);
                try enc.setValue(kg_llm.RmsResParams, &self.params, 5);
                try enc.dispatchThreadgroups(.{ self.params.M, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn check(self: *@This()) BitCmp {
                return combineCmp(
                    cmpBytes(std.mem.sliceAsBytes(self.xo_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.xo_b.hostSlice(u16).?)),
                    cmpBytes(std.mem.sliceAsBytes(self.no_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.no_b.hostSlice(u16).?)),
                );
            }
        };
        var c: Ctx = .{
            .ctx = &ctx,
            .pso_a = pso_a,
            .pso_b = pso_b,
            .x = x,
            .res = res,
            .w = w,
            .xo_a = xo_a,
            .no_a = no_a,
            .xo_b = xo_b,
            .no_b = no_b,
            .params = params,
        };
        try Runner.runPair(cfg.key, "bf16", &c, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        if (cfg.H == 4096) {
            const pso_a2 = try compileCandidate(ctx.dev, &ctx.pipelines, BASELINE_MAIN_MSL ++ "\n// distinct_pso_diag\n", "qs_llm_rmsnorm_residual_bf16");
            var swapped = c;
            swapped.pso_a = pso_b;
            swapped.pso_b = pso_a;
            try Runner.runPair(if (cfg.M == 1) "s2_rmsnorm_res_m1_h4096_w_swapped" else "s2_rmsnorm_res_m64_h4096_w_swapped", "bf16", &swapped, Ctx.runCtrl, Ctx.runCand, Ctx.check);
            var two_pso = c;
            two_pso.pso_b = pso_a2;
            try Runner.runPair(if (cfg.M == 1) "s2_rmsnorm_res_m1_h4096_w_2pso_same" else "s2_rmsnorm_res_m64_h4096_w_2pso_same", "bf16", &two_pso, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        }
        if (cfg.M == 1) {
            var sr = c;
            sr.pso_b = pso_a;
            try Runner.runPair("s2_rmsnorm_res_m1_h4096_w_selfrace", "bf16", &sr, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        }
    }
}

pub fn runSlice2(comptime Runner: type, allocator: std.mem.Allocator) !void {
    try runSlice2RmsOnly(Runner, allocator);
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 256 * 1024 * 1024);
    defer arena.deinit();
    var rng = std.Random.DefaultPrng.init(0x5152_0002);

    // 2. qs_llm_fused_gate_up_bf16 (SwiGLU & GeGLU, multiples & non-multiples)
    inline for ([_]struct { key: []const u8, M: u32, I: u32, mode: u32 }{
        .{ .key = "s2_swiglu_m1_i6144", .M = 1, .I = 6144, .mode = 0 },
        .{ .key = "s2_swiglu_m64_i6144", .M = 64, .I = 6144, .mode = 0 },
        .{ .key = "s2_geglu_m64_i6144", .M = 64, .I = 6144, .mode = 1 },
        .{ .key = "s2_swiglu_m5_i300", .M = 5, .I = 300, .mode = 0 },
    }) |cfg| {
        arena.reset();
        const gu = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(2 * cfg.I) }, .bfloat16);
        const out_a = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.I) }, .bfloat16);
        const out_b = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.I) }, .bfloat16);
        for (gu.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -4.0, 4.0));
        gu.hostSlice(u16).?[0] = qs.f32ToBf16(-90.0);

        const pso_a = try compileBaseline(ctx.dev, &ctx.pipelines, "qs_llm_fused_gate_up_bf16");
        const pso_b = try compileCandidate(ctx.dev, &ctx.pipelines, kg_llm.TRANSCENDENTAL_MSL, "qs_llm_fused_gate_up_bf16");
        const params: kg_llm.GateUpParams = .{ .M = cfg.M, .I = cfg.I, .mode = cfg.mode, ._pad = 0 };
        const tg_x: u32 = @min(cfg.I, 256);
        const groups_x: u32 = (cfg.I + tg_x - 1) / tg_x;

        const Ctx = struct {
            ctx: *qs.Context,
            pso_a: qs.Pipeline,
            pso_b: qs.Pipeline,
            gu: qs.Tensor,
            out_a: qs.Tensor,
            out_b: qs.Tensor,
            params: kg_llm.GateUpParams,
            tg_x: u32,
            groups_x: u32,
            fn runCtrl(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_a);
                try enc.setTensorReadOnly(self.gu, 0);
                try enc.setTensor(self.out_a, 1);
                try enc.setValue(kg_llm.GateUpParams, &self.params, 2);
                try enc.dispatchThreads(.{ self.params.I, self.params.M, 1 }, .{ self.tg_x, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runCand(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_b);
                try enc.setTensorReadOnly(self.gu, 0);
                try enc.setTensor(self.out_b, 1);
                try enc.setValue(kg_llm.GateUpParams, &self.params, 2);
                try enc.dispatchThreads(.{ self.params.I, self.params.M, 1 }, .{ self.tg_x, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn check(self: *@This()) BitCmp {
                return cmpBytes(std.mem.sliceAsBytes(self.out_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.out_b.hostSlice(u16).?));
            }
        };
        var c: Ctx = .{
            .ctx = &ctx,
            .pso_a = pso_a,
            .pso_b = pso_b,
            .gu = gu,
            .out_a = out_a,
            .out_b = out_b,
            .params = params,
            .tg_x = tg_x,
            .groups_x = groups_x,
        };
        try Runner.runPair(cfg.key, "bf16", &c, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        if (cfg.M == 5 and cfg.I == 300) {
            var sr = c;
            sr.pso_b = pso_a;
            try Runner.runPair("s2_swiglu_m5_i300_selfrace", "bf16", &sr, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        }
    }

    // 3. qs_llm_moe_route_topk_bf16 & qs_llm_moe_route_topk_bf16_out_bf16
    inline for ([_]struct { key: []const u8, M: u32, E: u32, K: u32, use_sig: u32, has_bias: u32, out_bf16: bool }{
        .{ .key = "s2_moe_route_f32_sm_m1_e256_k8", .M = 1, .E = 256, .K = 8, .use_sig = 0, .has_bias = 0, .out_bf16 = false },
        .{ .key = "s2_moe_route_f32_sm_m64_e256_k8", .M = 64, .E = 256, .K = 8, .use_sig = 0, .has_bias = 0, .out_bf16 = false },
        .{ .key = "s2_moe_route_f32_sig_m64_e256_k8", .M = 64, .E = 256, .K = 8, .use_sig = 1, .has_bias = 1, .out_bf16 = false },
        .{ .key = "s2_moe_route_bf16_m1_e256_k8", .M = 1, .E = 256, .K = 8, .use_sig = 0, .has_bias = 0, .out_bf16 = true },
        .{ .key = "s2_moe_route_bf16_m64_e256_k8", .M = 64, .E = 256, .K = 8, .use_sig = 0, .has_bias = 0, .out_bf16 = true },
    }) |cfg| {
        arena.reset();
        const logits = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.E) }, .bfloat16);
        const bias = try arena.allocTensor(&.{@intCast(cfg.E)}, .float32);
        const ids_a = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.K) }, .int32);
        const ids_b = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.K) }, .int32);
        const w_dt: qs.DType = if (cfg.out_bf16) .bfloat16 else .float32;
        const w_a = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.K) }, w_dt);
        const w_b = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.K) }, w_dt);
        for (logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
        for (bias.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -0.5, 0.5);

        const fn_name: [:0]const u8 = if (cfg.out_bf16) "qs_llm_moe_route_topk_bf16_out_bf16" else "qs_llm_moe_route_topk_bf16";
        const pso_a = try compileBaseline(ctx.dev, &ctx.pipelines, fn_name);
        const pso_b = try compileCandidate(ctx.dev, &ctx.pipelines, kg_llm.TRANSCENDENTAL_MSL, fn_name);
        const params: kg_llm.MoeRouteParams = .{
            .M = cfg.M,
            .E = cfg.E,
            .K = cfg.K,
            .use_sigmoid = cfg.use_sig,
            .has_bias = cfg.has_bias,
            .renorm = 1,
            .route_scale = 1.0,
            ._pad = 0,
        };
        const Ctx = struct {
            ctx: *qs.Context,
            pso_a: qs.Pipeline,
            pso_b: qs.Pipeline,
            logits: qs.Tensor,
            bias: qs.Tensor,
            ids_a: qs.Tensor,
            ids_b: qs.Tensor,
            w_a: qs.Tensor,
            w_b: qs.Tensor,
            params: kg_llm.MoeRouteParams,
            out_bf16: bool,
            fn runCtrl(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_a);
                try enc.setTensorReadOnly(self.logits, 0);
                try enc.setTensorReadOnly(self.bias, 1);
                try enc.setTensor(self.ids_a, 2);
                try enc.setTensor(self.w_a, 3);
                try enc.setValue(kg_llm.MoeRouteParams, &self.params, 4);
                try enc.dispatchThreadgroups(.{ self.params.M, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runCand(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_b);
                try enc.setTensorReadOnly(self.logits, 0);
                try enc.setTensorReadOnly(self.bias, 1);
                try enc.setTensor(self.ids_b, 2);
                try enc.setTensor(self.w_b, 3);
                try enc.setValue(kg_llm.MoeRouteParams, &self.params, 4);
                try enc.dispatchThreadgroups(.{ self.params.M, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn check(self: *@This()) BitCmp {
                const c1 = cmpBytes(std.mem.sliceAsBytes(self.ids_a.hostSlice(i32).?), std.mem.sliceAsBytes(self.ids_b.hostSlice(i32).?));
                const c2 = if (self.out_bf16)
                    cmpBytes(std.mem.sliceAsBytes(self.w_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.w_b.hostSlice(u16).?))
                else
                    cmpBytes(std.mem.sliceAsBytes(self.w_a.hostSlice(f32).?), std.mem.sliceAsBytes(self.w_b.hostSlice(f32).?));
                return combineCmp(c1, c2);
            }
        };
        var c: Ctx = .{
            .ctx = &ctx,
            .pso_a = pso_a,
            .pso_b = pso_b,
            .logits = logits,
            .bias = bias,
            .ids_a = ids_a,
            .ids_b = ids_b,
            .w_a = w_a,
            .w_b = w_b,
            .params = params,
            .out_bf16 = cfg.out_bf16,
        };
        try Runner.runPair(cfg.key, if (cfg.out_bf16) "bf16" else "f32", &c, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        if (cfg.M == 1) {
            var sr = c;
            sr.pso_b = pso_a;
            const sr_key = if (cfg.out_bf16) "s2_moe_route_bf16_m1_e256_k8_selfrace" else "s2_moe_route_f32_sm_m1_e256_k8_selfrace";
            try Runner.runPair(sr_key, if (cfg.out_bf16) "bf16" else "f32", &sr, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        }
    }
}

pub fn runSlice3(comptime Runner: type, allocator: std.mem.Allocator) !void {
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 256 * 1024 * 1024);
    defer arena.deinit();
    var rng = std.Random.DefaultPrng.init(0x5153_0003);

    // 1. qs_llm_rope_paged_kv_bf16
    inline for ([_]struct { key: []const u8, M: u32, HQ: u32, HKV: u32, D: u32, rope_dims: u32 }{
        .{ .key = "s3_rope_paged_kv_m1_hq32_hkv8_d128", .M = 1, .HQ = 32, .HKV = 8, .D = 128, .rope_dims = 64 },
        .{ .key = "s3_rope_paged_kv_m64_hq32_hkv8_d128", .M = 64, .HQ = 32, .HKV = 8, .D = 128, .rope_dims = 128 },
    }) |cfg| {
        arena.reset();
        const total_slots: u32 = cfg.M + 8;
        const row_stride = (cfg.HQ + 2 * cfg.HKV) * cfg.D;
        const qkv = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(row_stride) }, .bfloat16);
        const qw = try arena.allocTensor(&.{@intCast(cfg.D)}, .bfloat16);
        const kw = try arena.allocTensor(&.{@intCast(cfg.D)}, .bfloat16);
        const pos = try arena.allocTensor(&.{@intCast(cfg.M)}, .int32);
        const slots = try arena.allocTensor(&.{@intCast(cfg.M)}, .int32);
        const qo_a = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.HQ), @intCast(cfg.D) }, .bfloat16);
        const kc_a = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(cfg.HKV), @intCast(cfg.D) }, .bfloat16);
        const vc_a = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(cfg.HKV), @intCast(cfg.D) }, .bfloat16);
        const qo_b = try arena.allocTensor(&.{ @intCast(cfg.M), @intCast(cfg.HQ), @intCast(cfg.D) }, .bfloat16);
        const kc_b = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(cfg.HKV), @intCast(cfg.D) }, .bfloat16);
        const vc_b = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(cfg.HKV), @intCast(cfg.D) }, .bfloat16);
        for (qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (qw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (kw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (pos.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i * 5 + 3);
        for (slots.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i + 2);
        @memset(kc_a.hostSlice(u16).?, 0);
        @memset(vc_a.hostSlice(u16).?, 0);
        @memset(kc_b.hostSlice(u16).?, 0);
        @memset(vc_b.hostSlice(u16).?, 0);

        const pso_a = try compileBaseline(ctx.dev, &ctx.pipelines, "qs_llm_rope_paged_kv_bf16");
        const pso_b = try compileCandidate(ctx.dev, &ctx.pipelines, kg_llm.TRANSCENDENTAL_MSL, "qs_llm_rope_paged_kv_bf16");
        const params: kg_llm.RopeKvParams = .{
            .M = cfg.M,
            .HQ = cfg.HQ,
            .HKV = cfg.HKV,
            .D = cfg.D,
            .rope_dims = cfg.rope_dims,
            .traditional = 0,
            .has_qk_norm = 1,
            .total_slots = total_slots,
            .eps = 1e-6,
            .log_theta = @floatCast(@log(@as(f64, 10000.0))),
            .pos_scale = 1.0,
            ._pad = 0,
        };
        const Ctx = struct {
            ctx: *qs.Context,
            pso_a: qs.Pipeline,
            pso_b: qs.Pipeline,
            qkv: qs.Tensor,
            qw: qs.Tensor,
            kw: qs.Tensor,
            pos: qs.Tensor,
            slots: qs.Tensor,
            qo_a: qs.Tensor,
            kc_a: qs.Tensor,
            vc_a: qs.Tensor,
            qo_b: qs.Tensor,
            kc_b: qs.Tensor,
            vc_b: qs.Tensor,
            params: kg_llm.RopeKvParams,
            fn runCtrl(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_a);
                try enc.setTensor(self.qkv, 0);
                try enc.setTensor(self.qw, 1);
                try enc.setTensor(self.kw, 2);
                try enc.setTensor(self.pos, 3);
                try enc.setTensor(self.slots, 4);
                try enc.setTensor(self.qo_a, 5);
                try enc.setTensor(self.kc_a, 6);
                try enc.setTensor(self.vc_a, 7);
                try enc.setValue(kg_llm.RopeKvParams, &self.params, 8);
                try enc.dispatchThreadgroups(.{ self.params.HQ + self.params.HKV, self.params.M, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runCand(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_b);
                try enc.setTensor(self.qkv, 0);
                try enc.setTensor(self.qw, 1);
                try enc.setTensor(self.kw, 2);
                try enc.setTensor(self.pos, 3);
                try enc.setTensor(self.slots, 4);
                try enc.setTensor(self.qo_b, 5);
                try enc.setTensor(self.kc_b, 6);
                try enc.setTensor(self.vc_b, 7);
                try enc.setValue(kg_llm.RopeKvParams, &self.params, 8);
                try enc.dispatchThreadgroups(.{ self.params.HQ + self.params.HKV, self.params.M, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn check(self: *@This()) BitCmp {
                return combineCmp(
                    cmpBytes(std.mem.sliceAsBytes(self.qo_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.qo_b.hostSlice(u16).?)),
                    combineCmp(
                        cmpBytes(std.mem.sliceAsBytes(self.kc_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.kc_b.hostSlice(u16).?)),
                        cmpBytes(std.mem.sliceAsBytes(self.vc_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.vc_b.hostSlice(u16).?)),
                    ),
                );
            }
        };
        var c: Ctx = .{
            .ctx = &ctx,
            .pso_a = pso_a,
            .pso_b = pso_b,
            .qkv = qkv,
            .qw = qw,
            .kw = kw,
            .pos = pos,
            .slots = slots,
            .qo_a = qo_a,
            .kc_a = kc_a,
            .vc_a = vc_a,
            .qo_b = qo_b,
            .kc_b = kc_b,
            .vc_b = vc_b,
            .params = params,
        };
        try Runner.runPair(cfg.key, "bf16", &c, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        const pso_a2 = try compileCandidate(ctx.dev, &ctx.pipelines, BASELINE_MAIN_MSL ++ "\n// distinct_pso_s3_kv\n", "qs_llm_rope_paged_kv_bf16");
        var two_pso = c;
        two_pso.pso_b = pso_a2;
        try Runner.runPair(if (cfg.M == 1) "s3_rope_paged_kv_m1_hq32_hkv8_d128_2pso_same" else "s3_rope_paged_kv_m64_hq32_hkv8_d128_2pso_same", "bf16", &two_pso, Ctx.runCtrl, Ctx.runCand, Ctx.check);
    }

    // 2. qs_llm_rope_positions_bf16 & _f32
    inline for ([_]struct { key: []const u8, B: u32, H: u32, S: u32, D: u32, dims: u32, is_f32: bool }{
        .{ .key = "s3_rope_pos_bf16_b1_h32_s64_d128", .B = 1, .H = 32, .S = 64, .D = 128, .dims = 128, .is_f32 = false },
        .{ .key = "s3_rope_pos_bf16_b2_h8_s7_d160_part", .B = 2, .H = 8, .S = 7, .D = 160, .dims = 64, .is_f32 = false },
        .{ .key = "s3_rope_pos_f32_b1_h32_s64_d128", .B = 1, .H = 32, .S = 64, .D = 128, .dims = 128, .is_f32 = true },
    }) |cfg| {
        arena.reset();
        const dt: qs.DType = if (cfg.is_f32) .float32 else .bfloat16;
        const x = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.H), @intCast(cfg.S), @intCast(cfg.D) }, dt);
        const pos = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.S) }, .int32);
        const o_a = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.H), @intCast(cfg.S), @intCast(cfg.D) }, dt);
        const o_b = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.H), @intCast(cfg.S), @intCast(cfg.D) }, dt);
        if (cfg.is_f32) {
            for (x.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -2.0, 2.0);
        } else {
            for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        }
        for (pos.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast(i * 3 + 1);

        const fn_name: [:0]const u8 = if (cfg.is_f32) "qs_llm_rope_positions_f32" else "qs_llm_rope_positions_bf16";
        const pso_a = try compileBaseline(ctx.dev, &ctx.pipelines, fn_name);
        const pso_b = try compileCandidate(ctx.dev, &ctx.pipelines, kg_llm.TRANSCENDENTAL_MSL, fn_name);
        const total_work: u32 = (cfg.dims >> 1) + (cfg.D - cfg.dims);
        const tg_x: u32 = @min(total_work, 64);
        const tg_y: u32 = @min(cfg.S, 256 / tg_x);
        const gx: u32 = (total_work + tg_x - 1) / tg_x;
        const gy: u32 = (cfg.S + tg_y - 1) / tg_y;
        const inv_freq: f32 = @floatCast(-2.0 * std.math.log2(@as(f64, 10000.0)) / @as(f64, @floatFromInt(cfg.dims)));
        const params: kg_llm.RopePositionsParams = .{
            .B = cfg.B,
            .H = cfg.H,
            .S = cfg.S,
            .D = cfg.D,
            .dims = cfg.dims,
            .traditional = 0,
            .scale = 1.0,
            .inv_freq_scale = inv_freq,
            .x_sb = @as(u64, cfg.H) * cfg.S * cfg.D,
            .x_sh = @as(u64, cfg.S) * cfg.D,
            .x_ss = cfg.D,
            .o_sb = @as(u64, cfg.H) * cfg.S * cfg.D,
            .o_sh = @as(u64, cfg.S) * cfg.D,
            .o_ss = cfg.D,
            .pos_sb = cfg.S,
        };
        const Ctx = struct {
            ctx: *qs.Context,
            pso_a: qs.Pipeline,
            pso_b: qs.Pipeline,
            x: qs.Tensor,
            pos: qs.Tensor,
            o_a: qs.Tensor,
            o_b: qs.Tensor,
            params: kg_llm.RopePositionsParams,
            total_work: u32,
            tg_x: u32,
            tg_y: u32,
            gx: u32,
            gy: u32,
            is_f32: bool,
            fn runCtrl(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_a);
                try enc.setTensorReadOnly(self.x, 0);
                try enc.setTensorReadOnly(self.pos, 1);
                try enc.setTensor(self.o_a, 2);
                try enc.setValue(kg_llm.RopePositionsParams, &self.params, 3);
                try enc.dispatchThreads(.{ self.total_work, self.params.S, self.params.B * self.params.H }, .{ self.tg_x, self.tg_y, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runCand(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_b);
                try enc.setTensorReadOnly(self.x, 0);
                try enc.setTensorReadOnly(self.pos, 1);
                try enc.setTensor(self.o_b, 2);
                try enc.setValue(kg_llm.RopePositionsParams, &self.params, 3);
                try enc.dispatchThreads(.{ self.total_work, self.params.S, self.params.B * self.params.H }, .{ self.tg_x, self.tg_y, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn check(self: *@This()) BitCmp {
                return if (self.is_f32)
                    cmpBytes(std.mem.sliceAsBytes(self.o_a.hostSlice(f32).?), std.mem.sliceAsBytes(self.o_b.hostSlice(f32).?))
                else
                    cmpBytes(std.mem.sliceAsBytes(self.o_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.o_b.hostSlice(u16).?));
            }
        };
        var c: Ctx = .{
            .ctx = &ctx,
            .pso_a = pso_a,
            .pso_b = pso_b,
            .x = x,
            .pos = pos,
            .o_a = o_a,
            .o_b = o_b,
            .params = params,
            .total_work = total_work,
            .tg_x = tg_x,
            .tg_y = tg_y,
            .gx = gx,
            .gy = gy,
            .is_f32 = cfg.is_f32,
        };
        try Runner.runPair(cfg.key, if (cfg.is_f32) "f32" else "bf16", &c, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        if (cfg.is_f32) {
            const pso_a2 = try compileCandidate(ctx.dev, &ctx.pipelines, BASELINE_MAIN_MSL ++ "\n// distinct_pso_s3_pos\n", fn_name);
            var two_pso = c;
            two_pso.pso_b = pso_a2;
            try Runner.runPair("s3_rope_pos_f32_b1_h32_s64_d128_2pso_same", "f32", &two_pso, Ctx.runCtrl, Ctx.runCand, Ctx.check);
        }
    }
}

pub fn runSlice4(comptime Runner: type, allocator: std.mem.Allocator) !void {
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 256 * 1024 * 1024);
    defer arena.deinit();
    var rng = std.Random.DefaultPrng.init(0x5154_0004);

    // 1. qs_llm_paged_gqa_attn_bf16
    inline for ([_]struct { key: []const u8, B: u32, SQ: u32, HQ: u32, HKV: u32, D: u32, seq_len: u32, softcap: f32 }{
        .{ .key = "s4_paged_gqa_b1_sq1_hq32_hkv8_d128_sl1024", .B = 1, .SQ = 1, .HQ = 32, .HKV = 8, .D = 128, .seq_len = 1024, .softcap = 0.0 },
        .{ .key = "s4_paged_gqa_b4_sq4_hq32_hkv8_d128_sl512_cap", .B = 4, .SQ = 4, .HQ = 32, .HKV = 8, .D = 128, .seq_len = 512, .softcap = 30.0 },
    }) |cfg| {
        arena.reset();
        const page_size: u32 = 16;
        const max_pages: u32 = (cfg.seq_len + page_size - 1) / page_size;
        const num_pages: u32 = cfg.B * max_pages;
        const q = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.SQ), @intCast(cfg.HQ), @intCast(cfg.D) }, .bfloat16);
        const kc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(cfg.HKV), @intCast(cfg.D) }, .bfloat16);
        const vc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(cfg.HKV), @intCast(cfg.D) }, .bfloat16);
        const bt = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(max_pages) }, .int32);
        const sl = try arena.allocTensor(&.{@intCast(cfg.B)}, .int32);
        const o_a = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.SQ), @intCast(cfg.HQ), @intCast(cfg.D) }, .bfloat16);
        const o_b = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.SQ), @intCast(cfg.HQ), @intCast(cfg.D) }, .bfloat16);
        for (q.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (kc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (vc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (bt.hostSlice(i32).?, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % num_pages);
        for (sl.hostSlice(i32).?) |*v| v.* = @intCast(cfg.seq_len);

        const pso_a = try compileBaseline(ctx.dev, &ctx.pipelines, "qs_llm_paged_gqa_attn_bf16");
        const pso_b = try compileCandidate(ctx.dev, &ctx.pipelines, kg_llm.TRANSCENDENTAL_MSL, "qs_llm_paged_gqa_attn_bf16");
        const params: kg_llm.PagedAttnParams = .{
            .B = cfg.B,
            .SQ = cfg.SQ,
            .HQ = cfg.HQ,
            .HKV = cfg.HKV,
            .D = cfg.D,
            .page_size = page_size,
            .max_pages = max_pages,
            .is_causal = 1,
            .window_size = 0,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.D))),
            .softcap = cfg.softcap,
            .num_pages = num_pages,
        };
        const Ctx = struct {
            ctx: *qs.Context,
            pso_a: qs.Pipeline,
            pso_b: qs.Pipeline,
            q: qs.Tensor,
            kc: qs.Tensor,
            vc: qs.Tensor,
            bt: qs.Tensor,
            sl: qs.Tensor,
            o_a: qs.Tensor,
            o_b: qs.Tensor,
            params: kg_llm.PagedAttnParams,
            fn runCtrl(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_a);
                try enc.setTensor(self.q, 0);
                try enc.setTensor(self.kc, 1);
                try enc.setTensor(self.vc, 2);
                try enc.setTensor(self.bt, 3);
                try enc.setTensor(self.sl, 4);
                try enc.setTensor(self.o_a, 5);
                try enc.setValue(kg_llm.PagedAttnParams, &self.params, 6);
                try enc.dispatchThreadgroups(.{ self.params.SQ, self.params.HQ, self.params.B }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runCand(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_b);
                try enc.setTensor(self.q, 0);
                try enc.setTensor(self.kc, 1);
                try enc.setTensor(self.vc, 2);
                try enc.setTensor(self.bt, 3);
                try enc.setTensor(self.sl, 4);
                try enc.setTensor(self.o_b, 5);
                try enc.setValue(kg_llm.PagedAttnParams, &self.params, 6);
                try enc.dispatchThreadgroups(.{ self.params.SQ, self.params.HQ, self.params.B }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn check(self: *@This()) BitCmp {
                return cmpBytes(std.mem.sliceAsBytes(self.o_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.o_b.hostSlice(u16).?));
            }
        };
        var c: Ctx = .{
            .ctx = &ctx,
            .pso_a = pso_a,
            .pso_b = pso_b,
            .q = q,
            .kc = kc,
            .vc = vc,
            .bt = bt,
            .sl = sl,
            .o_a = o_a,
            .o_b = o_b,
            .params = params,
        };
        try Runner.runPair(cfg.key, "bf16", &c, Ctx.runCtrl, Ctx.runCand, Ctx.check);
    }

    // 2. qs_llm_dense_gqa_attn_bf16
    inline for ([_]struct { key: []const u8, B: u32, HQ: u32, HKV: u32, SQ: u32, SK: u32, D: u32, softcap: f32 }{
        .{ .key = "s4_dense_gqa_b1_sq16_sk1024_hq32_hkv8_d128", .B = 1, .HQ = 32, .HKV = 8, .SQ = 16, .SK = 1024, .D = 128, .softcap = 0.0 },
        .{ .key = "s4_dense_gqa_b2_sq4_sk512_hq32_hkv8_d128_cap", .B = 2, .HQ = 32, .HKV = 8, .SQ = 4, .SK = 512, .D = 128, .softcap = 30.0 },
    }) |cfg| {
        arena.reset();
        const q = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.HQ), @intCast(cfg.SQ), @intCast(cfg.D) }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.HKV), @intCast(cfg.SK), @intCast(cfg.D) }, .bfloat16);
        const v_t = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.HKV), @intCast(cfg.SK), @intCast(cfg.D) }, .bfloat16);
        const o_a = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.HQ), @intCast(cfg.SQ), @intCast(cfg.D) }, .bfloat16);
        const o_b = try arena.allocTensor(&.{ @intCast(cfg.B), @intCast(cfg.HQ), @intCast(cfg.SQ), @intCast(cfg.D) }, .bfloat16);
        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (v_t.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));

        const pso_a = try compileBaseline(ctx.dev, &ctx.pipelines, "qs_llm_dense_gqa_attn_bf16");
        const pso_b = try compileCandidate(ctx.dev, &ctx.pipelines, kg_llm.TRANSCENDENTAL_MSL, "qs_llm_dense_gqa_attn_bf16");
        const params: kg_llm.DenseAttnParams = .{
            .B = cfg.B,
            .HQ = cfg.HQ,
            .HKV = cfg.HKV,
            .SQ = cfg.SQ,
            .SK = cfg.SK,
            .D = cfg.D,
            .causal_offset = cfg.SK - cfg.SQ,
            .is_causal = 1,
            .window_size = 0,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.D))),
            .softcap = cfg.softcap,
            ._pad = 0,
            .k_sb = @as(u64, cfg.HKV) * cfg.SK * cfg.D,
            .k_sh = @as(u64, cfg.SK) * cfg.D,
            .k_ss = cfg.D,
            .v_sb = @as(u64, cfg.HKV) * cfg.SK * cfg.D,
            .v_sh = @as(u64, cfg.SK) * cfg.D,
            .v_ss = cfg.D,
        };
        const Ctx = struct {
            ctx: *qs.Context,
            pso_a: qs.Pipeline,
            pso_b: qs.Pipeline,
            q: qs.Tensor,
            k: qs.Tensor,
            v_t: qs.Tensor,
            o_a: qs.Tensor,
            o_b: qs.Tensor,
            params: kg_llm.DenseAttnParams,
            fn runCtrl(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_a);
                try enc.setTensorReadOnly(self.q, 0);
                try enc.setTensorReadOnly(self.k, 1);
                try enc.setTensorReadOnly(self.v_t, 2);
                try enc.setTensor(self.o_a, 3);
                try enc.setValue(kg_llm.DenseAttnParams, &self.params, 4);
                try enc.dispatchThreadgroups(.{ self.params.SQ, self.params.HQ, self.params.B }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runCand(self: *@This()) anyerror!void {
                var cb = try self.ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                enc.setPipeline(self.pso_b);
                try enc.setTensorReadOnly(self.q, 0);
                try enc.setTensorReadOnly(self.k, 1);
                try enc.setTensorReadOnly(self.v_t, 2);
                try enc.setTensor(self.o_b, 3);
                try enc.setValue(kg_llm.DenseAttnParams, &self.params, 4);
                try enc.dispatchThreadgroups(.{ self.params.SQ, self.params.HQ, self.params.B }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn check(self: *@This()) BitCmp {
                return cmpBytes(std.mem.sliceAsBytes(self.o_a.hostSlice(u16).?), std.mem.sliceAsBytes(self.o_b.hostSlice(u16).?));
            }
        };
        var c: Ctx = .{
            .ctx = &ctx,
            .pso_a = pso_a,
            .pso_b = pso_b,
            .q = q,
            .k = k,
            .v_t = v_t,
            .o_a = o_a,
            .o_b = o_b,
            .params = params,
        };
        try Runner.runPair(cfg.key, "bf16", &c, Ctx.runCtrl, Ctx.runCand, Ctx.check);
    }
}
