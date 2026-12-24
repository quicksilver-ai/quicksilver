// SPDX-License-Identifier: Apache-2.0
//! GPU time of an MLP's `gate`, `up` and activation as the `mlx_*` layer sends them today, against a fused kernel.
//!
//! One layer of each arm, in a concurrent encoder; `|` is a barrier:
//! - `today`: gate + up | our prebuilt activation | down_proj |. For Gemma 3: gate + up | gelu | multiply | down_proj |.
//! - `mlx`:   the same with the kernels of stock MLX 0.33.0, in the order of a trace. For Gemma 3:
//!            gate | clip | cube + up | tanh | multiply | down_proj |.
//! - `fused`: gate + up + SwiGLU in one dispatch | down_proj |. For Gemma 3 the matmuls stay separate and only the two
//!            elementwise operations are one kernel: gate + up | gelu * up | down_proj |.
//! - `noact`: gate + up | down_proj |, so without any activation. No fusion can save more than `today` minus this.
//!
//! The same kernel can run several percent faster or slower from one compiled pipeline to the next, so one pipeline per
//! kernel decides nothing. Every kernel is compiled `SETS` times, in shuffled order, and set `i` times all arms with
//! copy `i` of each kernel. The PIPE lines give every set; the ARM and SAVED lines the medians over the sets. gate, up
//! and down_proj run one pipeline, which is copy `i` in every arm.
//!
//! Every layer has its own weights, so no arm finds them in a cache. A round runs the arms in mirrored order, and a
//! round's saving compares the two runs of each arm in it. `-Dbench-dry=true` checks the bits with two sets and prints
//! no times.

const std = @import("std");
const qs = @import("quicksilver");
const options = @import("bench_options");
const mlx = @import("fusion_mlx.zig");
const common = @import("common.zig");
const test_operands = @import("qs_test_operands");

comptime {
    _ = mlx; // its bit tests belong to this binary
}

const Rows = struct { m: u32, layers: u32 };
const Model = struct { name: []const u8, dt: mlx.Dt, act: mlx.Act, hidden: u32, mlp: u32, rows: []const Rows };
const MODELS = [_]Model{
    .{ .name = "Gemma 3 4B", .dt = .bf16, .act = .geglu, .hidden = 2560, .mlp = 10240, .rows = &.{
        .{ .m = 1, .layers = 16 }, .{ .m = 512, .layers = 8 }, .{ .m = 2048, .layers = 4 },
    } },
    .{ .name = "Qwen3.5 4B", .dt = .bf16, .act = .swiglu, .hidden = 2560, .mlp = 9216, .rows = &.{
        .{ .m = 1, .layers = 16 }, .{ .m = 2048, .layers = 4 },
    } },
    .{ .name = "Llama 3.2 3B", .dt = .f16, .act = .swiglu, .hidden = 3072, .mlp = 8192, .rows = &.{
        .{ .m = 1, .layers = 16 }, .{ .m = 2048, .layers = 4 },
    } },
};
const MAX_LAYERS = 16;
const MAX_M = 2048;

const Arm = enum { today, mlx, fused, noact };
const ARMS = @typeInfo(Arm).@"enum".field_names.len;

const Step = enum {
    barrier,
    gate,
    up,
    down,
    /// gate + up + SwiGLU.
    fused,
    swiglu,
    gelu,
    multiply,
    /// gelu * up.
    geglu,
    // The kernels that stock MLX compiles.
    mlx_swiglu,
    mlx_clip,
    mlx_cube,
    mlx_tanh,
};

/// One layer.
fn steps(act: mlx.Act, arm: Arm) []const Step {
    return switch (act) {
        .swiglu => switch (arm) {
            .today => &.{ .gate, .up, .barrier, .swiglu, .barrier, .down, .barrier },
            .mlx => &.{ .gate, .up, .barrier, .mlx_swiglu, .barrier, .down, .barrier },
            .fused => &.{ .fused, .barrier, .down, .barrier },
            .noact => &.{ .gate, .up, .barrier, .down, .barrier },
        },
        .geglu => switch (arm) {
            .today => &.{ .gate, .up, .barrier, .gelu, .barrier, .multiply, .barrier, .down, .barrier },
            .mlx => &.{ .gate, .barrier, .mlx_clip, .barrier, .mlx_cube, .up, .barrier, .mlx_tanh, .barrier, .multiply, .barrier, .down, .barrier },
            .fused => &.{ .gate, .up, .barrier, .geglu, .barrier, .down, .barrier },
            .noact => &.{ .gate, .up, .barrier, .down, .barrier },
        },
    };
}

/// GPU time of all arms before the first sample of a case: a GPU that was idle starts in a slower power state.
const WARMUP_MS = 200;
const SETS = if (options.dry) 2 else 8;
const ROUNDS = 12;

const Arena = struct {
    ctx: *qs.Context,
    bufs: [512]test_operands.OwnedTensor = undefined,
    n: usize = 0,

    fn tensor(self: *Arena, dims: []const i32, dt: qs.DType) !*test_operands.OwnedTensor {
        self.bufs[self.n] = try test_operands.allocOut(self.ctx, dims, dt);
        self.n += 1;
        return &self.bufs[self.n - 1];
    }

    fn weights(self: *Arena, dt: mlx.Dt, n: u32, k: u32, r: *test_operands.Rng) !mlx.Weights {
        const w = try self.tensor(&.{ @intCast(n), @intCast(k / 8) }, .uint32);
        for (w.buf.sliceAs(u32, n * k / 8).?) |*v| v.* = @truncate(r.nextU64());
        const s = try self.tensor(&.{ @intCast(n), @intCast(k / 64) }, dt.dtype());
        const b = try self.tensor(&.{ @intCast(n), @intCast(k / 64) }, dt.dtype());
        for (s.buf.sliceAs(u16, n * k / 64).?) |*v| v.* = dt.bits(r.nextUnitF32() * 0.01);
        for (b.buf.sliceAs(u16, n * k / 64).?) |*v| v.* = dt.bits(r.nextUnitF32() * 0.075);
        return .{ .w = w.tensor, .scales = s.tensor, .biases = b.tensor };
    }

    fn deinit(self: *Arena) void {
        for (self.bufs[0..self.n]) |*b| b.deinit();
    }
};

const Layer = struct { gate: mlx.Weights, up: mlx.Weights, down: mlx.Weights };

const Setup = struct {
    ctx: *qs.Context,
    model: Model,
    layers: [MAX_LAYERS]Layer = undefined,
    x: qs.Tensor = undefined,
    gate_y: qs.Tensor = undefined,
    up_y: qs.Tensor = undefined,
    /// Between the kernels of a gelu.
    tmp: [3]qs.Tensor = undefined,
    act_y: qs.Tensor = undefined,
    act_buf: *qs.Buffer = undefined,
    down_y: qs.Tensor = undefined,

    fn rows(t: qs.Tensor, m: u32) qs.Tensor {
        var r = t;
        r.shape[0] = @intCast(m);
        return r;
    }

    fn encode(self: *Setup, enc: *qs.Encoder, step: Step, l: Layer, m: u32) !void {
        const ctx = self.ctx;
        const dt = self.model.dt;
        const wide: mlx.Shape = .{ .m = m, .n = self.model.mlp, .k = self.model.hidden };
        const narrow: mlx.Shape = .{ .m = m, .n = self.model.hidden, .k = self.model.mlp };
        const x = rows(self.x, m);
        const gate = rows(self.gate_y, m);
        const up = rows(self.up_y, m);
        const t = rows(self.tmp[0], m);
        const c = rows(self.tmp[1], m);
        const gelu = rows(self.tmp[2], m);
        const act = rows(self.act_y, m);
        switch (step) {
            .barrier => enc.memoryBarrierBuffers(),
            .gate => try mlx.encodeMatmul(ctx, enc, try mlx.plan(ctx, dt, wide), wide, x, l.gate, gate),
            .up => try mlx.encodeMatmul(ctx, enc, try mlx.plan(ctx, dt, wide), wide, x, l.up, up),
            .down => try mlx.encodeMatmul(ctx, enc, try mlx.plan(ctx, dt, narrow), narrow, act, l.down, rows(self.down_y, m)),
            .fused => try mlx.encodeFused(ctx, enc, try mlx.plan(ctx, dt, wide), wide, x, l.gate, l.up, act),
            .swiglu => try mlx.encodePrebuiltSwiglu(ctx, enc, dt, gate, up, act),
            .gelu => try mlx.encodePrebuiltGelu(ctx, enc, dt, gate, gelu),
            .multiply => try mlx.encodeMultiply(ctx, enc, dt, gelu, up, act),
            .geglu => try mlx.encodePrebuiltGeglu(ctx, enc, dt, gate, up, act),
            .mlx_swiglu => try mlx.encodeCompiledSwiglu(ctx, enc, dt, gate, up, act),
            .mlx_clip => try mlx.encodeCompiledGelu(ctx, enc, dt, .clip, gate, t, c, gelu),
            .mlx_cube => try mlx.encodeCompiledGelu(ctx, enc, dt, .cube, gate, t, c, gelu),
            .mlx_tanh => try mlx.encodeCompiledGelu(ctx, enc, dt, .tanh, gate, t, c, gelu),
        }
    }

    /// Milliseconds on the GPU for `n_layers` layers of `layer`.
    fn runSteps(self: *Setup, layer: []const Step, m: u32, n_layers: u32) !f64 {
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginComputeConcurrent();
        for (self.layers[0..n_layers]) |l| for (layer) |step| try self.encode(&enc, step, l, m);
        enc.end();
        return (try cb.commitAndWait()).elapsedMs();
    }

    fn run(self: *Setup, arm: Arm, r: Rows) !f64 {
        return self.runSteps(steps(self.model.act, arm), r.m, r.layers);
    }

    /// Compiles every kernel of a case once per cache, in shuffled order.
    fn compileSets(self: *Setup, sets: *[SETS]qs.PipelineCache, m: u32, rnd: *test_operands.Rng) !void {
        const Job = struct { set: usize, step: Step };
        var jobs: [SETS * @typeInfo(Step).@"enum".field_names.len]Job = undefined;
        var n: usize = 0;
        for (0..SETS) |set| {
            var seen: std.EnumArray(Step, bool) = .initFill(false);
            for (std.enums.values(Arm)) |arm| for (steps(self.model.act, arm)) |step| {
                // up and down run the pipeline of gate.
                if (step == .barrier or step == .up or step == .down or seen.get(step)) continue;
                seen.set(step, true);
                jobs[n] = .{ .set = set, .step = step };
                n += 1;
            };
        }
        var i = n;
        while (i > 1) : (i -= 1) std.mem.swap(Job, &jobs[i - 1], &jobs[@intCast(rnd.nextU64() % i)]);
        for (jobs[0..n]) |job| {
            const before = sets[job.set].map.count();
            self.use(&sets[job.set]);
            defer self.use(&sets[job.set]);
            _ = try self.runSteps(&.{job.step}, m, 1);
            if (self.ctx.pipelines.map.count() != before + 1) return error.NotOneFreshPipeline;
        }
        // The driver must not have handed out one pipeline object twice.
        var objects: std.AutoHashMapUnmanaged(*anyopaque, void) = .empty;
        defer objects.deinit(std.testing.allocator);
        for (sets) |*set| {
            var it = set.map.valueIterator();
            while (it.next()) |entry| try objects.put(std.testing.allocator, entry.*.pipe.raw, {});
        }
        if (objects.count() != n) return error.SharedPipeline;
    }

    /// Exchanges the context's pipelines with `set`; a second call gives them back. The GPU must be idle.
    fn use(self: *Setup, set: *qs.PipelineCache) void {
        std.mem.swap(qs.PipelineCache, &self.ctx.pipelines, set);
    }

    /// The arms leave the same bits in the activation output of the last layer.
    fn checkBits(self: *Setup, r: Rows) !void {
        const a = std.testing.allocator;
        const got = self.act_buf.sliceAs(u16, @as(usize, r.m) * self.model.mlp).?;
        _ = try self.run(.mlx, r);
        const want = try a.dupe(u16, got);
        defer a.free(want);
        for ([_]Arm{ .today, .fused }) |arm| {
            @memset(got, 0xa5a5);
            _ = try self.run(arm, r);
            if (!std.mem.eql(u16, want, got)) {
                std.debug.print("BENCH_BITS_DIFFER {s} M={d} {s}\n", .{ self.model.name, r.m, @tagName(arm) });
                return error.BitsDiffer;
            }
        }
    }
};

/// Sorts `values`.
fn median(values: []f64) f64 {
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    return (values[values.len / 2] + values[(values.len - 1) / 2]) / 2;
}

const SAVINGS = [_][]const u8{ "today - fused", "mlx - fused", "today - noact" };

fn measure(s: *Setup, sets: *[SETS]qs.PipelineCache, r: Rows, rnd: *test_operands.Rng) !void {
    const mirrored = [_]Arm{ .today, .fused, .noact, .mlx, .mlx, .noact, .fused, .today };
    var warm: f64 = 0;
    while (warm < WARMUP_MS) for (sets) |*set| {
        s.use(set);
        defer s.use(set);
        for (mirrored) |arm| warm += try s.run(arm, r);
    };
    var times: [SETS][ARMS][ROUNDS * 2]f64 = undefined;
    var saved: [SETS][SAVINGS.len][ROUNDS]f64 = undefined;
    // All sets in every round, so that a slow second of the machine does not count against one of them.
    for (0..ROUNDS) |round| {
        var order: [SETS]usize = undefined;
        for (&order, 0..) |*o, i| o.* = i;
        var i: usize = SETS;
        while (i > 1) : (i -= 1) std.mem.swap(usize, &order[i - 1], &order[@intCast(rnd.nextU64() % i)]);
        for (order) |set| {
            s.use(&sets[set]);
            defer s.use(&sets[set]);
            var n: [ARMS]usize = @splat(0);
            var avg: [ARMS]f64 = @splat(0);
            for (mirrored) |arm| {
                const k = @backingInt(arm);
                const us = try s.run(arm, r) * 1000 / @as(f64, @floatFromInt(r.layers));
                times[set][k][round * 2 + n[k]] = us;
                n[k] += 1;
                avg[k] += us / 2;
            }
            const today = avg[@backingInt(Arm.today)];
            saved[set][0][round] = today - avg[@backingInt(Arm.fused)];
            saved[set][1][round] = avg[@backingInt(Arm.mlx)] - avg[@backingInt(Arm.fused)];
            saved[set][2][round] = today - avg[@backingInt(Arm.noact)];
        }
    }
    var arm_us: [ARMS][SETS]f64 = undefined;
    var saved_us: [SAVINGS.len][SETS]f64 = undefined;
    for (0..SETS) |set| {
        for (0..ARMS) |k| arm_us[k][set] = median(&times[set][k]);
        for (0..SAVINGS.len) |k| saved_us[k][set] = median(&saved[set][k]);
        std.debug.print("PIPE\t{s}\t{d}\t{d}", .{ s.model.name, r.m, set });
        for (0..ARMS) |k| std.debug.print("\t{d:.2}", .{arm_us[k][set]});
        for (0..SAVINGS.len) |k| std.debug.print("\t{d:.2}", .{saved_us[k][set]});
        std.debug.print("\n", .{});
    }
    inline for (@typeInfo(Arm).@"enum".field_names, 0..) |name, k| {
        const mid = median(&arm_us[k]);
        const min = arm_us[k][0];
        const max = arm_us[k][SETS - 1];
        std.debug.print("ARM\t{s}\t{d}\t{s}\t{d:.2}\t{d:.2}\t{d:.2}\t{d:.1}%\n", .{ s.model.name, r.m, name, mid, min, max, (max - min) / mid * 100 });
    }
    for (SAVINGS, 0..) |name, k| {
        var wins: usize = 0;
        for (saved_us[k]) |v| wins += @intFromBool(v > 0);
        const mid = median(&saved_us[k]);
        std.debug.print("SAVED\t{s}\t{d}\t{s}\t{d:.2}\t{d:.2}\t{d:.2}\t{d}/{d}\n", .{ s.model.name, r.m, name, mid, saved_us[k][0], saved_us[k][SETS - 1], wins, SETS });
    }
}

test "mlx_fusion_bench: gate + up + activation, separate against fused" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireNax(ctx.dev.info, "mlx_fusion_bench");
    if (!options.dry) {
        std.debug.print("# microseconds of GPU time per layer (gate, up, activation, down_proj)\n", .{});
        std.debug.print("PIPE\tmodel\tM\tset\ttoday\tmlx\tfused\tnoact\ttoday - fused\tmlx - fused\ttoday - noact\n", .{});
        std.debug.print("ARM\tmodel\tM\tarm\tmedian set\tfastest set\tslowest set\tspread\n", .{});
        std.debug.print("SAVED\tmodel\tM\twhat\tmedian set\tworst set\tbest set\tsets won\n", .{});
    }
    for (MODELS) |model| {
        var arena: Arena = .{ .ctx = &ctx };
        defer arena.deinit();
        var rnd = test_operands.Rng.init(0x5316_2000);
        var s: Setup = .{ .ctx = &ctx, .model = model };
        const n_layers = if (options.dry) 2 else MAX_LAYERS;
        for (s.layers[0..n_layers]) |*l| l.* = .{
            .gate = try arena.weights(model.dt, model.mlp, model.hidden, &rnd),
            .up = try arena.weights(model.dt, model.mlp, model.hidden, &rnd),
            .down = try arena.weights(model.dt, model.hidden, model.mlp, &rnd),
        };
        const x = try arena.tensor(&.{ MAX_M, @intCast(model.hidden) }, model.dt.dtype());
        for (x.buf.sliceAs(u16, MAX_M * model.hidden).?) |*v| v.* = model.dt.bits(rnd.nextUnitF32() * 2);
        s.x = x.tensor;
        s.gate_y = (try arena.tensor(&.{ MAX_M, @intCast(model.mlp) }, model.dt.dtype())).tensor;
        s.up_y = (try arena.tensor(&.{ MAX_M, @intCast(model.mlp) }, model.dt.dtype())).tensor;
        for (&s.tmp) |*t| t.* = (try arena.tensor(&.{ MAX_M, @intCast(model.mlp) }, model.dt.dtype())).tensor;
        const act = try arena.tensor(&.{ MAX_M, @intCast(model.mlp) }, model.dt.dtype());
        s.act_y = act.tensor;
        s.act_buf = &act.buf;
        s.down_y = (try arena.tensor(&.{ MAX_M, @intCast(model.hidden) }, model.dt.dtype())).tensor;
        for (model.rows) |row| {
            const r: Rows = .{ .m = row.m, .layers = @min(row.layers, n_layers) };
            try s.checkBits(r);
            var sets: [SETS]qs.PipelineCache = undefined;
            for (&sets) |*set| set.* = .init(std.testing.allocator);
            defer for (&sets) |*set| set.deinit();
            try s.compileSets(&sets, r.m, &rnd);
            if (!options.dry) try measure(&s, &sets, r, &rnd);
        }
        std.debug.print("BENCH_BITS_EQUAL {s}\n", .{model.name});
    }
}
