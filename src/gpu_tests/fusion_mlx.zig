// SPDX-License-Identifier: Apache-2.0
//! Bit tests of the fusions of vendored MLX kernels (`packages/groups/fusion/src/mlx_references.zig`).
//!
//! The reference is what MLX 0.33.0 runs: its two matmuls, by its kernel choice, then the kernel it compiles for
//! `silu(gate) * up` on their stored results. Our prebuilt `FusedSwiglu` is a second reference. No tolerance anywhere.
//! `mlx_fusion_bench.zig` times the same sequences.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");

const route = qs.mlx.stock_route;
const binary = qs.mlx.stock_binary;
const fused = qs.mlx.stock_fused_qmm;
const g = fusion.graphs.mlx;

pub const Dt = enum {
    bf16,
    f16,

    pub fn dtype(self: Dt) qs.DType {
        return if (self == .bf16) .bfloat16 else .float16;
    }
    fn routeType(self: Dt) route.FloatDType {
        return if (self == .bf16) .bfloat16 else .float16;
    }
    pub fn bits(self: Dt, v: f32) u16 {
        return if (self == .bf16) qs.f32ToBf16(v) else @bitCast(@as(f16, @floatCast(v)));
    }
    /// Zeros, denormals, the ends of the range, infinities and NaN.
    fn specials(self: Dt) [16]u16 {
        return switch (self) {
            .bf16 => .{ 0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x3f80, 0xbf80, 0x3eab, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0 },
            .f16 => .{ 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x3555, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00 },
        };
    }
};

// ── The kernels MLX compiles ───────────────────────────────────────────────────

/// Text that MLX's `build_kernel` (`mlx/backend/metal/compiled.cpp`) emits for contiguous inputs, with our names for the
/// temporaries. `n` is `work_per_thread`; `body` is the tape, from `tmp_<input>` to `tmp_out`.
fn compiledKernel(comptime name: []const u8, comptime t: []const u8, comptime n: u32, comptime inputs: []const []const u8, comptime body: []const []const u8) []const u8 {
    const loop = n > 1;
    var s: []const u8 = "\n[[host_name(\"" ++ name ++ "\")]]\n[[kernel]] void " ++ name ++ "(\n";
    for (inputs, 0..) |in, i| s = s ++ std.fmt.comptimePrint("    device const {s}* {s} [[buffer({d})]],\n", .{ t, in, i });
    s = s ++ std.fmt.comptimePrint("    device {s}* out [[buffer({d})]],\n    constant const uint& size [[buffer({d})]],\n", .{ t, inputs.len, inputs.len + 1 }) ++
        "    uint3 pos [[thread_position_in_grid]],\n    uint3 grid [[threads_per_grid]]) {\n" ++
        std.fmt.comptimePrint("  constexpr int N_ = {d};\n  uint index = N_ * pos.x;\n", .{n}) ++
        (if (loop) "  for (int i = 0; i < N_ && index < size; ++i) {\n" else "");
    for (inputs) |in| s = s ++ "  " ++ t ++ " tmp_" ++ in ++ " = " ++ in ++ "[index];\n";
    for (body) |line| s = s ++ "  " ++ t ++ " tmp_" ++ line ++ ";\n";
    return s ++ "  out[index] = tmp_out;\n" ++ (if (loop) "  index++;\n  }\n" else "") ++ "}\n";
}

/// `mx.compile(lambda gate, x: gate * mx.sigmoid(gate) * x)`, and the three kernels that stock MLX 0.33.0 makes of
/// `nn.gelu_approx`. The names of those three in a trace of a Gemma 3 request give this split and operand order; the last
/// name is cut after its first `Add`, and the rest follows `activations.py`.
fn compiledKernels(comptime dt: []const u8, comptime t: []const u8) []const u8 {
    var s: []const u8 = "";
    for ([_]u32{ 1, 4 }) |n| {
        const end = dt ++ (if (n == 1) "_contiguous" else "_contiguous_n");
        s = s ++ compiledKernel("swiglu_" ++ end, t, n, &.{ "gate", "x" }, &.{
            "a = Sigmoid()(tmp_gate)",
            "b = Multiply()(tmp_gate, tmp_a)",
            "out = Multiply()(tmp_b, tmp_x)",
        }) ++ compiledKernel("gelu1_" ++ end, t, n, &.{"x"}, &.{
            "a = Maximum()(tmp_x, static_cast<" ++ t ++ ">(-10.0f))",
            "out = Minimum()(tmp_a, static_cast<" ++ t ++ ">(10.0f))",
        }) ++ compiledKernel("gelu2_" ++ end, t, n, &.{"t"}, &.{
            "a = Power()(tmp_t, static_cast<" ++ t ++ ">(3.0f))",
            "b = Multiply()(tmp_a, static_cast<" ++ t ++ ">(0.044715f))",
            "out = Add()(tmp_t, tmp_b)",
        }) ++ compiledKernel("gelu3_" ++ end, t, n, &.{ "x", "t", "c" }, &.{
            "a = Multiply()(tmp_x, static_cast<" ++ t ++ ">(0.5f))",
            "b = Multiply()(tmp_c, static_cast<" ++ t ++ ">(0.7978845608028654f))",
            "d = Tanh()(tmp_b)",
            "u = Add()(tmp_d, static_cast<" ++ t ++ ">(1.0f))",
            "e = Multiply()(tmp_a, tmp_u)",
            "f = Multiply()(tmp_t, static_cast<" ++ t ++ ">(0.5f))",
            "g = Subtract()(tmp_u, tmp_u)",
            "h = Multiply()(tmp_f, tmp_g)",
            "out = Add()(tmp_e, tmp_h)",
        });
    }
    return s;
}

/// The unit in front owns MLX's `utils.h`, `unary_ops.h` and `binary_ops.h`, which MLX puts there. Nothing else of it is used.
const COMPILED_SRC: []const u8 = blk: {
    @setEvalBranchQuota(20_000);
    break :blk qs.metal_units.get(.kg_ops_mlx_compiled_act).source ++ compiledKernels("bf16", "bfloat16_t") ++ compiledKernels("f16", "float16_t");
};

const Compiled = enum { swiglu, gelu1, gelu2, gelu3 };

/// MLX compiles its generated kernels with `MathModeSafe` and default functions, which is `.mlx_safe`.
fn encodeCompiled(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, comptime which: Compiled, ins: []const qs.Tensor, out: qs.Tensor) !void {
    // `get_work_per_thread(dtype, size)`
    const wpt: u32 = if (out.elemCount() < 1 << 16) 1 else 4;
    const n = "_contiguous";
    const name: [:0]const u8 = switch (dt) {
        .bf16 => if (wpt == 1) @tagName(which) ++ "_bf16" ++ n else @tagName(which) ++ "_bf16" ++ n ++ "_n",
        .f16 => if (wpt == 1) @tagName(which) ++ "_f16" ++ n else @tagName(which) ++ "_f16" ++ n ++ "_n",
    };
    try encodeElems(enc, dt, try compile(ctx, COMPILED_SRC, name), ins, out, wpt);
}

pub fn encodeCompiledSwiglu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor) !void {
    try encodeCompiled(ctx, enc, dt, .swiglu, &.{ gate, up }, out);
}

/// The kernels of stock's gelu, for a caller that puts something between them. `t` and `c` hold what they pass on.
pub fn encodeCompiledGelu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, comptime step: enum { clip, cube, tanh }, x: qs.Tensor, t: qs.Tensor, c: qs.Tensor, out: qs.Tensor) !void {
    switch (step) {
        .clip => try encodeCompiled(ctx, enc, dt, .gelu1, &.{x}, t),
        .cube => try encodeCompiled(ctx, enc, dt, .gelu2, &.{t}, c),
        .tanh => try encodeCompiled(ctx, enc, dt, .gelu3, &.{ x, t, c }, out),
    }
}

/// `a op b` with the kernel the `mlx_*` layer uses today.
fn encodeBinary(ctx: *qs.Context, enc: *qs.Encoder, op: binary.BinaryOp, dt: Dt, a: qs.Tensor, b: qs.Tensor, out: qs.Tensor) !void {
    const n: u32 = @intCast(out.elemCount());
    const flat: binary.ArrayLayout = .{ .data_size = n, .contiguous = true, .row_contiguous = true, .col_contiguous = false };
    const p = binary.planBinary(op, dt.dtype(), 1, &.{@intCast(n)}, &.{1}, &.{1}, flat, flat, n) orelse return error.NoStockKernel;
    try binary.encodeBinary(ctx, enc, a, b, out, p);
}

/// Our prebuilt kernels, sent as the `mlx_*` layer sends them today.
pub fn encodePrebuiltSwiglu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor) !void {
    try encodeBinary(ctx, enc, .fused_swiglu, dt, gate, up, out);
}

pub fn encodePrebuiltGelu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, x: qs.Tensor, out: qs.Tensor) !void {
    const n = out.elemCount();
    const p = try qs.mlx.stock_unary.planUnary(.FusedGeluApprox, dt.dtype(), &.{@intCast(n)}, &.{1}, n, n, true);
    try qs.mlx.stock_unary.encodeUnary(ctx, enc, x, out, &p);
}

/// `gelu_approx(gate) * up` in one elementwise kernel: the one `mx.compile` gets for that chain today.
pub fn encodePrebuiltGeglu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor) !void {
    try encodeBinary(ctx, enc, .fused_geglu, dt, gate, up, out);
}

/// Stock's own multiply kernel.
pub fn encodeMultiply(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, a: qs.Tensor, b: qs.Tensor, out: qs.Tensor) !void {
    try encodeBinary(ctx, enc, .multiply, dt, a, b, out);
}

const ElemArg = enum { in0, in1, in2, out };
const ElemRoute = enum { elems };
const ElemDims = struct { n: u32 };

fn elemContract(comptime dt: qs.DType) qs.op_contract.OpContract(ElemArg, ElemRoute, ElemDims, ElemDims) {
    const oc = qs.op_contract;
    const h = struct {
        fn arg(comptime role: oc.OperandRole, comptime required: bool) oc.ArgContract(ElemRoute) {
            return .{
                .role = role,
                .required = required,
                .rank = oc.Rank.any,
                .dtypes = oc.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .initFill(.row_contiguous),
                .extent = .exact,
                .in_place_with = null,
            };
        }
        fn dims(_: *const oc.Facts(ElemArg), d: ElemDims) oc.Error!oc.Need(ElemArg, ElemDims) {
            return .{ .dims = d, .elems = .initFill(d.n) };
        }
    };
    var names: []const [:0]const u8 = &.{"mlx_store_elem_test"};
    for (@typeInfo(Compiled).@"enum".field_names) |k| {
        for ([_][]const u8{ "_bf16", "_f16" }) |t| {
            for ([_][]const u8{ "", "_n" }) |e| names = names ++ &[_][:0]const u8{k ++ t ++ "_contiguous" ++ e};
        }
    }
    return .{
        .args = .init(.{ .in0 = h.arg(.buffer_ro, true), .in1 = h.arg(.buffer_ro, false), .in2 = h.arg(.buffer_ro, false), .out = h.arg(.buffer_rw, true) }),
        .kernels = .init(.{ .elems = names }),
        .dims = h.dims,
    };
}

/// An elementwise kernel with the slots of MLX's generated ones: inputs, output, size.
fn encodeElems(enc: *qs.Encoder, dt: Dt, pso: qs.Pipeline, ins: []const qs.Tensor, out: qs.Tensor, wpt: u32) !void {
    const n: u32 = @intCast(out.elemCount());
    const facts: qs.op_contract.Facts(ElemArg) = .init(.{
        .in0 = ins[0].facts(),
        .in1 = if (ins.len > 1) ins[1].facts() else null,
        .in2 = if (ins.len > 2) ins[2].facts() else null,
        .out = out.facts(),
    });
    const v = switch (dt) {
        .bf16 => try qs.op_contract.validate(&comptime elemContract(.bfloat16), .elems, &facts, .{ .n = n }),
        .f16 => try qs.op_contract.validate(&comptime elemContract(.float16), .elems, &facts, .{ .n = n }),
    };
    try enc.bindPipeline(v.ticket(), pso);
    for (ins, 0..) |t, i| try enc.setTensorReadOnly(t, @intCast(i));
    try enc.setTensor(out, @intCast(ins.len));
    try enc.setValue(u32, &n, @intCast(ins.len + 1));
    const threads = std.math.divCeil(u32, n, wpt) catch unreachable;
    try enc.launchThreads(v.ticket(), .{ threads, 1, 1 }, .{ @min(threads, pso.max_tg_threads), 1, 1 });
}

fn compile(ctx: *qs.Context, source: []const u8, name: [:0]const u8) !qs.Pipeline {
    return ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, source, name, .mlx_safe, &.none) catch |err| {
        std.debug.print("[quicksilver] {s}: {s}\n", .{ name, qs.lastError() });
        return err;
    };
}

// ── The matmuls and the fused kernel ───────────────────────────────────────────

pub const Shape = struct { m: u32, n: u32, k: u32 };

pub const Weights = fused.Weights;
pub const Act = enum { swiglu, geglu };

pub fn plan(ctx: *qs.Context, dt: Dt, s: Shape) !route.QmmPlan {
    const info = ctx.dev.info;
    return switch (route.routeQmm(.{
        .mode = .affine,
        .dtype = dt.routeType(),
        .bits = 4,
        .group_size = 64,
        .transpose = true,
        .m = s.m,
        .n = s.n,
        .k = s.k,
        .x_offset = 0,
        .w_offset = 0,
        .supports_nax = info.supportsNax(),
        // One row is a vector on every chip and 33 or more are a matrix on every chip, so these do not matter here.
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = info.gpuCoreCount(),
    })) {
        .stock => |p| p,
        .legacy_fallback => error.NoStockKernel,
    };
}

pub fn encodeMatmul(ctx: *qs.Context, enc: *qs.Encoder, p: route.QmmPlan, s: Shape, x: qs.Tensor, w: Weights, y: qs.Tensor) !void {
    try route.encodeQmm(ctx, enc, p, x, w.w, w.scales, w.biases, null, y, s.m, @intCast(s.n), @intCast(s.k));
}

pub fn encodeFused(ctx: *qs.Context, enc: *qs.Encoder, p: route.QmmPlan, s: Shape, x: qs.Tensor, gate: Weights, up: Weights, y: qs.Tensor) !void {
    try fused.encode(ctx, enc, &p, x, gate, up, y, s.m, s.n, s.k);
}

// ── Tests ──────────────────────────────────────────────────────────────────────

const GUARD: usize = 4096;
const GUARD_BITS: u16 = 0xa5a5;

const Case = struct {
    ctx: *qs.Context,
    dt: Dt,
    s: Shape,
    bufs: [11]test_operands.OwnedTensor = undefined,
    n_bufs: usize = 0,
    x: qs.Tensor = undefined,
    gate: Weights = undefined,
    up: Weights = undefined,
    gate_y: qs.Tensor = undefined,
    up_y: qs.Tensor = undefined,
    ref: qs.Tensor = undefined,
    ref2: qs.Tensor = undefined,
    /// Whole output buffer: guard, result, guard.
    out: []u16 = undefined,
    out_t: qs.Tensor = undefined,

    fn init(self: *Case, ctx: *qs.Context, dt: Dt, s: Shape) !void {
        self.* = .{ .ctx = ctx, .dt = dt, .s = s };
        errdefer self.deinit();
        const m: i32 = @intCast(s.m);
        const n: i32 = @intCast(s.n);
        const k: i32 = @intCast(s.k);
        self.x = try self.tensor(&.{ m, k }, dt.dtype());
        for ([_]*Weights{ &self.gate, &self.up }) |w| {
            w.* = .{
                .w = try self.tensor(&.{ n, @divExact(k, 8) }, .uint32),
                .scales = try self.tensor(&.{ n, @divExact(k, 64) }, dt.dtype()),
                .biases = try self.tensor(&.{ n, @divExact(k, 64) }, dt.dtype()),
            };
        }
        self.gate_y = try self.tensor(&.{ m, n }, dt.dtype());
        self.up_y = try self.tensor(&.{ m, n }, dt.dtype());
        self.ref = try self.tensor(&.{ m, n }, dt.dtype());
        const total = @as(usize, s.m) * s.n;
        const whole = try self.tensor(&.{@intCast(total + 2 * GUARD)}, dt.dtype());
        self.out = self.slice(u16, self.n_bufs - 1);
        self.out_t = try whole.advanceBytes(GUARD * 2);
        self.out_t.ndim = 2;
        self.out_t.shape[0] = m;
        self.out_t.shape[1] = n;
        self.out_t.strides[0] = n;
        self.out_t.strides[1] = 1;
    }

    fn deinit(self: *Case) void {
        for (self.bufs[0..self.n_bufs]) |*b| b.deinit();
        self.n_bufs = 0;
    }

    fn tensor(self: *Case, dims: []const i32, dt: qs.DType) !qs.Tensor {
        self.bufs[self.n_bufs] = try test_operands.allocOut(self.ctx, dims, dt);
        self.n_bufs += 1;
        return self.bufs[self.n_bufs - 1].tensor;
    }

    fn slice(self: *Case, comptime T: type, idx: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, self.bufs[idx].bytesMut()));
    }

    /// Random weights and rows. `special_rows` puts zeros, denormals, infinities and NaN into some values of x.
    fn fillRandom(self: *Case, seed: u64, special_rows: bool) void {
        var r = test_operands.Rng.init(seed);
        const sp = self.dt.specials();
        for (self.slice(u16, 0), 0..) |*v, i| {
            v.* = self.dt.bits(r.nextUnitF32() * 2);
            if (i % 97 == 0) v.* = sp[r.nextU64() % 8];
            // One value in a few rows, so most rows stay finite.
            if (special_rows and i % (self.s.k * 5) == 3) v.* = sp[11 + (i / (self.s.k * 5)) % 5];
        }
        for ([_]usize{ 1, 4 }) |base| {
            for (self.slice(u32, base)) |*v| v.* = @truncate(r.nextU64());
            for (self.slice(u16, base + 1)) |*v| v.* = self.dt.bits(r.nextUnitF32() * 0.01);
            for (self.slice(u16, base + 2)) |*v| v.* = self.dt.bits(r.nextUnitF32() * 0.075);
        }
    }

    /// x and the biases such that gate[n] is the value with bits n, and up[n] a special value that `pass` shifts.
    fn fillExhaustive(self: *Case, pass: usize) void {
        const sp = self.dt.specials();
        const groups = self.s.k / 64;
        for (self.slice(u16, 0), 0..) |*v, i| v.* = if (i % self.s.k < 128) self.dt.bits(1.0 / 64.0) else 0;
        for (0..6) |i| @memset(std.mem.sliceAsBytes(self.slice(u8, 1 + i)), 0);
        const gate_b = self.slice(u16, 3);
        const up_b = self.slice(u16, 6);
        for (0..self.s.n) |n| {
            gate_b[n * groups] = @truncate(n);
            up_b[n * groups + 1] = sp[(n + pass) % sp.len];
        }
    }

    fn run(self: *Case) !void {
        const p = try plan(self.ctx, self.dt, self.s);
        @memset(self.out, GUARD_BITS);
        {
            var cb = try self.ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try encodeMatmul(self.ctx, &enc, p, self.s, self.x, self.gate, self.gate_y);
            try encodeMatmul(self.ctx, &enc, p, self.s, self.x, self.up, self.up_y);
            enc.memoryBarrierBuffers();
            try encodeCompiledSwiglu(self.ctx, &enc, self.dt, self.gate_y, self.up_y, self.ref);
            try encodeFused(self.ctx, &enc, p, self.s, self.x, self.gate, self.up, self.out_t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const want = self.slice(u16, 9);
        try expectBits(want, self.out[GUARD .. self.out.len - GUARD], self.s, "MLX's kernels");
        for (self.out[0..GUARD], self.out[self.out.len - GUARD ..]) |a, b| {
            if (a != GUARD_BITS or b != GUARD_BITS) return error.WriteOutsideOutput;
        }
        // Second reference, into the same buffer as the first.
        const first = try std.testing.allocator.dupe(u16, want);
        defer std.testing.allocator.free(first);
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try encodePrebuiltSwiglu(self.ctx, &enc, self.dt, self.gate_y, self.up_y, self.ref);
        enc.end();
        _ = try cb.commitAndWait();
        try expectBits(first, want, self.s, "our prebuilt kernels");
    }
};

fn expectBits(want: []const u16, got: []const u16, s: Shape, what: []const u8) !void {
    var bad: usize = 0;
    var first: usize = 0;
    for (want, got, 0..) |a, b, i| {
        if (a != b) {
            if (bad == 0) first = i;
            bad += 1;
        }
    }
    if (bad == 0) return;
    std.debug.print("M={d} N={d} K={d}: {d} of {d} values differ from {s}; first at row {d} column {d}: 0x{x:0>4}, not 0x{x:0>4}\n", .{
        s.m, s.n, s.k, bad, want.len, what, first / s.n, first % s.n, got[first], want[first],
    });
    return error.BitsDiffer;
}

fn needsNax(s: Shape) bool {
    return s.m > 1;
}

test "fusion_mlx: the dispatcher has the kernels, slots and parameters of the graphs" {
    try std.testing.expectEqual(fusion.mlx_references.TABLE.len, fused.KERNELS.len);
    for (fusion.mlx_references.TABLE, fused.KERNELS) |r, k| {
        try std.testing.expectEqualStrings(r.matmul, k.matmul);
        try std.testing.expectEqualStrings(r.graph_id, k.name["qs_fus__".len..]);
        const unit = qs.metal_units.fusionUnitFor(k.name).?;
        try std.testing.expectEqualSlices(qs.math_mode.MathMode, &.{.mlx_safe}, unit.modes);
    }
    inline for (.{ g.graph_q4_swiglu_nax_bf16, g.graph_q4_swiglu_nax_f16, g.graph_q4_swiglu_qmv_bf16, g.graph_q4_swiglu_qmv_f16 }) |graph| {
        inline for (comptime std.enums.values(fused.Arg)) |a| {
            try std.testing.expectEqual(@as(u32, @backingInt(a)), comptime common.fusionBufSlot(graph.single, @tagName(a)));
        }
        try std.testing.expectEqual(fused.PARAMS_SLOT, comptime common.fusionParamsSlot(graph.single));
    }
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&g.NaxParams{ .m_dim = 1, .n_dim = 2, .k_dim = 3 }), std.mem.asBytes(&fused.NaxParams{ .m = 1, .n = 2, .k = 3 }));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&g.QmvParams{ .n_dim = 2, .k_dim = 3 }), std.mem.asBytes(&fused.QmvParams{ .n = 2, .k = 3 }));
}

test "fusion_mlx: the dispatcher refuses overlap with the output, a wrong type and a shape MLX's functions cannot run" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const s: Shape = .{ .m = 1, .n = 64, .k = 512 };
    var c: Case = undefined;
    try c.init(&ctx, .bf16, s);
    defer c.deinit();
    const p = try plan(&ctx, .bf16, s);
    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate.scales, 1, 64, 512)));
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, .{ .w = c.gate.w, .scales = c.gate.w, .biases = c.gate.biases }, c.up, c.gate_y, 1, 64, 512)));
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate_y, 1, 60, 512)));
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate_y, 1, 64, 448)));
    try fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate_y, 1, 64, 512);
}

test "fusion_mlx: every graph with an MLX reference has a shape that MLX sends to that kernel" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const nax = try common.checkOptionalNaxSection(ctx.dev.info, "fusion_mlx table");
    for (fused.KERNELS) |k| {
        var found = false;
        for (DTYPES) |dt| {
            for (SHAPES) |s| {
                const p = plan(&ctx, dt, s) catch continue;
                const got = fused.kernelFor(&p) orelse continue;
                if (std.mem.eql(u8, got.name, k.name)) found = true;
            }
        }
        if (!found and (nax or std.mem.indexOf(u8, k.name, "_nax_") == null)) {
            std.debug.print("no test case for {s}\n", .{k.name});
            return error.GraphWithoutBitTest;
        }
    }
}

const DTYPES = [_]Dt{ .bf16, .f16 };

const QWEN35 = .{ .n = 9216, .k = 2560 };
const LLAMA32 = .{ .n = 8192, .k = 3072 };
const SHAPES = [_]Shape{
    .{ .m = 1, .n = QWEN35.n, .k = QWEN35.k },
    .{ .m = 1, .n = LLAMA32.n, .k = LLAMA32.k },
    .{ .m = 2048, .n = QWEN35.n, .k = QWEN35.k },
    .{ .m = 2048, .n = LLAMA32.n, .k = LLAMA32.k },
    // Partial last tile: 63 rows, 49 (one row in the last SIMD group), 1 (three SIMD groups without rows).
    .{ .m = 2047, .n = QWEN35.n, .k = QWEN35.k },
    .{ .m = 2047, .n = LLAMA32.n, .k = LLAMA32.k },
    .{ .m = 2033, .n = QWEN35.n, .k = QWEN35.k },
    .{ .m = 1985, .n = QWEN35.n, .k = QWEN35.k },
};

test "fusion_mlx: gate + up + swiglu has MLX's bits at the MLP shapes of Qwen3.5 4B and Llama 3.2 3B" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const nax = try common.checkOptionalNaxSection(ctx.dev.info, "fusion_mlx shapes");
    for (DTYPES) |dt| {
        for (SHAPES, 0..) |s, i| {
            if (needsNax(s) and !nax) continue;
            var c: Case = undefined;
            try c.init(&ctx, dt, s);
            defer c.deinit();
            // Finite values last: with one row, an infinity makes the whole result NaN, and the check below needs a real one.
            for ([_]bool{ true, false }) |special_rows| {
                c.fillRandom(0x5316_1000 + i, special_rows);
                try c.run();
            }
            // The comparison sees a wrong kernel: gate and up are not interchangeable.
            std.mem.swap(Weights, &c.gate, &c.up);
            const p = try plan(&ctx, dt, s);
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try encodeFused(&ctx, &enc, p, s, c.x, c.gate, c.up, c.out_t);
            enc.end();
            _ = try cb.commitAndWait();
            var differ: usize = 0;
            for (c.slice(u16, 9), c.out[GUARD .. c.out.len - GUARD]) |x, y| differ += @intFromBool(x != y);
            var normal: usize = 0;
            const exp_mask: u16 = if (dt == .bf16) 0x7f80 else 0x7c00;
            const want = c.slice(u16, 9);
            for (want) |v| normal += @intFromBool(v & exp_mask != 0 and v & exp_mask != exp_mask);
            std.debug.print("[fusion_mlx] {s} M={d} N={d}: {d}% normal numbers, {d}% change when gate and up swap\n", .{ @tagName(dt), s.m, s.n, normal * 100 / want.len, differ * 100 / want.len });
            try std.testing.expect(normal > want.len / 10 * 9);
            try std.testing.expect(differ > want.len / 10 * 9);
        }
    }
}

test "fusion_mlx: gate + up + swiglu has MLX's bits for all 65,536 gate values, through the matmuls" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const nax = try common.checkOptionalNaxSection(ctx.dev.info, "fusion_mlx gates");
    for (DTYPES) |dt| {
        for ([_]Shape{ .{ .m = 1, .n = 65536, .k = 512 }, .{ .m = 33, .n = 65536, .k = 512 } }) |s| {
            if (needsNax(s) and !nax) continue;
            var c: Case = undefined;
            try c.init(&ctx, dt, s);
            defer c.deinit();
            for (0..dt.specials().len) |pass| {
                c.fillExhaustive(pass);
                try c.run();
            }
            var seen = @as(std.StaticBitSet(65536), .empty);
            for (c.slice(u16, 7)) |v| seen.set(v);
            std.debug.print("[fusion_mlx] {s} M={d}: {d} of 65536 gate bit patterns reached\n", .{ @tagName(dt), s.m, seen.count() });
            // The rest are -0.0, denormals that the matmul flushes, and NaNs it quiets; the next test covers them.
            try std.testing.expect(seen.count() > 60000);
        }
    }
}

const ELEM_KERNEL =
    \\
    \\[[kernel]] void mlx_store_elem_test(
    \\    const device STORE::T* up [[buffer(0)]],
    \\    device STORE::Elem* y [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]]) {
    \\  y[i] = static_cast<STORE::Elem>(float(up[i]));
    \\}
    \\
;

/// Runs the store alone on every gate pattern with every special `up`; returns how many values differ from MLX.
fn storeMismatches(ctx: *qs.Context, dt: Dt, source: []const u8) !usize {
    const N = 65536 * 16;
    const pso = ctx.pipelines.getOrCompile(ctx.dev, source, "mlx_store_elem_test", .mlx_safe) catch |err| {
        std.debug.print("[quicksilver] mlx_store_elem_test: {s}\n", .{qs.lastError()});
        return err;
    };
    var bufs: [4]test_operands.OwnedTensor = undefined;
    var t: [4]qs.Tensor = undefined;
    for (&bufs, &t) |*b, *view| {
        b.* = try test_operands.allocOut(ctx, &.{N}, dt.dtype());
        view.* = b.tensor;
    }
    defer for (&bufs) |*b| b.deinit();
    const sp = dt.specials();
    for (bufs[0].buf.sliceAs(u16, N).?, bufs[1].buf.sliceAs(u16, N).?, bufs[3].buf.sliceAs(u16, N).?, 0..) |*gate, *up, *y, i| {
        gate.* = @truncate(i);
        y.* = gate.*;
        up.* = sp[i >> 16];
    }
    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginCompute();
    try encodeCompiledSwiglu(ctx, &enc, dt, t[0], t[1], t[2]);
    try encodeElems(&enc, dt, pso, &.{t[1]}, t[3], 1);
    enc.end();
    _ = try cb.commitAndWait();
    var bad: usize = 0;
    for (bufs[2].buf.sliceAs(u16, N).?, bufs[3].buf.sliceAs(u16, N).?) |a, b| bad += @intFromBool(a != b);
    return bad;
}

test "fusion_mlx: the store has MLX's bits for every gate pattern, and a store that rounds once less does not" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const a = std.testing.allocator;
    for (DTYPES) |dt| {
        const unit_name = if (dt == .bf16) "qs_fus__mlx_q4_swiglu_qmv_bf16" else "qs_fus__mlx_q4_swiglu_qmv_f16";
        const store = if (dt == .bf16) "qs_hooks::MlxSwigluStoreBf16" else "qs_hooks::MlxSwigluStoreF16";
        const line = "v = Multiply()(silu, up.v);";
        const wrong_line = "v = T(float(gate) * float(sigmoid) * float(up.v));";
        const kernel = try std.mem.replaceOwned(u8, a, ELEM_KERNEL, "STORE", store);
        defer a.free(kernel);
        const source = try std.mem.concat(a, u8, &.{ qs.metal_units.fusionUnitFor(unit_name).?.source, kernel });
        defer a.free(source);
        try std.testing.expectEqual(@as(usize, 0), try storeMismatches(&ctx, dt, source));

        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, source, line));
        const wrong = try std.mem.replaceOwned(u8, a, source, line, wrong_line);
        defer a.free(wrong);
        const caught = try storeMismatches(&ctx, dt, wrong);
        std.debug.print("[fusion_mlx] {s}: store that skips one rounding differs in {d} of 1048576 values\n", .{ @tagName(dt), caught });
        try std.testing.expect(caught > 1000);
    }
}

test "fusion_mlx: gelu and the product in one elementwise kernel have the bits of stock's four, for every gate pattern" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const N = 65536 * 16;
    for ([_]Dt{ .bf16, .f16 }) |dt| {
        var bufs: [7]test_operands.OwnedTensor = undefined;
        for (&bufs) |*b| b.* = try test_operands.allocOut(&ctx, &.{N}, dt.dtype());
        defer for (&bufs) |*b| b.deinit();
        const gate, const up, const t, const c, const gelu, const want, const got = bufs;
        const sp = dt.specials();
        for (gate.buf.sliceAs(u16, N).?, up.buf.sliceAs(u16, N).?, 0..) |*g_, *u_, i| {
            g_.* = @truncate(i);
            u_.* = sp[i >> 16];
        }
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        inline for (.{ .clip, .cube, .tanh }) |step| {
            try encodeCompiledGelu(&ctx, &enc, dt, step, gate.tensor, t.tensor, c.tensor, gelu.tensor);
            enc.memoryBarrierBuffers();
        }
        try encodeMultiply(&ctx, &enc, dt, gelu.tensor, up.tensor, want.tensor);
        try encodePrebuiltGeglu(&ctx, &enc, dt, gate.tensor, up.tensor, got.tensor);
        enc.end();
        _ = try cb.commitAndWait();
        try expectBits(want.buf.sliceAs(u16, N).?, got.buf.sliceAs(u16, N).?, .{ .m = 16, .n = 65536, .k = 0 }, "stock's gelu and multiply");
    }
}

// ── Through the mlx_* calls ────────────────────────────────────────────────────

const abi = qs.mlx;

fn call(rc: c_int) !void {
    if (rc != 0) return error.MlxCallFailed;
}

fn swigluBody(out: *abi.mlx_vector_array, in: abi.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
    const st = abi.mlx_default_gpu_stream_new();
    var a: [5]abi.mlx_array = undefined;
    for (&a) |*v| v.* = abi.mlx_array_new();
    defer for (a) |v| {
        _ = abi.mlx_array_free(v);
    };
    if (abi.mlx_vector_array_get(&a[0], in, 0) != 0 or abi.mlx_vector_array_get(&a[1], in, 1) != 0) return -1;
    if (abi.mlx_sigmoid(&a[2], a[0], st) != 0 or abi.mlx_multiply(&a[3], a[0], a[2], st) != 0 or abi.mlx_multiply(&a[4], a[3], a[1], st) != 0) return -1;
    if (out.ctx != null) _ = abi.mlx_vector_array_free(out.*);
    out.* = abi.mlx_vector_array_new_value(a[4]);
    return 0;
}

/// Constants of `nn.gelu_approx`. They exist before the function is traced, as Python's do.
const GeluConsts = [7]abi.mlx_array;

fn geluConsts(case: *test_operands.Case, dt: Dt) !GeluConsts {
    const names = [_][]const u8{ "lo", "hi", "three", "k", "scale", "one", "half" };
    var c: GeluConsts = undefined;
    for ([_]f32{ -10, 10, 3, 0.044715, 0.7978845608028654, 1, 0.5 }, names, &c) |v, name, *out| {
        const bits = [_]u16{dt.bits(v)};
        out.* = (try case.mlxScalar(name, dt.dtype(), .{ .literal_u16 = &bits })).mlx_arr.?;
    }
    return c;
}

/// `nn.gelu_approx`, call by call.
fn geluBody(out: *abi.mlx_vector_array, in: abi.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const st = abi.mlx_default_gpu_stream_new();
    const consts: *const GeluConsts = @ptrCast(@alignCast(payload.?));
    const lo, const hi, const three, const k, const scale, const one, const half = consts.*;
    var a: [15]abi.mlx_array = undefined;
    for (&a) |*v| v.* = abi.mlx_array_new();
    defer for (a) |v| {
        _ = abi.mlx_array_free(v);
    };
    if (abi.mlx_vector_array_get(&a[0], in, 0) != 0) return -1;
    const x = a[0];
    const y = a[1..];
    if (abi.mlx_clip(&y[0], x, lo, hi, st) != 0) return -1;
    if (abi.mlx_power(&y[1], y[0], three, st) != 0) return -1;
    if (abi.mlx_multiply(&y[2], k, y[1], st) != 0) return -1;
    if (abi.mlx_add(&y[3], y[0], y[2], st) != 0) return -1;
    if (abi.mlx_multiply(&y[4], scale, y[3], st) != 0) return -1;
    if (abi.mlx_tanh(&y[5], y[4], st) != 0) return -1;
    if (abi.mlx_add(&y[6], one, y[5], st) != 0) return -1;
    if (abi.mlx_stop_gradient(&y[7], y[6], st) != 0) return -1;
    if (abi.mlx_multiply(&y[8], half, x, st) != 0) return -1;
    if (abi.mlx_multiply(&y[9], y[8], y[7], st) != 0) return -1;
    if (abi.mlx_multiply(&y[10], half, y[0], st) != 0) return -1;
    if (abi.mlx_subtract(&y[11], y[6], y[7], st) != 0) return -1;
    if (abi.mlx_multiply(&y[12], y[10], y[11], st) != 0) return -1;
    if (abi.mlx_add(&y[13], y[9], y[12], st) != 0) return -1;
    if (out.ctx != null) _ = abi.mlx_vector_array_free(out.*);
    out.* = abi.mlx_vector_array_new_value(y[13]);
    return 0;
}

/// What the program does with `gate` and `up` around the activation.
const Use = enum {
    /// Frees both, as `down_proj(swiglu(gate_proj(x), up_proj(x)))` does. The only one that may fuse.
    freed,
    gate_kept,
    up_kept,
    /// A view of `gate` lives on; `gate` itself is freed.
    gate_view_kept,
    gate_read_twice,
    /// The program evaluates `gate` before the activation.
    gate_evaluated,
    other_x,
    /// 512 rows: no measured gain.
    rows_512,
    up_first,
};

const Mlp = struct {
    x: abi.mlx_array,
    x2: abi.mlx_array,
    gate: [3]abi.mlx_array,
    up: [3]abi.mlx_array,
    swiglu: abi.mlx_closure,
    st: abi.mlx_stream,

    fn matmul(self: *const Mlp, x: abi.mlx_array, w: [3]abi.mlx_array) !abi.mlx_array {
        var y = abi.mlx_array_new();
        errdefer _ = abi.mlx_array_free(y);
        try call(abi.mlx_quantized_matmul(&y, x, w[0], w[1], w[2], true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", self.st));
        return y;
    }

    /// The activation's result and the kept array, if any, both used by one more operation and then read.
    fn run(self: *const Mlp, use: Use, act_bits: []u16, kept_bits: []u16) !void {
        var gate: abi.mlx_array = undefined;
        var up: abi.mlx_array = undefined;
        if (use == .up_first) {
            up = try self.matmul(self.x, self.up);
            gate = try self.matmul(self.x, self.gate);
        } else {
            gate = try self.matmul(self.x, self.gate);
            up = try self.matmul(if (use == .other_x) self.x2 else self.x, self.up);
        }
        if (use == .gate_evaluated) try call(abi.mlx_array_eval(gate));
        var kept = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(kept);
        if (use == .gate_read_twice) try call(abi.mlx_negative(&kept, gate, self.st));

        const both = [2]abi.mlx_array{ gate, up };
        const ins = abi.mlx_vector_array_new_data(&both, 2);
        var outs = abi.mlx_vector_array_new();
        const rc = abi.mlx_closure_apply(&outs, self.swiglu, ins);
        _ = abi.mlx_vector_array_free(ins);
        try call(rc);
        var act = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(act);
        try call(abi.mlx_vector_array_get(&act, outs, 0));
        _ = abi.mlx_vector_array_free(outs);

        switch (use) {
            .gate_kept => try call(abi.mlx_array_set(&kept, gate)),
            .up_kept => try call(abi.mlx_array_set(&kept, up)),
            .gate_view_kept => {
                const flat = [_]c_int{-1};
                try call(abi.mlx_reshape(&kept, gate, &flat, 1, self.st));
            },
            else => {},
        }
        _ = abi.mlx_array_free(gate);
        _ = abi.mlx_array_free(up);
        // The reader, whose output can take the buffer that gate had.
        var neg = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(neg);
        try call(abi.mlx_negative(&neg, act, self.st));
        try call(abi.mlx_array_eval(neg));
        try read(neg, act_bits);
        if (kept_bits.len > 0) try read(kept, kept_bits);
    }

    fn read(a: abi.mlx_array, out: []u16) !void {
        try call(abi.mlx_array_eval(a));
        var bytes = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(bytes);
        try call(abi.mlx_view(&bytes, a, .uint16, abi.mlx_default_gpu_stream_new()));
        try call(abi.mlx_array_eval(bytes));
        const p = abi.mlx_array_data_uint16(bytes) orelse return error.NoData;
        @memcpy(out, p[0..out.len]);
    }
};

test "fusion_mlx: mlx_* calls fuse only when gate and up are freed, and give the separate calls' bits either way" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const a = std.testing.allocator;
    const st = abi.mlx_default_gpu_stream_new();
    const raw = abi.mlx_closure_new_func_payload(swigluBody, null, null);
    defer _ = abi.mlx_closure_free(raw);
    var swiglu: abi.mlx_closure = .{ .ctx = null };
    try call(abi.mlx_compile(&swiglu, raw, true));
    defer _ = abi.mlx_closure_free(swiglu);

    const match = qs.mlx.fusion_match;
    const shipped = match.swiglu_rows_for_test;
    match.swiglu_rows_for_test = &.{ 1, 2048 };
    defer match.swiglu_rows_for_test = shipped;
    for (DTYPES) |dt| for (std.enums.values(Use)) |use| {
        const rows: i32 = if (use == .rows_512) 512 else 1;
        if (rows > 1 and !ctx.dev.info.supportsNax()) continue;
        const n = 9216;
        const k = 2560;
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x5316_3000 + @as(u64, @backingInt(use)) });
        defer case.deinit();
        if (rows == 1) _ = try case.dimsAllow(.{ .M = rows }, .{ .one = &.{.M} });
        const opts: test_operands.InputOpts = .{ .layout = .packed_no_contract };
        var mlp: Mlp = .{
            .x = (try case.mlxInput("x", dt.dtype(), &.{ rows, k }, opts)).mlx_arr.?,
            .x2 = (try case.mlxInput("x2", dt.dtype(), &.{ rows, k }, opts)).mlx_arr.?,
            .gate = undefined,
            .up = undefined,
            .swiglu = swiglu,
            .st = st,
        };
        for ([_]*[3]abi.mlx_array{ &mlp.gate, &mlp.up }, [_][3][]const u8{ .{ "gw", "gs", "gb" }, .{ "uw", "us", "ub" } }) |w, names| {
            w.* = .{
                (try case.mlxInput(names[0], .uint32, &.{ n, k / 8 }, opts)).mlx_arr.?,
                (try case.mlxInput(names[1], dt.dtype(), &.{ n, k / 64 }, opts)).mlx_arr.?,
                (try case.mlxInput(names[2], dt.dtype(), &.{ n, k / 64 }, opts)).mlx_arr.?,
            };
        }

        const total: usize = @intCast(rows * n);
        const keeps = switch (use) {
            .gate_kept, .up_kept, .gate_view_kept, .gate_read_twice => true,
            else => false,
        };
        const bits = try a.alloc(u16, 4 * total);
        defer a.free(bits);
        const kept_len = if (keeps) total else 0;
        // The reference keeps both arrays until the end, so it never fuses.
        const before = qs.mlx.order_window.fusedCount();
        try reference(&mlp, use, bits[0..total], bits[total..][0..kept_len]);
        try std.testing.expectEqual(before, qs.mlx.order_window.fusedCount());
        // `.freed` is the first use, so the pipeline is there for the others too, which must refuse for their own reason.
        if (use == .freed or use == .up_first) try waitForFusion(mlp, use, bits[2 * total ..][0..total]);
        const start = qs.mlx.order_window.fusedCount();
        try mlp.run(use, bits[2 * total ..][0..total], bits[3 * total ..][0..kept_len]);
        const fusions = qs.mlx.order_window.fusedCount() - start;
        std.debug.print("[fusion_mlx] {s} {s}: {d} fused\n", .{ @tagName(dt), @tagName(use), fusions });
        try std.testing.expectEqual(@as(u64, if (use == .freed or use == .up_first) 1 else 0), fusions);
        const shape: Shape = .{ .m = @intCast(rows), .n = n, .k = k };
        try expectBits(bits[0..total], bits[2 * total ..][0..total], shape, "separate mlx_* calls");
        try expectBits(bits[total..][0..kept_len], bits[3 * total ..][0..kept_len], shape, "the kept array of separate calls");
        try case.finish();
    };
}

/// The same values from calls that are evaluated one at a time.
fn reference(mlp: *const Mlp, use: Use, act_bits: []u16, kept_bits: []u16) !void {
    const gate = try mlp.matmul(mlp.x, mlp.gate);
    defer _ = abi.mlx_array_free(gate);
    const up = try mlp.matmul(if (use == .other_x) mlp.x2 else mlp.x, mlp.up);
    defer _ = abi.mlx_array_free(up);
    try call(abi.mlx_array_eval(gate));
    try call(abi.mlx_array_eval(up));
    var t: [4]abi.mlx_array = undefined;
    for (&t) |*v| v.* = abi.mlx_array_new();
    defer for (t) |v| {
        _ = abi.mlx_array_free(v);
    };
    try call(abi.mlx_sigmoid(&t[0], gate, mlp.st));
    try call(abi.mlx_multiply(&t[1], gate, t[0], mlp.st));
    try call(abi.mlx_multiply(&t[2], t[1], up, mlp.st));
    try call(abi.mlx_negative(&t[3], t[2], mlp.st));
    try Mlp.read(t[3], act_bits);
    if (kept_bits.len == 0) return;
    if (use == .gate_read_twice) {
        try call(abi.mlx_negative(&t[0], gate, mlp.st));
        return Mlp.read(t[0], kept_bits);
    }
    try Mlp.read(if (use == .up_kept) up else gate, kept_bits);
}

/// What the program does with `gelu_approx(gate)` in Gemma's `gelu_approx(gate_proj(x)) * up_proj(x)`.
const GeluUse = enum {
    /// Frees it, as the expression above does. `gate` is gone before `up` is made.
    freed,
    freed_512,
    /// MLX's commit rule can put these 42 MB results into command buffers of their own, so it need not fuse.
    freed_2048,
    gelu_kept,
    gelu_read_twice,
    gelu_evaluated,
    /// `up * gelu`: the order of two NaNs differs.
    up_first,
    /// 256 rows: not measured.
    rows_256,
    /// One row of `up` for all rows.
    broadcast,

    fn rows(self: GeluUse) i32 {
        return switch (self) {
            .freed_512, .broadcast => 512,
            .freed_2048 => 2048,
            .rows_256 => 256,
            else => 1,
        };
    }

    fn fuses(self: GeluUse) bool {
        return switch (self) {
            .freed, .freed_512 => true,
            else => false,
        };
    }
};

const GeluMlp = struct {
    gate_in: abi.mlx_array,
    up_in: abi.mlx_array,
    gelu: abi.mlx_closure,
    st: abi.mlx_stream,

    /// Copies stand for the two matmuls.
    fn run(self: *const GeluMlp, use: GeluUse, apart: bool, act_bits: []u16, kept_bits: []u16) !void {
        var gate = abi.mlx_array_new();
        try call(abi.mlx_negative(&gate, self.gate_in, self.st));
        const ins = abi.mlx_vector_array_new_value(gate);
        var outs = abi.mlx_vector_array_new();
        try call(abi.mlx_closure_apply(&outs, self.gelu, ins));
        _ = abi.mlx_vector_array_free(ins);
        _ = abi.mlx_array_free(gate);
        var gelu = abi.mlx_array_new();
        try call(abi.mlx_vector_array_get(&gelu, outs, 0));
        _ = abi.mlx_vector_array_free(outs);
        if (apart or use == .gelu_evaluated) try call(abi.mlx_array_eval(gelu));
        var up = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(up);
        try call(abi.mlx_negative(&up, self.up_in, self.st));
        var kept = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(kept);
        if (use == .gelu_read_twice) try call(abi.mlx_negative(&kept, gelu, self.st));
        var act = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(act);
        if (use == .up_first) {
            try call(abi.mlx_multiply(&act, up, gelu, self.st));
        } else {
            try call(abi.mlx_multiply(&act, gelu, up, self.st));
        }
        if (use == .gelu_kept) try call(abi.mlx_array_set(&kept, gelu));
        _ = abi.mlx_array_free(gelu);
        var neg = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(neg);
        try call(abi.mlx_negative(&neg, act, self.st));
        try Mlp.read(neg, act_bits);
        if (kept_bits.len > 0) try Mlp.read(kept, kept_bits);
    }
};

test "fusion_mlx: gelu_approx(a) * b fuses only when the gelu is freed, and gives the separate calls' bits either way" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const a = std.testing.allocator;
    for (DTYPES) |dt| for (std.enums.values(GeluUse)) |use| {
        const n = 10240;
        const rows = use.rows();
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x5316_4000 + @as(u64, @backingInt(use)) });
        defer case.deinit();
        if (rows == 1 or use == .broadcast) _ = try case.dimsAllow(.{ .M = 1 }, .{ .one = &.{.M} });
        var consts = try geluConsts(&case, dt);
        const raw = abi.mlx_closure_new_func_payload(geluBody, &consts, null);
        defer _ = abi.mlx_closure_free(raw);
        var gelu: abi.mlx_closure = .{ .ctx = null };
        try call(abi.mlx_compile(&gelu, raw, true));
        defer _ = abi.mlx_closure_free(gelu);
        const opts: test_operands.InputOpts = .{ .layout = .packed_no_contract };
        const mlp: GeluMlp = .{
            .gate_in = (try case.mlxInput("gate", dt.dtype(), &.{ rows, n }, opts)).mlx_arr.?,
            .up_in = (try case.mlxInput("up", dt.dtype(), &.{ if (use == .broadcast) 1 else rows, n }, opts)).mlx_arr.?,
            .gelu = gelu,
            .st = abi.mlx_default_gpu_stream_new(),
        };
        const total: usize = @intCast(rows * n);
        const kept_len = if (use == .gelu_kept or use == .gelu_read_twice) total else 0;
        const bits = try a.alloc(u16, 4 * total);
        defer a.free(bits);
        const before = qs.mlx.order_window.fusedCount();
        try mlp.run(use, true, bits[0..total], bits[total..][0..kept_len]);
        try std.testing.expectEqual(before, qs.mlx.order_window.fusedCount());
        if (use.fuses()) try waitForFusion(mlp, use, bits[2 * total ..][0..total]);
        const start = qs.mlx.order_window.fusedCount();
        try mlp.run(use, false, bits[2 * total ..][0..total], bits[3 * total ..][0..kept_len]);
        const fusions = qs.mlx.order_window.fusedCount() - start;
        std.debug.print("[fusion_mlx] gelu {s} {s}: {d} fused\n", .{ @tagName(dt), @tagName(use), fusions });
        if (use != .freed_2048) try std.testing.expectEqual(@as(u64, @intFromBool(use.fuses())), fusions);
        const shape: Shape = .{ .m = @intCast(rows), .n = n, .k = n };
        try expectBits(bits[0..total], bits[2 * total ..][0..total], shape, "separate mlx_* calls");
        try expectBits(bits[total..][0..kept_len], bits[3 * total ..][0..kept_len], shape, "the kept array of separate calls");
        try case.finish();
    };
}

/// Runs a program that fuses until it does: the first runs compile the pipeline on another thread.
fn waitForFusion(program: anytype, use: anytype, out: []u16) !void {
    const start = qs.mlx.order_window.fusedCount();
    for (0..10_000) |_| {
        if (@TypeOf(program) == GeluMlp) try program.run(use, false, out, &.{}) else try program.run(use, out, &.{});
        if (qs.mlx.order_window.fusedCount() != start) return;
    }
    return error.NeverFused;
}
