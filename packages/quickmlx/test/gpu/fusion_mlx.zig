// SPDX-License-Identifier: Apache-2.0
//! Bit tests of the fusion in the eager `mlx_*` stream (`packages/quickmlx/src/fusion_match.zig`). The reference is what MLX 0.33.0
//! runs for `gelu_approx(gate) * up`: the three kernels it compiles for the gelu, and its multiply. No tolerance anywhere.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const quickmlx = @import("quickmlx");
const fusion = @import("quickgroup_fusion");
const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;

const route = quickmlx.mlx.stock_route;
const binary = quickmlx.mlx.stock_binary;
const fused = quickmlx.mlx.stock_fused_qmm;
const g = fusion.graphs.mlx;

pub const Dt = enum {
    bf16,
    f16,
    fn dtype(self: Dt) qs.DType {
        return if (self == .bf16) .bfloat16 else .float16;
    }
    fn routeType(self: Dt) route.FloatDType {
        return if (self == .bf16) .bfloat16 else .float16;
    }
    fn bits(self: Dt, v: f32) u16 {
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

/// The three kernels that stock MLX 0.33.0 makes of `nn.gelu_approx`. The names of those three in a trace of a Gemma 3 request give this split and operand order; the last
/// name is cut after its first `Add`, and the rest follows `activations.py`.
fn compiledKernels(comptime dt: []const u8, comptime t: []const u8) []const u8 {
    var s: []const u8 = "";
    for ([_]u32{ 1, 4 }) |n| {
        const end = dt ++ (if (n == 1) "_contiguous" else "_contiguous_n");
        s = s ++ compiledKernel("swiglu_" ++ end, t, n, &.{ "gate", "up" }, &.{
            "sig = Sigmoid()(tmp_gate)",
            "silu = Multiply()(tmp_gate, tmp_sig)",
            "out = Multiply()(tmp_silu, tmp_up)",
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

/// MLX's flattened `utils.h`, `unary_ops.h`, `binary_ops.h`, `ternary_ops.h` prelude.
const COMPILED_SRC: []const u8 = blk: {
    @setEvalBranchQuota(20_000);
    break :blk catalog.metal_units.COMPILED_JIT_PREAMBLE_MSL ++ compiledKernels("bf16", "bfloat16_t") ++ compiledKernels("f16", "float16_t");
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

fn encodeCompiledSwiglu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor) !void {
    try encodeCompiled(ctx, enc, dt, .swiglu, &.{ gate, up }, out);
}

fn encodePrebuiltSwiglu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor) !void {
    try quickmlx.mlx.kgdag_compiled.encodeBinaryContig(ctx, enc, .swiglu, dt.dtype(), gate, up, out, @intCast(out.elemCount()), .{});
}

/// The kernels of stock's gelu, for a caller that puts something between them. `t` and `c` hold what they pass on.
fn encodeCompiledGelu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, comptime step: enum { clip, cube, tanh }, x: qs.Tensor, t: qs.Tensor, c: qs.Tensor, out: qs.Tensor) !void {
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

/// Our KGDAG gelu, sent as the `mlx_*` layer sends it.
fn encodePrebuiltGelu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, x: qs.Tensor, out: qs.Tensor) !void {
    try quickmlx.mlx.kgdag_compiled.encodeUnaryContig(ctx, enc, .gelu_approx, dt.dtype(), x, out, @intCast(out.elemCount()));
}

/// `gelu_approx(gate) * up` in one KGDAG elementwise kernel.
fn encodePrebuiltGeglu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor) !void {
    try quickmlx.mlx.kgdag_compiled.encodeBinaryContig(ctx, enc, .geglu, dt.dtype(), gate, up, out, @intCast(out.elemCount()), .{});
}

/// Stock's own multiply kernel.
fn encodeMultiply(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, a: qs.Tensor, b: qs.Tensor, out: qs.Tensor) !void {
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
    return catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, source, name, .mlx_safe, &.none) catch |err| {
        std.debug.print("[quicksilver] {s}: {s}\n", .{ name, qs.lastError() });
        return err;
    };
}

// ── Tests ──────────────────────────────────────────────────────────────────────

const DTYPES = [_]Dt{ .bf16, .f16 };
const Shape = struct { m: u32, n: u32 };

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
    std.debug.print("M={d} N={d}: {d} of {d} values differ from {s}; first at row {d} column {d}: 0x{x:0>4}, not 0x{x:0>4}\n", .{
        s.m, s.n, bad, want.len, what, first / s.n, first % s.n, got[first], want[first],
    });
    return error.BitsDiffer;
}

test "fusion_mlx: gelu and the product in one elementwise kernel have the bits of stock's four, for every gate pattern" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const N = 65536 * 16;
    for (DTYPES) |dt| {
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
        try expectBits(want.buf.sliceAs(u16, N).?, got.buf.sliceAs(u16, N).?, .{ .m = 16, .n = 65536 }, "stock's gelu and multiply");
    }
}

// ── Through the mlx_* calls ────────────────────────────────────────────────────

const abi = quickmlx.mlx;

fn call(rc: c_int) !void {
    if (rc != 0) return error.MlxCallFailed;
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

/// What the program does with `gelu_approx(gate)` in Gemma's `gelu_approx(gate_proj(x)) * up_proj(x)`.
const Use = enum {
    /// Frees it, as the expression above does. `gate` is gone before `up` is made.
    freed,
    /// At 512 rows `up` can then take the buffer of `gate`, and the pair must stay separate.
    freed_512,
    /// As before, but `gate` lives on until the product is made.
    gate_kept_512,
    /// MLX's commit rule can put these 42 MB results into command buffers of their own, so it need not fuse.
    gate_kept_2048,
    gelu_kept,
    gelu_read_twice,
    gelu_evaluated,
    /// `up * gelu`: the order of two NaNs differs.
    up_first,
    /// 256 rows: not measured.
    rows_256,
    /// One row of `up` for all rows.
    broadcast,
    fn rows(self: Use) i32 {
        return switch (self) {
            .freed_512, .gate_kept_512, .broadcast => 512,
            .gate_kept_2048 => 2048,
            .rows_256 => 256,
            else => 1,
        };
    }

    /// null: it depends on the pool or the commit rule.
    fn fuses(self: Use) ?bool {
        return switch (self) {
            .freed, .gate_kept_512 => true,
            .freed_512, .gate_kept_2048 => null,
            else => false,
        };
    }
};

const Program = struct {
    gate_in: abi.mlx_array,
    up_in: abi.mlx_array,
    gelu: abi.mlx_closure,
    st: abi.mlx_stream,
    /// Copies stand for the two matmuls.
    fn run(self: *const Program, use: Use, apart: bool, act_bits: []u16, kept_bits: []u16) !void {
        var gate = abi.mlx_array_new();
        try call(abi.mlx_negative(&gate, self.gate_in, self.st));
        const ins = abi.mlx_vector_array_new_value(gate);
        var outs = abi.mlx_vector_array_new();
        try call(abi.mlx_closure_apply(&outs, self.gelu, ins));
        _ = abi.mlx_vector_array_free(ins);
        const keep_gate = use == .gate_kept_512 or use == .gate_kept_2048;
        if (!keep_gate) _ = abi.mlx_array_free(gate);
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
        if (keep_gate) _ = abi.mlx_array_free(gate);
        if (use == .gelu_kept) try call(abi.mlx_array_set(&kept, gelu));
        _ = abi.mlx_array_free(gelu);
        var neg = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(neg);
        try call(abi.mlx_negative(&neg, act, self.st));
        try read(neg, act_bits);
        if (kept_bits.len > 0) try read(kept, kept_bits);
    }
};

test "fusion_mlx: gelu_approx(a) * b fuses only when the gelu is freed, and gives the separate calls' bits either way" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const a = std.testing.allocator;
    for (DTYPES) |dt| for (std.enums.values(Use)) |use| {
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
        const mlp: Program = .{
            .gate_in = (try case.mlxInput("gate", dt.dtype(), &.{ rows, n }, opts)).mlx_arr.?,
            .up_in = (try case.mlxInput("up", dt.dtype(), &.{ if (use == .broadcast) 1 else rows, n }, opts)).mlx_arr.?,
            .gelu = gelu,
            .st = abi.mlx_default_gpu_stream_new(),
        };
        const total: usize = @intCast(rows * n);
        const kept_len = if (use == .gelu_kept or use == .gelu_read_twice) total else 0;
        const bits = try a.alloc(u16, 4 * total);
        defer a.free(bits);
        const before = quickmlx.mlx.order_window.fusedCount();
        try mlp.run(use, true, bits[0..total], bits[total..][0..kept_len]);
        try std.testing.expectEqual(before, quickmlx.mlx.order_window.fusedCount());
        if (use.fuses() orelse false) try waitForFusion(mlp, use, bits[2 * total ..][0..total]);
        const start = quickmlx.mlx.order_window.fusedCount();
        try mlp.run(use, false, bits[2 * total ..][0..total], bits[3 * total ..][0..kept_len]);
        const fusions = quickmlx.mlx.order_window.fusedCount() - start;
        std.debug.print("[fusion_mlx] {s} {s}: {d} fused\n", .{ @tagName(dt), @tagName(use), fusions });
        if (use.fuses()) |want| try std.testing.expectEqual(@as(u64, @intFromBool(want)), fusions);
        const shape: Shape = .{ .m = @intCast(rows), .n = n };
        try expectBits(bits[0..total], bits[2 * total ..][0..total], shape, "separate mlx_* calls");
        try expectBits(bits[total..][0..kept_len], bits[3 * total ..][0..kept_len], shape, "the kept array of separate calls");
        try case.finish();
    };
}

/// Runs a program that fuses until it does: the first runs compile the pipeline on another thread.
fn waitForFusion(program: Program, use: Use, out: []u16) !void {
    const start = quickmlx.mlx.order_window.fusedCount();
    for (0..10_000) |_| {
        try program.run(use, false, out, &.{});
        if (quickmlx.mlx.order_window.fusedCount() != start) return;
    }
    return error.NeverFused;
}

// ── Exhaustive KGDAG vs vendored MLX 0.33.0 operator functor reference (all 146 contiguous + GDN graphs) ──

const kgdag_compiled = quickmlx.mlx.kgdag_compiled;

const StockRefParams = extern struct {
    pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
    n: u32,
    op: u32,
    p0: u32,
    p1: u32,
    p2: u32,
};

/// Vendored MLX 0.33.0 operator functor reference (verbatim `utils.h`/`unary_ops.h`/`binary_ops.h`
/// functors in `.mlx_safe`) covering all 25 prebuilt chains; real stock MLX parity is checked
/// separately by `scripts/abi/cases/compile.tsv` and the unfused `mlx_*` closure tests below.
const MLX_FUNCTOR_REF_SRC: []const u8 = catalog.metal_units.COMPILED_JIT_PREAMBLE_MSL ++ kernel_abi.mslStruct(StockRefParams) ++
    \\template <typename T>
    \\METAL_FUNC T ref_u1(T x, uint op) {
    \\  switch (op) {
    \\    case 0u: { T sg = Sigmoid()(x); return Multiply()(x, sg); } // silu
    \\    case 1u: { // gelu_approx
    \\      T t = Minimum()(Maximum()(x, static_cast<T>(-10.0f)), static_cast<T>(10.0f));
    \\      T a = Add()(t, Multiply()(static_cast<T>(0.044715f), Power()(t, static_cast<T>(3.0f))));
    \\      T u = Add()(static_cast<T>(1.0f), Tanh()(Multiply()(static_cast<T>(0.7978845608028654f), a)));
    \\      T v = u;
    \\      return Add()(Multiply()(Multiply()(static_cast<T>(0.5f), x), v),
    \\                   Multiply()(Multiply()(static_cast<T>(0.5f), t), Subtract()(u, v)));
    \\    }
    \\    case 2u: { T t = Divide()(x, static_cast<T>(4.0f)); return Multiply()(t, Sigmoid()(t)); } // hc_act
    \\    case 3u: { return Divide()(Multiply()(x, Add()(static_cast<T>(1.0f), Erf()(Divide()(x, static_cast<T>(1.4142135623730951f))))), static_cast<T>(2.0f)); } // gelu
    \\    case 4u: { // gelu_approx_plain
    \\      T a = Add()(x, Multiply()(static_cast<T>(0.044715f), Power()(x, static_cast<T>(3.0f))));
    \\      T u = Add()(static_cast<T>(1.0f), Tanh()(Multiply()(static_cast<T>(0.7978845608028654f), a)));
    \\      return Multiply()(Multiply()(static_cast<T>(0.5f), x), u);
    \\    }
    \\    case 5u: { return Multiply()(x, Sigmoid()(Multiply()(static_cast<T>(1.702f), x))); } // gelu_fast_approx
    \\    case 6u: { return Maximum()(x, static_cast<T>(0.0f)); } // relu
    \\    case 7u: { return Square()(Maximum()(x, static_cast<T>(0.0f))); } // relu2
    \\    case 8u: { return Minimum()(Maximum()(x, static_cast<T>(0.0f)), static_cast<T>(6.0f)); } // relu6
    \\    case 9u: { return LogAddExp()(x, static_cast<T>(0.0f)); } // softplus
    \\    case 10u: { return Negative()(LogAddExp()(Negative()(x), static_cast<T>(0.0f))); } // log_sigmoid
    \\    case 11u: { return Divide()(x, Add()(static_cast<T>(1.0f), Abs()(x))); } // softsign
    \\    case 12u: { return Multiply()(x, Tanh()(LogAddExp()(x, static_cast<T>(0.0f)))); } // mish
    \\    case 13u: { return Divide()(Multiply()(x, Minimum()(Maximum()(Add()(x, static_cast<T>(3.0f)), static_cast<T>(0.0f)), static_cast<T>(6.0f))), static_cast<T>(6.0f)); } // hardswish
    \\    case 14u: { return Minimum()(Maximum()(x, static_cast<T>(-1.0f)), static_cast<T>(1.0f)); } // hard_tanh
    \\    default: { // celu1
    \\      T pos = Maximum()(x, static_cast<T>(0.0f));
    \\      T neg = Minimum()(x, static_cast<T>(0.0f));
    \\      return Add()(pos, Multiply()(static_cast<T>(1.0f), Subtract()(Exp()(Divide()(neg, static_cast<T>(1.0f))), static_cast<T>(1.0f))));
    \\    }
    \\  }
    \\}
    \\template <typename T>
    \\METAL_FUNC T ref_bits(uint b);
    \\template <> METAL_FUNC float ref_bits<float>(uint b) { return as_type<float>(b); }
    \\template <> METAL_FUNC half ref_bits<half>(uint b) { return as_type<half>(static_cast<uint16_t>(b)); }
    \\template <> METAL_FUNC bfloat16_t ref_bits<bfloat16_t>(uint b) { return as_type<bfloat16_t>(static_cast<uint16_t>(b)); }
    \\template <typename T>
    \\METAL_FUNC T ref_b2(T a, T b, uint op, uint p0, uint p1, uint p2) {
    \\  switch (op) {
    \\    case 0u: return Multiply()(ref_u1(a, 0u), b); // swiglu
    \\    case 1u: return Multiply()(ref_u1(a, 1u), b); // geglu
    \\    case 2u: return Multiply()(ref_u1(a, 4u), b); // geglu_plain
    \\    case 3u: return Multiply()(ref_u1(a, 3u), b); // geglu_exact
    \\    case 4u: return Multiply()(ref_u1(a, 5u), b); // geglu_fast
    \\    case 5u: { // swiglu_f32
    \\      float z = static_cast<float>(a);
    \\      float s = Multiply()(z, Sigmoid()(z));
    \\      return static_cast<T>(Multiply()(s, static_cast<float>(b)));
    \\    }
    \\    default: { // swiglu_oai
    \\      T c_a = ref_bits<T>(p0), c_l = ref_bits<T>(p1), c_nl = ref_bits<T>(p2);
    \\      T x_p1 = Add()(Minimum()(Maximum()(b, c_nl), c_l), static_cast<T>(1.0f));
    \\      T g = Minimum()(a, c_l);
    \\      T glu = Multiply()(g, Sigmoid()(Multiply()(c_a, g)));
    \\      return Multiply()(x_p1, glu);
    \\    }
    \\  }
    \\}
    \\#define DEF_REF_U1(Suf, T) \
    \\[[kernel]] void stock_ref_u1_##Suf(device const T* x [[buffer(0)]], device T* out [[buffer(1)]], constant StockRefParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) { \
    \\  if (i < p.n) out[i] = ref_u1(x[i], p.op); \
    \\}
    \\#define DEF_REF_B2(Suf, T) \
    \\[[kernel]] void stock_ref_b2_##Suf(device const T* a [[buffer(0)]], device const T* b [[buffer(1)]], device T* out [[buffer(2)]], constant StockRefParams& p [[buffer(3)]], uint i [[thread_position_in_grid]]) { \
    \\  if (i < p.n) out[i] = ref_b2(a[i], b[i], p.op, p.p0, p.p1, p.p2); \
    \\}
    \\#define DEF_REF_GDN(Suf, T, TA) \
    \\[[kernel]] void stock_ref_gdn_##Suf(device const TA* al [[buffer(0)]], device const T* a [[buffer(1)]], device const T* b [[buffer(2)]], device const T* db [[buffer(3)]], device float* og [[buffer(4)]], device T* ob [[buffer(5)]], constant StockRefParams& p [[buffer(6)]], uint i [[thread_position_in_grid]]) { \
    \\  if (i >= p.n) return; \
    \\  uint h = i % p.op; \
    \\  float ne = Negative()(Exp()(static_cast<float>(al[h]))); \
    \\  T sp = LogAddExp()(Add()(a[i], db[h]), static_cast<T>(0.0f)); \
    \\  og[i] = Exp()(Multiply()(ne, static_cast<float>(sp))); \
    \\  ob[i] = Sigmoid()(b[i]); \
    \\}
    \\DEF_REF_U1(bf16, bfloat16_t)
    \\DEF_REF_U1(f16, half)
    \\DEF_REF_U1(f32, float)
    \\DEF_REF_B2(bf16, bfloat16_t)
    \\DEF_REF_B2(f16, half)
    \\DEF_REF_B2(f32, float)
    \\DEF_REF_GDN(bf16_bf16, bfloat16_t, bfloat16_t)
    \\DEF_REF_GDN(bf16_f32, bfloat16_t, float)
    \\DEF_REF_GDN(f16_f16, half, half)
    \\DEF_REF_GDN(f16_f32, half, float)
    \\DEF_REF_GDN(f32_f32, float, float)
;

const StockRefU1Arg = enum { x, out };
const StockRefB2Arg = enum { a, b, out };
const StockRefGdnArg = enum { al, a, b, db, og, ob };
const StockRefGdnDims = struct { n: u32, h: u32 };
const StockRefRoute = enum { ref };

fn stockRefU1Contract(comptime dt: qs.DType) qs.op_contract.OpContract(StockRefU1Arg, StockRefRoute, ElemDims, ElemDims) {
    @setEvalBranchQuota(10_000);
    const oc = qs.op_contract;
    const suf = switch (dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        .float32 => "f32",
        else => unreachable,
    };
    const h = struct {
        fn dims(_: *const oc.Facts(StockRefU1Arg), d: ElemDims) oc.Error!oc.Need(StockRefU1Arg, ElemDims) {
            return .{ .dims = d, .elems = .initFill(d.n) };
        }
    };
    return .{
        .args = .init(.{
            .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(dt), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null },
            .out = .{ .role = .buffer_wo, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(dt), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null },
        }),
        .kernels = .init(.{ .ref = &.{"stock_ref_u1_" ++ suf} }),
        .dims = h.dims,
    };
}

fn stockRefB2Contract(comptime dt: qs.DType) qs.op_contract.OpContract(StockRefB2Arg, StockRefRoute, ElemDims, ElemDims) {
    @setEvalBranchQuota(10_000);
    const oc = qs.op_contract;
    const suf = switch (dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        .float32 => "f32",
        else => unreachable,
    };
    const h = struct {
        fn dims(_: *const oc.Facts(StockRefB2Arg), d: ElemDims) oc.Error!oc.Need(StockRefB2Arg, ElemDims) {
            return .{ .dims = d, .elems = .initFill(d.n) };
        }
    };
    return .{
        .args = .init(.{
            .a = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(dt), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null },
            .b = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(dt), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null },
            .out = .{ .role = .buffer_wo, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(dt), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null },
        }),
        .kernels = .init(.{ .ref = &.{"stock_ref_b2_" ++ suf} }),
        .dims = h.dims,
    };
}

fn stockRefGdnContract(comptime a_dt: qs.DType, comptime al_dt: qs.DType) qs.op_contract.OpContract(StockRefGdnArg, StockRefRoute, StockRefGdnDims, StockRefGdnDims) {
    @setEvalBranchQuota(10_000);
    const oc = qs.op_contract;
    const suf = (switch (a_dt) {
        .bfloat16 => "bf16_",
        .float16 => "f16_",
        .float32 => "f32_",
        else => unreachable,
    }) ++ (switch (al_dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        .float32 => "f32",
        else => unreachable,
    });
    const h = struct {
        fn arg(comptime role: oc.OperandRole, comptime d: qs.DType) oc.ArgContract(StockRefRoute) {
            return .{ .role = role, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(d), .dtype_as = null, .layout = .initFill(.row_contiguous), .extent = .exact, .in_place_with = null };
        }
        fn dims(_: *const oc.Facts(StockRefGdnArg), d: StockRefGdnDims) oc.Error!oc.Need(StockRefGdnArg, StockRefGdnDims) {
            return .{ .dims = d, .elems = .init(.{ .al = d.h, .a = d.n, .b = d.n, .db = d.h, .og = d.n, .ob = d.n }) };
        }
    };
    return .{
        .args = .init(.{
            .al = h.arg(.buffer_ro, al_dt),
            .a = h.arg(.buffer_ro, a_dt),
            .b = h.arg(.buffer_ro, a_dt),
            .db = h.arg(.buffer_ro, a_dt),
            .og = h.arg(.buffer_wo, .float32),
            .ob = h.arg(.buffer_wo, a_dt),
        }),
        .kernels = .init(.{ .ref = &.{"stock_ref_gdn_" ++ suf} }),
        .dims = h.dims,
    };
}

fn fillEdgeFloatBuf(dt: qs.DType, buf: *test_operands.OwnedTensor, n: usize, salt: u64) void {
    var rng = test_operands.Rng.init(0xC011_5EED ^ salt);
    switch (dt) {
        .bfloat16 => {
            const s = buf.buf.sliceAs(u16, n).?;
            const sp = Dt.bf16.specials();
            for (s, 0..) |*dst, i| {
                dst.* = if (i < sp.len) sp[i] else qs.f32ToBf16(rng.nextUnitF32() * 12.0);
            }
        },
        .float16 => {
            const s = buf.buf.sliceAs(u16, n).?;
            const sp = Dt.f16.specials();
            for (s, 0..) |*dst, i| {
                dst.* = if (i < sp.len) sp[i] else @bitCast(@as(f16, @floatCast(rng.nextUnitF32() * 12.0)));
            }
        },
        .float32 => {
            const s = buf.buf.sliceAs(u32, n).?;
            const sp = [_]u32{ 0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x0080_0000, 0x3f80_0000, 0xbf80_0000, 0x4120_0000, 0xc120_0000, 0x4128_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000 };
            for (s, 0..) |*dst, i| {
                dst.* = if (i < sp.len) sp[i] else @bitCast(rng.nextUnitF32() * 12.0);
            }
        },
        else => unreachable,
    }
}

test "fusion_mlx: all 96 KGDAG 1-input contiguous kernels (v and vn) match Stock MLX 0.33.0 compiled kernels bit-for-bit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const shapes = [_]u32{ 257, 65539 };
    const float_dts = [_]qs.DType{ .bfloat16, .float16, .float32 };
    const kinds = std.enums.values(kgdag_compiled.UnaryKind);
    inline for (float_dts) |dt| {
        const suf = switch (dt) {
            .bfloat16 => "bf16",
            .float16 => "f16",
            .float32 => "f32",
            else => unreachable,
        };
        const ref_pso = try compile(&ctx, MLX_FUNCTOR_REF_SRC, "stock_ref_u1_" ++ suf);
        const ref_c = comptime stockRefU1Contract(dt);
        for (shapes) |n| {
            const ni: i32 = @intCast(n);
            var x = try test_operands.allocOut(&ctx, &.{ni}, dt);
            defer x.deinit();
            var want = try test_operands.allocOut(&ctx, &.{ni}, dt);
            defer want.deinit();
            var got = try test_operands.allocOut(&ctx, &.{ni}, dt);
            defer got.deinit();
            fillEdgeFloatBuf(dt, &x, n, @as(u64, n) ^ @intFromEnum(dt));
            const nbytes = @as(usize, n) * dt.byteSize();

            for (kinds, 0..) |k, op_idx| {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                const rf: qs.op_contract.Facts(StockRefU1Arg) = .init(.{ .x = x.tensor.facts(), .out = want.tensor.facts() });
                const rv = try qs.op_contract.validate(&ref_c, .ref, &rf, .{ .n = n });
                try enc.bindPipeline(rv.ticket(), ref_pso);
                try enc.setTensorReadOnly(x.tensor, 0);
                try enc.setTensor(want.tensor, 1);
                var rp: StockRefParams = .{ .n = n, .op = @intCast(op_idx), .p0 = 0, .p1 = 0, .p2 = 0 };
                try enc.setValue(StockRefParams, &rp, 2);
                try enc.launchThreads(rv.ticket(), .{ n, 1, 1 }, .{ @min(n, ref_pso.max_tg_threads), 1, 1 });

                try kgdag_compiled.encodeUnaryContig(&ctx, &enc, k, dt, x.tensor, got.tensor, n);
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqualSlices(u8, want.buf.sliceAs(u8, nbytes).?, got.buf.sliceAs(u8, nbytes).?);
            }
        }
    }
}

test "fusion_mlx: all 40 KGDAG 2-input contiguous kernels (vv and vvn) match Stock MLX 0.33.0 compiled kernels bit-for-bit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const shapes = [_]u32{ 257, 65539 };
    const float_dts = [_]qs.DType{ .bfloat16, .float16, .float32 };
    const kinds = std.enums.values(kgdag_compiled.BinaryKind);
    inline for (float_dts) |dt| {
        const suf = switch (dt) {
            .bfloat16 => "bf16",
            .float16 => "f16",
            .float32 => "f32",
            else => unreachable,
        };
        const ref_pso = try compile(&ctx, MLX_FUNCTOR_REF_SRC, "stock_ref_b2_" ++ suf);
        const ref_c = comptime stockRefB2Contract(dt);
        const oai_alpha = quickmlx.mlx.compile_fuse.f32ToDTypeBits(dt, 1.702).?;
        const oai_limit = quickmlx.mlx.compile_fuse.f32ToDTypeBits(dt, 7.0).?;
        const oai_neg_limit = quickmlx.mlx.compile_fuse.f32ToDTypeBits(dt, -7.0).?;
        for (shapes) |n| {
            const ni: i32 = @intCast(n);
            var a = try test_operands.allocOut(&ctx, &.{ni}, dt);
            defer a.deinit();
            var b = try test_operands.allocOut(&ctx, &.{ni}, dt);
            defer b.deinit();
            var want = try test_operands.allocOut(&ctx, &.{ni}, dt);
            defer want.deinit();
            var got = try test_operands.allocOut(&ctx, &.{ni}, dt);
            defer got.deinit();
            fillEdgeFloatBuf(dt, &a, n, @as(u64, n) ^ 0xA1);
            fillEdgeFloatBuf(dt, &b, n, @as(u64, n) ^ 0xB2);
            const nbytes = @as(usize, n) * dt.byteSize();

            inline for (kinds, 0..) |k, op_idx| {
                if (comptime k.supports(dt)) {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginCompute();
                    const rf: qs.op_contract.Facts(StockRefB2Arg) = .init(.{ .a = a.tensor.facts(), .b = b.tensor.facts(), .out = want.tensor.facts() });
                    const rv = try qs.op_contract.validate(&ref_c, .ref, &rf, .{ .n = n });
                    try enc.bindPipeline(rv.ticket(), ref_pso);
                    try enc.setTensorReadOnly(a.tensor, 0);
                    try enc.setTensorReadOnly(b.tensor, 1);
                    try enc.setTensor(want.tensor, 2);
                    var rp: StockRefParams = .{ .n = n, .op = @intCast(op_idx), .p0 = oai_alpha, .p1 = oai_limit, .p2 = oai_neg_limit };
                    try enc.setValue(StockRefParams, &rp, 3);
                    try enc.launchThreads(rv.ticket(), .{ n, 1, 1 }, .{ @min(n, ref_pso.max_tg_threads), 1, 1 });

                    try kgdag_compiled.encodeBinaryContig(&ctx, &enc, k, dt, a.tensor, b.tensor, got.tensor, n, .{
                        .p0 = oai_alpha,
                        .p1 = oai_limit,
                        .p2 = oai_neg_limit,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    try std.testing.expectEqualSlices(u8, want.buf.sliceAs(u8, nbytes).?, got.buf.sliceAs(u8, nbytes).?);
                }
            }
        }
    }
}

test "fusion_mlx: all 10 KGDAG GDN gdn_g and gdn_g_beta kernels match Stock MLX 0.33.0 compiled kernels bit-for-bit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const n: u32 = 768;
    const heads: u32 = 32;
    const Pair = struct { a: qs.DType, al: qs.DType, suf: []const u8 };
    const pairs = [_]Pair{
        .{ .a = .bfloat16, .al = .bfloat16, .suf = "bf16_bf16" },
        .{ .a = .bfloat16, .al = .float32, .suf = "bf16_f32" },
        .{ .a = .float16, .al = .float16, .suf = "f16_f16" },
        .{ .a = .float16, .al = .float32, .suf = "f16_f32" },
        .{ .a = .float32, .al = .float32, .suf = "f32_f32" },
    };
    inline for (pairs) |pair| {
        const ref_pso = try compile(&ctx, MLX_FUNCTOR_REF_SRC, "stock_ref_gdn_" ++ pair.suf);
        const ref_c = comptime stockRefGdnContract(pair.a, pair.al);
        const hi: i32 = @intCast(heads);
        var al = try test_operands.allocOut(&ctx, &.{hi}, pair.al);
        defer al.deinit();
        var a = try test_operands.allocOut(&ctx, &.{ 24, hi }, pair.a);
        defer a.deinit();
        var b = try test_operands.allocOut(&ctx, &.{ 24, hi }, pair.a);
        defer b.deinit();
        var db = try test_operands.allocOut(&ctx, &.{hi}, pair.a);
        defer db.deinit();
        var want_g = try test_operands.allocOut(&ctx, &.{ 24, hi }, .float32);
        defer want_g.deinit();
        var want_b = try test_operands.allocOut(&ctx, &.{ 24, hi }, pair.a);
        defer want_b.deinit();
        var got_g1 = try test_operands.allocOut(&ctx, &.{ 24, hi }, .float32);
        defer got_g1.deinit();
        var got_g2 = try test_operands.allocOut(&ctx, &.{ 24, hi }, .float32);
        defer got_g2.deinit();
        var got_b = try test_operands.allocOut(&ctx, &.{ 24, hi }, pair.a);
        defer got_b.deinit();

        fillEdgeFloatBuf(pair.al, &al, heads, 0x101);
        fillEdgeFloatBuf(pair.a, &a, n, 0x202);
        fillEdgeFloatBuf(pair.a, &b, n, 0x303);
        fillEdgeFloatBuf(pair.a, &db, heads, 0x404);

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const rf: qs.op_contract.Facts(StockRefGdnArg) = .init(.{
            .al = al.tensor.facts(),
            .a = a.tensor.facts(),
            .b = b.tensor.facts(),
            .db = db.tensor.facts(),
            .og = want_g.tensor.facts(),
            .ob = want_b.tensor.facts(),
        });
        const rv = try qs.op_contract.validate(&ref_c, .ref, &rf, .{ .n = n, .h = heads });
        try enc.bindPipeline(rv.ticket(), ref_pso);
        try enc.setTensorReadOnly(al.tensor, 0);
        try enc.setTensorReadOnly(a.tensor, 1);
        try enc.setTensorReadOnly(b.tensor, 2);
        try enc.setTensorReadOnly(db.tensor, 3);
        try enc.setTensor(want_g.tensor, 4);
        try enc.setTensor(want_b.tensor, 5);
        var rp: StockRefParams = .{ .n = n, .op = heads, .p0 = 0, .p1 = 0, .p2 = 0 };
        try enc.setValue(StockRefParams, &rp, 6);
        try enc.launchThreads(rv.ticket(), .{ n, 1, 1 }, .{ @min(n, ref_pso.max_tg_threads), 1, 1 });

        try kgdag_compiled.encodeGdnG(&ctx, &enc, pair.a, pair.al, al.tensor, a.tensor, db.tensor, got_g1.tensor, n, heads);
        try kgdag_compiled.encodeGdnGBeta(&ctx, &enc, pair.a, pair.al, al.tensor, a.tensor, b.tensor, db.tensor, got_g2.tensor, got_b.tensor, n, heads);
        enc.end();
        _ = try cb.commitAndWait();

        const g_bytes = @as(usize, n) * @sizeOf(f32);
        const b_bytes = @as(usize, n) * pair.a.byteSize();
        try std.testing.expectEqualSlices(u8, want_g.buf.sliceAs(u8, g_bytes).?, got_g1.buf.sliceAs(u8, g_bytes).?);
        try std.testing.expectEqualSlices(u8, want_g.buf.sliceAs(u8, g_bytes).?, got_g2.buf.sliceAs(u8, g_bytes).?);
        try std.testing.expectEqualSlices(u8, want_b.buf.sliceAs(u8, b_bytes).?, got_b.buf.sliceAs(u8, b_bytes).?);
    }
}

test "fusion_mlx: kgdag_compiled op_contract refuses invalid dtype, zero size, and short output" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var x = try test_operands.allocOut(&ctx, &.{16}, .bfloat16);
    defer x.deinit();
    var short_out = try test_operands.allocOut(&ctx, &.{8}, .bfloat16);
    defer short_out.deinit();
    var x_f32 = try test_operands.allocOut(&ctx, &.{16}, .float32);
    defer x_f32.deinit();
    var x_i32 = try test_operands.allocOut(&ctx, &.{16}, .int32);
    defer x_i32.deinit();

    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginCompute();
    try std.testing.expectError(qs.Error.InvalidShape, kgdag_compiled.encodeUnaryContig(&ctx, &enc, .silu, .bfloat16, x.tensor, x.tensor, 0));
    try std.testing.expectError(qs.Error.InvalidDType, kgdag_compiled.encodeUnaryContig(&ctx, &enc, .silu, .int32, x_i32.tensor, x_i32.tensor, 16));
    try std.testing.expectError(qs.Error.InvalidShape, kgdag_compiled.encodeUnaryContig(&ctx, &enc, .silu, .bfloat16, x.tensor, short_out.tensor, 16));
    try std.testing.expectError(qs.Error.InvalidDType, kgdag_compiled.encodeBinaryContig(&ctx, &enc, .swiglu_f32, .float32, x_f32.tensor, x_f32.tensor, x_f32.tensor, 16, .{}));
    try std.testing.expectError(qs.Error.InvalidShape, kgdag_compiled.encodeGdnG(&ctx, &enc, .bfloat16, .bfloat16, x.tensor, x.tensor, x.tensor, x_f32.tensor, 16, 0));
    enc.end();
}

// ── 4-bit matmul pair + SwiGLU KGDAG fusion (#9) ───────────────────────────────

const Q4Shape = struct { m: u32, n: u32, k: u32 };
const Q4Weights = fused.Weights;

fn q4Plan(ctx: *qs.Context, dt: Dt, s: Q4Shape) !route.QmmPlan {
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
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = info.gpuCoreCount(),
    })) {
        .stock => |p| p,
        .unavailable => error.NoStockKernel,
    };
}

fn q4EncodeMatmul(ctx: *qs.Context, enc: *qs.Encoder, p: route.QmmPlan, s: Q4Shape, x: qs.Tensor, w: Q4Weights, y: qs.Tensor) !void {
    try route.encodeQmm(ctx, enc, p, x, w.w, w.scales, w.biases, null, y, s.m, @intCast(s.n), @intCast(s.k));
}

fn q4EncodeFused(ctx: *qs.Context, enc: *qs.Encoder, p: route.QmmPlan, s: Q4Shape, x: qs.Tensor, gate: Q4Weights, up: Q4Weights, y: qs.Tensor) !void {
    try fused.encode(ctx, enc, &p, x, gate, up, y, s.m, s.n, s.k);
}

const Q4_GUARD: usize = 4096;
const Q4_GUARD_BITS: u16 = 0xa5a5;

const Q4Case = struct {
    ctx: *qs.Context,
    dt: Dt,
    s: Q4Shape,
    bufs: [11]test_operands.OwnedTensor = undefined,
    n_bufs: usize = 0,
    x: qs.Tensor = undefined,
    gate: Q4Weights = undefined,
    up: Q4Weights = undefined,
    gate_y: qs.Tensor = undefined,
    up_y: qs.Tensor = undefined,
    ref: qs.Tensor = undefined,
    out: []u16 = undefined,
    out_t: qs.Tensor = undefined,
    fn init(self: *Q4Case, ctx: *qs.Context, dt: Dt, s: Q4Shape) !void {
        self.* = .{ .ctx = ctx, .dt = dt, .s = s };
        errdefer self.deinit();
        const m: i32 = @intCast(s.m);
        const n: i32 = @intCast(s.n);
        const k: i32 = @intCast(s.k);
        self.x = try self.tensor(&.{ m, k }, dt.dtype());
        for ([_]*Q4Weights{ &self.gate, &self.up }) |w| {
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
        const whole = try self.tensor(&.{@intCast(total + 2 * Q4_GUARD)}, dt.dtype());
        self.out = self.slice(u16, self.n_bufs - 1);
        self.out_t = try whole.advanceBytes(Q4_GUARD * 2);
        self.out_t.ndim = 2;
        self.out_t.shape[0] = m;
        self.out_t.shape[1] = n;
        self.out_t.strides[0] = n;
        self.out_t.strides[1] = 1;
    }

    fn deinit(self: *Q4Case) void {
        for (self.bufs[0..self.n_bufs]) |*b| b.deinit();
        self.n_bufs = 0;
    }

    fn tensor(self: *Q4Case, dims: []const i32, dt: qs.DType) !qs.Tensor {
        self.bufs[self.n_bufs] = try test_operands.allocOut(self.ctx, dims, dt);
        self.n_bufs += 1;
        return self.bufs[self.n_bufs - 1].tensor;
    }

    fn slice(self: *Q4Case, comptime T: type, idx: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, self.bufs[idx].bytesMut()));
    }

    fn fillRandom(self: *Q4Case, seed: u64, special_rows: bool) void {
        var r = test_operands.Rng.init(seed);
        const sp = self.dt.specials();
        for (self.slice(u16, 0), 0..) |*v, i| {
            v.* = self.dt.bits(r.nextUnitF32() * 2);
            if (i % 97 == 0) v.* = sp[r.nextU64() % 8];
            if (special_rows and i % (self.s.k * 5) == 3) v.* = sp[11 + (i / (self.s.k * 5)) % 5];
        }
        for ([_]usize{ 1, 4 }) |base| {
            for (self.slice(u32, base)) |*v| v.* = @truncate(r.nextU64());
            for (self.slice(u16, base + 1)) |*v| v.* = self.dt.bits(r.nextUnitF32() * 0.01);
            for (self.slice(u16, base + 2)) |*v| v.* = self.dt.bits(r.nextUnitF32() * 0.075);
        }
    }

    fn fillExhaustive(self: *Q4Case, pass: usize) void {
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

    fn run(self: *Q4Case) !void {
        const p = try q4Plan(self.ctx, self.dt, self.s);
        @memset(self.out, Q4_GUARD_BITS);
        {
            var cb = try self.ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            try q4EncodeMatmul(self.ctx, &enc, p, self.s, self.x, self.gate, self.gate_y);
            try q4EncodeMatmul(self.ctx, &enc, p, self.s, self.x, self.up, self.up_y);
            enc.memoryBarrierBuffers();
            try encodeCompiledSwiglu(self.ctx, &enc, self.dt, self.gate_y, self.up_y, self.ref);
            try q4EncodeFused(self.ctx, &enc, p, self.s, self.x, self.gate, self.up, self.out_t);
            enc.end();
            _ = try cb.commitAndWait();
        }
        const want = self.slice(u16, 9);
        try expectBits(want, self.out[Q4_GUARD .. self.out.len - Q4_GUARD], .{ .m = self.s.m, .n = self.s.n }, "MLX's kernels");
        for (self.out[0..Q4_GUARD], self.out[self.out.len - Q4_GUARD ..]) |a, b| {
            if (a != Q4_GUARD_BITS or b != Q4_GUARD_BITS) return error.WriteOutsideOutput;
        }
        const first = try std.testing.allocator.dupe(u16, want);
        defer std.testing.allocator.free(first);
        var cb = try self.ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try encodePrebuiltSwiglu(self.ctx, &enc, self.dt, self.gate_y, self.up_y, self.ref);
        enc.end();
        _ = try cb.commitAndWait();
        try expectBits(first, want, .{ .m = self.s.m, .n = self.s.n }, "KGDAG swiglu");
    }
};

fn q4NeedsNax(s: Q4Shape) bool {
    return s.m > 1;
}

const Q4_SHAPES = [_]Q4Shape{
    .{ .m = 1, .n = 9216, .k = 2560 },
    .{ .m = 1, .n = 8192, .k = 3072 },
    .{ .m = 2048, .n = 9216, .k = 2560 },
    .{ .m = 2048, .n = 8192, .k = 3072 },
    .{ .m = 2047, .n = 9216, .k = 2560 },
    .{ .m = 2033, .n = 9216, .k = 2560 },
    .{ .m = 1985, .n = 9216, .k = 2560 },
};

test "fusion_mlx: Q4 SwiGLU dispatcher has the kernels, slots and parameters of the graphs" {
    try std.testing.expectEqual(fusion.mlx_references.Q4_PAIR_REFS.len, fused.KERNELS.len);
    for (fusion.mlx_references.Q4_PAIR_REFS, fused.KERNELS) |r, k| {
        try std.testing.expectEqualStrings(r.matmul, k.matmul);
        try std.testing.expectEqualStrings(r.graph_id, k.name["qs_fus__".len..]);
        const unit = catalog.metal_units.fusionUnitFor(k.name).?;
        try std.testing.expectEqualSlices(qs.math_mode.MathMode, &.{.mlx_safe}, unit.modes);
    }
    inline for (.{ g.graph_q4_swiglu_nax_bf16, g.graph_q4_swiglu_nax_f16, g.graph_q4_swiglu_qmv_bf16, g.graph_q4_swiglu_qmv_f16 }) |graph| {
        inline for (comptime std.enums.values(fused.Arg)) |a| {
            try std.testing.expectEqual(@as(u32, @backingInt(a)), comptime common.fusionBufSlot(graph.single, @tagName(a)));
        }
        try std.testing.expectEqual(fused.PARAMS_SLOT, comptime common.fusionParamsSlot(graph.single));
    }
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&g.NaxParams{ .m_dim = 1, .n_dim = 2, .k_dim = 3 }), std.mem.asBytes(&fused.NaxParams{ .m_dim = 1, .n_dim = 2, .k_dim = 3 }));
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&g.QmvParams{ .n_dim = 2, .k_dim = 3 }), std.mem.asBytes(&fused.QmvParams{ .n_dim = 2, .k_dim = 3 }));
}

test "fusion_mlx: Q4 SwiGLU dispatcher refuses overlap with output, wrong type, and unsupported shape" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const s: Q4Shape = .{ .m = 1, .n = 64, .k = 512 };
    var c: Q4Case = undefined;
    try c.init(&ctx, .bf16, s);
    defer c.deinit();
    const p = try q4Plan(&ctx, .bf16, s);
    var cb = try ctx.beginCommandBuffer(false);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate.scales, 1, 64, 512)));
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, .{ .w = c.gate.w, .scales = c.gate.w, .biases = c.gate.biases }, c.up, c.gate_y, 1, 64, 512)));
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate_y, 1, 60, 512)));
    try std.testing.expect(std.meta.isError(fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate_y, 1, 64, 448)));
    try fused.encode(&ctx, &enc, &p, c.x, c.gate, c.up, c.gate_y, 1, 64, 512);

    // Exact-sized tensors for shapes divisible by 256/32 but NOT by qmv k_step=512 or NAX n_step=64:
    // proves dims() rejects step mismatches directly (not via buffer extent mismatch).
    var c_k768: Q4Case = undefined;
    try c_k768.init(&ctx, .bf16, .{ .m = 1, .n = 64, .k = 768 });
    defer c_k768.deinit();
    try std.testing.expectError(qs.Error.InvalidShape, fused.encode(&ctx, &enc, &p, c_k768.x, c_k768.gate, c_k768.up, c_k768.gate_y, 1, 64, 768));

    if (ctx.dev.info.supportsNax()) {
        // Use a non-split-K NAX shape (`q4Plan` does not allocate GPU memory) so `routeQmm`
        // selects `affine_qmm_t_nax_*_alN_1` on both 40-core and 80-core Apple Silicon GPUs.
        const p_nax = try q4Plan(&ctx, .bf16, .{ .m = 2048, .n = 9216, .k = 2560 });
        try std.testing.expect(fused.kernelFor(&p_nax) != null);
        var c_n96: Q4Case = undefined;
        try c_n96.init(&ctx, .bf16, .{ .m = 64, .n = 96, .k = 512 });
        defer c_n96.deinit();
        try std.testing.expectError(qs.Error.InvalidShape, fused.encode(&ctx, &enc, &p_nax, c_n96.x, c_n96.gate, c_n96.up, c_n96.gate_y, 64, 96, 512));
    }
}

test "fusion_mlx: gate + up + swiglu has MLX's bits at MLP shapes" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const nax = try common.checkOptionalNaxSection(ctx.dev.info, "fusion_mlx shapes");
    for (DTYPES) |dt| {
        for (Q4_SHAPES, 0..) |s, i| {
            if (q4NeedsNax(s) and !nax) continue;
            var c: Q4Case = undefined;
            try c.init(&ctx, dt, s);
            defer c.deinit();
            c.fillRandom(0x5316_1000 + @as(u64, @intFromEnum(dt)) * 100 + i, true);
            try c.run();
        }
    }
}

test "fusion_mlx: gate + up + swiglu has MLX's bits for all 65,536 gate values, through the matmuls" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const nax = try common.checkOptionalNaxSection(ctx.dev.info, "fusion_mlx gates");
    for (DTYPES) |dt| {
        for ([_]Q4Shape{ .{ .m = 1, .n = 65536, .k = 512 }, .{ .m = 33, .n = 65536, .k = 512 } }) |s| {
            if (q4NeedsNax(s) and !nax) continue;
            var c: Q4Case = undefined;
            try c.init(&ctx, dt, s);
            defer c.deinit();
            for (0..dt.specials().len) |pass| {
                c.fillExhaustive(pass);
                try c.run();
            }
            var seen = @as(std.StaticBitSet(65536), .empty);
            for (c.slice(u16, 7)) |v| seen.set(v);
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

test "fusion_mlx: Q4 SwiGLU store has MLX's bits for every gate pattern, and skipping one rounding differs" {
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
        const source = try std.mem.concat(a, u8, &.{ catalog.metal_units.fusionUnitFor(unit_name).?.source, kernel });
        defer a.free(source);
        try std.testing.expectEqual(@as(usize, 0), try storeMismatches(&ctx, dt, source));

        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, source, line));
        const wrong = try std.mem.replaceOwned(u8, a, source, line, wrong_line);
        defer a.free(wrong);
        const caught = try storeMismatches(&ctx, dt, wrong);
        try std.testing.expect(caught > 1000);
    }
}

fn swigluBody(out: *abi.mlx_vector_array, in: abi.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
    const st = abi.mlx_default_gpu_stream_new();
    var a: [5]abi.mlx_array = undefined;
    for (&a) |*v| v.* = abi.mlx_array_new();
    defer for (a) |v| {
        _ = abi.mlx_array_free(v);
    };
    if (abi.mlx_vector_array_get(&a[0], in, 0) != 0) return -1;
    if (abi.mlx_vector_array_get(&a[1], in, 1) != 0) return -1;
    if (abi.mlx_sigmoid(&a[2], a[0], st) != 0) return -1;
    if (abi.mlx_multiply(&a[3], a[0], a[2], st) != 0) return -1;
    if (abi.mlx_multiply(&a[4], a[3], a[1], st) != 0) return -1;
    if (out.ctx != null) _ = abi.mlx_vector_array_free(out.*);
    out.* = abi.mlx_vector_array_new_value(a[4]);
    return 0;
}

const SwigluUse = enum {
    freed,
    gate_kept,
    up_kept,
    gate_view_kept,
    gate_read_twice,
    gate_evaluated,
    other_x,
    rows_512,
    up_first,
};

const SwigluMlp = struct {
    x: abi.mlx_array,
    x2: abi.mlx_array,
    gate: [3]abi.mlx_array,
    up: [3]abi.mlx_array,
    swiglu: abi.mlx_closure,
    st: abi.mlx_stream,
    fn matmul(self: *const SwigluMlp, x: abi.mlx_array, w: [3]abi.mlx_array) !abi.mlx_array {
        var y = abi.mlx_array_new();
        errdefer _ = abi.mlx_array_free(y);
        try call(abi.mlx_quantized_matmul(&y, x, w[0], w[1], w[2], true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", self.st));
        return y;
    }

    fn run(self: *const SwigluMlp, use: SwigluUse, act_bits: []u16, kept_bits: []u16) !void {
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
        var neg = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(neg);
        try call(abi.mlx_negative(&neg, act, self.st));
        try call(abi.mlx_array_eval(neg));
        try read(neg, act_bits);
        if (kept_bits.len > 0) try read(kept, kept_bits);
    }
};

fn swigluReference(mlp: *const SwigluMlp, use: SwigluUse, act_bits: []u16, kept_bits: []u16) !void {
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
    try read(t[3], act_bits);
    if (kept_bits.len == 0) return;
    if (use == .gate_read_twice) {
        try call(abi.mlx_negative(&t[0], gate, mlp.st));
        return read(t[0], kept_bits);
    }
    try read(if (use == .up_kept) up else gate, kept_bits);
}

fn waitForSwigluFusion(mlp: SwigluMlp, use: SwigluUse, out: []u16) !void {
    const start = quickmlx.mlx.order_window.fusedCount();
    for (0..10_000) |_| {
        try mlp.run(use, out, &.{});
        if (quickmlx.mlx.order_window.fusedCount() != start) return;
    }
    return error.NeverFused;
}

test "fusion_mlx: Q4 gate+up+swiglu fuses only when gate and up are freed, and gives separate calls' bits either way" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const a = std.testing.allocator;
    const st = abi.mlx_default_gpu_stream_new();
    const raw = abi.mlx_closure_new_func_payload(swigluBody, null, null);
    defer _ = abi.mlx_closure_free(raw);
    var swiglu: abi.mlx_closure = .{ .ctx = null };
    try call(abi.mlx_compile(&swiglu, raw, true));
    defer _ = abi.mlx_closure_free(swiglu);

    for (DTYPES) |dt| for (std.enums.values(SwigluUse)) |use| {
        const rows: i32 = if (use == .rows_512) 512 else 1;
        if (rows > 1 and !ctx.dev.info.supportsNax()) continue;
        const n = 9216;
        const k = 2560;
        var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x5316_3000 + @as(u64, @backingInt(use)) });
        defer case.deinit();
        if (rows == 1) _ = try case.dimsAllow(.{ .M = rows }, .{ .one = &.{.M} });
        const opts: test_operands.InputOpts = .{ .layout = .packed_no_contract };
        var mlp: SwigluMlp = .{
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
        const before = quickmlx.mlx.order_window.fusedCount();
        try swigluReference(&mlp, use, bits[0..total], bits[total..][0..kept_len]);
        try std.testing.expectEqual(before, quickmlx.mlx.order_window.fusedCount());
        if (use == .freed or use == .up_first) try waitForSwigluFusion(mlp, use, bits[2 * total ..][0..total]);
        const start = quickmlx.mlx.order_window.fusedCount();
        try mlp.run(use, bits[2 * total ..][0..total], bits[3 * total ..][0..kept_len]);
        const fusions = quickmlx.mlx.order_window.fusedCount() - start;
        try std.testing.expectEqual(@as(u64, if (use == .freed or use == .up_first) 1 else 0), fusions);
        const shape: Shape = .{ .m = @intCast(rows), .n = n };
        try expectBits(bits[0..total], bits[2 * total ..][0..total], shape, "separate mlx_* calls");
        try expectBits(bits[total..][0..kept_len], bits[3 * total ..][0..kept_len], shape, "the kept array of separate calls");
        try case.finish();
    };
}

// ── Strided & broadcast KGDAG compiled kernel parity (all 68 strided graphs) ──

fn materializeStridedView(
    dt: qs.DType,
    raw_bytes: []const u8,
    base_elem: usize,
    shape: []const i32,
    strides: []const i64,
    dst_bytes: []u8,
) void {
    const eb = dt.byteSize();
    var total: usize = 1;
    for (shape) |d| total *= @intCast(d);
    for (0..total) |flat| {
        var rem = flat;
        var off: i64 = @intCast(base_elem);
        var ax = shape.len;
        while (ax > 0) {
            ax -= 1;
            const dim: usize = @intCast(shape[ax]);
            const coord: i64 = @intCast(rem % dim);
            rem /= dim;
            off += coord * strides[ax];
        }
        const src_idx: usize = @intCast(off);
        @memcpy(dst_bytes[flat * eb ..][0..eb], raw_bytes[src_idx * eb ..][0..eb]);
    }
}

fn expectExactAbiMatch(comptime HostT: type, comptime LocalT: type) !void {
    try std.testing.expectEqual(@sizeOf(HostT), @sizeOf(LocalT));
    try std.testing.expectEqual(@alignOf(HostT), @alignOf(LocalT));
    const hi = @typeInfo(HostT).@"struct";
    const li = @typeInfo(LocalT).@"struct";
    try std.testing.expectEqual(hi.field_names.len, li.field_names.len);
    inline for (hi.field_names, hi.field_types, li.field_names, li.field_types) |hn, ht, ln, lt| {
        try std.testing.expectEqualStrings(hn, ln);
        try std.testing.expectEqual(ht, lt);
    }
}

test "fusion_mlx: kgdag_compiled params and buffer slots match mlx_compiled_graphs ABI" {
    const mc = fusion.mlx_compiled_graphs;
    try expectExactAbiMatch(mc.ElemContigParams, kgdag_compiled.ContigParams);
    try expectExactAbiMatch(mc.SwigluOaiContigParams, kgdag_compiled.SwigluOaiParams);
    try expectExactAbiMatch(mc.GdnGParams, kgdag_compiled.GdnGParams);
    try expectExactAbiMatch(mc.Strided1Params, kgdag_compiled.Strided1Params);
    try expectExactAbiMatch(mc.Strided2Params, kgdag_compiled.Strided2Params);
    try expectExactAbiMatch(mc.SwigluOaiStridedParams, kgdag_compiled.SwigluOaiStridedParams);

    try std.testing.expectEqual(@as(u32, 0), comptime common.fusionBufSlot(mc.graph_mlx_u1_silu_g_bf16.single, "x_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.fusionBufSlot(mc.graph_mlx_u1_silu_g_bf16.single, "y_out"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.fusionParamsSlot(mc.graph_mlx_u1_silu_g_bf16.single));

    try std.testing.expectEqual(@as(u32, 0), comptime common.fusionBufSlot(mc.graph_mlx_b2_swiglu_g_bf16.single, "x_in"));
    try std.testing.expectEqual(@as(u32, 1), comptime common.fusionBufSlot(mc.graph_mlx_b2_swiglu_g_bf16.single, "b_in"));
    try std.testing.expectEqual(@as(u32, 2), comptime common.fusionBufSlot(mc.graph_mlx_b2_swiglu_g_bf16.single, "y_out"));
    try std.testing.expectEqual(@as(u32, 3), comptime common.fusionParamsSlot(mc.graph_mlx_b2_swiglu_g_bf16.single));
    try std.testing.expectEqual(@as(u32, 3), comptime common.fusionParamsSlot(mc.graph_mlx_b2_swiglu_oai_g_bf16.single));

    const mg = fusion.mlx_graphs;
    try expectExactAbiMatch(mg.NaxParams, quickmlx.mlx.stock_fused_qmm.NaxParams);
    try expectExactAbiMatch(mg.QmvParams, quickmlx.mlx.stock_fused_qmm.QmvParams);
    try std.testing.expectEqual(@as(u32, quickmlx.mlx.stock_fused_qmm.PARAMS_SLOT), comptime common.fusionParamsSlot(mg.graph_q4_swiglu_nax_bf16.single));
    try std.testing.expectEqual(@as(u32, quickmlx.mlx.stock_fused_qmm.PARAMS_SLOT), comptime common.fusionParamsSlot(mg.graph_q4_swiglu_qmv_bf16.single));
}

test "fusion_mlx: all 48 KGDAG 1-input strided kernels match vendored MLX functors across 1D/2D-wpt/5D/6D/7D/8D views" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const StridedCase = struct {
        shape: []const i32,
        strides: []const i64,
        base_elem: usize,
        raw_elems: usize,
        total: u32,
        want_wpt_gt1: bool = false,
        want_ndim: ?u32 = null,
    };
    const cases = [_]StridedCase{
        // 1D flipped negative-stride view: x[::-1]
        .{ .shape = &.{257}, .strides = &.{-1}, .base_elem = 256, .raw_elems = 257, .total = 257 },
        // 2D transposed view: [17, 19]^T -> [19, 17]
        .{ .shape = &.{ 19, 17 }, .strides = &.{ 1, 19 }, .base_elem = 0, .raw_elems = 323, .total = 323 },
        // 2D padded-row view with unit inner stride, total >= 65536, odd dim0 (wpt = 2, tail != 0)
        .{ .shape = &.{ 256, 259 }, .strides = &.{ 300, 1 }, .base_elem = 0, .raw_elems = 256 * 300, .total = 256 * 259, .want_wpt_gt1 = true, .want_ndim = 2 },
        // 2D wide broadcast-row view with dim0 >= 65536 (wpt = 4 for bf16/f16, 2 for f32, tail != 0)
        .{ .shape = &.{ 2, 65537 }, .strides = &.{ 0, 1 }, .base_elem = 0, .raw_elems = 65537, .total = 2 * 65537, .want_wpt_gt1 = true, .want_ndim = 2 },
        // Non-collapsing 5D strided view (non-contiguous strides across all 5 dims)
        .{ .shape = &.{ 2, 3, 2, 3, 2 }, .strides = &.{ 108, 24, 10, 1, 3 }, .base_elem = 0, .raw_elems = 256, .total = 72, .want_ndim = 5 },
        // Non-collapsing 6D strided view (non-contiguous strides across all 6 dims)
        .{ .shape = &.{ 2, 2, 2, 2, 2, 3 }, .strides = &.{ 120, 48, 20, 8, 1, 2 }, .base_elem = 0, .raw_elems = 256, .total = 96, .want_ndim = 6 },
        // 7D flipped negative-stride view
        .{ .shape = &.{ 2, 2, 2, 2, 2, 2, 3 }, .strides = &.{ -96, -48, -24, -12, -6, -3, -1 }, .base_elem = 191, .raw_elems = 192, .total = 192 },
        // 8D transposed non-contiguous view (axes swapped pairwise)
        .{ .shape = &.{ 2, 2, 2, 2, 2, 2, 2, 3 }, .strides = &.{ 96, 192, 24, 48, 6, 12, 1, 2 }, .base_elem = 0, .raw_elems = 384, .total = 384 },
    };
    const float_dts = [_]qs.DType{ .bfloat16, .float16, .float32 };
    const kinds = std.enums.values(kgdag_compiled.UnaryKind);

    inline for (float_dts) |dt| {
        const suf = switch (dt) {
            .bfloat16 => "bf16",
            .float16 => "f16",
            .float32 => "f32",
            else => unreachable,
        };
        const ref_pso = try compile(&ctx, MLX_FUNCTOR_REF_SRC, "stock_ref_u1_" ++ suf);
        const ref_c = comptime stockRefU1Contract(dt);
        for (cases, 0..) |sc, ci| {
            var raw = try test_operands.allocOut(&ctx, &.{@intCast(sc.raw_elems)}, dt);
            defer raw.deinit();
            var x_ref = try test_operands.allocOut(&ctx, &.{@intCast(sc.total)}, dt);
            defer x_ref.deinit();
            var want = try test_operands.allocOut(&ctx, &.{@intCast(sc.total)}, dt);
            defer want.deinit();
            var got = try test_operands.allocOut(&ctx, &.{@intCast(sc.total)}, dt);
            defer got.deinit();

            fillEdgeFloatBuf(dt, &raw, sc.raw_elems, 0x5701 ^ (@as(u64, ci) << 8) ^ @intFromEnum(dt));
            const nbytes = @as(usize, sc.total) * dt.byteSize();
            materializeStridedView(dt, raw.buf.sliceAs(u8, sc.raw_elems * dt.byteSize()).?, sc.base_elem, sc.shape, sc.strides, x_ref.buf.sliceAs(u8, nbytes).?);

            var x_view = try raw.tensor.advanceBytes(sc.base_elem * dt.byteSize());
            x_view.ndim = @intCast(sc.shape.len);
            for (sc.shape, sc.strides, 0..) |d_i, s_i, ax| {
                x_view.shape[ax] = d_i;
                x_view.strides[ax] = s_i;
            }
            const pl = kgdag_compiled.planUnaryStrided(dt, sc.shape, sc.strides, sc.total) orelse return error.ExpectedPlan;
            if (sc.want_wpt_gt1) try std.testing.expect(pl.params.wpt > 1);
            if (sc.want_ndim) |wn| try std.testing.expectEqual(wn, pl.params.ndim);

            for (kinds, 0..) |k, op_idx| {
                var cb = try ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                const rf: qs.op_contract.Facts(StockRefU1Arg) = .init(.{ .x = x_ref.tensor.facts(), .out = want.tensor.facts() });
                const rv = try qs.op_contract.validate(&ref_c, .ref, &rf, .{ .n = sc.total });
                try enc.bindPipeline(rv.ticket(), ref_pso);
                try enc.setTensorReadOnly(x_ref.tensor, 0);
                try enc.setTensor(want.tensor, 1);
                var rp: StockRefParams = .{ .n = sc.total, .op = @intCast(op_idx), .p0 = 0, .p1 = 0, .p2 = 0 };
                try enc.setValue(StockRefParams, &rp, 2);
                try enc.launchThreads(rv.ticket(), .{ sc.total, 1, 1 }, .{ @min(sc.total, ref_pso.max_tg_threads), 1, 1 });

                try kgdag_compiled.encodeUnaryStrided(&ctx, &enc, k, dt, x_view, got.tensor, pl);
                enc.end();
                _ = try cb.commitAndWait();

                try std.testing.expectEqualSlices(u8, want.buf.sliceAs(u8, nbytes).?, got.buf.sliceAs(u8, nbytes).?);
            }
        }
    }
}

test "fusion_mlx: all 20 KGDAG 2-input strided/broadcast kernels match vendored MLX functors across sv/vs/ss/2D-wpt/5D/6D/7D/8D views" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const StridedBinCase = struct {
        bopt: binary.BinaryOpType,
        shape: []const i32,
        a_strides: []const i64,
        b_strides: []const i64,
        a_base: usize,
        b_base: usize,
        a_raw: usize,
        b_raw: usize,
        total: u32,
        want_wpt_gt1: bool = false,
        want_ndim: ?u32 = null,
    };
    const cases = [_]StridedBinCase{
        // ScalarVector (small + large WPT=4/2 tail)
        .{ .bopt = .ScalarVector, .shape = &.{257}, .a_strides = &.{0}, .b_strides = &.{1}, .a_base = 0, .b_base = 0, .a_raw = 1, .b_raw = 257, .total = 257 },
        .{ .bopt = .ScalarVector, .shape = &.{65539}, .a_strides = &.{0}, .b_strides = &.{1}, .a_base = 0, .b_base = 0, .a_raw = 1, .b_raw = 65539, .total = 65539, .want_wpt_gt1 = true },
        // VectorScalar
        .{ .bopt = .VectorScalar, .shape = &.{257}, .a_strides = &.{1}, .b_strides = &.{0}, .a_base = 0, .b_base = 0, .a_raw = 257, .b_raw = 1, .total = 257 },
        // ScalarScalar (1-element)
        .{ .bopt = .ScalarScalar, .shape = &.{1}, .a_strides = &.{0}, .b_strides = &.{0}, .a_base = 0, .b_base = 0, .a_raw = 1, .b_raw = 1, .total = 1 },
        // 2D transposed A + broadcast row B
        .{ .bopt = .General, .shape = &.{ 19, 17 }, .a_strides = &.{ 1, 19 }, .b_strides = &.{ 0, 1 }, .a_base = 0, .b_base = 0, .a_raw = 323, .b_raw = 17, .total = 323 },
        // 2D padded-row view with unit inner stride, total >= 65536, odd dim0 (wpt = 2, tail != 0)
        .{ .bopt = .General, .shape = &.{ 256, 259 }, .a_strides = &.{ 300, 1 }, .b_strides = &.{ 280, 1 }, .a_base = 0, .b_base = 0, .a_raw = 256 * 300, .b_raw = 256 * 280, .total = 256 * 259, .want_wpt_gt1 = true, .want_ndim = 2 },
        // 2D wide broadcast-row view with dim0 >= 65536 (wpt = 4 for bf16/f16, 2 for f32, tail != 0)
        .{ .bopt = .General, .shape = &.{ 2, 65537 }, .a_strides = &.{ 65537, 1 }, .b_strides = &.{ 0, 1 }, .a_base = 0, .b_base = 0, .a_raw = 2 * 65537, .b_raw = 65537, .total = 2 * 65537, .want_wpt_gt1 = true, .want_ndim = 2 },
        // Non-collapsing 5D strided A + broadcast/strided B
        .{ .bopt = .General, .shape = &.{ 2, 3, 2, 3, 2 }, .a_strides = &.{ 108, 24, 10, 1, 3 }, .b_strides = &.{ 0, 24, 10, 1, 3 }, .a_base = 0, .b_base = 0, .a_raw = 256, .b_raw = 256, .total = 72, .want_ndim = 5 },
        // Non-collapsing 6D strided A + 6D strided B
        .{ .bopt = .General, .shape = &.{ 2, 2, 2, 2, 2, 3 }, .a_strides = &.{ 120, 48, 20, 8, 1, 2 }, .b_strides = &.{ 48, 120, 8, 20, 0, 1 }, .a_base = 0, .b_base = 0, .a_raw = 256, .b_raw = 256, .total = 96, .want_ndim = 6 },
        // 7D flipped negative-stride A + 7D strided B
        .{ .bopt = .General, .shape = &.{ 2, 2, 2, 2, 2, 2, 3 }, .a_strides = &.{ -96, -48, -24, -12, -6, -3, -1 }, .b_strides = &.{ 0, 24, 12, 6, 3, 1, 48 }, .a_base = 191, .b_base = 0, .a_raw = 192, .b_raw = 192, .total = 192 },
        // 8D transposed A + 8D differently transposed B
        .{ .bopt = .General, .shape = &.{ 2, 2, 2, 2, 2, 2, 2, 3 }, .a_strides = &.{ 96, 192, 24, 48, 6, 12, 1, 2 }, .b_strides = &.{ 192, 96, 48, 24, 12, 6, 0, 1 }, .a_base = 0, .b_base = 0, .a_raw = 384, .b_raw = 384, .total = 384 },
    };
    const float_dts = [_]qs.DType{ .bfloat16, .float16, .float32 };
    const kinds = std.enums.values(kgdag_compiled.BinaryKind);

    inline for (float_dts) |dt| {
        const suf = switch (dt) {
            .bfloat16 => "bf16",
            .float16 => "f16",
            .float32 => "f32",
            else => unreachable,
        };
        const ref_pso = try compile(&ctx, MLX_FUNCTOR_REF_SRC, "stock_ref_b2_" ++ suf);
        const ref_c = comptime stockRefB2Contract(dt);
        const oai_alpha = quickmlx.mlx.compile_fuse.f32ToDTypeBits(dt, 1.702).?;
        const oai_limit = quickmlx.mlx.compile_fuse.f32ToDTypeBits(dt, 7.0).?;
        const oai_neg_limit = quickmlx.mlx.compile_fuse.f32ToDTypeBits(dt, -7.0).?;

        for (cases, 0..) |sc, ci| {
            var a_raw = try test_operands.allocOut(&ctx, &.{@intCast(sc.a_raw)}, dt);
            defer a_raw.deinit();
            var b_raw = try test_operands.allocOut(&ctx, &.{@intCast(sc.b_raw)}, dt);
            defer b_raw.deinit();
            var a_ref = try test_operands.allocOut(&ctx, &.{@intCast(sc.total)}, dt);
            defer a_ref.deinit();
            var b_ref = try test_operands.allocOut(&ctx, &.{@intCast(sc.total)}, dt);
            defer b_ref.deinit();
            var want = try test_operands.allocOut(&ctx, &.{@intCast(sc.total)}, dt);
            defer want.deinit();
            var got = try test_operands.allocOut(&ctx, &.{@intCast(sc.total)}, dt);
            defer got.deinit();

            fillEdgeFloatBuf(dt, &a_raw, sc.a_raw, 0x57A1 ^ (@as(u64, ci) << 8) ^ @intFromEnum(dt));
            fillEdgeFloatBuf(dt, &b_raw, sc.b_raw, 0x57B2 ^ (@as(u64, ci) << 8) ^ @intFromEnum(dt));
            const nbytes = @as(usize, sc.total) * dt.byteSize();
            materializeStridedView(dt, a_raw.buf.sliceAs(u8, sc.a_raw * dt.byteSize()).?, sc.a_base, sc.shape, sc.a_strides, a_ref.buf.sliceAs(u8, nbytes).?);
            materializeStridedView(dt, b_raw.buf.sliceAs(u8, sc.b_raw * dt.byteSize()).?, sc.b_base, sc.shape, sc.b_strides, b_ref.buf.sliceAs(u8, nbytes).?);

            var a_view = try a_raw.tensor.advanceBytes(sc.a_base * dt.byteSize());
            a_view.ndim = @intCast(sc.shape.len);
            var b_view = try b_raw.tensor.advanceBytes(sc.b_base * dt.byteSize());
            b_view.ndim = @intCast(sc.shape.len);
            for (sc.shape, sc.a_strides, sc.b_strides, 0..) |d_i, sa, sb, ax| {
                a_view.shape[ax] = d_i;
                a_view.strides[ax] = sa;
                b_view.shape[ax] = d_i;
                b_view.strides[ax] = sb;
            }
            const pl = kgdag_compiled.planBinaryStrided(dt, sc.bopt, sc.shape, sc.a_strides, sc.b_strides, sc.total) orelse return error.ExpectedPlan;
            if (sc.want_wpt_gt1) try std.testing.expect(pl.params.wpt > 1);
            if (sc.want_ndim) |wn| try std.testing.expectEqual(wn, pl.params.ndim);

            inline for (kinds, 0..) |k, op_idx| {
                if (comptime k.supports(dt)) {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginCompute();
                    const rf: qs.op_contract.Facts(StockRefB2Arg) = .init(.{ .a = a_ref.tensor.facts(), .b = b_ref.tensor.facts(), .out = want.tensor.facts() });
                    const rv = try qs.op_contract.validate(&ref_c, .ref, &rf, .{ .n = sc.total });
                    try enc.bindPipeline(rv.ticket(), ref_pso);
                    try enc.setTensorReadOnly(a_ref.tensor, 0);
                    try enc.setTensorReadOnly(b_ref.tensor, 1);
                    try enc.setTensor(want.tensor, 2);
                    var rp: StockRefParams = .{ .n = sc.total, .op = @intCast(op_idx), .p0 = oai_alpha, .p1 = oai_limit, .p2 = oai_neg_limit };
                    try enc.setValue(StockRefParams, &rp, 3);
                    try enc.launchThreads(rv.ticket(), .{ sc.total, 1, 1 }, .{ @min(sc.total, ref_pso.max_tg_threads), 1, 1 });

                    try kgdag_compiled.encodeBinaryStrided(&ctx, &enc, k, dt, a_view, b_view, got.tensor, pl, .{
                        .p0 = oai_alpha,
                        .p1 = oai_limit,
                        .p2 = oai_neg_limit,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    try std.testing.expectEqualSlices(u8, want.buf.sliceAs(u8, nbytes).?, got.buf.sliceAs(u8, nbytes).?);
                }
            }
        }
    }
}

fn siluBody(out: *abi.mlx_vector_array, in: abi.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
    const st = abi.mlx_default_gpu_stream_new();
    var a: [3]abi.mlx_array = undefined;
    for (&a) |*v| v.* = abi.mlx_array_new();
    defer for (a) |v| {
        _ = abi.mlx_array_free(v);
    };
    if (abi.mlx_vector_array_get(&a[0], in, 0) != 0) return -1;
    if (abi.mlx_sigmoid(&a[1], a[0], st) != 0) return -1;
    if (abi.mlx_multiply(&a[2], a[0], a[1], st) != 0) return -1;
    if (out.ctx != null) _ = abi.mlx_vector_array_free(out.*);
    out.* = abi.mlx_vector_array_new_value(a[2]);
    return 0;
}

test "fusion_mlx: mlx_compile routes contiguous, flipped negative-stride, and transposed views through KGDAG with 0-ULP parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const a = std.testing.allocator;
    const st = abi.mlx_default_gpu_stream_new();

    const raw_silu = abi.mlx_closure_new_func_payload(siluBody, null, null);
    defer _ = abi.mlx_closure_free(raw_silu);
    var comp_silu: abi.mlx_closure = .{ .ctx = null };
    try call(abi.mlx_compile(&comp_silu, raw_silu, false));
    defer _ = abi.mlx_closure_free(comp_silu);

    var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x5700_1351 });
    defer case.deinit();
    const opts: test_operands.InputOpts = .{ .layout = .packed_no_contract };
    const x2d = (try case.mlxInput("x2d", .bfloat16, &.{ 17, 19 }, opts)).mlx_arr.?;

    // 1. Contiguous call on compiled silu
    // 2. Transposed non-contiguous view on same compiled silu
    var x_t = abi.mlx_array_new();
    defer _ = abi.mlx_array_free(x_t);
    try call(abi.mlx_transpose(&x_t, x2d, st));
    // 3. Flipped negative-stride 2D view via mlx_as_strided
    var x_flip = abi.mlx_array_new();
    defer _ = abi.mlx_array_free(x_flip);
    const fshape = [_]c_int{ 17, 19 };
    const fstrides = [_]i64{ -19, -1 };
    try call(abi.mlx_as_strided(&x_flip, x2d, &fshape, 2, &fstrides, 2, 17 * 19 - 1, st));

    for ([_]abi.mlx_array{ x2d, x_t, x_flip }) |inp| {
        const before = quickmlx.mlx.compile_fuse.statsSnapshot();
        const ins = abi.mlx_vector_array_new_value(inp);
        var outs = abi.mlx_vector_array_new();
        const rc = abi.mlx_closure_apply(&outs, comp_silu, ins);
        _ = abi.mlx_vector_array_free(ins);
        try call(rc);
        var got_arr = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(got_arr);
        try call(abi.mlx_vector_array_get(&got_arr, outs, 0));
        _ = abi.mlx_vector_array_free(outs);
        const after = quickmlx.mlx.compile_fuse.statsSnapshot();
        try std.testing.expect(after.fused_total > before.fused_total);
        try std.testing.expectEqual(before.generated_total, after.generated_total);

        // Reference via separate stock sigmoid + multiply
        var sig = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(sig);
        var ref_arr = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(ref_arr);
        try call(abi.mlx_sigmoid(&sig, inp, st));
        try call(abi.mlx_multiply(&ref_arr, inp, sig, st));

        const n: usize = 17 * 19;
        var want_bits: [n]u16 = undefined;
        var got_bits: [n]u16 = undefined;
        try read(ref_arr, &want_bits);
        try read(got_arr, &got_bits);
        try std.testing.expectEqualSlices(u16, &want_bits, &got_bits);
    }
    try case.finish();
}

test "fusion_mlx: compiled swiglu on broadcast scalars [64, 64] and col-contiguous+broadcast allocates full row-contiguous output" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const a = std.testing.allocator;
    const st = abi.mlx_default_gpu_stream_new();

    const raw_swiglu = abi.mlx_closure_new_func_payload(swigluBody, null, null);
    defer _ = abi.mlx_closure_free(raw_swiglu);
    var comp_swiglu: abi.mlx_closure = .{ .ctx = null };
    try call(abi.mlx_compile(&comp_swiglu, raw_swiglu, false));
    defer _ = abi.mlx_closure_free(comp_swiglu);

    var case = try test_operands.Case.init(&ctx, a, .{ .seed = 0x5700_6464 });
    defer case.deinit();
    const opts: test_operands.InputOpts = .{ .layout = .packed_no_contract };
    const sa0 = (try case.mlxScalar("sa", .bfloat16, .seeded)).mlx_arr.?;
    const sb0 = (try case.mlxScalar("sb", .bfloat16, .seeded)).mlx_arr.?;
    const shape11 = [_]c_int{ 1, 1 };
    var sa = abi.mlx_array_new();
    defer _ = abi.mlx_array_free(sa);
    var sb = abi.mlx_array_new();
    defer _ = abi.mlx_array_free(sb);
    try call(abi.mlx_reshape(&sa, sa0, &shape11, 2, st));
    try call(abi.mlx_reshape(&sb, sb0, &shape11, 2, st));
    const bc_shape = [_]c_int{ 64, 64 };
    var ba = abi.mlx_array_new();
    defer _ = abi.mlx_array_free(ba);
    var bb = abi.mlx_array_new();
    defer _ = abi.mlx_array_free(bb);
    try call(abi.mlx_broadcast_to(&ba, sa, &bc_shape, 2, st));
    try call(abi.mlx_broadcast_to(&bb, sb, &bc_shape, 2, st));

    // 1. Two broadcast scalars [64, 64] (both data_size == 1, out_elems == 4096)
    {
        const before = quickmlx.mlx.compile_fuse.statsSnapshot();
        const pair = [_]abi.mlx_array{ ba, bb };
        const ins = abi.mlx_vector_array_new_data(&pair, 2);
        var outs = abi.mlx_vector_array_new();
        const rc = abi.mlx_closure_apply(&outs, comp_swiglu, ins);
        _ = abi.mlx_vector_array_free(ins);
        try call(rc);
        var got_arr = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(got_arr);
        try call(abi.mlx_vector_array_get(&got_arr, outs, 0));
        _ = abi.mlx_vector_array_free(outs);
        const after = quickmlx.mlx.compile_fuse.statsSnapshot();
        try std.testing.expect(after.fused_total > before.fused_total);
        try std.testing.expectEqual(before.generated_total, after.generated_total);

        try call(abi.mlx_array_eval(got_arr));
        try std.testing.expectEqual(@as(usize, 2), abi.mlx_array_ndim(got_arr));
        try std.testing.expectEqual(@as(usize, 4096), abi.mlx_array_size(got_arr));
        const box: *const quickmlx.mlx.ArrayBox = @ptrCast(@alignCast(got_arr.ctx.?));
        try std.testing.expectEqual(@as(usize, 4096), box.data_size);
        const strides = abi.mlx_array_strides(got_arr);
        try std.testing.expectEqual(@as(usize, 64), strides[0]);
        try std.testing.expectEqual(@as(usize, 1), strides[1]);

        var sig = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(sig);
        var silu = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(silu);
        var ref_arr = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(ref_arr);
        try call(abi.mlx_sigmoid(&sig, ba, st));
        try call(abi.mlx_multiply(&silu, ba, sig, st));
        try call(abi.mlx_multiply(&ref_arr, silu, bb, st));

        var ref_contig = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(ref_contig);
        try call(abi.mlx_contiguous(&ref_contig, ref_arr, false, st));

        var want_bits: [4096]u16 = undefined;
        var got_bits: [4096]u16 = undefined;
        try read(ref_contig, &want_bits);
        try read(got_arr, &got_bits);
        try std.testing.expectEqualSlices(u16, &want_bits, &got_bits);
    }

    // 2. Col-contiguous [64, 64] + broadcast [1, 1] scalar (VectorScalar layout-order guard)
    {
        const x2d = (try case.mlxInput("x64", .bfloat16, &.{ 64, 64 }, opts)).mlx_arr.?;
        var x_t = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(x_t);
        try call(abi.mlx_transpose(&x_t, x2d, st));

        const before = quickmlx.mlx.compile_fuse.statsSnapshot();
        const pair = [_]abi.mlx_array{ x_t, sb };
        const ins = abi.mlx_vector_array_new_data(&pair, 2);
        var outs = abi.mlx_vector_array_new();
        const rc = abi.mlx_closure_apply(&outs, comp_swiglu, ins);
        _ = abi.mlx_vector_array_free(ins);
        try call(rc);
        var got_arr = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(got_arr);
        try call(abi.mlx_vector_array_get(&got_arr, outs, 0));
        _ = abi.mlx_vector_array_free(outs);
        const after = quickmlx.mlx.compile_fuse.statsSnapshot();
        try std.testing.expect(after.fused_total > before.fused_total);
        try std.testing.expectEqual(before.generated_total, after.generated_total);

        try call(abi.mlx_array_eval(got_arr));
        const box: *const quickmlx.mlx.ArrayBox = @ptrCast(@alignCast(got_arr.ctx.?));
        try std.testing.expectEqual(@as(usize, 4096), box.data_size);
        const strides = abi.mlx_array_strides(got_arr);
        try std.testing.expectEqual(@as(usize, 64), strides[0]);
        try std.testing.expectEqual(@as(usize, 1), strides[1]);

        var sig = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(sig);
        var silu = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(silu);
        var ref_arr = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(ref_arr);
        try call(abi.mlx_sigmoid(&sig, x_t, st));
        try call(abi.mlx_multiply(&silu, x_t, sig, st));
        try call(abi.mlx_multiply(&ref_arr, silu, sb, st));

        var ref_contig = abi.mlx_array_new();
        defer _ = abi.mlx_array_free(ref_contig);
        try call(abi.mlx_contiguous(&ref_contig, ref_arr, false, st));

        var want_bits: [4096]u16 = undefined;
        var got_bits: [4096]u16 = undefined;
        try read(ref_contig, &want_bits);
        try read(got_arr, &got_bits);
        try std.testing.expectEqualSlices(u16, &want_bits, &got_bits);
    }
    try case.finish();
}
