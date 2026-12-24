// SPDX-License-Identifier: Apache-2.0
//! Bit tests of the fusion in the eager `mlx_*` stream (`src/mlx_compat/fusion_match.zig`). The reference is what MLX 0.33.0
//! runs for `gelu_approx(gate) * up`: the three kernels it compiles for the gelu, and its multiply. No tolerance anywhere.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");

const binary = qs.mlx.stock_binary;

pub const Dt = enum {
    bf16,
    f16,

    fn dtype(self: Dt) qs.DType {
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
        s = s ++ compiledKernel("gelu1_" ++ end, t, n, &.{"x"}, &.{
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

const Compiled = enum { gelu1, gelu2, gelu3 };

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

/// Our prebuilt gelu, sent as the `mlx_*` layer sends it.
fn encodePrebuiltGelu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, x: qs.Tensor, out: qs.Tensor) !void {
    const n = out.elemCount();
    const p = try qs.mlx.stock_unary.planUnary(.FusedGeluApprox, dt.dtype(), &.{@intCast(n)}, &.{1}, n, n, true);
    try qs.mlx.stock_unary.encodeUnary(ctx, enc, x, out, &p);
}

/// `gelu_approx(gate) * up` in one elementwise kernel: the one `mx.compile` gets for that chain today.
fn encodePrebuiltGeglu(ctx: *qs.Context, enc: *qs.Encoder, dt: Dt, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor) !void {
    try encodeBinary(ctx, enc, .fused_geglu, dt, gate, up, out);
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
    return ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, source, name, .mlx_safe, &.none) catch |err| {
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

const abi = qs.mlx;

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
        const before = qs.mlx.order_window.fusedCount();
        try mlp.run(use, true, bits[0..total], bits[total..][0..kept_len]);
        try std.testing.expectEqual(before, qs.mlx.order_window.fusedCount());
        if (use.fuses() orelse false) try waitForFusion(mlp, use, bits[2 * total ..][0..total]);
        const start = qs.mlx.order_window.fusedCount();
        try mlp.run(use, false, bits[2 * total ..][0..total], bits[3 * total ..][0..kept_len]);
        const fusions = qs.mlx.order_window.fusedCount() - start;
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
    const start = qs.mlx.order_window.fusedCount();
    for (0..10_000) |_| {
        try program.run(use, false, out, &.{});
        if (qs.mlx.order_window.fusedCount() != start) return;
    }
    return error.NeverFused;
}
