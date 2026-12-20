// SPDX-License-Identifier: Apache-2.0
//! Gather matmul owner (gather-materialize design rev 2): the host rules of stock MLX's
//! `GatherMM::eval_gpu` and `GatherQMM::eval_gpu`, ported from the v0.33.0 tag that built the
//! mlx-metal 0.33.0 wheel parity runs against. `mm:` cites the tag's
//! mlx/backend/metal/matmul.cpp, `q:` its quantized.cpp.
//!
//! The host rules (routes, layouts, tiles and kernel names) are pure functions of shapes, strides
//! and device facts, with dims already narrowed to stock's `int` by admission. The dispatcher below
//! them is the only code that requests a gather pipeline or encodes a gather kernel. Every f16/f32
//! gather call enters here, empty exits included. Only the M == 1 routes are ported; stock's M > 1
//! and transpose=false routes stay refused (D6). The out-of-range index check (G5) reads the
//! indices on the host, so a recording capture is refused until the G5 mechanism is ruled.

const std = @import("std");
const builtin = @import("builtin");
const metal_units = @import("metal_units");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const mlx = @import("mlx.zig");

const ArrayBox = mlx.ArrayBox;

/// Float dtypes the gather kernels are instantiated for.
pub const Float = enum {
    float16,
    bfloat16,
    float32,

    /// `type_to_name` (backend/metal/utils.cpp): steel and gemv kernel names.
    fn typeName(self: Float) []const u8 {
        return @tagName(self);
    }

    /// `get_type_string` (backend/metal/utils.h): quantized kernel names.
    fn typeString(self: Float) []const u8 {
        return switch (self) {
            .float16 => "float16_t",
            .bfloat16 => "bfloat16_t",
            .float32 => "float",
        };
    }
};

/// Leading dimension and transpose flag of a matrix operand as stock reads it in place.
pub const Layout = struct {
    transposed: bool,
    ld: i64,
};

/// `check_transpose` (mm:28-44). Null: stock copies the operand to row-contiguous, after which
/// it is `.{ .transposed = false, .ld = shape[-1] }`.
pub fn checkTranspose(shape: []const i32, strides: []const i64, is_vector: bool) ?Layout {
    const n = shape.len;
    const stx = strides[n - 2];
    const sty = strides[n - 1];
    if (sty == 1 and (!is_vector or stx == shape[n - 1])) return .{ .transposed = false, .ld = stx };
    if (stx == 1 and (!is_vector or sty == shape[n - 2])) return .{ .transposed = true, .ld = sty };
    return null;
}

/// `ensure_batch_contiguous` (mm:58-83). Null: stock copies to row-contiguous, after which it is
/// `.{ .transposed = false, .ld = shape[-1] }`.
pub fn batchContiguous(shape: []const i32, strides: []const i64, row_contiguous: bool) ?Layout {
    const n = shape.len;
    if (row_contiguous) return .{ .transposed = false, .ld = strides[n - 2] };
    var i: usize = 0;
    while (i + 3 < n) : (i += 1) {
        if (strides[i + 1] * shape[i + 1] != strides[i]) return null;
    }
    const stx = strides[n - 2];
    const sty = strides[n - 1];
    const K = shape[n - 2];
    const N = shape[n - 1];
    if (sty == 1 and (N != 1 or stx == N)) return .{ .transposed = false, .ld = stx };
    if (stx == 1 and (N != 1 or sty == K)) return .{ .transposed = true, .ld = sty };
    return null;
}

/// `ensure_row_contiguous_matrix` (q:66-87): false when stock copies the operand.
pub fn rowContiguousMatrix(shape: []const i32, strides: []const i64, row_contiguous: bool) bool {
    if (row_contiguous) return true;
    const n = shape.len;
    if (n < 2) return strides[0] == 1;
    return strides[n - 2] == shape[n - 1] and strides[n - 1] == 1;
}

fn ceilDiv(a: i32, b: i32) i32 {
    return @divTrunc(a + b - 1, b);
}

pub const MmRoute = enum { rhs_nax, rhs, gemv };

/// `GatherMM::eval_gpu` (mm:3034-3046) after the empty-input exits. Null for M > 1, where stock
/// takes gemv_t_gather (N == 1), gemv_wide_gather or the steel gather_mm (mm:3048-3059).
pub fn gatherMmRoute(M: i32, right_sorted: bool, nax: bool, tf32: bool, a_dt: Float) ?MmRoute {
    if (M != 1) return null;
    if (right_sorted) return if (nax and (tf32 or a_dt != .float32)) .rhs_nax else .rhs;
    return .gemv;
}

/// `gather_mv`'s matrix orientation for gather_mm's M == 1 call `gather_mv(b, a, ..., is_mv =
/// false)` (mm:3045): the vector-matrix product flips b's transpose (mm:2640), so a row-major b
/// takes gemv_t_gather and a transposed-view b takes gemv_gather.
pub fn gemvTransposeMat(b_transposed: bool) bool {
    return !b_transposed;
}

pub const SteelTiles = struct {
    bm: i32,
    bn: i32,
    bk: i32,
    wm: i32,
    wn: i32,
};

/// `gather_mm_rhs` (mm:2393-2394) and `gather_mm_rhs_nax` (mm:2519-2529). `M` is the gathered
/// row count (a broadcast to the indices), `num_groups` the expert count.
pub fn rhsTiles(nax: bool, M: i32, num_groups: i32) SteelTiles {
    if (!nax) return .{ .bm = 16, .bn = 64, .bk = 16, .wm = 1, .wn = 2 };
    const per_group = @divTrunc(M, num_groups);
    if (per_group > 48) return .{ .bm = 64, .bn = 128, .bk = 128, .wm = 2, .wn = 4 };
    if (per_group > 24) return .{ .bm = 32, .bn = 128, .bk = 128, .wm = 1, .wn = 4 };
    return .{ .bm = 16, .bn = 128, .bk = 128, .wm = 1, .wn = 4 };
}

/// `tiles_m` of the rhs kernels (mm:2451, q:2235): bounded by the group boundaries.
pub fn rhsTilesM(M: i32, bm: i32, num_groups: i32) i32 {
    return @min(M, ceilDiv(M, bm) + num_groups - 1);
}

pub const MvTiles = struct {
    bm: i32 = 1,
    bn: i32 = 1,
    sm: i32 = 1,
    sn: i32 = 32,
    tm: i32 = 4,
    tn: i32 = 4,
    n_out_per_tgp: i32 = 0,
};

/// `gather_mv` tile choice (mm:2658-2697); `transpose_mat` already includes the `!is_mv` flip.
pub fn gemvGatherTiles(transpose_mat: bool, in_vector_len: i32, out_vector_len: i32) MvTiles {
    var t: MvTiles = .{};
    if (transpose_mat) {
        if (in_vector_len >= 8192 and out_vector_len >= 2048) {
            t.sm = 4;
            t.sn = 8;
        } else {
            t.sm = 8;
            t.sn = 4;
        }
        t.bn = if (out_vector_len >= 2048) 16 else if (out_vector_len >= 512) 4 else 2;
        if (out_vector_len < t.tn) t.tn = 1;
        t.n_out_per_tgp = t.bn * t.sn * t.tn;
    } else {
        t.bm = if (out_vector_len >= 4096) 8 else 4;
        t.sn = 32;
        if (out_vector_len < t.tm) t.tm = 1;
        t.n_out_per_tgp = t.bm * t.sm * t.tm;
    }
    return t;
}

pub const QmmRoute = enum { rhs_nax, rhs, qmv };

/// `GatherQMM::eval_gpu` (q:2754-2817) and `gather_qmm_rhs`'s NAX choice (q:2273-2274). `B` is
/// out.size / M / N, `E` the expert count. Null where stock takes gather_qmm (M >= vector_limit,
/// which is at least 4, q:2747) or gather_qvm (transpose = false).
pub fn gatherQmmRoute(M: i32, B: i32, E: i32, right_sorted: bool, transpose: bool, nax: bool, tf32: bool, x_dt: Float) ?QmmRoute {
    if (M == 1 and B >= 16 and right_sorted and @divTrunc(B, E) >= 4) {
        return if (nax and (tf32 or x_dt != .float32)) .rhs_nax else .rhs;
    }
    if (M != 1 or !transpose) return null;
    return .qmv;
}

/// `gather_qmv`'s fast-kernel rule (q:2004): N % bn == 0 and K a multiple of `qmv_fast_k_alignment`.
pub fn qmvFast(N: i32, K: i32, bits: i32) bool {
    return @rem(N, 8) == 0 and @rem(K, qmvFastKAlignment(bits)) == 0;
}

/// `qmv_fast_k_alignment` (q:151-153) with `get_pack_factor(bits, 32)` (backend/common/quantized.h:5).
fn qmvFastKAlignment(bits: i32) i32 {
    const pack_factor: i32 = if (bits == 3 or bits == 5) 8 else if (bits == 6) 4 else @divTrunc(32, bits);
    return pack_factor * @as(i32, if (bits == 2) 1 else 2) * 32;
}

/// `gather_qmm_rhs` (q:2329-2330) and `gather_qmm_rhs_nax` (q:2169-2171). `M` is the gathered row count.
pub fn qmmRhsTiles(nax: bool, M: i32, E: i32) SteelTiles {
    if (!nax) return .{ .bm = 16, .bn = 32, .bk = 32, .wm = 1, .wn = 2 };
    return .{ .bm = if (@divTrunc(M, E) < 64) 32 else 64, .bn = 64, .bk = 64, .wm = 2, .wn = 2 };
}

/// A kernel name as stock builds it; the longest gather name is under 80 bytes.
pub const KernelName = struct {
    buf: [96]u8 = undefined,
    len: usize = 0,

    pub fn slice(self: *const KernelName) []const u8 {
        return self.buf[0..self.len];
    }

    fn print(comptime fmt: []const u8, args: anytype) KernelName {
        var k: KernelName = .{};
        k.len = (std.fmt.bufPrint(&k.buf, fmt, args) catch unreachable).len;
        return k;
    }
};

/// mm:2344.
pub fn offsetsName() KernelName {
    return .print("gather_mm_offsets", .{});
}

/// mm:2404-2411 and mm:2539-2546.
pub fn rhsName(nax: bool, transpose_b: bool, a_dt: Float, out_dt: Float, t: SteelTiles) KernelName {
    return .print("steel_gather_mm_rhs{s}_n{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
        if (nax) "_nax" else "",
        @as(u8, if (transpose_b) 't' else 'n'),
        a_dt.typeName(),
        out_dt.typeName(),
        t.bm,
        t.bn,
        t.bk,
        t.wm,
        t.wn,
    });
}

/// mm:2686, mm:2696 and mm:2700-2704.
pub fn gemvGatherName(transpose_mat: bool, out_dt: Float, t: MvTiles) KernelName {
    return .print("gemv{s}_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{
        if (transpose_mat) "_t" else "",
        out_dt.typeName(),
        t.bm,
        t.bn,
        t.sm,
        t.sn,
        t.tm,
        t.tn,
    });
}

/// q:2005-2013, affine and no global scale.
pub fn qmvName(fast: bool, x_dt: Float, group_size: i32, bits: i32) KernelName {
    return .print("affine_gather_qmv{s}_{s}_gs_{d}_b_{d}_hgs_0", .{
        if (fast) "_fast" else "",
        x_dt.typeString(),
        group_size,
        bits,
    });
}

/// q:2180-2193 (NAX, with the tile) and q:2339-2348.
pub fn qmmRhsName(nax: bool, x_dt: Float, group_size: i32, bits: i32, transpose: bool, t: SteelTiles) KernelName {
    if (nax) {
        return .print("affine_gather_qmm_rhs_nax_{s}_gs_{d}_b_{d}_hgs_0_t_{d}_bm_{d}_bn_{d}", .{
            x_dt.typeString(),
            group_size,
            bits,
            @intFromBool(transpose),
            t.bm,
            t.bn,
        });
    }
    return .print("affine_gather_qmm_rhs_{s}_gs_{d}_b_{d}_hgs_0_t_{d}", .{
        x_dt.typeString(),
        group_size,
        bits,
        @intFromBool(transpose),
    });
}

// ── Dispatcher ──────────────────────────────────────────────────────────────

pub fn floatOf(dt: ext.DType) ?Float {
    return switch (dt) {
        .float16 => .float16,
        .bfloat16 => .bfloat16,
        .float32 => .float32,
        else => null,
    };
}

/// The function constants a gather kernel declares and reads, with stock's values: the rhs
/// kernels read align_N (201) and align_K (202) (mm:2413-2416, q:2195-2198); the others read none.
pub fn rhsConstants(align_n: bool, align_k: bool) root.FnConstants {
    var fc: root.FnConstants = .{};
    fc.putBool(201, align_n) catch unreachable;
    fc.putBool(202, align_k) catch unreachable;
    return fc;
}

/// Test builds can compile every gather unit from its source plus one newline. No precompiled
/// library matches those bytes, so the runtime compiler builds them: the precompiled-vs-runtime
/// byte row runs the same calls both ways.
pub var test_runtime_compile = false;

/// The bytes a gather unit is compiled from.
pub fn unitSource(unit: metal_units.UnitId) []const u8 {
    if (builtin.is_test and test_runtime_compile) {
        return switch (unit) {
            inline else => |u| comptime metal_units.get(u).source ++ "\n",
        };
    }
    return metal_units.get(unit).source;
}

/// The one function that asks for a gather pipeline. `fc` is the kernel's full constant set.
pub fn pipeline(ctx: *root.Context, unit: metal_units.UnitId, name: KernelName, fc: *const root.FnConstants) ext.Error!ext.Pipeline {
    var buf: [97]u8 = undefined;
    const n = name.slice();
    @memcpy(buf[0..n.len], n);
    buf[n.len] = 0;
    const name_z: [:0]const u8 = buf[0..n.len :0];
    return ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, unitSource(unit), name_z, .precise, fc);
}

/// Refused while a capture records: the index check below reads the indices on the host, which
/// may not be written yet. A GPU-side check replaces this interim rule (G5 mechanism, pending).
const recording_refusal = ": f16/f32 gather is refused while a capture records, because its out-of-range index check reads the indices on the host";

/// Refuses an index outside [0, limit) (G5). Stock casts indices to uint32 (ops.cpp:99) and reads
/// out of bounds; this owner refuses with a message instead.
fn indicesInRange(idx: *ArrayBox, limit: u64) ext.Error!bool {
    const n = idx.tensor.elemCount();
    if (n == 0) return true;
    try mlx.ensureHostReadable(idx);
    const p = idx.tensor.host_ptr orelse return ext.Error.InvalidShape;
    const vals: []const u32 = @as([*]const u32, @ptrCast(@alignCast(p)))[0..n];
    for (vals) |v| {
        if (v >= limit) return false;
    }
    return true;
}

fn rowMajorStrides(shape: []const i32, out: []i64) void {
    var s: i64 = 1;
    var i = shape.len;
    while (i > 0) {
        i -= 1;
        out[i] = s;
        s *= shape[i];
    }
}

fn product(dims: []const i32) u64 {
    var n: u64 = 1;
    for (dims) |d| n *= @intCast(d);
    return n;
}

const GEMMParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    tiles_n: i32,
    tiles_m: i32,
    batch_stride_a: i64,
    batch_stride_b: i64,
    batch_stride_d: i64,
    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,
    batch_ndim: i32,
};

/// gather_mm after admission: `a` and `b` are in the result dtype (f16 or f32) in their own
/// layouts, `gi` the broadcast indices, `out_dims` gi.shape + [M, N].
pub const MmCall = struct {
    a: *ArrayBox,
    b: *ArrayBox,
    gi: mlx.GatherIndices,
    right_sorted: bool,
    out_dims: []const i32,
};

/// Stock's empty exits (mm:3012-3023, q:2716-2726): an empty output is returned as is, and an empty
/// operand gives zeros. Null when the call has work.
fn emptyExit(out_dims: []const i32, dt: ext.DType, operand_empty: bool) ext.Error!?*ArrayBox {
    if (product(out_dims) == 0) return try mlx.allocOutputBox(out_dims, dt);
    if (operand_empty) return try mlx.allocFillBoxConstant(out_dims, dt, 0.0, 0);
    return null;
}

fn finish(res: *mlx.mlx_array, out: ext.Error!*ArrayBox) c_int {
    const box = out catch return -1;
    defer box.release();
    mlx.assignRetained(res, box);
    return 0;
}

/// `GatherMM::eval_gpu` (mm:3002-3046) for M == 1.
pub fn gatherMm(res: *mlx.mlx_array, call: MmCall) c_int {
    const at = call.a.tensor;
    const bt = call.b.tensor;
    if (emptyExit(call.out_dims, at.dtype, at.elemCount() == 0 or bt.elemCount() == 0) catch return -1) |out| {
        defer out.release();
        mlx.assignRetained(res, out);
        return 0;
    }
    const dt = floatOf(at.dtype) orelse return mlx.failErr("mlx_gather_mm: the gather kernels take float16 or float32");
    const M = at.shape[at.ndim - 2];
    const K = at.shape[at.ndim - 1];
    const N = bt.shape[bt.ndim - 1];
    const rt = mlx.getRuntime() catch return -1;
    const env = root.envConfig() catch return mlx.failErr(root.config.lastEnvError());
    const route = gatherMmRoute(M, call.right_sorted, rt.ctx.dev.info.supportsNax(), env.get(.mlx_enable_tf32), dt) orelse
        return mlx.failErr("mlx_gather_mm: a.shape[-2] > 1 is unsupported (stock routes it to gemv_t_gather, gemv_wide_gather or gather_mm)");

    if (mlx.recordingSession()) return mlx.failErr("mlx_gather_mm" ++ recording_refusal);
    const a_rows = product(at.shapeSlice()[0 .. at.ndim - 2]);
    const experts = product(bt.shapeSlice()[0 .. bt.ndim - 2]);
    const lhs_ok = indicesInRange(call.gi.lhs, a_rows) catch return -1;
    const rhs_ok = indicesInRange(call.gi.rhs, experts) catch return -1;
    if (!lhs_ok or !rhs_ok) return mlx.failErr("mlx_gather_mm: an index is out of range (stock reads out of bounds)");

    return finish(res, switch (route) {
        .rhs, .rhs_nax => gatherMmRhs(call, route == .rhs_nax, dt, K, N),
        .gemv => gatherMv(call, dt, K, N),
    });
}

/// `gather_mm_rhs` / `gather_mm_rhs_nax` (mm:2357-2615): a broadcast to the indices, b read in
/// place when its batch collapses, offsets from the sorted indices, one steel launch.
fn gatherMmRhs(call: MmCall, nax: bool, dt: Float, K: i32, N: i32) ext.Error!*ArrayBox {
    const gi = call.gi;
    const count: i32 = @intCast(gi.count);
    const at = call.a.tensor;
    const a_rows = product(at.shapeSlice()[0 .. at.ndim - 2]);
    // mm:2371-2383: a whose batch already matches the indices is made row-contiguous; otherwise
    // a broadcast view of it over the indices is, which copies one row per index.
    const a = if (a_rows == gi.count) try mlx.ensureContiguousBox(call.a) else blk: {
        var dims = gi.shape;
        dims[gi.ndim] = at.shape[at.ndim - 2];
        dims[gi.ndim + 1] = K;
        const view = try mlx.broadcastView(call.a, dims[0 .. gi.ndim + 2]);
        defer view.release();
        break :blk try mlx.ensureContiguousBox(view);
    };
    defer a.release();

    var bt = call.b.tensor;
    const b_layout = batchContiguous(bt.shapeSlice(), bt.stridesSlice(), bt.isRowContiguous());
    const b = if (b_layout == null) try mlx.ensureContiguousBox(call.b) else blk: {
        call.b.retain();
        break :blk call.b;
    };
    defer b.release();
    bt = b.tensor;
    const layout = b_layout orelse Layout{ .transposed = false, .ld = N };
    const num_groups: i32 = @intCast(product(bt.shapeSlice()[0 .. bt.ndim - 2]));

    const t = rhsTiles(nax, count, num_groups);
    const params: GEMMParams = .{
        .M = count,
        .N = N,
        .K = K,
        .lda = K,
        .ldb = @intCast(layout.ld),
        .ldd = N,
        .tiles_n = ceilDiv(N, t.bn),
        .tiles_m = rhsTilesM(count, t.bm, num_groups),
        .batch_stride_a = 0,
        .batch_stride_b = if (bt.ndim > 2) bt.strides[bt.ndim - 3] else @intCast(bt.elemCount()),
        .batch_stride_d = 0,
        .swizzle_log = 0,
        .gemm_k_iterations_aligned = @divTrunc(K, t.bk),
        .batch_ndim = 0,
    };
    const unit: metal_units.UnitId = if (nax) .kg_gather_steel_nax else .kg_gather_steel;
    const name = rhsName(nax, layout.transposed, dt, dt, t);
    const fc = rhsConstants(@rem(N, t.bn) == 0, @rem(K, t.bk) == 0);

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, at_: ext.Tensor, bt_: ext.Tensor, idx: ext.Tensor, p: GEMMParams, groups: i32, u: metal_units.UnitId, nm: KernelName, fcs: root.FnConstants, tiles: SteelTiles) ext.Error!void {
            try encodeOffsets(ctx, enc, idx, outs[0].tensor, groups, p.M);
            enc.memoryBarrierBuffers();
            const pso = try pipeline(ctx, u, nm, &fcs);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(at_, 0);
            try enc.setTensorReadOnly(bt_, 1);
            try enc.setTensorReadOnly(outs[0].tensor, 2);
            try enc.setTensor(outs[1].tensor, 3);
            try enc.setValue(GEMMParams, &p, 4);
            try enc.setValue(i32, &groups, 5);
            try enc.dispatchThreadgroups(.{ @intCast(p.tiles_n), @intCast(p.tiles_m), 1 }, .{ 32, @intCast(tiles.wn), @intCast(tiles.wm) });
        }
    };
    const offset_dims = [_]i32{num_groups};
    const outs = try mlx.encodeOpAllocN(2, &.{ a, b, gi.rhs }, .{
        .{ .dims = &offset_dims, .dt = .int32 },
        .{ .dims = call.out_dims, .dt = at.dtype },
    }, Runner.run, .{ a.tensor, bt, gi.rhs.tensor, params, num_groups, unit, name, fc, t });
    outs[0].release();
    return outs[1];
}

/// `gather_mm_offsets` (mm:2335-2355): one int32 per group, the first row whose index reaches it.
fn encodeOffsets(ctx: *root.Context, enc: *ext.Encoder, indices: ext.Tensor, offsets: ext.Tensor, groups: i32, M: i32) ext.Error!void {
    const pso = try pipeline(ctx, .kg_gather_offsets, offsetsName(), &.none);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(indices, 0);
    try enc.setTensor(offsets, 1);
    try enc.setValue(i32, &M, 2);
    const g: u32 = @intCast(groups);
    try enc.dispatchThreads(.{ g, 1, 1 }, .{ @min(g, pso.max_tg_threads), 1, 1 });
}

/// `gather_mv(b, a, rhs_indices, lhs_indices, out, N, K, is_mv = false)` (mm:2617-2739, called at
/// mm:3045): each operand read in place unless check_transpose copies it.
fn gatherMv(call: MmCall, dt: Float, K: i32, N: i32) ext.Error!*ArrayBox {
    const gi = call.gi;
    var bt = call.b.tensor;
    const mat_layout = checkTranspose(bt.shapeSlice(), bt.stridesSlice(), N == 1);
    const mat = if (mat_layout == null) try mlx.ensureContiguousBox(call.b) else blk: {
        call.b.retain();
        break :blk call.b;
    };
    defer mat.release();
    bt = mat.tensor;
    var at = call.a.tensor;
    const vec = if (checkTranspose(at.shapeSlice(), at.stridesSlice(), true) == null) try mlx.ensureContiguousBox(call.a) else blk: {
        call.a.retain();
        break :blk call.a;
    };
    defer vec.release();
    at = vec.tensor;

    const layout = mat_layout orelse Layout{ .transposed = false, .ld = N };
    const transpose_mat = gemvTransposeMat(layout.transposed);
    const tiles = gemvGatherTiles(transpose_mat, K, N);
    const name = gemvGatherName(transpose_mat, dt, tiles);

    // mm:2651-2655: the index strides are the vector's then the matrix's; both are row-major
    // over gi.shape here. A scalar batch still gets one (zero) stride each, read as stride * 0.
    var index_strides: [2 * ext.types.MAX_DIMS]i64 = @splat(0);
    rowMajorStrides(gi.shape[0..gi.ndim], index_strides[0..gi.ndim]);
    rowMajorStrides(gi.shape[0..gi.ndim], index_strides[gi.ndim .. 2 * gi.ndim]);
    const n_index_strides = @max(2 * gi.ndim, 2);
    const params: MvParams = .{
        .in_len = K,
        .out_len = N,
        .mat_ld = @intCast(layout.ld),
        .batch_ndim = @intCast(gi.ndim),
        .n_tgp = @intCast(ceilDiv(N, tiles.n_out_per_tgp)),
        .batch = @intCast(gi.count),
    };

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, mt: ext.Tensor, vt: ext.Tensor, vi: ext.Tensor, mi: ext.Tensor, p: MvParams, strides: [2 * ext.types.MAX_DIMS]i64, n_strides: usize, nm: KernelName, t: MvTiles) ext.Error!void {
            const pso = try pipeline(ctx, .kg_gather_gemv, nm, &.none);
            enc.setPipeline(pso);
            const ot = outs[0].tensor;
            try enc.setTensorReadOnly(mt, 0);
            try enc.setTensorReadOnly(vt, 1);
            try enc.setTensor(ot, 3);
            try enc.setValue(i32, &p.in_len, 4);
            try enc.setValue(i32, &p.out_len, 5);
            try enc.setValue(i32, &p.mat_ld, 6);
            try enc.setValue(i32, &p.batch_ndim, 9);
            try enc.setBytes(&ot.shape, @sizeOf(i32) * @max(ot.ndim, 1), 10);
            try enc.setBytes(&strides, @sizeOf(i64) * n_strides, 11);
            const vec_bnd: i32 = @as(i32, vt.ndim) - 2;
            try enc.setValue(i32, &vec_bnd, 12);
            try enc.setBytes(&vt.shape, @sizeOf(i32) * vt.ndim, 13);
            try enc.setBytes(&vt.strides, @sizeOf(i64) * vt.ndim, 14);
            const mat_bnd: i32 = @as(i32, mt.ndim) - 2;
            try enc.setValue(i32, &mat_bnd, 15);
            try enc.setBytes(&mt.shape, @sizeOf(i32) * mt.ndim, 16);
            try enc.setBytes(&mt.strides, @sizeOf(i64) * mt.ndim, 17);
            try enc.setTensorReadOnly(vi, 18);
            try enc.setTensorReadOnly(mi, 19);
            try enc.dispatchThreadgroups(.{ p.n_tgp, 1, p.batch }, .{ 32, @intCast(t.bn), @intCast(t.bm) });
        }
    };
    const outs = try mlx.encodeOpAllocN(1, &.{ mat, vec, gi.lhs, gi.rhs }, .{
        .{ .dims = call.out_dims, .dt = call.a.tensor.dtype },
    }, Runner.run, .{ bt, at, gi.lhs.tensor, gi.rhs.tensor, params, index_strides, n_index_strides, name, tiles });
    return outs[0];
}

const MvParams = struct {
    in_len: i32,
    out_len: i32,
    mat_ld: i32,
    batch_ndim: i32,
    n_tgp: u32,
    batch: u32,
};

/// gather_qmm after quantAdmit: `x`, `scales` and `biases` in the result dtype (f16 or f32) in
/// their own layouts, `w` the packed weights, `gi` the broadcast indices.
pub const QmmCall = struct {
    x: *ArrayBox,
    w: *ArrayBox,
    scales: *ArrayBox,
    biases: *ArrayBox,
    gi: mlx.GatherIndices,
    right_sorted: bool,
    transpose: bool,
    group_size: i32,
    bits: i32,
    K: i32,
    N: i32,
    E: i32,
    out_dims: []const i32,
};

/// The operand as `ensure_row_contiguous_matrix` (q:66-87) leaves it: in place, or a row-contiguous copy.
fn rowContiguousMatrixBox(box: *ArrayBox) ext.Error!*ArrayBox {
    const t = box.tensor;
    if (rowContiguousMatrix(t.shapeSlice(), t.stridesSlice(), t.isRowContiguous())) {
        box.retain();
        return box;
    }
    return mlx.ensureContiguousBox(box);
}

/// `GatherQMM::eval_gpu` (q:2711-2836) for M == 1 and transpose = true.
pub fn gatherQmm(res: *mlx.mlx_array, call: QmmCall) c_int {
    const xt = call.x.tensor;
    if (emptyExit(call.out_dims, xt.dtype, xt.elemCount() == 0) catch return -1) |out| {
        defer out.release();
        mlx.assignRetained(res, out);
        return 0;
    }
    const dt = floatOf(xt.dtype) orelse return mlx.failErr("mlx_gather_qmm: the gather kernels take float16 or float32");
    const M = xt.shape[xt.ndim - 2];
    const rt = mlx.getRuntime() catch return -1;
    const env = root.envConfig() catch return mlx.failErr(root.config.lastEnvError());
    const B: i32 = @intCast(call.gi.count);
    const route = gatherQmmRoute(M, B, call.E, call.right_sorted, call.transpose, rt.ctx.dev.info.supportsNax(), env.get(.mlx_enable_tf32), dt) orelse
        return mlx.failErr("mlx_gather_qmm: only x.shape[-2] == 1 with transpose=true is supported (stock takes gather_qmm or gather_qvm here)");

    if (mlx.recordingSession()) return mlx.failErr("mlx_gather_qmm" ++ recording_refusal);
    const x_rows = product(xt.shapeSlice()[0 .. xt.ndim - 2]);
    const lhs_ok = indicesInRange(call.gi.lhs, x_rows) catch return -1;
    const rhs_ok = indicesInRange(call.gi.rhs, @intCast(call.E)) catch return -1;
    if (!lhs_ok or !rhs_ok) return mlx.failErr("mlx_gather_qmm: an index is out of range (stock reads out of bounds)");

    return finish(res, switch (route) {
        .rhs, .rhs_nax => gatherQmmRhs(call, route == .rhs_nax, dt),
        .qmv => gatherQmv(call, dt),
    });
}

/// `gather_qmv` (q:1977-2046) on the operands `ensure_row_contiguous_matrix` leaves (q:2728-2735).
fn gatherQmv(call: QmmCall, dt: Float) ext.Error!*ArrayBox {
    const gi = call.gi;
    const x = try rowContiguousMatrixBox(call.x);
    defer x.release();
    const w = try rowContiguousMatrixBox(call.w);
    defer w.release();
    const sc = try rowContiguousMatrixBox(call.scales);
    defer sc.release();
    const bi = try rowContiguousMatrixBox(call.biases);
    defer bi.release();

    const fast = qmvFast(call.N, call.K, call.bits);
    const name = qmvName(fast, dt, call.group_size, call.bits);
    // q:185-200: the index batch collapses to one dim; gi's indices are row-major copies, so it
    // is one dim of `count` entries with stride 1 for both.
    const params: QmvParams = .{ .K = call.K, .N = call.N, .count = @intCast(gi.count) };

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, xt: ext.Tensor, lt: ext.Tensor, rt_: ext.Tensor, p: QmvParams, nm: KernelName) ext.Error!void {
            const pso = try pipeline(ctx, .kg_gather_quantized, nm, &.none);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(wt, 0);
            try enc.setTensorReadOnly(st, 1);
            try enc.setTensorReadOnly(bt, 2);
            try enc.setTensorReadOnly(xt, 3);
            try enc.setTensorReadOnly(lt, 4);
            try enc.setTensorReadOnly(rt_, 5);
            try enc.setTensor(outs[0].tensor, 6);
            try enc.setValue(i32, &p.K, 7);
            try enc.setValue(i32, &p.N, 8);
            // q:155-183 add_strides_and_shapes.
            const x_bnd: i32 = @as(i32, xt.ndim) - 2;
            try enc.setValue(i32, &x_bnd, 9);
            try enc.setBytes(&xt.shape, @sizeOf(i32) * xt.ndim, 10);
            try enc.setBytes(&xt.strides, @sizeOf(i64) * xt.ndim, 11);
            const w_bnd: i32 = @as(i32, wt.ndim) - 2;
            try enc.setValue(i32, &w_bnd, 12);
            try enc.setBytes(&wt.shape, @sizeOf(i32) * wt.ndim, 13);
            try enc.setBytes(&wt.strides, @sizeOf(i64) * wt.ndim, 14);
            try enc.setBytes(&st.strides, @sizeOf(i64) * st.ndim, 15);
            try enc.setBytes(&bt.strides, @sizeOf(i64) * bt.ndim, 16);
            // q:185-200 add_gather_strides_and_shapes.
            const one: i32 = 1;
            const unit_stride: i64 = 1;
            try enc.setValue(i32, &one, 17);
            try enc.setValue(i32, &p.count, 18);
            try enc.setValue(i64, &unit_stride, 19);
            try enc.setValue(i64, &unit_stride, 20);
            try enc.dispatchThreadgroups(.{ 1, @intCast(ceilDiv(p.N, 8)), @intCast(p.count) }, .{ 32, 2, 1 });
        }
    };
    const outs = try mlx.encodeOpAllocN(1, &.{ w, sc, bi, x, gi.lhs, gi.rhs }, .{
        .{ .dims = call.out_dims, .dt = call.x.tensor.dtype },
    }, Runner.run, .{ w.tensor, sc.tensor, bi.tensor, x.tensor, gi.lhs.tensor, gi.rhs.tensor, params, name });
    return outs[0];
}

const QmvParams = struct {
    K: i32,
    N: i32,
    count: i32,
};

/// `gather_qmm_rhs` / `gather_qmm_rhs_nax` (q:2117-2409): x broadcast to the indices, w, scales
/// and biases row-contiguous, offsets from the sorted indices, one launch.
fn gatherQmmRhs(call: QmmCall, nax: bool, dt: Float) ext.Error!*ArrayBox {
    const gi = call.gi;
    const count: i32 = @intCast(gi.count);
    const xt0 = call.x.tensor;
    const x_rows = product(xt0.shapeSlice()[0 .. xt0.ndim - 2]);
    const x = if (x_rows == gi.count) try mlx.ensureContiguousBox(call.x) else blk: {
        var dims = gi.shape;
        dims[gi.ndim] = xt0.shape[xt0.ndim - 2];
        dims[gi.ndim + 1] = call.K;
        const view = try mlx.broadcastView(call.x, dims[0 .. gi.ndim + 2]);
        defer view.release();
        break :blk try mlx.ensureContiguousBox(view);
    };
    defer x.release();
    const w = try mlx.ensureContiguousBox(call.w);
    defer w.release();
    const sc = try mlx.ensureContiguousBox(call.scales);
    defer sc.release();
    const bi = try mlx.ensureContiguousBox(call.biases);
    defer bi.release();

    const t = qmmRhsTiles(nax, count, call.E);
    const unit: metal_units.UnitId = if (nax) .kg_gather_quantized_nax else .kg_gather_quantized;
    const name = qmmRhsName(nax, dt, call.group_size, call.bits, call.transpose, t);
    const fc = rhsConstants(@rem(call.N, t.bn) == 0, @rem(call.K, t.bk) == 0);
    const params: QmmRhsParams = .{
        .M = count,
        .N = call.N,
        .K = call.K,
        .E = call.E,
        .grid_x = @intCast(ceilDiv(call.N, t.bn)),
        .grid_y = @intCast(rhsTilesM(count, t.bm, call.E)),
    };

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, xt: ext.Tensor, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, idx: ext.Tensor, p: QmmRhsParams, u: metal_units.UnitId, nm: KernelName, fcs: root.FnConstants, tiles: SteelTiles) ext.Error!void {
            try encodeOffsets(ctx, enc, idx, outs[0].tensor, p.E, p.M);
            enc.memoryBarrierBuffers();
            const pso = try pipeline(ctx, u, nm, &fcs);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(xt, 0);
            try enc.setTensorReadOnly(wt, 1);
            try enc.setTensorReadOnly(st, 2);
            try enc.setTensorReadOnly(bt, 3);
            try enc.setTensorReadOnly(outs[0].tensor, 4);
            try enc.setTensor(outs[1].tensor, 5);
            try enc.setValue(i32, &p.M, 6);
            try enc.setValue(i32, &p.N, 7);
            try enc.setValue(i32, &p.K, 8);
            try enc.setValue(i32, &p.E, 9);
            try enc.dispatchThreadgroups(.{ p.grid_x, p.grid_y, 1 }, .{ 32, @intCast(tiles.wn), @intCast(tiles.wm) });
        }
    };
    const offset_dims = [_]i32{call.E};
    const outs = try mlx.encodeOpAllocN(2, &.{ x, w, sc, bi, gi.rhs }, .{
        .{ .dims = &offset_dims, .dt = .int32 },
        .{ .dims = call.out_dims, .dt = call.x.tensor.dtype },
    }, Runner.run, .{ x.tensor, w.tensor, sc.tensor, bi.tensor, gi.rhs.tensor, params, unit, name, fc, t });
    outs[0].release();
    return outs[1];
}

const QmmRhsParams = struct {
    M: i32,
    N: i32,
    K: i32,
    E: i32,
    grid_x: u32,
    grid_y: u32,
};

const testing = std.testing;

test "gather host rules: check_transpose and ensure_batch_contiguous" {
    // Row-major [K=3, N=4].
    try testing.expectEqual(Layout{ .transposed = false, .ld = 4 }, checkTranspose(&.{ 3, 4 }, &.{ 4, 1 }, false).?);
    // Transposed view of [4, 3]: strides (1, 3).
    try testing.expectEqual(Layout{ .transposed = true, .ld = 3 }, checkTranspose(&.{ 3, 4 }, &.{ 1, 3 }, false).?);
    // A padded row is fine for a matrix and copied for a vector.
    try testing.expectEqual(Layout{ .transposed = false, .ld = 8 }, checkTranspose(&.{ 3, 4 }, &.{ 8, 1 }, false).?);
    try testing.expect(checkTranspose(&.{ 3, 4 }, &.{ 8, 1 }, true) == null);
    try testing.expect(checkTranspose(&.{ 3, 4 }, &.{ 8, 2 }, false) == null);

    try testing.expectEqual(Layout{ .transposed = false, .ld = 4 }, batchContiguous(&.{ 2, 3, 4 }, &.{ 12, 4, 1 }, true).?);
    // Transposed experts [E=2, K=3, N=4] as a view of [2, 4, 3].
    try testing.expectEqual(Layout{ .transposed = true, .ld = 3 }, batchContiguous(&.{ 2, 3, 4 }, &.{ 12, 1, 3 }, false).?);
    // The tag checks strides[i+1] * shape[i+1] == strides[i] (mm:65), not shape[i].
    try testing.expectEqual(Layout{ .transposed = true, .ld = 3 }, batchContiguous(&.{ 5, 2, 3, 4 }, &.{ 24, 12, 1, 3 }, false).?);
    try testing.expect(batchContiguous(&.{ 5, 2, 3, 4 }, &.{ 30, 12, 1, 3 }, false) == null);
    // N == 1 needs the other stride to match too.
    try testing.expect(batchContiguous(&.{ 2, 3, 1 }, &.{ 6, 2, 1 }, false) == null);
    try testing.expectEqual(Layout{ .transposed = false, .ld = 1 }, batchContiguous(&.{ 2, 3, 1 }, &.{ 3, 1, 1 }, false).?);

    // Only the last two dims must be row-major; a strided batch is read in place.
    try testing.expect(rowContiguousMatrix(&.{ 2, 3, 4 }, &.{ 24, 4, 1 }, false));
    try testing.expect(!rowContiguousMatrix(&.{ 2, 3, 4 }, &.{ 12, 1, 3 }, false));
    try testing.expect(!rowContiguousMatrix(&.{ 2, 3, 4 }, &.{ 24, 8, 1 }, false));
    try testing.expect(rowContiguousMatrix(&.{4}, &.{1}, false));
    try testing.expect(!rowContiguousMatrix(&.{4}, &.{2}, false));
}

test "gather host rules: GatherMM and GatherQMM route order" {
    try testing.expectEqual(MmRoute.rhs_nax, gatherMmRoute(1, true, true, true, .float32).?);
    try testing.expectEqual(MmRoute.rhs, gatherMmRoute(1, true, true, false, .float32).?);
    try testing.expectEqual(MmRoute.rhs_nax, gatherMmRoute(1, true, true, false, .float16).?);
    try testing.expectEqual(MmRoute.rhs, gatherMmRoute(1, true, false, true, .float16).?);
    try testing.expectEqual(MmRoute.gemv, gatherMmRoute(1, false, true, true, .float16).?);
    try testing.expect(gatherMmRoute(2, true, true, true, .float16) == null);
    try testing.expect(gemvTransposeMat(false));
    try testing.expect(!gemvTransposeMat(true));

    // B >= 16 and B / E >= 4 (q:2754), integer division.
    try testing.expectEqual(QmmRoute.rhs, gatherQmmRoute(1, 16, 4, true, true, false, true, .float16).?);
    try testing.expectEqual(QmmRoute.rhs_nax, gatherQmmRoute(1, 16, 4, true, true, true, true, .float32).?);
    try testing.expectEqual(QmmRoute.rhs, gatherQmmRoute(1, 16, 4, true, true, true, false, .float32).?);
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 15, 3, true, true, false, true, .float16).?);
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 19, 5, true, true, false, true, .float16).?);
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 16, 4, false, true, false, true, .float16).?);
    try testing.expect(gatherQmmRoute(1, 16, 4, false, false, false, true, .float16) == null);
    try testing.expect(gatherQmmRoute(2, 16, 4, false, true, false, true, .float16) == null);
}

test "gather host rules: qmv fast rule and tiles" {
    // K step: 4 bits = 8 per u32 * 2 * 32 = 512; 2 bits = 16 * 1 * 32; 3 bits = 8 * 2 * 32; 6 bits = 4 * 2 * 32.
    try testing.expect(qmvFast(64, 512, 4));
    try testing.expect(!qmvFast(64, 256, 4));
    try testing.expect(qmvFast(64, 512, 2));
    try testing.expect(qmvFast(64, 512, 3));
    try testing.expect(qmvFast(64, 256, 6));
    try testing.expect(!qmvFast(60, 512, 4));

    try testing.expectEqual(SteelTiles{ .bm = 16, .bn = 128, .bk = 128, .wm = 1, .wn = 4 }, rhsTiles(true, 96, 4));
    try testing.expectEqual(SteelTiles{ .bm = 32, .bn = 128, .bk = 128, .wm = 1, .wn = 4 }, rhsTiles(true, 100, 4));
    try testing.expectEqual(SteelTiles{ .bm = 64, .bn = 128, .bk = 128, .wm = 2, .wn = 4 }, rhsTiles(true, 196, 4));
    try testing.expectEqual(SteelTiles{ .bm = 16, .bn = 64, .bk = 16, .wm = 1, .wn = 2 }, rhsTiles(false, 196, 4));
    try testing.expectEqual(@as(i32, 7), rhsTilesM(64, 16, 4));
    try testing.expectEqual(@as(i32, 3), rhsTilesM(3, 16, 8));
    try testing.expectEqual(@as(i32, 32), qmmRhsTiles(true, 255, 4).bm);
    try testing.expectEqual(@as(i32, 64), qmmRhsTiles(true, 256, 4).bm);

    try testing.expectEqual(MvTiles{ .bm = 4, .tm = 4, .n_out_per_tgp = 16 }, gemvGatherTiles(false, 64, 100));
    try testing.expectEqual(MvTiles{ .bm = 8, .tm = 4, .n_out_per_tgp = 32 }, gemvGatherTiles(false, 64, 4096));
    try testing.expectEqual(MvTiles{ .bm = 4, .tm = 1, .n_out_per_tgp = 4 }, gemvGatherTiles(false, 64, 3));
    try testing.expectEqual(MvTiles{ .bn = 2, .sm = 8, .sn = 4, .tn = 1, .n_out_per_tgp = 8 }, gemvGatherTiles(true, 64, 3));
    try testing.expectEqual(MvTiles{ .bn = 4, .sm = 8, .sn = 4, .n_out_per_tgp = 64 }, gemvGatherTiles(true, 64, 512));
    try testing.expectEqual(MvTiles{ .bn = 16, .sm = 4, .sn = 8, .n_out_per_tgp = 512 }, gemvGatherTiles(true, 8192, 2048));
}

test "gather host rules: kernel names match stock's strings" {
    const rt = rhsTiles(false, 64, 4);
    try testing.expectEqualStrings("steel_gather_mm_rhs_nt_float16_float16_bm16_bn64_bk16_wm1_wn2", rhsName(false, true, .float16, .float16, rt).slice());
    try testing.expectEqualStrings("steel_gather_mm_rhs_nax_nn_float32_float32_bm32_bn128_bk128_wm1_wn4", rhsName(true, false, .float32, .float32, rhsTiles(true, 100, 4)).slice());
    try testing.expectEqualStrings("gemv_t_gather_float32_bm1_bn2_sm8_sn4_tm4_tn1", gemvGatherName(true, .float32, gemvGatherTiles(true, 64, 3)).slice());
    try testing.expectEqualStrings("gemv_gather_float16_bm4_bn1_sm1_sn32_tm4_tn4", gemvGatherName(false, .float16, gemvGatherTiles(false, 64, 100)).slice());
    try testing.expectEqualStrings("affine_gather_qmv_fast_float16_t_gs_64_b_4_hgs_0", qmvName(true, .float16, 64, 4).slice());
    try testing.expectEqualStrings("affine_gather_qmv_float_gs_32_b_3_hgs_0", qmvName(false, .float32, 32, 3).slice());
    try testing.expectEqualStrings("affine_gather_qmm_rhs_float16_t_gs_64_b_4_hgs_0_t_1", qmmRhsName(false, .float16, 64, 4, true, qmmRhsTiles(false, 64, 4)).slice());
    try testing.expectEqualStrings("affine_gather_qmm_rhs_nax_float_gs_128_b_8_hgs_0_t_0_bm_32_bn_64", qmmRhsName(true, .float32, 128, 8, false, qmmRhsTiles(true, 64, 4)).slice());
}
