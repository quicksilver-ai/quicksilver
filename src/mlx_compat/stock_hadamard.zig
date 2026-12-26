// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `Hadamard` on Metal: `mlx/backend/metal/hadamard.cpp`.
//!
//! Stock generates its kernels at run time; `qs_mlx_hadamard.metal` holds every instantiation of the
//! same templates it can ask for.

const std = @import("std");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_contract = @import("stock_contract.zig");
const stock_route = @import("stock_route.zig");

pub const FloatDType = stock_route.FloatDType;
const KernelName = stock_route.KernelName;

const MAX_HADAMARD_THREADS_PER_GROUP = 256;
/// Both kernels keep the first element of a row in `int` (kernels/hadamard.h:49, :127). Past this it
/// is negative, so the kernel reads and writes in front of the array (#1666).
const MAX_ELEMENTS: u64 = 1 << 31;

pub const Plan = struct {
    m: u32,
    n1: u32,
    n2: u32,
};

/// `decompose_hadamard` (mlx/backend/common/hadamard.h:89-114) and the split of `Hadamard::eval_gpu`
/// (hadamard.cpp:172-184): size = m * n1 * n2 with m in (1, 12, 20, 28) and n1, n2 <= 8192. Null for
/// a size stock refuses, or whose kernel it cannot compile (36 = 12 * 3).
pub fn decompose(size: u32) ?Plan {
    var n = size;
    var m: u32 = 1;
    if (!std.math.isPowerOfTwo(n)) {
        for ([_]u32{ 12, 20, 28 }) |factor| {
            if (n % factor == 0) {
                m = factor;
                n /= factor;
                break;
            }
        }
        if (m == 1 or !std.math.isPowerOfTwo(n)) return null;
    }
    if (n > 1 << 26) return null;
    var plan: Plan = .{ .m = m, .n1 = 1, .n2 = n };
    if (n > 8192) {
        plan.n2 = 2;
        while (@as(u64, plan.n2) * plan.n2 < n) plan.n2 *= 2;
        plan.n1 = n / plan.n2;
    }
    return plan;
}

fn readWidth(n: u32, m: u32) u32 {
    return if (n == 1) 1 else if (n == 2 or m == 28) 2 else 4;
}

fn nName(comptime tn: []const u8, comptime n: u32, comptime stride: u32) [:0]const u8 {
    return std.fmt.comptimePrint("hadamard_n_{s}_{d}_{d}_{d}", .{ tn, n, @min(n, 16), stride });
}

/// Every kernel `decompose` can lead to.
fn names(comptime tn: []const u8) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var list: []const [:0]const u8 = &.{};
        for (1..14) |k| list = list ++ &[_][:0]const u8{nName(tn, 1 << k, 1)};
        for (14..27) |k| {
            const p = decompose(1 << k).?;
            list = list ++ &[_][:0]const u8{nName(tn, p.n1, p.n2)};
        }
        for ([_]u32{ 12, 20, 28 }) |m| {
            for (0..27) |k| {
                const n = 1 << k;
                list = list ++ &[_][:0]const u8{std.fmt.comptimePrint("hadamard_m_{s}_{d}_{d}_{d}", .{ tn, n, m, readWidth(n, m) })};
            }
        }
        return list;
    }
}

const Stage = struct {
    name: KernelName,
    scale: f32,
    grid: [3]u32,
    group: u32,
};

/// `hadamard_mn_contiguous` (hadamard.cpp:58-163). `x` is row contiguous; stages after the first
/// work in place on `y`.
pub fn encode(ctx: *root.Context, enc: *ext.Encoder, dt: FloatDType, plan: Plan, size: u64, scale: f32, x: ext.Tensor, y: ext.Tensor) ext.Error!void {
    try op_contract.checkCount(size, MAX_ELEMENTS);
    const n = plan.n1 * plan.n2;
    const m = plan.m;
    const tn = @tagName(dt);
    var stages: [3]Stage = undefined;
    var n_stages: usize = 0;
    if (plan.n1 > 1) {
        const threads = plan.n1 / @min(plan.n1, 16);
        stages[n_stages] = .{
            .name = KernelName.print("hadamard_n_{s}_{d}_{d}_{d}", .{ tn, plan.n1, @min(plan.n1, 16), plan.n2 }),
            .scale = 1,
            .grid = .{ threads, try gridDim(size / n), plan.n2 },
            .group = threads,
        };
        n_stages += 1;
    }
    if (plan.n2 > 1) {
        const threads = plan.n2 / @min(plan.n2, 16);
        stages[n_stages] = .{
            .name = KernelName.print("hadamard_n_{s}_{d}_{d}_1", .{ tn, plan.n2, @min(plan.n2, 16) }),
            .scale = if (m == 1) scale else 1,
            .grid = .{ threads, try gridDim(size / plan.n2), 1 },
            .group = threads,
        };
        n_stages += 1;
    }
    if (m > 1) {
        const width = readWidth(n, m);
        const threads = @min(n / width, MAX_HADAMARD_THREADS_PER_GROUP);
        stages[n_stages] = .{
            .name = KernelName.print("hadamard_m_{s}_{d}_{d}_{d}", .{ tn, n, m, width }),
            .scale = scale,
            .grid = .{ threads, try gridDim(size / m / width / threads), 1 },
            .group = threads,
        };
        n_stages += 1;
    }
    for (stages[0..n_stages], 0..) |*st, i| {
        if (i > 0 and enc.recorder == null) enc.memoryBarrierBuffers();
        const in = if (i == 0) x else y;
        switch (dt) {
            inline else => |t| {
                const q: ext.DType = comptime switch (t) {
                    .float32 => .float32,
                    .float16 => .float16,
                    .bfloat16 => .bfloat16,
                };
                const b = try stock_contract.bindInOut(q, q, comptime names(@tagName(t)), ctx, enc, .{
                    .unit = .kg_ops_mlx_hadamard,
                    .name = st.name.sliceZ(),
                }, in, y, .{ .in = size, .out = size });
                try enc.setValue(f32, &st.scale, 2);
                try enc.launchThreads(b.v.ticket(), st.grid, .{ st.group, 1, 1 });
            },
        }
    }
}

fn gridDim(v: u64) ext.Error!u32 {
    return std.math.cast(u32, v) orelse ext.Error.InvalidShape;
}

// Stock `hadamard_matrices()` (`mlx/backend/common/hadamard.h:12-80`).
const h12_str =
    "+-++++++++++" ++
    "--+-+-+-+-+-" ++
    "+++-++----++" ++
    "+---+--+-++-" ++
    "+++++-++----" ++
    "+-+---+--+-+" ++
    "++--+++-++--" ++
    "+--++---+--+" ++
    "++----+++-++" ++
    "+--+-++---+-" ++
    "++++----+++-" ++
    "+-+--+-++---";

const h20_str =
    "+----+----++--++-++-" ++
    "-+----+---+++---+-++" ++
    "--+----+---+++-+-+-+" ++
    "---+----+---+++++-+-" ++
    "----+----++--++-++-+" ++
    "-+++++-----+--+++--+" ++
    "+-+++-+---+-+--+++--" ++
    "++-++--+---+-+--+++-" ++
    "+++-+---+---+-+--+++" ++
    "++++-----++--+-+--++" ++
    "--++-+-++-+-----++++" ++
    "---++-+-++-+---+-+++" ++
    "+---++-+-+--+--++-++" ++
    "++---++-+----+-+++-+" ++
    "-++---++-+----+++++-" ++
    "-+--+--++-+----+----" ++
    "+-+-----++-+----+---" ++
    "-+-+-+---+--+----+--" ++
    "--+-+++------+----+-" ++
    "+--+--++------+----+";

const h28_str =
    "+------++----++-+--+-+--++--" ++
    "-+-----+++-----+-+--+-+--++-" ++
    "--+-----+++---+-+-+----+--++" ++
    "---+-----+++---+-+-+-+--+--+" ++
    "----+-----+++---+-+-+++--+--" ++
    "-----+-----++++--+-+--++--+-" ++
    "------++----++-+--+-+--++--+" ++
    "--++++-+-------++--+++-+--+-" ++
    "---++++-+-----+-++--+-+-+--+" ++
    "+---+++--+----++-++--+-+-+--" ++
    "++---++---+----++-++--+-+-+-" ++
    "+++---+----+----++-++--+-+-+" ++
    "++++--------+-+--++-++--+-+-" ++
    "-++++--------+++--++--+--+-+" ++
    "-+-++-++--++--+--------++++-" ++
    "+-+-++--+--++--+--------++++" ++
    "-+-+-++--+--++--+----+---+++" ++
    "+-+-+-++--+--+---+---++---++" ++
    "++-+-+-++--+------+--+++---+" ++
    "-++-+-+-++--+------+-++++---" ++
    "+-++-+---++--+------+-++++--" ++
    "-++--++-+-++-+++----++------" ++
    "+-++--++-+-++-+++-----+-----" ++
    "++-++---+-+-++-+++-----+----" ++
    "-++-++-+-+-+-+--+++-----+---" ++
    "--++-++++-+-+----+++-----+--" ++
    "+--++-+-++-+-+----+++-----+-" ++
    "++--++-+-++-+-+----++------+";

fn parseSigns(comptime s: []const u8) [s.len]bool {
    comptime {
        @setEvalBranchQuota(100_000);
        var out: [s.len]bool = undefined;
        for (s, 0..) |ch, i| {
            out[i] = (ch == '+');
        }
        return out;
    }
}

const h12_signs = parseSigns(h12_str);
const h20_signs = parseSigns(h20_str);
const h28_signs = parseSigns(h28_str);

fn signsForM(m: usize) []const bool {
    return switch (m) {
        1 => &.{},
        12 => &h12_signs,
        20 => &h20_signs,
        28 => &h28_signs,
        else => unreachable,
    };
}

/// Stock `hadamard_n` (`mlx/backend/cpu/hadamard.cpp:15-36`).
fn hadamardN(acc: [*]f32, n: usize, m: usize, scale: f32) void {
    const n_over_2 = n / 2;
    for (0..m) |b| {
        const data_ptr = acc + b * n;
        var h: usize = 1;
        while (h < n) : (h <<= 1) {
            for (0..n_over_2) |i| {
                const k = i & (h - 1);
                const j = ((i - k) << 1) + k;
                const x = data_ptr[j];
                const y = data_ptr[j + h];
                data_ptr[j] = x + y;
                data_ptr[j + h] = x - y;
                if (h == n_over_2) {
                    data_ptr[j] *= scale;
                    data_ptr[j + h] *= scale;
                }
            }
        }
    }
}

/// Stock `hadamard_m` (`mlx/backend/cpu/hadamard.cpp:60-85`).
fn hadamardM(comptime dt: FloatDType, acc: [*]const f32, out_bytes: [*]u8, n: usize, m: usize, scale: f32, signs: []const bool) void {
    for (0..n) |i| {
        var sums: [28]f32 = @splat(0.0);
        for (0..m) |j| {
            for (0..m) |k| {
                const x = acc[i + k * n];
                if (signs[k + j * m]) {
                    sums[j] += x;
                } else {
                    sums[j] -= x;
                }
            }
        }
        for (0..m) |j| {
            const v = sums[j] * scale;
            const idx = i + j * n;
            switch (dt) {
                .float32 => {
                    const out_p: [*]f32 = @ptrCast(@alignCast(out_bytes));
                    out_p[idx] = v;
                },
                .float16 => {
                    const out_p: [*]u16 = @ptrCast(@alignCast(out_bytes));
                    out_p[idx] = @bitCast(@as(f16, @floatCast(v)));
                },
                .bfloat16 => {
                    const out_p: [*]u16 = @ptrCast(@alignCast(out_bytes));
                    out_p[idx] = ext.types.f32ToBf16(v);
                },
            }
        }
    }
}

/// Stock `Hadamard::eval_cpu` (`mlx/backend/cpu/hadamard.cpp:96-166`): always accumulates in f32
/// before converting each output element back to `dt` (`float32`/`float16`/`bfloat16`).
pub fn evalCpu(
    dt: FloatDType,
    plan: Plan,
    total_elems: u64,
    width: usize,
    scale: f32,
    in_bytes: [*]const u8,
    out_bytes: [*]u8,
) ext.Error!void {
    const n: usize = @as(usize, plan.n1) * @as(usize, plan.n2);
    const m: usize = plan.m;
    const signs = signsForM(m);
    const total: usize = std.math.cast(usize, total_elems) orelse return ext.Error.InvalidShape;

    switch (dt) {
        .float32 => {
            const src: [*]const f32 = @ptrCast(@alignCast(in_bytes));
            const dst: [*]f32 = @ptrCast(@alignCast(out_bytes));
            @memcpy(dst[0..total], src[0..total]);
            var offset: usize = 0;
            while (offset < total) : (offset += width) {
                const row = dst + offset;
                hadamardN(row, n, m, if (m > 1) 1.0 else scale);
                if (m > 1) {
                    hadamardM(.float32, row, @ptrCast(row), n, m, scale, signs);
                }
            }
        },
        .float16, .bfloat16 => {
            const scratch = std.heap.c_allocator.alloc(f32, width) catch return ext.Error.OutOfMemory;
            defer std.heap.c_allocator.free(scratch);
            const src: [*]const u16 = @ptrCast(@alignCast(in_bytes));
            const dst: [*]u16 = @ptrCast(@alignCast(out_bytes));
            var offset: usize = 0;
            while (offset < total) : (offset += width) {
                for (0..width) |i| {
                    scratch[i] = if (dt == .float16)
                        @floatCast(@as(f16, @bitCast(src[offset + i])))
                    else
                        ext.types.bf16ToF32(src[offset + i]);
                }
                hadamardN(scratch.ptr, n, m, if (m > 1) 1.0 else scale);
                if (m > 1) {
                    if (dt == .float16) {
                        hadamardM(.float16, scratch.ptr, @ptrCast(dst + offset), n, m, scale, signs);
                    } else {
                        hadamardM(.bfloat16, scratch.ptr, @ptrCast(dst + offset), n, m, scale, signs);
                    }
                } else {
                    for (0..width) |i| {
                        dst[offset + i] = if (dt == .float16)
                            @bitCast(@as(f16, @floatCast(scratch[i])))
                        else
                            ext.types.f32ToBf16(scratch[i]);
                    }
                }
            }
        },
    }
}
