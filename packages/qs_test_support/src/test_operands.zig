// SPDX-License-Identifier: Apache-2.0
//! Single test-only owner for GPU kernel test operands, seeding, layouts, and checks (`qs_test_support.test_operands`).
//!
//! Built ONLY into test artifacts (`qs-test-support-test`, `quicksilver-gpu-test`);
//! never imported by `src/root.zig` or served builds.
//!
//! Design invariants (PD1–PD3):
//! - PD1: Default operands have padded outer strides (distinct per dim), non-zero 16B-aligned
//!   byte offsets, finite sentinel input pads, `0xA5` output/scratch pads, seeded non-uniform
//!   SplitMix values (distinct per role, full mantissa & mixed exponents), non-identity /
//!   non-ramp index maps, non-zero scalar offsets, and named dims (`>= 2`, pairwise distinct)
//!   unless overridden with a typed exception tag. Contracted ops derive layout caps directly
//!   from `op_contract`.
//! - PD2: Every `output` and `inout` operand must be checked in full against a host reference
//!   (`expectEqual`, `expectUlp`, `expectNear`), which also checks all pads intact.
//!   `expectSameAs` (self-parity/determinism) does not mark an operand as checked.
//!   `try case.finish()` fails on any unchecked output/inout or corrupted pad, and frees the
//!   allocation token created by `Case.init` so omitting `finish()` triggers a leak error.
//! - PD3: Owns the deterministic SplitMix64 generator (`Rng`, `Dist`) and raw operand builders,
//!   keeping pinned `#16` golden values byte-identical.

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const op_contract = @import("op_contract");

pub const MAX_DIMS: usize = op_contract.MAX_DIMS;
pub const OUTPUT_PAD_BYTE: u8 = 0xA5;

// ── PD3: Deterministic SplitMix64 RNG & operand builders ───────────────────────────────────

pub const Dist = enum {
    normal,
    wide,

    pub fn tag(self: Dist) []const u8 {
        return switch (self) {
            .normal => "norm",
            .wide => "wide",
        };
    }
};

pub const Rng = struct {
    s: u64,

    pub fn init(seed: u64) Rng {
        return .{ .s = if (seed == 0) 0x9E37_79B9_7F4A_7C15 else seed };
    }

    pub fn nextU64(self: *Rng) u64 {
        self.s +%= 0x9E37_79B9_7F4A_7C15;
        var z = self.s;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    pub fn nextUnitF32(self: *Rng) f32 {
        const bits = self.nextU64() >> 40; // 24-bit mantissa
        const u: f32 = @as(f32, @floatFromInt(bits)) / @as(f32, @floatFromInt(@as(u32, 1) << 24));
        return u * 2.0 - 1.0;
    }

    /// Deterministic float matching `llm-test-infra#16` (`470993c`): Irwin-Hall normal or wide [1e-4..1e2].
    pub fn nextF32(self: *Rng, dist: Dist) f32 {
        return switch (dist) {
            .normal => (self.nextUnitF32() + self.nextUnitF32() + self.nextUnitF32()) * 0.85,
            .wide => blk: {
                const exp_pick: u32 = @intCast(self.nextU64() % 7);
                const scales = [_]f32{ 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0 };
                break :blk self.nextUnitF32() * scales[exp_pick];
            },
        };
    }

    /// Default PD1 seeded float: full 24-bit mantissa + mixed exponents in [0.125..4.0] so sums
    /// are non-exact in f32 and avoid 0.25-grid exact-sum traps (cause X).
    pub fn nextSeededF32(self: *Rng) f32 {
        const scales = [_]f32{ 0.125, 0.375, 0.75, 1.5, 3.0 };
        const scale = scales[@intCast(self.nextU64() % scales.len)];
        const u = self.nextUnitF32();
        // Keep away from exact 0 and powers-of-two grid points.
        const sign: f32 = if (u < 0.0) -1.0 else 1.0;
        return (u + sign * 0.17319) * scale;
    }

    /// Order-sensitive float (cause X): magnitudes ~2^10 apart (`~1024` vs `~1..2`), matching
    /// the `#759` `[1024, 2, 2, 2]` accumulation-order trap pattern.
    pub fn nextOrderSensitiveF32(self: *Rng, idx: usize) f32 {
        const u = self.nextUnitF32();
        if ((idx & 3) == 0) {
            const sign: f32 = if ((self.nextU64() & 1) == 0) 1.0 else -1.0;
            return sign * (1024.0 + @abs(u) * 32.0);
        }
        const sign: f32 = if (u < 0.0) -1.0 else 1.0;
        return sign * (1.25 + @abs(u) * 1.5);
    }
};

pub fn numElems(shape: []const i32) usize {
    var n: usize = 1;
    for (shape) |d| {
        std.debug.assert(d > 0);
        n *= @intCast(d);
    }
    return n;
}

pub const OwnedTensor = struct {
    buf: qs.Buffer,
    tensor: qs.Tensor,

    pub fn deinit(self: *OwnedTensor) void {
        self.buf.deinit();
        self.* = undefined;
    }

    pub fn byteLen(self: OwnedTensor) usize {
        return self.tensor.nbytes();
    }

    pub fn bytes(self: OwnedTensor) []const u8 {
        const n = self.tensor.nbytes();
        if (n == 0) return &.{};
        return self.buf.sliceAs(u8, n).?;
    }

    pub fn bytesMut(self: OwnedTensor) []u8 {
        const n = self.tensor.nbytes();
        if (n == 0) return &.{};
        return self.buf.sliceAs(u8, n).?;
    }
};

/// An input operand of dtype `dt` (float16, bfloat16 or float32) holding `vals`.
pub fn inputValues(case: *Case, name: []const u8, dt: qs.DType, shape: []const i32, vals: []const f32) !*Operand {
    if (dt == .float32) return case.input(name, dt, shape, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = vals } });
    const bits = try floatBits(dt, vals);
    defer std.testing.allocator.free(bits);
    return case.input(name, dt, shape, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = bits } });
}

/// Checks that `op` holds exactly `want`, rounded to `dt`. -0 equals 0.
pub fn expectValues(op: *Operand, dt: qs.DType, want: []const f32) !void {
    const zero = try std.testing.allocator.alloc(f32, want.len);
    defer std.testing.allocator.free(zero);
    @memset(zero, 0);
    if (dt == .float32) return op.expectF32Floors(want, zero, 0);
    const bits = try floatBits(dt, want);
    defer std.testing.allocator.free(bits);
    return if (dt == .float16) op.expectF16Floors(bits, zero, 0) else op.expectBf16Floors(bits, zero, 0);
}

fn floatBits(dt: qs.DType, vals: []const f32) ![]u16 {
    const out = try std.testing.allocator.alloc(u16, vals.len);
    for (out, vals) |*o, v| o.* = if (dt == .float16) @bitCast(@as(f16, @floatCast(v))) else qs.f32ToBf16(v);
    return out;
}

/// A packed `mlx_array` with the given values, for tests whose expected result is written out by hand.
/// complex64 takes two floats per element.
pub fn mlxValues(vals: []const f32, shape: []const c_int, dt: quickmlx.mlx.mlx_dtype) quickmlx.mlx.mlx_array {
    std.debug.assert(dt == .float32 or dt == .complex64);
    return quickmlx.mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), dt);
}

/// `mlxValues` for float64, which only CPU streams compute.
pub fn mlxValuesF64(vals: []const f64, shape: []const c_int) quickmlx.mlx.mlx_array {
    return quickmlx.mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .float64);
}

/// A packed `mlx_array` with the given elements of any dtype. An empty shape gives a 0-D array.
pub fn mlxElements(comptime T: type, vals: []const T, shape: []const c_int, dt: quickmlx.mlx.mlx_dtype) quickmlx.mlx.mlx_array {
    return quickmlx.mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), dt);
}

pub fn allocOut(ctx: *qs.Context, shape: []const i32, dt: qs.DType) !OwnedTensor {
    const n = numElems(shape);
    const nbytes = @max(@as(usize, 16), n * dt.byteSize());
    var buf = try ctx.allocBuffer(nbytes);
    errdefer buf.deinit();
    const t = try buf.asTensor(shape, dt);
    return .{ .buf = buf, .tensor = t };
}

/// Metadata-only contiguous tensor (null buffer/ptr) for headless CPU unit tests
/// (e.g. variant-name / dispatch-key hashing) without raw `Tensor.initContiguous` calls.
pub fn metadataTensor(shape: []const i32, dt: qs.DType) !qs.Tensor {
    return qs.Tensor.initContiguous(null, 0, null, shape, dt);
}

pub fn allocZeroOut(ctx: *qs.Context, shape: []const i32, dt: qs.DType) !OwnedTensor {
    var ot = try allocOut(ctx, shape, dt);
    @memset(ot.bytesMut(), 0);
    return ot;
}

/// Allocate a Step scratch arena for harness-driven tests (`TO-1` single owner).
pub fn allocArena(ctx: *qs.Context, bytes: usize) !qs.Arena {
    return ctx.createArena(bytes);
}

pub fn fillBf16(dst: []u16, seed: u64, dist: Dist) void {
    var rng = Rng.init(seed);
    for (dst) |*v| v.* = qs.f32ToBf16(rng.nextF32(dist));
}

pub fn makeBf16(ctx: *qs.Context, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .bfloat16);
    fillBf16(ot.tensor.hostSlice(u16).?, seed, dist);
    return ot;
}

pub fn fillF32(dst: []f32, seed: u64, dist: Dist) void {
    var rng = Rng.init(seed);
    for (dst) |*v| v.* = rng.nextF32(dist);
}

pub fn makeF32(ctx: *qs.Context, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .float32);
    fillF32(ot.tensor.hostSlice(f32).?, seed, dist);
    return ot;
}

/// Pinned CPU-deterministic golden values from `davidtai/llm-test-infra#16@470993c`'s generator
/// (seed `0xE010011`; 16 wide samples cover all 7 scale buckets 1e-4..1e2).
pub const GOLDEN_SEED: u64 = 0xE01_0011;
pub const GOLDEN_SEED0_FIRST_NORM_BITS: u32 = 0xbdf7bce4;
pub const GOLDEN_NORM_F32_BITS = [_]u32{
    0xbf2c87ab, 0x3e535adc, 0x3c94dfe0, 0xbe8e3862,
    0xbe301d47, 0x3fa2a0e0, 0xbeb5ab8d, 0x3e939aa5,
};
pub const GOLDEN_NORM_BF16 = [_]u16{
    0xbf2d, 0x3e53, 0x3c95, 0xbe8e,
    0xbe30, 0x3fa3, 0xbeb6, 0x3e94,
};
pub const GOLDEN_WIDE_F32_BITS = [_]u32{
    0x40f5a322, 0xb92432b9, 0x4019702d, 0xb840bc9f,
    0xc00eb174, 0x3b106b8f, 0xbdbdc900, 0x3ee203dc,
    0x3f553fb6, 0x38000021, 0xbda2660a, 0x38bf830a,
    0x3e9e4af8, 0x42aebf47, 0x4242073e, 0x3ef69da8,
};
pub const GOLDEN_WIDE_BF16 = [_]u16{
    0x40f6, 0xb924, 0x4019, 0xb841,
    0xc00f, 0x3b10, 0xbdbe, 0x3ee2,
    0x3f55, 0x3800, 0xbda2, 0x38c0,
    0x3e9e, 0x42af, 0x4242, 0x3ef7,
};

pub fn makePositiveScaleF32(ctx: *qs.Context, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .float32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(f32).?;
    for (dst) |*v| {
        const mag = @abs(rng.nextF32(dist));
        v.* = @max(mag * 0.05, 1e-4);
    }
    return ot;
}

pub fn makeInt8(ctx: *qs.Context, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .int8);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(i8).?;
    for (dst) |*v| {
        const r: i32 = @intCast(rng.nextU64() % 255);
        v.* = @intCast(r - 127);
    }
    return ot;
}

pub fn makeU8(ctx: *qs.Context, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .uint8);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u8).?;
    for (dst) |*v| v.* = @truncate(rng.nextU64());
    return ot;
}

pub fn makeU64(ctx: *qs.Context, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .uint64);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u64).?;
    for (dst) |*v| v.* = rng.nextU64();
    return ot;
}

pub fn makeU32(ctx: *qs.Context, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .uint32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u32).?;
    for (dst) |*v| v.* = @truncate(rng.nextU64());
    return ot;
}

pub fn makeU32Mod(ctx: *qs.Context, shape: []const i32, mod: u32, seed: u64) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .uint32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u32).?;
    for (dst) |*v| v.* = @intCast(rng.nextU64() % mod);
    return ot;
}

pub fn makeI32Mod(ctx: *qs.Context, shape: []const i32, mod: u32, seed: u64) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .int32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(i32).?;
    for (dst) |*v| v.* = @intCast(rng.nextU64() % mod);
    return ot;
}

pub fn makeI32Slice(ctx: *qs.Context, shape: []const i32, vals: []const i32) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .int32);
    const dst = ot.tensor.hostSlice(i32).?;
    std.debug.assert(dst.len == vals.len);
    @memcpy(dst, vals);
    return ot;
}

pub fn makeF32Slice(ctx: *qs.Context, shape: []const i32, vals: []const f32) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .float32);
    const dst = ot.tensor.hostSlice(f32).?;
    std.debug.assert(dst.len == vals.len);
    @memcpy(dst, vals);
    return ot;
}

pub fn makeU32Slice(ctx: *qs.Context, shape: []const i32, vals: []const u32) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .uint32);
    const dst = ot.tensor.hostSlice(u32).?;
    std.debug.assert(dst.len == vals.len);
    @memcpy(dst, vals);
    return ot;
}

/// Fill `dst` with seeded `i32` positions in `[lo, hi)`. When `dst.len >= 2` and `hi - lo >= 2`,
/// guarantees the sequence is neither constant nor a step-1 ramp (`dst[i] == dst[0] + i`).
pub fn fillI32Positions(dst: []i32, lo: i32, hi: i32, seed: u64) Error!void {
    if (hi <= lo) return Error.InvalidRange;
    const span: u64 = @intCast(@as(i64, hi) - @as(i64, lo));
    var rng = Rng.init(seed);
    for (dst) |*v| {
        v.* = @intCast(@as(i64, lo) + @as(i64, @intCast(rng.nextU64() % span)));
    }
    if (dst.len >= 2 and span >= 2) {
        var all_same = true;
        var is_ramp = true;
        for (dst, 0..) |v, i| {
            if (v != dst[0]) all_same = false;
            if (@as(i64, v) != @as(i64, dst[0]) + @as(i64, @intCast(i))) is_ramp = false;
        }
        if (all_same or is_ramp) {
            const alt: i64 = @as(i64, lo) + @mod((@as(i64, dst[0]) - @as(i64, lo) + @as(i64, @intCast(span - 1))), @as(i64, @intCast(span)));
            dst[1] = @intCast(alt);
        }
    }
}

pub fn makeI32Positions(ctx: *qs.Context, len: i32, lo: i32, hi: i32, seed: u64) !OwnedTensor {
    if (len <= 0) return Error.InvalidShape;
    var ot = try allocOut(ctx, &.{len}, .int32);
    errdefer ot.deinit();
    try fillI32Positions(ot.tensor.hostSlice(i32).?, lo, hi, seed);
    return ot;
}

/// Fill `dst` with seeded unique `i32` values in `[lo, hi)` (no duplicates; safe for scatter/slot
/// maps without write races). When `dst.len >= 2`, guarantees the sequence is not a step-1 ramp.
pub fn fillI32UniqueRange(dst: []i32, lo: i32, hi: i32, seed: u64) Error!void {
    if (hi <= lo) return Error.InvalidRange;
    const span: u64 = @intCast(@as(i64, hi) - @as(i64, lo));
    if (span < dst.len) return Error.InvalidRange;
    var rng = Rng.init(seed);
    for (dst, 0..) |*v, i| {
        var cand: i32 = undefined;
        while (true) {
            cand = @intCast(@as(i64, lo) + @as(i64, @intCast(rng.nextU64() % span)));
            var dup = false;
            for (dst[0..i]) |prev| {
                if (prev == cand) {
                    dup = true;
                    break;
                }
            }
            if (!dup) break;
        }
        v.* = cand;
    }
    if (dst.len >= 2) {
        var is_ramp = true;
        for (dst, 0..) |v, i| {
            if (@as(i64, v) != @as(i64, dst[0]) + @as(i64, @intCast(i))) {
                is_ramp = false;
                break;
            }
        }
        if (is_ramp) {
            const tmp = dst[0];
            dst[0] = dst[1];
            dst[1] = tmp;
        }
    }
}

pub fn makeI32UniqueRange(ctx: *qs.Context, len: i32, lo: i32, hi: i32, seed: u64) !OwnedTensor {
    if (len <= 0) return Error.InvalidShape;
    var ot = try allocOut(ctx, &.{len}, .int32);
    errdefer ot.deinit();
    try fillI32UniqueRange(ot.tensor.hostSlice(i32).?, lo, hi, seed);
    return ot;
}

/// Fill `dst` with seeded varied `f32` values uniformly distributed in `[lo, hi)`.
pub fn fillF32Range(dst: []f32, lo: f32, hi: f32, seed: u64) Error!void {
    if (!(hi > lo)) return Error.InvalidRange;
    var rng = Rng.init(seed);
    const width = hi - lo;
    for (dst) |*v| {
        const u: f32 = @as(f32, @floatFromInt(rng.nextU64() >> 40)) * (1.0 / 16777216.0);
        v.* = lo + u * width;
    }
}

pub fn makeF32Range(ctx: *qs.Context, shape: []const i32, lo: f32, hi: f32, seed: u64) !OwnedTensor {
    var ot = try allocOut(ctx, shape, .float32);
    errdefer ot.deinit();
    try fillF32Range(ot.tensor.hostSlice(f32).?, lo, hi, seed);
    return ot;
}

// ── PD1 / PD2: Case, named dims, padded layouts, sentinels, and full-output checks ─────────

pub const Error = error{
    DimTooSmall,
    DuplicateDimValue,
    StaleDimException,
    InvalidShape,
    InvalidRange,
    InvalidOffset,
    LiteralLengthMismatch,
    UnsupportedDType,
    BufferAllocFailed,
    MlxUnavailable,
    MlxCreateFailed,
    UncheckedOutput,
    PadCorrupted,
    LengthMismatch,
    ValueMismatch,
    AlreadyFinished,
    OutOfMemory,
};

pub const CaseOpts = struct {
    /// Explicit literal seed per test so renaming a test never changes its input bytes.
    seed: u64,
};

pub fn DimsAllowFor(comptime Spec: type) type {
    const Field = std.meta.FieldEnum(Spec);
    return struct {
        /// Dim fields explicitly allowed to equal 1 (e.g. `.one = &.{.SQ}` for decode).
        one: []const Field = &.{},
        /// Pairs of dim fields explicitly allowed to have equal values (e.g. `.equal = &.{.{ .HQ, .HKV }}`).
        equal: []const [2]Field = &.{},
    };
}

/// Layout specification for test operands.
/// Contract-backed layouts can ONLY be constructed via `LayoutSpec.fromContract(contract, arg, route)`;
/// hand-written raw layout overrides are rejected at compile time (sealed `_seal` field).
pub const LayoutSpec = struct {
    const Seal = opaque {};
    const seal_sentinel: u8 = 0x5A;
    const Kind = union(enum) {
        default_inner_unit,
        contract: op_contract.Layout,
        packed_no_contract,
    };

    _kind: Kind,
    _seal: *const Seal,

    /// Default for ops without a contract: padded outer strides (distinct per dim), inner stride 1,
    /// and a non-zero 16-byte-aligned byte offset.
    pub const default_inner_unit: LayoutSpec = .{
        ._kind = .default_inner_unit,
        ._seal = @ptrCast(&seal_sentinel),
    };

    /// Explicit exception for unmigrated ops that refuse padded views (packed strides, non-zero offset).
    pub const packed_no_contract: LayoutSpec = .{
        ._kind = .packed_no_contract,
        ._seal = @ptrCast(&seal_sentinel),
    };

    /// Derive layout capability directly from an `op_contract.OpContract`.
    pub fn fromContract(
        comptime contract: anytype,
        comptime arg: @TypeOf(contract).ArgType,
        route: @TypeOf(contract).RouteType,
    ) LayoutSpec {
        return .{
            ._kind = .{ .contract = contract.args.get(arg).layout.get(route) },
            ._seal = @ptrCast(&seal_sentinel),
        };
    }
};

pub const ValueSet = union(enum) {
    /// Default PD1 SplitMix values (full mantissa + mixed exponents, non-exact f32 sums).
    seeded,
    /// qwen4 `Dist` distribution (`.normal` or `.wide`).
    dist: Dist,
    /// Accumulation-order-sensitive values (~2^10 magnitude spread, cause X).
    order_sensitive,
    /// Explicit literal edge-case values.
    literal_bool: []const bool,
    literal_u8: []const u8,
    literal_i8: []const i8,
    literal_i16: []const i16,
    literal_u16: []const u16,
    literal_f16: []const f16,
    literal_u32: []const u32,
    literal_i32: []const i32,
    literal_i64: []const i64,
    literal_u64: []const u64,
    literal_f32: []const f32,
};

pub const InputOpts = struct {
    layout: LayoutSpec = .default_inner_unit,
    set: ValueSet = .seeded,
    /// Optional element-alignment requirement for outer strides on `.inner_unit` layouts (e.g. `4` for `bfloat4`).
    stride_align: u32 = 1,
    /// `mlxInput` only: back the array with an allocating copy, so GPU writes into it are allowed.
    /// Set it on an in-place destination: host-created bytes of up to 4 KiB live in the shared
    /// constant ring, which takes no GPU writes (#875).
    gpu_writable: bool = false,
};

pub const OutputOpts = struct {
    layout: LayoutSpec = .default_inner_unit,
    /// Optional element-alignment requirement for outer strides on `.inner_unit` layouts.
    stride_align: u32 = 1,
};

pub const IndexMapSpec = union(enum) {
    seeded,
    literal: []const i32,
};

pub const IndicesOpts = struct {
    lo: i32 = 0,
    hi: i32,
    /// If true and length >= 2, injects at least one `-1` negative sentinel entry.
    negative: bool = false,
    layout: LayoutSpec = .default_inner_unit,
    map: IndexMapSpec = .seeded,
};

pub const OperandKind = enum {
    input,
    inout,
    output,
    scratch,
    mlx_input,
};

pub const ComputedLayout = struct {
    ndim: u8,
    shape: [MAX_DIMS]i32,
    strides: [MAX_DIMS]i64,
    byte_offset: usize,
    total_bytes: usize,
    elem_bytes: usize,
    logical_elems: usize,
    layout_class: op_contract.Layout,

    pub fn argFacts(self: ComputedLayout, dt: qs.DType) op_contract.ArgFacts {
        return .{
            .dtype = dt,
            .ndim = self.ndim,
            .shape = self.shape,
            .strides = self.strides,
            .buffer_id = 1,
            .byte_offset = self.byte_offset,
        };
    }
};

fn mixRoleSeed(base_seed: u64, name: []const u8, ordinal: usize) u64 {
    var h: u64 = base_seed ^ (@as(u64, @intCast(ordinal + 1)) *% 0x9E37_79B9_7F4A_7C15);
    for (name) |b| {
        h ^= @as(u64, b);
        h *%= 0x1000_0000_01B3;
    }
    var r = Rng.init(h);
    return r.nextU64();
}

/// Pure CPU layout planner used by both GPU `Case` and headless self-tests.
pub fn computeLayout(shape: []const i32, dt: qs.DType, spec: LayoutSpec, seed: u64) Error!ComputedLayout {
    return computeLayoutAligned(shape, dt, spec, seed, 1);
}

pub fn computeLayoutAligned(
    shape: []const i32,
    dt: qs.DType,
    spec: LayoutSpec,
    seed: u64,
    stride_align: u32,
) Error!ComputedLayout {
    if (shape.len > MAX_DIMS or stride_align == 0) return Error.InvalidShape;
    const elem_bytes = dt.byteSize();
    if (elem_bytes == 0) return Error.UnsupportedDType;

    var logical: usize = 1;
    var shape_arr: [MAX_DIMS]i32 = @splat(0);
    for (shape, 0..) |d, i| {
        if (d <= 0) return Error.InvalidShape;
        shape_arr[i] = d;
        logical *= @intCast(d);
    }

    var rng = Rng.init(seed ^ 0x51A7_E001);
    // Always non-zero and 16-byte aligned (16, 32, 48, or 64 bytes).
    const align_granule: usize = @max(@as(usize, 16), elem_bytes);
    const byte_offset: usize = (1 + @as(usize, @intCast(rng.nextU64() % 4))) * align_granule;

    if (spec._seal != @as(*const LayoutSpec.Seal, @ptrCast(&LayoutSpec.seal_sentinel))) {
        return Error.InvalidShape;
    }
    const target_class: op_contract.Layout = switch (spec._kind) {
        .default_inner_unit => .inner_unit,
        .packed_no_contract => .row_contiguous,
        .contract => |c| c,
    };

    var strides: [MAX_DIMS]i64 = @splat(0);
    if (shape.len > 0) {
        const last = shape.len - 1;
        switch (target_class) {
            .row_contiguous => {
                var acc: i64 = 1;
                var d: usize = shape.len;
                while (d > 0) {
                    d -= 1;
                    strides[d] = acc;
                    acc *= @as(i64, shape[d]);
                }
            },
            .inner_unit => {
                strides[last] = 1;
                const align_step: i64 = @intCast(stride_align);
                var used_pads: [MAX_DIMS]i64 = @splat(0);
                var used_count: usize = 0;
                var d: usize = last;
                while (d > 0) {
                    d -= 1;
                    const packed_stride = strides[d + 1] * @as(i64, shape[d + 1]);
                    const rem = @mod(packed_stride, align_step);
                    const base_aligned = if (rem == 0) packed_stride else packed_stride + (align_step - rem);
                    var pad_steps: i64 = 1 + @as(i64, @intCast(rng.nextU64() % 5));
                    // Ensure distinct pad per dimension.
                    while (true) {
                        var dup = false;
                        for (used_pads[0..used_count]) |prev| {
                            if (prev == pad_steps) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) break;
                        pad_steps += 1;
                    }
                    used_pads[used_count] = pad_steps;
                    used_count += 1;
                    strides[d] = base_aligned + pad_steps * align_step;
                }
            },
            .strided => {
                strides[last] = 2 + @as(i64, @intCast(rng.nextU64() % 2)); // 2 or 3
                var used_pads: [MAX_DIMS]i64 = @splat(0);
                var used_count: usize = 0;
                var d: usize = last;
                while (d > 0) {
                    d -= 1;
                    const tight_stride = strides[d + 1] * @as(i64, shape[d + 1]);
                    var pad: i64 = 1 + @as(i64, @intCast(rng.nextU64() % 5));
                    while (true) {
                        var dup = false;
                        for (used_pads[0..used_count]) |prev| {
                            if (prev == pad) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) break;
                        pad += 1;
                    }
                    used_pads[used_count] = pad;
                    used_count += 1;
                    strides[d] = tight_stride + pad;
                }
            },
        }
    }

    var max_elem_off: usize = 0;
    for (0..shape.len) |d| {
        const span: usize = @intCast(shape[d] - 1);
        max_elem_off += span * @as(usize, @intCast(strides[d]));
    }
    const trailing_pad: usize = 64;
    const raw_total = byte_offset + (max_elem_off + 1) * elem_bytes + trailing_pad;
    const total_bytes = std.mem.alignForward(usize, raw_total, align_granule);

    // Report actual layout class as `op_contract.layoutOf` sees it.
    const actual_class: op_contract.Layout = if (shape.len == 0)
        .row_contiguous
    else if (shape.len == 1 and target_class == .inner_unit)
        .row_contiguous
    else
        target_class;

    return .{
        .ndim = @intCast(shape.len),
        .shape = shape_arr,
        .strides = strides,
        .byte_offset = byte_offset,
        .total_bytes = total_bytes,
        .elem_bytes = elem_bytes,
        .logical_elems = logical,
        .layout_class = actual_class,
    };
}

fn fillInputSentinel(raw: []u8, dt: qs.DType) void {
    // Fill all raw bytes with 0xA5 first (covers leading/trailing unaligned bytes), then write
    // aligned finite sentinel elements across the element grid.
    @memset(raw, OUTPUT_PAD_BYTE);
    const eb = dt.byteSize();
    const count = raw.len / eb;
    switch (dt) {
        .float32 => {
            const s: []f32 = @alignCast(std.mem.bytesAsSlice(f32, raw[0 .. count * 4]));
            @memset(s, 10000.0);
        },
        .bfloat16 => {
            const s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw[0 .. count * 2]));
            @memset(s, qs.f32ToBf16(10000.0));
        },
        .float16 => {
            const s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw[0 .. count * 2]));
            @memset(s, 0x70E2); // 9992.0 (large finite fp16)
        },
        .uint8, .int8 => @memset(raw[0..count], 0x5A),
        .uint16, .int16 => {
            const s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw[0 .. count * 2]));
            @memset(s, 0x5A5A);
        },
        .uint32, .int32 => {
            const s: []u32 = @alignCast(std.mem.bytesAsSlice(u32, raw[0 .. count * 4]));
            @memset(s, 0x5A5A_5A5A);
        },
        .uint64, .int64 => {
            const s: []u64 = @alignCast(std.mem.bytesAsSlice(u64, raw[0 .. count * 8]));
            @memset(s, 0x5A5A_5A5A_5A5A_5A5A);
        },
        .bool_ => @memset(raw[0..count], 1),
    }
}

fn toMlxDType(dt: qs.DType) Error!quickmlx.mlx.mlx_dtype {
    return switch (dt) {
        .bool_ => .bool_,
        .uint8 => .uint8,
        .uint16 => .uint16,
        .uint32 => .uint32,
        .uint64 => .uint64,
        .int8 => .int8,
        .int16 => .int16,
        .int32 => .int32,
        .int64 => .int64,
        .float16 => .float16,
        .float32 => .float32,
        .bfloat16 => .bfloat16,
    };
}

fn bf16OrderedInt(bits: u16) i32 {
    const sign_mask: u16 = 0x8000;
    if ((bits & sign_mask) != 0) {
        return -@as(i32, @intCast(bits & 0x7FFF));
    }
    return @intCast(bits);
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    if ((a & 0x7FFF) > 0x7F80 or (b & 0x7FFF) > 0x7F80) return std.math.maxInt(u32);
    if (a == b) return 0;
    const da = bf16OrderedInt(a);
    const db = bf16OrderedInt(b);
    return @intCast(@abs(da - db));
}

fn f32OrderedInt(x: f32) i64 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x8000_0000) != 0) {
        return -@as(i64, @intCast(bits & 0x7FFF_FFFF));
    }
    return @intCast(bits);
}

fn f32UlpDiff(a: f32, b: f32) u32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.maxInt(u32);
    if (a == b) return 0;
    const d = @abs(f32OrderedInt(a) - f32OrderedInt(b));
    return if (d > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(d);
}

// ── Tight analytical BF16 floor helpers (shared with SDPA & attention tests) ─────────────

/// 1 ULP of BF16 is 2^-7 relative; 2 ULP is 2^-6.
pub const BF16_1ULP_REL: f32 = 1.0 / 128.0;
pub const BF16_2ULP_REL: f32 = 2.0 / 128.0;
/// 1 ULP of FP16 is 2^-10 relative; 2 ULP is 2^-9.
pub const F16_1ULP_REL: f32 = 1.0 / 1024.0;
pub const F16_2ULP_REL: f32 = 2.0 / 1024.0;
/// FP32 unit roundoff u = 2^-24.
pub const FP32_U: f64 = 1.0 / 16777216.0;

/// Higham's gamma_n = n*u / (1 - n*u) for n FP32 additions, u = 2^-24.
pub fn fp32Gamma(n: usize) f32 {
    if (n < 2) return 0;
    const m: f64 = @floatFromInt(n);
    const gamma = (m * FP32_U) / (1.0 - m * FP32_U);
    return @floatCast(gamma);
}

/// Analytical additive floor for one dense/paged attention output element.
pub fn attentionWeightsFloor(
    nk: usize,
    d: usize,
    scale: f32,
    dot_sum_max: f64,
    sum_abs_v: f64,
    softcap: f32,
    max_abs_v: f64,
    bf16_weights: bool,
) f32 {
    const log2e: f64 = 1.4426950408889634;
    const dot_err: f64 = 2.0 * @as(f64, fp32Gamma(d)) * @as(f64, scale) * dot_sum_max;
    const score_err: f64 = log2e * (dot_err + (if (softcap > 0) 64.0 * FP32_U * @as(f64, softcap) else 0));
    const score_mag: f64 = log2e * @as(f64, scale) * dot_sum_max;
    const w_err: f64 = score_err + 4.0 * FP32_U * score_mag + 16.0 * FP32_U + 2.0 * @as(f64, fp32Gamma(nk));
    const p_round: f64 = if (bf16_weights) (1.0 / 256.0) * max_abs_v else 0.0;
    return @floatCast(w_err * sum_abs_v + p_round);
}

/// Analytical additive floor for one dense-attention output element `(bi, hi, si, dd)` with optional softcap.
pub fn denseAttentionFloorWithSoftcap(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    hq: usize,
    hkv: usize,
    sq: usize,
    sk: usize,
    d: usize,
    scale: f32,
    causal: bool,
    causal_offset: usize,
    window: usize,
    softcap: f32,
    bi: usize,
    hi: usize,
    si: usize,
    dd: usize,
    bf16_weights: bool,
) f32 {
    const gqa = hq / hkv;
    const kv_h = hi / gqa;
    const q_off = ((bi * hq + hi) * sq + si) * d;
    const max_k: usize = if (causal) @min(sk, causal_offset + si + 1) else sk;
    const min_k: usize = if (window > 0 and max_k > window) max_k - window else 0;
    var dot_sum_max: f64 = 0;
    var sum_abs_v: f64 = 0;
    var max_abs_v: f64 = 0;
    var nk: usize = 0;
    for (min_k..max_k) |ki| {
        const kv_off = ((bi * hkv + kv_h) * sk + ki) * d;
        var dot_abs: f64 = 0;
        for (0..d) |j| dot_abs += @abs(@as(f64, qs.bf16ToF32(q[q_off + j])) * qs.bf16ToF32(k[kv_off + j]));
        if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
        const av = @abs(@as(f64, qs.bf16ToF32(v[kv_off + dd])));
        sum_abs_v += av;
        if (av > max_abs_v) max_abs_v = av;
        nk += 1;
    }
    return attentionWeightsFloor(nk, d, scale, dot_sum_max, sum_abs_v, softcap, max_abs_v, bf16_weights);
}

/// Analytical additive floor for one dense-attention output element `(bi, hi, si, dd)` (softcap = 0).
pub fn denseAttentionFloor(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    hq: usize,
    hkv: usize,
    sq: usize,
    sk: usize,
    d: usize,
    scale: f32,
    causal: bool,
    causal_offset: usize,
    window: usize,
    bi: usize,
    hi: usize,
    si: usize,
    dd: usize,
    bf16_weights: bool,
) f32 {
    return denseAttentionFloorWithSoftcap(q, k, v, hq, hkv, sq, sk, d, scale, causal, causal_offset, window, 0.0, bi, hi, si, dd, bf16_weights);
}

/// Higham cancellation floor `γ_k · Σ|a_i · b_i|` for an FP32 dot product of length `k`.
pub fn dotFloor(k: usize, abs_dot_sum: f64) f32 {
    return @floatCast(@as(f64, fp32Gamma(k)) * abs_dot_sum);
}

/// Analytical FP32 forward-error floor for RMSNorm `y = x * rsqrt(mean(x^2) + eps) * w`
/// over row width `H`: `(0.5 * γ_H + 10u) · |ref_val|`.
pub fn rmsNormFloor(H: usize, ref_val: f64) f32 {
    return @floatCast((0.5 * @as(f64, fp32Gamma(H)) + 10.0 * FP32_U) * @abs(ref_val));
}

/// Analytical additive floor for one rotated RoPE pair `(x0, x1)` at angle `|pos * freq|`.
/// Fast trig / exp2 contributes at most `8u · (1 + |angle|)` absolute error plus `4u · |x0|`.
pub fn ropePairFloor(x0: f64, x1: f64, max_angle: f64) f32 {
    const trig: f64 = 8.0 * FP32_U * (1.0 + max_angle);
    return @floatCast(trig * (@abs(x0) + @abs(x1)) + 4.0 * FP32_U * @abs(x0));
}

/// Analytical relative bound for FP32 MoE softmax/sigmoid top-K weights (8u relative, floor 0).
pub const MOE_ROUTE_F32_REL: f32 = @floatCast(8.0 * FP32_U);

/// Compute exact multi-step Higham forward-error floors for `gdnStep` output (`out_floors`) and
/// updated FP32 state (`state_err` updated in-place from `pre_err`, copied to `state_floors`).
pub fn gdnStepFloors(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    decay: []const f32,
    beta: []const f32,
    pre_state: []const f32,
    state_err: []f64,
    out_floors: []f32,
    state_floors: []f32,
    B: usize,
    H: usize,
    DK: usize,
    DV: usize,
) void {
    const gamma_dk: f64 = @as(f64, fp32Gamma(DK));
    for (0..B * H) |bh| {
        const g_val: f64 = decay[bh];
        const b_val: f64 = beta[bh];
        for (0..DV) |dvi| {
            const row_off = (bh * DV + dvi) * DK;
            const s_row = pre_state[row_off..][0..DK];
            const e_row = state_err[row_off..][0..DK];
            const v_val: f64 = qs.bf16ToF32(v[bh * DV + dvi]);
            var sum_pred: f64 = 0;
            var err_pred_prev: f64 = 0;
            for (0..DK) |i| {
                const ak = @abs(@as(f64, qs.bf16ToF32(k[bh * DK + i])));
                sum_pred += @abs(s_row[i] * g_val) * ak;
                err_pred_prev += e_row[i] * @abs(g_val) * ak;
            }
            const delta_abs: f64 = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
            const err_delta: f64 = @abs(b_val) * (err_pred_prev + gamma_dk * sum_pred + 2.0 * FP32_U * (@abs(v_val) + sum_pred));
            var sum_out: f64 = 0;
            var err_out_from_state: f64 = 0;
            for (0..DK) |i| {
                const ak = @abs(@as(f64, qs.bf16ToF32(k[bh * DK + i])));
                const aq = @abs(@as(f64, qs.bf16ToF32(q[bh * DK + i])));
                const sd = s_row[i] * g_val;
                const s_new_abs = @abs(sd) + ak * delta_abs;
                const step_err = @abs(g_val) * e_row[i] + ak * err_delta + 4.0 * FP32_U * s_new_abs;
                e_row[i] = step_err;
                state_floors[row_off + i] = @floatCast(step_err);
                sum_out += s_new_abs * aq;
                err_out_from_state += step_err * aq;
            }
            out_floors[bh * DV + dvi] = @floatCast(err_out_from_state + gamma_dk * sum_out + 4.0 * FP32_U * sum_out);
        }
    }
}

pub const Operand = struct {
    case_ptr: *Case,
    name: []const u8,
    kind: OperandKind,
    dtype: qs.DType,
    layout: ComputedLayout,
    tensor: qs.Tensor,
    gpu_buf: ?qs.Buffer = null,
    cpu_buf: ?[]align(16) u8 = null,
    mlx_arr: ?quickmlx.mlx.mlx_array = null,
    pad_expected: []u8,
    is_logical: []bool,
    checked: bool = false,

    pub fn rawBytes(self: *const Operand) []u8 {
        if (self.gpu_buf) |b| return b.sliceAs(u8, self.layout.total_bytes).?;
        return self.cpu_buf.?;
    }

    pub fn logicalByteOffset(self: *const Operand, flat_idx: usize) usize {
        var rem = flat_idx;
        var elem_off: usize = 0;
        var d: usize = self.layout.ndim;
        while (d > 0) {
            d -= 1;
            const dim: usize = @intCast(self.layout.shape[d]);
            const coord = rem % dim;
            rem /= dim;
            elem_off += coord * @as(usize, @intCast(self.layout.strides[d]));
        }
        return self.layout.byte_offset + elem_off * self.layout.elem_bytes;
    }

    /// Return a packed row-major host slice of all logical elements (owned by `Case`).
    pub fn logical(self: *Operand, comptime T: type) Error![]T {
        if (@sizeOf(T) != self.layout.elem_bytes) return Error.UnsupportedDType;
        const n = self.layout.logical_elems;
        try self.case_ptr.scratch_slices.ensureUnusedCapacity(self.case_ptr.allocator, 1);
        const out_bytes = try self.case_ptr.allocator.alignedAlloc(u8, .fromByteUnits(@alignOf(T)), n * @sizeOf(T));
        self.case_ptr.scratch_slices.appendAssumeCapacity(.{
            .ptr = out_bytes.ptr,
            .len = out_bytes.len,
            .alignment = .fromByteUnits(@alignOf(T)),
        });
        const out = std.mem.bytesAsSlice(T, out_bytes);
        const raw = self.rawBytes();
        for (0..n) |i| {
            const off = self.logicalByteOffset(i);
            var val: T = undefined;
            @memcpy(std.mem.asBytes(&val), raw[off .. off + @sizeOf(T)]);
            out[i] = val;
        }
        return out;
    }

    /// Verify every non-logical pad byte in the backing allocation matches its initial sentinel.
    pub fn checkPads(self: *const Operand) Error!void {
        if (self.kind == .mlx_input) {
            // MLX input buffer lives inside the mlx_array box; CPU-mode check still validates cpu_buf if present.
            if (self.cpu_buf == null and self.gpu_buf == null) return;
        }
        const raw = self.rawBytes();
        for (0..self.layout.total_bytes) |i| {
            if (!self.is_logical[i] and raw[i] != self.pad_expected[i]) {
                std.debug.print(
                    "[qs_test_operands] pad corruption on '{s}' ({s}) at byte {d}: got=0x{x:0>2} want=0x{x:0>2}\n",
                    .{ self.name, @tagName(self.kind), i, raw[i], self.pad_expected[i] },
                );
                return Error.PadCorrupted;
            }
        }
    }

    /// Bit-exact comparison of every logical element against `want`, plus full pad check.
    /// Marks `self` as checked for `case.finish()`.
    pub fn expectEqual(self: *Operand, comptime T: type, want: []const T) Error!void {
        if (@sizeOf(T) != self.layout.elem_bytes) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems) return Error.LengthMismatch;
        const raw = self.rawBytes();
        for (want, 0..) |w, i| {
            const off = self.logicalByteOffset(i);
            var got: T = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + @sizeOf(T)]);
            const same = if (T == f32)
                (@as(u32, @bitCast(got)) == @as(u32, @bitCast(w)))
            else
                (got == w);
            if (!same) {
                std.debug.print("[qs_test_operands] '{s}' mismatch at logical index {d}: got={any} want={any}\n", .{ self.name, i, got, w });
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// ULP-bounded comparison of every logical element against `want`, plus full pad check.
    /// Marks `self` as checked for `case.finish()`.
    pub fn expectUlp(self: *Operand, comptime T: type, want: []const T, max_ulp: u32) Error!void {
        if (T != u16 and T != f32) @compileError("expectUlp supports u16 (bf16) and f32 only");
        if (@sizeOf(T) != self.layout.elem_bytes) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems) return Error.LengthMismatch;
        const raw = self.rawBytes();
        for (want, 0..) |w, i| {
            const off = self.logicalByteOffset(i);
            var got: T = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + @sizeOf(T)]);
            const ulp: u32 = if (T == u16) bf16UlpDiff(got, w) else f32UlpDiff(got, w);
            if (ulp > max_ulp) {
                std.debug.print(
                    "[qs_test_operands] '{s}' ULP mismatch at {d}: ulp={d} > {d} (got={any} want={any})\n",
                    .{ self.name, i, ulp, max_ulp, got, w },
                );
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Absolute + relative tolerance check over every logical element against `want`, plus pad check.
    /// Marks `self` as checked for `case.finish()`.
    pub fn expectNear(self: *Operand, comptime T: type, want: []const T, atol: f64, rtol: f64) Error!void {
        if (T != u16 and T != f32) @compileError("expectNear supports u16 (bf16) and f32 only");
        if (@sizeOf(T) != self.layout.elem_bytes) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems) return Error.LengthMismatch;
        const raw = self.rawBytes();
        for (want, 0..) |w, i| {
            const off = self.logicalByteOffset(i);
            var got: T = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + @sizeOf(T)]);
            const gf: f64 = if (T == u16) @as(f64, qs.bf16ToF32(got)) else @as(f64, got);
            const wf: f64 = if (T == u16) @as(f64, qs.bf16ToF32(w)) else @as(f64, w);
            if (std.math.isNan(gf) or std.math.isNan(wf)) {
                std.debug.print(
                    "[qs_test_operands] '{s}' NaN mismatch at {d}: got={d:.6} want={d:.6}\n",
                    .{ self.name, i, gf, wf },
                );
                return Error.ValueMismatch;
            }
            if (!std.math.isFinite(gf) or !std.math.isFinite(wf)) {
                const same_bits = if (T == u16) (got == w) else (@as(u32, @bitCast(got)) == @as(u32, @bitCast(w)));
                if (!same_bits) {
                    std.debug.print(
                        "[qs_test_operands] '{s}' non-finite mismatch at {d}: got={d:.6} want={d:.6}\n",
                        .{ self.name, i, gf, wf },
                    );
                    return Error.ValueMismatch;
                }
            } else if (@abs(gf - wf) > atol + rtol * @abs(wf)) {
                std.debug.print(
                    "[qs_test_operands] '{s}' near mismatch at {d}: got={d:.6} want={d:.6} (atol={e} rtol={e})\n",
                    .{ self.name, i, gf, wf, atol, rtol },
                );
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Per-element analytical floor + relative ULP bound check for BF16 operands, plus pad check.
    /// Rejects NaN and requires exact bit equality on ±inf. Marks `self` as checked for `case.finish()`.
    pub fn expectBf16Floors(self: *Operand, want: []const u16, floors: []const f32, rel_tol: f32) Error!void {
        if (self.dtype != .bfloat16) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems or floors.len != self.layout.logical_elems) {
            return Error.LengthMismatch;
        }
        const raw = self.rawBytes();
        for (want, floors, 0..) |w, floor, i| {
            const off = self.logicalByteOffset(i);
            var got: u16 = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + 2]);
            const gf: f64 = qs.bf16ToF32(got);
            const wf: f64 = qs.bf16ToF32(w);
            if (std.math.isNan(gf) or std.math.isNan(wf)) {
                std.debug.print(
                    "[qs_test_operands] '{s}' bf16 floor NaN mismatch at {d}: got=0x{x} want=0x{x}\n",
                    .{ self.name, i, got, w },
                );
                return Error.ValueMismatch;
            }
            if (!std.math.isFinite(gf) or !std.math.isFinite(wf)) {
                if (got != w) {
                    std.debug.print(
                        "[qs_test_operands] '{s}' bf16 floor non-finite mismatch at {d}: got=0x{x} want=0x{x}\n",
                        .{ self.name, i, got, w },
                    );
                    return Error.ValueMismatch;
                }
            } else {
                const tol: f64 = @as(f64, floor) + @as(f64, rel_tol) * @abs(wf);
                if (@abs(gf - wf) > tol) {
                    std.debug.print(
                        "[qs_test_operands] '{s}' bf16 floor mismatch at {d}: got={d:.6} want={d:.6} (floor={e} rel={e} tol={e})\n",
                        .{ self.name, i, gf, wf, floor, rel_tol, tol },
                    );
                    return Error.ValueMismatch;
                }
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Per-element analytical floor + relative ULP bound check for FP16 operands, plus pad check.
    /// Rejects NaN and requires exact bit equality on ±inf. Marks `self` as checked for `case.finish()`.
    pub fn expectF16Floors(self: *Operand, want: []const u16, floors: []const f32, rel_tol: f32) Error!void {
        if (self.dtype != .float16) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems or floors.len != self.layout.logical_elems) {
            return Error.LengthMismatch;
        }
        const raw = self.rawBytes();
        for (want, floors, 0..) |w, floor, i| {
            const off = self.logicalByteOffset(i);
            var got: u16 = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + 2]);
            const gf: f64 = @as(f16, @bitCast(got));
            const wf: f64 = @as(f16, @bitCast(w));
            if (std.math.isNan(gf) or std.math.isNan(wf)) {
                std.debug.print(
                    "[qs_test_operands] '{s}' f16 floor NaN mismatch at {d}: got=0x{x} want=0x{x}\n",
                    .{ self.name, i, got, w },
                );
                return Error.ValueMismatch;
            }
            if (!std.math.isFinite(gf) or !std.math.isFinite(wf)) {
                if (got != w) {
                    std.debug.print(
                        "[qs_test_operands] '{s}' f16 floor non-finite mismatch at {d}: got=0x{x} want=0x{x}\n",
                        .{ self.name, i, got, w },
                    );
                    return Error.ValueMismatch;
                }
            } else {
                const tol: f64 = @as(f64, floor) + @as(f64, rel_tol) * @abs(wf);
                if (@abs(gf - wf) > tol) {
                    std.debug.print(
                        "[qs_test_operands] '{s}' f16 floor mismatch at {d}: got={d:.6} want={d:.6} (floor={e} rel={e} tol={e})\n",
                        .{ self.name, i, gf, wf, floor, rel_tol, tol },
                    );
                    return Error.ValueMismatch;
                }
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Relative-only BF16 ULP bound (zero additive floor) for elementwise / positive-reduction ops,
    /// plus pad check. Marks `self` as checked for `case.finish()`.
    pub fn expectBf16Rel(self: *Operand, want: []const u16, rel_tol: f32) Error!void {
        if (self.dtype != .bfloat16) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems) return Error.LengthMismatch;
        const raw = self.rawBytes();
        for (want, 0..) |w, i| {
            const off = self.logicalByteOffset(i);
            var got: u16 = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + 2]);
            const gf: f64 = qs.bf16ToF32(got);
            const wf: f64 = qs.bf16ToF32(w);
            if (std.math.isNan(gf) or std.math.isNan(wf)) return Error.ValueMismatch;
            if (!std.math.isFinite(gf) or !std.math.isFinite(wf)) {
                if (got != w) return Error.ValueMismatch;
            } else if (@abs(gf - wf) > @as(f64, rel_tol) * @abs(wf)) {
                std.debug.print(
                    "[qs_test_operands] '{s}' bf16 rel mismatch at {d}: got={d:.6} want={d:.6} (rel={e})\n",
                    .{ self.name, i, gf, wf, rel_tol },
                );
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Per-element analytical floor + relative bound check for FP32 operands, plus pad check.
    /// Rejects NaN and requires exact bit equality on ±inf. Marks `self` as checked for `case.finish()`.
    pub fn expectF32Floors(self: *Operand, want: []const f32, floors: []const f32, rel_tol: f32) Error!void {
        if (self.dtype != .float32) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems or floors.len != self.layout.logical_elems) {
            return Error.LengthMismatch;
        }
        const raw = self.rawBytes();
        for (want, floors, 0..) |w, floor, i| {
            const off = self.logicalByteOffset(i);
            var got: f32 = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + 4]);
            const gf: f64 = got;
            const wf: f64 = w;
            if (std.math.isNan(gf) or std.math.isNan(wf)) return Error.ValueMismatch;
            if (!std.math.isFinite(gf) or !std.math.isFinite(wf)) {
                if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(w))) return Error.ValueMismatch;
            } else {
                const tol: f64 = @as(f64, floor) + @as(f64, rel_tol) * @abs(wf);
                if (@abs(gf - wf) > tol) {
                    std.debug.print(
                        "[qs_test_operands] '{s}' f32 floor mismatch at {d}: got={d:.8} want={d:.8} (floor={e} rel={e} tol={e})\n",
                        .{ self.name, i, gf, wf, floor, rel_tol, tol },
                    );
                    return Error.ValueMismatch;
                }
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Relative-only FP32 bound (zero additive floor) plus pad check. Marks `self` as checked.
    pub fn expectF32Rel(self: *Operand, want: []const f32, rel_tol: f32) Error!void {
        if (self.dtype != .float32) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems) return Error.LengthMismatch;
        const raw = self.rawBytes();
        for (want, 0..) |w, i| {
            const off = self.logicalByteOffset(i);
            var got: f32 = undefined;
            @memcpy(std.mem.asBytes(&got), raw[off .. off + 4]);
            const gf: f64 = got;
            const wf: f64 = w;
            if (std.math.isNan(gf) or std.math.isNan(wf)) return Error.ValueMismatch;
            if (!std.math.isFinite(gf) or !std.math.isFinite(wf)) {
                if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(w))) return Error.ValueMismatch;
            } else if (@abs(gf - wf) > @as(f64, rel_tol) * @abs(wf)) {
                std.debug.print(
                    "[qs_test_operands] '{s}' f32 rel mismatch at {d}: got={d:.8} want={d:.8} (rel={e})\n",
                    .{ self.name, i, gf, wf, rel_tol },
                );
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Bounded integer quantization check for `int8` outputs (`|got - want| <= max_abs_diff`),
    /// plus full pad check. Marks `self` as checked for `case.finish()`.
    pub fn expectI8Tol(self: *Operand, want: []const i8, max_abs_diff: i32) Error!void {
        if (self.dtype != .int8) return Error.UnsupportedDType;
        if (want.len != self.layout.logical_elems) return Error.LengthMismatch;
        const raw = self.rawBytes();
        for (want, 0..) |w, i| {
            const off = self.logicalByteOffset(i);
            const got: i8 = @bitCast(raw[off]);
            const diff: i32 = @intCast(@abs(@as(i32, got) - @as(i32, w)));
            if (diff > max_abs_diff) {
                std.debug.print(
                    "[qs_test_operands] '{s}' i8 mismatch at {d}: got={d} want={d} (max_diff={d})\n",
                    .{ self.name, i, got, w, max_abs_diff },
                );
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Verify every logical element of a `bfloat16` or `float32` output is NaN, plus pad check.
    /// Marks `self` as checked for `case.finish()`.
    pub fn expectAllNan(self: *Operand) Error!void {
        if (self.dtype != .bfloat16 and self.dtype != .float32) return Error.UnsupportedDType;
        const raw = self.rawBytes();
        for (0..self.layout.logical_elems) |i| {
            const off = self.logicalByteOffset(i);
            const is_nan = switch (self.dtype) {
                .bfloat16 => blk: {
                    var bits: u16 = undefined;
                    @memcpy(std.mem.asBytes(&bits), raw[off .. off + 2]);
                    break :blk std.math.isNan(qs.bf16ToF32(bits));
                },
                .float32 => blk: {
                    var val: f32 = undefined;
                    @memcpy(std.mem.asBytes(&val), raw[off .. off + 4]);
                    break :blk std.math.isNan(val);
                },
                else => unreachable,
            };
            if (!is_nan) {
                std.debug.print("[qs_test_operands] '{s}' expected NaN at logical index {d}\n", .{ self.name, i });
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        self.checked = true;
    }

    /// Determinism / self-parity check against another GPU operand.
    /// Intentionally does NOT mark `self` as checked (PD2: self-parity alone is insufficient).
    pub fn expectSameAs(self: *const Operand, comptime T: type, other: *const Operand) Error!void {
        if (@sizeOf(T) != self.layout.elem_bytes or @sizeOf(T) != other.layout.elem_bytes) {
            return Error.UnsupportedDType;
        }
        if (self.layout.logical_elems != other.layout.logical_elems) return Error.LengthMismatch;
        const raw_a = self.rawBytes();
        const raw_b = other.rawBytes();
        for (0..self.layout.logical_elems) |i| {
            const oa = self.logicalByteOffset(i);
            const ob = other.logicalByteOffset(i);
            if (!std.mem.eql(u8, raw_a[oa .. oa + @sizeOf(T)], raw_b[ob .. ob + @sizeOf(T)])) {
                std.debug.print("[qs_test_operands] '{s}' != '{s}' at logical index {d}\n", .{ self.name, other.name, i });
                return Error.ValueMismatch;
            }
        }
        try self.checkPads();
        try other.checkPads();
    }

    fn deinitInternal(self: *Operand, allocator: std.mem.Allocator) void {
        if (self.mlx_arr) |arr| _ = quickmlx.mlx.mlx_array_free(arr);
        if (self.gpu_buf) |*b| b.deinit();
        if (self.cpu_buf) |cb| allocator.free(cb);
        allocator.free(self.pad_expected);
        allocator.free(self.is_logical);
        allocator.free(self.name);
        allocator.destroy(self);
    }
};

const ScratchSlice = struct {
    ptr: [*]u8,
    len: usize,
    alignment: std.mem.Alignment,
};

pub const Case = struct {
    ctx: ?*qs.Context,
    allocator: std.mem.Allocator,
    seed: u64,
    operands: std.ArrayList(*Operand),
    scratch_slices: std.ArrayList(ScratchSlice),
    /// Allocated in `init` and freed ONLY in `finish()`. If a test omits `try case.finish()`,
    /// `std.testing.allocator` catches the leaked token without panicking inside `defer`.
    finish_token: ?[]u8,
    finished: bool = false,
    allowed_unit_dims: usize = 0,
    offset_ordinal: usize = 0,

    pub fn init(ctx: ?*qs.Context, allocator: std.mem.Allocator, opts: CaseOpts) Error!Case {
        const tok = try allocator.alloc(u8, 1);
        tok[0] = 0x51;
        return .{
            .ctx = ctx,
            .allocator = allocator,
            .seed = opts.seed,
            .operands = .empty,
            .scratch_slices = .empty,
            .finish_token = tok,
        };
    }

    pub fn deinit(self: *Case) void {
        for (self.operands.items) |op| op.deinitInternal(self.allocator);
        self.operands.deinit(self.allocator);
        for (self.scratch_slices.items) |sl| {
            self.allocator.rawFree(sl.ptr[0..sl.len], sl.alignment, @returnAddress());
        }
        self.scratch_slices.deinit(self.allocator);
        // Intentionally do NOT free `self.finish_token` here — only `finish()` frees it (PD2).
    }

    /// Allocate a Step scratch arena owned by the test case (so tests never call `ctx.createArena` directly).
    pub fn stepScratch(self: *Case, bytes: usize) Error!qs.Arena {
        const c = self.ctx orelse return Error.BufferAllocFailed;
        return c.createArena(bytes) catch return Error.BufferAllocFailed;
    }

    /// Validate named dimensions: every value `>= 2` and no two equal.
    pub fn dims(self: *Case, spec: anytype) Error!@TypeOf(spec) {
        return self.dimsAllow(spec, .{});
    }

    /// Validate named dimensions with compile-time typed exceptions (`one`, `equal`).
    /// Unknown field names in `allow` fail to compile via `std.meta.FieldEnum(@TypeOf(spec))`.
    pub fn dimsAllow(self: *Case, spec: anytype, allow: DimsAllowFor(@TypeOf(spec))) Error!@TypeOf(spec) {
        const T = @TypeOf(spec);
        const Field = std.meta.FieldEnum(T);
        const field_names = @typeInfo(T).@"struct".field_names;
        if (field_names.len == 0) return spec;

        const field_tags = comptime std.enums.values(Field);
        comptime std.debug.assert(field_tags.len == field_names.len);

        var vals: [field_names.len]i64 = undefined;
        var tags: [field_names.len]Field = undefined;
        var unit_count: usize = 0;
        inline for (field_names, 0..) |fname, i| {
            comptime std.debug.assert(std.mem.eql(u8, @tagName(field_tags[i]), fname));
            const v: i64 = @intCast(@field(spec, fname));
            vals[i] = v;
            tags[i] = field_tags[i];
            if (v <= 0) return Error.DimTooSmall;
            if (v == 1) {
                var ok_one = false;
                for (allow.one) |allowed| {
                    if (allowed == field_tags[i]) {
                        ok_one = true;
                        break;
                    }
                }
                if (!ok_one) return Error.DimTooSmall;
                unit_count += 1;
            }
        }

        // Refuse stale `.one` tags whose field does not actually equal 1.
        for (allow.one) |allowed| {
            var matched = false;
            for (tags, vals) |tag, v| {
                if (tag == allowed and v == 1) {
                    matched = true;
                    break;
                }
            }
            if (!matched) return Error.StaleDimException;
        }

        // Refuse stale or self-paired `.equal` tags whose fields are not actually equal.
        for (allow.equal) |pair| {
            if (pair[0] == pair[1]) return Error.StaleDimException;
            var v0: i64 = 0;
            var v1: i64 = 0;
            for (tags, vals) |tag, v| {
                if (tag == pair[0]) v0 = v;
                if (tag == pair[1]) v1 = v;
            }
            if (v0 != v1) return Error.StaleDimException;
        }

        for (0..field_names.len) |i| {
            for (i + 1..field_names.len) |j| {
                if (vals[i] == vals[j]) {
                    var ok_eq = false;
                    for (allow.equal) |pair| {
                        if ((pair[0] == tags[i] and pair[1] == tags[j]) or
                            (pair[0] == tags[j] and pair[1] == tags[i]))
                        {
                            ok_eq = true;
                            break;
                        }
                    }
                    if (!ok_eq) return Error.DuplicateDimValue;
                }
            }
        }
        self.allowed_unit_dims = unit_count;
        return spec;
    }

    /// Seeded scalar offset in `[lo, hi)` — refuses `lo <= 0` so scalar offsets are never 0.
    pub fn offset(self: *Case, name: []const u8, lo: i32, hi: i32) Error!i32 {
        if (lo <= 0 or hi <= lo) return Error.InvalidOffset;
        const seed = mixRoleSeed(self.seed, name, self.offset_ordinal);
        self.offset_ordinal += 1;
        var rng = Rng.init(seed);
        const span: u64 = @intCast(hi - lo);
        return lo + @as(i32, @intCast(rng.nextU64() % span));
    }

    fn allocOperand(
        self: *Case,
        name: []const u8,
        kind: OperandKind,
        dt: qs.DType,
        shape: []const i32,
        layout_spec: LayoutSpec,
        stride_align: u32,
    ) Error!*Operand {
        var unit_dims: usize = 0;
        for (shape) |dim| {
            if (dim <= 0) return Error.InvalidShape;
            if (dim == 1) unit_dims += 1;
        }
        if (unit_dims > self.allowed_unit_dims) return Error.DimTooSmall;
        const op_seed = mixRoleSeed(self.seed, name, self.operands.items.len);
        const layout = try computeLayoutAligned(shape, dt, layout_spec, op_seed, stride_align);

        const op = try self.allocator.create(Operand);
        errdefer self.allocator.destroy(op);
        const name_copy = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(name_copy);
        const pad_expected = try self.allocator.alloc(u8, layout.total_bytes);
        errdefer self.allocator.free(pad_expected);
        const is_logical = try self.allocator.alloc(bool, layout.total_bytes);
        errdefer self.allocator.free(is_logical);
        @memset(is_logical, false);

        var gpu_buf: ?qs.Buffer = null;
        errdefer if (gpu_buf) |*b| b.deinit();
        var cpu_buf: ?[]align(16) u8 = null;
        errdefer if (cpu_buf) |cb| self.allocator.free(cb);
        var raw_slice: []u8 = undefined;
        var tensor: qs.Tensor = undefined;

        if (self.ctx) |c| {
            const b = c.allocBuffer(layout.total_bytes) catch return Error.BufferAllocFailed;
            gpu_buf = b;
            raw_slice = b.sliceAs(u8, layout.total_bytes).?;
            const base: qs.Tensor = .{
                .ndim = layout.ndim,
                .shape = layout.shape,
                .strides = layout.strides,
                .dtype = dt,
            };
            tensor = base.rebindBuffer(b.raw, b.ptr, layout.byte_offset, b.ownerHold()) catch return Error.InvalidShape;
        } else {
            const cb = try self.allocator.alignedAlloc(u8, .@"16", layout.total_bytes);
            cpu_buf = cb;
            raw_slice = cb;
            const base: qs.Tensor = .{
                .ndim = layout.ndim,
                .shape = layout.shape,
                .strides = layout.strides,
                .dtype = dt,
            };
            tensor = base.withHost(cb.ptr).advanceBytes(layout.byte_offset) catch return Error.InvalidShape;
        }

        switch (kind) {
            .input, .mlx_input => fillInputSentinel(raw_slice, dt),
            .inout, .output, .scratch => @memset(raw_slice, OUTPUT_PAD_BYTE),
        }
        @memcpy(pad_expected, raw_slice);

        op.* = .{
            .case_ptr = self,
            .name = name_copy,
            .kind = kind,
            .dtype = dt,
            .layout = layout,
            .tensor = tensor,
            .gpu_buf = gpu_buf,
            .cpu_buf = cpu_buf,
            .pad_expected = pad_expected,
            .is_logical = is_logical,
        };

        // Mark all logical byte spans so pad checks ignore only exact logical elements.
        for (0..layout.logical_elems) |i| {
            const off = op.logicalByteOffset(i);
            @memset(op.is_logical[off .. off + layout.elem_bytes], true);
        }

        try self.operands.append(self.allocator, op);
        return op;
    }

    fn writeLogicalValues(op: *Operand, set: ValueSet, seed: u64) Error!void {
        const raw = op.rawBytes();
        const n = op.layout.logical_elems;
        var rng = Rng.init(seed ^ 0xA11C_E001);

        switch (set) {
            .literal_bool => |vals| {
                if (op.dtype != .bool_) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| raw[op.logicalByteOffset(i)] = @intFromBool(v);
            },
            .literal_u8 => |vals| {
                if (op.dtype != .uint8 and op.dtype != .bool_) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| raw[op.logicalByteOffset(i)] = v;
            },
            .literal_i8 => |vals| {
                if (op.dtype != .int8) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| raw[op.logicalByteOffset(i)] = @bitCast(v);
            },
            .literal_i16 => |vals| {
                if (op.dtype != .int16) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    @memcpy(raw[off .. off + 2], std.mem.asBytes(&v));
                }
            },
            .literal_u16 => |vals| {
                if (op.dtype != .uint16 and op.dtype != .bfloat16 and op.dtype != .float16) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    @memcpy(raw[off .. off + 2], std.mem.asBytes(&v));
                }
            },
            .literal_f16 => |vals| {
                if (op.dtype != .float16) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    const bits: u16 = @bitCast(v);
                    @memcpy(raw[off .. off + 2], std.mem.asBytes(&bits));
                }
            },
            .literal_u32 => |vals| {
                if (op.dtype != .uint32) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    @memcpy(raw[off .. off + 4], std.mem.asBytes(&v));
                }
            },
            .literal_i32 => |vals| {
                if (op.dtype != .int32) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    @memcpy(raw[off .. off + 4], std.mem.asBytes(&v));
                }
            },
            .literal_i64 => |vals| {
                if (op.dtype != .int64) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    @memcpy(raw[off .. off + 8], std.mem.asBytes(&v));
                }
            },
            .literal_u64 => |vals| {
                if (op.dtype != .uint64) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    @memcpy(raw[off .. off + 8], std.mem.asBytes(&v));
                }
            },
            .literal_f32 => |vals| {
                if (op.dtype != .float32 and op.dtype != .bfloat16) return Error.UnsupportedDType;
                if (vals.len != n) return Error.LiteralLengthMismatch;
                for (vals, 0..) |v, i| {
                    const off = op.logicalByteOffset(i);
                    if (op.dtype == .float32) {
                        @memcpy(raw[off .. off + 4], std.mem.asBytes(&v));
                    } else {
                        const b = qs.f32ToBf16(v);
                        @memcpy(raw[off .. off + 2], std.mem.asBytes(&b));
                    }
                }
            },
            .seeded, .dist, .order_sensitive => {
                for (0..n) |i| {
                    const off = op.logicalByteOffset(i);
                    switch (op.dtype) {
                        .float32 => {
                            const f: f32 = switch (set) {
                                .seeded => rng.nextSeededF32(),
                                .dist => |d| rng.nextF32(d),
                                .order_sensitive => rng.nextOrderSensitiveF32(i),
                                else => unreachable,
                            };
                            @memcpy(raw[off .. off + 4], std.mem.asBytes(&f));
                        },
                        .bfloat16 => {
                            const f: f32 = switch (set) {
                                .seeded => rng.nextSeededF32(),
                                .dist => |d| rng.nextF32(d),
                                .order_sensitive => rng.nextOrderSensitiveF32(i),
                                else => unreachable,
                            };
                            const b = qs.f32ToBf16(f);
                            @memcpy(raw[off .. off + 2], std.mem.asBytes(&b));
                        },
                        .float16 => {
                            const f: f32 = switch (set) {
                                .seeded => rng.nextSeededF32(),
                                .dist => |d| rng.nextF32(d),
                                .order_sensitive => rng.nextOrderSensitiveF32(i),
                                else => unreachable,
                            };
                            const h: u16 = @bitCast(@as(f16, @floatCast(f)));
                            @memcpy(raw[off .. off + 2], std.mem.asBytes(&h));
                        },
                        .uint8 => {
                            var v: u8 = @truncate(rng.nextU64());
                            if (v == 0x5A or v == OUTPUT_PAD_BYTE) v ^= 0x0F;
                            raw[off] = v;
                        },
                        .int8 => {
                            const r: i32 = @intCast(rng.nextU64() % 255);
                            const v: i8 = @intCast(r - 127);
                            raw[off] = @bitCast(v);
                        },
                        .uint16 => {
                            var v: u16 = @truncate(rng.nextU64());
                            if (v == 0x5A5A or v == 0xA5A5) v ^= 0x00FF;
                            @memcpy(raw[off .. off + 2], std.mem.asBytes(&v));
                        },
                        .int16 => {
                            const v: i16 = @bitCast(@as(u16, @truncate(rng.nextU64())));
                            @memcpy(raw[off .. off + 2], std.mem.asBytes(&v));
                        },
                        .uint32 => {
                            var v: u32 = @truncate(rng.nextU64());
                            if (v == 0x5A5A_5A5A or v == 0xA5A5_A5A5) v ^= 0x0000_FFFF;
                            @memcpy(raw[off .. off + 4], std.mem.asBytes(&v));
                        },
                        .int32 => {
                            const v: i32 = @bitCast(@as(u32, @truncate(rng.nextU64())));
                            @memcpy(raw[off .. off + 4], std.mem.asBytes(&v));
                        },
                        .uint64 => {
                            const v: u64 = rng.nextU64();
                            @memcpy(raw[off .. off + 8], std.mem.asBytes(&v));
                        },
                        .int64 => {
                            const v: i64 = @bitCast(rng.nextU64());
                            @memcpy(raw[off .. off + 8], std.mem.asBytes(&v));
                        },
                        .bool_ => {
                            raw[off] = @intCast(rng.nextU64() & 1);
                        },
                    }
                }
            },
        }
    }

    pub fn input(self: *Case, name: []const u8, dt: qs.DType, shape: []const i32, opts: InputOpts) Error!*Operand {
        const seed = mixRoleSeed(self.seed, name, self.operands.items.len);
        const op = try self.allocOperand(name, .input, dt, shape, opts.layout, opts.stride_align);
        try writeLogicalValues(op, opts.set, seed);
        return op;
    }

    pub fn inout(self: *Case, name: []const u8, dt: qs.DType, shape: []const i32, opts: InputOpts) Error!*Operand {
        const seed = mixRoleSeed(self.seed, name, self.operands.items.len);
        const op = try self.allocOperand(name, .inout, dt, shape, opts.layout, opts.stride_align);
        try writeLogicalValues(op, opts.set, seed);
        return op;
    }

    pub fn output(self: *Case, name: []const u8, dt: qs.DType, shape: []const i32, opts: OutputOpts) Error!*Operand {
        return self.allocOperand(name, .output, dt, shape, opts.layout, opts.stride_align);
    }

    pub fn scratch(self: *Case, name: []const u8, dt: qs.DType, shape: []const i32, opts: OutputOpts) Error!*Operand {
        return self.allocOperand(name, .scratch, dt, shape, opts.layout, opts.stride_align);
    }

    /// Build a padded, seeded `mlx_array` input via `mlx_as_strided` for MLX-C API tests.
    pub fn mlxInput(self: *Case, name: []const u8, dt: qs.DType, shape: []const i32, opts: InputOpts) Error!*Operand {
        const seed = mixRoleSeed(self.seed, name, self.operands.items.len);
        const op = try self.allocOperand(name, .mlx_input, dt, shape, opts.layout, opts.stride_align);
        try writeLogicalValues(op, opts.set, seed);

        if (self.ctx != null) {
            const mlx_dt = try toMlxDType(dt);
            const eb = op.layout.elem_bytes;
            const total_elems = op.layout.total_bytes / eb;
            const offset_elems = op.layout.byte_offset / eb;
            const flat_shape = [_]c_int{@intCast(total_elems)};
            const flat = quickmlx.mlx.mlx_array_new_data(op.rawBytes().ptr, &flat_shape, 1, mlx_dt);
            if (flat.ctx == null) return Error.MlxCreateFailed;
            defer _ = quickmlx.mlx.mlx_array_free(flat);

            var c_shape: [MAX_DIMS]c_int = @splat(0);
            for (0..op.layout.ndim) |i| c_shape[i] = @intCast(op.layout.shape[i]);
            const stream = quickmlx.mlx.mlx_default_gpu_stream_new();
            defer _ = quickmlx.mlx.mlx_stream_free(stream);
            var copy = quickmlx.mlx.mlx_array_new();
            defer _ = quickmlx.mlx.mlx_array_free(copy);
            if (opts.gpu_writable and quickmlx.mlx.mlx_copy(&copy, flat, stream) != 0) return Error.MlxCreateFailed;
            const root = if (opts.gpu_writable) copy else flat;
            var view = quickmlx.mlx.mlx_array_new();
            const rc = quickmlx.mlx.mlx_as_strided(
                &view,
                root,
                &c_shape,
                op.layout.ndim,
                &op.layout.strides,
                op.layout.ndim,
                offset_elems,
                stream,
            );
            if (rc != 0 or view.ctx == null) return Error.MlxCreateFailed;
            op.mlx_arr = view;
        }
        return op;
    }

    /// Build a 0-D scalar `mlx_array` input backed by a padded, non-zero-offset buffer via
    /// `mlx_as_strided(..., shape_num = 0)`.
    pub fn mlxScalar(self: *Case, name: []const u8, dt: qs.DType, set: ValueSet) Error!*Operand {
        const seed = mixRoleSeed(self.seed, name, self.operands.items.len);
        const saved_allow = self.allowed_unit_dims;
        self.allowed_unit_dims = @max(saved_allow, 1);
        defer self.allowed_unit_dims = saved_allow;

        const op = try self.allocOperand(name, .mlx_input, dt, &.{1}, .packed_no_contract, 1);
        try writeLogicalValues(op, set, seed);

        if (self.ctx != null) {
            const mlx_dt = try toMlxDType(dt);
            const eb = op.layout.elem_bytes;
            const total_elems = op.layout.total_bytes / eb;
            const offset_elems = op.layout.byte_offset / eb;
            const flat_shape = [_]c_int{@intCast(total_elems)};
            const flat = quickmlx.mlx.mlx_array_new_data(op.rawBytes().ptr, &flat_shape, 1, mlx_dt);
            if (flat.ctx == null) return Error.MlxCreateFailed;
            defer _ = quickmlx.mlx.mlx_array_free(flat);

            const stream = quickmlx.mlx.mlx_default_gpu_stream_new();
            defer _ = quickmlx.mlx.mlx_stream_free(stream);
            var view = quickmlx.mlx.mlx_array_new();
            const rc = quickmlx.mlx.mlx_as_strided(&view, flat, null, 0, null, 0, offset_elems, stream);
            if (rc != 0 or view.ctx == null) return Error.MlxCreateFailed;
            op.mlx_arr = view;
        }
        return op;
    }

    /// Build a zero-element `mlx_array` with the given shape (must have `shape.len >= 1`,
    /// all dims `>= 0`, and at least one dim equal to `0`).
    pub fn mlxEmpty(self: *Case, name: []const u8, dt: qs.DType, shape: []const i32) Error!*Operand {
        if (shape.len == 0 or shape.len > MAX_DIMS) return Error.InvalidShape;
        var has_zero = false;
        var c_shape: [MAX_DIMS]c_int = @splat(0);
        for (shape, 0..) |dim, i| {
            if (dim < 0) return Error.InvalidShape;
            if (dim == 0) has_zero = true;
            c_shape[i] = @intCast(dim);
        }
        if (!has_zero) return Error.InvalidShape;

        const saved_allow = self.allowed_unit_dims;
        self.allowed_unit_dims = @max(saved_allow, 1);
        defer self.allowed_unit_dims = saved_allow;

        const op = try self.allocOperand(name, .mlx_input, dt, &.{1}, .packed_no_contract, 1);
        if (self.ctx != null) {
            const mlx_dt = try toMlxDType(dt);
            const arr = quickmlx.mlx.mlx_array_new_data(op.rawBytes().ptr, &c_shape, @intCast(shape.len), mlx_dt);
            if (arr.ctx == null) return Error.MlxCreateFailed;
            op.mlx_arr = arr;
        }
        return op;
    }

    /// Seeded `int32` index map (block tables, slot maps, positions, token ids) in `[lo, hi)`.
    /// Refuses `hi - lo < 2` unless `.map = .{ .literal = ... }` is given.
    /// Guaranteed never to be constant, the identity (`vals[i] == i`), or a step-1 ramp
    /// (`vals[i] == vals[0] + i`) whenever `len >= 2`.
    pub fn indices(self: *Case, name: []const u8, shape: []const i32, opts: IndicesOpts) Error!*Operand {
        if (opts.map == .seeded) {
            if (opts.hi <= opts.lo) return Error.InvalidRange;
            const span_check: u64 = @intCast(@as(i64, opts.hi) - @as(i64, opts.lo));
            if (span_check < 2) return Error.InvalidRange;
        }
        const seed = mixRoleSeed(self.seed, name, self.operands.items.len);
        const op = try self.allocOperand(name, .input, .int32, shape, opts.layout, 1);
        const n = op.layout.logical_elems;

        switch (opts.map) {
            .literal => |vals| {
                if (vals.len != n) return Error.LiteralLengthMismatch;
                try writeLogicalValues(op, .{ .literal_i32 = vals }, seed);
                return op;
            },
            .seeded => {
                const span: u64 = @intCast(@as(i64, opts.hi) - @as(i64, opts.lo));
                var vals = try self.allocator.alloc(i32, n);
                defer self.allocator.free(vals);
                var rng = Rng.init(seed ^ 0x1D00_5EED);
                for (vals) |*v| {
                    v.* = opts.lo + @as(i32, @intCast(rng.nextU64() % span));
                }
                var neg_pos: usize = 0;
                if (opts.negative and n >= 2) {
                    neg_pos = @intCast(rng.nextU64() % n);
                    vals[neg_pos] = -1;
                }
                if (n >= 2) {
                    // Break constant maps while staying in [lo, hi) and preserving any -1 sentinel.
                    if (isConstant(vals)) {
                        const pick: usize = if (opts.negative and neg_pos == 0) 1 else 0;
                        vals[pick] = if (vals[pick] == opts.lo) opts.lo + 1 else opts.lo;
                    }
                    // Break identity or step-1 ramps while preserving the multiset (and any -1 sentinel).
                    if (isIdentityOrStep1Ramp(vals)) {
                        const tmp = vals[0];
                        vals[0] = vals[n - 1];
                        vals[n - 1] = tmp;
                    }
                }
                try writeLogicalValues(op, .{ .literal_i32 = vals }, seed);
                return op;
            },
        }
    }

    /// Enforce PD2: every `output` and `inout` was checked against a host reference, and every
    /// operand's pads are intact. Frees the allocation token so omitting `finish()` fails leak check.
    pub fn finish(self: *Case) Error!void {
        if (self.finished) return Error.AlreadyFinished;
        defer {
            if (self.finish_token) |tok| {
                self.allocator.free(tok);
                self.finish_token = null;
            }
            self.finished = true;
        }
        for (self.operands.items) |op| {
            if ((op.kind == .output or op.kind == .inout) and !op.checked) {
                std.debug.print("[qs_test_operands] unchecked {s} operand '{s}' at case.finish()\n", .{ @tagName(op.kind), op.name });
                return Error.UncheckedOutput;
            }
            try op.checkPads();
        }
    }
};

fn isConstant(vals: []const i32) bool {
    if (vals.len < 2) return false;
    for (vals[1..]) |v| {
        if (v != vals[0]) return false;
    }
    return true;
}

fn isIdentityOrStep1Ramp(vals: []const i32) bool {
    if (vals.len < 2) return false;
    var is_id = true;
    var is_ramp = true;
    const base = vals[0];
    for (vals, 0..) |v, i| {
        const ii: i32 = @intCast(i);
        if (v != ii) is_id = false;
        if (v != base + ii) is_ramp = false;
    }
    return is_id or is_ramp;
}

// ── Headless CPU self-tests (Design Section 7) ──────────────────────────────────────────────

test "qs_test_operands: SplitMix Rng and fillBf16/fillF32 match pinned #16 golden values" {
    var rng0 = Rng.init(0);
    try std.testing.expectEqual(GOLDEN_SEED0_FIRST_NORM_BITS, @as(u32, @bitCast(rng0.nextF32(.normal))));

    var bf_n: [GOLDEN_NORM_BF16.len]u16 = undefined;
    fillBf16(&bf_n, GOLDEN_SEED, .normal);
    try std.testing.expectEqualSlices(u16, &GOLDEN_NORM_BF16, &bf_n);

    var bf_w: [GOLDEN_WIDE_BF16.len]u16 = undefined;
    fillBf16(&bf_w, GOLDEN_SEED, .wide);
    try std.testing.expectEqualSlices(u16, &GOLDEN_WIDE_BF16, &bf_w);

    var f_n: [GOLDEN_NORM_F32_BITS.len]f32 = undefined;
    fillF32(&f_n, GOLDEN_SEED, .normal);
    for (GOLDEN_NORM_F32_BITS, f_n) |want, got| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
    }

    var f_w: [GOLDEN_WIDE_F32_BITS.len]f32 = undefined;
    fillF32(&f_w, GOLDEN_SEED, .wide);
    for (GOLDEN_WIDE_F32_BITS, f_w) |want, got| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
    }
}

test "qs_test_operands: padded layout, contract caps, finite sentinels, and non-zero offsets" {
    var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_0001 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 2, .H = 3, .S = 5, .D = 7 });

    // Default input -> layoutOf == .inner_unit, non-zero 16B-aligned offset, finite sentinel pads.
    const inp = try case.input("x", .bfloat16, &.{ d.B, d.H, d.S, d.D }, .{});
    const facts = inp.layout.argFacts(.bfloat16);
    try std.testing.expectEqual(op_contract.Layout.inner_unit, try op_contract.layoutOf(facts));
    try std.testing.expect(inp.layout.byte_offset >= 16);
    try std.testing.expectEqual(@as(usize, 0), inp.layout.byte_offset & 15);
    try std.testing.expectEqual(@as(i64, 1), inp.tensor.strides[3]);
    try std.testing.expect(inp.tensor.strides[2] > d.D);
    try std.testing.expect(inp.tensor.strides[1] > inp.tensor.strides[2] * d.S);

    // Verify finite sentinel exists in inter-row pads.
    const pad_off = inp.layout.byte_offset + @as(usize, @intCast(d.D)) * 2;
    try std.testing.expect(!inp.is_logical[pad_off]);
    var sentinel_bits: u16 = undefined;
    @memcpy(std.mem.asBytes(&sentinel_bits), inp.rawBytes()[pad_off .. pad_off + 2]);
    try std.testing.expectEqual(qs.f32ToBf16(10000.0), sentinel_bits);
    try std.testing.expect(std.math.isFinite(qs.bf16ToF32(sentinel_bits)));

    // Contracted strided layout (copy_strided_contract .generic_nd -> .strided).
    const strided_in = try case.input("upd", .uint16, &.{ d.B, d.H, d.S }, .{
        .layout = LayoutSpec.fromContract(@import("quickgroup_ops_host").ops.copy_strided_contract, .src, .generic_nd),
    });
    try std.testing.expectEqual(op_contract.Layout.strided, try op_contract.layoutOf(strided_in.layout.argFacts(.uint16)));
    try std.testing.expect(strided_in.tensor.strides[2] > 1);

    // Contracted row_contiguous layout (bf16_gemm_nn_contract .x -> .row_contiguous) still has non-zero offset.
    // Sealed LayoutSpec has no public `contract` field or decl — hand-written `.{ .contract = ... }` cannot compile.
    comptime {
        std.debug.assert(!@hasField(LayoutSpec, "contract"));
        std.debug.assert(!@hasDecl(LayoutSpec, "contract"));
    }
    const packed_in = try case.input("gemm_x", .bfloat16, &.{ d.B, d.D }, .{
        .layout = LayoutSpec.fromContract(@import("quickgroup_ops_host").ops.bf16_gemm_nn_contract, .x, .fast_n1),
    });
    try std.testing.expectEqual(op_contract.Layout.row_contiguous, try op_contract.layoutOf(packed_in.layout.argFacts(.bfloat16)));
    try std.testing.expect(packed_in.layout.byte_offset >= 16);

    // Distinct role names produce distinct values; order_sensitive spans >= 2^9 magnitude ratio.
    const a = try case.input("role_a", .float32, &.{ d.S, d.D }, .{});
    const b = try case.input("role_b", .float32, &.{ d.S, d.D }, .{});
    try std.testing.expect(!std.mem.eql(f32, try a.logical(f32), try b.logical(f32)));

    const ord = try case.input("ord", .float32, &.{ d.S, d.D }, .{ .set = .order_sensitive });
    const ord_vals = try ord.logical(f32);
    var mn: f32 = std.math.inf(f32);
    var mx: f32 = 0.0;
    for (ord_vals) |v| {
        mn = @min(mn, @abs(v));
        mx = @max(mx, @abs(v));
    }
    try std.testing.expect(mx / mn >= 256.0);

    try case.finish();
}

test "qs_test_operands: dims anti-degeneracy, indices non-identity, and non-zero offset" {
    var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_0002 });
    defer case.deinit();

    // Dims of 1 or equal dims rejected without tags.
    try std.testing.expectError(Error.DimTooSmall, case.dims(.{ .B = 1, .D = 4 }));
    try std.testing.expectError(Error.DimTooSmall, case.dims(.{ .B = 0, .D = 4 }));
    try std.testing.expectError(Error.DuplicateDimValue, case.dims(.{ .HQ = 4, .HKV = 4 }));

    // Operand shapes refuse a dim of 1 unless authorized by `dimsAllow(..., .{ .one = ... })`.
    try std.testing.expectError(Error.DimTooSmall, case.input("bad_one_in", .float32, &.{ 1, 4 }, .{}));
    try std.testing.expectError(Error.DimTooSmall, case.output("bad_one_out", .float32, &.{ 4, 1 }, .{}));
    try std.testing.expectError(Error.DimTooSmall, case.indices("bad_one_idx", &.{ 1, 4 }, .{ .lo = 0, .hi = 4 }));

    // Allowed with compile-time typed FieldEnum exception tags (`DimsAllowFor`).
    const ok_eq = try case.dimsAllow(.{ .HQ = 4, .HKV = 4 }, .{ .equal = &.{.{ .HQ, .HKV }} });
    try std.testing.expectEqual(@as(i32, 4), ok_eq.HQ);
    // `.equal` alone does not authorize unit dims in operand shapes.
    try std.testing.expectError(Error.DimTooSmall, case.input("still_no_one", .float32, &.{ 1, 4 }, .{}));

    const ok_one = try case.dimsAllow(.{ .SQ = 1, .D = 8 }, .{ .one = &.{.SQ} });
    try std.testing.expectEqual(@as(i32, 1), ok_one.SQ);
    _ = try case.input("ok_one_in", .float32, &.{ ok_one.SQ, ok_one.D }, .{});
    // One authorized unit dim must still refuse a shape with two dims of 1.
    try std.testing.expectError(Error.DimTooSmall, case.input("too_many_ones", .float32, &.{ 1, 1, 8 }, .{}));
    // Stale `.one` and `.equal` exception tags fail closed.
    try std.testing.expectError(Error.StaleDimException, case.dimsAllow(.{ .SQ = 5, .D = 8 }, .{ .one = &.{.SQ} }));
    try std.testing.expectError(Error.StaleDimException, case.dimsAllow(.{ .HQ = 4, .HKV = 8 }, .{ .equal = &.{.{ .HQ, .HKV }} }));
    try std.testing.expectError(Error.StaleDimException, case.dimsAllow(.{ .HQ = 4, .HKV = 8 }, .{ .equal = &.{.{ .HQ, .HQ }} }));
    // Subsequent `dims()` resets authorized unit-dim budget back to 0.
    _ = try case.dims(.{ .M = 3, .N = 5 });
    try std.testing.expectError(Error.DimTooSmall, case.input("relocked_one", .float32, &.{ 1, 5 }, .{}));

    // Aligned outer strides (`stride_align = 4`) stay padded, distinct, and 4-element aligned.
    const aligned_in = try case.input("aligned4", .bfloat16, &.{ 2, 3, 5, 16 }, .{ .stride_align = 4 });
    try std.testing.expectEqual(op_contract.Layout.inner_unit, try op_contract.layoutOf(aligned_in.layout.argFacts(.bfloat16)));
    try std.testing.expectEqual(@as(i64, 0), aligned_in.tensor.strides[0] & 3);
    try std.testing.expectEqual(@as(i64, 0), aligned_in.tensor.strides[1] & 3);
    try std.testing.expectEqual(@as(i64, 0), aligned_in.tensor.strides[2] & 3);
    try std.testing.expect(aligned_in.tensor.strides[2] > 16);

    // Seeded index maps refuse `hi - lo < 2` without `.map = .literal`.
    try std.testing.expectError(Error.InvalidRange, case.indices("narrow", &.{ 2, 3 }, .{ .lo = 0, .hi = 1 }));
    const lit_idx = try case.indices("narrow_lit", &.{ 2, 3 }, .{
        .lo = 0,
        .hi = 1,
        .map = .{ .literal = &.{ 0, 0, 0, 0, 0, 0 } },
    });
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 0, 0, 0 }, try lit_idx.logical(i32));

    // Seeded index maps never return constant, identity, or step-1 ramp across 64 seeds (both n=2 and n=6).
    for (0..64) |i| {
        const neg = (i % 2 == 0);
        const idx6 = try case.indices("idx6", &.{ 2, 3 }, .{ .lo = 0, .hi = 2, .negative = neg });
        const vals6 = try idx6.logical(i32);
        try std.testing.expect(!isConstant(vals6));
        try std.testing.expect(!isIdentityOrStep1Ramp(vals6));
        var has_neg = false;
        for (vals6) |v| {
            if (neg and v == -1) {
                has_neg = true;
            } else {
                try std.testing.expect(v >= 0 and v < 2);
            }
        }
        if (neg) try std.testing.expect(has_neg);

        const idx2 = try case.indices("idx2", &.{2}, .{ .lo = 0, .hi = 2, .negative = neg });
        const vals2 = try idx2.logical(i32);
        try std.testing.expect(!isConstant(vals2));
        try std.testing.expect(!isIdentityOrStep1Ramp(vals2));
    }

    // Scalar offsets refuse 0 and stay in [lo, hi).
    try std.testing.expectError(Error.InvalidOffset, case.offset("bad_zero", 0, 5));
    try std.testing.expectError(Error.InvalidOffset, case.offset("bad_empty", 3, 3));
    const off = try case.offset("causal_off", 1, 9);
    try std.testing.expect(off >= 1 and off < 9);

    try case.finish();
}

test "qs_test_operands: finish enforces full host-reference check, pad integrity, and leak token" {
    // 1. Unchecked output fails finish().
    {
        var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_0003 });
        defer case.deinit();
        _ = try case.output("o", .float32, &.{ 2, 3 }, .{});
        try std.testing.expectError(Error.UncheckedOutput, case.finish());
    }

    // 2. expectSameAs alone does NOT satisfy finish(), even when `other` IS checked by expectEqual.
    {
        var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_0004 });
        defer case.deinit();
        const o1 = try case.output("o1", .uint32, &.{ 2, 3 }, .{});
        const o2 = try case.output("o2", .uint32, &.{ 2, 3 }, .{});
        const want = [_]u32{ 11, 22, 33, 44, 55, 66 };
        for (want, 0..) |w, i| {
            const off1 = o1.logicalByteOffset(i);
            const off2 = o2.logicalByteOffset(i);
            @memcpy(o1.rawBytes()[off1 .. off1 + 4], std.mem.asBytes(&w));
            @memcpy(o2.rawBytes()[off2 .. off2 + 4], std.mem.asBytes(&w));
        }
        try o1.expectSameAs(u32, o2);
        try o2.expectEqual(u32, &want);
        try std.testing.expect(!o1.checked);
        try std.testing.expectError(Error.UncheckedOutput, case.finish());
    }

    // 3. Corrupted pad byte fails both expectEqual and finish().
    {
        var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_0005 });
        defer case.deinit();
        const o = try case.output("o", .uint16, &.{ 2, 3 }, .{});
        const want = [_]u16{ 1, 2, 3, 4, 5, 6 };
        for (want, 0..) |w, i| {
            const off = o.logicalByteOffset(i);
            @memcpy(o.rawBytes()[off .. off + 2], std.mem.asBytes(&w));
        }
        // Corrupt leading pad byte 0.
        o.rawBytes()[0] ^= 0xFF;
        try std.testing.expectError(Error.PadCorrupted, o.expectEqual(u16, &want));
        // Restore leading pad and verify expectEqual + finish pass cleanly.
        o.rawBytes()[0] = OUTPUT_PAD_BYTE;
        try o.expectEqual(u16, &want);
        try case.finish();
    }

    // 4. Omitting case.finish() leaks the 1-byte finish token (caught by allocator leak check).
    {
        const LeakCounter = struct {
            child: std.mem.Allocator,
            live_bytes: usize = 0,

            fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
                self.live_bytes += len;
                return ptr;
            }
            fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                if (!self.child.rawResize(buf, alignment, new_len, ret_addr)) return false;
                self.live_bytes = self.live_bytes - buf.len + new_len;
                return true;
            }
            fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                const ptr = self.child.rawRemap(buf, alignment, new_len, ret_addr) orelse return null;
                self.live_bytes = self.live_bytes - buf.len + new_len;
                return ptr;
            }
            fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.live_bytes -= buf.len;
                self.child.rawFree(buf, alignment, ret_addr);
            }
            fn allocator(self: *@This()) std.mem.Allocator {
                return .{
                    .ptr = self,
                    .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free },
                };
            }
        };
        var counter: LeakCounter = .{ .child = std.testing.allocator };
        var leaked_tok: ?[]u8 = null;
        {
            var case = try Case.init(null, counter.allocator(), .{ .seed = 0x5d9a_0006 });
            defer case.deinit();
            _ = try case.input("x", .float32, &.{ 2, 3 }, .{});
            leaked_tok = case.finish_token;
            // Intentionally omit `try case.finish()`.
        }
        // Exactly the 1-byte finish token remains allocated after deinit() without finish().
        try std.testing.expectEqual(@as(usize, 1), counter.live_bytes);
        counter.allocator().free(leaked_tok.?);
        try std.testing.expectEqual(@as(usize, 0), counter.live_bytes);
    }
}

test "qs_test_operands: expectEqual, expectUlp, expectNear, and expectSameAs reject wrong last logical element and non-finite mismatches" {
    var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_0007 });
    defer case.deinit();

    // Padded 2D f32 output (2x3 with padded outer stride + non-zero offset).
    const of32 = try case.output("of32", .float32, &.{ 2, 3 }, .{});
    const of32_b = try case.output("of32_b", .float32, &.{ 2, 3 }, .{});
    const base_f32 = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    for (base_f32, 0..) |v, i| {
        const off_a = of32.logicalByteOffset(i);
        @memcpy(of32.rawBytes()[off_a .. off_a + 4], std.mem.asBytes(&v));
        const off_b = of32_b.logicalByteOffset(i);
        @memcpy(of32_b.rawBytes()[off_b .. off_b + 4], std.mem.asBytes(&v));
    }

    // 1. Mutating the last logical element in `want` must be rejected by expectEqual, expectUlp, and expectNear.
    var bad_f32 = base_f32;
    const last_bits: u32 = @bitCast(base_f32[5]);
    bad_f32[5] = @bitCast(last_bits + 2); // 2 ULP away
    try std.testing.expectError(Error.ValueMismatch, of32.expectEqual(f32, &bad_f32));
    try std.testing.expectError(Error.ValueMismatch, of32.expectUlp(f32, &bad_f32, 1));
    try std.testing.expect(!of32.checked);
    // Exact 2-ULP bound passes.
    try of32.expectUlp(f32, &bad_f32, 2);
    of32.checked = false;

    var bad_near = base_f32;
    bad_near[5] = 6.02; // 0.02 off > 1e-3 + 1e-3 * 6.02
    try std.testing.expectError(Error.ValueMismatch, of32.expectNear(f32, &bad_near, 1e-3, 1e-3));
    try std.testing.expect(!of32.checked);

    // 2. Non-finite references (±inf, NaN) must NEVER pass against finite outputs (rtol == 0 or rtol > 0).
    const inf = std.math.inf(f32);
    const inf_want = [_]f32{ inf, -inf, inf, -inf, inf, -inf };
    try std.testing.expectError(Error.ValueMismatch, of32.expectNear(f32, &inf_want, 0.0, 0.0));
    try std.testing.expectError(Error.ValueMismatch, of32.expectNear(f32, &inf_want, 1e-3, 1e-3));
    const nan_want = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, std.math.nan(f32) };
    try std.testing.expectError(Error.ValueMismatch, of32.expectNear(f32, &nan_want, 1.0, 1.0));

    // Matching ±inf passes, opposite sign ±inf fails.
    const oinf = try case.output("oinf", .float32, &.{ 2, 3 }, .{});
    for (inf_want, 0..) |v, i| {
        const off = oinf.logicalByteOffset(i);
        @memcpy(oinf.rawBytes()[off .. off + 4], std.mem.asBytes(&v));
    }
    var flipped_inf = inf_want;
    flipped_inf[5] = inf; // was -inf
    try std.testing.expectError(Error.ValueMismatch, oinf.expectNear(f32, &flipped_inf, 1e-3, 1e-3));
    try oinf.expectNear(f32, &inf_want, 0.0, 0.0);

    // 3. expectSameAs rejects a single wrong last logical element.
    const off_last_b = of32_b.logicalByteOffset(5);
    const diff_v: f32 = 7.0;
    @memcpy(of32_b.rawBytes()[off_last_b .. off_last_b + 4], std.mem.asBytes(&diff_v));
    try std.testing.expectError(Error.ValueMismatch, of32.expectSameAs(f32, of32_b));

    // 4. BF16 padded 2D output: expectEqual, expectUlp (1 past max_ulp), expectNear reject last logical element.
    const obf = try case.output("obf", .bfloat16, &.{ 2, 3 }, .{});
    const base_bf = [_]u16{
        qs.f32ToBf16(1.0), qs.f32ToBf16(2.0), qs.f32ToBf16(3.0),
        qs.f32ToBf16(4.0), qs.f32ToBf16(5.0), qs.f32ToBf16(6.0),
    };
    for (base_bf, 0..) |v, i| {
        const off = obf.logicalByteOffset(i);
        @memcpy(obf.rawBytes()[off .. off + 2], std.mem.asBytes(&v));
    }
    var bad_bf = base_bf;
    bad_bf[5] = base_bf[5] + 2; // 2 BF16 ULP away
    try std.testing.expectError(Error.ValueMismatch, obf.expectEqual(u16, &bad_bf));
    try std.testing.expectError(Error.ValueMismatch, obf.expectUlp(u16, &bad_bf, 1));
    try std.testing.expectError(Error.ValueMismatch, obf.expectNear(u16, &bad_bf, 1e-3, 1e-3));
    var bf_inf = base_bf;
    bf_inf[5] = 0x7F80; // +inf in bf16
    try std.testing.expectError(Error.ValueMismatch, obf.expectNear(u16, &bf_inf, 0.0, 0.0));
    try std.testing.expectError(Error.ValueMismatch, obf.expectNear(u16, &bf_inf, 1e-3, 1e-3));
    const zero_floors = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    try std.testing.expectError(Error.ValueMismatch, obf.expectBf16Floors(&bad_bf, &zero_floors, BF16_1ULP_REL));
    try std.testing.expectError(Error.ValueMismatch, obf.expectBf16Floors(&bf_inf, &zero_floors, BF16_1ULP_REL));
    try obf.expectBf16Floors(&base_bf, &zero_floors, BF16_1ULP_REL);
    obf.checked = false;
    try std.testing.expectError(Error.ValueMismatch, obf.expectBf16Rel(&bad_bf, BF16_1ULP_REL));
    try std.testing.expectError(Error.ValueMismatch, obf.expectBf16Rel(&bf_inf, BF16_1ULP_REL));
    try obf.expectBf16Rel(&base_bf, BF16_1ULP_REL);
    obf.checked = false;

    // 5. FP32 floor & relative checks reject wrong values and ±inf mismatch.
    try std.testing.expectError(Error.ValueMismatch, of32.expectF32Floors(&bad_near, &zero_floors, MOE_ROUTE_F32_REL));
    try std.testing.expectError(Error.ValueMismatch, of32.expectF32Floors(&inf_want, &zero_floors, MOE_ROUTE_F32_REL));
    try of32.expectF32Floors(&base_f32, &zero_floors, MOE_ROUTE_F32_REL);
    of32.checked = false;
    try std.testing.expectError(Error.ValueMismatch, of32.expectF32Rel(&bad_near, MOE_ROUTE_F32_REL));
    try of32.expectF32Rel(&base_f32, MOE_ROUTE_F32_REL);
    of32.checked = false;

    // 6. expectI8Tol and expectAllNan reject mismatches and pass valid operands.
    const oi8 = try case.output("oi8", .int8, &.{ 2, 3 }, .{});
    const base_i8 = [_]i8{ -127, -5, 0, 7, 42, 127 };
    for (base_i8, 0..) |v, i| {
        const off = oi8.logicalByteOffset(i);
        oi8.rawBytes()[off] = @bitCast(v);
    }
    var bad_i8 = base_i8;
    bad_i8[5] = 125;
    try std.testing.expectError(Error.ValueMismatch, oi8.expectI8Tol(&bad_i8, 1));
    var near_i8 = base_i8;
    near_i8[5] = 126;
    try oi8.expectI8Tol(&near_i8, 1);

    const onan = try case.output("onan", .bfloat16, &.{ 2, 3 }, .{});
    for (0..6) |i| {
        const off = onan.logicalByteOffset(i);
        const bits: u16 = if (i == 5) qs.f32ToBf16(1.0) else 0x7FC0;
        @memcpy(onan.rawBytes()[off .. off + 2], std.mem.asBytes(&bits));
    }
    try std.testing.expectError(Error.ValueMismatch, onan.expectAllNan());
    const nan_bits: u16 = 0x7FC0;
    const off_nan5 = onan.logicalByteOffset(5);
    @memcpy(onan.rawBytes()[off_nan5 .. off_nan5 + 2], std.mem.asBytes(&nan_bits));
    try onan.expectAllNan();

    // Mark all outputs checked with their true values and finish cleanly.
    try std.testing.expect(rmsNormFloor(2048, 2.0) > 0.0 and rmsNormFloor(2048, 2.0) < 1e-3);
    try of32.expectEqual(f32, &base_f32);
    var want_b = base_f32;
    want_b[5] = diff_v;
    try of32_b.expectEqual(f32, &want_b);
    try obf.expectEqual(u16, &base_bf);
    try case.finish();
}

test "qs_test_operands (#962): Operand.logical checkAllAllocationFailures has no leak" {
    const Scenario = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var case = try Case.init(null, alloc, .{ .seed = 0x5d9a_0962 });
            defer {
                if (case.finish_token) |tok| {
                    alloc.free(tok);
                    case.finish_token = null;
                }
                case.deinit();
            }
            const inp = try case.input("x", .float32, &.{ 2, 3 }, .{});
            _ = try inp.logical(f32);
            try case.finish();
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Scenario.run, .{});
}

test "qs_test_operands: every expect* method rejects corrupted pad bytes" {
    var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_0008 });
    defer case.deinit();

    const zero_floors = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

    // Padded f32 outputs for expectEqual, expectUlp, expectNear, expectF32Floors, expectF32Rel, expectSameAs.
    const of32 = try case.output("pad_f32", .float32, &.{ 2, 3 }, .{});
    const of32_b = try case.output("pad_f32_b", .float32, &.{ 2, 3 }, .{});
    const base_f32 = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    for (base_f32, 0..) |v, i| {
        const oa = of32.logicalByteOffset(i);
        const ob = of32_b.logicalByteOffset(i);
        @memcpy(of32.rawBytes()[oa .. oa + 4], std.mem.asBytes(&v));
        @memcpy(of32_b.rawBytes()[ob .. ob + 4], std.mem.asBytes(&v));
    }
    const saved_f32 = of32.rawBytes()[0];
    of32.rawBytes()[0] ^= 0xFF;
    try std.testing.expectError(Error.PadCorrupted, of32.expectEqual(f32, &base_f32));
    try std.testing.expectError(Error.PadCorrupted, of32.expectUlp(f32, &base_f32, 1));
    try std.testing.expectError(Error.PadCorrupted, of32.expectNear(f32, &base_f32, 1e-3, 1e-3));
    try std.testing.expectError(Error.PadCorrupted, of32.expectF32Floors(&base_f32, &zero_floors, MOE_ROUTE_F32_REL));
    try std.testing.expectError(Error.PadCorrupted, of32.expectF32Rel(&base_f32, MOE_ROUTE_F32_REL));
    try std.testing.expectError(Error.PadCorrupted, of32.expectSameAs(f32, of32_b));
    try std.testing.expect(!of32.checked);
    of32.rawBytes()[0] = saved_f32;
    // Also verify expectSameAs checks `other`'s pads.
    const saved_f32_b = of32_b.rawBytes()[0];
    of32_b.rawBytes()[0] ^= 0xFF;
    try std.testing.expectError(Error.PadCorrupted, of32.expectSameAs(f32, of32_b));
    of32_b.rawBytes()[0] = saved_f32_b;
    try of32.expectEqual(f32, &base_f32);
    try of32_b.expectEqual(f32, &base_f32);

    // Padded bf16 output for expectUlp, expectNear, expectBf16Floors, expectBf16Rel.
    const obf = try case.output("pad_bf16", .bfloat16, &.{ 2, 3 }, .{});
    const base_bf = [_]u16{
        qs.f32ToBf16(1.0), qs.f32ToBf16(2.0), qs.f32ToBf16(3.0),
        qs.f32ToBf16(4.0), qs.f32ToBf16(5.0), qs.f32ToBf16(6.0),
    };
    for (base_bf, 0..) |v, i| {
        const off = obf.logicalByteOffset(i);
        @memcpy(obf.rawBytes()[off .. off + 2], std.mem.asBytes(&v));
    }
    const saved_bf = obf.rawBytes()[0];
    obf.rawBytes()[0] ^= 0xFF;
    try std.testing.expectError(Error.PadCorrupted, obf.expectUlp(u16, &base_bf, 1));
    try std.testing.expectError(Error.PadCorrupted, obf.expectNear(u16, &base_bf, 1e-3, 1e-3));
    try std.testing.expectError(Error.PadCorrupted, obf.expectBf16Floors(&base_bf, &zero_floors, BF16_1ULP_REL));
    try std.testing.expectError(Error.PadCorrupted, obf.expectBf16Rel(&base_bf, BF16_1ULP_REL));
    try std.testing.expect(!obf.checked);
    obf.rawBytes()[0] = saved_bf;
    try obf.expectEqual(u16, &base_bf);

    // Padded f16 output for expectF16Floors (pad corruption, value mismatch, NaN, ±inf).
    const of16 = try case.output("pad_f16", .float16, &.{ 2, 3 }, .{});
    const base_f16 = [_]u16{
        @bitCast(@as(f16, 1.0)), @bitCast(@as(f16, 2.0)), @bitCast(@as(f16, 3.0)),
        @bitCast(@as(f16, 4.0)), @bitCast(@as(f16, 5.0)), @bitCast(@as(f16, 6.0)),
    };
    for (base_f16, 0..) |v, i| {
        const off = of16.logicalByteOffset(i);
        @memcpy(of16.rawBytes()[off .. off + 2], std.mem.asBytes(&v));
    }
    const saved_f16 = of16.rawBytes()[0];
    of16.rawBytes()[0] ^= 0xFF;
    try std.testing.expectError(Error.PadCorrupted, of16.expectF16Floors(&base_f16, &zero_floors, F16_1ULP_REL));
    try std.testing.expect(!of16.checked);
    of16.rawBytes()[0] = saved_f16;
    var bad_f16 = base_f16;
    bad_f16[0] = @bitCast(@as(f16, 1.5));
    try std.testing.expectError(Error.ValueMismatch, of16.expectF16Floors(&bad_f16, &zero_floors, F16_1ULP_REL));
    bad_f16[0] = 0x7E00; // NaN
    try std.testing.expectError(Error.ValueMismatch, of16.expectF16Floors(&bad_f16, &zero_floors, F16_1ULP_REL));
    bad_f16[0] = 0x7C00; // +inf vs 1.0
    try std.testing.expectError(Error.ValueMismatch, of16.expectF16Floors(&bad_f16, &zero_floors, F16_1ULP_REL));
    try of16.expectF16Floors(&base_f16, &zero_floors, F16_1ULP_REL);

    // Padded i8 output for expectI8Tol.
    const oi8 = try case.output("pad_i8", .int8, &.{ 2, 3 }, .{});
    const base_i8 = [_]i8{ -127, -5, 0, 7, 42, 127 };
    for (base_i8, 0..) |v, i| oi8.rawBytes()[oi8.logicalByteOffset(i)] = @bitCast(v);
    const saved_i8 = oi8.rawBytes()[0];
    oi8.rawBytes()[0] ^= 0xFF;
    try std.testing.expectError(Error.PadCorrupted, oi8.expectI8Tol(&base_i8, 1));
    try std.testing.expect(!oi8.checked);
    oi8.rawBytes()[0] = saved_i8;
    try oi8.expectI8Tol(&base_i8, 0);

    // Padded NaN output for expectAllNan.
    const onan = try case.output("pad_nan", .bfloat16, &.{ 2, 3 }, .{});
    const nan_bits: u16 = 0x7FC0;
    for (0..6) |i| {
        const off = onan.logicalByteOffset(i);
        @memcpy(onan.rawBytes()[off .. off + 2], std.mem.asBytes(&nan_bits));
    }
    const saved_nan = onan.rawBytes()[0];
    onan.rawBytes()[0] ^= 0xFF;
    try std.testing.expectError(Error.PadCorrupted, onan.expectAllNan());
    try std.testing.expect(!onan.checked);
    onan.rawBytes()[0] = saved_nan;
    try onan.expectAllNan();

    try case.finish();
}

test "qs_test_operands: metadataTensor and non-ramp/range qwen4 helpers" {
    const mt = try metadataTensor(&.{ 2, 16 }, .bfloat16);
    try std.testing.expectEqual(@as(u8, 2), mt.ndim);
    try std.testing.expectEqual(@as(i32, 2), mt.shape[0]);
    try std.testing.expectEqual(@as(i32, 16), mt.shape[1]);
    try std.testing.expect(mt.mtlBuf() == null);

    var pos: [16]i32 = undefined;
    try fillI32Positions(&pos, 1, 2048, 0xA02_6000);
    var pos_ramp = true;
    var pos_const = true;
    for (pos, 0..) |v, i| {
        try std.testing.expect(v >= 1 and v < 2048);
        if (v != pos[0]) pos_const = false;
        if (v != pos[0] + @as(i32, @intCast(i))) pos_ramp = false;
    }
    try std.testing.expect(!pos_const);
    try std.testing.expect(!pos_ramp);
    try std.testing.expectError(Error.InvalidRange, fillI32Positions(&pos, 10, 10, 1));

    var slots: [8]i32 = undefined;
    try fillI32UniqueRange(&slots, 0, 64, 0x901_4400);
    var slot_ramp = true;
    for (slots, 0..) |v, i| {
        try std.testing.expect(v >= 0 and v < 64);
        if (v != slots[0] + @as(i32, @intCast(i))) slot_ramp = false;
        for (slots[0..i]) |prev| try std.testing.expect(prev != v);
    }
    try std.testing.expect(!slot_ramp);
    try std.testing.expectError(Error.InvalidRange, fillI32UniqueRange(&slots, 0, 4, 1));

    var dec: [32]f32 = undefined;
    try fillF32Range(&dec, 0.5, 0.99, 0x901_8300);
    var dec_const = true;
    for (dec) |v| {
        try std.testing.expect(v >= 0.5 and v < 0.99);
        if (v != dec[0]) dec_const = false;
    }
    try std.testing.expect(!dec_const);
    try std.testing.expectError(Error.InvalidRange, fillF32Range(&dec, 1.0, 0.5, 1));
}

test "qs_test_operands: literal_i8 round-trip and dtype guard" {
    var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_1808 });
    defer case.deinit();
    const vals = [_]i8{ -128, -1, 0, 1, 42, 127 };
    const op = try case.input("i8_lit", .int8, &.{ 2, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i8 = &vals },
    });
    try std.testing.expectEqualSlices(i8, &vals, try op.logical(i8));
    try std.testing.expectError(Error.UnsupportedDType, case.input("bad_dt", .uint8, &.{ 2, 3 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i8 = &vals },
    }));
    try std.testing.expectError(Error.LiteralLengthMismatch, case.input("bad_len", .int8, &.{ 2, 2 }, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i8 = &vals },
    }));
    try case.finish();
}

test "qs_test_operands: literal_bool/i16/f16, mlxScalar, and mlxEmpty guards" {
    var case = try Case.init(null, std.testing.allocator, .{ .seed = 0x5d9a_1809 });
    defer case.deinit();

    const bools = [_]bool{ true, false, true };
    const b_op = try case.input("b_lit", .bool_, &.{3}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_bool = &bools },
    });
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 1 }, try b_op.logical(u8));
    try std.testing.expectError(Error.UnsupportedDType, case.input("b_bad", .uint8, &.{3}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_bool = &bools },
    }));

    const i16s = [_]i16{ -32768, -4, 0, 7, 32767 };
    const i16_op = try case.input("i16_lit", .int16, &.{5}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i16 = &i16s },
    });
    try std.testing.expectEqualSlices(i16, &i16s, try i16_op.logical(i16));
    try std.testing.expectError(Error.UnsupportedDType, case.input("i16_bad", .uint16, &.{5}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_i16 = &i16s },
    }));

    const f16s = [_]f16{ -1.5, 0.25, 3.0 };
    const f16_op = try case.input("f16_lit", .float16, &.{3}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f16 = &f16s },
    });
    const got_f16_bits = try f16_op.logical(u16);
    for (f16s, got_f16_bits) |w, g| try std.testing.expectEqual(@as(u16, @bitCast(w)), g);
    try std.testing.expectError(Error.UnsupportedDType, case.input("f16_bad", .bfloat16, &.{3}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f16 = &f16s },
    }));

    // mlxScalar works without inflating allowed_unit_dims.
    const sc = try case.mlxScalar("sc", .float32, .{ .literal_f32 = &.{1.75} });
    try std.testing.expectEqualSlices(f32, &.{1.75}, try sc.logical(f32));
    try std.testing.expectError(Error.DimTooSmall, case.input("unit_rejected", .float32, &.{1}, .{}));

    // mlxEmpty requires at least one zero dim and non-negative dims.
    _ = try case.mlxEmpty("empty_1d", .float32, &.{0});
    _ = try case.mlxEmpty("empty_2d", .float32, &.{ 2, 0 });
    try std.testing.expectError(Error.InvalidShape, case.mlxEmpty("not_empty", .float32, &.{2}));
    try std.testing.expectError(Error.InvalidShape, case.mlxEmpty("neg_dim", .float32, &.{ -1, 0 }));
    try std.testing.expectError(Error.InvalidShape, case.mlxEmpty("zero_rank", .float32, &.{}));

    try case.finish();
}
