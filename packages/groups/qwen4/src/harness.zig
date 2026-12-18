// SPDX-License-Identifier: Apache-2.0
//! Shared MLX-free, timing-free acceptance harness for `packages/groups/qwen4/`.
//!
//! Owns:
//!   - The canonical 26-row class-A ID ledger (`ALL_CLASS_A_IDS`, `QWEN4_FUS_RAN` / `QWEN4_FUS_MISSING`).
//!   - Deterministic seeded operand generators (`normal` + `wide` dynamic range) on Quicksilver `Buffer`/`Tensor`.
//!   - Exact raw-byte bit-for-bit comparison (`BitCmp`, `compareTensorsBitExact`).
//!   - Single-command-buffer Metal submission (`submitOne`, using `beginCommandBuffer(true)` so
//!     `microbench/gputime` swizzles it directly in `qwen4-fus-bench`).
//!   - Automated SHA-256 verification of all copied reference blobs against `reference/PROVENANCE.tsv`.
//!   - `ParityRunner` (correctness-only runner used by `qwen4-fus-parity`, zero timing imports).

const std = @import("std");
const qs = @import("quicksilver");
const build_opts = @import("qwen4_build_opts");

pub const PIN_PLUGINS = "14cc232bc1b02387c3b3c9760f0a538486e45145";
pub const PIN_TURBONAX = "9392872688c4f6f79f021165c8f8227e6983b8bc";
pub const PIN_KIT = "7fbc9abe35457b0450fd84c66c46d2a3fc8049d1";
pub const PIN_LLM_TEST_INFRA = build_opts.pin_llm_test_infra;

pub const ALL_CLASS_A_IDS = [_][]const u8{
    "EPI-01", "LIN-01", "LIN-03", "MOE-02", "MOE-06", "MOE-15", "MOE-19",
    "ATT-02", "ATT-04", "ATT-17", "DRF-01", "DRF-02", "DRF-04", "DRF-05",
    "DRF-06", "DRF-07", "DRF-10", "DRF-11", "HEAD-04", "SMP-05", "SMP-06",
    "SMP-07", "MTP-01", "KIT-02", "QS-01",  "QS-02",
};

// ── Process-wide 26-ID coverage ledger ───────────────────────────────────────

var ran_mask: u32 = 0;
var ran_atexit_installed: bool = false;
var pins_printed: bool = false;
extern "c" fn atexit(f: *const fn () callconv(.c) void) c_int;

fn printRanSummary() callconv(.c) void {
    var count: usize = 0;
    for (0..ALL_CLASS_A_IDS.len) |i| {
        if ((ran_mask & (@as(u32, 1) << @intCast(i))) != 0) count += 1;
    }
    std.debug.print("QWEN4_FUS_RAN {d}/{d}:", .{ count, ALL_CLASS_A_IDS.len });
    if (count == 0) {
        std.debug.print(" none\n", .{});
    } else {
        var first = true;
        for (ALL_CLASS_A_IDS, 0..) |id, i| {
            if ((ran_mask & (@as(u32, 1) << @intCast(i))) != 0) {
                std.debug.print("{s}{s}", .{ if (first) " " else ",", id });
                first = false;
            }
        }
        std.debug.print("\n", .{});
    }
    std.debug.print("QWEN4_FUS_MISSING", .{});
    if (count == ALL_CLASS_A_IDS.len) {
        std.debug.print(" none\n", .{});
    } else {
        var first = true;
        for (ALL_CLASS_A_IDS, 0..) |id, i| {
            if ((ran_mask & (@as(u32, 1) << @intCast(i))) == 0) {
                std.debug.print("{s}{s}", .{ if (first) " " else ",", id });
                first = false;
            }
        }
        std.debug.print("\n", .{});
    }
}

pub fn installRanAtexit() void {
    if (!ran_atexit_installed) {
        ran_atexit_installed = true;
        _ = atexit(printRanSummary);
    }
}

pub fn printPinsOnce(mode_tag: []const u8) void {
    if (!pins_printed) {
        pins_printed = true;
        std.debug.print(
            "QWEN4_FUS_PINS mode={s} plugins={s} turbonax={s} kit={s} llm_test_infra={s}\n",
            .{ mode_tag, PIN_PLUGINS, PIN_TURBONAX, PIN_KIT, PIN_LLM_TEST_INFRA },
        );
    }
}

pub fn recordRanId(id: []const u8, pairs: usize) void {
    installRanAtexit();
    for (ALL_CLASS_A_IDS, 0..) |known, i| {
        if (std.mem.eql(u8, known, id)) {
            ran_mask |= (@as(u32, 1) << @intCast(i));
            std.debug.print("QWEN4_FUS_ID {s} status=ok pairs={d}\n", .{ id, pairs });
            return;
        }
    }
    @panic("qwen4_fus: unknown class-A row id");
}

/// Returns true iff the #525 stock MLX wheel oracle directory is provided via `QS_MLX_WHEEL_ORACLE`.
/// The 5 `.mlx`-order rows (`DRF-01`, `DRF-02`, `DRF-10`, `DRF-11`, `MTP-01`) skip cleanly when
/// absent so the MLX-free parity/bench targets never compare Quicksilver against itself.
pub fn wheelOraclePath() ?[]const u8 {
    const raw = std.c.getenv("QS_MLX_WHEEL_ORACLE") orelse return null;
    const s = std.mem.span(raw);
    if (s.len == 0) return null;
    return s;
}

// ── Automated PROVENANCE.tsv SHA-256 verification ────────────────────────────

pub fn expectedPinForRepo(source_repo: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, source_repo, "davidtai/plugins")) return PIN_PLUGINS;
    if (std.mem.eql(u8, source_repo, "davidtai/turbonax")) return PIN_TURBONAX;
    if (std.mem.eql(u8, source_repo, "ddalcu/mlx-serve")) return PIN_KIT;
    return null;
}

pub const RefBlob = struct {
    local_path: []const u8,
    bytes: []const u8,
};

pub fn verifyProvenance(blobs: []const RefBlob, provenance_tsv: []const u8) !void {
    return verifyProvenanceWithLog(blobs, provenance_tsv, true);
}

fn verifyProvenanceWithLog(blobs: []const RefBlob, provenance_tsv: []const u8, log_errors: bool) !void {
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var matched_blobs: [64]bool = @splat(false);
    if (blobs.len > matched_blobs.len) return error.TooManyRefBlobs;

    var line_it = std.mem.splitScalar(u8, provenance_tsv, '\n');
    const header = line_it.next() orelse return error.MissingProvenanceHeader;
    if (!std.mem.eql(u8, std.mem.trimEnd(u8, header, "\r"), "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256\trows")) {
        return error.InvalidProvenanceHeader;
    }

    var row_count: usize = 0;
    while (line_it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;

        var fields = std.mem.splitScalar(u8, line, '\t');
        const local_path = fields.next() orelse return error.MalformedProvenanceRow;
        const source_repo = fields.next() orelse return error.MalformedProvenanceRow;
        const commit_sha = fields.next() orelse return error.MalformedProvenanceRow;
        const source_path = fields.next() orelse return error.MalformedProvenanceRow;
        const license = fields.next() orelse return error.MalformedProvenanceRow;
        const expected_hex = fields.next() orelse return error.MalformedProvenanceRow;
        const rows_col = fields.next() orelse return error.MalformedProvenanceRow;
        if (fields.next() != null) return error.MalformedProvenanceRow;

        if (source_repo.len == 0 or source_path.len == 0 or license.len == 0 or rows_col.len == 0) {
            return error.MalformedProvenanceRow;
        }
        if (commit_sha.len != 40 or expected_hex.len != 64) {
            return error.MalformedProvenanceRow;
        }
        const expected_pin = expectedPinForRepo(source_repo) orelse {
            if (log_errors) std.debug.print("PROVENANCE_ERROR: unknown source_repo: {s}\n", .{source_repo});
            return error.UnknownProvenanceRepo;
        };
        if (!std.mem.eql(u8, commit_sha, expected_pin)) {
            if (log_errors) std.debug.print(
                "PROVENANCE_PIN_MISMATCH {s} ({s}): expected={s} actual={s}\n",
                .{ local_path, source_repo, expected_pin, commit_sha },
            );
            return error.ProvenancePinMismatch;
        }

        var found_idx: ?usize = null;
        for (blobs, 0..) |b, idx| {
            if (std.mem.eql(u8, b.local_path, local_path)) {
                found_idx = idx;
                break;
            }
        }
        const bi = found_idx orelse {
            if (log_errors) std.debug.print("PROVENANCE_ERROR: manifest path not in embedded blobs: {s}\n", .{local_path});
            return error.MissingEmbeddedRefBlob;
        };
        if (matched_blobs[bi]) return error.DuplicateProvenanceRow;
        matched_blobs[bi] = true;

        var digest: [32]u8 = undefined;
        Sha256.hash(blobs[bi].bytes, &digest, .{});
        const actual_hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &actual_hex, expected_hex)) {
            if (log_errors) std.debug.print(
                "PROVENANCE_SHA256_MISMATCH {s}: expected={s} actual={s}\n",
                .{ local_path, expected_hex, actual_hex },
            );
            return error.ProvenanceSha256Mismatch;
        }
        row_count += 1;
    }

    if (row_count != blobs.len) return error.UnlistedEmbeddedRefBlob;
    for (blobs, 0..) |b, idx| {
        if (!matched_blobs[idx]) {
            if (log_errors) std.debug.print("PROVENANCE_ERROR: embedded blob missing from manifest: {s}\n", .{b.local_path});
            return error.UnlistedEmbeddedRefBlob;
        }
    }
}

// ── Deterministic RNG & operand builders on Quicksilver Buffer/Tensor ────────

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

pub fn allocOut(dev: qs.Device, shape: []const i32, dt: qs.DType) !OwnedTensor {
    const n = numElems(shape);
    const nbytes = @max(@as(usize, 16), n * dt.byteSize());
    var buf = try qs.Buffer.alloc(dev, nbytes);
    errdefer buf.deinit();
    const t = try qs.Tensor.initContiguous(buf.raw, 0, buf.ptr, shape, dt);
    return .{ .buf = buf, .tensor = t };
}

pub fn allocZeroOut(dev: qs.Device, shape: []const i32, dt: qs.DType) !OwnedTensor {
    var ot = try allocOut(dev, shape, dt);
    @memset(ot.bytesMut(), 0);
    return ot;
}

pub fn makeBf16(dev: qs.Device, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(dev, shape, .bfloat16);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u16).?;
    for (dst) |*v| v.* = qs.f32ToBf16(rng.nextF32(dist));
    return ot;
}

pub fn makeF32(dev: qs.Device, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(dev, shape, .float32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(f32).?;
    for (dst) |*v| v.* = rng.nextF32(dist);
    return ot;
}

pub fn makePositiveScaleF32(dev: qs.Device, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(dev, shape, .float32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(f32).?;
    for (dst) |*v| {
        const mag = @abs(rng.nextF32(dist));
        v.* = @max(mag * 0.05, 1e-4);
    }
    return ot;
}

pub fn makeInt8(dev: qs.Device, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(dev, shape, .int8);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(i8).?;
    for (dst) |*v| {
        const r: i32 = @intCast(rng.nextU64() % 255);
        v.* = @intCast(r - 127);
    }
    return ot;
}

pub fn makeU8(dev: qs.Device, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(dev, shape, .uint8);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u8).?;
    for (dst) |*v| v.* = @truncate(rng.nextU64());
    return ot;
}

pub fn makeU64(dev: qs.Device, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(dev, shape, .uint64);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u64).?;
    for (dst) |*v| v.* = rng.nextU64();
    return ot;
}

pub fn makeU32(dev: qs.Device, shape: []const i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(dev, shape, .uint32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u32).?;
    for (dst) |*v| v.* = @truncate(rng.nextU64());
    return ot;
}

pub fn makeU32Mod(dev: qs.Device, shape: []const i32, mod: u32, seed: u64) !OwnedTensor {
    var ot = try allocOut(dev, shape, .uint32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u32).?;
    for (dst) |*v| v.* = @intCast(rng.nextU64() % mod);
    return ot;
}

pub fn makeI32Mod(dev: qs.Device, shape: []const i32, mod: u32, seed: u64) !OwnedTensor {
    var ot = try allocOut(dev, shape, .int32);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(i32).?;
    for (dst) |*v| v.* = @intCast(rng.nextU64() % mod);
    return ot;
}

pub fn makeF32Fill(dev: qs.Device, shape: []const i32, val: f32) !OwnedTensor {
    var ot = try allocOut(dev, shape, .float32);
    const dst = ot.tensor.hostSlice(f32).?;
    for (dst) |*v| v.* = val;
    return ot;
}

pub fn makeI32Seq(dev: qs.Device, len: i32, start: i32, step: i32) !OwnedTensor {
    var ot = try allocOut(dev, &.{len}, .int32);
    const dst = ot.tensor.hostSlice(i32).?;
    for (dst, 0..) |*v, i| v.* = start + @as(i32, @intCast(i)) * step;
    return ot;
}

pub fn makeI32Slice(dev: qs.Device, shape: []const i32, vals: []const i32) !OwnedTensor {
    var ot = try allocOut(dev, shape, .int32);
    const dst = ot.tensor.hostSlice(i32).?;
    std.debug.assert(dst.len == vals.len);
    @memcpy(dst, vals);
    return ot;
}

pub fn makeF32Slice(dev: qs.Device, shape: []const i32, vals: []const f32) !OwnedTensor {
    var ot = try allocOut(dev, shape, .float32);
    const dst = ot.tensor.hostSlice(f32).?;
    std.debug.assert(dst.len == vals.len);
    @memcpy(dst, vals);
    return ot;
}

pub fn makeU32Slice(dev: qs.Device, shape: []const i32, vals: []const u32) !OwnedTensor {
    var ot = try allocOut(dev, shape, .uint32);
    const dst = ot.tensor.hostSlice(u32).?;
    std.debug.assert(dst.len == vals.len);
    @memcpy(dst, vals);
    return ot;
}

pub fn makeF32Scalar(dev: qs.Device, val: f32) !OwnedTensor {
    return makeF32Slice(dev, &.{1}, &.{val});
}

pub fn makeF32Scalar0D(dev: qs.Device, val: f32) !OwnedTensor {
    var ot = try allocOut(dev, &.{}, .float32);
    ot.tensor.hostSlice(f32).?[0] = val;
    return ot;
}

pub fn makeI32Scalar(dev: qs.Device, val: i32) !OwnedTensor {
    return makeI32Slice(dev, &.{1}, &.{val});
}

pub fn makeI32Scalar0D(dev: qs.Device, val: i32) !OwnedTensor {
    var ot = try allocOut(dev, &.{}, .int32);
    ot.tensor.hostSlice(i32).?[0] = val;
    return ot;
}

pub fn makeBoolMask(dev: qs.Device, len: i32, seed: u64) !OwnedTensor {
    var ot = try allocOut(dev, &.{len}, .bool_);
    var rng = Rng.init(seed);
    const dst = ot.tensor.hostSlice(u8).?;
    for (dst) |*v| v.* = if ((rng.nextU64() % 20) == 0) 1 else 0;
    return ot;
}

pub fn makeBoolZeros(dev: qs.Device, len: i32) !OwnedTensor {
    return allocZeroOut(dev, &.{len}, .bool_);
}

/// Unique-per-row expert indices `[m_rows * topk]` u32 (matching real router top-k output).
pub fn makeUniqueTopkIndsU32(dev: qs.Device, m_rows: i32, topk: i32, num_experts: u32, seed: u64) !OwnedTensor {
    const total: i32 = m_rows * topk;
    var ot = try allocOut(dev, &.{total}, .uint32);
    const dst = ot.tensor.hostSlice(u32).?;
    var rng = Rng.init(seed);
    var r: usize = 0;
    const mr: usize = @intCast(m_rows);
    const tk: usize = @intCast(topk);
    while (r < mr) : (r += 1) {
        var k: usize = 0;
        while (k < tk) : (k += 1) {
            while (true) {
                const cand: u32 = @intCast(rng.nextU64() % num_experts);
                var dup = false;
                for (0..k) |j| {
                    if (dst[r * tk + j] == cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    dst[r * tk + k] = cand;
                    break;
                }
            }
        }
    }
    return ot;
}

// ── Exact raw-byte bit-for-bit comparison ────────────────────────────────────

pub const BitCmp = struct {
    same: bool,
    first_mismatch_byte: ?usize = null,
    total_bytes: usize = 0,
    ctrl_sha: [32]u8 = @splat(0),
};

pub fn compareBytesBitExact(a: []const u8, b: []const u8) BitCmp {
    var ctrl_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(a, &ctrl_sha, .{});
    if (a.len != b.len) {
        return .{ .same = false, .first_mismatch_byte = @min(a.len, b.len), .total_bytes = @max(a.len, b.len), .ctrl_sha = ctrl_sha };
    }
    for (a, b, 0..) |ba, bb, idx| {
        if (ba != bb) {
            return .{ .same = false, .first_mismatch_byte = idx, .total_bytes = a.len, .ctrl_sha = ctrl_sha };
        }
    }
    return .{ .same = true, .first_mismatch_byte = null, .total_bytes = a.len, .ctrl_sha = ctrl_sha };
}

pub fn compareTensorsBitExact(a: OwnedTensor, b: OwnedTensor) BitCmp {
    return compareBytesBitExact(a.bytes(), b.bytes());
}

pub fn mergeCmp(a: BitCmp, b: BitCmp) BitCmp {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(&a.ctrl_sha);
    h.update(&b.ctrl_sha);
    var merged_sha: [32]u8 = undefined;
    h.final(&merged_sha);
    return .{
        .same = a.same and b.same,
        .first_mismatch_byte = a.first_mismatch_byte orelse b.first_mismatch_byte,
        .total_bytes = a.total_bytes + b.total_bytes,
        .ctrl_sha = merged_sha,
    };
}

// ── Direct Quicksilver Metal submission ──────────────────────────────────────

/// Submit one compute command buffer (unretained references so microbench/gputime swizzles it)
/// and wait for completion.
pub fn submitOne(
    ctx: *qs.Context,
    args: anytype,
    comptime encode_fn: fn (@TypeOf(args), *qs.Encoder) anyerror!void,
) !void {
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try encode_fn(args, &enc);
    enc.end();
    _ = try cb.commitAndWait();
}

/// Candidate stub router until each FUS-2 PR swaps in its real kernel-group candidate.
pub fn candidateStubSubmit(
    comptime row_tag: []const u8,
    ctx: anytype,
    comptime fn_impl: fn (@TypeOf(ctx)) anyerror!void,
) anyerror!void {
    _ = row_tag;
    return fn_impl(ctx);
}

// ── ParityRunner (zero timing code, used by `qwen4-fus-parity`) ──────────────

pub const ParityRunner = struct {
    pub const is_bench = false;

    pub fn beginRow(id: []const u8) !void {
        installRanAtexit();
        printPinsOnce("parity");
        std.debug.print("qwen4_fus_parity {s}: start\n", .{id});
    }

    pub fn endRow(id: []const u8, pairs: usize) !void {
        recordRanId(id, pairs);
    }

    pub fn runPair(
        key: []const u8,
        dtype: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) BitCmp,
    ) !void {
        try run_ctrl(ctx);
        try run_cand(ctx);
        const cmp = check_last(ctx);
        const sha_hex = std.fmt.bytesToHex(cmp.ctrl_sha, .lower);
        std.debug.print(
            "PARITYROW key={s} dtype={s} arm=candidate_stub bits={s} bytes={d} ctrl_sha={s}\n",
            .{ key, dtype, if (cmp.same) "same" else "differ", cmp.total_bytes, sha_hex },
        );
        if (!cmp.same) {
            std.debug.print(
                "PARITY_FAIL key={s} first_mismatch_byte={?d}\n",
                .{ key, cmp.first_mismatch_byte },
            );
            return error.ParityBitMismatch;
        }
    }
};

test "qwen4_fus: PROVENANCE.tsv verifier catches tampered blob, missing/unlisted/duplicate/malformed rows" {
    const blob_a = "kernel void a() {}\n";
    var digest_a: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(blob_a, &digest_a, .{});
    const hex_a = std.fmt.bytesToHex(digest_a, .lower);
    const sha40 = "0123456789abcdef0123456789abcdef01234567";

    const good_tsv = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256\trows\n" ++
        "reference/a.metal\tdavidtai/plugins\t" ++ PIN_PLUGINS ++ "\tsrc/a.metal\tMIT\t" ++ hex_a ++ "\tROW-1\n";
    try verifyProvenance(&.{.{ .local_path = "reference/a.metal", .bytes = blob_a }}, good_tsv);

    // 1. Tampered blob bytes -> ProvenanceSha256Mismatch.
    try std.testing.expectError(
        error.ProvenanceSha256Mismatch,
        verifyProvenanceWithLog(&.{.{ .local_path = "reference/a.metal", .bytes = "kernel void a() { }\n" }}, good_tsv, false),
    );
    // 2. Unlisted embedded blob -> UnlistedEmbeddedRefBlob.
    try std.testing.expectError(
        error.UnlistedEmbeddedRefBlob,
        verifyProvenanceWithLog(&.{
            .{ .local_path = "reference/a.metal", .bytes = blob_a },
            .{ .local_path = "reference/extra.metal", .bytes = blob_a },
        }, good_tsv, false),
    );
    // 3. Manifest row missing from embedded blobs -> MissingEmbeddedRefBlob.
    try std.testing.expectError(
        error.MissingEmbeddedRefBlob,
        verifyProvenanceWithLog(&.{}, good_tsv, false),
    );
    // 4. Duplicate manifest row -> DuplicateProvenanceRow.
    const dup_tsv = good_tsv ++ "reference/a.metal\tdavidtai/plugins\t" ++ PIN_PLUGINS ++ "\tsrc/a.metal\tMIT\t" ++ hex_a ++ "\tROW-1\n";
    try std.testing.expectError(
        error.DuplicateProvenanceRow,
        verifyProvenanceWithLog(&.{.{ .local_path = "reference/a.metal", .bytes = blob_a }}, dup_tsv, false),
    );
    // 5. Unknown repo or drifted commit pin -> UnknownProvenanceRepo / ProvenancePinMismatch.
    const unknown_repo_tsv = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256\trows\n" ++
        "reference/a.metal\tunknown/repo\t" ++ sha40 ++ "\tsrc/a.metal\tMIT\t" ++ hex_a ++ "\tROW-1\n";
    try std.testing.expectError(
        error.UnknownProvenanceRepo,
        verifyProvenanceWithLog(&.{.{ .local_path = "reference/a.metal", .bytes = blob_a }}, unknown_repo_tsv, false),
    );
    const drifted_pin_tsv = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256\trows\n" ++
        "reference/a.metal\tdavidtai/plugins\t" ++ sha40 ++ "\tsrc/a.metal\tMIT\t" ++ hex_a ++ "\tROW-1\n";
    try std.testing.expectError(
        error.ProvenancePinMismatch,
        verifyProvenanceWithLog(&.{.{ .local_path = "reference/a.metal", .bytes = blob_a }}, drifted_pin_tsv, false),
    );
    // 6. Bad header / short SHA / extra tab -> error.
    try std.testing.expectError(
        error.InvalidProvenanceHeader,
        verifyProvenanceWithLog(&.{}, "bad_header\n", false),
    );
    const bad_sha_tsv = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256\trows\n" ++
        "reference/a.metal\tdavidtai/plugins\tshortsha\tsrc/a.metal\tMIT\t" ++ hex_a ++ "\tROW-1\n";
    try std.testing.expectError(
        error.MalformedProvenanceRow,
        verifyProvenanceWithLog(&.{.{ .local_path = "reference/a.metal", .bytes = blob_a }}, bad_sha_tsv, false),
    );

    // BitCmp catches single-bit and length differences.
    const same = compareBytesBitExact("abcd", "abcd");
    try std.testing.expect(same.same);
    try std.testing.expectEqual(@as(?usize, null), same.first_mismatch_byte);
    const diff = compareBytesBitExact("abcd", "abce");
    try std.testing.expect(!diff.same);
    try std.testing.expectEqual(@as(?usize, 3), diff.first_mismatch_byte);
    const len_diff = compareBytesBitExact("abc", "abcd");
    try std.testing.expect(!len_diff.same);
    try std.testing.expectEqual(@as(?usize, 3), len_diff.first_mismatch_byte);
}
