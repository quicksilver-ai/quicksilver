// SPDX-License-Identifier: Apache-2.0
//! Standalone direct-ROCr HSA unary transcendental sweep tool for AMD RDNA (#207, #310).
//!
//! Sweeps all `2^32` IEEE-754 `f32` bit patterns (`0x00000000..0xffffffff`) for one of the four
//! RDNA 3.5 unary transcendental instructions (`v_rcp_f32_e32`, `v_rsq_f32_e32`, `v_exp_f32_e32`,
//! `v_log_f32_e32`) in `256` chunks of `2^24` elements (one reused `64 MiB` coarse GPU buffer,
//! zero HIP / `libamdhip64`, zero ROCm SDK compile-time headers).
//!
//! Modes:
//!   1. Capture (`--out-table <path>`): populates the base-exponent LUT from the live GPU,
//!      streams all `2^32` outputs into `full_2p32_sha256` and lossless `QST1` runs/patches (plus
//!      2-bit `exp` small-delta), runs mandatory full-domain `selfVerify()` asserting exact
//!      agreement with `full_2p32_sha256`, and writes the verified `.bin` table to `--out-table`.
//!   2. Verify (`--verify-sha256 <64-hex>`): sweeps all `2^32` outputs on a second `gfx1151` box
//!      and verifies exact agreement with the recorded `full_2p32_sha256` (optionally also checking
//!      against `--ref-table-fd <fd>=3` to report the first disagreeing `u32` input on mismatch).
//!
//! Exit codes:
//!   0 — sweep + verification PASS
//!   1 — SHA-256 mismatch, self-verify failure, patch limit exceeded, or HSA/runtime error
//!   2 — CLI usage error
//!   3 — `libhsa-runtime64.so` unavailable (fail-closed; never treated as pass)

const std = @import("std");
const fsopen = @import("fsopen");
const kg_common = @import("quickgroup_common");
const hsa = kg_common.hsa_loader;
const tt = kg_common.transcendental_table;
const hsa_runtime = @import("rdna_hsa_runtime.zig");

const MAX_HSACO_BYTES: usize = 64 * 1024 * 1024;
const MAX_REF_TABLE_BYTES: usize = 512 * 1024 * 1024;
const DISPATCH_TIMEOUT_NS: u64 = 10_000_000_000;
const WORKGROUP_SIZE_X: u16 = 256;
pub const DEFAULT_CHUNK_LEN: u32 = 1 << 24; // 16,777,216 u32s = 64 MiB
/// Combined `runs + patches` cap: 24M * 12B (288 MiB) + 132 MiB LUT/small_delta < 512 MiB `MAX_REF_TABLE_BYTES`.
pub const DEFAULT_MAX_PATCHES: usize = 24_000_000;

/// 16-byte kernarg layout for `k_sweep_{rcp,rsq,exp,log}_f32`.
pub const SweepKernarg = extern struct {
    out_ptr: u64,
    base_u32: u32,
    count: u32,
};

comptime {
    if (@sizeOf(SweepKernarg) != 16) @compileError("SweepKernarg size mismatch");
    if (@offsetOf(SweepKernarg, "out_ptr") != 0) @compileError("out_ptr offset mismatch");
    if (@offsetOf(SweepKernarg, "base_u32") != 8) @compileError("base_u32 offset mismatch");
    if (@offsetOf(SweepKernarg, "count") != 12) @compileError("count offset mismatch");
}

pub const SweepError = hsa.HsaError || tt.TableError || error{
    InvalidConfig,
    RefTableMetadataMismatch,
    VerifySha256Mismatch,
};

pub const SweepConfig = struct {
    op: tt.UnaryOp,
    chip: tt.ChipId,
    hsaco_bytes: []const u8,
    expected_hsaco_sha256: []const u8,
    domain_bits: u32 = 32,
    chunk_len: u32 = DEFAULT_CHUNK_LEN,
    max_patches: usize = DEFAULT_MAX_PATCHES,
    /// When set, runs verify-only mode comparing the swept stream SHA-256 against this digest.
    verify_sha256: ?[]const u8 = null,
    /// Optional reference table used in verify mode to pinpoint the first disagreeing `u32` input.
    ref_table: ?*const tt.TranscendentalTable = null,
    /// Optional out-pointer populated with the first disagreeing input on `VerifySha256Mismatch`.
    mismatch_out: ?*?MismatchDetail = null,
    /// When true (and `verify_sha256 == null`), builds, self-verifies, and returns the `QST1` bytes.
    emit_table: bool = false,
};

pub const MismatchDetail = struct {
    x_u32: u32,
    expected_u32: u32,
    actual_u32: u32,
};

pub const SweepReport = struct {
    op: tt.UnaryOp,
    chip: tt.ChipId,
    domain_bits: u32,
    chunks_dispatched: u64,
    hsaco_sha256: [64]u8,
    full_sha256: [64]u8,
    table_sha256: ?[64]u8 = null,
    table_bytes: ?[]u8 = null,
    lut_count: usize = 0,
    small_delta_bytes: usize = 0,
    run_count: usize = 0,
    patch_count: usize = 0,
    total_mismatches: u64 = 0,
    first_mismatch: ?MismatchDetail = null,

    pub fn deinit(self: *SweepReport, allocator: std.mem.Allocator) void {
        if (self.table_bytes) |tb| allocator.free(tb);
        self.* = undefined;
    }
};

fn dispatchChunk(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    d_out: []u8,
    base_u32: u32,
    count: u32,
    timed_out: *bool,
) hsa.HsaError!void {
    const ka: SweepKernarg = .{
        .out_ptr = @intFromPtr(d_out.ptr),
        .base_u32 = base_u32,
        .count = count,
    };
    const workgroups_x: u32 = (count + WORKGROUP_SIZE_X - 1) / WORKGROUP_SIZE_X;
    sess.dispatchSync(
        kernel,
        .{
            .workgroups_x = workgroups_x,
            .workgroup_size_x = WORKGROUP_SIZE_X,
        },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out.* = true;
        return err;
    };
}

fn readOutputsU32(d_out: []const u8, dst: []u32) void {
    for (dst, 0..) |*slot, i| {
        slot.* = std.mem.readInt(u32, d_out[i * 4 ..][0..4], .little);
    }
}

fn captureBaseLut(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    d_out: []u8,
    op: tt.UnaryOp,
    lut: []u32,
    chunks_dispatched: *u64,
    timed_out: *bool,
) hsa.HsaError!void {
    const lut_chunk: u32 = @intCast(tt.MANTISSA_COUNT);
    std.debug.assert(d_out.len >= @as(usize, lut_chunk) * @sizeOf(u32));
    switch (op) {
        .rcp, .exp, .log => {
            // Capture `e = 127` (`0x3f80_0000 .. 0x3fff_ffff`, 2^23 elements).
            std.debug.assert(lut.len == tt.MANTISSA_COUNT);
            try dispatchChunk(sess, kernel, d_out, 0x3F80_0000, lut_chunk, timed_out);
            chunks_dispatched.* += 1;
            readOutputsU32(d_out[0 .. @as(usize, lut_chunk) * 4], lut[0..tt.MANTISSA_COUNT]);
        },
        .rsq => {
            // Capture `e = 126` (`0x3f00_0000`, even biased) and `e = 127` (`0x3f80_0000`, odd biased).
            std.debug.assert(lut.len == 2 * tt.MANTISSA_COUNT);
            try dispatchChunk(sess, kernel, d_out, 0x3F00_0000, lut_chunk, timed_out);
            chunks_dispatched.* += 1;
            readOutputsU32(d_out[0 .. @as(usize, lut_chunk) * 4], lut[0..tt.MANTISSA_COUNT]);
            try dispatchChunk(sess, kernel, d_out, 0x3F80_0000, lut_chunk, timed_out);
            chunks_dispatched.* += 1;
            readOutputsU32(d_out[0 .. @as(usize, lut_chunk) * 4], lut[tt.MANTISSA_COUNT .. 2 * tt.MANTISSA_COUNT]);
        },
    }
}

pub fn runSweep(
    allocator: std.mem.Allocator,
    rt: hsa.HsaRuntime,
    cfg: SweepConfig,
) SweepError!SweepReport {
    if (cfg.domain_bits == 0 or cfg.domain_bits > 32) return SweepError.InvalidConfig;
    if (cfg.chunk_len == 0 or (cfg.chunk_len & (cfg.chunk_len - 1)) != 0) return SweepError.InvalidConfig;
    const total_u64: u64 = @as(u64, 1) << @intCast(cfg.domain_bits);
    if (@as(u64, cfg.chunk_len) > total_u64) return SweepError.InvalidConfig;
    if (cfg.verify_sha256 != null and cfg.emit_table) return SweepError.InvalidConfig;

    // Verify HSACO SHA-256 BEFORE opening session or loading code object.
    const hsaco_hex = hsa.computeSha256Hex(cfg.hsaco_bytes);
    if (cfg.expected_hsaco_sha256.len != 64) return hsa.HsaError.InvalidExpectedSha256;
    if (!std.mem.eql(u8, &hsaco_hex, cfg.expected_hsaco_sha256)) return hsa.HsaError.HsacoSha256Mismatch;
    var hsaco_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(cfg.hsaco_bytes, &hsaco_raw, .{});

    // When a reference table is supplied in verify mode, cross-check its header metadata
    // BEFORE dispatching so a wrong-op/wrong-chip/wrong-HSACO/wrong-digest table fails clearly.
    if (cfg.ref_table) |ref_tbl| {
        const expected_full_hex = cfg.verify_sha256 orelse return SweepError.InvalidConfig;
        const ref_full_hex = std.fmt.bytesToHex(ref_tbl.full_sha256, .lower);
        if (ref_tbl.op != cfg.op or
            ref_tbl.chip != cfg.chip or
            ref_tbl.domain_bits != cfg.domain_bits or
            !std.mem.eql(u8, &ref_tbl.hsaco_sha256, &hsaco_raw) or
            !std.mem.eql(u8, &ref_full_hex, expected_full_hex))
        {
            return SweepError.RefTableMetadataMismatch;
        }
    }

    var sess = try hsa.HsaSession.init(rt, cfg.chip.cliName());
    defer sess.deinit();

    const loaded = try sess.loadCodeObjectVerified(cfg.hsaco_bytes, cfg.expected_hsaco_sha256);
    defer sess.unloadCodeObject(loaded);
    const kernel = try sess.lookupKernel(loaded, cfg.op.entryName());

    const buf_bytes: usize = @as(usize, cfg.chunk_len) * @sizeOf(u32);
    const d_out = try sess.allocCoarseZeroed(buf_bytes);
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_out);

    const host_u32 = try allocator.alloc(u32, cfg.chunk_len);
    defer allocator.free(host_u32);

    var chunks_dispatched: u64 = 0;

    // Verify-only mode (second-box confirmation).
    if (cfg.verify_sha256) |expected_full_hex| {
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var first_mm: ?MismatchDetail = null;
        var base: u64 = 0;
        while (base < total_u64) : (base += cfg.chunk_len) {
            const base_u32: u32 = @intCast(base);
            try dispatchChunk(&sess, kernel, d_out, base_u32, cfg.chunk_len, &timed_out);
            chunks_dispatched += 1;
            hasher.update(d_out[0..buf_bytes]);

            if (cfg.ref_table) |ref_tbl| {
                if (first_mm == null) {
                    readOutputsU32(d_out, host_u32);
                    for (host_u32, 0..) |got, i| {
                        const x_u32: u32 = base_u32 + @as(u32, @intCast(i));
                        const want = ref_tbl.lookup(x_u32);
                        if (got != want) {
                            first_mm = .{
                                .x_u32 = x_u32,
                                .expected_u32 = want,
                                .actual_u32 = got,
                            };
                            break;
                        }
                    }
                }
            }
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const full_hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &full_hex, expected_full_hex) or first_mm != null) {
            if (cfg.mismatch_out) |out_slot| out_slot.* = first_mm;
            return SweepError.VerifySha256Mismatch;
        }
        return .{
            .op = cfg.op,
            .chip = cfg.chip,
            .domain_bits = cfg.domain_bits,
            .chunks_dispatched = chunks_dispatched,
            .hsaco_sha256 = hsaco_hex,
            .full_sha256 = full_hex,
        };
    }

    // Capture mode (or stats-only sweep when `emit_table == false`).
    const use_lut = (cfg.domain_bits == 32);
    const use_exp_small_delta = (cfg.domain_bits == 32 and cfg.op == .exp);
    var builder = try tt.TableBuilder.init(
        allocator,
        cfg.op,
        cfg.chip,
        cfg.domain_bits,
        hsaco_raw,
        use_lut,
        use_exp_small_delta,
        cfg.max_patches,
    );
    defer builder.deinit();

    // Pass 1 (full 2^32 domain only): capture exact base-exponent LUT directly from GPU.
    if (use_lut) {
        try captureBaseLut(&sess, kernel, d_out, cfg.op, builder.lut, &chunks_dispatched, &timed_out);
    }

    // Pass 2: sweep entire `[0, 2^domain_bits)` domain in contiguous chunks.
    var base: u64 = 0;
    while (base < total_u64) : (base += cfg.chunk_len) {
        const base_u32: u32 = @intCast(base);
        try dispatchChunk(&sess, kernel, d_out, base_u32, cfg.chunk_len, &timed_out);
        chunks_dispatched += 1;
        readOutputsU32(d_out, host_u32);
        try builder.feedChunk(base_u32, host_u32);
    }

    var total_mm: u64 = 0;
    for (builder.exp_mismatches) |cnt| total_mm += cnt;
    const full_digest = builder.finalizeFullSha256();
    const full_hex = std.fmt.bytesToHex(full_digest, .lower);

    if (!cfg.emit_table) {
        return .{
            .op = cfg.op,
            .chip = cfg.chip,
            .domain_bits = cfg.domain_bits,
            .chunks_dispatched = chunks_dispatched,
            .hsaco_sha256 = hsaco_hex,
            .full_sha256 = full_hex,
            .lut_count = builder.lut.len,
            .small_delta_bytes = builder.small_delta.len,
            .run_count = builder.runs.items.len,
            .patch_count = builder.patches.items.len,
            .total_mismatches = total_mm,
        };
    }

    var tbl = builder.finishVerified() catch |err| {
        if (err == tt.TableError.PatchLimitExceeded) {
            std.debug.print(
                "[rdna-sweep] PATCH_LIMIT_EXCEEDED op={s} full_sha256={s} total_mismatches={d}\n",
                .{ cfg.op.cliName(), full_hex, total_mm },
            );
            for (builder.exp_mismatches, 0..) |cnt, e| {
                if (cnt > 0) {
                    if (builder.exp_first_mm[e]) |mm| {
                        std.debug.print(
                            "[rdna-sweep] mismatch_exp e={d} count={d} first_x=0x{x:0>8} got=0x{x:0>8} pred=0x{x:0>8}\n",
                            .{ e, cnt, mm.x, mm.got, mm.pred },
                        );
                    } else {
                        std.debug.print("[rdna-sweep] mismatch_exp e={d} count={d}\n", .{ e, cnt });
                    }
                }
            }
        }
        return err;
    };
    defer tbl.deinit(allocator);

    const bytes = try tbl.serialize(allocator);
    errdefer allocator.free(bytes);
    const tbl_hex = hsa.computeSha256Hex(bytes);

    return .{
        .op = cfg.op,
        .chip = cfg.chip,
        .domain_bits = cfg.domain_bits,
        .chunks_dispatched = chunks_dispatched,
        .hsaco_sha256 = hsaco_hex,
        .full_sha256 = full_hex,
        .table_sha256 = tbl_hex,
        .table_bytes = bytes,
        .lut_count = tbl.lut.len,
        .small_delta_bytes = tbl.small_delta.len,
        .run_count = tbl.runs.len,
        .patch_count = tbl.patches.len,
        .total_mismatches = total_mm,
    };
}

fn usage() noreturn {
    std.debug.print(
        "usage: qs-rdna-transcendental-sweep \\\n" ++
            "  --op <rcp|rsq|exp|log> \\\n" ++
            "  --chip <gfx1151> \\\n" ++
            "  --hsaco-fd <fd>=3 --expected-hsaco-sha256 <64-hex> \\\n" ++
            "  (--out-table <path> | --verify-sha256 <64-hex> [--ref-table-fd <fd>=3 --expected-ref-table-sha256 <64-hex>]) \\\n" ++
            "  [--hsa-lib <abs-path>]\n",
        .{},
    );
    std.process.exit(2);
}

fn parseFd(s: []const u8) fsopen.Fd {
    const v = std.fmt.parseInt(i32, s, 10) catch usage();
    if (v < 3) usage();
    return v;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    var op_opt: ?tt.UnaryOp = null;
    var chip_opt: ?tt.ChipId = null;
    var hsaco_fd_opt: ?fsopen.Fd = null;
    var expected_hsaco_opt: ?[]const u8 = null;
    var out_table_opt: ?[]const u8 = null;
    var verify_sha_opt: ?[]const u8 = null;
    var ref_table_fd_opt: ?fsopen.Fd = null;
    var expected_ref_table_sha_opt: ?[]const u8 = null;
    var hsa_lib_opt: ?[]const u8 = null;

    var i: usize = 1;
    while (i < args.len) : (i += 2) {
        if (i + 1 >= args.len) usage();
        const k = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, k, "--op")) {
            if (op_opt != null) usage();
            op_opt = tt.UnaryOp.fromCli(v) orelse usage();
        } else if (std.mem.eql(u8, k, "--chip")) {
            if (chip_opt != null) usage();
            chip_opt = tt.ChipId.fromCli(v) orelse usage();
        } else if (std.mem.eql(u8, k, "--hsaco-fd")) {
            if (hsaco_fd_opt != null) usage();
            hsaco_fd_opt = parseFd(v);
        } else if (std.mem.eql(u8, k, "--expected-hsaco-sha256")) {
            if (expected_hsaco_opt != null) usage();
            expected_hsaco_opt = v;
        } else if (std.mem.eql(u8, k, "--out-table")) {
            if (out_table_opt != null) usage();
            out_table_opt = v;
        } else if (std.mem.eql(u8, k, "--verify-sha256")) {
            if (verify_sha_opt != null) usage();
            verify_sha_opt = v;
        } else if (std.mem.eql(u8, k, "--ref-table-fd")) {
            if (ref_table_fd_opt != null) usage();
            ref_table_fd_opt = parseFd(v);
        } else if (std.mem.eql(u8, k, "--expected-ref-table-sha256")) {
            if (expected_ref_table_sha_opt != null) usage();
            expected_ref_table_sha_opt = v;
        } else if (std.mem.eql(u8, k, "--hsa-lib")) {
            if (hsa_lib_opt != null) usage();
            hsa_lib_opt = v;
        } else {
            usage();
        }
    }

    const op = op_opt orelse usage();
    const chip = chip_opt orelse usage();
    if (chip != .gfx1151) usage();
    const hsaco_fd = hsaco_fd_opt orelse usage();
    const expected_hsaco = expected_hsaco_opt orelse usage();
    if ((out_table_opt == null) == (verify_sha_opt == null)) usage();
    if ((ref_table_fd_opt != null) != (expected_ref_table_sha_opt != null)) usage();
    if (ref_table_fd_opt != null and verify_sha_opt == null) usage();

    const hsaco_bytes = fsopen.readFdAlloc(allocator, hsaco_fd, MAX_HSACO_BYTES) catch |err| {
        std.debug.print("[rdna-sweep] status=FAILED error={s} fd={d}\n", .{ @errorName(err), hsaco_fd });
        std.process.exit(1);
    };
    defer allocator.free(hsaco_bytes);

    var ref_table_opt: ?tt.TranscendentalTable = null;
    defer if (ref_table_opt) |*rtbl| rtbl.deinit(allocator);
    if (ref_table_fd_opt) |rfd| {
        const ref_bytes = fsopen.readFdAlloc(allocator, rfd, MAX_REF_TABLE_BYTES) catch |err| {
            std.debug.print("[rdna-sweep] status=FAILED error={s} fd={d}\n", .{ @errorName(err), rfd });
            std.process.exit(1);
        };
        defer allocator.free(ref_bytes);
        ref_table_opt = tt.TranscendentalTable.deserializeVerified(allocator, ref_bytes, expected_ref_table_sha_opt.?) catch |err| {
            std.debug.print("[rdna-sweep] status=FAILED ref_table error={s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
    }

    var lib_path_z_buf: [1024]u8 = undefined;
    const explicit_lib_z: ?[:0]const u8 = if (hsa_lib_opt) |lp|
        std.fmt.bufPrintSentinel(&lib_path_z_buf, "{s}", .{lp}, 0) catch usage()
    else
        null;

    const opened = hsa_runtime.openLiveHsaRuntime(explicit_lib_z) catch |err| {
        std.debug.print("[rdna-sweep] status=UNVERIFIED error={s} (direct ROCr libhsa-runtime64.so unavailable; never treated as pass)\n", .{@errorName(err)});
        std.process.exit(3);
    };
    defer opened.close();

    var first_mismatch: ?MismatchDetail = null;
    var report = runSweep(allocator, opened.rt, .{
        .op = op,
        .chip = chip,
        .hsaco_bytes = hsaco_bytes,
        .expected_hsaco_sha256 = expected_hsaco,
        .verify_sha256 = verify_sha_opt,
        .ref_table = if (ref_table_opt) |*rtbl| rtbl else null,
        .mismatch_out = &first_mismatch,
        .emit_table = (out_table_opt != null),
    }) catch |err| {
        if (first_mismatch) |mm| {
            std.debug.print(
                "[rdna-sweep] VERIFY MISMATCH op={s} first_x=0x{x:0>8} expected=0x{x:0>8} actual=0x{x:0>8}\n",
                .{ op.cliName(), mm.x_u32, mm.expected_u32, mm.actual_u32 },
            );
        }
        std.debug.print("[rdna-sweep] status=FAILED op={s} chip={s} error={s}\n", .{ op.cliName(), chip.cliName(), @errorName(err) });
        std.process.exit(1);
    };
    defer report.deinit(allocator);

    if (out_table_opt) |out_name| {
        fsopen.replaceFile(allocator, fsopen.CWD, out_name, report.table_bytes.?, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| {
            std.debug.print("[rdna-sweep] status=FAILED write_table error={s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
    }

    const mode_str: []const u8 = if (verify_sha_opt != null)
        "verify"
    else
        "capture";

    const log_line = try std.fmt.allocPrint(
        allocator,
        "[rdna-sweep] status=PASS mode={s} op={s} isa={s} chip={s} domain_bits={d} chunks={d} " ++
            "hsaco_sha256={s} full_2p32_sha256={s} table_sha256={s} table_bytes={d} " ++
            "lut={d} small_delta_bytes={d} runs={d} patches={d} mismatches={d}\n",
        .{
            mode_str,
            report.op.cliName(),
            report.op.isaMnemonic(),
            report.chip.cliName(),
            report.domain_bits,
            report.chunks_dispatched,
            report.hsaco_sha256,
            report.full_sha256,
            if (report.table_sha256) |ts| ts[0..] else "-",
            if (report.table_bytes) |tb| tb.len else 0,
            report.lut_count,
            report.small_delta_bytes,
            report.run_count,
            report.patch_count,
            report.total_mismatches,
        },
    );
    defer allocator.free(log_line);
    try std.Io.File.stdout().writeStreamingAll(init.io, log_line);
}

// ============================================================================
// Headless Mock-HSA Unit Tests (macOS & Linux CI)
// ============================================================================

const MockSweepCtx = struct {
    op: tt.UnaryOp,
    /// Optional bit-flip at a single `u32` input to simulate silicon divergence on a second box.
    flip_input: ?u32 = null,
};

fn mockSweepHandler(ctx: ?*anyopaque, _: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const sc: *const MockSweepCtx = @ptrCast(@alignCast(ctx.?));
    const ka: *const SweepKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const dst: [*]u8 = @ptrFromInt(ka.out_ptr);
    for (0..ka.count) |i| {
        const x_u32: u32 = ka.base_u32 + @as(u32, @intCast(i));
        var y = tt.ieeeF64Ref(sc.op, x_u32);
        // Simulate hardware 1-ULP quirk + constant run so capture exercises both runs & patches.
        if (x_u32 >= 16 and x_u32 < 24) {
            y = 0x3F80_0005;
        } else if (x_u32 == 77) {
            y = y +% 1;
        }
        if (sc.flip_input) |fx| {
            if (x_u32 == fx) y ^= 0x0000_0001;
        }
        std.mem.writeInt(u32, dst[i * 4 ..][0..4], y, .little);
    }
}

test "rdna_transcendental_sweep: capture + selfVerify + serialize + second-box verify + 1-bit divergence fail-closed" {
    const a = std.testing.allocator;
    const domain_bits: u32 = 12; // 4096 inputs, 2 chunks of 2048
    const chunk_len: u32 = 2048;

    for ([_]tt.UnaryOp{ .rcp, .rsq, .exp, .log }) |op| {
        const hsaco_co = op.entryName();
        const hsaco_sha = hsa.computeSha256Hex(hsaco_co);

        // 1. Capture on box 1 -> emits self-verified QST1 bytes.
        var mock1 = hsa.MockState.init(a);
        defer mock1.deinit();
        mock1.kernarg_segment_size = 16;
        mock1.group_segment_size = 0;
        var ctx1: MockSweepCtx = .{ .op = op };
        mock1.handler = mockSweepHandler;
        mock1.handler_ctx = &ctx1;

        var cap = try runSweep(a, mock1.runtime(), .{
            .op = op,
            .chip = .gfx1151,
            .hsaco_bytes = hsaco_co,
            .expected_hsaco_sha256 = &hsaco_sha,
            .domain_bits = domain_bits,
            .chunk_len = chunk_len,
            .emit_table = true,
        });
        defer cap.deinit(a);

        try std.testing.expectEqual(@as(u64, 2), cap.chunks_dispatched);
        try std.testing.expect(cap.table_bytes != null);
        try std.testing.expect(cap.table_sha256 != null);

        var loaded = try tt.TranscendentalTable.deserializeVerified(a, cap.table_bytes.?, &cap.table_sha256.?);
        defer loaded.deinit(a);
        try loaded.selfVerify();

        // 2. Second-box verify mode (identical silicon) -> PASS.
        var mock2 = hsa.MockState.init(a);
        defer mock2.deinit();
        mock2.kernarg_segment_size = 16;
        mock2.group_segment_size = 0;
        var ctx2: MockSweepCtx = .{ .op = op };
        mock2.handler = mockSweepHandler;
        mock2.handler_ctx = &ctx2;

        var ver = try runSweep(a, mock2.runtime(), .{
            .op = op,
            .chip = .gfx1151,
            .hsaco_bytes = hsaco_co,
            .expected_hsaco_sha256 = &hsaco_sha,
            .domain_bits = domain_bits,
            .chunk_len = chunk_len,
            .verify_sha256 = &cap.full_sha256,
            .ref_table = &loaded,
        });
        defer ver.deinit(a);
        try std.testing.expectEqualStrings(&cap.full_sha256, &ver.full_sha256);

        // 3. Second-box 1-bit divergence MUST fail closed with VerifySha256Mismatch.
        var mock_bad = hsa.MockState.init(a);
        defer mock_bad.deinit();
        mock_bad.kernarg_segment_size = 16;
        mock_bad.group_segment_size = 0;
        var ctx_bad: MockSweepCtx = .{ .op = op, .flip_input = 3001 };
        mock_bad.handler = mockSweepHandler;
        mock_bad.handler_ctx = &ctx_bad;

        var mm_detail: ?MismatchDetail = null;
        try std.testing.expectError(
            SweepError.VerifySha256Mismatch,
            runSweep(a, mock_bad.runtime(), .{
                .op = op,
                .chip = .gfx1151,
                .hsaco_bytes = hsaco_co,
                .expected_hsaco_sha256 = &hsaco_sha,
                .domain_bits = domain_bits,
                .chunk_len = chunk_len,
                .verify_sha256 = &cap.full_sha256,
                .ref_table = &loaded,
                .mismatch_out = &mm_detail,
            }),
        );
        try std.testing.expect(mm_detail != null);
        try std.testing.expectEqual(@as(u32, 3001), mm_detail.?.x_u32);
        try std.testing.expectEqual(mm_detail.?.expected_u32 ^ 1, mm_detail.?.actual_u32);

        // 3b. Second-box 1-bit divergence WITHOUT a ref_table (the script's verify-only path)
        //     MUST STILL fail closed solely via the full-stream SHA-256 comparison.
        var mm_detail_no_ref: ?MismatchDetail = null;
        try std.testing.expectError(
            SweepError.VerifySha256Mismatch,
            runSweep(a, mock_bad.runtime(), .{
                .op = op,
                .chip = .gfx1151,
                .hsaco_bytes = hsaco_co,
                .expected_hsaco_sha256 = &hsaco_sha,
                .domain_bits = domain_bits,
                .chunk_len = chunk_len,
                .verify_sha256 = &cap.full_sha256,
                .ref_table = null,
                .mismatch_out = &mm_detail_no_ref,
            }),
        );
        try std.testing.expect(mm_detail_no_ref == null);

        // 4. HSACO SHA-256 mismatch fails closed BEFORE loading.
        var bad_sha = hsaco_sha;
        bad_sha[0] = if (bad_sha[0] == '0') '1' else '0';
        try std.testing.expectError(
            hsa.HsaError.HsacoSha256Mismatch,
            runSweep(a, mock1.runtime(), .{
                .op = op,
                .chip = .gfx1151,
                .hsaco_bytes = hsaco_co,
                .expected_hsaco_sha256 = &bad_sha,
                .domain_bits = domain_bits,
                .chunk_len = chunk_len,
                .emit_table = true,
            }),
        );
    }

    // 5. Absent ROCr library fails closed with HsaRuntimeUnavailable.
    try std.testing.expectError(
        hsa.HsaError.HsaRuntimeUnavailable,
        hsa_runtime.openLiveHsaRuntime("/nonexistent/libhsa-runtime64.so.1"),
    );
}

const FastLutMockCtx = struct {
    bases: [2]u32 = .{ 0, 0 },
    counts: [2]u32 = .{ 0, 0 },
    dispatches: usize = 0,
};

fn fastLutMockHandler(ctx: ?*anyopaque, _: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const mc: *FastLutMockCtx = @ptrCast(@alignCast(ctx.?));
    const ka: *const SweepKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    if (mc.dispatches < mc.bases.len) {
        mc.bases[mc.dispatches] = ka.base_u32;
        mc.counts[mc.dispatches] = ka.count;
    }
    mc.dispatches += 1;
    const dst: [*]u32 = @ptrFromInt(ka.out_ptr);
    const n: usize = @intCast(ka.count);
    // Write first, middle, and last elements deterministically (plus zero-fill via coarse alloc)
    // and sample a strided set so Pass-1 copy integrity is verified in milliseconds.
    var i: usize = 0;
    while (i < n) : (i += 1) {
        dst[i] = (ka.base_u32 +% @as(u32, @intCast(i))) ^ 0x1357_2468;
    }
}

test "rdna_transcendental_sweep: Pass-1 captureBaseLut dispatches exact e=127 (rcp) and e=126/e=127 (rsq) ranges" {
    const a = std.testing.allocator;
    const buf_bytes = tt.MANTISSA_COUNT * @sizeOf(u32);

    // 1-band op (.rcp): single dispatch at 0x3F80_0000 of length 2^23.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.kernarg_segment_size = 16;
        var ctx: FastLutMockCtx = .{};
        mock.handler = fastLutMockHandler;
        mock.handler_ctx = &ctx;

        var sess = try hsa.HsaSession.init(mock.runtime(), "gfx1151");
        defer sess.deinit();
        const hsaco_co = tt.UnaryOp.rcp.entryName();
        const hsaco_sha = hsa.computeSha256Hex(hsaco_co);
        const loaded = try sess.loadCodeObjectVerified(hsaco_co, &hsaco_sha);
        defer sess.unloadCodeObject(loaded);
        const kernel = try sess.lookupKernel(loaded, tt.UnaryOp.rcp.entryName());

        const d_out = try sess.allocCoarseZeroed(buf_bytes);
        defer sess.freeCoarse(d_out);
        const lut = try a.alloc(u32, tt.MANTISSA_COUNT);
        defer a.free(lut);

        var chunks: u64 = 0;
        var timed_out = false;
        try captureBaseLut(&sess, kernel, d_out, .rcp, lut, &chunks, &timed_out);
        try std.testing.expectEqual(@as(u64, 1), chunks);
        try std.testing.expectEqual(@as(usize, 1), ctx.dispatches);
        try std.testing.expectEqual(@as(u32, 0x3F80_0000), ctx.bases[0]);
        try std.testing.expectEqual(@as(u32, tt.MANTISSA_COUNT), ctx.counts[0]);
        try std.testing.expectEqual(@as(u32, 0x3F80_0000 ^ 0x1357_2468), lut[0]);
        try std.testing.expectEqual(@as(u32, 0x3FFF_FFFF ^ 0x1357_2468), lut[tt.MANTISSA_COUNT - 1]);
    }

    // 2-band op (.rsq): two dispatches at 0x3F00_0000 (even) and 0x3F80_0000 (odd), 2^23 each.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.kernarg_segment_size = 16;
        var ctx: FastLutMockCtx = .{};
        mock.handler = fastLutMockHandler;
        mock.handler_ctx = &ctx;

        var sess = try hsa.HsaSession.init(mock.runtime(), "gfx1151");
        defer sess.deinit();
        const hsaco_co = tt.UnaryOp.rsq.entryName();
        const hsaco_sha = hsa.computeSha256Hex(hsaco_co);
        const loaded = try sess.loadCodeObjectVerified(hsaco_co, &hsaco_sha);
        defer sess.unloadCodeObject(loaded);
        const kernel = try sess.lookupKernel(loaded, tt.UnaryOp.rsq.entryName());

        const d_out = try sess.allocCoarseZeroed(buf_bytes);
        defer sess.freeCoarse(d_out);
        const lut = try a.alloc(u32, 2 * tt.MANTISSA_COUNT);
        defer a.free(lut);

        var chunks: u64 = 0;
        var timed_out = false;
        try captureBaseLut(&sess, kernel, d_out, .rsq, lut, &chunks, &timed_out);
        try std.testing.expectEqual(@as(u64, 2), chunks);
        try std.testing.expectEqual(@as(usize, 2), ctx.dispatches);
        try std.testing.expectEqual(@as(u32, 0x3F00_0000), ctx.bases[0]);
        try std.testing.expectEqual(@as(u32, 0x3F80_0000), ctx.bases[1]);
        try std.testing.expectEqual(@as(u32, 0x3F00_0000 ^ 0x1357_2468), lut[0]);
        try std.testing.expectEqual(@as(u32, 0x3F7F_FFFF ^ 0x1357_2468), lut[tt.MANTISSA_COUNT - 1]);
        try std.testing.expectEqual(@as(u32, 0x3F80_0000 ^ 0x1357_2468), lut[tt.MANTISSA_COUNT]);
        try std.testing.expectEqual(@as(u32, 0x3FFF_FFFF ^ 0x1357_2468), lut[2 * tt.MANTISSA_COUNT - 1]);
    }
}

test "rdna_transcendental_sweep: verify mode rejects ref_table with mismatched op/chip/hsaco/full_sha256" {
    const a = std.testing.allocator;
    const domain_bits: u32 = 10;
    const chunk_len: u32 = 1024;
    const hsaco_co = tt.UnaryOp.rcp.entryName();
    const hsaco_sha = hsa.computeSha256Hex(hsaco_co);

    var mock = hsa.MockState.init(a);
    defer mock.deinit();
    mock.kernarg_segment_size = 16;
    var ctx: MockSweepCtx = .{ .op = .rcp };
    mock.handler = mockSweepHandler;
    mock.handler_ctx = &ctx;

    var cap = try runSweep(a, mock.runtime(), .{
        .op = .rcp,
        .chip = .gfx1151,
        .hsaco_bytes = hsaco_co,
        .expected_hsaco_sha256 = &hsaco_sha,
        .domain_bits = domain_bits,
        .chunk_len = chunk_len,
        .emit_table = true,
    });
    defer cap.deinit(a);

    var ref_tbl = try tt.TranscendentalTable.deserializeVerified(a, cap.table_bytes.?, &cap.table_sha256.?);
    defer ref_tbl.deinit(a);

    // Wrong op
    var wrong_op = ref_tbl;
    wrong_op.op = .log;
    try std.testing.expectError(SweepError.RefTableMetadataMismatch, runSweep(a, mock.runtime(), .{
        .op = .rcp,
        .chip = .gfx1151,
        .hsaco_bytes = hsaco_co,
        .expected_hsaco_sha256 = &hsaco_sha,
        .domain_bits = domain_bits,
        .chunk_len = chunk_len,
        .verify_sha256 = &cap.full_sha256,
        .ref_table = &wrong_op,
    }));

    // Wrong chip
    var wrong_chip = ref_tbl;
    wrong_chip.chip = .gfx1201;
    try std.testing.expectError(SweepError.RefTableMetadataMismatch, runSweep(a, mock.runtime(), .{
        .op = .rcp,
        .chip = .gfx1151,
        .hsaco_bytes = hsaco_co,
        .expected_hsaco_sha256 = &hsaco_sha,
        .domain_bits = domain_bits,
        .chunk_len = chunk_len,
        .verify_sha256 = &cap.full_sha256,
        .ref_table = &wrong_chip,
    }));

    // Wrong hsaco_sha256
    var wrong_hsaco = ref_tbl;
    wrong_hsaco.hsaco_sha256[0] ^= 0xFF;
    try std.testing.expectError(SweepError.RefTableMetadataMismatch, runSweep(a, mock.runtime(), .{
        .op = .rcp,
        .chip = .gfx1151,
        .hsaco_bytes = hsaco_co,
        .expected_hsaco_sha256 = &hsaco_sha,
        .domain_bits = domain_bits,
        .chunk_len = chunk_len,
        .verify_sha256 = &cap.full_sha256,
        .ref_table = &wrong_hsaco,
    }));

    // Wrong full_sha256
    var wrong_full = ref_tbl;
    wrong_full.full_sha256[0] ^= 0xFF;
    try std.testing.expectError(SweepError.RefTableMetadataMismatch, runSweep(a, mock.runtime(), .{
        .op = .rcp,
        .chip = .gfx1151,
        .hsaco_bytes = hsaco_co,
        .expected_hsaco_sha256 = &hsaco_sha,
        .domain_bits = domain_bits,
        .chunk_len = chunk_len,
        .verify_sha256 = &cap.full_sha256,
        .ref_table = &wrong_full,
    }));
}
