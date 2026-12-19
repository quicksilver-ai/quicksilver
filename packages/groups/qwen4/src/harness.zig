// SPDX-License-Identifier: Apache-2.0
//! Shared MLX-free, timing-free acceptance harness for `packages/groups/qwen4/`.
//!
//! Owns:
//!   - The canonical 29-row class-A + FUS-4 ID ledger (`ALL_CLASS_A_IDS`, `QWEN4_FUS_RAN` / `QWEN4_FUS_MISSING`).
//!   - Deterministic seeded operand generators (`normal` + `wide` dynamic range) on Quicksilver `Buffer`/`Tensor`.
//!   - Exact raw-byte bit-for-bit comparison (`BitCmp`, `compareTensorsBitExact`).
//!   - Single-command-buffer Metal submission (`submitOne`, using `beginCommandBuffer(true)` so
//!     `microbench/gputime` swizzles it directly in `qwen4-fus-bench`).
//!   - Automated SHA-256 verification of all copied reference blobs against `reference/PROVENANCE.tsv`.
//!   - `ParityRunner` (correctness-only runner used by `qwen4-fus-parity`, zero timing imports).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const build_opts = @import("qwen4_build_opts");
pub const expected_keys = @import("expected_keys.zig");

/// Per-GPU-family control-fidelity golden table (260 keys per verified family).
/// Any update to `reference/CTRL_FIDELITY.tsv` requires a fresh `#16` bespoke receipt proving
/// the updated control wrappers match upstream bespoke kernels on identical inputs.
pub const CTRL_FIDELITY_TSV = @embedFile("../reference/CTRL_FIDELITY.tsv");

pub const PIN_PLUGINS = "14cc232bc1b02387c3b3c9760f0a538486e45145";
pub const PIN_TURBONAX = "9392872688c4f6f79f021165c8f8227e6983b8bc";
pub const PIN_KIT = "7fbc9abe35457b0450fd84c66c46d2a3fc8049d1";
pub const PIN_LLM_TEST_INFRA = build_opts.pin_llm_test_infra;

pub const ALL_CLASS_A_IDS = [_][]const u8{
    "EPI-01", "LIN-01", "LIN-02", "LIN-03", "LIN-04", "MOE-02", "MOE-06", "MOE-11", "MOE-15", "MOE-19",
    "ATT-02", "ATT-04", "ATT-17", "DRF-01", "DRF-02", "DRF-04", "DRF-05",
    "DRF-06", "DRF-07", "DRF-10", "DRF-11", "HEAD-04", "SMP-05", "SMP-06",
    "SMP-07", "MTP-01", "KIT-02", "QS-01",  "QS-02",
};

// ── Process-wide 29-ID coverage ledger (diagnostic summary only) ─────────────

pub const RanIdTracker = struct {
    mask: u32 = 0,

    pub fn record(self: *RanIdTracker, id: []const u8) !void {
        for (ALL_CLASS_A_IDS, 0..) |known, i| {
            if (std.mem.eql(u8, known, id)) {
                const bit = @as(u32, 1) << @intCast(i);
                if ((self.mask & bit) != 0) return error.DuplicateRowId;
                self.mask |= bit;
                return;
            }
        }
        return error.UnknownRowId;
    }
};

var global_ran_ids: RanIdTracker = .{};
var ran_atexit_installed: bool = false;
var pins_printed: bool = false;
extern "c" fn atexit(f: *const fn () callconv(.c) void) c_int;

fn printRanSummary() callconv(.c) void {
    const ran_mask = global_ran_ids.mask;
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

// Private: reachable only through `endRowKeys` after per-row key-set verification succeeds.
fn recordRanId(id: []const u8, pairs: usize) !void {
    installRanAtexit();
    try global_ran_ids.record(id);
    std.debug.print("QWEN4_FUS_ID {s} status=ok pairs={d}\n", .{ id, pairs });
}

// ── Process-wide PROVENANCE.tsv gate (runs once per process in beginRow) ─────

pub const ProvenanceGate = struct {
    verified: bool = false,

    pub fn ensureOnce(self: *ProvenanceGate, blobs: []const RefBlob, provenance_tsv: []const u8, log_errors: bool) !void {
        if (self.verified) return;
        try verifyProvenanceWithLog(blobs, provenance_tsv, log_errors);
        self.verified = true;
    }
};

var global_provenance_gate: ProvenanceGate = .{};

pub fn ensureGlobalProvenanceVerifiedOnce(blobs: []const RefBlob, provenance_tsv: []const u8) !void {
    try global_provenance_gate.ensureOnce(blobs, provenance_tsv, true);
}

// ── Per-row expected key-set tracker (shared by ParityRunner & BenchRunner) ──

pub const RowKeyTracker = struct {
    pub const MAX_KEYS = 64;
    pub const MAX_KEY_LEN = 96;

    active_row: ?[]const u8 = null,
    active_prefix: ?[]const u8 = null,
    count: usize = 0,
    bufs: [MAX_KEYS][MAX_KEY_LEN]u8 = undefined,
    lens: [MAX_KEYS]u8 = @splat(0),

    pub fn begin(self: *RowKeyTracker, id: []const u8) void {
        self.active_row = id;
        self.active_prefix = null;
        self.count = 0;
    }

    pub fn beginSlice(self: *RowKeyTracker, id: []const u8, key_prefix: []const u8) void {
        self.active_row = id;
        self.active_prefix = key_prefix;
        self.count = 0;
    }

    pub fn reset(self: *RowKeyTracker) void {
        self.active_row = null;
        self.active_prefix = null;
        self.count = 0;
    }

    pub fn record(self: *RowKeyTracker, key: []const u8) !void {
        if (self.active_row == null) return error.RowNotStarted;
        if (key.len > MAX_KEY_LEN) return error.RowKeyTooLong;
        for (0..self.count) |i| {
            if (std.mem.eql(u8, self.bufs[i][0..self.lens[i]], key)) {
                return error.DuplicateRowKey;
            }
        }
        if (self.count >= MAX_KEYS) return error.TooManyRowKeys;
        @memcpy(self.bufs[self.count][0..key.len], key);
        self.lens[self.count] = @intCast(key.len);
        self.count += 1;
    }

    pub fn verifyAndFinish(self: *RowKeyTracker, id: []const u8, log_errors: bool) !usize {
        return self.verifyAndFinishMode(id, false, log_errors);
    }

    pub fn verifyAndFinishBench(self: *RowKeyTracker, id: []const u8, log_errors: bool) !usize {
        return self.verifyAndFinishMode(id, true, log_errors);
    }

    fn verifyAndFinishMode(self: *RowKeyTracker, id: []const u8, norm_only: bool, log_errors: bool) !usize {
        defer self.reset();
        const active = self.active_row orelse return error.RowNotStarted;
        if (self.active_prefix != null) return error.RowIdMismatch;
        if (!std.mem.eql(u8, active, id)) return error.RowIdMismatch;
        var slices: [MAX_KEYS][]const u8 = undefined;
        for (0..self.count) |i| {
            slices[i] = self.bufs[i][0..self.lens[i]];
        }
        try verifyRowKeysWithLog(id, slices[0..self.count], norm_only, log_errors);
        return self.count;
    }

    pub fn verifyAndFinishSlice(self: *RowKeyTracker, id: []const u8, key_prefix: []const u8, log_errors: bool) !usize {
        return self.verifyAndFinishSliceMode(id, key_prefix, false, log_errors);
    }

    pub fn verifyAndFinishBenchSlice(self: *RowKeyTracker, id: []const u8, key_prefix: []const u8, log_errors: bool) !usize {
        return self.verifyAndFinishSliceMode(id, key_prefix, true, log_errors);
    }

    fn verifyAndFinishSliceMode(self: *RowKeyTracker, id: []const u8, key_prefix: []const u8, norm_only: bool, log_errors: bool) !usize {
        defer self.reset();
        const active = self.active_row orelse return error.RowNotStarted;
        const active_pfx = self.active_prefix orelse return error.RowIdMismatch;
        if (!std.mem.eql(u8, active, id) or !std.mem.eql(u8, active_pfx, key_prefix)) return error.RowIdMismatch;
        var slices: [MAX_KEYS][]const u8 = undefined;
        for (0..self.count) |i| {
            slices[i] = self.bufs[i][0..self.lens[i]];
        }
        try verifyRowKeysSliceWithLog(id, key_prefix, slices[0..self.count], norm_only, log_errors);
        return self.count;
    }
};

pub fn verifyRowKeys(id: []const u8, ran_keys: []const []const u8) !void {
    return verifyRowKeysWithLog(id, ran_keys, false, true);
}

fn verifyRowKeysWithLog(id: []const u8, ran_keys: []const []const u8, norm_only: bool, log_errors: bool) !void {
    return verifyRowKeysSliceWithLog(id, "", ran_keys, norm_only, log_errors);
}

fn verifyRowKeysSliceWithLog(id: []const u8, key_prefix: []const u8, ran_keys: []const []const u8, norm_only: bool, log_errors: bool) !void {
    const all_expected = expected_keys.expectedKeysForRow(id) orelse return error.UnknownRowId;
    var expected: [RowKeyTracker.MAX_KEYS][]const u8 = undefined;
    var expected_len: usize = 0;
    for (all_expected) |ek| {
        if (key_prefix.len == 0 or std.mem.startsWith(u8, ek, key_prefix)) {
            if (expected_len >= expected.len) return error.TooManyRowKeys;
            expected[expected_len] = ek;
            expected_len += 1;
        }
    }
    if (expected_len == 0) return error.UnknownRowId;

    var seen: [RowKeyTracker.MAX_KEYS]bool = @splat(false);
    for (ran_keys) |rk| {
        if (norm_only and !std.mem.endsWith(u8, rk, "_norm")) {
            if (log_errors) std.debug.print("ROW_KEY_UNEXPECTED row={s} prefix={s} key={s}\n", .{ id, key_prefix, rk });
            return error.UnexpectedRowKey;
        }
        var found: ?usize = null;
        for (expected[0..expected_len], 0..) |ek, idx| {
            if (norm_only and !std.mem.endsWith(u8, ek, "_norm")) continue;
            if (std.mem.eql(u8, ek, rk)) {
                found = idx;
                break;
            }
        }
        const ei = found orelse {
            if (log_errors) std.debug.print("ROW_KEY_UNEXPECTED row={s} prefix={s} key={s}\n", .{ id, key_prefix, rk });
            return error.UnexpectedRowKey;
        };
        if (seen[ei]) {
            if (log_errors) std.debug.print("ROW_KEY_DUPLICATE row={s} prefix={s} key={s}\n", .{ id, key_prefix, rk });
            return error.DuplicateRowKey;
        }
        seen[ei] = true;
    }

    for (expected[0..expected_len], 0..) |ek, idx| {
        if (norm_only and !std.mem.endsWith(u8, ek, "_norm")) continue;
        if (!seen[idx]) {
            if (log_errors) std.debug.print("ROW_KEY_MISSING row={s} prefix={s} key={s}\n", .{ id, key_prefix, ek });
            return error.MissingRowKey;
        }
    }
}

var global_row_keys: RowKeyTracker = .{};

pub fn beginRowKeys(id: []const u8) void {
    global_row_keys.begin(id);
}

pub fn beginRowSliceKeys(id: []const u8, key_prefix: []const u8) void {
    global_row_keys.beginSlice(id, key_prefix);
}

pub fn recordRowKey(key: []const u8) !void {
    try global_row_keys.record(key);
}

pub fn endRowKeys(id: []const u8) !void {
    const verified_count = try global_row_keys.verifyAndFinish(id, true);
    try recordRanId(id, verified_count);
}

pub fn endBenchRowKeys(id: []const u8) !void {
    const verified_count = try global_row_keys.verifyAndFinishBench(id, true);
    try recordRanId(id, verified_count);
}

pub fn endRowSliceKeys(id: []const u8, key_prefix: []const u8) !usize {
    return try global_row_keys.verifyAndFinishSlice(id, key_prefix, true);
}

pub fn endBenchRowSliceKeys(id: []const u8, key_prefix: []const u8) !usize {
    return try global_row_keys.verifyAndFinishBenchSlice(id, key_prefix, true);
}

// ── Per-GPU-family control-fidelity golden verifier (CTRL_FIDELITY.tsv) ──────

pub fn formatGpuFamily(buf: []u8, device_name: []const u8, os_product_version: []const u8) []const u8 {
    const major_end = std.mem.indexOfScalar(u8, os_product_version, '.') orelse os_product_version.len;
    const major = if (major_end > 0) os_product_version[0..major_end] else "unknown";
    return std.fmt.bufPrint(buf, "{s};macos={s}", .{ device_name, major }) catch device_name[0..@min(device_name.len, buf.len)];
}

fn readMacOsProductVersion(buf: []u8) []const u8 {
    if (builtin.os.tag != .macos) return "unknown";
    var len: usize = buf.len;
    const rc = std.c.sysctlbyname("kern.osproductversion", buf.ptr, &len, null, 0);
    if (rc != 0 or len == 0) return "unknown";
    return std.mem.sliceTo(buf[0..len], 0);
}

var host_family_buf: [192]u8 = undefined;
var host_family_len: usize = 0;
var host_family_ready: bool = false;

fn detectHostGpuFamilyOnce() ![]const u8 {
    if (!host_family_ready) {
        var dev = try qs.Device.initDefault();
        defer dev.deinit();
        var ver_buf: [64]u8 = undefined;
        const ver = readMacOsProductVersion(&ver_buf);
        const fam = formatGpuFamily(&host_family_buf, dev.info.name(), ver);
        host_family_len = fam.len;
        host_family_ready = true;
    }
    return host_family_buf[0..host_family_len];
}

pub const FidelityExpected = struct {
    bytes: usize,
    sha: [64]u8,
};

pub const FidelityLookup = union(enum) {
    unverified_family,
    missing_key,
    expected: FidelityExpected,
};

fn isLowerHex(s: []const u8) bool {
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!ok) return false;
    }
    return true;
}

pub fn lookupControlFidelity(tsv: []const u8, family: []const u8, key: []const u8) !FidelityLookup {
    var line_it = std.mem.splitScalar(u8, tsv, '\n');
    const header = line_it.next() orelse return error.InvalidControlFidelityHeader;
    if (!std.mem.eql(u8, std.mem.trimEnd(u8, header, "\r"), "family\tkey\tbytes\tctrl_sha")) {
        return error.InvalidControlFidelityHeader;
    }

    var family_seen = false;
    while (line_it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;

        var fields = std.mem.splitScalar(u8, line, '\t');
        const row_family = fields.next() orelse return error.MalformedControlFidelityRow;
        const row_key = fields.next() orelse return error.MalformedControlFidelityRow;
        const bytes_s = fields.next() orelse return error.MalformedControlFidelityRow;
        const sha_s = fields.next() orelse return error.MalformedControlFidelityRow;
        if (fields.next() != null) return error.MalformedControlFidelityRow;
        if (row_family.len == 0 or row_key.len == 0 or sha_s.len != 64 or !isLowerHex(sha_s)) {
            return error.MalformedControlFidelityRow;
        }
        const bytes = std.fmt.parseInt(usize, bytes_s, 10) catch return error.MalformedControlFidelityRow;

        if (std.mem.eql(u8, row_family, family)) {
            family_seen = true;
            if (std.mem.eql(u8, row_key, key)) {
                var sha: [64]u8 = undefined;
                @memcpy(&sha, sha_s);
                return .{ .expected = .{ .bytes = bytes, .sha = sha } };
            }
        }
    }

    return if (family_seen) .missing_key else .unverified_family;
}

pub fn validateControlFidelityTable(tsv: []const u8) !usize {
    var line_it = std.mem.splitScalar(u8, tsv, '\n');
    const header = line_it.next() orelse return error.InvalidControlFidelityHeader;
    if (!std.mem.eql(u8, std.mem.trimEnd(u8, header, "\r"), "family\tkey\tbytes\tctrl_sha")) {
        return error.InvalidControlFidelityHeader;
    }

    // Collect distinct families (up to 16) and validate every family covers all 260 expected keys.
    var families: [16][]const u8 = undefined;
    var fam_count: usize = 0;
    var row_total: usize = 0;
    while (line_it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        var fields = std.mem.splitScalar(u8, line, '\t');
        const row_family = fields.next() orelse return error.MalformedControlFidelityRow;
        const row_key = fields.next() orelse return error.MalformedControlFidelityRow;
        const bytes_s = fields.next() orelse return error.MalformedControlFidelityRow;
        const sha_s = fields.next() orelse return error.MalformedControlFidelityRow;
        if (fields.next() != null) return error.MalformedControlFidelityRow;
        if (row_family.len == 0 or row_key.len == 0 or sha_s.len != 64 or !isLowerHex(sha_s)) {
            return error.MalformedControlFidelityRow;
        }
        _ = std.fmt.parseInt(usize, bytes_s, 10) catch return error.MalformedControlFidelityRow;

        var known_fam = false;
        for (families[0..fam_count]) |f| {
            if (std.mem.eql(u8, f, row_family)) {
                known_fam = true;
                break;
            }
        }
        if (!known_fam) {
            if (fam_count >= families.len) return error.TooManyControlFidelityFamilies;
            families[fam_count] = row_family;
            fam_count += 1;
        }
        row_total += 1;
    }
    if (fam_count == 0) return error.EmptyControlFidelityTable;

    for (families[0..fam_count]) |fam| {
        var matched_for_fam: usize = 0;
        for (expected_keys.EXPECTED_ROW_KEYS) |row_set| {
            for (row_set.keys) |ek| {
                const res = try lookupControlFidelity(tsv, fam, ek);
                switch (res) {
                    .expected => matched_for_fam += 1,
                    .missing_key, .unverified_family => return error.ControlFidelityMissingKey,
                }
            }
        }
        // Check no extra or duplicate rows exist for this family.
        var fam_rows: usize = 0;
        var check_it = std.mem.splitScalar(u8, tsv, '\n');
        _ = check_it.next();
        while (check_it.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (line.len == 0) continue;
            var fields = std.mem.splitScalar(u8, line, '\t');
            const row_family = fields.next().?;
            if (std.mem.eql(u8, row_family, fam)) fam_rows += 1;
        }
        if (fam_rows != matched_for_fam) return error.ControlFidelityExtraOrDuplicateKey;
    }
    return row_total;
}

pub const ControlFidelityGate = struct {
    unverified_logged: bool = false,

    pub fn check(self: *ControlFidelityGate, tsv: []const u8, family: []const u8, key: []const u8, cmp: BitCmp, log_output: bool) !void {
        const res = try lookupControlFidelity(tsv, family, key);
        switch (res) {
            .unverified_family => {
                if (!self.unverified_logged) {
                    self.unverified_logged = true;
                    if (log_output) {
                        std.debug.print("CTRL_FIDELITY unverified family={s}\n", .{family});
                    }
                }
            },
            .missing_key => {
                if (log_output) {
                    std.debug.print("CTRL_FIDELITY_MISSING family={s} key={s}\n", .{ family, key });
                }
                return error.ControlFidelityMissingKey;
            },
            .expected => |exp| {
                const got_hex = std.fmt.bytesToHex(cmp.ctrl_sha, .lower);
                if (cmp.total_bytes != exp.bytes or !std.mem.eql(u8, &got_hex, &exp.sha)) {
                    if (log_output) {
                        std.debug.print(
                            "CTRL_FIDELITY_MISMATCH key={s} want={s} (bytes={d}) got={s} (bytes={d})\n",
                            .{ key, exp.sha, exp.bytes, got_hex, cmp.total_bytes },
                        );
                    }
                    return error.ControlFidelityMismatch;
                }
            },
        }
    }
};

var global_ctrl_fidelity: ControlFidelityGate = .{};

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
    }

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

pub fn fillBf16(dst: []u16, seed: u64, dist: Dist) void {
    var rng = Rng.init(seed);
    for (dst) |*v| v.* = qs.f32ToBf16(rng.nextF32(dist));
}

pub fn makeBf16(dev: qs.Device, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(dev, shape, .bfloat16);
    fillBf16(ot.tensor.hostSlice(u16).?, seed, dist);
    return ot;
}

pub fn fillF32(dst: []f32, seed: u64, dist: Dist) void {
    var rng = Rng.init(seed);
    for (dst) |*v| v.* = rng.nextF32(dist);
}

pub fn makeF32(dev: qs.Device, shape: []const i32, seed: u64, dist: Dist) !OwnedTensor {
    var ot = try allocOut(dev, shape, .float32);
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

// ── Shared bit-exact enforcement (used by both ParityRunner and BenchRunner) ─

pub fn verifyBitExactOrFail(comptime fail_tag: []const u8, key: []const u8, cmp: BitCmp, log_failure: bool) !void {
    if (!cmp.same) {
        if (log_failure) {
            std.debug.print(
                "{s} key={s} first_mismatch_byte={?d}\n",
                .{ fail_tag, key, cmp.first_mismatch_byte },
            );
        }
        return error.ParityBitMismatch;
    }
}

// ── ParityRunner (zero timing code, used by `qwen4-fus-parity`) ──────────────

pub const ParityRunner = struct {
    pub const is_bench = false;

    pub fn beginRow(id: []const u8) !void {
        const ctl = @import("controls.zig");
        try ctl.ensureProvenanceVerifiedOnce();
        ctl.clearDispatchCache();
        _ = try detectHostGpuFamilyOnce();
        installRanAtexit();
        printPinsOnce("parity");
        beginRowKeys(id);
        std.debug.print("qwen4_fus_parity {s}: start\n", .{id});
    }

    pub fn endRow(id: []const u8) !void {
        @import("controls.zig").clearDispatchCache();
        try endRowKeys(id);
    }

    pub fn runPair(
        key: []const u8,
        dtype: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) BitCmp,
    ) !void {
        return runPairImpl(key, dtype, "candidate_stub", ctx, run_ctrl, run_cand, check_last, true, true);
    }

    pub fn runCandidatePair(
        key: []const u8,
        dtype: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) BitCmp,
    ) !void {
        return runPairImpl(key, dtype, "candidate", ctx, run_ctrl, run_cand, check_last, true, true);
    }

    pub fn runPairImpl(
        key: []const u8,
        dtype: []const u8,
        arm_label: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) BitCmp,
        log_output: bool,
        enforce_row_guards: bool,
    ) !void {
        if (enforce_row_guards) try recordRowKey(key);
        try run_ctrl(ctx);
        try run_cand(ctx);
        const cmp = check_last(ctx);
        if (log_output) {
            const sha_hex = std.fmt.bytesToHex(cmp.ctrl_sha, .lower);
            std.debug.print(
                "PARITYROW key={s} dtype={s} arm={s} bits={s} bytes={d} ctrl_sha={s}\n",
                .{ key, dtype, arm_label, if (cmp.same) "same" else "differ", cmp.total_bytes, sha_hex },
            );
        }
        try verifyBitExactOrFail("PARITY_FAIL", key, cmp, log_output);
        if (enforce_row_guards) {
            const family = try detectHostGpuFamilyOnce();
            try global_ctrl_fidelity.check(CTRL_FIDELITY_TSV, family, key, cmp, log_output);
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

test "qwen4_fus_unit: Rng and fillBf16/fillF32 match pinned #16 golden values" {
    // seed == 0 maps to SplitMix64 golden-ratio constant.
    var rng0 = Rng.init(0);
    try std.testing.expectEqual(GOLDEN_SEED0_FIRST_NORM_BITS, @as(u32, @bitCast(rng0.nextF32(.normal))));

    // Normal distribution (Irwin-Hall * 0.85).
    var rng_n = Rng.init(GOLDEN_SEED);
    for (GOLDEN_NORM_F32_BITS) |want_bits| {
        try std.testing.expectEqual(want_bits, @as(u32, @bitCast(rng_n.nextF32(.normal))));
    }

    // Wide distribution (16 values hit all 7 scale buckets 1e-4..1e2).
    var rng_w = Rng.init(GOLDEN_SEED);
    for (GOLDEN_WIDE_F32_BITS) |want_bits| {
        try std.testing.expectEqual(want_bits, @as(u32, @bitCast(rng_w.nextF32(.wide))));
    }

    // fillBf16 / fillF32 buffers equal the pinned golden values.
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

test "qwen4_fus_unit: RowKeyTracker enforces exact per-row normal+wide key sets" {
    // Structural check on EXPECTED_ROW_KEYS: 24 rows (21 class-A + LIN-02/LIN-04/MOE-11), 260 keys, every row balanced norm+wide.
    try std.testing.expectEqual(@as(usize, 24), expected_keys.EXPECTED_ROW_KEYS.len);
    var total_keys: usize = 0;
    for (expected_keys.EXPECTED_ROW_KEYS) |entry| {
        var norm_n: usize = 0;
        var wide_n: usize = 0;
        for (entry.keys) |k| {
            if (std.mem.endsWith(u8, k, "_norm")) norm_n += 1;
            if (std.mem.endsWith(u8, k, "_wide")) wide_n += 1;
        }
        try std.testing.expect(norm_n > 0);
        try std.testing.expectEqual(norm_n, wide_n);
        try std.testing.expectEqual(entry.keys.len, norm_n + wide_n);
        total_keys += entry.keys.len;
    }
    try std.testing.expectEqual(@as(usize, 260), total_keys);

    const drf04 = expected_keys.expectedKeysForRow("DRF-04").?;
    // Recording without begin() fails closed with RowNotStarted.
    var unstarted: RowKeyTracker = .{};
    try std.testing.expectError(error.RowNotStarted, unstarted.record(drf04[0]));

    // Exact match passes.
    var tr: RowKeyTracker = .{};
    tr.begin("DRF-04");
    for (drf04) |k| try tr.record(k);
    try std.testing.expectEqual(drf04.len, try tr.verifyAndFinish("DRF-04", false));

    // Missing wide keys fails closed with MissingRowKey.
    tr.begin("DRF-04");
    for (drf04) |k| {
        if (std.mem.endsWith(u8, k, "_norm")) try tr.record(k);
    }
    try std.testing.expectError(error.MissingRowKey, tr.verifyAndFinish("DRF-04", false));

    // Extra key fails closed with UnexpectedRowKey.
    tr.begin("DRF-04");
    for (drf04) |k| try tr.record(k);
    try tr.record("DRF-04/extra_norm");
    try std.testing.expectError(error.UnexpectedRowKey, tr.verifyAndFinish("DRF-04", false));

    // Duplicate key fails closed on record.
    tr.begin("DRF-04");
    try tr.record(drf04[0]);
    try std.testing.expectError(error.DuplicateRowKey, tr.record(drf04[0]));
    tr.reset();

    // Unknown row fails closed.
    try std.testing.expectError(error.UnknownRowId, verifyRowKeysWithLog("NO-SUCH-ROW", &.{}, false, false));

    // Bench mode enforces exact bijection over `_norm` keys only (1 input set per served shape).
    tr.begin("DRF-04");
    for (drf04) |k| {
        if (std.mem.endsWith(u8, k, "_norm")) try tr.record(k);
    }
    try std.testing.expectEqual(drf04.len / 2, try tr.verifyAndFinishBench("DRF-04", false));
    tr.begin("DRF-04");
    try tr.record(drf04[0]); // missing remaining _norm key
    try std.testing.expectError(error.MissingRowKey, tr.verifyAndFinishBench("DRF-04", false));
    tr.begin("DRF-04");
    for (drf04) |k| try tr.record(k); // includes _wide -> rejected in bench mode
    try std.testing.expectError(error.UnexpectedRowKey, tr.verifyAndFinishBench("DRF-04", false));
}

test "qwen4_fus_unit: ParityRunner.runPair and verifyBitExactOrFail reject differing candidate" {
    const FakeCtx = struct {
        ctrl_out: [4]u8 = @splat(0),
        cand_out: [4]u8 = @splat(0),
        cand_xor: u8 = 0,

        fn runCtrl(self: *@This()) anyerror!void {
            self.ctrl_out = .{ 0x11, 0x22, 0x33, 0x44 };
        }
        fn runCand(self: *@This()) anyerror!void {
            self.cand_out = .{ 0x11, 0x22, 0x33, 0x44 ^ self.cand_xor };
        }
        fn check(self: *@This()) BitCmp {
            return compareBytesBitExact(&self.ctrl_out, &self.cand_out);
        }
    };

    var same_ctx: FakeCtx = .{ .cand_xor = 0 };
    try ParityRunner.runPairImpl("UNIT/same", "bf16", "candidate", &same_ctx, FakeCtx.runCtrl, FakeCtx.runCand, FakeCtx.check, false, false);

    var diff_ctx: FakeCtx = .{ .cand_xor = 0x01 };
    try std.testing.expectError(
        error.ParityBitMismatch,
        ParityRunner.runPairImpl("UNIT/diff", "bf16", "candidate", &diff_ctx, FakeCtx.runCtrl, FakeCtx.runCand, FakeCtx.check, false, false),
    );

    const bad_cmp = compareBytesBitExact("abcd", "abce");
    try std.testing.expectError(
        error.ParityBitMismatch,
        verifyBitExactOrFail("BENCH_PARITY_FAIL", "UNIT/bench_diff", bad_cmp, false),
    );
    const ok_cmp = compareBytesBitExact("abcd", "abcd");
    try verifyBitExactOrFail("BENCH_PARITY_FAIL", "UNIT/bench_same", ok_cmp, false);
}

test "qwen4_fus_unit: ProvenanceGate fails closed on tampered blob without caching failure" {
    const blob = "kernel void g() {}\n";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(blob, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    const tsv = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256\trows\n" ++
        "reference/g.metal\tdavidtai/plugins\t" ++ PIN_PLUGINS ++ "\tsrc/g.metal\tMIT\t" ++ hex ++ "\tROW-1\n";

    var gate: ProvenanceGate = .{};
    // Tampered blob fails closed on every call (never cached as verified).
    try std.testing.expectError(
        error.ProvenanceSha256Mismatch,
        gate.ensureOnce(&.{.{ .local_path = "reference/g.metal", .bytes = "kernel void g() { }\n" }}, tsv, false),
    );
    try std.testing.expect(!gate.verified);
    try std.testing.expectError(
        error.ProvenanceSha256Mismatch,
        gate.ensureOnce(&.{.{ .local_path = "reference/g.metal", .bytes = "kernel void g() { }\n" }}, tsv, false),
    );
    // Valid blob verifies and caches.
    try gate.ensureOnce(&.{.{ .local_path = "reference/g.metal", .bytes = blob }}, tsv, false);
    try std.testing.expect(gate.verified);
}

test "qwen4_fus_unit: RanIdTracker refuses duplicate and unknown row ids" {
    var ids: RanIdTracker = .{};
    try ids.record("EPI-01");
    try std.testing.expectError(error.DuplicateRowId, ids.record("EPI-01"));
    try std.testing.expectError(error.UnknownRowId, ids.record("NO-SUCH-ROW"));
}

test "qwen4_fus_unit: CTRL_FIDELITY.tsv golden table validates 260 keys and per-family check" {
    // 1. Embedded CTRL_FIDELITY.tsv covers all 260 canonical keys with valid 64-hex SHA-256s.
    const total_rows = try validateControlFidelityTable(CTRL_FIDELITY_TSV);
    try std.testing.expect(total_rows >= 260 and (total_rows % 260) == 0);

    // 2. Family formatting helper extracts macOS major cleanly.
    var fbuf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("Apple M5 Max;macos=27", formatGpuFamily(&fbuf, "Apple M5 Max", "27.2.1"));
    try std.testing.expectEqualStrings("Apple M3 Ultra;macos=15", formatGpuFamily(&fbuf, "Apple M3 Ultra", "15.4"));

    // 3. Matching family + matching sha passes; mutated sha or byte length fails closed.
    const sample_bytes = "ctrl-output-bytes";
    const ok_cmp = compareBytesBitExact(sample_bytes, sample_bytes);
    const ok_hex = std.fmt.bytesToHex(ok_cmp.ctrl_sha, .lower);
    const mini_tsv = "family\tkey\tbytes\tctrl_sha\n" ++
        "TestGPU;macos=27\tEPI-01/M1_H16_S9856_norm\t17\t" ++ ok_hex ++ "\n";

    var fg: ControlFidelityGate = .{};
    try fg.check(mini_tsv, "TestGPU;macos=27", "EPI-01/M1_H16_S9856_norm", ok_cmp, false);

    // Mutated control output (simulating wrong grid/TG/constant) -> ControlFidelityMismatch.
    const bad_cmp = compareBytesBitExact("ctrl-output-MUTAT", "ctrl-output-MUTAT");
    try std.testing.expectError(
        error.ControlFidelityMismatch,
        fg.check(mini_tsv, "TestGPU;macos=27", "EPI-01/M1_H16_S9856_norm", bad_cmp, false),
    );
    // Missing key on a verified family -> ControlFidelityMissingKey.
    try std.testing.expectError(
        error.ControlFidelityMissingKey,
        fg.check(mini_tsv, "TestGPU;macos=27", "EPI-01/missing_key", ok_cmp, false),
    );
    // Unverified GPU family -> does not fail, sets unverified_logged once.
    try std.testing.expect(!fg.unverified_logged);
    try fg.check(mini_tsv, "OtherGPU;macos=26", "EPI-01/M1_H16_S9856_norm", bad_cmp, false);
    try std.testing.expect(fg.unverified_logged);
}

test "qwen4_fus_unit: RowKeyTracker slice tracking fails closed on missing, unexpected, or unstarted keys" {
    const lin01_keys = expected_keys.expectedKeysForRow("LIN-01") orelse return error.UnknownRowId;

    // 1. Recording without begin/beginSlice fails closed with RowNotStarted.
    var unstarted: RowKeyTracker = .{};
    try std.testing.expectError(error.RowNotStarted, unstarted.record("LIN-01/rotate_M1_K1024_norm"));

    // 2. Complete LIN-01/rotate_ slice passes and reports exact 18 keys.
    var ok_rot: RowKeyTracker = .{};
    ok_rot.beginSlice("LIN-01", "LIN-01/rotate_");
    for (lin01_keys) |k| {
        if (std.mem.startsWith(u8, k, "LIN-01/rotate_")) try ok_rot.record(k);
    }
    try std.testing.expectEqual(@as(usize, 18), try ok_rot.verifyAndFinishSlice("LIN-01", "LIN-01/rotate_", false));

    // 3. Slice missing one expected key fails closed with MissingRowKey.
    var missing_rot: RowKeyTracker = .{};
    missing_rot.beginSlice("LIN-01", "LIN-01/rotate_");
    var skipped_one = false;
    for (lin01_keys) |k| {
        if (std.mem.startsWith(u8, k, "LIN-01/rotate_")) {
            if (!skipped_one) {
                skipped_one = true;
                continue;
            }
            try missing_rot.record(k);
        }
    }
    try std.testing.expectError(error.MissingRowKey, missing_rot.verifyAndFinishSlice("LIN-01", "LIN-01/rotate_", false));

    // 4. Slice receiving a key outside its prefix fails closed with UnexpectedRowKey.
    var wrong_pfx: RowKeyTracker = .{};
    wrong_pfx.beginSlice("LIN-01", "LIN-01/rotate_");
    for (lin01_keys) |k| {
        if (std.mem.startsWith(u8, k, "LIN-01/rotate_")) try wrong_pfx.record(k);
    }
    try wrong_pfx.record("LIN-01/gemv_qkvi_b256f_M1_N9856_K2048_fast4_norm");
    try std.testing.expectError(error.UnexpectedRowKey, wrong_pfx.verifyAndFinishSlice("LIN-01", "LIN-01/rotate_", false));

    // 5. Complete LIN-01/gemv_ slice passes and reports exact 32 keys.
    var ok_gemv: RowKeyTracker = .{};
    ok_gemv.beginSlice("LIN-01", "LIN-01/gemv_");
    for (lin01_keys) |k| {
        if (std.mem.startsWith(u8, k, "LIN-01/gemv_")) try ok_gemv.record(k);
    }
    try std.testing.expectEqual(@as(usize, 32), try ok_gemv.verifyAndFinishSlice("LIN-01", "LIN-01/gemv_", false));
}
