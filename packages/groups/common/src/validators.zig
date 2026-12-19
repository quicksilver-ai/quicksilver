// SPDX-License-Identifier: Apache-2.0
//! Single-owner Apple Metal toolchain metallib reader for Kernel Groups (#221, #249 / VL-E1)
//! and G-AIR:
//!   - Resolves and verifies Apple's Metal toolchain strictly through the build-configured
//!     `scripts/ci/fetch-pinned.sh --verify metal-toolchain` (the single owner of `pins.tsv`,
//!     admitted compiler versions, and sibling binary checks). Keeps no `xcrun` or version
//!     parsing of its own.
//!   - `validateMetallibFile`: hashes the file before and after tool invocations, verifies
//!     `Format: MetalLib`, `MagicWord: MTLB`, and exact `FileSize` via `metal-readobj --file-headers`,
//!     lists exact defined symbols via `metal-nm --defined-only -j`, and rejects duplicates,
//!     missing entries, truncation, trailing bytes, and non-regular files.
//!   - `extractMetallibAirBitcode`: resolves the toolchain once, validates format and exact
//!     symbol presence without computing an unused hash, and extracts the function's AIR bitcode
//!     directly to stdout via `metal-objcopy --keep-symbol=... --output-target=irobject`.

const std = @import("std");
const builtin = @import("builtin");
const kg_val_opts = @import("kg_val_opts");

pub const MAX_ENTRIES: usize = 64;

pub const ValidationError = error{
    EmptyArtifact,
    CannotReadArtifact,
    NonRegularInput,
    MissingEntryPoint,
    TooManyEntries,
    ToolMissing,
    MetalToolchainVersionMismatch,
    InvalidMetallib,
    MalformedMetallib,
    BitcodeExtractionFailed,
    OutOfMemory,
};

pub const MetallibCheckOpts = struct {
    entry_names: []const []const u8,
};

pub const MetallibReport = struct {
    defined_symbol_count: usize,
    metal_version: []u8,
    sha256: [32]u8,

    pub fn deinit(self: *MetallibReport, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_version);
        self.metal_version = &.{};
    }
};

pub const ParsedVerifyOutput = struct {
    metal_bin: []const u8,
    metallib_bin: []const u8,
    tool_dir: []const u8,
    admitted_ver: []const u8,
    full_ver: []const u8,
    installed_dir: []const u8,
};

/// Parse the 6-field TSV line from `fetch-pinned.sh --verify metal-toolchain`:
/// `<metal_bin>\t<metallib_bin>\t<admitted_ver>\t<full_ver>\t<installed_dir>\t<developer_dir>`.
/// Rejects multi-line output, wrong field count (must be exactly 6), or empty required fields.
pub fn parseVerifyOutput(stdout: []const u8) ValidationError!ParsedVerifyOutput {
    var line = stdout;
    if (line.len > 0 and line[line.len - 1] == '\n') {
        line = line[0 .. line.len - 1];
        if (line.len > 0 and line[line.len - 1] == '\r') {
            line = line[0 .. line.len - 1];
        }
    }
    if (line.len == 0 or std.mem.indexOfAny(u8, line, "\r\n") != null) {
        return ValidationError.MetalToolchainVersionMismatch;
    }

    var fields: [6][]const u8 = undefined;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, line, '\t');
    while (it.next()) |field| {
        if (count >= fields.len) return ValidationError.MetalToolchainVersionMismatch;
        fields[count] = field;
        count += 1;
    }
    if (count != fields.len) return ValidationError.MetalToolchainVersionMismatch;

    if (fields[0].len == 0 or fields[1].len == 0 or fields[2].len == 0 or fields[3].len == 0 or fields[5].len == 0) {
        return ValidationError.MetalToolchainVersionMismatch;
    }
    const tool_dir = std.fs.path.dirname(fields[0]) orelse
        return ValidationError.MetalToolchainVersionMismatch;

    return .{
        .metal_bin = fields[0],
        .metallib_bin = fields[1],
        .tool_dir = tool_dir,
        .admitted_ver = fields[2],
        .full_ver = fields[3],
        .installed_dir = fields[4],
    };
}

fn logChildStderr(tool: []const u8, stderr: []const u8) void {
    const trimmed = std.mem.trim(u8, stderr, " \t\r\n");
    if (trimmed.len == 0) return;
    const max_len: usize = 512;
    const snippet = if (trimmed.len > max_len) trimmed[0..max_len] else trimmed;
    std.debug.print("[qs-kg-validate] {s} stderr: {s}\n", .{ tool, snippet });
}

pub const MetalToolchain = struct {
    metal_path: []u8,
    metallib_path: []u8,
    readobj_path: []u8,
    nm_path: []u8,
    objcopy_path: []u8,
    version: []u8,

    pub fn deinit(self: *MetalToolchain, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_path);
        allocator.free(self.metallib_path);
        allocator.free(self.readobj_path);
        allocator.free(self.nm_path);
        allocator.free(self.objcopy_path);
        allocator.free(self.version);
    }

    /// Resolve Apple's Metal toolchain through the build-configured `scripts/ci/fetch-pinned.sh`.
    /// Only verifier spawn failure and rc=3 map to `ToolMissing`; any other non-zero exit,
    /// signal, output overflow, or malformed TSV maps to `MetalToolchainVersionMismatch`.
    pub fn resolve(
        allocator: std.mem.Allocator,
        io: std.Io,
    ) ValidationError!MetalToolchain {
        return resolveWithVerifier(allocator, io, kg_val_opts.fetch_pinned_path);
    }

    fn resolveWithVerifier(
        allocator: std.mem.Allocator,
        io: std.Io,
        fetch_pinned_path: []const u8,
    ) ValidationError!MetalToolchain {
        if (fetch_pinned_path.len == 0 or !std.fs.path.isAbsolute(fetch_pinned_path)) {
            return ValidationError.MetalToolchainVersionMismatch;
        }

        const res = std.process.run(allocator, io, .{
            .argv = &.{ "/bin/bash", fetch_pinned_path, "--verify", "metal-toolchain" },
            .stdout_limit = .limited(8192),
            .stderr_limit = .limited(4 * 1024 * 1024),
        }) catch |err| switch (err) {
            error.OutOfMemory => return ValidationError.OutOfMemory,
            error.StreamTooLong => return ValidationError.MetalToolchainVersionMismatch,
            else => return ValidationError.ToolMissing,
        };
        defer allocator.free(res.stdout);
        defer allocator.free(res.stderr);

        switch (res.term) {
            .exited => |code| {
                if (code == 3) return ValidationError.ToolMissing;
                if (code != 0) {
                    logChildStderr("fetch-pinned", res.stderr);
                    return ValidationError.MetalToolchainVersionMismatch;
                }
            },
            else => {
                logChildStderr("fetch-pinned", res.stderr);
                return ValidationError.MetalToolchainVersionMismatch;
            },
        }

        const parsed = try parseVerifyOutput(res.stdout);

        const metal_path = allocator.dupe(u8, parsed.metal_bin) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(metal_path);
        const metallib_path = allocator.dupe(u8, parsed.metallib_bin) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(metallib_path);
        const readobj_path = std.fmt.allocPrint(allocator, "{s}/metal-readobj", .{parsed.tool_dir}) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(readobj_path);
        const nm_path = std.fmt.allocPrint(allocator, "{s}/metal-nm", .{parsed.tool_dir}) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(nm_path);
        const objcopy_path = std.fmt.allocPrint(allocator, "{s}/metal-objcopy", .{parsed.tool_dir}) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(objcopy_path);
        const version = allocator.dupe(u8, parsed.full_ver) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(version);

        return .{
            .metal_path = metal_path,
            .metallib_path = metallib_path,
            .readobj_path = readobj_path,
            .nm_path = nm_path,
            .objcopy_path = objcopy_path,
            .version = version,
        };
    }
};

const FileSnapshot = struct {
    size: u64,
    sha256: ?[32]u8,
};

fn snapshotRegularFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    compute_hash: bool,
) ValidationError!FileSnapshot {
    if (path.len == 0) return ValidationError.CannotReadArtifact;
    const cwd = std.Io.Dir.cwd();
    const st = cwd.statFile(io, path, .{}) catch return ValidationError.CannotReadArtifact;
    if (st.kind != .file) return ValidationError.NonRegularInput;
    if (st.size == 0) return ValidationError.EmptyArtifact;
    if (!compute_hash) {
        return .{ .size = st.size, .sha256 = null };
    }
    const bytes = cwd.readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024)) catch
        return ValidationError.CannotReadArtifact;
    defer allocator.free(bytes);
    if (bytes.len == 0) return ValidationError.EmptyArtifact;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return .{ .size = bytes.len, .sha256 = digest };
}

/// Prefix relative paths starting with `-` with `./` so toolchain binaries never misparse
/// filenames as CLI flags (`metal-readobj` does not accept `--`).
fn safeToolArgPath(allocator: std.mem.Allocator, path: []const u8) ValidationError![]u8 {
    if (path.len > 0 and path[0] == '-') {
        return std.fmt.allocPrint(allocator, "./{s}", .{path}) catch return ValidationError.OutOfMemory;
    }
    return allocator.dupe(u8, path) catch return ValidationError.OutOfMemory;
}

/// Verify `metal-readobj --file-headers` reports `Format: MetalLib`, `MagicWord: MTLB`, and a
/// declared `FileSize` matching `expected_size` exactly (catches truncation and trailing bytes).
pub fn verifyReadobjHeader(stdout: []const u8, expected_size: u64) bool {
    var saw_format = false;
    var saw_magic = false;
    var saw_size = false;
    var it = std.mem.splitScalar(u8, stdout, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (std.mem.eql(u8, line, "Format: MetalLib")) saw_format = true;
        if (std.mem.eql(u8, line, "MagicWord: MTLB")) saw_magic = true;
        if (std.mem.startsWith(u8, line, "FileSize:")) {
            const val = std.mem.trim(u8, line["FileSize:".len..], " \t\r");
            const parsed = std.fmt.parseInt(u64, val, 0) catch return false;
            if (parsed != expected_size) return false;
            saw_size = true;
        }
    }
    return saw_format and saw_magic and saw_size;
}

/// Parse defined symbol names from `metal-nm --defined-only -j` output, reject duplicate
/// definitions and empty tables (`MalformedMetallib`), and verify every requested entry name
/// matches exactly (`MissingEntryPoint`).
pub fn parseUniqueDefinedSymbols(
    allocator: std.mem.Allocator,
    stdout: []const u8,
    entry_names: []const []const u8,
) ValidationError!usize {
    if (entry_names.len == 0) return ValidationError.MissingEntryPoint;
    if (entry_names.len > MAX_ENTRIES) return ValidationError.TooManyEntries;
    for (entry_names) |want| {
        if (want.len == 0) return ValidationError.MissingEntryPoint;
    }

    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(allocator);
    var matched: [MAX_ENTRIES]bool = @splat(false);

    var line_it = std.mem.splitScalar(u8, stdout, '\n');
    while (line_it.next()) |raw_line| {
        const nm = std.mem.trim(u8, raw_line, " \t\r");
        if (nm.len == 0) continue;
        for (names.items) |prev| {
            if (std.mem.eql(u8, prev, nm)) return ValidationError.MalformedMetallib;
        }
        names.append(allocator, nm) catch return ValidationError.OutOfMemory;
        for (entry_names, 0..) |want, idx| {
            if (std.mem.eql(u8, want, nm)) matched[idx] = true;
        }
    }
    if (names.items.len == 0) return ValidationError.MalformedMetallib;

    for (0..entry_names.len) |idx| {
        if (!matched[idx]) return ValidationError.MissingEntryPoint;
    }
    return names.items.len;
}

fn validateMetallibWithToolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: *const MetalToolchain,
    path: []const u8,
    entry_names: []const []const u8,
    compute_hash: bool,
) ValidationError!MetallibReport {
    const before = try snapshotRegularFile(allocator, io, path, compute_hash);

    const safe_path = try safeToolArgPath(allocator, path);
    defer allocator.free(safe_path);

    const ro_res = std.process.run(allocator, io, .{
        .argv = &.{ tc.readobj_path, "--file-headers", safe_path },
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch |err| switch (err) {
        error.OutOfMemory => return ValidationError.OutOfMemory,
        else => return ValidationError.InvalidMetallib,
    };
    defer allocator.free(ro_res.stdout);
    defer allocator.free(ro_res.stderr);
    if (ro_res.term != .exited or ro_res.term.exited != 0) {
        logChildStderr("metal-readobj", ro_res.stderr);
        return ValidationError.InvalidMetallib;
    }
    if (!verifyReadobjHeader(ro_res.stdout, before.size)) {
        return ValidationError.InvalidMetallib;
    }

    const nm_res = std.process.run(allocator, io, .{
        .argv = &.{ tc.nm_path, "--defined-only", "-j", "--", safe_path },
        .stdout_limit = .limited(4 * 1024 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch |err| switch (err) {
        error.OutOfMemory => return ValidationError.OutOfMemory,
        else => return ValidationError.InvalidMetallib,
    };
    defer allocator.free(nm_res.stdout);
    defer allocator.free(nm_res.stderr);
    if (nm_res.term != .exited or nm_res.term.exited != 0) {
        logChildStderr("metal-nm", nm_res.stderr);
        return ValidationError.InvalidMetallib;
    }

    const defined_symbol_count = try parseUniqueDefinedSymbols(allocator, nm_res.stdout, entry_names);

    const after = try snapshotRegularFile(allocator, io, path, compute_hash);
    if (after.size != before.size) return ValidationError.CannotReadArtifact;
    var digest: [32]u8 = @splat(0);
    if (compute_hash) {
        const d1 = before.sha256.?;
        const d2 = after.sha256.?;
        if (!std.mem.eql(u8, &d1, &d2)) return ValidationError.CannotReadArtifact;
        digest = d1;
    }

    const ver_copy = allocator.dupe(u8, tc.version) catch return ValidationError.OutOfMemory;
    return .{
        .defined_symbol_count = defined_symbol_count,
        .metal_version = ver_copy,
        .sha256 = digest,
    };
}

/// Validate a Metal `.metallib` file on disk using Apple's pinned Metal toolchain.
pub fn validateMetallibFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    opts: MetallibCheckOpts,
) ValidationError!MetallibReport {
    if (opts.entry_names.len == 0) return ValidationError.MissingEntryPoint;
    if (opts.entry_names.len > MAX_ENTRIES) return ValidationError.TooManyEntries;
    for (opts.entry_names) |want| {
        if (want.len == 0) return ValidationError.MissingEntryPoint;
    }

    _ = try snapshotRegularFile(allocator, io, path, false);
    var tc = try MetalToolchain.resolve(allocator, io);
    defer tc.deinit(allocator);

    return validateMetallibWithToolchain(allocator, io, &tc, path, opts.entry_names, true);
}

fn hasValidBitcodeMagic(bytes: []const u8) bool {
    if (bytes.len < 4) return false;
    // Raw LLVM bitcode (`BC\xc0\xde`) or Darwin bitcode wrapper (`\xde\xc0\x17\x0b`).
    return (bytes[0] == 'B' and bytes[1] == 'C' and bytes[2] == 0xc0 and bytes[3] == 0xde) or
        (bytes[0] == 0xde and bytes[1] == 0xc0 and bytes[2] == 0x17 and bytes[3] == 0x0b);
}

fn extractAirWithToolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: *const MetalToolchain,
    path: []const u8,
    entry_name: []const u8,
) ValidationError![]u8 {
    // Validate format and exact symbol presence first (`metal-objcopy` exits 0
    // with an empty module when `--keep-symbol` does not match).
    var report = try validateMetallibWithToolchain(allocator, io, tc, path, &.{entry_name}, false);
    report.deinit(allocator);

    const safe_path = try safeToolArgPath(allocator, path);
    defer allocator.free(safe_path);
    const keep_arg = std.fmt.allocPrint(allocator, "--keep-symbol={s}", .{entry_name}) catch
        return ValidationError.OutOfMemory;
    defer allocator.free(keep_arg);

    const oc_res = std.process.run(allocator, io, .{
        .argv = &.{ tc.objcopy_path, keep_arg, "--output-target=irobject", safe_path, "-" },
        .stdout_limit = .limited(32 * 1024 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch |err| switch (err) {
        error.OutOfMemory => return ValidationError.OutOfMemory,
        else => return ValidationError.BitcodeExtractionFailed,
    };
    defer allocator.free(oc_res.stderr);
    if (oc_res.term != .exited or oc_res.term.exited != 0 or !hasValidBitcodeMagic(oc_res.stdout)) {
        logChildStderr("metal-objcopy", oc_res.stderr);
        allocator.free(oc_res.stdout);
        return ValidationError.BitcodeExtractionFailed;
    }
    return oc_res.stdout;
}

/// Extract a single kernel's AIR bitcode from a `.metallib` using Apple's pinned `metal-objcopy`
/// (piped to stdout with zero temp files), ready for G-AIR to feed into `llvm-dis`.
pub fn extractMetallibAirBitcode(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    entry_name: []const u8,
) ValidationError![]u8 {
    if (entry_name.len == 0) return ValidationError.MissingEntryPoint;
    _ = try snapshotRegularFile(allocator, io, path, false);

    var tc = try MetalToolchain.resolve(allocator, io);
    defer tc.deinit(allocator);

    return extractAirWithToolchain(allocator, io, &tc, path, entry_name);
}

/// Test-only helpers so production builds can never override `fetch-pinned.sh`.
fn resolveWithTestVerifier(
    allocator: std.mem.Allocator,
    io: std.Io,
    fake_script_path: []const u8,
) ValidationError!MetalToolchain {
    comptime {
        if (!builtin.is_test) @compileError("resolveWithTestVerifier is test-only");
    }
    return MetalToolchain.resolveWithVerifier(allocator, io, fake_script_path);
}

fn validateWithTestVerifier(
    allocator: std.mem.Allocator,
    io: std.Io,
    fake_script_path: []const u8,
    path: []const u8,
    entry_names: []const []const u8,
) ValidationError!MetallibReport {
    comptime {
        if (!builtin.is_test) @compileError("validateWithTestVerifier is test-only");
    }
    var tc = try MetalToolchain.resolveWithVerifier(allocator, io, fake_script_path);
    defer tc.deinit(allocator);
    return validateMetallibWithToolchain(allocator, io, &tc, path, entry_names, true);
}

fn extractWithTestVerifier(
    allocator: std.mem.Allocator,
    io: std.Io,
    fake_script_path: []const u8,
    path: []const u8,
    entry_name: []const u8,
) ValidationError![]u8 {
    comptime {
        if (!builtin.is_test) @compileError("extractWithTestVerifier is test-only");
    }
    var tc = try MetalToolchain.resolveWithVerifier(allocator, io, fake_script_path);
    defer tc.deinit(allocator);
    return extractAirWithToolchain(allocator, io, &tc, path, entry_name);
}

pub fn compileSmokeMetallibForTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: *const MetalToolchain,
    tmp: *std.testing.TmpDir,
) ![]u8 {
    comptime {
        if (!builtin.is_test) @compileError("compileSmokeMetallibForTest is test-only");
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "qs_kernel.h", .data = @import("quickgroup_common_header").QS_KERNEL_HEADER });
    try tmp.dir.writeFile(io, .{ .sub_path = "qs_smoke_kernel.qk.hpp", .data = @import("quickgroup_common_smoke_msl").QS_SMOKE_KERNEL_SRC });
    const tmp_dir_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_dir_path);
    const src_path = try std.fmt.allocPrint(allocator, "{s}/qs_smoke_kernel.qk.hpp", .{tmp_dir_path});
    defer allocator.free(src_path);
    const air_path = try std.fmt.allocPrint(allocator, "{s}/qs_smoke.air", .{tmp_dir_path});
    defer allocator.free(air_path);
    const mtlb_path = try std.fmt.allocPrint(allocator, "{s}/qs_smoke.metallib", .{tmp_dir_path});
    errdefer allocator.free(mtlb_path);
    const inc_arg = try std.fmt.allocPrint(allocator, "-I{s}", .{tmp_dir_path});
    defer allocator.free(inc_arg);

    const comp_res = try std.process.run(allocator, io, .{
        .argv = &.{ tc.metal_path, "-x", "metal", "-std=metal3.2", "-O2", "-fmetal-math-mode=safe", "-DQS_REQUIRE_PRECISE=1", inc_arg, "-c", src_path, "-o", air_path },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    });
    defer allocator.free(comp_res.stdout);
    defer allocator.free(comp_res.stderr);
    if (comp_res.term != .exited or comp_res.term.exited != 0) return error.SmokeCompileFailed;

    const link_res = try std.process.run(allocator, io, .{
        .argv = &.{ tc.metallib_path, air_path, "-o", mtlb_path },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    });
    defer allocator.free(link_res.stdout);
    defer allocator.free(link_res.stderr);
    if (link_res.term != .exited or link_res.term.exited != 0) return error.SmokeCompileFailed;
    return mtlb_path;
}

test "validators: parseVerifyOutput requires exact 6 TSV fields and rejects malformed output" {
    const ok = try parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\t/dev/dir\n");
    try std.testing.expectEqualStrings("/tc/bin/metal", ok.metal_bin);
    try std.testing.expectEqualStrings("/tc/bin/metallib", ok.metallib_bin);
    try std.testing.expectEqualStrings("/tc/bin", ok.tool_dir);
    try std.testing.expectEqualStrings("32023.921", ok.admitted_ver);
    try std.testing.expectEqualStrings("32023.921.6", ok.full_ver);
    try std.testing.expectEqualStrings("/tc/bin", ok.installed_dir);

    const ok_empty_dir = try parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t\t/dev/dir\n");
    try std.testing.expectEqualStrings("32023.922.4", ok_empty_dir.full_ver);
    try std.testing.expectEqualStrings("", ok_empty_dir.installed_dir);

    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\n"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\t/dev/dir\textra\n"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\t/dev/dir\nsecond\n"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput(""));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t\t/tc/bin\t/dev/dir\n"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("bare_metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\t/dev/dir\n"));
}

test "validators: parseUniqueDefinedSymbols and verifyReadobjHeader reject duplicates, prefixes, and size mismatches" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 2), try parseUniqueDefinedSymbols(allocator, "k_a\nk_b\n", &.{"k_a"}));
    try std.testing.expectError(ValidationError.MalformedMetallib, parseUniqueDefinedSymbols(allocator, "k_a\nk_b\nk_a\n", &.{"k_a"}));
    try std.testing.expectError(ValidationError.MalformedMetallib, parseUniqueDefinedSymbols(allocator, "\n  \n", &.{"k_a"}));
    try std.testing.expectError(ValidationError.MissingEntryPoint, parseUniqueDefinedSymbols(allocator, "k_alpha\n", &.{"k_a"}));
    try std.testing.expectError(ValidationError.MissingEntryPoint, parseUniqueDefinedSymbols(allocator, "k_a\n", &.{}));

    var too_many: [MAX_ENTRIES + 1][]const u8 = undefined;
    @memset(&too_many, "k_a");
    try std.testing.expectError(ValidationError.TooManyEntries, parseUniqueDefinedSymbols(allocator, "k_a\n", &too_many));

    const hdr_ok = "Format: MetalLib\nMetalLibHeader {\n  MagicWord: MTLB\n  FileSize: 0x100\n}\n";
    try std.testing.expect(verifyReadobjHeader(hdr_ok, 0x100));
    try std.testing.expect(!verifyReadobjHeader(hdr_ok, 0x99));
    try std.testing.expect(!verifyReadobjHeader("Format: MetalLib\nMagicWord: MTLB\n", 0x100));
}

test "validators: verifier error codes, signals, empty/overflow output, and post-verify tool failures never return ToolMissing" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // rc=3 -> ToolMissing; rc=1, rc=2, signal, empty stdout, >8KiB stdout, 4 fields, 6 fields -> Mismatch.
    const scripts = [_]struct { name: []const u8, body: []const u8, expected: ValidationError }{
        .{ .name = "rc3.sh", .body = "#!/bin/bash\nexit 3\n", .expected = ValidationError.ToolMissing },
        .{ .name = "rc1.sh", .body = "#!/bin/bash\necho unadmitted >&2\nexit 1\n", .expected = ValidationError.MetalToolchainVersionMismatch },
        .{ .name = "rc2.sh", .body = "#!/bin/bash\nexit 2\n", .expected = ValidationError.MetalToolchainVersionMismatch },
        .{ .name = "sig.sh", .body = "#!/bin/bash\nkill -9 $$\n", .expected = ValidationError.MetalToolchainVersionMismatch },
        .{ .name = "empty.sh", .body = "#!/bin/bash\nexit 0\n", .expected = ValidationError.MetalToolchainVersionMismatch },
        .{ .name = "overflow.sh", .body = "#!/bin/bash\nhead -c 16384 /dev/zero | tr '\\0' 'a'\n", .expected = ValidationError.MetalToolchainVersionMismatch },
        .{ .name = "five.sh", .body = "#!/bin/bash\nprintf '/tc/metal\\t/tc/metallib\\t32023.921\\t32023.921.6\\t/tc\\n'\n", .expected = ValidationError.MetalToolchainVersionMismatch },
        .{ .name = "seven.sh", .body = "#!/bin/bash\nprintf '/tc/metal\\t/tc/metallib\\t32023.921\\t32023.921.6\\t/tc\\t/dev\\textra\\n'\n", .expected = ValidationError.MetalToolchainVersionMismatch },
    };
    for (scripts) |sc| {
        try tmp.dir.writeFile(io, .{ .sub_path = sc.name, .data = sc.body });
        const p = try tmp.dir.realPathFileAlloc(io, sc.name, allocator);
        defer allocator.free(p);
        try std.testing.expectError(sc.expected, resolveWithTestVerifier(allocator, io, p));
    }

    // Empty and relative verifier paths must fail closed BEFORE any spawn (CWD-independent).
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_abs);
    const sentinel_abs = try std.fmt.allocPrint(allocator, "{s}/rel_spawned", .{tmp_abs});
    defer allocator.free(sentinel_abs);
    const rel_script_body = try std.fmt.allocPrint(allocator, "#!/bin/bash\ntouch '{s}'\nprintf '/tc/metal\\t/tc/metallib\\t32023.921\\t32023.921.6\\t/tc\\n'\n", .{sentinel_abs});
    defer allocator.free(rel_script_body);
    try tmp.dir.writeFile(io, .{ .sub_path = "rel_verifier.sh", .data = rel_script_body, .flags = .{ .permissions = .executable_file } });
    const rel_script_path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}/rel_verifier.sh", .{&tmp.sub_path});
    defer allocator.free(rel_script_path);
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, resolveWithTestVerifier(allocator, io, ""));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, resolveWithTestVerifier(allocator, io, "scripts/ci/fetch-pinned.sh"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, resolveWithTestVerifier(allocator, io, "./rel_verifier.sh"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, resolveWithTestVerifier(allocator, io, rel_script_path));
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "rel_spawned", .{}));

    // Post-verify tool failures must NEVER map to ToolMissing (exit 3).
    try tmp.dir.writeFile(io, .{ .sub_path = "dummy.metallib", .data = "0123456789abcdef" });
    const dummy_path = try tmp.dir.realPathFileAlloc(io, "dummy.metallib", allocator);
    defer allocator.free(dummy_path);

    // 1. Missing metal-readobj after successful verify -> InvalidMetallib (spawn failure, not ToolMissing).
    try tmp.dir.createDir(io, "t_missing_ro", .default_dir);
    const t_missing_ro_dir = try tmp.dir.realPathFileAlloc(io, "t_missing_ro", allocator);
    defer allocator.free(t_missing_ro_dir);
    const v_missing_ro = try std.fmt.allocPrint(allocator, "#!/bin/bash\nprintf '{s}/metal\\t{s}/metallib\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ t_missing_ro_dir, t_missing_ro_dir, t_missing_ro_dir });
    defer allocator.free(v_missing_ro);
    try tmp.dir.writeFile(io, .{ .sub_path = "v_missing_ro.sh", .data = v_missing_ro });
    const v_missing_ro_path = try tmp.dir.realPathFileAlloc(io, "v_missing_ro.sh", allocator);
    defer allocator.free(v_missing_ro_path);
    try std.testing.expectError(ValidationError.InvalidMetallib, validateWithTestVerifier(allocator, io, v_missing_ro_path, dummy_path, &.{"k"}));

    // 2. Passing metal-readobj + failing metal-nm -> InvalidMetallib (not ToolMissing).
    try tmp.dir.createDir(io, "t_fail_nm", .default_dir);
    const t_fail_nm_dir = try tmp.dir.realPathFileAlloc(io, "t_fail_nm", allocator);
    defer allocator.free(t_fail_nm_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_fail_nm/metal-readobj",
        .data = "#!/bin/sh\nprintf 'Format: MetalLib\\nMagicWord: MTLB\\nFileSize: 0x10\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_fail_nm/metal-nm",
        .data = "#!/bin/sh\necho 'nm boom' >&2\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    const v_fail_nm = try std.fmt.allocPrint(allocator, "#!/bin/bash\nprintf '{s}/metal\\t{s}/metallib\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ t_fail_nm_dir, t_fail_nm_dir, t_fail_nm_dir });
    defer allocator.free(v_fail_nm);
    try tmp.dir.writeFile(io, .{ .sub_path = "v_fail_nm.sh", .data = v_fail_nm });
    const v_fail_nm_path = try tmp.dir.realPathFileAlloc(io, "v_fail_nm.sh", allocator);
    defer allocator.free(v_fail_nm_path);
    try std.testing.expectError(ValidationError.InvalidMetallib, validateWithTestVerifier(allocator, io, v_fail_nm_path, dummy_path, &.{"k"}));

    // 3. Passing metal-readobj + passing metal-nm + failing/bad-magic metal-objcopy -> BitcodeExtractionFailed.
    try tmp.dir.createDir(io, "t_fail_oc", .default_dir);
    const t_fail_oc_dir = try tmp.dir.realPathFileAlloc(io, "t_fail_oc", allocator);
    defer allocator.free(t_fail_oc_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_fail_oc/metal-readobj",
        .data = "#!/bin/sh\nprintf 'Format: MetalLib\\nMagicWord: MTLB\\nFileSize: 0x10\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_fail_oc/metal-nm",
        .data = "#!/bin/sh\nprintf 'k\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_fail_oc/metal-objcopy",
        .data = "#!/bin/sh\nprintf 'not-bitcode'\nexit 0\n",
        .flags = .{ .permissions = .executable_file },
    });
    const v_fail_oc = try std.fmt.allocPrint(allocator, "#!/bin/bash\nprintf '{s}/metal\\t{s}/metallib\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ t_fail_oc_dir, t_fail_oc_dir, t_fail_oc_dir });
    defer allocator.free(v_fail_oc);
    try tmp.dir.writeFile(io, .{ .sub_path = "v_fail_oc.sh", .data = v_fail_oc });
    const v_fail_oc_path = try tmp.dir.realPathFileAlloc(io, "v_fail_oc.sh", allocator);
    defer allocator.free(v_fail_oc_path);
    try std.testing.expectError(ValidationError.BitcodeExtractionFailed, extractWithTestVerifier(allocator, io, v_fail_oc_path, dummy_path, "k"));

    // 4. metal-readobj exiting non-zero while printing a valid header/FileSize -> InvalidMetallib.
    try tmp.dir.createDir(io, "t_ro_nz", .default_dir);
    const t_ro_nz_dir = try tmp.dir.realPathFileAlloc(io, "t_ro_nz", allocator);
    defer allocator.free(t_ro_nz_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_ro_nz/metal-readobj",
        .data = "#!/bin/sh\nprintf 'Format: MetalLib\\nMagicWord: MTLB\\nFileSize: 0x10\\n'\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_ro_nz/metal-nm",
        .data = "#!/bin/sh\nprintf 'k\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    const v_ro_nz = try std.fmt.allocPrint(allocator, "#!/bin/bash\nprintf '{s}/metal\\t{s}/metallib\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ t_ro_nz_dir, t_ro_nz_dir, t_ro_nz_dir });
    defer allocator.free(v_ro_nz);
    try tmp.dir.writeFile(io, .{ .sub_path = "v_ro_nz.sh", .data = v_ro_nz });
    const v_ro_nz_path = try tmp.dir.realPathFileAlloc(io, "v_ro_nz.sh", allocator);
    defer allocator.free(v_ro_nz_path);
    try std.testing.expectError(ValidationError.InvalidMetallib, validateWithTestVerifier(allocator, io, v_ro_nz_path, dummy_path, &.{"k"}));

    // 5. metal-nm stdout past the 4 MiB limit -> InvalidMetallib (never ToolMissing).
    try tmp.dir.createDir(io, "t_nm_ovf", .default_dir);
    const t_nm_ovf_dir = try tmp.dir.realPathFileAlloc(io, "t_nm_ovf", allocator);
    defer allocator.free(t_nm_ovf_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_nm_ovf/metal-readobj",
        .data = "#!/bin/sh\nprintf 'Format: MetalLib\\nMagicWord: MTLB\\nFileSize: 0x10\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_nm_ovf/metal-nm",
        .data = "#!/bin/sh\ndd if=/dev/zero bs=1048576 count=5 2>/dev/null\n",
        .flags = .{ .permissions = .executable_file },
    });
    const v_nm_ovf = try std.fmt.allocPrint(allocator, "#!/bin/bash\nprintf '{s}/metal\\t{s}/metallib\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ t_nm_ovf_dir, t_nm_ovf_dir, t_nm_ovf_dir });
    defer allocator.free(v_nm_ovf);
    try tmp.dir.writeFile(io, .{ .sub_path = "v_nm_ovf.sh", .data = v_nm_ovf });
    const v_nm_ovf_path = try tmp.dir.realPathFileAlloc(io, "v_nm_ovf.sh", allocator);
    defer allocator.free(v_nm_ovf_path);
    try std.testing.expectError(ValidationError.InvalidMetallib, validateWithTestVerifier(allocator, io, v_nm_ovf_path, dummy_path, &.{"k"}));

    // 6. Artifact mutated (same size, different bytes) before post-nm hash re-check -> CannotReadArtifact.
    try tmp.dir.writeFile(io, .{ .sub_path = "mut_bytes.metallib", .data = "0123456789abcdef" });
    const mut_bytes_path = try tmp.dir.realPathFileAlloc(io, "mut_bytes.metallib", allocator);
    defer allocator.free(mut_bytes_path);
    try tmp.dir.createDir(io, "t_mut_bytes", .default_dir);
    const t_mut_bytes_dir = try tmp.dir.realPathFileAlloc(io, "t_mut_bytes", allocator);
    defer allocator.free(t_mut_bytes_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_mut_bytes/metal-readobj",
        .data = "#!/bin/sh\nprintf 'Format: MetalLib\\nMagicWord: MTLB\\nFileSize: 0x10\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_mut_bytes/metal-nm",
        .data = "#!/bin/sh\nprintf 'fedcba9876543210' > \"$4\"\nprintf 'k\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    const v_mut_bytes = try std.fmt.allocPrint(allocator, "#!/bin/bash\nprintf '{s}/metal\\t{s}/metallib\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ t_mut_bytes_dir, t_mut_bytes_dir, t_mut_bytes_dir });
    defer allocator.free(v_mut_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "v_mut_bytes.sh", .data = v_mut_bytes });
    const v_mut_bytes_path = try tmp.dir.realPathFileAlloc(io, "v_mut_bytes.sh", allocator);
    defer allocator.free(v_mut_bytes_path);
    try std.testing.expectError(ValidationError.CannotReadArtifact, validateWithTestVerifier(allocator, io, v_mut_bytes_path, mut_bytes_path, &.{"k"}));

    // 7. Artifact mutated (size changed) before post-nm re-check -> CannotReadArtifact.
    try tmp.dir.writeFile(io, .{ .sub_path = "mut_size.metallib", .data = "0123456789abcdef" });
    const mut_size_path = try tmp.dir.realPathFileAlloc(io, "mut_size.metallib", allocator);
    defer allocator.free(mut_size_path);
    try tmp.dir.createDir(io, "t_mut_size", .default_dir);
    const t_mut_size_dir = try tmp.dir.realPathFileAlloc(io, "t_mut_size", allocator);
    defer allocator.free(t_mut_size_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_mut_size/metal-readobj",
        .data = "#!/bin/sh\nprintf 'Format: MetalLib\\nMagicWord: MTLB\\nFileSize: 0x10\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "t_mut_size/metal-nm",
        .data = "#!/bin/sh\nprintf '0123456789abcdefX' > \"$4\"\nprintf 'k\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    const v_mut_size = try std.fmt.allocPrint(allocator, "#!/bin/bash\nprintf '{s}/metal\\t{s}/metallib\\t32023.921\\t32023.921.6\\t{s}\\t/dev\\n'\n", .{ t_mut_size_dir, t_mut_size_dir, t_mut_size_dir });
    defer allocator.free(v_mut_size);
    try tmp.dir.writeFile(io, .{ .sub_path = "v_mut_size.sh", .data = v_mut_size });
    const v_mut_size_path = try tmp.dir.realPathFileAlloc(io, "v_mut_size.sh", allocator);
    defer allocator.free(v_mut_size_path);
    try std.testing.expectError(ValidationError.CannotReadArtifact, validateWithTestVerifier(allocator, io, v_mut_size_path, mut_size_path, &.{"k"}));
}

test "validators: Apple Metal toolchain reads real compiled metallib, refuses truncation/trailing bytes, extracts distinct AIR per function" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    if (kg_val_opts.fetch_pinned_path.len == 0 or !std.fs.path.isAbsolute(kg_val_opts.fetch_pinned_path)) {
        // Standalone package build without an absolute -Dfetch_pinned_path must fail closed.
        try std.testing.expectError(
            ValidationError.MetalToolchainVersionMismatch,
            MetalToolchain.resolve(allocator, io),
        );
        return;
    }

    if (builtin.os.tag != .macos) {
        // Non-macOS hosts have no xcode-metal-toolchain pin row; fetch-pinned.sh --verify returns rc=3 -> ToolMissing.
        try std.testing.expectError(
            ValidationError.ToolMissing,
            MetalToolchain.resolve(allocator, io),
        );
        return;
    }

    var tc = try MetalToolchain.resolve(allocator, io);
    defer tc.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const mtlb_path = try compileSmokeMetallibForTest(allocator, io, &tc, &tmp);
    defer allocator.free(mtlb_path);

    // 1. Real metallib passes exact-entry validation and returns exact full version + SHA-256.
    var report = try validateMetallibFile(allocator, io, mtlb_path, .{
        .entry_names = &.{
            "qs_common_smoke_bf16",
            "qs_common_smoke_identity_bf16",
            "qs_common_smoke_sync_u32",
        },
    });
    defer report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), report.defined_symbol_count);
    try std.testing.expectEqualStrings(tc.version, report.metal_version);
    try std.testing.expect(std.mem.count(u8, report.metal_version, ".") >= 2);

    // 2. Substring / prefix entry names are rejected.
    try std.testing.expectError(ValidationError.MissingEntryPoint, validateMetallibFile(allocator, io, mtlb_path, .{
        .entry_names = &.{"qs_common_smoke"},
    }));

    // 3. Truncated metallibs (header, function list, bitcode, len-1) and trailing-byte metallib fail closed.
    const full_bytes = try tmp.dir.readFileAlloc(io, "qs_smoke.metallib", allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(full_bytes);
    const cut_lens = [_]usize{ 16, 120, full_bytes.len / 2, full_bytes.len - 1 };
    for (cut_lens, 0..) |clen, idx| {
        const name = try std.fmt.allocPrint(allocator, "trunc_{d}.metallib", .{idx});
        defer allocator.free(name);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = full_bytes[0..clen] });
        const cut_path = try tmp.dir.realPathFileAlloc(io, name, allocator);
        defer allocator.free(cut_path);
        try std.testing.expectError(ValidationError.InvalidMetallib, validateMetallibFile(allocator, io, cut_path, .{
            .entry_names = &.{"qs_common_smoke_bf16"},
        }));
    }
    var padded = try allocator.alloc(u8, full_bytes.len + 1);
    defer allocator.free(padded);
    @memcpy(padded[0..full_bytes.len], full_bytes);
    padded[full_bytes.len] = 0xAA;
    try tmp.dir.writeFile(io, .{ .sub_path = "trailing.metallib", .data = padded });
    const padded_path = try tmp.dir.realPathFileAlloc(io, "trailing.metallib", allocator);
    defer allocator.free(padded_path);
    try std.testing.expectError(ValidationError.InvalidMetallib, validateMetallibFile(allocator, io, padded_path, .{
        .entry_names = &.{"qs_common_smoke_bf16"},
    }));

    // 4. Empty file, non-metallib Mach-O, malformed file, directory, and missing file fail closed.
    try tmp.dir.writeFile(io, .{ .sub_path = "empty.metallib", .data = "" });
    const empty_path = try tmp.dir.realPathFileAlloc(io, "empty.metallib", allocator);
    defer allocator.free(empty_path);
    try std.testing.expectError(ValidationError.EmptyArtifact, validateMetallibFile(allocator, io, empty_path, .{
        .entry_names = &.{"qs_common_smoke_bf16"},
    }));
    try std.testing.expectError(ValidationError.InvalidMetallib, validateMetallibFile(allocator, io, "/usr/bin/true", .{
        .entry_names = &.{"main"},
    }));
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.metallib", .data = "not-a-metallib" });
    const bad_path = try tmp.dir.realPathFileAlloc(io, "bad.metallib", allocator);
    defer allocator.free(bad_path);
    try std.testing.expectError(ValidationError.InvalidMetallib, validateMetallibFile(allocator, io, bad_path, .{
        .entry_names = &.{"qs_common_smoke_bf16"},
    }));
    try std.testing.expectError(ValidationError.NonRegularInput, validateMetallibFile(allocator, io, ".", .{
        .entry_names = &.{"qs_common_smoke_bf16"},
    }));
    try std.testing.expectError(ValidationError.CannotReadArtifact, validateMetallibFile(allocator, io, ".zig-cache/tmp/no_such_metallib_file.metallib", .{
        .entry_names = &.{"qs_common_smoke_bf16"},
    }));

    // 5. AIR extraction produces distinct valid bitcode per requested symbol, verified via metal-nm.
    const bc_a = try extractMetallibAirBitcode(allocator, io, mtlb_path, "qs_common_smoke_bf16");
    defer allocator.free(bc_a);
    const bc_b = try extractMetallibAirBitcode(allocator, io, mtlb_path, "qs_common_smoke_identity_bf16");
    defer allocator.free(bc_b);
    try std.testing.expect(hasValidBitcodeMagic(bc_a));
    try std.testing.expect(hasValidBitcodeMagic(bc_b));
    try std.testing.expect(!std.mem.eql(u8, bc_a, bc_b));

    try tmp.dir.writeFile(io, .{ .sub_path = "extracted_a.bc", .data = bc_a });
    const bc_a_path = try tmp.dir.realPathFileAlloc(io, "extracted_a.bc", allocator);
    defer allocator.free(bc_a_path);
    const nm_a = try std.process.run(allocator, io, .{
        .argv = &.{ tc.nm_path, "--defined-only", "-j", "--", bc_a_path },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    });
    defer allocator.free(nm_a.stdout);
    defer allocator.free(nm_a.stderr);
    try std.testing.expect(nm_a.term == .exited and nm_a.term.exited == 0);
    _ = try parseUniqueDefinedSymbols(allocator, nm_a.stdout, &.{"qs_common_smoke_bf16"});
    try std.testing.expectError(ValidationError.MissingEntryPoint, parseUniqueDefinedSymbols(allocator, nm_a.stdout, &.{"qs_common_smoke_identity_bf16"}));
    try std.testing.expectError(ValidationError.MissingEntryPoint, parseUniqueDefinedSymbols(allocator, nm_a.stdout, &.{"qs_common_smoke_sync_u32"}));

    try tmp.dir.writeFile(io, .{ .sub_path = "extracted_b.bc", .data = bc_b });
    const bc_b_path = try tmp.dir.realPathFileAlloc(io, "extracted_b.bc", allocator);
    defer allocator.free(bc_b_path);
    const nm_b = try std.process.run(allocator, io, .{
        .argv = &.{ tc.nm_path, "--defined-only", "-j", "--", bc_b_path },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    });
    defer allocator.free(nm_b.stdout);
    defer allocator.free(nm_b.stderr);
    try std.testing.expect(nm_b.term == .exited and nm_b.term.exited == 0);
    _ = try parseUniqueDefinedSymbols(allocator, nm_b.stdout, &.{"qs_common_smoke_identity_bf16"});
    try std.testing.expectError(ValidationError.MissingEntryPoint, parseUniqueDefinedSymbols(allocator, nm_b.stdout, &.{"qs_common_smoke_bf16"}));

    try std.testing.expectError(ValidationError.MissingEntryPoint, extractMetallibAirBitcode(allocator, io, mtlb_path, "no_such_kernel"));
}
