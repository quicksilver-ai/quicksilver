// SPDX-License-Identifier: Apache-2.0
//! Single-owner Apple Metal toolchain metallib reader for Kernel Groups (#221, #249 / VL-E1)
//! and G-AIR:
//!   - Resolves and verifies Apple's Metal toolchain strictly through the repo's
//!     `scripts/ci/fetch-pinned.sh --verify metal-toolchain` (the single owner of `pins.tsv`,
//!     admitted compiler versions, and sibling binary checks). Keeps no `xcrun` or version
//!     parsing of its own.
//!   - `validateMetallibFile`: verifies `Format: MetalLib` / `MagicWord: MTLB` via
//!     `metal-readobj --file-headers`, lists exact defined functions via
//!     `metal-nm --defined-only -j`, rejects duplicates/missing entries/non-regular files,
//!     and computes the file SHA-256 (never makes a precision or bit-exact claim).
//!   - `extractMetallibAirBitcode`: resolves the toolchain once, validates exact symbol
//!     presence, and extracts the function's AIR bitcode directly to stdout via
//!     `metal-objcopy --keep-symbol=... --output-target=irobject` (zero temp files).

const std = @import("std");
const builtin = @import("builtin");
const kg_val_opts = @import("kg_val_opts");

pub const ValidationError = error{
    EmptyArtifact,
    CannotReadArtifact,
    NonRegularInput,
    MissingEntryPoint,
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
    function_count: usize,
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
    admitted_ver: []const u8,
    full_ver: []const u8,
    installed_dir: []const u8,
};

/// Parse the 5-field TSV line from `fetch-pinned.sh --verify metal-toolchain`:
/// `<metal_bin>\t<metallib_bin>\t<admitted_ver>\t<full_ver>\t<installed_dir>`.
/// Rejects multi-line output, wrong field count (must be exactly 5), or empty required fields.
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

    var fields: [5][]const u8 = undefined;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, line, '\t');
    while (it.next()) |field| {
        if (count >= fields.len) return ValidationError.MetalToolchainVersionMismatch;
        fields[count] = field;
        count += 1;
    }
    if (count != fields.len) return ValidationError.MetalToolchainVersionMismatch;

    if (fields[0].len == 0 or fields[1].len == 0 or fields[2].len == 0 or fields[3].len == 0) {
        return ValidationError.MetalToolchainVersionMismatch;
    }
    if (std.fs.path.dirname(fields[0]) == null) {
        return ValidationError.MetalToolchainVersionMismatch;
    }

    return .{
        .metal_bin = fields[0],
        .metallib_bin = fields[1],
        .admitted_ver = fields[2],
        .full_ver = fields[3],
        .installed_dir = fields[4],
    };
}

pub const MetalToolchain = struct {
    metal_path: []u8,
    readobj_path: []u8,
    nm_path: []u8,
    objcopy_path: []u8,
    version: []u8,

    pub fn deinit(self: *MetalToolchain, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_path);
        allocator.free(self.readobj_path);
        allocator.free(self.nm_path);
        allocator.free(self.objcopy_path);
        allocator.free(self.version);
    }

    /// Resolve Apple's Metal toolchain through the build-configured `scripts/ci/fetch-pinned.sh`.
    /// `fetch-pinned.sh --verify metal-toolchain` owns `pins.tsv`, admitted version checks,
    /// and sibling binary verification; rc=3 maps to `ToolMissing` and any other non-zero exit
    /// maps to `MetalToolchainVersionMismatch`.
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
        if (fetch_pinned_path.len == 0) return ValidationError.MetalToolchainVersionMismatch;

        const res = std.process.run(allocator, io, .{
            .argv = &.{ "/bin/bash", fetch_pinned_path, "--verify", "metal-toolchain" },
            .stdout_limit = .limited(8192),
            .stderr_limit = .limited(8192),
        }) catch return ValidationError.ToolMissing;
        defer allocator.free(res.stdout);
        defer allocator.free(res.stderr);

        switch (res.term) {
            .exited => |code| {
                if (code == 3) return ValidationError.ToolMissing;
                if (code != 0) return ValidationError.MetalToolchainVersionMismatch;
            },
            else => return ValidationError.MetalToolchainVersionMismatch,
        }

        const parsed = try parseVerifyOutput(res.stdout);
        const dir = std.fs.path.dirname(parsed.metal_bin) orelse
            return ValidationError.MetalToolchainVersionMismatch;

        const metal_path = allocator.dupe(u8, parsed.metal_bin) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(metal_path);
        const readobj_path = std.fmt.allocPrint(allocator, "{s}/metal-readobj", .{dir}) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(readobj_path);
        const nm_path = std.fmt.allocPrint(allocator, "{s}/metal-nm", .{dir}) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(nm_path);
        const objcopy_path = std.fmt.allocPrint(allocator, "{s}/metal-objcopy", .{dir}) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(objcopy_path);
        const version = allocator.dupe(u8, parsed.full_ver) catch return ValidationError.OutOfMemory;
        errdefer allocator.free(version);

        return .{
            .metal_path = metal_path,
            .readobj_path = readobj_path,
            .nm_path = nm_path,
            .objcopy_path = objcopy_path,
            .version = version,
        };
    }
};

fn validateRegularFile(io: std.Io, path: []const u8) ValidationError!u64 {
    if (path.len == 0) return ValidationError.CannotReadArtifact;
    const cwd = std.Io.Dir.cwd();
    const st = cwd.statFile(io, path, .{}) catch return ValidationError.CannotReadArtifact;
    if (st.kind != .file) return ValidationError.NonRegularInput;
    if (st.size == 0) return ValidationError.EmptyArtifact;
    return st.size;
}

/// Prefix relative paths starting with `-` with `./` so toolchain binaries never misparse
/// filenames as CLI flags (`metal-readobj` does not accept `--`).
fn safeToolArgPath(allocator: std.mem.Allocator, path: []const u8) ValidationError![]u8 {
    if (path.len > 0 and path[0] == '-') {
        return std.fmt.allocPrint(allocator, "./{s}", .{path}) catch return ValidationError.OutOfMemory;
    }
    return allocator.dupe(u8, path) catch return ValidationError.OutOfMemory;
}

fn verifyReadobjFormatIsMetallib(stdout: []const u8) bool {
    var saw_format = false;
    var saw_magic = false;
    var it = std.mem.splitScalar(u8, stdout, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (std.mem.eql(u8, line, "Format: MetalLib")) saw_format = true;
        if (std.mem.eql(u8, line, "MagicWord: MTLB")) saw_magic = true;
    }
    return saw_format and saw_magic;
}

/// Parse defined function names from `metal-nm --defined-only -j` output, reject duplicate
/// definitions and empty tables (`MalformedMetallib`), and verify every requested entry name
/// matches exactly (`MissingEntryPoint`).
pub fn parseUniqueDefinedSymbols(
    allocator: std.mem.Allocator,
    stdout: []const u8,
    entry_names: []const []const u8,
) ValidationError!usize {
    if (entry_names.len == 0 or entry_names.len > 64) return ValidationError.MissingEntryPoint;
    for (entry_names) |want| {
        if (want.len == 0) return ValidationError.MissingEntryPoint;
    }

    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(allocator);
    var matched: [64]bool = @splat(false);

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

fn computeFileSha256(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ValidationError![32]u8 {
    const cwd = std.Io.Dir.cwd();
    const bytes = cwd.readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024)) catch
        return ValidationError.CannotReadArtifact;
    defer allocator.free(bytes);
    if (bytes.len == 0) return ValidationError.EmptyArtifact;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return digest;
}

fn validateMetallibWithToolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    tc: *const MetalToolchain,
    path: []const u8,
    entry_names: []const []const u8,
) ValidationError!MetallibReport {
    const safe_path = try safeToolArgPath(allocator, path);
    defer allocator.free(safe_path);

    const ro_res = std.process.run(allocator, io, .{
        .argv = &.{ tc.readobj_path, "--file-headers", safe_path },
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch return ValidationError.ToolMissing;
    defer allocator.free(ro_res.stdout);
    defer allocator.free(ro_res.stderr);
    if (ro_res.term != .exited or ro_res.term.exited != 0) {
        return ValidationError.InvalidMetallib;
    }
    if (!verifyReadobjFormatIsMetallib(ro_res.stdout)) {
        return ValidationError.InvalidMetallib;
    }

    const nm_res = std.process.run(allocator, io, .{
        .argv = &.{ tc.nm_path, "--defined-only", "-j", "--", safe_path },
        .stdout_limit = .limited(4 * 1024 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch return ValidationError.ToolMissing;
    defer allocator.free(nm_res.stdout);
    defer allocator.free(nm_res.stderr);
    if (nm_res.term != .exited or nm_res.term.exited != 0) {
        return ValidationError.InvalidMetallib;
    }

    const function_count = try parseUniqueDefinedSymbols(allocator, nm_res.stdout, entry_names);
    const digest = try computeFileSha256(allocator, io, path);
    const ver_copy = allocator.dupe(u8, tc.version) catch return ValidationError.OutOfMemory;
    return .{
        .function_count = function_count,
        .metal_version = ver_copy,
        .sha256 = digest,
    };
}

/// Validate a Metal `.metallib` file on disk using Apple's pinned Metal toolchain:
///   1. Checks regular file (rejecting missing files, directories, and FIFOs before spawning tools).
///   2. Resolves the toolchain via `scripts/ci/fetch-pinned.sh --verify metal-toolchain`.
///   3. Verifies `Format: MetalLib` + `MagicWord: MTLB` via `metal-readobj --file-headers`.
///   4. Lists exact defined function names via `metal-nm --defined-only -j`, rejecting duplicates
///      and verifying every requested entry name matches exactly.
///   5. Computes SHA-256 of the metallib file.
pub fn validateMetallibFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    opts: MetallibCheckOpts,
) ValidationError!MetallibReport {
    if (opts.entry_names.len == 0 or opts.entry_names.len > 64) return ValidationError.MissingEntryPoint;
    for (opts.entry_names) |want| {
        if (want.len == 0) return ValidationError.MissingEntryPoint;
    }

    _ = try validateRegularFile(io, path);
    var tc = try MetalToolchain.resolve(allocator, io);
    defer tc.deinit(allocator);

    return validateMetallibWithToolchain(allocator, io, &tc, path, opts.entry_names);
}

fn hasValidBitcodeMagic(bytes: []const u8) bool {
    if (bytes.len < 4) return false;
    // Raw LLVM bitcode (`BC\xc0\xde`) or Darwin bitcode wrapper (`\xde\xc0\x17\x0b`).
    return (bytes[0] == 'B' and bytes[1] == 'C' and bytes[2] == 0xc0 and bytes[3] == 0xde) or
        (bytes[0] == 0xde and bytes[1] == 0xc0 and bytes[2] == 0x17 and bytes[3] == 0x0b);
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
    _ = try validateRegularFile(io, path);

    var tc = try MetalToolchain.resolve(allocator, io);
    defer tc.deinit(allocator);

    // Validate format and exact symbol presence first (`metal-objcopy` exits 0
    // with an empty module when `--keep-symbol` does not match).
    var report = try validateMetallibWithToolchain(allocator, io, &tc, path, &.{entry_name});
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
    }) catch return ValidationError.ToolMissing;
    defer allocator.free(oc_res.stderr);
    if (oc_res.term != .exited or oc_res.term.exited != 0 or !hasValidBitcodeMagic(oc_res.stdout)) {
        allocator.free(oc_res.stdout);
        return ValidationError.BitcodeExtractionFailed;
    }
    return oc_res.stdout;
}

/// Test-only helper to exercise `MetalToolchain.resolveWithVerifier` against fake verifier scripts.
/// Compilation fails if referenced from non-test builds so production can never override the owner.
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

test "validators: parseVerifyOutput requires exact 5 TSV fields and rejects malformed output" {
    const ok = try parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\n");
    try std.testing.expectEqualStrings("/tc/bin/metal", ok.metal_bin);
    try std.testing.expectEqualStrings("/tc/bin/metallib", ok.metallib_bin);
    try std.testing.expectEqualStrings("32023.921", ok.admitted_ver);
    try std.testing.expectEqualStrings("32023.921.6", ok.full_ver);
    try std.testing.expectEqualStrings("/tc/bin", ok.installed_dir);

    // 5th field (installed_dir) may be empty when metal --version omits InstalledDir,
    // as long as all 5 tab-separated fields are present.
    const ok_empty_dir = try parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t\n");
    try std.testing.expectEqualStrings("32023.922.4", ok_empty_dir.full_ver);
    try std.testing.expectEqualStrings("", ok_empty_dir.installed_dir);

    // Fewer than 5 fields or more than 5 fields must fail closed.
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\n"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\textra\n"));
    // Multi-line output, empty output, or empty required field must fail closed.
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\nsecond\n"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput(""));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("/tc/bin/metal\t/tc/bin/metallib\t32023.921\t\t/tc/bin\n"));
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, parseVerifyOutput("bare_metal\t/tc/bin/metallib\t32023.921\t32023.921.6\t/tc/bin\n"));
}

test "validators: parseUniqueDefinedSymbols rejects duplicate names, empty tables, and prefix matches" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 2), try parseUniqueDefinedSymbols(allocator, "k_a\nk_b\n", &.{"k_a"}));
    try std.testing.expectError(ValidationError.MalformedMetallib, parseUniqueDefinedSymbols(allocator, "k_a\nk_b\nk_a\n", &.{"k_a"}));
    try std.testing.expectError(ValidationError.MalformedMetallib, parseUniqueDefinedSymbols(allocator, "\n  \n", &.{"k_a"}));
    try std.testing.expectError(ValidationError.MissingEntryPoint, parseUniqueDefinedSymbols(allocator, "k_alpha\n", &.{"k_a"}));
}

test "validators: fake fetch-pinned.sh maps rc=3 to ToolMissing and rc=1 or malformed output to MetalToolchainVersionMismatch" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "absent.sh", .data = "#!/bin/bash\nexit 3\n" });
    const absent_path = try tmp.dir.realPathFileAlloc(io, "absent.sh", allocator);
    defer allocator.free(absent_path);
    try std.testing.expectError(ValidationError.ToolMissing, resolveWithTestVerifier(allocator, io, absent_path));

    try tmp.dir.writeFile(io, .{ .sub_path = "unadmitted.sh", .data = "#!/bin/bash\necho unadmitted >&2\nexit 1\n" });
    const unadmitted_path = try tmp.dir.realPathFileAlloc(io, "unadmitted.sh", allocator);
    defer allocator.free(unadmitted_path);
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, resolveWithTestVerifier(allocator, io, unadmitted_path));

    try tmp.dir.writeFile(io, .{ .sub_path = "four_fields.sh", .data = "#!/bin/bash\nprintf '/tc/metal\\t/tc/metallib\\t32023.921\\t32023.921.6\\n'\n" });
    const four_path = try tmp.dir.realPathFileAlloc(io, "four_fields.sh", allocator);
    defer allocator.free(four_path);
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, resolveWithTestVerifier(allocator, io, four_path));

    try tmp.dir.writeFile(io, .{ .sub_path = "six_fields.sh", .data = "#!/bin/bash\nprintf '/tc/metal\\t/tc/metallib\\t32023.921\\t32023.921.6\\t/tc\\textra\\n'\n" });
    const six_path = try tmp.dir.realPathFileAlloc(io, "six_fields.sh", allocator);
    defer allocator.free(six_path);
    try std.testing.expectError(ValidationError.MetalToolchainVersionMismatch, resolveWithTestVerifier(allocator, io, six_path));
}

test "validators: Apple Metal toolchain reads real compiled metallib, verifies via fetch-pinned.sh, extracts AIR, and fails closed" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const test_opts = @import("kg_test_opts");

    if (!test_opts.has_smoke_metallib) {
        // Non-macOS hosts have no xcode-metal-toolchain pin row; fetch-pinned.sh --verify returns rc=3 -> ToolMissing.
        try std.testing.expectError(
            ValidationError.ToolMissing,
            MetalToolchain.resolve(allocator, io),
        );
        return;
    }

    // 1. Real Metal-compiled qs_smoke.metallib passes exact-entry validation and returns full version + SHA-256.
    var report = try validateMetallibFile(allocator, io, test_opts.smoke_metallib_path, .{
        .entry_names = &.{
            "qs_common_smoke_bf16",
            "qs_common_smoke_identity_bf16",
            "qs_common_smoke_sync_u32",
        },
    });
    defer report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), report.function_count);
    // `metal_version` must be the exact full version (e.g. `32023.921.6` or `32023.922.4`), matching fetch-pinned.sh.
    var tc = try MetalToolchain.resolve(allocator, io);
    defer tc.deinit(allocator);
    try std.testing.expectEqualStrings(tc.version, report.metal_version);
    try std.testing.expect(std.mem.count(u8, report.metal_version, ".") >= 2);

    // 2. Substring / prefix entry names are rejected.
    try std.testing.expectError(ValidationError.MissingEntryPoint, validateMetallibFile(allocator, io, test_opts.smoke_metallib_path, .{
        .entry_names = &.{"qs_common_smoke"},
    }));

    // 3. Non-metallib Mach-O binary (/usr/bin/true) is rejected via metal-readobj Format check.
    try std.testing.expectError(ValidationError.InvalidMetallib, validateMetallibFile(allocator, io, "/usr/bin/true", .{
        .entry_names = &.{"main"},
    }));

    // 4. Malformed file, directory, and missing file fail closed.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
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

    // 5. Single-owner AIR bitcode extraction via metal-objcopy (for G-AIR) produces valid bitcode
    //    and rejects missing symbols before running objcopy.
    const bitcode = try extractMetallibAirBitcode(
        allocator,
        io,
        test_opts.smoke_metallib_path,
        "qs_common_smoke_bf16",
    );
    defer allocator.free(bitcode);
    try std.testing.expect(bitcode.len >= 4);
    try std.testing.expect(hasValidBitcodeMagic(bitcode));

    try std.testing.expectError(ValidationError.MissingEntryPoint, extractMetallibAirBitcode(
        allocator,
        io,
        test_opts.smoke_metallib_path,
        "no_such_kernel",
    ));
}
