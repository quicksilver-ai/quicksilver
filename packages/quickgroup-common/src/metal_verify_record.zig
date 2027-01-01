// SPDX-License-Identifier: Apache-2.0
//! Single owner of the 6-field TSV record that `metal_toolchain.sh --verify` (`--verify-only`)
//! prints for `metal-toolchain`. `scripts/ci/fetch-pinned.sh` prints the same record:
//!
//!   `<metal_bin>\t<metallib_bin>\t<admitted_ver>\t<full_ver>\t<installed_dir>\t<developer_dir>\n`
//!
//! Every Zig reader (`validators.zig`, `packages/quickgroup-catalog/src/qs_aot.zig`, `zero_overhead_check.zig`) imports
//! `parse` directly, and the shell gate (`scripts/check-kernel-groups-aot.sh`) consumes named
//! `key=value` fields emitted by `qs-kg-validate parse-verify`, which delegates to this parser.

const std = @import("std");

pub const cli = @import("metal_cli");

pub const FIELD_COUNT: usize = 6;

pub const ParseError = error{
    EmptyOutput,
    MultiLineOutput,
    InvalidCharacter,
    WrongFieldCount,
    EmptyField,
    RelativePath,
    InvalidPath,
};

pub const MetalVerifyRecord = struct {
    metal_bin: []const u8,
    metallib_bin: []const u8,
    admitted_ver: []const u8,
    full_ver: []const u8,
    installed_dir: []const u8,
    developer_dir: []const u8,

    /// Directory containing `metal` and its verified sibling tools (`metallib`, `metal-readobj`,
    /// `metal-nm`, `metal-objcopy`). Guaranteed non-null for any parsed record.
    pub fn toolDir(self: MetalVerifyRecord) []const u8 {
        return std.fs.path.dirname(self.metal_bin).?;
    }
};

/// Parse and validate a single-line 6-field TSV record from `metal_toolchain.sh --verify` / `--verify-only`.
///
/// Rules (enforced identically for every reader):
/// 1. Strips at most one trailing `\n` (and preceding `\r` if `\r\n`).
/// 2. Rejects empty output, any remaining `\r` or `\n` (multi-line or extra trailing newline),
///    and any embedded NUL byte (`\x00`).
/// 3. Requires exactly 6 tab-separated fields.
/// 4. Requires all 6 fields to be non-empty.
/// 5. Requires all 4 path fields (`metal_bin`, `metallib_bin`, `installed_dir`, `developer_dir`)
///    to be absolute paths, and `metal_bin` to have a parent directory (`std.fs.path.dirname`).
pub fn parse(stdout: []const u8) ParseError!MetalVerifyRecord {
    var line = stdout;
    if (line.len > 0 and line[line.len - 1] == '\n') {
        line = line[0 .. line.len - 1];
        if (line.len > 0 and line[line.len - 1] == '\r') {
            line = line[0 .. line.len - 1];
        }
    }
    if (line.len == 0) return ParseError.EmptyOutput;
    if (std.mem.indexOfAny(u8, line, "\r\n") != null) return ParseError.MultiLineOutput;
    if (std.mem.indexOfScalar(u8, line, 0) != null) return ParseError.InvalidCharacter;

    var fields: [FIELD_COUNT][]const u8 = undefined;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, line, '\t');
    while (it.next()) |field| {
        if (count >= fields.len) return ParseError.WrongFieldCount;
        fields[count] = field;
        count += 1;
    }
    if (count != fields.len) return ParseError.WrongFieldCount;

    for (fields) |field| {
        if (field.len == 0) return ParseError.EmptyField;
    }

    const metal_bin = fields[0];
    const metallib_bin = fields[1];
    const admitted_ver = fields[2];
    const full_ver = fields[3];
    const installed_dir = fields[4];
    const developer_dir = fields[5];

    if (!std.fs.path.isAbsolute(metal_bin) or
        !std.fs.path.isAbsolute(metallib_bin) or
        !std.fs.path.isAbsolute(installed_dir) or
        !std.fs.path.isAbsolute(developer_dir))
    {
        return ParseError.RelativePath;
    }
    if (std.fs.path.dirname(metal_bin) == null) {
        return ParseError.InvalidPath;
    }

    return .{
        .metal_bin = metal_bin,
        .metallib_bin = metallib_bin,
        .admitted_ver = admitted_ver,
        .full_ver = full_ver,
        .installed_dir = installed_dir,
        .developer_dir = developer_dir,
    };
}

/// Format a validated record as deterministic `key=value\n` lines for shell consumers.
pub fn formatNamedFields(allocator: std.mem.Allocator, record: MetalVerifyRecord) error{OutOfMemory}![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "metal_bin={s}\nmetallib_bin={s}\nadmitted_ver={s}\nfull_ver={s}\ninstalled_dir={s}\ndeveloper_dir={s}\n",
        .{
            record.metal_bin,
            record.metallib_bin,
            record.admitted_ver,
            record.full_ver,
            record.installed_dir,
            record.developer_dir,
        },
    );
}

pub const ConformanceCase = struct {
    name: []const u8,
    input: []const u8,
    expected_error: ?ParseError,
};

/// Canonical cross-reader conformance table (one record per validation rule).
/// Every reader (`validators.zig`, `packages/quickgroup-catalog/src/qs_aot.zig`, `zero_overhead_check.zig`, and
/// `qs-kg-validate parse-verify`) runs this exact table so their rules cannot drift.
pub const conformance_cases = [_]ConformanceCase{
    .{
        .name = "valid_lf",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\n",
        .expected_error = null,
    },
    .{
        .name = "valid_no_trailing_lf",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir",
        .expected_error = null,
    },
    .{
        .name = "valid_crlf",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\r\n",
        .expected_error = null,
    },
    .{
        .name = "empty_output",
        .input = "",
        .expected_error = ParseError.EmptyOutput,
    },
    .{
        .name = "blank_line_only",
        .input = "\n",
        .expected_error = ParseError.EmptyOutput,
    },
    .{
        .name = "multi_line_lf",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\nsecond\n",
        .expected_error = ParseError.MultiLineOutput,
    },
    .{
        .name = "multi_line_crlf",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\r\nsecond\r\n",
        .expected_error = ParseError.MultiLineOutput,
    },
    .{
        .name = "double_trailing_newline",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\n\n",
        .expected_error = ParseError.MultiLineOutput,
    },
    .{
        .name = "embedded_cr",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/\rbin\t/dev/dir\n",
        .expected_error = ParseError.MultiLineOutput,
    },
    .{
        .name = "embedded_nul",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/\x00bin\t/dev/dir\n",
        .expected_error = ParseError.InvalidCharacter,
    },
    .{
        .name = "five_fields",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\n",
        .expected_error = ParseError.WrongFieldCount,
    },
    .{
        .name = "seven_fields",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\textra\n",
        .expected_error = ParseError.WrongFieldCount,
    },
    .{
        .name = "empty_metal_bin",
        .input = "\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\n",
        .expected_error = ParseError.EmptyField,
    },
    .{
        .name = "empty_metallib_bin",
        .input = "/tc/bin/metal\t\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\n",
        .expected_error = ParseError.EmptyField,
    },
    .{
        .name = "empty_admitted_ver",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t\t32023.922.4\t/tc/bin\t/dev/dir\n",
        .expected_error = ParseError.EmptyField,
    },
    .{
        .name = "empty_full_ver",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t\t/tc/bin\t/dev/dir\n",
        .expected_error = ParseError.EmptyField,
    },
    .{
        .name = "empty_installed_dir",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t\t/dev/dir\n",
        .expected_error = ParseError.EmptyField,
    },
    .{
        .name = "empty_developer_dir",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t\n",
        .expected_error = ParseError.EmptyField,
    },
    .{
        .name = "relative_metal_bin",
        .input = "tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\n",
        .expected_error = ParseError.RelativePath,
    },
    .{
        .name = "relative_metallib_bin",
        .input = "/tc/bin/metal\ttc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\n",
        .expected_error = ParseError.RelativePath,
    },
    .{
        .name = "relative_installed_dir",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\ttc/bin\t/dev/dir\n",
        .expected_error = ParseError.RelativePath,
    },
    .{
        .name = "relative_developer_dir",
        .input = "/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\tdev/dir\n",
        .expected_error = ParseError.RelativePath,
    },
    .{
        .name = "root_only_metal_bin_no_dirname",
        .input = "/\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\n",
        .expected_error = ParseError.InvalidPath,
    },
};

test "metal_verify_record: conformance_cases and formatNamedFields" {
    for (conformance_cases) |tc| {
        if (tc.expected_error) |want_err| {
            try std.testing.expectError(want_err, parse(tc.input));
        } else {
            const rec = try parse(tc.input);
            try std.testing.expectEqualStrings("/tc/bin/metal", rec.metal_bin);
            try std.testing.expectEqualStrings("/tc/bin/metallib", rec.metallib_bin);
            try std.testing.expectEqualStrings("/tc/bin", rec.toolDir());
            try std.testing.expectEqualStrings("32023.922", rec.admitted_ver);
            try std.testing.expectEqualStrings("32023.922.4", rec.full_ver);
            try std.testing.expectEqualStrings("/tc/bin", rec.installed_dir);
            try std.testing.expectEqualStrings("/dev/dir", rec.developer_dir);

            const formatted = try formatNamedFields(std.testing.allocator, rec);
            defer std.testing.allocator.free(formatted);
            try std.testing.expectEqualStrings(
                "metal_bin=/tc/bin/metal\n" ++
                    "metallib_bin=/tc/bin/metallib\n" ++
                    "admitted_ver=32023.922\n" ++
                    "full_ver=32023.922.4\n" ++
                    "installed_dir=/tc/bin\n" ++
                    "developer_dir=/dev/dir\n",
                formatted,
            );
        }
    }
}

test {
    std.testing.refAllDecls(cli);
}
