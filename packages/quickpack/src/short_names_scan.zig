// SPDX-License-Identifier: Apache-2.0
//! Runs the `qpk` paranoid security scanner (`scanner.scanPath(..., .package)`) over every
//! package directory referenced in `short_names.TABLE` (#1783).
//!
//! Single owner: reads the package list directly from `short_names.TABLE` (no second list)
//! and invokes the same `.package`-mode scan that `qpk add` / `qpk install` enforces.
//! It also compares each `release_range` of the table with the version of the package, and the licence of
//! CPython that `license.zig` knows with the file in quickserve. This runs at the root of the repository,
//! because quickpack on its own has no other package beside it.

const std = @import("std");
const qsgate = @import("qsgate");
const dep_manifest = @import("dep_manifest.zig");
const license = @import("license.zig");
const short_names = @import("short_names.zig");
const scanner = @import("scanner.zig");
const store = @import("store.zig");
const Allocator = std.mem.Allocator;

pub const ScanSummary = struct {
    short_names_checked: usize = 0,
    unique_packages_scanned: usize = 0,
    files_scanned: usize = 0,
    high_findings: usize = 0,
    failed_packages: usize = 0,
};

pub const ScanShortNamesError = error{
    EmptyShortNamesTable,
    InvalidShortNameSubdir,
    ShortNameScanFailed,
    OutOfMemory,
};

fn isSafeRelativeSubdir(subdir: []const u8) bool {
    if (subdir.len == 0 or subdir[0] == '/') return false;
    var it = std.mem.splitScalar(u8, subdir, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

/// Scans every unique `entry.subdir` in `entries` under `repo_root` with `scanner.scanPath(..., .package)`.
/// Fails closed if `entries` is empty, any `subdir` is invalid/unreadable, or any package has HIGH findings.
pub fn scanEntries(allocator: Allocator, repo_root: []const u8, entries: []const short_names.Entry) ScanShortNamesError!ScanSummary {
    if (entries.len == 0) return ScanShortNamesError.EmptyShortNamesTable;
    var summary: ScanSummary = .{};
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(allocator);

    for (entries) |entry| {
        summary.short_names_checked += 1;
        if (!isSafeRelativeSubdir(entry.subdir)) {
            std.debug.print(
                "qpk-short-names-scan: invalid subdir '{s}' for short name '{s}'\n",
                .{ entry.subdir, entry.short_name },
            );
            return ScanShortNamesError.InvalidShortNameSubdir;
        }
        const gop = try seen.getOrPut(allocator, entry.subdir);
        if (gop.found_existing) continue;

        summary.unique_packages_scanned += 1;
        const target_path = if (std.mem.eql(u8, repo_root, ".") or std.mem.eql(u8, repo_root, "./."))
            try allocator.dupe(u8, entry.subdir)
        else
            try std.fs.path.join(allocator, &.{ repo_root, entry.subdir });
        defer allocator.free(target_path);

        var rep = scanner.scanPath(allocator, target_path, .package) catch |err| switch (err) {
            error.OutOfMemory => return ScanShortNamesError.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk-short-names-scan: failed to scan '{s}' ({s}) at '{s}': {s}\n",
                    .{ entry.short_name, entry.package_name, target_path, @errorName(err) },
                );
                return ScanShortNamesError.ShortNameScanFailed;
            },
        };
        defer rep.deinit();

        summary.files_scanned += rep.files_scanned;
        if (rep.high_count > 0) {
            summary.failed_packages += 1;
            summary.high_findings += rep.high_count;
            for (rep.findings.items) |f| {
                if (f.severity != .high) continue;
                if (f.line > 0) {
                    std.debug.print("qpk-short-names-scan: [HIGH] {s}:{d} ({s}): {s}\n", .{ f.path, f.line, f.rule, f.detail });
                } else {
                    std.debug.print("qpk-short-names-scan: [HIGH] {s} ({s}): {s}\n", .{ f.path, f.rule, f.detail });
                }
            }
            std.debug.print(
                "qpk-short-names-scan: paranoid security scan blocked '{s}' ({s}, {d} HIGH finding(s))\n",
                .{ entry.package_name, entry.subdir, rep.high_count },
            );
        }
    }

    if (summary.failed_packages > 0 or summary.high_findings > 0) {
        return ScanShortNamesError.ShortNameScanFailed;
    }
    return summary;
}

/// Each `release_range` in `entries` is `^` and the version of that package under `repo_root`.
fn checkReleaseRanges(a: Allocator, repo_root: []const u8, entries: []const short_names.Entry) !void {
    for (entries) |entry| {
        const range = entry.release_range orelse continue;
        const path = try std.fs.path.join(a, &.{ repo_root, entry.subdir });
        defer a.free(path);
        var dir = try store.Dir.openPath(a, path);
        defer dir.close();
        var m = (try dep_manifest.loadDepManifestNoIo(a, &dir)) orelse return error.ReleaseRangeMismatch;
        defer m.deinit();
        const version = m.version orelse "";
        if (std.mem.startsWith(u8, range, "^") and std.mem.eql(u8, range[1..], version)) continue;
        std.debug.print(
            "qpk-short-names-scan: '{s}' stands for the range '{s}', but {s}/quickpack.yaml has the version '{s}'; change the range in short_names.zig\n",
            .{ entry.short_name, range, entry.subdir, version },
        );
        return error.ReleaseRangeMismatch;
    }
}

fn readRepoText(a: Allocator, repo_root: []const u8, folder: []const u8, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ repo_root, folder });
    defer a.free(path);
    var dir = try store.Dir.openPath(a, path);
    defer dir.close();
    return dir.readRegular(name, 64 * 1024);
}

pub fn main(init: std.process.Init) !void {
    const python = try readRepoText(init.gpa, ".", "packages/quickserve/src/bench_prompts", "LICENSE-PSF.txt");
    defer init.gpa.free(python);
    // The second test goes the way of `qpk licenses`.
    if (!license.isCpythonLicense(python) or !std.mem.eql(u8, license.fingerprintLicenseText(python) orelse "", "PSF-2.0")) {
        std.debug.print("qpk-short-names-scan: packages/quickserve/src/bench_prompts/LICENSE-PSF.txt is not the text of CPYTHON_LICENSE in license.zig\n", .{});
        return error.PythonLicenseMismatch;
    }
    try checkReleaseRanges(init.gpa, ".", &short_names.TABLE);
    const summary = try scanEntries(init.gpa, ".", &short_names.TABLE);
    std.debug.print(
        "qpk-short-names-scan: PASS ({d} packages from {d} short names, {d} files scanned, 0 HIGH findings)\n",
        .{ summary.unique_packages_scanned, summary.short_names_checked, summary.files_scanned },
    );
}

test "error-path: readRepoText" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer std.testing.allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "docs");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "docs/a.txt", .data = "one\n" });
    try std.testing.expectError(error.NotInstalled, readRepoText(std.testing.allocator, root, "docs", "b.txt"));
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, repo_root: []const u8) !void {
            const text = try readRepoText(a, repo_root, "docs", "a.txt");
            defer a.free(text);
            try std.testing.expectEqualStrings("one\n", text);
        }
    }.body, .{root});
    try std.testing.expect(runs >= 2);
}

test "error-path: checkReleaseRanges" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    try tmp.dir.createDirPath(std.testing.io, "packages/tool");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "packages/tool/quickpack.yaml", .data = "package:\n  name: tool\n  version: 1.2.0\n" });
    var entry: short_names.Entry = .{
        .short_name = "t",
        .package_name = "tool",
        .subdir = "packages/tool",
        .kind = .lib,
        .requires_zig = false,
        .description = "t",
    };
    try checkReleaseRanges(a, root, &.{entry});
    for ([_][]const u8{ "^1.1.0", "1.2.0", "" }) |range| {
        entry.release_range = range;
        try std.testing.expectError(error.ReleaseRangeMismatch, checkReleaseRanges(a, root, &.{entry}));
    }
    entry.release_range = "^1.2.0";
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, repo_root: []const u8, one: short_names.Entry) !void {
            try checkReleaseRanges(alloc, repo_root, &.{one});
        }
    }.body, .{ root, entry });
    try std.testing.expect(runs >= 2);
}

test "error-path: scanEntries" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Empty table fails closed.
    try std.testing.expectError(
        ScanShortNamesError.EmptyShortNamesTable,
        scanEntries(a, ".", &.{}),
    );

    // 2. Invalid / escaping subdirs fail closed.
    const bad_subdirs = [_][]const u8{ "", "/etc", "../outside", "packages/../quickserve", "packages/./quickserve" };
    for (bad_subdirs) |bad| {
        const bad_entries = [_]short_names.Entry{.{
            .short_name = "bad",
            .package_name = "bad",
            .subdir = bad,
            .kind = .lib,
            .requires_zig = false,
            .description = "bad",
        }};
        try std.testing.expectError(
            ScanShortNamesError.InvalidShortNameSubdir,
            scanEntries(a, ".", &bad_entries),
        );
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(tmp_root);

    // 3. Missing subdir fails closed.
    const missing_entries = [_]short_names.Entry{.{
        .short_name = "missing",
        .package_name = "missing",
        .subdir = "packages/does_not_exist",
        .kind = .lib,
        .requires_zig = false,
        .description = "missing",
    }};
    try std.testing.expectError(
        ScanShortNamesError.ShortNameScanFailed,
        scanEntries(a, tmp_root, &missing_entries),
    );

    // 4. Clean package with two short names sharing one subdir passes and deduplicates.
    try tmp.dir.createDirPath(io, "packages/clean_pkg/src");
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/clean_pkg/src/main.zig", .data = "//! clean package\npub fn ok() void {}\n" });
    const clean_entries = [_]short_names.Entry{
        .{ .short_name = "c1", .package_name = "clean_pkg", .subdir = "packages/clean_pkg", .kind = .lib, .requires_zig = true, .description = "c1" },
        .{ .short_name = "c2", .package_name = "clean_pkg", .subdir = "packages/clean_pkg", .kind = .lib, .requires_zig = true, .description = "c2" },
    };
    const ok_summary = try scanEntries(a, tmp_root, &clean_entries);
    try std.testing.expectEqual(@as(usize, 2), ok_summary.short_names_checked);
    try std.testing.expectEqual(@as(usize, 1), ok_summary.unique_packages_scanned);
    try std.testing.expectEqual(@as(usize, 1), ok_summary.files_scanned);
    try std.testing.expectEqual(@as(usize, 0), ok_summary.high_findings);

    // 5. Package containing a HIGH finding fails closed (same rule as qpk install).
    try tmp.dir.createDirPath(io, "packages/dirty_pkg/src");
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/dirty_pkg/src/main.zig", .data = "//! runs without sudo here\n" });
    const dirty_entries = [_]short_names.Entry{
        .{ .short_name = "c1", .package_name = "clean_pkg", .subdir = "packages/clean_pkg", .kind = .lib, .requires_zig = true, .description = "c1" },
        .{ .short_name = "d1", .package_name = "dirty_pkg", .subdir = "packages/dirty_pkg", .kind = .lib, .requires_zig = true, .description = "d1" },
    };
    try std.testing.expectError(
        ScanShortNamesError.ShortNameScanFailed,
        scanEntries(a, tmp_root, &dirty_entries),
    );

    // 6. Allocation failure injection (`qsgate`): zero leaks on every OOM point.
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, root: []const u8, entries: []const short_names.Entry) !void {
            _ = try scanEntries(alloc, root, entries);
        }
    }.body, .{ tmp_root, @as([]const short_names.Entry, &clean_entries) });
    try std.testing.expect(runs >= 1);
}
