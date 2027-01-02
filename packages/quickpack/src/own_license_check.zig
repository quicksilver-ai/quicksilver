// SPDX-License-Identifier: Apache-2.0
//! Runs `license.checkOwnPackage` on each package of this repository, also on those that `qpk publish` does not
//! publish (#2459). `scripts/check-license.sh` gives it a copy of the files that git knows, so that a build or a
//! test that leaves files in a package does not count.
//!
//! Usage: qpk-own-license-check <folder> <package folder in it>...
//! `.` stands for the top of the repository. It holds all packages, so only its `license:` and LICENSE count.

const std = @import("std");
const license = @import("license.zig");
const manifest = @import("manifest.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

/// Prints the problems of the package `rel` in `root`, and gives their number.
fn checkPackage(a: Allocator, root: []const u8, rel: []const u8) !usize {
    const path = try std.fs.path.join(a, &.{ root, rel });
    defer a.free(path);
    var dir = try store.Dir.openPath(a, path);
    defer dir.close();
    var got = try license.checkOwnPackage(a, &dir, std.fs.path.basename(rel), null);
    defer got.deinit();
    for (got.problems.items) |problem| std.debug.print("qpk-own-license-check: {s}: {s}\n", .{ rel, problem });
    return got.problems.items.len;
}

/// The same for the top of the repository.
fn checkTop(a: Allocator, root: []const u8) !usize {
    var problems: usize = 0;
    var dir = try store.Dir.openPath(a, root);
    defer dir.close();
    const text = try dir.readRegular("LICENSE", license.LICENSE_FILE_MAX_BYTES);
    defer a.free(text);
    if (!std.mem.eql(u8, license.fingerprintLicenseText(text) orelse "", license.OWN_LICENSES[0].spdx)) {
        std.debug.print("qpk-own-license-check: LICENSE does not have the text of {s}\n", .{license.OWN_LICENSES[0].spdx});
        problems += 1;
    }
    const yaml = try dir.readRegular(manifest.MANIFEST_FILE, license.LICENSE_FILE_MAX_BYTES);
    defer a.free(yaml);
    var m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer m.deinit();
    if (!license.isOwnDeclaration(m.license orelse "")) {
        std.debug.print("qpk-own-license-check: {s} at the top has the license '{s}'\n", .{ manifest.MANIFEST_FILE, m.license orelse "" });
        problems += 1;
    }
    return problems;
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(a);
    defer a.free(args);
    if (args.len < 3) {
        std.debug.print("usage: qpk-own-license-check <folder> <package folder in it>...\n", .{});
        return error.InvalidArgs;
    }
    var problems: usize = 0;
    for (args[2..]) |rel| {
        const found = if (std.mem.eql(u8, rel, ".")) checkTop(a, args[1]) else checkPackage(a, args[1], rel);
        problems += found catch |err| {
            std.debug.print("qpk-own-license-check: cannot check {s}: {s}\n", .{ rel, @errorName(err) });
            return err;
        };
    }
    if (problems > 0) {
        std.debug.print("qpk-own-license-check: FAIL ({d} problems)\n", .{problems});
        std.process.exit(1);
    }
    std.debug.print("qpk-own-license-check: PASS ({d} manifests)\n", .{args.len - 2});
}

test "error-path: checkPackage, checkTop" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer std.testing.allocator.free(root);
    try tmp.dir.createDirPath(io, "packages/a");
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache License\nVersion 2.0, January 2004\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: top\n  license: Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/a/quickpack.yaml", .data = "package:\n  name: a\n  license: Apache-2.0\n" });
    // The files of a package do not count for the top.
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/a/NOTICE", .data = "MIT License\n" });
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir: []const u8) !void {
            try std.testing.expectEqual(@as(usize, 0), try checkTop(a, dir));
            try std.testing.expectEqual(@as(usize, 2), try checkPackage(a, dir, "packages/a"));
        }
    }.body, .{root});
    try std.testing.expect(runs >= 2);

    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "MIT License\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: top\n" });
    try std.testing.expectEqual(@as(usize, 2), try checkTop(std.testing.allocator, root));
}
