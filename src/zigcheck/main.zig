// SPDX-License-Identifier: Apache-2.0
//! CLI runner for `src/zigcheck/`, invoked uncached by `addZigCheck` in `build.zig`.

const std = @import("std");
const zigcheck = @import("root.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer args.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try args.append(gpa, a);

    if (args.items.len != 2) {
        std.debug.print("usage: zigcheck <repo_root>\n", .{});
        std.process.exit(1);
    }

    const root_dir = args.items[1];
    var report = try zigcheck.checkTree(gpa, io, root_dir, &zigcheck.table.rows, &zigcheck.table.computed_allow);
    defer report.deinit(gpa);

    if (report.files_checked == 0) {
        std.debug.print("{s}:1:1: ZC-SCOPE: no .zig files found under root\n", .{root_dir});
        std.process.exit(1);
    }

    if (report.findings.items.len > 0) {
        for (report.findings.items) |*f| {
            const line = try f.formatLine(gpa);
            defer gpa.free(line);
            std.debug.print("{s}\n", .{line});
        }
        std.process.exit(1);
    }
}
