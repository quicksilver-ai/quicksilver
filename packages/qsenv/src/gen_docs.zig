// SPDX-License-Identifier: Apache-2.0
//! Host generator that renders `docs/ENVIRONMENT.md` deterministically from `qsenv.formatDocs()`.
const std = @import("std");
const qsenv = @import("qsenv");
const fsopen = @import("fsopen");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    if (arg_list.items.len != 2) {
        std.debug.print("usage: qsenv-gen-docs <out_path> | --print-names\n", .{});
        std.process.exit(2);
    }
    const arg = arg_list.items[1];
    if (std.mem.eql(u8, arg, "--print-names")) {
        const names = try qsenv.formatNames(gpa);
        defer gpa.free(names);
        try std.Io.File.stdout().writeStreamingAll(init.io, names);
        return;
    }
    const md = try qsenv.formatDocs(gpa);
    defer gpa.free(md);

    try fsopen.replaceFile(gpa, fsopen.CWD, arg, md, .{ .source = .project, .max_bytes = 0 });
}
