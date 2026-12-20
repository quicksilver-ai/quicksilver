// SPDX-License-Identifier: Apache-2.0
//! Host generator that renders `docs/ENVIRONMENT.md` deterministically from `qsenv.formatDocs()`.
const std = @import("std");
const qsenv = @import("qsenv");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    if (arg_list.items.len != 2) {
        std.debug.print("usage: qsenv-gen-docs <out_path>\n", .{});
        std.process.exit(2);
    }
    const out_path = arg_list.items[1];
    const md = try qsenv.formatDocs(gpa);
    defer gpa.free(md);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = md });
}
