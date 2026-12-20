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
        std.debug.print("usage: qsenv-gen-docs <out_path>\n", .{});
        std.process.exit(2);
    }
    const out_path = arg_list.items[1];
    const md = try qsenv.formatDocs(gpa);
    defer gpa.free(md);

    if (std.fs.path.isAbsolute(out_path)) {
        try fsopen.replaceFile(gpa, fsopen.CWD, out_path, md, .{ .source = .typed, .max_bytes = 0 });
    } else {
        try fsopen.replaceFile(gpa, fsopen.CWD, out_path, md, .{ .source = .project, .max_bytes = 0 });
    }
}
