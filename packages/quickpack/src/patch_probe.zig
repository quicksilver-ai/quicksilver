//! Differential-test probe (not shipped): applies every `<cases-dir>/<id>/p.patch` to
//! `<cases-dir>/<id>/work` in one process and prints one result line per case.

const std = @import("std");
const fsopen = @import("fsopen");
const patcher = @import("patcher.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(args);
    if (args.len != 2) {
        std.debug.print("usage: qpk-patch-probe <cases-dir>\n", .{});
        return error.InvalidArgs;
    }
    const cases_dir = args[1];

    var root = fsopen.openDir(gpa, fsopen.CWD, cases_dir, .{ .source = .typed, .max_bytes = 0 }) catch |err| {
        std.debug.print("qpk-patch-probe: cannot open cases dir: {s}\n", .{@errorName(err)});
        return err;
    };
    defer root.close();

    var ids: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (ids.items) |id| gpa.free(id);
        ids.deinit(gpa);
    }
    var it = try fsopen.iterate(gpa, root.fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (ent.kind != .directory) continue;
        try ids.append(gpa, try gpa.dupe(u8, ent.name));
    }
    std.mem.sort([]u8, ids.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    const stdout = std.Io.File.stdout();
    var out_buf: [4096]u8 = undefined;
    for (ids.items) |id| {
        const work_dir = try std.fmt.allocPrint(gpa, "{s}/{s}/old", .{ cases_dir, id });
        defer gpa.free(work_dir);
        const patch_path = try std.fmt.allocPrint(gpa, "{s}/{s}/p.patch", .{ cases_dir, id });
        defer gpa.free(patch_path);
        const patch_bytes = fsopen.readAlloc(gpa, fsopen.CWD, patch_path, .{
            .source = .typed,
            .max_bytes = 16 * 1024 * 1024,
        }) catch |err| {
            const line = std.fmt.bufPrint(&out_buf, "{s}\tIOERR\t{s}\n", .{ id, @errorName(err) }) catch continue;
            try stdout.writeStreamingAll(io, line);
            continue;
        };
        defer gpa.free(patch_bytes);

        var diag: patcher.Diagnostic = .{};
        const line = blk: {
            patcher.applyUnifiedDiffTextDiag(gpa, io, work_dir, patch_bytes, &diag) catch |err| {
                const msg = diag.message();
                const rule = diag.ruleId();
                break :blk std.fmt.bufPrint(&out_buf, "{s}\tREFUSE\t{s}\t{s}\t{d}\t{s}\n", .{
                    id, @errorName(err), rule, diag.line, msg,
                }) catch continue;
            };
            break :blk std.fmt.bufPrint(&out_buf, "{s}\tOK\n", .{id}) catch continue;
        };
        try stdout.writeStreamingAll(io, line);
    }
}
