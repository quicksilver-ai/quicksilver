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

    var root_dir: ?[]const u8 = null;
    var resolved_graph_manifest: ?[]const u8 = null;
    var walk_opts: zigcheck.walk.WalkOptions = .{};
    var report_only = false;

    var i: usize = 1;
    while (i < args.items.len) : (i += 1) {
        const arg = args.items[i];
        if (std.mem.eql(u8, arg, "--report-only")) {
            report_only = true;
        } else if (std.mem.eql(u8, arg, "--resolved-graph")) {
            if (i + 1 >= args.items.len) {
                std.debug.print("usage: zigcheck --resolved-graph <manifest.tsv>\n", .{});
                std.process.exit(1);
            }
            i += 1;
            resolved_graph_manifest = args.items[i];
        } else if (std.mem.eql(u8, arg, "--skip-root-dir")) {
            if (i + 1 >= args.items.len) {
                std.debug.print("usage: zigcheck <repo_root> [--skip-root-dir <single_root_dir>] [--report-only]\n", .{});
                std.process.exit(1);
            }
            i += 1;
            const d = args.items[i];
            if (d.len == 0 or std.mem.indexOfScalar(u8, d, '/') != null or std.mem.eql(u8, d, ".") or std.mem.eql(u8, d, "..")) {
                std.debug.print("zigcheck: invalid --skip-root-dir '{s}'\n", .{d});
                std.process.exit(1);
            }
            walk_opts.extra_skip_root_dir = d;
        } else if (std.mem.startsWith(u8, arg, "--")) {
            std.debug.print("zigcheck: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        } else if (root_dir == null) {
            root_dir = arg;
        } else {
            std.debug.print("usage: zigcheck <repo_root> [--skip-root-dir <single_root_dir>] [--report-only]\n", .{});
            std.process.exit(1);
        }
    }

    if (resolved_graph_manifest) |manifest_path| {
        if (root_dir != null) {
            std.debug.print("zigcheck: --resolved-graph cannot be combined with positional <repo_root>\n", .{});
            std.process.exit(1);
        }
        var report = try zigcheck.resolved_graph.checkManifestFile(gpa, io, manifest_path);
        defer report.deinit(gpa);
        if (report.findings.items.len > 0) {
            for (report.findings.items) |*f| {
                const line = try f.formatLine(gpa);
                defer gpa.free(line);
                std.debug.print("{s}\n", .{line});
            }
            if (!report_only) std.process.exit(1);
        }
        return;
    }

    const dir = root_dir orelse {
        std.debug.print("usage: zigcheck <repo_root> [--skip-root-dir <single_root_dir>] [--report-only] | --resolved-graph <manifest.tsv>\n", .{});
        std.process.exit(1);
    };

    var report = try zigcheck.checkTreeWithOptions(gpa, io, dir, walk_opts, &zigcheck.table.rows, &zigcheck.table.computed_allow);
    defer report.deinit(gpa);

    if (report.findings.items.len > 0) {
        for (report.findings.items) |*f| {
            const line = try f.formatLine(gpa);
            defer gpa.free(line);
            std.debug.print("{s}\n", .{line});
        }
        if (!report_only) std.process.exit(1);
    }

    if (report_only) {
        for (zigcheck.table.rows) |row| {
            var count: usize = 0;
            for (report.findings.items) |f| {
                if (std.mem.eql(u8, f.row_id, row.id)) count += 1;
            }
            std.debug.print("zigcheck report-only: row={s} findings={d}\n", .{ row.id, count });
        }
        var internal_count: usize = 0;
        for (report.findings.items) |f| {
            if (std.mem.startsWith(u8, f.row_id, "ZC-")) internal_count += 1;
        }
        if (internal_count > 0) {
            std.debug.print("zigcheck report-only: row=ZC-* findings={d}\n", .{internal_count});
        }
        std.debug.print("zigcheck report-only: files_checked={d} findings={d}\n", .{ report.files_checked, report.findings.items.len });
        return;
    }

    if (report.files_checked == 0) {
        std.debug.print("{s}:1:1: ZC-SCOPE: no .zig files found under root\n", .{dir});
        std.process.exit(1);
    }
}
