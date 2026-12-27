// SPDX-License-Identifier: Apache-2.0
//! Build-time owner for `#1747` B1 `public-api-enc-audit` scope (`OWNED_PREFIXES`).
//!
//! Invoked by `build.zig` with:
//!   emit-audit-scope --std-dir <zig_lib_std> --out <audit_owned_prefixes.zig> --depfile <d>
//!                    [--module <label> <root_zig_file>]...
//!
//! Fails closed (exit 1) on:
//! - unreadable or empty Zig `lib/std` directory,
//! - unreadable module directory or any directory-walker error,
//! - any in-repo module contributing 0 `.zig` stems, or
//! - any owned stem whose first dot-separated segment matches a top-level file stem or
//!   directory name in the pinned Zig `lib/std` directory (preventing `@typeName` collisions
//!   with Zig stdlib namespaces such as `Uri`, `json`, `macho`, `atomic`, `c`, `mem`, `log`).

const std = @import("std");

const EmitError = error{ReportedFailure} || std.mem.Allocator.Error;

const ModuleArg = struct {
    label: []const u8,
    root_file: []const u8,
    is_root: bool,
};

fn openDirPath(io: std.Io, path: []const u8) !std.Io.Dir {
    if (std.fs.path.isAbsolute(path)) {
        return std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true });
    }
    return std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
}

fn appendDepPath(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), p: []const u8) !void {
    try out.append(gpa, ' ');
    for (p) |c| {
        if (c == ' ' or c == '\\' or c == '$' or c == '#') {
            try out.append(gpa, '\\');
        }
        try out.append(gpa, c);
    }
}

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn run(init: std.process.Init) EmitError!void {
    const gpa = init.gpa;
    const io = init.io;
    const args = init.minimal.args.toSlice(gpa) catch |err| {
        std.debug.print("[emit-audit-scope] ERROR: failed to read argv: {s}\n", .{@errorName(err)});
        return error.ReportedFailure;
    };
    defer gpa.free(args);

    var std_dir_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var depfile_path: ?[]const u8 = null;
    var modules: std.ArrayListUnmanaged(ModuleArg) = .empty;
    defer modules.deinit(gpa);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--std-dir")) {
            if (i + 1 >= args.len) {
                std.debug.print("[emit-audit-scope] ERROR: --std-dir requires a path\n", .{});
                return error.ReportedFailure;
            }
            i += 1;
            std_dir_path = args[i];
        } else if (std.mem.eql(u8, arg, "--out")) {
            if (i + 1 >= args.len) {
                std.debug.print("[emit-audit-scope] ERROR: --out requires a path\n", .{});
                return error.ReportedFailure;
            }
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--depfile")) {
            if (i + 1 >= args.len) {
                std.debug.print("[emit-audit-scope] ERROR: --depfile requires a path\n", .{});
                return error.ReportedFailure;
            }
            i += 1;
            depfile_path = args[i];
        } else if (std.mem.eql(u8, arg, "--root-module") or std.mem.eql(u8, arg, "--module")) {
            if (i + 2 >= args.len) {
                std.debug.print("[emit-audit-scope] ERROR: {s} requires <label> <root_file>\n", .{arg});
                return error.ReportedFailure;
            }
            try modules.append(gpa, .{
                .label = args[i + 1],
                .root_file = args[i + 2],
                .is_root = std.mem.eql(u8, arg, "--root-module"),
            });
            i += 2;
        } else {
            std.debug.print("[emit-audit-scope] ERROR: unknown argument '{s}'\n", .{arg});
            return error.ReportedFailure;
        }
    }

    const std_path = std_dir_path orelse {
        std.debug.print("[emit-audit-scope] ERROR: missing --std-dir\n", .{});
        return error.ReportedFailure;
    };
    const out_file = out_path orelse {
        std.debug.print("[emit-audit-scope] ERROR: missing --out\n", .{});
        return error.ReportedFailure;
    };
    if (modules.items.len == 0) {
        std.debug.print("[emit-audit-scope] ERROR: no owned modules supplied\n", .{});
        return error.ReportedFailure;
    }

    // 1. Read every top-level file stem (.zig) AND directory name from pinned Zig `lib/std/`.
    var std_top: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = std_top.keyIterator();
        while (it.next()) |kp| gpa.free(kp.*);
        std_top.deinit(gpa);
    }
    {
        var std_dir = openDirPath(io, std_path) catch |err| {
            std.debug.print("[emit-audit-scope] ERROR: cannot open Zig lib/std dir '{s}': {s}\n", .{ std_path, @errorName(err) });
            return error.ReportedFailure;
        };
        defer std_dir.close(io);
        var iter = std_dir.iterate();
        while (true) {
            const entry_opt = iter.next(io) catch |err| {
                std.debug.print("[emit-audit-scope] ERROR: failed iterating Zig lib/std dir '{s}': {s}\n", .{ std_path, @errorName(err) });
                return error.ReportedFailure;
            };
            const entry = entry_opt orelse break;
            const stem: []const u8 = switch (entry.kind) {
                .directory => entry.name,
                .file, .sym_link => if (std.mem.endsWith(u8, entry.name, ".zig"))
                    entry.name[0 .. entry.name.len - 4]
                else
                    continue,
                else => continue,
            };
            if (stem.len == 0) continue;
            if (!std_top.contains(stem)) {
                try std_top.put(gpa, try gpa.dupe(u8, stem), {});
            }
        }
        if (std_top.count() == 0) {
            std.debug.print("[emit-audit-scope] ERROR: Zig lib/std dir '{s}' yielded 0 entries\n", .{std_path});
            return error.ReportedFailure;
        }
    }

    // 2. Walk every owned module's root directory, fail closed on I/O errors, 0 prefixes,
    //    or any owned stem whose first segment collides with a top-level Zig `lib/std` name.
    var prefix_set: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = prefix_set.keyIterator();
        while (it.next()) |kp| gpa.free(kp.*);
        prefix_set.deinit(gpa);
    }
    var deps: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (deps.items) |d| gpa.free(d);
        deps.deinit(gpa);
    }

    for (modules.items) |m| {
        if (!std.mem.endsWith(u8, m.root_file, ".zig")) {
            if (m.is_root) {
                std.debug.print("[emit-audit-scope] ERROR: b.modules root '{s}' has non-.zig root_source_file '{s}'\n", .{
                    m.label, m.root_file,
                });
                return error.ReportedFailure;
            }
            // Transitive `@embedFile` non-Zig asset (e.g. `.ptx`, `.tsv`, `.qkh.hpp`, `.h`).
            continue;
        }
        const dir_path = std.fs.path.dirname(m.root_file) orelse ".";
        var dir = openDirPath(io, dir_path) catch |err| {
            std.debug.print("[emit-audit-scope] ERROR: module '{s}': cannot open dir '{s}' (from '{s}'): {s}\n", .{
                m.label, dir_path, m.root_file, @errorName(err),
            });
            return error.ReportedFailure;
        };
        defer dir.close(io);

        var walker = dir.walk(gpa) catch |err| {
            std.debug.print("[emit-audit-scope] ERROR: module '{s}': cannot walk dir '{s}': {s}\n", .{
                m.label, dir_path, @errorName(err),
            });
            return error.ReportedFailure;
        };
        defer walker.deinit();

        var mod_prefixes: usize = 0;
        while (true) {
            const ent_opt = walker.next(io) catch |err| {
                std.debug.print("[emit-audit-scope] ERROR: module '{s}': walker error in '{s}': {s}\n", .{
                    m.label, dir_path, @errorName(err),
                });
                return error.ReportedFailure;
            };
            const ent = ent_opt orelse break;
            if (ent.kind != .file) continue;
            if (!std.mem.endsWith(u8, ent.path, ".zig")) continue;
            if (std.mem.indexOf(u8, ent.path, ".quickpack") != null) continue;
            if (std.mem.indexOf(u8, ent.path, ".zig-cache") != null) continue;
            if (std.mem.indexOf(u8, ent.path, "zig-out") != null) continue;

            const stem_raw = ent.path[0 .. ent.path.len - 4];
            const stem = try gpa.dupe(u8, stem_raw);
            errdefer gpa.free(stem);
            for (stem) |*ch| {
                if (ch.* == '/' or ch.* == '\\') ch.* = '.';
            }

            const first_end = std.mem.indexOfScalar(u8, stem, '.') orelse stem.len;
            const first_seg = stem[0..first_end];
            if (std_top.contains(first_seg)) {
                std.debug.print(
                    "[emit-audit-scope] ERROR: module '{s}' file '{s}/{s}' produces owned stem '{s}' whose first segment '{s}' collides with Zig lib/std top-level entry; rename the file (keep any pub const alias if needed)\n",
                    .{ m.label, dir_path, ent.path, stem, first_seg },
                );
                gpa.free(stem);
                return error.ReportedFailure;
            }

            mod_prefixes += 1;
            const full_dep = try std.fs.path.join(gpa, &.{ dir_path, ent.path });
            try deps.append(gpa, full_dep);

            if (!prefix_set.contains(stem)) {
                try prefix_set.put(gpa, stem, {});
            } else {
                gpa.free(stem);
            }
        }

        if (mod_prefixes == 0) {
            std.debug.print(
                "[emit-audit-scope] ERROR: in-repo module '{s}' (root '{s}', dir '{s}') contributed 0 .zig prefixes\n",
                .{ m.label, m.root_file, dir_path },
            );
            return error.ReportedFailure;
        }
    }

    // 3. Sort prefixes deterministically and emit `audit_owned_prefixes.zig`.
    var sorted: std.ArrayListUnmanaged([]const u8) = .empty;
    defer sorted.deinit(gpa);
    {
        var it = prefix_set.keyIterator();
        while (it.next()) |kp| try sorted.append(gpa, kp.*);
        std.mem.sort([]const u8, sorted.items, {}, strLessThan);
    }

    var zig_out: std.ArrayListUnmanaged(u8) = .empty;
    defer zig_out.deinit(gpa);
    try zig_out.appendSlice(gpa, "// Generated by scripts/emit_audit_scope.zig — do not edit.\n");
    try zig_out.appendSlice(gpa, "pub const OWNED_PREFIXES: []const []const u8 = &.{\n");
    for (sorted.items) |pfx| {
        try zig_out.appendSlice(gpa, "    \"");
        try zig_out.appendSlice(gpa, pfx);
        try zig_out.appendSlice(gpa, "\",\n");
    }
    try zig_out.appendSlice(gpa, "};\n");

    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_file, .data = zig_out.items }) catch |err| {
        std.debug.print("[emit-audit-scope] ERROR: cannot write '{s}': {s}\n", .{ out_file, @errorName(err) });
        return error.ReportedFailure;
    };

    if (depfile_path) |dp| {
        var dep_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer dep_buf.deinit(gpa);
        try dep_buf.appendSlice(gpa, "audit_owned_prefixes.zig:");
        for (deps.items) |d| try appendDepPath(gpa, &dep_buf, d);
        try dep_buf.append(gpa, '\n');
        std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dp, .data = dep_buf.items }) catch |err| {
            std.debug.print("[emit-audit-scope] ERROR: cannot write depfile '{s}': {s}\n", .{ dp, @errorName(err) });
            return error.ReportedFailure;
        };
    }
}

pub fn main(init: std.process.Init) !void {
    run(init) catch |err| switch (err) {
        error.ReportedFailure => std.process.exit(1),
        else => return err,
    };
}
