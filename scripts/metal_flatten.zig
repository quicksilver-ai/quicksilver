// SPDX-License-Identifier: Apache-2.0
//! Build-time Metal include flattener for kernel groups that vendor headers.
//!
//! `qs-aot` compiles each `metal_units.Unit.source` with no `-I`, and the runtime compiles the
//! same bytes from source on a precompiled-library miss, so a unit's source must be
//! self-contained. This tool inlines every quoted `#include "<prefix>..."` from `<include_root>`
//! as the preprocessor would: a header with `#pragma once` once per wrapper, any other header at
//! every include. `<...>` includes are left to the compiler.
//!
//! Usage: metal-flatten <include_root> <out_dir> <depfile> <wrapper.metal>...
//! Writes `<out_dir>/<stem>.metal` per wrapper, `<out_dir>/root.zig` exposing each as
//! `pub const <stem>: []const u8`, and a Make depfile listing every file read.
//!
//! Refuses (exit 1) any quoted include outside `<prefix>` and any quoted include inside a
//! preprocessor conditional, where inlining a `#pragma once` header once would be wrong.

const std = @import("std");

const include_prefix = "mlx/backend/metal/kernels/";
const max_file_bytes = 4 * 1024 * 1024;
const max_include_depth = 32;

const FlattenError = error{ReportedFailure} || std.mem.Allocator.Error;

const Flattener = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    include_root: []const u8,
    out: std.ArrayListUnmanaged(u8) = .empty,
    once: std.StringHashMapUnmanaged(void) = .empty,
    deps: *std.ArrayListUnmanaged([]const u8),

    fn readTracked(self: *Flattener, path: []const u8) FlattenError![]u8 {
        const bytes = std.Io.Dir.cwd().readFileAlloc(self.io, path, self.gpa, .limited(max_file_bytes)) catch |err| {
            std.debug.print("[metal-flatten] ERROR: cannot read '{s}': {s}\n", .{ path, @errorName(err) });
            return error.ReportedFailure;
        };
        try self.deps.append(self.gpa, try self.gpa.dupe(u8, path));
        return bytes;
    }

    /// `header_rel` is the include path of a header, null for the wrapper itself.
    fn emitFile(self: *Flattener, path: []const u8, header_rel: ?[]const u8, depth: usize) FlattenError!void {
        const bytes = try self.readTracked(path);
        defer self.gpa.free(bytes);
        if (header_rel) |rel| {
            if (hasPragmaOnce(bytes)) try self.once.put(self.gpa, try self.gpa.dupe(u8, rel), {});
        }

        var cond_depth: usize = 0;
        var lines = std.mem.splitScalar(u8, bytes, '\n');
        var line_no: usize = 0;
        while (lines.next()) |line| {
            line_no += 1;
            if (lines.index == null and line.len == 0) break;
            if (directiveBody(line)) |d| {
                if (startsWithWord(d, "if") or startsWithWord(d, "ifdef") or startsWithWord(d, "ifndef")) {
                    cond_depth += 1;
                } else if (startsWithWord(d, "endif")) {
                    if (cond_depth == 0) return self.refuse(path, line_no, "unbalanced #endif");
                    cond_depth -= 1;
                } else if (header_rel != null and isPragmaOnce(d)) {
                    continue;
                } else if (startsWithWord(d, "include")) {
                    const arg = std.mem.trim(u8, d["include".len..], " \t\r");
                    if (arg.len > 0 and arg[0] == '"') {
                        if (cond_depth != 0) return self.refuse(path, line_no, "quoted #include inside a preprocessor conditional");
                        if (arg.len < 2 or arg[arg.len - 1] != '"') return self.refuse(path, line_no, "malformed quoted #include");
                        try self.inlineHeader(path, line_no, arg[1 .. arg.len - 1], depth + 1);
                        continue;
                    }
                }
            }
            try self.out.appendSlice(self.gpa, line);
            try self.out.append(self.gpa, '\n');
        }
        if (cond_depth != 0) return self.refuse(path, line_no, "unterminated preprocessor conditional");
    }

    fn inlineHeader(self: *Flattener, from: []const u8, line_no: usize, rel: []const u8, depth: usize) FlattenError!void {
        if (!std.mem.startsWith(u8, rel, include_prefix)) return self.refuse(from, line_no, "quoted #include outside " ++ include_prefix);
        var parts = std.mem.splitScalar(u8, rel, '/');
        while (parts.next()) |p| {
            if (p.len == 0 or std.mem.eql(u8, p, ".") or std.mem.eql(u8, p, "..")) return self.refuse(from, line_no, "non-canonical #include path");
        }
        if (depth > max_include_depth) return self.refuse(from, line_no, "#include nesting too deep (include cycle?)");
        if (self.once.contains(rel)) return;
        const full = try std.fs.path.join(self.gpa, &.{ self.include_root, rel });
        defer self.gpa.free(full);
        try self.emitFile(full, rel, depth);
    }

    fn refuse(_: *Flattener, path: []const u8, line_no: usize, comptime msg: []const u8) error{ReportedFailure} {
        std.debug.print("[metal-flatten] ERROR: {s}:{d}: " ++ msg ++ "\n", .{ path, line_no });
        return error.ReportedFailure;
    }

    fn deinit(self: *Flattener) void {
        var it = self.once.keyIterator();
        while (it.next()) |k| self.gpa.free(k.*);
        self.once.deinit(self.gpa);
        self.out.deinit(self.gpa);
    }
};

fn isPragmaOnce(directive: []const u8) bool {
    return std.mem.eql(u8, std.mem.trimEnd(u8, directive, " \t\r"), "pragma once");
}

fn hasPragmaOnce(bytes: []const u8) bool {
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |line| {
        if (directiveBody(line)) |d| {
            if (isPragmaOnce(d)) return true;
        }
    }
    return false;
}

/// Text after `#` and any blanks when `line` is a preprocessor directive, else null.
fn directiveBody(line: []const u8) ?[]const u8 {
    const t = std.mem.trimStart(u8, line, " \t");
    if (t.len == 0 or t[0] != '#') return null;
    return std.mem.trimStart(u8, t[1..], " \t");
}

fn startsWithWord(s: []const u8, word: []const u8) bool {
    if (!std.mem.startsWith(u8, s, word)) return false;
    if (s.len == word.len) return true;
    const c = s[word.len];
    return !(std.ascii.isAlphanumeric(c) or c == '_');
}

fn isZigIdent(s: []const u8) bool {
    if (s.len == 0 or std.ascii.isDigit(s[0])) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

fn writeOut(io: std.Io, dir: std.Io.Dir, name: []const u8, bytes: []const u8) !void {
    var f = try dir.createFile(io, name, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, bytes);
}

fn appendDepPath(gpa: std.mem.Allocator, buf: *std.ArrayListUnmanaged(u8), path: []const u8) !void {
    try buf.append(gpa, ' ');
    for (path) |c| {
        if (c == ' ' or c == '#' or c == '\\') try buf.append(gpa, '\\');
        if (c == '$') try buf.append(gpa, '$');
        try buf.append(gpa, c);
    }
}

pub fn main(init: std.process.Init) !void {
    run(init) catch |err| switch (err) {
        error.ReportedFailure => std.process.exit(1),
        else => return err,
    };
}

fn run(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(args);
    if (args.len < 5) {
        std.debug.print("usage: metal-flatten <include_root> <out_dir> <depfile> <wrapper.metal>...\n", .{});
        std.process.exit(2);
    }
    const include_root = args[1];
    var out_dir = try std.Io.Dir.cwd().openDir(io, args[2], .{});
    defer out_dir.close(io);

    var deps: std.ArrayListUnmanaged([]const u8) = .empty;
    defer {
        for (deps.items) |d| gpa.free(d);
        deps.deinit(gpa);
    }
    var root_zig: std.ArrayListUnmanaged(u8) = .empty;
    defer root_zig.deinit(gpa);
    try root_zig.appendSlice(gpa, "// Generated by scripts/metal_flatten.zig.\n");

    for (args[4..]) |wrapper| {
        const base = std.fs.path.basename(wrapper);
        if (!std.mem.endsWith(u8, base, ".metal") or !isZigIdent(base[0 .. base.len - ".metal".len])) {
            std.debug.print("[metal-flatten] ERROR: wrapper name must be <identifier>.metal: '{s}'\n", .{wrapper});
            return error.ReportedFailure;
        }
        const stem = base[0 .. base.len - ".metal".len];
        var fl: Flattener = .{ .gpa = gpa, .io = io, .include_root = include_root, .deps = &deps };
        defer fl.deinit();
        try fl.emitFile(wrapper, null, 0);
        try writeOut(io, out_dir, base, fl.out.items);
        const decl = try std.fmt.allocPrint(gpa, "pub const {s}: []const u8 = @embedFile(\"{s}\");\n", .{ stem, base });
        defer gpa.free(decl);
        try root_zig.appendSlice(gpa, decl);
    }
    try writeOut(io, out_dir, "root.zig", root_zig.items);

    var depfile: std.ArrayListUnmanaged(u8) = .empty;
    defer depfile.deinit(gpa);
    try depfile.appendSlice(gpa, "root.zig:");
    for (deps.items) |d| try appendDepPath(gpa, &depfile, d);
    try depfile.append(gpa, '\n');
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = depfile.items });
}
