// SPDX-License-Identifier: Apache-2.0
//! Build-time kernel-unit catalog & Metal include flattener (`#1424`).
//!
//! Reads one `.unit` sidecar per kernel unit of the given kernel groups and generates:
//!   - `<out_dir>/<stem>.metal` for every `source = flatten` unit and `--preamble` file
//!     (inlining quoted `#include "mlx/backend/metal/kernels/..."` verbatim from `<include_root>`),
//!   - `<out_dir>/generated_units.zig` (`UnitId` enum, `INDEXING_JIT_PREAMBLE_MSL`, `COMPILED_JIT_PREAMBLE_MSL`, and
//!     `makeStaticUnits(comptime deps: anytype)` consumed by `packages/quickgroup-catalog/src/metal_units.zig`),
//!   - `<out_dir>/backends/<group>.tsv` (sorted per-group `backends.tsv` manifests),
//!   - `<out_dir>/bf16-fptrunc-allowlist.tsv` (sorted global `fptrunc ... bfloat` allowlist),
//!   - `<depfile>` (Make depfile listing every `.unit`, `.metal`, and `#include`d header read).
//!
//! Usage:
//!   metal-flatten <include_root> <out_dir> <depfile> [--preamble <path>]... (--group <name> <folder> <unit_file>...)...
//!   metal-flatten --backends-table <out_file> --group <name> <folder> <unit_file>...
//!
//! The second form writes only the `backends.tsv` of one group.
//!
//! Fails closed (exit 1) on unknown `.unit` keys, missing required fields, duplicate unit IDs,
//! invalid backends/modes/metal_std/bf16_allow rows, quoted `#include` outside `<prefix>`, or
//! quoted `#include` inside a preprocessor conditional.

const std = @import("std");
const group_files = @import("group_files.zig");

const include_prefix = "mlx/backend/metal/kernels/";
const max_file_bytes = 4 * 1024 * 1024;
const max_include_depth = 32;

const FlattenError = error{ReportedFailure} || std.mem.Allocator.Error;

const Flattener = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    include_root: []const u8,
    out: std.ArrayListUnmanaged(u8) = .empty,
    vendor_bytes: std.ArrayListUnmanaged(u8) = .empty,
    root_bytes: ?[]u8 = null,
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
            try self.vendor_bytes.appendSlice(self.gpa, bytes);
            try self.vendor_bytes.append(self.gpa, '\n');
            if (hasPragmaOnce(bytes)) try self.once.put(self.gpa, try self.gpa.dupe(u8, rel), {});
        } else if (self.root_bytes == null) {
            self.root_bytes = try self.gpa.dupe(u8, bytes);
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
        self.vendor_bytes.deinit(self.gpa);
        if (self.root_bytes) |rb| self.gpa.free(rb);
    }
};

/// Classify whether a `source = flatten` unit is verbatim/wrapper Stock MLX by comparing its
/// raw source against the vendored `<include_root>/mlx/backend/metal/kernels/` corpus (#667).
/// Quicksilver-authored flatten units (e.g. `qs_mlx_compiled_act.metal`,
/// `qs_mlx_compiled_extra.metal`) carry Quicksilver's SPDX header and/or define new `struct`
/// functors absent from vendored MLX headers, so they return `false` and stay under `MU-2`.
fn isVendoredStockMlxSource(raw_src: []const u8, vendor_bytes: []const u8) bool {
    if (std.mem.indexOf(u8, raw_src, "SPDX-License-Identifier" ++ ":") != null) return false;
    if (std.mem.indexOf(u8, raw_src, "Apple Inc.") == null) return false;

    var lines = std.mem.splitScalar(u8, raw_src, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (!std.mem.startsWith(u8, line, "struct ")) continue;
        const rest = std.mem.trimStart(u8, line["struct ".len..], " \t");
        var end: usize = 0;
        while (end < rest.len and (std.ascii.isAlphanumeric(rest[end]) or rest[end] == '_')) : (end += 1) {}
        if (end == 0) continue;
        const after = std.mem.trimStart(u8, rest[end..], " \t");
        if (after.len > 0 and after[0] != '{' and after[0] != ':') continue;
        var pat_buf: [160]u8 = undefined;
        const pat = std.fmt.bufPrint(&pat_buf, "struct {s}", .{rest[0..end]}) catch return false;
        if (std.mem.indexOf(u8, vendor_bytes, pat) == null) return false;
    }
    return true;
}

const Bf16AllowRow = struct {
    unit: []const u8,
    kernel: []const u8,
    category: []const u8,
    ref: []const u8,
};

const ParsedUnit = struct {
    unit_path: []const u8,
    kernel_path: []const u8,
    group: []const u8,
    rel_path: []const u8,
    basename: []const u8,
    id: ?[]const u8 = null,
    backends: []const u8 = "",
    modes: std.ArrayListUnmanaged([]const u8) = .empty,
    prewarm_modes: std.ArrayListUnmanaged([]const u8) = .empty,
    metal_std: ?[]const u8 = null,
    source: ?[]const u8 = null,
    is_stock_mlx: bool = false,
    entries: ?[]const u8 = null,
    headers: ?[]const u8 = null,
    bf16_rows: std.ArrayListUnmanaged(Bf16AllowRow) = .empty,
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

fn isValidBackend(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "metal") or
        std.mem.eql(u8, tok, "cuda") or
        std.mem.eql(u8, tok, "hip") or
        std.mem.eql(u8, tok, "rdna4_hsa");
}

fn isValidMode(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "precise") or
        std.mem.eql(u8, tok, "mlx_safe") or
        std.mem.eql(u8, tok, "mlx_stock") or
        std.mem.eql(u8, tok, "fast");
}

fn isValidMetalStd(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "metal3_2") or std.mem.eql(u8, tok, "metal4_0");
}

fn isValidBf16Category(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "stock_converts") or
        std.mem.eql(u8, tok, "native_only") or
        std.mem.eql(u8, tok, "to_be_replaced");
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

fn parseUnitFile(
    gpa: std.mem.Allocator,
    io: std.Io,
    file: group_files.GroupFile,
    deps: *std.ArrayListUnmanaged([]const u8),
) FlattenError!ParsedUnit {
    const unit_path = file.path;
    if (!std.mem.endsWith(u8, unit_path, ".unit")) {
        std.debug.print("[metal-flatten] ERROR: expected *.unit path, got '{s}'\n", .{unit_path});
        return error.ReportedFailure;
    }
    const kernel_path = unit_path[0 .. unit_path.len - ".unit".len];
    const basename = std.fs.path.basename(kernel_path);

    // Fail closed if the kernel file paired with this `.unit` sidecar does not exist (orphan `.unit`).
    std.Io.Dir.cwd().access(io, kernel_path, .{}) catch |err| {
        std.debug.print("[metal-flatten] ERROR: orphan .unit sidecar '{s}': missing kernel file '{s}' ({s})\n", .{ unit_path, kernel_path, @errorName(err) });
        return error.ReportedFailure;
    };

    const bytes = std.Io.Dir.cwd().readFileAlloc(io, unit_path, gpa, .limited(256 * 1024)) catch |err| {
        std.debug.print("[metal-flatten] ERROR: cannot read '{s}': {s}\n", .{ unit_path, @errorName(err) });
        return error.ReportedFailure;
    };
    try deps.append(gpa, try gpa.dupe(u8, unit_path));

    var u: ParsedUnit = .{
        .unit_path = unit_path,
        .kernel_path = kernel_path,
        .group = file.group,
        .rel_path = file.rel_path[0 .. file.rel_path.len - ".unit".len],
        .basename = basename,
    };

    var lines = std.mem.splitScalar(u8, bytes, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw_line| {
        line_no += 1;
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse {
            std.debug.print("[metal-flatten] ERROR: {s}:{d}: expected 'key = value'\n", .{ unit_path, line_no });
            return error.ReportedFailure;
        };
        const key = std.mem.trim(u8, line[0..eq], " \t");
        const val = std.mem.trim(u8, line[eq + 1 ..], " \t");
        if (val.len == 0) {
            std.debug.print("[metal-flatten] ERROR: {s}:{d}: empty value for '{s}'\n", .{ unit_path, line_no, key });
            return error.ReportedFailure;
        }
        if (std.mem.eql(u8, key, "id")) {
            if (!isZigIdent(val)) {
                std.debug.print("[metal-flatten] ERROR: {s}:{d}: invalid id '{s}'\n", .{ unit_path, line_no, val });
                return error.ReportedFailure;
            }
            u.id = val;
        } else if (std.mem.eql(u8, key, "backends")) {
            var bit = std.mem.splitScalar(u8, val, ',');
            var count: usize = 0;
            while (bit.next()) |raw_b| {
                const b = std.mem.trim(u8, raw_b, " \t");
                if (!isValidBackend(b)) {
                    std.debug.print("[metal-flatten] ERROR: {s}:{d}: invalid backend '{s}'\n", .{ unit_path, line_no, b });
                    return error.ReportedFailure;
                }
                count += 1;
            }
            if (count == 0) return error.ReportedFailure;
            u.backends = val;
        } else if (std.mem.eql(u8, key, "modes")) {
            var mit = std.mem.splitScalar(u8, val, ',');
            while (mit.next()) |raw_m| {
                const m = std.mem.trim(u8, raw_m, " \t");
                if (!isValidMode(m)) {
                    std.debug.print("[metal-flatten] ERROR: {s}:{d}: invalid mode '{s}'\n", .{ unit_path, line_no, m });
                    return error.ReportedFailure;
                }
                try u.modes.append(gpa, m);
            }
        } else if (std.mem.eql(u8, key, "prewarm")) {
            var pit = std.mem.splitScalar(u8, val, ',');
            while (pit.next()) |raw_m| {
                const m = std.mem.trim(u8, raw_m, " \t");
                if (!isValidMode(m)) {
                    std.debug.print("[metal-flatten] ERROR: {s}:{d}: invalid prewarm mode '{s}'\n", .{ unit_path, line_no, m });
                    return error.ReportedFailure;
                }
                for (u.prewarm_modes.items) |prev| {
                    if (std.mem.eql(u8, prev, m)) {
                        std.debug.print("[metal-flatten] ERROR: {s}:{d}: duplicate prewarm mode '{s}'\n", .{ unit_path, line_no, m });
                        return error.ReportedFailure;
                    }
                }
                try u.prewarm_modes.append(gpa, m);
            }
        } else if (std.mem.eql(u8, key, "metal_std")) {
            if (!isValidMetalStd(val)) {
                std.debug.print("[metal-flatten] ERROR: {s}:{d}: invalid metal_std '{s}'\n", .{ unit_path, line_no, val });
                return error.ReportedFailure;
            }
            u.metal_std = val;
        } else if (std.mem.eql(u8, key, "source")) {
            u.source = val;
        } else if (std.mem.eql(u8, key, "entries")) {
            u.entries = val;
        } else if (std.mem.eql(u8, key, "headers")) {
            u.headers = val;
        } else if (std.mem.eql(u8, key, "bf16_allow")) {
            var cols = std.mem.splitScalar(u8, val, '\t');
            const c_kernel = cols.next() orelse "";
            const c_cat = cols.next() orelse "";
            const c_ref = cols.next() orelse "";
            if (c_kernel.len == 0 or c_cat.len == 0 or c_ref.len == 0 or cols.next() != null or !isValidBf16Category(c_cat)) {
                std.debug.print("[metal-flatten] ERROR: {s}:{d}: invalid bf16_allow '{s}' (expected <kernel>\\t<category>\\t<ref>)\n", .{ unit_path, line_no, val });
                return error.ReportedFailure;
            }
            try u.bf16_rows.append(gpa, .{
                .unit = basename,
                .kernel = c_kernel,
                .category = c_cat,
                .ref = c_ref,
            });
        } else {
            std.debug.print("[metal-flatten] ERROR: {s}:{d}: unknown key '{s}'\n", .{ unit_path, line_no, key });
            return error.ReportedFailure;
        }
    }

    if (u.backends.len == 0 or u.modes.items.len == 0) {
        std.debug.print("[metal-flatten] ERROR: {s}: missing required 'backends' or 'modes'\n", .{unit_path});
        return error.ReportedFailure;
    }
    if (!std.mem.eql(u8, u.modes.items[0], "precise") and !std.mem.eql(u8, u.backends, "metal")) {
        std.debug.print("[metal-flatten] ERROR: {s}: primary mode '{s}' is Metal-only (got backends='{s}')\n", .{ unit_path, u.modes.items[0], u.backends });
        return error.ReportedFailure;
    }
    if (u.id != null) {
        if (u.metal_std == null or u.source == null) {
            std.debug.print("[metal-flatten] ERROR: {s}: unit with 'id' requires 'metal_std' and 'source'\n", .{unit_path});
            return error.ReportedFailure;
        }
        for (u.prewarm_modes.items) |pm| {
            var declared = false;
            for (u.modes.items) |dm| {
                if (std.mem.eql(u8, pm, dm)) {
                    declared = true;
                    break;
                }
            }
            if (!declared) {
                std.debug.print("[metal-flatten] ERROR: {s}: prewarm mode '{s}' is not declared in 'modes'\n", .{ unit_path, pm });
                return error.ReportedFailure;
            }
        }
    } else if (u.metal_std != null or u.source != null or u.entries != null or u.headers != null or u.prewarm_modes.items.len > 0) {
        std.debug.print("[metal-flatten] ERROR: {s}: Metal unit fields require 'id'\n", .{unit_path});
        return error.ReportedFailure;
    }

    return u;
}

fn unitLessThan(_: void, a: ParsedUnit, b: ParsedUnit) bool {
    const gc = std.mem.order(u8, a.group, b.group);
    if (gc != .eq) return gc == .lt;
    return std.mem.lessThan(u8, a.rel_path, b.rel_path);
}

fn bf16LessThan(_: void, a: Bf16AllowRow, b: Bf16AllowRow) bool {
    const uc = std.mem.order(u8, a.unit, b.unit);
    if (uc != .eq) return uc == .lt;
    return std.mem.lessThan(u8, a.kernel, b.kernel);
}

fn appendDepsPrefixed(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), expr: []const u8) !void {
    if (expr.len > 0 and expr[0] == '&') {
        try out.appendSlice(gpa, "&deps.");
        try out.appendSlice(gpa, expr[1..]);
    } else {
        try out.appendSlice(gpa, "deps.");
        try out.appendSlice(gpa, expr);
    }
}

pub fn main(init: std.process.Init) !void {
    run(init) catch |err| switch (err) {
        error.ReportedFailure => std.process.exit(1),
        else => return err,
    };
}

/// Parses the `.unit` files of `args`, sorted by group and path. `deps` gets every file read.
fn parseUnits(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: []const []const u8,
    deps: *std.ArrayListUnmanaged([]const u8),
) FlattenError![]ParsedUnit {
    const files = group_files.parse(gpa, args) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("[metal-flatten] ERROR: bad --group arguments: {s}\n", .{@errorName(err)});
        return error.ReportedFailure;
    };
    defer gpa.free(files);
    var parsed: std.ArrayListUnmanaged(ParsedUnit) = .empty;
    for (files) |file| try parsed.append(gpa, try parseUnitFile(gpa, io, file, deps));
    std.mem.sort(ParsedUnit, parsed.items, {}, unitLessThan);
    for (parsed.items, 0..) |u, idx| {
        if (idx > 0 and std.mem.eql(u8, parsed.items[idx - 1].group, u.group) and std.mem.eql(u8, parsed.items[idx - 1].rel_path, u.rel_path)) {
            std.debug.print("[metal-flatten] ERROR: duplicate unit '{s}/{s}'\n", .{ u.group, u.rel_path });
            return error.ReportedFailure;
        }
    }
    return parsed.items;
}

/// The `backends.tsv` of the one group that `units` belong to, or null if none of them is under `kernels/`.
fn backendsTable(gpa: std.mem.Allocator, units: []const ParsedUnit) std.mem.Allocator.Error!?[]const u8 {
    var tsv: std.ArrayListUnmanaged(u8) = .empty;
    try tsv.print(gpa, "# SPDX-License-Identifier: Apache-2.0\n" ++
        "# Generated by metal-flatten from the kernels/**/*.unit files of the group {s}.\n", .{units[0].group});
    var has_rows = false;
    for (units) |u| {
        if (!std.mem.startsWith(u8, u.rel_path, "kernels/")) continue;
        try tsv.print(gpa, "{s}\t{s}\t{s}\n", .{ u.rel_path, u.backends, u.modes.items[0] });
        has_rows = true;
    }
    return if (has_rows) tsv.items else null;
}

fn writeBackendsTable(gpa: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var deps: std.ArrayListUnmanaged([]const u8) = .empty;
    const units = try parseUnits(gpa, io, args[1..], &deps);
    if (!std.mem.eql(u8, units[0].group, units[units.len - 1].group)) {
        std.debug.print("[metal-flatten] ERROR: --backends-table takes one group\n", .{});
        return error.ReportedFailure;
    }
    const table = try backendsTable(gpa, units) orelse {
        std.debug.print("[metal-flatten] ERROR: group '{s}' has no kernels/**/*.unit\n", .{units[0].group});
        return error.ReportedFailure;
    };
    try writeOut(io, .cwd(), args[0], table);
}

fn run(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    if (args.len >= 4 and std.mem.eql(u8, args[1], "--backends-table")) return writeBackendsTable(gpa, io, args[2..]);
    if (args.len < 5) {
        std.debug.print(
            "usage:\n  metal-flatten <include_root> <out_dir> <depfile> [--preamble <path>]... (--group <name> <folder> <unit_file>...)...\n" ++
                "  metal-flatten --backends-table <out_file> --group <name> <folder> <unit_file>...\n",
            .{},
        );
        std.process.exit(2);
    }
    const include_root = args[1];
    var out_dir = try std.Io.Dir.cwd().openDir(io, args[2], .{});
    defer out_dir.close(io);

    var preambles: std.ArrayListUnmanaged([]const u8) = .empty;
    defer preambles.deinit(gpa);
    var unit_args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer unit_args.deinit(gpa);

    var i: usize = 4;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--preamble")) {
            if (i + 1 >= args.len) {
                std.debug.print("[metal-flatten] ERROR: --preamble requires a path\n", .{});
                return error.ReportedFailure;
            }
            i += 1;
            try preambles.append(gpa, args[i]);
        } else {
            try unit_args.append(gpa, args[i]);
        }
    }

    var deps: std.ArrayListUnmanaged([]const u8) = .empty;
    defer {
        for (deps.items) |d| gpa.free(d);
        deps.deinit(gpa);
    }

    // 1. Parse all `.unit` files.
    const parsed = try parseUnits(gpa, io, unit_args.items, &deps);

    // 2. Validate uniqueness of unit IDs, and flatten preambles + `source = flatten` units.
    var seen_ids: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_ids.deinit(gpa);
    var metal_unit_count: usize = 0;

    for (preambles.items) |p_path| {
        const base = std.fs.path.basename(p_path);
        if (!std.mem.endsWith(u8, base, ".metal") or !isZigIdent(base[0 .. base.len - ".metal".len])) {
            std.debug.print("[metal-flatten] ERROR: preamble name must be <identifier>.metal: '{s}'\n", .{p_path});
            return error.ReportedFailure;
        }
        var fl: Flattener = .{ .gpa = gpa, .io = io, .include_root = include_root, .deps = &deps };
        defer fl.deinit();
        try fl.emitFile(p_path, null, 0);
        try writeOut(io, out_dir, base, fl.out.items);
    }

    for (parsed) |*u| {
        if (u.id) |uid| {
            const gop = try seen_ids.getOrPut(gpa, uid);
            if (gop.found_existing) {
                std.debug.print("[metal-flatten] ERROR: duplicate unit id '{s}'\n", .{uid});
                return error.ReportedFailure;
            }
            metal_unit_count += 1;
            if (std.mem.eql(u8, u.source.?, "flatten")) {
                if (!std.mem.endsWith(u8, u.basename, ".metal") or !isZigIdent(u.basename[0 .. u.basename.len - ".metal".len])) {
                    std.debug.print("[metal-flatten] ERROR: flatten unit name must be <identifier>.metal: '{s}'\n", .{u.kernel_path});
                    return error.ReportedFailure;
                }
                var fl: Flattener = .{ .gpa = gpa, .io = io, .include_root = include_root, .deps = &deps };
                defer fl.deinit();
                try fl.emitFile(u.kernel_path, null, 0);
                u.is_stock_mlx = isVendoredStockMlxSource(fl.root_bytes orelse "", fl.vendor_bytes.items);
                try writeOut(io, out_dir, u.basename, fl.out.items);
            }
        }
    }

    // 3. Emit `<out_dir>/generated_units.zig`.
    var gen: std.ArrayListUnmanaged(u8) = .empty;
    defer gen.deinit(gpa);
    try gen.appendSlice(gpa, "// Generated by metal-flatten from the *.unit files of the kernel groups.\n\n");
    try gen.appendSlice(gpa, "pub const INDEXING_JIT_PREAMBLE_MSL: []const u8 = @embedFile(\"indexing_jit_preamble.metal\");\n");
    try gen.appendSlice(gpa, "pub const COMPILED_JIT_PREAMBLE_MSL: []const u8 = @embedFile(\"compiled_jit_preamble.metal\");\n\n");
    try gen.appendSlice(gpa, "pub const UnitId = enum {\n");
    for (parsed) |u| {
        const uid = u.id orelse continue;
        try gen.appendSlice(gpa, "    ");
        try gen.appendSlice(gpa, uid);
        try gen.appendSlice(gpa, ",\n");
    }
    try gen.appendSlice(gpa, "};\n\n");
    const fn_hdr = try std.fmt.allocPrint(gpa, "pub fn makeStaticUnits(comptime deps: anytype) [{d}]deps.Unit {{\n    return .{{\n", .{metal_unit_count});
    defer gpa.free(fn_hdr);
    try gen.appendSlice(gpa, fn_hdr);
    for (parsed) |u| {
        const uid = u.id orelse continue;
        try gen.appendSlice(gpa, "        .{\n");
        try gen.appendSlice(gpa, "            .id = .");
        try gen.appendSlice(gpa, uid);
        try gen.appendSlice(gpa, ",\n            .name = \"");
        try gen.appendSlice(gpa, u.basename);
        try gen.appendSlice(gpa, "\",\n");
        if (u.entries) |ent| {
            try gen.appendSlice(gpa, "            .entries = ");
            try appendDepsPrefixed(gpa, &gen, ent);
            try gen.appendSlice(gpa, ",\n");
        }
        if (u.headers) |hdr| {
            try gen.appendSlice(gpa, "            .headers = ");
            try appendDepsPrefixed(gpa, &gen, hdr);
            try gen.appendSlice(gpa, ",\n");
        }
        try gen.appendSlice(gpa, "            .source = ");
        if (std.mem.eql(u8, u.source.?, "flatten")) {
            try gen.appendSlice(gpa, "@embedFile(\"");
            try gen.appendSlice(gpa, u.basename);
            if (u.is_stock_mlx) {
                try gen.appendSlice(gpa, "\"),\n            .is_stock_mlx = true");
            } else {
                try gen.appendSlice(gpa, "\")");
            }
        } else {
            try appendDepsPrefixed(gpa, &gen, u.source.?);
        }
        try gen.appendSlice(gpa, ",\n            .modes = &.{");
        for (u.modes.items, 0..) |m, mi| {
            if (mi > 0) try gen.appendSlice(gpa, ", ");
            try gen.append(gpa, '.');
            try gen.appendSlice(gpa, m);
        }
        try gen.appendSlice(gpa, "},\n            .metal_std = .");
        try gen.appendSlice(gpa, u.metal_std.?);
        if (u.prewarm_modes.items.len > 0) {
            try gen.appendSlice(gpa, ",\n            .prewarm_modes = &.{");
            for (u.prewarm_modes.items, 0..) |pm, pmi| {
                if (pmi > 0) try gen.appendSlice(gpa, ", ");
                try gen.append(gpa, '.');
                try gen.appendSlice(gpa, pm);
            }
            try gen.appendSlice(gpa, "}");
        }
        try gen.appendSlice(gpa, ",\n        },\n");
    }
    try gen.appendSlice(gpa, "    };\n}\n");
    try writeOut(io, out_dir, "generated_units.zig", gen.items);

    // 4. Emit `<out_dir>/backends/<group>.tsv` for every group with `kernels/**` units.
    try out_dir.createDirPath(io, "backends");
    var backends_dir = try out_dir.openDir(io, "backends", .{});
    defer backends_dir.close(io);

    var g_idx: usize = 0;
    while (g_idx < parsed.len) {
        const grp = parsed[g_idx].group;
        var end = g_idx;
        while (end < parsed.len and std.mem.eql(u8, parsed[end].group, grp)) : (end += 1) {}
        if (try backendsTable(gpa, parsed[g_idx..end])) |table| {
            try writeOut(io, backends_dir, try std.fmt.allocPrint(gpa, "{s}.tsv", .{grp}), table);
        }
        g_idx = end;
    }

    // 5. Emit `<out_dir>/bf16-fptrunc-allowlist.tsv`.
    var bf16_all: std.ArrayListUnmanaged(Bf16AllowRow) = .empty;
    defer bf16_all.deinit(gpa);
    try bf16_all.append(gpa, .{
        .unit = "*_metal.metal",
        .kernel = "qs_fus__*",
        .category = "native_only",
        .ref = "-",
    });
    // Two MLX matmuls and a SwiGLU in one dispatch: MLX's own functions, with their conversions.
    try bf16_all.append(gpa, .{
        .unit = "*_metal.metal",
        .kernel = "qs_fus__mlx_q4_swiglu_nax_bf16",
        .category = "stock_converts",
        .ref = "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
    });
    try bf16_all.append(gpa, .{
        .unit = "*_metal.metal",
        .kernel = "qs_fus__mlx_q4_swiglu_qmv_bf16",
        .category = "stock_converts",
        .ref = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4",
    });
    // quickgroup-elem KGDAG gather_mm / gather_qmm_affine kernels preserve stock_converts audit coverage (#1756).
    try bf16_all.append(gpa, .{
        .unit = "*_metal.metal",
        .kernel = "qs_fus__elem_gather_mm_bf16",
        .category = "stock_converts",
        .ref = "gemv_gather_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4",
    });
    try bf16_all.append(gpa, .{
        .unit = "*_metal.metal",
        .kernel = "qs_fus__elem_gather_qmm_affine_bf16",
        .category = "stock_converts",
        .ref = "affine_gather_qmm_rhs_bfloat16_t_gs_64_b_4_hgs_0_t_1",
    });
    try bf16_all.append(gpa, .{
        .unit = "qs_mlx_*.metal",
        .kernel = "*",
        .category = "stock_converts",
        .ref = "vv_Powerbfloat16",
    });
    for (parsed) |u| {
        for (u.bf16_rows.items) |row| {
            try bf16_all.append(gpa, row);
        }
    }
    std.mem.sort(Bf16AllowRow, bf16_all.items, {}, bf16LessThan);
    var allow: std.ArrayListUnmanaged(u8) = .empty;
    defer allow.deinit(gpa);
    try allow.appendSlice(gpa, "# SPDX-License-Identifier: Apache-2.0\n");
    try allow.appendSlice(gpa, "# Generated by metal-flatten from the *.unit files of the kernel groups.\n");
    try allow.appendSlice(gpa, "unit\tkernel\tcategory\tref\n");
    for (bf16_all.items, 0..) |row, ri| {
        if (ri > 0 and std.mem.eql(u8, bf16_all.items[ri - 1].unit, row.unit) and std.mem.eql(u8, bf16_all.items[ri - 1].kernel, row.kernel)) {
            std.debug.print("[metal-flatten] ERROR: duplicate bf16_allow row '{s}' '{s}'\n", .{ row.unit, row.kernel });
            return error.ReportedFailure;
        }
        try allow.appendSlice(gpa, row.unit);
        try allow.append(gpa, '\t');
        try allow.appendSlice(gpa, row.kernel);
        try allow.append(gpa, '\t');
        try allow.appendSlice(gpa, row.category);
        try allow.append(gpa, '\t');
        try allow.appendSlice(gpa, row.ref);
        try allow.append(gpa, '\n');
    }
    try writeOut(io, out_dir, "bf16-fptrunc-allowlist.tsv", allow.items);

    // 6. Write Make depfile listing every file read.
    var depfile: std.ArrayListUnmanaged(u8) = .empty;
    defer depfile.deinit(gpa);
    try depfile.appendSlice(gpa, "generated_units.zig:");
    for (deps.items) |d| try appendDepPath(gpa, &depfile, d);
    try depfile.append(gpa, '\n');
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = depfile.items });
}
