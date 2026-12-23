// SPDX-License-Identifier: Apache-2.0
//! Build-time Metal include flattener and per-unit list generator (#1424).
//!
//! Two modes:
//! 1. Legacy single-group flatten mode:
//!    `metal-flatten <include_root> <out_dir> <depfile> <wrapper.metal>...`
//! 2. Unified unit-list generation mode (`--generate-units`):
//!    `metal-flatten --generate-units <include_root> <out_dir> <depfile> [--unit <repo_rel> <abs_path>]... [--src <repo_rel> <abs_path>]... [--sha <pkg_rel> <abs_path>]...`
//!    Reads every per-unit `<kernel>.unit` file and every `packages/mlx_stock_metal/**/*.sha256`
//!    sidecar in fixed sorted order and generates:
//!      - `<out_dir>/flattened/<stem>.metal` + `<out_dir>/flattened/root.zig`
//!      - `<out_dir>/metal_units_gen.zig`
//!      - `<out_dir>/backends/<group>.tsv`
//!      - `<out_dir>/bf16-fptrunc-allowlist.tsv`
//!      - `<out_dir>/MANIFEST.sha256`
//!      - Make depfile `<depfile>` listing every file read.
//!
//! Refuses (exit 1) any quoted include outside `<prefix>`, any quoted include inside a
//! preprocessor conditional, any malformed `.unit`/`.sha256` file, or duplicate IDs/names/rows.

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const unit_file = common_header.unit_file;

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

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!ok) return false;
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

fn appendCtxExpr(gpa: std.mem.Allocator, buf: *std.ArrayListUnmanaged(u8), expr: []const u8) !void {
    if (std.mem.startsWith(u8, expr, "&")) {
        try buf.appendSlice(gpa, "&ctx.");
        try buf.appendSlice(gpa, expr[1..]);
    } else {
        try buf.appendSlice(gpa, "ctx.");
        try buf.appendSlice(gpa, expr);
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

    if (args.len >= 2 and std.mem.eql(u8, args[1], "--generate-units")) {
        return runGenerateUnits(gpa, io, args[2..]);
    }
    return runLegacyFlatten(gpa, io, args);
}

fn runLegacyFlatten(gpa: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !void {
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

const UnitArg = struct {
    repo_rel: []const u8,
    abs_path: []const u8,
};

const ParsedUnitEntry = struct {
    repo_rel: []const u8,
    kernel_rel: []const u8,
    basename: []const u8,
    bytes: []u8,
    parsed: unit_file.UnitFile,
};

const Bf16EmitRow = struct {
    unit: []const u8,
    kernel: []const u8,
    category: []const u8,
    ref: []const u8,
};

const BackendsRow = struct {
    rel_in_group: []const u8,
    backends_raw: []const u8,
    primary_mode: []const u8,
};

const ShaEmitRow = struct {
    rel: []const u8,
    digest: []u8,
};

fn runGenerateUnits(gpa: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !void {
    if (args.len < 3) {
        std.debug.print(
            "usage: metal-flatten --generate-units <include_root> <out_dir> <depfile> [--unit <rel> <path>]... [--src <rel> <path>]... [--sha <rel> <path>]...\n",
            .{},
        );
        std.process.exit(2);
    }
    const include_root = args[0];
    const out_dir_path = args[1];
    const depfile_path = args[2];

    var unit_args: std.ArrayListUnmanaged(UnitArg) = .empty;
    defer unit_args.deinit(gpa);
    var src_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer src_map.deinit(gpa);
    var sha_args: std.ArrayListUnmanaged(UnitArg) = .empty;
    defer sha_args.deinit(gpa);

    var i: usize = 3;
    while (i < args.len) {
        const flag = args[i];
        if (i + 2 >= args.len) {
            std.debug.print("[metal-flatten] ERROR: flag '{s}' requires <rel> <path>\n", .{flag});
            return error.ReportedFailure;
        }
        const rel = args[i + 1];
        const path = args[i + 2];
        i += 3;
        if (std.mem.eql(u8, flag, "--unit")) {
            try unit_args.append(gpa, .{ .repo_rel = rel, .abs_path = path });
        } else if (std.mem.eql(u8, flag, "--src")) {
            try src_map.put(gpa, rel, path);
        } else if (std.mem.eql(u8, flag, "--sha")) {
            try sha_args.append(gpa, .{ .repo_rel = rel, .abs_path = path });
        } else {
            std.debug.print("[metal-flatten] ERROR: unknown flag '{s}'\n", .{flag});
            return error.ReportedFailure;
        }
    }

    // Sort all inputs lexicographically by repo-relative path for fixed deterministic output.
    std.mem.sort(UnitArg, unit_args.items, {}, struct {
        fn lt(_: void, a: UnitArg, b: UnitArg) bool {
            return std.mem.order(u8, a.repo_rel, b.repo_rel) == .lt;
        }
    }.lt);
    std.mem.sort(UnitArg, sha_args.items, {}, struct {
        fn lt(_: void, a: UnitArg, b: UnitArg) bool {
            return std.mem.order(u8, a.repo_rel, b.repo_rel) == .lt;
        }
    }.lt);

    var out_dir = try std.Io.Dir.cwd().openDir(io, out_dir_path, .{});
    defer out_dir.close(io);
    try out_dir.createDirPath(io, "flattened");
    try out_dir.createDirPath(io, "backends");
    var flat_dir = try out_dir.openDir(io, "flattened", .{});
    defer flat_dir.close(io);
    var backends_dir = try out_dir.openDir(io, "backends", .{});
    defer backends_dir.close(io);

    var deps: std.ArrayListUnmanaged([]const u8) = .empty;
    defer {
        for (deps.items) |d| gpa.free(d);
        deps.deinit(gpa);
    }

    var parsed_units: std.ArrayListUnmanaged(ParsedUnitEntry) = .empty;
    defer {
        for (parsed_units.items) |*e| {
            e.parsed.deinit(gpa);
            gpa.free(e.bytes);
        }
        parsed_units.deinit(gpa);
    }

    for (unit_args.items) |ua| {
        if (!std.mem.endsWith(u8, ua.repo_rel, ".unit")) {
            std.debug.print("[metal-flatten] ERROR: --unit path must end with .unit: '{s}'\n", .{ua.repo_rel});
            return error.ReportedFailure;
        }
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, ua.abs_path, gpa, .limited(max_file_bytes)) catch |err| {
            std.debug.print("[metal-flatten] ERROR: cannot read unit '{s}': {s}\n", .{ ua.abs_path, @errorName(err) });
            return error.ReportedFailure;
        };
        try deps.append(gpa, try gpa.dupe(u8, ua.abs_path));
        const parsed = unit_file.parse(gpa, bytes) catch |err| {
            std.debug.print("[metal-flatten] ERROR: invalid unit file '{s}': {s}\n", .{ ua.repo_rel, @errorName(err) });
            gpa.free(bytes);
            return error.ReportedFailure;
        };
        const kernel_rel = ua.repo_rel[0 .. ua.repo_rel.len - ".unit".len];
        const basename = std.fs.path.basename(kernel_rel);
        try parsed_units.append(gpa, .{
            .repo_rel = ua.repo_rel,
            .kernel_rel = kernel_rel,
            .basename = basename,
            .bytes = bytes,
            .parsed = parsed,
        });
    }

    // 1. Flatten all `source = flatten` units -> flattened/<stem>.metal + flattened/root.zig
    var flat_root_zig: std.ArrayListUnmanaged(u8) = .empty;
    defer flat_root_zig.deinit(gpa);
    try flat_root_zig.appendSlice(gpa, "// Generated by scripts/metal_flatten.zig --generate-units (#1424).\n");

    var flat_stems: std.StringHashMapUnmanaged(void) = .empty;
    defer flat_stems.deinit(gpa);

    for (parsed_units.items) |e| {
        if (!e.parsed.isFlattenSource()) continue;
        if (!std.mem.endsWith(u8, e.basename, ".metal") or !isZigIdent(e.basename[0 .. e.basename.len - ".metal".len])) {
            std.debug.print("[metal-flatten] ERROR: flatten unit must be <identifier>.metal: '{s}'\n", .{e.kernel_rel});
            return error.ReportedFailure;
        }
        const stem = e.basename[0 .. e.basename.len - ".metal".len];
        const gop = try flat_stems.getOrPut(gpa, stem);
        if (gop.found_existing) {
            std.debug.print("[metal-flatten] ERROR: duplicate flattened stem '{s}'\n", .{stem});
            return error.ReportedFailure;
        }
        const abs_src = src_map.get(e.kernel_rel) orelse {
            std.debug.print("[metal-flatten] ERROR: missing --src for flatten unit '{s}'\n", .{e.kernel_rel});
            return error.ReportedFailure;
        };
        var fl: Flattener = .{ .gpa = gpa, .io = io, .include_root = include_root, .deps = &deps };
        defer fl.deinit();
        try fl.emitFile(abs_src, null, 0);
        try writeOut(io, flat_dir, e.basename, fl.out.items);
        const decl = try std.fmt.allocPrint(gpa, "pub const {s}: []const u8 = @embedFile(\"{s}\");\n", .{ stem, e.basename });
        defer gpa.free(decl);
        try flat_root_zig.appendSlice(gpa, decl);
    }
    try writeOut(io, flat_dir, "root.zig", flat_root_zig.items);

    // 2. Generate metal_units_gen.zig (sorted by unit id for fixed deterministic order).
    var metal_entries: std.ArrayListUnmanaged(*const ParsedUnitEntry) = .empty;
    defer metal_entries.deinit(gpa);
    for (parsed_units.items) |*e| {
        if (e.parsed.isMetalUnit()) try metal_entries.append(gpa, e);
    }
    std.mem.sort(*const ParsedUnitEntry, metal_entries.items, {}, struct {
        fn lt(_: void, a: *const ParsedUnitEntry, b: *const ParsedUnitEntry) bool {
            return std.mem.order(u8, a.parsed.id.?, b.parsed.id.?) == .lt;
        }
    }.lt);

    // Check duplicate ids and duplicate basenames.
    for (metal_entries.items, 0..) |e, idx| {
        for (metal_entries.items[idx + 1 ..]) |o| {
            if (std.mem.eql(u8, e.parsed.id.?, o.parsed.id.?)) {
                std.debug.print("[metal-flatten] ERROR: duplicate unit id '{s}'\n", .{e.parsed.id.?});
                return error.ReportedFailure;
            }
            if (std.mem.eql(u8, e.basename, o.basename)) {
                std.debug.print("[metal-flatten] ERROR: duplicate Metal unit basename '{s}'\n", .{e.basename});
                return error.ReportedFailure;
            }
        }
    }

    var mu_zig: std.ArrayListUnmanaged(u8) = .empty;
    defer mu_zig.deinit(gpa);
    try mu_zig.appendSlice(gpa, "// Generated by scripts/metal_flatten.zig --generate-units (#1424). Do not edit.\n\n");
    try mu_zig.appendSlice(gpa, "pub const UnitId = enum {\n");
    for (metal_entries.items) |e| {
        const line = try std.fmt.allocPrint(gpa, "    {s},\n", .{e.parsed.id.?});
        defer gpa.free(line);
        try mu_zig.appendSlice(gpa, line);
    }
    try mu_zig.appendSlice(gpa, "};\n\n");
    const hdr_fn = try std.fmt.allocPrint(
        gpa,
        "pub fn buildStaticUnits(comptime ctx: anytype) [{d}]ctx.Unit {{\n    return [_]ctx.Unit{{\n",
        .{metal_entries.items.len},
    );
    defer gpa.free(hdr_fn);
    try mu_zig.appendSlice(gpa, hdr_fn);

    for (metal_entries.items) |e| {
        const p = e.parsed;
        try mu_zig.appendSlice(gpa, "        .{\n");
        const id_ln = try std.fmt.allocPrint(gpa, "            .id = .{s},\n", .{p.id.?});
        defer gpa.free(id_ln);
        try mu_zig.appendSlice(gpa, id_ln);
        const name_ln = try std.fmt.allocPrint(gpa, "            .name = \"{s}\",\n", .{e.basename});
        defer gpa.free(name_ln);
        try mu_zig.appendSlice(gpa, name_ln);
        if (p.entries) |ent| {
            try mu_zig.appendSlice(gpa, "            .entries = ");
            try appendCtxExpr(gpa, &mu_zig, ent);
            try mu_zig.appendSlice(gpa, ",\n");
        }
        if (p.headers) |hdr| {
            try mu_zig.appendSlice(gpa, "            .headers = ");
            try appendCtxExpr(gpa, &mu_zig, hdr);
            try mu_zig.appendSlice(gpa, ",\n");
        }
        try mu_zig.appendSlice(gpa, "            .source = ");
        if (p.isFlattenSource()) {
            const stem = e.basename[0 .. e.basename.len - ".metal".len];
            const s_ln = try std.fmt.allocPrint(gpa, "ctx.kg_flattened_msl.{s}", .{stem});
            defer gpa.free(s_ln);
            try mu_zig.appendSlice(gpa, s_ln);
        } else {
            try appendCtxExpr(gpa, &mu_zig, p.source.?);
        }
        try mu_zig.appendSlice(gpa, ",\n            .modes = &.{ ");
        for (p.modes, 0..) |m, mi| {
            if (mi > 0) try mu_zig.appendSlice(gpa, ", ");
            const m_ln = try std.fmt.allocPrint(gpa, ".{s}", .{m});
            defer gpa.free(m_ln);
            try mu_zig.appendSlice(gpa, m_ln);
        }
        try mu_zig.appendSlice(gpa, " },\n");
        const std_ln = try std.fmt.allocPrint(gpa, "            .metal_std = .{s},\n", .{p.metal_std.?});
        defer gpa.free(std_ln);
        try mu_zig.appendSlice(gpa, std_ln);
        try mu_zig.appendSlice(gpa, "        },\n");
    }
    try mu_zig.appendSlice(gpa, "    };\n}\n");
    try writeOut(io, out_dir, "metal_units_gen.zig", mu_zig.items);

    // 3. Generate backends/<group>.tsv for every group that has units under packages/groups/<group>/kernels/
    var by_group: std.StringHashMapUnmanaged(std.ArrayListUnmanaged(BackendsRow)) = .empty;
    defer {
        var it = by_group.valueIterator();
        while (it.next()) |lst| lst.deinit(gpa);
        by_group.deinit(gpa);
    }
    const groups_prefix = "packages/groups/";
    for (parsed_units.items) |e| {
        if (e.parsed.wildcard_unit != null) continue;
        if (!std.mem.startsWith(u8, e.kernel_rel, groups_prefix)) continue;
        const after = e.kernel_rel[groups_prefix.len..];
        const slash = std.mem.indexOfScalar(u8, after, '/') orelse continue;
        const group = after[0..slash];
        const rel_in_group = after[slash + 1 ..];
        if (!std.mem.startsWith(u8, rel_in_group, "kernels/")) continue;
        const gop = try by_group.getOrPut(gpa, group);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.append(gpa, .{
            .rel_in_group = rel_in_group,
            .backends_raw = e.parsed.backends_raw,
            .primary_mode = e.parsed.primary_mode.name(),
        });
    }

    var grp_it = by_group.iterator();
    while (grp_it.next()) |entry| {
        const group = entry.key_ptr.*;
        const rows = entry.value_ptr.items;
        std.mem.sort(BackendsRow, rows, {}, struct {
            fn lt(_: void, a: BackendsRow, b: BackendsRow) bool {
                return std.mem.order(u8, a.rel_in_group, b.rel_in_group) == .lt;
            }
        }.lt);
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(gpa);
        const hdr = try std.fmt.allocPrint(
            gpa,
            "# Generated by scripts/metal_flatten.zig from packages/groups/{s}/kernels/**/*.unit\n",
            .{group},
        );
        defer gpa.free(hdr);
        try buf.appendSlice(gpa, hdr);
        for (rows) |r| {
            const ln = try std.fmt.allocPrint(gpa, "{s}\t{s}\t{s}\n", .{ r.rel_in_group, r.backends_raw, r.primary_mode });
            defer gpa.free(ln);
            try buf.appendSlice(gpa, ln);
        }
        const fname = try std.fmt.allocPrint(gpa, "{s}.tsv", .{group});
        defer gpa.free(fname);
        try writeOut(io, backends_dir, fname, buf.items);
    }

    // 4. Generate bf16-fptrunc-allowlist.tsv (sorted by unit then kernel).
    var bf16_rows: std.ArrayListUnmanaged(Bf16EmitRow) = .empty;
    defer bf16_rows.deinit(gpa);
    for (parsed_units.items) |e| {
        const unit_name = e.parsed.wildcard_unit orelse e.basename;
        for (e.parsed.bf16_rows) |r| {
            try bf16_rows.append(gpa, .{
                .unit = unit_name,
                .kernel = r.kernel,
                .category = r.category,
                .ref = r.ref,
            });
        }
    }
    std.mem.sort(Bf16EmitRow, bf16_rows.items, {}, struct {
        fn lt(_: void, a: Bf16EmitRow, b: Bf16EmitRow) bool {
            const c = std.mem.order(u8, a.unit, b.unit);
            if (c != .eq) return c == .lt;
            return std.mem.order(u8, a.kernel, b.kernel) == .lt;
        }
    }.lt);

    var bf16_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer bf16_buf.deinit(gpa);
    try bf16_buf.appendSlice(gpa, "# Generated by scripts/metal_flatten.zig from packages/groups/**/*.unit (#1424).\n");
    try bf16_buf.appendSlice(gpa, "unit\tkernel\tcategory\tref\n");
    for (bf16_rows.items, 0..) |r, idx| {
        if (idx > 0) {
            const prev = bf16_rows.items[idx - 1];
            if (std.mem.eql(u8, prev.unit, r.unit) and std.mem.eql(u8, prev.kernel, r.kernel)) {
                std.debug.print("[metal-flatten] ERROR: duplicate bf16_fptrunc row ({s}, {s})\n", .{ r.unit, r.kernel });
                return error.ReportedFailure;
            }
            if (std.mem.eql(u8, prev.unit, r.unit) and (std.mem.eql(u8, prev.kernel, "*") or std.mem.eql(u8, r.kernel, "*"))) {
                std.debug.print("[metal-flatten] ERROR: unit '{s}' mixes '*' and explicit bf16_fptrunc kernel\n", .{r.unit});
                return error.ReportedFailure;
            }
        }
        const ln = try std.fmt.allocPrint(gpa, "{s}\t{s}\t{s}\t{s}\n", .{ r.unit, r.kernel, r.category, r.ref });
        defer gpa.free(ln);
        try bf16_buf.appendSlice(gpa, ln);
    }
    try writeOut(io, out_dir, "bf16-fptrunc-allowlist.tsv", bf16_buf.items);

    // 5. Generate MANIFEST.sha256 from packages/mlx_stock_metal/**/*.sha256 sidecars.
    var sha_rows: std.ArrayListUnmanaged(ShaEmitRow) = .empty;
    defer {
        for (sha_rows.items) |r| gpa.free(r.digest);
        sha_rows.deinit(gpa);
    }
    for (sha_args.items) |sa| {
        if (!std.mem.endsWith(u8, sa.repo_rel, ".sha256")) {
            std.debug.print("[metal-flatten] ERROR: --sha path must end with .sha256: '{s}'\n", .{sa.repo_rel});
            return error.ReportedFailure;
        }
        const raw = std.Io.Dir.cwd().readFileAlloc(io, sa.abs_path, gpa, .limited(4096)) catch |err| {
            std.debug.print("[metal-flatten] ERROR: cannot read sha256 sidecar '{s}': {s}\n", .{ sa.abs_path, @errorName(err) });
            return error.ReportedFailure;
        };
        defer gpa.free(raw);
        try deps.append(gpa, try gpa.dupe(u8, sa.abs_path));
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (!isLowerHex64(trimmed)) {
            std.debug.print("[metal-flatten] ERROR: malformed sha256 sidecar '{s}': '{s}'\n", .{ sa.repo_rel, trimmed });
            return error.ReportedFailure;
        }
        try sha_rows.append(gpa, .{
            .rel = sa.repo_rel[0 .. sa.repo_rel.len - ".sha256".len],
            .digest = try gpa.dupe(u8, trimmed),
        });
    }
    std.mem.sort(ShaEmitRow, sha_rows.items, {}, struct {
        fn lt(_: void, a: ShaEmitRow, b: ShaEmitRow) bool {
            return std.mem.order(u8, a.rel, b.rel) == .lt;
        }
    }.lt);

    var sha_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer sha_buf.deinit(gpa);
    try sha_buf.appendSlice(gpa, "# Generated by scripts/metal_flatten.zig from packages/mlx_stock_metal/**/*.sha256 (#1424).\n");
    for (sha_rows.items) |r| {
        const ln = try std.fmt.allocPrint(gpa, "{s}  {s}\n", .{ r.digest, r.rel });
        defer gpa.free(ln);
        try sha_buf.appendSlice(gpa, ln);
    }
    try writeOut(io, out_dir, "MANIFEST.sha256", sha_buf.items);

    // 6. Write Make depfile covering every read unit, source, header, and sha256 file.
    var depfile: std.ArrayListUnmanaged(u8) = .empty;
    defer depfile.deinit(gpa);
    try depfile.appendSlice(gpa, "metal_units_gen.zig:");
    for (deps.items) |d| try appendDepPath(gpa, &depfile, d);
    try depfile.append(gpa, '\n');
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = depfile_path, .data = depfile.items });
}
