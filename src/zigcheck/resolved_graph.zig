// SPDX-License-Identifier: Apache-2.0
//! Multi-seed relative-`@import` alias-root verifier for resolved build graphs (`MG-1`).
//!
//! Consumes a TSV manifest emitted by `scripts/build_graph_audit.zig`:
//!   CORE_ROOT\t<canonical_abs_path>
//!   NON_CORE_ROOT\t<canonical_abs_path>
//!
//! 1. Fails closed (`ZC-SCOPE` / `ZC-READ` / `ZC-PARSE`) if `CORE_ROOT` is empty or any listed
//!    file cannot be read/parsed.
//! 2. Seeds `core_closure` from EVERY `CORE_ROOT` and expands via non-test relative
//!    `@import("...zig")` edges.
//! 3. For every `NON_CORE_ROOT`, checks whether the root itself or any file reachable via
//!    relative `@import("...zig")` (including inside `test {}` blocks) intersects `core_closure`.

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const ast = @import("ast.zig");
const walk = @import("walk.zig");

const FileEdges = struct {
    non_test: std.ArrayListUnmanaged([]u8) = .empty,
    all: std.ArrayListUnmanaged([]u8) = .empty,

    fn deinit(self: *FileEdges, allocator: std.mem.Allocator) void {
        for (self.non_test.items) |p| allocator.free(p);
        self.non_test.deinit(allocator);
        for (self.all.items) |p| allocator.free(p);
        self.all.deinit(allocator);
    }
};

const ImportWalker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    tree: *const Ast,
    file_dir: []const u8,
    edges: *FileEdges,
    in_test: bool = false,
    test_stack: std.ArrayListUnmanaged(bool) = .empty,

    fn deinit(self: *ImportWalker) void {
        self.test_stack.deinit(self.allocator);
    }

    pub fn enter(self: *ImportWalker, node: Ast.Node.Index) !bool {
        const tree = self.tree;
        const tag = tree.nodeTag(node);
        const prev_in_test = self.in_test;
        try self.test_stack.append(self.allocator, prev_in_test);
        if (tag == .test_decl) {
            self.in_test = true;
            return true;
        }
        switch (tag) {
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const main_tok = tree.nodeMainToken(node);
                const bname = tree.tokenSlice(main_tok);
                if (std.mem.eql(u8, bname, "@import")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, node) orelse &.{};
                    if (params.len >= 1) {
                        const imp_node = ast.unwrapNameExpr(tree, params[0]);
                        if (try ast.decodeStringNode(self.allocator, tree, imp_node)) |imp_str| {
                            defer self.allocator.free(imp_str);
                            if (std.mem.endsWith(u8, imp_str, ".zig")) {
                                const resolved = try resolveImportTarget(self.allocator, self.io, self.file_dir, imp_str);
                                self.edges.all.append(self.allocator, resolved) catch |e| {
                                    self.allocator.free(resolved);
                                    return e;
                                };
                                if (!self.in_test) {
                                    const copy = try self.allocator.dupe(u8, resolved);
                                    errdefer self.allocator.free(copy);
                                    try self.edges.non_test.append(self.allocator, copy);
                                }
                            }
                        }
                    }
                }
            },
            else => {},
        }
        return true;
    }

    pub fn exit(self: *ImportWalker, _: Ast.Node.Index) !void {
        self.in_test = self.test_stack.pop().?;
    }
};

fn resolveImportTarget(
    allocator: std.mem.Allocator,
    io: std.Io,
    file_dir: []const u8,
    imp_str: []const u8,
) ![]u8 {
    const joined = try std.fs.path.resolve(allocator, &.{ file_dir, imp_str });
    if (std.Io.Dir.cwd().realPathFileAlloc(io, joined, allocator)) |real| {
        defer allocator.free(real);
        allocator.free(joined);
        return try allocator.dupe(u8, real);
    } else |_| {
        return joined;
    }
}

fn parseFileEdges(
    allocator: std.mem.Allocator,
    io: std.Io,
    file_path: []const u8,
    cache: *std.StringHashMapUnmanaged(FileEdges),
    report: *root.Report,
) !?*const FileEdges {
    if (cache.getPtr(file_path)) |existing| return existing;

    const raw = switch (try walk.readFileLimited(allocator, io, file_path)) {
        .ok => |b| b,
        .too_large => {
            try report.addFinding(allocator, file_path, 1, 1, "ZC-BYTES", "file exceeds 16 MiB limit", "");
            return null;
        },
        .read_err => |err| {
            const msg = try std.fmt.allocPrint(allocator, "cannot read resolved graph file: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            try report.addFinding(allocator, file_path, 1, 1, "ZC-READ", msg, "");
            return null;
        },
    };
    defer allocator.free(raw);

    if (std.mem.indexOfScalar(u8, raw, 0) != null or !std.unicode.utf8ValidateSlice(raw)) {
        try report.addFinding(allocator, file_path, 1, 1, "ZC-BYTES", "invalid UTF-8 or NUL byte in resolved graph file", "");
        return null;
    }

    const src_z = try allocator.allocSentinel(u8, raw.len, 0);
    defer allocator.free(src_z);
    @memcpy(src_z, raw);

    var tree = try Ast.parse(allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(allocator);
    if (tree.errors.len > 0) {
        const msg = if (tree.errors.len == 1)
            try std.fmt.allocPrint(allocator, "Zig parse error in resolved graph file: {s}", .{@tagName(tree.errors[0].tag)})
        else
            try std.fmt.allocPrint(allocator, "Zig parse error in resolved graph file: {s} (+ {d} more parse error(s))", .{ @tagName(tree.errors[0].tag), tree.errors.len - 1 });
        defer allocator.free(msg);
        try report.addFinding(allocator, file_path, 1, 1, "ZC-PARSE", msg, "");
        return null;
    }

    var edges: FileEdges = .{};
    errdefer edges.deinit(allocator);
    const file_dir = std.fs.path.dirname(file_path) orelse ".";
    var walker: ImportWalker = .{
        .allocator = allocator,
        .io = io,
        .tree = &tree,
        .file_dir = file_dir,
        .edges = &edges,
    };
    defer walker.deinit();
    try ast.walk(allocator, &tree, &walker, ImportWalker);

    const key = try allocator.dupe(u8, file_path);
    errdefer allocator.free(key);
    try cache.put(allocator, key, edges);
    return cache.getPtr(key).?;
}

pub fn checkManifestFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_path: []const u8,
) !root.Report {
    var report: root.Report = .{};
    errdefer report.deinit(allocator);

    const bytes = switch (try walk.readFileLimited(allocator, io, manifest_path)) {
        .ok => |b| b,
        .too_large => {
            try report.addFinding(allocator, manifest_path, 1, 1, "ZC-BYTES", "manifest exceeds 16 MiB limit", "");
            return report;
        },
        .read_err => |err| {
            const msg = try std.fmt.allocPrint(allocator, "cannot read resolved-graph manifest: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            try report.addFinding(allocator, manifest_path, 1, 1, "ZC-READ", msg, "");
            return report;
        },
    };
    defer allocator.free(bytes);

    try checkManifestBytesInto(allocator, io, manifest_path, bytes, &report);
    return report;
}

pub fn checkManifestBytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_label: []const u8,
    bytes: []const u8,
) !root.Report {
    var report: root.Report = .{};
    errdefer report.deinit(allocator);
    try checkManifestBytesInto(allocator, io, manifest_label, bytes, &report);
    return report;
}

fn checkManifestBytesInto(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_label: []const u8,
    bytes: []const u8,
    report: *root.Report,
) !void {
    var core_roots: std.ArrayListUnmanaged([]const u8) = .empty;
    defer core_roots.deinit(allocator);
    var non_core_roots: std.ArrayListUnmanaged([]const u8) = .empty;
    defer non_core_roots.deinit(allocator);

    var line_no: u32 = 0;
    var it = std.mem.splitScalar(u8, bytes, '\n');
    while (it.next()) |raw_line| {
        line_no += 1;
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse {
            try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "malformed resolved-graph manifest line (missing tab)", "");
            continue;
        };
        const kind = line[0..tab];
        const path = line[tab + 1 ..];
        if (path.len == 0) {
            try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "empty path in resolved-graph manifest", "");
            continue;
        }
        if (std.mem.eql(u8, kind, "CORE_ROOT")) {
            try core_roots.append(allocator, path);
        } else if (std.mem.eql(u8, kind, "NON_CORE_ROOT")) {
            try non_core_roots.append(allocator, path);
        } else {
            const msg = try std.fmt.allocPrint(allocator, "unknown manifest record kind '{s}'", .{kind});
            defer allocator.free(msg);
            try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", msg, "");
        }
    }

    if (core_roots.items.len == 0) {
        try report.addFinding(allocator, manifest_label, 1, 1, "ZC-SCOPE", "INCOMPLETE: resolved-graph manifest contains zero CORE_ROOT entries", "");
        return;
    }

    var edge_cache: std.StringHashMapUnmanaged(FileEdges) = .empty;
    defer {
        var cit = edge_cache.iterator();
        while (cit.next()) |entry| {
            allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(allocator);
        }
        edge_cache.deinit(allocator);
    }

    // 1. Multi-seed BFS: expand `core_closure` from EVERY `CORE_ROOT` via non-test relative imports.
    var core_closure: std.StringHashMapUnmanaged(void) = .empty;
    defer core_closure.deinit(allocator);
    var queue: std.ArrayListUnmanaged([]const u8) = .empty;
    defer queue.deinit(allocator);

    for (core_roots.items) |cr| {
        const gop = try core_closure.getOrPut(allocator, cr);
        if (!gop.found_existing) {
            try queue.append(allocator, cr);
        }
    }

    var qi: usize = 0;
    while (qi < queue.items.len) : (qi += 1) {
        const cur = queue.items[qi];
        const edges = (try parseFileEdges(allocator, io, cur, &edge_cache, report)) orelse continue;
        report.files_checked += 1;
        for (edges.non_test.items) |imp| {
            const gop = try core_closure.getOrPut(allocator, imp);
            if (!gop.found_existing) {
                try queue.append(allocator, imp);
            }
        }
    }

    // 2. Check every `NON_CORE_ROOT`: neither the root itself nor any file reachable via
    //    relative `@import("...zig")` (including `test {}` blocks) may intersect `core_closure`.
    for (non_core_roots.items) |ncr| {
        if (core_closure.contains(ncr)) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "module root '{s}' compiles a core-owned file directly outside quicksilverModules",
                .{ncr},
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, ncr, 1, 1, "MG-1", msg, "");
            continue;
        }
        var visited: std.StringHashMapUnmanaged(void) = .empty;
        defer visited.deinit(allocator);
        var tq: std.ArrayListUnmanaged([]const u8) = .empty;
        defer tq.deinit(allocator);
        try visited.put(allocator, ncr, {});
        try tq.append(allocator, ncr);

        var hit_core: ?[]const u8 = null;
        var ti: usize = 0;
        while (ti < tq.items.len and hit_core == null) : (ti += 1) {
            const cur = tq.items[ti];
            const edges = (try parseFileEdges(allocator, io, cur, &edge_cache, report)) orelse continue;
            report.files_checked += 1;
            for (edges.all.items) |imp| {
                if (core_closure.contains(imp)) {
                    hit_core = imp;
                    break;
                }
                const gop = try visited.getOrPut(allocator, imp);
                if (!gop.found_existing) {
                    try tq.append(allocator, imp);
                }
            }
        }
        if (hit_core) |core_file| {
            const msg = try std.fmt.allocPrint(
                allocator,
                "module root '{s}' bypasses MG-1 owner via relative @import of core file '{s}'",
                .{ ncr, core_file },
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, ncr, 1, 1, "MG-1", msg, "");
        }
    }
}
