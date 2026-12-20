// SPDX-License-Identifier: Apache-2.0
//! Host-independent kernel-group `quickpack.yaml` dependency-coverage and acyclicity check (#905).
//!
//! Verifies for every `packages/groups/*/quickpack.yaml` package that:
//!   1. Every cross-package Zig `@import("...")` resolves to a declared `dependencies:` entry.
//!   2. Every `.cpp_header = "<prefix>/..."` (and non-test `"<prefix>/*.qk[h].hpp"` helper arg)
//!      resolves to a declared `dependencies:` entry (or the package itself).
//!   3. Every C/C++/MSL `#include "qs_kernel.h"` or `#include "../../<group>/..."` resolves to a
//!      declared `dependencies:` entry (or the package itself).
//!   4. The `dependencies:` graph across all kernel-group manifests has no cycles.
//!   5. Every tracked exception row is still actively needed (stale exceptions fail closed).

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");

pub const TrackedException = struct {
    package: []const u8,
    missing_deps: []const []const u8,
    issue: []const u8,
    reason: []const u8,
};

/// Single tracked exception for the existing `quickgroup-fusion` <-> `quickgroup-nax-*` cycle.
/// Deleted in #905 Step 2 once NAX graph definitions and tests move out of `packages/groups/fusion`.
pub const TRACKED_EXCEPTIONS = [_]TrackedException{
    .{
        .package = "quickgroup-fusion",
        .missing_deps = &.{ "quickgroup-nax-bf16", "quickgroup-nax-int8" },
        .issue = "#905",
        .reason = "fusion/src/graphs.zig still hosts NAX BF16/INT8 graphs while nax_* @import(quickgroup_fusion); removed by #905 Step 2 plain move",
    },
};

pub const RefKind = enum {
    zig_import,
    cpp_header,
    c_include,
};

pub const DepRef = struct {
    target_pkg: []const u8,
    kind: RefKind,
    file: []const u8,
    detail: []const u8,
};

pub const PackageInfo = struct {
    dir_name: []const u8,
    pkg_name: []const u8,
    declared_deps: std.ArrayListUnmanaged([]const u8) = .empty,
    refs: std.ArrayListUnmanaged(DepRef) = .empty,

    pub fn deinit(self: *PackageInfo, a: std.mem.Allocator) void {
        a.free(self.dir_name);
        a.free(self.pkg_name);
        for (self.declared_deps.items) |d| a.free(d);
        self.declared_deps.deinit(a);
        for (self.refs.items) |r| {
            a.free(r.target_pkg);
            a.free(r.file);
            a.free(r.detail);
        }
        self.refs.deinit(a);
    }

    pub fn hasDeclaredDep(self: *const PackageInfo, dep_name: []const u8) bool {
        for (self.declared_deps.items) |d| {
            if (std.mem.eql(u8, d, dep_name)) return true;
        }
        return false;
    }

    pub fn addRef(self: *PackageInfo, a: std.mem.Allocator, target_pkg: []const u8, kind: RefKind, file: []const u8, detail: []const u8) !void {
        if (std.mem.eql(u8, target_pkg, self.pkg_name)) return;
        for (self.refs.items) |existing| {
            if (existing.kind == kind and std.mem.eql(u8, existing.target_pkg, target_pkg)) return;
        }
        try self.refs.append(a, .{
            .target_pkg = try a.dupe(u8, target_pkg),
            .kind = kind,
            .file = try a.dupe(u8, file),
            .detail = try a.dupe(u8, detail),
        });
    }
};

pub const CheckError = error{
    InvalidManifest,
    InvalidZigSource,
    UnknownCppHeaderPrefix,
    MissingManifestDependency,
    CyclicManifestDependency,
    StaleTrackedException,
    OutOfMemory,
};

/// Parse `package.name` and top-level `dependencies:` keys from a `quickpack.yaml` document
/// using `qsyaml` (single YAML parser owner).
pub fn parseManifestSummary(
    a: std.mem.Allocator,
    dir_name: []const u8,
    yaml_bytes: []const u8,
) !PackageInfo {
    var doc = qsyaml.parse(a, yaml_bytes, .{}) catch return error.InvalidManifest;
    defer doc.deinit();

    const root_map = switch (doc.root) {
        .map => |m| m,
        else => return error.InvalidManifest,
    };
    const pkg_node = root_map.entries.get("package") orelse return error.InvalidManifest;
    const pkg_map = switch (pkg_node) {
        .map => |m| m,
        else => return error.InvalidManifest,
    };
    const name_node = pkg_map.entries.get("name") orelse return error.InvalidManifest;
    const name_str = name_node.asString("package.name", null) catch return error.InvalidManifest;
    if (name_str.len == 0) return error.InvalidManifest;

    var info: PackageInfo = .{
        .dir_name = try a.dupe(u8, dir_name),
        .pkg_name = try a.dupe(u8, name_str),
    };
    errdefer info.deinit(a);

    if (root_map.entries.get("dependencies")) |deps_node| {
        if (!deps_node.isNull()) {
            const deps_map = switch (deps_node) {
                .map => |m| m,
                else => return error.InvalidManifest,
            };
            var it = deps_map.entries.iterator();
            while (it.next()) |entry| {
                try info.declared_deps.append(a, try a.dupe(u8, entry.key_ptr.*));
            }
        }
    }
    return info;
}

/// Resolve a Zig `@import("...")` target to its owning quickpack package name, or `null` for
/// stdlib / local `.zig` / toolchain (`quicksilver`) / synthetic build-option modules.
pub fn resolveZigImportPackage(
    packages: []const PackageInfo,
    mod_name: []const u8,
) ?[]const u8 {
    if (std.mem.eql(u8, mod_name, "std") or
        std.mem.eql(u8, mod_name, "builtin") or
        std.mem.eql(u8, mod_name, "quicksilver") or
        std.mem.endsWith(u8, mod_name, ".zig"))
    {
        return null;
    }
    if (std.mem.eql(u8, mod_name, "quickformats")) return "quickformats";
    if (std.mem.eql(u8, mod_name, "nax_bf16_air_proofs")) return "quickgroup-nax-bf16";
    if (std.mem.eql(u8, mod_name, "nax_int8_air_proofs")) return "quickgroup-nax-int8";

    // Match discovered kernel groups dynamically: `quickgroup_<dir>` or `quickgroup_<dir>_*`.
    // Prefer the longest matching `dir_name` so `nax_bf16` / `nax_int8` beat `nax`.
    var best_pkg: ?[]const u8 = null;
    var best_len: usize = 0;
    for (packages) |pkg| {
        if (!std.mem.startsWith(u8, mod_name, "quickgroup_")) continue;
        const rest = mod_name["quickgroup_".len..];
        if (std.mem.eql(u8, rest, pkg.dir_name) or
            (std.mem.startsWith(u8, rest, pkg.dir_name) and rest.len > pkg.dir_name.len and rest[pkg.dir_name.len] == '_'))
        {
            if (pkg.dir_name.len > best_len) {
                best_len = pkg.dir_name.len;
                best_pkg = pkg.pkg_name;
            }
        }
    }
    return best_pkg;
}

/// Resolve a `.cpp_header = "<prefix>/..."` prefix to its owning quickpack package name.
pub fn resolveHeaderPrefixPackage(
    packages: []const PackageInfo,
    prefix: []const u8,
) ?[]const u8 {
    if (std.mem.eql(u8, prefix, "quickformats")) return "quickformats";
    for (packages) |pkg| {
        if (std.mem.eql(u8, prefix, pkg.dir_name)) return pkg.pkg_name;
    }
    return null;
}

const TokenSpan = struct {
    start: u32,
    end: u32,
};

fn inSpans(spans: []const TokenSpan, tok: u32) bool {
    for (spans) |sp| {
        if (tok >= sp.start and tok <= sp.end) return true;
    }
    return false;
}

fn isKernelHeaderLiteral(s: []const u8) bool {
    return std.mem.endsWith(u8, s, ".qk.hpp") or std.mem.endsWith(u8, s, ".qkh.hpp");
}

/// Scan a Zig source file using `std.zig.Ast` for `@import("...")`, `.cpp_header = "..."`,
/// and non-test `"<prefix>/*.qk[h].hpp"` kernel header literals.
pub fn scanZigSource(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    pkg: *PackageInfo,
    rel_file: []const u8,
    bytes: []const u8,
) !void {
    const src_z = try a.allocSentinel(u8, bytes.len, 0);
    defer a.free(src_z);
    @memcpy(src_z, bytes);

    var tree = try std.zig.Ast.parse(a, src_z, .{ .mode = .zig });
    defer tree.deinit(a);
    if (tree.errors.len != 0) return error.InvalidZigSource;

    var test_spans: std.ArrayListUnmanaged(TokenSpan) = .empty;
    defer test_spans.deinit(a);

    const n_toks = tree.tokens.len;

    // 1. Token walk (verified valid Zig AST; lexer excludes comments) for `test { ... }` spans,
    //    `@import("...")` calls, `.cpp_header = "..."` fields, and non-test `"<prefix>/*.qk[h].hpp"`.
    {
        var ti: usize = 0;
        while (ti < n_toks) : (ti += 1) {
            const tok: u32 = @intCast(ti);
            if (tree.tokenTag(tok) != .keyword_test) continue;
            var j: usize = ti + 1;
            while (j < n_toks and tree.tokenTag(@intCast(j)) != .l_brace) : (j += 1) {}
            if (j >= n_toks) break;
            var depth: usize = 1;
            j += 1;
            while (j < n_toks and depth > 0) : (j += 1) {
                const jt = tree.tokenTag(@intCast(j));
                if (jt == .l_brace) depth += 1 else if (jt == .r_brace) depth -= 1;
            }
            const end_tok: u32 = @intCast(if (j > 0) j - 1 else ti);
            try test_spans.append(a, .{ .start = tok, .end = end_tok });
            ti = end_tok;
        }
    }

    var ti: usize = 0;
    while (ti < n_toks) : (ti += 1) {
        const tok: u32 = @intCast(ti);
        const ttag = tree.tokenTag(tok);
        if (ttag == .builtin and std.mem.eql(u8, tree.tokenSlice(tok), "@import") and
            ti + 3 < n_toks and
            tree.tokenTag(tok + 1) == .l_paren and
            tree.tokenTag(tok + 2) == .string_literal and
            (tree.tokenTag(tok + 3) == .r_paren or
                (ti + 4 < n_toks and tree.tokenTag(tok + 3) == .comma and tree.tokenTag(tok + 4) == .r_paren)))
        {
            const raw = tree.tokenSlice(tok + 2);
            const mod_name = std.zig.string_literal.parseAlloc(a, raw) catch return error.InvalidZigSource;
            defer a.free(mod_name);
            if (resolveZigImportPackage(packages, mod_name)) |target_pkg| {
                try pkg.addRef(a, target_pkg, .zig_import, rel_file, mod_name);
            }
            ti += 3;
            continue;
        }
        if (ttag == .period and ti + 3 < n_toks and
            tree.tokenTag(tok + 1) == .identifier and
            std.mem.eql(u8, tree.tokenSlice(tok + 1), "cpp_header") and
            tree.tokenTag(tok + 2) == .equal and
            tree.tokenTag(tok + 3) == .string_literal)
        {
            const raw = tree.tokenSlice(tok + 3);
            const hdr = std.zig.string_literal.parseAlloc(a, raw) catch return error.InvalidZigSource;
            defer a.free(hdr);
            const slash = std.mem.indexOfScalar(u8, hdr, '/') orelse return error.UnknownCppHeaderPrefix;
            const prefix = hdr[0..slash];
            const target_pkg = resolveHeaderPrefixPackage(packages, prefix) orelse {
                std.debug.print(
                    "[kernel-group-manifest-check] FAIL {s}: unknown .cpp_header prefix '{s}' in '{s}'\n",
                    .{ rel_file, prefix, hdr },
                );
                return error.UnknownCppHeaderPrefix;
            };
            try pkg.addRef(a, target_pkg, .cpp_header, rel_file, hdr);
            ti += 3;
            continue;
        }
        if (ttag == .string_literal and !inSpans(test_spans.items, tok)) {
            const raw = tree.tokenSlice(tok);
            const lit = std.zig.string_literal.parseAlloc(a, raw) catch continue;
            defer a.free(lit);
            if (!isKernelHeaderLiteral(lit)) continue;
            const slash = std.mem.indexOfScalar(u8, lit, '/') orelse continue;
            const prefix = lit[0..slash];
            if (std.mem.eql(u8, prefix, "kernels") or std.mem.eql(u8, prefix, "include")) continue;
            if (resolveHeaderPrefixPackage(packages, prefix)) |target_pkg| {
                try pkg.addRef(a, target_pkg, .cpp_header, rel_file, lit);
            }
        }
    }
}

/// Scan C/C++/MSL source files for `#include "qs_kernel.h"` and `#include "../../<group>/..."`
/// outside `//` and `/* ... */` comments.
pub fn scanCppIncludes(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    pkg: *PackageInfo,
    rel_file: []const u8,
    bytes: []const u8,
) !void {
    var in_block_comment = false;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        var i: usize = 0;
        while (i < raw_line.len) {
            if (in_block_comment) {
                if (i + 1 < raw_line.len and raw_line[i] == '*' and raw_line[i + 1] == '/') {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if (raw_line[i] == ' ' or raw_line[i] == '\t' or raw_line[i] == '\r') {
                i += 1;
                continue;
            }
            if (i + 1 < raw_line.len and raw_line[i] == '/' and raw_line[i + 1] == '*') {
                in_block_comment = true;
                i += 2;
                continue;
            }
            break;
        }
        if (in_block_comment or i >= raw_line.len or raw_line[i] != '#') continue;
        i += 1;
        while (i < raw_line.len and (raw_line[i] == ' ' or raw_line[i] == '\t')) : (i += 1) {}
        if (!std.mem.startsWith(u8, raw_line[i..], "include")) continue;
        i += "include".len;
        while (i < raw_line.len and (raw_line[i] == ' ' or raw_line[i] == '\t')) : (i += 1) {}
        if (i >= raw_line.len or raw_line[i] != '"') continue;
        const start = i + 1;
        const end = std.mem.indexOfScalarPos(u8, raw_line, start, '"') orelse continue;
        const inc = raw_line[start..end];
        if (std.mem.eql(u8, inc, "qs_kernel.h")) {
            try pkg.addRef(a, "quickgroup-common", .c_include, rel_file, inc);
        } else if (std.mem.startsWith(u8, inc, "../../")) {
            const after = inc["../../".len..];
            if (std.mem.indexOfScalar(u8, after, '/')) |slash| {
                const group_dir = after[0..slash];
                if (resolveHeaderPrefixPackage(packages, group_dir)) |target_pkg| {
                    try pkg.addRef(a, target_pkg, .c_include, rel_file, inc);
                }
            }
        }
    }
}

fn findPackageIndex(packages: []const PackageInfo, pkg_name: []const u8) ?usize {
    for (packages, 0..) |pkg, i| {
        if (std.mem.eql(u8, pkg.pkg_name, pkg_name)) return i;
    }
    return null;
}

fn detectCycles(packages: []const PackageInfo, a: std.mem.Allocator) CheckError!void {
    const Color = enum { unvisited, visiting, visited };
    const colors = try a.alloc(Color, packages.len);
    defer a.free(colors);
    @memset(colors, .unvisited);

    var stack: std.ArrayListUnmanaged(usize) = .empty;
    defer stack.deinit(a);

    const Dfs = struct {
        fn visit(
            pkgs: []const PackageInfo,
            cols: []Color,
            stk: *std.ArrayListUnmanaged(usize),
            alloc: std.mem.Allocator,
            u: usize,
        ) CheckError!void {
            cols[u] = .visiting;
            try stk.append(alloc, u);
            for (pkgs[u].declared_deps.items) |dep| {
                const v = findPackageIndex(pkgs, dep) orelse continue;
                if (cols[v] == .visiting) {
                    std.debug.print(
                        "[kernel-group-manifest-check] FAIL cyclic manifest dependency: {s} -> {s}\n",
                        .{ pkgs[u].pkg_name, pkgs[v].pkg_name },
                    );
                    return error.CyclicManifestDependency;
                }
                if (cols[v] == .unvisited) {
                    try visit(pkgs, cols, stk, alloc, v);
                }
            }
            _ = stk.pop();
            cols[u] = .visited;
        }
    };

    for (0..packages.len) |i| {
        if (colors[i] == .unvisited) {
            try Dfs.visit(packages, colors, &stack, a, i);
        }
    }
}

/// Validate all packages against their declared manifest dependencies, cycle freedom, and
/// tracked exceptions (failing closed on any uncovered ref, cycle, or stale exception).
pub fn validatePackages(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    exceptions: []const TrackedException,
) CheckError!void {
    try detectCycles(packages, a);

    // Track whether each (exception_idx, dep_idx) was actually exercised.
    var used_counts: std.ArrayListUnmanaged(usize) = .empty;
    defer used_counts.deinit(a);
    var total_ex_deps: usize = 0;
    for (exceptions) |ex| total_ex_deps += ex.missing_deps.len;
    try used_counts.appendNTimes(a, 0, total_ex_deps);

    for (packages) |pkg| {
        for (pkg.refs.items) |ref| {
            if (pkg.hasDeclaredDep(ref.target_pkg)) continue;

            var waived = false;
            var flat_idx: usize = 0;
            for (exceptions) |ex| {
                for (ex.missing_deps) |ex_dep| {
                    if (std.mem.eql(u8, ex.package, pkg.pkg_name) and
                        std.mem.eql(u8, ex_dep, ref.target_pkg))
                    {
                        used_counts.items[flat_idx] += 1;
                        waived = true;
                    }
                    flat_idx += 1;
                }
            }
            if (!waived) {
                std.debug.print(
                    "[kernel-group-manifest-check] FAIL {s}: missing quickpack.yaml dependency '{s}' required by {s} ({s}: {s})\n",
                    .{ pkg.pkg_name, ref.target_pkg, @tagName(ref.kind), ref.file, ref.detail },
                );
                return error.MissingManifestDependency;
            }
        }
    }

    // Fail closed if any tracked exception entry is stale (already declared or no longer referenced).
    var flat_idx: usize = 0;
    for (exceptions) |ex| {
        for (ex.missing_deps) |ex_dep| {
            if (used_counts.items[flat_idx] == 0) {
                std.debug.print(
                    "[kernel-group-manifest-check] FAIL stale tracked exception ({s}): {s} no longer misses '{s}' — delete the exception row\n",
                    .{ ex.issue, ex.package, ex_dep },
                );
                return error.StaleTrackedException;
            }
            flat_idx += 1;
        }
    }
}

fn isCppLike(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".h") or
        std.mem.endsWith(u8, name, ".hpp") or
        std.mem.endsWith(u8, name, ".metal") or
        std.mem.endsWith(u8, name, ".cpp");
}

fn scanPackageDir(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    pkg: *PackageInfo,
    dir_fd: fsopen.Fd,
    rel_prefix: []const u8,
) !void {
    var it = try fsopen.iterate(a, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (std.mem.eql(u8, ent.name, ".zig-cache") or
            std.mem.eql(u8, ent.name, "zig-out") or
            std.mem.eql(u8, ent.name, ".git"))
        {
            continue;
        }
        const rel = try std.fmt.allocPrint(a, "{s}/{s}", .{ rel_prefix, ent.name });
        defer a.free(rel);

        if (ent.kind == .directory) {
            var sub = try fsopen.openDirBeneath(a, dir_fd, ent.name);
            defer sub.close();
            try scanPackageDir(a, packages, pkg, sub.fd, rel);
        } else if (ent.kind == .file) {
            if (std.mem.endsWith(u8, ent.name, ".zig")) {
                const bytes = try fsopen.readAlloc(a, dir_fd, ent.name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
                defer a.free(bytes);
                try scanZigSource(a, packages, pkg, rel, bytes);
            } else if (isCppLike(ent.name)) {
                const bytes = try fsopen.readAlloc(a, dir_fd, ent.name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
                defer a.free(bytes);
                try scanCppIncludes(a, packages, pkg, rel, bytes);
            }
        }
    }
}

fn loadRepoKernelGroups(a: std.mem.Allocator) !std.ArrayListUnmanaged(PackageInfo) {
    var root_dir = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .project, .max_bytes = 0 });
    defer root_dir.close();
    var pkgs_dir = try fsopen.openDirBeneath(a, root_dir.fd, "packages");
    defer pkgs_dir.close();
    var groups_dir = try fsopen.openDirBeneath(a, pkgs_dir.fd, "groups");
    defer groups_dir.close();

    var packages: std.ArrayListUnmanaged(PackageInfo) = .empty;
    errdefer {
        for (packages.items) |*p| p.deinit(a);
        packages.deinit(a);
    }

    // Pass 1: discover every `packages/groups/<dir>/quickpack.yaml`.
    {
        var it = try fsopen.iterate(a, groups_dir.fd);
        defer it.deinit();
        while (try it.next()) |ent| {
            if (ent.kind != .directory) continue;
            var gdir = try fsopen.openDirBeneath(a, groups_dir.fd, ent.name);
            defer gdir.close();
            const yaml_bytes = fsopen.readAlloc(a, gdir.fd, "quickpack.yaml", .{
                .source = .project,
                .max_bytes = 1024 * 1024,
            }) catch |err| switch (err) {
                error.NotFound => continue,
                else => return err,
            };
            defer a.free(yaml_bytes);
            try packages.append(a, try parseManifestSummary(a, ent.name, yaml_bytes));
        }
    }

    // Pass 2: scan every source file in each discovered package.
    for (packages.items) |*pkg| {
        var gdir = try fsopen.openDirBeneath(a, groups_dir.fd, pkg.dir_name);
        defer gdir.close();
        const rel = try std.fmt.allocPrint(a, "packages/groups/{s}", .{pkg.dir_name});
        defer a.free(rel);
        try scanPackageDir(a, packages.items, pkg, gdir.fd, rel);
    }

    return packages;
}

test "kernel-group-manifest-check: live packages/groups manifests cover @import, .cpp_header, #include and are acyclic" {
    const a = std.testing.allocator;
    var packages = try loadRepoKernelGroups(a);
    defer {
        for (packages.items) |*p| p.deinit(a);
        packages.deinit(a);
    }

    // Fail closed if discovery stops finding the shipped kernel groups.
    try std.testing.expect(packages.items.len >= 10);

    try validatePackages(a, packages.items, &TRACKED_EXCEPTIONS);

    // Proof that the tracked #905 exception is actively required today (dropping it fails closed).
    try std.testing.expectError(
        error.MissingManifestDependency,
        validatePackages(a, packages.items, &.{}),
    );
}

test "kernel-group-manifest-check: refuses missing @import, .cpp_header, #include, cycles, unknown prefixes, and stale exceptions" {
    const a = std.testing.allocator;

    // 1. Missing @import dependency fails closed.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "common", "package:\n  name: quickgroup-common\n"),
            try parseManifestSummary(a, "formats", "package:\n  name: quickgroup-formats\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &pkgs[1], "formats/src/root.zig",
            \\const c = @import("quickgroup_common");
            \\const qf = @import("quickformats");
        );
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}));
    }

    // 2. Missing .cpp_header dependency fails closed (direct field and helper arg).
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &pkgs[1], "fusion/src/graphs.zig",
            \\const x = .{ .cpp_header = "nax_int8/core.qkh.hpp" };
        );
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}));
    }
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_bf16", "package:\n  name: quickgroup-nax-bf16\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &pkgs[1], "fusion/src/graphs.zig",
            \\const x = makeGraph("nax_bf16/core.qkh.hpp");
        );
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}));
    }

    // 3. Unknown .cpp_header prefix fails closed.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try std.testing.expectError(
            error.UnknownCppHeaderPrefix,
            scanZigSource(a, &pkgs, &pkgs[0], "fusion/src/graphs.zig",
                \\const x = .{ .cpp_header = "ghost_group/foo.qkh.hpp" };
            ),
        );
    }

    // 4. Missing #include "qs_kernel.h" fails closed, while commented #include is ignored.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "common", "package:\n  name: quickgroup-common\n"),
            try parseManifestSummary(a, "formats", "package:\n  name: quickgroup-formats\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanCppIncludes(a, &pkgs, &pkgs[1], "formats/kernels/a.qk.hpp",
            \\/* #include "qs_kernel.h" */
            \\// #include "qs_kernel.h"
        );
        try validatePackages(a, &pkgs, &.{});
        try scanCppIncludes(a, &pkgs, &pkgs[1], "formats/kernels/b.qk.hpp",
            \\#include "qs_kernel.h"
        );
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}));
    }

    // 5. 2-node and 3-node cycles fail closed.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\ndependencies:\n  quickgroup-nax-int8:\n    version: \"^0.1.0\"\n"),
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\ndependencies:\n  quickgroup-fusion:\n    version: \"^0.1.0\"\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try std.testing.expectError(error.CyclicManifestDependency, validatePackages(a, &pkgs, &.{}));
    }
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "a", "package:\n  name: quickgroup-a\ndependencies:\n  quickgroup-b:\n    version: \"^0.1.0\"\n"),
            try parseManifestSummary(a, "b", "package:\n  name: quickgroup-b\ndependencies:\n  quickgroup-c:\n    version: \"^0.1.0\"\n"),
            try parseManifestSummary(a, "c", "package:\n  name: quickgroup-c\ndependencies:\n  quickgroup-a:\n    version: \"^0.1.0\"\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try std.testing.expectError(error.CyclicManifestDependency, validatePackages(a, &pkgs, &.{}));
    }

    // 6. Stale tracked exception fails closed once the missing dep is resolved.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        const stale = [_]TrackedException{.{
            .package = "quickgroup-fusion",
            .missing_deps = &.{"quickgroup-nax-int8"},
            .issue = "#905",
            .reason = "stale",
        }};
        try std.testing.expectError(error.StaleTrackedException, validatePackages(a, &pkgs, &stale));
    }
}
