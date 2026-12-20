// SPDX-License-Identifier: Apache-2.0
//! Host-independent kernel-group `quickpack.yaml` dependency-coverage and acyclicity check (#905).
//!
//! Verifies for every `packages/groups/<dir>/` directory that:
//!   1. Every group directory has a `quickpack.yaml` unless explicitly listed in
//!      `NON_PACKAGE_GROUP_DIRS` (currently `qwen4`, which is a harness/benchmark directory).
//!   2. Every cross-package Zig `@import("...")` resolves to a declared `dependencies:` entry;
//!      unknown non-local imports fail closed (`error.UnknownZigImport`).
//!   3. Every `.cpp_header = "<prefix>/..."` and non-test `"<prefix>/*.qk[h].hpp"` helper
//!      argument resolves to a declared `dependencies:` entry (or self); unknown prefixes fail
//!      closed (`error.UnknownCppHeaderPrefix`).
//!   4. Every C/C++/MSL `#include "..."` and `#include <...>` referencing `qs_kernel.h`,
//!      a relative `../` cross-group path, or another group's header by bare filename resolves
//!      to a declared `dependencies:` entry; unknown quoted includes fail closed
//!      (`error.UnknownCppInclude`).
//!   5. The `dependencies:` graph across all kernel-group manifests has no cycles.
//!   6. Every waived `(package, dep, kind, detail)` in `TRACKED_EXCEPTIONS` is still actively
//!      exercised (stale waivers fail closed with `error.StaleTrackedException`).

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");

/// Directories under `packages/groups/` that intentionally do not ship a `quickpack.yaml`.
/// Any other directory under `packages/groups/` missing `quickpack.yaml` fails closed.
pub const NON_PACKAGE_GROUP_DIRS = [_][]const u8{
    "qwen4",
};

/// Non-package Zig modules owned by a specific kernel-group package (not matching `quickgroup_<dir>`).
const OwnedAuxModule = struct {
    mod: []const u8,
    pkg: []const u8,
};

const OWNED_AUX_MODULES = [_]OwnedAuxModule{
    .{ .mod = "metal_verify_record", .pkg = "quickgroup-common" },
    .{ .mod = "nax_bf16_air_proofs", .pkg = "quickgroup-nax-bf16" },
    .{ .mod = "nax_int8_air_proofs", .pkg = "quickgroup-nax-int8" },
};

/// Explicit allowlist of synthetic `build.zig` option / generated modules that are not packages.
const BUILD_OPTION_MODULES = [_][]const u8{
    "kg_cli_test_opts",
    "kg_val_opts",
    "qwen4_build_opts",
    "qs_fusion_generated",
    "microbench_core",
};

/// Build-time generated C++ headers included by name inside a package's own host-verify tests.
const GeneratedLocalHeader = struct {
    pkg: []const u8,
    header: []const u8,
};

const GENERATED_LOCAL_HEADERS = [_]GeneratedLocalHeader{
    .{ .pkg = "quickgroup-fusion", .header = "all_matrix_headers.hpp" },
    .{ .pkg = "quickgroup-fusion", .header = "linear_rms_scale_metal.hpp" },
};

pub const RefKind = enum {
    zig_import,
    cpp_header,
    c_include,
};

pub const WaivedRef = struct {
    dep: []const u8,
    kind: RefKind,
    /// When non-null, only references with this exact `detail` are waived.
    detail: ?[]const u8 = null,
};

pub const TrackedException = struct {
    package: []const u8,
    waived: []const WaivedRef,
    issue: []const u8,
    reason: []const u8,
};

/// Single tracked exception for the existing `quickgroup-fusion` <-> `quickgroup-nax-*` cycle.
/// Scoped to the exact reference kinds (and exact air-proofs test imports) present today so any
/// new undeclared `@import("quickgroup_nax_int8")` or `@import("quickgroup_nax_bf16")` still fails.
/// Deleted in #905 Step 2 once NAX graph definitions and tests move out of `packages/groups/fusion`.
pub const TRACKED_EXCEPTIONS = [_]TrackedException{
    .{
        .package = "quickgroup-fusion",
        .waived = &.{
            .{ .dep = "quickgroup-nax-bf16", .kind = .cpp_header },
            .{ .dep = "quickgroup-nax-int8", .kind = .cpp_header },
            .{ .dep = "quickgroup-nax-bf16", .kind = .c_include },
            .{ .dep = "quickgroup-nax-int8", .kind = .c_include },
            .{ .dep = "quickgroup-nax-bf16", .kind = .zig_import, .detail = "nax_bf16_air_proofs" },
            .{ .dep = "quickgroup-nax-int8", .kind = .zig_import, .detail = "nax_int8_air_proofs" },
        },
        .issue = "#905",
        .reason = "fusion/src/graphs.zig still hosts NAX BF16/INT8 graphs and host tests while nax_* @import(quickgroup_fusion); removed by #905 Step 2 plain move",
    },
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
    owned_headers: std.ArrayListUnmanaged([]const u8) = .empty,
    refs: std.ArrayListUnmanaged(DepRef) = .empty,

    pub fn deinit(self: *PackageInfo, a: std.mem.Allocator) void {
        a.free(self.dir_name);
        a.free(self.pkg_name);
        for (self.declared_deps.items) |d| a.free(d);
        self.declared_deps.deinit(a);
        for (self.owned_headers.items) |h| a.free(h);
        self.owned_headers.deinit(a);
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

    pub fn addOwnedHeader(self: *PackageInfo, a: std.mem.Allocator, basename: []const u8) !void {
        if (self.ownsHeader(basename)) return;
        try self.owned_headers.append(a, try a.dupe(u8, basename));
    }

    pub fn ownsHeader(self: *const PackageInfo, basename: []const u8) bool {
        for (self.owned_headers.items) |h| {
            if (std.mem.eql(u8, h, basename)) return true;
        }
        return false;
    }

    pub fn addRef(
        self: *PackageInfo,
        a: std.mem.Allocator,
        target_pkg: []const u8,
        kind: RefKind,
        file: []const u8,
        detail: []const u8,
    ) !void {
        if (std.mem.eql(u8, target_pkg, self.pkg_name)) return;
        for (self.refs.items) |existing| {
            if (existing.kind == kind and
                std.mem.eql(u8, existing.target_pkg, target_pkg) and
                std.mem.eql(u8, existing.detail, detail))
            {
                return;
            }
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
    MissingGroupManifest,
    InvalidZigSource,
    UnknownZigImport,
    UnknownCppHeaderPrefix,
    UnknownCppInclude,
    MissingManifestDependency,
    CyclicManifestDependency,
    StaleTrackedException,
    OutOfMemory,
};

pub const ImportResolution = union(enum) {
    ignore,
    package: []const u8,
    unknown,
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

/// Resolve a Zig `@import("...")` target to its owning quickpack package name, `.ignore` for
/// stdlib / local `.zig` / toolchain (`quicksilver`) / explicit `BUILD_OPTION_MODULES`, or
/// `.unknown` (fail closed).
pub fn resolveZigImportPackage(
    packages: []const PackageInfo,
    mod_name: []const u8,
) ImportResolution {
    if (std.mem.eql(u8, mod_name, "std") or
        std.mem.eql(u8, mod_name, "builtin") or
        std.mem.eql(u8, mod_name, "quicksilver") or
        std.mem.endsWith(u8, mod_name, ".zig"))
    {
        return .ignore;
    }
    for (BUILD_OPTION_MODULES) |opt_mod| {
        if (std.mem.eql(u8, mod_name, opt_mod)) return .ignore;
    }
    if (std.mem.eql(u8, mod_name, "quickformats")) return .{ .package = "quickformats" };
    for (OWNED_AUX_MODULES) |aux| {
        if (std.mem.eql(u8, mod_name, aux.mod)) return .{ .package = aux.pkg };
    }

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
    if (best_pkg) |pkg_name| return .{ .package = pkg_name };
    return .unknown;
}

/// Single owner mapping a `.cpp_header = "<prefix>/..."` prefix to its owning quickpack package.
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
            switch (resolveZigImportPackage(packages, mod_name)) {
                .ignore => {},
                .package => |target_pkg| try pkg.addRef(a, target_pkg, .zig_import, rel_file, mod_name),
                .unknown => {
                    std.debug.print(
                        "[kernel-group-manifest-check] FAIL {s}: unknown @import(\"{s}\") (not a known group, package, or build-option module)\n",
                        .{ rel_file, mod_name },
                    );
                    return error.UnknownZigImport;
                },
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
            if (std.mem.indexOfScalar(u8, lit, '{') != null) continue;
            const prefix = blk: {
                if (std.mem.startsWith(u8, lit, "packages/groups/")) {
                    const rest = lit["packages/groups/".len..];
                    const next_slash = std.mem.indexOfScalar(u8, rest, '/') orelse continue;
                    break :blk rest[0..next_slash];
                }
                const slash = std.mem.indexOfScalar(u8, lit, '/') orelse continue;
                break :blk lit[0..slash];
            };
            if (std.mem.eql(u8, prefix, "kernels") or std.mem.eql(u8, prefix, "include")) continue;
            const target_pkg = resolveHeaderPrefixPackage(packages, prefix) orelse {
                std.debug.print(
                    "[kernel-group-manifest-check] FAIL {s}: unknown kernel header prefix '{s}' in '{s}'\n",
                    .{ rel_file, prefix, lit },
                );
                return error.UnknownCppHeaderPrefix;
            };
            try pkg.addRef(a, target_pkg, .cpp_header, rel_file, lit);
        }
    }
}

fn isGeneratedLocalHeader(pkg_name: []const u8, basename: []const u8) bool {
    for (GENERATED_LOCAL_HEADERS) |gh| {
        if (std.mem.eql(u8, gh.pkg, pkg_name) and std.mem.eql(u8, gh.header, basename)) return true;
    }
    return false;
}

fn findHeaderOwnerPackage(packages: []const PackageInfo, basename: []const u8) ?[]const u8 {
    for (packages) |other| {
        if (other.ownsHeader(basename)) return other.pkg_name;
    }
    return null;
}

/// Normalize a relative `#include "../..."` against `rel_file` (which sits under
/// `packages/groups/<dir>/...`) and return the owning package if it crosses into another
/// group, `pkg.pkg_name` if it stays within the same group, or `null` if it escapes to an
/// unknown location.
fn resolveRelativeInclude(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    pkg: *const PackageInfo,
    rel_file: []const u8,
    inc: []const u8,
) !?[]const u8 {
    var segs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer segs.deinit(a);

    // Seed with directory of `rel_file`.
    if (std.mem.lastIndexOfScalar(u8, rel_file, '/')) |last_slash| {
        var it = std.mem.splitScalar(u8, rel_file[0..last_slash], '/');
        while (it.next()) |s| {
            if (s.len > 0 and !std.mem.eql(u8, s, ".")) try segs.append(a, s);
        }
    }

    var it = std.mem.splitScalar(u8, inc, '/');
    while (it.next()) |s| {
        if (s.len == 0 or std.mem.eql(u8, s, ".")) continue;
        if (std.mem.eql(u8, s, "..")) {
            if (segs.items.len == 0) return null;
            _ = segs.pop();
        } else {
            try segs.append(a, s);
        }
    }

    // Match `packages/groups/<group>/...` (live repo) or `<group>/...` (unit-test fixture paths).
    var group_dir: ?[]const u8 = null;
    if (segs.items.len >= 3 and
        std.mem.eql(u8, segs.items[0], "packages") and
        std.mem.eql(u8, segs.items[1], "groups"))
    {
        group_dir = segs.items[2];
    } else if (segs.items.len >= 2 and
        !std.mem.eql(u8, segs.items[0], "packages") and
        resolveHeaderPrefixPackage(packages, segs.items[0]) != null)
    {
        group_dir = segs.items[0];
    }

    const gd = group_dir orelse return null;
    if (std.mem.eql(u8, gd, pkg.dir_name)) return pkg.pkg_name;
    return resolveHeaderPrefixPackage(packages, gd);
}

/// Scan C/C++/MSL source files for `#include "..."` and `#include <...>` outside `//` and
/// `/* ... */` comments:
/// - `qs_kernel.h` (quoted or angle-bracketed) requires `quickgroup-common`.
/// - Relative `../` includes are normalized against `rel_file` and resolved to their target group.
/// - Bare-name / local includes are checked against `pkg.owned_headers` and `GENERATED_LOCAL_HEADERS`,
///   then against other groups' `owned_headers`; unknown quoted includes fail closed.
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
        if (i >= raw_line.len) continue;

        const open_delim = raw_line[i];
        const close_delim: u8 = if (open_delim == '"') '"' else if (open_delim == '<') '>' else continue;
        const start = i + 1;
        const end = std.mem.indexOfScalarPos(u8, raw_line, start, close_delim) orelse continue;
        const inc = raw_line[start..end];
        const base = if (std.mem.lastIndexOfScalar(u8, inc, '/')) |s| inc[s + 1 ..] else inc;

        if (std.mem.eql(u8, inc, "qs_kernel.h")) {
            try pkg.addRef(a, "quickgroup-common", .c_include, rel_file, inc);
            continue;
        }

        if (open_delim == '<') {
            // Angle-bracket includes: check if any kernel group owns this header (e.g.
            // `<nax_int8_epilogues.qkh.hpp>`). Otherwise treat as a system/SDK header.
            if (findHeaderOwnerPackage(packages, base)) |owner_pkg| {
                try pkg.addRef(a, owner_pkg, .c_include, rel_file, inc);
            }
            continue;
        }

        // Quoted `#include "..."`:
        if (std.mem.startsWith(u8, inc, "../")) {
            const target_pkg = (try resolveRelativeInclude(a, packages, pkg, rel_file, inc)) orelse {
                std.debug.print(
                    "[kernel-group-manifest-check] FAIL {s}: relative #include \"{s}\" resolves outside known kernel groups\n",
                    .{ rel_file, inc },
                );
                return error.UnknownCppInclude;
            };
            try pkg.addRef(a, target_pkg, .c_include, rel_file, inc);
            continue;
        }

        if (pkg.ownsHeader(base) or isGeneratedLocalHeader(pkg.pkg_name, base)) continue;

        if (findHeaderOwnerPackage(packages, base)) |owner_pkg| {
            try pkg.addRef(a, owner_pkg, .c_include, rel_file, inc);
            continue;
        }

        std.debug.print(
            "[kernel-group-manifest-check] FAIL {s}: unknown quoted #include \"{s}\" (not owned by any kernel group or generated header list)\n",
            .{ rel_file, inc },
        );
        return error.UnknownCppInclude;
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
                    std.debug.print("[kernel-group-manifest-check] FAIL cyclic manifest dependency: ", .{});
                    var start_pos: usize = 0;
                    for (stk.items, 0..) |node_idx, pos| {
                        if (node_idx == v) {
                            start_pos = pos;
                            break;
                        }
                    }
                    for (stk.items[start_pos..]) |node_idx| {
                        std.debug.print("{s} -> ", .{pkgs[node_idx].pkg_name});
                    }
                    std.debug.print("{s}\n", .{pkgs[v].pkg_name});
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
/// kind/detail-scoped tracked exceptions (failing closed on any uncovered ref, cycle, or stale waiver).
pub fn validatePackages(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    exceptions: []const TrackedException,
) CheckError!void {
    try detectCycles(packages, a);

    // Track whether each individual `WaivedRef` was exercised.
    var used_counts: std.ArrayListUnmanaged(usize) = .empty;
    defer used_counts.deinit(a);
    var total_waivers: usize = 0;
    for (exceptions) |ex| total_waivers += ex.waived.len;
    try used_counts.appendNTimes(a, 0, total_waivers);

    for (packages) |pkg| {
        for (pkg.refs.items) |ref| {
            if (pkg.hasDeclaredDep(ref.target_pkg)) continue;

            var waived = false;
            var flat_idx: usize = 0;
            for (exceptions) |ex| {
                for (ex.waived) |w| {
                    const detail_ok = if (w.detail) |d| std.mem.eql(u8, d, ref.detail) else true;
                    if (std.mem.eql(u8, ex.package, pkg.pkg_name) and
                        std.mem.eql(u8, w.dep, ref.target_pkg) and
                        w.kind == ref.kind and
                        detail_ok)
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

    // Fail closed if any individual tracked waiver is stale (already declared or no longer referenced).
    var flat_idx: usize = 0;
    for (exceptions) |ex| {
        for (ex.waived) |w| {
            if (used_counts.items[flat_idx] == 0) {
                std.debug.print(
                    "[kernel-group-manifest-check] FAIL stale tracked exception ({s}): {s} no longer misses '{s}' ({s}) — delete the exception row\n",
                    .{ ex.issue, ex.package, w.dep, @tagName(w.kind) },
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

fn isHeaderLike(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".h") or
        std.mem.endsWith(u8, name, ".hpp") or
        std.mem.endsWith(u8, name, ".metal");
}

fn isAllowedNonPackageDir(name: []const u8) bool {
    for (NON_PACKAGE_GROUP_DIRS) |d| {
        if (std.mem.eql(u8, d, name)) return true;
    }
    return false;
}

fn collectPackageHeaders(
    a: std.mem.Allocator,
    pkg: *PackageInfo,
    dir_fd: fsopen.Fd,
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
        if (ent.kind == .directory) {
            var sub = try fsopen.openDirBeneath(a, dir_fd, ent.name);
            defer sub.close();
            try collectPackageHeaders(a, pkg, sub.fd);
        } else if (ent.kind == .file and isHeaderLike(ent.name)) {
            try pkg.addOwnedHeader(a, ent.name);
        }
    }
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

    // Pass 1: discover every `packages/groups/<dir>/quickpack.yaml` and each group's own headers.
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
                error.NotFound => {
                    if (isAllowedNonPackageDir(ent.name)) continue;
                    std.debug.print(
                        "[kernel-group-manifest-check] FAIL packages/groups/{s}: missing quickpack.yaml (not in NON_PACKAGE_GROUP_DIRS)\n",
                        .{ent.name},
                    );
                    return error.MissingGroupManifest;
                },
                else => return err,
            };
            defer a.free(yaml_bytes);
            var pkg = try parseManifestSummary(a, ent.name, yaml_bytes);
            errdefer pkg.deinit(a);
            try collectPackageHeaders(a, &pkg, gdir.fd);
            try packages.append(a, pkg);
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

test "kernel-group-manifest-check: refuses unknown imports, unwaived fusion->nax import, angle/bare/relative includes, cycles, and stale waivers" {
    const a = std.testing.allocator;

    // 1. Missing declared @import dependency fails closed.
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

    // 2. Unknown non-local @import (e.g. "quickdevice" or typo "quickgroup_typo") fails closed (F1 / M1).
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "formats", "package:\n  name: quickgroup-formats\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try std.testing.expectError(
            error.UnknownZigImport,
            scanZigSource(a, &pkgs, &pkgs[0], "formats/src/root.zig",
                \\const qd = @import("quickdevice");
            ),
        );
        try std.testing.expectError(
            error.UnknownZigImport,
            scanZigSource(a, &pkgs, &pkgs[0], "formats/src/root.zig",
                \\const typo = @import("quickgroup_typo");
            ),
        );
    }

    // 3. Missing .cpp_header dependency fails closed (direct field and helper arg), and unknown
    //    prefix fails closed on both direct field and helper arg.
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
        try std.testing.expectError(
            error.UnknownCppHeaderPrefix,
            scanZigSource(a, &pkgs, &pkgs[0], "fusion/src/graphs.zig",
                \\const x = makeGraph("ghost_group/foo.qkh.hpp");
            ),
        );
    }

    // 4. Tracked #905 exception does NOT waive `@import("quickgroup_nax_int8")` in fusion (M2).
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_bf16", "package:\n  name: quickgroup-nax-bf16\n"),
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &pkgs[2], "fusion/src/root.zig",
            \\const mutant_ni8 = @import("quickgroup_nax_int8");
        );
        try std.testing.expectError(
            error.MissingManifestDependency,
            validatePackages(a, &pkgs, &TRACKED_EXCEPTIONS),
        );
    }

    // 5. #include checks: quoted and angle-bracketed <qs_kernel.h>, bare-name cross-group header,
    //    single-level ../ cross-group path, unknown quoted header, while commented includes are ignored (M4).
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "common", "package:\n  name: quickgroup-common\n"),
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "ops", "package:\n  name: quickgroup-ops\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try pkgs[1].addOwnedHeader(a, "nax_int8_epilogues.qkh.hpp");

        // Commented includes + system headers pass.
        try scanCppIncludes(a, &pkgs, &pkgs[2], "packages/groups/ops/kernels/a.qk.hpp",
            \\/* #include "qs_kernel.h" */
            \\// #include <qs_kernel.h>
            \\#include <metal_stdlib>
        );
        try validatePackages(a, &pkgs, &.{});

        // Angle-bracketed <qs_kernel.h> fails closed.
        try scanCppIncludes(a, &pkgs, &pkgs[2], "packages/groups/ops/kernels/b.qk.hpp",
            \\#include <qs_kernel.h>
        );
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}));
    }
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "ops", "package:\n  name: quickgroup-ops\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try pkgs[0].addOwnedHeader(a, "nax_int8_epilogues.qkh.hpp");

        // Bare-name include owned by another group fails closed.
        try scanCppIncludes(a, &pkgs, &pkgs[1], "packages/groups/ops/kernels/qs_ops_copy.qk.hpp",
            \\#include "nax_int8_epilogues.qkh.hpp"
        );
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}));
    }
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "ops", "package:\n  name: quickgroup-ops\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);

        // Single-level `../nax_int8/...` relative include fails closed.
        try scanCppIncludes(a, &pkgs, &pkgs[1], "packages/groups/ops/top.cpp",
            \\#include "../nax_int8/kernels/nax_int8_epilogues.qkh.hpp"
        );
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}));

        // Unknown quoted include fails closed.
        try std.testing.expectError(
            error.UnknownCppInclude,
            scanCppIncludes(a, &pkgs, &pkgs[1], "packages/groups/ops/top.cpp",
                \\#include "mystery_unowned_header.hpp"
            ),
        );
    }

    // 6. 2-node and 3-node cycles fail closed.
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

    // 7. Stale individual waiver kind fails closed independently.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &pkgs[1], "fusion/src/graphs.zig",
            \\const x = .{ .cpp_header = "nax_int8/core.qkh.hpp" };
        );
        const partial_stale = [_]TrackedException{.{
            .package = "quickgroup-fusion",
            .waived = &.{
                .{ .dep = "quickgroup-nax-int8", .kind = .cpp_header },
                .{ .dep = "quickgroup-nax-int8", .kind = .c_include },
            },
            .issue = "#905",
            .reason = "stale c_include waiver",
        }};
        try std.testing.expectError(error.StaleTrackedException, validatePackages(a, &pkgs, &partial_stale));
    }
}
