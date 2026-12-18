// SPDX-License-Identifier: Apache-2.0
//! Area 1 PR 3 (Pattern 2, ABI facts):
//! 1. Package versions: `quickpack.yaml` owns each package's version. Walks `packages/`
//!    fail-closed (every `quickpack.yaml` must be checked or explicitly exempted with a reason,
//!    and exempt packages cannot declare a package `VERSION` constant), parsing manifests via
//!    `qsyaml` and comparing against live library exports / CLI / plugin version constants.
//! 2. Kernel language enum: `backend.KernelLanguage` owns it; translated `include/quicksilver_backend.h`
//!    (`b.addTranslateC`, no `@cImport`) must match bidirectionally (`QS_LANG_*` <-> `KernelLanguage`).

const std = @import("std");
const Ast = std.zig.Ast;
const qs = @import("quicksilver");
const qb = @import("quickbatch");
const qd = @import("quickdraft");
const qsyaml = @import("qsyaml");
const c_backend = @import("c_backend_h");

const testing = std.testing;

const VersionSource = union(enum) {
    quickbatch_live,
    quickdraft_live,
    cli_const: []const u8,
    backend_plugin: []const u8,
    exempt: struct {
        reason: []const u8,
        src_dir: ?[]const u8 = null,
    },
};

const PackageSpec = struct {
    manifest_rel: []const u8,
    source: VersionSource,
};

/// Exhaustive classification of every `packages/**/quickpack.yaml` manifest in the repository.
/// Adding a new package without classifying it here fails `abi-facts-test`.
const PACKAGE_SPECS = [_]PackageSpec{
    .{ .manifest_rel = "packages/backends/quickcuda/quickpack.yaml", .source = .{ .backend_plugin = "packages/backends/quickcuda/src/plugin.zig" } },
    .{ .manifest_rel = "packages/backends/quickhip/quickpack.yaml", .source = .{ .backend_plugin = "packages/backends/quickhip/src/plugin.zig" } },
    .{ .manifest_rel = "packages/backends/quickmetal/quickpack.yaml", .source = .{ .backend_plugin = "packages/backends/quickmetal/src/plugin.zig" } },
    .{ .manifest_rel = "packages/backends/quickrdna4/quickpack.yaml", .source = .{ .backend_plugin = "packages/backends/quickrdna4/src/plugin.zig" } },
    .{
        .manifest_rel = "packages/groups/common/quickpack.yaml",
        .source = .{ .exempt = .{ .reason = "header-only kernel group primitives; no Zig/C package semver constant" } },
    },
    .{
        .manifest_rel = "packages/groups/fusion/quickpack.yaml",
        .source = .{ .exempt = .{ .reason = "kernel group graph/codegen package; no Zig/C package semver constant", .src_dir = "packages/groups/fusion/src" } },
    },
    .{ .manifest_rel = "packages/quickbatch/quickpack.yaml", .source = .quickbatch_live },
    .{ .manifest_rel = "packages/quickdevice/quickpack.yaml", .source = .{ .cli_const = "packages/quickdevice/src/main.zig" } },
    .{ .manifest_rel = "packages/quickdraft/quickpack.yaml", .source = .quickdraft_live },
    .{
        .manifest_rel = "packages/quickengine/quickpack.yaml",
        .source = .{ .exempt = .{ .reason = "engine_abi.version is an integer ABI version (1), not a package semver constant", .src_dir = "packages/quickengine/src" } },
    },
    .{
        .manifest_rel = "packages/quickformats/quickpack.yaml",
        .source = .{ .exempt = .{ .reason = "no package semver constant in code", .src_dir = "packages/quickformats/src" } },
    },
    .{ .manifest_rel = "packages/quickpack/quickpack.yaml", .source = .{ .cli_const = "packages/quickpack/src/main.zig" } },
    .{
        .manifest_rel = "packages/quickproof/quickpack.yaml",
        .source = .{ .exempt = .{ .reason = "Lean 4 proof package; no Zig/C package semver constant" } },
    },
    .{ .manifest_rel = "packages/quickquant/quickpack.yaml", .source = .{ .cli_const = "packages/quickquant/src/main.zig" } },
    .{
        .manifest_rel = "packages/quickstream/quickpack.yaml",
        .source = .{ .exempt = .{ .reason = "no package semver constant in code", .src_dir = "packages/quickstream/src" } },
    },
};

fn isIgnoredWalkDir(name: []const u8) bool {
    return std.mem.eql(u8, name, ".git") or
        std.mem.eql(u8, name, ".zig-cache") or
        std.mem.eql(u8, name, "zig-out") or
        std.mem.eql(u8, name, ".lake");
}

fn resolveEntryKind(io: std.Io, dir: std.Io.Dir, entry: std.Io.Dir.Entry) !std.Io.File.Kind {
    if (entry.kind != .unknown) return entry.kind;
    const st = try dir.statFile(io, entry.name, .{ .follow_symlinks = false });
    return st.kind;
}

fn collectManifests(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    rel_prefix: []const u8,
    out: *std.ArrayListUnmanaged([]u8),
) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (isIgnoredWalkDir(entry.name)) continue;
        const kind = try resolveEntryKind(io, dir, entry);
        switch (kind) {
            .directory => {
                var sub = try dir.openDir(io, entry.name, .{ .iterate = true });
                defer sub.close(io);
                const next_prefix = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
                defer allocator.free(next_prefix);
                try collectManifests(allocator, io, sub, next_prefix, out);
            },
            .file => {
                if (std.ascii.eqlIgnoreCase(entry.name, "quickpack.yaml")) {
                    const rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
                    try out.append(allocator, rel);
                }
            },
            .sym_link => {
                std.debug.print("abi-facts FAIL: unexpected symlink '{s}/{s}' under packages/\n", .{ rel_prefix, entry.name });
                return error.UnexpectedSymlink;
            },
            else => {},
        }
    }
}

fn readManifestVersion(allocator: std.mem.Allocator, io: std.Io, rel_path: []const u8) ![]u8 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, rel_path, allocator, .limited(2 * 1024 * 1024));
    defer allocator.free(bytes);

    var doc = try qsyaml.parse(allocator, bytes, .{});
    defer doc.deinit();
    const root_map = switch (doc.root) {
        .map => |*m| m,
        else => return error.InvalidManifest,
    };
    const pkg_map = try root_map.getMap("package", null);
    const ver = try pkg_map.getString("version", null);
    return allocator.dupe(u8, ver);
}

const ParsedZig = struct {
    src: [:0]u8,
    tree: Ast,
};

fn parseZigSource(allocator: std.mem.Allocator, raw: []const u8) !ParsedZig {
    const src = try allocator.allocSentinel(u8, raw.len, 0);
    errdefer allocator.free(src);
    @memcpy(src, raw);
    const tree = try Ast.parse(allocator, src, .{ .mode = .zig });
    if (tree.errors.len > 0) return error.ZigParseError;
    return .{ .src = src, .tree = tree };
}

fn parseZigFile(allocator: std.mem.Allocator, io: std.Io, rel_path: []const u8) !ParsedZig {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, rel_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(raw);
    return parseZigSource(allocator, raw);
}

fn decodeStringLiteral(allocator: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]u8 {
    if (tree.nodeTag(node) != .string_literal) return null;
    return try std.zig.string_literal.parseAlloc(allocator, tree.tokenSlice(tree.nodeMainToken(node)));
}

fn extractCliVersionFromTree(allocator: std.mem.Allocator, tree: *const Ast) ![]u8 {
    var found: ?[]u8 = null;
    errdefer if (found) |v| allocator.free(v);
    for (tree.rootDecls()) |decl| {
        switch (tree.nodeTag(decl)) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(decl) orelse continue;
                const name = tree.tokenSlice(vd.ast.mut_token + 1);
                if (!std.mem.eql(u8, name, "VERSION")) continue;
                if (found != null) return error.DuplicateVersionConst;
                const init_node = vd.ast.init_node.unwrap() orelse return error.NonLiteralVersion;
                found = (try decodeStringLiteral(allocator, tree, init_node)) orelse return error.NonLiteralVersion;
            },
            else => {},
        }
    }
    return found orelse error.MissingVersionConst;
}

/// Extracts the string literal value of top-level `const VERSION = "...";` via `std.zig.Ast`.
fn extractCliVersionConst(allocator: std.mem.Allocator, io: std.Io, rel_path: []const u8) ![]u8 {
    var parsed = try parseZigFile(allocator, io, rel_path);
    defer parsed.tree.deinit(allocator);
    defer allocator.free(parsed.src);
    return extractCliVersionFromTree(allocator, &parsed.tree);
}

fn extractBackendPluginVersionFromTree(allocator: std.mem.Allocator, tree: *const Ast) ![]u8 {
    var found: ?[]u8 = null;
    errdefer if (found) |v| allocator.free(v);
    for (tree.rootDecls()) |decl| {
        switch (tree.nodeTag(decl)) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(decl) orelse continue;
                const init_node = vd.ast.init_node.unwrap() orelse continue;
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, init_node) orelse continue;
                const fn_node = call.ast.fn_expr;
                const fn_name = switch (tree.nodeTag(fn_node)) {
                    .identifier => tree.tokenSlice(tree.nodeMainToken(fn_node)),
                    .field_access => tree.tokenSlice(tree.nodeData(fn_node).node_and_token[1]),
                    else => continue,
                };
                if (!std.mem.eql(u8, fn_name, "exportZigVTable")) continue;
                if (found != null) return error.DuplicateVersionConst;
                if (call.ast.params.len < 3) return error.NonLiteralVersion;
                found = (try decodeStringLiteral(allocator, tree, call.ast.params[2])) orelse return error.NonLiteralVersion;
            },
            else => {},
        }
    }
    return found orelse error.MissingVersionConst;
}

/// Extracts the 3rd string-literal argument of `exportZigVTable(..., "<version>")` via `std.zig.Ast`.
fn extractBackendPluginVersion(allocator: std.mem.Allocator, io: std.Io, rel_path: []const u8) ![]u8 {
    var parsed = try parseZigFile(allocator, io, rel_path);
    defer parsed.tree.deinit(allocator);
    defer allocator.free(parsed.src);
    return extractBackendPluginVersionFromTree(allocator, &parsed.tree);
}

fn checkExemptTreeHasNoVersion(tree: *const Ast) ?[]const u8 {
    const tags = tree.nodes.items(.tag);
    for (tags, 0..) |tag, idx| {
        switch (tag) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(@fromBackingInt(@intCast(idx))) orelse continue;
                const name = tree.tokenSlice(vd.ast.mut_token + 1);
                if (std.mem.eql(u8, name, "VERSION") or
                    std.mem.endsWith(u8, name, "_VERSION_STR") or
                    std.mem.endsWith(u8, name, "_VERSION_STRING"))
                {
                    return name;
                }
            },
            else => {},
        }
    }
    return null;
}

/// Recursively verifies an exempt package's `src/` contains no `VERSION` / `*_VERSION_STR` / `*_VERSION_STRING` decl.
fn assertExemptHasNoPackageVersionConst(allocator: std.mem.Allocator, io: std.Io, src_dir_rel: []const u8) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, src_dir_rel, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (isIgnoredWalkDir(entry.name)) continue;
        const kind = try resolveEntryKind(io, dir, entry);
        switch (kind) {
            .directory => {
                const sub_rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ src_dir_rel, entry.name });
                defer allocator.free(sub_rel);
                try assertExemptHasNoPackageVersionConst(allocator, io, sub_rel);
            },
            .file => {
                if (!std.ascii.endsWithIgnoreCase(entry.name, ".zig")) continue;
                if (std.ascii.eqlIgnoreCase(entry.name, "tests.zig") or std.ascii.endsWithIgnoreCase(entry.name, "_test.zig")) continue;
                const rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ src_dir_rel, entry.name });
                defer allocator.free(rel);
                var parsed = try parseZigFile(allocator, io, rel);
                defer parsed.tree.deinit(allocator);
                defer allocator.free(parsed.src);
                if (checkExemptTreeHasNoVersion(&parsed.tree)) |bad_name| {
                    std.debug.print("abi-facts FAIL: exempt package file '{s}' declares '{s}'\n", .{ rel, bad_name });
                    return error.UnexpectedVersionInExemptPackage;
                }
            },
            .sym_link => {
                std.debug.print("abi-facts FAIL: unexpected symlink '{s}/{s}' in exempt package\n", .{ src_dir_rel, entry.name });
                return error.UnexpectedSymlink;
            },
            else => {},
        }
    }
}

test "Area 1 PR 3 (F02b-d, F16b-c): every package quickpack.yaml version agrees with its code version" {
    const a = testing.allocator;
    const io = testing.io;

    var pkgs_dir = try std.Io.Dir.cwd().openDir(io, "packages", .{ .iterate = true });
    defer pkgs_dir.close(io);

    var found: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (found.items) |p| a.free(p);
        found.deinit(a);
    }
    try collectManifests(a, io, pkgs_dir, "packages", &found);
    try testing.expect(found.items.len > 0);

    var seen: [PACKAGE_SPECS.len]bool = @splat(false);
    var mismatches: usize = 0;

    for (found.items) |manifest_rel| {
        var matched_idx: ?usize = null;
        for (PACKAGE_SPECS, 0..) |spec, si| {
            if (std.mem.eql(u8, spec.manifest_rel, manifest_rel)) {
                matched_idx = si;
                break;
            }
        }
        const si = matched_idx orelse {
            std.debug.print("abi-facts FAIL: unclassified package manifest '{s}' (add to PACKAGE_SPECS)\n", .{manifest_rel});
            mismatches += 1;
            continue;
        };
        seen[si] = true;

        const manifest_ver = try readManifestVersion(a, io, manifest_rel);
        defer a.free(manifest_ver);
        try testing.expect(manifest_ver.len > 0);

        switch (PACKAGE_SPECS[si].source) {
            .quickbatch_live => {
                var ver: qb.c_abi.QbVersion = undefined;
                const abi_v = qb.c_abi.qb_version(&ver);
                try testing.expectEqual(qb.c_abi.QB_ABI_VERSION, abi_v);
                const numeric_str = try std.fmt.allocPrint(a, "{d}.{d}.{d}", .{ ver.major, ver.minor, ver.patch });
                defer a.free(numeric_str);
                const exported_str = std.mem.span(qb.c_abi.qb_version_string());
                if (!std.mem.eql(u8, manifest_ver, exported_str) or !std.mem.eql(u8, manifest_ver, numeric_str)) {
                    std.debug.print(
                        "abi-facts FAIL: {s} has version '{s}', but libquickbatch exports string '{s}' and numeric '{s}'\n",
                        .{ manifest_rel, manifest_ver, exported_str, numeric_str },
                    );
                    mismatches += 1;
                }
            },
            .quickdraft_live => {
                const packed_v = qd.c_abi.qd_version();
                const maj = (packed_v >> 16) & 0xff;
                const min = (packed_v >> 8) & 0xff;
                const pat = packed_v & 0xff;
                const numeric_str = try std.fmt.allocPrint(a, "{d}.{d}.{d}", .{ maj, min, pat });
                defer a.free(numeric_str);
                const exported_str = std.mem.span(qd.c_abi.qd_version_string());
                if (!std.mem.eql(u8, manifest_ver, exported_str) or !std.mem.eql(u8, manifest_ver, numeric_str)) {
                    std.debug.print(
                        "abi-facts FAIL: {s} has version '{s}', but libquickdraft exports string '{s}' and numeric '{s}'\n",
                        .{ manifest_rel, manifest_ver, exported_str, numeric_str },
                    );
                    mismatches += 1;
                }
            },
            .cli_const => |main_rel| {
                const code_ver = try extractCliVersionConst(a, io, main_rel);
                defer a.free(code_ver);
                if (!std.mem.eql(u8, manifest_ver, code_ver)) {
                    std.debug.print(
                        "abi-facts FAIL: {s} has version '{s}', but {s} VERSION is '{s}'\n",
                        .{ manifest_rel, manifest_ver, main_rel, code_ver },
                    );
                    mismatches += 1;
                }
            },
            .backend_plugin => |plugin_rel| {
                const code_ver = try extractBackendPluginVersion(a, io, plugin_rel);
                defer a.free(code_ver);
                if (!std.mem.eql(u8, manifest_ver, code_ver)) {
                    std.debug.print(
                        "abi-facts FAIL: {s} has version '{s}', but {s} exportZigVTable version is '{s}'\n",
                        .{ manifest_rel, manifest_ver, plugin_rel, code_ver },
                    );
                    mismatches += 1;
                }
            },
            .exempt => |ex| {
                try testing.expect(ex.reason.len > 0);
                if (ex.src_dir) |sd| {
                    try assertExemptHasNoPackageVersionConst(a, io, sd);
                }
            },
        }
    }

    for (PACKAGE_SPECS, 0..) |spec, si| {
        if (!seen[si]) {
            std.debug.print("abi-facts FAIL: PACKAGE_SPECS entry '{s}' not found on disk\n", .{spec.manifest_rel});
            mismatches += 1;
        }
    }

    try testing.expectEqual(@as(usize, 0), mismatches);
}

fn cLangOrdinal(lang: qs.KernelLanguage) u32 {
    // Exhaustive switch: adding a field to `backend.KernelLanguage` fails to compile until
    // mapped to its `QS_LANG_*` constant in `include/quicksilver_backend.h`.
    return switch (lang) {
        .msl => @intCast(c_backend.QS_LANG_MSL),
        .cuda_c => @intCast(c_backend.QS_LANG_CUDA_C),
        .ptx => @intCast(c_backend.QS_LANG_PTX),
        .hip_c => @intCast(c_backend.QS_LANG_HIP_C),
        .hsaco => @intCast(c_backend.QS_LANG_HSACO),
        .metallib => @intCast(c_backend.QS_LANG_METALLIB),
    };
}

test "Area 1 PR 3 (F05): KernelLanguage matches translated include/quicksilver_backend.h QsKernelLang bidirectionally" {
    const enum_info = @typeInfo(qs.KernelLanguage).@"enum";

    // Direction 1 (Zig -> C): every `KernelLanguage` variant matches its `QS_LANG_*` ordinal.
    inline for (enum_info.field_values) |val| {
        const lang: qs.KernelLanguage = @fromBackingInt(@intCast(val));
        try testing.expectEqual(@as(u32, @intCast(val)), cLangOrdinal(lang));
    }

    // Direction 2 (C -> Zig): every `QS_LANG_*` declaration in translated `quicksilver_backend.h`
    // corresponds to an uppercase `KernelLanguage` field name, with exact 1-to-1 count.
    const prefix = "QS_LANG_";
    var c_lang_count: usize = 0;
    const c_decls: []const [:0]const u8 = @typeInfo(c_backend).@"struct".decl_names;
    const zig_names: []const [:0]const u8 = enum_info.field_names;
    for (c_decls) |decl_name| {
        if (std.mem.startsWith(u8, decl_name, prefix)) {
            c_lang_count += 1;
            const suffix = decl_name[prefix.len..];
            var found_zig = false;
            for (zig_names) |fname| {
                if (std.ascii.eqlIgnoreCase(fname, suffix)) {
                    found_zig = true;
                    break;
                }
            }
            if (!found_zig) {
                std.debug.print("abi-facts FAIL: C constant '{s}' has no matching KernelLanguage variant\n", .{decl_name});
                try testing.expect(false);
            }
        }
    }
    try testing.expectEqual(zig_names.len, c_lang_count);
}

test "Area 1 PR 3: AST version extractors and exempt guard fail closed" {
    const a = testing.allocator;

    // Missing / non-literal CLI VERSION refused.
    {
        var p = try parseZigSource(a, "pub const OTHER = \"0.1.0\";\n");
        defer p.tree.deinit(a);
        defer a.free(p.src);
        try testing.expectError(error.MissingVersionConst, extractCliVersionFromTree(a, &p.tree));
    }
    {
        var p = try parseZigSource(a, "const VERSION = other;\n");
        defer p.tree.deinit(a);
        defer a.free(p.src);
        try testing.expectError(error.NonLiteralVersion, extractCliVersionFromTree(a, &p.tree));
    }
    // Non-literal plugin version refused.
    {
        var p = try parseZigSource(a, "const vt = reg.exportZigVTable(&v, \"x\", ver_var);\n");
        defer p.tree.deinit(a);
        defer a.free(p.src);
        try testing.expectError(error.NonLiteralVersion, extractBackendPluginVersionFromTree(a, &p.tree));
    }
    // Exempt package declaring VERSION / *_VERSION_STRING (top-level or nested) refused.
    {
        var p = try parseZigSource(a, "pub const FOO_VERSION_STRING = \"0.1.0\";\n");
        defer p.tree.deinit(a);
        defer a.free(p.src);
        try testing.expectEqualStrings("FOO_VERSION_STRING", checkExemptTreeHasNoVersion(&p.tree).?);
    }
    {
        var p = try parseZigSource(a, "pub const Meta = struct { pub const VERSION = \"0.1.0\"; };\n");
        defer p.tree.deinit(a);
        defer a.free(p.src);
        try testing.expectEqualStrings("VERSION", checkExemptTreeHasNoVersion(&p.tree).?);
    }
    // Duplicate VERSION / exportZigVTable refused.
    {
        var p = try parseZigSource(a, "const VERSION = \"0.1.0\";\nconst VERSION = \"0.2.0\";\n");
        defer p.tree.deinit(a);
        defer a.free(p.src);
        try testing.expectError(error.DuplicateVersionConst, extractCliVersionFromTree(a, &p.tree));
    }
}
