// SPDX-License-Identifier: Apache-2.0
//! Package version and backend C ABI enum parity tests:
//! 1. Package versions: `quickpack.yaml` owns each package's version. Walks every
//!    package root of `tools/zigcheck/roots.tsv` fail-closed (every `quickpack.yaml` must be classified with a live export, an imported
//!    `version.zig` constant, or an explicit exemption reason), parses every manifest via
//!    `qsyaml`, and compares against live library exports and imported package version modules.
//! 2. Kernel language enum: `backend.KernelLanguage` owns it; translated
//!    `packages/quicksilver-core/include/quicksilver_backend.h` (`b.addTranslateC`, no `@cImport`) must match
//!    bidirectionally (`QS_LANG_*` <-> `KernelLanguage`).

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const c_abi = @import("c_abi");
const qb = @import("quickbatch");
const qdev = @import("quickdevice");
const qd = @import("quickdraft");
const qe = @import("quickengine");
const qst = @import("quickstream");
const kg_llm = @import("quickgroup_llm");
const qsyaml = @import("qsyaml");
const repo_roots = @import("repo_roots");
const c_backend = @import("c_backend_h");
const c_ext = @import("c_ext_h");
const c_umbrella = @import("c_umbrella_h");
const c_qb = @import("c_quickbatch_h");
const c_qdev = @import("c_quickdevice_h");
const c_qd = @import("c_quickdraft_h");
const c_qe = @import("c_quickengine_h");

const quickquant_version = @import("quickquant_version");
const quickpack_version = @import("quickpack_version");
const quickdevice_version = @import("quickdevice_version");
const quickcuda_version = @import("quickcuda_version");
const quickhip_version = @import("quickhip_version");
const quickmetal_version = @import("quickmetal_version");
const quickrdna4_version = @import("quickrdna4_version");

const VersionSource = union(enum) {
    quickbatch_live,
    quickdraft_live,
    version_module: struct {
        label: []const u8,
        version: []const u8,
    },
    exempt: []const u8,
};

const PackageSpec = struct {
    manifest_rel: []const u8,
    source: VersionSource,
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
                // Exact manifest filename matching `packages/quickpack/src/manifest.zig` (`MANIFEST_FILE`).
                if (std.mem.eql(u8, entry.name, "quickpack.yaml")) {
                    try out.ensureUnusedCapacity(allocator, 1);
                    const rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
                    out.appendAssumeCapacity(rel);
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
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, rel_path, allocator, .limited(2 * 1024 * 1024)) catch |err| {
        std.debug.print("abi-facts FAIL: failed reading '{s}': {s}\n", .{ rel_path, @errorName(err) });
        return err;
    };
    defer allocator.free(bytes);

    var doc = qsyaml.parse(allocator, bytes, .{}) catch |err| {
        std.debug.print("abi-facts FAIL: invalid YAML in '{s}': {s}\n", .{ rel_path, @errorName(err) });
        return err;
    };
    defer doc.deinit();

    const root_map = switch (doc.root) {
        .map => |*m| m,
        else => {
            std.debug.print("abi-facts FAIL: '{s}' root must be a YAML mapping\n", .{rel_path});
            return error.InvalidManifest;
        },
    };
    const pkg_map = root_map.getMap("package", null) catch |err| {
        std.debug.print("abi-facts FAIL: '{s}' missing 'package' mapping: {s}\n", .{ rel_path, @errorName(err) });
        return err;
    };
    const ver = pkg_map.getString("version", null) catch |err| {
        std.debug.print("abi-facts FAIL: '{s}' missing or non-string 'package.version': {s}\n", .{ rel_path, @errorName(err) });
        return err;
    };
    if (ver.len == 0) {
        std.debug.print("abi-facts FAIL: '{s}' has empty 'package.version'\n", .{rel_path});
        return error.EmptyManifestVersion;
    }
    return allocator.dupe(u8, ver);
}

test "package versions agree with quickpack.yaml" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Exhaustive classification of every `packages/**/quickpack.yaml` manifest in the repository.
    // Adding a new package without classifying it here fails `abi-facts-test`.
    const PACKAGE_SPECS = [_]PackageSpec{
        .{
            .manifest_rel = "packages/backends/quickcuda/quickpack.yaml",
            .source = .{ .version_module = .{ .label = "quickcuda", .version = quickcuda_version.VERSION } },
        },
        .{
            .manifest_rel = "packages/backends/quickhip/quickpack.yaml",
            .source = .{ .version_module = .{ .label = "quickhip", .version = quickhip_version.VERSION } },
        },
        .{
            .manifest_rel = "packages/backends/quickmetal/quickpack.yaml",
            .source = .{ .version_module = .{ .label = "quickmetal", .version = quickmetal_version.VERSION } },
        },
        .{
            .manifest_rel = "packages/backends/quickrdna4/quickpack.yaml",
            .source = .{ .version_module = .{ .label = "quickrdna4", .version = quickrdna4_version.VERSION } },
        },
        .{
            .manifest_rel = "packages/quickgroup-catalog/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickgroup-common/quickpack.yaml",
            .source = .{ .exempt = "header-only kernel group primitives; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-elem/quickpack.yaml",
            .source = .{ .exempt = "Metal elementwise kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-formats/quickpack.yaml",
            .source = .{ .exempt = "portable quickformats kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-fusion/quickpack.yaml",
            .source = .{ .exempt = "kernel group graph/codegen package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-gather/quickpack.yaml",
            .source = .{ .exempt = "Metal gather kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-llm/quickpack.yaml",
            .source = .{ .exempt = "portable qs.llm kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-nax-bf16/quickpack.yaml",
            .source = .{ .exempt = "composable Apple10 BF16 NAX kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-nax-int8/quickpack.yaml",
            .source = .{ .exempt = "composable Apple10 INT8 NAX kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-ops/quickpack.yaml",
            .source = .{ .exempt = "foundation ops kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-nax/quickpack.yaml",
            .source = .{ .exempt = "Metal 4.0 NAX kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/mlx_stock_metal/quickpack.yaml",
            .source = .{ .exempt = "verbatim Stock MLX 0.33.0 Metal preamble package pinned by MANIFEST.sha256; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/op_contract/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/qs_nonfinite/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quicktok/quickpack.yaml",
            .source = .{ .exempt = "pure-Zig tokenizer/template host package declaring pinned mlx_serve_text vendor adapter; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-rdna-sampling/quickpack.yaml",
            .source = .{ .exempt = "native AMD RDNA assembly sampling kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-rdna-attn/quickpack.yaml",
            .source = .{ .exempt = "native AMD RDNA assembly attention kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-rdna-drafter/quickpack.yaml",
            .source = .{ .exempt = "native AMD RDNA assembly DFlash-2 drafter kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-rdna-recurrent/quickpack.yaml",
            .source = .{ .exempt = "native AMD RDNA assembly recurrent kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-rdna-matmul/quickpack.yaml",
            .source = .{ .exempt = "native AMD RDNA assembly matmul kernel group package; no Zig/C package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickgroup-rdna-moe/quickpack.yaml",
            .source = .{ .exempt = "native AMD RDNA assembly MoE kernel group package; no Zig/C package semver constant" },
        },
        .{ .manifest_rel = "packages/quickbatch/quickpack.yaml", .source = .quickbatch_live },
        .{
            .manifest_rel = "packages/quickdevice/quickpack.yaml",
            .source = .{ .version_module = .{ .label = "quickdevice", .version = quickdevice_version.VERSION } },
        },
        .{ .manifest_rel = "packages/fsopen/quickpack.yaml", .source = .{ .exempt = "no package semver constant in code" } },
        .{ .manifest_rel = "packages/qsenv/quickpack.yaml", .source = .{ .exempt = "no package semver constant in code" } },
        .{ .manifest_rel = "packages/qsgate/quickpack.yaml", .source = .{ .exempt = "no package semver constant in code" } },
        .{ .manifest_rel = "packages/qslifecycle/quickpack.yaml", .source = .{ .exempt = "no package semver constant in code" } },
        .{ .manifest_rel = "packages/qsyaml/quickpack.yaml", .source = .{ .exempt = "no package semver constant in code" } },
        .{ .manifest_rel = "packages/quickcache/quickpack.yaml", .source = .{ .exempt = "no package semver constant in code" } },
        .{ .manifest_rel = "packages/quickplan/quickpack.yaml", .source = .{ .exempt = "no package semver constant in code" } },
        .{ .manifest_rel = "packages/quickdraft/quickpack.yaml", .source = .quickdraft_live },
        .{
            .manifest_rel = "packages/quickengine/quickpack.yaml",
            .source = .{ .exempt = "engine_abi.version is an integer ABI version (1), not a package semver constant" },
        },
        .{
            .manifest_rel = "packages/quickformats/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickgroup-llm-host/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickgroup-nax-bf16-host/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickgroup-nax-int8-host/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickgroup-ops-host/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickllm/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickmlx/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickpack/quickpack.yaml",
            .source = .{ .version_module = .{ .label = "quickpack", .version = quickpack_version.VERSION } },
        },
        .{
            .manifest_rel = "packages/quickquant/quickpack.yaml",
            .source = .{ .version_module = .{ .label = "quickquant", .version = quickquant_version.VERSION } },
        },
        .{
            .manifest_rel = "packages/quickserve/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quicksilver-core/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickstream/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickterm/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
        .{
            .manifest_rel = "packages/quickweights/quickpack.yaml",
            .source = .{ .exempt = "no package semver constant in code" },
        },
    };

    var found: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (found.items) |p| a.free(p);
        found.deinit(a);
    }
    for (repo_roots.package_roots) |r| {
        var pkgs_dir = try std.Io.Dir.cwd().openDir(io, r, .{ .iterate = true });
        defer pkgs_dir.close(io);
        try collectManifests(a, io, pkgs_dir, r, &found);
    }
    try std.testing.expect(found.items.len > 0);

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

        switch (PACKAGE_SPECS[si].source) {
            .quickbatch_live => {
                var ver: qb.c_abi.QbVersion = undefined;
                const abi_v = qb.c_abi.qb_version(&ver);
                try std.testing.expectEqual(qb.c_abi.QB_ABI_VERSION, abi_v);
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
            .version_module => |vm| {
                if (!std.mem.eql(u8, manifest_ver, vm.version)) {
                    std.debug.print(
                        "abi-facts FAIL: {s} has version '{s}', but {s} VERSION is '{s}'\n",
                        .{ manifest_rel, manifest_ver, vm.label, vm.version },
                    );
                    mismatches += 1;
                }
            },
            .exempt => |reason| {
                try std.testing.expect(reason.len > 0);
            },
        }
    }

    for (PACKAGE_SPECS, 0..) |spec, si| {
        if (!seen[si]) {
            std.debug.print("abi-facts FAIL: PACKAGE_SPECS entry '{s}' not found on disk\n", .{spec.manifest_rel});
            mismatches += 1;
        }
    }

    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

fn cLangOrdinal(lang: qs.KernelLanguage) u32 {
    // Exhaustive switch: adding a field to `backend.KernelLanguage` fails to compile until
    // mapped to its `QS_LANG_*` constant in `packages/quicksilver-core/include/quicksilver_backend.h`.
    return switch (lang) {
        .msl => @intCast(c_backend.QS_LANG_MSL),
        .cuda_c => @intCast(c_backend.QS_LANG_CUDA_C),
        .ptx => @intCast(c_backend.QS_LANG_PTX),
        .hip_c => @intCast(c_backend.QS_LANG_HIP_C),
        .hsaco => @intCast(c_backend.QS_LANG_HSACO),
        .metallib => @intCast(c_backend.QS_LANG_METALLIB),
        .cubin => @intCast(c_backend.QS_LANG_CUBIN),
    };
}

test "KernelLanguage matches translated packages/quicksilver-core/include/quicksilver_backend.h QsKernelLang bidirectionally" {
    const enum_info = @typeInfo(qs.KernelLanguage).@"enum";

    // Direction 1 (Zig -> C): every `KernelLanguage` variant matches its `QS_LANG_*` ordinal.
    inline for (enum_info.field_values) |val| {
        const lang: qs.KernelLanguage = @fromBackingInt(@intCast(val));
        try std.testing.expectEqual(@as(u32, @intCast(val)), cLangOrdinal(lang));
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
                try std.testing.expect(false);
            }
        }
    }
    try std.testing.expectEqual(zig_names.len, c_lang_count);
}

fn checkSameCFnSig(comptime ZFn: type, comptime CFn: type) ?[]const u8 {
    const zf = @typeInfo(ZFn).@"fn";
    const cf = @typeInfo(CFn).@"fn";
    if (!std.meta.eql(zf.attrs.@"callconv", cf.attrs.@"callconv")) return "calling convention mismatch";
    if (zf.attrs.varargs != cf.attrs.varargs) return "varargs mismatch";
    if (zf.param_types.len != cf.param_types.len) return "param count mismatch";
    if (checkCompatibleCAbiType(zf.return_type.?, cf.return_type.?)) |r| return r;
    inline for (zf.param_types, cf.param_types) |zp, cp| {
        if (checkCompatibleCAbiType(zp.?, cp.?)) |r| return r;
    }
    return null;
}

/// Stricter C-ABI type compatibility check (§8.1):
/// - Matching primitive classes (`void`, `int` bits+signedness, `float` bits, `array` len+elem, `opaque`).
/// - Matching optionality/nullability on both sides (`?*T`, `?[*]T`, `?[*:0]T`, and C `[*c]T` are nullable;
///   non-optional `*T` / `[*]T` are non-nullable).
/// - Pointer pairs always compare `is_const`, `is_allowzero` (when neither side is `[*c]`),
///   `sentinel` (exact on non-`[*c]` pairs; against `[*c]`, only `null` or `0` on `u8` is accepted),
///   and recurse on the pointee (including `opaque`, `int`, `pointer`, `optional`, `array`, `struct`, `fn`).
fn checkCompatibleCAbiType(comptime Z: type, comptime C: type) ?[]const u8 {
    const zi = @typeInfo(Z);
    const ci = @typeInfo(C);
    if (zi == .void and ci == .void) return null;
    if (zi == .@"opaque" and ci == .@"opaque") return null;
    if (zi == .int and ci == .int) {
        if (zi.int.bits != ci.int.bits or zi.int.signedness != ci.int.signedness) {
            return "int width or signedness mismatch";
        }
        return null;
    }
    if (zi == .float and ci == .float) {
        if (zi.float.bits != ci.float.bits) return "float width mismatch";
        return null;
    }
    if (zi == .array and ci == .array) {
        if (zi.array.len != ci.array.len) return "array length mismatch";
        return checkCompatibleCAbiType(zi.array.child, ci.array.child);
    }
    if (zi == .@"fn" and ci == .@"fn") {
        return checkSameCFnSig(Z, C);
    }
    if (zi == .@"struct" and ci == .@"struct") {
        if (@sizeOf(Z) != @sizeOf(C) or @alignOf(Z) != @alignOf(C)) return "struct size/align mismatch";
        const z_fields = zi.@"struct".field_names;
        const c_fields = ci.@"struct".field_names;
        if (z_fields.len != c_fields.len) return "struct field count mismatch";
        inline for (z_fields, c_fields) |zf, cf| {
            if (!std.mem.eql(u8, zf, cf)) return "struct field name mismatch";
        }
        return null;
    }

    const z_is_nullable = (zi == .optional) or (zi == .pointer and zi.pointer.size == .c);
    const c_is_nullable = (ci == .optional) or (ci == .pointer and ci.pointer.size == .c);

    const zp = switch (zi) {
        .pointer => |p| p,
        .optional => |o| switch (@typeInfo(o.child)) {
            .pointer => |p| p,
            else => return "unexpected non-pointer optional on Zig side",
        },
        else => return "type class mismatch",
    };
    const cp = switch (ci) {
        .pointer => |p| p,
        .optional => |o| switch (@typeInfo(o.child)) {
            .pointer => |p| p,
            else => return "unexpected non-pointer optional on C side",
        },
        else => return "pointer class mismatch",
    };

    if (z_is_nullable != c_is_nullable) return "pointer optionality mismatch";
    if (zp.attrs.@"const" != cp.attrs.@"const") return "pointer constness mismatch";

    const either_c_ptr = (zp.size == .c) or (cp.size == .c);
    if (!either_c_ptr) {
        if (zp.attrs.@"allowzero" != cp.attrs.@"allowzero") return "pointer allowzero mismatch";
        if (zp.sentinel_ptr != cp.sentinel_ptr) {
            const zs = zp.sentinel();
            const cs = cp.sentinel();
            if (zs == null or cs == null or !std.meta.eql(zs.?, cs.?)) {
                return "pointer sentinel mismatch";
            }
        }
    } else {
        // C pointers (`[*c]T`) cannot carry a sentinel in C syntax; accept either no sentinel
        // or a NUL (`0`) sentinel on `u8` (C `const char*` / `char*` strings).
        const non_c = if (zp.size == .c) cp else zp;
        if (non_c.sentinel_ptr != null) {
            if (non_c.child != u8 or non_c.sentinel().? != 0) {
                return "unsupported sentinel against C pointer";
            }
        }
    }

    return checkCompatibleCAbiType(zp.child, cp.child);
}

fn comptimeAssertCompatibleCAbiType(comptime Z: type, comptime C: type, comptime context: []const u8) void {
    if (comptime checkCompatibleCAbiType(Z, C)) |reason| {
        @compileError("C ABI mismatch at " ++ context ++ " (" ++ @typeName(Z) ++ " vs " ++ @typeName(C) ++ "): " ++ reason);
    }
    // For struct pointees, also run the full field-by-field layout assertion.
    const zi = @typeInfo(Z);
    const ci = @typeInfo(C);
    const zp_opt: ?std.builtin.Type.Pointer = switch (zi) {
        .pointer => |p| p,
        .optional => |o| switch (@typeInfo(o.child)) {
            .pointer => |p| p,
            else => null,
        },
        else => null,
    };
    const cp_opt: ?std.builtin.Type.Pointer = switch (ci) {
        .pointer => |p| p,
        .optional => |o| switch (@typeInfo(o.child)) {
            .pointer => |p| p,
            else => null,
        },
        else => null,
    };
    if (zp_opt) |zp| if (cp_opt) |cp| {
        if (@typeInfo(zp.child) == .@"struct" and @typeInfo(cp.child) == .@"struct") {
            qs.backend.metal.comptimeAssertSameLayout(zp.child, cp.child);
        }
    };
}

fn comptimeAssertSameVTableSignatures(comptime ZVt: type, comptime CVt: type) void {
    const z_info = @typeInfo(ZVt).@"struct";
    const c_info = @typeInfo(CVt).@"struct";
    if (z_info.field_names.len != c_info.field_names.len) @compileError("QsBackendVTable field count mismatch");
    inline for (z_info.field_names, z_info.field_types, c_info.field_names, c_info.field_types) |zf_name, zf_type, cf_name, cf_type| {
        if (!std.mem.eql(u8, zf_name, cf_name)) @compileError("QsBackendVTable field name mismatch: " ++ zf_name);
        comptimeAssertCompatibleCAbiType(zf_type, cf_type, "QsBackendVTable." ++ zf_name);
    }
}

fn expectEnumCDeclSweepIn(
    comptime CMod: type,
    comptime E: type,
    comptime prefix: []const u8,
    comptime exclude_prefixes: []const []const u8,
    comptime cOrdinal: fn (E) i64,
) !void {
    const enum_info = @typeInfo(E).@"enum";
    const c_decls: []const [:0]const u8 = @typeInfo(CMod).@"struct".decl_names;
    const zig_names: []const [:0]const u8 = enum_info.field_names;

    // Direction 1 (Zig -> C): every Zig variant matches its literal `CMod.*` ordinal.
    inline for (enum_info.field_values) |fval| {
        const variant: E = @fromBackingInt(@intCast(fval));
        try std.testing.expectEqual(@as(i64, @intCast(fval)), cOrdinal(variant));
    }

    // Direction 2 (C -> Zig): every C declaration under `prefix` (outside excluded sub-prefixes)
    // maps to a Zig variant, with exact 1-to-1 count.
    var c_count: usize = 0;
    outer: for (c_decls) |decl_name| {
        if (!std.mem.startsWith(u8, decl_name, prefix)) continue;
        for (exclude_prefixes) |ex| {
            if (std.mem.startsWith(u8, decl_name, ex)) continue :outer;
        }
        c_count += 1;
        const suffix = decl_name[prefix.len..];
        var found_zig = false;
        for (zig_names) |fname| {
            const norm = std.mem.trimEnd(u8, fname, "_");
            if (std.ascii.eqlIgnoreCase(norm, suffix)) {
                found_zig = true;
                break;
            }
        }
        if (!found_zig) {
            std.debug.print("abi-facts FAIL: C constant '{s}' has no matching {s} variant\n", .{ decl_name, @typeName(E) });
            try std.testing.expect(false);
        }
    }
    try std.testing.expectEqual(zig_names.len, c_count);
}

fn expectEnumCDeclSweep(
    comptime E: type,
    comptime prefix: []const u8,
    comptime exclude_prefixes: []const []const u8,
    comptime cOrdinal: fn (E) i64,
) !void {
    return expectEnumCDeclSweepIn(c_backend, E, prefix, exclude_prefixes, cOrdinal);
}

const NamedCConstant = struct {
    suffix: []const u8,
    host_val: i64,
    c_val: i64,
};

fn expectNamedCConstantsMatchPrefixIn(
    comptime CMod: type,
    comptime prefix: []const u8,
    comptime exclude_prefixes: []const []const u8,
    comptime expected: []const NamedCConstant,
) !void {
    inline for (expected) |row| {
        try std.testing.expectEqual(row.host_val, row.c_val);
    }
    const c_decls: []const [:0]const u8 = @typeInfo(CMod).@"struct".decl_names;
    var c_count: usize = 0;
    outer: for (c_decls) |decl_name| {
        if (!std.mem.startsWith(u8, decl_name, prefix)) continue;
        for (exclude_prefixes) |ex| {
            if (std.mem.startsWith(u8, decl_name, ex)) continue :outer;
        }
        c_count += 1;
        const suffix = decl_name[prefix.len..];
        var found = false;
        for (expected) |row| {
            if (std.mem.eql(u8, row.suffix, suffix)) {
                found = true;
                break;
            }
        }
        if (!found) {
            std.debug.print("abi-facts FAIL: C constant '{s}' is not covered by host constant sweep\n", .{decl_name});
            try std.testing.expect(false);
        }
    }
    try std.testing.expectEqual(expected.len, c_count);
}

fn expectNamedCConstantsMatchPrefix(
    comptime prefix: []const u8,
    comptime expected: []const NamedCConstant,
) !void {
    return expectNamedCConstantsMatchPrefixIn(c_backend, prefix, &.{}, expected);
}

test "PG-V1 (#531, §8.1): QsBackendVTable, enums, init signature, and C ABI structs/constants match packages/quicksilver-core/include/quicksilver_backend.h" {
    const reg = qs.BackendRegistry;
    const hal = qs.backend;
    const assertSameLayout = qs.backend.metal.comptimeAssertSameLayout;

    comptime {
        @setEvalBranchQuota(200_000);
        // Struct layout parity against translated `packages/quicksilver-core/include/quicksilver_backend.h`.
        assertSameLayout(reg.QsBackendConfig, c_backend.QsBackendConfig);
        assertSameLayout(reg.QsBackendDeviceInfo, c_backend.QsBackendDeviceInfo);
        assertSameLayout(reg.QsBackendRawBuffer, c_backend.QsBackendRawBuffer);
        assertSameLayout(reg.QsBackendCompiledKernel, c_backend.QsBackendCompiledKernel);
        assertSameLayout(reg.QsBackendFnConstant, c_backend.QsBackendFnConstant);
        assertSameLayout(hal.FnConstant, c_backend.QsBackendFnConstant);
        assertSameLayout(reg.QsBackendTiming, c_backend.QsBackendTiming);
        assertSameLayout(hal.ReplayCmd, c_backend.QsBackendReplayCmd);
        assertSameLayout(hal.ReplayBind, c_backend.QsBackendReplayBind);
        assertSameLayout(hal.ReplayPatchTensor, c_backend.QsBackendReplayPatchTensor);
        assertSameLayout(reg.QsBackendVTable, c_backend.QsBackendVTable);
        // Function-pointer signature parity (calling convention, return type, and every param type).
        comptimeAssertSameVTableSignatures(reg.QsBackendVTable, c_backend.QsBackendVTable);
        // §8.1: pin single `QsBackendPluginInitFn` against translated header typedef.
        comptimeAssertCompatibleCAbiType(?reg.QsBackendPluginInitFn, c_backend.QsBackendPluginInitFn, "QsBackendPluginInitFn");
        // §8.1: `NUM_KINDS` is derived from `BackendKind`.
        if (reg.NUM_KINDS != @typeInfo(qs.BackendKind).@"enum".field_names.len) {
            @compileError("NUM_KINDS must equal BackendKind variant count");
        }

        // ABI version and command-status constants.
        if (reg.QS_BACKEND_ABI_VERSION != c_backend.QS_BACKEND_ABI_VERSION) {
            @compileError("QS_BACKEND_ABI_VERSION mismatch between registry.zig and quicksilver_backend.h");
        }
        if (hal.CMD_STATUS_NOT_TERMINAL != c_backend.QS_BACKEND_CMD_STATUS_NOT_TERMINAL) {
            @compileError("QS_BACKEND_CMD_STATUS_NOT_TERMINAL mismatch between backend.zig and quicksilver_backend.h");
        }
    }

    // §8.1 bidirectional enum parity sweeps (fail on any new/drifted C enumerator).
    const Ord = struct {
        fn kind(k: qs.BackendKind) i64 {
            return switch (k) {
                .metal => c_backend.QS_BACKEND_METAL,
                .cuda => c_backend.QS_BACKEND_CUDA,
                .hip => c_backend.QS_BACKEND_HIP,
                .rdna4_hsa => c_backend.QS_BACKEND_RDNA4_HSA,
            };
        }
        fn accel(a: hal.MatrixAccel) i64 {
            return switch (a) {
                .none => c_backend.QS_ACCEL_NONE,
                .apple_simdgroup => c_backend.QS_ACCEL_APPLE_SIMDGROUP,
                .apple_nax => c_backend.QS_ACCEL_APPLE_NAX,
                .nvidia_wmma => c_backend.QS_ACCEL_NVIDIA_WMMA,
                .amd_rdna4_wmma => c_backend.QS_ACCEL_AMD_RDNA4_WMMA,
                .amd_mfma => c_backend.QS_ACCEL_AMD_MFMA,
            };
        }
        fn domain(d: hal.MemoryDomain) i64 {
            return switch (d) {
                .unified_shared => c_backend.QS_MEM_UNIFIED_SHARED,
                .device_local => c_backend.QS_MEM_DEVICE_LOCAL,
                .host_pinned => c_backend.QS_MEM_HOST_PINNED,
            };
        }
        fn fnConstKind(fk: hal.FnConstantKind) i64 {
            return switch (fk) {
                .bool => c_backend.QS_BACKEND_FN_CONSTANT_BOOL,
                .int32 => c_backend.QS_BACKEND_FN_CONSTANT_INT32,
                .uint32 => c_backend.QS_BACKEND_FN_CONSTANT_UINT32,
            };
        }
        fn mathMode(m: qs.MathMode) i64 {
            return switch (m) {
                .fast => c_backend.QS_MATH_FAST,
                .precise => c_backend.QS_MATH_PRECISE,
                .mlx_safe => c_backend.QS_MATH_MLX_SAFE,
                .mlx_stock => c_backend.QS_MATH_MLX_STOCK,
            };
        }
    };
    try expectEnumCDeclSweep(qs.BackendKind, "QS_BACKEND_", &.{
        "QS_BACKEND_ABI_",
        "QS_BACKEND_CONFIG_",
        "QS_BACKEND_INIT_",
        "QS_BACKEND_RC_",
        "QS_BACKEND_BARRIER_",
        "QS_BACKEND_CMD_",
        "QS_BACKEND_FN_",
        "QS_BACKEND_KIND_DEFINED",
    }, Ord.kind);
    try expectEnumCDeclSweep(hal.MatrixAccel, "QS_ACCEL_", &.{}, Ord.accel);
    try expectEnumCDeclSweep(hal.MemoryDomain, "QS_MEM_", &.{}, Ord.domain);
    try expectEnumCDeclSweep(hal.FnConstantKind, "QS_BACKEND_FN_CONSTANT_", &.{}, Ord.fnConstKind);
    try expectEnumCDeclSweep(qs.MathMode, "QS_MATH_", &.{}, Ord.mathMode);

    try expectNamedCConstantsMatchPrefix("QS_BACKEND_INIT_", &.{
        .{ .suffix = "OK", .host_val = reg.QS_BACKEND_INIT_OK, .c_val = c_backend.QS_BACKEND_INIT_OK },
        .{ .suffix = "ERR_NO_DEVICE", .host_val = reg.QS_BACKEND_INIT_ERR_NO_DEVICE, .c_val = c_backend.QS_BACKEND_INIT_ERR_NO_DEVICE },
        .{ .suffix = "ERR_DEVICE_INFO", .host_val = reg.QS_BACKEND_INIT_ERR_DEVICE_INFO, .c_val = c_backend.QS_BACKEND_INIT_ERR_DEVICE_INFO },
        .{ .suffix = "ERR_CONFIG", .host_val = reg.QS_BACKEND_INIT_ERR_CONFIG, .c_val = c_backend.QS_BACKEND_INIT_ERR_CONFIG },
        .{ .suffix = "ERR_UNSUPPORTED", .host_val = reg.QS_BACKEND_INIT_ERR_UNSUPPORTED, .c_val = c_backend.QS_BACKEND_INIT_ERR_UNSUPPORTED },
    });
    try expectNamedCConstantsMatchPrefix("QS_BACKEND_RC_", &.{
        .{ .suffix = "OK", .host_val = reg.QS_BACKEND_RC_OK, .c_val = c_backend.QS_BACKEND_RC_OK },
        .{ .suffix = "BAD_ARG", .host_val = reg.QS_BACKEND_RC_BAD_ARG, .c_val = c_backend.QS_BACKEND_RC_BAD_ARG },
        .{ .suffix = "SLOT_OVERFLOW", .host_val = reg.QS_BACKEND_RC_SLOT_OVERFLOW, .c_val = c_backend.QS_BACKEND_RC_SLOT_OVERFLOW },
        .{ .suffix = "BAD_SHAPE", .host_val = reg.QS_BACKEND_RC_BAD_SHAPE, .c_val = c_backend.QS_BACKEND_RC_BAD_SHAPE },
    });
    try expectNamedCConstantsMatchPrefix("QS_BACKEND_BARRIER_", &.{
        .{ .suffix = "SCHEDULED", .host_val = reg.QS_BACKEND_BARRIER_SCHEDULED, .c_val = c_backend.QS_BACKEND_BARRIER_SCHEDULED },
        .{ .suffix = "NONE", .host_val = reg.QS_BACKEND_BARRIER_NONE, .c_val = c_backend.QS_BACKEND_BARRIER_NONE },
        .{ .suffix = "ALL", .host_val = reg.QS_BACKEND_BARRIER_ALL, .c_val = c_backend.QS_BACKEND_BARRIER_ALL },
    });

    try std.testing.expectEqual(@as(u32, 8), reg.QS_BACKEND_ABI_VERSION);
    try std.testing.expectEqual(@as(u32, @sizeOf(reg.QsBackendVTable)), @as(u32, @sizeOf(c_backend.QsBackendVTable)));
    try std.testing.expectEqual(@as(u32, @sizeOf(reg.QsBackendPrecompiledEntry)), @as(u32, @sizeOf(c_backend.QsBackendPrecompiledEntry)));
    try std.testing.expectEqual(@as(u32, @sizeOf(reg.QsBackendConfig)), @as(u32, 2 * @sizeOf(u32)));
    try std.testing.expectEqual(@as(u32, @sizeOf(reg.QsBackendCompiledKernel)), @as(u32, @sizeOf(c_backend.QsBackendCompiledKernel)));
}

test "§8.1: stricter C ABI signature checker rejects optionality, const, allowzero, sentinel, array, and pointee drift" {
    const reg = qs.BackendRegistry;
    comptime {
        // Optionality mismatch (dropped `?` on `QsBackendTiming*` and on `void*`).
        if (checkCompatibleCAbiType(*reg.QsBackendTiming, [*c]c_backend.QsBackendTiming) == null) {
            @compileError("must reject non-optional *QsBackendTiming vs [*c]QsBackendTiming");
        }
        if (checkCompatibleCAbiType(*anyopaque, ?*anyopaque) == null) {
            @compileError("must reject non-optional *anyopaque vs ?*anyopaque");
        }
        // Constness mismatch (including opaque pointees).
        if (checkCompatibleCAbiType(?[*]u8, [*c]const u8) == null) {
            @compileError("must reject mutable ?[*]u8 vs [*c]const u8");
        }
        if (checkCompatibleCAbiType(?*anyopaque, ?*const anyopaque) == null) {
            @compileError("must reject mutable ?*anyopaque vs ?*const anyopaque");
        }
        // Allowzero mismatch on non-C pointers.
        if (checkCompatibleCAbiType(*allowzero u8, *u8) == null) {
            @compileError("must reject allowzero mismatch");
        }
        // Sentinel mismatch.
        if (checkCompatibleCAbiType(?[*:0]const u8, ?[*]const u8) == null) {
            @compileError("must reject sentinel mismatch between non-C pointers");
        }
        if (checkCompatibleCAbiType(?[*:1]const u8, [*c]const u8) == null) {
            @compileError("must reject non-NUL sentinel against C pointer");
        }
        // Pointee type mismatch (opaque vs struct, u8 vs u32, array length).
        if (checkCompatibleCAbiType(?*anyopaque, [*c]c_backend.QsBackendTiming) == null) {
            @compileError("must reject opaque vs struct pointee");
        }
        if (checkCompatibleCAbiType(?[*]u8, [*c]u32) == null) {
            @compileError("must reject u8 vs u32 pointee");
        }
        if (checkCompatibleCAbiType([32]u8, [64]u8) == null) {
            @compileError("must reject inline array length mismatch");
        }
        // Positive sanity checks.
        if (checkCompatibleCAbiType(?*reg.QsBackendTiming, [*c]c_backend.QsBackendTiming) != null) {
            @compileError("must accept ?*QsBackendTiming vs [*c]QsBackendTiming");
        }
        if (checkCompatibleCAbiType(?[*:0]const u8, [*c]const u8) != null) {
            @compileError("must accept ?[*:0]const u8 vs [*c]const u8");
        }
    }
}

test "backend_catalog (#787): single-owner backend names match manifests, plugins, and registry" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    const catalog = qs.backend.catalog;
    const reg = qs.BackendRegistry;

    try std.testing.expectEqual(@as(usize, 4), catalog.ENTRIES.len);
    for (catalog.ENTRIES) |entry| {
        // 1. BackendKind enum values, endpointName(), and fromEndpointName() round-trip 1:1 with catalog.Kind.
        const bk = qs.BackendKind.fromCatalogKind(entry.kind);
        try std.testing.expectEqual(@backingInt(entry.kind), @backingInt(bk));
        try std.testing.expectEqualStrings(entry.shorthand, bk.endpointName());
        try std.testing.expectEqual(@as(?qs.BackendKind, bk), qs.BackendKind.fromEndpointName(bk.endpointName()));
        try std.testing.expectEqualStrings(entry.lib_name, catalog.byShorthand(entry.shorthand).?.lib_name);

        // 2. Registry filename stem resolution agrees for canonical, bare, and legacy stems.
        for ([_][]const u8{ ".dylib", ".so" }) |ext| {
            for ([_][]const u8{ entry.lib_stem, entry.lib_name, entry.legacy_stem }) |stem| {
                const fname = try std.fmt.allocPrint(allocator, "{s}{s}", .{ stem, ext });
                defer allocator.free(fname);
                try std.testing.expectEqual(bk, reg.kindOfLibName(fname).?);
                try std.testing.expect(reg.isBackendLibFilename(fname, ext));
            }
        }
        const so_ver = try std.fmt.allocPrint(allocator, "{s}.so.1", .{entry.lib_stem});
        defer allocator.free(so_ver);
        try std.testing.expectEqual(bk, reg.kindOfLibName(so_ver).?);
        try std.testing.expect(!reg.isBackendLibFilename(so_ver, ".so"));

        // 3. `packages/backends/<lib_name>/quickpack.yaml` matches package.name, library stem,
        //    and build step name from the single-owner catalog.
        const yaml_bytes = try cwd.readFileAlloc(io, entry.manifest_rel, allocator, .limited(1024 * 1024));
        defer allocator.free(yaml_bytes);
        var doc = try qsyaml.parse(allocator, yaml_bytes, .{});
        defer doc.deinit();
        const root_map = try doc.asMap(null);
        const pkg_map = (try root_map.getOptionalMap("package", null)) orelse return error.MissingPackageSection;
        const pkg_name = (try pkg_map.getOptionalString("name", null)) orelse return error.MissingPackageName;
        try std.testing.expectEqualStrings(entry.lib_name, pkg_name);

        const expected_build = try std.fmt.allocPrint(allocator, "zig build {s} -Doptimize=ReleaseFast", .{entry.lib_name});
        defer allocator.free(expected_build);
        const expected_lib_tpl = try std.fmt.allocPrint(allocator, "zig-out/lib/{s}{{ext}}", .{entry.lib_stem});
        defer allocator.free(expected_lib_tpl);

        const eps_map = (try root_map.getOptionalMap("entrypoints", null)) orelse return error.MissingEntrypointsSection;
        var ep_count: usize = 0;
        var it = eps_map.entries.iterator();
        while (it.next()) |kv| {
            ep_count += 1;
            const ep_tbl = try kv.value_ptr.asMap(kv.key_ptr.*, null);
            const lib_path = (try ep_tbl.getOptionalString("library", null)) orelse return error.MissingLibrary;
            try std.testing.expectEqualStrings(expected_lib_tpl, lib_path);
            const sym = (try ep_tbl.getOptionalString("symbol", null)) orelse return error.MissingSymbol;
            try std.testing.expectEqualStrings(reg.INIT_SYMBOL_V3, sym);
            if (try ep_tbl.getOptionalString("build", null)) |bcmd| {
                try std.testing.expectEqualStrings(expected_build, bcmd);
            }
        }
        try std.testing.expect(ep_count >= 1);

        // 4. `plugin.zig` exists at the catalog-derived path and exports the init symbol
        //    through the single-owner `plugin_export.exportPluginInit` helper (no duplicated body/name).
        const plugin_src = try cwd.readFileAlloc(io, entry.plugin_src, allocator, .limited(1024 * 1024));
        defer allocator.free(plugin_src);
        try std.testing.expect(std.mem.indexOf(u8, plugin_src, "plugin_export.exportPluginInit(") != null);
        try std.testing.expect(std.mem.indexOf(u8, plugin_src, "pub export fn qs_backend_plugin_init") == null);
    }

    // 5. Shipped library manifests use `{ext}` rather than hard-coding `.dylib`/`.so` per endpoint.
    for ([_][]const u8{
        "quickpack.yaml",
        "packages/quickdevice/quickpack.yaml",
        "packages/quickbatch/quickpack.yaml",
        "packages/quickdraft/quickpack.yaml",
        "packages/quickengine/quickpack.yaml",
    }) |m_rel| {
        const ybytes = try cwd.readFileAlloc(io, m_rel, allocator, .limited(1024 * 1024));
        defer allocator.free(ybytes);
        var mdoc = try qsyaml.parse(allocator, ybytes, .{});
        defer mdoc.deinit();
        const rmap = try mdoc.asMap(null);
        const eps = (try rmap.getOptionalMap("entrypoints", null)) orelse return error.MissingEntrypointsSection;
        var eit = eps.entries.iterator();
        while (eit.next()) |kv| {
            const ep_tbl = try kv.value_ptr.asMap(kv.key_ptr.*, null);
            const lib_path = (try ep_tbl.getOptionalString("library", null)) orelse return error.MissingLibrary;
            try std.testing.expect(std.mem.endsWith(u8, lib_path, "{ext}"));
            try std.testing.expect(!std.mem.endsWith(u8, lib_path, ".dylib"));
            try std.testing.expect(!std.mem.endsWith(u8, lib_path, ".so"));
        }
    }

    // `exportZigVTable` derives the exact canonical catalog name for every backend kind.
    const plugin_export = @import("backend_plugin_export");
    inline for ([_]struct { vt: *const qs.backend.VTable, kind: catalog.Kind }{
        .{ .vt = &qs.backend.metal.vtable, .kind = .metal },
        .{ .vt = &qs.backend.cuda.vtable, .kind = .cuda },
        .{ .vt = &qs.backend.hip.vtable, .kind = .hip },
        .{ .vt = &qs.backend.rdna4_hsa.vtable, .kind = .rdna4_hsa },
    }) |pair| {
        const exp = plugin_export.exportZigVTable(pair.vt, "0.0.0");
        try std.testing.expectEqualStrings(catalog.byKind(pair.kind).lib_name, std.mem.sliceTo(&exp.name, 0));
    }

    // Generic `libquickrdna.so` remains explicitly rejected.
    try std.testing.expectEqual(@as(?qs.BackendKind, null), reg.kindOfLibName("libquickrdna.so"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickrdna.so", ".so"));
}

test "abi-facts (#962): collectManifests checkAllAllocationFailures has no leak" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  version: 0.1.0\n" });

    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, io_arg: std.Io, dir: std.Io.Dir) !void {
            var out: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (out.items) |p| alloc.free(p);
                out.deinit(alloc);
            }
            try collectManifests(alloc, io_arg, dir, "packages", &out);
        }
    };
    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ io, tmp.dir });
}

test "abi-facts (#337): quicksilver.h, quicksilver_ext.h, and c_abi match Zig owners" {
    const assertSameLayout = qs.backend.metal.comptimeAssertSameLayout;
    comptime {
        @setEvalBranchQuota(200_000);
        assertSameLayout(qs.ext.QsTensorView, c_umbrella.QsTensorView);
        assertSameLayout(qs.ext.QsOpDesc, c_umbrella.QsOpDesc);
        assertSameLayout(qs.ext.QsOpContext, c_umbrella.QsOpContext);
    }

    // Umbrella version & ABI constants match c_abi exports and numeric triple.
    try std.testing.expectEqual(@as(u32, c_umbrella.QUICKSILVER_ABI_VERSION), c_abi.QUICKSILVER_ABI_VERSION);
    try std.testing.expectEqual(@as(u32, c_umbrella.QUICKSILVER_ABI_VERSION), c_abi.qs_abi_version());
    try std.testing.expectEqualStrings(c_umbrella.QUICKSILVER_VERSION_STRING, c_abi.QUICKSILVER_VERSION_STRING);
    try std.testing.expectEqualStrings(c_umbrella.QUICKSILVER_VERSION_STRING, std.mem.span(c_abi.qs_version_string()));
    var ver_buf: [32]u8 = undefined;
    const triple = try std.fmt.bufPrint(&ver_buf, "{d}.{d}.{d}", .{
        c_umbrella.QUICKSILVER_VERSION_MAJOR,
        c_umbrella.QUICKSILVER_VERSION_MINOR,
        c_umbrella.QUICKSILVER_VERSION_PATCH,
    });
    try std.testing.expectEqualStrings(c_umbrella.QUICKSILVER_VERSION_STRING, triple);

    // Extension plugin ABI constants, backend masks, and op flags.
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_PLUGIN_ABI_VERSION), qs.ext.QS_PLUGIN_ABI_VERSION);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_BACKEND_MASK_METAL), qs.ext.QS_BACKEND_MASK_METAL);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_BACKEND_MASK_CUDA), qs.ext.QS_BACKEND_MASK_CUDA);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_BACKEND_MASK_HIP), qs.ext.QS_BACKEND_MASK_HIP);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_BACKEND_MASK_RDNA4), qs.ext.QS_BACKEND_MASK_RDNA4);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_BACKEND_MASK_ALL), qs.ext.QS_BACKEND_MASK_ALL);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_OP_FLAG_DETERMINISTIC), qs.ext.QS_OP_FLAG_DETERMINISTIC);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_OP_FLAG_INPLACE), qs.ext.QS_OP_FLAG_INPLACE);
    try std.testing.expectEqual(@as(u32, c_umbrella.QS_OP_FLAG_REPLAYABLE), qs.ext.QS_OP_FLAG_REPLAYABLE);

    // Bidirectional sweeps for `QsDType` and `QsMathOrder` in `include/quicksilver_ext.h`.
    const ExtOrd = struct {
        fn dtype(dt: qs.DType) i64 {
            return switch (dt) {
                .bool_ => c_umbrella.QS_DTYPE_BOOL,
                .uint8 => c_umbrella.QS_DTYPE_UINT8,
                .uint16 => c_umbrella.QS_DTYPE_UINT16,
                .uint32 => c_umbrella.QS_DTYPE_UINT32,
                .uint64 => c_umbrella.QS_DTYPE_UINT64,
                .int8 => c_umbrella.QS_DTYPE_INT8,
                .int16 => c_umbrella.QS_DTYPE_INT16,
                .int32 => c_umbrella.QS_DTYPE_INT32,
                .int64 => c_umbrella.QS_DTYPE_INT64,
                .float16 => c_umbrella.QS_DTYPE_FLOAT16,
                .float32 => c_umbrella.QS_DTYPE_FLOAT32,
                .bfloat16 => c_umbrella.QS_DTYPE_BFLOAT16,
            };
        }
        fn mathOrder(mo: qs.MathOrder) i64 {
            return switch (mo) {
                .fast_lossless => c_umbrella.QS_MATH_ORDER_FAST_LOSSLESS,
                .mlx => c_umbrella.QS_MATH_ORDER_MLX,
            };
        }
    };
    try expectEnumCDeclSweepIn(c_umbrella, qs.DType, "QS_DTYPE_", &.{}, ExtOrd.dtype);
    try expectEnumCDeclSweepIn(c_umbrella, qs.MathOrder, "QS_MATH_ORDER_", &.{}, ExtOrd.mathOrder);

    // #337 C7 #3: `QsBackendKind` is guarded by `QS_BACKEND_KIND_DEFINED` in both
    // `include/quicksilver_ext.h` and `packages/quicksilver-core/include/quicksilver_backend.h`. Sweep `c_ext`
    // (translated standalone, independent of `quicksilver_backend.h`) so any divergence
    // between the two headers fails regardless of include order.
    const ExtBackendOrd = struct {
        fn kind(k: qs.BackendKind) i64 {
            return switch (k) {
                .metal => c_ext.QS_BACKEND_METAL,
                .cuda => c_ext.QS_BACKEND_CUDA,
                .hip => c_ext.QS_BACKEND_HIP,
                .rdna4_hsa => c_ext.QS_BACKEND_RDNA4_HSA,
            };
        }
    };
    try expectEnumCDeclSweepIn(c_ext, qs.BackendKind, "QS_BACKEND_", &.{
        "QS_BACKEND_MASK_",
        "QS_BACKEND_KIND_DEFINED",
    }, ExtBackendOrd.kind);
    try std.testing.expectEqual(@as(i64, c_backend.QS_BACKEND_METAL), @as(i64, c_ext.QS_BACKEND_METAL));
    try std.testing.expectEqual(@as(i64, c_backend.QS_BACKEND_CUDA), @as(i64, c_ext.QS_BACKEND_CUDA));
    try std.testing.expectEqual(@as(i64, c_backend.QS_BACKEND_HIP), @as(i64, c_ext.QS_BACKEND_HIP));
    try std.testing.expectEqual(@as(i64, c_backend.QS_BACKEND_RDNA4_HSA), @as(i64, c_ext.QS_BACKEND_RDNA4_HSA));
}

test "abi-facts (#337 C7 #4): root quickpack.yaml owns version across Zig, C header, mlx_version, and Python bindings" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    const root_ver = try readManifestVersion(a, io, "quickpack.yaml");
    defer a.free(root_ver);

    // 1. Single Zig owner (`packages/quicksilver-core/version.zig`), C ABI export, and `include/quicksilver.h`.
    try std.testing.expectEqualStrings(root_ver, qs.version.VERSION);
    try std.testing.expectEqualStrings(root_ver, c_abi.QUICKSILVER_VERSION_STRING);
    try std.testing.expectEqualStrings(root_ver, std.mem.span(c_abi.qs_version_string()));
    try std.testing.expectEqualStrings(root_ver, c_umbrella.QUICKSILVER_VERSION_STRING);

    // 2. `mlx_version` derives `"quicksilver-" ++ version` from `packages/quicksilver-core/version.zig`.
    var mstr = quickmlx.mlx.mlx_string_new();
    defer _ = quickmlx.mlx.mlx_string_free(mstr);
    try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_version(&mstr));
    const expected_mlx = try std.fmt.allocPrint(a, "quicksilver-{s}", .{root_ver});
    defer a.free(expected_mlx);
    try std.testing.expectEqualStrings(expected_mlx, std.mem.span(quickmlx.mlx.mlx_string_data(mstr)));

    // 3. `bindings/python/pyproject.toml` version matches `quickpack.yaml`.
    const pyproj = try cwd.readFileAlloc(io, "bindings/python/pyproject.toml", a, .limited(256 * 1024));
    defer a.free(pyproj);
    const expected_toml = try std.fmt.allocPrint(a, "\nversion = \"{s}\"\n", .{root_ver});
    defer a.free(expected_toml);
    try std.testing.expect(std.mem.indexOf(u8, pyproj, expected_toml) != null);

    // 4. `bindings/python/quicksilver/_lib.py` numeric version triple matches `quickpack.yaml`.
    const lib_py = try cwd.readFileAlloc(io, "bindings/python/quicksilver/_lib.py", a, .limited(512 * 1024));
    defer a.free(lib_py);
    const expected_py = try std.fmt.allocPrint(
        a,
        "QUICKSILVER_VERSION_MAJOR = {d}\nQUICKSILVER_VERSION_MINOR = {d}\nQUICKSILVER_VERSION_PATCH = {d}\n",
        .{
            c_umbrella.QUICKSILVER_VERSION_MAJOR,
            c_umbrella.QUICKSILVER_VERSION_MINOR,
            c_umbrella.QUICKSILVER_VERSION_PATCH,
        },
    );
    defer a.free(expected_py);
    try std.testing.expect(std.mem.indexOf(u8, lib_py, expected_py) != null);
}

test "abi-facts (#337 C7 #5): translate-c quickdevice.h layouts, constants, and enums match Zig owners" {
    const assertSameLayout = qs.backend.metal.comptimeAssertSameLayout;
    comptime {
        @setEvalBranchQuota(200_000);
        assertSameLayout(qdev.c_abi.QsDeviceSummary, c_qdev.QsDeviceSummary);
        assertSameLayout(qdev.c_abi.QsDeviceMatchResult, c_qdev.QsDeviceMatchResult);
    }

    try std.testing.expectEqual(@as(u32, qdev.c_abi.ABI_VERSION), @as(u32, c_qdev.QS_DEVICE_ABI_VERSION));
    try std.testing.expectEqual(@as(u32, qdev.c_abi.PROBE_DEFAULT), @as(u32, c_qdev.QS_DEVICE_PROBE_DEFAULT));
    try std.testing.expectEqual(@as(u32, qdev.c_abi.PROBE_NO_METAL), @as(u32, c_qdev.QS_DEVICE_PROBE_NO_METAL));
    try std.testing.expectEqual(@as(u32, qdev.c_abi.PROBE_NO_OVERLAY), @as(u32, c_qdev.QS_DEVICE_PROBE_NO_OVERLAY));

    const QdOrd = struct {
        fn status(s: qdev.c_abi.Status) i64 {
            return switch (s) {
                .ok => c_qdev.QS_DEVICE_OK,
                .invalid_arg => c_qdev.QS_DEVICE_ERR_INVALID_ARG,
                .parse_err => c_qdev.QS_DEVICE_ERR_PARSE,
                .io_err => c_qdev.QS_DEVICE_ERR_IO,
                .nomem => c_qdev.QS_DEVICE_ERR_NOMEM,
                .probe_err => c_qdev.QS_DEVICE_ERR_PROBE,
            };
        }
        fn vendor(v: qdev.Vendor) i64 {
            return switch (v) {
                .unknown => c_qdev.QS_VENDOR_UNKNOWN,
                .apple => c_qdev.QS_VENDOR_APPLE,
                .amd => c_qdev.QS_VENDOR_AMD,
                .nvidia => c_qdev.QS_VENDOR_NVIDIA,
                .intel => c_qdev.QS_VENDOR_INTEL,
            };
        }
        fn arch(ar: qdev.Arch) i64 {
            return switch (ar) {
                .unknown => c_qdev.QS_ARCH_UNKNOWN,
                .arm64 => c_qdev.QS_ARCH_ARM64,
                .x86_64 => c_qdev.QS_ARCH_X86_64,
            };
        }
        fn os(o: qdev.Os) i64 {
            return switch (o) {
                .unknown => c_qdev.QS_OS_UNKNOWN,
                .macos => c_qdev.QS_OS_MACOS,
                .linux => c_qdev.QS_OS_LINUX,
                .windows => c_qdev.QS_OS_WINDOWS,
            };
        }
    };
    // Bidirectional parity for `QsDeviceStatus` (`QS_DEVICE_OK`, `QS_DEVICE_ERR_*` <-> `c_abi.Status`):
    // Direction 1 (exhaustive Zig enum -> C ordinal) + Direction 2 (every `QS_DEVICE_*` C decl outside ABI/PROBE).
    inline for (@typeInfo(qdev.c_abi.Status).@"enum".field_values) |fval| {
        const variant: qdev.c_abi.Status = @fromBackingInt(@intCast(fval));
        try std.testing.expectEqual(@as(i64, @intCast(fval)), QdOrd.status(variant));
    }
    try std.testing.expectEqual(@as(usize, 6), @typeInfo(qdev.c_abi.Status).@"enum".field_names.len);
    try expectNamedCConstantsMatchPrefixIn(c_qdev, "QS_DEVICE_", &.{
        "QS_DEVICE_ABI_",
        "QS_DEVICE_PROBE_",
    }, &.{
        .{ .suffix = "OK", .host_val = @backingInt(qdev.c_abi.Status.ok), .c_val = c_qdev.QS_DEVICE_OK },
        .{ .suffix = "ERR_INVALID_ARG", .host_val = @backingInt(qdev.c_abi.Status.invalid_arg), .c_val = c_qdev.QS_DEVICE_ERR_INVALID_ARG },
        .{ .suffix = "ERR_PARSE", .host_val = @backingInt(qdev.c_abi.Status.parse_err), .c_val = c_qdev.QS_DEVICE_ERR_PARSE },
        .{ .suffix = "ERR_IO", .host_val = @backingInt(qdev.c_abi.Status.io_err), .c_val = c_qdev.QS_DEVICE_ERR_IO },
        .{ .suffix = "ERR_NOMEM", .host_val = @backingInt(qdev.c_abi.Status.nomem), .c_val = c_qdev.QS_DEVICE_ERR_NOMEM },
        .{ .suffix = "ERR_PROBE", .host_val = @backingInt(qdev.c_abi.Status.probe_err), .c_val = c_qdev.QS_DEVICE_ERR_PROBE },
    });
    try expectEnumCDeclSweepIn(c_qdev, qdev.Vendor, "QS_VENDOR_", &.{}, QdOrd.vendor);
    try expectEnumCDeclSweepIn(c_qdev, qdev.Arch, "QS_ARCH_", &.{}, QdOrd.arch);
    try expectEnumCDeclSweepIn(c_qdev, qdev.Os, "QS_OS_", &.{}, QdOrd.os);
}

test "abi-facts (#409 E08): quickengine.Reason owns finish-reason parity with quickengine.h and quickstream.FinishReason" {
    // 1. quickengine.Reason <-> packages/quickengine/include/quickengine.h (QsReason)
    try std.testing.expectEqual(@as(usize, 4), @typeInfo(qe.Reason).@"enum".field_names.len);
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Reason.stop)), @as(c_uint, @intCast(c_qe.QS_REASON_STOP)));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Reason.length)), @as(c_uint, @intCast(c_qe.QS_REASON_LENGTH)));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Reason.cancelled)), @as(c_uint, @intCast(c_qe.QS_REASON_CANCELLED)));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Reason.failed)), @as(c_uint, @intCast(c_qe.QS_REASON_FAILED)));

    // 2. Every non-.none quickstream.FinishReason maps 1-to-1 with quickengine.Reason and
    //    emits the exact same OpenAI finish_reason string.
    try std.testing.expectEqual(@as(usize, 5), @typeInfo(qst.FinishReason).@"enum".field_names.len);
    try std.testing.expectEqual(@as(?[]const u8, null), qst.FinishReason.none.toOpenAiString());
    const pairs = [_]struct { eng: qe.Reason, stream: qst.FinishReason }{
        .{ .eng = .stop, .stream = .stop },
        .{ .eng = .length, .stream = .length },
        .{ .eng = .cancelled, .stream = .cancelled },
        .{ .eng = .failed, .stream = .error_ },
    };
    for (pairs) |p| {
        try std.testing.expectEqualStrings(p.eng.toOpenAiString(), p.stream.toOpenAiString().?);
    }
}

test "abi-facts (#409 K30-K36): C headers and kernel source match single Zig owners" {
    // 1. quickbatch.h <-> packages/quickbatch
    try std.testing.expectEqual(@as(u64, qb.c_abi.QB_ABI_VERSION), @as(u64, c_qb.QB_ABI_VERSION));
    try std.testing.expectEqual(@as(u64, qb.c_abi.QB_STATE_ATTENTION_ONLY), @as(u64, c_qb.QB_STATE_ATTENTION_ONLY));
    try std.testing.expectEqual(@as(u64, qb.c_abi.QB_STATE_HYBRID), @as(u64, c_qb.QB_STATE_HYBRID));
    try std.testing.expectEqual(@as(u64, qb.MAX_BATCH_SIZE), @as(u64, c_qb.QB_MAX_BATCH_SIZE));
    try std.testing.expectEqual(@as(u64, qb.scheduler.MAX_DECODE_SHARE_BPS), @as(u64, c_qb.QB_MAX_DECODE_SHARE_BPS));
    try std.testing.expectEqual(@as(u64, qb.c_abi.QB_HANDLE_INVALID), @as(u64, c_qb.QB_HANDLE_INVALID));
    try std.testing.expectEqual(@as(u64, qb.c_abi.QB_MEMORY_BUDGET_NOT_SET), @as(u64, c_qb.QB_MEMORY_BUDGET_NOT_SET));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_OK), @as(c_int, c_qb.QB_OK));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_INVALID_ARG), @as(c_int, c_qb.QB_ERR_INVALID_ARG));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_OUT_OF_MEMORY), @as(c_int, c_qb.QB_ERR_OUT_OF_MEMORY));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_NOT_FOUND), @as(c_int, c_qb.QB_ERR_NOT_FOUND));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_INVALID_STATE), @as(c_int, c_qb.QB_ERR_INVALID_STATE));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_CAPACITY_FULL), @as(c_int, c_qb.QB_ERR_CAPACITY_FULL));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_REFUSED_MEMORY), @as(c_int, c_qb.QB_ERR_REFUSED_MEMORY));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_STALE_HANDLE), @as(c_int, c_qb.QB_ERR_STALE_HANDLE));
    try std.testing.expectEqual(@as(c_int, qb.c_abi.QB_ERR_DUPLICATE_ID), @as(c_int, c_qb.QB_ERR_DUPLICATE_ID));
    try std.testing.expectEqual(@as(u64, qb.scheduler.SUBMIT_FLAG_EXCLUSIVE), @as(u64, c_qb.QB_SUBMIT_FLAG_EXCLUSIVE));
    try std.testing.expectEqual(@as(u64, qb.scheduler.SUBMIT_FLAG_SKIP_PREFIX_CACHE), @as(u64, c_qb.QB_SUBMIT_FLAG_SKIP_PREFIX_CACHE));
    try std.testing.expectEqual(@as(u64, qb.scheduler.SUBMIT_FLAG_SPECULATIVE), @as(u64, c_qb.QB_SUBMIT_FLAG_SPECULATIVE));
    try std.testing.expectEqual(@as(u64, qb.scheduler.STEP_ITEM_FLAG_PREFIX_RESTORED), @as(u64, c_qb.QB_STEP_FLAG_PREFIX_RESTORED));
    try std.testing.expectEqual(@as(u64, qb.scheduler.STEP_ITEM_FLAG_LAST_PREFILL_CHUNK), @as(u64, c_qb.QB_STEP_FLAG_LAST_PREFILL_CHUNK));
    try std.testing.expectEqual(@as(u64, qb.scheduler.STEP_ITEM_FLAG_SPECULATIVE), @as(u64, c_qb.QB_STEP_FLAG_SPECULATIVE));

    // 2. quickdraft.h <-> packages/quickdraft (and the same largest number of requests as quickbatch)
    try std.testing.expectEqual(@as(u64, qd.c_abi.QD_ABI_VERSION), @as(u64, c_qd.QD_ABI_VERSION));
    try std.testing.expectEqual(@as(u64, qd.c_abi.QD_EMIT_NO_LIMIT), @as(u64, c_qd.QD_EMIT_NO_LIMIT));
    try std.testing.expectEqual(@as(u64, qd.c_abi.QD_PROPOSAL_POINT_MASS), @as(u64, c_qd.QD_PROPOSAL_POINT_MASS));
    try std.testing.expectEqual(@as(u64, qd.c_abi.QD_PROPOSAL_Q_ROWS), @as(u64, c_qd.QD_PROPOSAL_Q_ROWS));
    try std.testing.expectEqual(@as(u64, qd.MAX_TREE_NODES), @as(u64, c_qd.QD_MAX_TREE_NODES));
    try std.testing.expectEqual(@as(u64, qd.planner.MAX_TRACKED_DEPTH), @as(u64, c_qd.QD_MAX_TRACKED_DEPTH));
    try std.testing.expectEqual(@as(u64, qd.SPLASH_TREE_CHILDREN), @as(u64, c_qd.QD_SPLASH_TREE_CHILDREN));
    try std.testing.expectEqual(@as(u64, qd.SPLASH_TARGET_VERIFY_ROWS), @as(u64, c_qd.QD_SPLASH_TARGET_VERIFY_ROWS));
    try std.testing.expectEqual(@as(u64, qd.MAX_POOL_SLOTS), @as(u64, c_qd.QD_MAX_POOL_SLOTS));
    try std.testing.expectEqual(@as(usize, qb.MAX_BATCH_SIZE), qd.MAX_POOL_SLOTS);
    try std.testing.expectEqual(@as(u64, qd.c_abi.QD_HANDLE_INVALID), @as(u64, c_qd.QD_HANDLE_INVALID));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_OK), @as(c_int, c_qd.QD_OK));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_INVALID_ARG), @as(c_int, c_qd.QD_ERR_INVALID_ARG));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_FULL), @as(c_int, c_qd.QD_ERR_FULL));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_INVALID_SHAPE), @as(c_int, c_qd.QD_ERR_INVALID_SHAPE));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_EMPTY), @as(c_int, c_qd.QD_ERR_EMPTY));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_ALLOC), @as(c_int, c_qd.QD_ERR_ALLOC));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_NOT_FOUND), @as(c_int, c_qd.QD_ERR_NOT_FOUND));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_INVALID_TREE), @as(c_int, c_qd.QD_ERR_INVALID_TREE));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_INVALID_STATE), @as(c_int, c_qd.QD_ERR_INVALID_STATE));
    try std.testing.expectEqual(@as(c_int, qd.c_abi.QD_ERR_STALE_SLOT), @as(c_int, c_qd.QD_ERR_STALE_SLOT));

    // 3. quickengine.h <-> packages/quickengine (bidirectional struct layouts + constants, #896)
    const assertSameLayout = qs.backend.metal.comptimeAssertSameLayout;
    comptime {
        @setEvalBranchQuota(200_000);
        assertSameLayout(qe.Verdict, c_qe.QsVerdict);
        assertSameLayout(qe.LogMsg, c_qe.QsLogMsg);
        assertSameLayout(qe.Host, c_qe.QsHost);
        assertSameLayout(qe.Open, c_qe.QsOpen);
        assertSameLayout(qe.Info, c_qe.QsInfo);
        assertSameLayout(qe.Stats, c_qe.QsStats);
        assertSameLayout(qe.Logprob, c_qe.QsLogprob);
        assertSameLayout(qe.Event, c_qe.QsEvent);
        assertSameLayout(qe.Engine, c_qe.QsEngine);
        assertSameLayout(qe.QsModelInfo, c_qe.QsModelInfo);
        assertSameLayout(qe.QsModelVtable, c_qe.QsModelVtable);
    }
    try std.testing.expectEqual(@as(u64, qe.version), @as(u64, c_qe.QS_ENGINE_ABI_VERSION));
    try std.testing.expectEqual(@as(u64, qe.model_abi_version), @as(u64, c_qe.QS_MODEL_ABI_VERSION));
    try std.testing.expectEqual(@as(u64, qe.no_token), @as(u64, c_qe.QS_ENGINE_NO_TOKEN));
    try std.testing.expectEqual(@as(u64, qe.kv_configured), @as(u64, c_qe.QS_ENGINE_KV_CONFIGURED));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Verdict.Code.ok)), @as(c_uint, @intCast(c_qe.QS_VERDICT_OK)));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Verdict.Code.unsupported)), @as(c_uint, @intCast(c_qe.QS_VERDICT_UNSUPPORTED)));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Verdict.Code.too_large)), @as(c_uint, @intCast(c_qe.QS_VERDICT_TOO_LARGE)));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Verdict.Code.busy)), @as(c_uint, @intCast(c_qe.QS_VERDICT_BUSY)));
    try std.testing.expectEqual(@as(c_uint, @backingInt(qe.Verdict.Code.failed)), @as(c_uint, @intCast(c_qe.QS_VERDICT_FAILED)));

    // 4. K30: `llm_transcendental_core.qkh.hpp` file-scope `#define QS_LLM_MAX_HEAD_DIM` matches
    //    `quickgroup_llm.MAX_HEAD_DIM` and sizes the shared GQA per-lane register arrays
    //    (`q_reg` and `acc`).
    var expected_def_buf: [64]u8 = undefined;
    const expected_def = try std.fmt.bufPrint(&expected_def_buf, "#define QS_LLM_MAX_HEAD_DIM {d}u", .{kg_llm.MAX_HEAD_DIM});
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kg_llm.TRANSCENDENTAL_CORE_SOURCE, expected_def));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kg_llm.TRANSCENDENTAL_CORE_SOURCE, "float q_reg[QS_LLM_MAX_HEAD_DIM / 32u];"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kg_llm.TRANSCENDENTAL_CORE_SOURCE, "float acc[QS_LLM_MAX_HEAD_DIM / 32u];"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, kg_llm.TRANSCENDENTAL_CORE_SOURCE, "q_reg[8]"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, kg_llm.TRANSCENDENTAL_CORE_SOURCE, "acc[8]"));
}
