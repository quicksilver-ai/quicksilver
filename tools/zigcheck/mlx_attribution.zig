// SPDX-License-Identifier: Apache-2.0
//! `MLX-ATTR`: MLX attribution header and packaging-list gate (#1555).
//!
//! Enforces repository invariants with zero extra filesystem I/O (consuming files already
//! collected during `walk.zig`'s single directory walk; root `build.zig.zon` `.paths` is
//! owned solely by `ZC-ZON-PATHS`):
//! 1. Every kernel file and header of a package (`.metal`, `.qk.hpp`, `.qkh.hpp`, `.h`) that
//!    includes or names an upstream MLX kernel file (or has a `qs_mlx_*` filename) carries
//!    an Apple Inc. copyright + MIT attribution header in its top 15 lines.
//!    A package with such a file says `MIT` in its `license:` and has a `NOTICE` with the
//!    license of MLX, because users install it without the files at the repository root.
//! 2. Root `LICENSE` and `THIRD-PARTY-MLX.txt` exist and are non-empty, `packages/quickpack/qpk-paths.tsv`
//!    lists both in every required section, and bundled Python wheel copies match root byte-for-byte.

const std = @import("std");
const root = @import("root.zig");
const walk = @import("walk.zig");

pub const ROW_ID = "MLX-ATTR";
pub const MLX_KERNELS_PREFIX = "packages/mlx_stock_metal/mlx/backend/metal/kernels/";

const GENERIC_MLX_BASENAMES = [_][]const u8{
    "atomic.h",
    "attn.h",
    "bf16.h",
    "binary.h",
    "complex.h",
    "conv.h",
    "copy.h",
    "copy.metal",
    "defines.h",
    "fp4.h",
    "fp8.h",
    "gemm.h",
    "loader.h",
    "logging.h",
    "mma.h",
    "nax.h",
    "ops.h",
    "params.h",
    "radix.h",
    "readwrite.h",
    "reduce.h",
    "reduce.metal",
    "scan.h",
    "sort.h",
    "sort.metal",
    "ternary.h",
    "transforms.h",
    "unary.h",
    "utils.h",
};

const REQUIRED_PACKAGING_PATHS = [_][]const u8{
    "LICENSE",
    "THIRD-PARTY-MLX.txt",
    "packages/quickpack/qpk-paths.tsv",
    "bindings/python/LICENSE",
    "bindings/python/THIRD-PARTY-MLX.txt",
    "packages/mlx_stock_metal/jit/utils_preamble.metal",
};

const REQUIRED_QPK_SECTIONS = [_][]const u8{
    "metal_files",
    "cuda_files",
    "hip_files",
    "rdna4_files",
    "qpk_archive",
};

fn isGenericMlxBasename(name: []const u8) bool {
    for (GENERIC_MLX_BASENAMES) |g| {
        if (std.mem.eql(u8, name, g)) return true;
    }
    return false;
}

/// Returns true for the kernel files and headers that are audited for MLX attribution headers.
pub fn isAuditedMetalFile(rel_path: []const u8) bool {
    if (std.mem.indexOf(u8, rel_path, "/reference/") != null) return false;
    // Host-only C++ test-harness interface stubs for compiling MLX's compile oracle (not Metal, not shipped).
    if (std.mem.indexOf(u8, rel_path, "compile_oracle/") != null) return false;
    if (std.mem.startsWith(u8, rel_path, "packages/quicksilver-core/c/")) return false;
    if (std.mem.startsWith(u8, rel_path, "packages/mlx_stock_metal/")) return false;
    if (!std.mem.startsWith(u8, rel_path, "packages/")) return false;

    for ([_][]const u8{ ".metal", ".qk.hpp", ".qkh.hpp", ".h" }) |extension| {
        if (std.mem.endsWith(u8, rel_path, extension)) return true;
    }
    return false;
}

/// The folder of the package, with its `/`, if `rel_path` is the manifest of one.
fn packageOfManifest(rel_path: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, rel_path, "packages/") or !std.mem.endsWith(u8, rel_path, "/quickpack.yaml")) return null;
    return rel_path[0 .. rel_path.len - "quickpack.yaml".len];
}

fn declaresMit(manifest: []const u8) bool {
    var lines = std.mem.splitScalar(u8, manifest, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "  license:")) return containsToken(line, "MIT");
    }
    return false;
}

fn hasMlxNotice(files: []const walk.WalkedFile, package: []const u8) bool {
    for (files) |f| {
        if (!std.mem.startsWith(u8, f.rel_path, package) or !std.mem.eql(u8, f.rel_path[package.len..], "NOTICE")) continue;
        return std.mem.indexOf(u8, f.bytes, "Apple Inc.") != null and
            std.mem.indexOf(u8, f.bytes, "Permission is hereby granted, free of charge") != null;
    }
    return false;
}

/// Returns true for upstream vendored MLX kernel files whose basenames seed the name matcher.
pub fn isVendoredMlxKernelPath(rel_path: []const u8) bool {
    if (!std.mem.startsWith(u8, rel_path, MLX_KERNELS_PREFIX)) return false;
    return std.mem.endsWith(u8, rel_path, ".h") or std.mem.endsWith(u8, rel_path, ".metal");
}

/// Returns true if `walk.zig` should read `rel_path` into the attribution file list.
pub fn wantsFileBytes(rel_path: []const u8) bool {
    if (isAuditedMetalFile(rel_path) or packageOfManifest(rel_path) != null) return true;
    if (std.mem.startsWith(u8, rel_path, "packages/") and std.mem.endsWith(u8, rel_path, "/NOTICE")) return true;
    for (REQUIRED_PACKAGING_PATHS) |req| {
        if (std.mem.eql(u8, rel_path, req)) return true;
    }
    return false;
}

fn isIdentChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

fn containsToken(text: []const u8, tok: []const u8) bool {
    if (tok.len == 0 or tok.len > text.len) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, tok)) |idx| {
        const before_ok = (idx == 0) or !isIdentChar(text[idx - 1]);
        const end = idx + tok.len;
        const after_ok = (end == text.len) or !isIdentChar(text[end]);
        if (before_ok and after_ok) return true;
        pos = idx + 1;
    }
    return false;
}

fn headerSlice(bytes: []const u8) []const u8 {
    var line_count: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) : (i += 1) {
        if (bytes[i] == '\n') {
            line_count += 1;
            if (line_count >= 15) return bytes[0 .. i + 1];
        }
    }
    return bytes;
}

fn hasAppleMlxHeader(bytes: []const u8) bool {
    const head = headerSlice(bytes);
    return std.mem.indexOf(u8, head, "Copyright") != null and
        std.mem.indexOf(u8, head, "Apple Inc.") != null and
        std.mem.indexOf(u8, head, "MIT") != null;
}

fn findMlxReference(rel_path: []const u8, bytes: []const u8, mlx_names: []const []const u8) ?[]const u8 {
    if (std.mem.indexOf(u8, bytes, "#include \"mlx/backend/metal/kernels/") != null) {
        return "#include \"mlx/backend/metal/kernels/...\"";
    }
    if (std.mem.indexOf(u8, bytes, "mlx/backend/metal/kernels/") != null) {
        return "mlx/backend/metal/kernels/";
    }
    const base = std.fs.path.basename(rel_path);
    if (std.mem.startsWith(u8, base, "qs_mlx_")) {
        return "qs_mlx_* filename";
    }
    for (mlx_names) |name| {
        if (isGenericMlxBasename(name)) continue;
        if (containsToken(bytes, name)) return name;
    }
    return null;
}

fn findFileBytes(files: []const walk.WalkedFile, rel_path: []const u8) ?[]const u8 {
    for (files) |f| {
        if (std.mem.eql(u8, f.rel_path, rel_path)) return f.bytes;
    }
    return null;
}

fn tsvSectionContains(tsv_bytes: []const u8, section: []const u8, entry: []const u8) bool {
    var lines = std.mem.splitScalar(u8, tsv_bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        const sec = cols.next() orelse continue;
        const val = cols.next() orelse continue;
        if (cols.next() != null) continue;
        if (std.mem.eql(u8, sec, section) and std.mem.eql(u8, val, entry)) return true;
    }
    return false;
}

fn checkCopiedLicenseFile(
    allocator: std.mem.Allocator,
    files: []const walk.WalkedFile,
    copy_path: []const u8,
    root_name: []const u8,
    root_bytes: ?[]const u8,
    report: *root.Report,
) !void {
    const copy_bytes = findFileBytes(files, copy_path) orelse {
        const msg = try std.fmt.allocPrint(allocator, "missing packaged license copy '{s}' (must match root {s})", .{ copy_path, root_name });
        defer allocator.free(msg);
        try report.addFinding(allocator, copy_path, 1, 1, ROW_ID, msg, copy_path);
        return;
    };
    if (root_bytes) |rb| {
        if (!std.mem.eql(u8, copy_bytes, rb)) {
            const msg = try std.fmt.allocPrint(allocator, "packaged license copy '{s}' differs from root {s}", .{ copy_path, root_name });
            defer allocator.free(msg);
            try report.addFinding(allocator, copy_path, 1, 1, ROW_ID, msg, copy_path);
        }
    }
}

/// Evaluates `MLX-ATTR` over the collected files and upstream MLX kernel names.
/// When `has_bindings_python` is true (full repository checkout), also enforces that
/// `bindings/python/{LICENSE,THIRD-PARTY-MLX.txt}` exist and match root byte-for-byte.
pub fn checkFiles(
    allocator: std.mem.Allocator,
    files: []const walk.WalkedFile,
    mlx_kernel_names: []const []const u8,
    has_bindings_python: bool,
    report: *root.Report,
) !void {
    // 1. Audit the kernel files and headers that include or name an MLX kernel file.
    for (files) |f| {
        if (!isAuditedMetalFile(f.rel_path)) continue;
        if (findMlxReference(f.rel_path, f.bytes, mlx_kernel_names)) |reason| {
            if (!hasAppleMlxHeader(f.bytes)) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "kernel file references MLX kernel ({s}) without an Apple Inc. MIT copyright header in its top 15 lines",
                    .{reason},
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, f.rel_path, 1, 1, ROW_ID, msg, f.rel_path);
            }
        }
    }

    for (files) |manifest| {
        const package = packageOfManifest(manifest.rel_path) orelse continue;
        for (files) |f| {
            if (!std.mem.startsWith(u8, f.rel_path, package) or !isAuditedMetalFile(f.rel_path)) continue;
            if (findMlxReference(f.rel_path, f.bytes, mlx_kernel_names) == null) continue;
            if (declaresMit(manifest.bytes) and hasMlxNotice(files, package)) break;
            const msg = try std.fmt.allocPrint(
                allocator,
                "'{s}' follows MLX, so its package needs `license: Apache-2.0 AND MIT` and a NOTICE with the MIT license of Apple Inc.",
                .{f.rel_path},
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, manifest.rel_path, 1, 1, ROW_ID, msg, package);
            break;
        }
    }

    // 1b. Verbatim MLX JIT utils preamble must retain its Apple Inc. copyright header.
    if (findFileBytes(files, "packages/mlx_stock_metal/jit/utils_preamble.metal")) |pre| {
        const head = headerSlice(pre);
        if (std.mem.indexOf(u8, head, "Copyright") == null or std.mem.indexOf(u8, head, "Apple Inc.") == null) {
            try report.addFinding(
                allocator,
                "packages/mlx_stock_metal/jit/utils_preamble.metal",
                1,
                1,
                ROW_ID,
                "verbatim MLX JIT preamble missing Apple Inc. copyright header",
                "utils_preamble.metal",
            );
        }
    }

    // 2. Root LICENSE and THIRD-PARTY-MLX.txt must exist and be non-empty
    //    (root `build.zig.zon` `.paths` membership is enforced solely by `ZC-ZON-PATHS`).
    const root_license = findFileBytes(files, "LICENSE");
    if (root_license == null or root_license.?.len == 0) {
        try report.addFinding(allocator, "LICENSE", 1, 1, ROW_ID, "missing or empty root LICENSE", "LICENSE");
    }
    const root_mlx = findFileBytes(files, "THIRD-PARTY-MLX.txt");
    if (root_mlx == null or root_mlx.?.len == 0) {
        try report.addFinding(allocator, "THIRD-PARTY-MLX.txt", 1, 1, ROW_ID, "missing or empty root THIRD-PARTY-MLX.txt", "THIRD-PARTY-MLX.txt");
    }

    // 3. Structured packaging lists (`packages/quickpack/qpk-paths.tsv`) and bundled Python license copies
    //    must carry both LICENSE and THIRD-PARTY-MLX.txt.
    if (findFileBytes(files, "packages/quickpack/qpk-paths.tsv")) |tsv| {
        for (REQUIRED_QPK_SECTIONS) |sec| {
            for ([_][]const u8{ "LICENSE", "THIRD-PARTY-MLX.txt" }) |lic| {
                if (!tsvSectionContains(tsv, sec, lic)) {
                    const msg = try std.fmt.allocPrint(allocator, "packages/quickpack/qpk-paths.tsv section '{s}' missing '{s}'", .{ sec, lic });
                    defer allocator.free(msg);
                    try report.addFinding(allocator, "packages/quickpack/qpk-paths.tsv", 1, 1, ROW_ID, msg, sec);
                }
            }
        }
    } else {
        try report.addFinding(allocator, "packages/quickpack/qpk-paths.tsv", 1, 1, ROW_ID, "missing packages/quickpack/qpk-paths.tsv", "packages/quickpack/qpk-paths.tsv");
    }

    if (has_bindings_python) {
        try checkCopiedLicenseFile(allocator, files, "bindings/python/LICENSE", "LICENSE", root_license, report);
        try checkCopiedLicenseFile(allocator, files, "bindings/python/THIRD-PARTY-MLX.txt", "THIRD-PARTY-MLX.txt", root_mlx, report);
    }
}

/// Runs `MLX-ATTR`. Only a run over the whole Quicksilver repository calls it.
pub fn checkRepoTree(
    allocator: std.mem.Allocator,
    extra_files: []const walk.WalkedFile,
    mlx_kernel_names: []const []const u8,
    all_dirs: []const []u8,
    report: *root.Report,
) !void {
    var has_bindings_python = false;
    for (all_dirs) |d| {
        if (std.mem.eql(u8, d, "bindings/python")) {
            has_bindings_python = true;
            break;
        }
    }
    try checkFiles(allocator, extra_files, mlx_kernel_names, has_bindings_python, report);
}

fn makeMinimalCleanFiles(lic: []const u8, mlx_lic: []const u8) [6]walk.WalkedFile {
    const tsv =
        "metal_files\tLICENSE\n" ++
        "metal_files\tTHIRD-PARTY-MLX.txt\n" ++
        "cuda_files\tLICENSE\n" ++
        "cuda_files\tTHIRD-PARTY-MLX.txt\n" ++
        "hip_files\tLICENSE\n" ++
        "hip_files\tTHIRD-PARTY-MLX.txt\n" ++
        "rdna4_files\tLICENSE\n" ++
        "rdna4_files\tTHIRD-PARTY-MLX.txt\n" ++
        "qpk_archive\tLICENSE\n" ++
        "qpk_archive\tTHIRD-PARTY-MLX.txt\n";
    return .{
        .{ .rel_path = @constCast("LICENSE"), .bytes = @constCast(lic) },
        .{ .rel_path = @constCast("THIRD-PARTY-MLX.txt"), .bytes = @constCast(mlx_lic) },
        .{ .rel_path = @constCast("packages/quickpack/qpk-paths.tsv"), .bytes = @constCast(tsv) },
        .{ .rel_path = @constCast("bindings/python/LICENSE"), .bytes = @constCast(lic) },
        .{ .rel_path = @constCast("bindings/python/THIRD-PARTY-MLX.txt"), .bytes = @constCast(mlx_lic) },
        .{ .rel_path = @constCast("packages/mlx_stock_metal/jit/utils_preamble.metal"), .bytes = @constCast("// Copyright © 2025 Apple Inc.\n") },
    };
}

test "MLX-ATTR: clean tree passes, missing headers and packaging lists fail closed" {
    const a = std.testing.allocator;
    const names = [_][]const u8{ "steel_gemm_fused_nax.h", "sdpa_vector.h", "gemv.h" };
    const base = makeMinimalCleanFiles("Apache-2.0\n", "MIT Apple Inc.\n");

    // 1. Clean baseline + properly attributed derived Metal file + original Quicksilver file -> 0 findings.
    {
        var files: std.ArrayListUnmanaged(walk.WalkedFile) = .empty;
        defer files.deinit(a);
        try files.appendSlice(a, &base);
        try files.append(a, .{
            .rel_path = @constCast("packages/quickgroup-nax/kernels/qs_mlx_nax_gemm_fused.metal"),
            .bytes = @constCast("// Copyright © 2025 Apple Inc.\n// From MLX v0.33.0 mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h (MIT, see THIRD-PARTY-MLX.txt). Changes: none.\nkernel void k() {}\n"),
        });
        try files.append(a, .{
            .rel_path = @constCast("packages/quickgroup-nax/kernels/qs_mxfp.metal"),
            .bytes = @constCast("// SPDX-License-Identifier: Apache-2.0\n" ++
                "// 100% original Quicksilver MSL.\nkernel void k() {}\n"),
        });
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkFiles(a, files.items, &names, true, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 1b. Staged Zig package copy without bindings/python/ passes when root files & qpk-paths.tsv are present.
    {
        var rep: root.Report = .{};
        defer rep.deinit(a);
        const staged = [_]walk.WalkedFile{ base[0], base[1], base[2], base[5] };
        try checkFiles(a, &staged, &names, false, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 2. Mutant: Metal file includes MLX header without Apple copyright -> MLX-ATTR finding.
    {
        var files: std.ArrayListUnmanaged(walk.WalkedFile) = .empty;
        defer files.deinit(a);
        try files.appendSlice(a, &base);
        try files.append(a, .{
            .rel_path = @constCast("packages/quickgroup-ops/kernels/qs_mlx_compiled_act.metal"),
            .bytes = @constCast("// SPDX-License-Identifier: Apache-2.0\n" ++
                "#include \"mlx/backend/metal/kernels/unary_ops.h\"\n"),
        });
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkFiles(a, files.items, &names, true, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(ROW_ID, rep.findings.items[0].row_id);
    }

    // 3. Mutant: Metal file names upstream MLX kernel file (sdpa_vector.h) without header -> MLX-ATTR finding.
    {
        var files: std.ArrayListUnmanaged(walk.WalkedFile) = .empty;
        defer files.deinit(a);
        try files.appendSlice(a, &base);
        try files.append(a, .{
            .rel_path = @constCast("packages/quickgroup-ops/kernels/qs_ops_sdpa.qk.hpp"),
            .bytes = @constCast("// SPDX-License-Identifier: Apache-2.0\n" ++
                "// Matches sdpa_vector.h line-for-line\n"),
        });
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkFiles(a, files.items, &names, true, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(ROW_ID, rep.findings.items[0].row_id);
    }

    // 4. Mutant: packages/quickpack/qpk-paths.tsv drops THIRD-PARTY-MLX.txt from metal_files -> MLX-ATTR finding.
    {
        var files = base;
        files[2].bytes = @constCast(
            "metal_files\tLICENSE\n" ++
                "cuda_files\tLICENSE\ncuda_files\tTHIRD-PARTY-MLX.txt\n" ++
                "hip_files\tLICENSE\nhip_files\tTHIRD-PARTY-MLX.txt\n" ++
                "rdna4_files\tLICENSE\nrdna4_files\tTHIRD-PARTY-MLX.txt\n" ++
                "qpk_archive\tLICENSE\nqpk_archive\tTHIRD-PARTY-MLX.txt\n",
        );
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkFiles(a, &files, &names, true, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("packages/quickpack/qpk-paths.tsv", rep.findings.items[0].path);
    }

    // 5. Mutant: copied license file drifts from root -> MLX-ATTR finding.
    {
        var files = base;
        files[4].bytes = @constCast("stale copy\n");
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkFiles(a, &files, &names, true, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("bindings/python/THIRD-PARTY-MLX.txt", rep.findings.items[0].path);
    }
}

test "MLX-ATTR: a header outside kernels/ counts, and its package needs the MIT license and a NOTICE" {
    const a = std.testing.allocator;
    const names = [_][]const u8{"binary_ops.h"};
    const base = makeMinimalCleanFiles("Apache-2.0\n", "MIT Apple Inc.\n");
    const plain = "// SPDX-License-Identifier: Apache-2.0\n// Max as in MLX binary_ops.h\n";
    const named = "// Copyright © 2023-2024 Apple Inc.\n// Max as in MLX binary_ops.h (MIT)\n";
    const both = "package:\n  name: p\n  license: Apache-2.0 AND MIT\n";
    const notice = "Copyright © 2023-2026 Apple Inc.\nPermission is hereby granted, free of charge, to any person\n";
    const Case = struct { header: []const u8, license: []const u8, notice: ?[]const u8, found: ?enum { header, package } };
    for ([_][]const u8{ "packages/quickgroup-common/include/qs_math.h", "packages/qs_nonfinite/qs_nonfinite.h" }) |header| {
        const package = header[0 .. std.mem.indexOfScalarPos(u8, header, "packages/".len, '/').? + 1];
        const manifest = try std.fmt.allocPrint(a, "{s}quickpack.yaml", .{package});
        defer a.free(manifest);
        const notice_path = try std.fmt.allocPrint(a, "{s}NOTICE", .{package});
        defer a.free(notice_path);
        for ([_][]const u8{ header, manifest, notice_path }) |path| try std.testing.expect(wantsFileBytes(path));

        for ([_]Case{
            .{ .header = named, .license = both, .notice = notice, .found = null },
            .{ .header = plain, .license = both, .notice = notice, .found = .header },
            .{ .header = named, .license = "package:\n  license: Apache-2.0\n", .notice = notice, .found = .package },
            .{ .header = named, .license = both, .notice = null, .found = .package },
            .{ .header = named, .license = both, .notice = "Copyright © 2026 Somebody else\n", .found = .package },
            // A package without code from MLX needs neither.
            .{ .header = "// Quicksilver's own max\n", .license = "package:\n  license: Apache-2.0\n", .notice = null, .found = null },
        }) |case| {
            var files: std.ArrayListUnmanaged(walk.WalkedFile) = .empty;
            defer files.deinit(a);
            try files.appendSlice(a, &base);
            try files.append(a, .{ .rel_path = @constCast(header), .bytes = @constCast(case.header) });
            try files.append(a, .{ .rel_path = manifest, .bytes = @constCast(case.license) });
            if (case.notice) |text| try files.append(a, .{ .rel_path = notice_path, .bytes = @constCast(text) });
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try checkFiles(a, files.items, &names, true, &rep);
            try std.testing.expectEqual(@as(usize, if (case.found == null) 0 else 1), rep.findings.items.len);
            if (case.found) |found| try std.testing.expectEqualStrings(if (found == .header) header else manifest, rep.findings.items[0].path);
        }
    }
}

test "error-path: checkCopiedLicenseFile" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            const files = [_]walk.WalkedFile{.{
                .rel_path = @constCast("bindings/python/LICENSE"),
                .bytes = @constCast("mismatch\n"),
            }};
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try checkCopiedLicenseFile(a, &files, "bindings/python/LICENSE", "LICENSE", "Apache-2.0\n", &rep);
            try checkCopiedLicenseFile(a, &files, "bindings/python/THIRD-PARTY-MLX.txt", "THIRD-PARTY-MLX.txt", "MIT\n", &rep);
        }
    }.f, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: checkFiles" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            const names = [_][]const u8{"sdpa_vector.h"};
            const base = makeMinimalCleanFiles("Apache-2.0\n", "MIT Apple Inc.\n");
            var files: std.ArrayListUnmanaged(walk.WalkedFile) = .empty;
            defer files.deinit(a);
            try files.appendSlice(a, &base);
            try files.append(a, .{
                .rel_path = @constCast("packages/quickgroup-ops/kernels/qs_ops_sdpa.qk.hpp"),
                .bytes = @constCast("// Matches sdpa_vector.h\n"),
            });
            try files.append(a, .{
                .rel_path = @constCast("packages/quickgroup-ops/quickpack.yaml"),
                .bytes = @constCast("package:\n  license: Apache-2.0\n"),
            });
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try checkFiles(a, files.items, &names, true, &rep);
        }
    }.f, .{});
    try std.testing.expect(runs >= 4);
}

test "error-path: checkRepoTree" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            const names = [_][]const u8{"sdpa_vector.h"};
            const base = makeMinimalCleanFiles("Apache-2.0\n", "MIT Apple Inc.\n");
            var files: std.ArrayListUnmanaged(walk.WalkedFile) = .empty;
            defer files.deinit(a);
            try files.appendSlice(a, &base);
            try files.append(a, .{
                .rel_path = @constCast("packages/quickgroup-ops/kernels/qs_ops_sdpa.qk.hpp"),
                .bytes = @constCast("// Matches sdpa_vector.h\n"),
            });
            var dirs = [_][]u8{@constCast("bindings/python")};
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try checkRepoTree(a, files.items, &names, &dirs, &rep);
        }
    }.f, .{});
    try std.testing.expect(runs >= 4);
}
