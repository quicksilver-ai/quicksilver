// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `packages/quicktok`.
//!
//! Steps:
//! - `zig build test`                                          -> pure-Zig unit tests
//! - `zig build tsan-test`                                     -> pure-Zig unit & concurrency tests under TSan
//! - `zig build golden-driver`                                 -> install NDJSON golden-driver CLI
//! - `zig build golden-test -Dquicktok-golden-manifest=<path>` -> replay real-model golden manifest

const std = @import("std");

pub const MISSING_ADAPTER_MSG = "mlx_serve_text adapter not fetched; run scripts/quicktok/fetch-adapter.sh";
pub const OUT_OF_DATE_ADAPTER_MSG = "mlx_serve_text adapter is out of date; run scripts/quicktok/fetch-adapter.sh";

const NOT_INSTALLED_MSG = "mlx_serve_text is not installed; run `qpk install` in your project";

pub const VERIFIED_LOCK_STAMP = ".verified.lock";
const STAGED_LIB_SUFFIX = ".quickpack/libs/mlx_serve_text";
/// Where `qpk` puts the tokenizer code beside a package that it installed from this repository.
/// The layout belongs to `lockInstallPath` in `packages/quickpack/src/store.zig`.
const INSTALLED_DIR = "../../../mlx_serve_text";

/// The tokenizer code for a package in `packages/<name>` when `-Dquicktok-mlx-serve-dir` is not set. `qpk` writes its manifest
/// at the root of an installed tree; a checkout has no such file and uses the copy of `fetch-adapter.sh`.
pub fn defaultAdapterDir(b: *std.Build) []const u8 {
    const checkout = "../../.quickpack/quicktok/.quickpack/libs/mlx_serve_text";
    const marker = b.root.join(b.allocator, "../../.quickpack-adapted.yaml") catch @panic("OOM");
    _ = marker.root_dir.handle.statFile(b.graph.io, marker.sub_path, .{}) catch return checkout;
    return INSTALLED_DIR;
}

pub const AdapterExport = struct {
    name: []const u8,
    rel_path: []const u8,
};

pub const ADAPTER_EXPORTS = [_]AdapterExport{
    .{ .name = "load", .rel_path = "src/sdk/tokenizer/load.zig" },
    .{ .name = "tokenizer", .rel_path = "src/sdk/tokenizer/tokenizer.zig" },
    .{ .name = "nfc", .rel_path = "src/sdk/tokenizer/nfc.zig" },
    .{ .name = "unicode_cat", .rel_path = "src/sdk/tokenizer/unicode_cat.zig" },
    .{ .name = "log", .rel_path = "src/sdk/util/log.zig" },
    .{ .name = "template", .rel_path = "src/host/chat/template/template.zig" },
    .{ .name = "tools_parse", .rel_path = "src/host/chat/tools/parse.zig" },
    .{ .name = "tools_schema", .rel_path = "src/host/chat/tools/schema.zig" },
    .{ .name = "tools_choice", .rel_path = "src/host/chat/tools/tool_choice.zig" },
    .{ .name = "tools_json_infer", .rel_path = "src/host/chat/tools/json_infer.zig" },
    .{ .name = "tools_markup_trim", .rel_path = "src/host/chat/tools/markup_trim.zig" },
    .{ .name = "stream_gate", .rel_path = "src/host/chat/reasoning/stream_gate.zig" },
    .{ .name = "think_tags", .rel_path = "src/host/chat/reasoning/think_tags.zig" },
    .{ .name = "muse", .rel_path = "src/host/chat/reasoning/muse.zig" },
    .{ .name = "inkling", .rel_path = "src/host/chat/reasoning/inkling.zig" },
};

const ADAPTER_ENTRY_SOURCE = blk: {
    var src: []const u8 = "";
    for (ADAPTER_EXPORTS) |exp| {
        src = src ++ "pub const " ++ exp.name ++ " = @import(\"mlx_serve/" ++ exp.rel_path ++ "\");\n";
    }
    break :blk src;
};

/// Single-owner builder for the `qpk`-materialized `mlx_serve_text` vendor adapter,
/// shared by root `build.zig`, `packages/quicktok/build.zig`, and `packages/quickserve/build.zig`.
/// Verifies required source files and (when pointing at a `.quickpack/quicktok` staging tree)
/// compares `.verified.lock` against `lock_path`, reporting an actionable refresh message when
/// missing or out of date.
pub fn createMlxServeTextModule(
    b: *std.Build,
    dir_path: []const u8,
    lock_path: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: bool,
    out_err: ?*[]const u8,
) ?*std.Build.Module {
    const Helpers = struct {
        fn lazyPath(builder: anytype, path: []const u8) std.Build.LazyPath {
            return if (std.fs.path.isAbsolute(path))
                .{ .cwd_relative = path }
            else
                builder.path(path);
        }

        fn fileExists(builder: anytype, path: []const u8) bool {
            if (std.fs.path.isAbsolute(path)) {
                std.Io.Dir.accessAbsolute(builder.graph.io, path, .{}) catch return false;
                return true;
            }
            const joined = builder.root.join(builder.allocator, path) catch return false;
            _ = joined.root_dir.handle.statFile(builder.graph.io, joined.sub_path, .{}) catch return false;
            return true;
        }

        fn loadBytes(builder: anytype, path: []const u8) ?[]u8 {
            if (std.fs.path.isAbsolute(path)) {
                return std.Io.Dir.cwd().readFileAlloc(builder.graph.io, path, builder.allocator, .limited(4 * 1024 * 1024)) catch null;
            }
            const joined = builder.root.join(builder.allocator, path) catch return null;
            return joined.root_dir.handle.readFileAlloc(builder.graph.io, joined.sub_path, builder.allocator, .limited(4 * 1024 * 1024)) catch null;
        }
    };

    const sentinel = std.fs.path.join(b.allocator, &.{ dir_path, ADAPTER_EXPORTS[0].rel_path }) catch {
        b.graph.poisonCache();
        if (out_err) |e| e.* = MISSING_ADAPTER_MSG;
        return null;
    };
    if (!Helpers.fileExists(b, sentinel)) {
        b.graph.poisonCache();
        if (out_err) |e| e.* = if (std.mem.eql(u8, dir_path, INSTALLED_DIR)) NOT_INSTALLED_MSG else MISSING_ADAPTER_MSG;
        return null;
    }

    for (ADAPTER_EXPORTS) |exp| {
        const full = std.fs.path.join(b.allocator, &.{ dir_path, exp.rel_path }) catch {
            b.graph.poisonCache();
            if (out_err) |e| e.* = OUT_OF_DATE_ADAPTER_MSG;
            return null;
        };
        if (!Helpers.fileExists(b, full)) {
            b.graph.poisonCache();
            if (out_err) |e| e.* = OUT_OF_DATE_ADAPTER_MSG;
            return null;
        }
        b.dependOnFileMetadata(Helpers.lazyPath(b, full));
    }

    const trimmed_dir = std.mem.trimEnd(u8, dir_path, "/\\");
    if (std.mem.endsWith(u8, trimmed_dir, STAGED_LIB_SUFFIX)) {
        const prefix_raw = trimmed_dir[0 .. trimmed_dir.len - STAGED_LIB_SUFFIX.len];
        const staging_dir = std.mem.trimEnd(u8, prefix_raw, "/\\");
        const stamp_path = if (staging_dir.len == 0)
            VERIFIED_LOCK_STAMP
        else
            std.fs.path.join(b.allocator, &.{ staging_dir, VERIFIED_LOCK_STAMP }) catch {
                b.graph.poisonCache();
                if (out_err) |e| e.* = OUT_OF_DATE_ADAPTER_MSG;
                return null;
            };

        const expected_lock = Helpers.loadBytes(b, lock_path) orelse {
            b.graph.poisonCache();
            if (out_err) |e| e.* = OUT_OF_DATE_ADAPTER_MSG;
            return null;
        };
        b.dependOnFileContents(Helpers.lazyPath(b, lock_path));

        const stamped_lock = Helpers.loadBytes(b, stamp_path) orelse {
            b.graph.poisonCache();
            if (out_err) |e| e.* = OUT_OF_DATE_ADAPTER_MSG;
            return null;
        };
        if (!std.mem.eql(u8, expected_lock, stamped_lock)) {
            b.graph.poisonCache();
            if (out_err) |e| e.* = OUT_OF_DATE_ADAPTER_MSG;
            return null;
        }
        b.dependOnFileContents(Helpers.lazyPath(b, stamp_path));
    }

    const wf = b.addWriteFiles();
    _ = wf.addCopyDirectory(Helpers.lazyPath(b, dir_path), "mlx_serve", .{});
    _ = wf.add(
        "mlx_serve/src/sdk/quant/gguf/claim.zig",
        "// Unused GGUF stub for mlx-serve parseTokenizerContent.\npub fn sidecar(_: anytype, _: anytype, _: []const u8, _: anytype) !?[]u8 { return null; }\n",
    );
    _ = wf.add(
        "mlx_serve/src/sdk/util/err_name.zig",
        "// Unused test-only stub for mlx-serve shared.zig.\n",
    );
    const entry = wf.add("mlx_serve_text.zig", ADAPTER_ENTRY_SOURCE);
    return b.createModule(.{
        .root_source_file = entry,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const adapter_dir = b.option(
        []const u8,
        "quicktok-mlx-serve-dir",
        "Path to materialized mlx_serve_text adapter directory",
    ) orelse defaultAdapterDir(b);

    const test_step = b.step("test", "Run pure-Zig quicktok unit tests");
    const tsan_step = b.step("tsan-test", "Run pure-Zig quicktok concurrency tests under ThreadSanitizer");
    const driver_step = b.step("golden-driver", "Build and install quicktok-golden-driver NDJSON CLI");
    const golden_step = b.step("golden-test", "Replay real-model golden_manifest.json through pure-Zig quicktok (requires -Dquicktok-golden-manifest)");

    var adapter_err: []const u8 = MISSING_ADAPTER_MSG;
    const mlx_serve_mod = createMlxServeTextModule(b, adapter_dir, "quickpack.lock", target, optimize, false, &adapter_err) orelse {
        const fail = b.addFail(adapter_err);
        test_step.dependOn(&fail.step);
        tsan_step.dependOn(&fail.step);
        driver_step.dependOn(&fail.step);
        golden_step.dependOn(&fail.step);
        return;
    };
    const mlx_serve_tsan_mod = createMlxServeTextModule(b, adapter_dir, "quickpack.lock", target, optimize, true, null).?;

    const fsopen_mod = b.createModule(.{
        .root_source_file = b.path("../fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qsyaml_mod = b.createModule(.{
        .root_source_file = b.path("../qsyaml/src/qsyaml.zig"),
        .target = target,
        .optimize = optimize,
    });
    const quickformats_mod = b.createModule(.{
        .root_source_file = b.path("../quickformats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    });

    const quicktok_mod = b.addModule("quicktok", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "quickformats", .module = quickformats_mod },
            .{ .name = "mlx_serve_text", .module = mlx_serve_mod },
        },
    });

    const unit_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicktok", .module = quicktok_mod },
            .{ .name = "quickformats", .module = quickformats_mod },
        },
    });
    const unit_tests = b.addTest(.{
        .name = "quicktok-test",
        .root_module = unit_mod,
    });
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);

    const tsan_fsopen_mod = b.createModule(.{
        .root_source_file = b.path("../fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    const tsan_qsyaml_mod = b.createModule(.{
        .root_source_file = b.path("../qsyaml/src/qsyaml.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = true,
    });
    const tsan_quickformats_mod = b.createModule(.{
        .root_source_file = b.path("../quickformats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = tsan_fsopen_mod },
            .{ .name = "qsyaml", .module = tsan_qsyaml_mod },
        },
    });
    const tsan_quicktok_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = tsan_fsopen_mod },
            .{ .name = "qsyaml", .module = tsan_qsyaml_mod },
            .{ .name = "quickformats", .module = tsan_quickformats_mod },
            .{ .name = "mlx_serve_text", .module = mlx_serve_tsan_mod },
        },
    });
    const tsan_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicktok", .module = tsan_quicktok_mod },
            .{ .name = "quickformats", .module = tsan_quickformats_mod },
        },
    });
    const tsan_tests = b.addTest(.{
        .name = "quicktok-tsan-test",
        .root_module = tsan_mod,
    });
    tsan_step.dependOn(&b.addRunArtifact(tsan_tests).step);

    const driver_mod = b.createModule(.{
        .root_source_file = b.path("src/golden_driver.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicktok", .module = quicktok_mod },
        },
    });
    const driver_exe = b.addExecutable(.{
        .name = "quicktok-golden-driver",
        .root_module = driver_mod,
    });
    driver_step.dependOn(&b.addInstallArtifact(driver_exe, .{}).step);

    const golden_manifest_opt = b.option(
        []const u8,
        "quicktok-golden-manifest",
        "Path to golden_manifest.json produced by scripts/quicktok/gen_golden.py (required for golden-test)",
    );
    if (golden_manifest_opt) |manifest_path| {
        const golden_opts = b.addOptions();
        golden_opts.addOption([]const u8, "golden_manifest_path", manifest_path);
        const golden_mod = b.createModule(.{
            .root_source_file = b.path("src/golden_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "fsopen", .module = fsopen_mod },
                .{ .name = "quicktok", .module = quicktok_mod },
                .{ .name = "quicktok_golden_opts", .module = golden_opts.createModule() },
            },
        });
        const golden_tests = b.addTest(.{
            .name = "quicktok-golden-test",
            .root_module = golden_mod,
        });
        const run_golden = b.addRunArtifact(golden_tests);
        run_golden.has_side_effects = true;
        golden_step.dependOn(&run_golden.step);
    } else {
        golden_step.dependOn(&b.addFail("-Dquicktok-golden-manifest=<path> is required for golden-test").step);
    }
}
