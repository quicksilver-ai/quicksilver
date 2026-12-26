// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `quickserve`.
//!
//! Artifacts:
//! - `zig build`                   -> installs `zig-out/bin/qsrv`
//! - `zig build test`              -> runs headless CPU unit + fake-engine HTTP loopback tests
//! - `zig build tsan-test`         -> runs quickserve tests under ThreadSanitizer
//! - `zig build quicktok-test`     -> runs quickserve HTTP tests backed by pure-Zig quicktok
//! - `zig build quicktok-tsan-test`-> runs quickserve+quicktok tests under ThreadSanitizer

const std = @import("std");
const quickdevice_build = @import("quickdevice");

const MISSING_ADAPTER_MSG = "mlx_serve_text adapter not fetched; run scripts/quicktok/fetch-adapter.sh";

fn createMlxServeTextModule(
    b: *std.Build,
    dir_path: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: bool,
) ?*std.Build.Module {
    const sentinel = std.fs.path.join(b.allocator, &.{ dir_path, "src/sdk/tokenizer/load.zig" }) catch return null;
    const exists = if (std.fs.path.isAbsolute(sentinel)) blk: {
        std.Io.Dir.accessAbsolute(b.graph.io, sentinel, .{}) catch break :blk false;
        break :blk true;
    } else blk: {
        const joined = b.root.join(b.allocator, sentinel) catch break :blk false;
        _ = joined.root_dir.handle.statFile(b.graph.io, joined.sub_path, .{}) catch break :blk false;
        break :blk true;
    };
    if (!exists) {
        b.graph.poisonCache();
        return null;
    }
    b.dependOnFileMetadata(if (std.fs.path.isAbsolute(sentinel)) .{ .cwd_relative = sentinel } else b.path(sentinel));

    const wf = b.addWriteFiles();
    const lp: std.Build.LazyPath = if (std.fs.path.isAbsolute(dir_path))
        .{ .cwd_relative = dir_path }
    else
        b.path(dir_path);
    _ = wf.addCopyDirectory(lp, "mlx_serve", .{});
    _ = wf.add(
        "mlx_serve/src/sdk/quant/gguf/claim.zig",
        "// Unused GGUF stub for mlx-serve parseTokenizerContent.\npub fn sidecar(_: anytype, _: anytype, _: []const u8, _: anytype) !?[]u8 { return null; }\n",
    );
    _ = wf.add(
        "mlx_serve/src/sdk/util/err_name.zig",
        "// Unused test-only stub for mlx-serve shared.zig.\n",
    );
    const entry = wf.add(
        "mlx_serve_text.zig",
        \\pub const tokenizer = @import("mlx_serve/src/sdk/tokenizer/tokenizer.zig");
        \\pub const load = @import("mlx_serve/src/sdk/tokenizer/load.zig");
        \\pub const nfc = @import("mlx_serve/src/sdk/tokenizer/nfc.zig");
        \\pub const unicode_cat = @import("mlx_serve/src/sdk/tokenizer/unicode_cat.zig");
        \\pub const log = @import("mlx_serve/src/sdk/util/log.zig");
        \\pub const template = @import("mlx_serve/src/host/chat/template/template.zig");
        \\pub const tools_parse = @import("mlx_serve/src/host/chat/tools/parse.zig");
        \\pub const tools_schema = @import("mlx_serve/src/host/chat/tools/schema.zig");
        \\pub const tools_choice = @import("mlx_serve/src/host/chat/tools/tool_choice.zig");
        \\pub const tools_json_infer = @import("mlx_serve/src/host/chat/tools/json_infer.zig");
        \\pub const tools_markup_trim = @import("mlx_serve/src/host/chat/tools/markup_trim.zig");
        \\pub const stream_gate = @import("mlx_serve/src/host/chat/reasoning/stream_gate.zig");
        \\pub const think_tags = @import("mlx_serve/src/host/chat/reasoning/think_tags.zig");
        \\pub const muse = @import("mlx_serve/src/host/chat/reasoning/muse.zig");
        \\pub const inkling = @import("mlx_serve/src/host/chat/reasoning/inkling.zig");
        \\
    );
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
    ) orelse "../../.quickpack/quicktok/.quickpack/libs/mlx_serve_text";

    const test_step = b.step("test", "Run headless CPU unit and loopback HTTP tests for quickserve");
    const tsan_step = b.step("tsan-test", "Run quickserve concurrency tests under ThreadSanitizer");
    const qt_test_step = b.step("quicktok-test", "Run quickserve HTTP tests backed by pure-Zig quicktok");
    const qt_tsan_step = b.step("quicktok-tsan-test", "Run quickserve HTTP tests backed by pure-Zig quicktok under ThreadSanitizer");

    const mlx_serve_mod = createMlxServeTextModule(b, adapter_dir, target, optimize, false) orelse {
        const fail = b.addFail(MISSING_ADAPTER_MSG);
        b.getInstallStep().dependOn(&fail.step);
        test_step.dependOn(&fail.step);
        tsan_step.dependOn(&fail.step);
        qt_test_step.dependOn(&fail.step);
        qt_tsan_step.dependOn(&fail.step);
        return;
    };
    const mlx_serve_tsan_mod = createMlxServeTextModule(b, adapter_dir, target, optimize, true).?;

    const fsopen_dep = b.dependency("fsopen", .{ .target = target, .optimize = optimize });
    const qsyaml_dep = b.dependency("qsyaml", .{ .target = target, .optimize = optimize });
    const qsenv_dep = b.dependency("qsenv", .{ .target = target, .optimize = optimize });
    const qslifecycle_dep = b.dependency("qslifecycle", .{ .target = target, .optimize = optimize });
    const qdev_dep = b.dependency("quickdevice", .{ .target = target, .optimize = optimize });
    const qpk_dep = b.dependency("quickpack", .{ .target = target, .optimize = optimize });
    const qterm_dep = b.dependency("quickterm", .{ .target = target, .optimize = optimize });

    const fsopen_mod = fsopen_dep.module("fsopen");
    const plugin_boundary_mod = fsopen_dep.module("plugin_boundary");
    const qsyaml_mod = qsyaml_dep.module("qsyaml");
    const qsenv_mod = qsenv_dep.module("qsenv");
    const qslifecycle_mod = qslifecycle_dep.module("qslifecycle");
    const qdev_mod = qdev_dep.module("quickdevice");
    const qpl_mod = qpk_dep.module("quickpack_lookup");
    const qterm_mod = qterm_dep.module("quickterm");

    const builtin_recipes_mod = quickdevice_build.addBuiltinRecipesModule(b, "../../recipes", target, optimize);

    const qe_mod = b.createModule(.{
        .root_source_file = b.path("../quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    });
    const qst_mod = b.createModule(.{
        .root_source_file = b.path("../quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const qf_mod = b.createModule(.{
        .root_source_file = b.path("../quickformats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    });
    const qt_mod = b.createModule(.{
        .root_source_file = b.path("../quicktok/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "mlx_serve_text", .module = mlx_serve_mod },
        },
    });

    const qs_serve_mod = b.addModule("quickserve", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quicktok", .module = qt_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "builtin_recipes", .module = builtin_recipes_mod },
        },
    });

    const qsrv_build_opts_mod = blk_opts: {
        const gen = b.addSystemCommand(&.{ "/bin/sh", "-c", quickdevice_build.RESOLVE_GIT_REV_SH, "resolve-git-rev.sh", "qsrv" });
        gen.setName("qsrv-build-opts");
        gen.has_side_effects = true;
        gen.addDirectoryArg(b.path("."));
        const out_file = gen.addOutputFileArg("qsrv_build_opts.zig");
        gen.addFileArg(b.path("quickpack.yaml"));
        if (b.option([]const u8, "qsrv-commit", "Override git commit recorded in `qsrv --version`")) |explicit| {
            gen.addArg(explicit);
        }
        break :blk_opts b.createModule(.{
            .root_source_file = out_file,
            .target = target,
            .optimize = optimize,
        });
    };
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quicktok", .module = qt_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsrv_build_opts", .module = qsrv_build_opts_mod },
        },
    });
    const exe = b.addExecutable(.{
        .name = "qsrv",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const unit_tests = b.addTest(.{
        .name = "quickserve-unit-test",
        .root_module = qs_serve_mod,
    });
    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const suite_tests = b.addTest(.{
        .name = "quickserve-test",
        .root_module = suite_mod,
    });

    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    test_step.dependOn(&b.addRunArtifact(suite_tests).step);

    // Leaf dependencies (`fsopen`, `qslifecycle`, `qsyaml`, `qsenv`, `quickdevice`,
    // `quickpack_lookup`, `quickterm`) leave `sanitize_thread = null` so they inherit
    // TSan from the TSan test roots without duplicating `fsopen.zig` across two modules.
    const tsan_qe_mod = b.createModule(.{
        .root_source_file = b.path("../quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    });
    const tsan_qst_mod = b.createModule(.{
        .root_source_file = b.path("../quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const tsan_qt_mod = b.createModule(.{
        .root_source_file = b.path("../quicktok/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "mlx_serve_text", .module = mlx_serve_tsan_mod },
        },
    });
    const tsan_serve_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "quickengine", .module = tsan_qe_mod },
            .{ .name = "quickstream", .module = tsan_qst_mod },
            .{ .name = "quicktok", .module = tsan_qt_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "builtin_recipes", .module = builtin_recipes_mod },
        },
    });
    const tsan_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickserve", .module = tsan_serve_mod },
            .{ .name = "quickengine", .module = tsan_qe_mod },
            .{ .name = "quickstream", .module = tsan_qst_mod },
            .{ .name = "quicktok", .module = tsan_qt_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const tsan_tests = b.addTest(.{
        .name = "quickserve-tsan-test",
        .root_module = tsan_suite_mod,
    });
    tsan_step.dependOn(&b.addRunArtifact(tsan_tests).step);

    const qt_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/quicktok_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quicktok", .module = qt_mod },
        },
    });
    const qt_tests = b.addTest(.{
        .name = "quickserve-quicktok-test",
        .root_module = qt_suite_mod,
    });
    const run_qt = b.addRunArtifact(qt_tests);
    run_qt.has_side_effects = true;
    qt_test_step.dependOn(&run_qt.step);

    const qt_tsan_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/quicktok_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickserve", .module = tsan_serve_mod },
            .{ .name = "quickengine", .module = tsan_qe_mod },
            .{ .name = "quicktok", .module = tsan_qt_mod },
        },
    });
    const qt_tsan_tests = b.addTest(.{
        .name = "quickserve-quicktok-tsan-test",
        .root_module = qt_tsan_suite_mod,
    });
    const run_qt_tsan = b.addRunArtifact(qt_tsan_tests);
    run_qt_tsan.has_side_effects = true;
    qt_tsan_step.dependOn(&run_qt_tsan.step);
}
