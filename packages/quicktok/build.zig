// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `packages/quicktok`.
//!
//! Steps:
//! - `zig build test`                                          -> pure-Zig unit tests
//! - `zig build tsan-test`                                     -> pure-Zig unit & concurrency tests under TSan
//! - `zig build golden-driver`                                 -> install NDJSON golden-driver CLI
//! - `zig build golden-test -Dquicktok-golden-manifest=<path>` -> replay real-model golden manifest

const std = @import("std");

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

    const test_step = b.step("test", "Run pure-Zig quicktok unit tests");
    const tsan_step = b.step("tsan-test", "Run pure-Zig quicktok concurrency tests under ThreadSanitizer");
    const driver_step = b.step("golden-driver", "Build and install quicktok-golden-driver NDJSON CLI");
    const golden_step = b.step("golden-test", "Replay real-model golden_manifest.json through pure-Zig quicktok (requires -Dquicktok-golden-manifest)");

    const mlx_serve_mod = createMlxServeTextModule(b, adapter_dir, target, optimize, false) orelse {
        const fail = b.addFail(MISSING_ADAPTER_MSG);
        test_step.dependOn(&fail.step);
        tsan_step.dependOn(&fail.step);
        driver_step.dependOn(&fail.step);
        golden_step.dependOn(&fail.step);
        return;
    };
    const mlx_serve_tsan_mod = createMlxServeTextModule(b, adapter_dir, target, optimize, true).?;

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
