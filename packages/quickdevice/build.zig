//! Standalone Zig 0.17.1 build for `quickdevice`.
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickdevice.{dylib,so}`, `libquickdevice.a`, `bin/quickdevice`, and `include/quickdevice.h`
//! - `zig build shared` -> installs `libquickdevice.{dylib,so}` + C header
//! - `zig build static` -> installs `libquickdevice.a` + C header
//! - `zig build cli`    -> installs `bin/quickdevice` CLI
//! - `zig build test`   -> runs full headless CPU unit tests (0 Metal device calls)

const std = @import("std");

/// Build-script-time access to the single-owner backend extension catalog (#787).
pub const backend_catalog = @import("src/backend_catalog.zig");

/// Single authoritative Objective-C compile flags shared across `.m` translation units
/// outside `qd_observe.m` (notably root `src/c/qs_metal.m`). Forces inclusion of
/// `qs_no_env.h` (no direct env reads) and `qs_no_observe.h` (no direct capability observation).
pub const OBJC_BASE_FLAGS = [_][]const u8{
    "-O2",
    "-fobjc-arc",
    "-Wall",
    "-Wextra",
};

/// Build Objective-C compile flags for the single hardware observer (`qd_observe.m`):
/// forces `-include <qs_no_env.h>` only (without `qs_no_observe.h`).
pub fn objcObserverFlags(
    b: *std.Build,
    header_root: std.Build.Cache.Path,
) []const []const u8 {
    const env_hdr = header_root.joinString(b.allocator, "src/c/qs_no_env.h") catch @panic("OOM");
    return std.mem.concat(b.allocator, []const u8, &.{
        &OBJC_BASE_FLAGS,
        &.{ "-include", env_hdr },
    }) catch @panic("OOM");
}

/// Build the shared Objective-C compile flags with `-include <qs_no_env.h>` and
/// `-include <qs_no_observe.h>` resolved against `header_root` so Zig's C cache scanner
/// and clang find the exact headers in root, standalone package, and external consumer builds.
pub fn objcFlags(
    b: *std.Build,
    header_root: std.Build.Cache.Path,
    header_rel_path: []const u8,
    enable_test_probes: bool,
) []const []const u8 {
    const env_hdr = header_root.joinString(b.allocator, header_rel_path) catch @panic("OOM");
    const obs_hdr = header_root.joinString(b.allocator, "src/c/qs_no_observe.h") catch @panic("OOM");
    const extra: []const []const u8 = if (enable_test_probes)
        &.{ "-include", env_hdr, "-include", obs_hdr, "-DQS_ENABLE_TEST_PROBES=1" }
    else
        &.{ "-include", env_hdr, "-include", obs_hdr };
    return std.mem.concat(b.allocator, []const u8, &.{ &OBJC_BASE_FLAGS, extra }) catch @panic("OOM");
}

/// Build the shared Objective-C compile flags from a `quickdevice` dependency, keeping the
/// `src/c/qs_no_env.h` and `src/c/qs_no_observe.h` paths owned exclusively inside
/// `packages/quickdevice/build.zig`.
pub fn objcFlagsForDep(
    b: *std.Build,
    qdev_dep: *std.Build.Dependency,
    enable_test_probes: bool,
) []const []const u8 {
    return objcFlags(b, qdev_dep.builder.root, "src/c/qs_no_env.h", enable_test_probes);
}

fn attachObserverMetal(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    mod.addIncludePath(b.path("src/c"));
    if (target.result.os.tag == .macos) {
        if (b.graph.host.result.os.tag == .macos and !target.query.isNative()) {
            const sdk = std.zig.system.darwin.getSdk(b.allocator, b.graph.io, &target.result) orelse
                std.debug.panic(
                    "quickdevice: macOS SDK lookup (xcrun --show-sdk-path) failed while configuring non-native macOS target {s}",
                    .{target.query.zigTriple(b.allocator) catch "macos"},
                );
            mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "System", "Library", "Frameworks" }) });
            mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr", "include" }) });
            mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ sdk, "usr", "lib" }) });
        }
        mod.addCSourceFile(.{
            .file = b.path("src/c/qd_observe.m"),
            .flags = objcObserverFlags(b, b.root),
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
    }
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Pure-Zig (std-only, zero libc/Metal) shared C-ABI last-error module (quickdevice + ext).
    const cabi_error_mod = b.addModule("cabi_error", .{
        .root_source_file = b.path("src/cabi_error.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Zero-import single-owner backend extension catalog module (#787).
    const backend_catalog_mod = b.addModule("backend_catalog", .{
        .root_source_file = b.path("src/backend_catalog.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Single strict-subset YAML owner (`qsyaml`: std-only).
    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_mod = qsyaml_dep.module("qsyaml");

    // Leaf environment owner (`qsenv`: std + libc only).
    const qsenv_dep = b.dependency("qsenv", .{
        .target = target,
        .optimize = optimize,
    });
    const qsenv_mod = qsenv_dep.module("qsenv");

    // Pure-Zig (std-only, zero libc/Metal) unified device matcher module.
    const devmatch_mod = b.addModule("devmatch", .{
        .root_source_file = b.path("src/devmatch.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
        },
    });

    // Leaf filesystem owner (`fsopen`: std + libc only).
    const fsopen_dep = b.dependency("fsopen", .{
        .target = target,
        .optimize = optimize,
    });
    const fsopen_mod = fsopen_dep.module("fsopen");

    // Single-owner hardware observer module (`qd_observe`: layout-pinned against qd_observe.h).
    const qd_observe_tc = b.addTranslateC(.{
        .root_source_file = b.path("src/c/qd_observe.h"),
        .target = target,
        .optimize = optimize,
    });
    const qd_observe_c_mod = qd_observe_tc.createModule();
    const qd_observe_mod = b.addModule("qd_observe", .{
        .root_source_file = b.path("src/observe.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qd_observe_c", .module = qd_observe_c_mod },
        },
    });
    attachObserverMetal(b, qd_observe_mod, target);

    // Pure-Zig (zero I/O, zero ObjC) single-owner hardware capability rule module.
    const capability_mod = b.addModule("capability", .{
        .root_source_file = b.path("src/capability.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qd_observe", .module = qd_observe_mod },
        },
    });

    const qd_mod = b.addModule("quickdevice", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qd_observe", .module = qd_observe_mod },
            .{ .name = "capability", .module = capability_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
        },
    });

    const qd_cabi_mod = b.createModule(.{
        .root_source_file = b.path("src/c_abi_lib.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
        },
    });

    const static_lib = b.addLibrary(.{
        .name = "quickdevice",
        .linkage = .static,
        .root_module = qd_cabi_mod,
    });

    // Export-controlled shared library (#863): only `qs_device_*` symbols may be exported so
    // linker-synthesized symbols such as `___dso_handle` / `__mh_dylib_header` are never
    // leaked into the dynamic symbol table (which breaks linking C++ consumers on macOS).
    const shared_lib_path: std.Build.LazyPath = blk: {
        if (target.result.os.tag == .macos and b.graph.host.result.os.tag == .macos) {
            const shared_archive = b.addLibrary(.{
                .name = "quickdevice_shared_obj",
                .linkage = .static,
                .root_module = qd_cabi_mod,
            });
            shared_archive.bundle_compiler_rt = true;
            if (optimize == .debug or optimize == .safe) shared_archive.bundle_ubsan_rt = true;

            const exp_wf = b.addWriteFiles();
            const exp_list = exp_wf.add("quickdevice.exports", "_qs_device_*\n");
            const link_cmd = b.addSystemCommand(&.{ "/usr/bin/clang", "-dynamiclib" });
            const arch_arg: []const u8 = switch (target.result.cpu.arch) {
                .aarch64 => "arm64",
                .x86_64 => "x86_64",
                else => @tagName(target.result.cpu.arch),
            };
            link_cmd.addArgs(&.{ "-arch", arch_arg });
            link_cmd.addPrefixedArtifactArg("-Wl,-force_load,", shared_archive);
            link_cmd.addPrefixedFileArg("-Wl,-exported_symbols_list,", exp_list);
            link_cmd.addArgs(&.{
                "-install_name",
                "@rpath/libquickdevice.dylib",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-lobjc",
                "-o",
            });
            break :blk link_cmd.addOutputFileArg("libquickdevice.dylib");
        }
        const shared_lib = b.addLibrary(.{
            .name = "quickdevice",
            .linkage = .dynamic,
            .root_module = qd_cabi_mod,
        });
        if (target.result.os.tag == .linux) {
            const vs_wf = b.addWriteFiles();
            const vs_file = vs_wf.add("quickdevice.map", "{\n  global:\n    qs_device_*;\n  local:\n    *;\n};\n");
            shared_lib.setVersionScript(vs_file);
        }
        break :blk shared_lib.getEmittedBin();
    };

    const cli_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
        },
    });
    const cli_exe = b.addExecutable(.{
        .name = "quickdevice",
        .root_module = cli_mod,
    });

    // Export the CLI executable and shared library as named lazy paths so dependents
    // (such as `packages/quickpack` and the repo root) do not collide across the three
    // artifacts that share the name `quickdevice`.
    b.addNamedLazyPath("quickdevice-cli", cli_exe.getEmittedBin());
    b.addNamedLazyPath("quickdevice-shared", shared_lib_path);
    b.addNamedLazyPath("quickdevice-header", b.path("include/quickdevice.h"));

    const shared_filename = b.fmt("libquickdevice{s}", .{target.result.dynamicLibSuffix()});
    const install_shared = b.addInstallFileWithDir(shared_lib_path, .lib, shared_filename);
    const install_static = b.addInstallArtifact(static_lib, .{});
    const install_cli = b.addInstallArtifact(cli_exe, .{});
    const install_header = b.addInstallFile(b.path("include/quickdevice.h"), "include/quickdevice.h");

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);
    b.getInstallStep().dependOn(&install_cli.step);
    b.getInstallStep().dependOn(&install_header.step);

    const shared_step = b.step("shared", "Build and install libquickdevice shared library and C header");
    shared_step.dependOn(&install_shared.step);
    shared_step.dependOn(&install_header.step);

    const static_step = b.step("static", "Build and install libquickdevice static library and C header");
    static_step.dependOn(&install_static.step);
    static_step.dependOn(&install_header.step);

    const cli_step = b.step("cli", "Build and install the quickdevice CLI binary");
    cli_step.dependOn(&install_cli.step);

    const unit_tests = b.addTest(.{
        .name = "quickdevice-unit-test",
        .root_module = qd_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const suite_mod = b.addModule("quickdevice_tests", .{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    const suite_tests = b.addTest(.{
        .name = "quickdevice-test",
        .root_module = suite_mod,
    });
    const run_suite_tests = b.addRunArtifact(suite_tests);

    const cabi_error_tests = b.addTest(.{
        .name = "cabi-error-unit-test",
        .root_module = cabi_error_mod,
    });
    const run_cabi_error_tests = b.addRunArtifact(cabi_error_tests);

    const devmatch_tests = b.addTest(.{
        .name = "devmatch-unit-test",
        .root_module = devmatch_mod,
    });
    const run_devmatch_tests = b.addRunArtifact(devmatch_tests);

    const qd_observe_tests = b.addTest(.{
        .name = "qd-observe-unit-test",
        .root_module = qd_observe_mod,
    });
    const run_qd_observe_tests = b.addRunArtifact(qd_observe_tests);

    const capability_tests = b.addTest(.{
        .name = "capability-unit-test",
        .root_module = capability_mod,
    });
    const run_capability_tests = b.addRunArtifact(capability_tests);

    const cabi_audit_mod = b.addModule("quickdevice_cabi_audit", .{
        .root_source_file = b.path("src/cabi_audit_tool.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    const cabi_audit_exe = b.addExecutable(.{
        .name = "quickdevice-cabi-audit",
        .root_module = cabi_audit_mod,
    });
    b.addNamedLazyPath("quickdevice-cabi-audit", cabi_audit_exe.getEmittedBin());
    const run_cabi_audit = b.addRunArtifact(cabi_audit_exe);
    run_cabi_audit.addFileArg(shared_lib_path);
    run_cabi_audit.addFileArg(b.path("src/c_abi.zig"));
    run_cabi_audit.addFileArg(b.path("include/quickdevice.h"));
    run_cabi_audit.addDirectoryArg(b.path("src"));

    const test_step = b.step("test", "Run headless CPU unit tests for quickdevice");
    test_step.dependOn(&run_cabi_error_tests.step);
    test_step.dependOn(&run_devmatch_tests.step);
    test_step.dependOn(&run_qd_observe_tests.step);
    test_step.dependOn(&run_capability_tests.step);
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_suite_tests.step);
    test_step.dependOn(&run_cabi_audit.step);
}
