// SPDX-License-Identifier: Apache-2.0

//! Build of the core as a package of its own, and the one place that makes a `quicksilver` module.
//!
//! The core does not know the kernel catalog. Precompiled kernels come in from above: whoever has a catalog
//! gives its hook to the core with `setKernelCatalog`.

const std = @import("std");
const quickdevice_build = @import("quickdevice");

/// The modules that every core of one target and optimize mode shares.
pub const Parts = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    quickdevice_dep: *std.Build.Dependency,
    fsopen: *std.Build.Module,
    plugin_boundary: *std.Build.Module,
    qsenv: *std.Build.Module,
    quickformats: *std.Build.Module,
    op_contract: *std.Build.Module,
    lifecycle_handle: *std.Build.Module,
    quickplan: *std.Build.Module,
    qs_nonfinite_lint: *std.Build.Module,
    math_mode: *std.Build.Module,
    raw_encoder_vtable: *std.Build.Module,
    qs_rdna_kfd_c: *std.Build.Module,
    qs_rdna_kfd_tc: *std.Build.Step.TranslateC,
};

pub const CoreOptions = struct {
    /// Set only on the core itself; the shared modules inherit it.
    sanitize_thread: ?bool = null,
    test_probes: bool = false,
    /// The core must get a kernel catalog. Without one it does not compile, so no kernel is compiled at run time unnoticed.
    needs_kernel_catalog: bool,
    is_plugin: bool = false,
    verify_readonly_inputs: bool = false,
    include_mlx_fusions: bool = true,
    include_all_test_fusions: bool = false,
};

pub const Core = struct {
    root: *std.Build.Module,
    qs_image_opts: *std.Build.Module,
    qs_metal_c: *std.Build.Module,
    qs_metal_tc: *std.Build.Step.TranslateC,
    qs_metal_objc_flags: []const []const u8,
    /// What the core imports until `setKernelCatalog`.
    default_aot_hook: *std.Build.Module,
};

/// `b` owns the new modules. `core` is the builder of this package, which finds its files and dependencies.
pub fn addParts(b: *std.Build, core: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) Parts {
    const args = .{ .target = target, .optimize = optimize };
    const fsopen_dep = core.dependency("fsopen", args);
    const kfd_tc = b.addTranslateC(.{
        .root_source_file = core.path("c/qs_rdna_kfd.h"),
        .target = target,
        .optimize = optimize,
    });
    return .{
        .target = target,
        .optimize = optimize,
        .quickdevice_dep = core.dependency("quickdevice", args),
        .fsopen = fsopen_dep.module("fsopen"),
        .plugin_boundary = fsopen_dep.module("plugin_boundary"),
        .qsenv = core.dependency("qsenv", args).module("qsenv"),
        .quickformats = core.dependency("quickformats", args).module("quickformats"),
        .op_contract = core.dependency("op_contract", args).module("op_contract"),
        .lifecycle_handle = core.dependency("qslifecycle", args).module("qslifecycle"),
        .quickplan = core.dependency("quickplan", args).module("quickplan"),
        .qs_nonfinite_lint = core.dependency("qs_nonfinite", args).module("qs_nonfinite_lint"),
        .math_mode = b.createModule(.{
            .root_source_file = core.path("backend/math_mode.zig"),
            .target = target,
            .optimize = optimize,
        }),
        // Only the core, its plugin exporter and quickmlx may dispatch through the raw encoder vtable (#1747).
        .raw_encoder_vtable = b.createModule(.{
            .root_source_file = core.path("backend/raw_encoder_vtable.zig"),
            .target = target,
            .optimize = optimize,
        }),
        .qs_rdna_kfd_c = kfd_tc.createModule(),
        .qs_rdna_kfd_tc = kfd_tc,
    };
}

/// Makes a new `quicksilver` module. Two calls never share a core, so each can have its own kernel catalog.
pub fn addCore(b: *std.Build, core: *std.Build, parts: Parts, opts: CoreOptions) Core {
    const target = parts.target;
    const optimize = parts.optimize;
    const qdev = parts.quickdevice_dep;

    const image_opts = b.addOptions();
    image_opts.addOption(bool, "is_plugin", opts.is_plugin);
    image_opts.addOption(bool, "verify_readonly_inputs", opts.verify_readonly_inputs);
    image_opts.addOption(bool, "include_mlx_fusions", opts.include_mlx_fusions);
    image_opts.addOption(bool, "include_all_test_fusions", opts.include_all_test_fusions);
    const qs_image_opts = image_opts.createModule();

    const metal_tc = b.addTranslateC(.{
        .root_source_file = core.path("c/qs_metal.h"),
        .target = target,
        .optimize = optimize,
    });
    if (opts.test_probes) metal_tc.defineCMacro("QS_ENABLE_TEST_PROBES", "1");
    const qs_metal_c = metal_tc.createModule();

    const default_aot_hook = b.createModule(.{
        .root_source_file = core.path(if (opts.needs_kernel_catalog) "aot_hook_missing.zig" else "aot_hook_noop.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = opts.sanitize_thread,
    });

    const root = b.createModule(.{
        .root_source_file = core.path("root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = opts.sanitize_thread,
        .imports = &.{
            .{ .name = "qs_image_opts", .module = qs_image_opts },
            .{ .name = "fsopen", .module = parts.fsopen },
            .{ .name = "plugin_boundary", .module = parts.plugin_boundary },
            .{ .name = "qsenv", .module = parts.qsenv },
            .{ .name = "quickformats", .module = parts.quickformats },
            .{ .name = "cabi_error", .module = qdev.module("cabi_error") },
            .{ .name = "backend_catalog", .module = qdev.module("backend_catalog") },
            .{ .name = "objc_pool", .module = qdev.module("objc_pool") },
            .{ .name = "qd_observe", .module = qdev.module("qd_observe") },
            .{ .name = "capability", .module = qdev.module("capability") },
            .{ .name = "op_contract", .module = parts.op_contract },
            .{ .name = "raw_encoder_vtable", .module = parts.raw_encoder_vtable },
            .{ .name = "lifecycle_handle", .module = parts.lifecycle_handle },
            .{ .name = "quickdevice", .module = qdev.module("quickdevice") },
            .{ .name = "quickplan", .module = parts.quickplan },
            .{ .name = "math_mode", .module = parts.math_mode },
            .{ .name = "qs_nonfinite_lint", .module = parts.qs_nonfinite_lint },
            .{ .name = "qs_metal_c", .module = qs_metal_c },
            .{ .name = "qs_rdna_kfd_c", .module = parts.qs_rdna_kfd_c },
            .{ .name = "aot_hook_impl", .module = default_aot_hook },
        },
    });
    root.addIncludePath(core.path("c"));
    root.addIncludePath(qdev.path("src/c"));

    const os = target.result.os.tag;
    const objc_flags: []const []const u8 = if (os == .macos) quickdevice_build.objcFlagsForDep(b, qdev, opts.test_probes) else &.{};
    if (os == .macos) {
        quickdevice_build.attachMacosSdkPaths(b, root, target);
        root.addCSourceFile(.{ .file = core.path("c/qs_metal.m"), .flags = objc_flags });
        for ([_][]const u8{ "Metal", "Foundation", "IOKit", "CoreFoundation", "Accelerate" }) |framework| root.linkFramework(framework, .{});
    } else if (os == .linux and target.result.cpu.arch == .x86_64) {
        const no_env_hdr = qdev.builder.root.joinString(b.allocator, "src/c/qs_no_env.h") catch @panic("OOM");
        root.addCSourceFile(.{
            .file = core.path("c/qs_rdna_kfd.c"),
            .flags = &.{ "-std=c11", "-D_GNU_SOURCE", "-include", no_env_hdr },
        });
    }

    return .{
        .root = root,
        .qs_image_opts = qs_image_opts,
        .qs_metal_c = qs_metal_c,
        .qs_metal_tc = metal_tc,
        .qs_metal_objc_flags = objc_flags,
        .default_aot_hook = default_aot_hook,
    };
}

/// Gives `quicksilver` the hook of a kernel catalog. The catalog checks at compile time that the core has the same hook.
pub fn setKernelCatalog(quicksilver: *std.Build.Module, aot_hook: *std.Build.Module) void {
    quicksilver.addImport("aot_hook_impl", aot_hook);
}

/// Whether `addCore` made this module. Nothing else imports the hook.
pub fn isCore(mod: *const std.Build.Module) bool {
    return mod.import_table.contains("aot_hook_impl");
}

/// The module that `mod` imports as `name`. A package takes the core, and what belongs to it, from the module below
/// it in this way, so that all of them are from one set.
pub fn importOf(mod: *const std.Build.Module, name: []const u8) *std.Build.Module {
    return mod.import_table.get(name) orelse std.debug.panic("a module has no import '{s}' (its imports: {f})", .{
        name,
        std.json.fmt(mod.import_table.keys(), .{}),
    });
}

/// Stops the build if `program` holds two cores: their types do not fit, and only one of them has the kernel catalog.
/// Call it when the program has all its imports.
pub fn requireOneCore(program: *const std.Build.Step.Compile) void {
    const count = coreCount(program.step.owner.allocator, program.root_module);
    if (count > 1) std.debug.panic("the program '{s}' holds {d} quicksilver cores; take the core from the kernel catalog with importOf", .{ program.name, count });
}

/// Gives a test program on macOS the math of Apple's `libSystem`, as the shipped library has it (#1484). Otherwise Zig's `compiler_rt`
/// hides it, and the last bit of `exp2`, `sin` and others can differ. Every test program with a core in it needs this.
/// `core` is the builder of this package. `program` must have a root module that nothing else uses, because the module gets a library.
pub fn useSystemMath(core: *std.Build, program: *std.Build.Step.Compile) void {
    for (program.step.owner.modules.keys(), program.step.owner.modules.values()) |name, public| {
        if (public == program.root_module) std.debug.panic("the test '{s}' would change the public module '{s}'; make a second module for the test", .{ program.name, name });
    }
    const target = program.root_module.resolved_target orelse return;
    if (target.result.os.tag != .macos) return;
    program.bundle_compiler_rt = false;
    const optimize = program.root_module.optimize orelse .debug;
    if (optimize != .debug and optimize != .safe) return;
    const b = program.step.owner;
    const ubsan = b.addLibrary(.{
        .name = "qs_ubsan_float_ext",
        .linkage = .static,
        .root_module = b.createModule(.{
            .root_source_file = core.dependency("quickdevice", .{}).path("link/ubsan_float_ext.zig"),
            .target = target,
            .optimize = .fast,
        }),
    });
    ubsan.bundle_compiler_rt = false;
    program.root_module.linkLibrary(ubsan);
}

/// How many cores `root` and all that it imports hold.
pub fn coreCount(allocator: std.mem.Allocator, root: *std.Build.Module) usize {
    var seen: std.ArrayList(*std.Build.Module) = .empty;
    defer seen.deinit(allocator);
    seen.append(allocator, root) catch @panic("OOM");
    var count: usize = 0;
    var at: usize = 0;
    while (at < seen.items.len) : (at += 1) {
        const mod = seen.items[at];
        if (isCore(mod)) count += 1;
        for (mod.import_table.values()) |imported| {
            if (std.mem.indexOfScalar(*std.Build.Module, seen.items, imported) != null) continue;
            seen.append(allocator, imported) catch @panic("OOM");
        }
    }
    return count;
}

/// The exporter of the C ABI that only the backend plugins and their tests use (#1747). Never a public module.
pub fn addPluginExport(b: *std.Build, core: *std.Build, parts: Parts, quicksilver: *std.Build.Module, sanitize_thread: ?bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = core.path("backend/plugin_export.zig"),
        .target = parts.target,
        .optimize = parts.optimize,
        .sanitize_thread = sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "raw_encoder_vtable", .module = parts.raw_encoder_vtable },
        },
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // Zig shares one core between all who ask with the same options. So a user with precompiled kernels and one without
    // must ask with different options, or the second catalog replaces the hook of the first.
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "The kernel catalog brings precompiled Metal kernels; without a catalog the build stops (default: false)",
    ) orelse false;

    const parts = addParts(b, b, target, optimize);
    const core = addCore(b, b, parts, .{ .needs_kernel_catalog = precompile_metal });
    b.modules.put(b.allocator, b.dupe("quicksilver"), core.root) catch @panic("OOM");

    const test_core = addCore(b, b, parts, .{ .needs_kernel_catalog = false, .test_probes = true });
    const unit_tests = b.addTest(.{
        .name = "quicksilver-core-unit-test",
        .root_module = test_core.root,
    });
    useSystemMath(b, unit_tests);
    requireOneCore(unit_tests);
    b.step("test", "Run the unit tests of the core").dependOn(&b.addRunArtifact(unit_tests).step);
}
