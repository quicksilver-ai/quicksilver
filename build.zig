//! Quicksilver — Standalone Zig + Public Apple Metal GPU Compute Runtime.
//!
//! Zero dependency on MLX or mlx-serve. Links only public Apple `<Metal/Metal.h>` and
//! `<Foundation/Foundation.h>` frameworks on macOS.
//!
//! Targets:
//! - `quicksilver` module (exported for consumers like `qwen4_hint8`, `turbonax`, or standalone engines)
//! - `zig build test`: headless CPU unit tests (0 Metal device calls — safe on headless CI)
//! - `zig build gpu-test`: live Apple Silicon Metal + NAX (Metal 4.0 MPP) GPU verification suite
//! - `zig build gpu-test-build`: builds `zig-out/bin/quicksilver-gpu-test` without running it

const std = @import("std");
const quickdevice_build = @import("quickdevice");

pub const PrecompiledMetalShader = struct {
    path: []const u8,
    modes: []const u8,
    std: []const u8,
};

pub const precompiled_metal_shaders = [_]PrecompiledMetalShader{
    .{ .path = "src/metal/qs_ops.metal", .modes = "precise", .std = "metal3.2" },
    .{ .path = "src/metal/qs_elem_ops.metal", .modes = "precise", .std = "metal3.2" },
    .{ .path = "src/metal/qs_llm.metal", .modes = "precise", .std = "metal3.2" },
    .{ .path = "src/metal/qs_nax_ops.metal", .modes = "precise", .std = "metal4" },
    .{ .path = "src/metal/qs_mlx_nax_qmm.metal", .modes = "precise", .std = "metal4" },
    .{ .path = "src/metal/qs_mlx_nax_sdpa.metal", .modes = "precise", .std = "metal4" },
    .{ .path = "src/metal/qs_mlx_nax_gemm_thin.metal", .modes = "precise", .std = "metal4" },
};

fn lessThanOwnedStrings(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn collectKernelGroupPrecompileInputs(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    rel_prefix: []const u8,
    out: *std.ArrayList([]u8),
) void {
    var it = dir.iterate();
    while (it.next(io) catch @panic("failed to walk packages/groups for metallib precompile")) |entry| {
        if (std.mem.eql(u8, entry.name, ".git") or
            std.mem.eql(u8, entry.name, ".zig-cache") or
            std.mem.eql(u8, entry.name, "zig-out"))
        {
            continue;
        }
        const kind = if (entry.kind != .unknown)
            entry.kind
        else
            (dir.statFile(io, entry.name, .{ .follow_symlinks = false }) catch continue).kind;
        switch (kind) {
            .directory => {
                var sub = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                defer sub.close(io);
                const next_prefix = std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name }) catch @panic("OOM");
                defer allocator.free(next_prefix);
                collectKernelGroupPrecompileInputs(allocator, io, sub, next_prefix, out);
            },
            .file => {
                if (std.mem.eql(u8, entry.name, "backends.tsv") or
                    std.mem.endsWith(u8, entry.name, ".qk.hpp") or
                    std.mem.eql(u8, entry.name, "qs_kernel.h"))
                {
                    const rel = std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name }) catch @panic("OOM");
                    out.append(allocator, rel) catch @panic("OOM");
                }
            },
            else => {},
        }
    }
}

fn openLazyDir(io: std.Io, allocator: std.mem.Allocator, lp: std.Build.LazyPath) ?std.Io.Dir {
    const base_root, const sub_path = switch (lp) {
        .src_path => |sp| .{ sp.owner.root, sp.sub_path },
        .dependency => |dp| .{ dp.dependency.builder.root, dp.sub_path },
        else => return null,
    };
    const joined = base_root.sub_path.len != 0 and sub_path.len != 0;
    const rel = if (joined)
        std.fmt.allocPrint(allocator, "{s}/{s}", .{ base_root.sub_path, sub_path }) catch return null
    else if (base_root.sub_path.len != 0)
        base_root.sub_path
    else
        sub_path;
    defer if (joined) allocator.free(rel);
    return base_root.root_dir.handle.openDir(io, rel, .{ .iterate = true }) catch null;
}

pub fn attachPrecompiledMetallibs(
    b: *std.Build,
    mod: *std.Build.Module,
    qs_root: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    precompile_metal: bool,
) void {
    if (precompile_metal and target.result.os.tag == .macos) {
        const cmd = b.addSystemCommand(&.{"bash"});
        cmd.setName("precompile-metallibs");
        cmd.setEnvironmentVariable("ZIG", b.graph.zig_exe);
        cmd.addFileArg(qs_root.path(b, "scripts/precompile_metallibs.sh"));
        const out_dir = cmd.addOutputDirectoryArg2("precompiled_metallibs", .{});
        cmd.addArg("--depfile");
        _ = cmd.addDepFileOutputArg("precompiled_metallibs.d");
        cmd.addArg("--groups-dir");
        const groups_lazy = qs_root.path(b, "packages/groups");
        cmd.addDirectoryArg(groups_lazy);
        if (openLazyDir(b.graph.io, b.allocator, groups_lazy)) |groups_dir_val| {
            var groups_dir = groups_dir_val;
            defer groups_dir.close(b.graph.io);
            var group_inputs: std.ArrayList([]u8) = .empty;
            defer {
                for (group_inputs.items) |p| b.allocator.free(p);
                group_inputs.deinit(b.allocator);
            }
            collectKernelGroupPrecompileInputs(b.allocator, b.graph.io, groups_dir, "packages/groups", &group_inputs);
            std.mem.sort([]u8, group_inputs.items, {}, lessThanOwnedStrings);
            for (group_inputs.items) |rel| {
                cmd.addFileInput(qs_root.path(b, rel));
            }
        }
        for (precompiled_metal_shaders) |shader| {
            cmd.addArg("--shader");
            cmd.addFileArg2(qs_root.path(b, shader.path), .{
                .suffix = b.fmt(":{s}:{s}", .{ shader.modes, shader.std }),
            });
        }
        const precompiled_mod = b.createModule(.{
            .root_source_file = out_dir.path(b, "precompiled_metallibs.zig"),
            .target = target,
            .optimize = optimize,
        });
        mod.addImport("precompiled_metallibs", precompiled_mod);
        return;
    }
    const wf = b.addWriteFiles();
    const stub = wf.add("precompiled_metallibs.zig",
        \\pub const Entry = struct {
        \\    name: []const u8,
        \\    source_sha256: [32]u8,
        \\    lang_ver: u32,
        \\    math_mode: c_int,
        \\    metallib: []const u8,
        \\};
        \\pub const entries: []const Entry = &.{};
        \\
    );
    const precompiled_mod = b.createModule(.{
        .root_source_file = stub,
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("precompiled_metallibs", precompiled_mod);
}

/// Single helper translating `src/c/qs_metal.h` via `b.addTranslateC` and attaching the
/// resulting `qs_metal_c` module to a core module on every target (macOS, Linux, CUDA).
/// `enable_test_probes` is the single source of truth shared with `attachMetal`: Zig checks
/// `@hasDecl(qs_metal_c, "qs_queue_residency_stats")` instead of duplicating the build-mode check.
pub fn attachMetalHeader(
    b: *std.Build,
    mod: *std.Build.Module,
    header_path: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    enable_test_probes: bool,
) void {
    const tc = b.addTranslateC(.{
        .root_source_file = header_path,
        .target = target,
        .optimize = optimize,
    });
    if (enable_test_probes) {
        tc.defineCMacro("QS_ENABLE_TEST_PROBES", "1");
    }
    mod.addImport("qs_metal_c", tc.createModule());
}

/// Single helper wiring `src/zigcheck/` (std.zig.Ast owner-rule checker) into `test_step`.
/// The runner walks the repo without declared file inputs, so it must NEVER be cached:
/// leaves `stdio = .infer_from_args` with no output args, sets `has_side_effects = true`,
/// never calls `expectExitCode` or `addCheck`, and asserts both invariants at configure time.
pub fn addZigCheck(
    b: *std.Build,
    test_step: *std.Build.Step,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step {
    const host = b.graph.host;
    // Detect repo root, active Zig std dir, and any unpacked CI toolchain directory under repo root.
    var detected_repo_root: ?[]const u8 = null;
    var detected_skip_root_dir: ?[]const u8 = null;
    var detected_zig_std_dir: ?[]const u8 = null;
    const root_sub = if (b.root.sub_path.len == 0) "." else b.root.sub_path;
    if (b.root.root_dir.handle.realPathFileAlloc(b.graph.io, root_sub, b.allocator)) |real_root| {
        detected_repo_root = real_root;
        if (std.Io.Dir.cwd().realPathFileAlloc(b.graph.io, b.graph.zig_exe, b.allocator)) |real_zig| {
            if (std.fs.path.dirname(real_zig)) |zig_dir| {
                const candidate_std = std.fs.path.join(b.allocator, &.{ zig_dir, "lib", "std" }) catch null;
                if (candidate_std) |std_path| {
                    if (std.Io.Dir.openDirAbsolute(b.graph.io, std_path, .{})) |opened| {
                        var d = opened;
                        d.close(b.graph.io);
                        detected_zig_std_dir = std_path;
                    } else |_| {}
                }
                if (std.fs.path.dirname(zig_dir)) |zig_parent| {
                    if (std.mem.eql(u8, zig_parent, real_root)) {
                        const base = std.fs.path.basename(zig_dir);
                        const is_source_dir = std.mem.eql(u8, base, "src") or
                            std.mem.eql(u8, base, "packages") or
                            std.mem.eql(u8, base, "scripts") or
                            std.mem.eql(u8, base, "bindings") or
                            std.mem.eql(u8, base, "include") or
                            std.mem.eql(u8, base, "docs") or
                            std.mem.eql(u8, base, "tests");
                        if (!is_source_dir) {
                            detected_skip_root_dir = base;
                        }
                    }
                }
            }
        } else |_| {}
    } else |_| {}

    const zc_test_opts = b.addOptions();
    zc_test_opts.addOption(?[]const u8, "repo_root", detected_repo_root);
    zc_test_opts.addOption(?[]const u8, "skip_root_dir", detected_skip_root_dir);
    zc_test_opts.addOption(?[]const u8, "zig_std_dir", detected_zig_std_dir);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/zigcheck/tests.zig"),
        .target = host,
        .optimize = optimize,
    });
    test_mod.addOptions("zc_test_opts", zc_test_opts);
    const unit_tests = b.addTest(.{
        .name = "zigcheck-unit-test",
        .root_module = test_mod,
    });
    const run_unit = b.addRunArtifact(unit_tests);
    test_step.dependOn(&run_unit.step);

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/zigcheck/main.zig"),
        .target = host,
        .optimize = .ReleaseSafe,
    });
    const exe = b.addExecutable(.{
        .name = "zigcheck",
        .root_module = exe_mod,
    });
    const run_check = b.addRunArtifact(exe);
    run_check.addDirectoryArg(b.path("."));
    if (detected_skip_root_dir) |base| {
        run_check.addArgs(&.{ "--skip-root-dir", base });
    }
    run_check.has_side_effects = true;
    // Configure-time invariant: keep zigcheck uncached across file edits (design §5, test 10).
    if (run_check.stdio != .infer_from_args or !run_check.has_side_effects) {
        @panic("zigcheck run step must stay uncached (stdio == .infer_from_args and has_side_effects == true)");
    }
    test_step.dependOn(&run_check.step);

    const zc_step = b.step("zigcheck", "Run std.zig.Ast source owner-rule checker and unit tests");
    zc_step.dependOn(&run_unit.step);
    zc_step.dependOn(&run_check.step);
    return zc_step;
}

pub fn attachMetal(
    b: *std.Build,
    mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    enable_test_probes: bool,
) void {
    mod.addIncludePath(b.path("src/c"));
    mod.addIncludePath(b.path("packages/quickdevice/src/c"));
    if (target.result.os.tag == .macos) {
        mod.addCSourceFile(.{
            .file = b.path("src/c/qs_metal.m"),
            .flags = quickdevice_build.objcFlags(
                b,
                b.root,
                "packages/quickdevice/src/c/qs_no_env.h",
                enable_test_probes,
            ),
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
    }
}

const CoreSharedId = enum {
    fsopen,
    qsenv,
    quickformats,
    cabi_error,
    op_contract,
    devmatch,
    quickgroup_common_header,
    quickgroup_llm,
};

const CoreSharedSpec = struct {
    id: CoreSharedId,
    name: []const u8,
    path: []const u8,
};

/// Single authoritative list of shared leaf modules attached to every `src/root.zig`
/// (`quicksilver`) module site: `createModule`, root `quicksilver`, TSan, host fusion
/// generator, and the `qs-fusion-neg-check` compile-fail runner.
const CORE_SHARED_SPECS = [_]CoreSharedSpec{
    .{ .id = .fsopen, .name = "fsopen", .path = "packages/fsopen/src/fsopen.zig" },
    .{ .id = .qsenv, .name = "qsenv", .path = "packages/qsenv/src/qsenv.zig" },
    .{ .id = .quickformats, .name = "quickformats", .path = "packages/quickformats/src/root.zig" },
    .{ .id = .cabi_error, .name = "cabi_error", .path = "packages/quickdevice/src/cabi_error.zig" },
    .{ .id = .op_contract, .name = "op_contract", .path = "src/op_contract/root.zig" },
    .{ .id = .devmatch, .name = "devmatch", .path = "packages/quickdevice/src/devmatch.zig" },
    .{ .id = .quickgroup_common_header, .name = "quickgroup_common_header", .path = "packages/groups/common/header.zig" },
    .{ .id = .quickgroup_llm, .name = "quickgroup_llm", .path = "packages/groups/llm/root.zig" },
};

const CoreSharedModules = struct {
    fsopen: *std.Build.Module,
    qsenv: *std.Build.Module,
    quickformats: *std.Build.Module,
    cabi_error: *std.Build.Module,
    op_contract: *std.Build.Module,
    devmatch: *std.Build.Module,
    quickgroup_common_header: *std.Build.Module,
    quickgroup_llm: *std.Build.Module,

    fn get(self: CoreSharedModules, id: CoreSharedId) *std.Build.Module {
        return switch (id) {
            .fsopen => self.fsopen,
            .qsenv => self.qsenv,
            .quickformats => self.quickformats,
            .cabi_error => self.cabi_error,
            .op_contract => self.op_contract,
            .devmatch => self.devmatch,
            .quickgroup_common_header => self.quickgroup_common_header,
            .quickgroup_llm => self.quickgroup_llm,
        };
    }
};

/// Single helper attaching the shared leaf imports to a core `quicksilver` module so
/// all `src/root.zig` module sites never drift.
pub fn attachCoreSharedModules(mod: *std.Build.Module, shared: CoreSharedModules) void {
    comptime {
        if (std.enums.values(CoreSharedId).len != CORE_SHARED_SPECS.len) {
            @compileError("CORE_SHARED_SPECS must list every CoreSharedId 1-to-1");
        }
    }
    inline for (CORE_SHARED_SPECS) |spec| {
        mod.addImport(spec.name, shared.get(spec.id));
    }
}

/// Appends `--core-dep <name> <path>` arguments derived from `CORE_SHARED_SPECS` to a host
/// compile-fail runner so its synthetic `src/root.zig` module stays in sync with `attachCoreSharedModules`.
fn addCoreSharedDepArgs(b: *std.Build, run_step: *std.Build.Step.Run) void {
    inline for (CORE_SHARED_SPECS) |spec| {
        run_step.addArgs(&.{ "--core-dep", spec.name });
        run_step.addFileArg(b.path(spec.path));
    }
}

pub fn createModule(
    b: *std.Build,
    dep: *std.Build.Dependency,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const fsopen_mod = b.createModule(.{
        .root_source_file = dep.path("packages/fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qsenv_mod = b.createModule(.{
        .root_source_file = dep.path("packages/qsenv/src/qsenv.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qf_mod = b.createModule(.{
        .root_source_file = dep.path("packages/quickformats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "fsopen", .module = fsopen_mod }},
    });
    const cabi_error_mod = b.createModule(.{
        .root_source_file = dep.path("packages/quickdevice/src/cabi_error.zig"),
        .target = target,
        .optimize = optimize,
    });
    const op_contract_mod = b.createModule(.{
        .root_source_file = dep.path("src/op_contract/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_mod = b.createModule(.{
        .root_source_file = dep.path("packages/qsyaml/src/qsyaml.zig"),
        .target = target,
        .optimize = optimize,
    });
    const devmatch_mod = b.createModule(.{
        .root_source_file = dep.path("packages/quickdevice/src/devmatch.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsyaml", .module = qsyaml_mod }},
    });
    const kg_hdr_mod = b.createModule(.{
        .root_source_file = dep.path("packages/groups/common/header.zig"),
        .target = target,
        .optimize = optimize,
    });
    const kg_llm_dep_mod = b.createModule(.{
        .root_source_file = dep.path("packages/groups/llm/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_common_header", .module = kg_hdr_mod }},
    });
    const mod = b.createModule(.{
        .root_source_file = dep.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    attachCoreSharedModules(mod, .{
        .fsopen = fsopen_mod,
        .qsenv = qsenv_mod,
        .quickformats = qf_mod,
        .cabi_error = cabi_error_mod,
        .op_contract = op_contract_mod,
        .devmatch = devmatch_mod,
        .quickgroup_common_header = kg_hdr_mod,
        .quickgroup_llm = kg_llm_dep_mod,
    });
    mod.addIncludePath(dep.path("src/c"));
    mod.addIncludePath(dep.path("packages/quickdevice/src/c"));
    attachMetalHeader(b, mod, dep.path("src/c/qs_metal.h"), target, optimize, false);
    if (target.result.os.tag == .macos) {
        mod.addCSourceFile(.{
            .file = dep.path("src/c/qs_metal.m"),
            .flags = quickdevice_build.objcFlags(
                b,
                dep.builder.root,
                "packages/quickdevice/src/c/qs_no_env.h",
                false,
            ),
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
    }
    attachPrecompiledMetallibs(b, mod, dep.path(""), target, optimize, target.result.os.tag == .macos);
    return mod;
}

fn hasLocalFile(b: *std.Build, rel_path: []const u8) bool {
    const joined = b.root.join(b.allocator, rel_path) catch return false;
    _ = joined.root_dir.handle.statFile(b.graph.io, joined.sub_path, .{}) catch return false;
    return true;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "AOT precompile static Metal shaders into embedded .metallib (default: true on macOS when xcrun metal is available)",
    ) orelse (target.result.os.tag == .macos);

    // Leaf packages own their module graphs (`packages/{fsopen,qsyaml,quickdevice,quickpack}`).
    // `packages/quickdevice` is required by the root build (core library imports `cabi_error`);
    // `packages/quickpack` stays a lazy path dependency so partial root checkouts still build `lib`.
    const fsopen_dep = b.dependency("fsopen", .{
        .target = target,
        .optimize = optimize,
    });
    const fsopen_mod = fsopen_dep.module("fsopen");

    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_mod = qsyaml_dep.module("qsyaml");

    const qdev_dep = b.dependency("quickdevice", .{
        .target = target,
        .optimize = optimize,
    });
    const has_quickpack = hasLocalFile(b, "packages/quickpack/build.zig.zon");
    const qpk_dep_opt = if (has_quickpack)
        b.lazyDependency("quickpack", .{
            .target = target,
            .optimize = optimize,
        })
    else
        null;
    if (has_quickpack and qpk_dep_opt == null) return;

    // Pure-Zig (std-only, zero libc/Metal) shared C-ABI last-error module (owned by `quickdevice`).
    const cabi_error_mod = qdev_dep.module("cabi_error");

    // Pure-Zig (std-only, zero libc) shared generational handle & SlotTable(T) module.
    const lifecycle_handle_mod = b.addModule("lifecycle_handle", .{
        .root_source_file = b.path("src/lifecycle/handle.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Pure-Zig (std-only, zero libc) shared op argument contract & dtype vocabulary module.
    const op_contract_mod = b.addModule("op_contract", .{
        .root_source_file = b.path("src/op_contract/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Leaf environment config owner: `qsenv` (std + libc only; zero dependency on other packages).
    const qsenv_mod = b.addModule("qsenv", .{
        .root_source_file = b.path("packages/qsenv/src/qsenv.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    // Leaf format library: `quickformats` (depends only on `fsopen`).
    const qf_mod = b.addModule("quickformats", .{
        .root_source_file = b.path("packages/quickformats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "fsopen", .module = fsopen_mod }},
    });

    // Pure-Zig (std-only, zero libc/Metal) unified device matcher module owned by `quickdevice`.
    const devmatch_mod = qdev_dep.module("devmatch");
    const kg_common_hdr_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/header.zig"),
        .target = target,
        .optimize = optimize,
    });
    const kg_llm_mod = b.addModule("quickgroup_llm", .{
        .root_source_file = b.path("packages/groups/llm/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod }},
    });

    const qs_mod = b.addModule("quicksilver", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    attachCoreSharedModules(qs_mod, .{
        .fsopen = fsopen_mod,
        .qsenv = qsenv_mod,
        .quickformats = qf_mod,
        .cabi_error = cabi_error_mod,
        .op_contract = op_contract_mod,
        .devmatch = devmatch_mod,
        .quickgroup_common_header = kg_common_hdr_mod,
        .quickgroup_llm = kg_llm_mod,
    });
    const enable_test_probes = (optimize == .debug);
    attachMetalHeader(b, qs_mod, b.path("src/c/qs_metal.h"), target, optimize, enable_test_probes);
    attachMetal(b, qs_mod, target, enable_test_probes);
    attachPrecompiledMetallibs(b, qs_mod, b.path(""), target, optimize, precompile_metal);

    // Companion serving packages: `quickdraft` (tree drafting/speculative verify),
    // `quickbatch` (continuous batching + radix prefix KV cache), and `quickquant`
    // (calibration/search/converter suite, depends on `quickformats`).
    const qd_mod = b.addModule("quickdraft", .{
        .root_source_file = b.path("packages/quickdraft/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const qb_mod = b.addModule("quickbatch", .{
        .root_source_file = b.path("packages/quickbatch/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const qq_mod = b.addModule("quickquant", .{
        .root_source_file = b.path("packages/quickquant/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    const qst_mod = b.addModule("quickstream", .{
        .root_source_file = b.path("packages/quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quicksilver", .module = qs_mod },
        },
    });
    const qe_mod = b.addModule("quickengine", .{
        .root_source_file = b.path("packages/quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qdev_mod = qdev_dep.module("quickdevice");

    // Headless unit tests (never call MTLCreateSystemDefaultDevice): core + quickdraft + quickbatch + quickformats + quickquant + quickpack + quickstream + quickengine + quickdevice.
    const test_step = b.step("test", "Run headless CPU unit tests for quicksilver, quickdraft, quickbatch, quickformats, quickquant, quickpack, quickstream, quickengine, and quickdevice");
    const cpu_test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    cpu_test_mod.addAnonymousImport("quicksilver_backend.h", .{ .root_source_file = b.path("include/quicksilver_backend.h") });
    cpu_test_mod.addAnonymousImport("quicksilver_ext.h", .{ .root_source_file = b.path("include/quicksilver_ext.h") });
    const filters: []const []const u8 = b.option([]const []const u8, "qs-filter", "Filter Quicksilver CPU or GPU tests (repeatable)") orelse &.{};
    const cpu_tests = b.addTest(.{
        .filters = filters,
        .name = "quicksilver-test",
        .root_module = cpu_test_mod,
    });
    const run_cpu = b.addRunArtifact(cpu_tests);
    run_cpu.has_side_effects = true;
    test_step.dependOn(&run_cpu.step);

    const lifecycle_handle_tests = b.addTest(.{
        .name = "lifecycle-handle-unit-test",
        .root_module = lifecycle_handle_mod,
    });
    const run_lifecycle_handle = b.addRunArtifact(lifecycle_handle_tests);
    test_step.dependOn(&run_lifecycle_handle.step);

    const op_contract_unit_tests = b.addTest(.{
        .name = "op-contract-unit-test",
        .filters = filters,
        .root_module = op_contract_mod,
    });
    const run_op_contract_unit = b.addRunArtifact(op_contract_unit_tests);
    test_step.dependOn(&run_op_contract_unit.step);

    const mlx_nax_qmm_unit_tests = b.addTest(.{
        .name = "mlx-nax-qmm-unit-test",
        .filters = filters,
        .root_module = qs_mod,
    });
    const run_mlx_nax_qmm_unit = b.addRunArtifact(mlx_nax_qmm_unit_tests);
    test_step.dependOn(&run_mlx_nax_qmm_unit.step);

    const op_contract_test_mod = b.createModule(.{
        .root_source_file = b.path("src/op_contract_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "op_contract", .module = op_contract_mod },
        },
    });
    const op_contract_tests = b.addTest(.{
        .name = "op-contract-test",
        .filters = filters,
        .root_module = op_contract_test_mod,
    });
    const run_op_contract = b.addRunArtifact(op_contract_tests);
    run_op_contract.has_side_effects = true;
    test_step.dependOn(&run_op_contract.step);

    const qs_host_metal_c = b.addTranslateC(.{
        .root_source_file = b.path("src/c/qs_metal.h"),
        .target = b.graph.host,
        .optimize = optimize,
    });

    const op_contract_neg_exe = b.addExecutable(.{
        .name = "op-contract-neg-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/op_contract/neg_check.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const run_op_contract_neg = b.addRunArtifact(op_contract_neg_exe);
    run_op_contract_neg.has_side_effects = true;
    run_op_contract_neg.addArg(b.graph.zig_exe);
    run_op_contract_neg.addFileArg(b.path("src/op_contract/root.zig"));
    run_op_contract_neg.addFileArg(b.path("src/root.zig"));
    run_op_contract_neg.addFileArg(qs_host_metal_c.getOutput());
    _ = run_op_contract_neg.addOutputFileArg("op_contract_neg.ok");
    addCoreSharedDepArgs(b, run_op_contract_neg);
    test_step.dependOn(&run_op_contract_neg.step);

    const op_contract_step = b.step("op-contract-test", "Run op_contract unit tests, comptime-refusal checks, and counting-mock op contract table tests");
    op_contract_step.dependOn(&run_op_contract_unit.step);
    op_contract_step.dependOn(&run_op_contract.step);
    op_contract_step.dependOn(&run_op_contract_neg.step);

    const objc_no_env_step = b.step("objc-no-env-neg-check", "Verify Objective-C poison header refuses direct env reads under shared OBJC_FLAGS");
    if (b.graph.host.result.os.tag == .macos) {
        const objc_no_env_exe = b.addExecutable(.{
            .name = "objc-no-env-neg-check",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/c/objc_no_env_neg_check.zig"),
                .target = b.graph.host,
                .optimize = optimize,
            }),
        });
        const run_objc_no_env = b.addRunArtifact(objc_no_env_exe);
        run_objc_no_env.has_side_effects = true;
        run_objc_no_env.addArg(b.graph.zig_exe);
        run_objc_no_env.addDirectoryArg(b.path("packages/quickdevice/src/c"));
        _ = run_objc_no_env.addOutputFileArg("objc_no_env_neg.ok");
        run_objc_no_env.addArg("--");
        run_objc_no_env.addArgs(quickdevice_build.objcFlags(
            b,
            b.root,
            "packages/quickdevice/src/c/qs_no_env.h",
            false,
        ));
        test_step.dependOn(&run_objc_no_env.step);
        objc_no_env_step.dependOn(&run_objc_no_env.step);
    }

    const zc_step = addZigCheck(b, test_step, optimize);

    const slice_a_test_mod = b.createModule(.{
        .root_source_file = b.path("src/slice_a_epoch_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const slice_a_tests = b.addTest(.{
        .name = "slice-a-epoch-test",
        .filters = filters,
        .root_module = slice_a_test_mod,
    });
    const run_slice_a = b.addRunArtifact(slice_a_tests);
    test_step.dependOn(&run_slice_a.step);
    b.step("slice-a-epoch-test", "Run Area 4 Slice A open-slot, wait-table, and completion-handler unit tests").dependOn(&run_slice_a.step);

    const qs_test_step = b.step("qs-test", "Run Quicksilver headless tests");
    qs_test_step.dependOn(&run_cpu.step);
    qs_test_step.dependOn(&run_lifecycle_handle.step);
    qs_test_step.dependOn(&run_op_contract_unit.step);
    qs_test_step.dependOn(&run_op_contract.step);
    qs_test_step.dependOn(&run_op_contract_neg.step);
    qs_test_step.dependOn(&run_slice_a.step);
    qs_test_step.dependOn(zc_step);

    const registry_test_mod = b.createModule(.{
        .root_source_file = b.path("src/registry_lifecycle_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const registry_tests = b.addTest(.{
        .name = "registry-lifecycle-test",
        .filters = filters,
        .root_module = registry_test_mod,
    });
    const run_registry = b.addRunArtifact(registry_tests);
    run_registry.has_side_effects = true;
    test_step.dependOn(&run_registry.step);
    b.step("registry-test", "Run Registry lifecycle & backend write-once tests").dependOn(&run_registry.step);

    // Isolated fresh-process tests for the single-owner write-once QS_EAGER_V2 toggle
    // (T-TOGGLE-1 and T-TOGGLE-2; zero fork(), each case runs in its own exec()ed process).
    const toggle_test_step = b.step("eager-v2-toggle-test", "Run isolated fresh-process QS_EAGER_V2 write-once toggle tests");
    const toggle_cases = [_]struct {
        name: []const u8,
        filter: []const u8,
        env_val: ?[]const u8,
        macos_only: bool,
    }{
        .{ .name = "eager-v2-toggle-latch-off", .filter = "T-TOGGLE-1 latch-off", .env_val = "0", .macos_only = false },
        .{ .name = "eager-v2-toggle-latch-on", .filter = "T-TOGGLE-1 latch-on", .env_val = "1", .macos_only = false },
        .{ .name = "eager-v2-toggle-failed-init", .filter = "T-TOGGLE-1 failed-init-no-latch", .env_val = "1", .macos_only = false },
        .{ .name = "eager-v2-toggle-c-latch-off", .filter = "T-TOGGLE-2 c-latch-off", .env_val = "1", .macos_only = true },
        .{ .name = "eager-v2-toggle-c-latch-on", .filter = "T-TOGGLE-2 c-latch-on", .env_val = "0", .macos_only = true },
        .{ .name = "pg-v2a-host-latch-decoupled", .filter = "PG-V2a: host latchEagerV2 does not touch Metal C mirror", .env_val = "1", .macos_only = true },
        .{ .name = "pg-v1-t4-plugin-config-on", .filter = "PG-V1 T4: host latches eager_v2 ON", .env_val = "1", .macos_only = false },
        .{ .name = "pg-v1-t4-plugin-config-conflict", .filter = "PG-V1 T4: fake C plugin config conflict", .env_val = "1", .macos_only = false },
    };
    for (toggle_cases) |tc| {
        if (tc.macos_only and target.result.os.tag != .macos) continue;
        const tmod = b.createModule(.{
            .root_source_file = b.path("src/eager_v2_toggle_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
        });
        const texe = b.addTest(.{
            .name = tc.name,
            .filters = &.{tc.filter},
            .root_module = tmod,
        });
        const trun = b.addRunArtifact(texe);
        if (tc.env_val) |ev| {
            trun.setEnvironmentVariable("QS_EAGER_V2", ev);
        }
        trun.has_side_effects = true;
        toggle_test_step.dependOn(&trun.step);
        test_step.dependOn(&trun.step);
    }

    const cabi_error_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdevice/src/cabi_error.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = true,
    });
    const fsopen_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    const op_contract_tsan_mod = b.createModule(.{
        .root_source_file = b.path("src/op_contract/root.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = true,
    });
    const devmatch_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdevice/src/devmatch.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = true,
    });
    const qsenv_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsenv/src/qsenv.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    const qf_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickformats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{.{ .name = "fsopen", .module = fsopen_tsan_mod }},
    });
    const kg_hdr_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/header.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = true,
    });
    const kg_llm_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/llm/root.zig"),
        .target = target,
        .optimize = optimize,
        .sanitize_thread = true,
        .imports = &.{.{ .name = "quickgroup_common_header", .module = kg_hdr_tsan_mod }},
    });
    const qs_tsan_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    attachCoreSharedModules(qs_tsan_mod, .{
        .fsopen = fsopen_tsan_mod,
        .qsenv = qsenv_tsan_mod,
        .quickformats = qf_tsan_mod,
        .cabi_error = cabi_error_tsan_mod,
        .op_contract = op_contract_tsan_mod,
        .devmatch = devmatch_tsan_mod,
        .quickgroup_common_header = kg_hdr_tsan_mod,
        .quickgroup_llm = kg_llm_tsan_mod,
    });
    attachMetalHeader(b, qs_tsan_mod, b.path("src/c/qs_metal.h"), target, optimize, enable_test_probes);
    attachMetal(b, qs_tsan_mod, target, enable_test_probes);
    attachPrecompiledMetallibs(b, qs_tsan_mod, b.path(""), target, optimize, false);
    const registry_tsan_mod = b.createModule(.{
        .root_source_file = b.path("src/registry_lifecycle_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_tsan_mod }},
    });
    const registry_tsan_tests = b.addTest(.{
        .name = "registry-lifecycle-tsan-test",
        .filters = filters,
        .root_module = registry_tsan_mod,
    });
    const run_registry_tsan = b.addRunArtifact(registry_tsan_tests);
    run_registry_tsan.has_side_effects = true;
    b.step("registry-tsan-test", "Run Registry lifecycle tests under ThreadSanitizer").dependOn(&run_registry_tsan.step);

    const slice_a_tsan_mod = b.createModule(.{
        .root_source_file = b.path("src/slice_a_epoch_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_tsan_mod }},
    });
    const slice_a_tsan_tests = b.addTest(.{
        .name = "slice-a-epoch-tsan-test",
        .filters = filters,
        .root_module = slice_a_tsan_mod,
    });
    b.step("slice-a-tsan-test", "Run Area 4 Slice A epoch & teardown-under-handler tests under ThreadSanitizer").dependOn(&b.addRunArtifact(slice_a_tsan_tests).step);

    const qd_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdraft/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickdraft", .module = qd_mod }},
    });
    const qd_tests = b.addTest(.{
        .name = "quickdraft-test",
        .root_module = qd_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qd_tests).step);

    const qb_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickbatch/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickbatch", .module = qb_mod }},
    });
    const qb_tests = b.addTest(.{
        .name = "quickbatch-test",
        .root_module = qb_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qb_tests).step);

    const c_backend_h = b.addTranslateC(.{
        .root_source_file = b.path("include/quicksilver_backend.h"),
        .target = target,
        .optimize = optimize,
    });
    const quickquant_ver_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickquant/src/version.zig"),
        .target = target,
        .optimize = optimize,
    });
    const quickpack_ver_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickpack/src/version.zig"),
        .target = target,
        .optimize = optimize,
    });
    const quickdevice_ver_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdevice/src/version.zig"),
        .target = target,
        .optimize = optimize,
    });
    const quickcuda_ver_mod = b.createModule(.{
        .root_source_file = b.path("packages/backends/quickcuda/src/version.zig"),
        .target = target,
        .optimize = optimize,
    });
    const quickhip_ver_mod = b.createModule(.{
        .root_source_file = b.path("packages/backends/quickhip/src/version.zig"),
        .target = target,
        .optimize = optimize,
    });
    const quickmetal_ver_mod = b.createModule(.{
        .root_source_file = b.path("packages/backends/quickmetal/src/version.zig"),
        .target = target,
        .optimize = optimize,
    });
    const quickrdna4_ver_mod = b.createModule(.{
        .root_source_file = b.path("packages/backends/quickrdna4/src/version.zig"),
        .target = target,
        .optimize = optimize,
    });
    const abi_facts_mod = b.createModule(.{
        .root_source_file = b.path("src/abi_facts_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickbatch", .module = qb_mod },
            .{ .name = "quickdraft", .module = qd_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "c_backend_h", .module = c_backend_h.createModule() },
            .{ .name = "quickquant_version", .module = quickquant_ver_mod },
            .{ .name = "quickpack_version", .module = quickpack_ver_mod },
            .{ .name = "quickdevice_version", .module = quickdevice_ver_mod },
            .{ .name = "quickcuda_version", .module = quickcuda_ver_mod },
            .{ .name = "quickhip_version", .module = quickhip_ver_mod },
            .{ .name = "quickmetal_version", .module = quickmetal_ver_mod },
            .{ .name = "quickrdna4_version", .module = quickrdna4_ver_mod },
        },
    });
    const abi_facts_tests = b.addTest(.{
        .name = "abi-facts-test",
        .filters = filters,
        .root_module = abi_facts_mod,
    });
    const run_abi_facts = b.addRunArtifact(abi_facts_tests);
    run_abi_facts.setCwd(b.path("."));
    run_abi_facts.has_side_effects = true;
    test_step.dependOn(&run_abi_facts.step);
    const abi_facts_step = b.step("abi-facts-test", "Verify package quickpack.yaml versions and C ABI enum parity");
    abi_facts_step.dependOn(&run_abi_facts.step);

    const qf_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickformats/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickformats", .module = qf_mod }},
    });
    const qf_tests = b.addTest(.{
        .name = "quickformats-test",
        .filters = filters,
        .root_module = qf_test_mod,
    });
    const run_formats = b.addRunArtifact(qf_tests);
    test_step.dependOn(&run_formats.step);
    b.step("quickformats-test", "Run Quickformats headless tests").dependOn(&run_formats.step);

    const qq_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickquant/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "quickquant", .module = qq_mod },
        },
    });
    const qq_tests = b.addTest(.{
        .name = "quickquant-test",
        .filters = filters,
        .root_module = qq_test_mod,
    });
    const run_quant = b.addRunArtifact(qq_tests);
    test_step.dependOn(&run_quant.step);
    b.step("quickquant-test", "Run QuickQuant headless tests").dependOn(&run_quant.step);

    const fsopen_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/fsopen/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "fsopen", .module = fsopen_mod }},
    });
    const fsopen_tests = b.addTest(.{
        .name = "fsopen-test",
        .root_module = fsopen_test_mod,
    });
    const run_fsopen = b.addRunArtifact(fsopen_tests);
    const fsopen_test_step = b.step("fsopen-test", "Run fsopen leaf filesystem owner unit tests");
    fsopen_test_step.dependOn(&run_fsopen.step);
    test_step.dependOn(fsopen_test_step);

    const qsenv_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsenv/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "qsenv", .module = qsenv_mod }},
    });
    const qsenv_tests = b.addTest(.{
        .name = "qsenv-test",
        .root_module = qsenv_test_mod,
    });
    const run_qsenv = b.addRunArtifact(qsenv_tests);
    run_qsenv.has_side_effects = true;
    const qsenv_test_step = b.step("qsenv-test", "Run qsenv leaf environment owner unit tests");
    qsenv_test_step.dependOn(&run_qsenv.step);
    test_step.dependOn(qsenv_test_step);

    const qsyaml_unit_tests = b.addTest(.{
        .name = "qsyaml-unit-test",
        .root_module = qsyaml_mod,
    });
    const qsyaml_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsyaml/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsyaml", .module = qsyaml_mod }},
    });
    const qsyaml_suite_tests = b.addTest(.{
        .name = "qsyaml-test",
        .root_module = qsyaml_test_mod,
    });
    const run_qsyaml_unit = b.addRunArtifact(qsyaml_unit_tests);
    const run_qsyaml_suite = b.addRunArtifact(qsyaml_suite_tests);
    const qsyaml_test_step = b.step("qsyaml-test", "Run qsyaml strict-subset unit, fixture, round-trip, and fuzz tests");
    qsyaml_test_step.dependOn(&run_qsyaml_unit.step);
    qsyaml_test_step.dependOn(&run_qsyaml_suite.step);
    test_step.dependOn(qsyaml_test_step);

    const qsyaml_oracle_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsyaml/src/oracle_runner.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsyaml", .module = qsyaml_mod }},
    });
    const qsyaml_oracle_exe = b.addExecutable(.{
        .name = "qsyaml-oracle",
        .root_module = qsyaml_oracle_mod,
    });
    const run_qsyaml_oracle = b.addRunArtifact(qsyaml_oracle_exe);
    run_qsyaml_oracle.addFileArg(b.path("packages/qsyaml/oracle.rb"));
    run_qsyaml_oracle.addDirectoryArg(b.path("."));
    const qsyaml_oracle_step = b.step("qsyaml-oracle", "Run 10k-case Ruby Psych event and ScalarScanner oracle against qsyaml");
    qsyaml_oracle_step.dependOn(&run_qsyaml_oracle.step);
    test_step.dependOn(qsyaml_oracle_step);

    const qpk_test_step = b.step("quickpack-test", "Run Quickpack headless tests");
    if (qpk_dep_opt) |qpk_dep| {
        const qpk_tests = b.addTest(.{
            .name = "quickpack-test",
            .root_module = qpk_dep.module("quickpack_tests"),
        });
        const run_qpk = b.addRunArtifact(qpk_tests);
        // quickpack-test reads repo manifests, recipes, and fixtures at run time without declaring
        // them as build inputs, so it must never return a cached pass after a data-only edit.
        run_qpk.has_side_effects = true;
        test_step.dependOn(&run_qpk.step);
        qpk_test_step.dependOn(&run_qpk.step);
    } else {
        qpk_test_step.dependOn(&b.addFail("packages/quickpack is not in this tree").step);
    }

    const qst_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickstream/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickstream", .module = qst_mod }},
    });
    const qst_tests = b.addTest(.{
        .name = "quickstream-test",
        .root_module = qst_test_mod,
    });
    test_step.dependOn(&b.addRunArtifact(qst_tests).step);

    const qe_unit_tests = b.addTest(.{
        .name = "quickengine-unit-test",
        .root_module = qe_mod,
    });
    const qe_build_opts = b.addOptions();
    qe_build_opts.addOptionPath("quickengine_header", b.path("packages/quickengine/include/quickengine.h"));
    const qe_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickengine/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "build_options", .module = qe_build_opts.createModule() },
        },
    });
    const qe_tests = b.addTest(.{
        .name = "quickengine-test",
        .root_module = qe_test_mod,
    });
    const qe_test_step = b.step("quickengine-test", "Run headless CPU unit and end-to-end contract tests for quickengine");
    qe_test_step.dependOn(&b.addRunArtifact(qe_unit_tests).step);
    qe_test_step.dependOn(&b.addRunArtifact(qe_tests).step);
    test_step.dependOn(qe_test_step);

    const cabi_error_unit_tests = b.addTest(.{
        .name = "cabi-error-unit-test",
        .root_module = cabi_error_mod,
    });
    const qe_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    const qe_tsan_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickengine/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickengine", .module = qe_tsan_mod },
            .{ .name = "build_options", .module = qe_build_opts.createModule() },
        },
    });
    const qe_tsan_tests = b.addTest(.{
        .name = "quickengine-registry-tsan-test",
        .root_module = qe_tsan_test_mod,
    });
    const qe_tsan_step = b.step("quickengine-tsan-test", "Run quickengine ModelRegistry lifecycle tests under ThreadSanitizer");
    qe_tsan_step.dependOn(&b.addRunArtifact(qe_tsan_tests).step);

    const qdev_test_step = b.step("quickdevice-test", "Run headless CPU unit tests for quickdevice");
    qdev_test_step.dependOn(&b.addRunArtifact(cabi_error_unit_tests).step);
    {
        const devmatch_unit_tests = b.addTest(.{
            .name = "devmatch-unit-test",
            .root_module = devmatch_mod,
        });
        const qdev_unit_tests = b.addTest(.{
            .name = "quickdevice-unit-test",
            .root_module = qdev_mod,
        });
        const qdev_tests = b.addTest(.{
            .name = "quickdevice-test",
            .root_module = qdev_dep.module("quickdevice_tests"),
        });
        qdev_test_step.dependOn(&b.addRunArtifact(devmatch_unit_tests).step);
        qdev_test_step.dependOn(&b.addRunArtifact(qdev_unit_tests).step);
        qdev_test_step.dependOn(&b.addRunArtifact(qdev_tests).step);
    }
    test_step.dependOn(qdev_test_step);

    const qf_containers_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickformats/src/containers_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickformats", .module = qf_mod }},
    });
    const qf_containers_tests = b.addTest(.{
        .name = "quickformats-containers-test",
        .root_module = qf_containers_test_mod,
    });
    const qf_containers_test_step = b.step("quickformats-containers-test", "Run headless container and config parser tests for quickformats");
    qf_containers_test_step.dependOn(&b.addRunArtifact(qf_containers_tests).step);
    test_step.dependOn(qf_containers_test_step);

    // Kernel Groups (#221) & Zero-Overhead Fusion (#223) shared portable C++14 kernel header.
    const kg_ptx_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "c++" });
    kg_ptx_cmd.setName("quickgroup-common-smoke-ptx");
    kg_ptx_cmd.addArgs(&.{ "-x", "c++", "-target", "nvptx64-cuda", "-mcpu=sm_86", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fdenormal-fp-math=ieee", "-DQS_REQUIRE_PRECISE=1", "-Wno-unused-command-line-argument", "-S", "-I" });
    kg_ptx_cmd.addDirectoryArg(b.path("packages/groups/common/include"));
    kg_ptx_cmd.addFileArg(b.path("packages/groups/common/include/qs_smoke_kernel.qk.hpp"));
    kg_ptx_cmd.addArg("-o");
    const kg_ptx_out = kg_ptx_cmd.addOutputFileArg("qs_smoke_sm86.ptx");

    const kg_fetch_pinned_joined = b.root.join(b.allocator, "scripts/ci/fetch-pinned.sh") catch @panic("OOM");
    const kg_fetch_pinned_abs = kg_fetch_pinned_joined.root_dir.handle.realPathFileAlloc(
        b.graph.io,
        kg_fetch_pinned_joined.sub_path,
        b.allocator,
    ) catch "";
    const kg_val_opts = b.addOptions();
    kg_val_opts.addOption([]const u8, "fetch_pinned_path", kg_fetch_pinned_abs);
    const kg_val_cli_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/src/validate_cli.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    kg_val_cli_mod.addOptions("kg_val_opts", kg_val_opts);
    const kg_val_exe = b.addExecutable(.{
        .name = "qs-kg-validate",
        .root_module = kg_val_cli_mod,
    });
    const install_kg_val = b.addInstallArtifact(kg_val_exe, .{});
    b.step("qs-kg-validate", "Build the quickgroup-common AOT artifact validator CLI").dependOn(&install_kg_val.step);

    const kg_common_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod }},
    });
    kg_common_mod.addAnonymousImport("qs_smoke_kernel.qk.hpp", .{ .root_source_file = b.path("packages/groups/common/include/qs_smoke_kernel.qk.hpp") });
    kg_common_mod.addAnonymousImport("qs_smoke_sm86.ptx", .{ .root_source_file = kg_ptx_out });
    kg_common_mod.addOptions("kg_val_opts", kg_val_opts);
    const kg_cli_test_opts = b.addOptions();
    kg_cli_test_opts.addOptionPath("validate_cli_path", kg_val_exe.getEmittedBin());
    kg_common_mod.addOptions("kg_cli_test_opts", kg_cli_test_opts);

    const kg_common_tests = b.addTest(.{
        .name = "quickgroup-common-test",
        .filters = filters,
        .root_module = kg_common_mod,
    });
    const run_kg_common = b.addRunArtifact(kg_common_tests);

    const w64_precise_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_precise_mod.addIncludePath(b.path("packages/groups/common/include"));
    w64_precise_mod.addCSourceFile(.{
        .file = b.path("packages/groups/common/test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", "-DQS_REQUIRE_PRECISE=1" },
    });
    const run_w64_precise = b.addRunArtifact(b.addExecutable(.{
        .name = "qs-wave64-precise-test",
        .root_module = w64_precise_mod,
    }));

    const w64_fast_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_fast_mod.addIncludePath(b.path("packages/groups/common/include"));
    w64_fast_mod.addCSourceFile(.{
        .file = b.path("packages/groups/common/test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", "-DQS_FAST_MATH=1" },
    });
    const run_w64_fast = b.addRunArtifact(b.addExecutable(.{
        .name = "qs-wave64-fast-test",
        .root_module = w64_fast_mod,
    }));

    const kg_common_step = b.step("quickgroup-common-test", "Run quickgroup-common header, PTX emit, and Wave64 harness tests");
    kg_common_step.dependOn(&run_kg_common.step);
    kg_common_step.dependOn(&run_w64_precise.step);
    kg_common_step.dependOn(&run_w64_fast.step);
    test_step.dependOn(kg_common_step);

    // Zero-Overhead Fusion (#223 / FUS-1): comptime KernelNode tree, 6-rule validator, host Params & C++14 codegen.
    const kg_fusion_mod = b.addModule("quickgroup_fusion", .{
        .root_source_file = b.path("packages/groups/fusion/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    const kg_fusion_tests = b.addTest(.{
        .name = "quickgroup-fusion-test",
        .filters = filters,
        .root_module = kg_fusion_mod,
    });
    const run_kg_fusion = b.addRunArtifact(kg_fusion_tests);

    const fsopen_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/fsopen/src/fsopen.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const qsenv_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsenv/src/qsenv.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const qf_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickformats/src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "fsopen", .module = fsopen_host_mod }},
    });
    const cabi_error_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdevice/src/cabi_error.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const op_contract_host_mod = b.createModule(.{
        .root_source_file = b.path("src/op_contract/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const devmatch_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdevice/src/devmatch.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const kg_hdr_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/header.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const kg_llm_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/llm/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_common_header", .module = kg_hdr_host_mod }},
    });
    const qs_host_types_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qs_metal_c", .module = qs_host_metal_c.createModule() },
        },
    });
    attachCoreSharedModules(qs_host_types_mod, .{
        .fsopen = fsopen_host_mod,
        .qsenv = qsenv_host_mod,
        .quickformats = qf_host_mod,
        .cabi_error = cabi_error_host_mod,
        .op_contract = op_contract_host_mod,
        .devmatch = devmatch_host_mod,
        .quickgroup_common_header = kg_hdr_host_mod,
        .quickgroup_llm = kg_llm_host_mod,
    });
    const kg_common_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_common_header", .module = kg_hdr_host_mod }},
    });
    kg_common_host_mod.addAnonymousImport("qs_smoke_kernel.qk.hpp", .{ .root_source_file = b.path("packages/groups/common/include/qs_smoke_kernel.qk.hpp") });
    kg_common_host_mod.addAnonymousImport("qs_smoke_sm86.ptx", .{ .root_source_file = kg_ptx_out });

    const kg_fusion_gen_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/fusion/src/gen_main.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_host_types_mod },
            .{ .name = "quickformats", .module = qf_host_mod },
            .{ .name = "quickgroup_common", .module = kg_common_host_mod },
        },
    });
    const kg_fusion_gen = b.addExecutable(.{
        .name = "qs-fusion-gen",
        .root_module = kg_fusion_gen_mod,
    });
    const run_kg_fusion_gen_unit = b.addRunArtifact(b.addTest(.{
        .name = "qs-fusion-gen-unit-test",
        .filters = filters,
        .root_module = kg_fusion_gen_mod,
    }));
    const install_kg_fusion_gen = b.addInstallArtifact(kg_fusion_gen, .{});
    const kg_fusion_gen_step = b.step("qs-fusion-gen", "Build the quickgroup-fusion C++14 host/device generator");
    kg_fusion_gen_step.dependOn(&install_kg_fusion_gen.step);

    const run_gen_all = b.addRunArtifact(kg_fusion_gen);
    run_gen_all.addArg("--all");
    const gen_hdr_dir = run_gen_all.addOutputDirectoryArg("fusion_headers");

    const run_gen_dev = b.addRunArtifact(kg_fusion_gen);
    run_gen_dev.addArg("--device-msl");
    const gen_dev_dir = run_gen_dev.addOutputDirectoryArg("fusion_device");
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/map_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/rope_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/smoke_bf16_hooks.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/nax_k_fold_hooks.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/nax_gemm_epilogues.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/nax_matmul_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/drf04_hooks.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/fwht256_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/row_quant_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/head_norm_rope_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/drf07_hooks.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr2_kv_append_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr2_hint4l_unpack_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr2_block_quant_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr2_sampling_cores.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr3a_hint8_gemv_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr3a_moe_stage1_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr3a_hint4l_moe_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr3b_moe_router_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/pr3b_qsa_tail_commit_core.qkh.hpp"));
    run_gen_dev.addFileArg(b.path("packages/groups/fusion/kernels/x1_x5_extensions.qkh.hpp"));

    const kg_fusion_generated_mod = b.createModule(.{
        .root_source_file = gen_dev_dir.path(b, "fusion_kernels.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_mod },
        },
    });

    const kg_fusion_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/fusion/src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_host_types_mod },
            .{ .name = "quickformats", .module = qf_host_mod },
        },
    });

    const kg_fusion_zo_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/fusion/test/zero_overhead_check.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
            .{ .name = "quickgroup_common", .module = kg_common_host_mod },
        },
    });
    const kg_fusion_zo_exe = b.addExecutable(.{
        .name = "qs-fusion-zero-overhead",
        .root_module = kg_fusion_zo_mod,
    });
    const run_kg_fusion_zo_unit = b.addRunArtifact(b.addTest(.{
        .name = "qs-fusion-zero-overhead-unit-test",
        .filters = filters,
        .root_module = kg_fusion_zo_mod,
    }));
    const run_kg_fusion_zo = b.addRunArtifact(kg_fusion_zo_exe);
    // Never serve zero-overhead check from cache across CI env or pinned-toolchain changes.
    run_kg_fusion_zo.has_side_effects = true;
    // Configure-time invariant: keep zero-overhead check uncached across CI env / toolchain changes.
    if (!run_kg_fusion_zo.has_side_effects) {
        @panic("qs-fusion-zero-overhead run step must stay uncached (has_side_effects == true)");
    }
    run_kg_fusion_zo.addArg(b.graph.zig_exe);
    run_kg_fusion_zo.addFileArg(b.path("scripts/ci/fetch-pinned.sh"));
    run_kg_fusion_zo.addFileArg(gen_dev_dir.path(b, "smoke_map_identity_metal.metal"));
    run_kg_fusion_zo.addFileArg(gen_dev_dir.path(b, "smoke_map_scaled_metal.metal"));
    run_kg_fusion_zo.addFileArg(gen_dev_dir.path(b, "smoke_rope_empty_metal.metal"));
    _ = run_kg_fusion_zo.addOutputFileArg("zero_overhead.ok");

    const kg_fusion_cpp_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    kg_fusion_cpp_mod.addIncludePath(b.path("packages/groups/common/include"));
    kg_fusion_cpp_mod.addIncludePath(gen_hdr_dir);
    kg_fusion_cpp_mod.addCSourceFile(.{
        .file = b.path("packages/groups/fusion/test/gen_verify.cpp"),
        .flags = &.{ "-std=c++14", "-Wall", "-Wextra", "-Werror" },
    });
    const run_kg_fusion_cpp = b.addRunArtifact(b.addExecutable(.{
        .name = "qs-fusion-gen-verify",
        .root_module = kg_fusion_cpp_mod,
    }));

    const kg_fusion_neg_exe = b.addExecutable(.{
        .name = "qs-fusion-neg-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("packages/groups/fusion/test/expect_compile_fail.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
            },
        }),
    });
    const run_kg_fusion_neg = b.addRunArtifact(kg_fusion_neg_exe);
    // Never serve neg-check from cache when imported fusion/quicksilver sources change.
    run_kg_fusion_neg.has_side_effects = true;
    run_kg_fusion_neg.addArg(b.graph.zig_exe);
    run_kg_fusion_neg.addFileArg(b.path("packages/groups/fusion/test/bad_graph_comptime.zig"));
    run_kg_fusion_neg.addFileArg(b.path("packages/groups/fusion/src/root.zig"));
    run_kg_fusion_neg.addFileArg(b.path("src/root.zig"));
    run_kg_fusion_neg.addFileArg(qs_host_metal_c.getOutput());
    run_kg_fusion_neg.addDirectoryArg(b.path("packages/groups/common/include"));
    run_kg_fusion_neg.addDirectoryArg(gen_hdr_dir);
    run_kg_fusion_neg.addFileArg(b.path("packages/groups/fusion/test/neg_sig_mismatch.cpp"));
    run_kg_fusion_neg.addFileArg(b.path("packages/groups/fusion/test/neg_matrix_hook_mismatch.cpp"));
    _ = run_kg_fusion_neg.addOutputFileArg("neg_check.ok");
    addCoreSharedDepArgs(b, run_kg_fusion_neg);

    const kg_fusion_step = b.step("quickgroup-fusion-test", "Run quickgroup-fusion comptime tree, generated C++14 ABI, and zero-overhead IR tests");
    kg_fusion_step.dependOn(&run_kg_fusion.step);
    kg_fusion_step.dependOn(&run_kg_fusion_gen_unit.step);
    kg_fusion_step.dependOn(&run_kg_fusion_zo_unit.step);
    kg_fusion_step.dependOn(&run_kg_fusion_cpp.step);
    kg_fusion_step.dependOn(&run_kg_fusion_neg.step);
    kg_fusion_step.dependOn(&run_kg_fusion_zo.step);
    test_step.dependOn(kg_fusion_step);

    // Portable .qk.hpp qs.llm kernel group host conformance tests (uses single-owner `qs.llm_ref`).
    const kg_llm_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/llm/test/conformance_tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickgroup_llm", .module = kg_llm_mod },
        },
    });
    const kg_llm_tests = b.addTest(.{
        .filters = filters,
        .name = "quickgroup-llm-test",
        .root_module = kg_llm_test_mod,
    });
    const run_kg_llm = b.addRunArtifact(kg_llm_tests);
    const kg_llm_step = b.step("quickgroup-llm-test", "Run quickgroup-llm portable .qk.hpp ABI and CPU reference tests");
    kg_llm_step.dependOn(&run_kg_llm.step);
    test_step.dependOn(kg_llm_step);
    // Portable .qk.hpp quickformats decode kernels (OCP FP8 E5M2, GGUF Q4_0, Q8_0, Q4_K).
    const kg_formats_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/formats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    kg_formats_mod.addAnonymousImport("qs_formats_decode.qk.hpp", .{
        .root_source_file = b.path("packages/groups/formats/kernels/qs_formats_decode.qk.hpp"),
    });
    const kg_formats_tests = b.addTest(.{
        .filters = filters,
        .name = "quickgroup-formats-test",
        .root_module = kg_formats_mod,
    });
    const run_kg_formats = b.addRunArtifact(kg_formats_tests);
    const kg_formats_step = b.step("quickgroup-formats-test", "Run quickgroup-formats portable .qk.hpp ABI and support-matrix tests");
    kg_formats_step.dependOn(&run_kg_formats.step);
    test_step.dependOn(kg_formats_step);

    // Remote Apple Silicon GPU verification suite (Metal + Metal 4.0 NAX MPP).
    const gpu_test_mod = b.createModule(.{
        .root_source_file = b.path("src/gpu_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_mod },
            .{ .name = "quickgroup_llm", .module = kg_llm_mod },
            .{ .name = "quickgroup_formats", .module = kg_formats_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_mod },
        },
    });
    const gpu_tests = b.addTest(.{
        .filters = filters,
        .name = "quicksilver-gpu-test",
        .root_module = gpu_test_mod,
    });
    const gpu_build_step = b.step("gpu-test-build", "Build the Apple Silicon Metal GPU test binary");
    const install_gpu = b.addInstallArtifact(gpu_tests, .{});
    gpu_build_step.dependOn(&install_gpu.step);

    const gpu_step = b.step("gpu-test", "Run live Apple Silicon Metal + NAX GPU verification tests");
    gpu_step.dependOn(&b.addRunArtifact(gpu_tests).step);

    // Qwen4 class-A kernel-group acceptance tests (26 rows: 21 Metal controls + 5 MLX-oracle-gated).
    // Single pinned davidtai/llm-test-infra import closure providing MLX-free microbench/core.zig (#18, #21).
    // The commit SHA is documentation only; every compiled file is verified by SHA-256 and copied
    // into a content-addressed WriteFiles directory before compilation.
    const qwen4_microbench_pin = struct {
        const commit = "80bdd4f099f0fcec52feee0c02a1d2147fa2a621";
        const File = struct { rel_path: []const u8, sha256: *const [64]u8 };
        const files = [_]File{
            .{ .rel_path = "microbench/core.zig", .sha256 = "88a5898889f799dd59d506a42f1b3cda9e75b01cacff1bed6255b177fc28a904" },
            .{ .rel_path = "microbench/gputime.zig", .sha256 = "edaf835f25bd6c9dc485a2759d23431cc9691246327e35a89ffd07097ccba40d" },
            .{ .rel_path = "microbench/pipeinfo_core.zig", .sha256 = "cf28ceba0fe85e816f71294ee949c8c4593b6f889a8b2278c67b4bba39760c11" },
        };
    };
    const qwen4_build_opts = b.addOptions();
    qwen4_build_opts.addOption([]const u8, "pin_llm_test_infra", qwen4_microbench_pin.commit);

    // `qwen4-fus-parity`: correctness + PROVENANCE.tsv SHA-256 only (zero timing, zero MLX).
    const qwen4_parity_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/qwen4/parity_root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_mod },
        },
    });
    qwen4_parity_mod.addOptions("qwen4_build_opts", qwen4_build_opts);
    const qwen4_parity_tests = b.addTest(.{
        .filters = filters,
        .name = "qwen4-fus-parity",
        .root_module = qwen4_parity_mod,
    });
    const run_qwen4_parity = b.addRunArtifact(qwen4_parity_tests);
    run_qwen4_parity.has_side_effects = true;
    const qwen4_parity_step = b.step("qwen4-fus-parity", "Run Qwen4 26-row bit-exact parity + PROVENANCE SHA-256 suite on Metal GPU (no timing)");
    qwen4_parity_step.dependOn(&run_qwen4_parity.step);
    b.step("qwen4-fus-parity-build", "Build the qwen4-fus-parity Metal GPU test binary").dependOn(&b.addInstallArtifact(qwen4_parity_tests, .{}).step);

    // Headless PROVENANCE.tsv SHA-256 + qwen4 harness unit tests run on every `zig build test` (zero GPU work).
    const qwen4_prov_tests = b.addTest(.{
        .filters = &.{ "PROVENANCE.tsv", "qwen4_fus_unit:" },
        .name = "qwen4-fus-provenance",
        .root_module = qwen4_parity_mod,
    });
    const run_qwen4_prov = b.addRunArtifact(qwen4_prov_tests);
    test_step.dependOn(&run_qwen4_prov.step);

    // `qwen4-fus-bench`: balanced paired timing + PIPEINFO + bit-exact via pinned MLX-free
    // `microbench/core.zig` (`-Dmicrobench=<path to llm-test-infra @ 80bdd4f>`).
    const microbench_dir = b.option([]const u8, "microbench", "Path to pinned llm-test-infra checkout providing microbench/core.zig");
    const qwen4_bench_step = b.step("qwen4-fus-bench", "Run Qwen4 26-row interleaved A/B timing + PIPEINFO suite (requires -Dmicrobench)");
    const qwen4_bench_build_step = b.step("qwen4-fus-bench-build", "Build the qwen4-fus-bench test binary (requires -Dmicrobench)");
    if (microbench_dir) |mb_dir| {
        // Never reuse a cached configure graph when `-Dmicrobench` is set: always re-read and
        // re-hash the full 3-file import closure on disk, then compile only from the verified
        // content-addressed WriteFiles copy.
        b.graph.poisonCache();
        var mb_fail_msg: ?[]const u8 = null;
        var verified_bytes: [qwen4_microbench_pin.files.len][]const u8 = undefined;
        for (qwen4_microbench_pin.files, 0..) |entry, idx| {
            const full = b.pathJoin(&.{ mb_dir, entry.rel_path });
            const bytes = std.Io.Dir.cwd().readFileAlloc(b.graph.io, full, b.allocator, .limited(4 * 1024 * 1024)) catch |err| {
                mb_fail_msg = b.fmt("microbench {s}: read failed ({s})", .{ entry.rel_path, @errorName(err) });
                break;
            };
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
            const actual_hex = std.fmt.bytesToHex(digest, .lower);
            if (!std.mem.eql(u8, &actual_hex, entry.sha256)) {
                mb_fail_msg = b.fmt("microbench {s}: sha256 {s} != pinned {s}", .{ entry.rel_path, actual_hex, entry.sha256 });
                break;
            }
            verified_bytes[idx] = bytes;
        }
        if (mb_fail_msg) |msg| {
            const fail_step = b.addFail(msg);
            qwen4_bench_step.dependOn(&fail_step.step);
            qwen4_bench_build_step.dependOn(&fail_step.step);
        } else {
            const mb_wf = b.addWriteFiles();
            for (qwen4_microbench_pin.files, verified_bytes) |entry, bytes| {
                _ = mb_wf.add(entry.rel_path, bytes);
            }
            const mb_core_mod = b.createModule(.{
                .root_source_file = mb_wf.getDirectory().path(b, "microbench/core.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            });
            const qwen4_bench_mod = b.createModule(.{
                .root_source_file = b.path("packages/groups/qwen4/bench_root.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "quicksilver", .module = qs_mod },
                    .{ .name = "quickgroup_fusion", .module = kg_fusion_mod },
                    .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_mod },
                    .{ .name = "microbench_core", .module = mb_core_mod },
                    .{ .name = "quickgroup_fusion", .module = kg_fusion_mod },
                    .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_mod },
                },
            });
            qwen4_bench_mod.addOptions("qwen4_build_opts", qwen4_build_opts);
            if (target.result.os.tag == .macos) {
                for ([_][]const u8{ "CoreFoundation", "IOKit", "Metal", "Foundation" }) |fw| {
                    qwen4_bench_mod.linkFramework(fw, .{});
                }
                qwen4_bench_mod.linkSystemLibrary("objc", .{});
            }
            const qwen4_bench_tests = b.addTest(.{
                .filters = filters,
                .name = "qwen4-fus-bench",
                .root_module = qwen4_bench_mod,
            });
            const run_qwen4_bench = b.addRunArtifact(qwen4_bench_tests);
            run_qwen4_bench.has_side_effects = true;
            qwen4_bench_step.dependOn(&run_qwen4_bench.step);
            qwen4_bench_build_step.dependOn(&b.addInstallArtifact(qwen4_bench_tests, .{}).step);
        }
    } else {
        const missing_mb = b.addFail("qwen4-fus-bench requires -Dmicrobench=<path to pinned llm-test-infra checkout>");
        qwen4_bench_step.dependOn(&missing_mb.step);
        qwen4_bench_build_step.dependOn(&missing_mb.step);
    }

    // Self-test verifying both `qwen4-fus-bench-build` and `qwen4-fus-bench` fail closed with
    // a SHA-256 mismatch error when `-Dmicrobench` points at mismatched files (attached to `test`).
    const qwen4_pin_selftest_step = b.step(
        "qwen4-fus-pin-selftest",
        "Verify qwen4-fus-bench and qwen4-fus-bench-build fail closed on mismatched microbench files",
    );
    const pin_selftest_fixture = b.path("packages/groups/qwen4/test/pin_mismatch_fixture");
    for ([_][]const u8{ "qwen4-fus-bench-build", "qwen4-fus-bench" }) |bench_target| {
        const cmd = b.addSystemCommand(&.{
            b.graph.zig_exe,
            "build",
            bench_target,
            "--cache-dir",
            b.fmt(".zig-cache/qwen4-pin-selftest-{s}", .{bench_target}),
        });
        cmd.setCwd(b.path("."));
        cmd.addPrefixedDirectoryArg("-Dmicrobench=", pin_selftest_fixture);
        cmd.addFileInput(b.path("build.zig"));
        cmd.expectExitCode(1);
        cmd.expectStdErrMatch("sha256");
        cmd.has_side_effects = true;
        qwen4_pin_selftest_step.dependOn(&cmd.step);
    }
    test_step.dependOn(qwen4_pin_selftest_step);

    const cuda_driver_test_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda_driver_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const cuda_driver_tests = b.addTest(.{
        .filters = filters,
        .name = "quicksilver-cuda-driver-test",
        .root_module = cuda_driver_test_mod,
    });
    const cuda_build_step = b.step("cuda-driver-test-build", "Build the opt-in CUDA driver test binary");
    cuda_build_step.dependOn(&b.addInstallArtifact(cuda_driver_tests, .{}).step);
    const cuda_step = b.step("cuda-driver-test", "Run live CUDA driver verification tests");
    cuda_step.dependOn(&b.addRunArtifact(cuda_driver_tests).step);

    // Optional standalone C ABI library (`zig build lib [-Dexport-mlx-abi=true]`).
    const export_mlx_abi = b.option(bool, "export-mlx-abi", "Export drop-in mlx_* C ABI symbols alongside qs_ext_* (default false)") orelse false;
    const opts = b.addOptions();
    opts.addOption(bool, "export_mlx_abi", export_mlx_abi);

    const c_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/mlx_compat/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "build_options", .module = opts.createModule() },
        },
    });
    const lib = b.addLibrary(.{
        .name = "quicksilver",
        .linkage = .dynamic,
        .root_module = c_abi_mod,
    });
    const lib_step = b.step("lib", "Build libquicksilver.dylib (C ABI: qs_ext_* + optional drop-in mlx_*)");
    lib_step.dependOn(&b.addInstallArtifact(lib, .{}).step);

    const c_abi_tests = b.addTest(.{
        .name = "quicksilver-c-abi-test",
        .filters = filters,
        .root_module = c_abi_mod,
    });
    test_step.dependOn(&b.addRunArtifact(c_abi_tests).step);

    // Per-export C-ABI last-error tests + build-time artifact symbol audit for `libquicksilver`.
    const ext_cabi_test_opts = b.addOptions();
    ext_cabi_test_opts.addOption(bool, "export_mlx_abi", false);
    const ext_cabi_audit_mod = b.createModule(.{
        .root_source_file = b.path("src/mlx_compat/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "build_options", .module = ext_cabi_test_opts.createModule() },
        },
    });
    const ext_cabi_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/ext_cabi_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "c_abi", .module = ext_cabi_audit_mod },
        },
    });
    const ext_cabi_tests = b.addTest(.{
        .name = "ext-cabi-test",
        .filters = filters,
        .root_module = ext_cabi_tests_mod,
    });
    test_step.dependOn(&b.addRunArtifact(ext_cabi_tests).step);

    const ext_audit_lib = if (!export_mlx_abi) lib else b.addLibrary(.{
        .name = "quicksilver",
        .linkage = .dynamic,
        .root_module = ext_cabi_audit_mod,
    });
    const ext_cabi_audit_tool_mod = b.createModule(.{
        .root_source_file = b.path("src/mlx_compat/cabi_audit_tool.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "c_abi", .module = ext_cabi_audit_mod },
        },
    });
    const ext_cabi_audit_exe = b.addExecutable(.{
        .name = "ext-cabi-audit",
        .root_module = ext_cabi_audit_tool_mod,
    });
    const run_ext_cabi_audit = b.addRunArtifact(ext_cabi_audit_exe);
    run_ext_cabi_audit.addArtifactArg(ext_audit_lib);
    run_ext_cabi_audit.addFileArg(b.path("src/mlx_compat/c_abi.zig"));
    run_ext_cabi_audit.addFileArg(b.path("include/quicksilver.h"));
    run_ext_cabi_audit.addFileArg(b.path("include/quicksilver_ext.h"));
    run_ext_cabi_audit.addFileArg(b.path("include/quicksilver_backend.h"));
    run_ext_cabi_audit.addDirectoryArg(b.path("src/ext"));
    test_step.dependOn(&run_ext_cabi_audit.step);

    // Negative fixture proving `ext-cabi-audit` executes its `nm` symbol-table check (kills c5).
    const rogue_audit_wf = b.addWriteFiles();
    const rogue_audit_src = rogue_audit_wf.add(
        "rogue_export.zig",
        "pub export fn qs_rogue_unaudited_symbol() callconv(.c) void {}\n",
    );
    const rogue_audit_lib = b.addLibrary(.{
        .name = "quicksilver_rogue_audit_fixture",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = rogue_audit_src,
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_ext_cabi_audit_neg = b.addRunArtifact(ext_cabi_audit_exe);
    run_ext_cabi_audit_neg.addArtifactArg(rogue_audit_lib);
    run_ext_cabi_audit_neg.addFileArg(b.path("src/mlx_compat/c_abi.zig"));
    run_ext_cabi_audit_neg.addFileArg(b.path("include/quicksilver.h"));
    run_ext_cabi_audit_neg.addFileArg(b.path("include/quicksilver_ext.h"));
    run_ext_cabi_audit_neg.addFileArg(b.path("include/quicksilver_backend.h"));
    run_ext_cabi_audit_neg.addDirectoryArg(b.path("src/ext"));
    run_ext_cabi_audit_neg.expectExitCode(1);
    test_step.dependOn(&run_ext_cabi_audit_neg.step);

    // Quickpack (`qpk`) CLI binary (`zig build qpk` -> `zig-out/bin/qpk`), forwarded from `packages/quickpack`.
    const qpk_step = b.step("qpk", "Build the Quickpack (`qpk`) package manager & script runner CLI");
    const qpk_patch_probe_step = b.step("qpk-patch-probe", "Build the non-shipped patcher differential-test probe");
    if (qpk_dep_opt) |qpk_dep| {
        const qpk_bin_name = b.fmt("qpk{s}", .{target.result.exeFileExt()});
        qpk_step.dependOn(&b.addInstallBinFile(qpk_dep.namedLazyPath("qpk-cli"), qpk_bin_name).step);
        const probe_bin_name = b.fmt("qpk-patch-probe{s}", .{target.result.exeFileExt()});
        qpk_patch_probe_step.dependOn(&b.addInstallBinFile(qpk_dep.namedLazyPath("qpk-patch-probe"), probe_bin_name).step);
    } else {
        const missing_qpk = b.addFail("packages/quickpack is not in this tree");
        qpk_step.dependOn(&missing_qpk.step);
        qpk_patch_probe_step.dependOn(&missing_qpk.step);
    }

    // Quickquant (`qquant`) CLI binary (`zig build qquant` -> `zig-out/bin/qquant`).
    const qquant_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickquant/src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "quickquant", .module = qq_mod },
        },
    });
    const qquant_exe = b.addExecutable(.{
        .name = "qquant",
        .root_module = qquant_mod,
    });
    const qquant_step = b.step("qquant", "Build the Quickquant (`qquant`) quantization & conversion CLI");
    qquant_step.dependOn(&b.addInstallArtifact(qquant_exe, .{}).step);

    // Quickdevice (`quickdevice`) CLI, shared library, and C ABI audit forwarded from `packages/quickdevice`.
    const qdev_cli_step = b.step("quickdevice", "Build the Quickdevice (`quickdevice`) hardware capability probe & recipe matcher CLI");
    const qdev_lib_step = b.step("quickdevice-lib", "Build libquickdevice.{dylib,so} C11 ABI library and install include/quickdevice.h");
    {
        const qd_bin_name = b.fmt("quickdevice{s}", .{target.result.exeFileExt()});
        qdev_cli_step.dependOn(&b.addInstallBinFile(qdev_dep.namedLazyPath("quickdevice-cli"), qd_bin_name).step);

        const qd_lib_name = if (target.result.os.tag == .macos) "libquickdevice.dylib" else "libquickdevice.so";
        qdev_lib_step.dependOn(&b.addInstallLibFile(qdev_dep.namedLazyPath("quickdevice-shared"), qd_lib_name).step);
        qdev_lib_step.dependOn(&b.addInstallFile(qdev_dep.namedLazyPath("quickdevice-header"), "include/quickdevice.h").step);

        const qdev_cabi_audit_exe = b.addExecutable(.{
            .name = "quickdevice-cabi-audit",
            .root_module = qdev_dep.module("quickdevice_cabi_audit"),
        });
        const run_qdev_cabi_audit = b.addRunArtifact(qdev_cabi_audit_exe);
        run_qdev_cabi_audit.addFileArg(qdev_dep.namedLazyPath("quickdevice-shared"));
        run_qdev_cabi_audit.addFileArg(qdev_dep.path("src/c_abi.zig"));
        run_qdev_cabi_audit.addFileArg(qdev_dep.namedLazyPath("quickdevice-header"));
        run_qdev_cabi_audit.addDirectoryArg(qdev_dep.path("src"));
        qdev_test_step.dependOn(&run_qdev_cabi_audit.step);
    }

    // Modular Dynamic GPU Backend Extensions (`zig build backends` or `zig build quick<metal|cuda|rdna4|hip>`).
    // Each builds a standalone shared library (`libquick<name>.{dylib,so}`) installed by `qpk`
    // into `.quickpack/backends/` and dynamically discovered via `QUICKSILVER_BACKEND_PATH`.
    const backends_step = b.step("backends", "Build all 4 modular GPU backend extensions (quickmetal, quickcuda, quickrdna4, quickhip)");
    const backend_specs = [_]struct {
        cli: []const u8,
        lib_name: []const u8,
        src: []const u8,
        desc: []const u8,
    }{
        .{
            .cli = "quickmetal",
            .lib_name = "quickmetal",
            .src = "packages/backends/quickmetal/src/plugin.zig",
            .desc = "Build the standalone Apple Metal + NAX backend extension (libquickmetal)",
        },
        .{
            .cli = "quickcuda",
            .lib_name = "quickcuda",
            .src = "packages/backends/quickcuda/src/plugin.zig",
            .desc = "Build the standalone NVIDIA CUDA backend extension (libquickcuda)",
        },
        .{
            .cli = "quickrdna4",
            .lib_name = "quickrdna4",
            .src = "packages/backends/quickrdna4/src/plugin.zig",
            .desc = "Build the standalone Direct AMD RDNA 4 (GFX12) HSA-AQL backend extension (libquickrdna4)",
        },
        .{
            .cli = "quickhip",
            .lib_name = "quickhip",
            .src = "packages/backends/quickhip/src/plugin.zig",
            .desc = "Build the standalone AMD ROCm/HIP backend extension (libquickhip)",
        },
    };
    for (backend_specs) |spec| {
        const bmod = b.createModule(.{
            .root_source_file = b.path(spec.src),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
        });
        const blib = b.addLibrary(.{
            .name = spec.lib_name,
            .linkage = .dynamic,
            .root_module = bmod,
        });
        const binstall = b.addInstallArtifact(blib, .{});
        const bstep = b.step(spec.cli, spec.desc);
        bstep.dependOn(&binstall.step);
        backends_step.dependOn(&binstall.step);
    }
}
