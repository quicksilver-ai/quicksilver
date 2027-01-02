//! Standalone Zig 0.17.1 build root for `quickpack` (`qpk`) and its companion `quickdevice` CLI.
//!
//! Default install (`zig build [--prefix <dir>] [-Doptimize=ReleaseFast]`):
//!   Installs exactly `bin/qpk` and `bin/quickdevice`.
//!
//! Named steps:
//! - `zig build qpk`             -> installs `bin/qpk`
//! - `zig build quickdevice`     -> installs `bin/quickdevice`
//! - `zig build qpk-patch-probe` -> installs `bin/qpk-patch-probe` (non-shipped differential-test probe)
//! - `zig build fault-cli`       -> installs `bin/qpk-fault-cli` (non-shipped recovery fault-injection CLI)
//! - `zig build test`            -> runs `quickpack-test`

const std = @import("std");
const quickdevice_build = @import("quickdevice");

/// Creates the `qpk_build_opts` module supplying `host_metal_backend_rev: []const u8` (R5).
/// - When `-Dhost-rev=<rev>` is supplied, passes it directly into `qpk_build_opts` where
///   `src/manifest.zig`'s comptime check (single owner) validates it and fails compilation closed
///   on invalid inputs.
/// - Otherwise runs `git -C <pkg_dir> rev-parse HEAD` as an uncached (`has_side_effects = true`)
///   build step so `git commit` / `git rebase` never leave a stale cached revision, falling back
///   to `"main"` when built from a non-git source archive.
const quickpack_zon = @import("build.zig.zon");

fn createHostRevModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const req_zig = quickpack_zon.minimum_zig_version;
    if (b.option([]const u8, "host-rev", "Override default git revision for backend:metal shorthand")) |explicit| {
        const opts = b.addOptions();
        opts.addOption([]const u8, "host_metal_backend_rev", explicit);
        opts.addOption([]const u8, "required_zig_version", req_zig);
        return opts.createModule();
    }
    const gen = b.addSystemCommand(&.{ "/bin/sh", "-c", quickdevice_build.RESOLVE_GIT_REV_SH, "resolve-git-rev.sh", "qpk" });
    gen.setName("qpk-host-rev");
    gen.has_side_effects = true;
    gen.addDirectoryArg(b.path("."));
    const out_file = gen.addOutputFileArg("qpk_host_rev.zig");
    gen.addArg(req_zig);
    return b.createModule(.{
        .root_source_file = out_file,
        .target = target,
        .optimize = optimize,
    });
}

fn createQpkModule(
    b: *std.Build,
    root_source_file: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    quickdevice_mod: *std.Build.Module,
    backend_catalog_mod: *std.Build.Module,
    qsyaml_mod: *std.Build.Module,
    fsopen_mod: *std.Build.Module,
    qsenv_mod: *std.Build.Module,
    qsgate_mod: *std.Build.Module,
    quickterm_mod: *std.Build.Module,
    build_opts_mod: *std.Build.Module,
    include_skill: bool,
    /// Under this name other packages can take the module.
    public_name: ?[]const u8,
) *std.Build.Module {
    const create: std.Build.Module.CreateOptions = .{
        .root_source_file = root_source_file,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = quickdevice_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "quickterm", .module = quickterm_mod },
            .{ .name = "qpk_build_opts", .module = build_opts_mod },
        },
    };
    const mod = if (public_name) |name| b.addModule(name, create) else b.createModule(create);
    if (include_skill) {
        mod.addAnonymousImport("skill_quickpack", .{ .root_source_file = b.path("skills/quickpack/SKILL.md") });
        mod.addAnonymousImport("skill_qpk-simple", .{ .root_source_file = b.path("skills/qpk-simple/SKILL.md") });
        mod.addAnonymousImport("skill_quickserve", .{ .root_source_file = b.path("skills/quickserve/SKILL.md") });
        mod.addAnonymousImport("skill_quicksilver-dev", .{ .root_source_file = b.path("skills/quicksilver-dev/SKILL.md") });
        mod.addAnonymousImport("skill_quickpack-authoring", .{ .root_source_file = b.path("skills/quickpack-authoring/SKILL.md") });
        mod.addAnonymousImport("skill_quickengine-authoring", .{ .root_source_file = b.path("skills/quickengine-authoring/SKILL.md") });
        mod.addAnonymousImport("skill_quickbackend-authoring", .{ .root_source_file = b.path("skills/quickbackend-authoring/SKILL.md") });
        mod.addAnonymousImport("skill_quickllm-and-quant", .{ .root_source_file = b.path("skills/quickllm-and-quant/SKILL.md") });
        mod.addAnonymousImport("skill_kgdag-architecture", .{ .root_source_file = b.path("skills/kgdag-architecture/SKILL.md") });
        mod.addAnonymousImport("skill_kgdag-hook-design", .{ .root_source_file = b.path("skills/kgdag-hook-design/SKILL.md") });
        mod.addAnonymousImport("skill_kgdag-op-contract-dispatch", .{ .root_source_file = b.path("skills/kgdag-op-contract-dispatch/SKILL.md") });
        mod.addAnonymousImport("skill_kgdag-row-fold-and-tile-reuse", .{ .root_source_file = b.path("skills/kgdag-row-fold-and-tile-reuse/SKILL.md") });
        mod.addAnonymousImport("skill_kgdag-air-zero-overhead", .{ .root_source_file = b.path("skills/kgdag-air-zero-overhead/SKILL.md") });
        mod.addAnonymousImport("skill_kgdag-verification-parity", .{ .root_source_file = b.path("skills/kgdag-verification-parity/SKILL.md") });
        mod.addAnonymousImport("skill_kernel-port-numerics", .{ .root_source_file = b.path("skills/kernel-port-numerics/SKILL.md") });
        mod.addAnonymousImport("skill_kernel-port-speed", .{ .root_source_file = b.path("skills/kernel-port-speed/SKILL.md") });
        mod.addAnonymousImport("skill_cuda-backend-porting", .{ .root_source_file = b.path("skills/cuda-backend-porting/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-platform-state", .{ .root_source_file = b.path("skills/perf-lens-platform-state/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-algorithmic-work", .{ .root_source_file = b.path("skills/perf-lens-algorithmic-work/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-determinism-parity", .{ .root_source_file = b.path("skills/perf-lens-determinism-parity/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-bubbles", .{ .root_source_file = b.path("skills/perf-lens-bubbles/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-drains", .{ .root_source_file = b.path("skills/perf-lens-drains/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-stalls", .{ .root_source_file = b.path("skills/perf-lens-stalls/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-starvation", .{ .root_source_file = b.path("skills/perf-lens-starvation/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-threadgroup-scheduling", .{ .root_source_file = b.path("skills/perf-lens-threadgroup-scheduling/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-occupancy", .{ .root_source_file = b.path("skills/perf-lens-occupancy/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-memory-hierarchy", .{ .root_source_file = b.path("skills/perf-lens-memory-hierarchy/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-slc-residency", .{ .root_source_file = b.path("skills/perf-lens-slc-residency/SKILL.md") });
        mod.addAnonymousImport("skill_perf-lens-compute-unit", .{ .root_source_file = b.path("skills/perf-lens-compute-unit/SKILL.md") });
    }
    mod.addAnonymousImport("qpk_paths_tsv", .{
        .root_source_file = b.path("qpk-paths.tsv"),
    });
    return mod;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qd_dep = b.dependency("quickdevice", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const fsopen_dep = b.dependency("fsopen", .{
        .target = target,
        .optimize = optimize,
    });
    const qsenv_dep = b.dependency("qsenv", .{
        .target = target,
        .optimize = optimize,
    });
    const qsgate_dep = b.dependency("qsgate", .{
        .target = target,
        .optimize = optimize,
    });
    const quickterm_dep = b.dependency("quickterm", .{
        .target = target,
        .optimize = optimize,
    });

    const quickdevice_mod = qd_dep.module("quickdevice");
    const backend_catalog_mod = qd_dep.module("backend_catalog");
    const qsyaml_mod = qsyaml_dep.module("qsyaml");
    const fsopen_mod = fsopen_dep.module("fsopen");
    const qsenv_mod = qsenv_dep.module("qsenv");
    const qsgate_mod = qsgate_dep.module("qsgate");
    const quickterm_mod = quickterm_dep.module("quickterm");

    const build_opts_mod = createHostRevModule(b, target, optimize);
    const test_release_key = b.option(
        []const u8,
        "test-release-key",
        "Public key 'ssh-ed25519 <key>' that qpk trusts for quicksilver-ai/* instead of release-keys.pub (test builds only)",
    ) orelse "";
    const trust_opts = b.addOptions();
    trust_opts.addOption([]const u8, "test_release_key", test_release_key);
    const trust_opts_mod = trust_opts.createModule();

    const qpk_mod = createQpkModule(b, b.path("src/main.zig"), target, optimize, quickdevice_mod, backend_catalog_mod, qsyaml_mod, fsopen_mod, qsenv_mod, qsgate_mod, quickterm_mod, build_opts_mod, true, null);
    const qpk_exe = b.addExecutable(.{
        .name = "qpk",
        .root_module = qpk_mod,
    });

    const qpk_patch_probe_mod = createQpkModule(b, b.path("src/patch_probe.zig"), target, optimize, quickdevice_mod, backend_catalog_mod, qsyaml_mod, fsopen_mod, qsenv_mod, qsgate_mod, quickterm_mod, build_opts_mod, false, null);
    const qpk_patch_probe_exe = b.addExecutable(.{
        .name = "qpk-patch-probe",
        .root_module = qpk_patch_probe_mod,
    });

    const qpk_release_sums_mod = createQpkModule(b, b.path("src/release_sums_cli.zig"), target, optimize, quickdevice_mod, backend_catalog_mod, qsyaml_mod, fsopen_mod, qsenv_mod, qsgate_mod, quickterm_mod, build_opts_mod, false, null);
    const qpk_release_sums_exe = b.addExecutable(.{
        .name = "qpk-release-sums",
        .root_module = qpk_release_sums_mod,
    });

    const qpk_short_names_scan_mod = createQpkModule(b, b.path("src/short_names_scan.zig"), target, optimize, quickdevice_mod, backend_catalog_mod, qsyaml_mod, fsopen_mod, qsenv_mod, qsgate_mod, quickterm_mod, build_opts_mod, false, null);
    const qpk_short_names_scan_exe = b.addExecutable(.{
        .name = "qpk-short-names-scan",
        .root_module = qpk_short_names_scan_mod,
    });

    const qpk_own_license_check_mod = createQpkModule(b, b.path("src/own_license_check.zig"), target, optimize, quickdevice_mod, backend_catalog_mod, qsyaml_mod, fsopen_mod, qsenv_mod, qsgate_mod, quickterm_mod, build_opts_mod, false, null);
    const qpk_own_license_check_exe = b.addExecutable(.{
        .name = "qpk-own-license-check",
        .root_module = qpk_own_license_check_mod,
    });

    const qpk_fault_mod = createQpkModule(b, b.path("src/fault_cli.zig"), target, optimize, quickdevice_mod, backend_catalog_mod, qsyaml_mod, fsopen_mod, qsenv_mod, qsgate_mod, quickterm_mod, build_opts_mod, true, null);
    const qpk_fault_exe = b.addExecutable(.{
        .name = "qpk-fault-cli",
        .root_module = qpk_fault_mod,
    });

    const qpk_lookup_mod = b.addModule("quickpack_lookup", .{
        .root_source_file = b.path("src/lookup.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = quickdevice_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "quickterm", .module = quickterm_mod },
            .{ .name = "qpk_build_opts", .module = build_opts_mod },
        },
    });
    qpk_lookup_mod.addAnonymousImport("qpk_paths_tsv", .{
        .root_source_file = b.path("qpk-paths.tsv"),
    });
    const qpk_scanner_mod = createQpkModule(b, b.path("src/scanner.zig"), target, optimize, quickdevice_mod, backend_catalog_mod, qsyaml_mod, fsopen_mod, qsenv_mod, qsgate_mod, quickterm_mod, build_opts_mod, false, "quickpack_scanner");
    // For `qsrv`, which starts `qpk install`.
    _ = b.addModule("quickpack_program", .{
        .root_source_file = b.path("src/program.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qpk_lookup_tests = b.addTest(.{
        .name = "quickpack-lookup-test",
        .root_module = qpk_lookup_mod,
    });

    const qpk_test_mod = b.addModule("quickpack_tests", .{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = quickdevice_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "quickterm", .module = quickterm_mod },
            .{ .name = "qpk_build_opts", .module = build_opts_mod },
        },
    });
    qpk_test_mod.addAnonymousImport("qpk_paths_tsv", .{
        .root_source_file = b.path("qpk-paths.tsv"),
    });
    qpk_test_mod.addAnonymousImport("skill_quickpack", .{ .root_source_file = b.path("skills/quickpack/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_qpk-simple", .{ .root_source_file = b.path("skills/qpk-simple/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_quickserve", .{ .root_source_file = b.path("skills/quickserve/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_quicksilver-dev", .{ .root_source_file = b.path("skills/quicksilver-dev/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_quickpack-authoring", .{ .root_source_file = b.path("skills/quickpack-authoring/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_quickengine-authoring", .{ .root_source_file = b.path("skills/quickengine-authoring/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_quickbackend-authoring", .{ .root_source_file = b.path("skills/quickbackend-authoring/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_quickllm-and-quant", .{ .root_source_file = b.path("skills/quickllm-and-quant/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kgdag-architecture", .{ .root_source_file = b.path("skills/kgdag-architecture/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kgdag-hook-design", .{ .root_source_file = b.path("skills/kgdag-hook-design/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kgdag-op-contract-dispatch", .{ .root_source_file = b.path("skills/kgdag-op-contract-dispatch/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kgdag-row-fold-and-tile-reuse", .{ .root_source_file = b.path("skills/kgdag-row-fold-and-tile-reuse/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kgdag-air-zero-overhead", .{ .root_source_file = b.path("skills/kgdag-air-zero-overhead/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kgdag-verification-parity", .{ .root_source_file = b.path("skills/kgdag-verification-parity/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kernel-port-numerics", .{ .root_source_file = b.path("skills/kernel-port-numerics/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_kernel-port-speed", .{ .root_source_file = b.path("skills/kernel-port-speed/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_cuda-backend-porting", .{ .root_source_file = b.path("skills/cuda-backend-porting/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-platform-state", .{ .root_source_file = b.path("skills/perf-lens-platform-state/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-algorithmic-work", .{ .root_source_file = b.path("skills/perf-lens-algorithmic-work/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-determinism-parity", .{ .root_source_file = b.path("skills/perf-lens-determinism-parity/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-bubbles", .{ .root_source_file = b.path("skills/perf-lens-bubbles/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-drains", .{ .root_source_file = b.path("skills/perf-lens-drains/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-stalls", .{ .root_source_file = b.path("skills/perf-lens-stalls/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-starvation", .{ .root_source_file = b.path("skills/perf-lens-starvation/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-threadgroup-scheduling", .{ .root_source_file = b.path("skills/perf-lens-threadgroup-scheduling/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-occupancy", .{ .root_source_file = b.path("skills/perf-lens-occupancy/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-memory-hierarchy", .{ .root_source_file = b.path("skills/perf-lens-memory-hierarchy/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-slc-residency", .{ .root_source_file = b.path("skills/perf-lens-slc-residency/SKILL.md") });
    qpk_test_mod.addAnonymousImport("skill_perf-lens-compute-unit", .{ .root_source_file = b.path("skills/perf-lens-compute-unit/SKILL.md") });
    const qpk_tests = b.addTest(.{
        .name = "quickpack-test",
        .root_module = qpk_test_mod,
    });

    const qpk_e4_api_mod = b.createModule(.{
        .root_source_file = b.path("src/e4_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = quickdevice_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "quickterm", .module = quickterm_mod },
            .{ .name = "qpk_build_opts", .module = build_opts_mod },
        },
    });
    qpk_e4_api_mod.addAnonymousImport("qpk_paths_tsv", .{
        .root_source_file = b.path("qpk-paths.tsv"),
    });
    inline for (.{ qpk_mod, qpk_patch_probe_mod, qpk_release_sums_mod, qpk_fault_mod, qpk_lookup_mod, qpk_scanner_mod, qpk_test_mod, qpk_e4_api_mod }) |m| {
        m.addImport("qpk_trust_opts", trust_opts_mod);
        m.addAnonymousImport("official_release_keys", .{
            .root_source_file = b.path("release-keys.pub"),
        });
    }
    const qpk_e4_opts = b.addOptions();
    qpk_e4_opts.addOptionPath("qpk_paths_file", b.path("qpk-paths.tsv"));
    const qpk_e4_mod = b.addModule("quickpack_e4_stage_tests", .{
        .root_source_file = b.path("test/stage_e4_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qpk_e4_api", .module = qpk_e4_api_mod },
            .{ .name = "qpk_e4_opts", .module = qpk_e4_opts.createModule() },
        },
    });
    const qpk_e4_tests = b.addTest(.{
        .name = "quickpack-e4-stage-test",
        .root_module = qpk_e4_mod,
    });
    const run_qpk_e4_tests = b.addRunArtifact(qpk_e4_tests);
    run_qpk_e4_tests.has_side_effects = true;
    const e4_step = b.step("e4-stage-test", "Run E4 staged files: backend build verification from git archive HEAD (#905)");
    e4_step.dependOn(&run_qpk_e4_tests.step);

    // Named lazy paths for root forwarding without duplicating the module graph.
    b.addNamedLazyPath("qpk-cli", qpk_exe.getEmittedBin());
    b.addNamedLazyPath("qpk-patch-probe", qpk_patch_probe_exe.getEmittedBin());
    b.addNamedLazyPath("qpk-release-sums", qpk_release_sums_exe.getEmittedBin());
    b.addNamedLazyPath("qpk-own-license-check", qpk_own_license_check_exe.getEmittedBin());
    b.addNamedLazyPath("qpk-short-names-scan", qpk_short_names_scan_exe.getEmittedBin());
    b.addNamedLazyPath("quickdevice-cli", qd_dep.namedLazyPath("quickdevice-cli"));

    const qd_bin_name = b.fmt("quickdevice{s}", .{target.result.exeFileExt()});
    const install_qpk = b.addInstallArtifact(qpk_exe, .{});
    const install_qd = b.addInstallBinFile(qd_dep.namedLazyPath("quickdevice-cli"), qd_bin_name);

    // Default install step produces exactly `bin/qpk` and `bin/quickdevice`.
    b.getInstallStep().dependOn(&install_qpk.step);
    b.getInstallStep().dependOn(&install_qd.step);

    const qpk_step = b.step("qpk", "Build and install the Quickpack (`qpk`) CLI binary");
    qpk_step.dependOn(&install_qpk.step);

    const qd_step = b.step("quickdevice", "Build and install the companion Quickdevice (`quickdevice`) CLI binary");
    qd_step.dependOn(&install_qd.step);

    const patch_probe_step = b.step("qpk-patch-probe", "Build the non-shipped patcher differential-test probe");
    patch_probe_step.dependOn(&b.addInstallArtifact(qpk_patch_probe_exe, .{}).step);

    const release_sums_step = b.step("qpk-release-sums", "Build the non-shipped single-owner SHA256SUMS/sig helper");
    release_sums_step.dependOn(&b.addInstallArtifact(qpk_release_sums_exe, .{}).step);

    const fault_cli_step = b.step("fault-cli", "Build the non-shipped fault-injection CLI for recovery tests");
    fault_cli_step.dependOn(&b.addInstallArtifact(qpk_fault_exe, .{}).step);

    const run_qpk_lookup_tests = b.addRunArtifact(qpk_lookup_tests);
    const lookup_test_step = b.step("lookup-test", "Run isolated quickpack_lookup read-only unit tests");
    lookup_test_step.dependOn(&run_qpk_lookup_tests.step);

    const run_qpk_tests = b.addRunArtifact(qpk_tests);
    // quickpack-test reads repo manifests, recipes, and fixtures at run time without declaring
    // them as build inputs, so it must never return a cached pass after a data-only edit.
    run_qpk_tests.has_side_effects = true;
    const test_step = b.step("test", "Run Quickpack headless unit tests");
    test_step.dependOn(&run_qpk_lookup_tests.step);
    test_step.dependOn(&run_qpk_tests.step);
    // quickpack-test runs the tests of the scanner. This one shows that its module compiles without the rest of qpk.
    const qpk_scanner_tests = b.addTest(.{
        .name = "quickpack-scanner-test",
        .root_module = qpk_scanner_mod,
    });
    test_step.dependOn(&qpk_scanner_tests.step);
}
