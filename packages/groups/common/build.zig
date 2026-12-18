// SPDX-License-Identifier: Apache-2.0
const std = @import("std");

/// Build options locating the single-owner Metal toolchain verifier (`scripts/ci/fetch-pinned.sh`).
pub fn addValidatorOptions(
    b: *std.Build,
    fetch_pinned: std.Build.LazyPath,
) *std.Build.Step.Options {
    const opts = b.addOptions();
    opts.addOptionPath("fetch_pinned_path", fetch_pinned);
    return opts;
}

/// Build options compiling `qs_smoke_kernel.qk.hpp` to `qs_smoke.metallib` on macOS using
/// `scripts/ci/fetch-pinned.sh --verify metal-toolchain` (the single owner of Metal toolchain pinning).
pub fn addSmokeMetallibTestOptions(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    include_dir: std.Build.LazyPath,
    smoke_kernel: std.Build.LazyPath,
    fetch_pinned: std.Build.LazyPath,
    pins_tsv: std.Build.LazyPath,
) *std.Build.Step.Options {
    const opts = b.addOptions();
    if (b.graph.host.result.os.tag == .macos and target.result.os.tag == .macos) {
        const mtlb_cmd = b.addSystemCommand(&.{
            "/bin/bash",
            "-euo",
            "pipefail",
            "-c",
            "VERIFY_OUT=$(/bin/bash \"$1\" --verify metal-toolchain); " ++
                "IFS=$'\\t' read -r METAL METALLIB _ _ _ <<< \"$VERIFY_OUT\"; " ++
                "\"$METAL\" -x metal -std=metal3.2 -O2 -fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -I\"$2\" -c \"$3\" -o \"$4\"; " ++
                "\"$METALLIB\" \"$4\" -o \"$5\"",
            "--",
        });
        mtlb_cmd.setName("quickgroup-common-smoke-metallib");
        mtlb_cmd.addFileArg(fetch_pinned);
        mtlb_cmd.addFileInput(pins_tsv);
        mtlb_cmd.addDirectoryArg(include_dir);
        mtlb_cmd.addFileArg(smoke_kernel);
        _ = mtlb_cmd.addOutputFileArg("qs_smoke.air");
        const mtlb_out = mtlb_cmd.addOutputFileArg("qs_smoke.metallib");
        opts.addOption(bool, "has_smoke_metallib", true);
        opts.addOptionPath("smoke_metallib_path", mtlb_out);
    } else {
        opts.addOption(bool, "has_smoke_metallib", false);
        opts.addOption([]const u8, "smoke_metallib_path", "");
    }
    return opts;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const ptx_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "c++" });
    ptx_cmd.setName("quickgroup-common-smoke-ptx");
    ptx_cmd.addArgs(&.{ "-x", "c++", "-target", "nvptx64-cuda", "-mcpu=sm_86", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fdenormal-fp-math=ieee", "-DQS_REQUIRE_PRECISE=1", "-Wno-unused-command-line-argument", "-S", "-I" });
    ptx_cmd.addDirectoryArg(b.path("include"));
    ptx_cmd.addFileArg(b.path("include/qs_smoke_kernel.qk.hpp"));
    ptx_cmd.addArg("-o");
    const ptx_out = ptx_cmd.addOutputFileArg("qs_smoke_sm86.ptx");

    const fetch_pinned = b.path("../../../scripts/ci/fetch-pinned.sh");
    const pins_tsv = b.path("../../../scripts/ci/pins.tsv");
    const val_opts = addValidatorOptions(b, fetch_pinned);
    const test_opts = addSmokeMetallibTestOptions(
        b,
        target,
        b.path("include"),
        b.path("include/qs_smoke_kernel.qk.hpp"),
        fetch_pinned,
        pins_tsv,
    );

    const mod = b.addModule("quickgroup_common", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod.addAnonymousImport("qs_kernel.h", .{ .root_source_file = b.path("include/qs_kernel.h") });
    mod.addAnonymousImport("qs_smoke_kernel.qk.hpp", .{ .root_source_file = b.path("include/qs_smoke_kernel.qk.hpp") });
    mod.addAnonymousImport("qs_smoke_sm86.ptx", .{ .root_source_file = ptx_out });
    mod.addOptions("kg_val_opts", val_opts);
    mod.addOptions("kg_test_opts", test_opts);

    const unit_tests = b.addTest(.{
        .name = "quickgroup-common-test",
        .root_module = mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const val_cli_mod = b.createModule(.{
        .root_source_file = b.path("src/validate_cli.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    val_cli_mod.addOptions("kg_val_opts", val_opts);
    const val_cli = b.addExecutable(.{
        .name = "qs-kg-validate",
        .root_module = val_cli_mod,
    });
    b.installArtifact(val_cli);

    // Compile and run the REAL `qs_kernel.h` HIP/AMDGCN branch in both precise and fast modes for Wave32 & Wave64.
    const w64_precise_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_precise_mod.addIncludePath(b.path("include"));
    w64_precise_mod.addCSourceFile(.{
        .file = b.path("test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", "-DQS_REQUIRE_PRECISE=1" },
    });
    const w64_precise_exe = b.addExecutable(.{
        .name = "qs-wave64-precise-test",
        .root_module = w64_precise_mod,
    });

    const w64_fast_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_fast_mod.addIncludePath(b.path("include"));
    w64_fast_mod.addCSourceFile(.{
        .file = b.path("test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", "-DQS_FAST_MATH=1" },
    });
    const w64_fast_exe = b.addExecutable(.{
        .name = "qs-wave64-fast-test",
        .root_module = w64_fast_mod,
    });

    const test_step = b.step("test", "Run quickgroup-common unit tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&b.addRunArtifact(w64_precise_exe).step);
    test_step.dependOn(&b.addRunArtifact(w64_fast_exe).step);
}
