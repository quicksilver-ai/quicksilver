// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-catalog`, and the one place that makes its modules: the list of all Metal kernels, the generator and
//! the precompiler behind it, and a core that has the catalog.
//!
//! In every function, `b` owns the new modules and steps, and `pkg` is the builder of this package, which finds its files.

const std = @import("std");
const core_build = @import("quicksilver_core");
const common_build = @import("quickgroup_common");
const elem_build = @import("quickgroup_elem");
const formats_build = @import("quickgroup_formats");
const fusion_build = @import("quickgroup_fusion");
const llm_build = @import("quickgroup_llm");
const nax_bf16_build = @import("quickgroup_nax_bf16");
const nax_build = @import("quickgroup_nax");
const nax_int8_build = @import("quickgroup_nax_int8");
const ops_build = @import("quickgroup_ops");
const llm_linear_kernels = @import("src/llm_linear_kernels.zig");
const compiled_kernels = @import("src/compiled_kernels.zig");

/// A kernel group with the headers that the generator composes.
pub const ComposableGroup = struct {
    name: []const u8,
    units: []const []const u8,
};

pub const KERNEL_GROUPS = [_]ComposableGroup{
    .{ .name = "elem", .units = &elem_build.KERNEL_UNITS },
    .{ .name = "fusion", .units = &fusion_build.KERNEL_UNITS },
    .{ .name = "llm", .units = &llm_build.KERNEL_UNITS },
    .{ .name = "nax_int8", .units = &nax_int8_build.KERNEL_UNITS },
    .{ .name = "nax_bf16", .units = &nax_bf16_build.KERNEL_UNITS },
    .{ .name = "nax", .units = &nax_build.KERNEL_UNITS },
    .{ .name = "ops", .units = &ops_build.KERNEL_UNITS },
};

/// Every kernel group, in the order of the generated catalog.
fn allGroups(pkg: *std.Build) [16]common_build.Group {
    return .{
        common_build.smokeGroup(pkg.dependency("quickgroup_common", .{}).builder),
        common_build.kernelGroup("elem", pkg.dependency("quickgroup_elem", .{}).builder, "."),
        common_build.kernelGroup("formats", pkg.dependency("quickgroup_formats", .{}).builder, "."),
        common_build.kernelGroup("fusion", pkg.dependency("quickgroup_fusion", .{}).builder, "."),
        common_build.kernelGroup("gather", pkg.dependency("quickgroup_gather", .{}).builder, "."),
        common_build.kernelGroup("llm", pkg.dependency("quickgroup_llm", .{}).builder, "."),
        common_build.kernelGroup("nax", pkg.dependency("quickgroup_nax", .{}).builder, "."),
        common_build.kernelGroup("nax_bf16", pkg.dependency("quickgroup_nax_bf16", .{}).builder, "."),
        common_build.kernelGroup("nax_int8", pkg.dependency("quickgroup_nax_int8", .{}).builder, "."),
        common_build.kernelGroup("ops", pkg.dependency("quickgroup_ops", .{}).builder, "."),
        common_build.kernelGroup("rdna_attn", pkg.dependency("quickgroup_rdna_attn", .{}).builder, "."),
        common_build.kernelGroup("rdna_drafter", pkg.dependency("quickgroup_rdna_drafter", .{}).builder, "."),
        common_build.kernelGroup("rdna_matmul", pkg.dependency("quickgroup_rdna_matmul", .{}).builder, "."),
        common_build.kernelGroup("rdna_moe", pkg.dependency("quickgroup_rdna_moe", .{}).builder, "."),
        common_build.kernelGroup("rdna_recurrent", pkg.dependency("quickgroup_rdna_recurrent", .{}).builder, "."),
        common_build.kernelGroup("rdna_sampling", pkg.dependency("quickgroup_rdna_sampling", .{}).builder, "."),
    };
}

/// MLX headers in front of the generated kernels that call MLX's functions (`quickgroup-fusion/src/mlx_references.zig`).
const MLX_PRELUDES = [_]struct { name: []const u8, headers: []const []const u8 }{
    .{ .name = "mlx_prelude_quantized", .headers = &.{
        "utils.h", "steel/gemm/gemm.h", "quantized_utils.h", "quantized.h", "unary_ops.h", "binary_ops.h",
    } },
    .{ .name = "mlx_prelude_quantized_nax", .headers = &.{
        "utils.h", "steel/gemm/gemm.h", "steel/gemm/nax.h", "steel/gemm/loader.h", "quantized_nax.h", "unary_ops.h", "binary_ops.h",
    } },
};

/// The builder of a kernel group. It only finds the files: target and optimize mode of a module come from the module that
/// goes into `addGroup`, `addGraphs` or `addFusion`.
fn groupPkg(pkg: *std.Build, comptime name: []const u8) *std.Build {
    return pkg.dependency("quickgroup_" ++ name, .{}).builder;
}

/// The kernel files of all groups, with their includes expanded.
pub const KernelUnits = struct {
    dir: std.Build.LazyPath,
    flatten: *std.Build.Module,
};

pub fn addKernelUnits(b: *std.Build, pkg: *std.Build) KernelUnits {
    const flatten = common_build.addFlatten(b, pkg.dependency("quickgroup_common", .{}).builder);

    const run = b.addRunArtifact(flatten);
    run.setName("metal-flatten (kernel units)");
    run.addDirectoryArg(pkg.dependency("mlx_stock_metal", .{}).builder.path("."));
    const dir = run.addOutputDirectoryArg("kernel_units");
    _ = run.addDepFileOutputArg("kernel_units.d");
    run.addArg("--preamble");
    run.addFileArg(pkg.path("src/indexing_jit_preamble.metal"));
    run.addArg("--preamble");
    run.addFileArg(pkg.path("src/compiled_jit_preamble.metal"));
    const preludes = b.addWriteFiles();
    inline for (MLX_PRELUDES) |prelude| {
        comptime var src: []const u8 = "";
        inline for (prelude.headers) |h| src = src ++ "#include \"mlx/backend/metal/kernels/" ++ h ++ "\"\n";
        run.addArg("--preamble");
        run.addFileArg(preludes.add(prelude.name ++ ".metal", src));
    }
    for (allGroups(pkg)) |group| group.addUnitArgs(run);
    return .{ .dir = dir, .flatten = flatten.root_module };
}

/// The modules of the kernel groups that the list of kernels takes, for one target and optimize mode.
pub const Groups = struct {
    header: *std.Build.Module,
    op_contract: *std.Build.Module,
    math_mode: *std.Build.Module,
    smoke_msl: *std.Build.Module,
    formats_msl: *std.Build.Module,
    fusion_standalone_msl: *std.Build.Module,
    elem: *std.Build.Module,
    llm: *std.Build.Module,
    nax: *std.Build.Module,
    ops: *std.Build.Module,
    generated_units: *std.Build.Module,

    /// For the audit of the build graph.
    pub fn modules(self: Groups) [@typeInfo(Groups).@"struct".field_names.len]*std.Build.Module {
        return .{
            self.header,
            self.op_contract,
            self.math_mode,
            self.smoke_msl,
            self.formats_msl,
            self.fusion_standalone_msl,
            self.elem,
            self.llm,
            self.nax,
            self.ops,
            self.generated_units,
        };
    }
};

/// `math_mode` must be that of the core in the same program. Target and optimize mode come from it.
pub fn addGroups(b: *std.Build, pkg: *std.Build, math_mode: *std.Build.Module, units: KernelUnits) Groups {
    const common = pkg.dependency("quickgroup_common", .{
        .target = math_mode.resolved_target.?,
        .optimize = math_mode.optimize.?,
    });
    const header = common.module("quickgroup_common_header");
    return .{
        .header = header,
        // From the header: a second `dependency` call can return another instance.
        .op_contract = core_build.importOf(header, "op_contract"),
        .math_mode = math_mode,
        .smoke_msl = common.module("quickgroup_common_smoke_msl"),
        .formats_msl = formats_build.addMsl(b, groupPkg(pkg, "formats"), header),
        .fusion_standalone_msl = fusion_build.addStandaloneMsl(b, groupPkg(pkg, "fusion"), header),
        .elem = elem_build.addGroup(b, groupPkg(pkg, "elem"), header),
        .llm = llm_build.addGroup(b, groupPkg(pkg, "llm"), header),
        .nax = nax_build.addGroup(b, groupPkg(pkg, "nax"), header),
        .ops = ops_build.addGroup(b, groupPkg(pkg, "ops"), header),
        .generated_units = b.createModule(.{
            .root_source_file = units.dir.path(b, "generated_units.zig"),
            .target = math_mode.resolved_target,
            .optimize = math_mode.optimize,
        }),
    };
}

/// The generator `qs-fusion-gen`, and the two sets of kernels that it makes.
pub const Generator = struct {
    exe: *std.Build.Step.Compile,
    fusion: *std.Build.Module,
    elem_graphs: *std.Build.Module,
    llm_graphs: *std.Build.Module,
    nax_graphs: *std.Build.Module,
    nax_bf16_graphs: *std.Build.Module,
    nax_int8_graphs: *std.Build.Module,
    ops_graphs: *std.Build.Module,
    /// `fusion_metal_units.zig` with the kernels that the host code launches.
    used_units: std.Build.LazyPath,
    /// All graphs, for tests and checks.
    all_dir: std.Build.LazyPath,
    /// `fusion_metal_units.zig` in `all_dir`.
    all_units: std.Build.LazyPath,
};

/// `quicksilver` is a core for the build machine without a catalog: the generator makes the catalog, so it cannot use one.
/// `groups` must have the same target.
pub fn addGenerator(
    b: *std.Build,
    pkg: *std.Build,
    units: KernelUnits,
    quicksilver: *std.Build.Module,
    groups: Groups,
    with_mlx_kernels: bool,
) Generator {
    const fusion = fusion_build.addFusion(b, groupPkg(pkg, "fusion"), quicksilver, groups.fusion_standalone_msl);
    const elem_graphs = elem_build.addGraphs(b, groupPkg(pkg, "elem"), fusion);
    const llm_graphs = llm_build.addGraphs(b, groupPkg(pkg, "llm"), fusion);
    const nax_graphs = nax_build.addGraphs(b, groupPkg(pkg, "nax"), fusion);
    const nax_bf16_graphs = nax_bf16_build.addGraphs(b, groupPkg(pkg, "nax_bf16"), fusion);
    const nax_int8_graphs = nax_int8_build.addGraphs(b, groupPkg(pkg, "nax_int8"), fusion);
    const ops_graphs = ops_build.addGraphs(b, groupPkg(pkg, "ops"), fusion);

    const mod = b.createModule(.{
        .root_source_file = pkg.path("src/fusion_gen_main.zig"),
        .target = b.graph.host,
        .optimize = .debug, // it runs for seconds, once: in release mode the compile takes longer than it saves
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = groups.header },
            .{ .name = "quickgroup_fusion", .module = fusion },
            .{ .name = "nax_int8_graphs", .module = nax_int8_graphs },
            .{ .name = "nax_bf16_graphs", .module = nax_bf16_graphs },
            .{ .name = "nax_graphs", .module = nax_graphs },
            .{ .name = "ops_graphs", .module = ops_graphs },
            .{ .name = "quickgroup_ops", .module = groups.ops },
            .{ .name = "llm_graphs", .module = llm_graphs },
            .{ .name = "elem_graphs", .module = elem_graphs },
            .{ .name = "qsgate", .module = core_build.importOf(fusion, "qsgate") },
        },
    });
    mod.addAnonymousImport("mlx_compiled_prelude", .{ .root_source_file = units.dir.path(b, "compiled_jit_preamble.metal") });
    inline for (MLX_PRELUDES) |prelude| {
        mod.addAnonymousImport(prelude.name, .{ .root_source_file = units.dir.path(b, prelude.name ++ ".metal") });
    }
    const exe = b.addExecutable(.{ .name = "qs-fusion-gen", .root_module = mod });

    var used: std.ArrayList(u8) = .empty;
    inline for (.{ ops_build, llm_linear_kernels, llm_build, compiled_kernels }) |owner| {
        if (owner != compiled_kernels or with_mlx_kernels) {
            for (owner.USED_KERNELS) |name| {
                used.appendSlice(b.allocator, name) catch @panic("OOM");
                used.append(b.allocator, '\n') catch @panic("OOM");
            }
        }
    }
    const run_used = b.addRunArtifact(exe);
    run_used.addArg("--device-msl");
    const used_dir = run_used.addOutputDirectoryArg("fusion_device_prod");
    run_used.addArg("--backend");
    run_used.addArg("metal");
    run_used.addArg("--only-file");
    run_used.addFileArg(b.addWriteFiles().add("prod_used_kernels.txt", used.items));
    addComposableArgs(b, pkg, run_used);

    const run_all = b.addRunArtifact(exe);
    run_all.addArg("--device-msl");
    const all_dir = run_all.addOutputDirectoryArg("fusion_device");
    addComposableArgs(b, pkg, run_all);

    return .{
        .exe = exe,
        .fusion = fusion,
        .elem_graphs = elem_graphs,
        .llm_graphs = llm_graphs,
        .nax_graphs = nax_graphs,
        .nax_bf16_graphs = nax_bf16_graphs,
        .nax_int8_graphs = nax_int8_graphs,
        .ops_graphs = ops_graphs,
        .used_units = used_dir.path(b, "fusion_metal_units.zig"),
        .all_dir = all_dir,
        .all_units = all_dir.path(b, "fusion_metal_units.zig"),
    };
}

fn addComposableArgs(b: *std.Build, pkg: *std.Build, run: *std.Build.Step.Run) void {
    inline for (KERNEL_GROUPS) |group| {
        const group_pkg = groupPkg(pkg, group.name);
        run.addArgs(&.{ "--group", group.name });
        run.addDirectoryArg(group_pkg.path("."));
        for (group.units) |unit| run.addFileArg(group_pkg.path(b.fmt("kernels/{s}", .{unit})));
    }
}

/// The list of all Metal kernels.
pub const MetalUnits = struct {
    fusion_msl: *std.Build.Module,
    metal_units: *std.Build.Module,
};

/// `fusion_units` is a `fusion_metal_units.zig` of the generator. Null only for the program that builds the generator.
pub fn addMetalUnits(b: *std.Build, pkg: *std.Build, groups: Groups, fusion_units: ?std.Build.LazyPath) MetalUnits {
    const target = groups.math_mode.resolved_target;
    const optimize = groups.math_mode.optimize;
    const fusion_msl = b.createModule(.{
        .root_source_file = fusion_units orelse b.addWriteFiles().add("fusion_metal_units_stub.zig",
            \\pub const MathMode = enum { fast, precise, mlx_safe, mlx_stock };
            \\pub const MetalStd = enum { metal3_2, metal4_0 };
            \\pub const BufferSlot = struct {
            \\    name: []const u8,
            \\    index: u32,
            \\};
            \\pub const UnitSpec = struct {
            \\    name: []const u8,
            \\    fn_name: [:0]const u8,
            \\    source: []const u8,
            \\    modes: []const MathMode,
            \\    metal_std: MetalStd,
            \\    buffers: []const BufferSlot = &.{},
            \\    params_buffer_index: ?u32 = null,
            \\};
            \\pub const units = [_]UnitSpec{};
            \\pub fn ParamsType(comptime unit_name: []const u8) type {
            \\    @compileError("bootstrap fusion_metal_units_stub has no ParamsType for '" ++ unit_name ++ "'");
            \\}
            \\
        ),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = groups.op_contract },
            .{ .name = "quickgroup_common_header", .module = groups.header },
        },
    });
    return .{ .fusion_msl = fusion_msl, .metal_units = b.createModule(.{
        .root_source_file = pkg.path("src/metal_units.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "math_mode", .module = groups.math_mode },
            .{ .name = "generated_metal_units", .module = groups.generated_units },
            .{ .name = "quickgroup_common_header", .module = groups.header },
            .{ .name = "quickgroup_elem", .module = groups.elem },
            .{ .name = "quickgroup_llm", .module = groups.llm },
            .{ .name = "quickgroup_ops", .module = groups.ops },
            .{ .name = "quickgroup_nax", .module = groups.nax },
            .{ .name = "quickgroup_common_smoke_msl", .module = groups.smoke_msl },
            .{ .name = "quickgroup_formats_msl", .module = groups.formats_msl },
            .{ .name = "quickgroup_fusion_msl", .module = fusion_msl },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = groups.fusion_standalone_msl },
        },
    }) };
}

/// The groups for the precompiler, which runs on the build machine.
pub fn addPrecompilerGroups(b: *std.Build, pkg: *std.Build, units: KernelUnits) Groups {
    return addGroups(b, pkg, b.createModule(.{
        .root_source_file = pkg.dependency("quicksilver_core", .{}).path("backend/math_mode.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    }), units);
}

/// The precompiler `qs-aot` for the kernels in `metal_units`, which comes from `addPrecompilerGroups`.
pub fn addPrecompiler(b: *std.Build, pkg: *std.Build, name: []const u8, metal_units: *std.Build.Module) *std.Build.Step.Compile {
    return b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = pkg.path("src/qs_aot.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "metal_units", .module = metal_units },
                .{ .name = "metal_verify_record", .module = pkg.dependency("quickgroup_common", .{
                    .target = b.graph.host,
                    .optimize = .ReleaseFast,
                }).module("metal_verify_record") },
            },
        }),
    });
}

/// What the precompiler knows about the Metal toolchain of this machine.
pub const ToolchainRecords = struct {
    base: std.Build.LazyPath,
    probe: std.Build.LazyPath,
};

pub fn addToolchainRecords(b: *std.Build, pkg: *std.Build, precompiler: *std.Build.Step.Compile) ToolchainRecords {
    const common = pkg.dependency("quickgroup_common", .{});
    const script = common.namedLazyPath("metal_toolchain_sh");
    const pins = common.namedLazyPath("metal_toolchain_tsv");

    // Runs in each build, also when nothing changed: the toolchain can change without a change of any input.
    const identity = b.addRunArtifact(precompiler);
    identity.setName("precompile-identity");
    identity.has_side_effects = true;
    identity.addArg("--identity");
    const base = identity.addOutputFileArg("base_record.txt");
    identity.addFileArg(script);
    identity.addFileInput(pins);
    identity.addPrefixedDirectoryArg("--hash-cache-dir=", .cache_root);

    const probes = b.addRunArtifact(precompiler);
    probes.setName("precompile-probes");
    probes.addArg("--probe");
    const probe = probes.addOutputFileArg("probe_record.txt");
    probes.addFileArg(base);
    probes.addFileArg(script);
    probes.addFileInput(pins);
    return .{ .base = base, .probe = probe };
}

/// Runs the precompiler. The compiler and its flags come only from `records`. The result has `precompiled_metallibs.zig`.
pub fn addMetallibs(
    b: *std.Build,
    precompiler: *std.Build.Step.Compile,
    records: ToolchainRecords,
    step_name: []const u8,
    dir_name: []const u8,
) struct { step: *std.Build.Step.Run, dir: std.Build.LazyPath } {
    const run = b.addRunArtifact(precompiler);
    run.setName(step_name);
    const dir = run.addOutputDirectoryArg(dir_name);
    run.addArg("--identity-file");
    run.addFileArg(records.base);
    run.addArg("--probe-file");
    run.addFileArg(records.probe);
    return .{ .step = run, .dir = dir };
}

/// The module `precompiled_metallibs`. `dir` is a result of `addMetallibs`; null means no precompiled kernels.
pub fn addPrecompiledModule(
    b: *std.Build,
    dir: ?std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = if (dir) |d| d.path(b, "precompiled_metallibs.zig") else b.addWriteFiles().add("precompiled_metallibs.zig",
            \\pub const Entry = struct {
            \\    name: []const u8,
            \\    source_sha256: [32]u8,
            \\    lang_ver: u32,
            \\    math_mode: c_int,
            \\    prewarm: bool = false,
            \\    metallib: []const u8,
            \\};
            \\pub const precompile_enabled: bool = false;
            \\pub const toolchain_identity_sha256: [64]u8 = @splat('0');
            \\pub const entries: []const Entry = &.{};
            \\
        ),
        .target = target,
        .optimize = optimize,
    });
}

/// The hook that the core and the catalog share. Target and optimize mode come from `precompiled`.
pub fn addAotHook(b: *std.Build, pkg: *std.Build, precompiled: *std.Build.Module, sanitize_thread: ?bool) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("src/aot_hook.zig"),
        .target = precompiled.resolved_target,
        .optimize = precompiled.optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
        .imports = &.{.{ .name = "precompiled_metallibs", .module = precompiled }},
    });
}

/// Gives `quicksilver` the kernels, and returns `quickgroup_catalog`.
pub fn addCatalog(
    b: *std.Build,
    pkg: *std.Build,
    quicksilver: *std.Build.Module,
    metal_units: *std.Build.Module,
    aot_hook: *std.Build.Module,
) *std.Build.Module {
    core_build.setKernelCatalog(quicksilver, aot_hook);
    return b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .link_libc = true,
        .sanitize_thread = quicksilver.sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "metal_units", .module = metal_units },
            .{ .name = "precompiled_metallibs", .module = core_build.importOf(aot_hook, "precompiled_metallibs") },
            .{ .name = "aot_hook", .module = aot_hook },
        },
    });
}

/// The tests of the catalog. `quickgroup_catalog` must have all graphs.
pub fn addTests(
    b: *std.Build,
    pkg: *std.Build,
    quickgroup_catalog: *std.Build.Module,
    raw_encoder_vtable: *std.Build.Module,
) *std.Build.Module {
    const quicksilver = core_build.importOf(quickgroup_catalog, "quicksilver");
    const metal_units = core_build.importOf(quickgroup_catalog, "metal_units");
    const mod = b.createModule(.{
        .root_source_file = pkg.path("test/catalog_tests.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickgroup_catalog", .module = quickgroup_catalog },
            .{ .name = "raw_encoder_vtable", .module = raw_encoder_vtable },
            .{ .name = "precompiled_metallibs", .module = core_build.importOf(quickgroup_catalog, "precompiled_metallibs") },
            .{ .name = "quickgroup_fusion_msl", .module = core_build.importOf(metal_units, "quickgroup_fusion_msl") },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = core_build.importOf(metal_units, "quickgroup_fusion_standalone_msl") },
        },
    });
    mod.addAnonymousImport("math-mode-args.tsv", .{
        .root_source_file = pkg.dependency("quickgroup_common", .{}).path("math-mode-args.tsv"),
    });
    return mod;
}

/// The options of this package, and of each package that has the catalog in it. Null: the user did not give it.
const Options = struct {
    precompile_metal: ?bool,
    export_mlx_abi: ?bool,
    verify_readonly_inputs: ?bool,

    fn read(b: *std.Build) Options {
        return .{
            .precompile_metal = b.option(
                bool,
                "precompile-metal",
                "Compile the Metal kernels at build time and embed them (default: true for macOS; stops if the Metal toolchain is not a known one)",
            ),
            .export_mlx_abi = b.option(bool, "export-mlx-abi", "Include the generated kernels of the mlx_* functions (default: false)"),
            .verify_readonly_inputs = b.option(
                bool,
                "verify-readonly-inputs",
                "Check that custom Metal kernels do not change their read-only inputs (default: false)",
            ),
        };
    }
};

pub const DependencyArgs = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    @"precompile-metal": ?bool,
    @"export-mlx-abi": ?bool,
    @"verify-readonly-inputs": ?bool,
};

/// What a package gives to `b.dependency` for the catalog, or for a package that has the catalog in it. Gives the package of `b`
/// the options of the catalog and hands on only what the user gave. Zig shares one catalog between all who ask with
/// the same options, and a default that one package writes out and another does not makes two.
/// Call it once in a `build`, and take the rest with `importOf`.
pub fn dependencyArgs(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) DependencyArgs {
    const options = Options.read(b);
    return .{
        .target = target,
        .optimize = optimize,
        .@"precompile-metal" = options.precompile_metal,
        .@"export-mlx-abi" = options.export_mlx_abi,
        .@"verify-readonly-inputs" = options.verify_readonly_inputs,
    };
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const on_mac = target.result.os.tag == .macos;
    const options = Options.read(b);
    const precompile = options.precompile_metal orelse on_mac;
    const with_mlx_kernels = options.export_mlx_abi orelse false;
    const verify_readonly_inputs = options.verify_readonly_inputs orelse false;

    const units = addKernelUnits(b, b);
    const host_core = b.dependency("quicksilver_core", .{ .target = b.graph.host, .optimize = optimize }).module("quicksilver");
    const host_groups = addGroups(b, b, core_build.importOf(host_core, "math_mode"), units);
    const generator = addGenerator(b, b, units, host_core, host_groups, with_mlx_kernels);

    const core_pkg = b.dependency("quicksilver_core", .{ .target = target, .optimize = optimize }).builder;
    const parts = core_build.addParts(b, core_pkg, target, optimize);
    const groups = addGroups(b, b, parts.math_mode, units);

    const aot_groups = addPrecompilerGroups(b, b, units);
    const precompiler = addPrecompiler(b, b, "qs-aot", addMetalUnits(b, b, aot_groups, generator.used_units).metal_units);
    const metallibs: ?std.Build.LazyPath = if (precompile and on_mac)
        addMetallibs(b, precompiler, addToolchainRecords(b, b, precompiler), "precompile-metallibs", "precompiled_metallibs").dir
    else
        null;

    const core = core_build.addCore(b, core_pkg, parts, .{
        .needs_kernel_catalog = true,
        .verify_readonly_inputs = verify_readonly_inputs,
        .include_mlx_fusions = with_mlx_kernels,
    });
    const quicksilver = core.root;
    const metal_units = addMetalUnits(b, b, groups, generator.used_units).metal_units;
    const aot_hook = addAotHook(b, b, addPrecompiledModule(b, metallibs, target, optimize), null);
    const catalog = addCatalog(b, b, quicksilver, metal_units, aot_hook);

    // A program with the catalog takes these from here. From another package they would be a second instance, and Zig
    // refuses one file in two modules.
    for ([_]struct { []const u8, *std.Build.Module }{
        .{ "quicksilver", quicksilver },
        .{ "quickgroup_catalog", catalog },
        .{ "metal_units", metal_units },
        .{ "precompiled_metallibs", core_build.importOf(aot_hook, "precompiled_metallibs") },
        .{ "qs_image_opts", core.qs_image_opts },
        .{ "quickgroup_common_header", groups.header },
        .{ "quickgroup_elem", groups.elem },
        .{ "quickgroup_llm", groups.llm },
        .{ "quickgroup_nax", groups.nax },
        .{ "quickgroup_ops", groups.ops },
        .{ "quickgroup_fusion", fusion_build.addFusion(b, groupPkg(b, "fusion"), quicksilver, groups.fusion_standalone_msl) },
        .{ "fsopen", parts.fsopen },
        .{ "op_contract", parts.op_contract },
        .{ "plugin_boundary", parts.plugin_boundary },
        .{ "qsenv", parts.qsenv },
        .{ "qslifecycle", parts.lifecycle_handle },
        .{ "quickformats", parts.quickformats },
        .{ "raw_encoder_vtable", parts.raw_encoder_vtable },
    }) |row| b.modules.put(b.allocator, b.dupe(row[0]), row[1]) catch @panic("OOM");

    const test_core = core_build.addCore(b, core_pkg, parts, .{
        .needs_kernel_catalog = true,
        .test_probes = true,
        .include_all_test_fusions = true,
    }).root;
    const test_units = addMetalUnits(b, b, groups, generator.all_units).metal_units;
    const test_hook = addAotHook(b, b, addPrecompiledModule(b, null, target, optimize), null);
    const test_mod = addTests(b, b, addCatalog(b, b, test_core, test_units, test_hook), parts.raw_encoder_vtable);

    const test_step = b.step("test", "Run the tests of the catalog, the generator and the precompiler. They need no GPU and no Metal toolchain");
    for ([_]struct { []const u8, *std.Build.Module }{
        .{ "quickgroup-catalog-test", test_mod },
        // A generator of its own: the test gets Apple's math, and the one that makes the kernels stays as it is.
        .{ "qs-fusion-gen-unit-test", addGenerator(b, b, units, host_core, host_groups, with_mlx_kernels).exe.root_module },
        .{ "qs-aot-unit-test", precompiler.root_module },
    }) |row| {
        const tests = b.addTest(.{ .name = row[0], .root_module = row[1] });
        if (core_build.coreCount(b.allocator, row[1]) > 0) core_build.useSystemMath(b.dependency("quicksilver_core", .{}).builder, tests);
        core_build.requireOneCore(tests);
        test_step.dependOn(&b.addRunArtifact(tests).step);
    }
}
