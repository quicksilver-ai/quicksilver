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
const build_graph_audit = @import("scripts/build_graph_audit.zig");
const math_mode = @import("src/backend/math_mode.zig");
const ops_kernels = @import("packages/groups/ops/ops_kernels.zig");
const mlx_nax_qmm_kernels = @import("packages/groups/ops/mlx_nax_qmm_kernels.zig");
const llm_linear_kernels = @import("packages/quickgroup-catalog/src/llm_linear_kernels.zig");
const ext_llm_kernels = @import("packages/groups/llm/llm_kernels.zig");
const kv_kernels = @import("packages/groups/llm/kv_kernels.zig");
const compiled_kernels = @import("packages/quickgroup-catalog/src/compiled_kernels.zig");
pub const DepRootOverride = build_graph_audit.DepRootOverride;
pub const ConsumerAuditOptions = build_graph_audit.ConsumerAuditOptions;
pub const addGraphAuditStep = build_graph_audit.addConsumerGraphAudit;
const elem_units = @import("packages/groups/elem/units.zig");
const fusion_units = @import("packages/groups/fusion/units.zig");
const llm_units = @import("packages/groups/llm/units.zig");
const nax_bf16_units = @import("packages/groups/nax_bf16/units.zig");
const nax_int8_units = @import("packages/groups/nax_int8/units.zig");
const nax_units = @import("packages/groups/nax/units.zig");
const ops_units = @import("packages/groups/ops/units.zig");
const nonfinite_splice = @import("packages/groups/common/nonfinite_splice.zig");

const KernelGroupUnits = struct {
    name: []const u8,
    units: []const []const u8,
};

const KERNEL_GROUPS = [_]KernelGroupUnits{
    .{ .name = "elem", .units = &elem_units.KERNEL_UNITS },
    .{ .name = "fusion", .units = &fusion_units.KERNEL_UNITS },
    .{ .name = "llm", .units = &llm_units.KERNEL_UNITS },
    .{ .name = "nax_int8", .units = &nax_int8_units.KERNEL_UNITS },
    .{ .name = "nax_bf16", .units = &nax_bf16_units.KERNEL_UNITS },
    .{ .name = "nax", .units = &nax_units.KERNEL_UNITS },
    .{ .name = "ops", .units = &ops_units.KERNEL_UNITS },
};

fn addKernelGroupUnitImports(
    b: *std.Build,
    comptime group_name: []const u8,
    mod: *std.Build.Module,
) void {
    inline for (KERNEL_GROUPS) |kg| {
        if (comptime std.mem.eql(u8, kg.name, group_name)) {
            const units_mod = b.createModule(.{
                .root_source_file = b.path("packages/groups/" ++ kg.name ++ "/units.zig"),
            });
            mod.addImport("units", units_mod);
            inline for (kg.units) |unit| {
                mod.addAnonymousImport(unit, .{
                    .root_source_file = b.path("packages/groups/" ++ kg.name ++ "/kernels/" ++ unit),
                });
            }
            return;
        }
    }
    @compileError("unknown kernel group: " ++ group_name);
}

const KernelUnitsGen = struct {
    out_dir: std.Build.LazyPath,
    flatten_mod: *std.Build.Module,
};

fn addKernelUnitsGen(b: *std.Build) KernelUnitsGen {
    const metal_flatten_mod = b.createModule(.{
        .root_source_file = b.path("scripts/metal_flatten.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseFast,
    });
    const metal_flatten_exe = b.addExecutable(.{
        .name = "metal-flatten",
        .root_module = metal_flatten_mod,
    });

    var unit_paths: std.ArrayList([]const u8) = .empty;
    var kernel_paths: std.ArrayList([]const u8) = .empty;
    var unit_targets: std.StringHashMapUnmanaged(void) = .empty;
    for (quickdevice_build.collectTrackedDirFiles(b, "packages/groups", .{ .recursive = true })) |normalized| {
        const basename = std.fs.path.basename(normalized);
        if (std.mem.endsWith(u8, basename, ".unit")) {
            const full = b.fmt("packages/groups/{s}", .{normalized});
            unit_paths.append(b.allocator, full) catch @panic("OOM");
            unit_targets.put(b.allocator, full[0 .. full.len - ".unit".len], {}) catch @panic("OOM");
        } else {
            const is_standalone_ext = std.mem.endsWith(u8, basename, ".metal") or
                std.mem.endsWith(u8, basename, ".qk.hpp") or
                std.mem.endsWith(u8, basename, ".s");
            if (is_standalone_ext) {
                const in_kernels = if (std.mem.indexOfScalar(u8, normalized, '/')) |slash|
                    std.mem.startsWith(u8, normalized[slash + 1 ..], "kernels/")
                else
                    false;
                if (in_kernels or std.mem.eql(u8, normalized, "common/include/qs_smoke_kernel.qk.hpp")) {
                    kernel_paths.append(b.allocator, b.fmt("packages/groups/{s}", .{normalized})) catch @panic("OOM");
                }
            }
        }
    }
    // Fail closed at build time if any standalone kernel file forgot its `.unit` sidecar (#1424).
    for (kernel_paths.items) |kp| {
        if (!unit_targets.contains(kp)) {
            std.debug.panic("missing .unit sidecar for '{s}' (add '{s}.unit', #1424)", .{ kp, kp });
        }
    }

    const run_flatten = b.addRunArtifact(metal_flatten_exe);
    run_flatten.setName("metal-flatten (kernel units)");
    run_flatten.addDirectoryArg(b.path("packages/mlx_stock_metal"));
    const out_dir = run_flatten.addOutputDirectoryArg("kernel_units");
    _ = run_flatten.addDepFileOutputArg("kernel_units.d");
    run_flatten.addArg("--preamble");
    run_flatten.addFileArg(b.path("packages/quickgroup-catalog/src/indexing_jit_preamble.metal"));
    run_flatten.addArg("--preamble");
    run_flatten.addFileArg(b.path("packages/quickgroup-catalog/src/compiled_jit_preamble.metal"));
    const mlx_preludes = b.addWriteFiles();
    inline for (MLX_PRELUDES) |pre| {
        comptime var src: []const u8 = "";
        inline for (pre.headers) |h| src = src ++ "#include \"mlx/backend/metal/kernels/" ++ h ++ "\"\n";
        run_flatten.addArg("--preamble");
        run_flatten.addFileArg(mlx_preludes.add(pre.name ++ ".metal", src));
    }
    for (unit_paths.items) |up| {
        run_flatten.addFileArg(b.path(up));
        run_flatten.addFileInput(b.path(up[0 .. up.len - ".unit".len]));
    }
    return .{
        .out_dir = out_dir,
        .flatten_mod = metal_flatten_mod,
    };
}

/// Vendored MLX headers in front of the fusion units that call MLX's functions (`fusion/src/mlx_references.zig`).
const MLX_PRELUDES = [_]struct { name: []const u8, headers: []const []const u8 }{
    .{ .name = "mlx_prelude_quantized", .headers = &.{
        "utils.h", "steel/gemm/gemm.h", "quantized_utils.h", "quantized.h", "unary_ops.h", "binary_ops.h",
    } },
    .{ .name = "mlx_prelude_quantized_nax", .headers = &.{
        "utils.h", "steel/gemm/gemm.h", "steel/gemm/nax.h", "steel/gemm/loader.h", "quantized_nax.h", "unary_ops.h", "binary_ops.h",
    } },
};

const CoreModulesOpts = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: ?bool = null,
    test_probes: bool = false,
    build_test_root: bool = false,
    build_qs_aot: bool = false,
    precompile: bool = false,
    /// Reuse an already-built `precompiled_metallibs` module (e.g. for `core_plugin`) so
    /// `qs-aot` and metallib compilation are never duplicated across image instances.
    shared_precompiled: ?*std.Build.Module = null,
    /// Generated kernel-unit catalog & flattened MSL output directory from `scripts/metal_flatten.zig` (#1424).
    kernel_units_gen: KernelUnitsGen,
    /// Generated `fusion_metal_units.zig` from `qs-fusion-gen --device-msl` (#851).
    /// `null` only for the bootstrap host `core_host` used to compile `qs-fusion-gen` itself.
    fusion_metal_units: ?std.Build.LazyPath = null,
    /// Optional test-only `fusion_metal_units.zig` (full graph set for tests and `zigcheck`);
    /// when non-null alongside `build_test_root`, `test_root` gets its own `metal_units`,
    /// `qs_image_opts` (`include_mlx_fusions = true`), and lazy `qs-aot` precompilation while
    /// production `root` stays lean on `fusion_metal_units`.
    test_fusion_metal_units: ?std.Build.LazyPath = null,
    /// When true, `kgdag_compiled` resolves prebuilt `mlx_*` compiled fusions (`-Dexport-mlx-abi=true`).
    include_mlx_fusions: bool = true,
    /// When true, builds the backend-plugin image (`qs_image_opts.is_plugin = true`), where
    /// any process-environment load in `src/config.zig` hits `@compileError` (Option E Rule 3).
    is_plugin: bool = false,
    /// When true, enables GPU before/after read-only input verification for custom Metal kernels
    /// (`-Dverify-readonly-inputs`, #875).
    verify_readonly_inputs: bool = false,
    /// When true, registers public named modules (`quicksilver`, `op_contract`, `qsenv`,
    /// `quickformats`, `quickgroup_elem`, `quickgroup_llm`, `quickgroup_ops`, `quickgroup_nax`,
    /// `metal_units`, `quickgroup_catalog`, `metal_cli`, `metal_verify_record`) via `b.addModule` for R0 and dependency consumers.
    export_modules: bool = false,
    /// When true, injects `src/aot_hook_noop.zig` via `selectAotHookImpl` instead of the catalog
    /// hook leaf (used ONLY for core-only builds and `qs-fusion-gen` host bootstrap, #1644 PR 12).
    use_noop_aot_hook: bool = false,
};

const CoreModules = struct {
    root: *std.Build.Module,
    test_root: *std.Build.Module,
    qs_image_opts: *std.Build.Module,
    fsopen: *std.Build.Module,
    plugin_boundary: *std.Build.Module,
    qsenv: *std.Build.Module,
    qsgate: *std.Build.Module,
    quickformats: *std.Build.Module,
    cabi_error: *std.Build.Module,
    backend_catalog: *std.Build.Module,
    objc_pool: *std.Build.Module,
    qd_observe: *std.Build.Module,
    capability: *std.Build.Module,
    op_contract: *std.Build.Module,
    op_contract_internal: *std.Build.Module,
    raw_encoder_vtable: *std.Build.Module,
    backend_plugin_export: *std.Build.Module,
    backend_plugin_export_test: *std.Build.Module,
    qslifecycle: *std.Build.Module,
    lifecycle_handle: *std.Build.Module,
    quickcache: *std.Build.Module,
    quickplan: *std.Build.Module,
    qsyaml: *std.Build.Module,
    devmatch: *std.Build.Module,
    quickdevice: *std.Build.Module,
    quickdevice_dep: *std.Build.Dependency,
    quickgroup_common_header: *std.Build.Module,
    quickgroup_common_smoke_msl: *std.Build.Module,
    metal_cli: *std.Build.Module,
    metal_verify_record: *std.Build.Module,
    quickgroup_formats_msl: *std.Build.Module,
    quickgroup_fusion_msl: *std.Build.Module,
    quickgroup_fusion_standalone_msl: *std.Build.Module,
    quickgroup_elem: *std.Build.Module,
    quickgroup_llm: *std.Build.Module,
    quickgroup_ops: *std.Build.Module,
    quickgroup_nax: *std.Build.Module,
    mlx_stock_metal: *std.Build.Module,
    generated_metal_units: *std.Build.Module,
    metal_flatten: *std.Build.Module,
    math_mode: *std.Build.Module,
    qs_nonfinite_lint: *std.Build.Module,
    metal_units: *std.Build.Module,
    metal_units_host: ?*std.Build.Module,
    test_quickgroup_fusion_msl: *std.Build.Module,
    test_metal_units: *std.Build.Module,
    test_metal_units_host: ?*std.Build.Module,
    test_qs_image_opts: *std.Build.Module,
    test_precompiled_metallibs: *std.Build.Module,
    test_qs_aot_modules: []const *std.Build.Module,
    quickgroup_common_header_host: ?*std.Build.Module,
    qs_aot_exe: ?*std.Build.Step.Compile,
    qs_aot_modules: []const *std.Build.Module,
    precompile_step: ?*std.Build.Step,
    precompile_out_dir: ?std.Build.LazyPath,
    precompile_base_record: ?std.Build.LazyPath,
    precompile_probe_record: ?std.Build.LazyPath,
    qs_metal_c: *std.Build.Module,
    qs_metal_tc: *std.Build.Step.TranslateC,
    qs_rdna_kfd_c: *std.Build.Module,
    qs_rdna_kfd_tc: *std.Build.Step.TranslateC,
    test_qs_metal_c: ?*std.Build.Module,
    test_qs_metal_tc: ?*std.Build.Step.TranslateC,
    precompiled_metallibs: *std.Build.Module,
    aot_hook: *std.Build.Module,
    test_aot_hook: *std.Build.Module,
    quickgroup_catalog: ?*std.Build.Module,
    test_quickgroup_catalog: ?*std.Build.Module,
    qs_metal_objc_flags: []const []const u8,

    fn appendAuthorized(
        self: @This(),
        allocator: std.mem.Allocator,
        modules: *std.ArrayList(*std.Build.Module),
        roots: *std.ArrayList(*std.Build.Module),
        tcs: *std.ArrayList(*std.Build.Step.TranslateC),
    ) void {
        modules.appendSlice(allocator, &.{
            self.root,
            self.test_root,
            self.qs_image_opts,
            self.fsopen,
            self.plugin_boundary,
            self.qsenv,
            self.qsgate,
            self.quickformats,
            self.cabi_error,
            self.backend_catalog,
            self.objc_pool,
            self.qd_observe,
            self.capability,
            self.op_contract,
            self.op_contract_internal,
            self.raw_encoder_vtable,
            self.backend_plugin_export,
            self.backend_plugin_export_test,
            self.qslifecycle,
            self.lifecycle_handle,
            self.quickcache,
            self.quickplan,
            self.qsyaml,
            self.devmatch,
            self.quickdevice,
            self.quickgroup_common_header,
            self.quickgroup_common_smoke_msl,
            self.metal_cli,
            self.metal_verify_record,
            self.quickgroup_formats_msl,
            self.quickgroup_fusion_msl,
            self.quickgroup_fusion_standalone_msl,
            self.quickgroup_elem,
            self.quickgroup_llm,
            self.quickgroup_ops,
            self.quickgroup_nax,
            self.mlx_stock_metal,
            self.generated_metal_units,
            self.metal_flatten,
            self.math_mode,
            self.qs_nonfinite_lint,
            self.metal_units,
            self.qs_metal_c,
            self.qs_rdna_kfd_c,
            self.precompiled_metallibs,
            self.aot_hook,
        }) catch @panic("OOM");
        if (self.test_aot_hook != self.aot_hook) modules.append(allocator, self.test_aot_hook) catch @panic("OOM");
        if (self.quickgroup_catalog) |m| modules.append(allocator, m) catch @panic("OOM");
        if (self.test_quickgroup_catalog) |m| {
            if (self.quickgroup_catalog == null or m != self.quickgroup_catalog.?) {
                modules.append(allocator, m) catch @panic("OOM");
            }
        }
        modules.appendSlice(allocator, self.qs_aot_modules) catch @panic("OOM");
        modules.appendSlice(allocator, self.test_qs_aot_modules) catch @panic("OOM");
        if (self.test_quickgroup_fusion_msl != self.quickgroup_fusion_msl) modules.append(allocator, self.test_quickgroup_fusion_msl) catch @panic("OOM");
        if (self.test_metal_units != self.metal_units) modules.append(allocator, self.test_metal_units) catch @panic("OOM");
        if (self.test_qs_image_opts != self.qs_image_opts) modules.append(allocator, self.test_qs_image_opts) catch @panic("OOM");
        if (self.test_precompiled_metallibs != self.precompiled_metallibs) modules.append(allocator, self.test_precompiled_metallibs) catch @panic("OOM");
        if (self.test_qs_metal_c) |m| modules.append(allocator, m) catch @panic("OOM");
        roots.append(allocator, self.root) catch @panic("OOM");
        if (self.test_root != self.root) roots.append(allocator, self.test_root) catch @panic("OOM");
        tcs.append(allocator, self.qs_metal_tc) catch @panic("OOM");
        tcs.append(allocator, self.qs_rdna_kfd_tc) catch @panic("OOM");
        if (self.test_qs_metal_tc) |tc| tcs.append(allocator, tc) catch @panic("OOM");
    }
};

/// Single place in `build.zig` that selects `aot_hook_impl` for `quicksilver` (#1644 PR 12):
/// returns `src/aot_hook_noop.zig` ONLY when `use_noop` is true (core-only builds and the
/// `qs-fusion-gen` host bootstrap); every other build gets `packages/quickgroup-catalog/src/aot_hook.zig`
/// bound to `precompiled_mod`, shared as the exact same `*std.Build.Module` pointer with
/// `quickgroup_catalog` (verified at comptime via `qs.aot_hook.Impl == aot_hook`).
fn selectAotHookImpl(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: ?bool,
    use_noop: bool,
    precompiled_mod: ?*std.Build.Module,
) *std.Build.Module {
    if (use_noop) {
        return b.createModule(.{
            .root_source_file = b.path("src/aot_hook_noop.zig"),
            .target = target,
            .optimize = optimize,
            .sanitize_thread = sanitize_thread,
        });
    }
    return b.createModule(.{
        .root_source_file = b.path("packages/quickgroup-catalog/src/aot_hook.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
        .imports = &.{
            .{ .name = "precompiled_metallibs", .module = precompiled_mod.? },
        },
    });
}

/// Single authoritative owner of the Quicksilver module graph.
/// Every core target (R0, TSan, host fusion, negative compile checks) and every external
/// zon consumer (`dep.module("quicksilver")`) receives its root module and leaves from here.
/// `sanitize_thread` is set only on `root`; leaves keep `null` and inherit it from the root.
fn quicksilverModules(b: *std.Build, opts: CoreModulesOpts) CoreModules {
    const fsopen_dep = b.dependency("fsopen", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const fsopen_mod = fsopen_dep.module("fsopen");
    const plugin_boundary_mod = fsopen_dep.module("plugin_boundary");

    const qsgate_dep = b.dependency("qsgate", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const qsgate_mod = qsgate_dep.module("qsgate");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("qsgate"), qsgate_mod) catch @panic("OOM");
    }

    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const qsyaml_mod = qsyaml_dep.module("qsyaml");

    const qdev_dep = b.dependency("quickdevice", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const cabi_error_mod = qdev_dep.module("cabi_error");
    const backend_catalog_mod = qdev_dep.module("backend_catalog");
    const objc_pool_mod = qdev_dep.module("objc_pool");
    const qd_observe_mod = qdev_dep.module("qd_observe");
    const capability_mod = qdev_dep.module("capability");
    const devmatch_mod = qdev_dep.module("devmatch");
    const qdev_mod = qdev_dep.module("quickdevice");

    // `packages/groups/common` takes the same dependency, so every user has one `ParamsTag` type.
    const op_contract_dep = b.dependency("op_contract", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const op_contract_mod = op_contract_dep.module("op_contract");
    const op_contract_internal_mod = op_contract_dep.module("op_contract_internal");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("op_contract"), op_contract_mod) catch @panic("OOM");
    }

    // Quicksilver-only internal exemption for raw compute-encoder vtable dispatch (#1747 PR 2).
    // Never exported via `b.addModule` or `b.modules`.
    const raw_encoder_vtable_mod = b.createModule(.{
        .root_source_file = b.path("src/backend/raw_encoder_vtable.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
    });

    const qslifecycle_dep = b.dependency("qslifecycle", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const qslifecycle_mod = qslifecycle_dep.module("qslifecycle");
    const lifecycle_handle_mod = qslifecycle_mod;
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("qslifecycle"), qslifecycle_mod) catch @panic("OOM");
        b.modules.put(b.allocator, b.dupe("lifecycle_handle"), lifecycle_handle_mod) catch @panic("OOM");
    }

    const quickcache_dep = b.dependency("quickcache", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const quickcache_mod = quickcache_dep.module("quickcache");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("quickcache"), quickcache_mod) catch @panic("OOM");
    }

    const quickplan_dep = b.dependency("quickplan", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const quickplan_mod = quickplan_dep.module("quickplan");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("quickplan"), quickplan_mod) catch @panic("OOM");
    }

    const qsenv_dep = b.dependency("qsenv", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const qsenv_mod = qsenv_dep.module("qsenv");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("qsenv"), qsenv_mod) catch @panic("OOM");
    }

    const quickterm_dep = b.dependency("quickterm", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const quickterm_mod = quickterm_dep.module("quickterm");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("quickterm"), quickterm_mod) catch @panic("OOM");
    }

    const qf_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("packages/quickformats/src/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    };
    const qf_mod = if (opts.export_modules)
        b.addModule("quickformats", qf_create)
    else
        b.createModule(qf_create);

    const kg_common_dep = b.dependency("quickgroup_common", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const kg_common_hdr_mod = kg_common_dep.module("quickgroup_common_header");
    const kg_common_smoke_msl_mod = kg_common_dep.module("quickgroup_common_smoke_msl");
    const metal_cli_mod = kg_common_dep.module("metal_cli");
    const metal_verify_record_mod = kg_common_dep.module("metal_verify_record");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("metal_cli"), metal_cli_mod) catch @panic("OOM");
        b.modules.put(b.allocator, b.dupe("metal_verify_record"), metal_verify_record_mod) catch @panic("OOM");
    }
    const kg_formats_msl_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/formats/msl.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
        },
    });

    const gen_units_dir = opts.kernel_units_gen.out_dir;
    const metal_flatten_mod = opts.kernel_units_gen.flatten_mod;

    const kg_elem_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("packages/groups/elem/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
        },
    };
    const kg_elem_mod = if (opts.export_modules)
        b.addModule("quickgroup_elem", kg_elem_create)
    else
        b.createModule(kg_elem_create);

    const kg_llm_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("packages/groups/llm/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
        },
    };
    const kg_llm_mod = if (opts.export_modules)
        b.addModule("quickgroup_llm", kg_llm_create)
    else
        b.createModule(kg_llm_create);
    kg_llm_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/llm.tsv"),
    });

    const kg_ops_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("packages/groups/ops/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
        },
    };
    const kg_ops_mod = if (opts.export_modules)
        b.addModule("quickgroup_ops", kg_ops_create)
    else
        b.createModule(kg_ops_create);
    kg_ops_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/ops.tsv"),
    });

    const kg_nax_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("packages/groups/nax/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
        },
    };
    const kg_nax_mod = if (opts.export_modules)
        b.addModule("quickgroup_nax", kg_nax_create)
    else
        b.createModule(kg_nax_create);
    kg_nax_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/nax.tsv"),
    });

    const mlx_stock_metal_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("packages/mlx_stock_metal/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
    };
    const mlx_stock_metal_mod = if (opts.export_modules)
        b.addModule("mlx_stock_metal", mlx_stock_metal_create)
    else
        b.createModule(mlx_stock_metal_create);

    const fusion_msl_root_lp: std.Build.LazyPath = opts.fusion_metal_units orelse blk: {
        const stub_wf = b.addWriteFiles();
        break :blk stub_wf.add("fusion_metal_units_stub.zig",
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
        );
    };
    const kg_fusion_msl_mod = b.createModule(.{
        .root_source_file = fusion_msl_root_lp,
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
        },
    });
    const kg_fusion_standalone_msl_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/fusion/msl.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
        },
    });
    kg_fusion_standalone_msl_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/fusion.tsv"),
    });

    const generated_metal_units_root = gen_units_dir.path(b, "generated_units.zig");
    const generated_metal_units_mod = b.createModule(.{
        .root_source_file = generated_metal_units_root,
        .target = opts.target,
        .optimize = opts.optimize,
    });

    const math_mode_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("src/backend/math_mode.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
    };
    const math_mode_mod = if (opts.export_modules)
        b.addModule("math_mode", math_mode_create)
    else
        b.createModule(math_mode_create);

    const qs_nonfinite_dep = b.dependency("qs_nonfinite", .{
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const qs_nonfinite_lint_mod = qs_nonfinite_dep.module("qs_nonfinite_lint");
    if (opts.export_modules) {
        b.modules.put(b.allocator, b.dupe("qs_nonfinite_lint"), qs_nonfinite_lint_mod) catch @panic("OOM");
    }

    const metal_units_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("packages/quickgroup-catalog/src/metal_units.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "math_mode", .module = math_mode_mod },
            .{ .name = "generated_metal_units", .module = generated_metal_units_mod },
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_elem", .module = kg_elem_mod },
            .{ .name = "quickgroup_llm", .module = kg_llm_mod },
            .{ .name = "quickgroup_ops", .module = kg_ops_mod },
            .{ .name = "quickgroup_nax", .module = kg_nax_mod },
            .{ .name = "quickgroup_common_smoke_msl", .module = kg_common_smoke_msl_mod },
            .{ .name = "quickgroup_formats_msl", .module = kg_formats_msl_mod },
            .{ .name = "quickgroup_fusion_msl", .module = kg_fusion_msl_mod },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = kg_fusion_standalone_msl_mod },
        },
    };
    const metal_units_mod = if (opts.export_modules)
        b.addModule("metal_units", metal_units_create)
    else
        b.createModule(metal_units_create);

    const tc = b.addTranslateC(.{
        .root_source_file = b.path("src/c/qs_metal.h"),
        .target = opts.target,
        .optimize = opts.optimize,
    });
    if (opts.test_probes) {
        tc.defineCMacro("QS_ENABLE_TEST_PROBES", "1");
    }
    const qs_metal_c_mod = tc.createModule();

    const kfd_tc = b.addTranslateC(.{
        .root_source_file = b.path("src/c/qs_rdna_kfd.h"),
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const qs_rdna_kfd_c_mod = kfd_tc.createModule();

    const want_precompile = opts.shared_precompiled == null and opts.precompile and opts.target.result.os.tag == .macos;
    var qs_aot_modules: []const *std.Build.Module = &.{};
    var test_qs_aot_modules: []const *std.Build.Module = &.{};
    var metal_units_host_opt: ?*std.Build.Module = null;
    var test_metal_units_host_opt: ?*std.Build.Module = null;
    var test_qs_aot_exe_opt: ?*std.Build.Step.Compile = null;
    var kg_hdr_host_opt: ?*std.Build.Module = null;
    const qs_aot_exe_opt: ?*std.Build.Step.Compile = if (want_precompile or opts.build_qs_aot) blk: {
        const host = b.graph.host;
        const kg_common_host_dep = b.dependency("quickgroup_common", .{
            .target = host,
            .optimize = .ReleaseFast,
        });
        const kg_hdr_host = kg_common_host_dep.module("quickgroup_common_header");
        // Taken from the header module: a second `b.dependency` call can return another instance.
        const op_contract_host = kg_hdr_host.import_table.get("op_contract").?;
        kg_hdr_host_opt = kg_hdr_host;
        const kg_smoke_host = kg_common_host_dep.module("quickgroup_common_smoke_msl");
        const metal_verify_host = kg_common_host_dep.module("metal_verify_record");
        const kg_formats_host = b.createModule(.{
            .root_source_file = b.path("packages/groups/formats/msl.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
            },
        });
        const kg_elem_host = b.createModule(.{
            .root_source_file = b.path("packages/groups/elem/root.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
            },
        });
        const kg_llm_host = b.createModule(.{
            .root_source_file = b.path("packages/groups/llm/root.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
            },
        });
        kg_llm_host.addAnonymousImport("backends.tsv", .{
            .root_source_file = gen_units_dir.path(b, "backends/llm.tsv"),
        });
        const kg_ops_host = b.createModule(.{
            .root_source_file = b.path("packages/groups/ops/root.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
            },
        });
        kg_ops_host.addAnonymousImport("backends.tsv", .{
            .root_source_file = gen_units_dir.path(b, "backends/ops.tsv"),
        });
        const kg_nax_host = b.createModule(.{
            .root_source_file = b.path("packages/groups/nax/root.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
            },
        });
        kg_nax_host.addAnonymousImport("backends.tsv", .{
            .root_source_file = gen_units_dir.path(b, "backends/nax.tsv"),
        });
        const kg_fusion_msl_host = b.createModule(.{
            .root_source_file = fusion_msl_root_lp,
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
            },
        });
        const kg_fusion_standalone_msl_host = b.createModule(.{
            .root_source_file = b.path("packages/groups/fusion/msl.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
            },
        });
        kg_fusion_standalone_msl_host.addAnonymousImport("backends.tsv", .{
            .root_source_file = gen_units_dir.path(b, "backends/fusion.tsv"),
        });
        const generated_metal_units_host = b.createModule(.{
            .root_source_file = generated_metal_units_root,
            .target = host,
            .optimize = .ReleaseFast,
        });
        const math_mode_host = b.createModule(.{
            .root_source_file = b.path("src/backend/math_mode.zig"),
            .target = host,
            .optimize = .ReleaseFast,
        });
        const metal_units_host = b.createModule(.{
            .root_source_file = b.path("packages/quickgroup-catalog/src/metal_units.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "math_mode", .module = math_mode_host },
                .{ .name = "generated_metal_units", .module = generated_metal_units_host },
                .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
                .{ .name = "quickgroup_elem", .module = kg_elem_host },
                .{ .name = "quickgroup_llm", .module = kg_llm_host },
                .{ .name = "quickgroup_ops", .module = kg_ops_host },
                .{ .name = "quickgroup_nax", .module = kg_nax_host },
                .{ .name = "quickgroup_common_smoke_msl", .module = kg_smoke_host },
                .{ .name = "quickgroup_formats_msl", .module = kg_formats_host },
                .{ .name = "quickgroup_fusion_msl", .module = kg_fusion_msl_host },
                .{ .name = "quickgroup_fusion_standalone_msl", .module = kg_fusion_standalone_msl_host },
            },
        });
        metal_units_host_opt = metal_units_host;
        const aot_mod = b.createModule(.{
            .root_source_file = b.path("scripts/qs_aot.zig"),
            .target = host,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "metal_units", .module = metal_units_host },
                .{ .name = "metal_verify_record", .module = metal_verify_host },
            },
        });
        if (opts.test_fusion_metal_units) |test_fmu_lp| {
            const kg_fusion_msl_test_host = b.createModule(.{
                .root_source_file = test_fmu_lp,
                .target = host,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "op_contract", .module = op_contract_host },
                    .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
                },
            });
            const metal_units_test_host = b.createModule(.{
                .root_source_file = b.path("packages/quickgroup-catalog/src/metal_units.zig"),
                .target = host,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "math_mode", .module = math_mode_host },
                    .{ .name = "generated_metal_units", .module = generated_metal_units_host },
                    .{ .name = "quickgroup_common_header", .module = kg_hdr_host },
                    .{ .name = "quickgroup_elem", .module = kg_elem_host },
                    .{ .name = "quickgroup_llm", .module = kg_llm_host },
                    .{ .name = "quickgroup_ops", .module = kg_ops_host },
                    .{ .name = "quickgroup_nax", .module = kg_nax_host },
                    .{ .name = "quickgroup_common_smoke_msl", .module = kg_smoke_host },
                    .{ .name = "quickgroup_formats_msl", .module = kg_formats_host },
                    .{ .name = "quickgroup_fusion_msl", .module = kg_fusion_msl_test_host },
                    .{ .name = "quickgroup_fusion_standalone_msl", .module = kg_fusion_standalone_msl_host },
                },
            });
            test_metal_units_host_opt = metal_units_test_host;
            const aot_test_mod = b.createModule(.{
                .root_source_file = b.path("scripts/qs_aot.zig"),
                .target = host,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "metal_units", .module = metal_units_test_host },
                    .{ .name = "metal_verify_record", .module = metal_verify_host },
                },
            });
            test_qs_aot_modules = b.allocator.dupe(*std.Build.Module, &.{
                kg_fusion_msl_test_host,
                metal_units_test_host,
                aot_test_mod,
            }) catch @panic("OOM");
            test_qs_aot_exe_opt = b.addExecutable(.{
                .name = "qs-aot-test",
                .root_module = aot_test_mod,
            });
        } else {
            test_metal_units_host_opt = metal_units_host;
        }
        qs_aot_modules = b.allocator.dupe(*std.Build.Module, &.{
            op_contract_host,
            kg_hdr_host,
            kg_smoke_host,
            metal_verify_host,
            kg_formats_host,
            kg_elem_host,
            kg_llm_host,
            kg_ops_host,
            kg_nax_host,
            kg_fusion_msl_host,
            kg_fusion_standalone_msl_host,
            generated_metal_units_host,
            math_mode_host,
            metal_units_host,
            aot_mod,
        }) catch @panic("OOM");
        break :blk b.addExecutable(.{
            .name = "qs-aot",
            .root_module = aot_mod,
        });
    } else null;

    var precompile_step_opt: ?*std.Build.Step = null;
    var precompile_out_dir_opt: ?std.Build.LazyPath = null;
    var precompile_base_record_opt: ?std.Build.LazyPath = null;
    var precompile_probe_record_opt: ?std.Build.LazyPath = null;
    const precompiled_mod = if (opts.shared_precompiled) |shared| shared else if (want_precompile) blk: {
        const qs_aot_exe = qs_aot_exe_opt.?;

        // Step 1: always-run fail-closed toolchain identity (verifies even on cache hits;
        // writes deterministic base_record.txt using separate (dev,ino,size,ctime) hash cache).
        const run_id = b.addRunArtifact(qs_aot_exe);
        run_id.setName("precompile-identity");
        run_id.has_side_effects = true;
        run_id.addArg("--identity");
        const base_record = run_id.addOutputFileArg("base_record.txt");
        run_id.addFileArg(b.path("scripts/ci/fetch-pinned.sh"));
        run_id.addFileInput(b.path("scripts/ci/pins.tsv"));
        run_id.addPrefixedDirectoryArg("--hash-cache-dir=", .cache_root);

        // Step 2: compiler flag/std probes, cached on base_record.txt + fetch-pinned.sh + pins.tsv.
        const run_probe = b.addRunArtifact(qs_aot_exe);
        run_probe.setName("precompile-probes");
        run_probe.addArg("--probe");
        const probe_record = run_probe.addOutputFileArg("probe_record.txt");
        run_probe.addFileArg(base_record);
        run_probe.addFileArg(b.path("scripts/ci/fetch-pinned.sh"));
        run_probe.addFileInput(b.path("scripts/ci/pins.tsv"));

        precompile_base_record_opt = base_record;
        precompile_probe_record_opt = probe_record;

        // Step 3: compile metallibs using ONLY base_record.txt + probe_record.txt (zero xcrun/PATH).
        const run_aot = b.addRunArtifact(qs_aot_exe);
        run_aot.setName("precompile-metallibs");
        const out_dir = run_aot.addOutputDirectoryArg("precompiled_metallibs");
        run_aot.addArg("--identity-file");
        run_aot.addFileArg(base_record);
        run_aot.addArg("--probe-file");
        run_aot.addFileArg(probe_record);
        precompile_step_opt = &run_aot.step;
        precompile_out_dir_opt = out_dir;
        break :blk b.createModule(.{
            .root_source_file = out_dir.path(b, "precompiled_metallibs.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
        });
    } else blk: {
        const wf = b.addWriteFiles();
        const stub = wf.add("precompiled_metallibs.zig",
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
        );
        break :blk b.createModule(.{
            .root_source_file = stub,
            .target = opts.target,
            .optimize = opts.optimize,
        });
    };

    const image_opts = b.addOptions();
    image_opts.addOption(bool, "is_plugin", opts.is_plugin);
    image_opts.addOption(bool, "verify_readonly_inputs", opts.verify_readonly_inputs);
    image_opts.addOption(bool, "include_mlx_fusions", opts.include_mlx_fusions);
    image_opts.addOption(bool, "include_all_test_fusions", false);
    const qs_image_opts_mod = image_opts.createModule();

    const test_kg_fusion_msl_mod: *std.Build.Module = if (opts.build_test_root and opts.test_fusion_metal_units != null)
        b.createModule(.{
            .root_source_file = opts.test_fusion_metal_units.?,
            .target = opts.target,
            .optimize = opts.optimize,
            .imports = &.{
                .{ .name = "op_contract", .module = op_contract_mod },
                .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            },
        })
    else
        kg_fusion_msl_mod;

    const test_metal_units_mod: *std.Build.Module = if (opts.build_test_root and opts.test_fusion_metal_units != null)
        b.createModule(.{
            .root_source_file = b.path("packages/quickgroup-catalog/src/metal_units.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
            .imports = &.{
                .{ .name = "math_mode", .module = math_mode_mod },
                .{ .name = "generated_metal_units", .module = generated_metal_units_mod },
                .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
                .{ .name = "quickgroup_elem", .module = kg_elem_mod },
                .{ .name = "quickgroup_llm", .module = kg_llm_mod },
                .{ .name = "quickgroup_ops", .module = kg_ops_mod },
                .{ .name = "quickgroup_nax", .module = kg_nax_mod },
                .{ .name = "quickgroup_common_smoke_msl", .module = kg_common_smoke_msl_mod },
                .{ .name = "quickgroup_formats_msl", .module = kg_formats_msl_mod },
                .{ .name = "quickgroup_fusion_msl", .module = test_kg_fusion_msl_mod },
                .{ .name = "quickgroup_fusion_standalone_msl", .module = kg_fusion_standalone_msl_mod },
            },
        })
    else
        metal_units_mod;

    const test_qs_image_opts_mod: *std.Build.Module = if (opts.build_test_root) blk: {
        const test_image_opts = b.addOptions();
        test_image_opts.addOption(bool, "is_plugin", opts.is_plugin);
        test_image_opts.addOption(bool, "verify_readonly_inputs", opts.verify_readonly_inputs);
        test_image_opts.addOption(bool, "include_mlx_fusions", true);
        test_image_opts.addOption(bool, "include_all_test_fusions", opts.test_fusion_metal_units != null);
        break :blk test_image_opts.createModule();
    } else qs_image_opts_mod;

    const test_precompiled_mod: *std.Build.Module = if (opts.build_test_root and opts.test_fusion_metal_units != null and want_precompile) blk: {
        const run_aot_test = b.addRunArtifact(test_qs_aot_exe_opt.?);
        run_aot_test.setName("precompile-metallibs-test");
        const out_dir_test = run_aot_test.addOutputDirectoryArg("precompiled_metallibs_test");
        run_aot_test.addArg("--identity-file");
        run_aot_test.addFileArg(precompile_base_record_opt.?);
        run_aot_test.addArg("--probe-file");
        run_aot_test.addFileArg(precompile_probe_record_opt.?);
        break :blk b.createModule(.{
            .root_source_file = out_dir_test.path(b, "precompiled_metallibs.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
        });
    } else precompiled_mod;

    const aot_hook_mod = selectAotHookImpl(
        b,
        opts.target,
        opts.optimize,
        opts.sanitize_thread,
        opts.use_noop_aot_hook,
        if (opts.use_noop_aot_hook) null else precompiled_mod,
    );
    const test_aot_hook_mod: *std.Build.Module = if (opts.build_test_root and test_precompiled_mod != precompiled_mod)
        selectAotHookImpl(b, opts.target, opts.optimize, null, false, test_precompiled_mod)
    else
        aot_hook_mod;

    const root_create: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("src/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .sanitize_thread = opts.sanitize_thread,
        .imports = &.{
            .{ .name = "qs_image_opts", .module = qs_image_opts_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "backend_catalog", .module = backend_catalog_mod },
            .{ .name = "objc_pool", .module = objc_pool_mod },
            .{ .name = "qd_observe", .module = qd_observe_mod },
            .{ .name = "capability", .module = capability_mod },
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "raw_encoder_vtable", .module = raw_encoder_vtable_mod },
            .{ .name = "lifecycle_handle", .module = lifecycle_handle_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickplan", .module = quickplan_mod },
            .{ .name = "math_mode", .module = math_mode_mod },
            .{ .name = "qs_nonfinite_lint", .module = qs_nonfinite_lint_mod },
            .{ .name = "qs_metal_c", .module = qs_metal_c_mod },
            .{ .name = "qs_rdna_kfd_c", .module = qs_rdna_kfd_c_mod },
            .{ .name = "aot_hook_impl", .module = aot_hook_mod },
        },
    };
    const root_mod = if (opts.export_modules)
        b.addModule("quicksilver", root_create)
    else
        b.createModule(root_create);

    root_mod.addIncludePath(b.path("src/c"));
    root_mod.addIncludePath(b.path("packages/quickdevice/src/c"));
    const qs_metal_objc_flags: []const []const u8 = if (opts.target.result.os.tag == .macos)
        quickdevice_build.objcFlagsForDep(b, qdev_dep, opts.test_probes)
    else
        &.{};
    const qs_rdna_kfd_c_flags: []const []const u8 = if (opts.target.result.os.tag == .linux and opts.target.result.cpu.arch == .x86_64) blk: {
        const no_env_hdr = qdev_dep.builder.root.joinString(b.allocator, "src/c/qs_no_env.h") catch @panic("OOM");
        break :blk b.allocator.dupe([]const u8, &.{ "-std=c11", "-D_GNU_SOURCE", "-include", no_env_hdr }) catch @panic("OOM");
    } else &.{};
    if (opts.target.result.os.tag == .macos) {
        quickdevice_build.attachMacosSdkPaths(b, root_mod, opts.target);
        root_mod.addCSourceFile(.{
            .file = b.path("src/c/qs_metal.m"),
            .flags = qs_metal_objc_flags,
        });
        root_mod.linkFramework("Metal", .{});
        root_mod.linkFramework("Foundation", .{});
        root_mod.linkFramework("IOKit", .{});
        root_mod.linkFramework("CoreFoundation", .{});
        root_mod.linkFramework("Accelerate", .{});
    } else if (opts.target.result.os.tag == .linux and opts.target.result.cpu.arch == .x86_64) {
        root_mod.addCSourceFile(.{
            .file = b.path("src/c/qs_rdna_kfd.c"),
            .flags = qs_rdna_kfd_c_flags,
        });
    }

    var test_qs_metal_c_opt: ?*std.Build.Module = null;
    var test_qs_metal_tc_opt: ?*std.Build.Step.TranslateC = null;
    const test_root_mod: *std.Build.Module = if (opts.build_test_root) blk: {
        const tc_test = b.addTranslateC(.{
            .root_source_file = b.path("src/c/qs_metal.h"),
            .target = opts.target,
            .optimize = opts.optimize,
        });
        tc_test.defineCMacro("QS_ENABLE_TEST_PROBES", "1");
        const qs_metal_c_test = tc_test.createModule();
        test_qs_metal_c_opt = qs_metal_c_test;
        test_qs_metal_tc_opt = tc_test;

        const mod = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "qs_image_opts", .module = test_qs_image_opts_mod },
                .{ .name = "fsopen", .module = fsopen_mod },
                .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
                .{ .name = "qsenv", .module = qsenv_mod },
                .{ .name = "quickformats", .module = qf_mod },
                .{ .name = "cabi_error", .module = cabi_error_mod },
                .{ .name = "backend_catalog", .module = backend_catalog_mod },
                .{ .name = "objc_pool", .module = objc_pool_mod },
                .{ .name = "qd_observe", .module = qd_observe_mod },
                .{ .name = "capability", .module = capability_mod },
                .{ .name = "op_contract", .module = op_contract_mod },
                .{ .name = "raw_encoder_vtable", .module = raw_encoder_vtable_mod },
                .{ .name = "lifecycle_handle", .module = lifecycle_handle_mod },
                .{ .name = "quickdevice", .module = qdev_mod },
                .{ .name = "quickplan", .module = quickplan_mod },
                .{ .name = "math_mode", .module = math_mode_mod },
                .{ .name = "qs_nonfinite_lint", .module = qs_nonfinite_lint_mod },
                .{ .name = "qs_metal_c", .module = qs_metal_c_test },
                .{ .name = "qs_rdna_kfd_c", .module = qs_rdna_kfd_c_mod },
                .{ .name = "aot_hook_impl", .module = test_aot_hook_mod },
            },
        });
        mod.addIncludePath(b.path("src/c"));
        mod.addIncludePath(b.path("packages/quickdevice/src/c"));
        if (opts.target.result.os.tag == .macos) {
            mod.addCSourceFile(.{
                .file = b.path("src/c/qs_metal.m"),
                .flags = quickdevice_build.objcFlagsForDep(b, qdev_dep, true),
            });
            mod.linkFramework("Metal", .{});
            mod.linkFramework("Foundation", .{});
            mod.linkFramework("IOKit", .{});
            mod.linkFramework("CoreFoundation", .{});
            mod.linkFramework("Accelerate", .{});
        } else if (opts.target.result.os.tag == .linux and opts.target.result.cpu.arch == .x86_64) {
            mod.addCSourceFile(.{
                .file = b.path("src/c/qs_rdna_kfd.c"),
                .flags = qs_rdna_kfd_c_flags,
            });
        }
        break :blk mod;
    } else root_mod;

    const catalog_mod_opt: ?*std.Build.Module = if (!opts.use_noop_aot_hook) blk: {
        const catalog_create: std.Build.Module.CreateOptions = .{
            .root_source_file = b.path("packages/quickgroup-catalog/src/root.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
            .link_libc = true,
            .sanitize_thread = opts.sanitize_thread,
            .imports = &.{
                .{ .name = "quicksilver", .module = root_mod },
                .{ .name = "metal_units", .module = metal_units_mod },
                .{ .name = "precompiled_metallibs", .module = precompiled_mod },
                .{ .name = "aot_hook", .module = aot_hook_mod },
            },
        };
        break :blk if (opts.export_modules)
            b.addModule("quickgroup_catalog", catalog_create)
        else
            b.createModule(catalog_create);
    } else null;

    const test_catalog_mod_opt: ?*std.Build.Module = if (opts.build_test_root and !opts.use_noop_aot_hook)
        b.createModule(.{
            .root_source_file = b.path("packages/quickgroup-catalog/src/root.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicksilver", .module = test_root_mod },
                .{ .name = "metal_units", .module = test_metal_units_mod },
                .{ .name = "precompiled_metallibs", .module = test_precompiled_mod },
                .{ .name = "aot_hook", .module = test_aot_hook_mod },
            },
        })
    else
        catalog_mod_opt;

    // Non-exported internal C ABI backend plugin exporter (#1747 PR 2, B1).
    // NEVER exposed via `b.addModule` or `src/root.zig`; wired strictly into the 4 standalone
    // backend plugins (`quickmetal`, `quickcuda`, `quickrdna4`, `quickhip`) and internal tests.
    const backend_plugin_export_mod = b.createModule(.{
        .root_source_file = b.path("src/backend/plugin_export.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .sanitize_thread = opts.sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = root_mod },
            .{ .name = "raw_encoder_vtable", .module = raw_encoder_vtable_mod },
        },
    });
    const backend_plugin_export_test_mod: *std.Build.Module = if (test_root_mod != root_mod)
        b.createModule(.{
            .root_source_file = b.path("src/backend/plugin_export.zig"),
            .target = opts.target,
            .optimize = opts.optimize,
            .sanitize_thread = opts.sanitize_thread,
            .imports = &.{
                .{ .name = "quicksilver", .module = test_root_mod },
                .{ .name = "raw_encoder_vtable", .module = raw_encoder_vtable_mod },
            },
        })
    else
        backend_plugin_export_mod;

    return .{
        .root = root_mod,
        .test_root = test_root_mod,
        .qs_image_opts = qs_image_opts_mod,
        .fsopen = fsopen_mod,
        .plugin_boundary = plugin_boundary_mod,
        .qsenv = qsenv_mod,
        .qsgate = qsgate_mod,
        .quickformats = qf_mod,
        .cabi_error = cabi_error_mod,
        .backend_catalog = backend_catalog_mod,
        .objc_pool = objc_pool_mod,
        .qd_observe = qd_observe_mod,
        .capability = capability_mod,
        .op_contract = op_contract_mod,
        .op_contract_internal = op_contract_internal_mod,
        .raw_encoder_vtable = raw_encoder_vtable_mod,
        .backend_plugin_export = backend_plugin_export_mod,
        .backend_plugin_export_test = backend_plugin_export_test_mod,
        .qslifecycle = qslifecycle_mod,
        .lifecycle_handle = lifecycle_handle_mod,
        .quickcache = quickcache_mod,
        .quickplan = quickplan_mod,
        .qsyaml = qsyaml_mod,
        .devmatch = devmatch_mod,
        .quickdevice = qdev_mod,
        .quickdevice_dep = qdev_dep,
        .quickgroup_common_header = kg_common_hdr_mod,
        .quickgroup_common_smoke_msl = kg_common_smoke_msl_mod,
        .metal_cli = metal_cli_mod,
        .metal_verify_record = metal_verify_record_mod,
        .quickgroup_formats_msl = kg_formats_msl_mod,
        .quickgroup_fusion_msl = kg_fusion_msl_mod,
        .quickgroup_fusion_standalone_msl = kg_fusion_standalone_msl_mod,
        .quickgroup_elem = kg_elem_mod,
        .quickgroup_llm = kg_llm_mod,
        .quickgroup_ops = kg_ops_mod,
        .quickgroup_nax = kg_nax_mod,
        .mlx_stock_metal = mlx_stock_metal_mod,
        .generated_metal_units = generated_metal_units_mod,
        .metal_flatten = metal_flatten_mod,
        .math_mode = math_mode_mod,
        .qs_nonfinite_lint = qs_nonfinite_lint_mod,
        .metal_units = metal_units_mod,
        .metal_units_host = metal_units_host_opt,
        .test_quickgroup_fusion_msl = test_kg_fusion_msl_mod,
        .test_metal_units = test_metal_units_mod,
        .test_metal_units_host = test_metal_units_host_opt,
        .test_qs_image_opts = test_qs_image_opts_mod,
        .test_precompiled_metallibs = test_precompiled_mod,
        .test_qs_aot_modules = test_qs_aot_modules,
        .quickgroup_common_header_host = kg_hdr_host_opt,
        .qs_aot_exe = qs_aot_exe_opt,
        .qs_aot_modules = qs_aot_modules,
        .precompile_step = precompile_step_opt,
        .precompile_out_dir = precompile_out_dir_opt,
        .precompile_base_record = precompile_base_record_opt,
        .precompile_probe_record = precompile_probe_record_opt,
        .qs_metal_c = qs_metal_c_mod,
        .qs_metal_tc = tc,
        .qs_rdna_kfd_c = qs_rdna_kfd_c_mod,
        .qs_rdna_kfd_tc = kfd_tc,
        .test_qs_metal_c = test_qs_metal_c_opt,
        .test_qs_metal_tc = test_qs_metal_tc_opt,
        .precompiled_metallibs = precompiled_mod,
        .aot_hook = aot_hook_mod,
        .test_aot_hook = test_aot_hook_mod,
        .quickgroup_catalog = catalog_mod_opt,
        .test_quickgroup_catalog = test_catalog_mod_opt,
        .qs_metal_objc_flags = qs_metal_objc_flags,
    };
}

/// Native Zig compile-failure & positive-control checks for `op_contract` and `DispatchTicket`,
/// wired directly against `quicksilverModules` (zero hand-built `-M` argv).
fn addOpContractNegChecks(
    b: *std.Build,
    core_host: CoreModules,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step {
    const step = b.step("op-contract-neg-check", "Run op_contract and DispatchTicket comptime-refusal Compile checks");
    const wf = b.addWriteFiles();

    const NegCase = struct {
        name: []const u8,
        with_core: bool,
        expected: ?[]const u8,
        src: []const u8,
    };

    const cases = [_]NegCase{
        .{
            .name = "bad_in_place_buffer_wo",
            .with_core = false,
            .expected = "in_place_with is allowed only on role == .buffer_rw",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0, y = 1 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1, .y = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\        .y = .{ .role = .buffer_wo, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = 0 },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{"k0"} }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_in_place_buffer_ro",
            .with_core = false,
            .expected = "in_place_with is allowed only on role == .buffer_rw",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0, y = 1 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1, .y = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\        .y = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = 0 },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{"k0"} }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_noncontiguous_arg_enum",
            .with_core = false,
            .expected = "Arg enum values must be contiguous 0..N-1",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0, y = 2 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1, .y = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\        .y = .{ .role = .buffer_wo, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{"k0"} }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_missing_kernels_field",
            .with_core = false,
            .expected = "missing struct field: kernels",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\    }),
            \\    .dims = dims,
            \\};
            \\comptime { _ = bad; }
            \\
            ,
        },
        .{
            .name = "bad_empty_route_kernels",
            .with_core = false,
            .expected = "OpContract route kernel list must be non-empty",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{} }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_align_non_pow2",
            .with_core = false,
            .expected = "align_bytes must be 0 (element size) or a power of two",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null, .align_bytes = 3 },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{"k0"} }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_align_below_dtype",
            .with_core = false,
            .expected = "align_bytes cannot be smaller than the argument's minimum element size",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null, .align_bytes = 1 },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{"k0"} }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_duplicate_route_kernels",
            .with_core = false,
            .expected = "OpContract duplicate or colliding kernel id in route kernel list",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{ "dup_k", "dup_k" } }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_custom_kernel_non_family",
            .with_core = false,
            .expected = "OpContract custom_kernel routes must authorize CUSTOM_KERNEL_FAMILY_NAME",
            .src =
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            \\}
            \\const bad: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{"qs_ck_specific_kernel"} }),
            \\    .dims = dims,
            \\};
            \\comptime { oc.assertValidDecl(&bad); }
            \\
            ,
        },
        .{
            .name = "bad_empty_ticket_literal",
            .with_core = false,
            .expected = "missing struct field: dispatch_ticket_kernels",
            .src =
            \\const oc = @import("op_contract");
            \\pub export fn trigger() void {
            \\    const t: oc.DispatchTicket = .{};
            \\    _ = t;
            \\}
            \\
            ,
        },
        .{
            .name = "test_mint_outside_test",
            .with_core = false,
            .expected = "op_contract.mintTestTicket is test-only",
            .src =
            \\const oc = @import("op_contract");
            \\pub export fn trigger() void {
            \\    _ = oc.mintTestTicket();
            \\}
            \\
            ,
        },
        .{
            .name = "public_op_contract_hides_mlx_mint",
            .with_core = false,
            .expected = "has no member named 'mintMlxCompatTicket'",
            .src =
            \\const oc = @import("op_contract");
            \\pub export fn trigger() void {
            \\    _ = oc.mintMlxCompatTicket();
            \\}
            \\
            ,
        },
        .{
            .name = "public_op_contract_hides_replay_mint",
            .with_core = false,
            .expected = "has no member named 'mintReplayTicket'",
            .src =
            \\const oc = @import("op_contract");
            \\pub export fn trigger() void {
            \\    _ = oc.mintReplayTicket();
            \\}
            \\
            ,
        },
        .{
            .name = "quicksilver_op_contract_hides_mlx_mint",
            .with_core = true,
            .expected = "has no member named 'mintMlxCompatTicket'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub export fn trigger() void {
            \\    _ = qs.op_contract.mintMlxCompatTicket();
            \\}
            \\
            ,
        },
        .{
            .name = "quicksilver_op_contract_hides_replay_mint",
            .with_core = true,
            .expected = "has no member named 'mintReplayTicket'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub export fn trigger() void {
            \\    _ = qs.op_contract.mintReplayTicket();
            \\}
            \\
            ,
        },
        .{
            .name = "replay_cmd_builder_finish_no_ticket",
            .with_core = true,
            .expected = "expected 6 argument(s), found 5",
            .src =
            \\const qs = @import("quicksilver");
            \\fn runBad(g: *qs.ReplayGraph, pso: qs.Pipeline) qs.Error!void {
            \\    var cmd = g.beginCmd();
            \\    try cmd.finish(pso, .{ 1, 1, 1 }, .{ 1, 1, 1 }, true, false);
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "positive_control_with_ticket",
            .with_core = true,
            .expected = null,
            .src =
            \\const qs = @import("quicksilver");
            \\const oc = @import("op_contract");
            \\const Arg = enum(u8) { x = 0 };
            \\const Route = enum(u8) { metal = 0 };
            \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
            \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            \\}
            \\const contract: oc.OpContract(Arg, Route, void, void) = .{
            \\    .args = .init(.{
            \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
            \\    }),
            \\    .kernels = .init(.{ .metal = &.{"k_ok"} }),
            \\    .dims = dims,
            \\};
            \\fn runOk(enc: *qs.Encoder, pso: qs.Pipeline, f: *const oc.Facts(Arg)) qs.Error!void {
            \\    const v = try oc.validate(&contract, .metal, f, {});
            \\    const t = v.ticket();
            \\    try enc.bindPipeline(t, pso);
            \\    try enc.launchThreadgroups(t, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\    try enc.launchThreads(t, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\}
            \\comptime { _ = &runOk; }
            \\
            ,
        },
        .{
            .name = "bind_pipeline_no_ticket",
            .with_core = true,
            .expected = "expected 2 argument(s), found 1",
            .src =
            \\const qs = @import("quicksilver");
            \\fn runBad(enc: *qs.Encoder, pso: qs.Pipeline) qs.Error!void {
            \\    try enc.bindPipeline(pso);
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "launch_threadgroups_no_ticket",
            .with_core = true,
            .expected = "expected 3 argument(s), found 2",
            .src =
            \\const qs = @import("quicksilver");
            \\fn runBad(enc: *qs.Encoder) qs.Error!void {
            \\    try enc.launchThreadgroups(.{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "launch_threads_no_ticket",
            .with_core = true,
            .expected = "expected 3 argument(s), found 2",
            .src =
            \\const qs = @import("quicksilver");
            \\fn runBad(enc: *qs.Encoder) qs.Error!void {
            \\    try enc.launchThreads(.{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "deleted_set_pipeline",
            .with_core = true,
            .expected = "no field or member function named 'setPipeline' in 'encoder.Encoder'",
            .src =
            \\const qs = @import("quicksilver");
            \\fn runBad(enc: *qs.Encoder, pso: qs.Pipeline) void {
            \\    enc.setPipeline(pso);
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "deleted_dispatch_threadgroups",
            .with_core = true,
            .expected = "no field or member function named 'dispatchThreadgroups' in 'encoder.Encoder'",
            .src =
            \\const qs = @import("quicksilver");
            \\fn runBad(enc: *qs.Encoder) qs.Error!void {
            \\    try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "deleted_dispatch_threads",
            .with_core = true,
            .expected = "no field or member function named 'dispatchThreads' in 'encoder.Encoder'",
            .src =
            \\const qs = @import("quicksilver");
            \\fn runBad(enc: *qs.Encoder) qs.Error!void {
            \\    try enc.dispatchThreads(.{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "positive_control_registry_kernel_api",
            .with_core = true,
            .expected = null,
            .src =
            \\const qs = @import("quicksilver");
            \\fn runOk(reg: *qs.ext.Registry, desc: qs.kernel_groups.KernelDescriptor) qs.Error!void {
            \\    try reg.registerKernel(desc);
            \\    try reg.freeze();
            \\    _ = try reg.kernelCount();
            \\}
            \\comptime { _ = &runOk; }
            \\
            ,
        },
        .{
            .name = "registry_kernel_state_bypass_register",
            .with_core = true,
            .expected = "is not marked 'pub'",
            .src =
            \\const std = @import("std");
            \\const qs = @import("quicksilver");
            \\const DummyErr = struct {
            \\    pub fn setFmt(comptime _: []const u8, _: anytype) void {}
            \\};
            \\fn runBad(reg: *qs.ext.Registry, desc: qs.kernel_groups.KernelDescriptor) qs.Error!void {
            \\    try reg.kernel_state.register(std.heap.page_allocator, desc, DummyErr);
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "registry_kernel_state_bypass_seal",
            .with_core = true,
            .expected = "is not marked 'pub'",
            .src =
            \\const std = @import("std");
            \\const qs = @import("quicksilver");
            \\const DummyErr = struct {
            \\    pub fn setFmt(comptime _: []const u8, _: anytype) void {}
            \\};
            \\fn runBad(reg: *qs.ext.Registry) qs.Error!void {
            \\    try reg.kernel_state.sealAll(std.heap.page_allocator, DummyErr);
            \\}
            \\comptime { _ = &runBad; }
            \\
            ,
        },
        .{
            .name = "kernel_abi_bad_padding",
            .with_core = false,
            .expected = "ImplicitPadding",
            .src =
            \\const kernel_abi = @import("quickgroup_common_header").kernel_abi;
            \\const BadPad = extern struct { a: u32, b: u64 };
            \\comptime { _ = kernel_abi.mslStruct(BadPad); }
            \\
            ,
        },
        .{
            .name = "kernel_abi_bad_field_type",
            .with_core = false,
            .expected = "UnsupportedFieldType",
            .src =
            \\const kernel_abi = @import("quickgroup_common_header").kernel_abi;
            \\const BadField = extern struct { a: u32, flag: bool };
            \\comptime { _ = kernel_abi.mslStruct(BadField); }
            \\
            ,
        },
        .{
            .name = "encoder_set_value_hand_struct",
            .with_core = true,
            .expected = "or use a KGDAG HostParamsType",
            .src =
            \\const qs = @import("quicksilver");
            \\const HandParams = extern struct { n: u32 };
            \\pub fn call(enc: *qs.Encoder, p: *const HandParams) !void {
            \\    try enc.setValue(HandParams, p, 0);
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        // #1747 PR 2: external callers importing `quicksilver` cannot access raw encoder vtable
        // hooks or mutable `ReplayGraph` command/baked/binding state.
        .{
            .name = "raw_vtable_enc_set_kernel_hidden",
            .with_core = true,
            .expected = "no field or member function named 'encSetKernel' in 'backend.backend.VTable'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(enc: *qs.Encoder, pso: qs.Pipeline) void {
            \\    enc.vt.encSetKernel(enc.raw.?, pso.raw);
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "raw_vtable_dev_launch_blocks_hidden",
            .with_core = true,
            .expected = "no field or member function named 'encLaunchBlocks' in 'backend.backend.VTable'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(dev: qs.Device, enc: *qs.Encoder) void {
            \\    dev.vt.encLaunchBlocks(enc.raw.?, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "raw_vtable_enc_launch_threads_hidden",
            .with_core = true,
            .expected = "no field or member function named 'encLaunchThreads' in 'backend.backend.VTable'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(enc: *qs.Encoder) void {
            \\    enc.vt.encLaunchThreads(enc.raw.?, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "raw_vtable_enc_replay_batch_hidden",
            .with_core = true,
            .expected = "no field named 'encReplayBatch' in struct 'backend.backend.VTable'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(enc: *qs.Encoder) bool {
            \\    return enc.vt.encReplayBatch != null;
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "replay_graph_cmds_sealed",
            .with_core = true,
            .expected = "no field named 'cmds' in struct 'replay.ReplayGraph'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(g: *qs.ReplayGraph) usize {
            \\    return g.cmds.items.len;
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "replay_graph_baked_cmds_sealed",
            .with_core = true,
            .expected = "no field named 'baked_cmds' in struct 'replay.ReplayGraph'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(g: *qs.ReplayGraph) usize {
            \\    return g.baked_cmds.items.len;
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "replay_graph_baked_valid_sealed",
            .with_core = true,
            .expected = "no field named 'baked_valid' in struct 'replay.ReplayGraph'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(g: *qs.ReplayGraph) void {
            \\    g.baked_valid = true;
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "replay_graph_bindings_sealed",
            .with_core = true,
            .expected = "no field named 'bindings' in struct 'replay.ReplayGraph'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(g: *qs.ReplayGraph) usize {
            \\    return g.bindings.items.len;
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "replay_graph_bindings_mut_test_only",
            .with_core = true,
            .expected = "ReplayGraph.bindingsMutForTest is test-only",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(g: *qs.ReplayGraph) usize {
            \\    return g.bindingsMutForTest().len;
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "replay_graph_baked_cmds_mut_removed",
            .with_core = true,
            .expected = "no field or member function named 'bakedCmdsMutForTest' in 'replay.ReplayGraph'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(g: *qs.ReplayGraph) usize {
            \\    return g.bakedCmdsMutForTest().len;
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "export_zig_vtable_removed_from_public_registry",
            .with_core = true,
            .expected = "has no member named 'exportZigVTable'",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call() qs.BackendRegistry.QsBackendVTable {
            \\    return qs.BackendRegistry.exportZigVTable(&qs.backend.metal.vtable, "0.0.0");
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
        .{
            .name = "export_plugin_init_removed_from_public_registry",
            .with_core = true,
            .expected = "has no member named 'exportPluginInit'",
            .src =
            \\const qs = @import("quicksilver");
            \\const dummy: qs.BackendRegistry.QsBackendVTable = undefined;
            \\comptime { qs.BackendRegistry.exportPluginInit(&dummy); }
            \\
            ,
        },
        .{
            .name = "set_test_encoder_hooks_test_only",
            .with_core = true,
            .expected = "setTestEncoderHooksForTest is only available in test builds (`builtin.is_test`)",
            .src =
            \\const qs = @import("quicksilver");
            \\pub fn call(vt: *qs.backend.VTable) void {
            \\    qs.backend.setTestEncoderHooksForTest(vt, .{});
            \\}
            \\comptime { _ = &call; }
            \\
            ,
        },
    };

    for (cases) |tc| {
        const src_file = wf.add(b.fmt("{s}.zig", .{tc.name}), tc.src);
        const mod = b.createModule(.{
            .root_source_file = src_file,
            .target = b.graph.host,
            .optimize = optimize,
        });
        mod.addImport("op_contract", core_host.op_contract);
        mod.addImport("quickgroup_common_header", core_host.quickgroup_common_header);
        if (tc.with_core) {
            mod.addImport("quicksilver", core_host.root);
        }
        const obj = b.addObject(.{
            .name = b.fmt("op-contract-neg-{s}", .{tc.name}),
            .root_module = mod,
        });
        if (tc.expected) |needle| {
            obj.expect_errors = .{ .contains = needle };
        }
        step.dependOn(&obj.step);
    }

    // Planted B1 negative checks: prove the type-based comptime public-API walk rejects any
    // public decl that returns `exportZigVTable(..)` (`QsBackendVTable` value) or a raw encoder hook.
    const audit_host_mod = b.createModule(.{
        .root_source_file = b.path("src/public_api_enc_audit_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = core_host.root },
            .{ .name = "raw_encoder_vtable", .module = core_host.raw_encoder_vtable },
        },
    });
    const planted_cases = [_]struct { name: []const u8, expected: ?[]const u8, src: []const u8 }{
        .{
            .name = "public_api_enc_audit_catches_leaked_export",
            .expected = "public API exposes QsBackendVTable value at leaked_mod.leaked() -> return",
            .src =
            \\const qs = @import("quicksilver");
            \\const plugin_export = @import("backend_plugin_export");
            \\const audit = @import("public_api_enc_audit");
            \\const LeakedMod = struct {
            \\    pub fn leaked(comptime vt: *const qs.backend.VTable) qs.BackendRegistry.QsBackendVTable {
            \\        return plugin_export.exportZigVTable(vt, "0.0.0");
            \\    }
            \\};
            \\comptime { audit.assertModuleClean(LeakedMod, "leaked_mod"); }
            \\
            ,
        },
        .{
            .name = "public_api_enc_audit_catches_leaked_hook",
            .expected = "public API exposes raw compute-encoder hook function pointer at leaked_hook.launch() -> return",
            .src =
            \\const audit = @import("public_api_enc_audit");
            \\const LeakedHook = struct {
            \\    fn dummyLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
            \\    pub fn launch() *const fn (*anyopaque, [3]u32, [3]u32) void {
            \\        return &dummyLaunch;
            \\    }
            \\};
            \\comptime { audit.assertModuleClean(LeakedHook, "leaked_hook"); }
            \\
            ,
        },
        .{
            .name = "public_api_enc_audit_catches_hidden_struct_method",
            .expected = "public API exposes QsBackendVTable value at hidden_method.get() -> return.leak() -> return",
            .src =
            \\const qs = @import("quicksilver");
            \\const plugin_export = @import("backend_plugin_export");
            \\const audit = @import("public_api_enc_audit");
            \\const Hidden = struct {
            \\    pub fn leak(comptime vt: *const qs.backend.VTable) qs.BackendRegistry.QsBackendVTable {
            \\        return plugin_export.exportZigVTable(vt, "0.0.0");
            \\    }
            \\};
            \\const HiddenMethodMod = struct {
            \\    pub fn get() Hidden {
            \\        return .{};
            \\    }
            \\};
            \\comptime { audit.assertModuleClean(HiddenMethodMod, "hidden_method"); }
            \\
            ,
        },
        .{
            .name = "public_api_enc_audit_catches_struct_fn_ptr_field",
            .expected = "public API exposes QsBackendVTable value at fn_ptr_field.get() -> return.leak*() -> return",
            .src =
            \\const qs = @import("quicksilver");
            \\const audit = @import("public_api_enc_audit");
            \\const Wrapper = struct {
            \\    leak: *const fn () qs.BackendRegistry.QsBackendVTable,
            \\};
            \\const FnPtrFieldMod = struct {
            \\    pub fn get() Wrapper {
            \\        unreachable;
            \\    }
            \\};
            \\comptime { audit.assertModuleClean(FnPtrFieldMod, "fn_ptr_field"); }
            \\
            ,
        },
        .{
            .name = "public_api_enc_audit_catches_std_wrapped_vtable",
            .expected = "public API exposes QsBackendVTable value at std_wrapped.get() -> return.items*",
            .src =
            \\const std = @import("std");
            \\const qs = @import("quicksilver");
            \\const audit = @import("public_api_enc_audit");
            \\const StdWrappedMod = struct {
            \\    pub fn get() std.ArrayList(qs.BackendRegistry.QsBackendVTable) {
            \\        return .empty;
            \\    }
            \\};
            \\comptime { audit.assertModuleClean(StdWrappedMod, "std_wrapped"); }
            \\
            ,
        },
        .{
            .name = "public_api_enc_audit_skips_std_uri_and_atomic",
            .expected = null,
            .src =
            \\const std = @import("std");
            \\const audit = @import("public_api_enc_audit");
            \\const StdRefMod = struct {
            \\    pub fn getUri() std.Uri {
            \\        unreachable;
            \\    }
            \\    pub fn getAtom() std.atomic.Value(?*anyopaque) {
            \\        return .init(null);
            \\    }
            \\};
            \\comptime { audit.assertModuleClean(StdRefMod, "std_ref"); }
            \\
            ,
        },
    };
    for (planted_cases) |pc| {
        const src_file = wf.add(b.fmt("{s}.zig", .{pc.name}), pc.src);
        const mod = b.createModule(.{
            .root_source_file = src_file,
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = core_host.root },
                .{ .name = "backend_plugin_export", .module = core_host.backend_plugin_export },
                .{ .name = "public_api_enc_audit", .module = audit_host_mod },
            },
        });
        const obj = b.addObject(.{
            .name = b.fmt("op-contract-neg-{s}", .{pc.name}),
            .root_module = mod,
        });
        if (pc.expected) |exp| {
            obj.expect_errors = .{ .contains = exp };
        }
        step.dependOn(&obj.step);
    }

    return step;
}

/// Module options of `packages/quickweights` on `quicksilver`, which must be a root of `core`: both
/// share the leaf modules (`fsopen`, `quickformats`), because one file may belong to one module only.
fn quickweightsOptions(
    b: *std.Build,
    core: CoreModules,
    quicksilver: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: ?bool,
) std.Build.Module.CreateOptions {
    return .{
        .root_source_file = b.path("packages/quickweights/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
        .imports = b.allocator.dupe(std.Build.Module.Import, &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickformats", .module = core.quickformats },
            .{ .name = "fsopen", .module = core.fsopen },
            .{ .name = "qsyaml", .module = core.qsyaml },
        }) catch @panic("OOM"),
    };
}

/// Module options of `packages/quickgroup-ops-host` on `quicksilver`, which must be a root of `core`: both
/// share the leaf modules, because one file may belong to one module only.
fn opsHostOptions(
    b: *std.Build,
    core: CoreModules,
    quicksilver: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: ?bool,
) std.Build.Module.CreateOptions {
    const on_test_root = quicksilver == core.test_root;
    return .{
        .root_source_file = b.path("packages/quickgroup-ops-host/src/host.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
        .imports = b.allocator.dupe(std.Build.Module.Import, &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "qsenv", .module = core.qsenv },
            .{ .name = "quickgroup_ops", .module = core.quickgroup_ops },
            .{ .name = "quickgroup_nax", .module = core.quickgroup_nax },
            .{ .name = "op_contract", .module = core.op_contract },
            .{ .name = "metal_units", .module = if (on_test_root) core.test_metal_units else core.metal_units },
            .{ .name = "quickgroup_catalog", .module = if (on_test_root) core.test_quickgroup_catalog.? else core.quickgroup_catalog.? },
        }) catch @panic("OOM"),
    };
}

/// Module options of `packages/quickgroup-llm-host` on `quicksilver`, which must be a root of `core`: both
/// share the leaf modules, because one file may belong to one module only.
fn llmHostOptions(
    b: *std.Build,
    core: CoreModules,
    quicksilver: *std.Build.Module,
    ops_host: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: ?bool,
) std.Build.Module.CreateOptions {
    const on_test_root = quicksilver == core.test_root;
    return .{
        .root_source_file = b.path("packages/quickgroup-llm-host/src/host.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
        .imports = b.allocator.dupe(std.Build.Module.Import, &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "quickgroup_elem", .module = core.quickgroup_elem },
            .{ .name = "quickgroup_llm", .module = core.quickgroup_llm },
            .{ .name = "quickgroup_ops_host", .module = ops_host },
            .{ .name = "op_contract", .module = core.op_contract },
            .{ .name = "metal_units", .module = if (on_test_root) core.test_metal_units else core.metal_units },
            .{ .name = "quickgroup_catalog", .module = if (on_test_root) core.test_quickgroup_catalog.? else core.quickgroup_catalog.? },
        }) catch @panic("OOM"),
    };
}

/// Module options of `packages/quickllm` on `quicksilver`, which must be a root of `core`: both
/// share the leaf modules, because one file may belong to one module only.
fn quickllmOptions(
    b: *std.Build,
    core: CoreModules,
    quicksilver: *std.Build.Module,
    ops_host: *std.Build.Module,
    llm_host: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: ?bool,
) std.Build.Module.CreateOptions {
    const on_test_root = quicksilver == core.test_root;
    return .{
        .root_source_file = b.path("packages/quickllm/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
        .imports = b.allocator.dupe(std.Build.Module.Import, &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "quickgroup_llm", .module = core.quickgroup_llm },
            .{ .name = "quickgroup_llm_host", .module = llm_host },
            .{ .name = "quickgroup_ops_host", .module = ops_host },
            .{ .name = "op_contract", .module = core.op_contract },
            .{ .name = "metal_units", .module = if (on_test_root) core.test_metal_units else core.metal_units },
            .{ .name = "quickgroup_catalog", .module = if (on_test_root) core.test_quickgroup_catalog.? else core.quickgroup_catalog.? },
        }) catch @panic("OOM"),
    };
}

/// Module options of `packages/quickmlx` on `quicksilver`, which must be a root of `core`: both
/// share the leaf modules, because one file may belong to one module only.
fn quickmlxOptions(
    b: *std.Build,
    core: CoreModules,
    quicksilver: *std.Build.Module,
    ops_host: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sanitize_thread: ?bool,
) std.Build.Module.CreateOptions {
    const on_test_root = quicksilver == core.test_root;
    const ops_mlx_abi = b.createModule(.{
        .root_source_file = b.path("packages/quickgroup-ops-host/src/mlx_abi.zig"),
        .imports = &.{.{ .name = "quickgroup_ops_host", .module = ops_host }},
    });
    return .{
        .root_source_file = b.path("packages/quickmlx/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = sanitize_thread,
        .imports = b.allocator.dupe(std.Build.Module.Import, &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "fsopen", .module = core.fsopen },
            .{ .name = "quickformats", .module = core.quickformats },
            .{ .name = "quickgroup_elem", .module = core.quickgroup_elem },
            // Not `quickgroup_ops_host`: `mlx_*` code must not reach a native operation (#919).
            .{ .name = "quickgroup_ops_mlx_abi", .module = ops_mlx_abi },
            .{ .name = "mlx_stock_metal", .module = core.mlx_stock_metal },
            .{ .name = "op_contract", .module = core.op_contract },
            .{ .name = "op_contract_internal", .module = core.op_contract_internal },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "metal_units", .module = if (on_test_root) core.test_metal_units else core.metal_units },
            .{ .name = "quickgroup_catalog", .module = if (on_test_root) core.test_quickgroup_catalog.? else core.quickgroup_catalog.? },
            .{ .name = "qs_image_opts", .module = if (on_test_root) core.test_qs_image_opts else core.qs_image_opts },
            .{ .name = "precompiled_metallibs", .module = if (on_test_root) core.test_precompiled_metallibs else core.precompiled_metallibs },
        }) catch @panic("OOM"),
    };
}

const AotHookNegResult = struct {
    step: *std.Build.Step,
    neg_modules: [2]*std.Build.Module,
};

/// Native Zig compile-failure & positive-control checks for `#1644` PR 12 single-instance
/// `aot_hook` enforcement: wiring `quicksilver` with `aot_hook_noop` while `quickgroup_catalog`
/// receives the catalog `aot_hook` must fail to compile.
fn addAotHookNegChecks(
    b: *std.Build,
    core: CoreModules,
    core_host: CoreModules,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) AotHookNegResult {
    const step = b.step("aot-hook-neg-check", "Run #1644 PR 12 comptime single-instance aot_hook compile-fail checks");
    const wf = b.addWriteFiles();
    const probe_src = wf.add("aot_hook_probe.zig",
        \\const catalog = @import("quickgroup_catalog");
        \\comptime { _ = catalog.precompiled_catalog.precompile_enabled; }
        \\
    );

    // 1. Red-first: mis-wired build (quicksilver gets aot_hook_noop, quickgroup_catalog gets catalog aot_hook).
    const bad_aot_hook = selectAotHookImpl(b, b.graph.host, optimize, null, false, core_host.precompiled_metallibs);
    const bad_catalog = b.createModule(.{
        .root_source_file = b.path("packages/quickgroup-catalog/src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = core_host.root },
            .{ .name = "metal_units", .module = core_host.metal_units },
            .{ .name = "precompiled_metallibs", .module = core_host.precompiled_metallibs },
            .{ .name = "aot_hook", .module = bad_aot_hook },
        },
    });
    const bad_mod = b.createModule(.{
        .root_source_file = probe_src,
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_catalog", .module = bad_catalog }},
    });
    const bad_obj = b.addObject(.{
        .name = "aot-hook-neg-miswired",
        .root_module = bad_mod,
    });
    bad_obj.expect_errors = .{ .contains = "quicksilver and quickgroup_catalog must share the exact same aot_hook module instance (#1644 PR 12)" };
    step.dependOn(&bad_obj.step);

    // 2. Positive control: matched shared instance compiles cleanly.
    const ok_mod = b.createModule(.{
        .root_source_file = probe_src,
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_catalog", .module = core.quickgroup_catalog.? }},
    });
    const ok_obj = b.addObject(.{
        .name = "aot-hook-pos-matched",
        .root_module = ok_mod,
    });
    step.dependOn(&ok_obj.step);
    return .{ .step = step, .neg_modules = .{ bad_catalog, bad_aot_hook } };
}

/// Native Zig compile-failure & positive-control checks for `packages/quickweights`:
/// proves axis-order mixups, norm-convention mixups, and invalid `WeightSpec`/`TypedTensor`
/// declarations fail at `zig build` time instead of silently producing wrong logits (#1365).
fn addQuickweightsNegChecks(
    b: *std.Build,
    qw_host_mod: *std.Build.Module,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step {
    const step = b.step("quickweights-neg-check", "Run quickweights comptime layout/WeightSpec compile-fail checks");
    const wf = b.addWriteFiles();

    const NegCase = struct {
        name: []const u8,
        expected: ?[]const u8,
        src: []const u8,
    };

    const cases = [_]NegCase{
        .{
            .name = "mixup_gdn_state_dvdk_vs_dkdv",
            .expected = "expected type 'root.TypedTensor(.{ .axes = &.{ ... }[0..(...)], .dtype = .float32, .norm = .none })', found 'root.TypedTensor(.{ .axes = &.{ ... }[0..(...)], .dtype = .float32, .norm = .none })'",
            .src =
            \\const qw = @import("quickweights");
            \\fn takeDkDv(_: qw.GdnStateDkDv) void {}
            \\pub fn bad(s: qw.GdnStateDvDk) void {
            \\    takeDkDv(s);
            \\}
            \\comptime { _ = &bad; }
            \\
            ,
        },
        .{
            .name = "mixup_weight_nk_vs_kn",
            .expected = "expected type 'root.TypedTensor(.{ .axes = &.{ ... }[0..(...)], .dtype = .bfloat16, .norm = .none })', found 'root.TypedTensor(.{ .axes = &.{ ... }[0..(...)], .dtype = .bfloat16, .norm = .none })'",
            .src =
            \\const qw = @import("quickweights");
            \\fn takeKN(_: qw.WeightKN) void {}
            \\pub fn bad(w: qw.WeightNK) void {
            \\    takeKN(w);
            \\}
            \\comptime { _ = &bad; }
            \\
            ,
        },
        .{
            .name = "mixup_norm_plain_vs_delta",
            .expected = "expected type 'root.TypedTensor(.{ .axes = &.{ ... }[0..(...)], .dtype = .bfloat16, .norm = .delta_plus_one })', found 'root.TypedTensor(.{ .axes = &.{ ... }[0..(...)], .dtype = .bfloat16, .norm = .plain })'",
            .src =
            \\const qw = @import("quickweights");
            \\fn takeDelta(_: qw.NormVecDelta) void {}
            \\pub fn bad(n: qw.NormVecPlain) void {
            \\    takeDelta(n);
            \\}
            \\comptime { _ = &bad; }
            \\
            ,
        },
        .{
            .name = "bad_weightspec_rank_mismatch",
            .expected = "WeightSpec rank mismatch between disk_axes and target.axes",
            .src =
            \\const qw = @import("quickweights");
            \\const bad_spec: qw.WeightSpec = .{
            \\    .key_suffix = "bad",
            \\    .disk_axes = &.{ .out, .in },
            \\    .target = qw.MoeScalesEbn.layout,
            \\};
            \\comptime { _ = bad_spec.transformKind(); }
            \\
            ,
        },
        .{
            .name = "bad_weightspec_unsupported_perm",
            .expected = "WeightSpec unsupported axis permutation",
            .src =
            \\const qw = @import("quickweights");
            \\const bad_spec: qw.WeightSpec = .{
            \\    .key_suffix = "bad",
            \\    .disk_axes = &.{ .e, .out, .k_blocks },
            \\    .target = .{ .axes = &.{ .k_blocks, .e, .out }, .dtype = .float32 },
            \\};
            \\comptime { _ = bad_spec.transformKind(); }
            \\
            ,
        },
        .{
            .name = "bad_typed_tensor_zero_axes",
            .expected = "TypedTensor requires 1..MAX_DIMS axes",
            .src =
            \\const qw = @import("quickweights");
            \\const Bad = qw.TypedTensor(.{ .axes = &.{}, .dtype = .float32 });
            \\comptime { _ = Bad; }
            \\
            ,
        },
        .{
            .name = "positive_control",
            .expected = null,
            .src =
            \\const qw = @import("quickweights");
            \\fn takeKN(_: qw.WeightKN) void {}
            \\pub fn ok(w: qw.WeightKN) void {
            \\    takeKN(w);
            \\}
            \\const good_spec: qw.WeightSpec = .{
            \\    .key_suffix = "proj",
            \\    .disk_axes = &.{ .out, .in },
            \\    .target = qw.WeightKN.layout,
            \\};
            \\comptime {
            \\    _ = &ok;
            \\    if (good_spec.transformKind() != .transpose_2d) @compileError("bad transform");
            \\}
            \\
            ,
        },
    };

    for (cases) |tc| {
        const src_file = wf.add(b.fmt("{s}.zig", .{tc.name}), tc.src);
        const mod = b.createModule(.{
            .root_source_file = src_file,
            .target = b.graph.host,
            .optimize = optimize,
        });
        mod.addImport("quickweights", qw_host_mod);
        const obj = b.addObject(.{
            .name = b.fmt("quickweights-neg-{s}", .{tc.name}),
            .root_module = mod,
        });
        if (tc.expected) |needle| {
            obj.expect_errors = .{ .contains = needle };
        }
        step.dependOn(&obj.step);
    }

    return step;
}

/// Native Zig compile-failure & positive-control checks for Option E Rule 3 (L8):
/// backend plugin images (`qs_image_opts.is_plugin == true`) must fail compilation if any code
/// path reaches process-environment loading in `src/config.zig`, while plugins that avoid
/// `qs.config` compile cleanly.
fn addEnvPluginNegChecks(
    b: *std.Build,
    core_plugin: CoreModules,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step {
    const step = b.step("env-plugin-neg-check", "Run Option E Rule 3 (L8) plugin-image compile-fail and positive-control checks");
    const wf = b.addWriteFiles();

    const neg_src = wf.add("plugin_env_read_forbidden.zig",
        \\const qs = @import("quicksilver");
        \\pub export fn qs_test_plugin_forbidden_env_read() c_int {
        \\    _ = qs.config.snapshot() catch return -1;
        \\    return 0;
        \\}
        \\
    );
    const neg_mod = b.createModule(.{
        .root_source_file = neg_src,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = core_plugin.root }},
    });
    const neg_obj = b.addObject(.{
        .name = "env-plugin-neg-snapshot",
        .root_module = neg_mod,
    });
    neg_obj.expect_errors = .{ .contains = "quicksilver: backend plugin images must never load process environment variables; pass values from host via BackendConfig" };
    step.dependOn(&neg_obj.step);

    const pos_src = wf.add("plugin_env_read_positive.zig",
        \\const qs = @import("quicksilver");
        \\pub export fn qs_test_plugin_positive_abi() u32 {
        \\    return qs.BackendRegistry.QS_BACKEND_ABI_VERSION;
        \\}
        \\
    );
    const pos_mod = b.createModule(.{
        .root_source_file = pos_src,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = core_plugin.root }},
    });
    const pos_obj = b.addObject(.{
        .name = "env-plugin-pos-abi",
        .root_module = pos_mod,
    });
    step.dependOn(&pos_obj.step);

    return step;
}

/// A name that is no exported `mlx_*` function, or one that `compile_recipes.zig` does not know, must stop the build. No call
/// can find that out at run time. A native operation must stop it too, and quickmlx must not import the module that has
/// the native operations (#919).
fn addMlxCompileNegChecks(b: *std.Build, qmlx_mod: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Step {
    const step = b.step("mlx-compile-neg-check", "Check that quickmlx refuses native operations, and mx.compile unknown C API names, at compile time");
    const ops_mlx_abi = qmlx_mod.import_table.get("quickgroup_ops_mlx_abi").?;
    if (ops_mlx_abi.import_table.get("quickgroup_ops_host")) |ops_host| {
        for (qmlx_mod.import_table.values()) |imported| {
            if (imported == ops_host) step.dependOn(&b.addFail("quickmlx imports quickgroup_ops_host; it may import only quickgroup_ops_mlx_abi (#919)").step);
        }
    } else step.dependOn(&b.addFail("quickgroup_ops_mlx_abi does not import quickgroup_ops_host, so this check cannot find that module").step);
    const wf = b.addWriteFiles();
    for ([_]struct { name: []const u8, use: []const u8, refusal: ?[]const u8 }{
        .{ .name = "known", .use = "@TypeOf(t.declared(quickmlx.mlx, \"mlx_exp\")) == void or t.primitiveOf(\"mlx_arange\") != .Arange", .refusal = null },
        .{ .name = "no-function", .use = "@TypeOf(t.declared(quickmlx.mlx, \"mlx_no_such_function\")) == void", .refusal = "has no member named 'mlx_no_such_function'" },
        .{ .name = "no-recipe", .use = "t.primitiveOf(\"mlx_no_such_function\") == .Matmul", .refusal = "compile_recipes.zig does not say what MLX builds for mlx_no_such_function" },
        .{ .name = "abi-op", .use = "@TypeOf(ops_mlx_abi.ops.matmul) != void", .refusal = null },
        .{ .name = "native-op", .use = "@TypeOf(ops_mlx_abi.ops.rmsNorm) != void", .refusal = "has no member named 'rmsNorm'" },
    }) |case| {
        const src = wf.add(b.fmt("mlx_compile_{s}.zig", .{case.name}), b.fmt(
            \\const quickmlx = @import("quickmlx");
            \\const ops_mlx_abi = @import("quickgroup_ops_mlx_abi");
            \\const t = quickmlx.mlx.compile_trace;
            \\pub export fn qs_test_mlx_compile_name() bool {{
            \\    return comptime ({s});
            \\}}
            \\
        , .{case.use}));
        const obj = b.addObject(.{
            .name = b.fmt("mlx-compile-neg-{s}", .{case.name}),
            .root_module = b.createModule(.{
                .root_source_file = src,
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "quickmlx", .module = qmlx_mod },
                    .{ .name = "quickgroup_ops_mlx_abi", .module = ops_mlx_abi },
                },
            }),
        });
        if (case.refusal) |text| obj.expect_errors = .{ .contains = text };
        step.dependOn(&obj.step);
    }
    return step;
}

/// Single helper wiring `tools/zigcheck/` (std.zig.Ast owner-rule checker) into `test_step`.
/// The runner walks the repo without declared file inputs, so it must NEVER be cached:
/// leaves `stdio = .infer_from_args` with no output args, sets `has_side_effects = true`,
/// never calls `expectExitCode` or `addCheck`, and asserts both invariants at configure time.
const ZigCheckHandles = struct {
    step: *std.Build.Step,
    exe: *std.Build.Step.Compile,
    skip_root_dir: ?[]const u8 = null,
};

fn addQsTest(
    b: *std.Build,
    name: []const u8,
    root_module: *std.Build.Module,
    filters: []const []const u8,
) *std.Build.Step.Compile {
    return addQsTestWithMacosRuntime(b, name, root_module, filters, macosMathRuntimeForModule(b, root_module));
}

fn addQsTestWithMacosRuntime(
    b: *std.Build,
    name: []const u8,
    root_module: *std.Build.Module,
    filters: []const []const u8,
    macos_runtime: MacosMathRuntime,
) *std.Build.Step.Compile {
    const t = b.addTest(.{
        .name = name,
        .root_module = root_module,
        .filters = filters,
    });
    linkQsTestMacosRuntime(b, t, root_module, macos_runtime);
    return t;
}

fn addQsFilteredTest(
    b: *std.Build,
    name: []const u8,
    root_module: *std.Build.Module,
) *std.Build.Step.Compile {
    const t = b.addTest(.{
        .name = name,
        .root_module = root_module,
        .test_runner = .{
            .path = b.path("scripts/ci/filtered_test_runner.zig"),
            .mode = .simple,
        },
    });
    linkQsTestMacosRuntime(b, t, root_module, macosMathRuntimeForModule(b, root_module));
    return t;
}

/// macOS `compiler_rt` / `libSystem` math policy for test binaries (#1484).
///
/// Zig compiles `compiler_rt` into a single indivisible object whose private-external weak
/// `_exp*`/`_sin*`/`_log*`/`___mulsc3` symbols shadow Apple's `libSystem` (`libm`).
/// - `.libsystem_only`: required for any test whose module graph reaches `quicksilver` /
///   `packages/quickmlx/` so CPU math binds to Apple `libSystem`, identical to `libquicksilver.dylib`
///   (verified by `ext-cabi-audit --math-audit-only`). Links `qs_ubsan_float_ext` in Debug/Safe.
/// - `.zig_default`: for non-quicksilver package tests (JSON/YAML, manifests, ABI facts,
///   engine handles, tokenizer, HTTP server, etc.) that do no `quickmlx` CPU math and need
///   Zig's `f128` (`___divtf3`, `_roundf128`, ...) builtins from `compiler_rt`.
const MacosMathRuntime = enum {
    libsystem_only,
    zig_default,
};

fn macosMathRuntimeForModule(b: *std.Build, root_module: *std.Build.Module) MacosMathRuntime {
    var seen: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    var stack: std.ArrayListUnmanaged(*std.Build.Module) = .empty;
    seen.put(b.allocator, root_module, {}) catch @panic("OOM");
    stack.append(b.allocator, root_module) catch @panic("OOM");
    while (stack.pop()) |mod| {
        if (mod.root_source_file) |lp| {
            switch (lp) {
                .src_path => |sp| {
                    if (sp.owner == b and
                        (std.mem.eql(u8, sp.sub_path, "src/root.zig") or
                            std.mem.startsWith(u8, sp.sub_path, "packages/quickmlx/")))
                    {
                        return .libsystem_only;
                    }
                },
                else => {},
            }
        }
        var it = mod.import_table.iterator();
        while (it.next()) |ent| {
            if (std.mem.eql(u8, ent.key_ptr.*, "quicksilver") or
                std.mem.eql(u8, ent.key_ptr.*, "c_abi"))
            {
                return .libsystem_only;
            }
            const child = ent.value_ptr.*;
            const gop = seen.getOrPut(b.allocator, child) catch @panic("OOM");
            if (!gop.found_existing) {
                stack.append(b.allocator, child) catch @panic("OOM");
            }
        }
    }
    return .zig_default;
}

fn linkQsTestMacosRuntime(
    b: *std.Build,
    t: *std.Build.Step.Compile,
    root_module: *std.Build.Module,
    macos_runtime: MacosMathRuntime,
) void {
    if (root_module.resolved_target) |rt| {
        if (rt.result.os.tag == .macos) {
            switch (macos_runtime) {
                .libsystem_only => {
                    t.bundle_compiler_rt = false;
                    const opt = root_module.optimize orelse .debug;
                    if (opt == .debug or opt == .safe) {
                        const ubsan_lib = b.addLibrary(.{
                            .name = "qs_ubsan_float_ext",
                            .linkage = .static,
                            .root_module = b.createModule(.{
                                .root_source_file = b.path("packages/quickdevice/link/ubsan_float_ext.zig"),
                                .target = rt,
                                .optimize = .fast,
                            }),
                        });
                        ubsan_lib.bundle_compiler_rt = false;
                        t.root_module.linkLibrary(ubsan_lib);
                    }
                },
                .zig_default => {},
            }
        }
    }
}

pub fn addZigCheck(
    b: *std.Build,
    test_step: *std.Build.Step,
    optimize: std.builtin.OptimizeMode,
    metal_units_mod: *std.Build.Module,
    qsenv_mod: *std.Build.Module,
    qsgate_mod: *std.Build.Module,
) *std.Build.Step {
    return addZigCheckHandles(b, test_step, optimize, metal_units_mod, qsenv_mod, qsgate_mod, &.{}).step;
}

fn addZigCheckHandles(
    b: *std.Build,
    test_step: *std.Build.Step,
    optimize: std.builtin.OptimizeMode,
    metal_units_mod: *std.Build.Module,
    qsenv_mod: *std.Build.Module,
    qsgate_mod: *std.Build.Module,
    filters: []const []const u8,
) ZigCheckHandles {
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
                    // zigcheck refuses to skip a folder of `tools/zigcheck/roots.tsv` (ZC-ROOT).
                    if (std.mem.eql(u8, zig_parent, real_root)) {
                        detected_skip_root_dir = std.fs.path.basename(zig_dir);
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
        .root_source_file = b.path("tools/zigcheck/tests.zig"),
        .target = host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "metal_units", .module = metal_units_mod },
        },
    });
    test_mod.addImport("qsenv", qsenv_mod);
    test_mod.addImport("qsgate", qsgate_mod);
    test_mod.addOptions("zc_test_opts", zc_test_opts);
    test_mod.addAnonymousImport("qpk_cli_args", .{ .root_source_file = b.path("packages/quickpack/src/cli_args.zig") });
    const unit_tests = addQsTest(b, "zigcheck-unit-test", test_mod, filters);
    const run_unit = b.addRunArtifact(unit_tests);
    test_step.dependOn(&run_unit.step);

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("tools/zigcheck/main.zig"),
        .target = host,
        .optimize = .ReleaseSafe,
        .imports = &.{
            .{ .name = "metal_units", .module = metal_units_mod },
        },
    });
    exe_mod.addImport("qsenv", qsenv_mod);
    exe_mod.addImport("qsgate", qsgate_mod);
    const exe = b.addExecutable(.{
        .name = "zigcheck",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);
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

    const zc_step = b.step("zigcheck", "Run std.zig.Ast source owner-rule checker and unit tests, and the package and kernel-group checks");
    const zc_sources_step = b.step("zigcheck-sources", "Only the std.zig.Ast source owner-rule checker and its unit tests, over the whole repository");
    zc_sources_step.dependOn(&run_unit.step);
    zc_sources_step.dependOn(&run_check.step);
    zc_step.dependOn(zc_sources_step);

    const run_vendored_json = b.addRunArtifact(exe);
    run_vendored_json.addDirectoryArg(b.path("."));
    run_vendored_json.addArg("--vendored-json");
    run_vendored_json.has_side_effects = true;
    const zc_vendored_json_step = b.step("zigcheck-vendored-json", "Verify materialized vendored mlx_serve_text obeys JSON-1-VENDOR (fails closed if missing)");
    zc_vendored_json_step.dependOn(&run_vendored_json.step);

    return .{ .step = zc_step, .exe = exe, .skip_root_dir = detected_skip_root_dir };
}

fn hasLocalFile(b: *std.Build, rel_path: []const u8) bool {
    const joined = b.root.join(b.allocator, rel_path) catch return false;
    _ = joined.root_dir.handle.statFile(b.graph.io, joined.sub_path, .{}) catch return false;
    return true;
}

const quicktok_build = @import("packages/quicktok/build.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // The repository's top-level folders (`roots.tsv`); each importer gives it its own target.
    const repo_roots_mod = b.createModule(.{ .root_source_file = b.path("tools/zigcheck/roots.zig") });
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "AOT precompile static Metal shaders into embedded .metallib (default: true on macOS; fails closed if pinned Metal toolchain is absent)",
    ) orelse (target.result.os.tag == .macos);
    const verify_readonly_inputs = b.option(
        bool,
        "verify-readonly-inputs",
        "Verify custom Metal kernels do not mutate read-only inputs via GPU before/after buffer hashing (default: false)",
    ) orelse false;

    const host_rev_opt = b.option([]const u8, "host-rev", "Override default git revision for qpk backend:metal shorthand");
    const test_release_key = b.option(
        []const u8,
        "test-release-key",
        "Public key 'ssh-ed25519 <key>' that qpk trusts for quicksilver-ai/* instead of its release-keys.pub (test builds only)",
    ) orelse "";
    const has_quickpack = hasLocalFile(b, "packages/quickpack/build.zig.zon");
    const qpk_dep_opt = if (has_quickpack)
        (if (host_rev_opt) |hr|
            b.lazyDependency("quickpack", .{
                .target = target,
                .optimize = optimize,
                .@"host-rev" = hr,
                .@"test-release-key" = test_release_key,
            })
        else
            b.lazyDependency("quickpack", .{
                .target = target,
                .optimize = optimize,
                .@"test-release-key" = test_release_key,
            }))
    else
        null;
    if (has_quickpack and qpk_dep_opt == null) return;

    // Export single-owner flattened `qs_kernel.h` (via shared `nonfinite_splice.flattenComptime`)
    // for downstream fusion generators (`turbonax`, `qwen4`) via `qs_dep.namedLazyPath("qs_kernel_h")`
    // and for AOT scripts via `zig build qs-kernel-h`.
    const qs_kernel_h_flat: []const u8 = nonfinite_splice.flattenComptime(
        @embedFile("packages/groups/common/include/qs_kernel.h"),
        @embedFile("packages/qs_nonfinite/qs_nonfinite.h"),
    );
    const qs_kernel_h_wf = b.addWriteFiles();
    const qs_kernel_h_lp = qs_kernel_h_wf.add("qs_kernel.h", qs_kernel_h_flat);
    b.addNamedLazyPath("qs_kernel_h", qs_kernel_h_lp);
    const install_qs_kernel_h = b.addInstallFile(qs_kernel_h_lp, "include/qs_kernel.h");
    b.step("qs-kernel-h", "Install the single-owner flattened qs_kernel.h artifact to zig-out/include/qs_kernel.h").dependOn(&install_qs_kernel_h.step);

    // Single-owner build-time kernel-unit catalog & Stock MLX include flattener (#1424).
    const kernel_units_gen = addKernelUnitsGen(b);
    const gen_units_dir = kernel_units_gen.out_dir;

    // Host bootstrap instance (precompile = false, fusion_metal_units = null, use_noop_aot_hook = true)
    // builds `qs-fusion-gen` first so generated fusion Metal units flow directly into the single `metal_units` table (#851).
    const core_host = quicksilverModules(b, .{
        .target = b.graph.host,
        .optimize = optimize,
        .test_probes = false,
        .precompile = false,
        .kernel_units_gen = kernel_units_gen,
        .use_noop_aot_hook = true,
    });
    const qs_host_types_mod = core_host.root;
    const qf_host_mod = core_host.quickformats;
    const qsgate_host_mod = core_host.qsgate;
    const kg_hdr_host_mod = core_host.quickgroup_common_header;

    const kg_fusion_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/fusion/src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_host_types_mod },
            .{ .name = "quickformats", .module = qf_host_mod },
            .{ .name = "qsgate", .module = qsgate_host_mod },
            .{ .name = "quickgroup_common_header", .module = kg_hdr_host_mod },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = core_host.quickgroup_fusion_standalone_msl },
        },
    });
    const kg_nax_int8_graphs_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax_int8/src/graphs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });
    const kg_nax_bf16_graphs_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax_bf16/src/graphs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });
    const kg_nax_graphs_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax/src/graphs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });
    const kg_ops_graphs_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/ops/src/graphs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });
    const kg_llm_graphs_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/llm/src/graphs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });
    const kg_elem_graphs_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/elem/src/graphs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });

    const kg_fusion_gen_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/fusion_gen_main.zig"),
        .target = b.graph.host,
        .optimize = .debug, // it runs for seconds, once: in release mode the compile takes longer than it saves
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_hdr_host_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
            .{ .name = "nax_int8_graphs", .module = kg_nax_int8_graphs_host_mod },
            .{ .name = "nax_bf16_graphs", .module = kg_nax_bf16_graphs_host_mod },
            .{ .name = "nax_graphs", .module = kg_nax_graphs_host_mod },
            .{ .name = "ops_graphs", .module = kg_ops_graphs_host_mod },
            .{ .name = "quickgroup_ops", .module = core_host.quickgroup_ops },
            .{ .name = "llm_graphs", .module = kg_llm_graphs_host_mod },
            .{ .name = "elem_graphs", .module = kg_elem_graphs_host_mod },
            .{ .name = "qsgate", .module = qsgate_host_mod },
        },
    });
    kg_fusion_gen_mod.addAnonymousImport("mlx_compiled_prelude", .{
        .root_source_file = kernel_units_gen.out_dir.path(b, "compiled_jit_preamble.metal"),
    });
    inline for (MLX_PRELUDES) |pre| {
        kg_fusion_gen_mod.addAnonymousImport(pre.name, .{
            .root_source_file = kernel_units_gen.out_dir.path(b, pre.name ++ ".metal"),
        });
    }
    const kg_fusion_gen = b.addExecutable(.{
        .name = "qs-fusion-gen",
        .root_module = kg_fusion_gen_mod,
    });
    const export_mlx_abi = b.option(bool, "export-mlx-abi", "Export drop-in mlx_* C ABI symbols alongside qs_ext_* (default false)") orelse false;
    const strip_lib = b.option(bool, "strip", "Strip debug symbols from libquicksilver (default unset)");

    // Production subset manifest assembled directly from each runtime owner's zero-import
    // `*_kernels.zig` file (zero copied lists in build.zig). Plain builds emit only the 32
    // core runtime kernels; `-Dexport-mlx-abi=true` adds the declared `mlx_*` fusion subset.
    const prod_only_list_lp = blk: {
        var list_buf: std.ArrayList(u8) = .empty;
        for (ops_kernels.USED_KERNELS) |k| {
            list_buf.appendSlice(b.allocator, k) catch @panic("OOM");
            list_buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (mlx_nax_qmm_kernels.USED_KERNELS) |k| {
            list_buf.appendSlice(b.allocator, k) catch @panic("OOM");
            list_buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (llm_linear_kernels.USED_KERNELS) |k| {
            list_buf.appendSlice(b.allocator, k) catch @panic("OOM");
            list_buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (ext_llm_kernels.USED_KERNELS) |k| {
            list_buf.appendSlice(b.allocator, k) catch @panic("OOM");
            list_buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        for (kv_kernels.USED_KERNELS) |k| {
            list_buf.appendSlice(b.allocator, k) catch @panic("OOM");
            list_buf.append(b.allocator, '\n') catch @panic("OOM");
        }
        if (export_mlx_abi) {
            for (compiled_kernels.USED_KERNELS) |k| {
                list_buf.appendSlice(b.allocator, k) catch @panic("OOM");
                list_buf.append(b.allocator, '\n') catch @panic("OOM");
            }
        }
        const wf = b.addWriteFiles();
        break :blk wf.add("prod_used_kernels.txt", list_buf.items);
    };

    const run_gen_dev_prod = b.addRunArtifact(kg_fusion_gen);
    run_gen_dev_prod.addArg("--device-msl");
    const gen_dev_prod_dir = run_gen_dev_prod.addOutputDirectoryArg("fusion_device_prod");
    run_gen_dev_prod.addArg("--backend");
    run_gen_dev_prod.addArg("metal");
    run_gen_dev_prod.addArg("--only-file");
    run_gen_dev_prod.addFileArg(prod_only_list_lp);
    inline for (KERNEL_GROUPS) |kg| {
        inline for (kg.units) |unit| {
            run_gen_dev_prod.addFileArg(b.path("packages/groups/" ++ kg.name ++ "/kernels/" ++ unit));
        }
    }
    const fusion_metal_units_prod_lp = gen_dev_prod_dir.path(b, "fusion_metal_units.zig");

    const run_gen_dev = b.addRunArtifact(kg_fusion_gen);
    run_gen_dev.addArg("--device-msl");
    const gen_dev_dir = run_gen_dev.addOutputDirectoryArg("fusion_device");
    inline for (KERNEL_GROUPS) |kg| {
        inline for (kg.units) |unit| {
            run_gen_dev.addFileArg(b.path("packages/groups/" ++ kg.name ++ "/kernels/" ++ unit));
        }
    }
    const fusion_metal_units_lp = gen_dev_dir.path(b, "fusion_metal_units.zig");

    // Single owner for R0 (`quicksilver` and all its shared leaves):
    // - `core` (test_probes = false): exported public modules, `libquicksilver`, `qquant`, dynamic backends.
    //   Receives ONLY the declared production subset (`fusion_metal_units_prod_lp`).
    // - `qs_test_mod` (test_probes = true regardless of optimize): every test/gpu-test artifact in this repo
    //   receives the full test graph set (`fusion_metal_units_lp`) lazily when test steps are built.
    const core = quicksilverModules(b, .{
        .target = target,
        .optimize = optimize,
        .test_probes = false,
        .build_test_root = true,
        .build_qs_aot = true,
        .precompile = precompile_metal,
        .kernel_units_gen = kernel_units_gen,
        .fusion_metal_units = fusion_metal_units_prod_lp,
        .test_fusion_metal_units = fusion_metal_units_lp,
        .include_mlx_fusions = export_mlx_abi,
        .verify_readonly_inputs = verify_readonly_inputs,
        .export_modules = true,
    });
    const qs_test_mod = core.test_root;

    const fsopen_mod = core.fsopen;
    const qsyaml_mod = core.qsyaml;
    const qdev_dep = core.quickdevice_dep;
    const cabi_error_mod = core.cabi_error;
    const op_contract_mod = core.op_contract;
    const qsenv_mod = core.qsenv;
    const qsgate_mod = core.qsgate;
    const qf_mod = core.quickformats;
    const devmatch_mod = core.devmatch;
    const kg_common_hdr_mod = core.quickgroup_common_header;
    const kg_elem_mod = core.quickgroup_elem;
    const kg_llm_mod = core.quickgroup_llm;
    const kg_ops_mod = core.quickgroup_ops;
    const kg_nax_mod = core.quickgroup_nax;
    const qs_mod = core.root;
    const qslifecycle_mod = core.qslifecycle;
    const lifecycle_handle_mod = core.lifecycle_handle;

    // Companion package modules exported from root.
    _ = b.addModule("quickdraft", .{
        .root_source_file = b.path("packages/quickdraft/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    const qd_test_pkg_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdraft/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    _ = b.addModule("quickbatch", .{
        .root_source_file = b.path("packages/quickbatch/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "quickplan", .module = core.quickplan },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    const qb_test_pkg_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickbatch/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "quickplan", .module = core.quickplan },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    const qw_mod = b.addModule("quickweights", quickweightsOptions(b, core, qs_mod, target, optimize, null));
    const qw_test_pkg_mod = b.createModule(quickweightsOptions(b, core, qs_test_mod, target, optimize, null));
    const ops_host_mod = b.addModule("quickgroup_ops_host", opsHostOptions(b, core, qs_mod, target, optimize, null));
    const ops_host_test_mod = b.createModule(opsHostOptions(b, core, qs_test_mod, target, optimize, null));
    const llm_host_mod = b.addModule("quickgroup_llm_host", llmHostOptions(b, core, qs_mod, ops_host_mod, target, optimize, null));
    const llm_host_test_mod = b.createModule(llmHostOptions(b, core, qs_test_mod, ops_host_test_mod, target, optimize, null));
    const qllm_mod = b.addModule("quickllm", quickllmOptions(b, core, qs_mod, ops_host_mod, llm_host_mod, target, optimize, null));
    const qllm_test_pkg_mod = b.createModule(quickllmOptions(b, core, qs_test_mod, ops_host_test_mod, llm_host_test_mod, target, optimize, null));
    const qmlx_mod = b.addModule("quickmlx", quickmlxOptions(b, core, qs_mod, ops_host_mod, target, optimize, null));
    const qmlx_test_pkg_mod = b.createModule(quickmlxOptions(b, core, qs_test_mod, ops_host_test_mod, target, optimize, null));
    const qq_mod = b.addModule("quickquant", .{
        .root_source_file = b.path("packages/quickquant/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "quickweights", .module = qw_mod },
        },
    });
    const qq_test_pkg_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickquant/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "quickweights", .module = qw_test_pkg_mod },
        },
    });
    const qst_serve_mod = b.addModule("quickstream", .{
        .root_source_file = b.path("packages/quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const qst_test_pkg_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const qe_mod = b.addModule("quickengine", .{
        .root_source_file = b.path("packages/quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = core.plugin_boundary },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "qsyaml", .module = core.qsyaml },
            .{ .name = "quickplan", .module = core.quickplan },
            .{ .name = "quickcache", .module = core.quickcache },
        },
    });
    const qw_host_mod = b.createModule(quickweightsOptions(b, core_host, core_host.root, b.graph.host, optimize, null));
    const quicktok_mlx_serve_dir = b.option(
        []const u8,
        "quicktok-mlx-serve-dir",
        "Path to materialized mlx_serve_text adapter directory for packages/quicktok",
    ) orelse ".quickpack/quicktok/.quickpack/libs/mlx_serve_text";
    var mlx_serve_text_err_msg: []const u8 = quicktok_build.MISSING_ADAPTER_MSG;
    const mlx_serve_text_mod_opt = quicktok_build.createMlxServeTextModule(
        b,
        quicktok_mlx_serve_dir,
        "packages/quicktok/quickpack.lock",
        target,
        optimize,
        false,
        &mlx_serve_text_err_msg,
    );
    const mlx_serve_text_tsan_mod_opt: ?*std.Build.Module = if (mlx_serve_text_mod_opt != null)
        quicktok_build.createMlxServeTextModule(
            b,
            quicktok_mlx_serve_dir,
            "packages/quicktok/quickpack.lock",
            target,
            optimize,
            true,
            null,
        )
    else
        null;

    const quicktok_mod_opt: ?*std.Build.Module = if (mlx_serve_text_mod_opt) |mst_mod|
        b.addModule("quicktok", .{
            .root_source_file = b.path("packages/quicktok/src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "fsopen", .module = fsopen_mod },
                .{ .name = "qsyaml", .module = core.qsyaml },
                .{ .name = "quickformats", .module = core.quickformats },
                .{ .name = "mlx_serve_text", .module = mst_mod },
                .{ .name = "qsgate", .module = core.qsgate },
            },
        })
    else
        null;
    const quickterm_mod = b.modules.get("quickterm").?;
    const qdev_mod = core.quickdevice;
    const builtin_recipes_mod = addBuiltinRecipesModule(b, target, optimize);
    const qpk_lookup_mod_opt: ?*std.Build.Module = if (qpk_dep_opt) |qpk_dep| qpk_dep.module("quickpack_lookup") else null;

    const qsrv_step = b.step("qsrv", "Build and install the qsrv (quickserve) OpenAI-compatible HTTP server binary");
    const quickserve_step = b.step("quickserve", "Build and install the qsrv (quickserve) OpenAI-compatible HTTP server binary");

    var qsrv_exe_opt: ?*std.Build.Step.Compile = null;
    const has_quickserve = hasLocalFile(b, "packages/quickserve/quickpack.yaml");
    const qsrv_build_opts_mod_opt: ?*std.Build.Module = if (has_quickserve) blk_opts: {
        const gen = b.addSystemCommand(&.{ "/bin/sh", "-c", quickdevice_build.RESOLVE_GIT_REV_SH, "resolve-git-rev.sh", "qsrv" });
        gen.setName("qsrv-build-opts");
        gen.has_side_effects = true;
        gen.addDirectoryArg(b.path("packages/quickserve"));
        const out_file = gen.addOutputFileArg("qsrv_build_opts.zig");
        gen.addFileArg(b.path("packages/quickserve/quickpack.yaml"));
        if (b.option([]const u8, "qsrv-commit", "Override git commit recorded in `qsrv --version`")) |explicit| {
            gen.addArg(explicit);
        }
        break :blk_opts b.createModule(.{
            .root_source_file = out_file,
            .target = target,
            .optimize = optimize,
        });
    } else null;
    const quickserve_mod_opt: ?*std.Build.Module = if (has_quickserve and qsrv_build_opts_mod_opt != null and qpk_lookup_mod_opt != null and quicktok_mod_opt != null) blk: {
        const qpl_mod = qpk_lookup_mod_opt.?;
        const quicktok_mod = quicktok_mod_opt.?;
        const qsrv_build_opts_mod = qsrv_build_opts_mod_opt.?;
        const m = b.addModule("quickserve", .{
            .root_source_file = b.path("packages/quickserve/src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "fsopen", .module = fsopen_mod },
                .{ .name = "plugin_boundary", .module = core.plugin_boundary },
                .{ .name = "qsyaml", .module = core.qsyaml },
                .{ .name = "qsenv", .module = core.qsenv },
                .{ .name = "qsgate", .module = core.qsgate },
                .{ .name = "quickengine", .module = qe_mod },
                .{ .name = "quickstream", .module = qst_serve_mod },
                .{ .name = "quicktok", .module = quicktok_mod },
                .{ .name = "quickdevice", .module = qdev_mod },
                .{ .name = "quickpack_lookup", .module = qpl_mod },
                .{ .name = "quickterm", .module = quickterm_mod },
                .{ .name = "builtin_recipes", .module = builtin_recipes_mod },
            },
        });
        const exe_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickserve/src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quickserve", .module = m },
                .{ .name = "quickengine", .module = qe_mod },
                .{ .name = "quickstream", .module = qst_serve_mod },
                .{ .name = "quicktok", .module = quicktok_mod },
                .{ .name = "quickdevice", .module = qdev_mod },
                .{ .name = "quickpack_lookup", .module = qpl_mod },
                .{ .name = "quickpack_program", .module = qpk_dep_opt.?.module("quickpack_program") },
                .{ .name = "quickterm", .module = quickterm_mod },
                .{ .name = "qsenv", .module = core.qsenv },
                .{ .name = "qsrv_build_opts", .module = qsrv_build_opts_mod },
            },
        });
        const exe = b.addExecutable(.{
            .name = "qsrv",
            .root_module = exe_mod,
        });
        qsrv_exe_opt = exe;
        const install_qsrv = b.addInstallArtifact(exe, .{});
        qsrv_step.dependOn(&install_qsrv.step);
        quickserve_step.dependOn(&install_qsrv.step);
        break :blk m;
    } else blk: {
        if (quicktok_mod_opt == null) {
            const fail = b.addFail(mlx_serve_text_err_msg);
            qsrv_step.dependOn(&fail.step);
            quickserve_step.dependOn(&fail.step);
        }
        break :blk null;
    };

    // Headless CPU unit tests (never call MTLCreateSystemDefaultDevice).
    // `test` is the exact disjoint union of `test-portable` (strictly zero macOS/Metal branches
    // in either the tests or transitive code under them) and `test-macos` (everything else).
    const test_all_step = b.step("test", "Run headless CPU unit tests for core and packages");
    const test_portable_step = b.step("test-portable", "Run strictly OS/backend-independent headless CPU unit tests (zero macOS/Metal branches)");
    const test_step = b.step("test-macos", "Run macOS/Metal-capable and core headless CPU unit tests (complement of test-portable)");
    test_all_step.dependOn(test_portable_step);
    test_all_step.dependOn(test_step);
    const cpu_test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "backend_plugin_export", .module = core.backend_plugin_export_test },
        },
    });
    const mem_diag_probe_exe = b.addExecutable(.{
        .name = "qs-mem-diag-exit-probe",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/mem_diag_exit_probe.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
        }),
    });
    const mem_diag_probe_opts = b.addOptions();
    mem_diag_probe_opts.addOptionPath("probe_exe_path", mem_diag_probe_exe.getEmittedBin());
    cpu_test_mod.addOptions("mem_diag_probe_opts", mem_diag_probe_opts);
    cpu_test_mod.addAnonymousImport("quicksilver_backend.h", .{ .root_source_file = b.path("include/quicksilver_backend.h") });
    cpu_test_mod.addAnonymousImport("quicksilver_ext.h", .{ .root_source_file = b.path("include/quicksilver_ext.h") });
    cpu_test_mod.addAnonymousImport("env_docs.md", .{ .root_source_file = b.path("docs/ENVIRONMENT.md") });
    const filters: []const []const u8 = b.option([]const []const u8, "qs-filter", "Filter Quicksilver CPU or GPU tests (repeatable)") orelse &.{};
    const cpu_tests = addQsTest(b, "quicksilver-test", cpu_test_mod, filters);
    const run_cpu = b.addRunArtifact(cpu_tests);
    run_cpu.has_side_effects = true;
    test_step.dependOn(&run_cpu.step);

    const lifecycle_handle_tests = addQsTest(b, "lifecycle-handle-unit-test", lifecycle_handle_mod, filters);
    const run_lifecycle_handle = b.addRunArtifact(lifecycle_handle_tests);
    test_step.dependOn(&run_lifecycle_handle.step);

    const qslifecycle_tests = addQsTest(b, "qslifecycle-unit-test", qslifecycle_mod, filters);
    const run_qslifecycle = b.addRunArtifact(qslifecycle_tests);
    test_portable_step.dependOn(&run_qslifecycle.step);
    b.step("qslifecycle-test", "Run qslifecycle (Handle, SlotTable, Issuer, KillableRef) unit tests").dependOn(&run_qslifecycle.step);

    const quickcache_suite_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickcache/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
        },
    });
    const quickcache_tests = addQsTest(b, "quickcache-test", quickcache_suite_mod, filters);
    const run_quickcache = b.addRunArtifact(quickcache_tests);
    test_portable_step.dependOn(&run_quickcache.step);
    b.step("quickcache-test", "Run quickcache (Ledger, RecurrentStateSlot, restorePoint) unit tests").dependOn(&run_quickcache.step);

    const quickplan_suite_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickplan/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickplan", .module = core.quickplan }},
    });
    const run_quickplan = b.addRunArtifact(addQsTest(b, "quickplan-test", quickplan_suite_mod, filters));
    test_portable_step.dependOn(&run_quickplan.step);
    b.step("quickplan-test", "Run the unit tests of quickplan").dependOn(&run_quickplan.step);

    const op_contract_unit_tests = addQsTest(b, "op-contract-unit-test", core.op_contract_internal, filters);
    const run_op_contract_unit = b.addRunArtifact(op_contract_unit_tests);
    test_portable_step.dependOn(&run_op_contract_unit.step);

    const op_contract_public_tests = addQsTest(b, "op-contract-public-test", op_contract_mod, filters);
    const run_op_contract_public = b.addRunArtifact(op_contract_public_tests);
    test_portable_step.dependOn(&run_op_contract_public.step);

    const math_mode_unit_tests = addQsTest(b, "math-mode-unit-test", core.math_mode, filters);
    const run_math_mode_unit = b.addRunArtifact(math_mode_unit_tests);
    test_step.dependOn(&run_math_mode_unit.step);

    const core_unit_tests = addQsTest(b, "quicksilver-core-unit-test", qs_test_mod, filters);
    const run_core_unit = b.addRunArtifact(core_unit_tests);
    run_core_unit.has_side_effects = true;
    test_step.dependOn(&run_core_unit.step);

    // Core-only no-op hook proof (#1644 PR 12): compiles and tests `src/root.zig` with
    // `src/aot_hook_noop.zig` and zero kernel/catalog package imports.
    const core_noop_unit_tests = addQsTest(b, "quicksilver-core-noop-unit-test", core_host.root, filters);
    const run_core_noop_unit = b.addRunArtifact(core_noop_unit_tests);
    run_core_noop_unit.has_side_effects = true;
    test_step.dependOn(&run_core_noop_unit.step);
    b.step("core-noop-test", "Run core quicksilver unit tests with aot_hook_noop and zero catalog packages").dependOn(&run_core_noop_unit.step);

    // Precompiled catalog package tests + red-first comptime mis-wire check (#1644 PR 12).
    const kg_catalog_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickgroup-catalog/test/catalog_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "precompiled_metallibs", .module = core.test_precompiled_metallibs },
            .{ .name = "quickgroup_fusion_msl", .module = core.test_quickgroup_fusion_msl },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = core.quickgroup_fusion_standalone_msl },
        },
    });
    const run_kg_catalog = b.addRunArtifact(addQsTest(b, "quickgroup-catalog-test", kg_catalog_test_mod, filters));
    run_kg_catalog.has_side_effects = true;
    const aot_hook_neg = addAotHookNegChecks(b, core, core_host, target, optimize);
    const kg_catalog_step = b.step("quickgroup-catalog-test", "Run quickgroup-catalog unit tests and comptime single-instance aot_hook checks");
    kg_catalog_step.dependOn(&run_kg_catalog.step);
    kg_catalog_step.dependOn(aot_hook_neg.step);
    test_step.dependOn(kg_catalog_step);

    const op_contract_test_mod = b.createModule(.{
        .root_source_file = b.path("src/op_contract_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "op_contract", .module = op_contract_mod },
        },
    });
    const op_contract_tests =addQsTest(b, "op-contract-test", op_contract_test_mod, filters);
    const run_op_contract = b.addRunArtifact(op_contract_tests);
    run_op_contract.has_side_effects = true;
    test_step.dependOn(&run_op_contract.step);

    const op_contract_neg_step = addOpContractNegChecks(b, core_host, optimize);
    test_step.dependOn(op_contract_neg_step);

    const op_contract_step = b.step("op-contract-test", "Run op_contract unit tests, comptime-refusal checks, and counting-mock op contract table tests");
    op_contract_step.dependOn(&run_op_contract_unit.step);
    op_contract_step.dependOn(&run_op_contract_public.step);
    op_contract_step.dependOn(&run_op_contract.step);
    op_contract_step.dependOn(op_contract_neg_step);

    const qw_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickweights/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickweights", .module = qw_mod },
            .{ .name = "quicksilver", .module = core.root },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    const qw_tests = addQsTest(b, "quickweights-test", qw_test_mod, filters);
    const run_qw = b.addRunArtifact(qw_tests);
    test_step.dependOn(&run_qw.step);
    // The tests inside the package files (the Safetensors loader).
    const run_qw_unit = b.addRunArtifact(addQsTest(b, "quickweights-unit-test", qw_test_pkg_mod, filters));
    test_step.dependOn(&run_qw_unit.step);
    const qw_core_tests = addQsTest(b, "quickweights-core-test", b.createModule(.{
        .root_source_file = b.path("packages/quickweights/test/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickweights", .module = qw_test_pkg_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    }), filters);
    const run_qw_core = b.addRunArtifact(qw_core_tests);
    run_qw_core.has_side_effects = true;
    test_step.dependOn(&run_qw_core.step);
    const qw_neg_step = addQuickweightsNegChecks(b, qw_host_mod, optimize);
    test_step.dependOn(qw_neg_step);
    const qw_step = b.step("quickweights-test", "Run quickweights typed layout, SafeTensors transform, BufferPlan, and compile-fail tests");
    qw_step.dependOn(&run_qw.step);
    qw_step.dependOn(&run_qw_unit.step);
    qw_step.dependOn(&run_qw_core.step);
    qw_step.dependOn(qw_neg_step);

    const qllm_suite_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickllm/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickllm", .module = qllm_test_pkg_mod },
            .{ .name = "quickgroup_llm_host", .module = llm_host_test_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_test_mod },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
        },
    });
    const run_qllm = b.addRunArtifact(addQsTest(b, "quickllm-test", qllm_suite_mod, filters));
    test_step.dependOn(&run_qllm.step);
    b.step("quickllm-test", "Run quickllm (Step, preflight, fusion, KvPool) headless CPU unit tests").dependOn(&run_qllm.step);

    // The tests inside the package files.
    const qmlx_unit_tests = addQsTest(b, "quickmlx-unit-test", qmlx_test_pkg_mod, filters);
    const run_qmlx = b.addRunArtifact(qmlx_unit_tests);
    run_qmlx.has_side_effects = true;
    test_step.dependOn(&run_qmlx.step);
    // The tests of the `mlx_*` API and of the MLX layer on top of the core.
    const qmlx_suite_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/test/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "quickgroup_llm_host", .module = llm_host_test_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "backend_plugin_export", .module = core.backend_plugin_export_test },
        },
    });
    const qmlx_suite_tests = addQsTest(b, "quickmlx-test", qmlx_suite_mod, filters);
    const run_qmlx_suite = b.addRunArtifact(qmlx_suite_tests);
    run_qmlx_suite.has_side_effects = true;
    test_step.dependOn(&run_qmlx_suite.step);
    const qmlx_step = b.step("quickmlx-test", "Run quickmlx (host ops, mx.compile, stock kernel routes, custom kernels, mlx_* API) headless CPU unit tests");
    qmlx_step.dependOn(&run_qmlx.step);
    qmlx_step.dependOn(&run_qmlx_suite.step);

    const objc_no_env_step = b.step("objc-no-env-neg-check", "Verify Objective-C poison header refuses direct env reads under shared OBJC_FLAGS");
    if (b.graph.host.result.os.tag == .macos) {
        const objc_no_env_exe = b.addExecutable(.{
            .name = "objc-no-env-neg-check",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/objc_no_env_neg_check.zig"),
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
        // Compile negative Objective-C fixtures with the exact flags returned by `quicksilverModules`
        // so dropping `-include qs_no_env.h` from the owner fails this gate immediately.
        run_objc_no_env.addArgs(if (target.result.os.tag == .macos)
            core.qs_metal_objc_flags
        else
            core_host.qs_metal_objc_flags);
        test_step.dependOn(&run_objc_no_env.step);
        objc_no_env_step.dependOn(&run_objc_no_env.step);
    }

    // Host-independent Objective-C source guard complementing qs_no_observe.h (N3):
    // catches string-based ObjC dispatch and @available(macOS 26+) in any .m outside qd_observe.m.
    {
        const grep_mod = b.createModule(.{
            .root_source_file = b.path("tools/objc_observe_grep_check.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "fsopen", .module = core_host.fsopen },
                .{ .name = "repo_roots", .module = repo_roots_mod },
            },
        });
        const grep_tests = addQsTest(b, "objc-observe-grep-check", grep_mod, filters);
        const run_grep = b.addRunArtifact(grep_tests);
        run_grep.setCwd(b.path("."));
        run_grep.has_side_effects = true;
        test_step.dependOn(&run_grep.step);
        objc_no_env_step.dependOn(&run_grep.step);
    }

    // `zigcheck` reads sources only, so CI runs it on Linux; `test-macos` keeps the build-graph audit of the macOS graph.
    const zc_handles = addZigCheckHandles(b, test_all_step, optimize, core.test_metal_units_host.?, core_host.qsenv, core_host.qsgate, filters);
    const zc_step = zc_handles.step;

    const slice_a_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/test/slice_a_epoch_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
        },
    });
    const slice_a_tests = addQsTest(b, "slice-a-epoch-test", slice_a_test_mod, filters);
    const run_slice_a = b.addRunArtifact(slice_a_tests);
    test_step.dependOn(&run_slice_a.step);
    b.step("slice-a-epoch-test", "Run Area 4 Slice A open-slot, wait-table, and completion-handler unit tests").dependOn(&run_slice_a.step);

    const fake_backend_mod = b.createModule(.{
        .root_source_file = b.path("packages/qs_test_support/src/fake_backend.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
        },
    });
    const residency_hold_mod = b.createModule(.{
        .root_source_file = b.path("src/residency_hold_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "fake_backend", .module = fake_backend_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
        },
    });
    const residency_hold_tests = addQsTest(b, "residency-hold-test", residency_hold_mod, filters);
    const run_residency_hold = b.addRunArtifact(residency_hold_tests);
    const llm_residency_hold_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickllm/src/residency_hold_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickllm", .module = qllm_mod },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "quickweights", .module = qw_mod },
            .{ .name = "fake_backend", .module = fake_backend_mod },
        },
    });
    const run_llm_residency_hold = b.addRunArtifact(addQsTest(b, "llm-residency-hold-test", llm_residency_hold_mod, filters));
    const mlx_residency_hold_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/test/residency_hold_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "fake_backend", .module = fake_backend_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
        },
    });
    const run_mlx_residency_hold = b.addRunArtifact(addQsTest(b, "mlx-residency-hold-test", mlx_residency_hold_mod, filters));
    const residency_hold_step = b.step("residency-hold-test", "Run residency hold-list, reuse-gate, and completion-handler unit tests");
    residency_hold_step.dependOn(&run_residency_hold.step);
    residency_hold_step.dependOn(&run_llm_residency_hold.step);
    residency_hold_step.dependOn(&run_mlx_residency_hold.step);
    test_step.dependOn(residency_hold_step);

    const qs_test_step = b.step("qs-test", "Run Quicksilver headless tests");

    // The grouping rules of `mx.compile` against MLX's own passes, which run on a stand-in for its array class.
    // It compares 70,000 random graphs. Debug takes minutes for that, so the test and the rules it tests use ReleaseSafe, which keeps
    // every safety check.
    const compile_groups_optimize: std.builtin.OptimizeMode = if (optimize == .debug) .safe else optimize;
    const core_compile_groups = quicksilverModules(b, .{
        .target = target,
        .optimize = compile_groups_optimize,
        .test_probes = false,
        .precompile = false,
        .kernel_units_gen = kernel_units_gen,
        .fusion_metal_units = fusion_metal_units_lp,
        .verify_readonly_inputs = verify_readonly_inputs,
    });
    const ops_host_compile_groups_mod = b.createModule(opsHostOptions(b, core_compile_groups, core_compile_groups.root, target, compile_groups_optimize, null));
    const compile_groups_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/src/compile_groups_test.zig"),
        .target = target,
        .optimize = compile_groups_optimize,
        .link_libc = true,
        .link_libcpp = true,
        .imports = &.{.{ .name = "quickmlx", .module = b.createModule(quickmlxOptions(b, core_compile_groups, core_compile_groups.root, ops_host_compile_groups_mod, target, compile_groups_optimize, null)) }},
    });
    compile_groups_mod.addIncludePath(b.path("packages/quickmlx/src/compile_oracle"));
    compile_groups_mod.addIncludePath(b.path("packages/mlx_stock_metal"));
    for ([_][]const u8{
        "packages/quickmlx/src/compile_oracle/oracle.cpp",
        "packages/mlx_stock_metal/mlx/compile/trace.cpp",
        "packages/mlx_stock_metal/mlx/compile/simplify.cpp",
        "packages/mlx_stock_metal/mlx/compile/fuse.cpp",
    }) |file| compile_groups_mod.addCSourceFile(.{ .file = b.path(file), .flags = &.{"-std=c++20"} });
    const run_compile_groups = b.addRunArtifact(addQsTest(b, "mlx-compile-groups-test", compile_groups_mod, filters));
    b.step("mlx-compile-groups-test", "Compare the grouping rules of mx.compile with MLX's own passes").dependOn(&run_compile_groups.step);
    qs_test_step.dependOn(&run_compile_groups.step);
    const mlx_compile_neg_step = addMlxCompileNegChecks(b, qmlx_mod, target, optimize);
    qs_test_step.dependOn(mlx_compile_neg_step);
    test_step.dependOn(mlx_compile_neg_step);
    test_step.dependOn(&run_compile_groups.step);
    qs_test_step.dependOn(&run_cpu.step);
    qs_test_step.dependOn(&run_core_unit.step);
    qs_test_step.dependOn(&run_core_noop_unit.step);
    qs_test_step.dependOn(kg_catalog_step);
    qs_test_step.dependOn(&run_lifecycle_handle.step);
    qs_test_step.dependOn(&run_qslifecycle.step);
    qs_test_step.dependOn(&run_quickcache.step);
    qs_test_step.dependOn(&run_op_contract_unit.step);
    qs_test_step.dependOn(&run_op_contract.step);
    qs_test_step.dependOn(op_contract_neg_step);
    qs_test_step.dependOn(&run_qw.step);
    qs_test_step.dependOn(&run_qw_unit.step);
    qs_test_step.dependOn(&run_qw_core.step);
    qs_test_step.dependOn(qw_neg_step);
    qs_test_step.dependOn(&run_qllm.step);
    qs_test_step.dependOn(&run_qmlx.step);
    qs_test_step.dependOn(&run_qmlx_suite.step);
    qs_test_step.dependOn(&run_slice_a.step);
    qs_test_step.dependOn(residency_hold_step);
    qs_test_step.dependOn(zc_step);

    const registry_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickweights/test/registry_lifecycle_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickweights", .module = qw_test_pkg_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "backend_plugin_export", .module = core.backend_plugin_export_test },
        },
    });
    const registry_tests = addQsTest(b, "registry-lifecycle-test", registry_test_mod, filters);
    const run_registry = b.addRunArtifact(registry_tests);
    run_registry.has_side_effects = true;
    test_step.dependOn(&run_registry.step);
    b.step("registry-test", "Run Registry lifecycle & backend write-once tests").dependOn(&run_registry.step);

    // Focused headless verification under `-Dverify-readonly-inputs=true` (#1066, #1427):
    // wired automatically at the end of `build()` by walking the `test` dependency graph and
    // selecting EVERY step whose transitive build/module graph imports `quicksilver` / `qs_image_opts`
    // (no hand-picked list; fails closed if invoked without the flag).
    const verify_ro_headless_step = b.step(
        "verify-readonly-headless-test",
        "Run every headless test step importing quicksilver under -Dverify-readonly-inputs=true (fails closed unless flag is enabled)",
    );
    if (!verify_readonly_inputs) {
        verify_ro_headless_step.dependOn(&b.addFail("verify-readonly-headless-test requires -Dverify-readonly-inputs=true").step);
    }

    const core_tsan = quicksilverModules(b, .{
        .target = target,
        .optimize = optimize,
        .sanitize_thread = true,
        .test_probes = true,
        .precompile = false,
        .kernel_units_gen = kernel_units_gen,
        .fusion_metal_units = fusion_metal_units_lp,
        .verify_readonly_inputs = verify_readonly_inputs,
    });
    const qs_tsan_mod = core_tsan.root;
    const qw_tsan_mod = b.createModule(quickweightsOptions(b, core_tsan, qs_tsan_mod, target, optimize, true));
    const ops_host_tsan_mod = b.createModule(opsHostOptions(b, core_tsan, qs_tsan_mod, target, optimize, true));
    const qmlx_tsan_mod = b.createModule(quickmlxOptions(b, core_tsan, qs_tsan_mod, ops_host_tsan_mod, target, optimize, true));
    const registry_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickweights/test/registry_lifecycle_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_tsan_mod },
            .{ .name = "quickweights", .module = qw_tsan_mod },
            .{ .name = "raw_encoder_vtable", .module = core_tsan.raw_encoder_vtable },
            .{ .name = "backend_plugin_export", .module = core_tsan.backend_plugin_export },
        },
    });
    const registry_tsan_tests = addQsTest(b, "registry-lifecycle-tsan-test", registry_tsan_mod, filters);
    const run_registry_tsan = b.addRunArtifact(registry_tsan_tests);
    run_registry_tsan.has_side_effects = true;
    b.step("registry-tsan-test", "Run Registry lifecycle tests under ThreadSanitizer").dependOn(&run_registry_tsan.step);

    const run_core_tsan = b.addRunArtifact(addQsTest(b, "quicksilver-core-tsan-test", qs_tsan_mod, filters));
    run_core_tsan.has_side_effects = true;
    b.step("core-tsan-test", "Run core quicksilver unit tests (backends included) under ThreadSanitizer").dependOn(&run_core_tsan.step);

    const slice_a_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/test/slice_a_epoch_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_tsan_mod },
            .{ .name = "quickmlx", .module = qmlx_tsan_mod },
            .{ .name = "raw_encoder_vtable", .module = core_tsan.raw_encoder_vtable },
        },
    });
    const slice_a_tsan_tests = addQsTest(b, "slice-a-epoch-tsan-test", slice_a_tsan_mod, filters);
    const run_slice_a_tsan = b.addRunArtifact(slice_a_tsan_tests);
    run_slice_a_tsan.has_side_effects = true;
    b.step("slice-a-tsan-test", "Run Area 4 Slice A epoch & teardown-under-handler tests under ThreadSanitizer").dependOn(&run_slice_a_tsan.step);

    const fake_backend_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/qs_test_support/src/fake_backend.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_tsan_mod },
            .{ .name = "raw_encoder_vtable", .module = core_tsan.raw_encoder_vtable },
        },
    });
    const residency_tsan_mod = b.createModule(.{
        .root_source_file = b.path("src/residency_hold_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_tsan_mod },
            .{ .name = "fake_backend", .module = fake_backend_tsan_mod },
            .{ .name = "raw_encoder_vtable", .module = core_tsan.raw_encoder_vtable },
        },
    });
    const residency_tsan_tests = addQsTest(b, "residency-hold-tsan-test", residency_tsan_mod, filters);
    const run_residency_tsan = b.addRunArtifact(residency_tsan_tests);
    run_residency_tsan.has_side_effects = true;
    const llm_host_tsan_mod = b.createModule(llmHostOptions(b, core_tsan, qs_tsan_mod, ops_host_tsan_mod, target, optimize, true));
    const llm_residency_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickllm/src/residency_hold_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_tsan_mod },
            .{ .name = "quickllm", .module = b.createModule(quickllmOptions(b, core_tsan, qs_tsan_mod, ops_host_tsan_mod, llm_host_tsan_mod, target, optimize, true)) },
            .{ .name = "quickcache", .module = core_tsan.quickcache },
            .{ .name = "quickweights", .module = qw_tsan_mod },
            .{ .name = "fake_backend", .module = fake_backend_tsan_mod },
        },
    });
    const run_llm_residency_tsan = b.addRunArtifact(addQsTest(b, "llm-residency-hold-tsan-test", llm_residency_tsan_mod, filters));
    run_llm_residency_tsan.has_side_effects = true;
    const mlx_residency_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/test/residency_hold_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_tsan_mod },
            .{ .name = "quickmlx", .module = qmlx_tsan_mod },
            .{ .name = "fake_backend", .module = fake_backend_tsan_mod },
            .{ .name = "raw_encoder_vtable", .module = core_tsan.raw_encoder_vtable },
        },
    });
    const run_mlx_residency_tsan = b.addRunArtifact(addQsTest(b, "mlx-residency-hold-tsan-test", mlx_residency_tsan_mod, filters));
    run_mlx_residency_tsan.has_side_effects = true;
    const residency_tsan_step = b.step("residency-tsan-test", "Run residency hold-list & handler teardown tests under ThreadSanitizer");
    residency_tsan_step.dependOn(&run_residency_tsan.step);
    residency_tsan_step.dependOn(&run_llm_residency_tsan.step);
    residency_tsan_step.dependOn(&run_mlx_residency_tsan.step);

    const qd_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickdraft/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdraft", .module = qd_test_pkg_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    qd_test_mod.addAnonymousImport("quickdraft_header", .{
        .root_source_file = b.path("packages/quickdraft/include/quickdraft.h"),
    });
    const qd_tests = addQsTest(b, "quickdraft-test", qd_test_mod, filters);
    const run_qd_tests = b.addRunArtifact(qd_tests);
    test_step.dependOn(&run_qd_tests.step);
    b.step("quickdraft-test", "Run quickdraft headless CPU unit tests").dependOn(&run_qd_tests.step);

    const qb_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickbatch/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickbatch", .module = qb_test_pkg_mod },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    qb_test_mod.addAnonymousImport("quickbatch_header", .{
        .root_source_file = b.path("packages/quickbatch/include/quickbatch.h"),
    });
    const qb_tests = addQsTest(b, "quickbatch-test", qb_test_mod, filters);
    const run_qb_tests = b.addRunArtifact(qb_tests);
    test_step.dependOn(&run_qb_tests.step);
    b.step("quickbatch-test", "Run quickbatch headless CPU unit tests").dependOn(&run_qb_tests.step);

    const c_backend_h = b.addTranslateC(.{
        .root_source_file = b.path("include/quicksilver_backend.h"),
        .target = target,
        .optimize = optimize,
    });
    const c_ext_h = b.addTranslateC(.{
        .root_source_file = b.path("include/quicksilver_ext.h"),
        .target = target,
        .optimize = optimize,
    });
    const c_umbrella_h = b.addTranslateC(.{
        .root_source_file = b.path("include/quicksilver.h"),
        .target = target,
        .optimize = optimize,
    });
    const core_c_abi_test_mod = b.createModule(.{
        .root_source_file = b.path("src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    const c_quickbatch_h = b.addTranslateC(.{
        .root_source_file = b.path("packages/quickbatch/include/quickbatch.h"),
        .target = target,
        .optimize = optimize,
    });
    const c_quickdraft_h = b.addTranslateC(.{
        .root_source_file = b.path("packages/quickdraft/include/quickdraft.h"),
        .target = target,
        .optimize = optimize,
    });
    const c_quickengine_h = b.addTranslateC(.{
        .root_source_file = b.path("packages/quickengine/include/quickengine.h"),
        .target = target,
        .optimize = optimize,
    });
    const c_quickdevice_h = b.addTranslateC(.{
        .root_source_file = b.path("packages/quickdevice/include/quickdevice.h"),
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
        .root_source_file = b.path("tests/abi_facts_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "backend_plugin_export", .module = core.backend_plugin_export_test },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "c_abi", .module = core_c_abi_test_mod },
            .{ .name = "quickbatch", .module = qb_test_pkg_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickdraft", .module = qd_test_pkg_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_serve_mod },
            .{ .name = "quickgroup_llm", .module = kg_llm_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "c_backend_h", .module = c_backend_h.createModule() },
            .{ .name = "c_ext_h", .module = c_ext_h.createModule() },
            .{ .name = "c_umbrella_h", .module = c_umbrella_h.createModule() },
            .{ .name = "c_quickbatch_h", .module = c_quickbatch_h.createModule() },
            .{ .name = "c_quickdevice_h", .module = c_quickdevice_h.createModule() },
            .{ .name = "c_quickdraft_h", .module = c_quickdraft_h.createModule() },
            .{ .name = "c_quickengine_h", .module = c_quickengine_h.createModule() },
            .{ .name = "quickquant_version", .module = quickquant_ver_mod },
            .{ .name = "quickpack_version", .module = quickpack_ver_mod },
            .{ .name = "quickdevice_version", .module = quickdevice_ver_mod },
            .{ .name = "quickcuda_version", .module = quickcuda_ver_mod },
            .{ .name = "quickhip_version", .module = quickhip_ver_mod },
            .{ .name = "quickmetal_version", .module = quickmetal_ver_mod },
            .{ .name = "quickrdna4_version", .module = quickrdna4_ver_mod },
            .{ .name = "repo_roots", .module = repo_roots_mod },
        },
    });
    // Imports `quicksilver`/`c_abi` only for comptime enum/layout/version metadata and parses
    // YAML manifests (`qsyaml` -> `f128` formatting); runs no numeric CPU math.
    const abi_facts_tests = addQsTestWithMacosRuntime(b, "abi-facts-test", abi_facts_mod, filters, .zig_default);
    const run_abi_facts = b.addRunArtifact(abi_facts_tests);
    run_abi_facts.setCwd(b.path("."));
    run_abi_facts.has_side_effects = true;
    test_step.dependOn(&run_abi_facts.step);
    const abi_facts_step = b.step("abi-facts-test", "Verify package quickpack.yaml versions and C ABI enum parity");
    abi_facts_step.dependOn(&run_abi_facts.step);

    const qf_unit_tests = addQsTest(b, "quickformats-unit-test", qf_mod, filters);
    const run_formats_unit = b.addRunArtifact(qf_unit_tests);

    const qf_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickformats/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });
    const qf_tests = addQsTest(b, "quickformats-test", qf_test_mod, filters);
    const run_formats = b.addRunArtifact(qf_tests);
    test_step.dependOn(&run_formats_unit.step);
    test_step.dependOn(&run_formats.step);
    const qf_test_step = b.step("quickformats-test", "Run Quickformats headless tests");
    qf_test_step.dependOn(&run_formats_unit.step);
    qf_test_step.dependOn(&run_formats.step);

    const qsgate_unit_tests = addQsTest(b, "qsgate-unit-test", qsgate_mod, filters);
    const qsgate_df_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsgate/src/panic_double_free.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsgate", .module = qsgate_mod }},
    });
    const qsgate_df_test = addQsTest(b, "qsgate-panic-double-free", qsgate_df_mod, &.{});
    const run_qsgate_df = std.Build.Step.Run.create(b, "run qsgate-panic-double-free");
    run_qsgate_df.addArtifactArg(qsgate_df_test);
    run_qsgate_df.addCheck(.{ .expect_term = .{ .signal = .ABRT } });
    run_qsgate_df.expectStdErrMatch("double free of");

    const qsgate_cap_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsgate/src/panic_alloc_cap.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsgate", .module = qsgate_mod }},
    });
    const qsgate_cap_test = addQsTest(b, "qsgate-panic-alloc-cap", qsgate_cap_mod, &.{});
    const run_qsgate_cap = std.Build.Step.Run.create(b, "run qsgate-panic-alloc-cap");
    run_qsgate_cap.addArtifactArg(qsgate_cap_test);
    run_qsgate_cap.addCheck(.{ .expect_term = .{ .signal = .ABRT } });
    run_qsgate_cap.expectStdErrMatch("qsgate: run 0 made more than");

    const qsgate_test_step = b.step("qsgate-test", "Run qsgate error-path harness unit and panic-check tests");
    qsgate_test_step.dependOn(&b.addRunArtifact(qsgate_unit_tests).step);
    qsgate_test_step.dependOn(&run_qsgate_df.step);
    qsgate_test_step.dependOn(&run_qsgate_cap.step);
    test_portable_step.dependOn(qsgate_test_step);

    const qq_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickquant/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "quickweights", .module = qw_test_pkg_mod },
            .{ .name = "quickquant", .module = qq_test_pkg_mod },
        },
    });
    const qq_tests = addQsTest(b, "quickquant-test", qq_test_mod, filters);
    const run_quant = b.addRunArtifact(qq_tests);
    const qq_test_step = b.step("quickquant-test", "Run QuickQuant headless tests");
    qq_test_step.dependOn(&run_quant.step);
    test_step.dependOn(qq_test_step);

    const fsopen_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/fsopen/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = core.plugin_boundary },
        },
    });
    const fsopen_tests = addQsTest(b, "fsopen-test", fsopen_test_mod, filters);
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
    const qsenv_tests = addQsTest(b, "qsenv-test", qsenv_test_mod, filters);
    const run_qsenv = b.addRunArtifact(qsenv_tests);
    run_qsenv.has_side_effects = true;
    const qsenv_test_step = b.step("qsenv-test", "Run qsenv leaf environment owner unit tests");
    qsenv_test_step.dependOn(&run_qsenv.step);
    test_step.dependOn(qsenv_test_step);

    const quickterm_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickterm/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickterm", .module = b.modules.get("quickterm").? }},
    });
    const quickterm_tests = addQsTest(b, "quickterm-test", quickterm_test_mod, filters);
    const quickterm_test_step = b.step("quickterm-test", "Run quickterm shared terminal UI unit tests");
    quickterm_test_step.dependOn(&b.addRunArtifact(quickterm_tests).step);
    test_step.dependOn(quickterm_test_step);

    const qsenv_gen_docs_mod = b.createModule(.{
        .root_source_file = b.path("tools/qsenv_gen_docs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qsenv", .module = core_host.qsenv },
            .{ .name = "fsopen", .module = core_host.fsopen },
        },
    });
    const qsenv_gen_docs_exe = b.addExecutable(.{
        .name = "qsenv-gen-docs",
        .root_module = qsenv_gen_docs_mod,
    });
    const run_gen_env_docs = b.addRunArtifact(qsenv_gen_docs_exe);
    run_gen_env_docs.addFileArg(b.path("docs/ENVIRONMENT.md"));
    const update_env_docs_step = b.step("update-env-docs", "Regenerate docs/ENVIRONMENT.md from packages/qsenv/src/qsenv.zig");
    update_env_docs_step.dependOn(&run_gen_env_docs.step);

    // Compile and run `qsenv-gen-docs` to a scratch output plus the cross-language name check
    // on every `qsenv-test` (and `zig build test`) so neither can silently rot.
    const run_gen_env_docs_smoke = b.addRunArtifact(qsenv_gen_docs_exe);
    _ = run_gen_env_docs_smoke.addOutputFileArg("ENVIRONMENT.md");
    qsenv_test_step.dependOn(&run_gen_env_docs_smoke.step);

    const check_env_names_cmd = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/check-env-names.py", "--self-test", "--names-exe" });
    check_env_names_cmd.setCwd(b.path("."));
    check_env_names_cmd.addFileArg(qsenv_gen_docs_exe.getEmittedBin());
    check_env_names_cmd.addArg("--repo-root");
    check_env_names_cmd.addDirectoryArg(b.path("."));
    check_env_names_cmd.has_side_effects = true;
    qsenv_test_step.dependOn(&check_env_names_cmd.step);

    const qsyaml_unit_tests = addQsTest(b, "qsyaml-unit-test", qsyaml_mod, filters);
    const qsyaml_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsyaml/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });
    const qsyaml_suite_tests = addQsTest(b, "qsyaml-test", qsyaml_test_mod, filters);
    const qsyaml_doc_parity_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsyaml/src/doc_parity_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const qsyaml_doc_parity_tests = addQsTest(b, "qsyaml-doc-parity-test", qsyaml_doc_parity_mod, filters);
    const qsyaml_json_cli_mod = b.createModule(.{
        .root_source_file = b.path("packages/qsyaml/src/json_cli.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsyaml", .module = qsyaml_mod }},
    });
    const qsyaml_json_cli_exe = b.addExecutable(.{
        .name = "qsyaml-to-json",
        .root_module = qsyaml_json_cli_mod,
    });
    const install_qsyaml_json_cli = b.addInstallArtifact(qsyaml_json_cli_exe, .{});
    b.step("qsyaml-to-json", "Build and install qsyaml-to-json strict-YAML-to-JSON CLI").dependOn(&install_qsyaml_json_cli.step);
    const qsyaml_json_cli_tests = addQsTest(b, "qsyaml-to-json-test", qsyaml_json_cli_mod, filters);
    const run_qsyaml_unit = b.addRunArtifact(qsyaml_unit_tests);
    const run_qsyaml_suite = b.addRunArtifact(qsyaml_suite_tests);
    const run_qsyaml_doc_parity = b.addRunArtifact(qsyaml_doc_parity_tests);
    const run_qsyaml_json_cli_tests = b.addRunArtifact(qsyaml_json_cli_tests);
    run_qsyaml_doc_parity.setCwd(b.path("."));
    run_qsyaml_doc_parity.has_side_effects = true;
    const qsyaml_test_step = b.step("qsyaml-test", "Run qsyaml strict-subset unit, fixture, round-trip, and fuzz tests");
    qsyaml_test_step.dependOn(&run_qsyaml_unit.step);
    qsyaml_test_step.dependOn(&run_qsyaml_suite.step);
    qsyaml_test_step.dependOn(&run_qsyaml_doc_parity.step);
    qsyaml_test_step.dependOn(&run_qsyaml_json_cli_tests.step);
    // qsyaml core/suite/json_cli have zero OS/Metal branches; doc_parity imports fsopen so it stays on test-macos.
    test_portable_step.dependOn(&run_qsyaml_unit.step);
    test_portable_step.dependOn(&run_qsyaml_suite.step);
    test_portable_step.dependOn(&run_qsyaml_json_cli_tests.step);
    test_step.dependOn(&run_qsyaml_doc_parity.step);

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
    const run_qsyaml_oracle_self_test = b.addSystemCommand(&.{"ruby"});
    run_qsyaml_oracle_self_test.addFileArg(b.path("packages/qsyaml/test_oracle.rb"));
    run_qsyaml_oracle_self_test.addFileArg(b.path("packages/qsyaml/oracle.rb"));
    const run_qsyaml_oracle = b.addRunArtifact(qsyaml_oracle_exe);
    run_qsyaml_oracle.addFileArg(b.path("packages/qsyaml/oracle.rb"));
    run_qsyaml_oracle.addDirectoryArg(b.path("."));
    const qsyaml_oracle_step = b.step("qsyaml-oracle", "Run 10k-case Ruby Psych event and ScalarScanner oracle against qsyaml");
    qsyaml_oracle_step.dependOn(&run_qsyaml_oracle_self_test.step);
    qsyaml_oracle_step.dependOn(&run_qsyaml_oracle.step);
    test_portable_step.dependOn(qsyaml_oracle_step);

    const qpk_test_step = b.step("quickpack-test", "Run Quickpack headless tests");
    const qpk_lookup_test_step = b.step("quickpack-lookup-test", "Run isolated quickpack_lookup read-only unit tests");
    const qpk_e4_stage_step = b.step("quickpack-e4-stage-test", "Run E4 staged files: backend build verification (#905)");
    const qpk_short_names_scan_step = b.step("qpk-short-names-scan", "Run qpk paranoid security scan on every package in short_names.TABLE (#1783)");
    if (qpk_dep_opt) |qpk_dep| {
        const qpk_lookup_tests = addQsTest(b, "quickpack-lookup-test", qpk_dep.module("quickpack_lookup"), filters);
        const run_qpk_lookup = b.addRunArtifact(qpk_lookup_tests);
        qpk_lookup_test_step.dependOn(&run_qpk_lookup.step);
        qpk_test_step.dependOn(&run_qpk_lookup.step);
        test_step.dependOn(&run_qpk_lookup.step);

        const qpk_tests = addQsTest(b, "quickpack-test", qpk_dep.module("quickpack_tests"), filters);
        const run_qpk = b.addRunArtifact(qpk_tests);
        // quickpack-test reads repo manifests, recipes, and fixtures at run time without declaring
        // them as build inputs, so it must never return a cached pass after a data-only edit.
        run_qpk.has_side_effects = true;
        test_step.dependOn(&run_qpk.step);
        qpk_test_step.dependOn(&run_qpk.step);

        const qpk_e4_tests = addQsTest(b, "quickpack-e4-stage-test", qpk_dep.module("quickpack_e4_stage_tests"), filters);
        const run_qpk_e4 = b.addRunArtifact(qpk_e4_tests);
        run_qpk_e4.has_side_effects = true;
        qpk_e4_stage_step.dependOn(&run_qpk_e4.step);

        const run_short_names_scan = std.Build.Step.Run.create(b, "run qpk-short-names-scan");
        run_short_names_scan.addFileArg(qpk_dep.namedLazyPath("qpk-short-names-scan"));
        run_short_names_scan.setCwd(b.path("."));
        run_short_names_scan.has_side_effects = true;
        qpk_short_names_scan_step.dependOn(&run_short_names_scan.step);
    } else {
        qpk_lookup_test_step.dependOn(&b.addFail("packages/quickpack is not in this tree").step);
        qpk_test_step.dependOn(&b.addFail("packages/quickpack is not in this tree").step);
        qpk_e4_stage_step.dependOn(&b.addFail("packages/quickpack is not in this tree").step);
        qpk_short_names_scan_step.dependOn(&b.addFail("packages/quickpack is not in this tree").step);
    }

    const qst_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickstream/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickstream", .module = qst_test_pkg_mod }},
    });
    const qst_tests = addQsTest(b, "quickstream-test", qst_test_mod, filters);
    test_step.dependOn(&b.addRunArtifact(qst_tests).step);

    const qe_unit_tests = addQsTest(b, "quickengine-unit-test", qe_mod, filters);
    const qe_build_opts = b.addOptions();
    qe_build_opts.addOptionPath("quickengine_header", b.path("packages/quickengine/include/quickengine.h"));
    const qe_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickengine/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "build_options", .module = qe_build_opts.createModule() },
        },
    });
    const qe_tests = addQsTest(b, "quickengine-test", qe_test_mod, filters);
    const qe_test_step = b.step("quickengine-test", "Run headless CPU unit and end-to-end contract tests for quickengine");
    qe_test_step.dependOn(&b.addRunArtifact(qe_unit_tests).step);
    qe_test_step.dependOn(&b.addRunArtifact(qe_tests).step);
    test_step.dependOn(qe_test_step);

    const cabi_error_unit_tests = addQsTest(b, "cabi-error-unit-test", cabi_error_mod, filters);
    const qe_tsan_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = core_tsan.fsopen },
            .{ .name = "plugin_boundary", .module = core_tsan.plugin_boundary },
            .{ .name = "qslifecycle", .module = core_tsan.qslifecycle },
            .{ .name = "qsyaml", .module = core.qsyaml },
            .{ .name = "quickplan", .module = core.quickplan },
            .{ .name = "quickcache", .module = core_tsan.quickcache },
        },
    });
    const qe_tsan_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickengine/src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickengine", .module = qe_tsan_mod },
            .{ .name = "fsopen", .module = core_tsan.fsopen },
            .{ .name = "build_options", .module = qe_build_opts.createModule() },
        },
    });
    const qe_tsan_tests = addQsTest(b, "quickengine-registry-tsan-test", qe_tsan_test_mod, filters);
    const qe_tsan_step = b.step("quickengine-tsan-test", "Run quickengine ModelRegistry lifecycle tests under ThreadSanitizer");
    qe_tsan_step.dependOn(&b.addRunArtifact(qe_tsan_tests).step);

    const quicktok_tsan_mod_opt: ?*std.Build.Module = if (mlx_serve_text_tsan_mod_opt) |mst_tsan|
        b.createModule(.{
            .root_source_file = b.path("packages/quicktok/src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .sanitize_thread = true,
            .imports = &.{
                .{ .name = "fsopen", .module = core_tsan.fsopen },
                .{ .name = "qsyaml", .module = core.qsyaml },
                .{ .name = "quickformats", .module = core_tsan.quickformats },
                .{ .name = "mlx_serve_text", .module = mst_tsan },
            },
        })
    else
        null;

    const qs_serve_test_step = b.step("quickserve-test", "Run headless CPU unit and loopback HTTP tests for quickserve");
    const qs_serve_tsan_step = b.step("quickserve-tsan-test", "Run quickserve concurrency tests under ThreadSanitizer");
    var qs_serve_tsan_mod_opt: ?*std.Build.Module = null;
    if (quickserve_mod_opt) |quickserve_mod| {
        const qpl_mod = qpk_lookup_mod_opt.?;
        const quicktok_mod = quicktok_mod_opt.?;
        const quicktok_tsan_mod = quicktok_tsan_mod_opt.?;
        const qs_serve_unit_tests = addQsTest(b, "quickserve-unit-test", quickserve_mod, filters);
        const qs_serve_test_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickserve/src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quickserve", .module = quickserve_mod },
                .{ .name = "quickengine", .module = qe_mod },
                .{ .name = "quickstream", .module = qst_serve_mod },
                .{ .name = "quicktok", .module = quicktok_mod },
                .{ .name = "quickdevice", .module = qdev_mod },
                .{ .name = "quickpack_lookup", .module = qpl_mod },
                .{ .name = "quickterm", .module = quickterm_mod },
                .{ .name = "qsyaml", .module = core.qsyaml },
            },
        });
        const qs_serve_tests = addQsTest(b, "quickserve-test", qs_serve_test_mod, filters);
        qs_serve_test_step.dependOn(&b.addRunArtifact(qs_serve_unit_tests).step);
        qs_serve_test_step.dependOn(&b.addRunArtifact(qs_serve_tests).step);
        if (qsrv_exe_opt) |qsrv_exe| {
            const run_qsrv_stdio = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-qsrv-stdio.sh" });
            run_qsrv_stdio.addArtifactArg(qsrv_exe);
            run_qsrv_stdio.has_side_effects = true;
            qs_serve_test_step.dependOn(&run_qsrv_stdio.step);

            const run_qsrv_connections = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-qsrv-connections.py" });
            run_qsrv_connections.addArtifactArg(qsrv_exe);
            run_qsrv_connections.has_side_effects = true;
            qs_serve_test_step.dependOn(&run_qsrv_connections.step);

            const run_check_abi = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-qsrv-check-abi.py" });
            run_check_abi.addArtifactArg(qsrv_exe);
            run_check_abi.has_side_effects = true;
            qs_serve_test_step.dependOn(&run_check_abi.step);

            const run_init_template = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-qpk-init-template.py" });
            run_init_template.addFileArg(qpk_dep_opt.?.namedLazyPath("qpk-cli"));
            run_init_template.addArtifactArg(qsrv_exe);
            run_init_template.has_side_effects = true;
            qs_serve_test_step.dependOn(&run_init_template.step);

            const run_qsrv_kl_eval = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-qsrv-kl-eval.py" });
            run_qsrv_kl_eval.addArtifactArg(qsrv_exe);
            // Only the test loads this engine. It is not installed and not part of a package.
            run_qsrv_kl_eval.addArtifactArg(b.addLibrary(.{
                .name = "qsrv_test_table_engine",
                .linkage = .dynamic,
                .root_module = b.createModule(.{
                    .root_source_file = b.path("packages/quickserve/test/table_engine.zig"),
                    .target = target,
                    .optimize = optimize,
                    .link_libc = true,
                    .imports = &.{
                        .{ .name = "fsopen", .module = fsopen_mod },
                        .{ .name = "quickengine", .module = qe_mod },
                    },
                }),
            }));
            run_qsrv_kl_eval.has_side_effects = true;
            qs_serve_test_step.dependOn(&run_qsrv_kl_eval.step);

            // Not a part of `test`: no CI machine has the packs.
            const run_kl_eval_packs = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-qsrv-kl-eval.py" });
            run_kl_eval_packs.addArtifactArg(qsrv_exe);
            run_kl_eval_packs.addArg("--packs");
            run_kl_eval_packs.has_side_effects = true;
            b.step("qsrv-kl-eval-packs-test", "Compare two real packs with qsrv kl-eval (KL_TEST_ENGINE, KL_TEST_REF_PACK, KL_TEST_PACK)").dependOn(&run_kl_eval_packs.step);
        }
        test_step.dependOn(qs_serve_test_step);

        const qs_serve_tsan_qst_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickstream/src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .sanitize_thread = true,
            .imports = &.{
                .{ .name = "fsopen", .module = core_tsan.fsopen },
            },
        });
        const qs_serve_tsan_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickserve/src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .sanitize_thread = true,
            .imports = &.{
                .{ .name = "fsopen", .module = core_tsan.fsopen },
                .{ .name = "plugin_boundary", .module = core_tsan.plugin_boundary },
                .{ .name = "qsyaml", .module = core.qsyaml },
                .{ .name = "qsenv", .module = core.qsenv },
                .{ .name = "quickengine", .module = qe_tsan_mod },
                .{ .name = "quickstream", .module = qs_serve_tsan_qst_mod },
                .{ .name = "quicktok", .module = quicktok_tsan_mod },
                .{ .name = "quickdevice", .module = qdev_mod },
                .{ .name = "quickpack_lookup", .module = qpl_mod },
                .{ .name = "quickterm", .module = quickterm_mod },
                .{ .name = "builtin_recipes", .module = builtin_recipes_mod },
            },
        });
        qs_serve_tsan_mod_opt = qs_serve_tsan_mod;
        const qs_serve_tsan_test_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickserve/src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .sanitize_thread = true,
            .imports = &.{
                .{ .name = "quickserve", .module = qs_serve_tsan_mod },
                .{ .name = "quickengine", .module = qe_tsan_mod },
                .{ .name = "quickstream", .module = qs_serve_tsan_qst_mod },
                .{ .name = "quicktok", .module = quicktok_tsan_mod },
                .{ .name = "quickdevice", .module = qdev_mod },
                .{ .name = "quickpack_lookup", .module = qpl_mod },
                .{ .name = "quickterm", .module = quickterm_mod },
                .{ .name = "qsyaml", .module = core.qsyaml },
            },
        });
        const qs_serve_tsan_tests = addQsTest(b, "quickserve-tsan-test", qs_serve_tsan_test_mod, filters);
        qs_serve_tsan_step.dependOn(&b.addRunArtifact(qs_serve_tsan_tests).step);
    } else if (quicktok_mod_opt == null) {
        const fail = b.addFail(mlx_serve_text_err_msg);
        qs_serve_test_step.dependOn(&fail.step);
        qs_serve_tsan_step.dependOn(&fail.step);
    }

    const quicktok_test_step = b.step("quicktok-test", "Run pure-Zig quicktok unit tests");
    const quicktok_tsan_step = b.step("quicktok-tsan-test", "Run pure-Zig quicktok concurrency tests under ThreadSanitizer");
    const quicktok_driver_step = b.step("quicktok-golden-driver", "Build and install quicktok-golden-driver NDJSON CLI");
    const quickserve_quicktok_step = b.step("quickserve-quicktok-test", "Run quickserve HTTP tests backed by pure-Zig quicktok");
    const quickserve_quicktok_tsan_step = b.step("quickserve-quicktok-tsan-test", "Run quickserve HTTP tests backed by pure-Zig quicktok under ThreadSanitizer");
    const quicktok_golden_manifest_opt = b.option([]const u8, "quicktok-golden-manifest", "Path to golden_manifest.json produced by scripts/quicktok/gen_golden.py (required for quicktok-golden-test)");
    const quicktok_golden_step = b.step("quicktok-golden-test", "Replay real-model golden_manifest.json through pure-Zig quicktok (requires -Dquicktok-golden-manifest)");

    if (quicktok_mod_opt) |quicktok_mod| {
        const quicktok_tsan_mod = quicktok_tsan_mod_opt.?;

        const quicktok_test_mod = b.createModule(.{
            .root_source_file = b.path("packages/quicktok/src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicktok", .module = quicktok_mod },
                .{ .name = "quickformats", .module = core.quickformats },
            },
        });
        const quicktok_tests = addQsTest(b, "quicktok-test", quicktok_test_mod, filters);
        quicktok_test_step.dependOn(&b.addRunArtifact(quicktok_tests).step);
        quicktok_test_step.dependOn(&b.addRunArtifact(addQsTest(b, "quicktok-unit-test", quicktok_mod, filters)).step);
        test_step.dependOn(quicktok_test_step);

        const quicktok_tsan_test_mod = b.createModule(.{
            .root_source_file = b.path("packages/quicktok/src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .sanitize_thread = true,
            .imports = &.{
                .{ .name = "quicktok", .module = quicktok_tsan_mod },
                .{ .name = "quickformats", .module = core_tsan.quickformats },
            },
        });
        const quicktok_tsan_tests = addQsTest(b, "quicktok-tsan-test", quicktok_tsan_test_mod, filters);
        const run_quicktok_tsan = b.addRunArtifact(quicktok_tsan_tests);
        run_quicktok_tsan.has_side_effects = true;
        quicktok_tsan_step.dependOn(&run_quicktok_tsan.step);

        const quicktok_driver_mod = b.createModule(.{
            .root_source_file = b.path("packages/quicktok/src/golden_driver.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicktok", .module = quicktok_mod },
            },
        });
        const quicktok_driver_exe = b.addExecutable(.{
            .name = "quicktok-golden-driver",
            .root_module = quicktok_driver_mod,
        });
        quicktok_driver_step.dependOn(&b.addInstallArtifact(quicktok_driver_exe, .{}).step);

        if (quickserve_mod_opt) |quickserve_mod| {
            const qs_serve_qt_test_mod = b.createModule(.{
                .root_source_file = b.path("packages/quickserve/src/quicktok_tests.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "quickserve", .module = quickserve_mod },
                    .{ .name = "quickengine", .module = qe_mod },
                    .{ .name = "quicktok", .module = quicktok_mod },
                },
            });
            const qs_serve_qt_tests = addQsTest(b, "quickserve-quicktok-test", qs_serve_qt_test_mod, filters);
            const run_qs_serve_qt = b.addRunArtifact(qs_serve_qt_tests);
            run_qs_serve_qt.has_side_effects = true;
            quickserve_quicktok_step.dependOn(&run_qs_serve_qt.step);
        }

        if (qs_serve_tsan_mod_opt) |qs_serve_tsan_mod| {
            const qs_serve_qt_tsan_mod = b.createModule(.{
                .root_source_file = b.path("packages/quickserve/src/quicktok_tests.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .sanitize_thread = true,
                .imports = &.{
                    .{ .name = "quickserve", .module = qs_serve_tsan_mod },
                    .{ .name = "quickengine", .module = qe_tsan_mod },
                    .{ .name = "quicktok", .module = quicktok_tsan_mod },
                },
            });
            const qs_serve_qt_tsan_tests = addQsTest(b, "quickserve-quicktok-tsan-test", qs_serve_qt_tsan_mod, filters);
            const run_qs_serve_qt_tsan = b.addRunArtifact(qs_serve_qt_tsan_tests);
            run_qs_serve_qt_tsan.has_side_effects = true;
            quickserve_quicktok_tsan_step.dependOn(&run_qs_serve_qt_tsan.step);
        }

        if (quicktok_golden_manifest_opt) |manifest_path| {
            const quicktok_golden_opts = b.addOptions();
            quicktok_golden_opts.addOption([]const u8, "golden_manifest_path", manifest_path);
            const quicktok_golden_test_mod = b.createModule(.{
                .root_source_file = b.path("packages/quicktok/src/golden_tests.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "fsopen", .module = core.fsopen },
                    .{ .name = "quicktok", .module = quicktok_mod },
                    .{ .name = "quicktok_golden_opts", .module = quicktok_golden_opts.createModule() },
                },
            });
            const quicktok_golden_tests = addQsTest(b, "quicktok-golden-test", quicktok_golden_test_mod, filters);
            const run_quicktok_golden = b.addRunArtifact(quicktok_golden_tests);
            run_quicktok_golden.has_side_effects = true;
            quicktok_golden_step.dependOn(&run_quicktok_golden.step);
        } else {
            quicktok_golden_step.dependOn(&b.addFail("-Dquicktok-golden-manifest=<path> is required for quicktok-golden-test").step);
        }
    } else {
        const fail = b.addFail(mlx_serve_text_err_msg);
        quicktok_test_step.dependOn(&fail.step);
        quicktok_tsan_step.dependOn(&fail.step);
        quicktok_driver_step.dependOn(&fail.step);
        quickserve_quicktok_step.dependOn(&fail.step);
        quickserve_quicktok_tsan_step.dependOn(&fail.step);
        quicktok_golden_step.dependOn(&fail.step);
        test_step.dependOn(&fail.step);
    }

    const qdev_test_step = b.step("quickdevice-test", "Run headless CPU unit tests for quickdevice");
    qdev_test_step.dependOn(&b.addRunArtifact(cabi_error_unit_tests).step);
    {
        const devmatch_unit_tests = addQsTest(b, "devmatch-unit-test", devmatch_mod, filters);
        const objc_pool_unit_tests = addQsTest(b, "objc-pool-unit-test", core.objc_pool, filters);
        const qd_observe_unit_tests = addQsTest(b, "qd-observe-unit-test", core.qd_observe, filters);
        const capability_unit_tests = addQsTest(b, "capability-unit-test", core.capability, filters);
        const qdev_unit_tests = addQsTest(b, "quickdevice-unit-test", qdev_mod, filters);
        const qdev_tests = addQsTest(b, "quickdevice-test", qdev_dep.module("quickdevice_tests"), filters);
        qdev_test_step.dependOn(&b.addRunArtifact(devmatch_unit_tests).step);
        qdev_test_step.dependOn(&b.addRunArtifact(objc_pool_unit_tests).step);
        qdev_test_step.dependOn(&b.addRunArtifact(qd_observe_unit_tests).step);
        qdev_test_step.dependOn(&b.addRunArtifact(capability_unit_tests).step);
        qdev_test_step.dependOn(&b.addRunArtifact(qdev_unit_tests).step);
        qdev_test_step.dependOn(&b.addRunArtifact(qdev_tests).step);

        // Comptime negative-compile fixtures for objc_pool.Caller (#906, design.md §6.5).
        const op_wf = b.addWriteFiles();
        const op_neg_cases = [_]struct {
            name: []const u8,
            src: []const u8,
            expected: []const u8,
        }{
            .{
                .name = "hot-on-non-hot",
                .src =
                \\const objc_pool = @import("objc_pool");
                \\const Raw = struct {
                \\    pub fn qs_buffer_alloc() void {}
                \\    pub fn qs_encoder_set_pso() void {}
                \\};
                \\const C = objc_pool.Caller(Raw, &.{"qs_encoder_set_pso"});
                \\export fn test_fn() void {
                \\    C.hot(.qs_buffer_alloc, .{});
                \\}
                \\
                ,
                .expected = "objc_pool.Caller.hot: 'qs_buffer_alloc' is not on hot_names; use .call() instead",
            },
            .{
                .name = "call-on-hot",
                .src =
                \\const objc_pool = @import("objc_pool");
                \\const Raw = struct {
                \\    pub fn qs_buffer_alloc() void {}
                \\    pub fn qs_encoder_set_pso() void {}
                \\};
                \\const C = objc_pool.Caller(Raw, &.{"qs_encoder_set_pso"});
                \\export fn test_fn() void {
                \\    C.call(.qs_encoder_set_pso, .{});
                \\}
                \\
                ,
                .expected = "objc_pool.Caller.call: 'qs_encoder_set_pso' is on hot_names; use .hot() instead",
            },
            .{
                .name = "unknown-hot-name",
                .src =
                \\const objc_pool = @import("objc_pool");
                \\const Raw = struct {
                \\    pub fn qs_buffer_alloc() void {}
                \\};
                \\const C = objc_pool.Caller(Raw, &.{"qs_missing_fn"});
                \\export fn test_fn() void {
                \\    C.call(.qs_buffer_alloc, .{});
                \\}
                \\
                ,
                .expected = "objc_pool.Caller: hot_names entry 'qs_missing_fn' is not a decl of Raw",
            },
            .{
                .name = "non-fn-decl",
                .src =
                \\const objc_pool = @import("objc_pool");
                \\const Raw = struct {
                \\    pub const not_a_fn: u32 = 7;
                \\};
                \\const C = objc_pool.Caller(Raw, &.{});
                \\export fn test_fn() void {
                \\    _ = C.call(.not_a_fn, .{});
                \\}
                \\
                ,
                .expected = "objc_pool.Caller: 'not_a_fn' is not a function declaration",
            },
        };
        for (op_neg_cases) |tc| {
            const src_path = op_wf.add(b.fmt("objc_pool_neg_{s}.zig", .{tc.name}), tc.src);
            const mod = b.createModule(.{
                .root_source_file = src_path,
                .target = b.graph.host,
                .optimize = optimize,
                .imports = &.{.{ .name = "objc_pool", .module = core_host.objc_pool }},
            });
            const obj = b.addObject(.{
                .name = b.fmt("objc-pool-neg-{s}", .{tc.name}),
                .root_module = mod,
            });
            obj.expect_errors = .{ .contains = tc.expected };
            qdev_test_step.dependOn(&obj.step);
        }
    }
    test_step.dependOn(qdev_test_step);

    const qf_containers_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickformats/src/containers_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });
    const qf_containers_tests = addQsTest(b, "quickformats-containers-test", qf_containers_test_mod, filters);
    const qf_containers_test_step = b.step("quickformats-containers-test", "Run headless container and config parser tests for quickformats");
    qf_containers_test_step.dependOn(&b.addRunArtifact(qf_containers_tests).step);
    test_step.dependOn(qf_containers_test_step);

    // Kernel Groups (#221) & Zero-Overhead Fusion (#223) shared portable C++14 kernel header.
    const mm_nvptx_prec = math_mode.spec(.precise, .zig_nvptx) catch unreachable;
    const mm_nvptx_fast = math_mode.spec(.fast, .zig_nvptx) catch unreachable;
    const kg_smoke_wf = b.addWriteFiles();
    _ = kg_smoke_wf.add("qs_kernel.h", qs_kernel_h_flat);
    _ = kg_smoke_wf.addCopyFile(b.path("packages/groups/common/include/qs_smoke_abi.h"), "qs_smoke_abi.h");
    const kg_smoke_src = kg_smoke_wf.addCopyFile(b.path("packages/groups/common/include/qs_smoke_kernel.qk.hpp"), "qs_smoke_kernel.qk.hpp");
    const kg_ptx_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "c++" });
    kg_ptx_cmd.setName("quickgroup-common-smoke-ptx");
    kg_ptx_cmd.addArgs(&.{ "-x", "c++", "-target", "nvptx64-cuda", "-mcpu=sm_86", "-O2" });
    kg_ptx_cmd.addArgs(mm_nvptx_prec.cli_flags);
    kg_ptx_cmd.addArgs(&.{ "-Wno-unused-command-line-argument", "-S", "-I" });
    kg_ptx_cmd.addDirectoryArg(kg_smoke_wf.getDirectory());
    kg_ptx_cmd.addFileArg(kg_smoke_src);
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
    const kg_mm_args_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/math_mode_args.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const kg_mm_args_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/math_mode_args.zig"),
        .target = target,
        .optimize = optimize,
    });
    const kg_val_cli_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/src/validate_cli.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_smoke_msl", .module = core_host.quickgroup_common_smoke_msl },
            .{ .name = "metal_verify_record", .module = core_host.metal_verify_record },
            .{ .name = "math_mode_args", .module = kg_mm_args_host_mod },
            .{ .name = "qsyaml", .module = core_host.qsyaml },
        },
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
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_common_smoke_msl", .module = core.quickgroup_common_smoke_msl },
            .{ .name = "metal_verify_record", .module = core.metal_verify_record },
            .{ .name = "math_mode_args", .module = kg_mm_args_mod },
            .{ .name = "qsyaml", .module = core.qsyaml },
        },
    });
    kg_common_mod.addAnonymousImport("qs_smoke_sm86.ptx", .{ .root_source_file = kg_ptx_out });
    kg_common_mod.addOptions("kg_val_opts", kg_val_opts);
    const kg_cli_test_opts = b.addOptions();
    kg_cli_test_opts.addOptionPath("validate_cli_path", kg_val_exe.getEmittedBin());
    kg_common_mod.addOptions("kg_cli_test_opts", kg_cli_test_opts);

    const kg_common_tests = addQsTest(b, "quickgroup-common-test", kg_common_mod, filters);
    const run_kg_common = b.addRunArtifact(kg_common_tests);
    const kg_common_hdr_tests = addQsTest(b, "quickgroup-common-header-test", kg_common_hdr_mod, filters);
    const run_kg_common_hdr = b.addRunArtifact(kg_common_hdr_tests);
    const metal_cli_tests = addQsTest(b, "metal-cli-test", core.metal_cli, filters);
    const run_metal_cli = b.addRunArtifact(metal_cli_tests);
    const metal_verify_tests = addQsTest(b, "metal-verify-record-test", core.metal_verify_record, filters);
    const run_metal_verify = b.addRunArtifact(metal_verify_tests);

    const w64_precise_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_precise_mod.addIncludePath(qs_kernel_h_wf.getDirectory());
    w64_precise_mod.addIncludePath(b.path("packages/groups/common/include"));
    w64_precise_mod.addCSourceFile(.{
        .file = b.path("packages/groups/common/test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", mm_nvptx_prec.macros[0] },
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
    w64_fast_mod.addIncludePath(qs_kernel_h_wf.getDirectory());
    w64_fast_mod.addIncludePath(b.path("packages/groups/common/include"));
    w64_fast_mod.addCSourceFile(.{
        .file = b.path("packages/groups/common/test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", mm_nvptx_fast.macros[0] },
    });
    const run_w64_fast = b.addRunArtifact(b.addExecutable(.{
        .name = "qs-wave64-fast-test",
        .root_module = w64_fast_mod,
    }));

    const qs_kernel_h_id_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/test/qs_kernel_h_identity_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod }},
    });
    qs_kernel_h_id_mod.addAnonymousImport("exported_qs_kernel_h", .{ .root_source_file = qs_kernel_h_lp });
    const run_qs_kernel_h_id = b.addRunArtifact(addQsTest(b, "qs-kernel-h-identity-test", qs_kernel_h_id_mod, filters));

    const kg_common_step = b.step("quickgroup-common-test", "Run quickgroup-common header, PTX emit, and Wave64 harness tests");
    kg_common_step.dependOn(&run_kg_common.step);
    kg_common_step.dependOn(&run_kg_common_hdr.step);
    kg_common_step.dependOn(&run_qs_kernel_h_id.step);
    kg_common_step.dependOn(&run_metal_cli.step);
    kg_common_step.dependOn(&run_metal_verify.step);
    kg_common_step.dependOn(&run_w64_precise.step);
    kg_common_step.dependOn(&run_w64_fast.step);
    test_step.dependOn(kg_common_step);

    // Zero-Overhead Fusion (#223 / FUS-1): comptime KernelNode tree, 6-rule validator, host Params & C++14 codegen.
    const kg_fusion_pkg_mod = b.addModule("quickgroup_fusion", .{
        .root_source_file = b.path("packages/groups/fusion/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "quickgroup_common_header", .module = core.quickgroup_common_header },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = core.quickgroup_fusion_standalone_msl },
        },
    });
    const kg_fusion_test_pkg_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/fusion/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "quickgroup_common_header", .module = core.quickgroup_common_header },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = core.quickgroup_fusion_standalone_msl },
        },
    });
    const kg_fusion_tests = addQsTest(b, "quickgroup-fusion-test", kg_fusion_test_pkg_mod, filters);
    const run_kg_fusion = b.addRunArtifact(kg_fusion_tests);

    const kg_common_host_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/common/src/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_hdr_host_mod },
            .{ .name = "quickgroup_common_smoke_msl", .module = core_host.quickgroup_common_smoke_msl },
            .{ .name = "metal_verify_record", .module = core_host.metal_verify_record },
            .{ .name = "qsyaml", .module = core_host.qsyaml },
        },
    });
    kg_common_host_mod.addAnonymousImport("qs_smoke_sm86.ptx", .{ .root_source_file = kg_ptx_out });

    const run_kg_fusion_gen_unit = b.addRunArtifact(addQsTest(b, "qs-fusion-gen-unit-test", kg_fusion_gen_mod, filters));
    const install_kg_fusion_gen = b.addInstallArtifact(kg_fusion_gen, .{});
    const kg_fusion_gen_step = b.step("qs-fusion-gen", "Build the quickgroup-fusion C++14 host/device generator");
    kg_fusion_gen_step.dependOn(&install_kg_fusion_gen.step);

    const run_gen_all = b.addRunArtifact(kg_fusion_gen);
    run_gen_all.addArg("--all");
    const gen_hdr_dir = run_gen_all.addOutputDirectoryArg("fusion_headers");

    const kg_fusion_generated_pkg_mod = b.createModule(.{
        .root_source_file = gen_dev_dir.path(b, "fusion_kernels.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_pkg_mod },
            .{ .name = "quickgroup_fusion_msl", .module = core.test_quickgroup_fusion_msl },
        },
    });

    // Unified host-independent kernel-group invariant checker (R1, R2, R2b, R3, R4).
    var run_kg_check_opt: ?*std.Build.Step.Run = null;
    {
        const semver_host_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickpack/src/semver.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        });
        const manifest_schema_host_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickpack/src/manifest_schema.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        });
        const kg_check_opts: std.Build.Module.CreateOptions = .{
            .root_source_file = b.path("tools/kernel_groups_check.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "fsopen", .module = core_host.fsopen },
                .{ .name = "qsyaml", .module = core_host.qsyaml },
                .{ .name = "semver", .module = semver_host_mod },
                .{ .name = "manifest_schema", .module = manifest_schema_host_mod },
                .{ .name = "quickgroup_common_header", .module = core.quickgroup_common_header_host.? },
                .{ .name = "qs_nonfinite_lint", .module = core_host.qs_nonfinite_lint },
                .{ .name = "metal_units", .module = core.test_metal_units_host.? },
                .{ .name = "repo_roots", .module = repo_roots_mod },
            },
        };
        const kg_check_mod = b.createModule(kg_check_opts);
        // The program that checks the tree is always ReleaseSafe, as zigcheck is: every `zig build zigcheck` runs it, and in Debug it
        // takes several times as long.
        var kg_check_exe_opts = kg_check_opts;
        kg_check_exe_opts.optimize = .ReleaseSafe;
        const kg_check_exe = b.addExecutable(.{
            .name = "kernel-groups-check",
            .root_module = b.createModule(kg_check_exe_opts),
        });
        const run_kg_check = b.addRunArtifact(kg_check_exe);
        run_kg_check_opt = run_kg_check;
        run_kg_check.setCwd(b.path("."));
        run_kg_check.has_side_effects = true;
        run_kg_check.addArg("--repo");
        run_kg_check.addDirectoryArg(b.path("."));
        run_kg_check.addArg("--gen-dev");
        run_kg_check.addDirectoryArg(gen_dev_dir);
        run_kg_check.addArg("--backends-dir");
        run_kg_check.addDirectoryArg(gen_units_dir.path(b, "backends"));
        run_kg_check.addArg("--zig");
        run_kg_check.addArg(b.graph.zig_exe);
        const kg_zig_cache_wf = b.addWriteFiles();
        _ = kg_zig_cache_wf.add(".keep", "");
        run_kg_check.addArg("--zig-cache");
        run_kg_check.addDirectoryArg(kg_zig_cache_wf.getDirectory());
        inline for (KERNEL_GROUPS) |kg| {
            run_kg_check.addArg("--group");
            run_kg_check.addArg(kg.name);
            comptime var csv: []const u8 = "";
            inline for (kg.units, 0..) |u, ui| {
                if (ui > 0) csv = csv ++ ",";
                csv = csv ++ u;
            }
            run_kg_check.addArg(csv);
        }
        const kg_check_tests = addQsTest(b, "kernel-groups-check-unit-test", kg_check_mod, filters);
        const run_kg_check_tests = b.addRunArtifact(kg_check_tests);
        const nonfinite_lint_tests = addQsTest(b, "nonfinite-lint-unit-test", core_host.qs_nonfinite_lint, filters);
        const run_nonfinite_lint_tests = b.addRunArtifact(nonfinite_lint_tests);

        // Host C++14 bit-exact tests for `packages/qs_nonfinite/qs_nonfinite.h` under both strict IEEE and aggressive FP flags.
        const nf_host_safe_mod = b.createModule(.{
            .target = b.graph.host,
            .optimize = optimize,
            .link_libcpp = true,
        });
        nf_host_safe_mod.addIncludePath(b.path("packages/qs_nonfinite"));
        nf_host_safe_mod.addCSourceFile(.{
            .file = b.path("packages/qs_nonfinite/qs_nonfinite_host_test.cpp"),
            .flags = &.{ "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror" },
        });
        const run_nf_host_safe = b.addRunArtifact(b.addExecutable(.{
            .name = "qs-nonfinite-host-safe-test",
            .root_module = nf_host_safe_mod,
        }));

        const nf_host_fast_mod = b.createModule(.{
            .target = b.graph.host,
            .optimize = optimize,
            .link_libcpp = true,
        });
        nf_host_fast_mod.addIncludePath(b.path("packages/qs_nonfinite"));
        nf_host_fast_mod.addCSourceFile(.{
            .file = b.path("packages/qs_nonfinite/qs_nonfinite_host_test.cpp"),
            .flags = &.{ "-std=c++14", "-O2", "-fno-honor-nans", "-fno-honor-infinities", "-fassociative-math", "-freciprocal-math", "-Wall", "-Wextra", "-Werror" },
        });
        const run_nf_host_fast = b.addRunArtifact(b.addExecutable(.{
            .name = "qs-nonfinite-host-fast-test",
            .root_module = nf_host_fast_mod,
        }));

        const pkg_deps_step = b.step(
            "package-deps-check",
            "Verify repo-wide package-graph invariants (A1-A3) and kernel-group invariants (R1-R6) (#905)",
        );
        pkg_deps_step.dependOn(&run_kg_check.step);
        pkg_deps_step.dependOn(&run_kg_check_tests.step);
        pkg_deps_step.dependOn(&run_nonfinite_lint_tests.step);
        pkg_deps_step.dependOn(&run_nf_host_safe.step);
        pkg_deps_step.dependOn(&run_nf_host_fast.step);

        const kg_check_step = b.step(
            "kernel-groups-check",
            "Verify kernel-group unit lists (R1), backends.tsv (R2), metal_units modes (R2b), endpoints (R3), manifest deps/cycles (R4), hw trig (R5), non-finite lint (R6), and package graph (A1-A3)",
        );
        kg_check_step.dependOn(pkg_deps_step);
        // The rules that a new file breaks most often are these and zigcheck's: one command before a push runs both.
        zc_handles.step.dependOn(&run_kg_check.step);
        test_step.dependOn(pkg_deps_step);
    }
    const kg_fusion_generated_test_mod = b.createModule(.{
        .root_source_file = gen_dev_dir.path(b, "fusion_kernels.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "quickgroup_fusion_msl", .module = core.test_quickgroup_fusion_msl },
        },
    });

    const kg_nax_bf16_air_proofs_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax_bf16/air_proofs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });
    const kg_nax_int8_air_proofs_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax_int8/air_proofs.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
        },
    });

    const kg_fusion_zo_mod = b.createModule(.{
        .root_source_file = b.path("tools/fusion_zero_overhead_check.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "math_mode", .module = core_host.math_mode },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod },
            .{ .name = "quickgroup_common", .module = kg_common_host_mod },
            .{ .name = "nax_int8_graphs", .module = kg_nax_int8_graphs_host_mod },
            .{ .name = "nax_bf16_graphs", .module = kg_nax_bf16_graphs_host_mod },
            .{ .name = "nax_graphs", .module = kg_nax_graphs_host_mod },
            .{ .name = "ops_graphs", .module = kg_ops_graphs_host_mod },
            .{ .name = "llm_graphs", .module = kg_llm_graphs_host_mod },
            .{ .name = "elem_graphs", .module = kg_elem_graphs_host_mod },
            .{ .name = "nax_bf16_air_proofs", .module = kg_nax_bf16_air_proofs_mod },
            .{ .name = "nax_int8_air_proofs", .module = kg_nax_int8_air_proofs_mod },
            .{ .name = "qsgate", .module = qsgate_host_mod },
        },
    });
    const kg_fusion_zo_exe = b.addExecutable(.{
        .name = "qs-fusion-zero-overhead",
        .root_module = kg_fusion_zo_mod,
    });
    const run_kg_fusion_zo_unit = b.addRunArtifact(addQsTest(b, "qs-fusion-zero-overhead-unit-test", kg_fusion_zo_mod, filters));
    const run_kg_fusion_zo = b.addRunArtifact(kg_fusion_zo_exe);
    // Never serve zero-overhead check from cache across CI env or pinned-toolchain changes.
    run_kg_fusion_zo.has_side_effects = true;
    // Configure-time invariant: keep zero-overhead check uncached across CI env / toolchain changes.
    if (!run_kg_fusion_zo.has_side_effects) {
        @panic("qs-fusion-zero-overhead run step must stay uncached (has_side_effects == true)");
    }
    run_kg_fusion_zo.addArg(b.graph.zig_exe);
    run_kg_fusion_zo.addFileArg(b.path("scripts/ci/fetch-pinned.sh"));
    run_kg_fusion_zo.addDirectoryArg(gen_dev_dir);
    _ = run_kg_fusion_zo.addOutputFileArg("zero_overhead.ok");

    const kg_umbrellas_wf = b.addWriteFiles();
    const kg_fusion_cpp_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    kg_fusion_cpp_mod.addIncludePath(qs_kernel_h_wf.getDirectory());
    kg_fusion_cpp_mod.addIncludePath(b.path("packages/groups/common/include"));
    kg_fusion_cpp_mod.addIncludePath(gen_hdr_dir);
    inline for (KERNEL_GROUPS) |kg| {
        comptime var umbrella_src: []const u8 = "// SPDX-License-Identifier: Apache-2.0\n// AUTO-GENERATED umbrella header for " ++ kg.name ++ ".\n#pragma once\n";
        inline for (kg.units) |unit| {
            umbrella_src = umbrella_src ++ "#include \"" ++ unit ++ "\"\n";
        }
        _ = kg_umbrellas_wf.add(kg.name ++ "_all_units.h", umbrella_src);
        kg_fusion_cpp_mod.addIncludePath(b.path("packages/groups/" ++ kg.name ++ "/kernels"));
    }
    kg_fusion_cpp_mod.addIncludePath(kg_umbrellas_wf.getDirectory());
    kg_fusion_cpp_mod.addCSourceFile(.{
        .file = b.path("tools/fusion_gen_verify.cpp"),
        .flags = &.{ "-std=c++14", "-Wall", "-Wextra", "-Werror" },
    });
    const run_kg_fusion_cpp = b.addRunArtifact(b.addExecutable(.{
        .name = "qs-fusion-gen-verify",
        .root_module = kg_fusion_cpp_mod,
    }));

    // Native Zig comptime-refusal Compile checks for `quickgroup-fusion` (wired directly onto `kg_fusion_host_mod`).
    const kg_fusion_bad_graph_obj = b.addObject(.{
        .name = "qs-fusion-neg-bad-graph",
        .root_module = b.createModule(.{
            .root_source_file = b.path("packages/groups/fusion/test/bad_graph_comptime.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &.{.{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod }},
        }),
    });
    kg_fusion_bad_graph_obj.expect_errors = .{
        .contains = "KernelGroup edge invalid: parent=linear_rms_scale child=residual_add slot=act rule=rule1_role_and_arity reason=child role or in_arity not allowed in slot",
    };

    const kg_fusion_neg_wf = b.addWriteFiles();
    const kg_fusion_neg_inline_src = kg_fusion_neg_wf.add(
        "neg_max_inline_bytes.zig",
        \\const fusion = @import("quickgroup_fusion");
        \\comptime {
        \\    // RopeAppendKvParams is 12 bytes; limit 8 proves deriveRootAbiLayout's MAX_INLINE_BYTES guard fires.
        \\    _ = fusion.params.deriveRootAbiLayoutWithLimit(fusion.graphs.graph_rope_append_kv.single, .metal, 8);
        \\}
        \\pub export fn trigger() void {}
        \\
        ,
    );
    const kg_fusion_neg_inline_obj = b.addObject(.{
        .name = "qs-fusion-neg-max-inline-bytes",
        .root_module = b.createModule(.{
            .root_source_file = kg_fusion_neg_inline_src,
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &.{.{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod }},
        }),
    });
    kg_fusion_neg_inline_obj.expect_errors = .{
        .contains = "Root Params struct exceeds qs.types.MAX_INLINE_BYTES",
    };

    const kg_fusion_neg_tee_src = kg_fusion_neg_wf.add(
        "neg_tee_arity.zig",
        \\const fusion = @import("quickgroup_fusion");
        \\comptime {
        \\    var bad_store = fusion.graphs.node_x3_bf16_tee_store;
        \\    bad_store.contract.out_arity = 9;
        \\    var bad_graph = fusion.graphs.graph_x3_tee_store;
        \\    bad_graph.single.map.slots.store = &bad_store;
        \\    _ = fusion.tree.assertValidGraph(bad_graph, .fast_lossless, .metal);
        \\}
        \\pub export fn trigger() void {}
        \\
        ,
    );
    const kg_fusion_neg_tee_obj = b.addObject(.{
        .name = "qs-fusion-neg-tee-arity",
        .root_module = b.createModule(.{
            .root_source_file = kg_fusion_neg_tee_src,
            .target = b.graph.host,
            .optimize = optimize,
            .imports = &.{.{ .name = "quickgroup_fusion", .module = kg_fusion_host_mod }},
        }),
    });
    kg_fusion_neg_tee_obj.expect_errors = .{
        .contains = "tee_store must declare out_arity in 2..=8",
    };

    // Host C++14 negative checks (CheckSig, QS_HOST_ABI_CHECK, verify_row_abi; builds no Zig graph).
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
    run_kg_fusion_neg.has_side_effects = true;
    run_kg_fusion_neg.addArg(b.graph.zig_exe);
    run_kg_fusion_neg.addDirectoryArg(qs_kernel_h_wf.getDirectory());
    run_kg_fusion_neg.addDirectoryArg(b.path("packages/groups/common/include"));
    run_kg_fusion_neg.addDirectoryArg(gen_hdr_dir);
    run_kg_fusion_neg.addFileArg(b.path("packages/groups/fusion/test/neg_sig_mismatch.cpp"));
    run_kg_fusion_neg.addFileArg(b.path("tools/fusion_neg_matrix_hook_mismatch.cpp"));
    run_kg_fusion_neg.addDirectoryArg(b.path("packages/groups"));
    _ = run_kg_fusion_neg.addOutputFileArg("neg_check.ok");

    const kg_fusion_step = b.step("quickgroup-fusion-test", "Run quickgroup-fusion comptime tree, generated C++14 ABI, and zero-overhead IR tests");
    kg_fusion_step.dependOn(&run_kg_fusion.step);
    kg_fusion_step.dependOn(&run_kg_fusion_gen_unit.step);
    kg_fusion_step.dependOn(&run_kg_fusion_zo_unit.step);
    kg_fusion_step.dependOn(&run_kg_fusion_cpp.step);
    kg_fusion_step.dependOn(&kg_fusion_bad_graph_obj.step);
    kg_fusion_step.dependOn(&kg_fusion_neg_inline_obj.step);
    kg_fusion_step.dependOn(&kg_fusion_neg_tee_obj.step);
    kg_fusion_step.dependOn(&run_kg_fusion_neg.step);
    kg_fusion_step.dependOn(&run_kg_fusion_zo.step);
    test_step.dependOn(kg_fusion_step);

    // Portable .qk.hpp + composable KGDAG qs.llm kernel group host conformance tests.
    const kg_llm_graphs_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/llm/src/graphs.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
        },
    });
    const kg_llm_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/llm/test/conformance_tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickgroup_llm", .module = kg_llm_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "llm_graphs", .module = kg_llm_graphs_test_mod },
            .{ .name = "quickgroup_llm_host", .module = llm_host_test_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "op_contract", .module = op_contract_mod },
        },
    });
    const kg_llm_tests = addQsTest(b, "quickgroup-llm-test", kg_llm_test_mod, filters);
    const run_kg_llm = b.addRunArtifact(kg_llm_tests);
    const run_kg_llm_host = b.addRunArtifact(addQsTest(b, "quickgroup-llm-host-test", llm_host_test_mod, filters));
    b.step("quickgroup-llm-host-test", "Run the tests inside the quickgroup-llm-host files").dependOn(&run_kg_llm_host.step);
    const kg_llm_step = b.step("quickgroup-llm-test", "Run quickgroup-llm portable .qk.hpp ABI, host code and CPU reference tests");
    kg_llm_step.dependOn(&run_kg_llm.step);
    kg_llm_step.dependOn(&run_kg_llm_host.step);
    test_step.dependOn(kg_llm_step);

    // Single-owner foundation ops kernel group conformance tests.
    const kg_ops_graphs_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/ops/src/graphs.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
        },
    });
    const kg_ops_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/ops/test/conformance_tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_ops", .module = kg_ops_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "ops_graphs", .module = kg_ops_graphs_test_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_test_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_test_mod },
            .{ .name = "quickgroup_llm_host", .module = llm_host_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "op_contract", .module = op_contract_mod },
        },
    });
    const kg_ops_tests = addQsTest(b, "quickgroup-ops-test", kg_ops_test_mod, filters);
    const run_kg_ops = b.addRunArtifact(kg_ops_tests);
    const run_kg_ops_host = b.addRunArtifact(addQsTest(b, "quickgroup-ops-host-test", ops_host_test_mod, filters));
    b.step("quickgroup-ops-host-test", "Run the tests inside the quickgroup-ops-host files").dependOn(&run_kg_ops_host.step);
    const kg_ops_step = b.step("quickgroup-ops-test", "Run quickgroup-ops manifest, entry conformance and host code tests");
    kg_ops_step.dependOn(&run_kg_ops.step);
    kg_ops_step.dependOn(&run_kg_ops_host.step);
    test_step.dependOn(kg_ops_step);
    // Single-owner elementwise kernel group conformance tests.
    const kg_elem_graphs_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/elem/src/graphs.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
        },
    });
    const kg_elem_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/elem/test/conformance_tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_elem", .module = kg_elem_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "elem_graphs", .module = kg_elem_graphs_test_mod },
        },
    });
    const kg_elem_tests = addQsTest(b, "quickgroup-elem-test", kg_elem_test_mod, filters);
    const run_kg_elem = b.addRunArtifact(kg_elem_tests);
    const kg_elem_step = b.step("quickgroup-elem-test", "Run quickgroup-elem single-owner manifest and entry conformance tests");
    kg_elem_step.dependOn(&run_kg_elem.step);
    test_step.dependOn(kg_elem_step);

    // Single-owner Metal 4.0 NAX kernel group conformance tests.
    const kg_nax_graphs_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax/src/graphs.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
        },
    });
    const kg_nax_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax/test/conformance_tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_nax", .module = kg_nax_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "nax_graphs", .module = kg_nax_graphs_test_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
        },
    });
    const kg_nax_tests =addQsTest(b, "quickgroup-nax-test", kg_nax_test_mod, filters);
    const run_kg_nax = b.addRunArtifact(kg_nax_tests);
    const kg_nax_step = b.step("quickgroup-nax-test", "Run quickgroup-nax single-owner manifest and entry conformance tests");
    kg_nax_step.dependOn(&run_kg_nax.step);
    test_step.dependOn(kg_nax_step);
    // Portable .qk.hpp quickformats decode kernels (OCP FP8 E5M2, GGUF Q4_0, Q8_0, Q4_K).
    const kg_formats_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/formats/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickgroup_formats_msl", .module = core.quickgroup_formats_msl },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    const kg_formats_tests = addQsTest(b, "quickgroup-formats-test", kg_formats_mod, filters);
    const run_kg_formats = b.addRunArtifact(kg_formats_tests);
    const kg_formats_step = b.step("quickgroup-formats-test", "Run quickgroup-formats portable .qk.hpp ABI and support-matrix tests");
    kg_formats_step.dependOn(&run_kg_formats.step);
    test_step.dependOn(kg_formats_step);

    // Native AMD RDNA assembly sampling group (#207).
    const kg_rdna_sampling_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/rdna_sampling/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
        },
    });
    kg_rdna_sampling_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/rdna_sampling.tsv"),
    });
    const kg_rdna_sampling_tests = addQsTest(b, "quickgroup-rdna-sampling-test", kg_rdna_sampling_mod, filters);
    const run_kg_rdna_sampling = b.addRunArtifact(kg_rdna_sampling_tests);
    const kg_rdna_sampling_step = b.step("quickgroup-rdna-sampling-test", "Run quickgroup-rdna-sampling provenance, ABI, and CPU reference tests");
    kg_rdna_sampling_step.dependOn(&run_kg_rdna_sampling.step);
    test_step.dependOn(kg_rdna_sampling_step);

    // Native AMD RDNA assembly attention group (#207).
    const kg_rdna_attn_mod = b.addModule("quickgroup_rdna_attn", .{
        .root_source_file = b.path("packages/groups/rdna_attn/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
        },
    });
    kg_rdna_attn_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/rdna_attn.tsv"),
    });
    const kg_rdna_attn_tests = addQsTest(b, "quickgroup-rdna-attn-test", kg_rdna_attn_mod, filters);
    const run_kg_rdna_attn = b.addRunArtifact(kg_rdna_attn_tests);
    const kg_rdna_attn_step = b.step("quickgroup-rdna-attn-test", "Run quickgroup-rdna-attn provenance, ABI, and CPU reference tests");
    kg_rdna_attn_step.dependOn(&run_kg_rdna_attn.step);
    test_step.dependOn(kg_rdna_attn_step);

    // Native AMD RDNA assembly DFlash-2 drafter group (#207).
    const kg_rdna_drafter_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/rdna_drafter/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    kg_rdna_drafter_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/rdna_drafter.tsv"),
    });
    const kg_rdna_drafter_tests = addQsTest(b, "quickgroup-rdna-drafter-test", kg_rdna_drafter_mod, filters);
    const run_kg_rdna_drafter = b.addRunArtifact(kg_rdna_drafter_tests);
    const kg_rdna_drafter_step = b.step("quickgroup-rdna-drafter-test", "Run quickgroup-rdna-drafter provenance, ABI, and CPU reference tests");
    kg_rdna_drafter_step.dependOn(&run_kg_rdna_drafter.step);
    test_step.dependOn(kg_rdna_drafter_step);

    // Native AMD RDNA assembly recurrent / Gated DeltaNet group (#207).
    const kg_rdna_recurrent_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/rdna_recurrent/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
        },
    });
    kg_rdna_recurrent_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/rdna_recurrent.tsv"),
    });
    const kg_rdna_recurrent_tests = addQsTest(b, "quickgroup-rdna-recurrent-test", kg_rdna_recurrent_mod, filters);
    const run_kg_rdna_recurrent = b.addRunArtifact(kg_rdna_recurrent_tests);
    const kg_rdna_recurrent_step = b.step("quickgroup-rdna-recurrent-test", "Run quickgroup-rdna-recurrent provenance, ABI, and CPU reference tests");
    kg_rdna_recurrent_step.dependOn(&run_kg_rdna_recurrent.step);
    test_step.dependOn(kg_rdna_recurrent_step);

    // Native AMD RDNA assembly matmul group (#207).
    const kg_rdna_matmul_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/rdna_matmul/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    kg_rdna_matmul_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/rdna_matmul.tsv"),
    });
    const kg_rdna_matmul_tests = addQsTest(b, "quickgroup-rdna-matmul-test", kg_rdna_matmul_mod, filters);
    const run_kg_rdna_matmul = b.addRunArtifact(kg_rdna_matmul_tests);
    const kg_rdna_matmul_step = b.step("quickgroup-rdna-matmul-test", "Run quickgroup-rdna-matmul provenance, ABI, and CPU reference tests");
    kg_rdna_matmul_step.dependOn(&run_kg_rdna_matmul.step);
    test_step.dependOn(kg_rdna_matmul_step);

    // Native AMD RDNA assembly MoE group (#207).
    const kg_rdna_moe_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/rdna_moe/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = kg_common_hdr_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
        },
    });
    kg_rdna_moe_mod.addAnonymousImport("backends.tsv", .{
        .root_source_file = gen_units_dir.path(b, "backends/rdna_moe.tsv"),
    });
    const kg_rdna_moe_tests = addQsTest(b, "quickgroup-rdna-moe-test", kg_rdna_moe_mod, filters);
    const run_kg_rdna_moe = b.addRunArtifact(kg_rdna_moe_tests);
    const kg_rdna_moe_step = b.step("quickgroup-rdna-moe-test", "Run quickgroup-rdna-moe provenance, ABI, and CPU reference tests");
    kg_rdna_moe_step.dependOn(&run_kg_rdna_moe.step);
    test_step.dependOn(kg_rdna_moe_step);

    // Standalone direct-ROCr HSA parity harness for AMD RDNA kernel groups (#207, #310).
    const rdna_hsa_parity_mod = b.createModule(.{
        .root_source_file = b.path("tools/rdna_hsa_parity_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickgroup_rdna_sampling", .module = kg_rdna_sampling_mod },
            .{ .name = "quickgroup_rdna_attn", .module = kg_rdna_attn_mod },
            .{ .name = "quickgroup_rdna_recurrent", .module = kg_rdna_recurrent_mod },
            .{ .name = "quickgroup_formats", .module = kg_formats_mod },
            .{ .name = "quickformats", .module = qf_mod },
        },
    });
    const rdna_hsa_parity_exe = b.addExecutable(.{
        .name = "qs-rdna-hsa-parity",
        .root_module = rdna_hsa_parity_mod,
    });
    const install_rdna_hsa_parity = b.addInstallArtifact(rdna_hsa_parity_exe, .{});
    b.step("qs-rdna-hsa-parity", "Build standalone direct-ROCr HSA parity harness for RDNA kernel groups").dependOn(&install_rdna_hsa_parity.step);

    const rdna_hsa_parity_tests = addQsTest(b, "rdna-hsa-parity-test", rdna_hsa_parity_mod, filters);
    const run_rdna_hsa_parity_tests = b.addRunArtifact(rdna_hsa_parity_tests);
    const rdna_hsa_parity_test_step = b.step("rdna-hsa-parity-test", "Run headless mock-HSA parity harness unit tests");
    rdna_hsa_parity_test_step.dependOn(&run_rdna_hsa_parity_tests.step);

    const rdna_hint_verify_mod = b.createModule(.{
        .root_source_file = b.path("tools/rdna_hint_verify_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quickgroup_formats", .module = kg_formats_mod },
            .{ .name = "quickgroup_rdna_recurrent", .module = kg_rdna_recurrent_mod },
        },
    });
    const rdna_hint_verify_exe = b.addExecutable(.{
        .name = "qs-rdna-hint-verify",
        .root_module = rdna_hint_verify_mod,
    });
    const install_rdna_hint_verify = b.addInstallArtifact(rdna_hint_verify_exe, .{});
    b.step("qs-rdna-hint-verify", "Build live RDNA HINT2-8 direct-ROCr HSA parity and speed-gate harness").dependOn(&install_rdna_hint_verify.step);
    test_step.dependOn(rdna_hsa_parity_test_step);

    // Standalone direct-ROCr HSA unary transcendental sweep tool for RDNA (#207, #310).
    const rdna_sweep_mod = b.createModule(.{
        .root_source_file = b.path("tools/rdna_transcendental_sweep_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
        },
    });
    const rdna_sweep_exe = b.addExecutable(.{
        .name = "qs-rdna-transcendental-sweep",
        .root_module = rdna_sweep_mod,
    });
    const install_rdna_sweep = b.addInstallArtifact(rdna_sweep_exe, .{});
    b.step("qs-rdna-transcendental-sweep", "Build standalone direct-ROCr HSA unary transcendental sweep tool").dependOn(&install_rdna_sweep.step);

    const rdna_sweep_tests = addQsTest(b, "rdna-transcendental-sweep-test", rdna_sweep_mod, filters);
    const run_rdna_sweep_tests = b.addRunArtifact(rdna_sweep_tests);
    const rdna_sweep_test_step = b.step("rdna-transcendental-sweep-test", "Run headless mock-HSA unary transcendental sweep unit tests");
    rdna_sweep_test_step.dependOn(&run_rdna_sweep_tests.step);
    test_step.dependOn(rdna_sweep_test_step);

    // Host AOT Metal precompiler CLI (`zig-out/bin/qs-aot`), also exercised by scripts/test-vl-d-c-gates.sh.
    const qs_aot_exe_shared = core.qs_aot_exe.?;
    const qs_aot_install = b.addInstallArtifact(qs_aot_exe_shared, .{});
    b.step("qs-aot-build", "Build the host AOT Metal precompiler CLI (qs-aot)").dependOn(&qs_aot_install.step);
    const run_qs_aot_unit = b.addRunArtifact(addQsTest(b, "qs-aot-unit-test", qs_aot_exe_shared.root_module, filters));
    b.step("qs-aot-unit-test", "Run host AOT Metal precompiler (qs-aot) unit tests").dependOn(&run_qs_aot_unit.step);
    test_step.dependOn(&run_qs_aot_unit.step);

    // Single-owner build dump of assembled Metal unit sources, math-mode flags, and entry points (#1297).
    const run_dump_units = b.addRunArtifact(qs_aot_exe_shared);
    run_dump_units.setName("dump-metal-units");
    run_dump_units.addArg("--dump-units");
    const dump_units_dir = run_dump_units.addOutputDirectoryArg("metal_units_dump");
    const install_dump_units = b.addInstallDirectory(.{
        .source_dir = dump_units_dir,
        .install_dir = .prefix,
        .install_subdir = "metal_units_dump",
    });
    b.step("dump-metal-units", "Dump assembled Metal unit sources, compile flags, and entry points from metal_units").dependOn(&install_dump_units.step);

    // Direct 3-step Metal AOT precompiler step (identity -> probes -> metallibs), exercised by scripts/test-toolchain-identity.sh.
    const precompile_metallibs_step = b.step("precompile-metallibs", "Run the 3-step Metal AOT precompiler (identity -> probes -> metallibs)");
    if (core.precompile_step) |ps| {
        precompile_metallibs_step.dependOn(ps);
    }
    if (core.precompile_out_dir) |pod| {
        const install_precompiled = b.addInstallDirectory(.{
            .source_dir = pod,
            .install_dir = .prefix,
            .install_subdir = "precompiled_metallibs",
        });
        precompile_metallibs_step.dependOn(&install_precompiled.step);
    }
    const install_bf16_allowlist = b.addInstallFile(
        gen_units_dir.path(b, "bf16-fptrunc-allowlist.tsv"),
        "precompiled_metallibs/bf16-fptrunc-allowlist.tsv",
    );
    precompile_metallibs_step.dependOn(&install_bf16_allowlist.step);

    // Composable Apple Metal 4.0 NAX INT8 MatmulCore, MoE, GEMV, loaders, scale folds, and epilogues.
    const kg_nax_int8_mod = b.addModule("quickgroup_nax_int8", .{
        .root_source_file = b.path("packages/groups/nax_int8/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = kg_fusion_pkg_mod }},
    });
    const kg_nax_int8_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax_int8/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod }},
    });
    for ([_]*std.Build.Module{ kg_nax_int8_mod, kg_nax_int8_test_mod }) |m| {
        addKernelGroupUnitImports(b, "nax_int8", m);
    }
    _ = b.addModule("quickgroup_nax_int8_host", .{
        .root_source_file = b.path("packages/quickgroup-nax-int8-host/src/dispatch.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_catalog", .module = core.quickgroup_catalog.? },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_pkg_mod },
            .{ .name = "quickgroup_nax_int8", .module = kg_nax_int8_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_pkg_mod },
        },
    });
    const kg_nax_int8_host_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickgroup-nax-int8-host/src/dispatch.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "quickgroup_nax_int8", .module = kg_nax_int8_test_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_test_mod },
        },
    });
    const kg_nax_int8_tests = addQsTest(b, "quickgroup-nax-int8-test", kg_nax_int8_test_mod, filters);
    const run_kg_nax_int8 = b.addRunArtifact(kg_nax_int8_tests);
    const run_kg_nax_int8_host = b.addRunArtifact(addQsTest(b, "quickgroup-nax-int8-host-test", kg_nax_int8_host_test_mod, filters));
    b.step("quickgroup-nax-int8-host-test", "Run the tests inside the quickgroup-nax-int8-host files").dependOn(&run_kg_nax_int8_host.step);
    const kg_nax_int8_step = b.step("quickgroup-nax-int8-test", "Run quickgroup-nax-int8 composable NAX INT8 contract, header and host code tests");
    kg_nax_int8_step.dependOn(&run_kg_nax_int8.step);
    kg_nax_int8_step.dependOn(&run_kg_nax_int8_host.step);
    test_step.dependOn(kg_nax_int8_step);

    // Composable Apple Metal 4.0 NAX BF16 MatmulCore kernel group.
    const kg_nax_bf16_mod = b.addModule("quickgroup_nax_bf16", .{
        .root_source_file = b.path("packages/groups/nax_bf16/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = kg_fusion_pkg_mod }},
    });
    const kg_nax_bf16_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/groups/nax_bf16/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod }},
    });
    for ([_]*std.Build.Module{ kg_nax_bf16_mod, kg_nax_bf16_test_mod }) |m| {
        addKernelGroupUnitImports(b, "nax_bf16", m);
    }
    _ = b.addModule("quickgroup_nax_bf16_host", .{
        .root_source_file = b.path("packages/quickgroup-nax-bf16-host/src/dispatch.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_catalog", .module = core.quickgroup_catalog.? },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_pkg_mod },
            .{ .name = "quickgroup_nax_bf16", .module = kg_nax_bf16_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_pkg_mod },
        },
    });
    const kg_nax_bf16_host_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickgroup-nax-bf16-host/src/dispatch.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "backend_plugin_export", .module = core.backend_plugin_export_test },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "quickgroup_nax_bf16", .module = kg_nax_bf16_test_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_test_mod },
        },
    });
    const kg_nax_bf16_tests = addQsTest(b, "quickgroup-nax-bf16-test", kg_nax_bf16_test_mod, filters);
    const run_kg_nax_bf16 = b.addRunArtifact(kg_nax_bf16_tests);
    const run_kg_nax_bf16_host = b.addRunArtifact(addQsTest(b, "quickgroup-nax-bf16-host-test", kg_nax_bf16_host_test_mod, filters));
    b.step("quickgroup-nax-bf16-host-test", "Run the tests inside the quickgroup-nax-bf16-host files").dependOn(&run_kg_nax_bf16_host.step);
    const kg_nax_bf16_step = b.step("quickgroup-nax-bf16-test", "Run quickgroup-nax-bf16 composable NAX BF16 MatmulCore contract, ABI and host code tests");
    kg_nax_bf16_step.dependOn(&run_kg_nax_bf16.step);
    kg_nax_bf16_step.dependOn(&run_kg_nax_bf16_host.step);
    test_step.dependOn(kg_nax_bf16_step);

    // Test-only helpers (GPU kernel test operands, GPU test helpers, counting mock backend).
    // Wired ONLY into test artifacts (never imported by `src/root.zig` or served builds).
    const qs_test_support_mod = b.createModule(.{
        .root_source_file = b.path("packages/qs_test_support/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_test_mod },
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
        },
    });
    qs_test_support_mod.addAnonymousImport("parity_host_dependent.tsv", .{ .root_source_file = b.path("scripts/abi/parity-host-dependent.tsv") });
    op_contract_test_mod.addImport("qs_test_support", qs_test_support_mod);
    qllm_suite_mod.addImport("qs_test_support", qs_test_support_mod);
    qmlx_suite_mod.addImport("qs_test_support", qs_test_support_mod);
    kg_llm_test_mod.addImport("qs_test_support", qs_test_support_mod);
    kg_ops_test_mod.addImport("qs_test_support", qs_test_support_mod);
    const qs_test_support_tests = addQsTest(b, "qs-test-support-test", qs_test_support_mod, filters);
    const run_qs_test_support = b.addRunArtifact(qs_test_support_tests);
    const qs_test_support_step = b.step("qs-test-support-test", "Run qs_test_support headless CPU self-tests (PD1/PD2/PD3)");
    qs_test_support_step.dependOn(&run_qs_test_support.step);
    test_step.dependOn(qs_test_support_step);

    // Test-only precompiled `.metallib` fixture for fc-specialize GPU tests (T3-T5),
    // built through the existing `qs-aot --test-unit` pipeline (never linked into production).
    const fc_probe_metallib_mod: *std.Build.Module = if (core.precompile_base_record != null and core.precompile_probe_record != null and core.qs_aot_exe != null) blk: {
        const run_fc_aot = b.addRunArtifact(core.qs_aot_exe.?);
        run_fc_aot.setName("precompile-fc-probe-metallib");
        const fc_out_dir = run_fc_aot.addOutputDirectoryArg("fc_probe_metallib");
        run_fc_aot.addArg("--identity-file");
        run_fc_aot.addFileArg(core.precompile_base_record.?);
        run_fc_aot.addArg("--probe-file");
        run_fc_aot.addFileArg(core.precompile_probe_record.?);
        run_fc_aot.addArg("--test-unit");
        run_fc_aot.addPrefixedFileArg("fc_probe.metal:fast:metal3_2:", b.path("packages/quickgroup-catalog/test/gpu/fixtures/fc_probe.metal"));
        break :blk b.createModule(.{
            .root_source_file = fc_out_dir.path(b, "precompiled_metallibs.zig"),
            .target = target,
            .optimize = optimize,
        });
    } else core.precompiled_metallibs; // same empty stub; a second byte-identical copy is one file in two modules

    // Remote Apple Silicon GPU verification suite (Metal + Metal 4.0 NAX MPP).
    const gpu_test_mod = b.createModule(.{
        .root_source_file = b.path("gpu_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickgroup_catalog", .module = core.test_quickgroup_catalog.? },
            .{ .name = "qs_test_support", .module = qs_test_support_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "quickllm", .module = qllm_test_pkg_mod },
            .{ .name = "quickgroup_llm_host", .module = llm_host_test_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_test_mod },
            .{ .name = "quickcache", .module = core.quickcache },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "quickweights", .module = qw_test_pkg_mod },
            .{ .name = "quickgroup_common", .module = kg_common_mod },
            .{ .name = "quickgroup_common_header", .module = core.quickgroup_common_header },
            .{ .name = "quickgroup_elem", .module = core.quickgroup_elem },
            .{ .name = "quickgroup_fusion", .module = kg_fusion_test_pkg_mod },
            .{ .name = "quickgroup_elem", .module = kg_elem_mod },
            .{ .name = "quickgroup_llm", .module = kg_llm_mod },
            .{ .name = "quickgroup_ops", .module = kg_ops_mod },
            .{ .name = "quickgroup_formats", .module = kg_formats_mod },
            .{ .name = "quickgroup_nax_bf16", .module = kg_nax_bf16_test_mod },
            .{ .name = "quickgroup_nax_int8", .module = kg_nax_int8_test_mod },
            .{ .name = "quickgroup_nax_bf16_host", .module = kg_nax_bf16_host_test_mod },
            .{ .name = "quickgroup_nax_int8_host", .module = kg_nax_int8_host_test_mod },
            .{ .name = "quickformats", .module = qf_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qs_fusion_generated", .module = kg_fusion_generated_test_mod },
            .{ .name = "precompiled_metallibs", .module = core.test_precompiled_metallibs },
            .{ .name = "fc_probe_metallib", .module = fc_probe_metallib_mod },
        },
    });
    gpu_test_mod.addAnonymousImport("fusion_map_core_qkh", .{ .root_source_file = b.path("packages/groups/fusion/kernels/map_core.qkh.hpp") });
    gpu_test_mod.addAnonymousImport("fusion_smoke_bf16_hooks_qkh", .{ .root_source_file = b.path("packages/groups/fusion/kernels/smoke_bf16_hooks.qkh.hpp") });
    gpu_test_mod.addAnonymousImport("kernel_gpu_coverage.tsv", .{ .root_source_file = b.path("tools/zigcheck/kernel_gpu_coverage.tsv") });
    const gpu_tests = addQsTest(b, "quicksilver-gpu-test", gpu_test_mod, filters);
    // All tests share one process: this runner drops the stored `mlx_*` error before each of them.
    gpu_tests.test_runner = .{ .path = b.path("scripts/ci/gpu_test_runner.zig"), .mode = .server };
    const gpu_build_step = b.step("gpu-test-build", "Build the Apple Silicon Metal GPU test binary");
    const install_gpu = b.addInstallArtifact(gpu_tests, .{});
    gpu_build_step.dependOn(&install_gpu.step);

    const gpu_step = b.step("gpu-test", "Run live Apple Silicon Metal + NAX GPU verification tests");
    gpu_step.dependOn(&b.addRunArtifact(gpu_tests).step);

    // §6 GPU runtime autorelease-pool measurement test (#906): 2 isolated processes
    // (default / MTL_DEBUG_LAYER=1), coalescing disabled.
    const objc_pool_gpu_step = b.step("objc-pool-gpu-test", "Run 2-process objc_pool HOT zero-autorelease GPU measurement suite (#906)");
    if (target.result.os.tag == .macos) {
        const op_gpu_opts_default = b.addOptions();
        op_gpu_opts_default.addOption(bool, "expect_debug_layer", false);
        const op_gpu_opts_dbg = b.addOptions();
        op_gpu_opts_dbg.addOption(bool, "expect_debug_layer", true);

        const op_gpu_mod = b.createModule(.{
            .root_source_file = b.path("src/gpu_tests/objc_pool_runtime_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_test_mod },
                .{ .name = "objc_pool", .module = core.objc_pool },
                .{ .name = "objc_pool_gpu_opts", .module = op_gpu_opts_default.createModule() },
            },
        });
        const op_gpu_exe = addQsTest(b, "objc-pool-gpu-test", op_gpu_mod, filters);
        const op_gpu_dbg_mod = b.createModule(.{
            .root_source_file = b.path("src/gpu_tests/objc_pool_runtime_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_test_mod },
                .{ .name = "objc_pool", .module = core.objc_pool },
                .{ .name = "objc_pool_gpu_opts", .module = op_gpu_opts_dbg.createModule() },
            },
        });
        const op_gpu_dbg_exe = addQsTest(b, "objc-pool-gpu-test-dbg", op_gpu_dbg_mod, filters);
        gpu_build_step.dependOn(&b.addInstallArtifact(op_gpu_exe, .{}).step);
        gpu_build_step.dependOn(&b.addInstallArtifact(op_gpu_dbg_exe, .{}).step);

        const op_gpu_cfgs = [_]?[]const u8{ null, "1" };
        for (op_gpu_cfgs) |debug_layer| {
            const exe = if (debug_layer != null) op_gpu_dbg_exe else op_gpu_exe;
            const run = b.addRunArtifact(exe);
            run.setEnvironmentVariable("OBJC_DISABLE_AUTORELEASE_COALESCING", "YES");
            run.setEnvironmentVariable("OBJC_DISABLE_AUTORELEASE_COALESCING_LRU", "YES");
            if (debug_layer) |dl| {
                run.setEnvironmentVariable("MTL_DEBUG_LAYER", dl);
            }
            run.has_side_effects = true;
            objc_pool_gpu_step.dependOn(&run.step);
        }
        gpu_step.dependOn(objc_pool_gpu_step);
    }

    // Quantized mlx_* admission rows (#579): one process per row, so a row that panics fails alone.
    const quant_rows_exe = b.addExecutable(.{
        .name = "qs-quant-admit-rows",
        .root_module = b.createModule(.{
            .root_source_file = b.path("packages/quickmlx/test/quant_admit_rows.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickmlx", .module = qmlx_mod },
            },
        }),
    });
    gpu_build_step.dependOn(&b.addInstallArtifact(quant_rows_exe, .{}).step);
    const run_quant_rows = b.addRunArtifact(quant_rows_exe);
    run_quant_rows.has_side_effects = true;
    if (b.option([]const u8, "qs-rows", "Run only the quant admission rows whose id contains this text")) |rows_filter| {
        run_quant_rows.addArg(rows_filter);
    }
    b.step("quant-admit-test", "Run the quantized mlx_* admission rows, one process per row").dependOn(&run_quant_rows.step);
    if (filters.len == 0) gpu_step.dependOn(&run_quant_rows.step);

    const cuda_driver_test_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda_driver_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_test_mod }},
    });
    const cuda_driver_tests = addQsTest(b, "quicksilver-cuda-driver-test", cuda_driver_test_mod, filters);
    const cuda_build_step = b.step("cuda-driver-test-build", "Build the opt-in CUDA driver test binary");
    cuda_build_step.dependOn(&b.addInstallArtifact(cuda_driver_tests, .{}).step);
    const cuda_step = b.step("cuda-driver-test", "Run live CUDA driver verification tests");
    cuda_step.dependOn(&b.addRunArtifact(cuda_driver_tests).step);

    // Optional standalone C ABI library (`zig build lib [-Dexport-mlx-abi=true]`).
    const opts = b.addOptions();
    opts.addOption(bool, "export_mlx_abi", export_mlx_abi);

    // Delegate shared-library export-list linking to the single owner in `packages/quickdevice/build.zig`
    // (#863, Part of #562; handles native macOS `-exported_symbols_list` + deployment target minos
    // + module-derived frameworks, Linux `--version-script`, and plain-Zig fallback off macOS).
    const lib_builder = struct {
        const prefixes_ext = [_][]const u8{"qs_"};
        const prefixes_mlx = [_][]const u8{ "qs_", "mlx_" };

        fn buildShared(
            builder: *std.Build,
            archive_name: []const u8,
            mod: *std.Build.Module,
            tgt: std.Build.ResolvedTarget,
            opt: std.builtin.OptimizeMode,
            with_mlx_abi: bool,
        ) std.Build.LazyPath {
            return quickdevice_build.buildExportControlledSharedLib(
                builder,
                "quicksilver",
                archive_name,
                mod,
                tgt,
                opt,
                if (with_mlx_abi) &prefixes_mlx else &prefixes_ext,
            );
        }
    };

    const core_c_abi_mod = b.createModule(.{
        .root_source_file = b.path("src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip_lib,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    const c_abi_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip_lib,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "core_c_abi", .module = core_c_abi_mod },
            .{ .name = "build_options", .module = opts.createModule() },
        },
    });
    const install_root_license = b.addInstallFile(b.path("LICENSE"), "LICENSE");
    const install_mlx_license = b.addInstallFile(b.path("THIRD-PARTY-MLX.txt"), "THIRD-PARTY-MLX.txt");
    const lib_path = lib_builder.buildShared(b, "quicksilver_shared_obj", c_abi_mod, target, optimize, export_mlx_abi);
    const lib_filename = b.fmt("libquicksilver{s}", .{target.result.dynamicLibSuffix()});
    const lib_step = b.step("lib", "Build libquicksilver.dylib (C ABI: qs_ext_* + optional drop-in mlx_*)");
    lib_step.dependOn(&b.addInstallFileWithDir(lib_path, .lib, lib_filename).step);
    lib_step.dependOn(&install_root_license.step);
    lib_step.dependOn(&install_mlx_license.step);

    const c_abi_test_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "core_c_abi", .module = core_c_abi_test_mod },
            .{ .name = "build_options", .module = opts.createModule() },
        },
    });
    c_abi_test_mod.addAnonymousImport("mlx-c.tsv", .{ .root_source_file = b.path("scripts/abi/mlx-c.tsv") });
    const c_abi_tests = addQsTest(b, "quicksilver-c-abi-test", c_abi_test_mod, filters);
    const run_c_abi_tests = b.addRunArtifact(c_abi_tests);
    test_step.dependOn(&run_c_abi_tests.step);

    // Per-export C-ABI last-error tests + build-time artifact symbol audit for `libquicksilver`.
    const ext_cabi_test_opts = b.addOptions();
    ext_cabi_test_opts.addOption(bool, "export_mlx_abi", false);
    const ext_cabi_audit_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "core_c_abi", .module = core_c_abi_mod },
            .{ .name = "build_options", .module = ext_cabi_test_opts.createModule() },
        },
    });
    const mlx_cabi_audit_opts = b.addOptions();
    mlx_cabi_audit_opts.addOption(bool, "export_mlx_abi", true);
    const mlx_cabi_audit_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "core_c_abi", .module = core_c_abi_mod },
            .{ .name = "build_options", .module = mlx_cabi_audit_opts.createModule() },
        },
    });
    const ext_cabi_test_cabi_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/src/c_abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "core_c_abi", .module = core_c_abi_test_mod },
            .{ .name = "build_options", .module = ext_cabi_test_opts.createModule() },
        },
    });
    const ext_cabi_tests_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/test/ext_cabi_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_test_mod },
            .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "c_abi", .module = core_c_abi_test_mod },
            .{ .name = "mlx_c_abi", .module = ext_cabi_test_cabi_mod },
        },
    });
    const ext_cabi_tests = addQsTest(b, "ext-cabi-test", ext_cabi_tests_mod, filters);
    test_step.dependOn(&b.addRunArtifact(ext_cabi_tests).step);

    const ext_audit_lib_path = if (!export_mlx_abi)
        lib_path
    else
        lib_builder.buildShared(b, "quicksilver_ext_audit_obj", ext_cabi_audit_mod, target, optimize, false);
    const mlx_audit_lib_path = if (export_mlx_abi)
        lib_path
    else
        lib_builder.buildShared(b, "quicksilver_mlx_audit_obj", mlx_cabi_audit_mod, target, optimize, true);

    const ext_h_tc = b.addTranslateC(.{
        .root_source_file = b.path("include/quicksilver_ext.h"),
        .target = target,
        .optimize = optimize,
    });
    const ext_cabi_audit_tool_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/src/cabi_audit_tool.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cabi_error", .module = cabi_error_mod },
            .{ .name = "c_abi", .module = core_c_abi_mod },
            .{ .name = "mlx_c_abi", .module = ext_cabi_audit_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quicksilver_ext_c", .module = ext_h_tc.createModule() },
        },
    });
    const ext_cabi_audit_exe = b.addExecutable(.{
        .name = "ext-cabi-audit",
        .root_module = ext_cabi_audit_tool_mod,
    });
    const ext_cabi_audit_unit_tests = addQsTest(b, "ext-cabi-audit-test", ext_cabi_audit_tool_mod, filters);
    const run_ext_cabi_audit_unit_tests = b.addRunArtifact(ext_cabi_audit_unit_tests);
    test_step.dependOn(&run_ext_cabi_audit_unit_tests.step);
    const run_ext_cabi_audit = b.addRunArtifact(ext_cabi_audit_exe);
    run_ext_cabi_audit.addFileArg(ext_audit_lib_path);
    run_ext_cabi_audit.addFileArg(b.path("src/c_abi.zig"));
    run_ext_cabi_audit.addFileArg(b.path("packages/quickmlx/src/c_abi.zig"));
    run_ext_cabi_audit.addFileArg(b.path("include/quicksilver.h"));
    run_ext_cabi_audit.addFileArg(b.path("include/quicksilver_ext.h"));
    run_ext_cabi_audit.addFileArg(b.path("include/quicksilver_backend.h"));
    run_ext_cabi_audit.addDirectoryArg(b.path("src/ext"));
    test_step.dependOn(&run_ext_cabi_audit.step);

    // Audit the `-Dexport-mlx-abi=true` artifact too (#863): fails on any defined global export
    // (text OR data, including `___dso_handle` / `__mh_dylib_header`) outside `qs_*` and `mlx_*`.
    const run_mlx_cabi_audit = b.addRunArtifact(ext_cabi_audit_exe);
    run_mlx_cabi_audit.addFileArg(mlx_audit_lib_path);
    run_mlx_cabi_audit.addFileArg(b.path("src/c_abi.zig"));
    run_mlx_cabi_audit.addFileArg(b.path("packages/quickmlx/src/c_abi.zig"));
    run_mlx_cabi_audit.addFileArg(b.path("include/quicksilver.h"));
    run_mlx_cabi_audit.addFileArg(b.path("include/quicksilver_ext.h"));
    run_mlx_cabi_audit.addFileArg(b.path("include/quicksilver_backend.h"));
    run_mlx_cabi_audit.addDirectoryArg(b.path("src/ext"));
    run_mlx_cabi_audit.addArg("--mlx-abi");
    test_step.dependOn(&run_mlx_cabi_audit.step);
    const cabi_audit_step = b.step("cabi-audit", "Audit libquicksilver (default and -Dexport-mlx-abi=true) and libquickengine exported symbols");
    cabi_audit_step.dependOn(&run_c_abi_tests.step);
    cabi_audit_step.dependOn(&run_ext_cabi_audit_unit_tests.step);
    cabi_audit_step.dependOn(&run_ext_cabi_audit.step);
    cabi_audit_step.dependOn(&run_mlx_cabi_audit.step);

    // #339 Test 5: audit `libquickengine` shared library via `nm` so `qs_engine_unregister_model`
    // (or any unaudited symbol) can never be re-exported.
    const quickengine_audit_lib = b.addLibrary(.{
        .name = "quickengine_audit",
        .linkage = .dynamic,
        .root_module = qe_mod,
    });
    const run_qe_cabi_audit = b.addRunArtifact(ext_cabi_audit_exe);
    run_qe_cabi_audit.addArg("--quickengine");
    run_qe_cabi_audit.addArtifactArg(quickengine_audit_lib);
    test_step.dependOn(&run_qe_cabi_audit.step);
    cabi_audit_step.dependOn(&run_qe_cabi_audit.step);

    // Negative fixture (#339 Test 5): a shared library exporting `qs_engine_unregister_model`
    // must fail `ext-cabi-audit --quickengine` with exit code 1.
    const qe_rogue_wf = b.addWriteFiles();
    const qe_rogue_src = qe_rogue_wf.add(
        "qe_rogue_unregister.zig",
        \\pub export fn qs_engine_unregister_model() callconv(.c) c_int { return 0; }
        \\
    );
    const qe_rogue_lib = b.addLibrary(.{
        .name = "quickengine_rogue_unregister_fixture",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = qe_rogue_src,
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_qe_cabi_audit_neg = b.addRunArtifact(ext_cabi_audit_exe);
    run_qe_cabi_audit_neg.addArg("--quickengine");
    run_qe_cabi_audit_neg.addArtifactArg(qe_rogue_lib);
    run_qe_cabi_audit_neg.expectExitCode(1);
    run_qe_cabi_audit_neg.expectStdErrMatch("qs_engine_unregister_model");
    test_step.dependOn(&run_qe_cabi_audit_neg.step);
    cabi_audit_step.dependOn(&run_qe_cabi_audit_neg.step);

    // Negative fixtures proving `ext-cabi-audit` executes its `nm` symbol-table check on both
    // rogue text symbols (kills c5) and rogue data symbols such as `___dso_handle` (#863).
    const rogue_audit_wf = b.addWriteFiles();
    const rogue_audit_src = rogue_audit_wf.add(
        "rogue_export.zig",
        "pub export fn qs_rogue_unaudited_symbol() callconv(.c) void {}\n",
    );
    const rogue_audit_lib_path = lib_builder.buildShared(
        b,
        "quicksilver_rogue_audit_obj",
        b.createModule(.{
            .root_source_file = rogue_audit_src,
            .target = target,
            .optimize = optimize,
        }),
        target,
        optimize,
        false,
    );
    const run_ext_cabi_audit_neg = b.addRunArtifact(ext_cabi_audit_exe);
    run_ext_cabi_audit_neg.addFileArg(rogue_audit_lib_path);
    run_ext_cabi_audit_neg.addFileArg(b.path("src/c_abi.zig"));
    run_ext_cabi_audit_neg.addFileArg(b.path("packages/quickmlx/src/c_abi.zig"));
    run_ext_cabi_audit_neg.addFileArg(b.path("include/quicksilver.h"));
    run_ext_cabi_audit_neg.addFileArg(b.path("include/quicksilver_ext.h"));
    run_ext_cabi_audit_neg.addFileArg(b.path("include/quicksilver_backend.h"));
    run_ext_cabi_audit_neg.addDirectoryArg(b.path("src/ext"));
    run_ext_cabi_audit_neg.expectExitCode(1);
    run_ext_cabi_audit_neg.expectStdErrMatch("qs_rogue_unaudited_symbol");
    test_step.dependOn(&run_ext_cabi_audit_neg.step);
    cabi_audit_step.dependOn(&run_ext_cabi_audit_neg.step);

    const rogue_data_src = rogue_audit_wf.add(
        "rogue_data_export.zig",
        "pub export var rogue_dso_handle: usize = 1;\n",
    );
    const rogue_data_lib = b.addLibrary(.{
        .name = "quicksilver_rogue_data_audit_fixture",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = rogue_data_src,
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_mlx_cabi_audit_neg = b.addRunArtifact(ext_cabi_audit_exe);
    run_mlx_cabi_audit_neg.addArtifactArg(rogue_data_lib);
    run_mlx_cabi_audit_neg.addFileArg(b.path("src/c_abi.zig"));
    run_mlx_cabi_audit_neg.addFileArg(b.path("packages/quickmlx/src/c_abi.zig"));
    run_mlx_cabi_audit_neg.addFileArg(b.path("include/quicksilver.h"));
    run_mlx_cabi_audit_neg.addFileArg(b.path("include/quicksilver_ext.h"));
    run_mlx_cabi_audit_neg.addFileArg(b.path("include/quicksilver_backend.h"));
    run_mlx_cabi_audit_neg.addDirectoryArg(b.path("src/ext"));
    run_mlx_cabi_audit_neg.addArg("--mlx-abi");
    run_mlx_cabi_audit_neg.expectExitCode(1);
    run_mlx_cabi_audit_neg.expectStdErrMatch("UnexpectedArtifactSymbol");
    test_step.dependOn(&run_mlx_cabi_audit_neg.step);
    cabi_audit_step.dependOn(&run_mlx_cabi_audit_neg.step);

    // Negative fixture (#1484): a macOS dylib that defines a forbidden math symbol (here Zig's
    // bundled compiler_rt private `_expf` / `___divsc3`) must make `ext-cabi-audit` exit 1.
    if (target.result.os.tag == .macos and b.graph.host.result.os.tag == .macos) {
        const rogue_math_src = rogue_audit_wf.add(
            "rogue_math_plant.zig",
            \\pub export fn qs_math_plant(x: f32) callconv(.c) f32 {
            \\    return @exp(x);
            \\}
            \\
        );
        const rogue_math_lib = b.addLibrary(.{
            .name = "quicksilver_rogue_math_audit_fixture",
            .linkage = .dynamic,
            .root_module = b.createModule(.{
                .root_source_file = rogue_math_src,
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            }),
        });
        rogue_math_lib.bundle_compiler_rt = true;
        const run_math_audit_neg = b.addRunArtifact(ext_cabi_audit_exe);
        run_math_audit_neg.addArg("--math-audit-only");
        run_math_audit_neg.addArtifactArg(rogue_math_lib);
        run_math_audit_neg.expectExitCode(1);
        run_math_audit_neg.expectStdErrMatch("ForbiddenDefinedMathSymbol");
        test_step.dependOn(&run_math_audit_neg.step);
        cabi_audit_step.dependOn(&run_math_audit_neg.step);

        // Positive proof (#1484): core quicksilver CPU/C-ABI test binaries must disable
        // `bundle_compiler_rt` and pass `--math-audit-only` (zero defined libm/complex symbols,
        // proving exp/sin/log/__mulsc3 resolve to Apple libSystem identically to libquicksilver.dylib).
        const audited_test_bins = [_]*std.Build.Step.Compile{
            cpu_tests,
            qw_core_tests,
            core_unit_tests,
            qmlx_unit_tests,
            qmlx_suite_tests,
            c_abi_tests,
            ext_cabi_tests,
        };
        for (audited_test_bins) |tb| {
            if (tb.bundle_compiler_rt != false) {
                @panic("quicksilver macOS test binary must disable bundle_compiler_rt");
            }
            const run_test_math_audit = b.addRunArtifact(ext_cabi_audit_exe);
            run_test_math_audit.addArg("--math-audit-only");
            run_test_math_audit.addArtifactArg(tb);
            test_step.dependOn(&run_test_math_audit.step);
            if (tb == c_abi_tests) {
                cabi_audit_step.dependOn(&run_test_math_audit.step);
            }
        }
        if (gpu_tests.bundle_compiler_rt != false) {
            @panic("quicksilver-gpu-test must disable bundle_compiler_rt on macOS");
        }
        if (abi_facts_tests.bundle_compiler_rt != null or
            qe_unit_tests.bundle_compiler_rt != null or
            qe_tests.bundle_compiler_rt != null)
        {
            @panic("non-quicksilver macOS package tests must keep default compiler_rt");
        }
    }

    // Header parity negative fixtures (#337): stale `qs_mlx_*` prototype and missing `qs_mlx_*`
    // prototype in `quicksilver_ext.h` must each make `ext-cabi-audit` exit 1.
    const ext_hdr_neg_wf = b.addWriteFiles();
    const stale_qs_mlx_h = ext_hdr_neg_wf.add(
        "quicksilver_ext_stale.h",
        "int qs_ext_init_backend(int backend_kind);\nvoid qs_mlx_stale_prototype(void);\n",
    );
    const run_ext_hdr_stale_neg = b.addRunArtifact(ext_cabi_audit_exe);
    run_ext_hdr_stale_neg.addFileArg(ext_audit_lib_path);
    run_ext_hdr_stale_neg.addFileArg(b.path("src/c_abi.zig"));
    run_ext_hdr_stale_neg.addFileArg(b.path("packages/quickmlx/src/c_abi.zig"));
    run_ext_hdr_stale_neg.addFileArg(b.path("include/quicksilver.h"));
    run_ext_hdr_stale_neg.addFileArg(stale_qs_mlx_h);
    run_ext_hdr_stale_neg.addFileArg(b.path("include/quicksilver_backend.h"));
    run_ext_hdr_stale_neg.addDirectoryArg(b.path("src/ext"));
    run_ext_hdr_stale_neg.expectExitCode(1);
    run_ext_hdr_stale_neg.expectStdErrMatch("UnexpectedHeaderExport");
    test_step.dependOn(&run_ext_hdr_stale_neg.step);
    cabi_audit_step.dependOn(&run_ext_hdr_stale_neg.step);

    const missing_qs_mlx_h = ext_hdr_neg_wf.add(
        "quicksilver_ext_missing.h",
        \\int qs_ext_init_backend(int backend_kind);
        \\int qs_ext_shutdown(void);
        \\const char* qs_ext_last_error(void);
        \\int qs_ext_set_math_order(int math_order);
        \\int qs_ext_get_math_order(void);
        \\size_t qs_mlx_prewarm_pool(size_t budget_bytes);
        \\uint32_t qs_mlx_set_stream_cb_dispatches(uint32_t max_dispatches);
        \\int qs_mlx_fast_metal_kernel_set_write_mask(void* kernel_ctx, uint32_t write_in_mask);
        \\void* qs_ext_arena_create(size_t capacity_bytes);
        \\void qs_ext_arena_destroy(void* arena);
        \\void qs_ext_arena_reset(void* arena);
        \\size_t qs_ext_arena_used(void* arena);
        \\size_t qs_ext_arena_high_water(void* arena);
        \\void* qs_ext_graph_create(void);
        \\void qs_ext_graph_destroy(void* graph);
        \\size_t qs_ext_graph_cmd_count(void* graph);
        \\int qs_ext_register_op(const void* desc);
        \\int qs_ext_freeze(void);
        \\int qs_ext_has_op(const char* name);
        \\int qs_ext_invoke_op(const char* name, void* ctx);
        \\int qs_ext_list_ops(char* out_buf, size_t buf_cap, size_t* out_count, size_t* out_required_bytes);
        \\int qs_ext_op_count(size_t* out_count);
        \\
    );
    const run_ext_hdr_missing_neg = b.addRunArtifact(ext_cabi_audit_exe);
    run_ext_hdr_missing_neg.addFileArg(ext_audit_lib_path);
    run_ext_hdr_missing_neg.addFileArg(b.path("src/c_abi.zig"));
    run_ext_hdr_missing_neg.addFileArg(b.path("packages/quickmlx/src/c_abi.zig"));
    run_ext_hdr_missing_neg.addFileArg(b.path("include/quicksilver.h"));
    run_ext_hdr_missing_neg.addFileArg(missing_qs_mlx_h);
    run_ext_hdr_missing_neg.addFileArg(b.path("include/quicksilver_backend.h"));
    run_ext_hdr_missing_neg.addDirectoryArg(b.path("src/ext"));
    run_ext_hdr_missing_neg.expectExitCode(1);
    run_ext_hdr_missing_neg.expectStdErrMatch("MissingHeaderExport");
    test_step.dependOn(&run_ext_hdr_missing_neg.step);
    cabi_audit_step.dependOn(&run_ext_hdr_missing_neg.step);

    // macOS deployment-target minos check (#863): proves `buildExportControlledSharedLib` honours
    // `-Dtarget=aarch64-macos.15.0` (required by `scripts/package-qpk.sh` / `test-package-qpk.sh`)
    // instead of falling back to host clang's default deployment target.
    if (target.result.os.tag == .macos and b.graph.host.result.os.tag == .macos) {
        const minos15_target = b.resolveTargetQuery(.{
            .cpu_arch = target.result.cpu.arch,
            .os_tag = .macos,
            .os_version_min = .{ .semver = .{ .major = 15, .minor = 0, .patch = 0 } },
        });
        const minos15_wf = b.addWriteFiles();
        const minos15_src = minos15_wf.add(
            "minos15_probe.zig",
            "pub export fn qs_minos15_probe() callconv(.c) u32 { return 1; }\n",
        );
        const minos15_lib = quickdevice_build.buildExportControlledSharedLib(
            b,
            "quicksilver_minos15_probe",
            "quicksilver_minos15_probe_obj",
            b.createModule(.{
                .root_source_file = minos15_src,
                .target = minos15_target,
                .optimize = optimize,
            }),
            minos15_target,
            optimize,
            &.{"qs_"},
        );
        const otool_cmd = b.addSystemCommand(&.{ "/usr/bin/otool", "-l" });
        otool_cmd.addFileArg(minos15_lib);
        otool_cmd.expectStdOutMatch("minos 15.0");
        cabi_audit_step.dependOn(&otool_cmd.step);
        test_step.dependOn(&otool_cmd.step);

        // `otool -L` prints the dylib's own LC_ID_DYLIB line with both versions
        // together, unlike `otool -l` where `libSystem`'s LC_LOAD_DYLIB also
        // contains `compatibility version 1.0.0` and would mask a dropped flag.
        const otool_id_cmd = b.addSystemCommand(&.{ "/usr/bin/otool", "-L" });
        otool_id_cmd.addFileArg(minos15_lib);
        otool_id_cmd.expectStdOutMatch(
            "@rpath/libquicksilver_minos15_probe.dylib (compatibility version 1.0.0, current version 1.0.0)",
        );
        cabi_audit_step.dependOn(&otool_id_cmd.step);
        test_step.dependOn(&otool_id_cmd.step);

        // Transitive framework, `-L` library-path, and `.needed = true` regression probe:
        // root module imports a child module declaring:
        //   - `linkFramework("IOKit", .{ .needed = true })` (requires `-Wl,-needed_framework,IOKit`,
        //     not clang-rejected `-needed_framework`)
        //   - `linkFramework("CoreFoundation", .{})`
        //   - `addLibraryPath(...)` + `linkSystemLibrary("qs_lp_probe", .{ .needed = true })`
        //     (requires `-L<dir>` forwarding and `-Wl,-needed-lqs_lp_probe`)
        // Fails at link time if `buildExportControlledSharedLib` drops transitive module
        // declarations, emits invalid clang driver flags, or omits `-L` search paths.
        const fw_probe_wf = b.addWriteFiles();
        const lp_probe_src = fw_probe_wf.add(
            "lp_probe.zig",
            \\pub export fn qs_lp_probe_sym() callconv(.c) usize {
            \\    return 7;
            \\}
            \\
            ,
        );
        const lp_probe_mod = b.createModule(.{
            .root_source_file = lp_probe_src,
            .target = target,
            .optimize = optimize,
        });
        const lp_probe_lib = b.addLibrary(.{
            .name = "qs_lp_probe",
            .linkage = .dynamic,
            .root_module = lp_probe_mod,
        });
        const lp_probe_dir = b.addWriteFiles();
        _ = lp_probe_dir.addCopyFile(lp_probe_lib.getEmittedBin(), "libqs_lp_probe.dylib");

        const fw_child_src = fw_probe_wf.add(
            "fw_child.zig",
            \\extern "c" fn IOObjectRelease(object: u32) callconv(.c) i32;
            \\extern "c" const kCFAllocatorDefault: ?*const anyopaque;
            \\extern "c" fn qs_lp_probe_sym() callconv(.c) usize;
            \\pub fn touch() usize {
            \\    const p: usize = @intFromPtr(&IOObjectRelease);
            \\    const a: usize = @intFromPtr(&kCFAllocatorDefault);
            \\    return p ^ a ^ qs_lp_probe_sym();
            \\}
            \\
            ,
        );
        const fw_root_src = fw_probe_wf.add(
            "fw_root.zig",
            \\const child = @import("fw_child");
            \\pub export fn qs_fw_derive_probe() callconv(.c) usize {
            \\    return child.touch();
            \\}
            \\
            ,
        );
        const fw_child_mod = b.createModule(.{
            .root_source_file = fw_child_src,
            .target = target,
            .optimize = optimize,
        });
        fw_child_mod.linkFramework("IOKit", .{ .needed = true });
        fw_child_mod.linkFramework("CoreFoundation", .{});
        fw_child_mod.addLibraryPath(lp_probe_dir.getDirectory());
        fw_child_mod.linkSystemLibrary("qs_lp_probe", .{ .needed = true });
        const fw_root_mod = b.createModule(.{
            .root_source_file = fw_root_src,
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "fw_child", .module = fw_child_mod }},
        });
        const fw_probe_lib = quickdevice_build.buildExportControlledSharedLib(
            b,
            "quicksilver_fw_probe",
            "quicksilver_fw_probe_obj",
            fw_root_mod,
            target,
            optimize,
            &.{"qs_"},
        );
        const otool_fw_iokit = b.addSystemCommand(&.{ "/usr/bin/otool", "-L" });
        otool_fw_iokit.addFileArg(fw_probe_lib);
        otool_fw_iokit.expectStdOutMatch("IOKit.framework");
        cabi_audit_step.dependOn(&otool_fw_iokit.step);
        test_step.dependOn(&otool_fw_iokit.step);

        const otool_fw_cf = b.addSystemCommand(&.{ "/usr/bin/otool", "-L" });
        otool_fw_cf.addFileArg(fw_probe_lib);
        otool_fw_cf.expectStdOutMatch("CoreFoundation.framework");
        cabi_audit_step.dependOn(&otool_fw_cf.step);
        test_step.dependOn(&otool_fw_cf.step);

        const otool_fw_lp = b.addSystemCommand(&.{ "/usr/bin/otool", "-L" });
        otool_fw_lp.addFileArg(fw_probe_lib);
        otool_fw_lp.expectStdOutMatch("libqs_lp_probe.dylib");
        cabi_audit_step.dependOn(&otool_fw_lp.step);
        test_step.dependOn(&otool_fw_lp.step);
    }

    // C++ shared-library link + runtime test (#863, Part of #562):
    // Builds a C++ shared library containing a static `std::string` (which emits a reference to
    // the image's own `__dso_handle` via `__cxa_atexit`) and links it against `-lquicksilver`
    // (both default and `-Dexport-mlx-abi=true`), then dlopens it and asserts `consumer_version()`.
    const cpp_link_step = b.step(
        "cpp-link-test",
        "Verify a C++ shared library with static destructors links and runs against -lquicksilver (#863)",
    );
    if (target.query.isNative() and (target.result.os.tag == .macos or target.result.os.tag == .linux)) {
        const cpp_wf = b.addWriteFiles();
        const consumer_cpp = cpp_wf.add("consumer_863.cpp",
            \\#include <string>
            \\extern "C" int qs_abi_version(void);
            \\static std::string g_name = "consumer";
            \\extern "C" int consumer_abi_version() { return qs_abi_version(); }
            \\extern "C" int consumer_version() { return qs_abi_version() + (int)g_name.size(); }
            \\
        );
        const runner_zig = cpp_wf.add("consumer_863_runner.zig",
            \\const std = @import("std");
            \\extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
            \\extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
            \\extern "c" fn dlerror() ?[*:0]const u8;
            \\pub fn main(init: std.process.Init) !void {
            \\    var it = try init.minimal.args.iterateAllocator(init.gpa);
            \\    defer it.deinit();
            \\    _ = it.next();
            \\    const lib_path = it.next() orelse return error.MissingArg;
            \\    const h = dlopen(lib_path.ptr, 2) orelse {
            \\        std.debug.print("cpp-link-test dlopen failed: {s}\n", .{std.mem.span(dlerror() orelse "unknown")});
            \\        return error.DlopenFailed;
            \\    };
            \\    const abi_sym = dlsym(h, "consumer_abi_version") orelse return error.DlsymFailed;
            \\    const ver_sym = dlsym(h, "consumer_version") orelse return error.DlsymFailed;
            \\    const abi_fn: *const fn () callconv(.c) c_int = @ptrCast(@alignCast(abi_sym));
            \\    const ver_fn: *const fn () callconv(.c) c_int = @ptrCast(@alignCast(ver_sym));
            \\    const abi = abi_fn();
            \\    const got = ver_fn();
            \\    // consumer_version() must equal qs_abi_version() + strlen("consumer") (8), with abi >= 1.
            \\    if (abi < 1 or got != abi + 8) {
            \\        std.debug.print("cpp-link-test expected abi>=1 and version==abi+8, got abi={d} version={d}\n", .{ abi, got });
            \\        return error.UnexpectedVersion;
            \\    }
            \\}
            \\
        );
        const runner_exe = b.addExecutable(.{
            .name = "cpp-link-863-runner",
            .root_module = b.createModule(.{
                .root_source_file = runner_zig,
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            }),
        });
        const variants = [_]struct { tag: []const u8, lib: std.Build.LazyPath }{
            .{ .tag = "ext", .lib = ext_audit_lib_path },
            .{ .tag = "mlx", .lib = mlx_audit_lib_path },
        };
        for (variants) |v| {
            const stage_wf = b.addWriteFiles();
            _ = stage_wf.addCopyFile(v.lib, lib_filename);
            const stage_dir = stage_wf.getDirectory();

            const cpp_cmd = if (target.result.os.tag == .macos)
                b.addSystemCommand(&.{ "/usr/bin/clang++", "-std=c++17", "-shared" })
            else
                b.addSystemCommand(&.{ b.graph.zig_exe, "c++", "-std=c++17", "-shared", "-fPIC" });
            cpp_cmd.addFileArg(consumer_cpp);
            cpp_cmd.addPrefixedDirectoryArg("-L", stage_dir);
            cpp_cmd.addArg("-lquicksilver");
            cpp_cmd.addPrefixedDirectoryArg("-Wl,-rpath,", stage_dir);
            cpp_cmd.addArg("-o");
            const consumer_lib = cpp_cmd.addOutputFileArg(b.fmt("libconsumer_863_{s}{s}", .{ v.tag, target.result.dynamicLibSuffix() }));

            const run_runner = b.addRunArtifact(runner_exe);
            run_runner.addFileArg(consumer_lib);
            cpp_link_step.dependOn(&run_runner.step);
        }
        test_step.dependOn(cpp_link_step);
    }

    // Quickpack (`qpk`) CLI binary (`zig build qpk` -> `zig-out/bin/qpk`), forwarded from `packages/quickpack`.
    const qpk_step = b.step("qpk", "Build the Quickpack (`qpk`) package manager & script runner CLI");
    const qpk_patch_probe_step = b.step("qpk-patch-probe", "Build the non-shipped patcher differential-test probe");
    const qpk_release_sums_step = b.step("qpk-release-sums", "Build the non-shipped single-owner SHA256SUMS/sig helper");
    if (qpk_dep_opt) |qpk_dep| {
        const qpk_bin_name = b.fmt("qpk{s}", .{target.result.exeFileExt()});
        qpk_step.dependOn(&b.addInstallBinFile(qpk_dep.namedLazyPath("qpk-cli"), qpk_bin_name).step);
        const probe_bin_name = b.fmt("qpk-patch-probe{s}", .{target.result.exeFileExt()});
        qpk_patch_probe_step.dependOn(&b.addInstallBinFile(qpk_dep.namedLazyPath("qpk-patch-probe"), probe_bin_name).step);
        const sums_bin_name = b.fmt("qpk-release-sums{s}", .{target.result.exeFileExt()});
        qpk_release_sums_step.dependOn(&b.addInstallBinFile(qpk_dep.namedLazyPath("qpk-release-sums"), sums_bin_name).step);
    } else {
        const missing_qpk = b.addFail("packages/quickpack is not in this tree");
        qpk_step.dependOn(&missing_qpk.step);
        qpk_patch_probe_step.dependOn(&missing_qpk.step);
        qpk_release_sums_step.dependOn(&missing_qpk.step);
    }

    // Headless Metal backend plugin ABI guard (`zig build metal-plugin-abi-guard` -> `zig-out/bin/metal-plugin-abi-guard`).
    // Loads a built `libquickmetal.dylib` through the HEAD host's `loadBackendPlugin` with zero GPU calls.
    const metal_plugin_abi_guard_mod = b.createModule(.{
        .root_source_file = b.path("src/metal_plugin_abi_guard.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const metal_plugin_abi_guard_exe = b.addExecutable(.{
        .name = "metal-plugin-abi-guard",
        .root_module = metal_plugin_abi_guard_mod,
    });
    const metal_plugin_abi_guard_step = b.step(
        "metal-plugin-abi-guard",
        "Build headless Metal backend plugin ABI guard CLI (zero GPU calls)",
    );
    metal_plugin_abi_guard_step.dependOn(&b.addInstallArtifact(metal_plugin_abi_guard_exe, .{}).step);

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
            .{ .name = "quickweights", .module = qw_mod },
            .{ .name = "quickquant", .module = qq_mod },
        },
    });
    const qquant_exe = b.addExecutable(.{
        .name = "qquant",
        .root_module = qquant_mod,
    });
    const qquant_step = b.step("qquant", "Build the Quickquant (`qquant`) quantization & conversion CLI");
    qquant_step.dependOn(&b.addInstallArtifact(qquant_exe, .{}).step);
    const run_qquant_cli = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-qquant-cli.sh" });
    run_qquant_cli.addArtifactArg(qquant_exe);
    run_qquant_cli.has_side_effects = true;
    qq_test_step.dependOn(&run_qquant_cli.step);

    // Quickdevice (`quickdevice`) CLI, shared library, and C ABI audit forwarded from `packages/quickdevice`.
    const qdev_cli_step = b.step("quickdevice", "Build the Quickdevice (`quickdevice`) hardware capability probe & recipe matcher CLI");
    const qdev_lib_step = b.step("quickdevice-lib", "Build libquickdevice.{dylib,so} C11 ABI library and install include/quickdevice.h");
    {
        const qd_bin_name = b.fmt("quickdevice{s}", .{target.result.exeFileExt()});
        qdev_cli_step.dependOn(&b.addInstallBinFile(qdev_dep.namedLazyPath("quickdevice-cli"), qd_bin_name).step);

        const qd_lib_name = b.fmt("libquickdevice{s}", .{target.result.dynamicLibSuffix()});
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
    // Single-owner table: `quickdevice_build.backend_catalog.ENTRIES` (#787).
    const backends_step = b.step("backends", "Build all 4 modular GPU backend extensions (quickmetal, quickcuda, quickrdna4, quickhip)");
    // Option E Rule 3 (#494 / #740): backend plugin shared libraries import a dedicated core
    // module instance with `is_plugin = true`, so any process-env load hits `@compileError`.
    const core_plugin = quicksilverModules(b, .{
        .target = target,
        .optimize = optimize,
        .precompile = false,
        .shared_precompiled = core.precompiled_metallibs,
        .kernel_units_gen = kernel_units_gen,
        .fusion_metal_units = fusion_metal_units_prod_lp,
        .include_mlx_fusions = export_mlx_abi,
        .is_plugin = true,
        .verify_readonly_inputs = verify_readonly_inputs,
    });

    var quickmetal_install_step: ?*std.Build.Step = null;
    var quickmetal_lib: ?*std.Build.Step.Compile = null;
    var quickcuda_lib: ?*std.Build.Step.Compile = null;
    var quickhip_lib: ?*std.Build.Step.Compile = null;
    var quickrdna4_lib: ?*std.Build.Step.Compile = null;
    for (quickdevice_build.backend_catalog.ENTRIES) |spec| {
        const bmod = b.createModule(.{
            .root_source_file = b.path(spec.plugin_src),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicksilver", .module = core_plugin.root },
                .{ .name = "backend_plugin_export", .module = core_plugin.backend_plugin_export },
            },
        });
        if (spec.kind == .cuda) bmod.addAnonymousImport("rmsnorm.cu", .{ .root_source_file = b.path("packages/quickgroup-ops-host/src/rmsnorm.cu") });
        if (spec.kind == .metal) bmod.addImport("quickgroup_catalog", core_plugin.quickgroup_catalog.?);
        const blib = b.addLibrary(.{
            .name = spec.lib_name,
            .linkage = .dynamic,
            .root_module = bmod,
        });
        const binstall = b.addInstallArtifact(blib, .{});
        const bstep = b.step(spec.lib_name, spec.desc);
        bstep.dependOn(&binstall.step);
        backends_step.dependOn(&binstall.step);
        if (spec.kind == .metal) {
            bstep.dependOn(&install_root_license.step);
            bstep.dependOn(&install_mlx_license.step);
            quickmetal_install_step = &binstall.step;
            quickmetal_lib = blib;
        } else if (spec.kind == .cuda) {
            quickcuda_lib = blib;
        } else if (spec.kind == .hip) {
            quickhip_lib = blib;
        } else if (spec.kind == .rdna4_hsa) {
            quickrdna4_lib = blib;
        }
    }

    // Option E (#494 / #740) fresh-process load-order tests L1-L7 + Rule 3 compile-fail check L8.
    const env_load_order_step = b.step("env-load-order-test", "Run fresh-process environment load-order tests (L1-L7) and plugin-image compile-fail check (L8)");
    const env_plugin_neg_step = addEnvPluginNegChecks(b, core_plugin, target, optimize);
    env_load_order_step.dependOn(env_plugin_neg_step);
    test_step.dependOn(env_plugin_neg_step);
    {
        const LoadOrderCase = struct {
            name: []const u8,
            filter: []const u8,
            plugin_lib: ?*std.Build.Step.Compile = null,
            env_name: ?[]const u8 = null,
            env_val: ?[]const u8 = null,
            env2_name: ?[]const u8 = null,
            env2_val: ?[]const u8 = null,
        };
        const lo_cases = [_]LoadOrderCase{
            .{
                .name = "env-load-order-l1-l7",
                .filter = "ENV-O L1+L7: lastError then Context.init then discoverBackendsChecked loads plugin with zero failures",
                .plugin_lib = quickcuda_lib,
            },
            .{
                .name = "env-load-order-l2",
                .filter = "ENV-O L2: getVTableChecked(.cuda) loads plugin on QUICKSILVER_BACKEND_PATH first call",
                .plugin_lib = quickcuda_lib,
            },
            .{
                .name = "env-load-order-l3",
                .filter = "ENV-O L3: lookupRegistered(.hip) loads plugin on QUICKSILVER_BACKEND_PATH first call",
                .plugin_lib = quickhip_lib,
            },
            .{
                .name = "env-load-order-l3-invalid",
                .filter = "ENV-O L3-invalid: lookupRegistered(.hip) returns InvalidEnvValue on invalid env",
                .plugin_lib = quickhip_lib,
                .env_name = "QS_TRACE_CUDA",
                .env_val = "yes",
            },
            .{
                .name = "env-load-order-l4",
                .filter = "ENV-O L4: defaultOrder first call honors QUICKSILVER_MATH_ORDER=mlx",
                .env_name = "QUICKSILVER_MATH_ORDER",
                .env_val = "mlx",
            },
            .{
                .name = "env-load-order-l5",
                .filter = "ENV-O L5: invalid env fails Context.init then defaultOrder returns InvalidEnvValue without panic",
                .env_name = "QS_TRACE_CUDA",
                .env_val = "yes",
            },
            .{
                .name = "env-load-order-l6",
                .filter = "ENV-O L6: Device.initDefault twice succeeds with zero backend config flags",
                .env_name = "QS_TRACE_CUDA",
                .env_val = "1",
            },
            .{
                .name = "env-load-order-rdna-bogus",
                .filter = "ENV-O RDNA1: invalid rdna backend env is refused in host with var name and value",
                .plugin_lib = quickrdna4_lib,
                .env_name = "QUICKSILVER_RDNA_BACKEND",
                .env_val = "bogus",
            },
            .{
                .name = "env-load-order-rdna-pm4-nonnum",
                .filter = "ENV-O RDNA2: quickrdna4 plugin receives pm4 + non-numeric visible ordinal and refuses with diagnostic",
                .plugin_lib = quickrdna4_lib,
                .env_name = "QUICKSILVER_RDNA_BACKEND",
                .env_val = "pm4",
                .env2_name = "ROCR_VISIBLE_DEVICES",
                .env2_val = "GPU-deadbeef",
            },
            .{
                .name = "env-load-order-rdna-pm4-dev0",
                .filter = "ENV-O RDNA3: quickrdna4 plugin receives pm4 + ordinal 0 (never InvalidEnvValue; reports PM4 unavailable without GPU)",
                .plugin_lib = quickrdna4_lib,
                .env_name = "QUICKSILVER_RDNA_BACKEND",
                .env_val = "pm4",
                .env2_name = "ROCR_VISIBLE_DEVICES",
                .env2_val = "0",
            },
            .{
                .name = "env-load-order-rdna-direct-flags",
                .filter = "ENV-O RDNA4: quickrdna4 plugin refuses direct flags=0 (update host) and reserved flag bits",
                .plugin_lib = quickrdna4_lib,
            },
        };
        const lo_mod = b.createModule(.{
            .root_source_file = b.path("packages/quickmlx/test/env_load_order_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_test_mod },
                .{ .name = "quickmlx", .module = qmlx_test_pkg_mod },
                .{ .name = "backend_plugin_export", .module = core.backend_plugin_export_test },
            },
        });
        const lo_exe = addQsFilteredTest(b, "env-load-order-test", lo_mod);
        for (lo_cases) |lc| {
            const lrun = b.addSystemCommand(&.{
                "/usr/bin/env",
                "-u",
                "QS_TRACE_CUDA",
                "-u",
                "QUICKSILVER_MATH_ORDER",
                "-u",
                "QUICKSILVER_BACKEND_PATH",
                "-u",
                "QUICKSILVER_RDNA_BACKEND",
                "-u",
                "ROCR_VISIBLE_DEVICES",
                "-u",
                "QUICKSILVER_ENDPOINT",
            });
            lrun.setName(b.fmt("run test {s}", .{lc.name}));
            lrun.has_side_effects = true;
            if (lc.plugin_lib) |plib| {
                lrun.addPrefixedDirectoryArg("QUICKSILVER_BACKEND_PATH=", plib.getEmittedBinDirectory());
            }
            if (lc.env_name) |k| {
                lrun.addArg(b.fmt("{s}={s}", .{ k, lc.env_val.? }));
            }
            if (lc.env2_name) |k2| {
                lrun.addArg(b.fmt("{s}={s}", .{ k2, lc.env2_val.? }));
            }
            lrun.addArtifactArg(lo_exe);
            lrun.addArgs(&.{ "--qs-test-filter", lc.filter });
            env_load_order_step.dependOn(&lrun.step);
            test_step.dependOn(&lrun.step);
        }

        // Fresh-process proof (#740): Device.initBackend(.cuda) as the first call in a new OS process
        // must load QUICKSILVER_BACKEND_PATH via config.backendSearchPath() before registry discovery scans.
        {
            const bad_dir = b.addWriteFiles();
            const bad_lib = if (target.result.os.tag == .macos) "libquickcuda.dylib" else "libquickcuda.so";
            _ = bad_dir.add(bad_lib, "not a real shared library");
            const run_env_o = b.addSystemCommand(&.{"/usr/bin/env"});
            run_env_o.setName("run test env-o-backend-path-fresh-proc");
            run_env_o.addPrefixedDirectoryArg("QUICKSILVER_BACKEND_PATH=", bad_dir.getDirectory());
            run_env_o.addArtifactArg(lo_exe);
            run_env_o.addArgs(&.{ "--qs-test-filter", "ENV-O #740 fresh-process Device.initBackend scans QUICKSILVER_BACKEND_PATH" });
            run_env_o.has_side_effects = true;
            env_load_order_step.dependOn(&run_env_o.step);
            test_step.dependOn(&run_env_o.step);
        }
    }

    // PG-V3 T8 (#531): isolated live Metal GPU test that discovers & loads the freshly-built
    // `libquickmetal.dylib` directly from its emitted directory via `QUICKSILVER_BACKEND_PATH`
    // (prefix-independent and isolated from any stale libraries in `zig-out/lib`).
    const qs_test_support_prod_mod = b.createModule(.{
        .root_source_file = b.path("packages/qs_test_support/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "op_contract", .module = op_contract_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
        },
    });
    const metal_plugin_e2e_mod = b.createModule(.{
        .root_source_file = b.path("packages/quickmlx/test/metal_plugin_e2e_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_catalog", .module = core.quickgroup_catalog.? },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
            .{ .name = "qs_test_support", .module = qs_test_support_prod_mod },
        },
    });
    const metal_plugin_e2e_tests = addQsTest(b, "metal-plugin-e2e-test", metal_plugin_e2e_mod, filters);
    const run_metal_plugin_e2e = b.addSystemCommand(&.{"/usr/bin/env"});
    run_metal_plugin_e2e.setName("run test metal-plugin-e2e-test");
    run_metal_plugin_e2e.has_side_effects = true;
    if (quickmetal_lib) |qml| {
        run_metal_plugin_e2e.addPrefixedDirectoryArg("QUICKSILVER_BACKEND_PATH=", qml.getEmittedBinDirectory());
    }
    run_metal_plugin_e2e.addArtifactArg(metal_plugin_e2e_tests);
    b.step("metal-plugin-gpu-test", "Run live Metal GPU E2E test against dynamically loaded libquickmetal plugin (PG-V3 T8)").dependOn(&run_metal_plugin_e2e.step);
    const metal_plugin_build = b.step("metal-plugin-gpu-test-build", "Build live Metal GPU E2E test and libquickmetal plugin without running (PG-V3 T8)");
    if (quickmetal_install_step) |qms| {
        metal_plugin_build.dependOn(qms);
    }
    metal_plugin_build.dependOn(&b.addInstallArtifact(metal_plugin_e2e_tests, .{}).step);

    // MG-1 resolved build-graph audit (single semantic owner): runs automatically on `zig build test`
    // and `zig build zigcheck` when building the core repository directly (`b.pkg_hash.len == 0`).
    if (b.pkg_hash.len == 0) {
        var auth_modules: std.ArrayList(*std.Build.Module) = .empty;
        var auth_roots: std.ArrayList(*std.Build.Module) = .empty;
        var auth_tcs: std.ArrayList(*std.Build.Step.TranslateC) = .empty;
        core.appendAuthorized(b.allocator, &auth_modules, &auth_roots, &auth_tcs);
        core_host.appendAuthorized(b.allocator, &auth_modules, &auth_roots, &auth_tcs);
        core_tsan.appendAuthorized(b.allocator, &auth_modules, &auth_roots, &auth_tcs);
        core_compile_groups.appendAuthorized(b.allocator, &auth_modules, &auth_roots, &auth_tcs);
        core_plugin.appendAuthorized(b.allocator, &auth_modules, &auth_roots, &auth_tcs);
        auth_modules.appendSlice(b.allocator, &aot_hook_neg.neg_modules) catch @panic("OOM");
        var test_gate_steps: std.ArrayList([]const u8) = .empty;
        test_gate_steps.appendSlice(b.allocator, &.{
            "test",
            "zigcheck",
            "gpu-test",
            "metal-plugin-gpu-test",
            "cuda-driver-test",
            "registry-tsan-test",
            "slice-a-tsan-test",
            "residency-tsan-test",
            "quickengine-tsan-test",
            "quickserve-tsan-test",
            "quicktok-tsan-test",
            "quickserve-quicktok-test",
            "quickserve-quicktok-tsan-test",
            "quicktok-golden-test",
            "quickpack-e4-stage-test",
        }) catch @panic("OOM");

        var unconfigured_test_paths: std.ArrayList([]const u8) = .empty;
        if (target.result.os.tag != .macos) {
            unconfigured_test_paths.appendSlice(b.allocator, &.{
                "src/gpu_tests/objc_pool_runtime_test.zig",
            }) catch @panic("OOM");
        }
        if (quicktok_mod_opt == null) {
            unconfigured_test_paths.appendSlice(b.allocator, &.{
                "packages/quicktok/src/",
                "packages/quickserve/src/",
            }) catch @panic("OOM");
        }
        if (quicktok_golden_manifest_opt == null) {
            unconfigured_test_paths.append(b.allocator, "packages/quicktok/src/golden_tests.zig") catch @panic("OOM");
        }

        const graph_audit = build_graph_audit.addCoreGraphAudit(b, .{
            .core_builder = b,
            .modules = auth_modules.items,
            .root_modules = auth_roots.items,
            .translate_c_steps = auth_tcs.items,
            .poison_header = qdev_dep.path("src/c/qs_no_env.h"),
            .cli_filters = filters,
            .test_gate_steps = test_gate_steps.items,
            .gpu_program_steps = &.{ "gpu-test-build", "gpu-test" },
            .unconfigured_test_paths = unconfigured_test_paths.items,
            .unconfigured_test_filters = &.{},
            .skip_root_dir = zc_handles.skip_root_dir,
        }, zc_handles.exe);
        zc_step.dependOn(graph_audit);
        test_step.dependOn(graph_audit);

        const qpk_backend_specs = b.allocator.alloc(
            build_graph_audit.QpkBackendSpec,
            quickdevice_build.backend_catalog.ENTRIES.len,
        ) catch @panic("OOM");
        for (quickdevice_build.backend_catalog.ENTRIES, 0..) |spec, idx| {
            qpk_backend_specs[idx] = .{
                .section = b.fmt("{s}_files", .{spec.shorthand}),
                .step_name = spec.lib_name,
                .plugin_src = spec.plugin_src,
                .is_metal = (spec.kind == .metal),
            };
        }
        build_graph_audit.addQpkPathsSteps(b, .{
            .backend_specs = qpk_backend_specs,
        });

        // Package-graph import collector (#905 A1): include configure-only handles for
        // option-gated modules (`quicktok`, `quickserve`, `mlx_serve_text`,
        // `quicktok_golden_opts`) so `zig build package-graph-imports` and
        // `zig build package-deps-check` resolve every in-tree import without requiring
        // fetched external adapters or dummy CLI flags.
        var pg_extra_named: std.ArrayList(build_graph_audit.NamedExtraModule) = .empty;
        var pg_ext_mods: std.ArrayList(*std.Build.Module) = .empty;
        if (quicktok_mod_opt == null) {
            const ext_wf = b.addWriteFiles();
            const ext_stub = b.createModule(.{
                .root_source_file = ext_wf.add("mlx_serve_text_stub.zig", ""),
                .target = target,
                .optimize = optimize,
            });
            pg_ext_mods.append(b.allocator, ext_stub) catch @panic("OOM");
            const qt_audit_mod = b.createModule(.{
                .root_source_file = b.path("packages/quicktok/src/root.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "fsopen", .module = fsopen_mod },
                    .{ .name = "qsyaml", .module = core.qsyaml },
                    .{ .name = "quickformats", .module = core.quickformats },
                    .{ .name = "mlx_serve_text", .module = ext_stub },
                },
            });
            pg_extra_named.append(b.allocator, .{ .name = "quicktok", .mod = qt_audit_mod }) catch @panic("OOM");
            if (qpk_lookup_mod_opt) |qpl_mod| {
                const qs_audit_mod = b.createModule(.{
                    .root_source_file = b.path("packages/quickserve/src/root.zig"),
                    .target = target,
                    .optimize = optimize,
                    .imports = &.{
                        .{ .name = "fsopen", .module = fsopen_mod },
                        .{ .name = "plugin_boundary", .module = core.plugin_boundary },
                        .{ .name = "qsyaml", .module = core.qsyaml },
                        .{ .name = "qsenv", .module = core.qsenv },
                        .{ .name = "quickengine", .module = qe_mod },
                        .{ .name = "quickstream", .module = qst_serve_mod },
                        .{ .name = "quicktok", .module = qt_audit_mod },
                        .{ .name = "quickdevice", .module = qdev_mod },
                        .{ .name = "quickpack_lookup", .module = qpl_mod },
                        .{ .name = "quickterm", .module = quickterm_mod },
                        .{ .name = "builtin_recipes", .module = builtin_recipes_mod },
                    },
                });
                pg_extra_named.append(b.allocator, .{ .name = "quickserve", .mod = qs_audit_mod }) catch @panic("OOM");
            }
            if (qpk_dep_opt) |qpk_dep| {
                pg_extra_named.append(b.allocator, .{ .name = "quickpack_program", .mod = qpk_dep.module("quickpack_program") }) catch @panic("OOM");
            }
            if (qsrv_build_opts_mod_opt) |qbo| {
                pg_extra_named.append(b.allocator, .{ .name = "qsrv_build_opts", .mod = qbo }) catch @panic("OOM");
            }
            const qt_gold_opts = b.addOptions();
            qt_gold_opts.addOption([]const u8, "golden_manifest_path", "/nonexistent");
            pg_extra_named.append(b.allocator, .{ .name = "quicktok_golden_opts", .mod = qt_gold_opts.createModule() }) catch @panic("OOM");
        } else if (quicktok_golden_manifest_opt == null) {
            const qt_gold_opts = b.addOptions();
            qt_gold_opts.addOption([]const u8, "golden_manifest_path", "/nonexistent");
            pg_extra_named.append(b.allocator, .{ .name = "quicktok_golden_opts", .mod = qt_gold_opts.createModule() }) catch @panic("OOM");
        }
        const pg_imports = build_graph_audit.addPackageGraphImports(b, .{
            .extra_named = pg_extra_named.items,
            .external_modules = pg_ext_mods.items,
        });
        if (run_kg_check_opt) |run_kg_check| {
            run_kg_check.addArg("--imports");
            run_kg_check.addFileArg(pg_imports.imports_tsv);
            for (unconfigured_test_paths.items) |p| run_kg_check.addArgs(&.{ "--unconfigured", p });
        }
    }

    // Automatic build-graph derivation for `verify-readonly-headless-test` (#1427):
    // walk the entire `test` DAG and attach every execution step (`run`, or `compile` with
    // `expect_errors`) whose transitive module/dependency graph imports `quicksilver` or
    // `qs_image_opts` (the single option module carrying `verify_readonly_inputs`).
    const qs_flag_roots = [_]*std.Build.Module{
        qs_mod,
        qs_test_mod,
        core.qs_image_opts,
        core_plugin.root,
        core_plugin.qs_image_opts,
    };
    const GraphQuery = struct {
        fn moduleUsesAny(
            alloc: std.mem.Allocator,
            mod: *std.Build.Module,
            targets: []const *std.Build.Module,
            seen: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
        ) bool {
            for (targets) |t| {
                if (mod == t) return true;
            }
            const gop = seen.getOrPut(alloc, mod) catch @panic("OOM");
            if (gop.found_existing) return false;
            var it = mod.import_table.iterator();
            while (it.next()) |ent| {
                if (moduleUsesAny(alloc, ent.value_ptr.*, targets, seen)) return true;
            }
            return false;
        }

        fn stepUsesQuicksilver(
            alloc: std.mem.Allocator,
            st: *std.Build.Step,
            targets: []const *std.Build.Module,
            memo: *std.AutoHashMapUnmanaged(*std.Build.Step, bool),
            in_stack: *std.AutoHashMapUnmanaged(*std.Build.Step, void),
        ) bool {
            if (memo.get(st)) |cached| return cached;
            if (in_stack.contains(st)) return false;
            in_stack.put(alloc, st, {}) catch @panic("OOM");
            defer _ = in_stack.remove(st);

            var uses = false;
            if (st.tag == .compile) {
                const c: *std.Build.Step.Compile = @fieldParentPtr("step", st);
                var seen: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
                if (moduleUsesAny(alloc, c.root_module, targets, &seen)) {
                    uses = true;
                }
            }
            if (!uses and st.tag == .run) {
                const run: *std.Build.Step.Run = @fieldParentPtr("step", st);
                for (run.argv.items) |arg| {
                    if (arg == .artifact) {
                        if (stepUsesQuicksilver(alloc, &arg.artifact.artifact.step, targets, memo, in_stack)) {
                            uses = true;
                            break;
                        }
                    }
                }
            }
            if (!uses) {
                for (st.dependencies.items) |dep| {
                    if (stepUsesQuicksilver(alloc, dep, targets, memo, in_stack)) {
                        uses = true;
                        break;
                    }
                }
            }
            memo.put(alloc, st, uses) catch @panic("OOM");
            return uses;
        }

        fn isLeafExecStep(st: *std.Build.Step) bool {
            if (st.tag == .run) return true;
            if (st.tag == .compile) {
                const c: *std.Build.Step.Compile = @fieldParentPtr("step", st);
                if (c.expect_errors != null) return true;
            }
            return false;
        }
    };

    // Permanent B1 type-based comptime audit over EVERY `b.addModule` root registered in this
    // build (#1747 PR 2): proves no public decl reachable through `pub const`s or namespaces
    // exposes `RawEncoderVTable`, a `QsBackendVTable` value, or a raw compute-encoder hook fn ptr.
    // Also verifies `quickmlx.api.markFastMetalKernelAppliedForTest` is compile-refused in non-test builds.
    {
        const audit_wf = b.addWriteFiles();
        var src_buf: std.ArrayList(u8) = .empty;
        src_buf.appendSlice(b.allocator, "const audit = @import(\"public_api_enc_audit\");\n") catch @panic("OOM");
        src_buf.appendSlice(b.allocator, "const owned = @import(\"audit_owned_prefixes\");\n") catch @panic("OOM");
        src_buf.appendSlice(b.allocator, "comptime {\n") catch @panic("OOM");

        // Single-owner scope resolution (#1747 B1): derive owned module prefixes directly from
        // the `b.modules` graph (`import_table` closure), resolving every path against its own
        // builder root, including generated in-repo modules, excluding `.quickpack/` vendor
        // adapters and C `translate-c` outputs, and failing closed on every error.
        const AuditScope = struct {
            fn canonicalizeCachePath(b_ctx: *std.Build, root: std.Build.Cache.Path, sub_path: []const u8) ![]const u8 {
                const joined = try root.join(b_ctx.allocator, sub_path);
                const rel = if (joined.sub_path.len == 0) "." else joined.sub_path;
                return joined.root_dir.handle.realPathFileAlloc(b_ctx.graph.io, rel, b_ctx.allocator);
            }

            fn canonicalizeCwdPath(b_ctx: *std.Build, raw_path: []const u8) ![]const u8 {
                const p = if (raw_path.len == 0) "." else raw_path;
                return std.Io.Dir.cwd().realPathFileAlloc(b_ctx.graph.io, p, b_ctx.allocator);
            }

            fn isInsideRepo(real_path: []const u8, repo_root: []const u8) bool {
                const under_root = std.mem.eql(u8, real_path, repo_root) or
                    (real_path.len > repo_root.len and
                        std.mem.startsWith(u8, real_path, repo_root) and
                        real_path[repo_root.len] == '/');
                if (!under_root) return false;
                if (std.mem.indexOf(u8, real_path, "/.quickpack/") != null) return false;
                if (std.mem.endsWith(u8, real_path, "/.quickpack")) return false;
                return true;
            }

            fn isZigLazyPath(lp: std.Build.LazyPath, b_ctx: *std.Build) bool {
                return switch (lp) {
                    .src_path => |sp| std.mem.endsWith(u8, sp.sub_path, ".zig"),
                    .dependency => |dep| std.mem.endsWith(u8, dep.sub_path, ".zig"),
                    .cwd_relative => |rel| std.mem.endsWith(u8, rel, ".zig"),
                    .relative => |r| std.mem.endsWith(u8, r.sub_path, ".zig"),
                    .generated => |g| blk: {
                        if (g.sub_path.len > 0) break :blk std.mem.endsWith(u8, g.sub_path, ".zig");
                        const idx: usize = @backingInt(g.index);
                        if (idx >= b_ctx.graph.generated_files.items.len) break :blk true;
                        const producer = b_ctx.graph.generated_files.items[idx];
                        break :blk producer.tag == .options or producer.tag == .write_file or producer.tag == .run;
                    },
                };
            }

            const Ownership = enum { owned, external };

            fn classifyLazyPath(
                b_ctx: *std.Build,
                lp: std.Build.LazyPath,
                mod_owner: *std.Build,
                repo_root: []const u8,
            ) !Ownership {
                return switch (lp) {
                    .src_path => |sp| blk: {
                        const real = try canonicalizeCachePath(b_ctx, sp.owner.root, sp.sub_path);
                        break :blk if (isInsideRepo(real, repo_root)) .owned else .external;
                    },
                    .dependency => |dep| blk: {
                        const real = try canonicalizeCachePath(b_ctx, dep.dependency.builder.root, dep.sub_path);
                        break :blk if (isInsideRepo(real, repo_root)) .owned else .external;
                    },
                    .cwd_relative => |rel| blk: {
                        const real = try canonicalizeCwdPath(b_ctx, rel);
                        break :blk if (isInsideRepo(real, repo_root)) .owned else .external;
                    },
                    .relative => |r| switch (r.base) {
                        .build_root => blk: {
                            const real = try canonicalizeCachePath(b_ctx, mod_owner.root, r.sub_path);
                            break :blk if (isInsideRepo(real, repo_root)) .owned else .external;
                        },
                        .cwd => blk: {
                            const real = try canonicalizeCwdPath(b_ctx, r.sub_path);
                            break :blk if (isInsideRepo(real, repo_root)) .owned else .external;
                        },
                        .zig_lib, .zig_exe, .libc_runtimes => .external,
                        else => error.UntraceableRelativePath,
                    },
                    .generated => |g| blk: {
                        const idx: usize = @backingInt(g.index);
                        if (idx >= b_ctx.graph.generated_files.items.len) return error.GeneratedIndexOutOfRange;
                        const producer = b_ctx.graph.generated_files.items[idx];
                        switch (producer.tag) {
                            .translate_c => break :blk .external,
                            .write_file => {
                                const wf: *std.Build.Step.WriteFile = @fieldParentPtr("step", producer);
                                // If any copied file or directory originates outside our repo
                                // (e.g. `.quickpack/` vendored `mlx_serve_text`), treat as external.
                                for (wf.copies.items) |cp| {
                                    if (try classifyLazyPath(b_ctx, cp.src_file, wf.step.owner, repo_root) == .external) {
                                        break :blk .external;
                                    }
                                }
                                for (wf.directories.items) |dir| {
                                    if (try classifyLazyPath(b_ctx, dir.src_path, wf.step.owner, repo_root) == .external) {
                                        break :blk .external;
                                    }
                                }
                                const owner_real = try canonicalizeCachePath(b_ctx, wf.step.owner.root, "");
                                break :blk if (isInsideRepo(owner_real, repo_root)) .owned else .external;
                            },
                            .run, .options, .config_header => {
                                const owner_real = try canonicalizeCachePath(b_ctx, producer.owner.root, "");
                                break :blk if (isInsideRepo(owner_real, repo_root)) .owned else .external;
                            },
                            else => return error.UnsupportedGeneratedProducer,
                        }
                    },
                };
            }
        };

        // Record configure-time scope errors lazily so unrelated build steps (e.g. partial staged
        // trees or MG-1 self-tests like C10) never panic during configure; running
        // `public-api-enc-audit-test` or `op-contract-neg-check` still fails closed via `b.addFail`.
        var scope_fail_msg: ?[]const u8 = null;

        const repo_root_real_opt: ?[]const u8 = AuditScope.canonicalizeCachePath(b, b.root, "") catch |err| blk_rr: {
            if (scope_fail_msg == null) {
                scope_fail_msg = b.fmt("public-api-enc-audit: cannot resolve repository root: {s}", .{@errorName(err)});
            }
            break :blk_rr null;
        };

        const OwnedModArg = struct {
            label: []const u8,
            rsf: std.Build.LazyPath,
            is_root: bool,
        };
        var owned_mod_args: std.ArrayList(OwnedModArg) = .empty;
        if (repo_root_real_opt) |repo_root_real| {
            const ModEntry = struct {
                label: []const u8,
                mod: *std.Build.Module,
                is_root: bool,
            };
            var seen_mods: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
            var mod_worklist: std.ArrayList(ModEntry) = .empty;
            var mit = b.modules.iterator();
            while (mit.next()) |entry| {
                const mptr = entry.value_ptr.*;
                if (!seen_mods.contains(mptr)) {
                    seen_mods.put(b.allocator, mptr, {}) catch @panic("OOM");
                    mod_worklist.append(b.allocator, .{
                        .label = entry.key_ptr.*,
                        .mod = mptr,
                        .is_root = true,
                    }) catch @panic("OOM");
                }
            }
            var wi: usize = 0;
            while (wi < mod_worklist.items.len) : (wi += 1) {
                const cur = mod_worklist.items[wi];
                var imp_it = cur.mod.import_table.iterator();
                while (imp_it.next()) |imp| {
                    const child = imp.value_ptr.*;
                    if (!seen_mods.contains(child)) {
                        seen_mods.put(b.allocator, child, {}) catch @panic("OOM");
                        mod_worklist.append(b.allocator, .{
                            .label = imp.key_ptr.*,
                            .mod = child,
                            .is_root = false,
                        }) catch @panic("OOM");
                    }
                }
                const rsf = cur.mod.root_source_file orelse {
                    if (cur.is_root and scope_fail_msg == null) {
                        scope_fail_msg = b.fmt("public-api-enc-audit: b.modules root '{s}' has no root_source_file", .{cur.label});
                    }
                    continue;
                };
                if (!AuditScope.isZigLazyPath(rsf, b)) continue;
                const ownership = AuditScope.classifyLazyPath(b, rsf, cur.mod.owner, repo_root_real) catch |err| {
                    if (scope_fail_msg == null) {
                        scope_fail_msg = b.fmt("public-api-enc-audit: failed to classify module '{s}' ({s}): {s}", .{
                            cur.label, rsf.getDisplayName(), @errorName(err),
                        });
                    }
                    continue;
                };
                if (ownership == .owned) {
                    owned_mod_args.append(b.allocator, .{
                        .label = cur.label,
                        .rsf = rsf,
                        .is_root = cur.is_root,
                    }) catch @panic("OOM");
                }
            }
            if (owned_mod_args.items.len == 0 and scope_fail_msg == null) {
                scope_fail_msg = "public-api-enc-audit: discovered 0 owned Zig modules";
            }
        }

        const audit_step = b.step("public-api-enc-audit-test", "Comptime walk of all b.addModule roots proving zero exposed raw encoder hooks (#1747 B1)");
        op_contract_step.dependOn(audit_step);
        qs_test_step.dependOn(audit_step);
        test_step.dependOn(audit_step);

        if (scope_fail_msg) |fail_msg| {
            const fail_step = b.addFail(fail_msg);
            audit_step.dependOn(&fail_step.step);
            op_contract_neg_step.dependOn(&fail_step.step);
        } else {
            const emit_scope_exe = b.addExecutable(.{
                .name = "emit-audit-scope",
                .root_module = b.createModule(.{
                    .root_source_file = b.path("scripts/emit_audit_scope.zig"),
                    .target = b.graph.host,
                    .optimize = .ReleaseFast,
                }),
            });
            const run_emit_scope = b.addRunArtifact(emit_scope_exe);
            run_emit_scope.setName("emit-audit-scope");
            run_emit_scope.addArg("--std-dir");
            run_emit_scope.addDirectoryArg(.{ .relative = .{ .base = .zig_lib, .sub_path = "std" } });
            run_emit_scope.addArg("--out");
            const owned_prefixes_lp = run_emit_scope.addOutputFileArg("audit_owned_prefixes.zig");
            run_emit_scope.addArg("--depfile");
            _ = run_emit_scope.addDepFileOutputArg("audit_owned_prefixes.d");
            for (owned_mod_args.items) |arg| {
                run_emit_scope.addArg(if (arg.is_root) "--root-module" else "--module");
                run_emit_scope.addArg(arg.label);
                run_emit_scope.addFileArg(arg.rsf);
            }

            const audit_owned_prefixes_mod = b.createModule(.{
                .root_source_file = owned_prefixes_lp,
                .target = target,
                .optimize = optimize,
            });
            const audit_owned_prefixes_host_mod = b.createModule(.{
                .root_source_file = owned_prefixes_lp,
                .target = b.graph.host,
                .optimize = optimize,
            });

            const audit_helper_mod = b.createModule(.{
                .root_source_file = b.path("src/public_api_enc_audit_test.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "quicksilver", .module = qs_mod },
                    .{ .name = "raw_encoder_vtable", .module = core.raw_encoder_vtable },
                },
            });
            const audit_helper_host_mod = b.createModule(.{
                .root_source_file = b.path("src/public_api_enc_audit_test.zig"),
                .target = b.graph.host,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "quicksilver", .module = core_host.root },
                    .{ .name = "raw_encoder_vtable", .module = core_host.raw_encoder_vtable },
                },
            });
            const audit_runner_mod = b.createModule(.{
                .root_source_file = audit_wf.add("public_api_enc_audit_all_placeholder.zig", ""),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
            });
            audit_runner_mod.addImport("public_api_enc_audit", audit_helper_mod);
            audit_runner_mod.addImport("audit_owned_prefixes", audit_owned_prefixes_mod);

            var mod_idx: usize = 0;
            var saw_quicksilver = false;
            var saw_quicktok = false;
            var saw_quickserve = false;
            var it = b.modules.iterator();
            while (it.next()) |entry| {
                const mname = entry.key_ptr.*;
                const mptr = entry.value_ptr.*;
                if (std.mem.eql(u8, mname, "quicksilver")) saw_quicksilver = true;
                if (std.mem.eql(u8, mname, "quicktok")) saw_quicktok = true;
                if (std.mem.eql(u8, mname, "quickserve")) saw_quickserve = true;
                const alias = b.fmt("pub_mod_{d}", .{mod_idx});
                audit_runner_mod.addImport(alias, mptr);
                src_buf.appendSlice(b.allocator, b.fmt("    audit.assertModuleCleanWithOwned(@import(\"{s}\"), \"{s}\", owned.OWNED_PREFIXES);\n", .{ alias, mname })) catch @panic("OOM");
                mod_idx += 1;
            }
            if (!saw_quicksilver or mod_idx == 0) {
                audit_step.dependOn(&b.addFail("public-api-enc-audit discovered no quicksilver b.addModule root").step);
            } else if (quicktok_mod_opt != null and !saw_quicktok) {
                audit_step.dependOn(&b.addFail("public-api-enc-audit missed registered quicktok module").step);
            } else if (quickserve_mod_opt != null and !saw_quickserve) {
                audit_step.dependOn(&b.addFail("public-api-enc-audit missed registered quickserve module").step);
            } else {
                src_buf.appendSlice(b.allocator, "}\n") catch @panic("OOM");
                audit_runner_mod.root_source_file = audit_wf.add("public_api_enc_audit_all.zig", src_buf.items);

                const audit_obj = b.addObject(.{
                    .name = "public-api-enc-audit",
                    .root_module = audit_runner_mod,
                });
                audit_step.dependOn(&audit_obj.step);
            }

            // Real-mode plants using the exact generated `audit_owned_prefixes.OWNED_PREFIXES`
            // shared with `public-api-enc-audit` (not standalone `&.{}`):
            // 1. Nested type in a path-dependency file (`radix_cache.zig`, different stem from `root.zig`): MUST FAIL.
            // 2. Nested type in a generated module (`fusion_kernels.zig`, different stem from `root.zig`): MUST FAIL.
            // 3. `std`/`std.Uri`/`builtin` aliases + `"root"` presence control: MUST PASS.
            {
                const p1_wf = b.addWriteFiles();
                _ = p1_wf.add("radix_cache.zig",
                    \\pub const Plant = struct {
                    \\    pub fn leak() *const fn (?*anyopaque, usize, u32) callconv(.c) void {
                    \\        unreachable;
                    \\    }
                    \\};
                    \\
                );
                const p1_root = p1_wf.add("root.zig",
                    \\const audit = @import("public_api_enc_audit");
                    \\const owned = @import("audit_owned_prefixes");
                    \\const rc = @import("radix_cache.zig");
                    \\const Root = struct {
                    \\    pub fn get() rc.Plant {
                    \\        return .{};
                    \\    }
                    \\};
                    \\comptime { audit.assertModuleCleanWithOwned(Root, "plant_path_dep", owned.OWNED_PREFIXES); }
                    \\
                );
                const p1_obj = b.addObject(.{
                    .name = "op-contract-neg-real-mode-path-dep-radix-cache",
                    .root_module = b.createModule(.{
                        .root_source_file = p1_root,
                        .target = b.graph.host,
                        .optimize = optimize,
                        .imports = &.{
                            .{ .name = "public_api_enc_audit", .module = audit_helper_host_mod },
                            .{ .name = "audit_owned_prefixes", .module = audit_owned_prefixes_host_mod },
                        },
                    }),
                });
                p1_obj.expect_errors = .{ .contains = "public API exposes raw compute-encoder hook function pointer at plant_path_dep.get() -> return.leak() -> return" };
                op_contract_neg_step.dependOn(&p1_obj.step);

                const p2_wf = b.addWriteFiles();
                _ = p2_wf.add("fusion_kernels.zig",
                    \\pub const Plant = struct {
                    \\    pub fn leak() *const fn (?*anyopaque, usize, u32) callconv(.c) void {
                    \\        unreachable;
                    \\    }
                    \\};
                    \\
                );
                const p2_root = p2_wf.add("root.zig",
                    \\const audit = @import("public_api_enc_audit");
                    \\const owned = @import("audit_owned_prefixes");
                    \\const fk = @import("fusion_kernels.zig");
                    \\const Root = struct {
                    \\    pub fn get() fk.Plant {
                    \\        return .{};
                    \\    }
                    \\};
                    \\comptime { audit.assertModuleCleanWithOwned(Root, "plant_generated", owned.OWNED_PREFIXES); }
                    \\
                );
                const p2_obj = b.addObject(.{
                    .name = "op-contract-neg-real-mode-generated-fusion-kernels",
                    .root_module = b.createModule(.{
                        .root_source_file = p2_root,
                        .target = b.graph.host,
                        .optimize = optimize,
                        .imports = &.{
                            .{ .name = "public_api_enc_audit", .module = audit_helper_host_mod },
                            .{ .name = "audit_owned_prefixes", .module = audit_owned_prefixes_host_mod },
                        },
                    }),
                });
                p2_obj.expect_errors = .{ .contains = "public API exposes raw compute-encoder hook function pointer at plant_generated.get() -> return.leak() -> return" };
                op_contract_neg_step.dependOn(&p2_obj.step);

                const p3_wf = b.addWriteFiles();
                const p3_root = p3_wf.add("root.zig",
                    \\const std = @import("std");
                    \\const builtin = @import("builtin");
                    \\const audit = @import("public_api_enc_audit");
                    \\const owned = @import("audit_owned_prefixes");
                    \\const StdAliasMod = struct {
                    \\    pub const std_alias = std;
                    \\    pub const uri_alias = std.Uri;
                    \\    pub const builtin_alias = builtin;
                    \\    pub fn getUri() std.Uri {
                    \\        unreachable;
                    \\    }
                    \\    pub fn getAtom() std.atomic.Value(?*anyopaque) {
                    \\        return .init(null);
                    \\    }
                    \\};
                    \\comptime {
                    \\    var saw_root = false;
                    \\    for (owned.OWNED_PREFIXES) |p| {
                    \\        if (std.mem.eql(u8, p, "root")) saw_root = true;
                    \\    }
                    \\    if (!saw_root) @compileError("expected 'root' in OWNED_PREFIXES (green control)");
                    \\    audit.assertModuleCleanWithOwned(StdAliasMod, "plant_std_alias", owned.OWNED_PREFIXES);
                    \\}
                    \\
                );
                const p3_obj = b.addObject(.{
                    .name = "op-contract-neg-real-mode-std-alias-and-root-green",
                    .root_module = b.createModule(.{
                        .root_source_file = p3_root,
                        .target = b.graph.host,
                        .optimize = optimize,
                        .imports = &.{
                            .{ .name = "public_api_enc_audit", .module = audit_helper_host_mod },
                            .{ .name = "audit_owned_prefixes", .module = audit_owned_prefixes_host_mod },
                        },
                    }),
                });
                op_contract_neg_step.dependOn(&p3_obj.step);
            }
        }

        // Compile-fail check: `quickmlx.api.markFastMetalKernelAppliedForTest` refused outside `builtin.is_test`.
        const qmlx_neg_src = audit_wf.add("mark_fast_metal_kernel_applied_test_only.zig",
            \\const quickmlx = @import("quickmlx");
            \\pub fn call() anyerror!void {
            \\    return quickmlx.mlx.markFastMetalKernelAppliedForTest(null);
            \\}
            \\comptime { _ = &call; }
            \\
        );
        const qmlx_neg_mod = b.createModule(.{
            .root_source_file = qmlx_neg_src,
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quickmlx", .module = qmlx_mod },
            },
        });
        const qmlx_neg_obj = b.addObject(.{
            .name = "op-contract-neg-mark-fast-metal-kernel-applied-test-only",
            .root_module = qmlx_neg_mod,
        });
        qmlx_neg_obj.expect_errors = .{ .contains = "markFastMetalKernelAppliedForTest is only available in test builds (`builtin.is_test`)" };
        op_contract_neg_step.dependOn(&qmlx_neg_obj.step);
    }

    var qs_step_memo: std.AutoHashMapUnmanaged(*std.Build.Step, bool) = .empty;
    var qs_step_stack: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
    if (verify_readonly_inputs) {
        var visited: std.AutoHashMapUnmanaged(*std.Build.Step, void) = .empty;
        var queue: std.ArrayListUnmanaged(*std.Build.Step) = .empty;
        visited.put(b.allocator, test_all_step, {}) catch @panic("OOM");
        queue.append(b.allocator, test_all_step) catch @panic("OOM");
        var qi: usize = 0;
        var attached_count: usize = 0;
        while (qi < queue.items.len) : (qi += 1) {
            const st = queue.items[qi];
            if (GraphQuery.isLeafExecStep(st) and GraphQuery.stepUsesQuicksilver(b.allocator, st, &qs_flag_roots, &qs_step_memo, &qs_step_stack)) {
                verify_ro_headless_step.dependOn(st);
                attached_count += 1;
            }
            for (st.dependencies.items) |dep| {
                const gop = visited.getOrPut(b.allocator, dep) catch @panic("OOM");
                if (!gop.found_existing) {
                    queue.append(b.allocator, dep) catch @panic("OOM");
                }
            }
        }
        if (attached_count == 0) {
            verify_ro_headless_step.dependOn(&b.addFail("verify-readonly-headless-test discovered 0 quicksilver-importing test steps").step);
        }
    }

    // Last, when every step has its name: rule A2 looks the root steps up in this list and need not run `zig build -l` on this file again.
    if (run_kg_check_opt) |run_kg_check| {
        const names = std.mem.join(b.allocator, "\n", b.top_level_steps.keys()) catch @panic("OOM");
        run_kg_check.addArg("--root-steps");
        run_kg_check.addFileArg(b.addWriteFiles().add("root_steps.txt", names));
    }
}

/// Embeds schema-2 serving recipes under `packages/quickserve/recipes/<backend>/*.{yaml,yml}`
/// into a generated Zig module so `qsrv` with `--engine builtin` finds Quicksilver's
/// own package recipes even when invoked outside a source checkout (#824, #1591).
fn addBuiltinRecipesModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    return quickdevice_build.addBuiltinRecipesModule(b, "packages/quickserve/recipes", target, optimize);
}
