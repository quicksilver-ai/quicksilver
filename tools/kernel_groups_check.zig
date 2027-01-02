// SPDX-License-Identifier: Apache-2.0
//! Host-independent kernel-group invariant checker (`zig build kernel-groups-check`).
//!
//! A kernel group is a folder `packages/quickgroup-*` other than `quickgroup-catalog` and the host code (`*-host`). The name of
//! a group has `_` where its folder has `-`: `nax_int8` is `packages/quickgroup-nax-int8`. `package_deps_check.zig` owns this
//! rule (`groupOfFolder`, `groupDir`).
//!
//! Enforces these invariants across the kernel groups:
//!   - R1: Composable headers (`<g>/**/*.qkh.hpp`) sit directly in `<g>/kernels/`
//!         (or in a mirrored sub-lane `<g>/kernels/{shared,bf16,int8}/`), equal each group's
//!         `units.zig` `KERNEL_UNITS` table entry, belong to a tabled group, and have globally
//!         unique basenames across all groups.
//!   - R2: No `backends.tsv` row names a `*.qkh.hpp`. Standalone units (`kernels/**/*.qk.hpp`,
//!         `kernels/**/*.metal`, and `kernels/<chip>/*.s`, excluding `.h` includes) equal
//!         `backends.tsv` rows when the file exists (groups without `backends.tsv` default to
//!         all backends + `precise` for `.qk.hpp`/`.metal`, and fail closed on any `.s` unit).
//!   - R2b: Each static unit in `packages/quickgroup-catalog/src/metal_units.zig` declares the exact math mode of its
//!          `backends.tsv` row (or `precise` for a group with no `backends.tsv`).
//!   - R3: `G/quickpack.yaml` `endpoints:` equals the union of `G`'s unit backends (generated
//!         `manifest.tsv` for composable headers, `backends.tsv` / default-all for standalone
//!         units; `rdna4_hsa` maps to `rdna4`). Groups with no units (`common`, `qwen4`) skip.
//!   - R4: Every `quickpack.yaml` `dependencies:` covers cross-package `@import`, `.cpp_header`
//!         / composable header references (resolved via `KERNEL_UNITS`), and C/C++/MSL `#include`
//!         references, is acyclic, and has zero stale waivers or allowlist entries (#905).
//!         An `@import` that only a test uses (a `test` block, or a test file) needs no entry.
//!   - R5: Quicksilver-owned kernels of the kernel groups must not call hardware
//!         `sin`/`cos`/`sincos`/`sinpi`/`cospi`/`exp2` directly; they must use `qs_rope_math.h`
//!         (#1123). Checked over the C/C++ line-spliced, comment-stripped, `#define`-aware token
//!         stream. Only explicit out-of-scope MLX-parity, Qwen4 fusion, attention-softmax `exp2`,
//!         and `qs_kernel.h` wrapper definitions are allowlisted with exact call counts.
//!         (`packages/mlx_stock_metal/jit/utils_preamble.metal` is pinned verbatim by SHA-256
//!         by per-file `*.sha256` sidecars under `packages/mlx_stock_metal/` and verified by `scripts/check-mlx-stock-metal.py`.)

//!   - R6: Kernel sources of the kernel groups and of `packages/qs_nonfinite/` (excluding the single-owner
//!         `packages/qs_nonfinite/qs_nonfinite.h`) must not call raw non-finite-unsafe `max`/`min`/`fmax`/
//!         `fmin`/`clamp`/`isnan`/`isfinite`/`simd_max`/`simd_min` outside an explicit,
//!         monotonically shrinking allowlist (`NONFINITE_ALLOWLIST`), enforced via the shared
//!         `qs_nonfinite_lint` scanner (`packages/qs_nonfinite/nonfinite_lint.zig`).
//!   - R7: No build file, script, or Zig source may read or copy raw disk
//!         `packages/quickgroup-common/include/qs_kernel.h` outside the single-owner splice sites
//!         (`header.zig` and `build.zig` of `packages/quickgroup-common/`) and read-only path-identity
//!         metadata/tests (`RAW_QS_KERNEL_H_ALLOWLIST`). Consumers must use the exported
//!         flattened `qs_kernel_h` artifact (`qs_dep.namedLazyPath("qs_kernel_h")` or
//!         `zig build qs-kernel-h`).

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const kg_common_hdr = @import("quickgroup_common_header");
const metal_units_mod = @import("metal_units");
const nonfinite_lint = @import("qs_nonfinite_lint");
const pkg_deps = @import("package_deps_check.zig");
const repo_roots = @import("repo_roots");
const manifest_schema = @import("manifest_schema");

const btsv = kg_common_hdr.backends_tsv;
const groupDir = pkg_deps.groupDir;

/// Names of kernel groups that intentionally do not ship a `quickpack.yaml`.
pub const NON_PACKAGE_GROUP_DIRS = [_][]const u8{};

/// Non-package Zig modules owned by a specific kernel-group package (not matching `quickgroup_<dir>`).
pub const OwnedAuxModule = struct {
    mod: []const u8,
    pkg: []const u8,
};

pub const OWNED_AUX_MODULES = [_]OwnedAuxModule{
    .{ .mod = "qs_fusion_generated", .pkg = "quickgroup-fusion" },
    .{ .mod = "precompiled_metallibs", .pkg = "quickgroup-catalog" },
    .{ .mod = "fc_probe_metallib", .pkg = "quickgroup-catalog" },
};

/// Explicit allowlist of synthetic `build.zig` option modules that are not packages.
/// Covered automatically by `--imports <imports.tsv>` (`<options>`); kept empty here.
pub const BUILD_OPTION_MODULES = [_][]const u8{};

/// Build-time generated C++ headers included by name inside a package's own host-verify tests.
pub const GeneratedLocalHeader = struct {
    pkg: []const u8,
    header: []const u8,
};

pub const GENERATED_LOCAL_HEADERS = [_]GeneratedLocalHeader{
    .{ .pkg = "quickgroup-fusion", .header = "linear_rms_scale_metal.hpp" },
};

/// Explicit R5 allowlist of files permitted to call hardware `sin`/`cos`/`exp2` directly,
/// pinned to exact call counts so adding a new hardware call in any file (or leaving a stale
/// allowlist entry after migrating a kernel) fails closed (#1123).
pub const HwTrigAllowlistEntry = struct {
    rel_path: []const u8,
    sincos_calls: usize,
    exp2_calls: usize,
    reason: []const u8,
};

pub const HW_TRIG_ALLOWLIST = [_]HwTrigAllowlistEntry{
    .{
        .rel_path = "packages/quickgroup-common/include/qs_kernel.h",
        .sincos_calls = 12,
        .exp2_calls = 7,
        .reason = "portable backend wrapper definitions (qs_sin/cos/fast_sin/fast_cos/exp2_f32) and the shared softmax rescale (#922)",
    },
    .{
        .rel_path = "packages/quickgroup-ops/kernels/ops_norm_reduce_core.qkh.hpp",
        .sincos_calls = 6,
        .exp2_calls = 3,
        .reason = "stock-MLX parity OpsRopeMlxHelpers::run_mlx only",
    },
    .{
        .rel_path = "packages/quickgroup-fusion/kernels/head_norm_rope_core.qkh.hpp",
        .sincos_calls = 10,
        .exp2_calls = 2,
        .reason = "shared fusion cores imported by turbonax (legacy HeadNormRopeCore #1123 + additive HeadNormRopeMlxCore #2431; legacy removal tracked in #2447)",
    },
    .{
        .rel_path = "packages/quickgroup-ops/kernels/qs_ops_sdpa.qk.hpp",
        .sincos_calls = 0,
        .exp2_calls = 1,
        .reason = "attention softmax exp2 only",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/qs_mlx_nax_sdpa.metal",
        .sincos_calls = 0,
        .exp2_calls = 4,
        .reason = "stock-MLX NAX SDPA softmax exp2 only",
    },
};

/// Explicit, monotonically shrinking R6 allowlist of existing kernel files containing raw
/// `max`/`min`/`fmax`/`fmin`/`clamp`/`isnan`/`isfinite`/`simd_max`/`simd_min` calls.
/// Adding a new call in any file (`observed > max_calls`) fails closed; removing calls
/// without shrinking this table (`observed < max_calls`) also fails closed as stale so
/// the allowlist can only shrink toward 0.
pub const NonfiniteAllowlistEntry = nonfinite_lint.AllowlistEntry;

pub const NONFINITE_ALLOWLIST = [_]NonfiniteAllowlistEntry{
    .{
        .rel_path = "packages/quickgroup-common/include/qs_kernel.h",
        .max_calls = 32,
        .reason = "portable backend wrapper definitions (qs_fmax/max/min/clamp/simd_max/isfinite_f32) pending migration",
    },
    .{
        .rel_path = "packages/quickgroup-common/include/qs_smoke_kernel.qk.hpp",
        .max_calls = 3,
        .reason = "existing smoke kernel qs_fmax / QS_SIMD_MAX calls pending qs_nonfinite.h migration",
    },
    .{
        .rel_path = "packages/quickgroup-fusion/kernels/fwht256_core.qkh.hpp",
        .max_calls = 1,
        .reason = "existing qs_fwht::isfinite_f32 call pending qs_isfinite migration",
    },
    .{
        .rel_path = "packages/quickgroup-fusion/kernels/x8_x17_extensions.qkh.hpp",
        .max_calls = 2,
        .reason = "existing qs_clamp_f32 / qs_simd_max_fast calls pending qs_nonfinite.h migration",
    },
    .{
        .rel_path = "packages/quickgroup-llm/kernels/llm_transcendental_core.qkh.hpp",
        .max_calls = 7,
        .reason = "existing qs_max_f32 / qs_clamp_f32 / qs_simd_max_fast calls pending qs_nonfinite.h migration",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/nax_ops_core.qkh.hpp",
        .max_calls = 6,
        .reason = "integer tile-extent min() bounds pending qs_min_i32 migration",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/qs_mlx_nax_gemm.metal",
        .max_calls = 1,
        .reason = "stock-MLX NAX GEMM baseline",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/qs_mlx_nax_gemm_fused.metal",
        .max_calls = 2,
        .reason = "stock-MLX NAX fused GEMM baseline",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/qs_mlx_nax_gemm_splitk.metal",
        .max_calls = 4,
        .reason = "stock-MLX NAX split-K GEMM baseline",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/qs_mlx_nax_gemm_thin.metal",
        .max_calls = 1,
        .reason = "stock-MLX NAX thin GEMM baseline",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/qs_mlx_nax_qmm.metal",
        .max_calls = 23,
        .reason = "stock-MLX NAX QMM baseline",
    },
    .{
        .rel_path = "packages/quickgroup-nax/kernels/qs_mlx_nax_sdpa.metal",
        .max_calls = 9,
        .reason = "stock-MLX NAX SDPA baseline",
    },
    .{
        .rel_path = "packages/quickgroup-nax-int8/kernels/nax_int8_epilogues.qkh.hpp",
        .max_calls = 2,
        .reason = "integer column-clamp metal::min() bounds pending migration",
    },
    .{
        .rel_path = "packages/quickgroup-nax-int8/kernels/nax_int8_hint_loaders.qkh.hpp",
        .max_calls = 3,
        .reason = "integer tile-clamp metal::min() bounds pending migration",
    },
    .{
        .rel_path = "packages/quickgroup-nax-int8/kernels/nax_int8_k_fold_hooks.qkh.hpp",
        .max_calls = 8,
        .reason = "integer tile-clamp metal::min() bounds pending migration",
    },
    .{
        .rel_path = "packages/quickgroup-ops/kernels/ops_matmul_core.qkh.hpp",
        .max_calls = 12,
        .reason = "integer tile-extent min() bounds pending migration",
    },
    .{
        .rel_path = "packages/quickgroup-ops/kernels/ops_norm_reduce_core.qkh.hpp",
        .max_calls = 50,
        .reason = "existing reduction/softmax max/min/fmax/fmin/simd_max sites pending qs_nonfinite.h migration",
    },
    .{
        .rel_path = "packages/quickgroup-ops/kernels/qs_ops_copy.qk.hpp",
        .max_calls = 4,
        .reason = "integer copy-tile min() bounds pending migration",
    },
    .{
        .rel_path = "packages/quickgroup-ops/kernels/qs_ops_matmul_mlx.qk.hpp",
        .max_calls = 9,
        .reason = "stock-MLX matmul integer bounds pending migration",
    },
    .{
        .rel_path = "packages/quickgroup-ops/kernels/qs_ops_sdpa.qk.hpp",
        .max_calls = 13,
        .reason = "existing SDPA max/min/simd_max sites pending qs_nonfinite.h migration",
    },
};

pub const RefKind = enum {
    zig_import,
    cpp_header,
    c_include,
};

pub const WaivedRef = struct {
    dep: []const u8,
    kind: RefKind,
    detail: ?[]const u8 = null,
};

pub const TrackedException = struct {
    package: []const u8,
    waived: []const WaivedRef,
    issue: []const u8,
    reason: []const u8,
};

/// Tracked R4 dependency exceptions (empty: #905 Step 2 removed the fusion <-> nax_* cycle).
pub const TRACKED_EXCEPTIONS = [_]TrackedException{};

pub const GroupUnitList = struct {
    group: []const u8,
    units: []const []const u8,
};

pub const MetalUnitSpec = struct {
    name: []const u8,
    modes: []const []const u8,
    metal_std: ?[]const u8 = null,
};

pub const AllowlistConfig = struct {
    non_package_dirs: []const []const u8 = &NON_PACKAGE_GROUP_DIRS,
    owned_aux_modules: []const OwnedAuxModule = &OWNED_AUX_MODULES,
    build_option_modules: []const []const u8 = &BUILD_OPTION_MODULES,
    generated_local_headers: []const GeneratedLocalHeader = &GENERATED_LOCAL_HEADERS,
    hw_trig_allowlist: []const HwTrigAllowlistEntry = &HW_TRIG_ALLOWLIST,
    nonfinite_allowlist: []const NonfiniteAllowlistEntry = &NONFINITE_ALLOWLIST,
    import_map: ?*const pkg_deps.ImportMap = null,
    /// Package folders below a package root that have a `quickpack.yaml`, as `packages/quickformats`.
    top_pkg_manifests: ?*const std.StringHashMapUnmanaged(void) = null,
    backends_dir_fd: ?fsopen.Fd = null,
    check_stale: bool = true,
    quiet: bool = false,
};

fn logFail(quiet: bool, comptime fmt: []const u8, args: anytype) void {
    if (!quiet) std.debug.print(fmt, args);
}

const AllowlistHits = struct {
    non_package_dirs: []usize,
    owned_aux_modules: []usize,
    build_option_modules: []usize,
    generated_local_headers: []usize,
    hw_trig_allowlist: []usize,
    /// The first R5 finding. The scan goes on after it: a file that was never read would make its allowlist entry look stale.
    hw_trig_err: ?CheckError = null,
    nonfinite_allowlist: []usize,
    /// The first R6 finding. The scan goes on after it so remaining allowlist entries are still visited.
    nonfinite_err: ?CheckError = null,

    fn init(a: std.mem.Allocator, cfg: AllowlistConfig) !AllowlistHits {
        const np = try a.alloc(usize, cfg.non_package_dirs.len);
        errdefer a.free(np);
        @memset(np, 0);
        const oa = try a.alloc(usize, cfg.owned_aux_modules.len);
        errdefer a.free(oa);
        @memset(oa, 0);
        const bo = try a.alloc(usize, cfg.build_option_modules.len);
        errdefer a.free(bo);
        @memset(bo, 0);
        const gl = try a.alloc(usize, cfg.generated_local_headers.len);
        errdefer a.free(gl);
        @memset(gl, 0);
        const ht = try a.alloc(usize, cfg.hw_trig_allowlist.len);
        errdefer a.free(ht);
        @memset(ht, 0);
        const nf = try a.alloc(usize, cfg.nonfinite_allowlist.len);
        errdefer a.free(nf);
        @memset(nf, 0);
        return .{
            .non_package_dirs = np,
            .owned_aux_modules = oa,
            .build_option_modules = bo,
            .generated_local_headers = gl,
            .hw_trig_allowlist = ht,
            .nonfinite_allowlist = nf,
        };
    }

    fn deinit(self: *AllowlistHits, a: std.mem.Allocator) void {
        a.free(self.non_package_dirs);
        a.free(self.owned_aux_modules);
        a.free(self.build_option_modules);
        a.free(self.generated_local_headers);
        a.free(self.hw_trig_allowlist);
        a.free(self.nonfinite_allowlist);
    }
};

pub const DepRef = struct {
    target_pkg: []const u8,
    kind: RefKind,
    file: []const u8,
    detail: []const u8,
};

pub const StandaloneUnit = struct {
    rel_path: []const u8,
    basename: []const u8,
    backends: btsv.BackendMask,
    math_mode: btsv.UnitMathMode,
};

pub const PackageInfo = struct {
    /// The name of the group, as `nax_int8`. `groupDir` gives its folder.
    dir_name: []const u8,
    pkg_name: []const u8,
    endpoints: btsv.BackendMask = .{},
    has_endpoints: bool = false,
    declared_deps: std.ArrayListUnmanaged([]const u8) = .empty,
    owned_headers: std.ArrayListUnmanaged([]const u8) = .empty,
    standalone_units: std.ArrayListUnmanaged(StandaloneUnit) = .empty,
    has_backends_tsv: bool = false,
    refs: std.ArrayListUnmanaged(DepRef) = .empty,

    pub fn deinit(self: *PackageInfo, a: std.mem.Allocator) void {
        a.free(self.dir_name);
        a.free(self.pkg_name);
        for (self.declared_deps.items) |d| a.free(d);
        self.declared_deps.deinit(a);
        for (self.owned_headers.items) |h| a.free(h);
        self.owned_headers.deinit(a);
        for (self.standalone_units.items) |u| {
            a.free(u.rel_path);
            a.free(u.basename);
        }
        self.standalone_units.deinit(a);
        for (self.refs.items) |r| {
            a.free(r.target_pkg);
            a.free(r.file);
            a.free(r.detail);
        }
        self.refs.deinit(a);
    }

    pub fn hasDeclaredDep(self: *const PackageInfo, dep_name: []const u8) bool {
        for (self.declared_deps.items) |d| {
            if (std.mem.eql(u8, d, dep_name)) return true;
        }
        return false;
    }

    pub fn addOwnedHeader(self: *PackageInfo, a: std.mem.Allocator, basename: []const u8) !void {
        if (self.ownsHeader(basename)) return;
        try self.owned_headers.append(a, try a.dupe(u8, basename));
    }

    pub fn ownsHeader(self: *const PackageInfo, basename: []const u8) bool {
        for (self.owned_headers.items) |h| {
            if (std.mem.eql(u8, h, basename)) return true;
        }
        return false;
    }

    pub fn addRef(
        self: *PackageInfo,
        a: std.mem.Allocator,
        target_pkg: []const u8,
        kind: RefKind,
        file: []const u8,
        detail: []const u8,
    ) !void {
        if (std.mem.eql(u8, target_pkg, self.pkg_name)) return;
        for (self.refs.items) |existing| {
            if (existing.kind == kind and
                std.mem.eql(u8, existing.target_pkg, target_pkg) and
                std.mem.eql(u8, existing.detail, detail))
            {
                return;
            }
        }
        try self.refs.append(a, .{
            .target_pkg = try a.dupe(u8, target_pkg),
            .kind = kind,
            .file = try a.dupe(u8, file),
            .detail = try a.dupe(u8, detail),
        });
    }
};

pub const CheckError = error{
    // R1
    InvalidGroupTable,
    MisplacedComposableHeader,
    UntabledComposableGroup,
    UnlistedComposableHeader,
    MissingComposableHeader,
    DuplicateComposableHeaderBasename,
    // R2
    ComposableHeaderInBackendsTsv,
    MissingBackendsTsvRow,
    ExtraBackendsTsvRow,
    InvalidAssemblyUnitPath,
    InvalidAssemblyBackend,
    // R2b
    UnknownMetalUnit,
    AmbiguousMetalUnit,
    MissingGeneratedMetalUnit,
    MetalUnitMathModeMismatch,
    MetalUnitStdMismatch,
    // R3
    InvalidGeneratedManifest,
    EndpointMismatch,
    // R4
    InvalidGroupFolder,
    InvalidManifest,
    MissingGroupManifest,
    InvalidZigSource,
    UnknownZigImport,
    UnknownCppHeaderPrefix,
    UnknownCppInclude,
    MissingManifestDependency,
    CyclicManifestDependency,
    StaleTrackedException,
    StaleAllowlistEntry,
    // R5
    ForbiddenHardwareTrigCall,
    // R6
    ForbiddenNonfiniteUnsafeCall,
    // R7
    ForbiddenRawQsKernelHeaderRead,
    OutOfMemory,
};

pub const RawQsKernelHAllowEntry = struct {
    rel_path: []const u8,
    max_refs: ?usize,
    reason: []const u8,
};

/// Single-owner splice sites + read-only path-identity metadata/test files permitted to
/// mention `include/qs_kernel.h`. No other script, tool, build file, or Zig source may
/// read or copy raw `packages/quickgroup-common/include/qs_kernel.h`.
pub const RAW_QS_KERNEL_H_ALLOWLIST = [_]RawQsKernelHAllowEntry{
    .{
        .rel_path = "packages/quickgroup-common/build.zig",
        .max_refs = 1,
        .reason = "`QS_KERNEL_H`, the flattened header that the named LazyPath `qs_kernel_h` and the step `qs-kernel-h` hand out",
    },
    .{
        .rel_path = "packages/quickgroup-common/header.zig",
        .max_refs = 3,
        .reason = "single-owner comptime splice `QS_KERNEL_HEADER`, `QS_KERNEL_HEADER_PATH`, and negative #error guard assertion",
    },
    .{
        .rel_path = "tools/kernel_groups_check.zig",
        .max_refs = null,
        .reason = "R5/R6/R7 allowlist path constants and unit tests (never reads raw header as C/Metal)",
    },
    .{
        .rel_path = "packages/quickgroup-elem/test/conformance_tests.zig",
        .max_refs = null,
        .reason = "header identity path string assertion only",
    },
    .{
        .rel_path = "packages/quickgroup-llm/test/conformance_tests.zig",
        .max_refs = null,
        .reason = "header identity path string assertion only",
    },
    .{
        .rel_path = "scripts/check-kernel-owners.py",
        .max_refs = null,
        .reason = "static owner-header path constant for symbol ownership audit",
    },
    .{
        .rel_path = "scripts/ci/test-ci-path-router.py",
        .max_refs = null,
        .reason = "CI path-router unit-test path string only",
    },
    .{
        .rel_path = "packages/quickgroup-catalog/src/qs_aot.zig",
        .max_refs = null,
        .reason = "AOT metadata header path unit-test assertions only",
    },
    .{
        .rel_path = "scripts/test-check-llm-air-equiv.py",
        .max_refs = null,
        .reason = "LLM AIR equivalence unit-test path string only",
    },
};

pub const ImportResolution = union(enum) {
    ignore,
    package: []const u8,
    unknown,
};

fn recordErr(first_err: *?anyerror, err: anyerror) void {
    if (first_err.* == null) first_err.* = err;
}

fn pathBasename(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| return path[idx + 1 ..];
    return path;
}

fn parseEndpointToken(tok: []const u8) ?btsv.BackendMask {
    if (std.mem.eql(u8, tok, "metal")) return .{ .metal = true };
    if (std.mem.eql(u8, tok, "cuda")) return .{ .cuda = true };
    if (std.mem.eql(u8, tok, "hip")) return .{ .hip = true };
    if (std.mem.eql(u8, tok, "rdna4")) return .{ .rdna4_hsa = true };
    return null;
}

fn formatBackendMask(mask: btsv.BackendMask, buf: *[64]u8) []const u8 {
    var pos: usize = 0;
    inline for (.{
        .{ .ok = mask.metal, .name = "metal" },
        .{ .ok = mask.cuda, .name = "cuda" },
        .{ .ok = mask.hip, .name = "hip" },
        .{ .ok = mask.rdna4_hsa, .name = "rdna4" },
    }) |item| {
        if (item.ok) {
            if (pos > 0) {
                buf[pos] = ',';
                pos += 1;
            }
            @memcpy(buf[pos .. pos + item.name.len], item.name);
            pos += item.name.len;
        }
    }
    if (pos == 0) return "<none>";
    return buf[0..pos];
}

/// Parse `package.name`, `endpoints:`, and top-level `dependencies:` from `quickpack.yaml`
/// using `qsyaml` (single YAML parser owner).
pub fn parseManifestSummary(
    a: std.mem.Allocator,
    dir_name: []const u8,
    yaml_bytes: []const u8,
) !PackageInfo {
    var doc = qsyaml.parse(a, yaml_bytes, .{}) catch return error.InvalidManifest;
    defer doc.deinit();

    const root_map = switch (doc.root) {
        .map => |m| m,
        else => return error.InvalidManifest,
    };
    const pkg_node = root_map.entries.get("package") orelse return error.InvalidManifest;
    const pkg_map = switch (pkg_node) {
        .map => |m| m,
        else => return error.InvalidManifest,
    };
    const name_node = pkg_map.entries.get("name") orelse return error.InvalidManifest;
    const name_str = name_node.asString("package.name", null) catch return error.InvalidManifest;
    if (name_str.len == 0) return error.InvalidManifest;

    var info: PackageInfo = .{
        .dir_name = try a.dupe(u8, dir_name),
        .pkg_name = try a.dupe(u8, name_str),
    };
    errdefer info.deinit(a);

    if (root_map.entries.get("endpoints")) |ep_node| {
        if (!ep_node.isNull()) {
            const ep_seq = ep_node.asList("endpoints", null) catch return error.InvalidManifest;
            var mask: btsv.BackendMask = .{};
            for (ep_seq) |item| {
                const s = item.asString("endpoints[]", null) catch return error.InvalidManifest;
                const bit = parseEndpointToken(s) orelse return error.InvalidManifest;
                if ((bit.metal and mask.metal) or
                    (bit.cuda and mask.cuda) or
                    (bit.hip and mask.hip) or
                    (bit.rdna4_hsa and mask.rdna4_hsa))
                {
                    return error.InvalidManifest;
                }
                mask = mask.merge(bit);
            }
            info.endpoints = mask;
            info.has_endpoints = true;
        }
    }

    for (manifest_schema.DEP_SECTION_KEYS) |section| {
        const deps_node = root_map.entries.get(section) orelse continue;
        if (!deps_node.isNull()) {
            const deps_map = switch (deps_node) {
                .map => |m| m,
                else => return error.InvalidManifest,
            };
            var it = deps_map.entries.iterator();
            while (it.next()) |entry| {
                try info.declared_deps.append(a, try a.dupe(u8, entry.key_ptr.*));
            }
        }
    }
    return info;
}

fn isValidComposableUnitRel(rel: []const u8) bool {
    if (!std.mem.endsWith(u8, rel, ".qkh.hpp")) return false;
    if (rel.len <= ".qkh.hpp".len or rel[0] == '/' or std.mem.indexOf(u8, rel, "..") != null) return false;
    if (std.mem.indexOfScalar(u8, rel, '/')) |slash| {
        const sublane = rel[0..slash];
        const base = rel[slash + 1 ..];
        if (std.mem.indexOfScalar(u8, base, '/') != null) return false;
        if (base.len <= ".qkh.hpp".len) return false;
        return std.mem.eql(u8, sublane, "shared") or
            std.mem.eql(u8, sublane, "bf16") or
            std.mem.eql(u8, sublane, "int8");
    }
    return true;
}

fn findComposableOwnerGroup(kernel_groups: []const GroupUnitList, name: []const u8) ?[]const u8 {
    for (kernel_groups) |kg| {
        for (kg.units) |u| {
            if (std.mem.eql(u8, u, name) or std.mem.eql(u8, pathBasename(u), name)) return kg.group;
        }
    }
    return null;
}

fn groupOwnsComposableUnit(kernel_groups: []const GroupUnitList, group: []const u8, unit_rel: []const u8) bool {
    for (kernel_groups) |kg| {
        if (!std.mem.eql(u8, kg.group, group)) continue;
        for (kg.units) |u| {
            if (std.mem.eql(u8, u, unit_rel)) return true;
        }
    }
    return false;
}

fn isTabledComposableGroup(kernel_groups: []const GroupUnitList, group: []const u8) bool {
    for (kernel_groups) |kg| {
        if (std.mem.eql(u8, kg.group, group)) return true;
    }
    return false;
}

fn findPackageByDir(packages: []const PackageInfo, dir_name: []const u8) ?[]const u8 {
    for (packages) |pkg| {
        if (std.mem.eql(u8, pkg.dir_name, dir_name)) return pkg.pkg_name;
    }
    return null;
}

/// Returns true iff `s` contains at least one valid Zig `std.fmt` placeholder (`{...}` where
/// `{` is not escaped as `{{`, has a matching `}`, and contains only valid format-spec chars).
pub fn hasValidFmtPlaceholder(s: []const u8) bool {
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == '{') {
            if (i + 1 < s.len and s[i + 1] == '{') {
                i += 2;
                continue;
            }
            var j: usize = i + 1;
            var valid_inner = true;
            while (j < s.len and s[j] != '}') : (j += 1) {
                const ch = s[j];
                const ok = std.ascii.isAlphanumeric(ch) or
                    ch == '_' or ch == '.' or ch == ':' or ch == '<' or ch == '>' or
                    ch == '=' or ch == '^' or ch == '+' or ch == '-' or ch == '?' or
                    ch == '[' or ch == ']';
                if (!ok) {
                    valid_inner = false;
                    break;
                }
            }
            if (valid_inner and j < s.len and s[j] == '}') {
                return true;
            }
            return false;
        }
        i += 1;
    }
    return false;
}

/// Resolve a Zig `@import("...")` target to its owning quickpack package name, `.ignore` for
/// stdlib / local `.zig` / toolchain (`quicksilver`) / group's own `units` / explicit
/// `BUILD_OPTION_MODULES`, or `.unknown` (fail closed).
pub fn resolveZigImportPackage(
    packages: []const PackageInfo,
    kernel_groups: []const GroupUnitList,
    current_dir_name: []const u8,
    mod_name: []const u8,
    allowlist: AllowlistConfig,
    hits: ?*AllowlistHits,
) ImportResolution {
    if (std.mem.eql(u8, mod_name, "std") or
        std.mem.eql(u8, mod_name, "builtin") or
        std.mem.eql(u8, mod_name, "root") or
        std.mem.eql(u8, mod_name, "quicksilver") or
        std.mem.endsWith(u8, mod_name, ".zig"))
    {
        return .ignore;
    }
    if (std.mem.eql(u8, mod_name, "units") and isTabledComposableGroup(kernel_groups, current_dir_name)) {
        return .ignore;
    }
    for (allowlist.build_option_modules, 0..) |opt_mod, idx| {
        if (std.mem.eql(u8, mod_name, opt_mod)) {
            if (hits) |h| h.build_option_modules[idx] += 1;
            return .ignore;
        }
    }
    // Before the import map: which packages a generated module reads can depend on the platform, its owner cannot.
    for (allowlist.owned_aux_modules, 0..) |aux, idx| {
        if (std.mem.eql(u8, mod_name, aux.mod)) {
            if (hits) |h| h.owned_aux_modules[idx] += 1;
            return .{ .package = aux.pkg };
        }
    }
    if (allowlist.import_map) |imap| {
        if (imap.entries.get(mod_name)) |resolved| {
            switch (resolved) {
                .options, .external => return .ignore,
                .single_dir => |owner_dir| {
                    if (std.mem.eql(u8, owner_dir, ".") or std.mem.eql(u8, owner_dir, pkg_deps.CORE)) return .ignore;
                    if (pkg_deps.groupOfDir(owner_dir)) |group| {
                        if (findPackageByDir(packages, group.name())) |pname| return .{ .package = pname };
                    }
                    if (repo_roots.packageRootOf(owner_dir)) |r| {
                        const pdir = owner_dir[r.len + 1 ..];
                        if (std.mem.indexOfScalar(u8, pdir, '/') == null) {
                            if (allowlist.top_pkg_manifests) |tpm| {
                                if (!tpm.contains(owner_dir)) return .ignore;
                            }
                            return .{ .package = pdir };
                        }
                    }
                    return .ignore;
                },
                .multi_generated => {},
            }
        }
    }

    // Match discovered kernel groups dynamically: `quickgroup_<dir>` or `quickgroup_<dir>_*`.
    // Prefer the longest matching `dir_name` so `nax_bf16` / `nax_int8` beat `nax`.
    var best_pkg: ?[]const u8 = null;
    var best_len: usize = 0;
    for (packages) |pkg| {
        if (!std.mem.startsWith(u8, mod_name, "quickgroup_")) continue;
        const rest = mod_name["quickgroup_".len..];
        if (std.mem.eql(u8, rest, pkg.dir_name) or
            (std.mem.startsWith(u8, rest, pkg.dir_name) and rest.len > pkg.dir_name.len and rest[pkg.dir_name.len] == '_'))
        {
            if (pkg.dir_name.len > best_len) {
                best_len = pkg.dir_name.len;
                best_pkg = pkg.pkg_name;
            }
        }
    }
    if (best_pkg) |pkg_name| return .{ .package = pkg_name };
    // A build.zig imports the build.zig of a package, which has no module of that name.
    if (allowlist.top_pkg_manifests) |tpm| {
        var dirs = tpm.keyIterator();
        while (dirs.next()) |dir| {
            const parent = repo_roots.packageRootOf(dir.*) orelse continue;
            const name = dir.*[parent.len + 1 ..];
            if (!isZonNameOf(name, mod_name)) continue;
            return if (std.mem.eql(u8, dir.*, pkg_deps.CORE)) .ignore else .{ .package = name };
        }
    }
    return .unknown;
}

/// Whether `zon_name` is the name that a build.zig.zon gives to the package in `folder`: `_` stands for `-`.
fn isZonNameOf(folder: []const u8, zon_name: []const u8) bool {
    if (folder.len != zon_name.len) return false;
    for (folder, zon_name) |f, z| {
        const want = if (f == '-') '_' else f;
        if (z != want) return false;
    }
    return true;
}

/// Resolve a standalone header prefix (`quickformats` or a kernel-group dir) to its package.
pub fn resolveHeaderPrefixPackage(
    packages: []const PackageInfo,
    prefix: []const u8,
) ?[]const u8 {
    if (std.mem.eql(u8, prefix, "quickformats")) return "quickformats";
    return findPackageByDir(packages, prefix);
}

/// Single owner mapping a `.qkh.hpp` or `.qk.hpp` reference to its owning package.
/// Composable `.qkh.hpp` headers are resolved exclusively from the `KERNEL_UNITS` table
/// (and their `<prefix>/` must match the owning group); standalone `.qk.hpp` headers resolve
/// by group directory prefix.
pub fn resolveKernelHeaderPackage(
    packages: []const PackageInfo,
    kernel_groups: []const GroupUnitList,
    prefix: []const u8,
    unit_rel_or_base: []const u8,
) ?[]const u8 {
    if (std.mem.endsWith(u8, unit_rel_or_base, ".qkh.hpp")) {
        if (groupOwnsComposableUnit(kernel_groups, prefix, unit_rel_or_base)) {
            return findPackageByDir(packages, prefix);
        }
        return null;
    }
    return resolveHeaderPrefixPackage(packages, prefix);
}

fn isKernelHeaderLiteral(s: []const u8) bool {
    return std.mem.endsWith(u8, s, ".qk.hpp") or std.mem.endsWith(u8, s, ".qkh.hpp");
}

const ParsedZig = pkg_deps.ParsedZig;

/// Scan a Zig source file using `std.zig.Ast` for `@import("...")`, `.cpp_header = "..."`,
/// and non-test `"<prefix>/*.qk[h].hpp"` kernel header literals.
pub fn scanZigSource(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    kernel_groups: []const GroupUnitList,
    pkg: *PackageInfo,
    rel_file: []const u8,
    bytes: []const u8,
    allowlist: AllowlistConfig,
    hits: ?*AllowlistHits,
) !void {
    var parsed = try ParsedZig.parse(a, bytes);
    defer parsed.deinit(a);
    const tree = &parsed.tree;

    const n_toks = tree.tokens.len;
    const file_is_test = pkg_deps.isTestRelPath(rel_file);

    var ti: usize = 0;
    while (ti < n_toks) : (ti += 1) {
        const tok: u32 = @intCast(ti);
        const ttag = tree.tokenTag(tok);
        if (try parsed.importAt(a, ti)) |mod_name| {
            defer a.free(mod_name);
            switch (resolveZigImportPackage(packages, kernel_groups, pkg.dir_name, mod_name, allowlist, hits)) {
                .ignore => {},
                // Match package_deps_check A1's asymmetric test-ness rule: unknown imports still
                // fail closed inside `test { ... }` and in a test file, while known
                // test-only leaves (e.g. `qsgate` for EP-1-groups) do not require a manifest dep.
                .package => |target_pkg| if (!file_is_test and !parsed.inTest(ti)) {
                    try pkg.addRef(a, target_pkg, .zig_import, rel_file, mod_name);
                },
                .unknown => {
                    logFail(
                        allowlist.quiet,
                        "[kernel-groups-check] R4 FAIL {s}: unknown @import(\"{s}\") (not a known group, package, or build-option module)\n",
                        .{ rel_file, mod_name },
                    );
                    return error.UnknownZigImport;
                },
            }
            ti += 3;
            continue;
        }
        if (ttag == .period and ti + 3 < n_toks and
            tree.tokenTag(tok + 1) == .identifier and
            std.mem.eql(u8, tree.tokenSlice(tok + 1), "cpp_header") and
            tree.tokenTag(tok + 2) == .equal and
            tree.tokenTag(tok + 3) == .string_literal)
        {
            const raw = tree.tokenSlice(tok + 3);
            const hdr = std.zig.string_literal.parseAlloc(a, raw) catch return error.InvalidZigSource;
            defer a.free(hdr);
            const slash = std.mem.indexOfScalar(u8, hdr, '/') orelse return error.UnknownCppHeaderPrefix;
            const prefix = hdr[0..slash];
            const unit_rel = hdr[slash + 1 ..];
            const target_pkg = resolveKernelHeaderPackage(packages, kernel_groups, prefix, unit_rel) orelse {
                logFail(
                    allowlist.quiet,
                    "[kernel-groups-check] R4 FAIL {s}: unknown .cpp_header '{s}' (prefix='{s}', unit='{s}' not owned by that group in KERNEL_UNITS)\n",
                    .{ rel_file, hdr, prefix, unit_rel },
                );
                return error.UnknownCppHeaderPrefix;
            };
            try pkg.addRef(a, target_pkg, .cpp_header, rel_file, hdr);
            ti += 3;
            continue;
        }
        if (ttag == .string_literal and !parsed.inTest(ti)) {
            const raw = tree.tokenSlice(tok);
            const lit = std.zig.string_literal.parseAlloc(a, raw) catch continue;
            defer a.free(lit);
            if (!isKernelHeaderLiteral(lit)) continue;
            const PrefixRel = struct { prefix: []const u8, unit_rel: []const u8 };
            // A path from the repository root names the folder of the group; each other literal names the group itself.
            const folder_end: usize = if (std.mem.startsWith(u8, lit, "packages/"))
                std.mem.indexOfScalarPos(u8, lit, "packages/".len, '/') orelse 0
            else
                0;
            const lit_group = pkg_deps.groupOfDir(lit[0..folder_end]);
            const prefix_and_rel: PrefixRel = blk: {
                if (lit_group) |*group| {
                    const after_pkg = lit[folder_end + 1 ..];
                    const unit_rel = if (std.mem.startsWith(u8, after_pkg, "kernels/"))
                        after_pkg["kernels/".len..]
                    else
                        pathBasename(lit);
                    break :blk .{ .prefix = group.name(), .unit_rel = unit_rel };
                }
                const slash = std.mem.indexOfScalar(u8, lit, '/') orelse continue;
                break :blk .{ .prefix = lit[0..slash], .unit_rel = lit[slash + 1 ..] };
            };
            const prefix = prefix_and_rel.prefix;
            if (hasValidFmtPlaceholder(prefix)) continue;
            if (std.mem.eql(u8, prefix, "kernels") or std.mem.eql(u8, prefix, "include")) continue;
            if (groupOwnsComposableUnit(kernel_groups, pkg.dir_name, lit)) continue;
            const unit_rel = prefix_and_rel.unit_rel;
            const target_pkg = resolveKernelHeaderPackage(packages, kernel_groups, prefix, unit_rel) orelse {
                logFail(
                    allowlist.quiet,
                    "[kernel-groups-check] R4 FAIL {s}: unknown kernel header '{s}' (prefix='{s}', unit='{s}')\n",
                    .{ rel_file, lit, prefix, unit_rel },
                );
                return error.UnknownCppHeaderPrefix;
            };
            try pkg.addRef(a, target_pkg, .cpp_header, rel_file, lit);
        }
    }
}

/// Scan a non-package group's Zig source strictly to track `OWNED_AUX_MODULES` liveness
/// (shares `ParsedZig` + `importAt` and fails closed on parse error).
fn scanNonPackageZigAuxLiveness(
    a: std.mem.Allocator,
    bytes: []const u8,
    allowlist: AllowlistConfig,
    hits: *AllowlistHits,
) !void {
    var parsed = try ParsedZig.parse(a, bytes);
    defer parsed.deinit(a);
    const tree = &parsed.tree;

    const n_toks = tree.tokens.len;
    var ti: usize = 0;
    while (ti < n_toks) : (ti += 1) {
        if (try parsed.importAt(a, ti)) |mod_name| {
            defer a.free(mod_name);
            for (allowlist.owned_aux_modules, 0..) |aux, idx| {
                if (std.mem.eql(u8, mod_name, aux.mod)) {
                    hits.owned_aux_modules[idx] += 1;
                }
            }
            ti += 3;
        }
    }
}

fn isGeneratedLocalHeader(
    pkg_name: []const u8,
    basename: []const u8,
    allowlist: AllowlistConfig,
    hits: ?*AllowlistHits,
) bool {
    for (allowlist.generated_local_headers, 0..) |gh, idx| {
        if (std.mem.eql(u8, gh.pkg, pkg_name) and std.mem.eql(u8, gh.header, basename)) {
            if (hits) |h| h.generated_local_headers[idx] += 1;
            return true;
        }
    }
    return false;
}

/// Map a build-generated umbrella header `<group>_all_units.h` to its owning package.
fn findUmbrellaHeaderOwnerPackage(
    packages: []const PackageInfo,
    kernel_groups: []const GroupUnitList,
    basename: []const u8,
) ?[]const u8 {
    const suffix = "_all_units.h";
    if (!std.mem.endsWith(u8, basename, suffix)) return null;
    const gname = basename[0 .. basename.len - suffix.len];
    if (!isTabledComposableGroup(kernel_groups, gname)) return null;
    return findPackageByDir(packages, gname);
}

fn findHeaderOwnerPackage(
    packages: []const PackageInfo,
    kernel_groups: []const GroupUnitList,
    basename: []const u8,
) ?[]const u8 {
    if (std.mem.endsWith(u8, basename, ".qkh.hpp")) {
        if (findComposableOwnerGroup(kernel_groups, basename)) |owner_group| {
            return findPackageByDir(packages, owner_group);
        }
    }
    for (packages) |other| {
        if (other.ownsHeader(basename)) return other.pkg_name;
    }
    return null;
}

fn resolveRelativeInclude(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    pkg: *const PackageInfo,
    rel_file: []const u8,
    inc: []const u8,
) !?[]const u8 {
    var segs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer segs.deinit(a);

    if (std.mem.lastIndexOfScalar(u8, rel_file, '/')) |last_slash| {
        var it = std.mem.splitScalar(u8, rel_file[0..last_slash], '/');
        while (it.next()) |s| {
            if (s.len > 0 and !std.mem.eql(u8, s, ".")) try segs.append(a, s);
        }
    }

    var it = std.mem.splitScalar(u8, inc, '/');
    while (it.next()) |s| {
        if (s.len == 0 or std.mem.eql(u8, s, ".")) continue;
        if (std.mem.eql(u8, s, "..")) {
            if (segs.items.len == 0) return null;
            _ = segs.pop();
        } else {
            try segs.append(a, s);
        }
    }

    if (segs.items.len < 2) return null;
    if (std.mem.eql(u8, segs.items[0], "packages")) {
        const group = pkg_deps.groupOfFolder(segs.items[1]) orelse return null;
        if (std.mem.eql(u8, group.name(), pkg.dir_name)) return pkg.pkg_name;
        return resolveHeaderPrefixPackage(packages, group.name());
    }
    return resolveHeaderPrefixPackage(packages, segs.items[0]);
}

/// Scan C/C++/MSL source files for `#include "..."` and `#include <...>` outside comments.
pub fn scanCppIncludes(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    kernel_groups: []const GroupUnitList,
    pkg: *PackageInfo,
    rel_file: []const u8,
    bytes: []const u8,
    allowlist: AllowlistConfig,
    hits: ?*AllowlistHits,
) !void {
    var in_block_comment = false;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        var i: usize = 0;
        while (i < raw_line.len) {
            if (in_block_comment) {
                if (i + 1 < raw_line.len and raw_line[i] == '*' and raw_line[i + 1] == '/') {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if (raw_line[i] == ' ' or raw_line[i] == '\t' or raw_line[i] == '\r') {
                i += 1;
                continue;
            }
            if (i + 1 < raw_line.len and raw_line[i] == '/' and raw_line[i + 1] == '*') {
                in_block_comment = true;
                i += 2;
                continue;
            }
            break;
        }
        if (in_block_comment or i >= raw_line.len or raw_line[i] != '#') continue;
        i += 1;
        while (i < raw_line.len and (raw_line[i] == ' ' or raw_line[i] == '\t')) : (i += 1) {}
        if (!std.mem.startsWith(u8, raw_line[i..], "include")) continue;
        i += "include".len;
        while (i < raw_line.len and (raw_line[i] == ' ' or raw_line[i] == '\t')) : (i += 1) {}
        if (i >= raw_line.len) continue;

        const open_delim = raw_line[i];
        const close_delim: u8 = if (open_delim == '"') '"' else if (open_delim == '<') '>' else continue;
        const start = i + 1;
        const end = std.mem.indexOfScalarPos(u8, raw_line, start, close_delim) orelse continue;
        const inc = raw_line[start..end];
        const base = pathBasename(inc);

        if (std.mem.eql(u8, inc, "qs_kernel.h")) {
            try pkg.addRef(a, "quickgroup-common", .c_include, rel_file, inc);
            continue;
        }

        if (std.mem.eql(u8, inc, "qs_nonfinite.h")) {
            try pkg.addRef(a, "qs_nonfinite", .c_include, rel_file, inc);
            continue;
        }

        if (std.mem.startsWith(u8, inc, "mlx/") and std.mem.indexOf(u8, inc, "..") == null) {
            try pkg.addRef(a, "mlx_stock_metal", .c_include, rel_file, inc);
            continue;
        }

        if (open_delim == '<') {
            if (findHeaderOwnerPackage(packages, kernel_groups, base)) |owner_pkg| {
                try pkg.addRef(a, owner_pkg, .c_include, rel_file, inc);
            }
            continue;
        }

        if (std.mem.startsWith(u8, inc, "../")) {
            const target_pkg = (try resolveRelativeInclude(a, packages, pkg, rel_file, inc)) orelse {
                logFail(
                    allowlist.quiet,
                    "[kernel-groups-check] R4 FAIL {s}: relative #include \"{s}\" resolves outside known kernel groups\n",
                    .{ rel_file, inc },
                );
                return error.UnknownCppInclude;
            };
            try pkg.addRef(a, target_pkg, .c_include, rel_file, inc);
            continue;
        }

        if (findUmbrellaHeaderOwnerPackage(packages, kernel_groups, base)) |owner_pkg| {
            try pkg.addRef(a, owner_pkg, .c_include, rel_file, inc);
            continue;
        }

        if (pkg.ownsHeader(base) or isGeneratedLocalHeader(pkg.pkg_name, base, allowlist, hits)) continue;

        if (findHeaderOwnerPackage(packages, kernel_groups, base)) |owner_pkg| {
            try pkg.addRef(a, owner_pkg, .c_include, rel_file, inc);
            continue;
        }

        logFail(
            allowlist.quiet,
            "[kernel-groups-check] R4 FAIL {s}: unknown quoted #include \"{s}\" (not owned by any kernel group or generated header list)\n",
            .{ rel_file, inc },
        );
        return error.UnknownCppInclude;
    }
}

fn findPackageIndex(packages: []const PackageInfo, pkg_name: []const u8) ?usize {
    for (packages, 0..) |pkg, i| {
        if (std.mem.eql(u8, pkg.pkg_name, pkg_name)) return i;
    }
    return null;
}

fn detectCycles(packages: []const PackageInfo, a: std.mem.Allocator, quiet: bool) CheckError!void {
    const Color = enum { unvisited, visiting, visited };
    const colors = try a.alloc(Color, packages.len);
    defer a.free(colors);
    @memset(colors, .unvisited);

    var stack: std.ArrayListUnmanaged(usize) = .empty;
    defer stack.deinit(a);

    const Dfs = struct {
        fn visit(
            pkgs: []const PackageInfo,
            cols: []Color,
            stk: *std.ArrayListUnmanaged(usize),
            alloc: std.mem.Allocator,
            u: usize,
            is_quiet: bool,
        ) CheckError!void {
            cols[u] = .visiting;
            try stk.append(alloc, u);
            for (pkgs[u].declared_deps.items) |dep| {
                const v = findPackageIndex(pkgs, dep) orelse continue;
                if (cols[v] == .visiting) {
                    if (!is_quiet) {
                        std.debug.print("[kernel-groups-check] R4 FAIL cyclic manifest dependency: ", .{});
                        var start_pos: usize = 0;
                        for (stk.items, 0..) |node_idx, pos| {
                            if (node_idx == v) {
                                start_pos = pos;
                                break;
                            }
                        }
                        for (stk.items[start_pos..]) |node_idx| {
                            std.debug.print("{s} -> ", .{pkgs[node_idx].pkg_name});
                        }
                        std.debug.print("{s}\n", .{pkgs[v].pkg_name});
                    }
                    return error.CyclicManifestDependency;
                }
                if (cols[v] == .unvisited) {
                    try visit(pkgs, cols, stk, alloc, v, is_quiet);
                }
            }
            _ = stk.pop();
            cols[u] = .visited;
        }
    };

    for (0..packages.len) |i| {
        if (colors[i] == .unvisited) {
            try Dfs.visit(packages, colors, &stack, a, i, quiet);
        }
    }
}

pub fn validatePackages(
    a: std.mem.Allocator,
    packages: []const PackageInfo,
    exceptions: []const TrackedException,
    quiet: bool,
) CheckError!void {
    try detectCycles(packages, a, quiet);

    var used_counts: std.ArrayListUnmanaged(usize) = .empty;
    defer used_counts.deinit(a);
    var total_waivers: usize = 0;
    for (exceptions) |ex| total_waivers += ex.waived.len;
    try used_counts.appendNTimes(a, 0, total_waivers);

    for (packages) |pkg| {
        for (pkg.refs.items) |ref| {
            if (pkg.hasDeclaredDep(ref.target_pkg)) continue;

            var waived = false;
            var flat_idx: usize = 0;
            for (exceptions) |ex| {
                for (ex.waived) |w| {
                    const detail_ok = if (w.detail) |d| std.mem.eql(u8, d, ref.detail) else true;
                    if (std.mem.eql(u8, ex.package, pkg.pkg_name) and
                        std.mem.eql(u8, w.dep, ref.target_pkg) and
                        w.kind == ref.kind and
                        detail_ok)
                    {
                        used_counts.items[flat_idx] += 1;
                        waived = true;
                    }
                    flat_idx += 1;
                }
            }
            if (!waived) {
                logFail(
                    quiet,
                    "[kernel-groups-check] R4 FAIL {s}: missing quickpack.yaml dependency '{s}' required by {s} ({s}: {s})\n",
                    .{ pkg.pkg_name, ref.target_pkg, @tagName(ref.kind), ref.file, ref.detail },
                );
                return error.MissingManifestDependency;
            }
        }
    }

    var flat_idx: usize = 0;
    for (exceptions) |ex| {
        for (ex.waived) |w| {
            if (used_counts.items[flat_idx] == 0) {
                logFail(
                    quiet,
                    "[kernel-groups-check] R4 FAIL stale tracked exception ({s}): {s} no longer misses '{s}' ({s}) — delete the exception row\n",
                    .{ ex.issue, ex.package, w.dep, @tagName(w.kind) },
                );
                return error.StaleTrackedException;
            }
            flat_idx += 1;
        }
    }
}

fn checkStaleAllowlists(allowlist: AllowlistConfig, hits: *const AllowlistHits) CheckError!void {
    if (!allowlist.check_stale) return;
    var first_err: ?CheckError = null;
    for (allowlist.non_package_dirs, 0..) |d, i| {
        if (hits.non_package_dirs[i] == 0) {
            logFail(allowlist.quiet, "[kernel-groups-check] R4 FAIL stale NON_PACKAGE_GROUP_DIRS entry '{s}'\n", .{d});
            if (first_err == null) first_err = error.StaleAllowlistEntry;
        }
    }
    for (allowlist.owned_aux_modules, 0..) |aux, i| {
        if (hits.owned_aux_modules[i] == 0) {
            logFail(allowlist.quiet, "[kernel-groups-check] R4 FAIL stale OWNED_AUX_MODULES entry '{s}' ({s})\n", .{ aux.mod, aux.pkg });
            if (first_err == null) first_err = error.StaleAllowlistEntry;
        }
    }
    for (allowlist.build_option_modules, 0..) |m, i| {
        if (hits.build_option_modules[i] == 0) {
            logFail(allowlist.quiet, "[kernel-groups-check] R4 FAIL stale BUILD_OPTION_MODULES entry '{s}'\n", .{m});
            if (first_err == null) first_err = error.StaleAllowlistEntry;
        }
    }
    for (allowlist.generated_local_headers, 0..) |gh, i| {
        if (hits.generated_local_headers[i] == 0) {
            logFail(allowlist.quiet, "[kernel-groups-check] R4 FAIL stale GENERATED_LOCAL_HEADERS entry '{s}' ({s})\n", .{ gh.header, gh.pkg });
            if (first_err == null) first_err = error.StaleAllowlistEntry;
        }
    }
    for (allowlist.hw_trig_allowlist, 0..) |ht, i| {
        if (hits.hw_trig_allowlist[i] == 0) {
            logFail(allowlist.quiet, "[kernel-groups-check] R5 FAIL stale HW_TRIG_ALLOWLIST entry '{s}'\n", .{ht.rel_path});
            if (first_err == null) first_err = error.StaleAllowlistEntry;
        }
    }
    for (allowlist.nonfinite_allowlist, 0..) |nf, i| {
        if (hits.nonfinite_allowlist[i] == 0) {
            logFail(allowlist.quiet, "[kernel-groups-check] R6 FAIL stale NONFINITE_ALLOWLIST entry '{s}'\n", .{nf.rel_path});
            if (first_err == null) first_err = error.StaleAllowlistEntry;
        }
    }
    if (first_err) |e| return e;
}

const HwTrigKind = enum {
    sincos,
    exp2,
};

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentCont(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

fn classifyHwTrigIdent(ident: []const u8) ?HwTrigKind {
    if (std.mem.eql(u8, ident, "sin") or
        std.mem.eql(u8, ident, "cos") or
        std.mem.eql(u8, ident, "sincos") or
        std.mem.eql(u8, ident, "sinpi") or
        std.mem.eql(u8, ident, "cospi") or
        std.mem.eql(u8, ident, "sinf") or
        std.mem.eql(u8, ident, "cosf") or
        std.mem.eql(u8, ident, "sincosf") or
        std.mem.eql(u8, ident, "sinpif") or
        std.mem.eql(u8, ident, "cospif") or
        std.mem.eql(u8, ident, "__sinf") or
        std.mem.eql(u8, ident, "__cosf") or
        std.mem.eql(u8, ident, "__sincosf") or
        std.mem.eql(u8, ident, "qs_sin_f32") or
        std.mem.eql(u8, ident, "qs_cos_f32") or
        std.mem.eql(u8, ident, "qs_fast_sin_f32") or
        std.mem.eql(u8, ident, "qs_fast_cos_f32") or
        std.mem.eql(u8, ident, "qs_sin_precise_f32") or
        std.mem.eql(u8, ident, "qs_cos_precise_f32"))
    {
        return .sincos;
    }
    if (std.mem.eql(u8, ident, "exp2") or
        std.mem.eql(u8, ident, "exp2f") or
        std.mem.eql(u8, ident, "qs_exp2_f32") or
        std.mem.eql(u8, ident, "qs_exp2_precise_f32"))
    {
        return .exp2;
    }
    return null;
}

fn isExprKeyword(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "return") or
        std.mem.eql(u8, tok, "else") or
        std.mem.eql(u8, tok, "case") or
        std.mem.eql(u8, tok, "throw");
}

pub const HwTrigCounts = struct {
    sincos: usize = 0,
    exp2: usize = 0,
    first_line: usize = 0,
    first_ident_buf: [64]u8 = undefined,
    first_ident_len: usize = 0,
    first_kind: HwTrigKind = .sincos,

    pub fn firstIdent(self: *const HwTrigCounts) []const u8 {
        return self.first_ident_buf[0..self.first_ident_len];
    }

    fn record(self: *HwTrigCounts, line: u32, ident: []const u8, kind: HwTrigKind) void {
        if (self.sincos == 0 and self.exp2 == 0) {
            self.first_line = line;
            const n = @min(ident.len, self.first_ident_buf.len);
            @memcpy(self.first_ident_buf[0..n], ident[0..n]);
            self.first_ident_len = n;
            self.first_kind = kind;
        }
        switch (kind) {
            .sincos => self.sincos += 1,
            .exp2 => self.exp2 += 1,
        }
    }
};

const CppTokenKind = enum {
    hash_bol,
    newline,
    ident,
    lparen,
    rparen,
    scope_op,
    member_op,
    punct,
};

const CppToken = struct {
    kind: CppTokenKind,
    text: []const u8,
    line: u32,
    adjacent_to_prev: bool,
};

const SplicedSource = struct {
    bytes: []u8,
    lines: []u32,

    fn deinit(self: *SplicedSource, a: std.mem.Allocator) void {
        a.free(self.bytes);
        a.free(self.lines);
    }
};

/// C/C++ translation phase 2: fold physical line splices (`\` + `\r?\n`) while preserving
/// exact 1-based physical line numbers for diagnostics.
fn spliceCppLines(a: std.mem.Allocator, raw: []const u8) !SplicedSource {
    var out_bytes: std.ArrayList(u8) = .empty;
    errdefer out_bytes.deinit(a);
    var out_lines: std.ArrayList(u32) = .empty;
    errdefer out_lines.deinit(a);
    try out_bytes.ensureTotalCapacity(a, raw.len);
    try out_lines.ensureTotalCapacity(a, raw.len);

    var i: usize = 0;
    var line: u32 = 1;
    while (i < raw.len) {
        if (raw[i] == '\\' and i + 1 < raw.len and raw[i + 1] == '\n') {
            line += 1;
            i += 2;
            continue;
        }
        if (raw[i] == '\\' and i + 2 < raw.len and raw[i + 1] == '\r' and raw[i + 2] == '\n') {
            line += 1;
            i += 3;
            continue;
        }
        try out_bytes.append(a, raw[i]);
        try out_lines.append(a, line);
        if (raw[i] == '\n') line += 1;
        i += 1;
    }
    return .{
        .bytes = try out_bytes.toOwnedSlice(a),
        .lines = try out_lines.toOwnedSlice(a),
    };
}

/// C/C++ translation phase 3: strip comments and string/char literals and emit a flat token
/// stream so call detection never depends on raw whitespace/newline/comment layout.
fn tokenizeCpp(a: std.mem.Allocator, bytes: []const u8, lines: []const u32) ![]CppToken {
    var toks: std.ArrayList(CppToken) = .empty;
    errdefer toks.deinit(a);

    var i: usize = 0;
    var at_bol = true;
    var saw_sep = true;
    while (i < bytes.len) {
        const c = bytes[i];
        const ln = lines[i];
        if (c == '\n') {
            try toks.append(a, .{ .kind = .newline, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = false });
            at_bol = true;
            saw_sep = true;
            i += 1;
            continue;
        }
        if (c == ' ' or c == '\t' or c == '\r') {
            saw_sep = true;
            i += 1;
            continue;
        }
        // Line comment.
        if (c == '/' and i + 1 < bytes.len and bytes[i + 1] == '/') {
            saw_sep = true;
            i += 2;
            while (i < bytes.len and bytes[i] != '\n') : (i += 1) {}
            continue;
        }
        // Block comment.
        if (c == '/' and i + 1 < bytes.len and bytes[i + 1] == '*') {
            saw_sep = true;
            i += 2;
            while (i + 1 < bytes.len) : (i += 1) {
                if (bytes[i] == '*' and bytes[i + 1] == '/') {
                    i += 2;
                    break;
                }
            } else {
                i = bytes.len;
            }
            continue;
        }
        // String or char literal (emitted as opaque punct token).
        if (c == '"' or c == '\'') {
            const quote = c;
            const start = i;
            i += 1;
            while (i < bytes.len) {
                if (bytes[i] == '\\' and i + 1 < bytes.len) {
                    i += 2;
                    continue;
                }
                if (bytes[i] == quote) {
                    i += 1;
                    break;
                }
                i += 1;
            }
            try toks.append(a, .{ .kind = .punct, .text = bytes[start..i], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            continue;
        }
        if (at_bol and c == '#') {
            try toks.append(a, .{ .kind = .hash_bol, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = false });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (c == ':' and i + 1 < bytes.len and bytes[i + 1] == ':') {
            try toks.append(a, .{ .kind = .scope_op, .text = bytes[i .. i + 2], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 2;
            continue;
        }
        if (c == '.') {
            try toks.append(a, .{ .kind = .member_op, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (c == '-' and i + 1 < bytes.len and bytes[i + 1] == '>') {
            try toks.append(a, .{ .kind = .member_op, .text = bytes[i .. i + 2], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 2;
            continue;
        }
        if (c == '(') {
            try toks.append(a, .{ .kind = .lparen, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (c == ')') {
            try toks.append(a, .{ .kind = .rparen, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (isIdentStart(c)) {
            const start = i;
            i += 1;
            while (i < bytes.len and isIdentCont(bytes[i])) : (i += 1) {}
            try toks.append(a, .{ .kind = .ident, .text = bytes[start..i], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            continue;
        }
        try toks.append(a, .{ .kind = .punct, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
        at_bol = false;
        saw_sep = false;
        i += 1;
    }
    return toks.toOwnedSlice(a);
}

fn nextSignificantToken(tokens: []const CppToken, start: usize) ?usize {
    var j = start;
    while (j < tokens.len) : (j += 1) {
        if (tokens[j].kind != .newline) return j;
    }
    return null;
}

/// Returns the `HwTrigKind` if `body` is a pure scope-qualified reference to a forbidden
/// hardware trig identifier or an existing macro alias (e.g. `sin`, `metal::sin`,
/// `metal::fast::sinpi`, `MYSIN`).
fn classifyMacroAliasBody(
    body: []const CppToken,
    aliases: *const std.StringHashMap(HwTrigKind),
) ?HwTrigKind {
    if (body.len == 0) return null;
    const last = body[body.len - 1];
    if (last.kind != .ident) return null;
    const kind = classifyHwTrigIdent(last.text) orelse aliases.get(last.text) orelse return null;
    for (body[0 .. body.len - 1]) |tok| {
        if (tok.kind != .ident and tok.kind != .scope_op) return null;
    }
    return kind;
}

fn scanTrigTokens(
    tokens: []const CppToken,
    aliases: *const std.StringHashMap(HwTrigKind),
    counts: *HwTrigCounts,
    is_macro_body: bool,
) void {
    var prev_was_type_ident = false;
    var prev_was_member_op = false;
    var prev_was_scope_op = false;

    for (tokens, 0..) |tok, idx| {
        switch (tok.kind) {
            .newline => continue,
            .scope_op => {
                prev_was_scope_op = true;
                prev_was_member_op = false;
                prev_was_type_ident = false;
            },
            .member_op => {
                prev_was_member_op = true;
                prev_was_scope_op = false;
                prev_was_type_ident = false;
            },
            .ident => {
                const nxt = nextSignificantToken(tokens, idx + 1);
                const is_call_paren = nxt != null and tokens[nxt.?].kind == .lparen;
                const followed_by_scope = nxt != null and tokens[nxt.?].kind == .scope_op;
                const is_decl = !is_macro_body and prev_was_type_ident and !prev_was_scope_op;
                if (is_call_paren and !prev_was_member_op and !is_decl) {
                    if (classifyHwTrigIdent(tok.text) orelse aliases.get(tok.text)) |kind| {
                        counts.record(tok.line, tok.text, kind);
                    }
                }
                prev_was_type_ident = !followed_by_scope and !is_call_paren and !isExprKeyword(tok.text);
                prev_was_member_op = false;
                prev_was_scope_op = false;
            },
            .lparen, .rparen, .punct, .hash_bol => {
                prev_was_type_ident = false;
                prev_was_member_op = false;
                prev_was_scope_op = false;
            },
        }
    }
}

/// Scan C++/MSL source over its line-spliced, comment-stripped, `#define`-aware token stream
/// for direct or macro-wrapped/aliased calls to hardware `sin`/`cos`/`sincos`/`sinpi`/`cospi`/`exp2`.
pub fn countHwTrigCalls(a: std.mem.Allocator, bytes: []const u8) !HwTrigCounts {
    var spliced = try spliceCppLines(a, bytes);
    defer spliced.deinit(a);
    const tokens = try tokenizeCpp(a, spliced.bytes, spliced.lines);
    defer a.free(tokens);

    var aliases = std.StringHashMap(HwTrigKind).init(a);
    defer aliases.deinit();

    var counts: HwTrigCounts = .{};
    var i: usize = 0;
    while (i < tokens.len) {
        if (tokens[i].kind == .hash_bol) {
            var end_i = i + 1;
            while (end_i < tokens.len and tokens[end_i].kind != .newline) : (end_i += 1) {}
            const dir = tokens[i + 1 .. end_i];
            if (dir.len >= 2 and dir[0].kind == .ident and std.mem.eql(u8, dir[0].text, "define") and dir[1].kind == .ident) {
                const macro_name = dir[1].text;
                if (dir.len >= 3 and dir[2].kind == .lparen and dir[2].adjacent_to_prev) {
                    // Function-like macro: skip parameter list up to matching `)` and scan body.
                    var p_idx: usize = 3;
                    while (p_idx < dir.len and dir[p_idx].kind != .rparen) : (p_idx += 1) {}
                    const body = if (p_idx < dir.len) dir[p_idx + 1 ..] else dir[dir.len..];
                    _ = aliases.remove(macro_name);
                    scanTrigTokens(body, &aliases, &counts, true);
                } else {
                    // Object-like macro: scan body and record scope-qualified trig aliases.
                    const body = dir[2..];
                    scanTrigTokens(body, &aliases, &counts, true);
                    if (classifyMacroAliasBody(body, &aliases)) |alias_kind| {
                        try aliases.put(macro_name, alias_kind);
                    } else {
                        _ = aliases.remove(macro_name);
                    }
                }
            } else if (dir.len >= 2 and dir[0].kind == .ident and std.mem.eql(u8, dir[0].text, "undef") and dir[1].kind == .ident) {
                _ = aliases.remove(dir[1].text);
            }
            i = if (end_i < tokens.len) end_i + 1 else tokens.len;
            continue;
        }
        // Contiguous non-directive token span (newlines skipped inside `scanTrigTokens`).
        var span_end = i;
        while (span_end < tokens.len and tokens[span_end].kind != .hash_bol) : (span_end += 1) {}
        scanTrigTokens(tokens[i..span_end], &aliases, &counts, false);
        i = span_end;
    }
    return counts;
}

fn checkHwTrigCalls(
    a: std.mem.Allocator,
    rel: []const u8,
    bytes: []const u8,
    allowlist: AllowlistConfig,
    hits: *AllowlistHits,
) !void {
    const counts = try countHwTrigCalls(a, bytes);
    for (allowlist.hw_trig_allowlist, 0..) |entry, idx| {
        if (std.mem.eql(u8, entry.rel_path, rel)) {
            hits.hw_trig_allowlist[idx] += 1;
            if (counts.sincos > entry.sincos_calls or counts.exp2 > entry.exp2_calls) {
                logFail(
                    allowlist.quiet,
                    "[kernel-groups-check] R5 FAIL {s}: hardware sin/cos={d}, exp2={d} exceeds allowlist ({d}, {d}); new Quicksilver-owned kernels must use qs_rope_math.h\n",
                    .{ rel, counts.sincos, counts.exp2, entry.sincos_calls, entry.exp2_calls },
                );
                if (hits.hw_trig_err == null) hits.hw_trig_err = error.ForbiddenHardwareTrigCall;
                return;
            }
            if (allowlist.check_stale and (counts.sincos < entry.sincos_calls or counts.exp2 < entry.exp2_calls)) {
                logFail(
                    allowlist.quiet,
                    "[kernel-groups-check] R5 FAIL stale HW_TRIG_ALLOWLIST '{s}': observed sin/cos={d}, exp2={d} < allowlist ({d}, {d})\n",
                    .{ rel, counts.sincos, counts.exp2, entry.sincos_calls, entry.exp2_calls },
                );
                if (hits.hw_trig_err == null) hits.hw_trig_err = error.StaleAllowlistEntry;
            }
            return;
        }
    }
    if (counts.sincos > 0 or counts.exp2 > 0) {
        logFail(
            allowlist.quiet,
            "[kernel-groups-check] R5 FAIL {s}:{d}: forbidden hardware {s} call '{s}' (sin/cos={d}, exp2={d}); Quicksilver-owned kernels must use qs_rope_math.h\n",
            .{ rel, counts.first_line, @tagName(counts.first_kind), counts.firstIdent(), counts.sincos, counts.exp2 },
        );
        if (hits.hw_trig_err == null) hits.hw_trig_err = error.ForbiddenHardwareTrigCall;
    }
}

fn checkNonfiniteCalls(
    a: std.mem.Allocator,
    rel: []const u8,
    bytes: []const u8,
    allowlist: AllowlistConfig,
    hits: *AllowlistHits,
) !void {
    const verdict = try nonfinite_lint.checkFile(
        a,
        rel,
        bytes,
        allowlist.nonfinite_allowlist,
        allowlist.check_stale,
    );
    switch (verdict) {
        .skipped_owner_header => {},
        .ok => |ok| {
            if (ok.allowlist_idx) |idx| hits.nonfinite_allowlist[idx] += 1;
        },
        .exceeded_allowlist => |ex| {
            hits.nonfinite_allowlist[ex.allowlist_idx] += 1;
            logFail(
                allowlist.quiet,
                "[kernel-groups-check] R6 FAIL {s}:{d}: non-finite-unsafe calls={d} exceeds allowlist ({d}); first '{s}'; use packages/qs_nonfinite/qs_nonfinite.h helpers\n",
                .{ rel, ex.scan.first_line, ex.observed, ex.allowed, ex.scan.firstIdent() },
            );
            if (hits.nonfinite_err == null) hits.nonfinite_err = error.ForbiddenNonfiniteUnsafeCall;
        },
        .stale_allowlist => |st| {
            hits.nonfinite_allowlist[st.allowlist_idx] += 1;
            logFail(
                allowlist.quiet,
                "[kernel-groups-check] R6 FAIL stale NONFINITE_ALLOWLIST '{s}': observed={d} < allowlist ({d}); shrink the allowlist\n",
                .{ rel, st.observed, st.allowed },
            );
            if (hits.nonfinite_err == null) hits.nonfinite_err = error.StaleAllowlistEntry;
        },
        .unallowlisted => |u| {
            logFail(
                allowlist.quiet,
                "[kernel-groups-check] R6 FAIL {s}:{d}: forbidden non-finite-unsafe {s} call '{s}' (count={d}); use packages/qs_nonfinite/qs_nonfinite.h helpers\n",
                .{ rel, u.scan.first_line, @tagName(u.scan.first_kind), u.scan.firstIdent(), u.scan.total },
            );
            if (hits.nonfinite_err == null) hits.nonfinite_err = error.ForbiddenNonfiniteUnsafeCall;
        },
    }
}

fn isCppLike(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".h") or
        std.mem.endsWith(u8, name, ".hpp") or
        std.mem.endsWith(u8, name, ".metal") or
        std.mem.endsWith(u8, name, ".cpp");
}

fn isHeaderLike(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".h") or
        std.mem.endsWith(u8, name, ".hpp") or
        std.mem.endsWith(u8, name, ".metal");
}

fn isAssemblyExt(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".s") or std.mem.endsWith(u8, name, ".S");
}

fn isStandaloneUnitFile(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".qk.hpp") or
        std.mem.endsWith(u8, name, ".metal") or
        isAssemblyExt(name);
}

const AdmittedAssemblyChip = enum {
    gfx1151,
    gfx1201,
    gfx942,
};

fn parseAdmittedAssemblyChip(chip: []const u8) ?AdmittedAssemblyChip {
    if (std.mem.eql(u8, chip, "gfx1151")) return .gfx1151;
    if (std.mem.eql(u8, chip, "gfx1201")) return .gfx1201;
    if (std.mem.eql(u8, chip, "gfx942")) return .gfx942;
    return null;
}

fn isValidAssemblyUnitRelPath(rel: []const u8) bool {
    if (!std.mem.startsWith(u8, rel, "kernels/") or !std.mem.endsWith(u8, rel, ".s")) return false;
    const after_kernels = rel["kernels/".len..];
    const slash = std.mem.indexOfScalar(u8, after_kernels, '/') orelse return false;
    const chip = after_kernels[0..slash];
    const file = after_kernels[slash + 1 ..];
    if (file.len <= ".s".len or file[0] == '.' or file[0] == '-' or std.mem.indexOfScalar(u8, file, '/') != null) return false;
    if (std.mem.indexOf(u8, file, "..") != null) return false;
    for (file) |ch| {
        const ok = std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-' or ch == '.';
        if (!ok) return false;
    }
    // Admitted chips backed by claim-table specs and recorded LLVM 19.1.1 fixtures in `hsaco_claims.zig`.
    return parseAdmittedAssemblyChip(chip) != null;
}

fn assemblyUnitChip(rel: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, rel, "kernels/")) return null;
    const after = rel["kernels/".len..];
    const slash = std.mem.indexOfScalar(u8, after, '/') orelse return null;
    return after[0..slash];
}

const DiskComposable = struct {
    group: []u8,
    rel_in_group: []u8,
    basename: []u8,

    fn deinit(self: *DiskComposable, a: std.mem.Allocator) void {
        a.free(self.group);
        a.free(self.rel_in_group);
        a.free(self.basename);
    }
};

/// Single recursive file walker for the kernel-group trees (skips `.zig-cache`, `zig-out`, `.git`).
fn walkGroupTree(
    a: std.mem.Allocator,
    dir_fd: fsopen.Fd,
    rel_prefix: []const u8,
    visitor: anytype,
) !void {
    var it = try fsopen.iterate(a, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (std.mem.eql(u8, ent.name, ".zig-cache") or
            std.mem.eql(u8, ent.name, "zig-out") or
            std.mem.eql(u8, ent.name, ".git"))
        {
            continue;
        }
        const sub_rel = if (rel_prefix.len == 0)
            try a.dupe(u8, ent.name)
        else
            try std.fmt.allocPrint(a, "{s}/{s}", .{ rel_prefix, ent.name });
        defer a.free(sub_rel);

        if (ent.kind == .directory) {
            var sub = try fsopen.openDirBeneath(a, dir_fd, ent.name);
            defer sub.close();
            try walkGroupTree(a, sub.fd, sub_rel, visitor);
        } else if (ent.kind == .file) {
            try visitor.onFile(a, dir_fd, ent.name, sub_rel);
        }
    }
}

const DiscoveryVisitor = struct {
    group_name: []const u8,
    pkg_opt: ?*PackageInfo,
    composables: *std.ArrayListUnmanaged(DiskComposable),
    standalone_rels: *std.ArrayListUnmanaged([]u8),

    fn onFile(self: *const DiscoveryVisitor, a: std.mem.Allocator, _: fsopen.Fd, name: []const u8, sub_rel: []const u8) !void {
        if (self.pkg_opt) |pkg| {
            if (isHeaderLike(name)) {
                try pkg.addOwnedHeader(a, name);
            }
        }
        if (std.mem.endsWith(u8, name, ".qkh.hpp")) {
            try self.composables.append(a, .{
                .group = try a.dupe(u8, self.group_name),
                .rel_in_group = try a.dupe(u8, sub_rel),
                .basename = try a.dupe(u8, name),
            });
        } else if (isStandaloneUnitFile(name) and std.mem.startsWith(u8, sub_rel, "kernels/")) {
            try self.standalone_rels.append(a, try a.dupe(u8, sub_rel));
        } else if (isAssemblyExt(name)) {
            // Stray `.s`/`.S` outside `kernels/` must not be silently ignored; record so R2 fails closed.
            try self.standalone_rels.append(a, try a.dupe(u8, sub_rel));
        }
    }
};

const NonPackageAuxVisitor = struct {
    allowlist: AllowlistConfig,
    hits: *AllowlistHits,

    fn onFile(self: *const NonPackageAuxVisitor, a: std.mem.Allocator, dir_fd: fsopen.Fd, name: []const u8, _: []const u8) !void {
        if (!std.mem.endsWith(u8, name, ".zig")) return;
        const bytes = try fsopen.readAlloc(a, dir_fd, name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
        defer a.free(bytes);
        try scanNonPackageZigAuxLiveness(a, bytes, self.allowlist, self.hits);
    }
};

const PackageScanVisitor = struct {
    packages: []const PackageInfo,
    kernel_groups: []const GroupUnitList,
    pkg: *PackageInfo,
    allowlist: AllowlistConfig,
    hits: *AllowlistHits,

    fn onFile(self: *const PackageScanVisitor, a: std.mem.Allocator, dir_fd: fsopen.Fd, name: []const u8, rel: []const u8) !void {
        if (std.mem.endsWith(u8, name, ".zig")) {
            const bytes = try fsopen.readAlloc(a, dir_fd, name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
            defer a.free(bytes);
            try scanZigSource(a, self.packages, self.kernel_groups, self.pkg, rel, bytes, self.allowlist, self.hits);
        } else if (isCppLike(name)) {
            const bytes = try fsopen.readAlloc(a, dir_fd, name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
            defer a.free(bytes);
            try scanCppIncludes(a, self.packages, self.kernel_groups, self.pkg, rel, bytes, self.allowlist, self.hits);
            try checkHwTrigCalls(a, rel, bytes, self.allowlist, self.hits);
            if (isHeaderLike(name)) {
                try checkNonfiniteCalls(a, rel, bytes, self.allowlist, self.hits);
            }
        }
    }
};

const NonfiniteScanVisitor = struct {
    allowlist: AllowlistConfig,
    hits: *AllowlistHits,

    fn onFile(self: *const NonfiniteScanVisitor, a: std.mem.Allocator, dir_fd: fsopen.Fd, name: []const u8, rel: []const u8) !void {
        if (!isHeaderLike(name)) return;
        const bytes = try fsopen.readAlloc(a, dir_fd, name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
        defer a.free(bytes);
        try checkNonfiniteCalls(a, rel, bytes, self.allowlist, self.hits);
    }
};

fn isR7ScannedFile(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".zig") or
        std.mem.endsWith(u8, name, ".sh") or
        std.mem.endsWith(u8, name, ".py") or
        std.mem.endsWith(u8, name, ".rb");
}

fn isShellFile(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".sh");
}

fn findRawQsKernelHAllowEntry(rel_path: []const u8) ?RawQsKernelHAllowEntry {
    for (RAW_QS_KERNEL_H_ALLOWLIST) |entry| {
        if (std.mem.eql(u8, entry.rel_path, rel_path)) return entry;
    }
    return null;
}

fn lineHasRawCommonIncludeCopy(line: []const u8) bool {
    const has_recursive_cp = std.mem.indexOf(u8, line, "cp -R") != null or
        std.mem.indexOf(u8, line, "cp -r") != null or
        std.mem.indexOf(u8, line, "cp -a") != null;
    return has_recursive_cp and std.mem.indexOf(u8, line, "common/include") != null;
}

fn checkRawQsKernelHeaderFile(rel_path: []const u8, bytes: []const u8, quiet: bool) CheckError!void {
    const is_zig = std.mem.endsWith(u8, rel_path, ".zig");
    const is_sh = isShellFile(rel_path);
    const allow = findRawQsKernelHAllowEntry(rel_path);

    var ref_count: usize = 0;
    var first_line: usize = 0;
    var line_no: usize = 0;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        line_no += 1;
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len == 0) continue;
        if (is_zig) {
            if (std.mem.startsWith(u8, trimmed, "//")) continue;
        } else {
            if (std.mem.startsWith(u8, trimmed, "#")) continue;
        }
        const effective = if (is_zig) blk: {
            if (std.mem.indexOf(u8, trimmed, " //")) |cpos| break :blk trimmed[0..cpos];
            break :blk trimmed;
        } else trimmed;

        if (is_sh and lineHasRawCommonIncludeCopy(effective)) {
            logFail(
                quiet,
                "[kernel-groups-check] R7 FAIL {s}:{d}: raw recursive copy of `common/include` copies unflattened `qs_kernel.h`; stage auxiliary files and copy the exported flattened `qs_kernel_h` artifact\n",
                .{ rel_path, line_no },
            );
            return error.ForbiddenRawQsKernelHeaderRead;
        }
        const is_raw_ref = std.mem.indexOf(u8, effective, "common/include/qs_kernel.h") != null or
            (std.mem.startsWith(u8, rel_path, "packages/quickgroup-common/") and
            std.mem.indexOf(u8, effective, "include/qs_kernel.h") != null);
        if (is_raw_ref) {
            if (first_line == 0) first_line = line_no;
            ref_count += 1;
        }
    }

    if (ref_count == 0) return;
    if (allow) |entry| {
        if (entry.max_refs) |cap| {
            if (ref_count > cap) {
                logFail(
                    quiet,
                    "[kernel-groups-check] R7 FAIL {s}:{d}: found {d} raw `include/qs_kernel.h` reference(s), max allowed is {d} ({s})\n",
                    .{ rel_path, first_line, ref_count, cap, entry.reason },
                );
                return error.ForbiddenRawQsKernelHeaderRead;
            }
        }
        return;
    }
    logFail(
        quiet,
        "[kernel-groups-check] R7 FAIL {s}:{d}: forbidden direct reference to raw `include/qs_kernel.h`; use the exported flattened `qs_kernel_h` artifact (`qs_dep.namedLazyPath(\"qs_kernel_h\")` or `zig build qs-kernel-h`)\n",
        .{ rel_path, first_line },
    );
    return error.ForbiddenRawQsKernelHeaderRead;
}

const RawQsKernelHVisitor = struct {
    quiet: bool,
    first_err: *?anyerror,

    fn onFile(self: *const RawQsKernelHVisitor, a: std.mem.Allocator, dir_fd: fsopen.Fd, name: []const u8, rel: []const u8) !void {
        if (!isR7ScannedFile(name)) return;
        const bytes = try fsopen.readAlloc(a, dir_fd, name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
        defer a.free(bytes);
        checkRawQsKernelHeaderFile(rel, bytes, self.quiet) catch |err| {
            recordErr(self.first_err, err);
        };
    }
};

fn checkNoRawQsKernelHeaderReads(a: std.mem.Allocator, repo_root_fd: fsopen.Fd, quiet: bool, first_err: *?anyerror) !void {
    if (fsopen.readAlloc(a, repo_root_fd, "build.zig", .{ .source = .project, .max_bytes = 4 * 1024 * 1024 })) |bytes| {
        defer a.free(bytes);
        checkRawQsKernelHeaderFile("build.zig", bytes, quiet) catch |err| {
            recordErr(first_err, err);
        };
    } else |err| switch (err) {
        error.NotFound => {},
        else => return err,
    }

    const r7_v: RawQsKernelHVisitor = .{ .quiet = quiet, .first_err = first_err };
    // Every source root of `roots.tsv`, so a new package or root needs no entry here.
    for (repo_roots.source_roots) |sub_path| {
        if (fsopen.openDirBeneath(a, repo_root_fd, sub_path)) |sub_dir_val| {
            var sub_dir = sub_dir_val;
            defer sub_dir.close();
            try walkGroupTree(a, sub_dir.fd, sub_path, &r7_v);
        } else |err| switch (err) {
            error.NotFound => {},
            else => return err,
        }
    }
}

const ManifestGroupMask = struct {
    group: []const u8,
    backends: btsv.BackendMask,
};

const ManifestMetalUnit = struct {
    name: []u8,
    metal_std: []u8,
    modes: [][]u8,
    matched: bool = false,

    fn deinit(self: *ManifestMetalUnit, a: std.mem.Allocator) void {
        a.free(self.name);
        a.free(self.metal_std);
        for (self.modes) |m| a.free(m);
        a.free(self.modes);
    }
};

const ParsedGeneratedManifest = struct {
    header_masks: []ManifestGroupMask,
    metal_units: []ManifestMetalUnit,

    fn deinit(self: *ParsedGeneratedManifest, a: std.mem.Allocator) void {
        a.free(self.header_masks);
        for (self.metal_units) |*u| u.deinit(a);
        a.free(self.metal_units);
    }
};

fn parseMathModesCsv(a: std.mem.Allocator, csv: []const u8) ![][]u8 {
    if (csv.len == 0) return error.InvalidGeneratedManifest;
    var list: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (list.items) |m| a.free(m);
        list.deinit(a);
    }
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |tok| {
        if (!std.mem.eql(u8, tok, "fast") and
            !std.mem.eql(u8, tok, "precise") and
            !std.mem.eql(u8, tok, "mlx_safe") and
            !std.mem.eql(u8, tok, "mlx_stock"))
        {
            return error.InvalidGeneratedManifest;
        }
        for (list.items) |prev| {
            if (std.mem.eql(u8, prev, tok)) return error.InvalidGeneratedManifest;
        }
        try list.append(a, try a.dupe(u8, tok));
    }
    if (list.items.len == 0) return error.InvalidGeneratedManifest;
    return list.toOwnedSlice(a);
}

fn modeSlicesEqualUnordered(actual: []const []const u8, expected: []const []u8) bool {
    if (actual.len != expected.len) return false;
    for (expected) |exp| {
        var found = false;
        for (actual) |act| {
            if (std.mem.eql(u8, act, exp)) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

fn parseGeneratedManifest(
    a: std.mem.Allocator,
    manifest_bytes: []const u8,
    kernel_groups: []const GroupUnitList,
    quiet: bool,
) !ParsedGeneratedManifest {
    const out = try a.alloc(ManifestGroupMask, kernel_groups.len);
    errdefer a.free(out);
    for (kernel_groups, 0..) |kg, i| {
        out[i] = .{ .group = kg.group, .backends = .{} };
    }

    var gen_units: std.ArrayListUnmanaged(ManifestMetalUnit) = .empty;
    errdefer {
        for (gen_units.items) |*u| u.deinit(a);
        gen_units.deinit(a);
    }

    var lines = std.mem.splitScalar(u8, manifest_bytes, '\n');
    const hdr_line = std.mem.trimEnd(u8, lines.next() orelse return error.InvalidGeneratedManifest, "\r");
    if (!std.mem.eql(u8, hdr_line, "kind\tpath\tgraphs\tbackends\tmetal_std\tmath_modes")) {
        logFail(quiet, "[kernel-groups-check] R3 FAIL manifest.tsv: invalid header line '{s}'\n", .{hdr_line});
        return error.InvalidGeneratedManifest;
    }

    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        const kind = cols.next() orelse return error.InvalidGeneratedManifest;
        const path = cols.next() orelse return error.InvalidGeneratedManifest;
        _ = cols.next() orelse return error.InvalidGeneratedManifest; // graphs
        const backends_col = cols.next() orelse return error.InvalidGeneratedManifest;
        const metal_std_col = cols.next() orelse return error.InvalidGeneratedManifest;
        const math_modes_col = cols.next() orelse return error.InvalidGeneratedManifest;
        if (cols.next() != null) return error.InvalidGeneratedManifest;

        const mask = btsv.parseBackendList(backends_col) catch return error.InvalidGeneratedManifest;

        if (std.mem.eql(u8, kind, "unit")) {
            if (!std.mem.eql(u8, metal_std_col, "metal3.2") and !std.mem.eql(u8, metal_std_col, "metal4.0")) {
                return error.InvalidGeneratedManifest;
            }
            const modes = try parseMathModesCsv(a, math_modes_col);
            errdefer {
                for (modes) |m| a.free(m);
                a.free(modes);
            }
            if (mask.metal) {
                const base = pathBasename(path);
                for (gen_units.items) |prev| {
                    if (std.mem.eql(u8, prev.name, base)) return error.InvalidGeneratedManifest;
                }
                const name_dup = try a.dupe(u8, base);
                errdefer a.free(name_dup);
                const std_dup = try a.dupe(u8, metal_std_col);
                try gen_units.append(a, .{
                    .name = name_dup,
                    .metal_std = std_dup,
                    .modes = modes,
                });
            } else {
                for (modes) |m| a.free(m);
                a.free(modes);
            }
            continue;
        }

        if (!std.mem.eql(u8, kind, "header")) return error.InvalidGeneratedManifest;

        const base = pathBasename(path);
        const owner = findComposableOwnerGroup(kernel_groups, base) orelse {
            logFail(quiet, "[kernel-groups-check] R3 FAIL manifest.tsv: header '{s}' not found in KERNEL_UNITS\n", .{path});
            return error.InvalidGeneratedManifest;
        };
        for (out) |*entry| {
            if (std.mem.eql(u8, entry.group, owner)) {
                entry.backends = entry.backends.merge(mask);
                break;
            }
        }
    }
    return .{
        .header_masks = out,
        .metal_units = try gen_units.toOwnedSlice(a),
    };
}

/// Run R1, R2, R2b, R3, and R4 against `repo_root_fd` and `gen_dev_fd`.
/// Prints every violation naming the file and entry, then returns the first error encountered.
pub fn checkTree(
    a: std.mem.Allocator,
    repo_root_fd: fsopen.Fd,
    gen_dev_fd: fsopen.Fd,
    kernel_groups: []const GroupUnitList,
    metal_units: []const MetalUnitSpec,
    exceptions: []const TrackedException,
    allowlist: AllowlistConfig,
) !void {
    var first_err: ?anyerror = null;

    const q = allowlist.quiet;

    // ── R1 table sanity (duplicate groups, duplicate units, cross-group duplicate basenames) ──
    for (kernel_groups, 0..) |kg, gi| {
        for (kernel_groups[0..gi]) |prev_kg| {
            if (std.mem.eql(u8, prev_kg.group, kg.group)) {
                logFail(q, "[kernel-groups-check] R1 FAIL duplicate KERNEL_GROUPS entry '{s}'\n", .{kg.group});
                recordErr(&first_err, error.InvalidGroupTable);
            }
        }
        for (kg.units, 0..) |unit, ui| {
            if (!isValidComposableUnitRel(unit)) {
                logFail(q, "[kernel-groups-check] R1 FAIL {f}/units.zig: invalid unit name '{s}'\n", .{ groupDir(kg.group), unit });
                recordErr(&first_err, error.InvalidGroupTable);
            }
            const unit_base = pathBasename(unit);
            for (kg.units[0..ui]) |prev_u| {
                if (std.mem.eql(u8, prev_u, unit) or std.mem.eql(u8, pathBasename(prev_u), unit_base)) {
                    logFail(q, "[kernel-groups-check] R1 FAIL {f}/units.zig: duplicate unit '{s}'\n", .{ groupDir(kg.group), unit });
                    recordErr(&first_err, error.InvalidGroupTable);
                }
            }
            for (kernel_groups[0..gi]) |other_kg| {
                for (other_kg.units) |other_u| {
                    if (std.mem.eql(u8, pathBasename(other_u), unit_base)) {
                        logFail(
                            q,
                            "[kernel-groups-check] R1 FAIL duplicate composable header basename '{s}' in groups '{s}' and '{s}'\n",
                            .{ unit_base, other_kg.group, kg.group },
                        );
                        recordErr(&first_err, error.DuplicateComposableHeaderBasename);
                    }
                }
            }
        }
    }

    var pkgs_dir = try fsopen.openDirBeneath(a, repo_root_fd, "packages");
    defer pkgs_dir.close();

    var top_pkg_manifests: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var kit = top_pkg_manifests.keyIterator();
        while (kit.next()) |k| a.free(k.*);
        top_pkg_manifests.deinit(a);
    }
    if (allowlist.top_pkg_manifests == null) for (repo_roots.package_roots) |r| {
        var root_dir = try fsopen.openDirBeneath(a, repo_root_fd, r);
        defer root_dir.close();
        var pit = try fsopen.iterate(a, root_dir.fd);
        defer pit.deinit();
        while (try pit.next()) |pent| {
            if (pent.kind != .directory) continue;
            var psub = fsopen.openDirBeneath(a, root_dir.fd, pent.name) catch continue;
            defer psub.close();
            if (fsopen.openFile(a, psub.fd, "quickpack.yaml", .{ .source = .project, .max_bytes = std.math.maxInt(u64) })) |f| {
                var mf = f;
                mf.close();
                const dir_rel = try std.fmt.allocPrint(a, "{s}/{s}", .{ r, pent.name });
                errdefer a.free(dir_rel);
                try top_pkg_manifests.put(a, dir_rel, {});
            } else |_| {}
        }
    };
    var effective_allowlist = allowlist;
    if (effective_allowlist.top_pkg_manifests == null) {
        effective_allowlist.top_pkg_manifests = &top_pkg_manifests;
    }

    var hits = try AllowlistHits.init(a, effective_allowlist);
    defer hits.deinit(a);

    var packages: std.ArrayListUnmanaged(PackageInfo) = .empty;
    defer {
        for (packages.items) |*p| p.deinit(a);
        packages.deinit(a);
    }

    var disk_composables: std.ArrayListUnmanaged(DiskComposable) = .empty;
    defer {
        for (disk_composables.items) |*dc| dc.deinit(a);
        disk_composables.deinit(a);
    }

    // Track `common/include/*.qk.hpp` for R2b lookup (`qs_smoke_kernel.qk.hpp`).
    var extra_include_units: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (extra_include_units.items) |s| a.free(s);
        extra_include_units.deinit(a);
    }

    // ── Pass 1: discover groups, manifests, composable headers, standalone units, and backends.tsv ──
    {
        var it = try fsopen.iterate(a, pkgs_dir.fd);
        defer it.deinit();
        while (try it.next()) |ent| {
            if (ent.kind != .directory) continue;
            const group = pkg_deps.groupOfFolder(ent.name) orelse continue;
            if (std.mem.indexOfScalar(u8, ent.name, '_') != null) {
                // `groupDir` cannot give this folder back, so the later passes would not read it.
                logFail(q, "[kernel-groups-check] R1 FAIL packages/{s}: the folder of a kernel group has '-', not '_'\n", .{ent.name});
                recordErr(&first_err, error.InvalidGroupFolder);
                continue;
            }
            var gdir = try fsopen.openDirBeneath(a, pkgs_dir.fd, ent.name);
            defer gdir.close();

            var standalone_rels: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (standalone_rels.items) |r| a.free(r);
                standalone_rels.deinit(a);
            }

            const yaml_opt: ?[]u8 = fsopen.readAlloc(a, gdir.fd, "quickpack.yaml", .{
                .source = .project,
                .max_bytes = 1024 * 1024,
            }) catch |err| switch (err) {
                error.NotFound => null,
                else => return err,
            };
            defer if (yaml_opt) |y| a.free(y);

            if (yaml_opt == null) {
                var allowed = false;
                for (allowlist.non_package_dirs, 0..) |d, idx| {
                    if (std.mem.eql(u8, d, group.name())) {
                        hits.non_package_dirs[idx] += 1;
                        allowed = true;
                        break;
                    }
                }
                if (!allowed) {
                    logFail(
                        q,
                        "[kernel-groups-check] R4 FAIL packages/{s}: missing quickpack.yaml (not in NON_PACKAGE_GROUP_DIRS)\n",
                        .{ent.name},
                    );
                    recordErr(&first_err, error.MissingGroupManifest);
                } else {
                    const aux_v: NonPackageAuxVisitor = .{ .allowlist = allowlist, .hits = &hits };
                    try walkGroupTree(a, gdir.fd, "", &aux_v);
                }
                // Still walk for misplaced/unlisted `.qkh.hpp` headers and stray `.s`/`.S` files in non-package dirs.
                const disc_v: DiscoveryVisitor = .{
                    .group_name = group.name(),
                    .pkg_opt = null,
                    .composables = &disk_composables,
                    .standalone_rels = &standalone_rels,
                };
                try walkGroupTree(a, gdir.fd, "", &disc_v);
                for (standalone_rels.items) |sr| {
                    if (isAssemblyExt(sr)) {
                        logFail(
                            q,
                            "[kernel-groups-check] R2 FAIL packages/{s}/{s}: assembly file forbidden in non-package directory\n",
                            .{ ent.name, sr },
                        );
                        recordErr(&first_err, error.InvalidAssemblyUnitPath);
                    }
                }
                continue;
            }

            var pkg = parseManifestSummary(a, group.name(), yaml_opt.?) catch |err| {
                logFail(q, "[kernel-groups-check] R4 FAIL packages/{s}/quickpack.yaml: {s}\n", .{ ent.name, @errorName(err) });
                return err;
            };
            errdefer pkg.deinit(a);

            const disc_v: DiscoveryVisitor = .{
                .group_name = group.name(),
                .pkg_opt = &pkg,
                .composables = &disk_composables,
                .standalone_rels = &standalone_rels,
            };
            try walkGroupTree(a, gdir.fd, "", &disc_v);

            // Collect `common/include/*.qk.hpp` for R2b (`qs_smoke_kernel.qk.hpp`).
            if (std.mem.eql(u8, group.name(), "common")) {
                if (fsopen.openDirBeneath(a, gdir.fd, "include")) |inc_dir_val| {
                    var inc_dir = inc_dir_val;
                    defer inc_dir.close();
                    var iit = try fsopen.iterate(a, inc_dir.fd);
                    defer iit.deinit();
                    while (try iit.next()) |ient| {
                        if (ient.kind == .file and isStandaloneUnitFile(ient.name)) {
                            try extra_include_units.append(a, try a.dupe(u8, ient.name));
                        }
                    }
                } else |_| {}
            }

            // ── R2: parse generated backends/<group>.tsv (or synthetic backends.tsv in unit tests) ──
            if (allowlist.backends_dir_fd != null) {
                if (fsopen.readAlloc(a, gdir.fd, "backends.tsv", .{
                    .source = .project,
                    .max_bytes = 1024,
                })) |stale_b| {
                    a.free(stale_b);
                    logFail(
                        q,
                        "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: checked-in backends.tsv is forbidden; use per-unit *.unit sidecars (#1424)\n",
                        .{ent.name},
                    );
                    recordErr(&first_err, error.ExtraBackendsTsvRow);
                } else |err| switch (err) {
                    error.NotFound => {},
                    else => return err,
                }
            }
            const btsv_opt: ?[]u8 = if (allowlist.backends_dir_fd) |bdfd| blk_b: {
                const tsv_name = try std.fmt.allocPrint(a, "{s}.tsv", .{group.name()});
                defer a.free(tsv_name);
                break :blk_b fsopen.readAlloc(a, bdfd, tsv_name, .{
                    .source = .project,
                    .max_bytes = 1024 * 1024,
                }) catch |err| switch (err) {
                    error.NotFound => null,
                    else => return err,
                };
            } else fsopen.readAlloc(a, gdir.fd, "backends.tsv", .{
                .source = .project,
                .max_bytes = 1024 * 1024,
            }) catch |err| switch (err) {
                error.NotFound => null,
                else => return err,
            };
            defer if (btsv_opt) |b| a.free(b);

            if (btsv_opt) |btsv_bytes| {
                pkg.has_backends_tsv = true;
                const rows = btsv.parseAllAlloc(a, btsv_bytes) catch |err| {
                    logFail(
                        q,
                        "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: parse error {s}\n",
                        .{ ent.name, @errorName(err) },
                    );
                    recordErr(&first_err, err);
                    try packages.append(a, pkg);
                    continue;
                };
                defer a.free(rows);

                for (rows) |row| {
                    if (std.mem.endsWith(u8, row.rel_path, ".qkh.hpp")) {
                        logFail(
                            q,
                            "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: composable header '{s}' must not appear in backends.tsv\n",
                            .{ ent.name, row.rel_path },
                        );
                        recordErr(&first_err, error.ComposableHeaderInBackendsTsv);
                        continue;
                    }
                    var on_disk = false;
                    for (standalone_rels.items) |sr| {
                        if (std.mem.eql(u8, sr, row.rel_path)) {
                            on_disk = true;
                            break;
                        }
                    }
                    if (!on_disk) {
                        logFail(
                            q,
                            "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: row '{s}' has no matching standalone unit under kernels/\n",
                            .{ ent.name, row.rel_path },
                        );
                        recordErr(&first_err, error.ExtraBackendsTsvRow);
                        continue;
                    }
                    if (isAssemblyExt(row.rel_path)) {
                        if (!isValidAssemblyUnitRelPath(row.rel_path)) {
                            logFail(
                                q,
                                "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: assembly unit '{s}' must live at kernels/<admitted-chip>/<name>.s\n",
                                .{ ent.name, row.rel_path },
                            );
                            recordErr(&first_err, error.InvalidAssemblyUnitPath);
                            continue;
                        }
                        const asm_chip_str = assemblyUnitChip(row.rel_path) orelse {
                            recordErr(&first_err, error.InvalidAssemblyUnitPath);
                            continue;
                        };
                        const asm_chip = parseAdmittedAssemblyChip(asm_chip_str) orelse {
                            logFail(
                                q,
                                "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: unadmitted assembly chip '{s}' in '{s}'\n",
                                .{ ent.name, asm_chip_str, row.rel_path },
                            );
                            recordErr(&first_err, error.InvalidAssemblyUnitPath);
                            continue;
                        };
                        switch (asm_chip) {
                            .gfx1151, .gfx942 => {
                                // `gfx1151` and `gfx942` assembly map strictly to `hip` (never metal/cuda/rdna4_hsa).
                                if (!row.backends.hip or row.backends.metal or row.backends.cuda or row.backends.rdna4_hsa) {
                                    logFail(
                                        q,
                                        "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: {s} assembly unit '{s}' must declare backend 'hip' only\n",
                                        .{ ent.name, asm_chip_str, row.rel_path },
                                    );
                                    recordErr(&first_err, error.InvalidAssemblyBackend);
                                    continue;
                                }
                            },
                            .gfx1201 => {
                                // `gfx1201` (RDNA 4) assembly maps strictly to `rdna4_hsa`.
                                if (!row.backends.rdna4_hsa or row.backends.metal or row.backends.cuda or row.backends.hip) {
                                    logFail(
                                        q,
                                        "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: gfx1201 assembly unit '{s}' must declare backend 'rdna4_hsa' only\n",
                                        .{ ent.name, row.rel_path },
                                    );
                                    recordErr(&first_err, error.InvalidAssemblyBackend);
                                    continue;
                                }
                            },
                        }
                    }
                    try pkg.standalone_units.append(a, .{
                        .rel_path = try a.dupe(u8, row.rel_path),
                        .basename = try a.dupe(u8, pathBasename(row.rel_path)),
                        .backends = row.backends,
                        .math_mode = row.math_mode,
                    });
                }

                for (standalone_rels.items) |sr| {
                    if (isAssemblyExt(sr) and !isValidAssemblyUnitRelPath(sr)) {
                        logFail(
                            q,
                            "[kernel-groups-check] R2 FAIL packages/{s}/{s}: assembly file must sit at kernels/<chip>/<name>.s\n",
                            .{ ent.name, sr },
                        );
                        recordErr(&first_err, error.InvalidAssemblyUnitPath);
                        continue;
                    }
                    var listed = false;
                    for (rows) |row| {
                        if (std.mem.eql(u8, row.rel_path, sr)) {
                            listed = true;
                            break;
                        }
                    }
                    if (!listed) {
                        logFail(
                            q,
                            "[kernel-groups-check] R2 FAIL packages/{s}/backends.tsv: standalone unit '{s}' missing row\n",
                            .{ ent.name, sr },
                        );
                        recordErr(&first_err, error.MissingBackendsTsvRow);
                    }
                }
            } else {
                // No backends.tsv -> default all four backends and `precise` for `.qk.hpp`/`.metal`,
                // but fail closed on any `.s` assembly file (assembly units require explicit backends.tsv).
                for (standalone_rels.items) |sr| {
                    if (isAssemblyExt(sr)) {
                        if (!isValidAssemblyUnitRelPath(sr)) {
                            logFail(
                                q,
                                "[kernel-groups-check] R2 FAIL packages/{s}/{s}: assembly file must sit at kernels/<chip>/<name>.s\n",
                                .{ ent.name, sr },
                            );
                            recordErr(&first_err, error.InvalidAssemblyUnitPath);
                        } else {
                            logFail(
                                q,
                                "[kernel-groups-check] R2 FAIL packages/{s}: assembly unit '{s}' requires an explicit backends.tsv row\n",
                                .{ ent.name, sr },
                            );
                            recordErr(&first_err, error.MissingBackendsTsvRow);
                        }
                        continue;
                    }
                    try pkg.standalone_units.append(a, .{
                        .rel_path = try a.dupe(u8, sr),
                        .basename = try a.dupe(u8, pathBasename(sr)),
                        .backends = btsv.BackendMask.all(),
                        .math_mode = .precise,
                    });
                }
            }

            try packages.append(a, pkg);
        }
    }

    // ── R1: compare disk `.qkh.hpp` files against `kernel_groups` ──
    for (disk_composables.items) |dc| {
        const valid_loc = std.mem.startsWith(u8, dc.rel_in_group, "kernels/") and
            isValidComposableUnitRel(dc.rel_in_group["kernels/".len..]);
        if (!valid_loc) {
            logFail(
                q,
                "[kernel-groups-check] R1 FAIL {f}/{s}: composable header must sit directly in {f}/kernels/ or kernels/{{shared,bf16,int8}}/\n",
                .{ groupDir(dc.group), dc.rel_in_group, groupDir(dc.group) },
            );
            recordErr(&first_err, error.MisplacedComposableHeader);
        }
        if (!isTabledComposableGroup(kernel_groups, dc.group)) {
            logFail(
                q,
                "[kernel-groups-check] R1 FAIL {f}/{s}: group '{s}' has composable headers but no KERNEL_GROUPS entry\n",
                .{ groupDir(dc.group), dc.rel_in_group, dc.group },
            );
            recordErr(&first_err, error.UntabledComposableGroup);
        }
    }

    for (kernel_groups) |kg| {
        // Every disk `.qkh.hpp` in `<kg.group>/kernels/` (or valid sub-lane) must appear in `kg.units`.
        for (disk_composables.items) |dc| {
            if (!std.mem.eql(u8, dc.group, kg.group)) continue;
            if (!std.mem.startsWith(u8, dc.rel_in_group, "kernels/")) continue;
            const after_k = dc.rel_in_group["kernels/".len..];
            if (!isValidComposableUnitRel(after_k)) continue;
            var listed = false;
            for (kg.units) |u| {
                if (std.mem.eql(u8, u, after_k)) {
                    listed = true;
                    break;
                }
            }
            if (!listed) {
                logFail(
                    q,
                    "[kernel-groups-check] R1 FAIL {f}/{s}: file on disk is not listed in {f}/units.zig\n",
                    .{ groupDir(kg.group), dc.rel_in_group, groupDir(kg.group) },
                );
                recordErr(&first_err, error.UnlistedComposableHeader);
            }
        }
        // Every listed unit in `kg.units` must exist on disk in `<kg.group>/kernels/<u_rel>`.
        for (kg.units) |u| {
            const expected_rel = try std.fmt.allocPrint(a, "kernels/{s}", .{u});
            defer a.free(expected_rel);
            var exists = false;
            for (disk_composables.items) |dc| {
                if (std.mem.eql(u8, dc.group, kg.group) and std.mem.eql(u8, dc.rel_in_group, expected_rel)) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                logFail(
                    q,
                    "[kernel-groups-check] R1 FAIL {f}/units.zig: listed unit '{s}' missing on disk\n",
                    .{ groupDir(kg.group), u },
                );
                recordErr(&first_err, error.MissingComposableHeader);
            }
        }
    }

    // Parse `gen_dev/manifest.tsv` once for both R2b (generated fusion Metal units) and R3 (endpoints).
    var parsed_manifest: ?ParsedGeneratedManifest = null;
    defer if (parsed_manifest) |*pm| pm.deinit(a);
    {
        const manifest_bytes = fsopen.readAlloc(a, gen_dev_fd, "manifest.tsv", .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        }) catch |err| {
            logFail(q, "[kernel-groups-check] R3 FAIL manifest.tsv: {s}\n", .{@errorName(err)});
            return err;
        };
        defer a.free(manifest_bytes);

        parsed_manifest = parseGeneratedManifest(a, manifest_bytes, kernel_groups, q) catch |err| blk: {
            recordErr(&first_err, err);
            break :blk null;
        };
    }

    // ── R2b: verify `packages/quickgroup-catalog/src/metal_units.zig` matches `backends.tsv`, `common/include`, and `manifest.tsv` generated units ──
    for (metal_units) |mu| {
        var match_count: usize = 0;
        var expected_mode: btsv.UnitMathMode = .precise;
        var matched_src: []const u8 = "";
        var matched_gen: ?*ManifestMetalUnit = null;

        for (packages.items) |pkg| {
            for (pkg.standalone_units.items) |su| {
                if (std.mem.eql(u8, su.basename, mu.name)) {
                    match_count += 1;
                    expected_mode = su.math_mode;
                    matched_src = pkg.dir_name;
                }
            }
        }
        for (extra_include_units.items) |iu| {
            if (std.mem.eql(u8, iu, mu.name)) {
                match_count += 1;
                expected_mode = .precise;
                matched_src = "common/include";
            }
        }
        if (parsed_manifest) |*pm| {
            for (pm.metal_units) |*gu| {
                if (std.mem.eql(u8, gu.name, mu.name)) {
                    match_count += 1;
                    matched_src = "fusion/generated";
                    matched_gen = gu;
                }
            }
        }

        if (match_count == 0) {
            logFail(
                q,
                "[kernel-groups-check] R2b FAIL packages/quickgroup-catalog/src/metal_units.zig: unit '{s}' not found in any kernel group or generated manifest\n",
                .{mu.name},
            );
            recordErr(&first_err, error.UnknownMetalUnit);
            continue;
        }
        if (match_count > 1) {
            logFail(
                q,
                "[kernel-groups-check] R2b FAIL packages/quickgroup-catalog/src/metal_units.zig: unit '{s}' matches {d} kernel-group files\n",
                .{ mu.name, match_count },
            );
            recordErr(&first_err, error.AmbiguousMetalUnit);
            continue;
        }
        if (matched_gen) |gu| {
            gu.matched = true;
            if (!modeSlicesEqualUnordered(mu.modes, gu.modes)) {
                const actual = if (mu.modes.len > 0) mu.modes[0] else "<empty>";
                logFail(
                    q,
                    "[kernel-groups-check] R2b FAIL packages/quickgroup-catalog/src/metal_units.zig: generated unit '{s}' has mode '{s}' (count={d}), expected manifest modes (count={d})\n",
                    .{ mu.name, actual, mu.modes.len, gu.modes.len },
                );
                recordErr(&first_err, error.MetalUnitMathModeMismatch);
            }
            if (mu.metal_std) |ms| {
                if (!std.mem.eql(u8, ms, gu.metal_std)) {
                    logFail(
                        q,
                        "[kernel-groups-check] R2b FAIL packages/quickgroup-catalog/src/metal_units.zig: generated unit '{s}' has metal_std '{s}', expected '{s}'\n",
                        .{ mu.name, ms, gu.metal_std },
                    );
                    recordErr(&first_err, error.MetalUnitStdMismatch);
                }
            }
            continue;
        }
        const primary_ok = mu.modes.len >= 1 and std.mem.eql(u8, mu.modes[0], expected_mode.name());
        // After the declared mode: an optional 'fast', then an optional 'mlx_stock' (the mlx_*
        // binding's Stock MLX mode, #562 D1 / #919).
        var next: usize = 1;
        if (next < mu.modes.len and std.mem.eql(u8, mu.modes[next], "fast")) next += 1;
        if (next < mu.modes.len and std.mem.eql(u8, mu.modes[next], "mlx_stock")) next += 1;
        const extra_ok = next == mu.modes.len;
        if (!primary_ok or !extra_ok) {
            const actual = if (mu.modes.len > 0) mu.modes[0] else "<empty>";
            logFail(
                q,
                "[kernel-groups-check] R2b FAIL packages/quickgroup-catalog/src/metal_units.zig: unit '{s}' (group '{s}') has mode '{s}' (count={d}), expected '{s}' (optional 'fast', then optional 'mlx_stock' only)\n",
                .{ mu.name, matched_src, actual, mu.modes.len, expected_mode.name() },
            );
            recordErr(&first_err, error.MetalUnitMathModeMismatch);
        }
    }

    if (parsed_manifest) |pm| {
        for (pm.metal_units) |gu| {
            if (!gu.matched) {
                logFail(
                    q,
                    "[kernel-groups-check] R2b FAIL packages/quickgroup-catalog/src/metal_units.zig: generated fusion unit '{s}' ({s}) missing from single metal_units list (#851)\n",
                    .{ gu.name, gu.metal_std },
                );
                recordErr(&first_err, error.MissingGeneratedMetalUnit);
            }
        }
    }

    // ── R3: `quickpack.yaml` `endpoints:` equals union of group's unit backends ──
    if (parsed_manifest) |pm| {
        const mm = pm.header_masks;
        for (mm) |gm| {
            var found_pkg = false;
            for (packages.items) |pkg| {
                if (std.mem.eql(u8, pkg.dir_name, gm.group)) {
                    found_pkg = true;
                    break;
                }
            }
            if (!found_pkg) {
                logFail(
                    q,
                    "[kernel-groups-check] R3 FAIL {f}: KERNEL_GROUPS entry has no quickpack.yaml package\n",
                    .{groupDir(gm.group)},
                );
                recordErr(&first_err, error.MissingGroupManifest);
            }
        }
        for (packages.items) |pkg| {
            var has_units = pkg.standalone_units.items.len > 0;
            var expected: btsv.BackendMask = .{};
            for (pkg.standalone_units.items) |su| {
                expected = expected.merge(su.backends);
            }
            for (mm) |gm| {
                if (std.mem.eql(u8, gm.group, pkg.dir_name)) {
                    has_units = true;
                    expected = expected.merge(gm.backends);
                    break;
                }
            }
            if (!has_units) continue;

            if (!pkg.has_endpoints or !expected.eql(pkg.endpoints)) {
                var exp_buf: [64]u8 = undefined;
                var got_buf: [64]u8 = undefined;
                logFail(
                    q,
                    "[kernel-groups-check] R3 FAIL {f}/quickpack.yaml: endpoints=[{s}] != unit backend union [{s}]\n",
                    .{
                        groupDir(pkg.dir_name),
                        formatBackendMask(pkg.endpoints, &got_buf),
                        formatBackendMask(expected, &exp_buf),
                    },
                );
                recordErr(&first_err, error.EndpointMismatch);
            }
        }
    }

    // ── R4: Pass 2 — scan package sources, validate deps/cycles/waivers/allowlists ──
    for (packages.items) |*pkg| {
        const rel = try std.fmt.allocPrint(a, "{f}", .{groupDir(pkg.dir_name)});
        defer a.free(rel);
        var gdir = try fsopen.openDirBeneath(a, repo_root_fd, rel);
        defer gdir.close();
        const pkg_v: PackageScanVisitor = .{
            .packages = packages.items,
            .kernel_groups = kernel_groups,
            .pkg = pkg,
            .allowlist = effective_allowlist,
            .hits = &hits,
        };
        walkGroupTree(a, gdir.fd, rel, &pkg_v) catch |err| {
            recordErr(&first_err, err);
        };
    }

    // ── R6: also scan `packages/qs_nonfinite/` kernel headers/shaders (skipping `packages/qs_nonfinite/qs_nonfinite.h`) ──
    if (fsopen.openDirBeneath(a, repo_root_fd, "packages/qs_nonfinite")) |nonfinite_dir_val| {
        var nonfinite_dir = nonfinite_dir_val;
        defer nonfinite_dir.close();
        const nf_v: NonfiniteScanVisitor = .{
            .allowlist = effective_allowlist,
            .hits = &hits,
        };
        walkGroupTree(a, nonfinite_dir.fd, "packages/qs_nonfinite", &nf_v) catch |err| {
            recordErr(&first_err, err);
        };
    } else |_| {}

    if (hits.hw_trig_err) |err| recordErr(&first_err, err);
    if (hits.nonfinite_err) |err| recordErr(&first_err, err);

    // ── R7: enforce nobody reads or copies raw disk `packages/quickgroup-common/include/qs_kernel.h` ──
    try checkNoRawQsKernelHeaderReads(a, repo_root_fd, q, &first_err);

    validatePackages(a, packages.items, exceptions, q) catch |err| {
        recordErr(&first_err, err);
    };

    checkStaleAllowlists(allowlist, &hits) catch |err| {
        recordErr(&first_err, err);
    };

    if (first_err) |e| return e;
}

/// Collect non-Zig R4 references (`cpp_include` and `cpp_header`) from the kernel groups
/// so repo-wide A1 unused checks recognize kernel-group dependencies used via C++/MSL headers.
fn collectGroupNonZigRefs(
    a: std.mem.Allocator,
    repo_fd: fsopen.Fd,
    kernel_groups: []const GroupUnitList,
    allowlist: AllowlistConfig,
    out_refs: *std.ArrayListUnmanaged(pkg_deps.GroupExtraRef),
    owned_strings: *std.ArrayListUnmanaged([]u8),
) !void {
    var pkgs_dir = fsopen.openDirBeneath(a, repo_fd, "packages") catch return;
    defer pkgs_dir.close();

    var packages: std.ArrayListUnmanaged(PackageInfo) = .empty;
    defer {
        for (packages.items) |*p| p.deinit(a);
        packages.deinit(a);
    }
    var hits = try AllowlistHits.init(a, allowlist);
    defer hits.deinit(a);

    var it = try fsopen.iterate(a, pkgs_dir.fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (ent.kind != .directory) continue;
        const group = pkg_deps.groupOfFolder(ent.name) orelse continue;
        var gdir = try fsopen.openDirBeneath(a, pkgs_dir.fd, ent.name);
        defer gdir.close();
        const yaml_bytes = fsopen.readAlloc(a, gdir.fd, "quickpack.yaml", .{ .source = .project, .max_bytes = 1024 * 1024 }) catch continue;
        defer a.free(yaml_bytes);
        var pkg = parseManifestSummary(a, group.name(), yaml_bytes) catch continue;
        errdefer pkg.deinit(a);
        var disk_composables: std.ArrayListUnmanaged(DiskComposable) = .empty;
        defer {
            for (disk_composables.items) |*dc| dc.deinit(a);
            disk_composables.deinit(a);
        }
        var standalone_rels: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (standalone_rels.items) |r| a.free(r);
            standalone_rels.deinit(a);
        }
        const disc_v: DiscoveryVisitor = .{
            .group_name = group.name(),
            .pkg_opt = &pkg,
            .composables = &disk_composables,
            .standalone_rels = &standalone_rels,
        };
        try walkGroupTree(a, gdir.fd, "", &disc_v);
        try packages.append(a, pkg);
    }

    var silent_allow = allowlist;
    silent_allow.quiet = true;
    for (packages.items) |*pkg| {
        const rel = try std.fmt.allocPrint(a, "{f}", .{groupDir(pkg.dir_name)});
        defer a.free(rel);
        var gdir = try fsopen.openDirBeneath(a, repo_fd, rel);
        defer gdir.close();
        const pkg_v: PackageScanVisitor = .{
            .packages = packages.items,
            .kernel_groups = kernel_groups,
            .pkg = pkg,
            .allowlist = silent_allow,
            .hits = &hits,
        };
        walkGroupTree(a, gdir.fd, rel, &pkg_v) catch {};
        for (pkg.refs.items) |ref| {
            if (ref.kind == .c_include or ref.kind == .cpp_header) {
                const p_dup = try a.dupe(u8, pkg.pkg_name);
                try owned_strings.append(a, p_dup);
                const t_dup = try a.dupe(u8, ref.target_pkg);
                try owned_strings.append(a, t_dup);
                try out_refs.append(a, .{ .pkg_name = p_dup, .target_pkg = t_dup });
            }
        }
    }
}

fn buildRuntimeMetalUnitSpecs(a: std.mem.Allocator) ![]MetalUnitSpec {
    var list: std.ArrayList(MetalUnitSpec) = .empty;
    errdefer {
        for (list.items) |spec| a.free(spec.modes);
        list.deinit(a);
    }
    for (metal_units_mod.units) |u| {
        const modes = try a.alloc([]const u8, u.modes.len);
        errdefer a.free(modes);
        for (u.modes, 0..) |m, i| {
            modes[i] = m.name();
        }
        const mstd: []const u8 = switch (u.metal_std) {
            .metal3_2 => "metal3.2",
            .metal4_0 => "metal4.0",
        };
        try list.append(a, .{ .name = u.name, .modes = modes, .metal_std = mstd });
    }
    return list.toOwnedSlice(a);
}

fn usage() noreturn {
    std.debug.print(
        "usage: kernel-groups-check --repo <repo_root> --gen-dev <gen_dev_dir> [--imports <imports.tsv>] [--zig <zig_exe>] [--root-steps <file>] [--unconfigured <path>]... [--group <name> <u1,u2,...>]...\n",
        .{},
    );
    std.process.exit(2);
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(a);
    defer a.free(args);

    var repo_path: ?[]const u8 = null;
    var repo_abs_path: ?[]const u8 = null;
    var gen_dev_path: ?[]const u8 = null;
    var backends_dir_path: ?[]const u8 = null;
    var imports_path: ?[]const u8 = null;
    var zig_exe_path: ?[]const u8 = null;
    var zig_cache_path: ?[]const u8 = null;
    var root_steps_path: ?[]const u8 = null;
    var unconfigured: std.ArrayList([]const u8) = .empty;
    defer unconfigured.deinit(a);
    var groups: std.ArrayList(GroupUnitList) = .empty;
    defer {
        for (groups.items) |g| a.free(g.units);
        groups.deinit(a);
    }

    var i: usize = 1;
    while (i < args.len) {
        if (std.mem.eql(u8, args[i], "--repo")) {
            if (i + 1 >= args.len) usage();
            repo_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--gen-dev")) {
            if (i + 1 >= args.len) usage();
            gen_dev_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--backends-dir")) {
            if (i + 1 >= args.len) usage();
            backends_dir_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--imports")) {
            if (i + 1 >= args.len) usage();
            imports_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--repo-abs")) {
            if (i + 1 >= args.len) usage();
            repo_abs_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--zig")) {
            if (i + 1 >= args.len) usage();
            zig_exe_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--zig-cache")) {
            if (i + 1 >= args.len) usage();
            zig_cache_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--root-steps")) {
            if (i + 1 >= args.len) usage();
            root_steps_path = args[i + 1];
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--unconfigured")) {
            if (i + 1 >= args.len) usage();
            try unconfigured.append(a, args[i + 1]);
            i += 2;
        } else if (std.mem.eql(u8, args[i], "--group")) {
            if (i + 2 >= args.len) usage();
            const gname = args[i + 1];
            const csv = args[i + 2];
            var unit_list: std.ArrayList([]const u8) = .empty;
            errdefer unit_list.deinit(a);
            if (csv.len > 0) {
                var it = std.mem.splitScalar(u8, csv, ',');
                while (it.next()) |u| {
                    try unit_list.append(a, u);
                }
            }
            try groups.append(a, .{
                .group = gname,
                .units = try unit_list.toOwnedSlice(a),
            });
            i += 3;
        } else {
            usage();
        }
    }

    const rpath = repo_path orelse usage();
    const gpath = gen_dev_path orelse usage();

    var repo_dir = try fsopen.openDir(a, fsopen.CWD, rpath, .{ .source = .project, .max_bytes = 0 });
    defer repo_dir.close();
    var gen_dir = try fsopen.openDir(a, fsopen.CWD, gpath, .{ .source = .project, .max_bytes = 0 });
    defer gen_dir.close();
    var backends_dir_opt: ?fsopen.Dir = if (backends_dir_path) |bpath|
        try fsopen.openDir(a, fsopen.CWD, bpath, .{ .source = .project, .max_bytes = 0 })
    else
        null;
    defer if (backends_dir_opt) |*bd| bd.close();

    const mu_specs = try buildRuntimeMetalUnitSpecs(a);
    defer {
        for (mu_specs) |spec| a.free(spec.modes);
        a.free(mu_specs);
    }

    var imports_bytes_opt: ?[]u8 = null;
    defer if (imports_bytes_opt) |b| a.free(b);
    var import_map_opt: ?pkg_deps.ImportMap = null;
    defer if (import_map_opt) |*im| im.deinit(a);

    if (imports_path) |ipath| {
        const bytes = try fsopen.readAlloc(a, fsopen.CWD, ipath, .{ .source = .project, .max_bytes = 8 * 1024 * 1024 });
        imports_bytes_opt = bytes;
        import_map_opt = pkg_deps.ImportMap.parseAndValidate(a, repo_dir.fd, bytes, false) catch |err| {
            std.debug.print("[package-deps-check] FAILED: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
    }

    const allow_cfg: AllowlistConfig = .{
        .import_map = if (import_map_opt) |*im| im else null,
        .backends_dir_fd = if (backends_dir_opt) |bd| bd.fd else null,
    };

    checkTree(a, repo_dir.fd, gen_dir.fd, groups.items, mu_specs, &TRACKED_EXCEPTIONS, allow_cfg) catch |err| {
        std.debug.print("[kernel-groups-check] FAILED: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };

    if (imports_bytes_opt) |ibytes| {
        const root_steps: ?[]u8 = if (root_steps_path) |p|
            try fsopen.readAlloc(a, fsopen.CWD, p, .{ .source = .project, .max_bytes = 1024 * 1024 })
        else
            null;
        defer if (root_steps) |b| a.free(b);
        var extra_refs: std.ArrayListUnmanaged(pkg_deps.GroupExtraRef) = .empty;
        defer extra_refs.deinit(a);
        var owned_strs: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (owned_strs.items) |s| a.free(s);
            owned_strs.deinit(a);
        }
        try collectGroupNonZigRefs(a, repo_dir.fd, groups.items, allow_cfg, &extra_refs, &owned_strs);

        var tabled_dirs: std.ArrayListUnmanaged([]const u8) = .empty;
        defer tabled_dirs.deinit(a);
        for (groups.items) |g| try tabled_dirs.append(a, g.group);

        pkg_deps.checkRepoPackageDeps(a, init.io, repo_dir.fd, ibytes, .{
            .import_map = if (import_map_opt) |*im| im else null,
            .extra_used_refs = extra_refs.items,
            .tabled_group_dirs = tabled_dirs.items,
            .zig_exe = zig_exe_path,
            .zig_cache_dir = zig_cache_path,
            .root_steps = root_steps,
            .unconfigured_paths = unconfigured.items,
            .repo_abs_path = repo_abs_path orelse rpath,
        }) catch |err| {
            std.debug.print("[package-deps-check] FAILED: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
    }
}

test {
    _ = pkg_deps;
}

// ============================================================================
// Unit tests (synthetic temp trees covering EVERY rule break in R1, R2, R2b, R3, R4)
// ============================================================================

fn writeTmpFile(a: std.mem.Allocator, root_fd: fsopen.Fd, sub_path: []const u8, data: []const u8) !void {
    if (std.mem.lastIndexOfScalar(u8, sub_path, '/')) |slash| {
        var dir = try fsopen.makeDirBeneath(a, root_fd, sub_path[0..slash], .{ .source = .project, .max_bytes = 0 });
        dir.close();
    }
    try fsopen.replaceFile(a, root_fd, sub_path, data, .{ .source = .project, .max_bytes = 0 });
}

fn seedValidFixtureTree(a: std.mem.Allocator, root_fd: fsopen.Fd) !void {
    // Unitless group `common` (skipped by R3) with `include/qs_smoke_kernel.qk.hpp`.
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-common/quickpack.yaml",
        \\package:
        \\  name: quickgroup-common
        \\endpoints:
        \\  - metal
        \\  - cuda
        \\  - rdna4
        \\  - hip
        \\
    );
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-common/include/qs_smoke_kernel.qk.hpp", "// smoke\n");

    // Composable group `fusion`.
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-fusion/quickpack.yaml",
        \\package:
        \\  name: quickgroup-fusion
        \\endpoints:
        \\  - metal
        \\  - cuda
        \\  - rdna4
        \\  - hip
        \\
    );
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-fusion/kernels/map_core.qkh.hpp", "// map\n");

    // Composable group `nax_int8` (metal-only).
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-nax-int8/quickpack.yaml",
        \\package:
        \\  name: quickgroup-nax-int8
        \\endpoints:
        \\  - metal
        \\
    );
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-nax-int8/kernels/nax_int8_core.qkh.hpp", "// nax_int8\n");

    // Standalone group `llm` with backends.tsv (metal,cuda,hip,rdna4_hsa precise + metal mlx_safe) and a `.h` include file.
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-llm/quickpack.yaml",
        \\package:
        \\  name: quickgroup-llm
        \\endpoints:
        \\  - metal
        \\  - cuda
        \\  - rdna4
        \\  - hip
        \\
    );
    try writeTmpFile(
        a,
        root_fd,
        "repo/packages/quickgroup-llm/backends.tsv",
        "kernels/qs_llm_core.qk.hpp\tmetal,cuda,hip,rdna4_hsa\tprecise\n" ++
            "kernels/qs_llm_trans.qk.hpp\tmetal\tmlx_safe\n",
    );
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp", "// core\n");
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-llm/kernels/qs_llm_trans.qk.hpp", "// trans\n");
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-llm/kernels/helper.h", "// helper include (not a standalone unit)\n");

    // Standalone group `formats` with NO backends.tsv (defaults to all 4 backends + precise).
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-formats/quickpack.yaml",
        \\package:
        \\  name: quickgroup-formats
        \\endpoints:
        \\  - metal
        \\  - cuda
        \\  - rdna4
        \\  - hip
        \\
    );
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-formats/kernels/qs_formats_quant.qk.hpp", "// fmt\n");

    // Non-package group `qwen4` (skipped by R3 and R4).
    try writeTmpFile(a, root_fd, "repo/packages/quickgroup-qwen4/harness.zig", "const x = 1;\n");

    // Generated manifest.tsv.
    try writeTmpFile(
        a,
        root_fd,
        "gen_dev/manifest.tsv",
        "kind\tpath\tgraphs\tbackends\tmetal_std\tmath_modes\n" ++
            "unit\tsmoke_metal.metal\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
            "header\tmap_core.qkh.hpp\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
            "header\tnax_int8/nax_int8_core.qkh.hpp\tnax_g\tmetal\tmetal4.0\tfast\n",
    );
}

fn runFixtureCheck(
    a: std.mem.Allocator,
    root_fd: fsopen.Fd,
    groups: []const GroupUnitList,
    metal_units: []const MetalUnitSpec,
    allowlist: AllowlistConfig,
) !void {
    var repo_dir = try fsopen.openDirBeneath(a, root_fd, "repo");
    defer repo_dir.close();
    var gen_dir = try fsopen.openDirBeneath(a, root_fd, "gen_dev");
    defer gen_dir.close();

    try checkTree(a, repo_dir.fd, gen_dir.fd, groups, metal_units, &.{}, allowlist);
}

const FIXTURE_GROUPS = [_]GroupUnitList{
    .{ .group = "fusion", .units = &.{"map_core.qkh.hpp"} },
    .{ .group = "nax_int8", .units = &.{"nax_int8_core.qkh.hpp"} },
};

const FIXTURE_METAL_UNITS = [_]MetalUnitSpec{
    .{ .name = "qs_llm_core.qk.hpp", .modes = &.{"precise"} },
    .{ .name = "qs_llm_trans.qk.hpp", .modes = &.{"mlx_safe"} },
    .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{"precise"} },
    .{ .name = "qs_smoke_kernel.qk.hpp", .modes = &.{"precise"} },
    .{ .name = "smoke_metal.metal", .modes = &.{"fast"}, .metal_std = "metal3.2" },
};

const FIXTURE_ALLOWLIST = AllowlistConfig{
    .non_package_dirs = &.{"qwen4"},
    .check_stale = false,
    .quiet = true,
};

test "kernel-groups-check: baseline synthetic tree passes all rules (R1, R2, R2b, R3, R4)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try seedValidFixtureTree(a, tmp.dir.handle);
    try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);
}

test "kernel-groups-check: each quickgroup-* folder is a kernel group, except the catalog and the host code" {
    const a = std.testing.allocator;
    for ([_]struct { path: []const u8, want: ?anyerror }{
        .{ .path = "quickgroup-catalog/src/root.zig", .want = null },
        .{ .path = "quickgroup-fusion-host/src/root.zig", .want = null },
        .{ .path = "quickllm/src/root.zig", .want = null },
        .{ .path = "quickgroup-new/src/root.zig", .want = error.MissingGroupManifest },
        .{ .path = "quickgroup-nax_int8/src/root.zig", .want = error.InvalidGroupFolder },
    }) |c| {
        errdefer std.debug.print("case '{s}'\n", .{c.path});
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        const path = try std.fmt.allocPrint(a, "repo/packages/{s}", .{c.path});
        defer a.free(path);
        try writeTmpFile(a, tmp.dir.handle, path, "const x = 1;\n");
        const got = runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);
        if (c.want) |e| try std.testing.expectError(e, got) else try got;
    }
}

test "kernel-groups-check: R4 finds the group of a full kernel header path and of a relative include" {
    const a = std.testing.allocator;
    const cfg = AllowlistConfig{ .check_stale = false, .quiet = true };
    const header_path = "const p = \"packages/quickgroup-nax-int8/kernels/nax_int8_core.qkh.hpp\";\n";
    const include = "#include \"../../quickgroup-nax-int8/kernels/nax_int8_core.qkh.hpp\"\n";
    for ([_]bool{ true, false }) |zig| {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        if (zig)
            try scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "packages/quickgroup-fusion/src/a.zig", header_path, cfg, null)
        else
            try scanCppIncludes(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "packages/quickgroup-fusion/kernels/a.qkh.hpp", include, cfg, null);
        try std.testing.expectEqual(@as(usize, 1), pkgs[1].refs.items.len);
        try std.testing.expectEqualStrings("quickgroup-nax-int8", pkgs[1].refs.items[0].target_pkg);
    }
    var fusion = [_]PackageInfo{
        try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
    };
    defer for (&fusion) |*p| p.deinit(a);
    try std.testing.expectError(error.UnknownCppHeaderPrefix, scanZigSource(a, &fusion, &FIXTURE_GROUPS, &fusion[0], "packages/quickgroup-fusion/src/a.zig", "const p = \"packages/quickgroup-catalog/kernels/x.qk.hpp\";\n", cfg, null));
    try std.testing.expectError(error.UnknownCppInclude, scanCppIncludes(a, &fusion, &FIXTURE_GROUPS, &fusion[0], "packages/quickgroup-fusion/kernels/a.qkh.hpp", "#include \"../../quickgroup-catalog/src/x.h\"\n", cfg, null));
}

test "kernel-groups-check: R1 rejects unlisted header, missing listed header, subfolder header, duplicate basename, and untabled group" {
    const a = std.testing.allocator;

    // 1. Header on disk not in KERNEL_UNITS.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-fusion/kernels/stray.qkh.hpp", "// stray\n");
        try std.testing.expectError(
            error.UnlistedComposableHeader,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 2. Listed name in KERNEL_UNITS with no file on disk.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        const bad_groups = [_]GroupUnitList{
            .{ .group = "fusion", .units = &.{ "map_core.qkh.hpp", "ghost.qkh.hpp" } },
            .{ .group = "nax_int8", .units = &.{"nax_int8_core.qkh.hpp"} },
        };
        try std.testing.expectError(
            error.MissingComposableHeader,
            runFixtureCheck(a, tmp.dir.handle, &bad_groups, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 3. Header in a subfolder of `kernels/`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-fusion/kernels/sub/nested.qkh.hpp", "// nested\n");
        try std.testing.expectError(
            error.MisplacedComposableHeader,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 4. Duplicate basename in two groups.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-nax-int8/kernels/map_core.qkh.hpp", "// dup\n");
        const dup_groups = [_]GroupUnitList{
            .{ .group = "fusion", .units = &.{"map_core.qkh.hpp"} },
            .{ .group = "nax_int8", .units = &.{ "nax_int8_core.qkh.hpp", "map_core.qkh.hpp" } },
        };
        try std.testing.expectError(
            error.DuplicateComposableHeaderBasename,
            runFixtureCheck(a, tmp.dir.handle, &dup_groups, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 5. Group with `.qkh.hpp` headers and no table row.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/rogue.qkh.hpp", "// rogue\n");
        try std.testing.expectError(
            error.UntabledComposableGroup,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 6. Mirrored sub-lane (`kernels/shared/<name>.qkh.hpp`, #807 PR-9b) passes when listed and fails closed when unlisted.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-attn/quickpack.yaml",
            \\package:
            \\  name: quickgroup-attn
            \\endpoints:
            \\  - metal
            \\
        );
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-attn/kernels/shared/attn_core.qkh.hpp", "// attn\n");
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "gen_dev/manifest.tsv",
            "kind\tpath\tgraphs\tbackends\tmetal_std\tmath_modes\n" ++
                "unit\tsmoke_metal.metal\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
                "header\tmap_core.qkh.hpp\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
                "header\tnax_int8/nax_int8_core.qkh.hpp\tnax_g\tmetal\tmetal4.0\tfast\n" ++
                "header\tattn/shared/attn_core.qkh.hpp\tattn_g\tmetal\tmetal3.2\tmlx_safe\n",
        );
        const attn_groups = [_]GroupUnitList{
            .{ .group = "attn", .units = &.{"shared/attn_core.qkh.hpp"} },
            .{ .group = "fusion", .units = &.{"map_core.qkh.hpp"} },
            .{ .group = "nax_int8", .units = &.{"nax_int8_core.qkh.hpp"} },
        };
        try runFixtureCheck(a, tmp.dir.handle, &attn_groups, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);

        // Unlisted file inside valid sub-lane fails closed with UnlistedComposableHeader.
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-attn/kernels/shared/stray.qkh.hpp", "// stray\n");
        try std.testing.expectError(
            error.UnlistedComposableHeader,
            runFixtureCheck(a, tmp.dir.handle, &attn_groups, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
}

test "kernel-groups-check: R2 rejects .qkh.hpp in backends.tsv, missing standalone row, and extra row" {
    const a = std.testing.allocator;

    // 1. `.qkh.hpp` row in `backends.tsv`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-nax-int8/backends.tsv",
            "kernels/nax_int8_core.qkh.hpp\tmetal\tprecise\n",
        );
        try std.testing.expectError(
            error.ComposableHeaderInBackendsTsv,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 2. Standalone unit on disk with no `backends.tsv` row.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/unlisted.metal", "// unlisted\n");
        try std.testing.expectError(
            error.MissingBackendsTsvRow,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 3. `backends.tsv` row naming a nonexistent standalone unit.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-llm/backends.tsv",
            "kernels/qs_llm_core.qk.hpp\tmetal,cuda,hip,rdna4_hsa\tprecise\n" ++
                "kernels/qs_llm_trans.qk.hpp\tmetal\tmlx_safe\n" ++
                "kernels/ghost.qk.hpp\tmetal\tprecise\n",
        );
        try std.testing.expectError(
            error.ExtraBackendsTsvRow,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 4. Unlisted `.s` assembly file fails closed (both in a group with backends.tsv and without).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/gfx1151/unlisted.s", "// unlisted\n");
        try std.testing.expectError(
            error.MissingBackendsTsvRow,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-formats/kernels/gfx1151/no_btsv.s", "// no btsv\n");
        try std.testing.expectError(
            error.MissingBackendsTsvRow,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 5. `.s` assembly file at invalid path (missing <chip> subdir, uppercase .S, space in name, or inside non-package dir) fails closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/flat.s", "// flat\n");
        try std.testing.expectError(
            error.InvalidAssemblyUnitPath,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/gfx1151/upper.S", "// upper\n");
        try std.testing.expectError(
            error.InvalidAssemblyUnitPath,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/gfx1151/odd name.s", "// space\n");
        try std.testing.expectError(
            error.InvalidAssemblyUnitPath,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/gfx1151/-leading-dash.s", "// dash\n");
        try std.testing.expectError(
            error.InvalidAssemblyUnitPath,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/gfx1250/unadmitted.s", "// gfx1250\n");
        try std.testing.expectError(
            error.InvalidAssemblyUnitPath,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-qwen4/kernels/gfx1151/rogue.s", "// rogue\n");
        try std.testing.expectError(
            error.InvalidAssemblyUnitPath,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 6. `.s` assembly file declared with `metal`, `cuda`, or `rdna4_hsa` backend fails closed, while valid
    //    `rdna_sampling/kernels/gfx1151/qsa_samp_topk.s` with `hip\tprecise` passes R1-R4.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-sampling/quickpack.yaml",
            \\package:
            \\  name: quickgroup-rdna-sampling
            \\endpoints:
            \\  - hip
            \\
        );
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-rdna-sampling/backends.tsv",
            "kernels/gfx1151/qsa_samp_topk.s\thip\tprecise\n",
        );
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-sampling/kernels/gfx1151/qsa_samp_topk.s", "// asm\n");
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);

        // Mutate backend to metal,hip, cuda,hip, rdna4_hsa, and rdna4_hsa,hip -> all must fail InvalidAssemblyBackend.
        for ([_][]const u8{
            "kernels/gfx1151/qsa_samp_topk.s\tmetal,hip\tprecise\n",
            "kernels/gfx1151/qsa_samp_topk.s\tcuda,hip\tprecise\n",
            "kernels/gfx1151/qsa_samp_topk.s\trdna4_hsa\tprecise\n",
            "kernels/gfx1151/qsa_samp_topk.s\trdna4_hsa,hip\tprecise\n",
        }) |bad_btsv| {
            try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-sampling/backends.tsv", bad_btsv);
            try std.testing.expectError(
                error.InvalidAssemblyBackend,
                runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
            );
        }
    }

    // 7. `gfx1201` (RDNA 4) `.s` assembly file must declare `rdna4_hsa` only; `hip`, `rdna4_hsa,hip`,
    //    `metal`, and `cuda` fail closed with `InvalidAssemblyBackend`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-attn/quickpack.yaml",
            \\package:
            \\  name: quickgroup-rdna-attn
            \\endpoints:
            \\  - rdna4
            \\
        );
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-rdna-attn/backends.tsv",
            "kernels/gfx1201/qsa_topk.s\trdna4_hsa\tprecise\n",
        );
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-attn/kernels/gfx1201/qsa_topk.s", "// asm\n");
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);

        for ([_][]const u8{
            "kernels/gfx1201/qsa_topk.s\thip\tprecise\n",
            "kernels/gfx1201/qsa_topk.s\trdna4_hsa,hip\tprecise\n",
            "kernels/gfx1201/qsa_topk.s\tmetal\tprecise\n",
            "kernels/gfx1201/qsa_topk.s\tcuda\tprecise\n",
        }) |bad_btsv| {
            try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-attn/backends.tsv", bad_btsv);
            try std.testing.expectError(
                error.InvalidAssemblyBackend,
                runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
            );
        }
    }

    // 8. `gfx942` (CDNA 3) `.s` assembly file must declare `hip` only; `rdna4_hsa`, `rdna4_hsa,hip`,
    //    `metal`, and `cuda` fail closed with `InvalidAssemblyBackend`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-sampling/quickpack.yaml",
            \\package:
            \\  name: quickgroup-rdna-sampling
            \\endpoints:
            \\  - hip
            \\
        );
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-rdna-sampling/backends.tsv",
            "kernels/gfx942/cdna_noop.s\thip\tprecise\n",
        );
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-sampling/kernels/gfx942/cdna_noop.s", "// asm\n");
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);

        for ([_][]const u8{
            "kernels/gfx942/cdna_noop.s\trdna4_hsa\tprecise\n",
            "kernels/gfx942/cdna_noop.s\trdna4_hsa,hip\tprecise\n",
            "kernels/gfx942/cdna_noop.s\tmetal\tprecise\n",
            "kernels/gfx942/cdna_noop.s\tcuda\tprecise\n",
        }) |bad_btsv| {
            try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-rdna-sampling/backends.tsv", bad_btsv);
            try std.testing.expectError(
                error.InvalidAssemblyBackend,
                runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
            );
        }
    }
}

test "kernel-groups-check: R2b rejects metal_units math mode drift and R3 rejects quickpack.yaml endpoint drift" {
    const a = std.testing.allocator;

    // 1. R2b: metal_units mode differs from `backends.tsv` row (`mlx_safe` vs `precise`).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        const bad_mu = [_]MetalUnitSpec{
            .{ .name = "qs_llm_core.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_llm_trans.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_smoke_kernel.qk.hpp", .modes = &.{"precise"} },
        };
        try std.testing.expectError(
            error.MetalUnitMathModeMismatch,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &bad_mu, FIXTURE_ALLOWLIST),
        );
    }

    // 2. R2b: metal_units mode differs from default `precise` for group with no `backends.tsv`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        const bad_mu = [_]MetalUnitSpec{
            .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{"mlx_safe"} },
        };
        try std.testing.expectError(
            error.MetalUnitMathModeMismatch,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &bad_mu, FIXTURE_ALLOWLIST),
        );
    }

    // 2b. R2b dual-mode (#723): `{precise, fast}` and `{mlx_safe, fast}` pass;
    // `{precise, mlx_safe}`, `{fast, precise}`, and `{precise, fast, fast}` fail MetalUnitMathModeMismatch.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        const ok_dual_mu = [_]MetalUnitSpec{
            .{ .name = "qs_llm_core.qk.hpp", .modes = &.{ "precise", "fast" } },
            .{ .name = "qs_llm_trans.qk.hpp", .modes = &.{ "mlx_safe", "fast" } },
            .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_smoke_kernel.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "smoke_metal.metal", .modes = &.{"fast"}, .metal_std = "metal3.2" },
        };
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &ok_dual_mu, FIXTURE_ALLOWLIST);

        // #562 D1 / #919: an mlx_* reachable unit may carry a trailing `mlx_stock`.
        const ok_stock_mu = [_]MetalUnitSpec{
            .{ .name = "qs_llm_core.qk.hpp", .modes = &.{ "precise", "fast", "mlx_stock" } },
            .{ .name = "qs_llm_trans.qk.hpp", .modes = &.{"mlx_safe"} },
            .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{ "precise", "mlx_stock" } },
            .{ .name = "qs_smoke_kernel.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "smoke_metal.metal", .modes = &.{"fast"}, .metal_std = "metal3.2" },
        };
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &ok_stock_mu, FIXTURE_ALLOWLIST);

        const bad_secondary_modes = [_][]const []const u8{
            &.{ "precise", "mlx_safe" },
            &.{ "fast", "precise" },
            &.{ "precise", "fast", "fast" },
            &.{ "precise", "mlx_stock", "fast" },
            &.{ "mlx_stock", "precise" },
        };
        for (bad_secondary_modes) |modes| {
            const bad_mu = [_]MetalUnitSpec{
                .{ .name = "qs_llm_core.qk.hpp", .modes = modes },
                .{ .name = "smoke_metal.metal", .modes = &.{"fast"}, .metal_std = "metal3.2" },
            };
            try std.testing.expectError(
                error.MetalUnitMathModeMismatch,
                runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &bad_mu, FIXTURE_ALLOWLIST),
            );
        }
    }

    // 2c. R2b generated fusion units (#851): missing generated unit, mode drift, and metal_std drift fail closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);

        // Missing generated fusion unit `smoke_metal.metal`.
        const missing_gen_mu = [_]MetalUnitSpec{
            .{ .name = "qs_llm_core.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_llm_trans.qk.hpp", .modes = &.{"mlx_safe"} },
            .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_smoke_kernel.qk.hpp", .modes = &.{"precise"} },
        };
        try std.testing.expectError(
            error.MissingGeneratedMetalUnit,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &missing_gen_mu, FIXTURE_ALLOWLIST),
        );

        // Mode drift on generated fusion unit (`precise` vs `fast`).
        const bad_gen_mode_mu = [_]MetalUnitSpec{
            .{ .name = "qs_llm_core.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_llm_trans.qk.hpp", .modes = &.{"mlx_safe"} },
            .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_smoke_kernel.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "smoke_metal.metal", .modes = &.{"precise"}, .metal_std = "metal3.2" },
        };
        try std.testing.expectError(
            error.MetalUnitMathModeMismatch,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &bad_gen_mode_mu, FIXTURE_ALLOWLIST),
        );

        // Metal std drift on generated fusion unit (`metal4.0` vs `metal3.2`).
        const bad_gen_std_mu = [_]MetalUnitSpec{
            .{ .name = "qs_llm_core.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_llm_trans.qk.hpp", .modes = &.{"mlx_safe"} },
            .{ .name = "qs_formats_quant.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "qs_smoke_kernel.qk.hpp", .modes = &.{"precise"} },
            .{ .name = "smoke_metal.metal", .modes = &.{"fast"}, .metal_std = "metal4.0" },
        };
        try std.testing.expectError(
            error.MetalUnitStdMismatch,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &bad_gen_std_mu, FIXTURE_ALLOWLIST),
        );
    }

    // 3. R3: `quickpack.yaml` endpoints differ from union of unit backends (e.g. manifest has all 4, yaml has metal only).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "gen_dev/manifest.tsv",
            "kind\tpath\tgraphs\tbackends\tmetal_std\tmath_modes\n" ++
                "unit\tsmoke_metal.metal\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
                "header\tmap_core.qkh.hpp\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
                "header\tnax_int8/nax_int8_core.qkh.hpp\tnax_g\tmetal,cuda,hip,rdna4_hsa\tmetal4.0\tfast\n",
        );
        try std.testing.expectError(
            error.EndpointMismatch,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 4. R3: tabled composable group in `KERNEL_GROUPS` with no `quickpack.yaml` fails closed
    //    with `MissingGroupManifest` even when allowlisted in `non_package_dirs`.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-qwen4/kernels/qwen4_core.qkh.hpp", "// qwen4\n");
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "gen_dev/manifest.tsv",
            "kind\tpath\tgraphs\tbackends\tmetal_std\tmath_modes\n" ++
                "unit\tsmoke_metal.metal\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
                "header\tmap_core.qkh.hpp\tsmoke\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n" ++
                "header\tnax_int8/nax_int8_core.qkh.hpp\tnax_g\tmetal\tmetal4.0\tfast\n" ++
                "header\tqwen4/qwen4_core.qkh.hpp\tqwen4_g\tmetal\tmetal3.2\tmlx_safe\n",
        );
        const groups_with_nonpkg = [_]GroupUnitList{
            .{ .group = "fusion", .units = &.{"map_core.qkh.hpp"} },
            .{ .group = "nax_int8", .units = &.{"nax_int8_core.qkh.hpp"} },
            .{ .group = "qwen4", .units = &.{"qwen4_core.qkh.hpp"} },
        };
        try std.testing.expectError(
            error.MissingGroupManifest,
            runFixtureCheck(a, tmp.dir.handle, &groups_with_nonpkg, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
}

test "kernel-groups-check: R4 enforces KERNEL_UNITS header ownership, qs_fusion_generated ownership, tightened fmt skipping, cycles, waivers, and stale allowlists" {
    const a = std.testing.allocator;
    const cfg = AllowlistConfig{ .check_stale = false, .quiet = true };

    // 1. Missing declared `@import` dependency fails closed, including `@import("qs_fusion_generated")` (M5).
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
            try parseManifestSummary(a, "formats", "package:\n  name: quickgroup-formats\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "formats/src/root.zig",
            \\const fg = @import("qs_fusion_generated");
        , cfg, null);
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}, true));
    }
    // The same for `#include "qs_nonfinite.h"`, whose package is not a kernel group.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "common", "package:\n  name: quickgroup-common\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanCppIncludes(a, &pkgs, &FIXTURE_GROUPS, &pkgs[0], "common/include/qs_kernel.h", "#include \"qs_nonfinite.h\"\n", cfg, null);
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}, true));
    }

    // 2. Unknown non-local `@import` (and `@import("units")` in non-composable group) fails closed.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "formats", "package:\n  name: quickgroup-formats\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try std.testing.expectError(
            error.UnknownZigImport,
            scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[0], "formats/src/root.zig",
                \\const qd = @import("quickdevice");
            , cfg, null),
        );
        try std.testing.expectError(
            error.UnknownZigImport,
            scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[0], "formats/src/root.zig",
                \\const u = @import("units");
            , cfg, null),
        );
        // Test-only import of a known package does not require a manifest dep (asymmetric
        // test-ness rule, matching package_deps_check A1 for test leaves like `qsgate`),
        // while an unknown import inside a test block still fails closed.
        var pkgs_t = [_]PackageInfo{
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
            try parseManifestSummary(a, "formats", "package:\n  name: quickgroup-formats\n"),
        };
        defer for (&pkgs_t) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs_t, &FIXTURE_GROUPS, &pkgs_t[1], "formats/src/root.zig",
            \\test "only-in-test" { _ = @import("qs_fusion_generated"); }
        , cfg, null);
        try validatePackages(a, &pkgs_t, &.{}, true);
        try std.testing.expectError(
            error.UnknownZigImport,
            scanZigSource(a, &pkgs_t, &FIXTURE_GROUPS, &pkgs_t[1], "formats/src/root.zig",
                \\test "bad-in-test" { _ = @import("unknown_test_mod"); }
            , cfg, null),
        );
        // The same holds for every import of a file under `test/`.
        const at_top = "const fg = @import(\"qs_fusion_generated\");\n";
        try scanZigSource(a, &pkgs_t, &FIXTURE_GROUPS, &pkgs_t[1], "packages/quickgroup-formats/test/gpu/formats.zig", at_top, cfg, null);
        try validatePackages(a, &pkgs_t, &.{}, true);
        try std.testing.expectError(error.UnknownZigImport, scanZigSource(a, &pkgs_t, &FIXTURE_GROUPS, &pkgs_t[1], "packages/quickgroup-formats/test/gpu/formats.zig",
            \\const u = @import("unknown_test_mod");
        , cfg, null));
        try scanZigSource(a, &pkgs_t, &FIXTURE_GROUPS, &pkgs_t[1], "packages/quickgroup-formats/src/root.zig", at_top, cfg, null);
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs_t, &.{}, true));
    }

    // 3. `.cpp_header` resolves via `KERNEL_UNITS` (rejects unlisted header or wrong group prefix).
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        // Valid header in KERNEL_UNITS requires dependency.
        try scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "fusion/src/graphs.zig",
            \\const x = .{ .cpp_header = "nax_int8/nax_int8_core.qkh.hpp" };
        , cfg, null);
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}, true));

        // Header NOT in KERNEL_UNITS fails closed even with a valid group prefix.
        try std.testing.expectError(
            error.UnknownCppHeaderPrefix,
            scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "fusion/src/graphs.zig",
                \\const x = .{ .cpp_header = "nax_int8/not_in_units.qkh.hpp" };
            , cfg, null),
        );
    }

    // 4. Tightened `{` format-placeholder skipping.
    try std.testing.expect(hasValidFmtPlaceholder("{s}"));
    try std.testing.expect(hasValidFmtPlaceholder("prefix_{d}_suffix"));
    try std.testing.expect(!hasValidFmtPlaceholder("{unclosed"));
    try std.testing.expect(!hasValidFmtPlaceholder("{{escaped}}"));
    try std.testing.expect(!hasValidFmtPlaceholder("plain_prefix"));
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        // Legitimate format placeholder prefix is skipped.
        try scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[0], "fusion/src/a.zig",
            \\const p = "{s}/qs_smoke_kernel.qk.hpp";
        , cfg, null);
        // Unclosed `{`, escaped `{{...}}`, or bad concrete prefix with `{s}` in filename fail closed!
        try std.testing.expectError(
            error.UnknownCppHeaderPrefix,
            scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[0], "fusion/src/a.zig",
                \\const p = "{unclosed/foo.qkh.hpp";
            , cfg, null),
        );
        try std.testing.expectError(
            error.UnknownCppHeaderPrefix,
            scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[0], "fusion/src/a.zig",
                \\const p = "{{escaped}}/foo.qkh.hpp";
            , cfg, null),
        );
        try std.testing.expectError(
            error.UnknownCppHeaderPrefix,
            scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[0], "fusion/src/a.zig",
                \\const p = "ghost_group/{s}.qkh.hpp";
            , cfg, null),
        );
    }

    // 5. Generated umbrella header `#include "nax_int8_all_units.h"` produces `.c_include` dep ref.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanCppIncludes(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "packages/quickgroup-fusion/test/gen_verify.cpp",
            \\#include "fusion_all_units.h"
            \\#include "nax_int8_all_units.h"
        , cfg, null);
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &.{}, true));
    }

    // 6. Zero live TRACKED_EXCEPTIONS: any undeclared `@import`, `.cpp_header`, or `#include`
    //    from `quickgroup-fusion` into `quickgroup-nax-*` fails closed.
    try std.testing.expectEqual(@as(usize, 0), TRACKED_EXCEPTIONS.len);
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_bf16", "package:\n  name: quickgroup-nax-bf16\n"),
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[2], "fusion/src/root.zig",
            \\const mutant_ni8 = @import("quickgroup_nax_int8");
        , cfg, null);
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &TRACKED_EXCEPTIONS, true));
    }
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "fusion/src/graphs.zig",
            \\const leak = .{ .cpp_header = "nax_int8/nax_int8_core.qkh.hpp" };
        , cfg, null);
        try std.testing.expectError(error.MissingManifestDependency, validatePackages(a, &pkgs, &TRACKED_EXCEPTIONS, true));
    }

    // 7. Cycles and stale tracked waivers fail closed.
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "a", "package:\n  name: quickgroup-a\ndependencies:\n  quickgroup-b:\n    version: \"^0.1.0\"\n"),
            try parseManifestSummary(a, "b", "package:\n  name: quickgroup-b\ndependencies:\n  quickgroup-c:\n    version: \"^0.1.0\"\n"),
            try parseManifestSummary(a, "c", "package:\n  name: quickgroup-c\ndependencies:\n  quickgroup-a:\n    version: \"^0.1.0\"\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try std.testing.expectError(error.CyclicManifestDependency, validatePackages(a, &pkgs, &.{}, true));
    }
    {
        var pkgs = [_]PackageInfo{
            try parseManifestSummary(a, "nax_int8", "package:\n  name: quickgroup-nax-int8\n"),
            try parseManifestSummary(a, "fusion", "package:\n  name: quickgroup-fusion\n"),
        };
        defer for (&pkgs) |*p| p.deinit(a);
        try scanZigSource(a, &pkgs, &FIXTURE_GROUPS, &pkgs[1], "fusion/src/graphs.zig",
            \\const x = .{ .cpp_header = "nax_int8/nax_int8_core.qkh.hpp" };
        , cfg, null);
        const partial_stale = [_]TrackedException{.{
            .package = "quickgroup-fusion",
            .waived = &.{
                .{ .dep = "quickgroup-nax-int8", .kind = .cpp_header },
                .{ .dep = "quickgroup-nax-int8", .kind = .c_include },
            },
            .issue = "#905",
            .reason = "stale c_include waiver",
        }};
        try std.testing.expectError(error.StaleTrackedException, validatePackages(a, &pkgs, &partial_stale, true));
    }

    // 8. Stale allowlist entries fail closed for all 6 allowlists.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        const stale_np = AllowlistConfig{
            .non_package_dirs = &.{ "qwen4", "ghost_dir" },
            .owned_aux_modules = &.{},
            .build_option_modules = &.{},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{},
            .nonfinite_allowlist = &.{},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.StaleAllowlistEntry,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, stale_np),
        );

        const stale_aux = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{.{ .mod = "unused_aux", .pkg = "quickgroup-common" }},
            .build_option_modules = &.{},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{},
            .nonfinite_allowlist = &.{},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.StaleAllowlistEntry,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, stale_aux),
        );

        const stale_bo = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{},
            .build_option_modules = &.{"unused_opts"},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{},
            .nonfinite_allowlist = &.{},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.StaleAllowlistEntry,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, stale_bo),
        );

        const stale_gl = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{},
            .build_option_modules = &.{},
            .generated_local_headers = &.{.{ .pkg = "quickgroup-fusion", .header = "unused_gen.hpp" }},
            .hw_trig_allowlist = &.{},
            .nonfinite_allowlist = &.{},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.StaleAllowlistEntry,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, stale_gl),
        );
    }
}

test "kernel-groups-check: R5 rejects direct hardware sin/cos/exp2 in Quicksilver-owned kernels" {
    const a = std.testing.allocator;

    // 1. Direct calls, alternate trig names (sincos/sinpi/cospi), macro-wrapped/aliased calls,
    //    line splices, and newline/comment-split calls in a group kernel all fail closed.
    for ([_][]const u8{
        "kernel void k() { float y = metal::sin(1.0f); }\n",
        "kernel void k() { float y = metal::fast::cos(1.0f); }\n",
        "kernel void k() { float y = metal::exp2(1.0f); }\n",
        "kernel void k() { float y = cos(1.0f); }\n",
        "kernel void k() { float y = qs_sin_f32(1.0f); }\n",
        "kernel void k() { float y = qs_exp2_f32(1.0f); }\n",
        "kernel void k() { float c; float y = metal::sincos(1.0f, c); }\n",
        "kernel void k() { float y = metal::sinpi(1.0f); }\n",
        "kernel void k() { float y = metal::fast::cospi(1.0f); }\n",
        "#define MYSIN(x) metal::sin(x)\nkernel void k() { float y = MYSIN(1.0f); }\n",
        "#define MYSIN(x) \\\n  metal::cos \\\n  (x)\nkernel void k() { float y = MYSIN(1.0f); }\n",
        "#define MYSIN metal::sin\nkernel void k() { float y = MYSIN(1.0f); }\n",
        "kernel void k() { float y = metal::sin\n(1.0f); }\n",
        "kernel void k() { float y = metal::cos /* split */ (1.0f); }\n",
        "kernel void k() { float y = metal::sin // split\n (1.0f); }\n",
        "kernel void k() { float y = si\\\nn(1.0f); }\n",
    }) |bad_src| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp", bad_src);
        try std.testing.expectError(
            error.ForbiddenHardwareTrigCall,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 2. Comments, string literals, member calls, declarations, #undef'd aliases, and qs_rope_math.h pass.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
            \\// comment mentioning metal::sin(x), metal::sincos(x, c), exp2(x)
            \\/* block comment metal::cospi(x) */
            \\#define TEMP_TRIG metal::sin
            \\#undef TEMP_TRIG
            \\float sin(float x);
            \\kernel void k() {
            \\    const char* s = "metal::sin(1.0f)";
            \\    float a = obj.sin(1.0f) + ptr->cos(1.0f) + TEMP_TRIG(1.0f);
            \\    bfloat b = qs_rope_bf16_sin(bfloat(a)) + qs_rope_bf16_cos(bfloat(a));
            \\}
            \\
        );
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);
    }

    // 3. Exceeding allowlist count fails closed, and under-shooting fails closed as stale.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
            "kernel void k() { float y = metal::sin(1.0f) + metal::cos(1.0f); }\n",
        );
        const cap_one = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{},
            .build_option_modules = &.{},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{.{
                .rel_path = "packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
                .sincos_calls = 1,
                .exp2_calls = 0,
                .reason = "test cap",
            }},
            .nonfinite_allowlist = &.{},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.ForbiddenHardwareTrigCall,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, cap_one),
        );

        const cap_three = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{},
            .build_option_modules = &.{},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{.{
                .rel_path = "packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
                .sincos_calls = 3,
                .exp2_calls = 0,
                .reason = "test stale",
            }},
            .nonfinite_allowlist = &.{},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.StaleAllowlistEntry,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, cap_three),
        );
    }
}

test "kernel-groups-check: R6 rejects unsafe non-finite calls and enforces shrinking allowlist" {
    const a = std.testing.allocator;

    // 1. Every banned primitive fails closed in the kernel groups and packages/qs_nonfinite/ when unallowlisted.
    for ([_][]const u8{
        "kernel void k() { float y = metal::max(a, b); }\n",
        "kernel void k() { float y = metal::min(a, b); }\n",
        "kernel void k() { float y = metal::fmax(a, b); }\n",
        "kernel void k() { float y = metal::fmin(a, b); }\n",
        "kernel void k() { float y = metal::fast::max(a, b); }\n",
        "kernel void k() { float y = metal::fast::min(a, b); }\n",
        "kernel void k() { float y = metal::clamp(x, 0.0f, 1.0f); }\n",
        "kernel void k() { bool b = metal::isnan(x); }\n",
        "kernel void k() { bool b = metal::isfinite(x); }\n",
        "kernel void k() { float y = metal::simd_max(x); }\n",
        "kernel void k() { float y = metal::simd_min(x); }\n",
        "kernel void k() { float y = max(a, b); }\n",
        "kernel void k() { float y = min(a, b); }\n",
        "kernel void k() { float y = clamp(x, 0.0f, 1.0f); }\n",
        "kernel void k() { bool b = isnan(x); }\n",
        "kernel void k() { bool b = isfinite(x); }\n",
        "kernel void k() { float y = qs_fmax(a, b); }\n",
        "kernel void k() { float y = qs_max_f32(a, b); }\n",
        "kernel void k() { float y = qs_min_f32(a, b); }\n",
        "kernel void k() { float y = qs_clamp_f32(x, 0.0f, 1.0f); }\n",
        "kernel void k() { float y = qs_simd_max_fast(x); }\n",
        "kernel void k() { float y = QS_SIMD_MAX(x); }\n",
        "kernel void k() { float y = qs_simd32_max_precise(x); }\n",
        "kernel void k() { bool b = qs_fwht::isfinite_f32(x); }\n",
    }) |bad_src| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp", bad_src);
        try std.testing.expectError(
            error.ForbiddenNonfiniteUnsafeCall,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 2. Unallowlisted file under `packages/qs_nonfinite/` also fails closed, while `packages/qs_nonfinite/qs_nonfinite.h` is skipped.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/packages/qs_nonfinite/qs_nonfinite.h", metal_units_mod.QS_NONFINITE_HEADER);
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);

        try writeTmpFile(a, tmp.dir.handle, "repo/packages/qs_nonfinite/extra_bad.metal", "kernel void k() { float y = metal::max(a, b); }\n");
        try std.testing.expectError(
            error.ForbiddenNonfiniteUnsafeCall,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 3. Shrinking allowlist: exact passes, growth fails, stale over-count fails.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
            "kernel void k() { float y = metal::max(a, b) + metal::min(a, b); }\n",
        );

        const cap_exact = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{},
            .build_option_modules = &.{},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{},
            .nonfinite_allowlist = &.{.{
                .rel_path = "packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
                .max_calls = 2,
                .reason = "test exact",
            }},
            .check_stale = true,
            .quiet = true,
        };
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, cap_exact);

        const cap_one = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{},
            .build_option_modules = &.{},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{},
            .nonfinite_allowlist = &.{.{
                .rel_path = "packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
                .max_calls = 1,
                .reason = "test cap",
            }},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.ForbiddenNonfiniteUnsafeCall,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, cap_one),
        );

        const cap_three = AllowlistConfig{
            .non_package_dirs = &.{"qwen4"},
            .owned_aux_modules = &.{},
            .build_option_modules = &.{},
            .generated_local_headers = &.{},
            .hw_trig_allowlist = &.{},
            .nonfinite_allowlist = &.{.{
                .rel_path = "packages/quickgroup-llm/kernels/qs_llm_core.qk.hpp",
                .max_calls = 3,
                .reason = "test stale",
            }},
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(
            error.StaleAllowlistEntry,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, cap_three),
        );
    }
}

test "kernel-groups-check: R5 reads every file after a mismatch" {
    const a = std.testing.allocator;
    const cfg = AllowlistConfig{
        .hw_trig_allowlist = &.{
            .{ .rel_path = "a.h", .sincos_calls = 0, .exp2_calls = 0, .reason = "exceeded" },
            .{ .rel_path = "b.h", .sincos_calls = 1, .exp2_calls = 0, .reason = "correct, read after the mismatch" },
        },
        .quiet = true,
    };
    var hits = try AllowlistHits.init(a, cfg);
    defer hits.deinit(a);
    for ([_][]const u8{ "a.h", "b.h" }) |rel| try checkHwTrigCalls(a, rel, "float f() { return metal::sin(1.0f); }\n", cfg, &hits);
    try std.testing.expectEqualSlices(usize, &.{ 1, 1 }, hits.hw_trig_allowlist);
    try std.testing.expectEqual(@as(?CheckError, error.ForbiddenHardwareTrigCall), hits.hw_trig_err);
}

test "kernel-groups-check (#1424): generated backends_dir passes and checked-in backends.tsv fails closed" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try seedValidFixtureTree(a, tmp.dir.handle);

    // Move checked-in llm/backends.tsv into a separate generated backends dir.
    const llm_tsv = try fsopen.readAlloc(a, tmp.dir.handle, "repo/packages/quickgroup-llm/backends.tsv", .{
        .source = .project,
        .max_bytes = 65536,
    });
    defer a.free(llm_tsv);
    try writeTmpFile(a, tmp.dir.handle, "gen_backends/llm.tsv", llm_tsv);
    try tmp.dir.deleteFile(std.testing.io, "repo/packages/quickgroup-llm/backends.tsv");

    var bd = try fsopen.openDir(a, tmp.dir.handle, "gen_backends", .{ .source = .project, .max_bytes = 0 });
    defer bd.close();

    var cfg = FIXTURE_ALLOWLIST;
    cfg.backends_dir_fd = bd.fd;
    try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, cfg);

    // Re-introducing a checked-in backends.tsv must fail closed when backends_dir_fd is active.
    try writeTmpFile(a, tmp.dir.handle, "repo/packages/quickgroup-llm/backends.tsv", llm_tsv);
    try std.testing.expectError(
        error.ExtraBackendsTsvRow,
        runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, cfg),
    );
}

test "kernel-groups-check (#1708): R4 ignores Zig-only internal packages without quickpack.yaml" {
    const a = std.testing.allocator;
    var imap: pkg_deps.ImportMap = .{};
    defer imap.deinit(a);
    try imap.entries.put(a, try a.dupe(u8, "qsyaml"), .{ .single_dir = try a.dupe(u8, "packages/qsyaml") });
    try imap.entries.put(a, try a.dupe(u8, "quickformats"), .{ .single_dir = try a.dupe(u8, "packages/quickformats") });

    var tpm: std.StringHashMapUnmanaged(void) = .empty;
    defer tpm.deinit(a);
    try tpm.put(a, "packages/quickformats", {});

    const cfg: AllowlistConfig = .{
        .import_map = &imap,
        .top_pkg_manifests = &tpm,
        .quiet = true,
    };
    const r_qsyaml = resolveZigImportPackage(&.{}, &.{}, "common", "qsyaml", cfg, null);
    try std.testing.expect(r_qsyaml == .ignore);
    const r_qf = resolveZigImportPackage(&.{}, &.{}, "common", "quickformats", cfg, null);
    try std.testing.expectEqualStrings("quickformats", r_qf.package);

    // A package without a module of its own name, as a build.zig imports it.
    try tpm.put(a, "packages/qs_nonfinite", {});
    const r_nf = resolveZigImportPackage(&.{}, &.{}, "common", "qs_nonfinite", cfg, null);
    try std.testing.expectEqualStrings("qs_nonfinite", r_nf.package);
    try std.testing.expect(resolveZigImportPackage(&.{}, &.{}, "common", "qs_nonfinit", cfg, null) == .unknown);

    // The folder has `-` where the name in build.zig.zon has `_`. The core needs no entry in a manifest.
    try tpm.put(a, "packages/quickgroup-catalog", {});
    const r_catalog = resolveZigImportPackage(&.{}, &.{}, "ops", "quickgroup_catalog", cfg, null);
    try std.testing.expectEqualStrings("quickgroup-catalog", r_catalog.package);
    try std.testing.expect(resolveZigImportPackage(&.{}, &.{}, "ops", "quickgroup-catalog", cfg, null) == .unknown);
    try tpm.put(a, pkg_deps.CORE, {});
    try std.testing.expect(resolveZigImportPackage(&.{}, &.{}, "ops", "quicksilver_core", cfg, null) == .ignore);
}

test "kernel-groups-check: R7 refuses raw disk packages/quickgroup-common/include/qs_kernel.h reads" {
    const a = std.testing.allocator;

    // 1. Rogue script reading raw `packages/quickgroup-common/include/qs_kernel.h` fails closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/scripts/rogue_aot.sh", "cat packages/quickgroup-common/include/qs_kernel.h\n");
        try std.testing.expectError(
            error.ForbiddenRawQsKernelHeaderRead,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 2. Rogue script doing `cp -R ... common/include` fails closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(a, tmp.dir.handle, "repo/scripts/rogue_cp.sh", "cp -R \"$ROOT/packages/quickgroup-common/include\" \"$DST\"\n");
        try std.testing.expectError(
            error.ForbiddenRawQsKernelHeaderRead,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 3. A second raw `include/qs_kernel.h` reference in the build.zig of quickgroup-common fails closed,
    //    while the one splice and a comment pass.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-common/build.zig",
            \\// comment mentioning include/qs_kernel.h
            \\const raw = @embedFile("include/qs_kernel.h");
            \\
        );
        try runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST);

        try writeTmpFile(
            a,
            tmp.dir.handle,
            "repo/packages/quickgroup-common/build.zig",
            \\const raw = @embedFile("include/qs_kernel.h");
            \\const extra = b.path("include/qs_kernel.h");
            \\
        );
        try std.testing.expectError(
            error.ForbiddenRawQsKernelHeaderRead,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }

    // 4. The root build.zig and a rogue Zig file of the core or in a package that no list names must not read it either.
    for ([_][]const u8{
        "repo/build.zig",
        "repo/packages/quicksilver-core/rogue_reader.zig",
        "repo/packages/unlisted/src/rogue_reader.zig",
    }) |rogue_path| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedValidFixtureTree(a, tmp.dir.handle);
        try writeTmpFile(
            a,
            tmp.dir.handle,
            rogue_path,
            "const bad = @embedFile(\"../packages/quickgroup-common/include/qs_kernel.h\");\n",
        );
        try std.testing.expectError(
            error.ForbiddenRawQsKernelHeaderRead,
            runFixtureCheck(a, tmp.dir.handle, &FIXTURE_GROUPS, &FIXTURE_METAL_UNITS, FIXTURE_ALLOWLIST),
        );
    }
}
