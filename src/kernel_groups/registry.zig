// SPDX-License-Identifier: Apache-2.0
//! `quicksilver.kernel_groups` — Unified Kernel Group Override Registry & Load-Time DispatchTable (#221, #223).
//!
//! Single-threaded load phase -> `resolve()` seals the registry -> immutable read-only `DispatchTable`.
//! Built-in kernel groups, #223 fused template instantiations, and third-party plugins loaded through
//! `PluginRegistry` (`qs_plugin_init` / `QS_OP_FLAG_ALLOW_OVERRIDE`) all register into this one
//! registry and compete in one deterministic ranking.
//!
//! Core invariants:
//! 1. Keyed by `(op_id, contract_version, backend, device_match)`.
//! 2. Subsumption-based specificity ranking (literal char counts + tiered predicates; `chip="*"`
//!    never beats `{vendor, gpu_family}` and feature counts never beat exact family).
//! 3. Unknown host `wave_size` (`null`) never matches a wave-specific variant.
//! 4. Selection happens **once at load time** into a read-only integer-indexed `DispatchTable`
//!    (zero locks, hashing, allocations, or `getenv` on the token hot path).
//! 5. All descriptor strings are deep-copied into registry-owned arena memory; registry seals on
//!    `resolve()`; `active_tables` refcount pins loaded plugins until every `DispatchTable` deinits.
//! 6. Fused `replaces` steps, contract majors, `elided_fp32` vs `.precise`, `math_mode` preflight,
//!    resource spill/occupancy gates (#223), and ambiguous ties are all checked and fail loudly.

const std = @import("std");
const types = @import("../types.zig");
const hal = @import("../backend/backend.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const BackendKind = hal.BackendKind;

pub const PRIORITY_GENERIC: i32 = 0;
pub const PRIORITY_TUNED: i32 = 100;
pub const PRIORITY_FUSED_OVERRIDE: i32 = 500;

pub const ContractVersion = struct {
    major: u16 = 1,
    minor: u16 = 0,
};

pub const MathModeMask = packed struct(u8) {
    fast: bool = false,
    precise: bool = false,
    relaxed: bool = false,
    _pad: u5 = 0,

    pub fn supports(self: MathModeMask, mode: types.MathMode) bool {
        return switch (mode) {
            .fast => self.fast,
            .precise => self.precise,
            .relaxed => self.relaxed,
        };
    }

    pub fn isEmpty(self: MathModeMask) bool {
        return @as(u8, @bitCast(self)) == 0;
    }
};

pub const IntermediateRounding = enum(u8) {
    preserved_exact = 0,
    elided_fp32 = 1,
};

pub const FusedStepRef = struct {
    op_id: []const u8,
    contract_major: u16 = 1,
};

/// Declares which composed sequence of atomic ops a fused kernel or family+format library replaces.
pub const FusedPatternSpec = struct {
    steps: []const FusedStepRef,
    intermediate_rounding: IntermediateRounding = .preserved_exact,
};

/// Static resource profile reported per compiled variant / fused instantiation (#223).
pub const ResourceProfile = struct {
    registers_per_thread: u16 = 0,
    spill_bytes: u32 = 0,
    occupancy_pct: u8 = 100,
};

/// Hard selection veto gate (#223): candidates that spill or drop occupancy below floor are skipped.
pub const ResourceGate = struct {
    max_spill_bytes: u32 = 0,
    min_occupancy_pct: u8 = 0,

    pub fn allows(self: ResourceGate, prof: ResourceProfile) bool {
        return prof.spill_bytes <= self.max_spill_bytes and prof.occupancy_pct >= self.min_occupancy_pct;
    }
};

/// Probed host hardware identity supplied once at load time (aligned with `quickdevice` #23).
/// Unknown `wave_size` MUST stay `null` (never silently defaulted to 32).
pub const DeviceTarget = struct {
    backend: BackendKind,
    vendor: []const u8 = "",
    chip: []const u8 = "",
    gpu_family: []const u8 = "",
    wave_size: ?u32 = null,
    shared_mem_kb: u32 = 0,
    features: []const []const u8 = &.{},
    recipe_name: ?[]const u8 = null,

    pub fn hasFeature(self: DeviceTarget, feat: []const u8) bool {
        for (self.features) |f| {
            if (std.ascii.eqlIgnoreCase(f, feat)) return true;
        }
        return false;
    }

    pub fn fromDeviceInfo(
        info: *const hal.DeviceInfo,
        vendor: []const u8,
        gpu_family: []const u8,
        features: []const []const u8,
        recipe_name: ?[]const u8,
    ) DeviceTarget {
        return .{
            .backend = info.backend,
            .vendor = vendor,
            .chip = info.name(),
            .gpu_family = gpu_family,
            .wave_size = if (info.warp_size > 0) info.warp_size else null,
            .shared_mem_kb = info.shared_mem_per_block_bytes / 1024,
            .features = features,
            .recipe_name = recipe_name,
        };
    }
};

/// Case-insensitive glob matcher (`*` matches any sequence, `?` matches any single char).
pub fn globMatchIgnoreCase(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and
            (pattern[pi] == '?' or std.ascii.toLower(pattern[pi]) == std.ascii.toLower(text[ti])))
        {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            pi += 1;
            star_ti = ti;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') pi += 1;
    return pi == pattern.len;
}

fn hasGlobWildcard(pattern: []const u8) bool {
    return std.mem.indexOfAny(u8, pattern, "*?") != null;
}

fn literalCharCount(pattern: []const u8) u16 {
    var n: u16 = 0;
    for (pattern) |c| {
        if (c != '*' and c != '?') n +|= 1;
    }
    return n;
}

/// Structured, non-additive specificity tuple:
/// Tier 1: chip (exact > more literal chars > wildcard-only/null)
/// Tier 2: gpu_family (exact > more literal chars > wildcard-only/null)
/// Tier 3: vendor
/// Tier 4: wave_size, min_shared_mem_kb, required_features count
pub const Specificity = struct {
    chip_exact: u1 = 0,
    chip_literals: u16 = 0,
    family_exact: u1 = 0,
    family_literals: u16 = 0,
    has_vendor: u1 = 0,
    has_wave: u1 = 0,
    min_shared_mem_kb: u32 = 0,
    feature_count: u16 = 0,

    pub fn cmp(a: Specificity, b: Specificity) std.math.Order {
        if (a.chip_exact != b.chip_exact) return std.math.order(a.chip_exact, b.chip_exact);
        if (a.chip_literals != b.chip_literals) return std.math.order(a.chip_literals, b.chip_literals);
        if (a.family_exact != b.family_exact) return std.math.order(a.family_exact, b.family_exact);
        if (a.family_literals != b.family_literals) return std.math.order(a.family_literals, b.family_literals);
        if (a.has_vendor != b.has_vendor) return std.math.order(a.has_vendor, b.has_vendor);
        if (a.has_wave != b.has_wave) return std.math.order(a.has_wave, b.has_wave);
        if (a.min_shared_mem_kb != b.min_shared_mem_kb) return std.math.order(a.min_shared_mem_kb, b.min_shared_mem_kb);
        return std.math.order(a.feature_count, b.feature_count);
    }
};

fn patternRefines(more_specific: ?[]const u8, less_specific: ?[]const u8) bool {
    const b = less_specific orelse return true;
    if (literalCharCount(b) == 0) return true; // "*" imposes no constraint
    const a = more_specific orelse return false;
    if (literalCharCount(a) == 0) return false;
    if (!hasGlobWildcard(a)) return globMatchIgnoreCase(b, a);
    if (!hasGlobWildcard(b)) return false;
    return globMatchIgnoreCase(b, a) and literalCharCount(a) >= literalCharCount(b);
}

fn featureListContains(list: []const []const u8, feat: []const u8) bool {
    for (list) |f| {
        if (std.ascii.eqlIgnoreCase(f, feat)) return true;
    }
    return false;
}

/// Per-variant device predicate (aligned with `quickdevice` #23 `TargetSpec`).
pub const DeviceMatch = struct {
    vendor: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    gpu_family: ?[]const u8 = null,
    wave_size: ?u32 = null,
    min_shared_mem_kb: ?u32 = null,
    required_features: []const []const u8 = &.{},

    /// Returns `Specificity` if `target` satisfies all predicates, else `null`.
    /// Unknown `target.wave_size == null` NEVER matches a wave-specific predicate.
    pub fn evaluate(self: DeviceMatch, target: DeviceTarget) ?Specificity {
        var spec: Specificity = .{};
        if (self.vendor) |v| {
            if (v.len > 0) {
                if (!std.ascii.eqlIgnoreCase(v, target.vendor)) return null;
                spec.has_vendor = 1;
            }
        }
        if (self.chip) |pat| {
            if (target.chip.len == 0 or !globMatchIgnoreCase(pat, target.chip)) return null;
            const lits = literalCharCount(pat);
            if (lits > 0) {
                spec.chip_exact = if (hasGlobWildcard(pat)) 0 else 1;
                spec.chip_literals = lits;
            }
        }
        if (self.gpu_family) |pat| {
            if (target.gpu_family.len == 0 or !globMatchIgnoreCase(pat, target.gpu_family)) return null;
            const lits = literalCharCount(pat);
            if (lits > 0) {
                spec.family_exact = if (hasGlobWildcard(pat)) 0 else 1;
                spec.family_literals = lits;
            }
        }
        if (self.wave_size) |w| {
            const actual_wave = target.wave_size orelse return null;
            if (actual_wave != w) return null;
            spec.has_wave = 1;
        }
        if (self.min_shared_mem_kb) |min_kb| {
            if (target.shared_mem_kb < min_kb) return null;
            spec.min_shared_mem_kb = min_kb;
        }
        for (self.required_features) |feat| {
            if (!target.hasFeature(feat)) return null;
        }
        spec.feature_count = @intCast(self.required_features.len);
        return spec;
    }

    /// True if every host matching `self` also matches `other` (logical subsumption).
    pub fn refines(self: DeviceMatch, other: DeviceMatch) bool {
        if (other.vendor) |ov| {
            if (ov.len > 0) {
                const sv = self.vendor orelse return false;
                if (!std.ascii.eqlIgnoreCase(sv, ov)) return false;
            }
        }
        if (!patternRefines(self.chip, other.chip)) return false;
        if (!patternRefines(self.gpu_family, other.gpu_family)) return false;
        if (other.wave_size) |ow| {
            if (self.wave_size == null or self.wave_size.? != ow) return false;
        }
        if (other.min_shared_mem_kb) |om| {
            if (self.min_shared_mem_kb == null or self.min_shared_mem_kb.? < om) return false;
        }
        for (other.required_features) |of| {
            if (!featureListContains(self.required_features, of)) return false;
        }
        return true;
    }

    pub fn compareSpecificity(a: DeviceMatch, spec_a: Specificity, b: DeviceMatch, spec_b: Specificity) std.math.Order {
        const a_ref_b = a.refines(b);
        const b_ref_a = b.refines(a);
        if (a_ref_b and !b_ref_a) return .gt;
        if (b_ref_a and !a_ref_b) return .lt;
        return Specificity.cmp(spec_a, spec_b);
    }
};

/// Shape-bucketed launch width table parsed once at load time (generalizing `cuda/tuning.zig`).
pub const LaunchBucket = struct {
    max_width: u32,
    threads: u32,
};

pub const LaunchTable = struct {
    buckets: [8]LaunchBucket = undefined,
    len: usize = 0,

    pub fn parse(formula: []const u8, wave_size: u32, max_threads: u32) Error!LaunchTable {
        if (wave_size == 0 or max_threads < wave_size) return Error.InvalidShape;
        var table: LaunchTable = .{};
        var parts = std.mem.splitScalar(u8, formula, ',');
        var prev_limit: u32 = 0;
        var saw_max = false;
        while (parts.next()) |raw| {
            if (saw_max or table.len >= table.buckets.len) return Error.InvalidShape;
            const part = std.mem.trim(u8, raw, " \t");
            const colon = std.mem.indexOfScalar(u8, part, ':') orelse return Error.InvalidShape;
            const key = part[0..colon];
            saw_max = std.mem.eql(u8, key, "max");
            const limit: u32 = if (saw_max)
                std.math.maxInt(u32)
            else
                std.fmt.parseInt(u32, key, 10) catch return Error.InvalidShape;
            if (limit <= prev_limit) return Error.InvalidShape;
            prev_limit = limit;
            const threads = std.fmt.parseInt(u32, part[colon + 1 ..], 10) catch return Error.InvalidShape;
            if (threads < wave_size or threads > max_threads or threads % wave_size != 0) {
                return Error.InvalidShape;
            }
            table.buckets[table.len] = .{ .max_width = limit, .threads = threads };
            table.len += 1;
        }
        if (!saw_max or table.len == 0) return Error.InvalidShape;
        return table;
    }

    pub fn threadsForWidth(self: LaunchTable, width: u32) u32 {
        for (self.buckets[0..self.len]) |b| {
            if (width <= b.max_width) return b.threads;
        }
        return self.buckets[self.len - 1].threads;
    }
};

/// Optional #229 SlotDecl/HookDecl legality callback invoked at resolve/recording time.
pub const FusionLegalityFn = *const fn (req_math_mode: types.MathMode) bool;

/// Registration descriptor for a kernel group variant, fused override, or plugin op.
pub const ImplDescriptor = struct {
    op_id: []const u8,
    contract: ContractVersion = .{},
    backend: BackendKind,
    variant_id: []const u8,
    source_group: []const u8,
    device_match: DeviceMatch = .{},
    priority: i32 = PRIORITY_GENERIC,
    replaces: ?FusedPatternSpec = null,
    fusion_legality_fn: ?FusionLegalityFn = null,
    resources: ResourceProfile = .{},
    launch_table: ?LaunchTable = null,
    /// Fail-closed for `invoke`-only entries: must explicitly declare supported math modes.
    /// For `bundle`-backed entries, `bundle.math_mode` is also verified against `OpRequirement.math_mode`.
    supported_math_modes: MathModeMask = .{},
    bundle: ?hal.KernelBundle = null,
    invoke: ?*const anyopaque = null,
    userdata: ?*anyopaque = null,
    /// Owning `dlopen` handle when registered via `PluginRegistry.loadPlugin` (null for built-ins).
    owner_handle: ?*anyopaque = null,
};

/// Recipe-level explicit group or variant pin (`recipes/*.yaml`, #23).
pub const RecipeOverride = struct {
    op_id: []const u8,
    pinned_group: ?[]const u8 = null,
    pinned_variant: ?[]const u8 = null,

    pub fn matchesImpl(self: RecipeOverride, impl: ImplDescriptor) bool {
        if (!std.mem.eql(u8, self.op_id, impl.op_id)) return false;
        if (self.pinned_group) |g| {
            if (!std.mem.eql(u8, g, impl.source_group)) return false;
        }
        if (self.pinned_variant) |v| {
            if (!std.mem.eql(u8, v, impl.variant_id)) return false;
        }
        return self.pinned_group != null or self.pinned_variant != null;
    }
};

pub const OpRequirement = struct {
    op_id: []const u8,
    contract: ContractVersion = .{},
    math_mode: types.MathMode = .precise,
    required: bool = true,
    resource_gate: ResourceGate = .{},
};

pub const OpHandle = u32;

pub const ResolvedEntry = struct {
    handle: OpHandle,
    impl: ImplDescriptor,
    specificity: Specificity,
    recipe_pinned: bool,
    /// Non-null when this entry won over a lower-ranked same-op implementation.
    overridden_group: ?[]const u8 = null,
    overridden_variant: ?[]const u8 = null,
    /// Non-null on an atomic entry when an active fused entry in this table replaces it.
    replaced_by: ?OpHandle = null,
};

pub const ResolveFailureKind = enum(u8) {
    missing_backend_impl,
    contract_major_mismatch,
    contract_minor_unsatisfied,
    math_mode_mismatch,
    all_candidates_vetoed_by_resources,
    ambiguous_tie,
    preflight_failed,
    fused_replaces_mismatch,
    fused_rounding_incompatible,
    fusion_declaration_mismatch,
};

pub const ResolveDiagnostic = struct {
    kind: ResolveFailureKind,
    op_id: []const u8,
    contract: ContractVersion,
    backend: BackendKind,
    gpu_family: []const u8,
    vetoed_count: u32 = 0,
    first_group: []const u8 = "",
    first_variant: []const u8 = "",
    second_group: []const u8 = "",
    second_variant: []const u8 = "",
};

const CandidateRank = struct {
    recipe_pin: u1,
    match: DeviceMatch,
    spec: Specificity,
    priority: i32,
    minor: u16,

    fn cmp(a: CandidateRank, b: CandidateRank) std.math.Order {
        if (a.recipe_pin != b.recipe_pin) return std.math.order(a.recipe_pin, b.recipe_pin);
        if (a.priority != b.priority) return std.math.order(a.priority, b.priority);
        const sc = DeviceMatch.compareSpecificity(a.match, a.spec, b.match, b.spec);
        if (sc != .eq) return sc;
        return std.math.order(a.minor, b.minor);
    }
};

/// Immutable, read-only, integer-indexed dispatch table resolved once at load time.
/// Hot-path lookups (`get(handle)`) perform a single array index with zero locks or allocations.
/// Holds an active table pin on its owning `KernelRegistry` until `deinit()`.
pub const DispatchTable = struct {
    allocator: Allocator,
    owner: *KernelRegistry,
    target: DeviceTarget,
    entries: []const ?ResolvedEntry,

    pub fn deinit(self: *DispatchTable) void {
        if (self.entries.len > 0) {
            self.allocator.free(@constCast(self.entries));
            self.entries = &.{};
        }
        _ = self.owner.active_tables.fetchSub(1, .acq_rel);
    }

    pub inline fn get(self: *const DispatchTable, handle: OpHandle) ?*const ResolvedEntry {
        if (handle >= self.entries.len) return null;
        return if (self.entries[handle]) |*e| e else null;
    }

    pub fn formatStartupLog(self: *const DispatchTable, writer: *std.Io.Writer) !void {
        try writer.print(
            "[qs.kernels] device={s} family={s} backend={s} recipe={s}\n",
            .{
                if (self.target.chip.len > 0) self.target.chip else "unknown",
                if (self.target.gpu_family.len > 0) self.target.gpu_family else "unknown",
                self.target.backend.endpointName(),
                self.target.recipe_name orelse "default",
            },
        );
        for (self.entries) |maybe_entry| {
            const entry = maybe_entry orelse continue;
            const impl = entry.impl;
            try writer.print(
                "[qs.kernels]   [{d}] {s}@{d}.{d} -> {s} variant={s}{s}",
                .{
                    entry.handle,
                    impl.op_id,
                    impl.contract.major,
                    impl.contract.minor,
                    impl.source_group,
                    impl.variant_id,
                    if (entry.recipe_pinned) " [recipe-pin]" else "",
                },
            );
            if (entry.overridden_group) |og| {
                try writer.print(" (overrides same-op {s}/{s})", .{ og, entry.overridden_variant orelse "" });
            }
            if (impl.replaces) |rep| {
                try writer.writeAll(" (overrides [");
                for (rep.steps, 0..) |step, i| {
                    if (i > 0) try writer.writeAll(", ");
                    try writer.print("{s}@{d}", .{ step.op_id, step.contract_major });
                }
                try writer.writeAll("])");
            }
            if (entry.replaced_by) |fh| {
                try writer.print(" [replaced by #{d}]", .{fh});
            }
            try writer.writeByte('\n');
        }
    }
};

fn preflightBundle(bundle: hal.KernelBundle, kind: BackendKind, req_math_mode: types.MathMode) Error!void {
    if (bundle.math_mode != req_math_mode) return Error.PipelineCompileFailed;
    const art = bundle.sourceFor(kind) orelse return Error.UnsupportedOperation;
    if (art.src.len == 0) return Error.PipelineCompileFailed;
}

/// Single-threaded load-phase registry. Calls to `resolve()` seal the registry against
/// subsequent registrations and increment `active_tables` to pin plugin lifetime.
pub const KernelRegistry = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    impls: std.ArrayListUnmanaged(ImplDescriptor) = .empty,
    sealed: bool = false,
    active_tables: std.atomic.Value(usize) = .init(0),

    pub fn init(allocator: Allocator) KernelRegistry {
        return .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
    }

    pub fn deinit(self: *KernelRegistry) void {
        self.impls.deinit(self.allocator);
        self.arena.deinit();
    }

    pub fn count(self: *const KernelRegistry) usize {
        return self.impls.items.len;
    }

    pub fn isSealed(self: *const KernelRegistry) bool {
        return self.sealed;
    }

    pub fn seal(self: *KernelRegistry) void {
        self.sealed = true;
    }

    pub fn hasLiveTables(self: *const KernelRegistry) bool {
        return self.active_tables.load(.acquire) > 0;
    }

    fn dupeDescriptor(self: *KernelRegistry, desc: ImplDescriptor) Error!ImplDescriptor {
        const aa = self.arena.allocator();
        var copy = desc;
        copy.op_id = aa.dupe(u8, desc.op_id) catch return Error.OutOfMemory;
        copy.variant_id = aa.dupe(u8, desc.variant_id) catch return Error.OutOfMemory;
        copy.source_group = aa.dupe(u8, desc.source_group) catch return Error.OutOfMemory;

        if (desc.device_match.vendor) |v| copy.device_match.vendor = aa.dupe(u8, v) catch return Error.OutOfMemory;
        if (desc.device_match.chip) |c| copy.device_match.chip = aa.dupe(u8, c) catch return Error.OutOfMemory;
        if (desc.device_match.gpu_family) |f| copy.device_match.gpu_family = aa.dupe(u8, f) catch return Error.OutOfMemory;
        if (desc.device_match.required_features.len > 0) {
            const feats = aa.alloc([]const u8, desc.device_match.required_features.len) catch return Error.OutOfMemory;
            for (desc.device_match.required_features, 0..) |f, i| {
                feats[i] = aa.dupe(u8, f) catch return Error.OutOfMemory;
            }
            copy.device_match.required_features = feats;
        }
        if (desc.replaces) |rep| {
            const steps = aa.alloc(FusedStepRef, rep.steps.len) catch return Error.OutOfMemory;
            for (rep.steps, 0..) |st, i| {
                steps[i] = .{
                    .op_id = aa.dupe(u8, st.op_id) catch return Error.OutOfMemory,
                    .contract_major = st.contract_major,
                };
            }
            copy.replaces = .{
                .steps = steps,
                .intermediate_rounding = rep.intermediate_rounding,
            };
        }
        if (desc.bundle) |b| {
            var bcopy = b;
            bcopy.fn_name_z = aa.dupeSentinel(u8, b.fn_name_z, 0) catch return Error.OutOfMemory;
            if (b.msl_source) |s| bcopy.msl_source = aa.dupe(u8, s) catch return Error.OutOfMemory;
            if (b.cuda_source) |s| bcopy.cuda_source = aa.dupe(u8, s) catch return Error.OutOfMemory;
            if (b.hip_source) |s| bcopy.hip_source = aa.dupe(u8, s) catch return Error.OutOfMemory;
            if (b.hsaco_binary) |s| bcopy.hsaco_binary = aa.dupe(u8, s) catch return Error.OutOfMemory;
            copy.bundle = bcopy;
        }
        return copy;
    }

    /// Register an implementation descriptor (deep-copied into registry-owned storage).
    /// Fails if the registry is sealed, if required fields/payload/replaces steps are invalid,
    /// or if `(op_id, contract.major, backend, source_group, variant_id)` is already registered.
    pub fn register(self: *KernelRegistry, desc: ImplDescriptor) Error!void {
        if (self.sealed) return Error.UnsupportedOperation;
        if (desc.op_id.len == 0 or desc.variant_id.len == 0 or desc.source_group.len == 0) {
            return Error.InvalidShape;
        }
        if (desc.bundle == null and desc.invoke == null) {
            return Error.InvalidShape;
        }
        if (desc.replaces) |rep| {
            if (rep.steps.len == 0) return Error.InvalidShape;
            for (rep.steps) |st| {
                if (st.op_id.len == 0) return Error.InvalidShape;
            }
        }
        for (self.impls.items) |existing| {
            if (existing.backend == desc.backend and
                existing.contract.major == desc.contract.major and
                std.mem.eql(u8, existing.op_id, desc.op_id) and
                std.mem.eql(u8, existing.source_group, desc.source_group) and
                std.mem.eql(u8, existing.variant_id, desc.variant_id))
            {
                return Error.UnsupportedOperation;
            }
        }
        const owned = try self.dupeDescriptor(desc);
        self.impls.append(self.allocator, owned) catch return Error.OutOfMemory;
    }

    /// Replace or insert an implementation descriptor with the same key (used by `PluginRegistry`
    /// when a plugin registers with `QS_OP_FLAG_ALLOW_OVERRIDE` during the load phase).
    pub fn registerOrReplace(self: *KernelRegistry, desc: ImplDescriptor) Error!void {
        if (self.sealed) return Error.UnsupportedOperation;
        for (self.impls.items, 0..) |existing, i| {
            if (existing.backend == desc.backend and
                existing.contract.major == desc.contract.major and
                std.mem.eql(u8, existing.op_id, desc.op_id) and
                std.mem.eql(u8, existing.source_group, desc.source_group) and
                std.mem.eql(u8, existing.variant_id, desc.variant_id))
            {
                self.impls.items[i] = try self.dupeDescriptor(desc);
                return;
            }
        }
        try self.register(desc);
    }

    /// Remove descriptors by `op_id` and `source_group` during unsealed load phase.
    /// Refuses removal if sealed or any `DispatchTable` is live.
    pub fn removeByGroup(self: *KernelRegistry, op_id: []const u8, source_group: []const u8) Error!void {
        if (self.sealed or self.hasLiveTables()) return Error.UnsupportedOperation;
        var i: usize = 0;
        while (i < self.impls.items.len) {
            const it = self.impls.items[i];
            if (std.mem.eql(u8, it.op_id, op_id) and std.mem.eql(u8, it.source_group, source_group)) {
                _ = self.impls.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Remove descriptors tagged with `owner_handle` (rollback on failed `loadPlugin`).
    pub fn removeOwnedBy(self: *KernelRegistry, owner_handle: *anyopaque) Error!void {
        if (self.hasLiveTables()) return Error.UnsupportedOperation;
        var i: usize = 0;
        while (i < self.impls.items.len) {
            if (self.impls.items[i].owner_handle == owner_handle) {
                _ = self.impls.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    fn implSupportsMathMode(impl: ImplDescriptor, mode: types.MathMode) bool {
        if (impl.bundle) |b| {
            if (b.math_mode != mode) return false;
            if (!impl.supported_math_modes.isEmpty() and !impl.supported_math_modes.supports(mode)) return false;
            return true;
        }
        // `invoke`-only entries MUST explicitly declare supported math modes (fail-closed).
        return impl.supported_math_modes.supports(mode);
    }

    fn hasRegisteredAtomic(self: *const KernelRegistry, op_id: []const u8, major: u16, backend: BackendKind) bool {
        for (self.impls.items) |impl| {
            if (impl.backend == backend and impl.contract.major == major and std.mem.eql(u8, impl.op_id, op_id)) {
                return true;
            }
        }
        return false;
    }

    /// Resolve all required operations once at load time into a read-only `DispatchTable`.
    /// Seals this registry on success and pins `active_tables` until `DispatchTable.deinit()`.
    pub fn resolve(
        self: *KernelRegistry,
        allocator: Allocator,
        target: DeviceTarget,
        recipe_overrides: []const RecipeOverride,
        requirements: []const OpRequirement,
        out_diag: ?*ResolveDiagnostic,
    ) Error!DispatchTable {
        const entries = allocator.alloc(?ResolvedEntry, requirements.len) catch return Error.OutOfMemory;
        errdefer allocator.free(entries);
        @memset(entries, null);

        for (requirements, 0..) |req, idx| {
            var best_idx: ?usize = null;
            var best_rank: CandidateRank = undefined;
            var runner_up_idx: ?usize = null;
            var tied_idx: ?usize = null;

            var vetoed_count: u32 = 0;
            var saw_major_mismatch = false;
            var saw_minor_unsatisfied = false;
            var saw_math_mode_mismatch = false;

            for (self.impls.items, 0..) |impl, i| {
                if (impl.backend != target.backend) continue;
                if (!std.mem.eql(u8, impl.op_id, req.op_id)) continue;

                const spec = impl.device_match.evaluate(target) orelse continue;

                if (impl.contract.major != req.contract.major) {
                    saw_major_mismatch = true;
                    continue;
                }
                if (impl.contract.minor < req.contract.minor) {
                    saw_minor_unsatisfied = true;
                    continue;
                }
                if (!implSupportsMathMode(impl, req.math_mode)) {
                    saw_math_mode_mismatch = true;
                    continue;
                }
                if (!req.resource_gate.allows(impl.resources)) {
                    vetoed_count += 1;
                    continue;
                }

                var pinned: u1 = 0;
                for (recipe_overrides) |ov| {
                    if (ov.matchesImpl(impl)) {
                        pinned = 1;
                        break;
                    }
                }
                const rank: CandidateRank = .{
                    .recipe_pin = pinned,
                    .match = impl.device_match,
                    .spec = spec,
                    .priority = impl.priority,
                    .minor = impl.contract.minor,
                };

                if (best_idx == null) {
                    best_idx = i;
                    best_rank = rank;
                    tied_idx = null;
                } else {
                    switch (CandidateRank.cmp(rank, best_rank)) {
                        .gt => {
                            runner_up_idx = best_idx;
                            best_idx = i;
                            best_rank = rank;
                            tied_idx = null;
                        },
                        .eq => {
                            tied_idx = i;
                        },
                        .lt => {
                            if (runner_up_idx == null) runner_up_idx = i;
                        },
                    }
                }
            }

            if (tied_idx) |ti| {
                const a = self.impls.items[best_idx.?];
                const b = self.impls.items[ti];
                if (out_diag) |d| {
                    d.* = .{
                        .kind = .ambiguous_tie,
                        .op_id = req.op_id,
                        .contract = req.contract,
                        .backend = target.backend,
                        .gpu_family = target.gpu_family,
                        .first_group = a.source_group,
                        .first_variant = a.variant_id,
                        .second_group = b.source_group,
                        .second_variant = b.variant_id,
                    };
                }
                return Error.UnsupportedOperation;
            }

            const winner_i = best_idx orelse {
                if (!req.required) continue;
                const kind: ResolveFailureKind = if (vetoed_count > 0)
                    .all_candidates_vetoed_by_resources
                else if (saw_math_mode_mismatch)
                    .math_mode_mismatch
                else if (saw_minor_unsatisfied)
                    .contract_minor_unsatisfied
                else if (saw_major_mismatch)
                    .contract_major_mismatch
                else
                    .missing_backend_impl;
                if (out_diag) |d| {
                    d.* = .{
                        .kind = kind,
                        .op_id = req.op_id,
                        .contract = req.contract,
                        .backend = target.backend,
                        .gpu_family = target.gpu_family,
                        .vetoed_count = vetoed_count,
                    };
                }
                return if (kind == .math_mode_mismatch) Error.PipelineCompileFailed else Error.UnsupportedOperation;
            };

            const winner = self.impls.items[winner_i];

            // Preflight bundle artifact & math_mode.
            if (winner.bundle) |bundle| {
                preflightBundle(bundle, target.backend, req.math_mode) catch |err| {
                    if (out_diag) |d| {
                        d.* = .{
                            .kind = .preflight_failed,
                            .op_id = req.op_id,
                            .contract = req.contract,
                            .backend = target.backend,
                            .gpu_family = target.gpu_family,
                            .first_group = winner.source_group,
                            .first_variant = winner.variant_id,
                        };
                    }
                    return err;
                };
            }

            // Link #229 SlotDecl/HookDecl legality check if provided.
            if (winner.fusion_legality_fn) |legality_fn| {
                if (!legality_fn(req.math_mode)) {
                    if (out_diag) |d| {
                        d.* = .{
                            .kind = .fusion_declaration_mismatch,
                            .op_id = req.op_id,
                            .contract = req.contract,
                            .backend = target.backend,
                            .gpu_family = target.gpu_family,
                            .first_group = winner.source_group,
                            .first_variant = winner.variant_id,
                        };
                    }
                    return Error.UnsupportedOperation;
                }
            }

            // Validate fused `replaces` rounding vs math_mode and step contract majors.
            if (winner.replaces) |rep| {
                if (req.math_mode == .precise and rep.intermediate_rounding == .elided_fp32) {
                    if (out_diag) |d| {
                        d.* = .{
                            .kind = .fused_rounding_incompatible,
                            .op_id = req.op_id,
                            .contract = req.contract,
                            .backend = target.backend,
                            .gpu_family = target.gpu_family,
                            .first_group = winner.source_group,
                            .first_variant = winner.variant_id,
                        };
                    }
                    return Error.PipelineCompileFailed;
                }
                for (rep.steps) |step| {
                    var matched_req = false;
                    var saw_req_wrong_major = false;
                    for (requirements) |other_req| {
                        if (std.mem.eql(u8, other_req.op_id, step.op_id)) {
                            if (other_req.contract.major == step.contract_major) {
                                matched_req = true;
                            } else {
                                saw_req_wrong_major = true;
                            }
                        }
                    }
                    if (saw_req_wrong_major or (!matched_req and !self.hasRegisteredAtomic(step.op_id, step.contract_major, target.backend))) {
                        if (out_diag) |d| {
                            d.* = .{
                                .kind = .fused_replaces_mismatch,
                                .op_id = req.op_id,
                                .contract = req.contract,
                                .backend = target.backend,
                                .gpu_family = target.gpu_family,
                                .first_group = winner.source_group,
                                .first_variant = winner.variant_id,
                                .second_group = step.op_id,
                            };
                        }
                        return Error.UnsupportedOperation;
                    }
                }
            }

            entries[idx] = .{
                .handle = @intCast(idx),
                .impl = winner,
                .specificity = best_rank.spec,
                .recipe_pinned = best_rank.recipe_pin == 1,
                .overridden_group = if (runner_up_idx) |ri| self.impls.items[ri].source_group else null,
                .overridden_variant = if (runner_up_idx) |ri| self.impls.items[ri].variant_id else null,
            };
        }

        // Second pass: mark atomic entries superseded by an active fused entry in this table.
        for (entries) |maybe_fused| {
            const fused = maybe_fused orelse continue;
            const rep = fused.impl.replaces orelse continue;
            for (rep.steps) |step| {
                for (entries) |*maybe_atomic| {
                    if (maybe_atomic.*) |*atomic| {
                        if (atomic.handle != fused.handle and
                            atomic.impl.contract.major == step.contract_major and
                            std.mem.eql(u8, atomic.impl.op_id, step.op_id))
                        {
                            atomic.replaced_by = fused.handle;
                        }
                    }
                }
            }
        }

        self.sealed = true;
        _ = self.active_tables.fetchAdd(1, .acq_rel);
        return .{
            .allocator = allocator,
            .owner = self,
            .target = target,
            .entries = entries,
        };
    }
};
