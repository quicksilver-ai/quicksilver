// SPDX-License-Identifier: Apache-2.0
//! `quicksilver.kernel_groups` — Unified Kernel Group Override Registry & Load-Time DispatchTable (#221, #223).
//!
//! Single-threaded load phase -> `resolve()` seals the registry -> immutable read-only `DispatchTable`.
//! When the last live `DispatchTable` deinits, the registry unseals cleanly.
//! Built-in kernel groups, #223 fused template instantiations, and third-party plugins loaded through
//! `PluginRegistry` (`qs_plugin_init` / `registerOpWithMeta`) all register into this one registry
//! and compete in one deterministic, registration-order-invariant ranking.
//!
//! Core invariants:
//! 1. Keyed by `(op_id, contract_version, backend, device_match)`.
//! 2. Ranking order: `(recipe_pin, subsumption_specificity, priority, contract_minor)`.
//!    Incomparable device matches fall through to priority (never an arbitrary lexicographic tie-break).
//!    Unique Condorcet winner is required; exact ties or cycles fail loudly as `ambiguous_tie`.
//! 3. Replace-only-after-A/B (#223): when an incumbent exists for `(op_id, target)`, non-incumbent
//!    challengers cannot displace it without a recorded `.at_least_as_fast` `AbVerdict` with
//!    non-empty `evidence_ref` in the device recipe (or an explicit recipe pin for A/B testing).
//! 4. Unknown host `wave_size` (`null`) never matches a wave-specific variant.
//! 5. Math-mode mismatch on the winning candidate fails preflight loudly (never silently falls back).
//! 6. Hot-path lookups (`DispatchTable.get(handle)`) perform a single array index (zero locks/allocs/env).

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

pub const MathOrder = enum(u8) {
    fast_lossless = 0,
    mlx = 1,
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

pub const FactProvenance = enum(u8) {
    derived = 0,
    declared = 1,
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
/// VL-E1 (R18): `intermediate_rounding` has NO permissive default (`null` is refused), and
/// `rounding_provenance` defaults to `.declared` (refused in `.precise` mode unless `.derived`).
pub const FusedPatternSpec = struct {
    steps: []const FusedStepRef,
    intermediate_rounding: ?IntermediateRounding = null,
    rounding_provenance: FactProvenance = .declared,
};

/// Static resource profile reported per compiled variant / fused instantiation (#223, R15).
/// VL-E1 (R15): spill_bytes and occupancy_pct default to unknown (`null`) and `.declared`;
/// `ResourceGate.allows` vetoes any candidate without `.derived` compiler stats.
pub const ResourceProfile = struct {
    registers_per_thread: ?u16 = null,
    spill_bytes: ?u32 = null,
    occupancy_pct: ?u8 = null,
    provenance: FactProvenance = .declared,
};

/// Hard selection veto gate (#223, R15): vetoes unknown, non-derived, spilling, or low-occupancy candidates.
pub const ResourceGate = struct {
    max_spill_bytes: u32 = 0,
    min_occupancy_pct: u8 = 0,

    pub fn allows(self: ResourceGate, prof: ResourceProfile) bool {
        if (prof.provenance != .derived) return false;
        const spills = prof.spill_bytes orelse return false;
        const occ = prof.occupancy_pct orelse return false;
        return spills <= self.max_spill_bytes and occ >= self.min_occupancy_pct;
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

/// Descriptive specificity metadata exposed on `ResolvedEntry`.
/// Ranking itself uses pure logical subsumption (`DeviceMatch.compareSpecificity`).
pub const Specificity = struct {
    chip_exact: u1 = 0,
    chip_literals: u16 = 0,
    family_exact: u1 = 0,
    family_literals: u16 = 0,
    has_vendor: u1 = 0,
    has_wave: u1 = 0,
    min_shared_mem_kb: u32 = 0,
    feature_count: u16 = 0,
};

fn isUnconstrainedWildcard(pattern: []const u8) bool {
    if (pattern.len == 0) return false;
    for (pattern) |c| {
        if (c != '*') return false;
    }
    return true;
}

fn patternRefines(more_specific: ?[]const u8, less_specific: ?[]const u8) bool {
    const b = less_specific orelse return true;
    if (isUnconstrainedWildcard(b)) return true; // "*" imposes no constraint; "?" is NOT unconstrained!
    const a = more_specific orelse return false;
    if (isUnconstrainedWildcard(a)) return false;
    if (!hasGlobWildcard(a)) return globMatchIgnoreCase(b, a);
    if (!hasGlobWildcard(b)) return false;
    return globMatchIgnoreCase(b, a) and literalCharCount(a) >= literalCharCount(b) and a.len >= b.len;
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

    /// Pure logical subsumption comparison:
    /// - `.gt` if `a` strictly refines `b`
    /// - `.lt` if `b` strictly refines `a`
    /// - `.eq` if equivalent OR incomparable (falling through to priority/minor/ambiguous_tie)
    pub fn compareSpecificity(a: DeviceMatch, b: DeviceMatch) std.math.Order {
        const a_ref_b = a.refines(b);
        const b_ref_a = b.refines(a);
        if (a_ref_b and !b_ref_a) return .gt;
        if (b_ref_a and !a_ref_b) return .lt;
        return .eq;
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

/// Context passed to a `#229` SlotDecl/HookDecl/LoaderDecl fusion legality checker at resolve time.
pub const FusionCheckContext = struct {
    math_mode: types.MathMode,
    math_order: MathOrder,
    aligned_to_block: bool,
    target: DeviceTarget,
};

pub const FusionCheckResult = union(enum) {
    ok,
    rejected: []const u8,
};

/// Structured `#229` SlotDecl/HookDecl legality hook invoked at resolve/recording time.
pub const FusionLegalityFn = *const fn (ctx: FusionCheckContext) FusionCheckResult;

/// Paired A/B hardware qualification verdict status (#223 replace-only-after-A/B rule).
pub const AbVerdictStatus = enum(u8) {
    unverified = 0,
    slower = 1,
    at_least_as_fast = 2,
};

/// Recorded paired A/B benchmark verdict stored in device recipes (`recipes/*.yaml`) so every
/// incumbent displacement is code-reviewed alongside its hardware evidence reference.
/// Must name the exact incumbent it beat and a non-wildcard `device_class` (`"*"` is rejected).
pub const AbVerdict = struct {
    op_id: []const u8,
    /// Specific device class glob (e.g. `"apple10*"`, `"sm86*"`, `"gfx1201"`); `"*"` is rejected.
    device_class: []const u8,
    incumbent_group: []const u8,
    incumbent_variant: []const u8,
    candidate_group: []const u8,
    candidate_variant: []const u8,
    status: AbVerdictStatus = .unverified,
    /// Required non-empty reference to the paired A/B hardware qualification run.
    evidence_ref: []const u8 = "",

    pub fn provesWinFor(self: AbVerdict, impl: ImplDescriptor, incumbent: ImplDescriptor, target: DeviceTarget) bool {
        if (self.status != .at_least_as_fast) return false;
        if (self.evidence_ref.len == 0) return false;
        if (self.device_class.len == 0 or isUnconstrainedWildcard(self.device_class)) return false;
        if (!std.mem.eql(u8, self.op_id, impl.op_id)) return false;
        if (!std.mem.eql(u8, self.incumbent_group, incumbent.source_group)) return false;
        if (!std.mem.eql(u8, self.incumbent_variant, incumbent.variant_id)) return false;
        if (!std.mem.eql(u8, self.candidate_group, impl.source_group)) return false;
        if (!std.mem.eql(u8, self.candidate_variant, impl.variant_id)) return false;
        const family_match = target.gpu_family.len > 0 and globMatchIgnoreCase(self.device_class, target.gpu_family);
        const chip_match = target.chip.len > 0 and globMatchIgnoreCase(self.device_class, target.chip);
        return family_match or chip_match;
    }
};

/// Registration descriptor for a kernel group variant, fused override, or plugin op.
pub const ImplDescriptor = struct {
    op_id: []const u8,
    contract: ContractVersion = .{},
    backend: BackendKind,
    variant_id: []const u8,
    source_group: []const u8,
    device_match: DeviceMatch = .{},
    priority: i32 = PRIORITY_GENERIC,
    /// Fail-closed required declaration (`null` rejected at `register()`): true for an existing
    /// hand-tuned incumbent protected by #223's replace-only-after-A/B rule, false for challengers.
    is_incumbent: ?bool = null,
    replaces: ?FusedPatternSpec = null,
    fusion_legality_fn: ?FusionLegalityFn = null,
    resources: ResourceProfile = .{},
    launch_table: ?LaunchTable = null,
    /// Required built math mode of the artifact (fail-closed `null` rejected at preflight, R17/R09).
    built_math_mode: ?types.MathMode = null,
    /// Required supported math modes mask (empty mask refused at preflight, R17).
    supported_math_modes: MathModeMask = .{},
    /// Provenance of determinism claim (R14: self-asserted plugin determinism is `.declared`).
    determinism_provenance: FactProvenance = .declared,
    bundle: ?hal.KernelBundle = null,
    invoke: ?*const anyopaque = null,
    userdata: ?*anyopaque = null,
    /// Owning `dlopen` handle when registered via `PluginRegistry.loadPlugin` (null for built-ins).
    owner_handle: ?*anyopaque = null,
    /// Internal tag set when registered through `PluginRegistry.registerOp*`.
    from_plugin_op: bool = false,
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

/// Device recipe policy inputs passed into `KernelRegistry.resolve()`.
pub const RecipePolicy = struct {
    overrides: []const RecipeOverride = &.{},
    ab_verdicts: []const AbVerdict = &.{},
};

pub const OpRequirement = struct {
    op_id: []const u8,
    contract: ContractVersion = .{},
    math_mode: types.MathMode = .precise,
    math_order: MathOrder = .fast_lossless,
    aligned_to_block: bool = false,
    required: bool = true,
    resource_gate: ResourceGate = .{},
};

pub const OpHandle = u32;

pub const ResolvedEntry = struct {
    handle: OpHandle,
    impl: ImplDescriptor,
    specificity: Specificity,
    recipe_pinned: bool,
    /// Non-null when this challenger displaced an incumbent via a recorded `AbVerdict`.
    ab_evidence_ref: ?[]const u8 = null,
    /// Non-null when this entry won over a lower-ranked same-op implementation (true runner-up).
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
    unmatched_recipe_pin,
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
    reason: []const u8 = "",
};

const CandidateRank = struct {
    recipe_pin: u1,
    match: DeviceMatch,
    priority: i32,
    minor: u16,

    /// Spec ranking order: (recipe_pin, subsumption_specificity, priority, contract_minor).
    fn cmp(a: CandidateRank, b: CandidateRank) std.math.Order {
        if (a.recipe_pin != b.recipe_pin) return std.math.order(a.recipe_pin, b.recipe_pin);
        const sc = DeviceMatch.compareSpecificity(a.match, b.match);
        if (sc != .eq) return sc;
        if (a.priority != b.priority) return std.math.order(a.priority, b.priority);
        return std.math.order(a.minor, b.minor);
    }
};

const RankedCandidate = struct {
    impl_idx: usize,
    spec: Specificity,
    rank: CandidateRank,
    ab_evidence_ref: ?[]const u8 = null,
};

/// Immutable, read-only, integer-indexed dispatch table resolved once at load time.
/// Hot-path lookups (`get(handle)`) perform a single array index with zero locks or allocations.
/// Holds an active table pin on its owning `KernelRegistry` until `deinit()` (idempotent).
pub const DispatchTable = struct {
    allocator: Allocator,
    owner: ?*KernelRegistry,
    target: DeviceTarget,
    entries: []const ?ResolvedEntry,

    pub fn deinit(self: *DispatchTable) void {
        if (self.owner) |owner| {
            self.owner = null;
            if (self.entries.len > 0) {
                self.allocator.free(@constCast(self.entries));
                self.entries = &.{};
            }
            if (owner.active_tables.fetchSub(1, .acq_rel) == 1) {
                owner.sealed.store(false, .release);
            }
        }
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
            if (entry.ab_evidence_ref) |ev| {
                try writer.print(" [ab-verified: {s}]", .{ev});
            }
            if (impl.determinism_provenance == .declared) {
                try writer.writeAll(" [determinism=declared]");
            }
            if (entry.overridden_group) |og| {
                try writer.print(" (overrides same-op {s}/{s})", .{ og, entry.overridden_variant orelse "" });
            }
            if (impl.replaces) |rep| {
                try writer.print(" [rounding={s}] (overrides [", .{@tagName(rep.rounding_provenance)});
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

const PreflightOutcome = union(enum) {
    ok,
    failed: struct { err: Error, kind: ResolveFailureKind, reason: []const u8 },
};

fn validatePtxPayload(ptx: []const u8, fn_name: []const u8, precise: bool) bool {
    if (std.mem.indexOf(u8, ptx, ".version ") == null or std.mem.indexOf(u8, ptx, ".target ") == null) return false;
    var found_entry = false;
    var lines = std.mem.splitScalar(u8, ptx, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or std.mem.startsWith(u8, line, "//")) continue;
        if (std.mem.indexOf(u8, line, ".entry ")) |epos| {
            const rest = std.mem.trimStart(u8, line[epos + ".entry ".len ..], " \t");
            var elen: usize = 0;
            while (elen < rest.len and (std.ascii.isAlphanumeric(rest[elen]) or rest[elen] == '_' or rest[elen] == '$')) elen += 1;
            if (std.mem.eql(u8, rest[0..elen], fn_name)) found_entry = true;
        }
        if (precise) {
            if (std.mem.indexOf(u8, line, "fma.") != null or
                std.mem.indexOf(u8, line, "div.full.") != null or
                std.mem.indexOf(u8, line, ".approx.") != null or
                std.mem.indexOf(u8, line, ".ftz.") != null)
            {
                return false;
            }
            if (std.mem.indexOf(u8, line, "mad.") != null and
                (std.mem.indexOf(u8, line, ".f32") != null or std.mem.indexOf(u8, line, ".f16") != null or std.mem.indexOf(u8, line, ".bf16") != null or std.mem.indexOf(u8, line, ".f64") != null))
            {
                return false;
            }
        }
    }
    return found_entry;
}

fn validateHsacoPayload(elf: []const u8) bool {
    if (elf.len < 64) return false;
    if (!std.mem.eql(u8, elf[0..4], "\x7fELF")) return false;
    if (elf[4] != 2 or elf[5] != 1) return false; // ELF64 LE
    if (elf[7] != 64 or elf[8] != 4) return false; // ELFOSABI_AMDGPU_HSA + COv6
    const e_type = std.mem.readInt(u16, elf[16..18], .little);
    const e_machine = std.mem.readInt(u16, elf[18..20], .little);
    return e_type == 3 and e_machine == 224;
}

fn preflightImpl(impl: ImplDescriptor, kind: BackendKind, req_math_mode: types.MathMode) PreflightOutcome {
    // 1. Fail-closed: `built_math_mode` is required (`null` refuses, never skips — R17/R09).
    const built = impl.built_math_mode orelse {
        return .{ .failed = .{
            .err = Error.PipelineCompileFailed,
            .kind = .math_mode_mismatch,
            .reason = "implementation missing built_math_mode (fail-closed)",
        } };
    };
    if (built != req_math_mode) {
        return .{ .failed = .{
            .err = Error.PipelineCompileFailed,
            .kind = .math_mode_mismatch,
            .reason = "built_math_mode does not match requested math_mode",
        } };
    }
    // 2. Fail-closed: empty `supported_math_modes` mask refuses, never skips (R17).
    if (impl.supported_math_modes.isEmpty() or !impl.supported_math_modes.supports(req_math_mode)) {
        return .{ .failed = .{
            .err = Error.PipelineCompileFailed,
            .kind = .math_mode_mismatch,
            .reason = "implementation does not declare support for requested math_mode",
        } };
    }
    // 3. Validate KernelBundle artifact payload bytes (R17/R09: reject garbage PTX / invalid HSACO / fast-math PTX).
    if (impl.bundle) |bundle| {
        if (bundle.math_mode != req_math_mode) {
            return .{ .failed = .{
                .err = Error.PipelineCompileFailed,
                .kind = .math_mode_mismatch,
                .reason = "KernelBundle math_mode does not match requested math_mode",
            } };
        }
        const art = bundle.sourceFor(kind) orelse {
            return .{ .failed = .{
                .err = Error.UnsupportedOperation,
                .kind = .preflight_failed,
                .reason = "KernelBundle has no artifact for active backend",
            } };
        };
        if (art.src.len == 0) {
            return .{ .failed = .{
                .err = Error.PipelineCompileFailed,
                .kind = .preflight_failed,
                .reason = "KernelBundle artifact for active backend is empty",
            } };
        }
        const fn_name: []const u8 = bundle.fn_name_z;
        switch (art.lang) {
            .hsaco => {
                if (!validateHsacoPayload(art.src)) {
                    return .{ .failed = .{
                        .err = Error.PipelineCompileFailed,
                        .kind = .preflight_failed,
                        .reason = "HSACO artifact failed ELF64/AMDGPU/COv6 header validation",
                    } };
                }
            },
            .ptx => {
                if (std.mem.indexOfScalar(u8, art.src, 0) != null or
                    !validatePtxPayload(art.src, fn_name, req_math_mode == .precise))
                {
                    return .{ .failed = .{
                        .err = Error.PipelineCompileFailed,
                        .kind = .preflight_failed,
                        .reason = "PTX artifact failed header, entry, or strict FP validation",
                    } };
                }
            },
            .cuda_c, .msl, .hip_c => {
                if (std.mem.indexOfScalar(u8, art.src, 0) != null) {
                    return .{ .failed = .{
                        .err = Error.PipelineCompileFailed,
                        .kind = .preflight_failed,
                        .reason = "kernel source/PTX contains NUL byte",
                    } };
                }
                const looks_ptx = std.mem.indexOf(u8, art.src, ".version ") != null or std.mem.indexOf(u8, art.src, ".entry ") != null;
                if (looks_ptx) {
                    if (!validatePtxPayload(art.src, fn_name, req_math_mode == .precise)) {
                        return .{ .failed = .{
                            .err = Error.PipelineCompileFailed,
                            .kind = .preflight_failed,
                            .reason = "PTX artifact failed header, entry, or strict FP validation",
                        } };
                    }
                } else {
                    if (std.mem.indexOf(u8, art.src, fn_name) == null) {
                        return .{ .failed = .{
                            .err = Error.PipelineCompileFailed,
                            .kind = .preflight_failed,
                            .reason = "kernel source artifact does not contain declared entry name",
                        } };
                    }
                    if (req_math_mode == .precise and std.mem.indexOf(u8, art.src, "QS_FAST_MATH") != null) {
                        return .{ .failed = .{
                            .err = Error.PipelineCompileFailed,
                            .kind = .math_mode_mismatch,
                            .reason = "kernel source references QS_FAST_MATH under precise mode",
                        } };
                    }
                }
            },
        }
    }
    return .ok;
}

/// Single-threaded load-phase registry. Calls to `resolve()` seal the registry against
/// subsequent registrations and increment `active_tables` to pin plugin lifetime; freeing
/// the last `DispatchTable` unseals the registry automatically.
pub const KernelRegistry = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    impls: std.ArrayListUnmanaged(ImplDescriptor) = .empty,
    sealed: std.atomic.Value(bool) = .init(false),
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
        return self.sealed.load(.acquire);
    }

    pub fn seal(self: *KernelRegistry) void {
        self.sealed.store(true, .release);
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
                .rounding_provenance = rep.rounding_provenance,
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
        if (self.isSealed()) return Error.UnsupportedOperation;
        if (desc.op_id.len == 0 or desc.variant_id.len == 0 or desc.source_group.len == 0) {
            return Error.InvalidShape;
        }
        if (desc.bundle == null and desc.invoke == null) {
            return Error.InvalidShape;
        }
        if (desc.is_incumbent == null) {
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

    /// Remove all entries created by `PluginRegistry.registerOp*` for `op_id` across ALL backends.
    /// Ensures overriding or unregistering a plugin op leaves zero stale entries with freed userdata.
    pub fn removePluginOp(self: *KernelRegistry, op_id: []const u8) Error!void {
        if (self.isSealed() or self.hasLiveTables()) return Error.UnsupportedOperation;
        var i: usize = 0;
        while (i < self.impls.items.len) {
            const it = self.impls.items[i];
            if (it.from_plugin_op and std.mem.eql(u8, it.op_id, op_id)) {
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

    /// Purge every plugin-registered or dynamically-loaded entry across all ops and backends.
    /// Refuses while any `DispatchTable` is live.
    pub fn removeAllPluginEntries(self: *KernelRegistry) Error!void {
        if (self.hasLiveTables()) return Error.UnsupportedOperation;
        var i: usize = 0;
        while (i < self.impls.items.len) {
            const it = self.impls.items[i];
            if (it.from_plugin_op or it.owner_handle != null) {
                _ = self.impls.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    fn hasMatchingAtomic(self: *const KernelRegistry, op_id: []const u8, major: u16, target: DeviceTarget) bool {
        for (self.impls.items) |impl| {
            if (impl.backend == target.backend and
                impl.contract.major == major and
                std.mem.eql(u8, impl.op_id, op_id) and
                impl.device_match.evaluate(target) != null)
            {
                return true;
            }
        }
        return false;
    }

    fn validateFusedSteps(
        self: *const KernelRegistry,
        rep: FusedPatternSpec,
        requirements: []const OpRequirement,
        target: DeviceTarget,
    ) ?[]const u8 {
        var prev_req_idx: ?usize = null;
        for (rep.steps) |step| {
            var saw_any_for_op = false;
            var saw_matching_major = false;
            var found_in_order: ?usize = null;

            for (requirements, 0..) |other_req, r_idx| {
                if (!std.mem.eql(u8, other_req.op_id, step.op_id)) continue;
                saw_any_for_op = true;
                if (other_req.contract.major != step.contract_major) continue;
                saw_matching_major = true;
                if (prev_req_idx == null or r_idx > prev_req_idx.?) {
                    found_in_order = r_idx;
                    break;
                }
            }

            if (saw_any_for_op) {
                if (!saw_matching_major) return step.op_id;
                const matched_idx = found_in_order orelse return step.op_id;
                if (!self.hasMatchingAtomic(step.op_id, step.contract_major, target)) {
                    return step.op_id;
                }
                prev_req_idx = matched_idx;
            } else {
                if (!self.hasMatchingAtomic(step.op_id, step.contract_major, target)) {
                    return step.op_id;
                }
            }
        }
        return null;
    }

    fn findAbEvidence(verdicts: []const AbVerdict, impl: ImplDescriptor, incumbent: ImplDescriptor, target: DeviceTarget) ?[]const u8 {
        for (verdicts) |v| {
            if (v.provesWinFor(impl, incumbent, target)) return v.evidence_ref;
        }
        return null;
    }

    /// Resolve all required operations once at load time into a read-only `DispatchTable`.
    /// Seals this registry on success and pins `active_tables` until `DispatchTable.deinit()`.
    pub fn resolve(
        self: *KernelRegistry,
        allocator: Allocator,
        target: DeviceTarget,
        policy: RecipePolicy,
        requirements: []const OpRequirement,
        out_diag: ?*ResolveDiagnostic,
    ) Error!DispatchTable {
        const entries = allocator.alloc(?ResolvedEntry, requirements.len) catch return Error.OutOfMemory;
        errdefer allocator.free(entries);
        @memset(entries, null);

        const ov_matched = allocator.alloc(bool, policy.overrides.len) catch return Error.OutOfMemory;
        defer allocator.free(ov_matched);
        @memset(ov_matched, false);

        var cands: std.ArrayListUnmanaged(RankedCandidate) = .empty;
        defer cands.deinit(allocator);

        for (requirements, 0..) |req, idx| {
            cands.clearRetainingCapacity();

            var vetoed_count: u32 = 0;
            var saw_major_mismatch = false;
            var saw_minor_unsatisfied = false;
            var best_incumbent_idx: ?usize = null;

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
                if (!req.resource_gate.allows(impl.resources)) {
                    vetoed_count += 1;
                    continue;
                }

                var pinned: u1 = 0;
                for (policy.overrides, 0..) |ov, oi| {
                    if (ov.matchesImpl(impl)) {
                        pinned = 1;
                        ov_matched[oi] = true;
                        break;
                    }
                }
                if (impl.is_incumbent orelse false) {
                    if (best_incumbent_idx == null) {
                        best_incumbent_idx = i;
                    } else {
                        const prev = self.impls.items[best_incumbent_idx.?];
                        const cur_r: CandidateRank = .{ .recipe_pin = pinned, .match = impl.device_match, .priority = impl.priority, .minor = impl.contract.minor };
                        const prev_r: CandidateRank = .{ .recipe_pin = 0, .match = prev.device_match, .priority = prev.priority, .minor = prev.contract.minor };
                        if (CandidateRank.cmp(cur_r, prev_r) == .gt) best_incumbent_idx = i;
                    }
                }

                cands.append(allocator, .{
                    .impl_idx = i,
                    .spec = spec,
                    .rank = .{
                        .recipe_pin = pinned,
                        .match = impl.device_match,
                        .priority = impl.priority,
                        .minor = impl.contract.minor,
                    },
                    .ab_evidence_ref = null,
                }) catch return Error.OutOfMemory;
            }

            // Replace-only-after-A/B (#223): when an incumbent exists for (op_id, target),
            // challengers MUST present a recorded `.at_least_as_fast` verdict naming that exact
            // incumbent on a non-wildcard device_class; even a recipe pin cannot bypass A/B.
            const has_incumbent = best_incumbent_idx != null;
            if (best_incumbent_idx) |inc_i| {
                const incumbent_impl = self.impls.items[inc_i];
                var w: usize = 0;
                for (cands.items) |cand_val| {
                    var cand = cand_val;
                    const impl = self.impls.items[cand.impl_idx];
                    if (impl.is_incumbent orelse false) {
                        cands.items[w] = cand;
                        w += 1;
                    } else if (findAbEvidence(policy.ab_verdicts, impl, incumbent_impl, target)) |ev| {
                        cand.ab_evidence_ref = ev;
                        cands.items[w] = cand;
                        w += 1;
                    }
                }
                cands.items.len = w;
            }

            if (cands.items.len == 0) {
                if (!req.required) continue;
                const kind: ResolveFailureKind = if (vetoed_count > 0)
                    .all_candidates_vetoed_by_resources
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
                return Error.UnsupportedOperation;
            }

            // Registration-order-invariant Condorcet winner selection: a candidate wins ONLY if
            // it strictly beats EVERY other eligible candidate under `(pin, subsumption, prio, minor)`.
            var winner_pos: ?usize = null;
            for (cands.items, 0..) |cand_a, a_pos| {
                var beats_all = true;
                for (cands.items, 0..) |cand_b, b_pos| {
                    if (a_pos == b_pos) continue;
                    if (CandidateRank.cmp(cand_a.rank, cand_b.rank) != .gt) {
                        beats_all = false;
                        break;
                    }
                }
                if (beats_all) {
                    winner_pos = a_pos;
                    break;
                }
            }

            const w_pos = winner_pos orelse {
                // Find two distinct maximal (or conflicting) candidates for diagnostic reporting.
                var first_c: usize = 0;
                var second_c: usize = 1;
                var found_first = false;
                for (cands.items, 0..) |cand_a, a_pos| {
                    var beaten = false;
                    for (cands.items, 0..) |cand_b, b_pos| {
                        if (a_pos == b_pos) continue;
                        if (CandidateRank.cmp(cand_b.rank, cand_a.rank) == .gt) {
                            beaten = true;
                            break;
                        }
                    }
                    if (!beaten) {
                        if (!found_first) {
                            first_c = a_pos;
                            found_first = true;
                        } else {
                            second_c = a_pos;
                            break;
                        }
                    }
                }
                const a = self.impls.items[cands.items[first_c].impl_idx];
                const b = self.impls.items[cands.items[second_c].impl_idx];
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
                        .reason = "no unique top candidate (ambiguous tie or incomparable matches)",
                    };
                }
                return Error.UnsupportedOperation;
            };

            // True runner-up: highest-ranked candidate among all eligible losers (`pos != w_pos`).
            var runner_up_impl_idx: ?usize = null;
            if (cands.items.len > 1) {
                var ru_pos: ?usize = null;
                for (cands.items, 0..) |cand_a, a_pos| {
                    if (a_pos == w_pos) continue;
                    var beaten_by_loser = false;
                    for (cands.items, 0..) |cand_b, b_pos| {
                        if (b_pos == w_pos or b_pos == a_pos) continue;
                        if (CandidateRank.cmp(cand_b.rank, cand_a.rank) == .gt) {
                            beaten_by_loser = true;
                            break;
                        }
                    }
                    if (!beaten_by_loser) {
                        ru_pos = a_pos;
                        break;
                    }
                }
                if (ru_pos) |rp| runner_up_impl_idx = cands.items[rp].impl_idx;
            }

            const w_cand = cands.items[w_pos];
            const winner = self.impls.items[w_cand.impl_idx];

            // Preflight winning candidate (built math_mode + KernelBundle artifact).
            // Required ops fail loudly; optional ops fall back cleanly to null.
            switch (preflightImpl(winner, target.backend, req.math_mode)) {
                .ok => {},
                .failed => |f| {
                    if (!req.required) continue;
                    if (out_diag) |d| {
                        d.* = .{
                            .kind = f.kind,
                            .op_id = req.op_id,
                            .contract = req.contract,
                            .backend = target.backend,
                            .gpu_family = target.gpu_family,
                            .first_group = winner.source_group,
                            .first_variant = winner.variant_id,
                            .reason = f.reason,
                        };
                    }
                    return f.err;
                },
            }

            // Link #229 SlotDecl/HookDecl/LoaderDecl structured legality check:
            // Fused overrides (`winner.replaces != null`) MUST register a legality checker (fail-closed).
            if (winner.replaces != null and winner.fusion_legality_fn == null) {
                if (!req.required) continue;
                if (out_diag) |d| {
                    d.* = .{
                        .kind = .fusion_declaration_mismatch,
                        .op_id = req.op_id,
                        .contract = req.contract,
                        .backend = target.backend,
                        .gpu_family = target.gpu_family,
                        .first_group = winner.source_group,
                        .first_variant = winner.variant_id,
                        .reason = "fused override requires explicit fusion_legality_fn",
                    };
                }
                return Error.UnsupportedOperation;
            }
            if (winner.fusion_legality_fn) |legality_fn| {
                switch (legality_fn(.{
                    .math_mode = req.math_mode,
                    .math_order = req.math_order,
                    .aligned_to_block = req.aligned_to_block,
                    .target = target,
                })) {
                    .ok => {},
                    .rejected => |reason| {
                        if (!req.required) continue;
                        if (out_diag) |d| {
                            d.* = .{
                                .kind = .fusion_declaration_mismatch,
                                .op_id = req.op_id,
                                .contract = req.contract,
                                .backend = target.backend,
                                .gpu_family = target.gpu_family,
                                .first_group = winner.source_group,
                                .first_variant = winner.variant_id,
                                .reason = reason,
                            };
                        }
                        return Error.UnsupportedOperation;
                    },
                }
            }

            // Validate fused `replaces` rounding (R18: required, `.declared` refused in `.precise`),
            // device-matching atomics, and step order.
            if (winner.replaces) |rep| {
                const rounding = rep.intermediate_rounding orelse {
                    if (!req.required) continue;
                    if (out_diag) |d| {
                        d.* = .{
                            .kind = .fused_rounding_incompatible,
                            .op_id = req.op_id,
                            .contract = req.contract,
                            .backend = target.backend,
                            .gpu_family = target.gpu_family,
                            .first_group = winner.source_group,
                            .first_variant = winner.variant_id,
                            .reason = "fused intermediate_rounding must be explicitly declared",
                        };
                    }
                    return Error.PipelineCompileFailed;
                };
                if (req.math_mode == .precise and (rounding == .elided_fp32 or rep.rounding_provenance != .derived)) {
                    if (!req.required) continue;
                    if (out_diag) |d| {
                        d.* = .{
                            .kind = .fused_rounding_incompatible,
                            .op_id = req.op_id,
                            .contract = req.contract,
                            .backend = target.backend,
                            .gpu_family = target.gpu_family,
                            .first_group = winner.source_group,
                            .first_variant = winner.variant_id,
                            .reason = if (rounding == .elided_fp32)
                                "elided_fp32 intermediate rounding is forbidden in precise mode"
                            else
                                "declared-only rounding cannot back precise mode without derived proof",
                        };
                    }
                    return Error.PipelineCompileFailed;
                }
                if (self.validateFusedSteps(rep, requirements, target)) |bad_step_op| {
                    if (!req.required) continue;
                    if (out_diag) |d| {
                        d.* = .{
                            .kind = .fused_replaces_mismatch,
                            .op_id = req.op_id,
                            .contract = req.contract,
                            .backend = target.backend,
                            .gpu_family = target.gpu_family,
                            .first_group = winner.source_group,
                            .first_variant = winner.variant_id,
                            .second_group = bad_step_op,
                            .reason = "fused replaces step missing device-matching atomic, major mismatch, or wrong step order",
                        };
                    }
                    return Error.UnsupportedOperation;
                }
            }

            entries[idx] = .{
                .handle = @intCast(idx),
                .impl = winner,
                .specificity = w_cand.spec,
                .recipe_pinned = w_cand.rank.recipe_pin == 1,
                .ab_evidence_ref = if (has_incumbent and !(winner.is_incumbent orelse false)) w_cand.ab_evidence_ref else null,
                .overridden_group = if (runner_up_impl_idx) |ri| self.impls.items[ri].source_group else null,
                .overridden_variant = if (runner_up_impl_idx) |ri| self.impls.items[ri].variant_id else null,
            };
        }

        // R16: Any unmatched `RecipeOverride` pin MUST fail loudly (never silently ignored!).
        for (policy.overrides, 0..) |ov, oi| {
            if (!ov_matched[oi]) {
                if (out_diag) |d| {
                    d.* = .{
                        .kind = .unmatched_recipe_pin,
                        .op_id = ov.op_id,
                        .contract = .{},
                        .backend = target.backend,
                        .gpu_family = target.gpu_family,
                        .first_group = ov.pinned_group orelse "",
                        .first_variant = ov.pinned_variant orelse "",
                        .reason = "recipe override pin did not match any eligible candidate",
                    };
                }
                return Error.InvalidShape;
            }
        }

        // Second pass: mark atomic entries superseded in order by an active fused entry in this table.
        for (entries) |maybe_fused| {
            const fused = maybe_fused orelse continue;
            const rep = fused.impl.replaces orelse continue;
            var prev_atomic_idx: ?usize = null;
            for (rep.steps) |step| {
                for (entries, 0..) |*maybe_atomic, a_idx| {
                    if (prev_atomic_idx != null and a_idx <= prev_atomic_idx.?) continue;
                    if (maybe_atomic.*) |*atomic| {
                        if (atomic.handle != fused.handle and
                            atomic.impl.contract.major == step.contract_major and
                            std.mem.eql(u8, atomic.impl.op_id, step.op_id))
                        {
                            atomic.replaced_by = fused.handle;
                            prev_atomic_idx = a_idx;
                            break;
                        }
                    }
                }
            }
        }

        self.sealed.store(true, .release);
        _ = self.active_tables.fetchAdd(1, .acq_rel);
        return .{
            .allocator = allocator,
            .owner = self,
            .target = target,
            .entries = entries,
        };
    }
};
