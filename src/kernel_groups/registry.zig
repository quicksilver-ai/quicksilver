// SPDX-License-Identifier: Apache-2.0
//! `quicksilver.kernel_groups` — Unified Kernel Group Override Registry & Load-Time DispatchTable (#221, #223).
//!
//! Built-in kernel groups, #223 fused template instantiations, and third-party family+format
//! libraries (`turbonax`, `turboexl3`, `plasm`) register through the exact same `KernelRegistry` API.
//!
//! Core invariants:
//! 1. Keyed by `(op_id, contract_version, backend, device_match)`.
//! 2. Selection happens **once at load time** into an immutable, integer-indexed `DispatchTable`
//!    (zero mutexes, hashing, or `getenv` on the token hot path).
//! 3. Missing required backends, empty/invalid kernel bundles, and tied ambiguous overrides
//!    **fail loudly at preflight** with structured diagnostics (never silent fallback).
//! 4. Register/spill/occupancy gates (#223) veto spilling or low-occupancy fused candidates
//!    automatically at resolution time.
//! 5. Deterministic startup logging records every selected group, variant, and replaced sequence.

const std = @import("std");
const types = @import("../types.zig");
const hal = @import("../backend/backend.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const BackendKind = hal.BackendKind;

pub const PRIORITY_GENERIC: i32 = 0;
pub const PRIORITY_TUNED: i32 = 100;
pub const PRIORITY_FUSED_OVERRIDE: i32 = 500;
pub const PRIORITY_RECIPE_PIN: i32 = 1000;

pub const ContractVersion = struct {
    major: u16 = 1,
    minor: u16 = 0,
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
pub const DeviceTarget = struct {
    backend: BackendKind,
    vendor: []const u8 = "",
    chip: []const u8 = "",
    gpu_family: []const u8 = "",
    wave_size: u32 = 32,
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
            .wave_size = if (info.warp_size > 0) info.warp_size else 32,
            .shared_mem_kb = info.shared_mem_per_block_bytes / 1024,
            .features = features,
            .recipe_name = recipe_name,
        };
    }
};

/// Case-insensitive glob matcher (`*` matches any sequence, `?` matches any single char),
/// matching `quickdevice`'s recipe matcher semantics with zero heap allocation.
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

/// Per-variant device predicate (aligned with `quickdevice` #23 `TargetSpec`).
pub const DeviceMatch = struct {
    vendor: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    gpu_family: ?[]const u8 = null,
    wave_size: ?u32 = null,
    min_shared_mem_kb: ?u32 = null,
    required_features: []const []const u8 = &.{},

    /// Returns a deterministic specificity score if `target` matches all predicates, else `null`.
    pub fn matchScore(self: DeviceMatch, target: DeviceTarget) ?u32 {
        var score: u32 = 0;
        if (self.vendor) |v| {
            if (!std.ascii.eqlIgnoreCase(v, target.vendor)) return null;
            score += 20;
        }
        if (self.chip) |pat| {
            if (target.chip.len == 0 or !globMatchIgnoreCase(pat, target.chip)) return null;
            score += if (hasGlobWildcard(pat)) 150 else 300;
        }
        if (self.gpu_family) |pat| {
            if (target.gpu_family.len == 0 or !globMatchIgnoreCase(pat, target.gpu_family)) return null;
            score += if (hasGlobWildcard(pat)) 80 else 160;
        }
        if (self.wave_size) |w| {
            if (target.wave_size != w) return null;
            score += 30;
        }
        if (self.min_shared_mem_kb) |min_kb| {
            if (target.shared_mem_kb < min_kb) return null;
            score += 10;
        }
        for (self.required_features) |feat| {
            if (!target.hasFeature(feat)) return null;
            score += 40;
        }
        return score;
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

/// Registration descriptor for a kernel group variant or fused override.
pub const ImplDescriptor = struct {
    op_id: []const u8,
    contract: ContractVersion = .{},
    backend: BackendKind,
    variant_id: []const u8,
    source_group: []const u8,
    device_match: DeviceMatch = .{},
    priority: i32 = PRIORITY_GENERIC,
    replaces: ?FusedPatternSpec = null,
    resources: ResourceProfile = .{},
    launch_table: ?LaunchTable = null,
    bundle: ?hal.KernelBundle = null,
    invoke: ?*const anyopaque = null,
    userdata: ?*anyopaque = null,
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
    required: bool = true,
    resource_gate: ResourceGate = .{},
};

pub const OpHandle = u32;

pub const ResolvedEntry = struct {
    handle: OpHandle,
    impl: ImplDescriptor,
    specificity_score: u32,
    recipe_pinned: bool,
};

pub const ResolveFailureKind = enum(u8) {
    missing_backend_impl,
    all_candidates_vetoed_by_resources,
    ambiguous_tie,
    preflight_failed,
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

const RankTuple = struct {
    recipe_pin: u1,
    specificity: u32,
    priority: i32,
    minor: u16,

    fn cmp(a: RankTuple, b: RankTuple) std.math.Order {
        if (a.recipe_pin != b.recipe_pin) return std.math.order(a.recipe_pin, b.recipe_pin);
        if (a.specificity != b.specificity) return std.math.order(a.specificity, b.specificity);
        if (a.priority != b.priority) return std.math.order(a.priority, b.priority);
        return std.math.order(a.minor, b.minor);
    }
};

/// Immutable, integer-indexed dispatch table resolved once at load time.
/// Hot-path lookups (`get(handle)`) perform a single array index with zero locks or allocations.
pub const DispatchTable = struct {
    allocator: Allocator,
    target: DeviceTarget,
    entries: []?ResolvedEntry,

    pub fn deinit(self: *DispatchTable) void {
        self.allocator.free(self.entries);
        self.entries = &.{};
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
            if (impl.replaces) |rep| {
                try writer.writeAll(" (overrides [");
                for (rep.steps, 0..) |step, i| {
                    if (i > 0) try writer.writeAll(", ");
                    try writer.print("{s}@{d}", .{ step.op_id, step.contract_major });
                }
                try writer.writeAll("])");
            }
            try writer.writeByte('\n');
        }
    }
};

pub const KernelRegistry = struct {
    allocator: Allocator,
    impls: std.ArrayListUnmanaged(ImplDescriptor) = .empty,

    pub fn init(allocator: Allocator) KernelRegistry {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *KernelRegistry) void {
        self.impls.deinit(self.allocator);
    }

    pub fn count(self: *const KernelRegistry) usize {
        return self.impls.items.len;
    }

    /// Register an implementation descriptor. Built-in groups and third-party overrides use
    /// the exact same API. Duplicate `(op_id, contract.major, backend, source_group, variant_id)`
    /// registrations are rejected loudly.
    pub fn register(self: *KernelRegistry, desc: ImplDescriptor) Error!void {
        if (desc.op_id.len == 0 or desc.variant_id.len == 0 or desc.source_group.len == 0) {
            return Error.InvalidShape;
        }
        if (desc.bundle == null and desc.invoke == null) {
            return Error.InvalidShape;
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
        self.impls.append(self.allocator, desc) catch return Error.OutOfMemory;
    }

    /// Resolve all required operations once at load time into an immutable `DispatchTable`.
    /// Fails loudly at preflight on missing required backend, all-vetoed resources,
    /// tied ambiguous overrides, or empty/missing bundle artifact.
    pub fn resolve(
        self: *const KernelRegistry,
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
            var best_rank: RankTuple = undefined;
            var best_spec: u32 = 0;
            var tied_idx: ?usize = null;
            var vetoed_count: u32 = 0;

            for (self.impls.items, 0..) |impl, i| {
                if (impl.backend != target.backend) continue;
                if (impl.contract.major != req.contract.major) continue;
                if (impl.contract.minor < req.contract.minor) continue;
                if (!std.mem.eql(u8, impl.op_id, req.op_id)) continue;

                const spec = impl.device_match.matchScore(target) orelse continue;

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
                const rank: RankTuple = .{
                    .recipe_pin = pinned,
                    .specificity = spec,
                    .priority = impl.priority,
                    .minor = impl.contract.minor,
                };

                if (best_idx == null) {
                    best_idx = i;
                    best_rank = rank;
                    best_spec = spec;
                    tied_idx = null;
                } else {
                    switch (RankTuple.cmp(rank, best_rank)) {
                        .gt => {
                            best_idx = i;
                            best_rank = rank;
                            best_spec = spec;
                            tied_idx = null;
                        },
                        .eq => {
                            tied_idx = i;
                        },
                        .lt => {},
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
                if (out_diag) |d| {
                    d.* = .{
                        .kind = if (vetoed_count > 0) .all_candidates_vetoed_by_resources else .missing_backend_impl,
                        .op_id = req.op_id,
                        .contract = req.contract,
                        .backend = target.backend,
                        .gpu_family = target.gpu_family,
                        .vetoed_count = vetoed_count,
                    };
                }
                return Error.UnsupportedOperation;
            };

            const winner = self.impls.items[winner_i];
            if (winner.bundle) |bundle| {
                const art = bundle.sourceFor(target.backend) orelse {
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
                    return Error.UnsupportedOperation;
                };
                if (art.src.len == 0) {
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
                    return Error.PipelineCompileFailed;
                }
            }

            entries[idx] = .{
                .handle = @intCast(idx),
                .impl = winner,
                .specificity_score = best_spec,
                .recipe_pinned = best_rank.recipe_pin == 1,
            };
        }

        return .{
            .allocator = allocator,
            .target = target,
            .entries = entries,
        };
    }
};
