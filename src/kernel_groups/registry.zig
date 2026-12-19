// SPDX-License-Identifier: Apache-2.0
//! Kernel Groups core registry state and load-time `DispatchTable` (`quicksilver.kernel_groups`).
//!
//! Architecture & ownership invariants:
//! - Single lifecycle owner (`quicksilver.ext.Registry`): `KernelState` carries zero mutexes,
//!   zero atomics, and zero standalone lifecycle. Registration runs under `Registry.build_mu`
//!   while `.building`, sealing runs inside `Registry.freeze()` before flipping `.frozen`, and
//!   teardown runs exclusively inside `Registry.shutdown()` after `readers` CASes `0 -> CLOSED_BIT`.
//! - Single device selector (`devmatch`): variants declare a `devmatch.Entry` (`name`, `fallback`,
//!   `target: devmatch.Target`) sealed per `(op_id, contract_major, backend)` group at `freeze()`.
//!   Resolution calls `devmatch.selectFiltered` directly against `*const devmatch.MatchProfile`.
//! - Heap-owned `DispatchTable` with a `Registry` reader lease: `release()` frees resolved entries
//!   and drops the reader lease while keeping `released = true` observable so subsequent `release()`,
//!   `get()`, `len()`, and `formatStartupLog()` deterministically return `Error.AlreadyReleased`
//!   without UAF. `deinit()` frees the struct (releasing first if still active).
//! - Deep ownership: every registered string, target, and `KernelBundle` slice is deep-copied on
//!   registration and again into `DispatchTable` at resolve time.
//! - Zero declared/human-entered filter predicates: selection checks only `devmatch`, contract
//!   compatibility (`major == required.major && minor >= required.minor`), explicit recipe pins
//!   (unknown or non-matching pins fail closed), and `KernelBundle.preflight(backend)`.

const std = @import("std");
pub const devmatch = @import("devmatch");
const types = @import("../types.zig");
const backend_mod = @import("../backend/backend.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const BackendKind = backend_mod.BackendKind;
const KernelBundle = backend_mod.KernelBundle;

/// Maximum length in bytes of identifiers (`op_id`, `group_name`, `fn_name_z`).
pub const MAX_IDENT_LEN: usize = 256;

/// Semantic contract version for a registered kernel implementation.
pub const ContractVersion = struct {
    major: u16,
    minor: u16,

    pub fn isCompatibleWith(provided: ContractVersion, required: ContractVersion) bool {
        return provided.major == required.major and provided.minor >= required.minor;
    }
};

/// Borrowed descriptor passed to `ext.Registry.registerKernel` while `.building`.
/// All strings, targets, and `KernelBundle` byte slices are deep-copied on registration.
pub const KernelDescriptor = struct {
    op_id: []const u8,
    contract_version: ContractVersion,
    backend: BackendKind,
    group_name: []const u8,
    entry: devmatch.Entry,
    bundle: KernelBundle,
};

/// Single op requested during load-time `DispatchTable` resolution.
pub const OpRequirement = struct {
    op_id: []const u8,
    min_contract: ContractVersion,
    backend: BackendKind,
};

/// Explicit recipe pin naming a specific `devmatch.Entry.name` for `op_id`.
/// Unknown, non-matching, incompatible, or preflight-failing pins fail closed.
pub const RecipePin = struct {
    op_id: []const u8,
    entry_name: []const u8,
};

/// Load-time resolution request against a frozen `ext.Registry`.
/// Zero defaults: callers pass `explicit_endpoint` and `recipe_pins` explicitly.
pub const ResolveRequest = struct {
    device: *const devmatch.MatchProfile,
    explicit_endpoint: ?[]const u8,
    requirements: []const OpRequirement,
    recipe_pins: []const RecipePin,
};

/// Integer handle indexing `DispatchTable` in O(1) on the hot path.
pub const OpHandle = u32;

/// Immutable resolved kernel descriptor stored inside a live `DispatchTable`.
/// All returned slices and pointers live only until `DispatchTable.release()`.
pub const ResolvedKernel = struct {
    op_id: []const u8,
    group_name: []const u8,
    entry_name: []const u8,
    contract_version: ContractVersion,
    backend: BackendKind,
    bundle: KernelBundle,
    pinned: bool,
    preflight_vetoes: u32,
};

/// Callback supplied by `ext.Registry` to drop the reader lease held by a `DispatchTable`.
pub const LeaseReleaseFn = *const fn (ctx: *anyopaque) void;

// ── Owned Deep-Copy Helpers ──────────────────────────────────────────────────

fn validateIdent(raw: []const u8) Error!void {
    if (raw.len == 0 or raw.len > MAX_IDENT_LEN) return Error.InvalidShape;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len != raw.len) return Error.InvalidShape;
    if (std.mem.indexOfScalar(u8, raw, 0) != null) return Error.InvalidShape;
}

fn dupOptSlice(allocator: Allocator, src: ?[]const u8) Allocator.Error!?[]u8 {
    const s = src orelse return null;
    return try allocator.dupe(u8, s);
}

fn freeOptSlice(allocator: Allocator, src: ?[]u8) void {
    if (src) |s| allocator.free(s);
}

const OwnedKernelBundle = struct {
    fn_name_z: [:0]u8,
    msl_source: ?[]u8 = null,
    metallib_binary: ?[]u8 = null,
    cuda_source: ?[]u8 = null,
    ptx_source: ?[]u8 = null,
    hip_source: ?[]u8 = null,
    hsaco_binary: ?[]u8 = null,
    math_mode: types.MathMode,

    fn cloneFrom(allocator: Allocator, src: KernelBundle) Allocator.Error!OwnedKernelBundle {
        var out: OwnedKernelBundle = .{
            .fn_name_z = try allocator.dupeSentinel(u8, src.fn_name_z, 0),
            .math_mode = src.math_mode,
        };
        errdefer out.deinit(allocator);

        out.msl_source = try dupOptSlice(allocator, src.msl_source);
        out.metallib_binary = try dupOptSlice(allocator, src.metallib_binary);
        out.cuda_source = try dupOptSlice(allocator, src.cuda_source);
        out.ptx_source = try dupOptSlice(allocator, src.ptx_source);
        out.hip_source = try dupOptSlice(allocator, src.hip_source);
        out.hsaco_binary = try dupOptSlice(allocator, src.hsaco_binary);
        return out;
    }

    fn deinit(self: *OwnedKernelBundle, allocator: Allocator) void {
        allocator.free(self.fn_name_z);
        freeOptSlice(allocator, self.msl_source);
        freeOptSlice(allocator, self.metallib_binary);
        freeOptSlice(allocator, self.cuda_source);
        freeOptSlice(allocator, self.ptx_source);
        freeOptSlice(allocator, self.hip_source);
        freeOptSlice(allocator, self.hsaco_binary);
        self.* = undefined;
    }

    fn asBundle(self: *const OwnedKernelBundle) KernelBundle {
        return .{
            .fn_name_z = self.fn_name_z,
            .msl_source = self.msl_source,
            .metallib_binary = self.metallib_binary,
            .cuda_source = self.cuda_source,
            .ptx_source = self.ptx_source,
            .hip_source = self.hip_source,
            .hsaco_binary = self.hsaco_binary,
            .math_mode = self.math_mode,
        };
    }
};

const OwnedKernelEntry = struct {
    group_name: []u8,
    contract_version: ContractVersion,
    entry_name: []u8,
    fallback: ?[]u8 = null,
    target: devmatch.Target,
    bundle: OwnedKernelBundle,

    fn cloneFrom(allocator: Allocator, desc: KernelDescriptor) Allocator.Error!OwnedKernelEntry {
        const group_name = try allocator.dupe(u8, desc.group_name);
        errdefer allocator.free(group_name);

        const entry_name = try allocator.dupe(u8, desc.entry.name);
        errdefer allocator.free(entry_name);

        const fallback = try dupOptSlice(allocator, desc.entry.fallback);
        errdefer freeOptSlice(allocator, fallback);

        var target = try desc.entry.target.clone(allocator);
        errdefer target.deinit(allocator);

        var bundle = try OwnedKernelBundle.cloneFrom(allocator, desc.bundle);
        errdefer bundle.deinit(allocator);

        return .{
            .group_name = group_name,
            .contract_version = desc.contract_version,
            .entry_name = entry_name,
            .fallback = fallback,
            .target = target,
            .bundle = bundle,
        };
    }

    fn deinit(self: *OwnedKernelEntry, allocator: Allocator) void {
        allocator.free(self.group_name);
        allocator.free(self.entry_name);
        freeOptSlice(allocator, self.fallback);
        self.target.deinit(allocator);
        self.bundle.deinit(allocator);
        self.* = undefined;
    }

    fn toDevmatchEntry(self: *const OwnedKernelEntry) devmatch.Entry {
        return .{
            .name = self.entry_name,
            .fallback = self.fallback,
            .target = self.target,
        };
    }
};

const OwnedResolvedKernel = struct {
    op_id: []u8,
    group_name: []u8,
    entry_name: []u8,
    bundle: OwnedKernelBundle,
    view: ResolvedKernel,

    fn initFrom(
        allocator: Allocator,
        op_id: []const u8,
        backend: BackendKind,
        src: *const OwnedKernelEntry,
        pinned: bool,
        preflight_vetoes: u32,
    ) Allocator.Error!OwnedResolvedKernel {
        const owned_op = try allocator.dupe(u8, op_id);
        errdefer allocator.free(owned_op);

        const owned_group = try allocator.dupe(u8, src.group_name);
        errdefer allocator.free(owned_group);

        const owned_entry = try allocator.dupe(u8, src.entry_name);
        errdefer allocator.free(owned_entry);

        var owned_bundle = try OwnedKernelBundle.cloneFrom(allocator, src.bundle.asBundle());
        errdefer owned_bundle.deinit(allocator);

        return .{
            .op_id = owned_op,
            .group_name = owned_group,
            .entry_name = owned_entry,
            .bundle = owned_bundle,
            .view = .{
                .op_id = owned_op,
                .group_name = owned_group,
                .entry_name = owned_entry,
                .contract_version = src.contract_version,
                .backend = backend,
                .bundle = owned_bundle.asBundle(),
                .pinned = pinned,
                .preflight_vetoes = preflight_vetoes,
            },
        };
    }

    fn deinit(self: *OwnedResolvedKernel, allocator: Allocator) void {
        allocator.free(self.op_id);
        allocator.free(self.group_name);
        allocator.free(self.entry_name);
        self.bundle.deinit(allocator);
        self.* = undefined;
    }
};

// ── Heap-Owned DispatchTable (Reader Lease) ──────────────────────────────────

/// Immutable load-time dispatch table holding an active reader lease on its owning
/// `ext.Registry`.
///
/// Ownership & threading contract:
/// - Owned by one thread; `release()` and `deinit()` are NOT thread-safe across threads.
///   Safe builds assert that `get()` and `release()` run on the thread that created the table.
/// - Callers must ensure every consumer of `get(handle)` has stopped before calling `release()`;
///   every `*const ResolvedKernel` pointer and embedded slice becomes invalid at `release()`.
/// - `get(handle)` performs a single O(1) bounds-checked slice lookup with zero locks or allocations.
/// - `release()` frees all resolved entries, drops the `Registry` reader lease (allowing
///   `Registry.shutdown()` to succeed), and sets `released = true`. A second `release()` or any
///   post-release `get()` / `len()` / `formatStartupLog()` returns `Error.AlreadyReleased`
///   without use-after-free.
/// - `deinit()` frees the heap-allocated `DispatchTable` struct (releasing first if still live).
pub const DispatchTable = struct {
    allocator: Allocator,
    lease_ctx: *anyopaque,
    lease_release: LeaseReleaseFn,
    entries: []OwnedResolvedKernel,
    released: bool,
    owner_thread: if (std.debug.runtime_safety) std.Thread.Id else void,

    fn assertOwnerThread(self: *const DispatchTable) void {
        if (comptime std.debug.runtime_safety) {
            std.debug.assert(std.Thread.getCurrentId() == self.owner_thread);
        }
    }

    pub fn isReleased(self: *const DispatchTable) bool {
        return self.released;
    }

    pub fn len(self: *const DispatchTable) Error!usize {
        if (self.released) return Error.AlreadyReleased;
        return self.entries.len;
    }

    /// O(1) hot-path dispatch lookup by integer `OpHandle`.
    /// Returned pointer and its slices are valid only until `release()`.
    pub fn get(self: *const DispatchTable, handle: OpHandle) Error!*const ResolvedKernel {
        self.assertOwnerThread();
        if (self.released) return Error.AlreadyReleased;
        if (handle >= self.entries.len) return Error.InvalidShape;
        return &self.entries[handle].view;
    }

    /// Formats a deterministic 1-stage startup summary of all resolved ops.
    pub fn formatStartupLog(self: *const DispatchTable, allocator: Allocator) Error![]u8 {
        if (self.released) return Error.AlreadyReleased;
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(allocator);

        out.print(allocator, "[kernel-groups] ops={d}\n", .{
            self.entries.len,
        }) catch return Error.OutOfMemory;

        for (self.entries, 0..) |*slot, idx| {
            const k = &slot.view;
            const src_info = k.bundle.sourceFor(k.backend) orelse return Error.UnsupportedOperation;
            if (k.preflight_vetoes > 0) {
                out.print(
                    allocator,
                    "  [{d}] op={s} group={s} entry={s} contract={d}.{d} backend={s} fn={s} lang={s} pinned={s} preflight_vetoes={d}\n",
                    .{
                        idx,
                        k.op_id,
                        k.group_name,
                        k.entry_name,
                        k.contract_version.major,
                        k.contract_version.minor,
                        k.backend.endpointName(),
                        k.bundle.fn_name_z,
                        @tagName(src_info.lang),
                        if (k.pinned) "true" else "false",
                        k.preflight_vetoes,
                    },
                ) catch return Error.OutOfMemory;
            } else {
                out.print(
                    allocator,
                    "  [{d}] op={s} group={s} entry={s} contract={d}.{d} backend={s} fn={s} lang={s} pinned={s}\n",
                    .{
                        idx,
                        k.op_id,
                        k.group_name,
                        k.entry_name,
                        k.contract_version.major,
                        k.contract_version.minor,
                        k.backend.endpointName(),
                        k.bundle.fn_name_z,
                        @tagName(src_info.lang),
                        if (k.pinned) "true" else "false",
                    },
                ) catch return Error.OutOfMemory;
            }
        }
        return out.toOwnedSlice(allocator) catch return Error.OutOfMemory;
    }

    /// Frees resolved entries and releases the `Registry` reader lease.
    /// Single-owner (not thread-safe across threads); all `get()` pointers die here.
    /// Keeps the `DispatchTable` shell intact so a second `release()` or post-release
    /// `get()` returns `Error.AlreadyReleased`. Call `deinit()` to free the shell.
    pub fn release(self: *DispatchTable) Error!void {
        self.assertOwnerThread();
        if (self.released) return Error.AlreadyReleased;
        self.released = true;
        for (self.entries) |*ent| {
            ent.deinit(self.allocator);
        }
        if (self.entries.len > 0) {
            self.allocator.free(self.entries);
            self.entries = &.{};
        }
        self.lease_release(self.lease_ctx);
    }

    /// Frees the heap-allocated `DispatchTable` struct (dropping the lease first if active).
    /// Single-owner (not thread-safe across threads).
    pub fn deinit(self: *DispatchTable) void {
        if (!self.released) {
            self.release() catch {};
        }
        self.allocator.destroy(self);
    }
};

// ── Per-(op_id, contract_major, backend) Group & KernelState ─────────────────

const KernelGroup = struct {
    op_id: []u8,
    contract_major: u16,
    backend: BackendKind,
    entries: std.ArrayListUnmanaged(OwnedKernelEntry) = .empty,
    sealed_entries: []devmatch.Entry = &.{},
    sealed_set: devmatch.SealedSet = .{ .entries = &.{} },

    fn deinit(self: *KernelGroup, allocator: Allocator) void {
        if (self.sealed_entries.len > 0) {
            allocator.free(self.sealed_entries);
            self.sealed_entries = &.{};
        }
        self.sealed_set = .{ .entries = &.{} };
        for (self.entries.items) |*e| {
            e.deinit(allocator);
        }
        self.entries.deinit(allocator);
        allocator.free(self.op_id);
        self.* = undefined;
    }

    fn matchesKey(self: *const KernelGroup, op_id: []const u8, contract_major: u16, backend: BackendKind) bool {
        return self.contract_major == contract_major and
            self.backend == backend and
            std.mem.eql(u8, self.op_id, op_id);
    }
};

const AdmissibilityResult = union(enum) {
    ok,
    contract_mismatch,
    preflight_failed: Error,
};

/// Single-owner candidate admissibility check shared by both pinned lookup and `devmatch.selectFiltered`.
fn checkCandidateAdmissible(cand: *const OwnedKernelEntry, req: OpRequirement) AdmissibilityResult {
    if (!cand.contract_version.isCompatibleWith(req.min_contract)) {
        return .contract_mismatch;
    }
    cand.bundle.asBundle().preflight(req.backend) catch |err| {
        return .{ .preflight_failed = err };
    };
    return .ok;
}

/// Kernel-group state embedded privately inside `quicksilver.ext.Registry` (`kernel_state`).
/// Holds zero locks, zero atomics, and zero standalone phase flag (`Registry.phase_state` owns phase).
pub const KernelState = struct {
    groups: std.ArrayListUnmanaged(KernelGroup) = .empty,

    pub fn deinit(self: *KernelState, allocator: Allocator) void {
        for (self.groups.items) |*g| {
            g.deinit(allocator);
        }
        self.groups.deinit(allocator);
        self.* = .{};
    }

    pub fn kernelCount(self: *const KernelState) usize {
        var total: usize = 0;
        for (self.groups.items) |*g| {
            total += g.entries.items.len;
        }
        return total;
    }

    fn findGroupIndex(self: *const KernelState, op_id: []const u8, contract_major: u16, backend: BackendKind) ?usize {
        for (self.groups.items, 0..) |*g, idx| {
            if (g.matchesKey(op_id, contract_major, backend)) return idx;
        }
        return null;
    }

    /// Registers a deep-copied `KernelDescriptor` into its `(op_id, contract_major, backend)` group.
    /// Caller (`ext.Registry.registerKernel`) holds `build_mu` and verified `phase == .building`.
    /// Entry-name uniqueness and fallback-graph invariants are owned by `devmatch.seal` at `freeze()`.
    pub fn register(
        self: *KernelState,
        allocator: Allocator,
        desc: KernelDescriptor,
        comptime ErrSlot: type,
    ) Error!void {
        validateIdent(desc.op_id) catch {
            ErrSlot.setFmt("registerKernel: invalid op_id", .{});
            return Error.InvalidShape;
        };
        validateIdent(desc.group_name) catch {
            ErrSlot.setFmt("registerKernel '{s}': invalid group_name", .{desc.op_id});
            return Error.InvalidShape;
        };
        validateIdent(desc.bundle.fn_name_z) catch {
            ErrSlot.setFmt("registerKernel '{s}': invalid bundle fn_name_z", .{desc.op_id});
            return Error.InvalidShape;
        };
        devmatch.validateRecipeName(desc.entry.name) catch {
            ErrSlot.setFmt("registerKernel '{s}': invalid entry name '{s}'", .{ desc.op_id, desc.entry.name });
            return Error.InvalidShape;
        };
        if (desc.entry.fallback) |fb| {
            devmatch.validateRecipeName(fb) catch {
                ErrSlot.setFmt("registerKernel '{s}': invalid fallback name '{s}'", .{ desc.op_id, fb });
                return Error.InvalidShape;
            };
        }
        desc.entry.target.validate() catch |err| {
            ErrSlot.setFmt(
                "registerKernel '{s}' entry '{s}': invalid devmatch target ({s})",
                .{ desc.op_id, desc.entry.name, @errorName(err) },
            );
            return Error.InvalidShape;
        };

        if (self.findGroupIndex(desc.op_id, desc.contract_version.major, desc.backend)) |gi| {
            const grp = &self.groups.items[gi];
            var owned = OwnedKernelEntry.cloneFrom(allocator, desc) catch return Error.OutOfMemory;
            errdefer owned.deinit(allocator);
            grp.entries.append(allocator, owned) catch return Error.OutOfMemory;
            return;
        }

        const owned_op = allocator.dupe(u8, desc.op_id) catch return Error.OutOfMemory;
        var grp: KernelGroup = .{
            .op_id = owned_op,
            .contract_major = desc.contract_version.major,
            .backend = desc.backend,
        };
        errdefer grp.deinit(allocator);

        var owned = OwnedKernelEntry.cloneFrom(allocator, desc) catch return Error.OutOfMemory;
        errdefer owned.deinit(allocator);
        grp.entries.append(allocator, owned) catch return Error.OutOfMemory;

        self.groups.append(allocator, grp) catch return Error.OutOfMemory;
    }

    /// Seals every registered `(op_id, contract_major, backend)` group via `devmatch.seal`.
    /// Called inside `ext.Registry.freeze()` under `build_mu` before transitioning to `.frozen`.
    /// Fails closed without mutating committed state so the registry stays `.building` on error.
    pub fn sealAll(
        self: *KernelState,
        allocator: Allocator,
        comptime ErrSlot: type,
    ) Error!void {
        const n_groups = self.groups.items.len;
        if (n_groups == 0) return;

        const PendingSeal = struct {
            entries: []devmatch.Entry,
            set: devmatch.SealedSet,
        };
        const pending = allocator.alloc(PendingSeal, n_groups) catch return Error.OutOfMemory;
        var built_count: usize = 0;
        errdefer {
            for (pending[0..built_count]) |item| {
                if (item.entries.len > 0) allocator.free(item.entries);
            }
            allocator.free(pending);
        }

        for (self.groups.items, 0..) |*grp, gi| {
            const slice = allocator.alloc(devmatch.Entry, grp.entries.items.len) catch return Error.OutOfMemory;
            pending[gi] = .{ .entries = slice, .set = .{ .entries = &.{} } };
            built_count = gi + 1;

            for (grp.entries.items, 0..) |*ent, ei| {
                slice[ei] = ent.toDevmatchEntry();
            }

            var conflict: devmatch.SealConflict = undefined;
            const sealed_set = devmatch.seal(slice, &conflict) catch |err| {
                const field_str: []const u8 = conflict.field orelse "";
                if (conflict.second_name.len > 0 and field_str.len > 0) {
                    ErrSlot.setFmt(
                        "freeze: devmatch seal failed for op '{s}' ({s} v{d}): {s} between '{s}' and '{s}' (field '{s}')",
                        .{
                            grp.op_id,
                            grp.backend.endpointName(),
                            grp.contract_major,
                            @errorName(err),
                            conflict.first_name,
                            conflict.second_name,
                            field_str,
                        },
                    );
                } else if (conflict.second_name.len > 0) {
                    ErrSlot.setFmt(
                        "freeze: devmatch seal failed for op '{s}' ({s} v{d}): {s} between '{s}' and '{s}'",
                        .{
                            grp.op_id,
                            grp.backend.endpointName(),
                            grp.contract_major,
                            @errorName(err),
                            conflict.first_name,
                            conflict.second_name,
                        },
                    );
                } else {
                    ErrSlot.setFmt(
                        "freeze: devmatch seal failed for op '{s}' ({s} v{d}): {s} on '{s}'",
                        .{
                            grp.op_id,
                            grp.backend.endpointName(),
                            grp.contract_major,
                            @errorName(err),
                            conflict.first_name,
                        },
                    );
                }
                return Error.InvalidShape;
            };
            pending[gi].set = sealed_set;
        }

        // All groups sealed cleanly; commit atomically before freeing scratch array.
        for (self.groups.items, 0..) |*grp, gi| {
            if (grp.sealed_entries.len > 0) allocator.free(grp.sealed_entries);
            grp.sealed_entries = pending[gi].entries;
            grp.sealed_set = pending[gi].set;
        }
        allocator.free(pending);
    }

    /// Resolves all `request.requirements` into a heap-allocated `DispatchTable` using
    /// `devmatch.selectFiltered` + shared `checkCandidateAdmissible`.
    /// Caller (`ext.Registry.resolveDispatchTable`) verified `.frozen` and acquired the reader lease.
    pub fn resolve(
        self: *const KernelState,
        allocator: Allocator,
        request: ResolveRequest,
        lease_ctx: *anyopaque,
        lease_release: LeaseReleaseFn,
        comptime ErrSlot: type,
    ) Error!*DispatchTable {
        // Validate requirements: valid identifiers, no duplicate op_id.
        for (request.requirements, 0..) |req, ri| {
            validateIdent(req.op_id) catch {
                ErrSlot.setFmt("resolveDispatchTable: invalid requirement op_id", .{});
                return Error.InvalidShape;
            };
            for (request.requirements[ri + 1 ..]) |other| {
                if (std.mem.eql(u8, req.op_id, other.op_id)) {
                    ErrSlot.setFmt("resolveDispatchTable: duplicate requirement for op '{s}'", .{req.op_id});
                    return Error.InvalidShape;
                }
            }
        }

        // Validate recipe pins: valid names, no duplicate op_id, and every pin targets a requirement.
        for (request.recipe_pins, 0..) |pin, pi| {
            validateIdent(pin.op_id) catch {
                ErrSlot.setFmt("resolveDispatchTable: invalid recipe pin op_id", .{});
                return Error.InvalidShape;
            };
            devmatch.validateRecipeName(pin.entry_name) catch {
                ErrSlot.setFmt("resolveDispatchTable: invalid recipe pin entry_name '{s}'", .{pin.entry_name});
                return Error.InvalidShape;
            };
            for (request.recipe_pins[pi + 1 ..]) |other| {
                if (std.mem.eql(u8, pin.op_id, other.op_id)) {
                    ErrSlot.setFmt("resolveDispatchTable: duplicate recipe pin for op '{s}'", .{pin.op_id});
                    return Error.InvalidShape;
                }
            }
            var found_req = false;
            for (request.requirements) |req| {
                if (std.mem.eql(u8, req.op_id, pin.op_id)) {
                    found_req = true;
                    break;
                }
            }
            if (!found_req) {
                ErrSlot.setFmt("resolveDispatchTable: recipe pin references unrequested op '{s}'", .{pin.op_id});
                return Error.FunctionNotFound;
            }
        }

        const n_reqs = request.requirements.len;
        const resolved: []OwnedResolvedKernel = if (n_reqs > 0)
            allocator.alloc(OwnedResolvedKernel, n_reqs) catch return Error.OutOfMemory
        else
            &.{};
        var init_count: usize = 0;
        errdefer {
            for (resolved[0..init_count]) |*ent| {
                ent.deinit(allocator);
            }
            if (resolved.len > 0) allocator.free(resolved);
        }

        for (request.requirements, 0..) |req, ri| {
            const gi = self.findGroupIndex(req.op_id, req.min_contract.major, req.backend) orelse {
                ErrSlot.setFmt(
                    "resolveDispatchTable: no kernels registered for op '{s}' ({s} v{d})",
                    .{ req.op_id, req.backend.endpointName(), req.min_contract.major },
                );
                return Error.FunctionNotFound;
            };
            const grp = &self.groups.items[gi];
            const sealed_set = grp.sealed_set;

            var pin_name: ?[]const u8 = null;
            for (request.recipe_pins) |pin| {
                if (std.mem.eql(u8, pin.op_id, req.op_id)) {
                    pin_name = pin.entry_name;
                    break;
                }
            }

            var preflight_vetoes: u32 = 0;
            const chosen_idx: usize = if (pin_name) |wanted| blk: {
                const idx = sealed_set.findByName(wanted) orelse {
                    ErrSlot.setFmt(
                        "resolveDispatchTable: unknown recipe pin '{s}' for op '{s}' ({s} v{d})",
                        .{ wanted, req.op_id, req.backend.endpointName(), req.min_contract.major },
                    );
                    return Error.FunctionNotFound;
                };
                const cand = &grp.entries.items[idx];
                const outcome = devmatch.acceptsWithEndpoint(request.device, request.explicit_endpoint, &cand.target);
                if (!outcome.matched) {
                    ErrSlot.setFmt(
                        "resolveDispatchTable: recipe pin '{s}' for op '{s}' does not match device ({s})",
                        .{ wanted, req.op_id, outcome.mismatch_reason orelse "target mismatch" },
                    );
                    return Error.UnsupportedOperation;
                }
                switch (checkCandidateAdmissible(cand, req)) {
                    .ok => break :blk idx,
                    .contract_mismatch => {
                        ErrSlot.setFmt(
                            "resolveDispatchTable: recipe pin '{s}' for op '{s}' contract v{d}.{d} < required v{d}.{d}",
                            .{
                                wanted,
                                req.op_id,
                                cand.contract_version.major,
                                cand.contract_version.minor,
                                req.min_contract.major,
                                req.min_contract.minor,
                            },
                        );
                        return Error.UnsupportedOperation;
                    },
                    .preflight_failed => |err| {
                        ErrSlot.setFmt(
                            "resolveDispatchTable: recipe pin '{s}' for op '{s}' failed preflight ({s})",
                            .{ wanted, req.op_id, @errorName(err) },
                        );
                        return err;
                    },
                }
            } else blk: {
                const FilterCtx = struct {
                    entries: []const OwnedKernelEntry,
                    req: OpRequirement,
                    saw_contract_mismatch: bool = false,
                    preflight_vetoes: u32 = 0,
                    last_preflight_err: ?Error = null,

                    fn allowed(ctx: *@This(), idx: usize) bool {
                        return switch (checkCandidateAdmissible(&ctx.entries[idx], ctx.req)) {
                            .ok => true,
                            .contract_mismatch => {
                                ctx.saw_contract_mismatch = true;
                                return false;
                            },
                            .preflight_failed => |err| {
                                ctx.preflight_vetoes += 1;
                                if (ctx.last_preflight_err == null) ctx.last_preflight_err = err;
                                return false;
                            },
                        };
                    }
                };
                var fctx: FilterCtx = .{
                    .entries = grp.entries.items,
                    .req = req,
                };
                const idx = devmatch.selectFiltered(
                    sealed_set,
                    request.device,
                    request.explicit_endpoint,
                    &fctx,
                    FilterCtx.allowed,
                ) orelse {
                    if (fctx.last_preflight_err) |pe| {
                        ErrSlot.setFmt(
                            "resolveDispatchTable: all matching candidates for op '{s}' ({s}) failed preflight ({s})",
                            .{ req.op_id, req.backend.endpointName(), @errorName(pe) },
                        );
                        return pe;
                    }
                    if (fctx.saw_contract_mismatch) {
                        ErrSlot.setFmt(
                            "resolveDispatchTable: no matching candidate for op '{s}' satisfies contract >= v{d}.{d}",
                            .{ req.op_id, req.min_contract.major, req.min_contract.minor },
                        );
                        return Error.UnsupportedOperation;
                    }
                    ErrSlot.setFmt(
                        "resolveDispatchTable: no matching candidate for op '{s}' ({s} v{d}) on device",
                        .{ req.op_id, req.backend.endpointName(), req.min_contract.major },
                    );
                    return Error.FunctionNotFound;
                };
                preflight_vetoes = fctx.preflight_vetoes;
                break :blk idx;
            };

            resolved[ri] = OwnedResolvedKernel.initFrom(
                allocator,
                req.op_id,
                req.backend,
                &grp.entries.items[chosen_idx],
                pin_name != null,
                preflight_vetoes,
            ) catch return Error.OutOfMemory;
            init_count = ri + 1;
        }

        const table = allocator.create(DispatchTable) catch return Error.OutOfMemory;
        table.* = .{
            .allocator = allocator,
            .lease_ctx = lease_ctx,
            .lease_release = lease_release,
            .entries = resolved,
            .released = false,
            .owner_thread = if (comptime std.debug.runtime_safety) std.Thread.getCurrentId() else {},
        };
        return table;
    }
};
