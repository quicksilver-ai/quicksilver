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
//!   compatibility (`major == required.major && minor >= required.minor`), explicit kernel pins
//!   (unknown or non-matching pins fail closed), and `KernelBundle.preflight(backend)`.

const std = @import("std");
pub const devmatch = @import("quickdevice").devmatch;
pub const op_contract = @import("op_contract");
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

/// Distinguishes executable kernels from declarative capability-only preflight records.
/// `resolve()` only admits `.dispatchable` entries and refuses `.capability_only` entries.
pub const EntryKind = enum {
    dispatchable,
    capability_only,
};

/// Pure-value capability bitsets attached to a registered kernel entry (zero defaults).
/// Every field fails closed on empty/zero:
/// - `dtypes`: `op_contract.DTypeSet` (empty rejects every dtype; `DTypeSet.any` accepts all)
/// - `math_orders_mask`: bitmask over `MathOrder` (0 rejects every math order)
/// - `weight_formats_mask`: bitmask over `QuantFormat` (0 accepts `weight_format == null` only)
/// - `state_modes_mask`: bitmask over `llm.StateMode` (0 rejects every state mode)
pub const KernelCapabilities = struct {
    dtypes: op_contract.DTypeSet,
    math_orders_mask: u8,
    weight_formats_mask: u16,
    state_modes_mask: u8,
};

/// Value-only result returned by zero-allocation `ext.Registry.probeKernel`.
/// Holds no pointers into registry storage and is safe to inspect after dropping the reader lease.
pub const ProbeResult = struct {
    contract_version: ContractVersion,
    capabilities: KernelCapabilities,
};

/// Borrowed descriptor passed to `ext.Registry.registerKernel` while `.building`.
/// All strings, targets, and `KernelBundle` byte slices are deep-copied on registration.
/// Zero default values: callers must explicitly declare `kind` and `capabilities`.
pub const KernelDescriptor = struct {
    op_id: []const u8,
    contract_version: ContractVersion,
    backend: BackendKind,
    group_name: []const u8,
    entry: devmatch.Entry,
    kind: EntryKind,
    bundle: KernelBundle,
    capabilities: KernelCapabilities,
};

/// Single op requested during load-time `DispatchTable` resolution.
pub const OpRequirement = struct {
    op_id: []const u8,
    min_contract: ContractVersion,
    backend: BackendKind,
};

/// Explicit kernel pin naming a specific `devmatch.Entry.name` for `op_id`.
/// Unknown, non-matching, incompatible, or preflight-failing pins fail closed.
pub const KernelPin = struct {
    op_id: []const u8,
    entry_name: []const u8,
};

/// Load-time resolution request against a frozen `ext.Registry`.
/// Zero defaults: callers pass `explicit_endpoint` and `kernel_pins` explicitly.
pub const ResolveRequest = struct {
    device: *const devmatch.MatchProfile,
    explicit_endpoint: ?[]const u8,
    requirements: []const OpRequirement,
    kernel_pins: []const KernelPin,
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
    capabilities: KernelCapabilities,
    pinned: bool,
    preflight_vetoes: u32,
};

/// Callback supplied by `ext.Registry` to drop the reader lease held by a `DispatchTable`.
pub const LeaseReleaseFn = *const fn (ctx: *anyopaque) void;

// ── Owned Deep-Copy Helpers (internal to `quicksilver` core; not re-exported by `packages/quicksilver-core/root.zig`) ──

pub fn validateIdent(raw: []const u8) Error!void {
    if (raw.len == 0 or raw.len > MAX_IDENT_LEN) return Error.InvalidShape;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len != raw.len) return Error.InvalidShape;
    if (std.mem.indexOfScalar(u8, raw, 0) != null) return Error.InvalidShape;
}

pub fn checkOpId(raw: []const u8) Error!void {
    return validateIdent(raw);
}

pub fn checkDescriptor(desc: KernelDescriptor, comptime ErrSlot: type) Error!void {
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
    if (desc.kind == .capability_only) {
        if (desc.bundle.msl_source != null or
            desc.bundle.metallib_binary != null or
            desc.bundle.cuda_source != null or
            desc.bundle.ptx_source != null or
            desc.bundle.cubin_binary != null or
            desc.bundle.hip_source != null or
            desc.bundle.hsaco_binary != null)
        {
            ErrSlot.setFmt("registerKernel '{s}': capability_only entry must not carry kernel source or binary", .{desc.op_id});
            return Error.InvalidShape;
        }
    }
    desc.entry.target.validate() catch |err| {
        ErrSlot.setFmt(
            "registerKernel '{s}' entry '{s}': invalid devmatch target ({s})",
            .{ desc.op_id, desc.entry.name, @errorName(err) },
        );
        return Error.InvalidShape;
    };
}

pub fn checkResolveRequest(request: ResolveRequest, comptime ErrSlot: type) Error!void {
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

    for (request.kernel_pins, 0..) |pin, pi| {
        validateIdent(pin.op_id) catch {
            ErrSlot.setFmt("resolveDispatchTable: invalid kernel pin op_id", .{});
            return Error.InvalidShape;
        };
        devmatch.validateRecipeName(pin.entry_name) catch {
            ErrSlot.setFmt("resolveDispatchTable: invalid kernel pin entry_name '{s}'", .{pin.entry_name});
            return Error.InvalidShape;
        };
        for (request.kernel_pins[pi + 1 ..]) |other| {
            if (std.mem.eql(u8, pin.op_id, other.op_id)) {
                ErrSlot.setFmt("resolveDispatchTable: duplicate kernel pin for op '{s}'", .{pin.op_id});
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
            ErrSlot.setFmt("resolveDispatchTable: kernel pin references unrequested op '{s}'", .{pin.op_id});
            return Error.FunctionNotFound;
        }
    }
}

pub fn dupOptSlice(allocator: Allocator, src: ?[]const u8) Allocator.Error!?[]u8 {
    const s = src orelse return null;
    return try allocator.dupe(u8, s);
}

pub fn freeOptSlice(allocator: Allocator, src: ?[]u8) void {
    if (src) |s| allocator.free(s);
}

pub const OwnedKernelBundle = struct {
    fn_name_z: [:0]u8,
    msl_source: ?[]u8 = null,
    metallib_binary: ?[]u8 = null,
    cuda_source: ?[]u8 = null,
    ptx_source: ?[]u8 = null,
    cubin_binary: ?[]u8 = null,
    hip_source: ?[]u8 = null,
    hsaco_binary: ?[]u8 = null,
    math_mode: types.MathMode,

    pub fn cloneFrom(allocator: Allocator, src: KernelBundle) Allocator.Error!OwnedKernelBundle {
        var out: OwnedKernelBundle = .{
            .fn_name_z = try allocator.dupeSentinel(u8, src.fn_name_z, 0),
            .math_mode = src.math_mode,
        };
        errdefer out.deinit(allocator);

        out.msl_source = try dupOptSlice(allocator, src.msl_source);
        out.metallib_binary = try dupOptSlice(allocator, src.metallib_binary);
        out.cuda_source = try dupOptSlice(allocator, src.cuda_source);
        out.ptx_source = try dupOptSlice(allocator, src.ptx_source);
        out.cubin_binary = try dupOptSlice(allocator, src.cubin_binary);
        out.hip_source = try dupOptSlice(allocator, src.hip_source);
        out.hsaco_binary = try dupOptSlice(allocator, src.hsaco_binary);
        return out;
    }

    pub fn deinit(self: *OwnedKernelBundle, allocator: Allocator) void {
        allocator.free(self.fn_name_z);
        freeOptSlice(allocator, self.msl_source);
        freeOptSlice(allocator, self.metallib_binary);
        freeOptSlice(allocator, self.cuda_source);
        freeOptSlice(allocator, self.ptx_source);
        freeOptSlice(allocator, self.cubin_binary);
        freeOptSlice(allocator, self.hip_source);
        freeOptSlice(allocator, self.hsaco_binary);
        self.* = undefined;
    }

    pub fn asBundle(self: *const OwnedKernelBundle) KernelBundle {
        return .{
            .fn_name_z = self.fn_name_z,
            .msl_source = self.msl_source,
            .metallib_binary = self.metallib_binary,
            .cuda_source = self.cuda_source,
            .ptx_source = self.ptx_source,
            .cubin_binary = self.cubin_binary,
            .hip_source = self.hip_source,
            .hsaco_binary = self.hsaco_binary,
            .math_mode = self.math_mode,
        };
    }
};

pub const OwnedResolvedKernel = struct {
    op_id: []u8,
    group_name: []u8,
    entry_name: []u8,
    bundle: OwnedKernelBundle,
    view: ResolvedKernel,

    pub fn initFromParts(
        allocator: Allocator,
        op_id: []const u8,
        backend: BackendKind,
        group_name: []const u8,
        entry_name: []const u8,
        contract_version: ContractVersion,
        bundle: KernelBundle,
        capabilities: KernelCapabilities,
        pinned: bool,
        preflight_vetoes: u32,
    ) Allocator.Error!OwnedResolvedKernel {
        const owned_op = try allocator.dupe(u8, op_id);
        errdefer allocator.free(owned_op);

        const owned_group = try allocator.dupe(u8, group_name);
        errdefer allocator.free(owned_group);

        const owned_entry = try allocator.dupe(u8, entry_name);
        errdefer allocator.free(owned_entry);

        var owned_bundle = try OwnedKernelBundle.cloneFrom(allocator, bundle);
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
                .contract_version = contract_version,
                .backend = backend,
                .bundle = owned_bundle.asBundle(),
                .capabilities = capabilities,
                .pinned = pinned,
                .preflight_vetoes = preflight_vetoes,
            },
        };
    }

    pub fn deinit(self: *OwnedResolvedKernel, allocator: Allocator) void {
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

