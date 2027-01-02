//! `quicksilver.ext.Registry` — Custom Op Registry (Rev 4 + Option B lifecycle).
//!
//! Lifecycle & concurrency invariants:
//! - Heap-owned identity (`Registry.create(allocator)` -> `*Registry`, plus static `globalRegistry()`).
//!   `shutdown()` is fallible: it frees contents only and leaves `CLOSED_BIT` set so late racing
//!   readers observe `Error.Closed` without UAF. Infallible `deinit()` panics unconditionally if
//!   called on `globalRegistry()` or before `shutdown()` succeeded, then frees the struct.
//! - Explicit one-way phase (`building -> frozen`): `registerOp` runs only while `building`
//!   (`Error.Frozen` after `freeze()`); `invokeOp` runs only while `frozen` (`Error.NotFrozen`
//!   while `building`) with zero mutex acquisition on the hot path.
//! - No dynamic `qs_plugin_init` plugin loading (Option B): ops are registered directly in process
//!   before `freeze()`.
//! - Killable reader counter (`readers: u64`, bit 63 = `CLOSED_BIT`): every post-build entry point
//!   enters via CAS while `CLOSED_BIT` is clear and leaves via `fetchSub`. `shutdown()` CASes
//!   `0 -> CLOSED_BIT`, returning `Error.Busy` without freeing anything if any reader is live.
//! - Process-wide userdata holds (`g_userdata_holds` under `g_lib_mu`, P21, rev 4 + 7c):
//!   Every op with a non-null `userdata` holds `U -> (D?, holds)` once (even when `deinit == null`);
//!   the first non-null `D` is recorded, a different non-null `D` is refused, and `D(U)` runs outside
//!   all locks only when `holds` reaches 0. Registering `deinit != null` with `userdata == null` is
//!   refused (`Error.InvalidShape`); ops with `userdata == null` and `deinit == null` are untracked.
//! - Global registry stays permanently `Closed` after `shutdown()` (rev 4 addendum 7b), matching
//!   heap registries and the C header. Only a `builtin.is_test`-gated reset hook resets it for the
//!   serialized global-reset test.
//! - Exclusive image claims (`g_lib_images` under `g_lib_mu`, P26/P03): `dladdr` runs on every
//!   registered `invoke` and `deinit` code pointer; every non-host/non-libquicksilver image is
//!   exclusively claimed by the first registry that registers code from it (foreign images pinned
//!   via `RTLD_NOLOAD` before map mutation; failed pin refuses registration), and other registries
//!   get `Error.WrongRegistry` from any thread.
//! - Lock order: `build_mu -> mu -> g_lib_mu`. Forked children must not use the registry.

const std = @import("std");
const builtin = @import("builtin");
const cabi_error = @import("cabi_error");
const types = @import("../types.zig");
const plugin_boundary = @import("../plugin_boundary.zig");
const backend = @import("../backend/backend.zig");
const device = @import("../device.zig");
const encoder = @import("../encoder.zig");
const arena_mod = @import("../arena.zig");
const replay_mod = @import("../replay.zig");
const kg_registry = @import("../kernel_groups/registry.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;

pub const QS_PLUGIN_ABI_VERSION: u32 = 2;
pub const QS_OP_NAME_MAX: usize = 256;

/// Bitmask constants matching `QsBackendKind` (`1 << @intFromEnum(BackendKind)`).
pub const QS_BACKEND_MASK_METAL: u32 = 1 << @intFromEnum(backend.BackendKind.metal);
pub const QS_BACKEND_MASK_CUDA: u32 = 1 << @intFromEnum(backend.BackendKind.cuda);
pub const QS_BACKEND_MASK_HIP: u32 = 1 << @intFromEnum(backend.BackendKind.hip);
pub const QS_BACKEND_MASK_RDNA4: u32 = 1 << @intFromEnum(backend.BackendKind.rdna4_hsa);
pub const QS_BACKEND_MASK_ALL: u32 = QS_BACKEND_MASK_METAL | QS_BACKEND_MASK_CUDA | QS_BACKEND_MASK_HIP | QS_BACKEND_MASK_RDNA4;

/// Op capability flags (`QsOpDesc.flags`). Bit `1 << 3` (legacy override) is reserved and refused.
pub const QS_OP_FLAG_DETERMINISTIC: u32 = 1 << 0;
pub const QS_OP_FLAG_INPLACE: u32 = 1 << 1;
pub const QS_OP_FLAG_REPLAYABLE: u32 = 1 << 2;
const FORBIDDEN_OVERRIDE_FLAG_BIT: u32 = 1 << 3;

/// C-ABI tensor descriptor passed across custom-op boundaries (zero heap allocation).
pub const QsTensorView = extern struct {
    mtl_buf: ?*anyopaque = null,
    byte_offset: usize = 0,
    host_ptr: ?[*]u8 = null,
    inline_ptr: ?*const anyopaque = null,
    shape: [types.MAX_DIMS]i32 = @splat(0),
    strides: [types.MAX_DIMS]i64 = @splat(0),
    ndim: u8 = 0,
    dtype: u8 = @intFromEnum(types.DType.bfloat16),
    _pad: [6]u8 = @splat(0),

    pub fn fromTensor(t: types.Tensor) QsTensorView {
        return .{
            .mtl_buf = t.mtlBuf(),
            .byte_offset = t.byteOffset(),
            .host_ptr = t.hostPtr(),
            .inline_ptr = t.inlinePtr(),
            .shape = t.shape,
            .strides = t.strides,
            .ndim = t.ndim,
            .dtype = @intFromEnum(t.dtype),
        };
    }

    pub fn toTensor(self: QsTensorView) Error!types.Tensor {
        const dt = std.enums.fromInt(types.DType, self.dtype) orelse return Error.InvalidDType;
        return types.Tensor.fromExternalView(
            self.mtl_buf,
            self.byte_offset,
            self.host_ptr,
            self.inline_ptr,
            self.shape,
            self.strides,
            self.ndim,
            dt,
        );
    }
};

pub const QsOpInvokeFn = *const fn (ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int;
pub const QsOpDeinitFn = *const fn (userdata: ?*anyopaque) callconv(.c) void;

/// Maximum number of input / output tensors accepted by any registered op across both
/// `Registry.invokeOp` (`qs_ext_invoke_op`) and `Registry.invokeTensors`.
pub const MAX_OP_INPUTS: u32 = types.MAX_METAL_BUFFERS;
pub const MAX_OP_OUTPUTS: u32 = 16;

pub const QsOpDesc = extern struct {
    struct_size: u32 = @sizeOf(QsOpDesc),
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    backends_mask: u32 = QS_BACKEND_MASK_ALL,
    min_inputs: u32 = 0,
    max_inputs: u32 = MAX_OP_INPUTS,
    num_outputs: u32 = 1,
    /// Capability flags; default `0` requires explicit opt-in for `QS_OP_FLAG_DETERMINISTIC`
    /// and `QS_OP_FLAG_REPLAYABLE` (matches C zero-initialization).
    flags: u32 = 0,
    _pad: u32 = 0,
    /// Inline NUL-terminated UTF-8 op name (copy-by-value; no plugin pointer).
    name: [QS_OP_NAME_MAX]u8 = @splat(0),
    userdata: ?*anyopaque = null,
    invoke: ?QsOpInvokeFn = null,
    deinit: ?QsOpDeinitFn = null,

    pub fn encodeName(s: []const u8) [QS_OP_NAME_MAX]u8 {
        std.debug.assert(s.len < QS_OP_NAME_MAX);
        var buf: [QS_OP_NAME_MAX]u8 = @splat(0);
        const n = @min(s.len, QS_OP_NAME_MAX - 1);
        @memcpy(buf[0..n], s[0..n]);
        return buf;
    }
};

pub const QsOpContext = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    backend_kind: i32 = @intFromEnum(backend.BackendKind.metal),
    device_raw: ?*anyopaque = null,
    encoder_raw: ?*anyopaque = null,
    arena_raw: ?*anyopaque = null,
    replay_graph_raw: ?*anyopaque = null,
    inputs: ?[*]const QsTensorView = null,
    num_inputs: usize = 0,
    outputs: ?[*]QsTensorView = null,
    num_outputs: usize = 0,
    params_ptr: ?*const anyopaque = null,
    params_len: usize = 0,
    _reserved: ?*const anyopaque = null,
};

pub const Phase = enum(u8) {
    building = 0,
    frozen = 1,
};

/// File-private kernel-group state embedded inside `Registry` (`kernel_state`).
/// All methods are non-`pub` so external callers cannot bypass `Registry`'s `build_mu`,
/// phase (`building -> frozen`), or reader-lease discipline.
const OwnedKernelEntry = struct {
    group_name: []u8,
    contract_version: kg_registry.ContractVersion,
    entry_name: []u8,
    fallback: ?[]u8 = null,
    target: kg_registry.devmatch.Target,
    kind: kg_registry.EntryKind,
    bundle: kg_registry.OwnedKernelBundle,
    capabilities: kg_registry.KernelCapabilities,

    fn cloneFrom(allocator: Allocator, desc: kg_registry.KernelDescriptor) Allocator.Error!OwnedKernelEntry {
        const group_name = try allocator.dupe(u8, desc.group_name);
        errdefer allocator.free(group_name);

        const entry_name = try allocator.dupe(u8, desc.entry.name);
        errdefer allocator.free(entry_name);

        const fallback = try kg_registry.dupOptSlice(allocator, desc.entry.fallback);
        errdefer kg_registry.freeOptSlice(allocator, fallback);

        var target = try desc.entry.target.clone(allocator);
        errdefer target.deinit(allocator);

        var bundle = try kg_registry.OwnedKernelBundle.cloneFrom(allocator, desc.bundle);
        errdefer bundle.deinit(allocator);

        return .{
            .group_name = group_name,
            .contract_version = desc.contract_version,
            .entry_name = entry_name,
            .fallback = fallback,
            .target = target,
            .kind = desc.kind,
            .bundle = bundle,
            .capabilities = desc.capabilities,
        };
    }

    fn deinit(self: *OwnedKernelEntry, allocator: Allocator) void {
        allocator.free(self.group_name);
        allocator.free(self.entry_name);
        kg_registry.freeOptSlice(allocator, self.fallback);
        self.target.deinit(allocator);
        self.bundle.deinit(allocator);
        self.* = undefined;
    }

    fn toDevmatchEntry(self: *const OwnedKernelEntry) kg_registry.devmatch.Entry {
        return .{
            .name = self.entry_name,
            .fallback = self.fallback,
            .target = self.target,
        };
    }
};

const KernelGroup = struct {
    op_id: []u8,
    contract_major: u16,
    backend: backend.BackendKind,
    entries: std.ArrayListUnmanaged(OwnedKernelEntry) = .empty,
    sealed_entries: []kg_registry.devmatch.Entry = &.{},
    sealed_set: kg_registry.devmatch.SealedSet = .{ .entries = &.{} },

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

    fn matchesKey(self: *const KernelGroup, op_id: []const u8, contract_major: u16, bk: backend.BackendKind) bool {
        return self.contract_major == contract_major and
            self.backend == bk and
            std.mem.eql(u8, self.op_id, op_id);
    }
};

const AdmissibilityResult = union(enum) {
    ok,
    not_dispatchable,
    contract_mismatch,
    preflight_failed: Error,
};

fn checkCandidateAdmissible(cand: *const OwnedKernelEntry, req: kg_registry.OpRequirement) AdmissibilityResult {
    if (cand.kind != .dispatchable) {
        return .not_dispatchable;
    }
    if (!cand.contract_version.isCompatibleWith(req.min_contract)) {
        return .contract_mismatch;
    }
    cand.bundle.asBundle().preflight(req.backend) catch |err| {
        return .{ .preflight_failed = err };
    };
    return .ok;
}

const KernelState = struct {
    groups: std.ArrayListUnmanaged(KernelGroup) = .empty,

    fn deinit(self: *KernelState, allocator: Allocator) void {
        for (self.groups.items) |*g| {
            g.deinit(allocator);
        }
        self.groups.deinit(allocator);
        self.* = .{};
    }

    fn kernelCount(self: *const KernelState) usize {
        var total: usize = 0;
        for (self.groups.items) |*g| {
            total += g.entries.items.len;
        }
        return total;
    }

    fn findGroupIndex(self: *const KernelState, op_id: []const u8, contract_major: u16, bk: backend.BackendKind) ?usize {
        for (self.groups.items, 0..) |*g, idx| {
            if (g.matchesKey(op_id, contract_major, bk)) return idx;
        }
        return null;
    }

    fn register(
        self: *KernelState,
        allocator: Allocator,
        desc: kg_registry.KernelDescriptor,
        comptime ErrSlot: type,
    ) Error!void {
        try kg_registry.checkDescriptor(desc, ErrSlot);

        if (self.findGroupIndex(desc.op_id, desc.contract_version.major, desc.backend)) |gi| {
            const grp = &self.groups.items[gi];
            grp.entries.ensureUnusedCapacity(allocator, 1) catch return Error.OutOfMemory;
            const owned = OwnedKernelEntry.cloneFrom(allocator, desc) catch return Error.OutOfMemory;
            grp.entries.appendAssumeCapacity(owned);
            return;
        }

        self.groups.ensureUnusedCapacity(allocator, 1) catch return Error.OutOfMemory;
        const owned_op = allocator.dupe(u8, desc.op_id) catch return Error.OutOfMemory;
        var grp: KernelGroup = .{
            .op_id = owned_op,
            .contract_major = desc.contract_version.major,
            .backend = desc.backend,
        };
        errdefer grp.deinit(allocator);

        grp.entries.ensureUnusedCapacity(allocator, 1) catch return Error.OutOfMemory;
        const owned = OwnedKernelEntry.cloneFrom(allocator, desc) catch return Error.OutOfMemory;
        grp.entries.appendAssumeCapacity(owned);
        self.groups.appendAssumeCapacity(grp);
    }

    fn sealAll(
        self: *KernelState,
        allocator: Allocator,
        comptime ErrSlot: type,
    ) Error!void {
        const dm = kg_registry.devmatch;
        const n_groups = self.groups.items.len;
        if (n_groups == 0) return;

        const PendingSeal = struct {
            entries: []dm.Entry,
            set: dm.SealedSet,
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
            const slice = allocator.alloc(dm.Entry, grp.entries.items.len) catch return Error.OutOfMemory;
            pending[gi] = .{ .entries = slice, .set = .{ .entries = &.{} } };
            built_count = gi + 1;

            for (grp.entries.items, 0..) |*ent, ei| {
                slice[ei] = ent.toDevmatchEntry();
            }

            var conflict: dm.SealConflict = undefined;
            const sealed_set = dm.seal(slice, &conflict) catch |err| {
                const detail = dm.describeSealConflict(allocator, conflict) catch return Error.OutOfMemory;
                defer allocator.free(detail);
                ErrSlot.setFmt(
                    "freeze: devmatch seal failed for op '{s}' ({s} v{d}): {s}: {s}",
                    .{
                        grp.op_id,
                        grp.backend.endpointName(),
                        grp.contract_major,
                        @errorName(err),
                        detail,
                    },
                );
                return Error.InvalidShape;
            };
            pending[gi].set = sealed_set;
        }

        for (self.groups.items, 0..) |*grp, gi| {
            if (grp.sealed_entries.len > 0) allocator.free(grp.sealed_entries);
            grp.sealed_entries = pending[gi].entries;
            grp.sealed_set = pending[gi].set;
        }
        allocator.free(pending);
    }

    fn resolve(
        self: *const KernelState,
        allocator: Allocator,
        request: kg_registry.ResolveRequest,
        lease_ctx: *anyopaque,
        lease_release: kg_registry.LeaseReleaseFn,
        comptime ErrSlot: type,
    ) Error!*kg_registry.DispatchTable {
        const dm = kg_registry.devmatch;
        try kg_registry.checkResolveRequest(request, ErrSlot);

        const n_reqs = request.requirements.len;
        const resolved: []kg_registry.OwnedResolvedKernel = if (n_reqs > 0)
            allocator.alloc(kg_registry.OwnedResolvedKernel, n_reqs) catch return Error.OutOfMemory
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
            for (request.kernel_pins) |pin| {
                if (std.mem.eql(u8, pin.op_id, req.op_id)) {
                    pin_name = pin.entry_name;
                    break;
                }
            }

            var preflight_vetoes: u32 = 0;
            const chosen_idx: usize = if (pin_name) |wanted| blk: {
                const idx = sealed_set.findByName(wanted) orelse {
                    ErrSlot.setFmt(
                        "resolveDispatchTable: unknown kernel pin '{s}' for op '{s}' ({s} v{d})",
                        .{ wanted, req.op_id, req.backend.endpointName(), req.min_contract.major },
                    );
                    return Error.FunctionNotFound;
                };
                const cand = &grp.entries.items[idx];
                const outcome = dm.acceptsWithEndpoint(request.device, request.explicit_endpoint, &cand.target);
                if (!outcome.matched) {
                    ErrSlot.setFmt(
                        "resolveDispatchTable: kernel pin '{s}' for op '{s}' does not match device ({s})",
                        .{ wanted, req.op_id, outcome.mismatch_reason orelse "target mismatch" },
                    );
                    return Error.UnsupportedOperation;
                }
                switch (checkCandidateAdmissible(cand, req)) {
                    .ok => break :blk idx,
                    .not_dispatchable => {
                        ErrSlot.setFmt(
                            "resolveDispatchTable: kernel pin '{s}' for op '{s}' is capability_only and not dispatchable",
                            .{ wanted, req.op_id },
                        );
                        return Error.UnsupportedOperation;
                    },
                    .contract_mismatch => {
                        ErrSlot.setFmt(
                            "resolveDispatchTable: kernel pin '{s}' for op '{s}' contract v{d}.{d} < required v{d}.{d}",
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
                            "resolveDispatchTable: kernel pin '{s}' for op '{s}' failed preflight ({s})",
                            .{ wanted, req.op_id, @errorName(err) },
                        );
                        return err;
                    },
                }
            } else blk: {
                const FilterCtx = struct {
                    entries: []const OwnedKernelEntry,
                    req: kg_registry.OpRequirement,
                    saw_contract_mismatch: bool = false,
                    preflight_vetoes: u32 = 0,
                    last_preflight_err: ?Error = null,

                    fn allowed(ctx: *@This(), idx: usize) bool {
                        return switch (checkCandidateAdmissible(&ctx.entries[idx], ctx.req)) {
                            .ok => true,
                            .not_dispatchable => false,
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
                const idx = dm.selectFiltered(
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

            const chosen = &grp.entries.items[chosen_idx];
            resolved[ri] = kg_registry.OwnedResolvedKernel.initFromParts(
                allocator,
                req.op_id,
                req.backend,
                chosen.group_name,
                chosen.entry_name,
                chosen.contract_version,
                chosen.bundle.asBundle(),
                chosen.capabilities,
                pin_name != null,
                preflight_vetoes,
            ) catch return Error.OutOfMemory;
            init_count = ri + 1;
        }

        const table = allocator.create(kg_registry.DispatchTable) catch return Error.OutOfMemory;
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

    fn hasMatchingBackend(
        self: *const KernelState,
        dev_profile: *const kg_registry.devmatch.MatchProfile,
        explicit_endpoint: ?[]const u8,
        bk: backend.BackendKind,
    ) Error!bool {
        const dm = kg_registry.devmatch;
        for (self.groups.items) |*grp| {
            if (grp.backend != bk) continue;
            const sealed_set: dm.SealedSet = .{ .entries = grp.sealed_entries };
            const FilterCtx = struct {
                entries: []const OwnedKernelEntry,
                bk: backend.BackendKind,
                fn allowed(ctx: *@This(), idx: usize) bool {
                    const cand = &ctx.entries[idx];
                    if (cand.kind == .dispatchable) {
                        cand.bundle.asBundle().preflight(ctx.bk) catch return false;
                    }
                    return true;
                }
            };
            var fctx: FilterCtx = .{ .entries = grp.entries.items, .bk = bk };
            if (dm.selectFiltered(sealed_set, dev_profile, explicit_endpoint, &fctx, FilterCtx.allowed) != null) {
                return true;
            }
        }
        return false;
    }

    fn probeKernel(
        self: *const KernelState,
        dev_profile: *const kg_registry.devmatch.MatchProfile,
        explicit_endpoint: ?[]const u8,
        req: kg_registry.OpRequirement,
    ) Error!?kg_registry.ProbeResult {
        const dm = kg_registry.devmatch;
        kg_registry.checkOpId(req.op_id) catch return Error.InvalidShape;
        const grp_idx = self.findGroupIndex(req.op_id, req.min_contract.major, req.backend) orelse return null;
        const grp = &self.groups.items[grp_idx];
        const sealed_set: dm.SealedSet = .{ .entries = grp.sealed_entries };
        const DispatchableFilterCtx = struct {
            entries: []const OwnedKernelEntry,
            req: kg_registry.OpRequirement,

            fn allowed(ctx: *@This(), idx: usize) bool {
                return checkCandidateAdmissible(&ctx.entries[idx], ctx.req) == .ok;
            }
        };
        const CapabilityFilterCtx = struct {
            entries: []const OwnedKernelEntry,
            min_contract: kg_registry.ContractVersion,

            fn allowed(ctx: *@This(), idx: usize) bool {
                const cand = &ctx.entries[idx];
                return cand.kind == .capability_only and
                    cand.contract_version.isCompatibleWith(ctx.min_contract);
            }
        };
        var fctx_disp: DispatchableFilterCtx = .{
            .entries = grp.entries.items,
            .req = req,
        };
        var fctx_cap: CapabilityFilterCtx = .{
            .entries = grp.entries.items,
            .min_contract = req.min_contract,
        };
        const chosen_idx = dm.selectFiltered(
            sealed_set,
            dev_profile,
            explicit_endpoint,
            &fctx_disp,
            DispatchableFilterCtx.allowed,
        ) orelse dm.selectFiltered(
            sealed_set,
            dev_profile,
            explicit_endpoint,
            &fctx_cap,
            CapabilityFilterCtx.allowed,
        ) orelse return null;
        const chosen = &grp.entries.items[chosen_idx];
        return .{
            .contract_version = chosen.contract_version,
            .capabilities = chosen.capabilities,
        };
    }
};

const OpEntry = struct {
    name_z: [:0]u8,
    backends_mask: u32,
    min_inputs: u32,
    max_inputs: u32,
    num_outputs: u32,
    flags: u32,
    userdata: ?*anyopaque,
    invoke: QsOpInvokeFn,
    deinit: ?QsOpDeinitFn,
    invoke_image_base: usize = 0,
    deinit_image_base: usize = 0,
};

// ── Thread-Local Registry Error Detail (Shared `cabi_error.Slot`) ────────────

/// Opaque tag identifying the `ext` C-ABI last-error slot (shared with `packages/quicksilver-core/c_abi.zig`).
pub const ExtCabiErrorTag = struct {};

/// Shared thread-local last-error slot for `ext` and the custom-op registry.
pub const Err = cabi_error.Slot(ExtCabiErrorTag, 1024);

pub fn clearLastRegistryError() void {
    Err.clear();
}

pub fn setLastRegistryErrorMsg(msg: []const u8) void {
    Err.set(msg);
}

fn setLastRegistryErrorFmt(comptime fmt: []const u8, args: anytype) void {
    Err.setFmt(fmt, args);
}

pub fn lastRegistryError() [:0]const u8 {
    return Err.getCString()[0..Err.get().len :0];
}

// ── Process-Wide Image Claims & Userdata Hold Counts (`g_lib_mu`) ────────────
// Lock order: `build_mu -> mu -> g_lib_mu`.

const ImageClaim = struct {
    owner: *Registry,
    holds: usize,
};

const UserdataHold = struct {
    deinit_fn: ?QsOpDeinitFn,
    holds: usize,
};

const ResolvedCodeImage = struct {
    image_base: usize = 0,
    fname: ?[*:0]const u8 = null,
};

var g_lib_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_lib_images: std.AutoHashMapUnmanaged(usize, ImageClaim) = .empty;
var g_userdata_holds: std.AutoHashMapUnmanaged(usize, UserdataHold) = .empty;
var g_exempt_init_done: bool = false;
var g_self_image_base: usize = 0;
var g_main_image_base: usize = 0;

fn ensureExemptImagesLocked() void {
    if (g_exempt_init_done) return;
    g_exempt_init_done = true;
    const si = plugin_boundary.selfImage();
    g_self_image_base = si.self_base;
    g_main_image_base = si.main_base;
}

fn isExemptImageLocked(image_base: usize) bool {
    ensureExemptImagesLocked();
    return image_base != 0 and (image_base == g_self_image_base or image_base == g_main_image_base);
}

fn resolveVerifiedCodeImage(code_ptr: *const anyopaque) Error!ResolvedCodeImage {
    const img = try plugin_boundary.acceptCodeInResolvedImage(@intFromPtr(code_ptr));
    return .{
        .image_base = img.base,
        .fname = img.fname,
    };
}

fn releaseAllImagesOwnedBy(reg: *Registry) void {
    _ = std.c.pthread_mutex_lock(&g_lib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);
    while (true) {
        var found: ?usize = null;
        var it = g_lib_images.iterator();
        while (it.next()) |ent| {
            if (ent.value_ptr.owner == reg) {
                found = ent.key_ptr.*;
                break;
            }
        }
        const key = found orelse break;
        _ = g_lib_images.remove(key);
    }
}

const OpClaimResult = struct {
    invoke_claimed_base: usize = 0,
    deinit_claimed_base: usize = 0,
};

/// Atomically verifies and claims non-exempt code images (`invoke` + optional `deinit`) and
/// acquires the process-wide userdata hold under `g_lib_mu` (Rev 4 P21 + 7c):
/// - Newly claimed foreign images are pinned via `dlopen(RTLD_NOLOAD)` BEFORE any map mutation
///   so a failed pin leaves zero global state modified (no rollback window).
/// - Every op with non-null `userdata` holds `U -> (D?, holds)` once, even when `deinit == null`.
/// - First non-null `D` is recorded; a different non-null `D` for the same `U` is refused.
/// - Null `userdata` is never tracked in `g_userdata_holds` (and `deinit != null` with null
///   `userdata` is already refused in `registerOp`).
fn acquireOpClaimsAndUserdata(
    reg: *Registry,
    invoke_img: ResolvedCodeImage,
    deinit_img: ResolvedCodeImage,
    deinit_fn: ?QsOpDeinitFn,
    userdata: ?*anyopaque,
) Error!OpClaimResult {
    // Pass 1: inspect whether either non-exempt image needs a fresh `RTLD_NOLOAD` pin (no mutation).
    var need_pin_inv: ?[*:0]const u8 = null;
    var need_pin_dei: ?[*:0]const u8 = null;
    {
        _ = std.c.pthread_mutex_lock(&g_lib_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);

        const inv_claim_base: usize = if (invoke_img.image_base != 0 and !isExemptImageLocked(invoke_img.image_base)) invoke_img.image_base else 0;
        const dei_claim_base: usize = if (deinit_img.image_base != 0 and !isExemptImageLocked(deinit_img.image_base)) deinit_img.image_base else 0;

        if (inv_claim_base != 0) {
            if (g_lib_images.get(inv_claim_base)) |c| {
                if (c.owner != reg) {
                    const img_name: []const u8 = if (invoke_img.fname) |f| std.mem.span(f) else "<unknown>";
                    setLastRegistryErrorFmt(
                        "invoke code pointer belongs to image '{s}' (0x{x}) owned by another registry",
                        .{ img_name, inv_claim_base },
                    );
                    return Error.WrongRegistry;
                }
            } else {
                need_pin_inv = invoke_img.fname orelse {
                    setLastRegistryErrorFmt("cannot pin foreign invoke image 0x{x}: missing filename", .{inv_claim_base});
                    return Error.PluginLoadFailed;
                };
            }
        }
        if (dei_claim_base != 0 and dei_claim_base != inv_claim_base) {
            if (g_lib_images.get(dei_claim_base)) |c| {
                if (c.owner != reg) {
                    const img_name: []const u8 = if (deinit_img.fname) |f| std.mem.span(f) else "<unknown>";
                    setLastRegistryErrorFmt(
                        "deinit code pointer belongs to image '{s}' (0x{x}) owned by another registry",
                        .{ img_name, dei_claim_base },
                    );
                    return Error.WrongRegistry;
                }
            } else {
                need_pin_dei = deinit_img.fname orelse {
                    setLastRegistryErrorFmt("cannot pin foreign deinit image 0x{x}: missing filename", .{dei_claim_base});
                    return Error.PluginLoadFailed;
                };
            }
        }
    }

    // Pin outside `g_lib_mu` before committing any claims or userdata holds (P03).
    if (need_pin_inv) |fname| {
        plugin_boundary.pinImage(.{ .base = invoke_img.image_base, .fname = fname }) catch {
            setLastRegistryErrorFmt("failed to pin foreign invoke image '{s}' via RTLD_NOLOAD", .{std.mem.span(fname)});
            return Error.PluginLoadFailed;
        };
    }
    if (need_pin_dei) |fname| {
        plugin_boundary.pinImage(.{ .base = deinit_img.image_base, .fname = fname }) catch {
            setLastRegistryErrorFmt("failed to pin foreign deinit image '{s}' via RTLD_NOLOAD", .{std.mem.span(fname)});
            return Error.PluginLoadFailed;
        };
    }

    // Pass 2: validate ownership + userdata consistency and commit everything under one lock hold.
    var res: OpClaimResult = .{};
    _ = std.c.pthread_mutex_lock(&g_lib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);

    const inv_claim_base: usize = if (invoke_img.image_base != 0 and !isExemptImageLocked(invoke_img.image_base)) invoke_img.image_base else 0;
    const dei_claim_base: usize = if (deinit_img.image_base != 0 and !isExemptImageLocked(deinit_img.image_base)) deinit_img.image_base else 0;

    if (inv_claim_base != 0) {
        if (g_lib_images.get(inv_claim_base)) |c| {
            if (c.owner != reg) {
                const img_name: []const u8 = if (invoke_img.fname) |f| std.mem.span(f) else "<unknown>";
                setLastRegistryErrorFmt(
                    "invoke code pointer belongs to image '{s}' (0x{x}) owned by another registry",
                    .{ img_name, inv_claim_base },
                );
                return Error.WrongRegistry;
            }
        }
    }
    if (dei_claim_base != 0) {
        if (g_lib_images.get(dei_claim_base)) |c| {
            if (c.owner != reg) {
                const img_name: []const u8 = if (deinit_img.fname) |f| std.mem.span(f) else "<unknown>";
                setLastRegistryErrorFmt(
                    "deinit code pointer belongs to image '{s}' (0x{x}) owned by another registry",
                    .{ img_name, dei_claim_base },
                );
                return Error.WrongRegistry;
            }
        }
    }

    if (userdata) |ud| {
        const ud_key: usize = @intFromPtr(ud);
        if (g_userdata_holds.get(ud_key)) |existing| {
            if (existing.deinit_fn) |prev_dfn| {
                if (deinit_fn) |dfn| {
                    if (prev_dfn != dfn) {
                        setLastRegistryErrorFmt(
                            "userdata 0x{x} is already registered with a different deinit function",
                            .{ud_key},
                        );
                        return Error.UnsupportedOperation;
                    }
                }
            }
        }
    }

    g_lib_images.ensureUnusedCapacity(std.heap.c_allocator, 2) catch {
        setLastRegistryErrorFmt("out of memory reserving image claim table", .{});
        return Error.OutOfMemory;
    };
    if (userdata != null) {
        g_userdata_holds.ensureUnusedCapacity(std.heap.c_allocator, 1) catch {
            setLastRegistryErrorFmt("out of memory reserving userdata hold table", .{});
            return Error.OutOfMemory;
        };
    }

    if (inv_claim_base != 0) {
        if (g_lib_images.getPtr(inv_claim_base)) |c| {
            c.holds += 1;
        } else {
            g_lib_images.putAssumeCapacity(inv_claim_base, .{
                .owner = reg,
                .holds = 1,
            });
        }
        res.invoke_claimed_base = inv_claim_base;
    }
    if (dei_claim_base != 0) {
        if (g_lib_images.getPtr(dei_claim_base)) |c| {
            c.holds += 1;
        } else {
            g_lib_images.putAssumeCapacity(dei_claim_base, .{
                .owner = reg,
                .holds = 1,
            });
        }
        res.deinit_claimed_base = dei_claim_base;
    }

    if (userdata) |ud| {
        const ud_key: usize = @intFromPtr(ud);
        if (g_userdata_holds.getPtr(ud_key)) |existing| {
            existing.holds += 1;
            if (existing.deinit_fn == null and deinit_fn != null) {
                existing.deinit_fn = deinit_fn;
            }
        } else {
            g_userdata_holds.putAssumeCapacity(ud_key, .{
                .deinit_fn = deinit_fn,
                .holds = 1,
            });
        }
    }
    return res;
}

/// Drops one process-wide hold for non-null `userdata`. Returns the recorded `deinit_fn` ONLY
/// when the global hold count reaches 0 so the caller runs `deinit_fn(userdata)` outside all locks.
fn releaseUserdataHold(_: ?QsOpDeinitFn, userdata: ?*anyopaque) ?QsOpDeinitFn {
    const ud = userdata orelse return null;
    const ud_key: usize = @intFromPtr(ud);

    _ = std.c.pthread_mutex_lock(&g_lib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);

    const existing = g_userdata_holds.getPtr(ud_key) orelse return null;
    if (existing.holds > 1) {
        existing.holds -= 1;
        return null;
    }
    const recorded_dfn = existing.deinit_fn;
    _ = g_userdata_holds.remove(ud_key);
    return recorded_dfn;
}

/// Thread-safe, phase-disciplined runtime registry for custom ops.
pub const Registry = struct {
    pub const CLOSED_BIT: u64 = @as(u64, 1) << 63;

    allocator: Allocator,
    is_global: bool = false,
    build_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    phase_state: std.atomic.Value(Phase) = .init(.building),
    readers: std.atomic.Value(u64) = .init(0),
    ops: std.StringArrayHashMapUnmanaged(OpEntry) = .empty,
    kernel_state: KernelState = .{},
    require_deterministic: bool = false,

    /// Heap-allocates a new `Registry` in `.building` phase.
    /// Caller tears down contents with `try reg.shutdown()` and frees the struct with infallible
    /// `reg.deinit()` after `shutdown()` succeeded and all threads that can reach `reg` have joined.
    pub fn create(allocator: Allocator) Error!*Registry {
        const reg = allocator.create(Registry) catch return Error.OutOfMemory;
        reg.* = .{
            .allocator = allocator,
            .is_global = false,
        };
        return reg;
    }

    /// Returns the current lifecycle phase (`.building` or `.frozen`).
    pub fn phase(self: *const Registry) Phase {
        return self.phase_state.load(.acquire);
    }

    /// Returns the current active reader count (excluding `CLOSED_BIT`).
    pub fn activeReaderCount(self: *const Registry) u64 {
        return self.readers.load(.acquire) & ~CLOSED_BIT;
    }

    fn isClosed(self: *const Registry) bool {
        return (self.readers.load(.acquire) & CLOSED_BIT) != 0;
    }

    /// Test-only helper exposing `CLOSED_BIT` inspection without widening the public API.
    pub fn isClosedForTest(self: *const Registry) bool {
        if (!builtin.is_test) @compileError("isClosedForTest is test-only");
        return self.isClosed();
    }

    fn enterReader(self: *Registry) Error!void {
        var cur = self.readers.load(.monotonic);
        while (true) {
            if ((cur & CLOSED_BIT) != 0) return Error.Closed;
            if (self.readers.cmpxchgWeak(cur, cur + 1, .acquire, .monotonic)) |actual| {
                cur = actual;
            } else {
                return;
            }
        }
    }

    fn leaveReader(self: *Registry) void {
        const prev = self.readers.fetchSub(1, .release);
        std.debug.assert((prev & ~CLOSED_BIT) > 0);
    }

    fn enterFallibleReader(self: *Registry, op_label: []const u8) Error!void {
        self.enterReader() catch {
            setLastRegistryErrorFmt("{s}: registry is closed", .{op_label});
            return Error.Closed;
        };
    }

    fn enterFrozenReader(self: *Registry, op_label: []const u8) Error!void {
        try self.enterFallibleReader(op_label);
        if (self.phase_state.load(.acquire) != .frozen) {
            self.leaveReader();
            setLastRegistryErrorFmt("{s}: registry is not frozen; call freeze() before invoking ops", .{op_label});
            return Error.NotFrozen;
        }
    }

    /// Commits build-phase registrations (sealing all registered kernel-group `devmatch` sets)
    /// and transitions one-way to `.frozen`. Fails closed on any `devmatch.seal` conflict,
    /// keeping the registry in `.building`. Idempotent if already `.frozen`.
    pub fn freeze(self: *Registry) Error!void {
        clearLastRegistryError();
        try self.enterFallibleReader("freeze");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);
        if (self.phase_state.load(.acquire) == .frozen) return;
        try self.kernel_state.sealAll(self.allocator, Err);
        self.phase_state.store(.frozen, .release);
    }

    /// Phase 1 of fallible registry shutdown (T01): CASes `readers` from `0` to `CLOSED_BIT`.
    /// If any reader or build call is live, returns `Error.Busy` without modifying or freeing any
    /// state. If already closed, returns `Error.Closed`. On success, caller MUST invoke
    /// `finishShutdownContent()` (optionally after quiescing GPU streams/handlers first).
    pub fn beginShutdown(self: *Registry) Error!void {
        clearLastRegistryError();
        if (self.readers.cmpxchgStrong(0, CLOSED_BIT, .acq_rel, .acquire)) |observed| {
            if ((observed & CLOSED_BIT) != 0) {
                setLastRegistryErrorFmt("registry is already closed", .{});
                return Error.Closed;
            }
            setLastRegistryErrorFmt("registry is busy: active readers prevent shutdown", .{});
            return Error.Busy;
        }
    }

    /// Phase 2 of registry shutdown (T01): drops userdata holds in LIFO order (running
    /// `deinit_fn(userdata)` outside locks at zero), tears down `kernel_state`, releases image
    /// ownership claims, and frees op entries without unloading mapped images.
    /// Precondition: `beginShutdown()` succeeded on `self` (`readers == CLOSED_BIT`).
    pub fn finishShutdownContent(self: *Registry) void {
        std.debug.assert(self.readers.load(.acquire) == CLOSED_BIT);

        // 1. Drop userdata holds in LIFO order; run `deinit_fn(userdata)` outside locks at zero.
        const values = self.ops.values();
        var op_idx: usize = values.len;
        while (op_idx > 0) {
            op_idx -= 1;
            if (releaseUserdataHold(values[op_idx].deinit, values[op_idx].userdata)) |dfn| {
                dfn(values[op_idx].userdata);
            }
        }

        // 2. Tear down private Step-2 kernel-group state.
        self.kernel_state.deinit(self.allocator);

        // 3. Release process-wide image ownership claims belonging to this registry.
        releaseAllImagesOwnedBy(self);

        // 4. Free op entries and container. Never unload mapped images.
        for (values) |ent| {
            self.allocator.free(ent.name_z);
        }
        self.ops.deinit(self.allocator);
        self.ops = .empty;

        // 5. Both heap and global registries remain permanently CLOSED after `shutdown()` (rev 4
        //    addendum 7b). Heap registries are freed via `deinit()` after threads join.
    }

    /// Combined fallible content teardown and deallocation (for standalone/heap registries).
    pub fn shutdown(self: *Registry) Error!void {
        try self.beginShutdown();
        self.finishShutdownContent();
    }

    /// Infallibly frees a heap-allocated `Registry` struct after `shutdown()` has succeeded and
    /// all threads that can reach `self` have joined. Panics in all build modes (including
    /// ReleaseFast) if called on `globalRegistry()` or before a successful `shutdown()`.
    pub fn deinit(self: *Registry) void {
        if (self.is_global) {
            @panic("Registry.deinit() must not be called on globalRegistry()");
        }
        if (self.readers.load(.acquire) != CLOSED_BIT) {
            @panic("Registry.deinit() requires a successful shutdown() with zero live readers first");
        }
        _ = std.c.pthread_mutex_destroy(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.build_mu);
        self.allocator.destroy(self);
    }

    /// Registers a custom op from a foreign/C pointer by copying through `plugin_boundary.copyInExact`
    /// FIRST (reading only the leading 4-byte `struct_size` before touching any further bytes).
    pub fn registerOpPtr(self: *Registry, raw_desc: ?*const anyopaque) Error!void {
        clearLastRegistryError();
        const copied = plugin_boundary.copyInExact(QsOpDesc, raw_desc) catch {
            const DescHeader = extern struct {
                struct_size: u32 = 0,
                abi_version: u32 = 0,
            };
            if (plugin_boundary.copyIn(DescHeader, raw_desc, @sizeOf(DescHeader))) |hdr| {
                setLastRegistryErrorFmt(
                    "op ABI/struct mismatch: size={d} (expected {d}), abi={d} (expected {d})",
                    .{ hdr.struct_size, @sizeOf(QsOpDesc), hdr.abi_version, QS_PLUGIN_ABI_VERSION },
                );
            } else |_| {
                setLastRegistryErrorFmt(
                    "op ABI/struct mismatch: invalid or truncated QsOpDesc pointer (expected size {d}, abi {d})",
                    .{ @sizeOf(QsOpDesc), QS_PLUGIN_ABI_VERSION },
                );
            }
            return Error.PluginAbiMismatch;
        };
        return self.registerOp(copied);
    }

    /// Registers a custom op while the registry is `.building`.
    pub fn registerOp(self: *Registry, desc: QsOpDesc) Error!void {
        clearLastRegistryError();
        try self.enterFallibleReader("registerOp");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);

        if (self.phase_state.load(.acquire) != .building) {
            setLastRegistryErrorFmt("cannot register op after freeze()", .{});
            return Error.Frozen;
        }
        plugin_boundary.acceptStruct(QsOpDesc, desc.struct_size, desc.abi_version, QS_PLUGIN_ABI_VERSION) catch {
            setLastRegistryErrorFmt(
                "op ABI/struct mismatch: size={d} (expected {d}), abi={d} (expected {d})",
                .{ desc.struct_size, @sizeOf(QsOpDesc), desc.abi_version, QS_PLUGIN_ABI_VERSION },
            );
            return Error.PluginAbiMismatch;
        };
        if ((desc.flags & FORBIDDEN_OVERRIDE_FLAG_BIT) != 0) {
            setLastRegistryErrorFmt("op override flag is forbidden in immutable registry lifecycle", .{});
            return Error.UnsupportedOperation;
        }
        const name_slice = plugin_boundary.acceptStr(&desc.name) catch {
            setLastRegistryErrorFmt("registerOp: op name is not NUL-terminated within {d} bytes", .{QS_OP_NAME_MAX});
            return Error.PluginAbiMismatch;
        };
        if (name_slice.len == 0) {
            setLastRegistryErrorFmt("registerOp: empty op name", .{});
            return Error.InvalidShape;
        }
        const invoke_fn = desc.invoke orelse {
            setLastRegistryErrorFmt("registerOp: null invoke callback", .{});
            return Error.InvalidShape;
        };
        if (desc.min_inputs > desc.max_inputs) {
            setLastRegistryErrorFmt("registerOp '{s}': min_inputs ({d}) > max_inputs ({d})", .{ name_slice, desc.min_inputs, desc.max_inputs });
            return Error.InvalidShape;
        }
        if (desc.max_inputs > MAX_OP_INPUTS) {
            setLastRegistryErrorFmt("registerOp '{s}': max_inputs ({d}) exceeds MAX_OP_INPUTS ({d})", .{ name_slice, desc.max_inputs, MAX_OP_INPUTS });
            return Error.InvalidShape;
        }
        if (desc.num_outputs > MAX_OP_OUTPUTS) {
            setLastRegistryErrorFmt("registerOp '{s}': num_outputs ({d}) exceeds MAX_OP_OUTPUTS ({d})", .{ name_slice, desc.num_outputs, MAX_OP_OUTPUTS });
            return Error.InvalidShape;
        }
        // Rev 4 addendum 7c: a deinit callback with null userdata has nothing to free and is refused.
        if (desc.deinit != null and desc.userdata == null) {
            setLastRegistryErrorFmt("registerOp '{s}': deinit callback requires non-null userdata", .{name_slice});
            return Error.InvalidShape;
        }

        const invoke_img = resolveVerifiedCodeImage(@ptrCast(invoke_fn)) catch {
            setLastRegistryErrorFmt("registerOp '{s}': invoke pointer failed acceptCode verification", .{name_slice});
            return Error.PluginAbiMismatch;
        };
        const deinit_img: ResolvedCodeImage = if (desc.deinit) |dfn|
            resolveVerifiedCodeImage(@ptrCast(dfn)) catch {
                setLastRegistryErrorFmt("registerOp '{s}': deinit pointer failed acceptCode verification", .{name_slice});
                return Error.PluginAbiMismatch;
            }
        else
            .{};

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (self.phase_state.load(.acquire) != .building) {
            setLastRegistryErrorFmt("cannot register op after freeze()", .{});
            return Error.Frozen;
        }
        if (self.require_deterministic and (desc.flags & QS_OP_FLAG_DETERMINISTIC) == 0) {
            setLastRegistryErrorFmt("op '{s}' missing deterministic flag", .{name_slice});
            return Error.UnsupportedOperation;
        }
        if (self.ops.contains(name_slice)) {
            setLastRegistryErrorFmt("duplicate op name '{s}'", .{name_slice});
            return Error.UnsupportedOperation;
        }

        const name_z = self.allocator.dupeSentinel(u8, name_slice, 0) catch return Error.OutOfMemory;
        errdefer self.allocator.free(name_z);
        self.ops.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;

        const claims = try acquireOpClaimsAndUserdata(self, invoke_img, deinit_img, desc.deinit, desc.userdata);

        const entry: OpEntry = .{
            .name_z = name_z,
            .backends_mask = desc.backends_mask,
            .min_inputs = desc.min_inputs,
            .max_inputs = desc.max_inputs,
            .num_outputs = desc.num_outputs,
            .flags = desc.flags,
            .userdata = desc.userdata,
            .invoke = invoke_fn,
            .deinit = desc.deinit,
            .invoke_image_base = claims.invoke_claimed_base,
            .deinit_image_base = claims.deinit_claimed_base,
        };
        self.ops.putAssumeCapacity(name_z, entry);
    }

    /// Registers a deep-copied kernel-group implementation while the registry is `.building`.
    /// Returns `Error.Frozen` after `freeze()` and `Error.Closed` after `shutdown()`.
    pub fn registerKernel(self: *Registry, desc: kg_registry.KernelDescriptor) Error!void {
        clearLastRegistryError();
        try self.enterFallibleReader("registerKernel");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);

        if (self.phase_state.load(.acquire) != .building) {
            setLastRegistryErrorFmt("cannot register kernel after freeze()", .{});
            return Error.Frozen;
        }
        try self.kernel_state.register(self.allocator, desc, Err);
    }

    /// Returns the total number of registered kernel-group entries.
    pub fn kernelCount(self: *Registry) Error!usize {
        clearLastRegistryError();
        try self.enterFallibleReader("kernelCount");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);
        return self.kernel_state.kernelCount();
    }

    fn releaseDispatchTableLease(ctx: *anyopaque) void {
        const reg: *Registry = @ptrCast(@alignCast(ctx));
        reg.leaveReader();
    }

    /// Resolves `request.requirements` from the frozen registry into a heap-allocated
    /// `DispatchTable` holding an active reader lease on `self`.
    /// Returns `Error.NotFrozen` while `.building`, `Error.Closed` after `shutdown()`.
    /// While any returned `*DispatchTable` is unreleased, `self.shutdown()` returns `Error.Busy`.
    pub fn resolveDispatchTable(
        self: *Registry,
        allocator: Allocator,
        request: kg_registry.ResolveRequest,
    ) Error!*kg_registry.DispatchTable {
        clearLastRegistryError();
        try self.enterFrozenReader("resolveDispatchTable");
        errdefer self.leaveReader();

        return try self.kernel_state.resolve(
            allocator,
            request,
            @ptrCast(self),
            releaseDispatchTableLease,
            Err,
        );
    }

    /// Zero-allocation frozen query returning true iff at least one kernel entry registered for
    /// `backend` matches `(profile, explicit_endpoint)` (and passes `KernelBundle.preflight` when
    /// `.dispatchable`). Preserves thread-local `lastRegistryError()`.
    /// Returns `Error.NotFrozen` while `.building`, `Error.Closed` after `shutdown()`.
    pub fn hasMatchingBackend(
        self: *Registry,
        profile: *const kg_registry.devmatch.MatchProfile,
        explicit_endpoint: ?[]const u8,
        backend_kind: backend.BackendKind,
    ) Error!bool {
        try self.enterFrozenReader("hasMatchingBackend");
        defer self.leaveReader();
        return self.kernel_state.hasMatchingBackend(profile, explicit_endpoint, backend_kind);
    }

    /// Zero-allocation frozen query resolving a single entry's contract and capabilities
    /// against `profile` without allocating a `DispatchTable`. Preserves thread-local
    /// `lastRegistryError()`.
    /// Returns `Error.NotFrozen` while `.building`, `Error.Closed` after `shutdown()`.
    pub fn probeKernel(
        self: *Registry,
        profile: *const kg_registry.devmatch.MatchProfile,
        explicit_endpoint: ?[]const u8,
        req: kg_registry.OpRequirement,
    ) Error!?kg_registry.ProbeResult {
        try self.enterFrozenReader("probeKernel");
        defer self.leaveReader();
        return self.kernel_state.probeKernel(profile, explicit_endpoint, req);
    }

    pub fn hasOp(self: *Registry, name: []const u8) Error!bool {
        clearLastRegistryError();
        try self.enterFallibleReader("hasOp");
        defer self.leaveReader();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.ops.contains(name);
    }

    pub fn opCount(self: *Registry) Error!usize {
        clearLastRegistryError();
        try self.enterFallibleReader("opCount");
        defer self.leaveReader();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.ops.count();
    }

    /// Copies registered op names as NUL-terminated UTF-8 strings packed back-to-back into `out_buf`.
    /// - Sets `out_count.*` (when non-null) to the number of complete names copied when `out_buf.len > 0`,
    ///   or the total number of registered ops when `out_buf.len == 0`.
    /// - Returns the total number of bytes required to hold all op names (including trailing NUL bytes).
    /// - Returns `Error.Closed` if `shutdown()` has closed the registry.
    pub fn listOpNames(self: *Registry, out_buf: []u8, out_count: ?*usize) Error!usize {
        clearLastRegistryError();
        try self.enterFallibleReader("listOpNames");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const values = self.ops.values();
        var required_bytes: usize = 0;
        var cursor: usize = 0;
        var written_count: usize = 0;

        for (values) |ent| {
            const need = ent.name_z.len + 1;
            required_bytes += need;
            if (out_buf.len > 0 and cursor + need <= out_buf.len) {
                @memcpy(out_buf[cursor .. cursor + ent.name_z.len], ent.name_z);
                out_buf[cursor + ent.name_z.len] = 0;
                cursor += need;
                written_count += 1;
            }
        }

        if (out_count) |cnt_ptr| {
            cnt_ptr.* = if (out_buf.len == 0) values.len else written_count;
        }
        return required_bytes;
    }

    /// Invokes a registered op by name after `freeze()`.
    /// Returns `Error.NotFrozen` if called before `freeze()`, and takes no mutex on the hot path.
    pub fn invokeOp(self: *Registry, name: []const u8, ctx: *QsOpContext) Error!void {
        clearLastRegistryError();
        try self.enterFrozenReader("invokeOp");
        defer self.leaveReader();

        if (ctx.abi_version != QS_PLUGIN_ABI_VERSION) {
            setLastRegistryErrorFmt("invokeOp '{s}': ABI mismatch (got {d}, expected {d})", .{ name, ctx.abi_version, QS_PLUGIN_ABI_VERSION });
            return Error.PluginAbiMismatch;
        }
        if (ctx._reserved != null) {
            setLastRegistryErrorFmt("invokeOp '{s}': _reserved must be null", .{name});
            return Error.InvalidShape;
        }

        // Immutable after `freeze()` (release-acquire synchronized via `phase_state`).
        const snap = self.ops.get(name) orelse {
            setLastRegistryErrorFmt("op '{s}' not found", .{name});
            return Error.FunctionNotFound;
        };
        if (self.require_deterministic and (snap.flags & QS_OP_FLAG_DETERMINISTIC) == 0) {
            setLastRegistryErrorFmt("op '{s}' missing deterministic flag", .{name});
            return Error.UnsupportedOperation;
        }
        if (ctx.num_inputs < snap.min_inputs or ctx.num_inputs > snap.max_inputs) {
            setLastRegistryErrorFmt("op '{s}': input count {d} outside [{d}, {d}]", .{ name, ctx.num_inputs, snap.min_inputs, snap.max_inputs });
            return Error.InvalidShape;
        }
        if (ctx.num_outputs > MAX_OP_OUTPUTS) {
            setLastRegistryErrorFmt("op '{s}': output count {d} exceeds MAX_OP_OUTPUTS ({d})", .{ name, ctx.num_outputs, MAX_OP_OUTPUTS });
            return Error.InvalidShape;
        }
        if (snap.num_outputs > 0 and ctx.num_outputs != snap.num_outputs) {
            setLastRegistryErrorFmt("op '{s}': output count {d} != {d}", .{ name, ctx.num_outputs, snap.num_outputs });
            return Error.InvalidShape;
        }
        if ((ctx.num_inputs > 0 and ctx.inputs == null) or
            (ctx.num_outputs > 0 and ctx.outputs == null) or
            (ctx.params_len > 0 and ctx.params_ptr == null))
        {
            setLastRegistryErrorFmt("op '{s}': null tensor/params pointer with non-zero count", .{name});
            return Error.InvalidShape;
        }
        if (ctx.backend_kind < 0 or ctx.backend_kind >= 32) {
            setLastRegistryErrorFmt("op '{s}': invalid backend kind {d}", .{ name, ctx.backend_kind });
            return Error.BackendUnavailable;
        }
        const bit: u32 = @as(u32, 1) << @intCast(ctx.backend_kind);
        if ((snap.backends_mask & bit) == 0) {
            setLastRegistryErrorFmt("op '{s}': backend kind {d} not supported", .{ name, ctx.backend_kind });
            return Error.BackendUnavailable;
        }

        const rc = snap.invoke(ctx, snap.userdata);
        if (rc != 0) {
            setLastRegistryErrorFmt("op '{s}' invoke failed (rc={d})", .{ name, rc });
            return Error.PluginOpFailed;
        }
    }

    /// Ergonomic Zig helper wrapping `Tensor` slices + live Quicksilver `Device`/`Encoder`/`Arena`.
    pub fn invokeTensors(
        self: *Registry,
        name: []const u8,
        dev: ?device.Device,
        enc: ?*encoder.Encoder,
        arena: ?*arena_mod.Arena,
        replay: ?*replay_mod.ReplayGraph,
        inputs: []const types.Tensor,
        outputs: []types.Tensor,
        params: ?[]const u8,
    ) Error!void {
        if (inputs.len > MAX_OP_INPUTS) {
            setLastRegistryErrorFmt("op '{s}': input count {d} exceeds MAX_OP_INPUTS ({d})", .{ name, inputs.len, MAX_OP_INPUTS });
            return Error.InvalidShape;
        }
        if (outputs.len > MAX_OP_OUTPUTS) {
            setLastRegistryErrorFmt("op '{s}': output count {d} exceeds MAX_OP_OUTPUTS ({d})", .{ name, outputs.len, MAX_OP_OUTPUTS });
            return Error.InvalidShape;
        }
        // Take holds on all input/output tensors and the arena BEFORE handing off to the plugin op
        // so the command buffer retains every resource until GPU completion.
        if (enc) |e| {
            for (inputs) |t| {
                if (t.owner) |own| {
                    if (t.mtlBuf()) |b| try e.addHoldForBuf(own, b) else try e.addHold(own);
                }
            }
            for (outputs) |t| {
                if (t.owner) |own| {
                    if (t.mtlBuf()) |b| try e.addHoldForBuf(own, b) else try e.addHold(own);
                }
            }
            if (arena) |a| {
                if (a.ownerHold()) |ah| try e.addHoldForBuf(ah, a.buf.raw);
            }
        }
        var in_views: [MAX_OP_INPUTS]QsTensorView = undefined;
        for (inputs, 0..) |t, i| in_views[i] = QsTensorView.fromTensor(t);
        var out_views: [MAX_OP_OUTPUTS]QsTensorView = undefined;
        for (outputs, 0..) |t, i| out_views[i] = QsTensorView.fromTensor(t);

        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = if (dev) |d| @intFromEnum(d.vt.kind) else @intFromEnum((try backend.defaultVTableChecked()).kind),
            .device_raw = if (dev) |d| d.raw else null,
            .encoder_raw = if (enc) |e| @ptrCast(e) else null,
            .arena_raw = if (arena) |a| @ptrCast(a) else null,
            .replay_graph_raw = if (replay) |r| @ptrCast(r) else null,
            .inputs = if (inputs.len > 0) &in_views else null,
            .num_inputs = inputs.len,
            .outputs = if (outputs.len > 0) &out_views else null,
            .num_outputs = outputs.len,
            .params_ptr = if (params) |p| @ptrCast(p.ptr) else null,
            .params_len = if (params) |p| p.len else 0,
        };
        try self.invokeOp(name, &ctx);
        for (0..outputs.len) |i| {
            const nt = try out_views[i].toTensor();
            outputs[i] = try types.Tensor.reconcileExternalOp(outputs[i], nt);
        }
    }
};

/// Transition alias preserving `ext.PluginRegistry` references.
pub const PluginRegistry = Registry;

// ── Global Process-Wide Default Registry (Permanently Valid Mutex) ───────────

var g_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
// Track initialization in a separate mutex-guarded bool instead of `?Registry`:
// testing `g_reg == null` on `?Registry` in Debug/TSan can copy the whole struct
// by value (`__tsan_memcpy`), racing with concurrent readers' atomic CAS on `readers`.
var g_reg_init: bool = false;
var g_reg: Registry = undefined;

pub fn globalRegistry() *Registry {
    _ = std.c.pthread_mutex_lock(&g_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
    if (!g_reg_init) {
        g_reg = .{
            .allocator = std.heap.c_allocator,
            .is_global = true,
        };
        g_reg_init = true;
    }
    return &g_reg;
}

/// Phase 1 of global registry teardown (T01): CASes `readers` from `0` to `CLOSED_BIT`.
/// Returns `Error.Busy` if any reader is live or `Error.Closed` if already shut down.
pub fn beginShutdownGlobalRegistry() Error!void {
    const reg_ptr = globalRegistry();
    try reg_ptr.beginShutdown();
}

/// Phase 2 of global registry teardown (T01): invokes plugin `deinit_fn`s and frees registry
/// content strictly after `beginShutdownGlobalRegistry()` and Runtime GPU quiesce.
pub fn finishShutdownGlobalRegistry() void {
    const reg_ptr = globalRegistry();
    reg_ptr.finishShutdownContent();
}

/// Tears down the global registry via `shutdown()`, returning `Error.Busy` if any reader is live
/// or `Error.Closed` if already shut down. On success, leaves the global registry permanently
/// `Closed` (rev 4 addendum 7b).
pub fn shutdownGlobalRegistry() Error!void {
    const reg_ptr = globalRegistry();
    try reg_ptr.shutdown();
}

/// Test-only hook for the single serialized global-reset test (`builtin.is_test` only;
/// absent from shipped libraries). Resets a `Closed` global registry back to `.building`.
pub fn resetGlobalRegistryForTest() void {
    if (!builtin.is_test) @compileError("resetGlobalRegistryForTest is test-only");
    _ = std.c.pthread_mutex_lock(&g_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
    if (g_reg_init) {
        if (g_reg.readers.load(.acquire) != Registry.CLOSED_BIT) {
            @panic("resetGlobalRegistryForTest requires globalRegistry() to be Closed first");
        }
        g_reg.require_deterministic = false;
        g_reg.phase_state.store(.building, .release);
        g_reg.readers.store(0, .release);
    }
}
