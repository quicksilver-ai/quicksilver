//! `quicksilver.ext.Registry` — Dynamic Plugin & Custom Op Registry (Rev 4 lifecycle).
//!
//! Lifecycle & concurrency invariants:
//! - Heap-owned identity (`Registry.create(allocator)` -> `*Registry`, plus static `globalRegistry()`).
//!   `shutdown()` is fallible: it frees contents only and leaves `CLOSED_BIT` set so late racing
//!   readers observe `Error.Closed` without UAF. Infallible `deinit()` panics unconditionally if
//!   called on `globalRegistry()` or before `shutdown()` succeeded, then frees the struct.
//! - Explicit one-way phase (`building -> frozen`): `registerOp` and `loadPlugin*` run only while
//!   `building` (`Error.Frozen` after `freeze()`); `invokeOp` runs only while `frozen`
//!   (`Error.NotFrozen` while `building`) with zero mutex acquisition on the hot path.
//! - Plugin-init reentrancy & host lifetime: the loader holds `build_mu` across `init` and binds
//!   thread-local `tls_load` to a stack `LoadContext` (never stored in `host`). `host->registry`
//!   points at `*Registry` itself (valid until `deinit()`, forever for global), so plugins may
//!   copy `*host` and call it after `init` under normal phase rules (calls after `shutdown()` return
//!   `Closed`/`false`). During `init`, host-API and direct/C-ABI registrations on that registry route
//!   through `tls_load` (taking only `mu`); another registry returns `WrongRegistry`, and `freeze()`
//!   or nested load returns `Error.Loading`.
//! - Killable reader counter (`readers: u64`, bit 63 = `CLOSED_BIT`): every post-build entry point
//!   enters via CAS while `CLOSED_BIT` is clear and leaves via `fetchSub`. `shutdown()` CASes
//!   `0 -> CLOSED_BIT`, returning `Error.Busy` without freeing anything if any reader is live.
//! - Process-wide userdata holds (`g_userdata_holds` + `g_null_ud_deinit_holds` under `g_lib_mu`, P21):
//!   Every op with a non-null `userdata` holds `U -> (D?, holds)` once (even when `deinit == null`);
//!   the first non-null `D` is recorded, a different non-null `D` is refused, and `D(U)` runs outside
//!   all locks only when `holds` reaches 0. Null userdata with non-null `D` is keyed by `D` so
//!   distinct plugins with `(D1, null)` and `(D2, null)` never collide.
//! - Exclusive image claims (`g_lib_images` under `g_lib_mu`, P26/P03): `dladdr` runs at both load
//!   and registration; every non-host/non-libquicksilver image is exclusively claimed by the first
//!   registry that loads or registers code from it (foreign images pinned via `RTLD_NOLOAD`; failed
//!   pin refuses registration), and other registries get `Error.WrongRegistry` from any thread.
//! - Lock order: `build_mu -> mu -> g_lib_mu`. Forked children must not use the registry.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const backend = @import("../backend/backend.zig");
const device = @import("../device.zig");
const encoder = @import("../encoder.zig");
const arena_mod = @import("../arena.zig");
const replay_mod = @import("../replay.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;

pub const QS_PLUGIN_ABI_VERSION: u32 = 1;

/// Bitmask constants matching `QsBackendKind` (`1 << @intFromEnum(BackendKind)`).
pub const QS_BACKEND_MASK_METAL: u32 = 1 << @intFromEnum(backend.BackendKind.metal);
pub const QS_BACKEND_MASK_CUDA: u32 = 1 << @intFromEnum(backend.BackendKind.cuda);
pub const QS_BACKEND_MASK_HIP: u32 = 1 << @intFromEnum(backend.BackendKind.hip);
pub const QS_BACKEND_MASK_RDNA4: u32 = 1 << @intFromEnum(backend.BackendKind.rdna4_hsa);
pub const QS_BACKEND_MASK_ALL: u32 = QS_BACKEND_MASK_METAL | QS_BACKEND_MASK_CUDA | QS_BACKEND_MASK_HIP | QS_BACKEND_MASK_RDNA4;

pub const DEFAULT_INIT_SYMBOL: [:0]const u8 = "qs_plugin_init";
pub const DEFAULT_SHUTDOWN_SYMBOL: [:0]const u8 = "qs_plugin_shutdown";

/// Canonical backend-specific plugin init symbol (`qs_plugin_init_<backend>`).
pub fn initSymbolForBackend(kind: backend.BackendKind) [:0]const u8 {
    return switch (kind) {
        .metal => "qs_plugin_init_metal",
        .cuda => "qs_plugin_init_cuda",
        .hip => "qs_plugin_init_hip",
        .rdna4_hsa => "qs_plugin_init_rdna4",
    };
}

/// Canonical backend-specific plugin shutdown symbol (`qs_plugin_shutdown_<backend>`).
pub fn shutdownSymbolForBackend(kind: backend.BackendKind) [:0]const u8 {
    return switch (kind) {
        .metal => "qs_plugin_shutdown_metal",
        .cuda => "qs_plugin_shutdown_cuda",
        .hip => "qs_plugin_shutdown_hip",
        .rdna4_hsa => "qs_plugin_shutdown_rdna4",
    };
}

fn isAsciiAlnumLower(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9');
}

/// Strict ASCII `[a-z0-9_-]` endpoint validation:
/// non-empty, <= 128 bytes, every `'-'`-delimited segment non-empty and bounded by `[a-z0-9]`.
pub fn isValidEndpointName(endpoint: []const u8) bool {
    if (endpoint.len == 0 or endpoint.len > 128) return false;
    var seg_start: usize = 0;
    for (endpoint, 0..) |c, i| {
        if (c == '-') {
            if (i == seg_start) return false;
            if (!isAsciiAlnumLower(endpoint[seg_start]) or !isAsciiAlnumLower(endpoint[i - 1])) return false;
            seg_start = i + 1;
        } else if (c == '_') {
            if (i == seg_start) return false;
        } else if (!isAsciiAlnumLower(c)) {
            return false;
        }
    }
    if (seg_start >= endpoint.len) return false;
    return isAsciiAlnumLower(endpoint[seg_start]) and isAsciiAlnumLower(endpoint[endpoint.len - 1]);
}

fn formatEndpointSymbol(allocator: Allocator, prefix: []const u8, endpoint: []const u8) Error![:0]u8 {
    if (!isValidEndpointName(endpoint)) return Error.InvalidShape;
    const out = allocator.allocSentinel(u8, prefix.len + endpoint.len, 0) catch return Error.OutOfMemory;
    @memcpy(out[0..prefix.len], prefix);
    for (endpoint, 0..) |c, i| {
        out[prefix.len + i] = if (c == '-') '_' else c;
    }
    return out;
}

/// Builds a sanitized endpoint init symbol (`"cpu"` -> `"qs_plugin_init_cpu"`,
/// `"metal-nax"` -> `"qs_plugin_init_metal_nax"`). Caller owns returned slice.
pub fn initSymbolForEndpoint(allocator: Allocator, endpoint: []const u8) Error![:0]u8 {
    return formatEndpointSymbol(allocator, "qs_plugin_init_", endpoint);
}

/// Builds a sanitized endpoint shutdown symbol (`"metal-nax"` -> `"qs_plugin_shutdown_metal_nax"`).
/// Caller owns returned slice.
pub fn shutdownSymbolForEndpoint(allocator: Allocator, endpoint: []const u8) Error![:0]u8 {
    return formatEndpointSymbol(allocator, "qs_plugin_shutdown_", endpoint);
}

pub const EntrypointCandidate = struct {
    endpoint: []const u8,
    init_symbol: [:0]u8,
    shutdown_symbol: [:0]u8,
};

pub fn freeEndpointCandidates(allocator: Allocator, candidates: []EntrypointCandidate) void {
    for (candidates) |c| {
        allocator.free(c.init_symbol);
        allocator.free(c.shutdown_symbol);
    }
    allocator.free(candidates);
}

/// Resolves hierarchical endpoint entry point candidates from most specific to universal fallback:
/// e.g. `"rdna4-gfx1201"` -> `["qs_plugin_init_rdna4_gfx1201", "qs_plugin_init_rdna4", "qs_plugin_init"]`.
/// Caller frees with `freeEndpointCandidates`.
pub fn resolveEndpointCandidates(allocator: Allocator, endpoint: []const u8) Error![]EntrypointCandidate {
    if (!isValidEndpointName(endpoint)) return Error.InvalidShape;
    var list: std.ArrayListUnmanaged(EntrypointCandidate) = .empty;
    errdefer {
        for (list.items) |c| {
            allocator.free(c.init_symbol);
            allocator.free(c.shutdown_symbol);
        }
        list.deinit(allocator);
    }

    var cur = endpoint;
    while (true) {
        const init_sym = try initSymbolForEndpoint(allocator, cur);
        errdefer allocator.free(init_sym);
        const shut_sym = try shutdownSymbolForEndpoint(allocator, cur);
        errdefer allocator.free(shut_sym);
        list.append(allocator, .{
            .endpoint = cur,
            .init_symbol = init_sym,
            .shutdown_symbol = shut_sym,
        }) catch return Error.OutOfMemory;

        if (std.mem.lastIndexOfScalar(u8, cur, '-')) |dash| {
            cur = cur[0..dash];
            if (cur.len == 0) break;
        } else {
            break;
        }
    }

    {
        const def_init = allocator.dupeSentinel(u8, DEFAULT_INIT_SYMBOL, 0) catch return Error.OutOfMemory;
        errdefer allocator.free(def_init);
        const def_shut = allocator.dupeSentinel(u8, DEFAULT_SHUTDOWN_SYMBOL, 0) catch return Error.OutOfMemory;
        errdefer allocator.free(def_shut);
        list.append(allocator, .{
            .endpoint = "default",
            .init_symbol = def_init,
            .shutdown_symbol = def_shut,
        }) catch return Error.OutOfMemory;
    }

    return list.toOwnedSlice(allocator) catch return Error.OutOfMemory;
}

/// Op capability flags (`QsOpDesc.flags`). Bit `1 << 3` (legacy override) is reserved and refused.
pub const QS_OP_FLAG_DETERMINISTIC: u32 = 1 << 0;
pub const QS_OP_FLAG_INPLACE: u32 = 1 << 1;
pub const QS_OP_FLAG_REPLAYABLE: u32 = 1 << 2;
const FORBIDDEN_OVERRIDE_FLAG_BIT: u32 = 1 << 3;

/// C-ABI tensor descriptor passed across plugin boundaries (zero heap allocation).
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
            .mtl_buf = t.mtl_buf,
            .byte_offset = t.byte_offset,
            .host_ptr = t.host_ptr,
            .inline_ptr = t.inline_ptr,
            .shape = t.shape,
            .strides = t.strides,
            .ndim = t.ndim,
            .dtype = @intFromEnum(t.dtype),
        };
    }

    pub fn toTensor(self: QsTensorView) Error!types.Tensor {
        const dt = std.enums.fromInt(types.DType, self.dtype) orelse return Error.InvalidDType;
        if (self.ndim > types.MAX_DIMS) return Error.InvalidShape;
        var total_elems: usize = 1;
        for (0..self.ndim) |i| {
            if (self.shape[i] < 0) return Error.InvalidShape;
            total_elems = std.math.mul(usize, total_elems, @intCast(self.shape[i])) catch return Error.InvalidShape;
        }
        _ = std.math.mul(usize, total_elems, dt.byteSize()) catch return Error.InvalidShape;
        return .{
            .mtl_buf = self.mtl_buf,
            .byte_offset = self.byte_offset,
            .host_ptr = self.host_ptr,
            .inline_ptr = self.inline_ptr,
            .shape = self.shape,
            .strides = self.strides,
            .ndim = self.ndim,
            .dtype = dt,
        };
    }
};

pub const QsPluginInfo = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    supported_backends_mask: u32 = QS_BACKEND_MASK_ALL,
    name: ?[*:0]const u8 = null,
    version: ?[*:0]const u8 = null,
    vendor: ?[*:0]const u8 = null,
};

pub const QsOpInvokeFn = *const fn (ctx: *QsOpContext, userdata: ?*anyopaque) callconv(.c) c_int;
pub const QsOpDeinitFn = *const fn (userdata: ?*anyopaque) callconv(.c) void;

pub const QsOpDesc = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    backends_mask: u32 = QS_BACKEND_MASK_ALL,
    min_inputs: u32 = 0,
    max_inputs: u32 = 31,
    num_outputs: u32 = 1,
    flags: u32 = QS_OP_FLAG_DETERMINISTIC | QS_OP_FLAG_REPLAYABLE,
    name: ?[*:0]const u8 = null,
    userdata: ?*anyopaque = null,
    invoke: ?QsOpInvokeFn = null,
    deinit: ?QsOpDeinitFn = null,
};

pub const QsHostApi = extern struct {
    abi_version: u32 = QS_PLUGIN_ABI_VERSION,
    registry: ?*anyopaque = null,
    register_op: *const fn (registry: ?*anyopaque, desc: ?*const QsOpDesc) callconv(.c) c_int,
    unregister_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) c_int,
    has_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) bool,
    invoke_op: *const fn (registry: ?*anyopaque, name: ?[*:0]const u8, ctx: ?*QsOpContext) callconv(.c) c_int,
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
    host: ?*const QsHostApi = null,
};

pub const QsPluginInitFn = *const fn (host: *const QsHostApi, out_info: *QsPluginInfo) callconv(.c) c_int;
pub const QsPluginShutdownFn = *const fn () callconv(.c) void;

pub const Phase = enum(u8) {
    building = 0,
    frozen = 1,
};

/// Private extension point for Step 2 kernel-group state owned by `Registry`.
pub const KernelState = struct {
    pub fn deinit(_: *KernelState, _: Allocator) void {}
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
    owner_image_base: usize = 0,
    invoke_image_base: usize = 0,
    deinit_image_base: usize = 0,
};

const LoadedPlugin = struct {
    handle: *anyopaque,
    image_base: usize,
    path: []u8,
    name: []u8,
    version: []u8,
    vendor: []u8,
    endpoint: []u8,
    entry_symbol: []u8,
    backends_mask: u32,
    shutdown: ?QsPluginShutdownFn,
};

const LookupCandidate = struct {
    endpoint: []const u8,
    init_symbol: [:0]const u8,
    shutdown_symbol: ?[:0]const u8,
};

const LoadContext = struct {
    reg: *Registry,
    image_base: usize = 0,
};

const DlInfo = extern struct {
    dli_fname: ?[*:0]const u8 = null,
    dli_fbase: ?*anyopaque = null,
    dli_sname: ?[*:0]const u8 = null,
    dli_saddr: ?*anyopaque = null,
};

extern "c" fn dlopen(path: ?[*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dladdr(addr: ?*const anyopaque, info: *DlInfo) c_int;
const dyld_get_image_header = if (builtin.os.tag == .macos)
    struct {
        extern "c" fn _dyld_get_image_header(image_index: u32) ?*const anyopaque;
    }._dyld_get_image_header
else
    struct {
        fn stub(_: u32) ?*const anyopaque {
            return null;
        }
    }.stub;

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = if (builtin.os.tag == .macos) 0x4 else 0x0;
const RTLD_NOLOAD: c_int = if (builtin.os.tag == .macos) 0x10 else 0x4;

// Thread-local active plugin-load context (set across `init_fn`, bound to the loading registry).
threadlocal var tls_load: ?*LoadContext = null;

// ── Thread-Local Registry Error Detail ───────────────────────────────────────

threadlocal var tls_last_error_buf: [1024]u8 = @splat(0);
threadlocal var tls_last_error_len: usize = 0;
threadlocal var tls_backend_err_snap_hash: u64 = 0;

/// Clears the calling thread's recorded registry error (used by C ABI entry points so a stale
/// registry message never masks a newer backend error).
pub fn clearLastRegistryError() void {
    tls_last_error_len = 0;
    tls_last_error_buf[0] = 0;
    tls_backend_err_snap_hash = 0;
}

/// Records an explicit registry error string on the calling thread and snapshots the current
/// backend error hash so a newer backend error automatically supersedes it.
pub fn setLastRegistryErrorMsg(msg: []const u8) void {
    const cap = tls_last_error_buf.len - 1;
    const n = @min(msg.len, cap);
    @memcpy(tls_last_error_buf[0..n], msg[0..n]);
    tls_last_error_len = n;
    tls_last_error_buf[n] = 0;
    tls_backend_err_snap_hash = std.hash.Wyhash.hash(0, device.lastError());
}

fn setLastRegistryErrorFmt(comptime fmt: []const u8, args: anytype) void {
    const cap = tls_last_error_buf.len - 1;
    if (std.fmt.bufPrint(tls_last_error_buf[0..cap], fmt, args)) |written| {
        tls_last_error_len = written.len;
        tls_last_error_buf[written.len] = 0;
    } else |_| {
        tls_last_error_len = cap;
        tls_last_error_buf[cap] = 0;
    }
    tls_backend_err_snap_hash = std.hash.Wyhash.hash(0, device.lastError());
}

/// Returns the last registry/plugin error message recorded on the calling thread (NUL-terminated).
pub fn lastRegistryError() [:0]const u8 {
    return tls_last_error_buf[0..tls_last_error_len :0];
}

/// Returns the hash of `device.lastError()` captured when `lastRegistryError()` was recorded.
pub fn lastRegistryErrorBackendHash() u64 {
    return tls_backend_err_snap_hash;
}

// ── Process-Wide Image Claims & Userdata Hold Counts (`g_lib_mu`) ────────────
// Lock order: `build_mu -> mu -> g_lib_mu`.

const ImageClaim = struct {
    owner: *Registry,
    holds: usize,
    loaded_plugin: bool,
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
var g_null_ud_deinit_holds: std.AutoHashMapUnmanaged(usize, usize) = .empty;
var g_exempt_init_done: bool = false;
var g_self_image_base: usize = 0;
var g_main_image_base: usize = 0;

fn selfImageAnchor() void {}

fn ensureExemptImagesLocked() void {
    if (g_exempt_init_done) return;
    g_exempt_init_done = true;

    var self_info: DlInfo = .{};
    if (dladdr(@ptrCast(&selfImageAnchor), &self_info) != 0) {
        if (self_info.dli_fbase) |fb| {
            g_self_image_base = @intFromPtr(fb);
        }
    }

    if (builtin.os.tag == .macos) {
        if (dyld_get_image_header(0)) |hdr| {
            g_main_image_base = @intFromPtr(hdr);
        }
    } else {
        if (dlopen(null, RTLD_NOW)) |main_h| {
            if (dlsym(main_h, "main")) |main_sym| {
                var main_info: DlInfo = .{};
                if (dladdr(main_sym, &main_info) != 0) {
                    if (main_info.dli_fbase) |fb| {
                        g_main_image_base = @intFromPtr(fb);
                    }
                }
            }
        }
    }
}

fn isExemptImageLocked(image_base: usize) bool {
    ensureExemptImagesLocked();
    return image_base == 0 or image_base == g_self_image_base or image_base == g_main_image_base;
}

fn resolveCodeImage(code_ptr: *const anyopaque) ResolvedCodeImage {
    var dl_info: DlInfo = .{};
    if (dladdr(code_ptr, &dl_info) == 0) return .{};
    const fb = dl_info.dli_fbase orelse return .{};
    return .{
        .image_base = @intFromPtr(fb),
        .fname = dl_info.dli_fname,
    };
}

fn claimLoadedImage(reg: *Registry, image_base: usize, path: []const u8) Error!void {
    _ = std.c.pthread_mutex_lock(&g_lib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);

    if (g_lib_images.getPtr(image_base)) |claim| {
        if (claim.owner != reg) {
            setLastRegistryErrorFmt(
                "failed to load plugin '{s}': image 0x{x} is already owned by another registry",
                .{ path, image_base },
            );
            return Error.WrongRegistry;
        }
        if (claim.loaded_plugin) {
            setLastRegistryErrorFmt(
                "failed to load plugin '{s}': already loaded in this registry",
                .{path},
            );
            return Error.AlreadyLoaded;
        }
        claim.loaded_plugin = true;
        claim.holds += 1;
        return;
    }

    g_lib_images.put(std.heap.c_allocator, image_base, .{
        .owner = reg,
        .holds = 1,
        .loaded_plugin = true,
    }) catch return Error.OutOfMemory;
}

fn releaseImageHoldLocked(reg: *Registry, image_base: usize, clear_loaded_plugin: bool) void {
    if (image_base == 0) return;
    if (g_lib_images.getPtr(image_base)) |claim| {
        if (claim.owner != reg) return;
        if (clear_loaded_plugin) claim.loaded_plugin = false;
        if (claim.holds > 1) {
            claim.holds -= 1;
        } else {
            _ = g_lib_images.remove(image_base);
        }
    }
}

fn unclaimLoadedImage(reg: *Registry, image_base: usize) void {
    _ = std.c.pthread_mutex_lock(&g_lib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);
    releaseImageHoldLocked(reg, image_base, true);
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
    pin_invoke_fname: ?[*:0]const u8 = null,
    pin_deinit_fname: ?[*:0]const u8 = null,
};

fn rollbackOpClaimsAndUserdataLocked(
    reg: *Registry,
    inv_claim_base: usize,
    dei_claim_base: usize,
    deinit_fn: ?QsOpDeinitFn,
    userdata: ?*anyopaque,
    set_deinit_on_existing: bool,
) void {
    releaseImageHoldLocked(reg, inv_claim_base, false);
    releaseImageHoldLocked(reg, dei_claim_base, false);
    if (userdata) |ud| {
        const ud_key: usize = @intFromPtr(ud);
        if (g_userdata_holds.getPtr(ud_key)) |existing| {
            if (set_deinit_on_existing) existing.deinit_fn = null;
            if (existing.holds > 1) {
                existing.holds -= 1;
            } else {
                _ = g_userdata_holds.remove(ud_key);
            }
        }
    } else if (deinit_fn) |dfn| {
        const fn_key: usize = @intFromPtr(dfn);
        if (g_null_ud_deinit_holds.getPtr(fn_key)) |cnt| {
            if (cnt.* > 1) {
                cnt.* -= 1;
            } else {
                _ = g_null_ud_deinit_holds.remove(fn_key);
            }
        }
    }
}

/// Atomically verifies and claims non-exempt code images (`invoke` + optional `deinit`) and
/// acquires the process-wide userdata hold under `g_lib_mu` (Rev 4 P21):
/// - Every op with non-null `userdata` holds `U -> (D?, holds)` once, even when `deinit == null`.
/// - First non-null `D` is recorded; a different non-null `D` for the same `U` is refused.
/// - Null `userdata` with non-null `D` is keyed by `D` so distinct plugins do not collide.
/// - Newly claimed foreign images are pinned via `dlopen(RTLD_NOLOAD)`; a failed pin rolls back
///   all claims/holds and refuses registration with `Error.PluginLoadFailed`.
fn acquireOpClaimsAndUserdata(
    reg: *Registry,
    invoke_img: ResolvedCodeImage,
    deinit_img: ResolvedCodeImage,
    deinit_fn: ?QsOpDeinitFn,
    userdata: ?*anyopaque,
) Error!OpClaimResult {
    var res: OpClaimResult = .{};
    var set_deinit_on_existing = false;
    {
        _ = std.c.pthread_mutex_lock(&g_lib_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);

        const inv_claim_base: usize = if (!isExemptImageLocked(invoke_img.image_base)) invoke_img.image_base else 0;
        const dei_claim_base: usize = if (!isExemptImageLocked(deinit_img.image_base)) deinit_img.image_base else 0;

        // 1. Validate image ownership and pin-path availability before mutating anything.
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
            } else if (invoke_img.fname == null) {
                setLastRegistryErrorFmt("cannot pin foreign invoke image 0x{x}: missing filename", .{inv_claim_base});
                return Error.PluginLoadFailed;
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
            } else if (deinit_img.fname == null) {
                setLastRegistryErrorFmt("cannot pin foreign deinit image 0x{x}: missing filename", .{dei_claim_base});
                return Error.PluginLoadFailed;
            }
        }

        // 2. Validate non-null userdata -> deinit_fn consistency before mutating anything.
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

        // 3. Pre-reserve hash map capacity so mutations below cannot partially fail on OOM.
        g_lib_images.ensureUnusedCapacity(std.heap.c_allocator, 2) catch {
            setLastRegistryErrorFmt("out of memory reserving image claim table", .{});
            return Error.OutOfMemory;
        };
        if (userdata != null) {
            g_userdata_holds.ensureUnusedCapacity(std.heap.c_allocator, 1) catch {
                setLastRegistryErrorFmt("out of memory reserving userdata hold table", .{});
                return Error.OutOfMemory;
            };
        } else if (deinit_fn != null) {
            g_null_ud_deinit_holds.ensureUnusedCapacity(std.heap.c_allocator, 1) catch {
                setLastRegistryErrorFmt("out of memory reserving null-userdata deinit hold table", .{});
                return Error.OutOfMemory;
            };
        }

        // 4. Commit image claims (and mark newly-claimed foreign images for permanent RTLD_NOLOAD pin).
        if (inv_claim_base != 0) {
            if (g_lib_images.getPtr(inv_claim_base)) |c| {
                c.holds += 1;
            } else {
                g_lib_images.putAssumeCapacity(inv_claim_base, .{
                    .owner = reg,
                    .holds = 1,
                    .loaded_plugin = false,
                });
                res.pin_invoke_fname = invoke_img.fname;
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
                    .loaded_plugin = false,
                });
                res.pin_deinit_fname = deinit_img.fname;
            }
            res.deinit_claimed_base = dei_claim_base;
        }

        // 5. Commit userdata hold.
        if (userdata) |ud| {
            const ud_key: usize = @intFromPtr(ud);
            if (g_userdata_holds.getPtr(ud_key)) |existing| {
                existing.holds += 1;
                if (existing.deinit_fn == null and deinit_fn != null) {
                    existing.deinit_fn = deinit_fn;
                    set_deinit_on_existing = true;
                }
            } else {
                g_userdata_holds.putAssumeCapacity(ud_key, .{
                    .deinit_fn = deinit_fn,
                    .holds = 1,
                });
            }
        } else if (deinit_fn) |dfn| {
            const fn_key: usize = @intFromPtr(dfn);
            if (g_null_ud_deinit_holds.getPtr(fn_key)) |cnt| {
                cnt.* += 1;
            } else {
                g_null_ud_deinit_holds.putAssumeCapacity(fn_key, 1);
            }
        }
    }

    // Pin newly-claimed foreign images outside `g_lib_mu` so a host dlclose cannot unmap them (P03).
    // If a pin fails, roll back all claims and userdata holds and refuse registration.
    if (res.pin_invoke_fname) |fname| {
        if (dlopen(fname, RTLD_NOLOAD | RTLD_LOCAL) == null) {
            _ = std.c.pthread_mutex_lock(&g_lib_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);
            rollbackOpClaimsAndUserdataLocked(reg, res.invoke_claimed_base, res.deinit_claimed_base, deinit_fn, userdata, set_deinit_on_existing);
            setLastRegistryErrorFmt("failed to pin foreign invoke image '{s}' via RTLD_NOLOAD", .{std.mem.span(fname)});
            return Error.PluginLoadFailed;
        }
    }
    if (res.pin_deinit_fname) |fname| {
        if (res.deinit_claimed_base != res.invoke_claimed_base) {
            if (dlopen(fname, RTLD_NOLOAD | RTLD_LOCAL) == null) {
                _ = std.c.pthread_mutex_lock(&g_lib_mu);
                defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);
                rollbackOpClaimsAndUserdataLocked(reg, res.invoke_claimed_base, res.deinit_claimed_base, deinit_fn, userdata, set_deinit_on_existing);
                setLastRegistryErrorFmt("failed to pin foreign deinit image '{s}' via RTLD_NOLOAD", .{std.mem.span(fname)});
                return Error.PluginLoadFailed;
            }
        }
    }
    return res;
}

/// Drops one process-wide hold for `(deinit_fn, userdata)`. Returns the recorded `deinit_fn` ONLY
/// when the global hold count reaches 0 so the caller runs `deinit_fn(userdata)` outside all locks.
fn releaseUserdataHold(deinit_fn: ?QsOpDeinitFn, userdata: ?*anyopaque) ?QsOpDeinitFn {
    if (userdata) |ud| {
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

    const dfn = deinit_fn orelse return null;
    const fn_key: usize = @intFromPtr(dfn);
    _ = std.c.pthread_mutex_lock(&g_lib_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);

    const cnt = g_null_ud_deinit_holds.getPtr(fn_key) orelse return null;
    if (cnt.* > 1) {
        cnt.* -= 1;
        return null;
    }
    _ = g_null_ud_deinit_holds.remove(fn_key);
    return dfn;
}

fn lessThanString(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

/// Thread-safe, phase-disciplined runtime registry for custom ops and dynamically loaded plugins.
pub const Registry = struct {
    pub const CLOSED_BIT: u64 = @as(u64, 1) << 63;

    allocator: Allocator,
    is_global: bool = false,
    build_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    phase_state: std.atomic.Value(Phase) = .init(.building),
    readers: std.atomic.Value(u64) = .init(0),
    ops: std.StringArrayHashMapUnmanaged(OpEntry) = .empty,
    plugins: std.ArrayListUnmanaged(LoadedPlugin) = .empty,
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

    /// Returns `true` if `shutdown()` has claimed `CLOSED_BIT`.
    pub fn isClosed(self: *const Registry) bool {
        return (self.readers.load(.acquire) & CLOSED_BIT) != 0;
    }

    fn enterReader(self: *Registry) Error!void {
        var cur = self.readers.load(.monotonic);
        while (true) {
            if ((cur & CLOSED_BIT) != 0) return Error.Closed;
            if (cur == CLOSED_BIT - 1) return Error.Busy;
            if (self.readers.cmpxchgWeak(cur, cur + 1, .acquire, .monotonic)) |observed| {
                cur = observed;
            } else {
                return;
            }
        }
    }

    fn leaveReader(self: *Registry) void {
        const prev = self.readers.fetchSub(1, .acq_rel);
        std.debug.assert((prev & ~CLOSED_BIT) > 0);
    }

    fn enterFallibleReader(self: *Registry, comptime what: []const u8) Error!void {
        self.enterReader() catch |err| {
            if (err == Error.Closed) {
                setLastRegistryErrorFmt("{s}: registry is closed", .{what});
            } else {
                setLastRegistryErrorFmt("{s}: registry reader limit reached", .{what});
            }
            return err;
        };
    }

    fn enterFrozenReader(self: *Registry) Error!void {
        try self.enterFallibleReader("invokeOp");
        if (self.phase_state.load(.acquire) != .frozen) {
            self.leaveReader();
            setLastRegistryErrorFmt("registry operation requires freeze() first", .{});
            return Error.NotFrozen;
        }
    }

    /// Transitions the registry one-way from `.building` to `.frozen` under `build_mu`.
    /// Returns `Error.Loading` if called from inside a plugin's `init` callback on `self`.
    /// Idempotent if already `.frozen`.
    pub fn freeze(self: *Registry) Error!void {
        clearLastRegistryError();
        if (tls_load) |lctx| {
            if (lctx.reg == self) {
                setLastRegistryErrorFmt("cannot freeze registry while a plugin init is in progress", .{});
                return Error.Loading;
            }
        }
        try self.enterFallibleReader("freeze");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);
        self.phase_state.store(.frozen, .release);
    }

    /// Fallible content teardown and deallocation (matches `qs_ext_shutdown`).
    /// CASes `readers` from `0` to `CLOSED_BIT`; if any reader or build call is live, returns
    /// `Error.Busy` without modifying or freeing any state. If already closed, returns `Error.Closed`.
    /// On success: drops process-wide userdata holds (running `deinit_fn(userdata)` outside locks
    /// only when a hold reaches 0), runs plugin `shutdown` callbacks LIFO outside locks, tears down
    /// `kernel_state`, releases image claims, and frees all owned content containers without ever
    /// unloading mapped images.
    /// For heap registries, leaves `CLOSED_BIT` set and keeps `self` intact so late racing readers
    /// receive `Error.Closed`; call infallible `deinit()` after all threads that can reach `self`
    /// have joined.
    /// For `globalRegistry()`, resets back to `.building` with `readers = 0`.
    pub fn shutdown(self: *Registry) Error!void {
        clearLastRegistryError();
        if (self.readers.cmpxchgStrong(0, CLOSED_BIT, .acq_rel, .acquire)) |observed| {
            if ((observed & CLOSED_BIT) != 0) {
                setLastRegistryErrorFmt("registry is already closed", .{});
                return Error.Closed;
            }
            setLastRegistryErrorFmt("registry is busy: active readers prevent shutdown", .{});
            return Error.Busy;
        }

        // 1. Drop userdata holds in LIFO order; run `deinit_fn(userdata)` outside locks at zero.
        const values = self.ops.values();
        var op_idx: usize = values.len;
        while (op_idx > 0) {
            op_idx -= 1;
            if (releaseUserdataHold(values[op_idx].deinit, values[op_idx].userdata)) |dfn| {
                dfn(values[op_idx].userdata);
            }
        }

        // 2. Run plugin shutdown callbacks in LIFO order with no lock held.
        var plug_idx: usize = self.plugins.items.len;
        while (plug_idx > 0) {
            plug_idx -= 1;
            if (self.plugins.items[plug_idx].shutdown) |sfn| {
                sfn();
            }
        }

        // 3. Tear down private Step-2 kernel-group state.
        self.kernel_state.deinit(self.allocator);

        // 4. Release process-wide image ownership claims belonging to this registry.
        releaseAllImagesOwnedBy(self);

        // 5. Free op entries, plugin metadata, and containers. Never unload mapped images.
        for (values) |ent| {
            self.allocator.free(ent.name_z);
        }
        self.ops.deinit(self.allocator);
        self.ops = .empty;

        for (self.plugins.items) |p| {
            self.allocator.free(p.path);
            self.allocator.free(p.name);
            self.allocator.free(p.version);
            self.allocator.free(p.vendor);
            self.allocator.free(p.endpoint);
            self.allocator.free(p.entry_symbol);
        }
        self.plugins.deinit(self.allocator);
        self.plugins = .empty;

        // 6. Global registry resets to `.building`; heap registries remain CLOSED until `deinit()`.
        if (self.is_global) {
            self.require_deterministic = false;
            self.phase_state.store(.building, .release);
            self.readers.store(0, .release);
        }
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

    pub fn hostApi(self: *Registry) QsHostApi {
        return .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .registry = @ptrCast(self),
            .register_op = &hostRegisterOp,
            .unregister_op = &hostUnregisterOp,
            .has_op = &hostHasOp,
            .invoke_op = &hostInvokeOp,
        };
    }

    /// Registers a custom op while the registry is `.building`.
    /// When called re-entrantly from a plugin's `init` on the loading thread (`tls_load != null`):
    /// - Same registry routes through `tls_load` (taking only `mu` -> `g_lib_mu`, no `build_mu` hang).
    /// - Different registry returns `Error.WrongRegistry`.
    pub fn registerOp(self: *Registry, desc: QsOpDesc) Error!void {
        clearLastRegistryError();
        if (tls_load) |lctx| {
            if (lctx.reg != self) {
                setLastRegistryErrorFmt("cannot register op into a different registry from plugin init", .{});
                return Error.WrongRegistry;
            }
            return self.registerOpWithOwnerLocked(desc, lctx.image_base);
        }

        try self.enterFallibleReader("registerOp");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);

        if (self.phase_state.load(.acquire) != .building) {
            setLastRegistryErrorFmt("cannot register op after freeze()", .{});
            return Error.Frozen;
        }
        return self.registerOpWithOwnerLocked(desc, 0);
    }

    fn registerOpWithOwnerLocked(self: *Registry, desc: QsOpDesc, owner_image_base: usize) Error!void {
        if (desc.abi_version != QS_PLUGIN_ABI_VERSION) {
            setLastRegistryErrorFmt("op ABI mismatch: got {d}, expected {d}", .{ desc.abi_version, QS_PLUGIN_ABI_VERSION });
            return Error.UnsupportedOperation;
        }
        if ((desc.flags & FORBIDDEN_OVERRIDE_FLAG_BIT) != 0) {
            setLastRegistryErrorFmt("op override flag is forbidden in immutable registry lifecycle", .{});
            return Error.UnsupportedOperation;
        }
        const name_ptr = desc.name orelse {
            setLastRegistryErrorFmt("registerOp: null op name", .{});
            return Error.InvalidShape;
        };
        const invoke_fn = desc.invoke orelse {
            setLastRegistryErrorFmt("registerOp: null invoke callback", .{});
            return Error.InvalidShape;
        };
        const name_slice = std.mem.span(name_ptr);
        if (name_slice.len == 0 or name_slice.len > 256) {
            setLastRegistryErrorFmt("registerOp: invalid op name length {d}", .{name_slice.len});
            return Error.InvalidShape;
        }
        if (desc.min_inputs > desc.max_inputs) {
            setLastRegistryErrorFmt("registerOp '{s}': min_inputs ({d}) > max_inputs ({d})", .{ name_slice, desc.min_inputs, desc.max_inputs });
            return Error.InvalidShape;
        }

        const invoke_img = resolveCodeImage(@ptrCast(invoke_fn));
        const deinit_img: ResolvedCodeImage = if (desc.deinit) |dfn| resolveCodeImage(@ptrCast(dfn)) else .{};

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
            .owner_image_base = owner_image_base,
            .invoke_image_base = claims.invoke_claimed_base,
            .deinit_image_base = claims.deinit_claimed_base,
        };
        self.ops.putAssumeCapacity(name_z, entry);
    }

    pub fn hasOp(self: *Registry, name: []const u8) bool {
        self.enterReader() catch return false;
        defer self.leaveReader();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.ops.contains(name);
    }

    pub fn opCount(self: *Registry) usize {
        self.enterReader() catch return 0;
        defer self.leaveReader();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.ops.count();
    }

    pub fn pluginCount(self: *Registry) usize {
        self.enterReader() catch return 0;
        defer self.leaveReader();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.plugins.items.len;
    }

    /// Thread-safely copies the resolved endpoint name for loaded plugin `index` into `out_buf`.
    pub fn pluginEndpoint(self: *Registry, index: usize, out_buf: []u8) ?[]const u8 {
        self.enterReader() catch return null;
        defer self.leaveReader();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (index >= self.plugins.items.len) return null;
        const ep = self.plugins.items[index].endpoint;
        const n = @min(ep.len, out_buf.len);
        @memcpy(out_buf[0..n], ep[0..n]);
        return out_buf[0..n];
    }

    /// Thread-safely copies the resolved init entry symbol for loaded plugin `index` into `out_buf`.
    pub fn pluginEntrySymbol(self: *Registry, index: usize, out_buf: []u8) ?[]const u8 {
        self.enterReader() catch return null;
        defer self.leaveReader();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (index >= self.plugins.items.len) return null;
        const sym = self.plugins.items[index].entry_symbol;
        const n = @min(sym.len, out_buf.len);
        @memcpy(out_buf[0..n], sym[0..n]);
        return out_buf[0..n];
    }

    /// Copies registered op names as NUL-terminated UTF-8 strings packed back-to-back into `out_buf`.
    /// - Sets `out_count.*` (when non-null) to the number of complete names copied when `out_buf.len > 0`,
    ///   or the total number of registered ops when `out_buf.len == 0`.
    /// - Returns the total number of bytes required to hold all op names (including trailing NUL bytes).
    /// - Returns `Error.Closed` if `shutdown()` has closed the registry.
    pub fn listOpNames(self: *Registry, out_buf: []u8, out_count: ?*usize) Error!usize {
        clearLastRegistryError();
        self.enterReader() catch |err| {
            setLastRegistryErrorFmt("cannot list ops: registry is closed", .{});
            return err;
        };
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
        if (ctx.abi_version != QS_PLUGIN_ABI_VERSION) {
            setLastRegistryErrorFmt("invokeOp '{s}': ABI mismatch (got {d}, expected {d})", .{ name, ctx.abi_version, QS_PLUGIN_ABI_VERSION });
            return Error.UnsupportedOperation;
        }

        self.enterFrozenReader() catch |err| {
            if (err == Error.Closed) {
                setLastRegistryErrorFmt("invokeOp '{s}': registry is closed", .{name});
            }
            return err;
        };
        defer self.leaveReader();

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

        const prev_host = ctx.host;
        const host = self.hostApi();
        if (ctx.host == null) ctx.host = &host;
        defer ctx.host = prev_host;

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
        if (inputs.len > 31 or outputs.len > 16) return Error.InvalidShape;
        var in_views: [31]QsTensorView = undefined;
        for (inputs, 0..) |t, i| in_views[i] = QsTensorView.fromTensor(t);
        var out_views: [16]QsTensorView = undefined;
        for (outputs, 0..) |t, i| out_views[i] = QsTensorView.fromTensor(t);

        const host = self.hostApi();
        var ctx: QsOpContext = .{
            .abi_version = QS_PLUGIN_ABI_VERSION,
            .backend_kind = if (dev) |d| @intFromEnum(d.vt.kind) else @intFromEnum(backend.defaultVTable().kind),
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
            .host = &host,
        };
        try self.invokeOp(name, &ctx);
        for (0..outputs.len) |i| {
            const prev_pid = outputs[i].patch_id;
            const prev_rel = outputs[i].patch_rel_offset;
            var nt = try out_views[i].toTensor();
            nt.patch_id = prev_pid;
            nt.patch_rel_offset = prev_rel;
            outputs[i] = nt;
        }
    }

    /// Dynamically loads a shared library plugin (`.dylib` / `.so`) while `.building`.
    pub fn loadPlugin(self: *Registry, path: []const u8) Error!void {
        return self.loadPluginWithEntrypoint(path, DEFAULT_INIT_SYMBOL, DEFAULT_SHUTDOWN_SYMBOL);
    }

    /// Dynamically loads a shared library plugin using an explicit `init_symbol_z` entry point.
    pub fn loadPluginWithEntrypoint(
        self: *Registry,
        path: []const u8,
        init_symbol_z: [:0]const u8,
        shutdown_symbol_z: ?[:0]const u8,
    ) Error!void {
        if (init_symbol_z.len == 0) return Error.InvalidShape;
        if (shutdown_symbol_z) |s| {
            if (s.len == 0) return Error.InvalidShape;
        }
        const ep: []const u8 = if (std.mem.eql(u8, init_symbol_z, DEFAULT_INIT_SYMBOL)) "default" else "custom";
        const candidates = [_]LookupCandidate{
            .{
                .endpoint = ep,
                .init_symbol = init_symbol_z,
                .shutdown_symbol = shutdown_symbol_z,
            },
        };
        return self.loadPluginWithCandidates(path, &candidates);
    }

    /// Dynamically loads a shared library plugin for a specific GPU backend, falling back to `qs_plugin_init`.
    pub fn loadPluginForBackend(self: *Registry, path: []const u8, kind: backend.BackendKind) Error!void {
        const candidates = [_]LookupCandidate{
            .{
                .endpoint = kind.endpointName(),
                .init_symbol = initSymbolForBackend(kind),
                .shutdown_symbol = shutdownSymbolForBackend(kind),
            },
            .{
                .endpoint = "default",
                .init_symbol = DEFAULT_INIT_SYMBOL,
                .shutdown_symbol = DEFAULT_SHUTDOWN_SYMBOL,
            },
        };
        return self.loadPluginWithCandidates(path, &candidates);
    }

    /// Dynamically loads a shared library plugin using hierarchical endpoint resolution.
    pub fn loadPluginForEndpoint(self: *Registry, path: []const u8, endpoint: []const u8) Error!void {
        const resolved = try resolveEndpointCandidates(self.allocator, endpoint);
        defer freeEndpointCandidates(self.allocator, resolved);

        const lookup = self.allocator.alloc(LookupCandidate, resolved.len) catch return Error.OutOfMemory;
        defer self.allocator.free(lookup);
        for (resolved, 0..) |c, i| {
            lookup[i] = .{
                .endpoint = c.endpoint,
                .init_symbol = c.init_symbol,
                .shutdown_symbol = c.shutdown_symbol,
            };
        }
        return self.loadPluginWithCandidates(path, lookup);
    }

    fn loadPluginWithCandidates(
        self: *Registry,
        path: []const u8,
        candidates: []const LookupCandidate,
    ) Error!void {
        clearLastRegistryError();
        if (tls_load) |lctx| {
            if (lctx.reg == self) {
                setLastRegistryErrorFmt("cannot recursively load plugin '{s}' during init", .{path});
                return Error.Loading;
            }
        }
        try self.enterFallibleReader("loadPlugin");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);

        if (self.phase_state.load(.acquire) != .building) {
            setLastRegistryErrorFmt("cannot load plugin '{s}' after freeze()", .{path});
            return Error.Frozen;
        }
        return self.loadPluginLocked(path, candidates);
    }

    /// Build-phase-only rollback for a failed `loadPluginLocked` call (requires `build_mu` held).
    /// Drops process-wide userdata holds (running `deinit_fn(userdata)` outside locks ONLY when
    /// global holds reach 0, so pairs held by any surviving op are never freed), releases op image
    /// holds, runs `shutdown_fn` if `init` succeeded, and releases the load's image claim.
    fn rollbackFailedLoadLocked(
        self: *Registry,
        image_base: usize,
        claimed_image: bool,
        init_succeeded: bool,
        shutdown_fn: ?QsPluginShutdownFn,
    ) void {
        std.debug.assert(self.phase_state.load(.acquire) == .building);

        while (true) {
            var popped: ?OpEntry = null;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);

                const values = self.ops.values();
                var idx: usize = values.len;
                while (idx > 0) {
                    idx -= 1;
                    if (values[idx].owner_image_base == image_base) {
                        popped = values[idx];
                        self.ops.orderedRemoveAt(idx);
                        break;
                    }
                }
            }
            const ent = popped orelse break;
            if (releaseUserdataHold(ent.deinit, ent.userdata)) |dfn| {
                dfn(ent.userdata);
            }
            {
                _ = std.c.pthread_mutex_lock(&g_lib_mu);
                defer _ = std.c.pthread_mutex_unlock(&g_lib_mu);
                releaseImageHoldLocked(self, ent.invoke_image_base, false);
                releaseImageHoldLocked(self, ent.deinit_image_base, false);
            }
            self.allocator.free(ent.name_z);
        }

        if (init_succeeded) {
            if (shutdown_fn) |sfn| sfn();
        }
        if (claimed_image) {
            unclaimLoadedImage(self, image_base);
        }
    }

    fn loadPluginLocked(
        self: *Registry,
        path: []const u8,
        candidates: []const LookupCandidate,
    ) Error!void {
        if (path.len == 0 or candidates.len == 0) return Error.InvalidShape;
        const path_z = self.allocator.dupeSentinel(u8, path, 0) catch return Error.OutOfMemory;
        defer self.allocator.free(path_z);

        const handle = dlopen(path_z.ptr, RTLD_NOW | RTLD_LOCAL) orelse {
            setLastRegistryErrorFmt("failed to load plugin '{s}': dlopen failed", .{path});
            return Error.PluginLoadFailed;
        };

        var matched: ?LookupCandidate = null;
        var init_sym_ptr: ?*anyopaque = null;
        for (candidates) |cand| {
            if (dlsym(handle, cand.init_symbol.ptr)) |sym| {
                matched = cand;
                init_sym_ptr = sym;
                break;
            }
        }
        const cand = matched orelse {
            setLastRegistryErrorFmt("failed to load plugin '{s}': init symbol not found", .{path});
            return Error.FunctionNotFound;
        };
        const init_fn: QsPluginInitFn = @ptrCast(@alignCast(init_sym_ptr.?));

        var dl_info: DlInfo = .{};
        if (dladdr(init_sym_ptr.?, &dl_info) == 0 or dl_info.dli_fbase == null) {
            setLastRegistryErrorFmt("failed to load plugin '{s}': dladdr failed", .{path});
            return Error.PluginLoadFailed;
        }
        const image_base = @intFromPtr(dl_info.dli_fbase.?);

        try claimLoadedImage(self, image_base, path);
        var claimed_image = true;

        var shutdown_fn: ?QsPluginShutdownFn = null;
        if (cand.shutdown_symbol) |shut_sym| {
            if (dlsym(handle, shut_sym.ptr)) |s| {
                shutdown_fn = @ptrCast(@alignCast(s));
            }
        }
        if (shutdown_fn == null) {
            if (dlsym(handle, DEFAULT_SHUTDOWN_SYMBOL.ptr)) |s| {
                shutdown_fn = @ptrCast(@alignCast(s));
            }
        }

        var load_ctx: LoadContext = .{
            .reg = self,
            .image_base = image_base,
        };
        const host = self.hostApi();
        var info: QsPluginInfo = .{};
        var init_succeeded = false;
        errdefer self.rollbackFailedLoadLocked(image_base, claimed_image, init_succeeded, shutdown_fn);

        const prev_tls_load = tls_load;
        tls_load = &load_ctx;
        const init_rc = init_fn(&host, &info);
        tls_load = prev_tls_load;

        if (init_rc != 0) {
            setLastRegistryErrorFmt("failed to load plugin '{s}': init returned {d}", .{ path, init_rc });
            return Error.PluginOpFailed;
        }
        init_succeeded = true;

        if (info.abi_version != QS_PLUGIN_ABI_VERSION) {
            setLastRegistryErrorFmt(
                "failed to load plugin '{s}': ABI mismatch (got {d}, expected {d})",
                .{ path, info.abi_version, QS_PLUGIN_ABI_VERSION },
            );
            return Error.PluginAbiMismatch;
        }

        const p_path = self.allocator.dupe(u8, path) catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_path);
        const p_name = self.allocator.dupe(u8, if (info.name) |n| std.mem.span(n) else "unnamed") catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_name);
        const p_ver = self.allocator.dupe(u8, if (info.version) |v| std.mem.span(v) else "0.0.0") catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_ver);
        const p_vendor = self.allocator.dupe(u8, if (info.vendor) |vd| std.mem.span(vd) else "unknown") catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_vendor);
        const p_endpoint = self.allocator.dupe(u8, cand.endpoint) catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_endpoint);
        const p_entry_symbol = self.allocator.dupe(u8, cand.init_symbol) catch return Error.OutOfMemory;
        errdefer self.allocator.free(p_entry_symbol);

        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            self.plugins.append(self.allocator, .{
                .handle = handle,
                .image_base = image_base,
                .path = p_path,
                .name = p_name,
                .version = p_ver,
                .vendor = p_vendor,
                .endpoint = p_endpoint,
                .entry_symbol = p_entry_symbol,
                .backends_mask = info.supported_backends_mask,
                .shutdown = shutdown_fn,
            }) catch return Error.OutOfMemory;
            claimed_image = false;
        }
    }

    fn loadPluginsFromDirLocked(self: *Registry, dir_path: []const u8) Error!usize {
        const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
        const dir_z = self.allocator.dupeSentinel(u8, dir_path, 0) catch return Error.OutOfMemory;
        defer self.allocator.free(dir_z);

        const dir = std.c.opendir(dir_z.ptr) orelse {
            setLastRegistryErrorFmt("failed to open plugin directory '{s}'", .{dir_path});
            return Error.PluginLoadFailed;
        };
        defer _ = std.c.closedir(dir);

        var filenames: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (filenames.items) |f| self.allocator.free(f);
            filenames.deinit(self.allocator);
        }

        while (std.c.readdir(dir)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (!std.mem.endsWith(u8, name, suffix)) continue;
            const copy = self.allocator.dupe(u8, name) catch return Error.OutOfMemory;
            filenames.append(self.allocator, copy) catch {
                self.allocator.free(copy);
                return Error.OutOfMemory;
            };
        }

        std.mem.sort([]u8, filenames.items, {}, lessThanString);

        const candidates = [_]LookupCandidate{
            .{
                .endpoint = "default",
                .init_symbol = DEFAULT_INIT_SYMBOL,
                .shutdown_symbol = DEFAULT_SHUTDOWN_SYMBOL,
            },
        };

        var loaded: usize = 0;
        for (filenames.items) |name| {
            const full = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ dir_path, name }) catch return Error.OutOfMemory;
            defer self.allocator.free(full);
            try self.loadPluginLocked(full, &candidates);
            loaded += 1;
        }
        return loaded;
    }

    /// Scans `dir_path` for `.dylib` (macOS) or `.so` (Linux) plugin files under `build_mu`.
    /// Fails loudly on any broken plugin with the failing path recorded in `lastRegistryError()`.
    pub fn loadPluginsFromDir(self: *Registry, dir_path: []const u8) Error!usize {
        clearLastRegistryError();
        if (tls_load) |lctx| {
            if (lctx.reg == self) {
                setLastRegistryErrorFmt("cannot recursively load plugins from '{s}' during init", .{dir_path});
                return Error.Loading;
            }
        }
        try self.enterFallibleReader("loadPluginsFromDir");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);

        if (self.phase_state.load(.acquire) != .building) {
            setLastRegistryErrorFmt("cannot load plugins from '{s}' after freeze()", .{dir_path});
            return Error.Frozen;
        }
        return self.loadPluginsFromDirLocked(dir_path);
    }

    /// Scans all colon-separated directories in `QUICKSILVER_PLUGIN_PATH` under `build_mu`.
    /// Returns `0` when the env var is unset or empty; fails loudly if any listed directory or plugin fails.
    pub fn loadFromEnv(self: *Registry) Error!usize {
        clearLastRegistryError();
        if (tls_load) |lctx| {
            if (lctx.reg == self) {
                setLastRegistryErrorFmt("cannot recursively load plugins from environment during init", .{});
                return Error.Loading;
            }
        }
        try self.enterFallibleReader("loadFromEnv");
        defer self.leaveReader();

        _ = std.c.pthread_mutex_lock(&self.build_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.build_mu);

        if (self.phase_state.load(.acquire) != .building) {
            setLastRegistryErrorFmt("cannot load plugins from environment after freeze()", .{});
            return Error.Frozen;
        }

        const raw = std.c.getenv("QUICKSILVER_PLUGIN_PATH") orelse return 0;
        const val = std.mem.span(raw);
        var loaded: usize = 0;
        var it = std.mem.splitScalar(u8, val, ':');
        while (it.next()) |dir| {
            const trimmed = std.mem.trim(u8, dir, " \t\r\n");
            if (trimmed.len == 0) continue;
            loaded += try self.loadPluginsFromDirLocked(trimmed);
        }
        return loaded;
    }
};

/// Transition alias preserving `ext.PluginRegistry` references.
pub const PluginRegistry = Registry;

// ── Global Process-Wide Default Registry (Permanently Valid Mutex) ───────────

var g_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_reg: ?Registry = null;

pub fn globalRegistry() *Registry {
    _ = std.c.pthread_mutex_lock(&g_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
    if (g_reg == null) {
        g_reg = .{
            .allocator = std.heap.c_allocator,
            .is_global = true,
        };
    }
    return &g_reg.?;
}

/// Tears down the global registry via `shutdown()`, returning `Error.Busy` if any reader is live.
/// On success resets the global registry back to `.building` without destroying its mutexes.
pub fn shutdownGlobalRegistry() Error!void {
    const reg_ptr: ?*Registry = blk: {
        _ = std.c.pthread_mutex_lock(&g_reg_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
        break :blk if (g_reg != null) &g_reg.? else null;
    };
    if (reg_ptr) |r| {
        try r.shutdown();
    }
}

// ── C-ABI Host Callbacks Passed to Dynamically Loaded Plugins ────────────────
// `registry` points directly at `*Registry` (valid until `deinit()`, forever for global).
// Reentrancy during `init` is routed through `tls_load` inside `Registry.registerOp`.

fn hostRegisterOp(registry: ?*anyopaque, desc: ?*const QsOpDesc) callconv(.c) c_int {
    const reg: *Registry = @ptrCast(@alignCast(registry orelse {
        setLastRegistryErrorMsg("host register_op: null registry");
        return -1;
    }));
    const d = desc orelse {
        setLastRegistryErrorMsg("host register_op: null descriptor");
        return -1;
    };
    reg.registerOp(d.*) catch return -1;
    return 0;
}

fn hostUnregisterOp(_: ?*anyopaque, _: ?[*:0]const u8) callconv(.c) c_int {
    setLastRegistryErrorFmt("unregister_op is removed in immutable registry lifecycle", .{});
    return -1;
}

fn hostHasOp(registry: ?*anyopaque, name: ?[*:0]const u8) callconv(.c) bool {
    const reg: *Registry = @ptrCast(@alignCast(registry orelse return false));
    const nm = name orelse return false;
    return reg.hasOp(std.mem.span(nm));
}

fn hostInvokeOp(registry: ?*anyopaque, name: ?[*:0]const u8, ctx: ?*QsOpContext) callconv(.c) c_int {
    const reg: *Registry = @ptrCast(@alignCast(registry orelse {
        setLastRegistryErrorMsg("host invoke_op: null registry");
        return -1;
    }));
    const nm = name orelse {
        setLastRegistryErrorMsg("host invoke_op: null op name");
        return -1;
    };
    const c = ctx orelse {
        setLastRegistryErrorMsg("host invoke_op: null context");
        return -1;
    };
    reg.invokeOp(std.mem.span(nm), c) catch return -1;
    return 0;
}

test "plugin_registry: backend & endpoint symbol mapping and hierarchical resolution" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqualStrings("qs_plugin_init_metal", initSymbolForBackend(.metal));
    try std.testing.expectEqualStrings("qs_plugin_init_cuda", initSymbolForBackend(.cuda));
    try std.testing.expectEqualStrings("qs_plugin_init_hip", initSymbolForBackend(.hip));
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", initSymbolForBackend(.rdna4_hsa));

    try std.testing.expectEqualStrings("qs_plugin_shutdown_metal", shutdownSymbolForBackend(.metal));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_cuda", shutdownSymbolForBackend(.cuda));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_hip", shutdownSymbolForBackend(.hip));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4", shutdownSymbolForBackend(.rdna4_hsa));

    const cpu_sym = try initSymbolForEndpoint(allocator, "cpu");
    defer allocator.free(cpu_sym);
    try std.testing.expectEqualStrings("qs_plugin_init_cpu", cpu_sym);

    const nax_sym = try initSymbolForEndpoint(allocator, "metal-nax");
    defer allocator.free(nax_sym);
    try std.testing.expectEqualStrings("qs_plugin_init_metal_nax", nax_sym);

    const rdna4_shut = try shutdownSymbolForEndpoint(allocator, "rdna4-gfx1201");
    defer allocator.free(rdna4_shut);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4_gfx1201", rdna4_shut);

    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, ""));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "Metal"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "-metal"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "metal-"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "a--b"));
    try std.testing.expectError(Error.InvalidShape, initSymbolForEndpoint(allocator, "../etc"));

    const rdna4_cands = try resolveEndpointCandidates(allocator, "rdna4-gfx1201");
    defer freeEndpointCandidates(allocator, rdna4_cands);
    try std.testing.expectEqual(@as(usize, 3), rdna4_cands.len);
    try std.testing.expectEqualStrings("rdna4-gfx1201", rdna4_cands[0].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4_gfx1201", rdna4_cands[0].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4_gfx1201", rdna4_cands[0].shutdown_symbol);
    try std.testing.expectEqualStrings("rdna4", rdna4_cands[1].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", rdna4_cands[1].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4", rdna4_cands[1].shutdown_symbol);
    try std.testing.expectEqualStrings("default", rdna4_cands[2].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init", rdna4_cands[2].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown", rdna4_cands[2].shutdown_symbol);

    const metal_cands = try resolveEndpointCandidates(allocator, "metal");
    defer freeEndpointCandidates(allocator, metal_cands);
    try std.testing.expectEqual(@as(usize, 2), metal_cands.len);
    try std.testing.expectEqualStrings("qs_plugin_init_metal", metal_cands[0].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_init", metal_cands[1].init_symbol);
}

test "plugin_registry: invokeOp rejects null pointers with non-zero counts" {
    const Dummy = struct {
        fn invoke(_: *QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    const reg = try Registry.create(std.testing.allocator);
    defer {
        reg.shutdown() catch unreachable;
        reg.deinit();
    }

    try reg.registerOp(.{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backends_mask = QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 4,
        .num_outputs = 0,
        .flags = QS_OP_FLAG_DETERMINISTIC,
        .name = "test.null_ptr_guard",
        .invoke = Dummy.invoke,
    });

    var ctx_ok: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try std.testing.expectError(Error.NotFrozen, reg.invokeOp("test.null_ptr_guard", &ctx_ok));

    try reg.freeze();

    var ctx_in: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
        .inputs = null,
        .num_inputs = 1,
    };
    try std.testing.expectError(Error.InvalidShape, reg.invokeOp("test.null_ptr_guard", &ctx_in));

    var ctx_out: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
        .outputs = null,
        .num_outputs = 1,
    };
    try std.testing.expectError(Error.InvalidShape, reg.invokeOp("test.null_ptr_guard", &ctx_out));

    var ctx_params: QsOpContext = .{
        .abi_version = QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
        .params_ptr = null,
        .params_len = 8,
    };
    try std.testing.expectError(Error.InvalidShape, reg.invokeOp("test.null_ptr_guard", &ctx_params));

    try reg.invokeOp("test.null_ptr_guard", &ctx_ok);
}
