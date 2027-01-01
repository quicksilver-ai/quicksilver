// SPDX-License-Identifier: Apache-2.0
//! Zero-core-dependency AOT hook leaf for `packages/quickgroup-catalog/` (#1644 PR 12).
//!
//! Imports ONLY `std` and `precompiled_metallibs` (zero `quicksilver` or `metal_units` import)
//! so `build.zig` can inject this single `*std.Build.Module` instance into BOTH `quicksilver`
//! (`aot_hook_impl`) and `quickgroup_catalog` (`aot_hook`) without an import cycle. Sharing one
//! module instance guarantees one process-wide `g_reg_slots` idempotence cache and one
//! thread-local `tl_source_sha_hint` across `Device.initWithVTable`, `metal.zig`,
//! `precompiled_catalog`, and `quickmetal/src/plugin.zig`.

const std = @import("std");
const precompiled_metallibs = @import("precompiled_metallibs");

pub const precompile_enabled: bool = precompiled_metallibs.precompile_enabled;
pub const has_sha_hint: bool = true;

const MAX_REG_SLOTS = 8;

const RegKey = struct {
    reg_fn_addr: usize = 0,
    api_version: u32 = 0,
};

var g_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_reg_slots: [MAX_REG_SLOTS]RegKey = @splat(.{});
var g_reg_count: std.atomic.Value(usize) = .init(0);
var g_reg_slots_full_logged: std.atomic.Value(u8) = .init(0);

/// Registers every compatible build-time `.metallib` entry (`entry.lang_ver <= api_version`)
/// relabelled to `api_version` through `reg_fn`, at most once per `(reg_fn, api_version)` pair.
/// Lock-free after the first call for a given `(reg_fn, api_version)` pair.
pub fn ensureRegistered(
    comptime PrecompiledEntry: type,
    reg_fn: anytype,
    raw_dev: *anyopaque,
    api_version: u32,
) !void {
    if (comptime !precompiled_metallibs.precompile_enabled) return;
    if (api_version == 0) return;
    const addr = @intFromPtr(reg_fn);

    const observed_n = g_reg_count.load(.acquire);
    for (g_reg_slots[0..observed_n]) |k| {
        if (k.reg_fn_addr == addr and k.api_version == api_version) return;
    }

    _ = std.c.pthread_mutex_lock(&g_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
    const cur_n = g_reg_count.load(.monotonic);
    for (g_reg_slots[0..cur_n]) |k| {
        if (k.reg_fn_addr == addr and k.api_version == api_version) return;
    }

    for (precompiled_metallibs.entries) |entry| {
        if (entry.metallib.len == 0) continue;
        if (entry.lang_ver > api_version) continue;
        const pe = PrecompiledEntry{
            .source_sha256 = entry.source_sha256,
            .lang_ver = api_version,
            .math_mode = entry.math_mode,
        };
        try reg_fn(raw_dev, entry.metallib, &.{pe});
    }

    if (cur_n < MAX_REG_SLOTS) {
        g_reg_slots[cur_n] = .{ .reg_fn_addr = addr, .api_version = api_version };
        g_reg_count.store(cur_n + 1, .release);
    } else if (g_reg_slots_full_logged.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) {
        std.debug.print(
            "[quicksilver] precompiled_catalog registration cache full ({d} slots); repeating idempotent registration\n",
            .{MAX_REG_SLOTS},
        );
    }
}

/// Scoped thread-local build-time SHA-256 digest hint for an immutable static shader source
/// (`(ptr, len)` identity). Set by `precompiled_catalog` around `PipelineCache` misses and
/// consumed by `packages/quicksilver-core/backend/metal.zig` via `src/aot_hook.zig` (`#1644` D3).
pub const SourceShaHint = struct {
    ptr: [*]const u8,
    len: usize,
    sha256: [32]u8,
};

threadlocal var tl_source_sha_hint: ?SourceShaHint = null;

pub fn pushSourceShaHint(source: []const u8, sha256: [32]u8) ?SourceShaHint {
    const prev = tl_source_sha_hint;
    tl_source_sha_hint = .{ .ptr = source.ptr, .len = source.len, .sha256 = sha256 };
    return prev;
}

pub fn popSourceShaHint(prev: ?SourceShaHint) void {
    tl_source_sha_hint = prev;
}

pub fn matchSourceShaHint(source: []const u8) ?*const [32]u8 {
    if (tl_source_sha_hint) |*h| {
        if (h.ptr == source.ptr and h.len == source.len) return &h.sha256;
    }
    return null;
}
