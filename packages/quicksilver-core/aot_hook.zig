// SPDX-License-Identifier: Apache-2.0
//! Single build-injected device AOT hook contract in core `packages/quicksilver-core/` (#1644 PR 12, enforced by `MU-4`).
//!
//! Keeps core `packages/quicksilver-core/` free of `metal_units`, `precompiled_metallibs`, `precompiled_catalog`,
//! and every `quickgroup_*` package while preserving zero-overhead direct registration in
//! `Device.initWithVTable` and zero-hash build-time SHA hints in `packages/quicksilver-core/backend/metal.zig`.
//!
//! `packages/quicksilver-core/build.zig` starts a core with `aot_hook_noop.zig`, or with `aot_hook_missing.zig` if it needs a catalog.
//! `setKernelCatalog` replaces that with
//! - the shared `packages/quickgroup-catalog/src/aot_hook.zig` module instance (also passed as
//!   `aot_hook` to `quickgroup_catalog`, checked at comptime via `qs.aot_hook.Impl == aot_hook`).

const impl = @import("aot_hook_impl");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");

const Error = types.Error;

/// Exact build-injected hook module type, checked at comptime by `quickgroup_catalog`
/// (`qs.aot_hook.Impl == @import("aot_hook")`) so mis-wired builds fail to compile (#1644 PR 12).
pub const Impl = impl;

comptime {
    if (!@hasDecl(impl, "precompile_enabled") or @TypeOf(impl.precompile_enabled) != bool) {
        @compileError("aot_hook_impl must declare `pub const precompile_enabled: bool`");
    }
    if (!@hasDecl(impl, "has_sha_hint") or @TypeOf(impl.has_sha_hint) != bool) {
        @compileError("aot_hook_impl must declare `pub const has_sha_hint: bool`");
    }
    if (!@hasDecl(impl, "SourceShaHint")) {
        @compileError("aot_hook_impl must declare `pub const SourceShaHint`");
    }
    if (!@hasDecl(impl, "ensureRegistered")) {
        @compileError("aot_hook_impl must declare `pub fn ensureRegistered`");
    }
    if (!@hasDecl(impl, "pushSourceShaHint") or
        !@hasDecl(impl, "popSourceShaHint") or
        !@hasDecl(impl, "matchSourceShaHint"))
    {
        @compileError("aot_hook_impl must declare pushSourceShaHint, popSourceShaHint, and matchSourceShaHint");
    }
}

pub const precompile_enabled: bool = impl.precompile_enabled;
pub const has_sha_hint: bool = impl.has_sha_hint;
pub const SourceShaHint = impl.SourceShaHint;

/// Registers compatible embedded AOT `.metallib` entries for `(vt, raw, lang_ver)` when
/// precompile is enabled on a Metal backend; strict no-op otherwise.
pub fn ensureRegistered(vt: *const hal.VTable, raw: *anyopaque, lang_ver: u32) Error!void {
    if (comptime !precompile_enabled) return;
    if (vt.kind != .metal) return;
    if (lang_ver == 0) return;
    const reg_fn = vt.kernelRegisterPrecompiled orelse return;
    return impl.ensureRegistered(hal.PrecompiledEntry, reg_fn, raw, lang_ver);
}

pub fn pushSourceShaHint(source: []const u8, sha256: [32]u8) ?SourceShaHint {
    return impl.pushSourceShaHint(source, sha256);
}

pub fn popSourceShaHint(prev: ?SourceShaHint) void {
    impl.popSourceShaHint(prev);
}

pub fn matchSourceShaHint(source: []const u8) ?*const [32]u8 {
    return impl.matchSourceShaHint(source);
}
