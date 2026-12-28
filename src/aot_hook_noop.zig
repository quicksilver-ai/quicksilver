// SPDX-License-Identifier: Apache-2.0
//! Core no-op `aot_hook_impl` default (#1644 PR 12).
//!
//! Selected ONLY by `selectAotHookImpl` in `build.zig` for core-only builds (zero kernel
//! or catalog packages) and the `qs-fusion-gen` host bootstrap. Full builds inject
//! `packages/quickgroup-catalog/src/aot_hook.zig` instead.

pub const precompile_enabled: bool = false;
pub const has_sha_hint: bool = false;

pub const SourceShaHint = struct {
    ptr: [*]const u8 = undefined,
    len: usize = 0,
    sha256: [32]u8 = @splat(0),
};

pub fn ensureRegistered(
    comptime PrecompiledEntry: type,
    reg_fn: anytype,
    raw_dev: *anyopaque,
    api_version: u32,
) !void {
    _ = PrecompiledEntry;
    _ = reg_fn;
    _ = raw_dev;
    _ = api_version;
}

pub fn pushSourceShaHint(source: []const u8, sha256: [32]u8) ?SourceShaHint {
    _ = source;
    _ = sha256;
    return null;
}

pub fn popSourceShaHint(prev: ?SourceShaHint) void {
    _ = prev;
}

pub fn matchSourceShaHint(source: []const u8) ?*const [32]u8 {
    _ = source;
    return null;
}
