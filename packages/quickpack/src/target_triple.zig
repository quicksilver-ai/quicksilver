// SPDX-License-Identifier: Apache-2.0
//! Zero-dependency single owner for constructing validated `(backend, os, arch)`
//! lock-section triples shared by `target_context.zig` and `lookup.zig` (#953 R5).
//!
//! Total by construction: `backend`, `os`, and `arch` are all required and non-empty,
//! `"unknown"` is refused with `error.UnknownTargetTriple`, and there is no host
//! fallback. Host OS/arch lookup lives privately inside `target_context.zig`'s
//! host-probe path only.

const std = @import("std");
const manifest = @import("manifest.zig");

pub const TargetTriple = manifest.TargetTriple;

fn isValidTripleComponent(s: []const u8) bool {
    return s.len > 0 and !std.ascii.eqlIgnoreCase(s, "unknown");
}

/// Validates and constructs a `TargetTriple` from explicit `(backend, os, arch)`.
/// Never falls back to the host OS/arch; refuses empty or `"unknown"` components
/// with `error.UnknownTargetTriple`.
pub fn tripleFor(backend: []const u8, os: []const u8, arch: []const u8) error{UnknownTargetTriple}!TargetTriple {
    if (!isValidTripleComponent(backend) or !isValidTripleComponent(os) or !isValidTripleComponent(arch)) {
        return error.UnknownTargetTriple;
    }
    return .{ .backend = backend, .os = os, .arch = arch };
}
