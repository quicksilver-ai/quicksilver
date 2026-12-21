//! Single owner for computing the active `(backend, os, arch)` lock-section triple
//! for every `qpk` command (#953 R5).
//!
//! Computes `(backend, os, arch)` once per command from `--endpoint`/`QUICKSILVER_ENDPOINT`,
//! `--device`/`QPK_DEVICE`, or the host probe via `quickdevice`. Lock readers, lock writers,
//! resolvers, and permits receive only the triple (`manifest.TargetTriple`) — never a
//! `DeviceProfile` or `OwnedHostProbe`.

const std = @import("std");
const builtin = @import("builtin");
const quickdevice = @import("quickdevice");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const recipe = @import("recipe.zig");

const Allocator = std.mem.Allocator;

pub const TargetTriple = manifest.TargetTriple;

pub const TargetContext = struct {
    decl: declaration.Declaration,
    probe: recipe.OwnedHostProbe,
    os: []const u8,
    arch: []const u8,

    pub fn triple(self: *const TargetContext) TargetTriple {
        return .{
            .backend = self.probe.endpoint,
            .os = self.os,
            .arch = self.arch,
        };
    }

    pub fn deinit(self: *TargetContext, allocator: Allocator) void {
        self.decl.deinit(allocator);
        self.probe.deinit(allocator);
    }
};

pub fn hostOsName() []const u8 {
    return switch (builtin.os.tag) {
        .macos => "macos",
        .linux => "linux",
        .windows => "windows",
        else => "unknown",
    };
}

pub fn hostArchName() []const u8 {
    return switch (builtin.cpu.arch) {
        .aarch64 => "arm64",
        .x86_64 => "x86_64",
        else => "unknown",
    };
}

pub fn profileOsName(profile: *const quickdevice.DeviceProfile) []const u8 {
    if (profile.os != .unknown) return profile.os.asString();
    return hostOsName();
}

pub fn profileArchName(profile: *const quickdevice.DeviceProfile) []const u8 {
    if (profile.arch != .unknown) return profile.arch.asString();
    return hostArchName();
}

/// Returns true when any explicit target override (`--endpoint`, `--device`,
/// `QUICKSILVER_ENDPOINT`, or `QPK_DEVICE`) is present.
pub fn hasExplicitTarget(
    target_env: declaration.EnvInput,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) bool {
    return (explicit_ep != null and explicit_ep.?.len > 0) or
        (explicit_device != null and explicit_device.?.len > 0) or
        (target_env.endpoint != null and target_env.endpoint.?.len > 0) or
        (target_env.device != null and target_env.device.?.len > 0);
}

/// Resolves the command's target declaration, host/declared probe (for status line and
/// `QPK_DEVICE_ID` export), and canonical `(backend, os, arch)` triple in one call.
pub fn resolveTargetContext(
    allocator: Allocator,
    io: std.Io,
    target_env: declaration.EnvInput,
    m_opt: ?*const manifest.Manifest,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) !TargetContext {
    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_ep,
        .device = explicit_device,
    }, target_env, cwd_path);
    errdefer decl.deinit(allocator);

    const probe = try recipe.resolveDeclarationWithEnvAlloc(allocator, io, &decl, target_env.home, m_opt);
    return .{
        .decl = decl,
        .probe = probe,
        .os = profileOsName(&probe.device_profile),
        .arch = profileArchName(&probe.device_profile),
    };
}
