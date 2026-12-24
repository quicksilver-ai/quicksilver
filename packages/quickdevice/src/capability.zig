// SPDX-License-Identifier: Apache-2.0
//! Single-owner pure-Zig hardware capability derivation module (`capability`).
//!
//! Zero I/O, zero Objective-C, zero environment reads. Every consumer (runtime Metal
//! backend, host-side backend plugin derivation, `quickdevice` probing, `qpk` live NAX
//! gate, kernel groups, SKU selectors, and tests) computes hardware capabilities from
//! one `QdObservation` value here.

const std = @import("std");
const qd_observe = @import("qd_observe");

pub const QdObservation = qd_observe.QdObservation;

pub const SkuTier = enum {
    base,
    pro,
    max,
    ultra,
};

/// Default Metal resource limit matching stock MLX (`device_info.cpp:39-42`) when
/// `sysctlbyname("iogpu.rsrc_limit")` returns 0 or is unavailable on the host.
pub const DEFAULT_RESOURCE_LIMIT: u32 = 499_000;

/// Single authoritative Metal resource limit rule: observed `iogpu.rsrc_limit` when non-zero,
/// otherwise stock MLX's `499000` fallback.
pub fn resourceLimit(obs: QdObservation) u32 {
    return if (obs.iogpu_resource_limit != 0) obs.iogpu_resource_limit else DEFAULT_RESOURCE_LIMIT;
}

const ParsedArch = struct {
    gen: u32,
    suffix: u8,
};

fn parseArchName(arch_name: []const u8) ?ParsedArch {
    if (arch_name.len < 3) return null;
    const tens_c = arch_name[arch_name.len - 3];
    const ones_c = arch_name[arch_name.len - 2];
    const suffix = arch_name[arch_name.len - 1];
    if (tens_c < '0' or tens_c > '9' or ones_c < '0' or ones_c > '9') return null;
    const is_ascii_alpha = (suffix >= 'a' and suffix <= 'z') or (suffix >= 'A' and suffix <= 'Z');
    if (!is_ascii_alpha) return null;
    return .{
        .gen = @as(u32, tens_c - '0') * 10 + @as(u32, ones_c - '0'),
        .suffix = suffix,
    };
}

/// Single authoritative Apple GPU architecture generation parsed from `MTLDevice.architecture.name`
/// (e.g. `"applegpu_g17s"` -> `17`). Returns `0` when absent or malformed.
pub fn archGen(obs: QdObservation) u32 {
    const parsed = parseArchName(obs.archNameSlice()) orelse return 0;
    return parsed.gen;
}

/// Single authoritative Apple GPU architecture suffix parsed from `MTLDevice.architecture.name`
/// (e.g. `"applegpu_g17s"` -> `'s'`). Returns `0` when absent or malformed.
pub fn archSuffix(obs: QdObservation) u8 {
    const parsed = parseArchName(obs.archNameSlice()) orelse return 0;
    return parsed.suffix;
}

/// Single authoritative Apple Silicon Mac chip family (`"M1"`..`"M5"`) derived strictly from
/// observed `MTLDevice.architecture.name` via `archGen` / `archSuffix`.
/// Returns `null` on Apple Paravirtual devices, phone GPUs (`'p'`), and unknown/future generations.
pub fn appleChipFamily(obs: QdObservation) ?[]const u8 {
    if (archSuffix(obs) == 'p') return null;
    return switch (archGen(obs)) {
        13 => "M1",
        14 => "M2",
        15 => "M3",
        16 => "M4",
        17 => "M5",
        else => null,
    };
}

/// Single authoritative NAX eligibility rule (D1a, matching MLX `is_nax_available`):
/// `@available(macOS 26.2, *)` (`obs.os_at_least_macos_26_2 != 0`) AND observed
/// `MTLDevice.architecture.name` generation >= 17 (>= 18 for phone suffix `'p'`).
pub fn naxEligible(obs: QdObservation) bool {
    if (obs.os_at_least_macos_26_2 == 0) return false;
    const parsed = parseArchName(obs.archNameSlice()) orelse return false;
    const min_gen: u32 = if (parsed.suffix == 'p') 18 else 17;
    return parsed.gen >= min_gen;
}

/// Single authoritative Metal language version ladder (`major << 16 | minor`), derived from
/// observed `@available(macOS ...)` flags (matching MLX's OS-version mechanism):
/// - macOS 27+ -> Metal 4.1 (`(4 << 16) | 1`)
/// - macOS 26  -> Metal 4.0 (`4 << 16`)
/// - macOS 15  -> Metal 3.2 (`(3 << 16) | 2`)
/// - macOS <15 -> Metal 3.1 (`(3 << 16) | 1`)
pub fn metalLanguageVersion(obs: QdObservation) u32 {
    if (obs.os_at_least_macos_27 != 0) return (4 << 16) | 1;
    if (obs.os_at_least_macos_26 != 0) return 4 << 16;
    if (obs.os_at_least_macos_15 != 0) return (3 << 16) | 2;
    return (3 << 16) | 1;
}

/// Returns true iff Metal 4.0+ is supported on the observed host OS.
pub fn metal4(obs: QdObservation) bool {
    return metalLanguageVersion(obs) >= (4 << 16);
}

/// Returns the Apple GPU family number (7..10), or 0 for non-Apple / unknown GPUs.
/// Prefers hardware-observed `supportsFamily` flags; falls back to device name only when
/// no family flag is set.
pub fn appleFamily(obs: QdObservation) u32 {
    if (obs.supports_apple10 != 0) return 10;
    if (obs.supports_apple9 != 0) return 9;
    if (obs.supports_apple8 != 0) return 8;
    if (obs.supports_apple7 != 0) return 7;
    const nm = obs.nameSlice();
    if (std.mem.indexOf(u8, nm, "M5") != null) return 10;
    if (std.mem.indexOf(u8, nm, "M4") != null or std.mem.indexOf(u8, nm, "M3") != null) return 9;
    if (std.mem.indexOf(u8, nm, "M2") != null) return 8;
    if (std.mem.indexOf(u8, nm, "M1") != null) return 7;
    return 0;
}

/// Single authoritative BF16 capability rule (D4): Apple GPU family >= 9 (M3+).
/// Recorded in `quickdevice` profiles; no runtime gate until a recipe requires bf16.
pub fn bf16(obs: QdObservation) bool {
    return appleFamily(obs) >= 9;
}

/// Single authoritative `simdgroup_matrix` capability rule (#301 G6): Apple GPU family >= 7 (M1+).
/// Derived directly from observed hardware so uncataloged Apple Silicon GPUs match `apple-metal`.
pub fn simdgroupMatrix(obs: QdObservation) bool {
    return appleFamily(obs) >= 7;
}

/// Single authoritative MLX-C / `turbonax` architecture string (`applegpu_g13g`..`applegpu_g17d`)
/// derived from a `QdObservation` (#296 D10, replacing `src/c/qs_metal.m:qs_device_arch_name`).
/// Preserves exact D7 mapping across M1..M5 (all SKU sizes) pending M5 Max A/B:
///   - M5 (all sizes) or Apple10 -> `"applegpu_g17d"`
///   - M4 (all sizes) or Apple9 fallback -> `"applegpu_g16g"`
///   - M3 (all sizes) -> `"applegpu_g15g"`
///   - M2 (all sizes) or Apple8 fallback -> `"applegpu_g14g"`
///   - M1 (all sizes) or Apple7 fallback -> `"applegpu_g13g"`
///   - otherwise -> `"applegpu_unknown"`
pub fn mlxArchString(obs: QdObservation) []const u8 {
    const nm = obs.nameSlice();
    if (std.mem.indexOf(u8, nm, "M5") != null or obs.supports_apple10 != 0) return "applegpu_g17d";
    if (std.mem.indexOf(u8, nm, "M4") != null) return "applegpu_g16g";
    if (std.mem.indexOf(u8, nm, "M3") != null) return "applegpu_g15g";
    if (std.mem.indexOf(u8, nm, "M2") != null) return "applegpu_g14g";
    if (std.mem.indexOf(u8, nm, "M1") != null) return "applegpu_g13g";
    if (obs.supports_apple9 != 0) return "applegpu_g16g";
    if (obs.supports_apple8 != 0) return "applegpu_g14g";
    if (obs.supports_apple7 != 0) return "applegpu_g13g";
    return "applegpu_unknown";
}

/// Private helper: classifies an Apple Silicon SKU tier from a device name slice.
/// Public callers MUST go through `skuTier(obs)` (governed by zigcheck `CAP-1`).
fn skuTierFromName(name: []const u8) SkuTier {
    if (std.mem.indexOf(u8, name, "Ultra") != null) return .ultra;
    if (std.mem.indexOf(u8, name, "Max") != null) return .max;
    if (std.mem.indexOf(u8, name, "Pro") != null) return .pro;
    return .base;
}

/// Single authoritative SKU tier classifier over a `QdObservation`.
pub fn skuTier(obs: QdObservation) SkuTier {
    return skuTierFromName(obs.nameSlice());
}

fn makeTestObs(
    os_major: u32,
    os_minor: u32,
    os_patch: u32,
    name: []const u8,
    arch_name: []const u8,
    apple_family: u32,
) QdObservation {
    var obs: QdObservation = .{
        .os_major = os_major,
        .os_minor = os_minor,
        .os_patch = os_patch,
        .has_unified_memory = 1,
        .supports_apple7 = if (apple_family >= 7) 1 else 0,
        .supports_apple8 = if (apple_family >= 8) 1 else 0,
        .supports_apple9 = if (apple_family >= 9) 1 else 0,
        .supports_apple10 = if (apple_family >= 10) 1 else 0,
        .supports_metal3 = if (apple_family >= 7) 1 else 0,
        .os_at_least_macos_15 = if (os_major >= 15) 1 else 0,
        .os_at_least_macos_26 = if (os_major >= 26) 1 else 0,
        .os_at_least_macos_26_2 = if (os_major > 26 or (os_major == 26 and os_minor >= 2)) 1 else 0,
        .os_at_least_macos_27 = if (os_major >= 27) 1 else 0,
    };
    obs.setName(name);
    obs.setArchName(arch_name);
    return obs;
}

test "capability.naxEligible: MLX table (macOS 26.2+ and arch gen >= 17, >= 18 for p)" {
    const Case = struct {
        os_major: u32,
        os_minor: u32,
        arch: []const u8,
        family: u32,
        expected: bool,
    };
    const cases = [_]Case{
        // M1-M4 on macOS 26.2+ -> false
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g13g", .family = 7, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g14g", .family = 8, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g15g", .family = 9, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g15s", .family = 9, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g15d", .family = 9, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g16g", .family = 9, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g16s", .family = 9, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g16d", .family = 9, .expected = false },
        // M5 (gen 17, Apple10) on macOS 26.0 / 26.1 -> false (kills legacy Metal 4 && Apple10 rule)
        .{ .os_major = 26, .os_minor = 0, .arch = "applegpu_g17g", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 1, .arch = "applegpu_g17g", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 1, .arch = "applegpu_g17s", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 1, .arch = "applegpu_g17d", .family = 10, .expected = false },
        .{ .os_major = 15, .os_minor = 9, .arch = "applegpu_g17d", .family = 10, .expected = false },
        // M5 (gen 17) and M6 (gen 18) on macOS 26.2+ / 27.0 -> true
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g17g", .family = 10, .expected = true },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g17s", .family = 10, .expected = true },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g17d", .family = 10, .expected = true },
        .{ .os_major = 26, .os_minor = 3, .arch = "applegpu_g17c", .family = 10, .expected = true },
        .{ .os_major = 27, .os_minor = 0, .arch = "applegpu_g17d", .family = 10, .expected = true },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g18g", .family = 10, .expected = true },
        // Phone suffix 'p': requires gen >= 18 and macOS 26.2+
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g17p", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g18p", .family = 10, .expected = true },
        .{ .os_major = 26, .os_minor = 1, .arch = "applegpu_g18p", .family = 10, .expected = false },
        // Malformed / empty / unknown arch strings -> false
        .{ .os_major = 26, .os_minor = 2, .arch = "", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "ab", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_unknown", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "paravirtual", .family = 0, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "999", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g2?s", .family = 10, .expected = false },
        .{ .os_major = 26, .os_minor = 2, .arch = "applegpu_g17", .family = 10, .expected = false },
    };
    for (cases) |c| {
        const obs = makeTestObs(c.os_major, c.os_minor, 0, "Apple M5", c.arch, c.family);
        try std.testing.expectEqual(c.expected, naxEligible(obs));
    }
}

test "capability.metalLanguageVersion and capability.metal4: OS major version ladder" {
    try std.testing.expectEqual(@as(u32, (4 << 16) | 1), metalLanguageVersion(makeTestObs(27, 0, 0, "Apple M5", "applegpu_g17d", 10)));
    try std.testing.expectEqual(@as(u32, (4 << 16) | 1), metalLanguageVersion(makeTestObs(28, 1, 0, "Apple M5", "applegpu_g17d", 10)));
    try std.testing.expectEqual(@as(u32, 4 << 16), metalLanguageVersion(makeTestObs(26, 2, 0, "Apple M5", "applegpu_g17d", 10)));
    try std.testing.expectEqual(@as(u32, 4 << 16), metalLanguageVersion(makeTestObs(26, 0, 0, "Apple M5", "applegpu_g17d", 10)));
    try std.testing.expectEqual(@as(u32, (3 << 16) | 2), metalLanguageVersion(makeTestObs(15, 4, 0, "Apple M4", "applegpu_g16g", 9)));
    try std.testing.expectEqual(@as(u32, (3 << 16) | 1), metalLanguageVersion(makeTestObs(14, 5, 0, "Apple M3", "applegpu_g15g", 9)));
    try std.testing.expectEqual(@as(u32, (3 << 16) | 1), metalLanguageVersion(makeTestObs(13, 6, 0, "Apple M2", "applegpu_g14g", 8)));

    try std.testing.expect(metal4(makeTestObs(27, 0, 0, "Apple M5", "applegpu_g17d", 10)));
    try std.testing.expect(metal4(makeTestObs(26, 0, 0, "Apple M5", "applegpu_g17d", 10)));
    try std.testing.expect(!metal4(makeTestObs(15, 9, 0, "Apple M4", "applegpu_g16g", 9)));
    try std.testing.expect(!metal4(makeTestObs(14, 0, 0, "Apple M3", "applegpu_g15g", 9)));
}

test "capability.appleFamily and capability.bf16: hardware flags with name fallback" {
    try std.testing.expectEqual(@as(u32, 10), appleFamily(makeTestObs(26, 2, 0, "Apple M5 Max", "applegpu_g17s", 10)));
    try std.testing.expectEqual(@as(u32, 9), appleFamily(makeTestObs(26, 2, 0, "Apple M4", "applegpu_g16g", 9)));
    try std.testing.expectEqual(@as(u32, 8), appleFamily(makeTestObs(26, 2, 0, "Apple M2", "applegpu_g14g", 8)));
    try std.testing.expectEqual(@as(u32, 7), appleFamily(makeTestObs(26, 2, 0, "Apple M1", "applegpu_g13g", 7)));
    try std.testing.expectEqual(@as(u32, 0), appleFamily(makeTestObs(26, 2, 0, "Apple Paravirtual device", "", 0)));

    // Name fallback only when no hardware supports_apple* flag is set:
    try std.testing.expectEqual(@as(u32, 10), appleFamily(makeTestObs(26, 2, 0, "Apple M5", "", 0)));
    try std.testing.expectEqual(@as(u32, 9), appleFamily(makeTestObs(26, 2, 0, "Apple M3 Pro", "", 0)));

    // D4 bf16 rule: Apple9+ (M3/M4/M5) = true; M1/M2/Paravirtual = false
    try std.testing.expect(bf16(makeTestObs(26, 2, 0, "Apple M5", "applegpu_g17g", 10)));
    try std.testing.expect(bf16(makeTestObs(26, 2, 0, "Apple M4", "applegpu_g16g", 9)));
    try std.testing.expect(bf16(makeTestObs(26, 2, 0, "Apple M3", "applegpu_g15g", 9)));
    try std.testing.expect(!bf16(makeTestObs(26, 2, 0, "Apple M2", "applegpu_g14g", 8)));
    try std.testing.expect(!bf16(makeTestObs(26, 2, 0, "Apple M1", "applegpu_g13g", 7)));
    try std.testing.expect(!bf16(makeTestObs(26, 2, 0, "Apple Paravirtual device", "", 0)));
}

test "capability.simdgroupMatrix: Apple7+ (M1+) only (#301 G6)" {
    try std.testing.expect(simdgroupMatrix(makeTestObs(26, 2, 0, "Apple M5 Ultra", "applegpu_g17d", 10)));
    try std.testing.expect(simdgroupMatrix(makeTestObs(26, 2, 0, "Apple M4", "applegpu_g16g", 9)));
    try std.testing.expect(simdgroupMatrix(makeTestObs(26, 2, 0, "Apple M3", "applegpu_g15g", 9)));
    try std.testing.expect(simdgroupMatrix(makeTestObs(26, 2, 0, "Apple M2", "applegpu_g14g", 8)));
    try std.testing.expect(simdgroupMatrix(makeTestObs(26, 2, 0, "Apple M1", "applegpu_g13g", 7)));
    try std.testing.expect(simdgroupMatrix(makeTestObs(26, 2, 0, "Apple Custom Uncataloged", "", 7)));
    try std.testing.expect(!simdgroupMatrix(makeTestObs(26, 2, 0, "Apple Paravirtual device", "applegpu_paravirt", 0)));
    try std.testing.expect(!simdgroupMatrix(makeTestObs(26, 2, 0, "Unknown GPU", "", 0)));
}

test "capability.mlxArchString: exact table for M1..M5 all SKU sizes and family fallbacks (#296 D10)" {
    const Case = struct {
        name: []const u8,
        arch: []const u8,
        family: u32,
        expected: []const u8,
    };
    const cases = [_]Case{
        // M1 (all sizes)
        .{ .name = "Apple M1", .arch = "applegpu_g13g", .family = 7, .expected = "applegpu_g13g" },
        .{ .name = "Apple M1 Pro", .arch = "applegpu_g13s", .family = 7, .expected = "applegpu_g13g" },
        .{ .name = "Apple M1 Max", .arch = "applegpu_g13c", .family = 7, .expected = "applegpu_g13g" },
        .{ .name = "Apple M1 Ultra", .arch = "applegpu_g13d", .family = 7, .expected = "applegpu_g13g" },
        // M2 (all sizes)
        .{ .name = "Apple M2", .arch = "applegpu_g14g", .family = 8, .expected = "applegpu_g14g" },
        .{ .name = "Apple M2 Pro", .arch = "applegpu_g14s", .family = 8, .expected = "applegpu_g14g" },
        .{ .name = "Apple M2 Max", .arch = "applegpu_g14c", .family = 8, .expected = "applegpu_g14g" },
        .{ .name = "Apple M2 Ultra", .arch = "applegpu_g14d", .family = 8, .expected = "applegpu_g14g" },
        // M3 (all sizes)
        .{ .name = "Apple M3", .arch = "applegpu_g15g", .family = 9, .expected = "applegpu_g15g" },
        .{ .name = "Apple M3 Pro", .arch = "applegpu_g15s", .family = 9, .expected = "applegpu_g15g" },
        .{ .name = "Apple M3 Max", .arch = "applegpu_g15c", .family = 9, .expected = "applegpu_g15g" },
        .{ .name = "Apple M3 Ultra", .arch = "applegpu_g15d", .family = 9, .expected = "applegpu_g15g" },
        // M4 (all sizes)
        .{ .name = "Apple M4", .arch = "applegpu_g16g", .family = 9, .expected = "applegpu_g16g" },
        .{ .name = "Apple M4 Pro", .arch = "applegpu_g16s", .family = 9, .expected = "applegpu_g16g" },
        .{ .name = "Apple M4 Max", .arch = "applegpu_g16c", .family = 9, .expected = "applegpu_g16g" },
        .{ .name = "Apple M4 Ultra", .arch = "applegpu_g16d", .family = 9, .expected = "applegpu_g16g" },
        // M5 (all sizes)
        .{ .name = "Apple M5", .arch = "applegpu_g17g", .family = 10, .expected = "applegpu_g17d" },
        .{ .name = "Apple M5 Pro", .arch = "applegpu_g17s", .family = 10, .expected = "applegpu_g17d" },
        .{ .name = "Apple M5 Max", .arch = "applegpu_g17s", .family = 10, .expected = "applegpu_g17d" },
        .{ .name = "Apple M5 Ultra", .arch = "applegpu_g17d", .family = 10, .expected = "applegpu_g17d" },
        // Family-only fallbacks when chip name has no M1..M5 substring
        .{ .name = "Apple GPU", .arch = "", .family = 10, .expected = "applegpu_g17d" },
        .{ .name = "Apple GPU", .arch = "", .family = 9, .expected = "applegpu_g16g" },
        .{ .name = "Apple GPU", .arch = "", .family = 8, .expected = "applegpu_g14g" },
        .{ .name = "Apple GPU", .arch = "", .family = 7, .expected = "applegpu_g13g" },
        // Unknown / paravirtual GPU
        .{ .name = "Apple Paravirtual device", .arch = "", .family = 0, .expected = "applegpu_unknown" },
        .{ .name = "", .arch = "", .family = 0, .expected = "applegpu_unknown" },
    };
    for (cases) |tc| {
        const obs = makeTestObs(26, 2, 0, tc.name, tc.arch, tc.family);
        try std.testing.expectEqualStrings(tc.expected, mlxArchString(obs));
    }
}

test "capability.skuTier: classifies Base, Pro, Max, Ultra" {
    try std.testing.expectEqual(SkuTier.ultra, skuTier(makeTestObs(26, 2, 0, "Apple M5 Ultra", "applegpu_g17d", 10)));
    try std.testing.expectEqual(SkuTier.max, skuTier(makeTestObs(26, 2, 0, "Apple M5 Max", "applegpu_g17s", 10)));
    try std.testing.expectEqual(SkuTier.pro, skuTier(makeTestObs(26, 2, 0, "Apple M4 Pro", "applegpu_g16s", 9)));
    try std.testing.expectEqual(SkuTier.base, skuTier(makeTestObs(26, 2, 0, "Apple M5", "applegpu_g17g", 10)));
    try std.testing.expectEqual(SkuTier.base, skuTier(makeTestObs(26, 2, 0, "Apple Paravirtual device", "", 0)));
}

test "capability: naxEligible and metalLanguageVersion key on @available flags, not sysctl os_major/os_minor" {
    // Compatibility-versioned host process where sysctl reports 16.0 while @available reports 26.2+:
    // capability rules must follow the @available flags (D5 parity with MLX).
    var compat_ok = makeTestObs(16, 0, 0, "Apple M5 Max", "applegpu_g17s", 10);
    compat_ok.os_at_least_macos_15 = 1;
    compat_ok.os_at_least_macos_26 = 1;
    compat_ok.os_at_least_macos_26_2 = 1;
    compat_ok.os_at_least_macos_27 = 0;
    try std.testing.expect(naxEligible(compat_ok));
    try std.testing.expectEqual(@as(u32, 4 << 16), metalLanguageVersion(compat_ok));

    // Conversely, if sysctl says 27.0 while @available flags are false, capabilities stay gated off.
    var compat_denied = makeTestObs(27, 0, 0, "Apple M5 Max", "applegpu_g17s", 10);
    compat_denied.os_at_least_macos_15 = 0;
    compat_denied.os_at_least_macos_26 = 0;
    compat_denied.os_at_least_macos_26_2 = 0;
    compat_denied.os_at_least_macos_27 = 0;
    try std.testing.expect(!naxEligible(compat_denied));
    try std.testing.expectEqual(@as(u32, (3 << 16) | 1), metalLanguageVersion(compat_denied));
}

test "capability.resourceLimit: 0 falls back to 499000, non-zero passes through" {
    var obs = makeTestObs(26, 2, 0, "Apple M5 Max", "applegpu_g17s", 10);
    obs.iogpu_resource_limit = 0;
    try std.testing.expectEqual(@as(u32, 499_000), resourceLimit(obs));

    obs.iogpu_resource_limit = 750_000;
    try std.testing.expectEqual(@as(u32, 750_000), resourceLimit(obs));

    obs.iogpu_resource_limit = 1;
    try std.testing.expectEqual(@as(u32, 1), resourceLimit(obs));
}

test "capability.archGen and capability.archSuffix: parse valid arch names and return 0 on malformed" {
    const m5_max = makeTestObs(26, 2, 0, "Apple M5 Max", "applegpu_g17s", 10);
    try std.testing.expectEqual(@as(u32, 17), archGen(m5_max));
    try std.testing.expectEqual(@as(u8, 's'), archSuffix(m5_max));

    const phone = makeTestObs(26, 2, 0, "Apple A19", "applegpu_g18p", 10);
    try std.testing.expectEqual(@as(u32, 18), archGen(phone));
    try std.testing.expectEqual(@as(u8, 'p'), archSuffix(phone));

    const bad = makeTestObs(26, 2, 0, "Apple Paravirtual device", "paravirtual", 0);
    try std.testing.expectEqual(@as(u32, 0), archGen(bad));
    try std.testing.expectEqual(@as(u8, 0), archSuffix(bad));
}

test "capability.appleChipFamily: classifies M1..M5 strictly from observed arch name" {
    const cases = [_]struct {
        arch: []const u8,
        want: ?[]const u8,
    }{
        .{ .arch = "applegpu_g13g", .want = "M1" },
        .{ .arch = "applegpu_g14g", .want = "M2" },
        .{ .arch = "applegpu_g15s", .want = "M3" },
        .{ .arch = "applegpu_g16s", .want = "M4" },
        .{ .arch = "applegpu_g17g", .want = "M5" },
        .{ .arch = "applegpu_g17s", .want = "M5" },
        .{ .arch = "applegpu_g17d", .want = "M5" },
        .{ .arch = "applegpu_g17c", .want = "M5" },
        .{ .arch = "applegpu_g17p", .want = null },
        .{ .arch = "applegpu_g18s", .want = null },
        .{ .arch = "", .want = null },
        .{ .arch = "paravirtual", .want = null },
    };
    for (cases) |tc| {
        var obs: QdObservation = .{};
        obs.setArchName(tc.arch);
        const got = appleChipFamily(obs);
        if (tc.want) |w| {
            try std.testing.expect(got != null);
            try std.testing.expectEqualStrings(w, got.?);
        } else {
            try std.testing.expect(got == null);
        }
    }
}
