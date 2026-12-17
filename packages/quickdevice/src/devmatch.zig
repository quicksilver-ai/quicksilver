//! Unified device capability matcher and partial-order selector (`devmatch`).
//!
//! Pure Zig (`std`-only; zero libc, zero Metal/ObjC) so `quickdevice`, `quickpack` (`qpk`),
//! and core `src/` kernel/plugin registries share one device record, one predicate language,
//! and one specificity order.
//!
//! Ordering invariant:
//! - Identity tier: `device_id` (4) > `chip` (3) > `gpu_family` (2) > `vendor` (1) > none (0).
//! - Strict partial order `A ≻ B` (`outranks`): `tier(A) > tier(B)`, or equal tiers and
//!   `A` is strictly inside `B` (`contains(B, A) and !contains(A, B)`).
//! - Because every field is independent, `contains(B, A)` guarantees `tier(A) >= tier(B)`,
//!   so containment never contradicts tier.
//! - `seal` checks the entire candidate set once and refuses any same-pinned, same-tier,
//!   overlapping, non-strictly-nested pair with equal `(priority, contract_minor)`, naming both.
//! - `select(sealed, device)` picks the unique winner among accepting candidates
//!   (pinned filter -> highest tier & minimal under containment -> priority -> contract_minor).
//! - `chain(sealed, device)` orders all accepting candidates least-specific-first so
//!   `select` is always the final element and recipe application ignores input/CLI order.

const std = @import("std");
pub const profile = @import("profile.zig");
pub const yaml = @import("yaml.zig");

const Allocator = std.mem.Allocator;

pub const CURRENT_SCHEMA_VERSION = profile.CURRENT_SCHEMA_VERSION;
pub const DeviceProfile = profile.DeviceProfile;
pub const Vendor = profile.Vendor;
pub const Arch = profile.Arch;
pub const Os = profile.Os;

// ── Errors ───────────────────────────────────────────────────────────────────

pub const ValidateError = error{
    InvalidPattern,
    InvalidEnumValue,
    InvalidDriverVersion,
    InvalidInterval,
    EmptyConstraint,
    FallbackRequired,
    UnsupportedPredicate,
    ConflictingConstraint,
};

pub const ParseError = yaml.YamlError || ValidateError || error{
    DuplicateConstraint,
    UnknownPredicateKey,
};

pub const SealError = ValidateError || error{
    AmbiguousTie,
};

// ── Normalized Backend Enum & Enum Bitsets ───────────────────────────────────

pub const Backend = enum(u8) {
    unknown = 0,
    metal = 1,
    cuda = 2,
    hip = 3,
    rdna4_hsa = 4,
    cpu = 5,

    pub fn asString(self: Backend) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .metal => "metal",
            .cuda => "cuda",
            .hip => "hip",
            .rdna4_hsa => "rdna4_hsa",
            .cpu => "cpu",
        };
    }

    pub fn parse(raw: []const u8) ?Backend {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "metal")) return .metal;
        if (std.ascii.eqlIgnoreCase(s, "cuda")) return .cuda;
        if (std.ascii.eqlIgnoreCase(s, "hip")) return .hip;
        if (std.ascii.eqlIgnoreCase(s, "rdna4_hsa") or std.ascii.eqlIgnoreCase(s, "rdna4-hsa")) return .rdna4_hsa;
        if (std.ascii.eqlIgnoreCase(s, "cpu")) return .cpu;
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        return null;
    }
};

/// Compact bitset constraint over a capability enum whose `.unknown` variant has tag 0.
/// `mask == 0` represents an unconstrained field (matches every device, including `.unknown`).
pub fn EnumSet(comptime E: type) type {
    return struct {
        const Self = @This();

        mask: u8 = 0,

        pub const any: Self = .{ .mask = 0 };

        fn bitFor(val: E) u8 {
            const raw = @intFromEnum(val);
            std.debug.assert(raw > 0 and raw <= 8);
            return @as(u8, 1) << @intCast(raw - 1);
        }

        fn validMask() u8 {
            var all: u8 = 0;
            for (std.enums.values(E)) |v| {
                const raw = @intFromEnum(v);
                if (raw > 0) {
                    all |= @as(u8, 1) << @intCast(raw - 1);
                }
            }
            return all;
        }

        pub fn isEmpty(self: Self) bool {
            return self.mask == 0;
        }

        pub fn one(val: E) Self {
            if (val == .unknown) return .{ .mask = 0 };
            return .{ .mask = bitFor(val) };
        }

        pub fn fromSlice(vals: []const E) ValidateError!Self {
            if (vals.len == 0) return error.EmptyConstraint;
            var out: Self = .{};
            for (vals) |v| {
                if (v == .unknown) return error.InvalidEnumValue;
                out.mask |= bitFor(v);
            }
            return out;
        }

        pub fn add(self: *Self, val: E) ValidateError!void {
            if (val == .unknown) return error.InvalidEnumValue;
            self.mask |= bitFor(val);
        }

        pub fn validate(self: Self) ValidateError!void {
            if ((self.mask & ~validMask()) != 0) return error.InvalidEnumValue;
        }

        pub fn accepts(self: Self, val: E) bool {
            if (self.mask == 0) return true;
            if (val == .unknown) return false;
            return (self.mask & bitFor(val)) != 0;
        }

        /// True iff every device value accepted by `inner` is also accepted by `self`.
        pub fn contains(self: Self, inner: Self) bool {
            if (self.mask == 0) return true;
            if (inner.mask == 0) return false;
            return (inner.mask & ~self.mask) == 0;
        }

        /// True iff some known enum value is accepted by both `self` and `other`.
        pub fn overlaps(self: Self, other: Self) bool {
            if (self.mask == 0 or other.mask == 0) return true;
            return (self.mask & other.mask) != 0;
        }

        pub fn firstValue(self: Self) ?E {
            for (std.enums.values(E)) |v| {
                if (@intFromEnum(v) > 0 and (self.mask & bitFor(v)) != 0) return v;
            }
            return null;
        }
    };
}

pub const VendorSet = EnumSet(Vendor);
pub const ArchSet = EnumSet(Arch);
pub const OsSet = EnumSet(Os);
pub const BackendSet = EnumSet(Backend);

// ── Scalar / Pattern Helpers ─────────────────────────────────────────────────

pub fn isKnown(value: []const u8) bool {
    return value.len != 0 and !std.ascii.eqlIgnoreCase(value, "unknown");
}

/// Prefix-only string pattern: either an exact case-insensitive literal or `prefix*`.
/// `?`, bare `*`, interior `*`, multiple `*`, empty strings, and `"unknown"` are refused.
pub const StringPattern = struct {
    /// Normalized literal or prefix text (never includes the trailing `*`).
    value: []const u8,
    is_prefix: bool = false,

    pub fn exact(val: []const u8) StringPattern {
        return .{ .value = val, .is_prefix = false };
    }

    pub fn prefix(val: []const u8) StringPattern {
        return .{ .value = val, .is_prefix = true };
    }

    pub fn parse(raw: []const u8) ValidateError!StringPattern {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (raw.len == 0 or trimmed.len == 0) return error.InvalidPattern;
        if (std.ascii.eqlIgnoreCase(trimmed, "unknown")) return error.InvalidPattern;
        if (std.mem.indexOfScalar(u8, raw, '?') != null) return error.InvalidPattern;

        if (std.mem.indexOfScalar(u8, raw, '*')) |star_idx| {
            if (star_idx == 0 or star_idx != raw.len - 1) return error.InvalidPattern;
            const pref = raw[0..star_idx];
            const pref_trimmed = std.mem.trim(u8, pref, " \t\r\n");
            if (pref_trimmed.len == 0 or std.ascii.eqlIgnoreCase(pref_trimmed, "unknown")) {
                return error.InvalidPattern;
            }
            return .{ .value = pref, .is_prefix = true };
        }
        return .{ .value = raw, .is_prefix = false };
    }

    pub fn validate(self: StringPattern) ValidateError!void {
        const trimmed = std.mem.trim(u8, self.value, " \t\r\n");
        if (self.value.len == 0 or trimmed.len == 0) return error.InvalidPattern;
        if (std.ascii.eqlIgnoreCase(trimmed, "unknown")) return error.InvalidPattern;
        if (std.mem.indexOfAny(u8, self.value, "*?") != null) return error.InvalidPattern;
    }

    pub fn matches(self: StringPattern, text: []const u8) bool {
        if (!isKnown(text)) return false;
        if (self.is_prefix) {
            return text.len >= self.value.len and
                std.ascii.eqlIgnoreCase(text[0..self.value.len], self.value);
        }
        return std.ascii.eqlIgnoreCase(text, self.value);
    }

    /// True iff every string accepted by `inner` is also accepted by `self`.
    pub fn contains(self: StringPattern, inner: StringPattern) bool {
        if (self.is_prefix) {
            return inner.value.len >= self.value.len and
                std.ascii.eqlIgnoreCase(inner.value[0..self.value.len], self.value);
        }
        return !inner.is_prefix and std.ascii.eqlIgnoreCase(self.value, inner.value);
    }

    /// True iff some string is accepted by both `self` and `other`.
    pub fn overlaps(self: StringPattern, other: StringPattern) bool {
        return self.contains(other) or other.contains(self);
    }
};

pub fn stringSetAccepts(set: []const StringPattern, text: []const u8) bool {
    if (set.len == 0) return true;
    for (set) |pat| {
        if (pat.matches(text)) return true;
    }
    return false;
}

pub fn stringSetContains(outer: []const StringPattern, inner: []const StringPattern) bool {
    if (outer.len == 0) return true;
    if (inner.len == 0) return false;
    for (inner) |a| {
        var covered = false;
        for (outer) |b| {
            if (b.contains(a)) {
                covered = true;
                break;
            }
        }
        if (!covered) return false;
    }
    return true;
}

pub fn stringSetOverlaps(a: []const StringPattern, b: []const StringPattern) bool {
    if (a.len == 0 or b.len == 0) return true;
    for (a) |pa| {
        for (b) |pb| {
            if (pa.overlaps(pb)) return true;
        }
    }
    return false;
}

/// Validates a single endpoint constraint name (`rdna4`, `rdna4-gfx1201`, `metal`, etc.).
/// Refuses empty strings, `"unknown"`, `"default"`, wildcards (`*`, `?`), and leading/trailing `-`.
pub fn validateEndpointPattern(raw: []const u8) ValidateError!void {
    if (raw.len == 0) return error.InvalidPattern;
    if (std.mem.trim(u8, raw, " \t\r\n").len != raw.len) return error.InvalidPattern;
    if (std.ascii.eqlIgnoreCase(raw, "unknown") or std.ascii.eqlIgnoreCase(raw, "default")) {
        return error.InvalidPattern;
    }
    if (std.mem.indexOfAny(u8, raw, "*?") != null) return error.InvalidPattern;
    if (raw[0] == '-' or raw[raw.len - 1] == '-') return error.InvalidPattern;
}

/// `rdna4` accepts `rdna4` and `rdna4-*` (case-insensitive `-` segment prefix).
pub fn endpointMatches(pattern: []const u8, candidate: []const u8) bool {
    if (!isKnown(pattern) or !isKnown(candidate)) return false;
    if (std.ascii.eqlIgnoreCase(pattern, candidate)) return true;
    return candidate.len > pattern.len and
        std.ascii.eqlIgnoreCase(candidate[0..pattern.len], pattern) and
        candidate[pattern.len] == '-';
}

pub fn endpointSetAccepts(set: []const []const u8, active_endpoint: []const u8) bool {
    if (set.len == 0) return true;
    if (!isKnown(active_endpoint)) return false;
    for (set) |pat| {
        if (endpointMatches(pat, active_endpoint)) return true;
    }
    return false;
}

pub fn endpointSetContains(outer: []const []const u8, inner: []const []const u8) bool {
    if (outer.len == 0) return true;
    if (inner.len == 0) return false;
    for (inner) |a| {
        var covered = false;
        for (outer) |b| {
            if (endpointMatches(b, a)) {
                covered = true;
                break;
            }
        }
        if (!covered) return false;
    }
    return true;
}

pub fn endpointSetOverlaps(a: []const []const u8, b: []const []const u8) bool {
    if (a.len == 0 or b.len == 0) return true;
    for (a) |pa| {
        for (b) |pb| {
            if (endpointMatches(pa, pb) or endpointMatches(pb, pa)) return true;
        }
    }
    return false;
}

pub fn validateExactToken(raw: []const u8) ValidateError!void {
    if (raw.len == 0) return error.InvalidPattern;
    if (std.mem.trim(u8, raw, " \t\r\n").len != raw.len) return error.InvalidPattern;
    if (std.ascii.eqlIgnoreCase(raw, "unknown")) return error.InvalidPattern;
    if (std.mem.indexOfAny(u8, raw, "*?") != null) return error.InvalidPattern;
}

fn tokenListHas(tokens: []const []const u8, want: []const u8) bool {
    for (tokens) |tok| {
        if (isKnown(tok) and std.ascii.eqlIgnoreCase(tok, want)) return true;
    }
    return false;
}

/// For required token sets (features, tags), every token required by `outer` must
/// also be required by `inner` (`outer ⊆ inner` as sets of required names).
pub fn requiredSetContains(outer: []const []const u8, inner: []const []const u8) bool {
    for (outer) |need| {
        if (!tokenListHas(inner, need)) return false;
    }
    return true;
}

// ── Closed Numeric Intervals ─────────────────────────────────────────────────

pub const Interval = struct {
    min: ?u32 = null,
    max: ?u32 = null,

    pub const any: Interval = .{};

    pub fn atLeast(lo_val: u32) Interval {
        return .{ .min = lo_val, .max = null };
    }

    pub fn atMost(hi_val: u32) Interval {
        return .{ .min = null, .max = hi_val };
    }

    pub fn between(lo_val: u32, hi_val: u32) Interval {
        return .{ .min = lo_val, .max = hi_val };
    }

    pub fn exact(val: u32) Interval {
        return .{ .min = val, .max = val };
    }

    pub fn isConstrained(self: Interval) bool {
        return self.min != null or self.max != null;
    }

    pub fn lo(self: Interval) u32 {
        return self.min orelse 0;
    }

    pub fn hi(self: Interval) u32 {
        return self.max orelse std.math.maxInt(u32);
    }

    pub fn validate(self: Interval) ValidateError!void {
        if (self.min != null and self.max != null and self.min.? > self.max.?) {
            return error.InvalidInterval;
        }
    }

    pub fn accepts(self: Interval, val: ?u32) bool {
        if (!self.isConstrained()) return true;
        const v = val orelse return false;
        return v >= self.lo() and v <= self.hi();
    }

    pub fn contains(self: Interval, inner: Interval) bool {
        if (!self.isConstrained()) return true;
        if (!inner.isConstrained()) return false;
        return inner.lo() >= self.lo() and inner.hi() <= self.hi();
    }

    pub fn overlaps(self: Interval, other: Interval) bool {
        if (!self.isConstrained() or !other.isConstrained()) return true;
        return @max(self.lo(), other.lo()) <= @min(self.hi(), other.hi());
    }
};

// ── Driver Version & Interval ────────────────────────────────────────────────

pub const DriverVersion = struct {
    /// Optional driver family prefix (e.g. `"ROCm"`, `"Metal"`, `"CUDA"`), empty if omitted.
    family: []const u8 = "",
    parts: [4]u32 = .{ 0, 0, 0, 0 },

    pub fn parse(raw: []const u8) ValidateError!DriverVersion {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "unknown")) return error.InvalidDriverVersion;
        if (std.mem.indexOfAny(u8, s, "*?") != null) return error.InvalidDriverVersion;

        var family: []const u8 = "";
        var ver_str: []const u8 = s;
        if (std.mem.lastIndexOfScalar(u8, s, ' ')) |sp| {
            family = std.mem.trim(u8, s[0..sp], " \t");
            ver_str = s[sp + 1 ..];
            if (family.len == 0 or ver_str.len == 0) return error.InvalidDriverVersion;
        }

        const parts = parseDriverParts(ver_str) orelse return error.InvalidDriverVersion;
        return .{ .family = family, .parts = parts };
    }
};

fn parseDriverParts(raw: []const u8) ?[4]u32 {
    if (raw.len == 0) return null;
    var parts: [4]u32 = .{ 0, 0, 0, 0 };
    var it = std.mem.splitScalar(u8, raw, '.');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i >= parts.len or part.len == 0) return null;
        for (part) |c| if (!std.ascii.isDigit(c)) return null;
        parts[i] = std.fmt.parseInt(u32, part, 10) catch return null;
    }
    if (i == 0) return null;
    return parts;
}

pub fn compareDriverParts(a: [4]u32, b: [4]u32) std.math.Order {
    for (a, b) |x, y| {
        if (x < y) return .lt;
        if (x > y) return .gt;
    }
    return .eq;
}

pub fn driverAtLeast(actual: []const u8, minimum: []const u8) bool {
    const have = DriverVersion.parse(actual) catch return false;
    const need = DriverVersion.parse(minimum) catch return false;
    if (need.family.len != 0 and !std.ascii.eqlIgnoreCase(have.family, need.family)) return false;
    return compareDriverParts(have.parts, need.parts) != .lt;
}

pub const DriverRange = struct {
    /// Optional driver family prefix (`""` = any family).
    family: []const u8 = "",
    min: ?[4]u32 = null,
    max: ?[4]u32 = null,
    /// Optional raw strings preserved for diagnostic `mismatch_detail`.
    exact_raw: ?[]const u8 = null,
    min_raw: ?[]const u8 = null,
    max_raw: ?[]const u8 = null,

    pub const any: DriverRange = .{};

    pub fn exact(raw: []const u8) ValidateError!DriverRange {
        const parsed = try DriverVersion.parse(raw);
        return .{
            .family = parsed.family,
            .min = parsed.parts,
            .max = parsed.parts,
            .exact_raw = raw,
        };
    }

    pub fn atLeast(raw: []const u8) ValidateError!DriverRange {
        const parsed = try DriverVersion.parse(raw);
        return .{
            .family = parsed.family,
            .min = parsed.parts,
            .max = null,
            .min_raw = raw,
        };
    }

    pub fn atMost(raw: []const u8) ValidateError!DriverRange {
        const parsed = try DriverVersion.parse(raw);
        return .{
            .family = parsed.family,
            .min = null,
            .max = parsed.parts,
            .max_raw = raw,
        };
    }

    pub fn isConstrained(self: DriverRange) bool {
        return self.family.len != 0 or self.min != null or self.max != null;
    }

    fn lo(self: DriverRange) [4]u32 {
        return self.min orelse .{ 0, 0, 0, 0 };
    }

    fn hi(self: DriverRange) [4]u32 {
        const max_u32 = std.math.maxInt(u32);
        return self.max orelse .{ max_u32, max_u32, max_u32, max_u32 };
    }

    pub fn validate(self: DriverRange) ValidateError!void {
        if (self.family.len != 0) {
            if (std.mem.trim(u8, self.family, " \t\r\n").len == 0 or
                std.mem.indexOfAny(u8, self.family, "*?") != null)
            {
                return error.InvalidDriverVersion;
            }
        }
        if (self.min != null and self.max != null and compareDriverParts(self.min.?, self.max.?) == .gt) {
            return error.InvalidInterval;
        }
    }

    pub fn accepts(self: DriverRange, actual_raw: []const u8) bool {
        if (!self.isConstrained()) return true;
        const have = DriverVersion.parse(actual_raw) catch return false;
        if (self.family.len != 0 and !std.ascii.eqlIgnoreCase(have.family, self.family)) return false;
        if (compareDriverParts(have.parts, self.lo()) == .lt) return false;
        if (compareDriverParts(have.parts, self.hi()) == .gt) return false;
        return true;
    }

    pub fn contains(self: DriverRange, inner: DriverRange) bool {
        if (!self.isConstrained()) return true;
        if (!inner.isConstrained()) return false;
        if (self.family.len != 0) {
            if (inner.family.len == 0 or !std.ascii.eqlIgnoreCase(self.family, inner.family)) {
                return false;
            }
        }
        return compareDriverParts(inner.lo(), self.lo()) != .lt and
            compareDriverParts(inner.hi(), self.hi()) != .gt;
    }

    pub fn overlaps(self: DriverRange, other: DriverRange) bool {
        if (!self.isConstrained() or !other.isConstrained()) return true;
        if (self.family.len != 0 and other.family.len != 0 and
            !std.ascii.eqlIgnoreCase(self.family, other.family))
        {
            return false;
        }
        const max_lo = if (compareDriverParts(self.lo(), other.lo()) == .gt) self.lo() else other.lo();
        const min_hi = if (compareDriverParts(self.hi(), other.hi()) == .lt) self.hi() else other.hi();
        return compareDriverParts(max_lo, min_hi) != .gt;
    }
};

// ── Unified Device Record (MatchProfile) ─────────────────────────────────────

/// Borrowed, zero-allocation capability view consumed by `devmatch`.
/// `quickdevice.DeviceProfile`, `qpk` host probes, and core runtime `DeviceTarget`
/// all project onto this single record.
pub const MatchProfile = struct {
    schema_version: u32 = CURRENT_SCHEMA_VERSION,
    device_id: []const u8 = "",
    chip: []const u8 = "",
    gpu_family: []const u8 = "",
    vendor: Vendor = .unknown,
    arch: Arch = .unknown,
    os: Os = .unknown,
    backend: Backend = .unknown,
    /// Explicit active endpoint override (when non-empty). Takes precedence over `endpoints[0]`.
    endpoint: []const u8 = "",
    /// Declared/probed endpoint list; `endpoints[0]` is used when `endpoint` is unset.
    endpoints: []const []const u8 = &.{},
    runtime_abi: []const u8 = "",
    driver_version: []const u8 = "",
    vram_gb: ?u32 = null,
    gpu_cores: ?u32 = null,
    shared_mem_kb: ?u32 = null,
    wave_size: ?u32 = null,
    unified_memory: ?bool = null,
    features: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},

    pub fn fromDeviceProfile(p: *const DeviceProfile) MatchProfile {
        return .{
            .schema_version = p.schema_version,
            .device_id = p.device_id,
            .chip = p.chip,
            .gpu_family = p.gpu_family,
            .vendor = p.vendor,
            .arch = p.arch,
            .os = p.os,
            .backend = .unknown,
            .endpoint = "",
            .endpoints = p.endpoints,
            .runtime_abi = p.runtime_abi,
            .driver_version = p.driver_version,
            .vram_gb = if (p.vram_gb == 0) null else p.vram_gb,
            .gpu_cores = if (p.gpu_cores == 0) null else p.gpu_cores,
            .shared_mem_kb = if (p.shared_mem_kb == 0) null else p.shared_mem_kb,
            .wave_size = null,
            .unified_memory = if (!p.unified_memory and p.provenance.unified_memory == .missing) null else p.unified_memory,
            .features = p.features,
            .tags = p.tags,
        };
    }

    pub fn withEndpoint(self: MatchProfile, explicit_endpoint: ?[]const u8) MatchProfile {
        var copy = self;
        copy.endpoint = resolveDeviceEndpoint(explicit_endpoint, &self);
        return copy;
    }
};

/// Canonical device endpoint rule shared by `quickdevice` and `qpk`:
/// `--endpoint` override, else `profile.endpoint`, else `profile.endpoints[0]`, else `""`.
pub fn resolveDeviceEndpoint(explicit_endpoint: ?[]const u8, p: *const MatchProfile) []const u8 {
    if (explicit_endpoint) |ep| {
        const trimmed = std.mem.trim(u8, ep, " \t\r\n");
        if (isKnown(trimmed)) return trimmed;
    }
    const prof_ep = std.mem.trim(u8, p.endpoint, " \t\r\n");
    if (isKnown(prof_ep)) return prof_ep;
    if (p.endpoints.len > 0) {
        const first = std.mem.trim(u8, p.endpoints[0], " \t\r\n");
        if (isKnown(first)) return first;
    }
    return "";
}

// ── Predicate, Evaluation, Containment, Overlap, Ranking ─────────────────────

pub const Predicate = struct {
    device_id: []const StringPattern = &.{},
    chip: []const StringPattern = &.{},
    gpu_family: []const StringPattern = &.{},
    vendor: VendorSet = .any,
    arch: ArchSet = .any,
    os: OsSet = .any,
    backend: BackendSet = .any,
    endpoint: []const []const u8 = &.{},
    runtime_abi: ?[]const u8 = null,
    driver: DriverRange = .any,
    vram_gb: Interval = .any,
    gpu_cores: Interval = .any,
    shared_mem_kb: Interval = .any,
    wave_size: Interval = .any,
    unified_memory: ?bool = null,
    features: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},
    /// Required when the predicate has no field constraints at all (explicit match-all).
    fallback: bool = false,

    pub fn deinit(self: *Predicate, allocator: Allocator) void {
        freePatternList(allocator, self.device_id);
        freePatternList(allocator, self.chip);
        freePatternList(allocator, self.gpu_family);
        profile.freeStrList(allocator, self.endpoint);
        if (self.runtime_abi) |s| profile.freeStr(allocator, s);
        profile.freeStr(allocator, self.driver.family);
        if (self.driver.exact_raw) |s| profile.freeStr(allocator, s);
        if (self.driver.min_raw) |s| profile.freeStr(allocator, s);
        if (self.driver.max_raw) |s| profile.freeStr(allocator, s);
        profile.freeStrList(allocator, self.features);
        profile.freeStrList(allocator, self.tags);
        self.* = .{};
    }

    pub fn clone(self: *const Predicate, allocator: Allocator) Allocator.Error!Predicate {
        var out: Predicate = .{
            .vendor = self.vendor,
            .arch = self.arch,
            .os = self.os,
            .backend = self.backend,
            .driver = .{
                .family = "",
                .min = self.driver.min,
                .max = self.driver.max,
            },
            .vram_gb = self.vram_gb,
            .gpu_cores = self.gpu_cores,
            .shared_mem_kb = self.shared_mem_kb,
            .wave_size = self.wave_size,
            .unified_memory = self.unified_memory,
            .fallback = self.fallback,
        };
        errdefer out.deinit(allocator);

        out.device_id = try clonePatternList(allocator, self.device_id);
        out.chip = try clonePatternList(allocator, self.chip);
        out.gpu_family = try clonePatternList(allocator, self.gpu_family);
        out.endpoint = try profile.cloneStrList(allocator, self.endpoint);
        if (self.runtime_abi) |s| out.runtime_abi = try profile.dupStr(allocator, s);
        out.driver.family = try profile.dupStr(allocator, self.driver.family);
        if (self.driver.exact_raw) |s| out.driver.exact_raw = try profile.dupStr(allocator, s);
        if (self.driver.min_raw) |s| out.driver.min_raw = try profile.dupStr(allocator, s);
        if (self.driver.max_raw) |s| out.driver.max_raw = try profile.dupStr(allocator, s);
        out.features = try profile.cloneStrList(allocator, self.features);
        out.tags = try profile.cloneStrList(allocator, self.tags);
        return out;
    }

    pub fn isEmpty(self: *const Predicate) bool {
        return self.device_id.len == 0 and
            self.chip.len == 0 and
            self.gpu_family.len == 0 and
            self.vendor.isEmpty() and
            self.arch.isEmpty() and
            self.os.isEmpty() and
            self.backend.isEmpty() and
            self.endpoint.len == 0 and
            self.runtime_abi == null and
            !self.driver.isConstrained() and
            !self.vram_gb.isConstrained() and
            !self.gpu_cores.isConstrained() and
            !self.shared_mem_kb.isConstrained() and
            !self.wave_size.isConstrained() and
            self.unified_memory == null and
            self.features.len == 0 and
            self.tags.len == 0;
    }

    /// Finest constrained identity field:
    /// `device_id` (4) > `chip` (3) > `gpu_family` (2) > `vendor` (1) > none (0).
    pub fn tier(self: *const Predicate) u8 {
        if (self.device_id.len > 0) return 4;
        if (self.chip.len > 0) return 3;
        if (self.gpu_family.len > 0) return 2;
        if (!self.vendor.isEmpty()) return 1;
        return 0;
    }

    pub fn validate(self: *const Predicate) ValidateError!void {
        for (self.device_id) |pat| try pat.validate();
        for (self.chip) |pat| try pat.validate();
        for (self.gpu_family) |pat| try pat.validate();
        try self.vendor.validate();
        try self.arch.validate();
        try self.os.validate();
        try self.backend.validate();
        for (self.endpoint) |ep| try validateEndpointPattern(ep);
        if (self.runtime_abi) |abi| try validateExactToken(abi);
        try self.driver.validate();
        try self.vram_gb.validate();
        try self.gpu_cores.validate();
        try self.shared_mem_kb.validate();
        try self.wave_size.validate();
        for (self.features) |feat| try validateExactToken(feat);
        for (self.tags) |tag| try validateExactToken(tag);
        if (self.isEmpty() and !self.fallback) return error.FallbackRequired;
    }
};

pub const MatchOutcome = struct {
    matched: bool,
    mismatch_predicate: ?[:0]const u8 = null,
    mismatch_reason: ?[:0]const u8 = null,
    mismatch_detail: ?[]const u8 = null,
};

fn reject(predicate: [:0]const u8, reason: [:0]const u8, detail: ?[]const u8) MatchOutcome {
    return .{
        .matched = false,
        .mismatch_predicate = predicate,
        .mismatch_reason = reason,
        .mismatch_detail = detail,
    };
}

/// Evaluates `device` against `pred` using `resolveDeviceEndpoint(null, device)` with zero allocation.
pub fn accepts(device: *const MatchProfile, pred: *const Predicate) MatchOutcome {
    return acceptsWithEndpoint(device, null, pred);
}

/// Evaluates `device` against `pred` using `resolveDeviceEndpoint(explicit_endpoint, device)`.
pub fn acceptsWithEndpoint(
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
    pred: *const Predicate,
) MatchOutcome {
    if (device.schema_version != CURRENT_SCHEMA_VERSION) {
        return reject("schema_version", "unsupported schema_version", null);
    }

    if (pred.runtime_abi) |abi| {
        if (!isKnown(device.runtime_abi) or !std.mem.eql(u8, abi, device.runtime_abi)) {
            return reject("runtime_abi", "runtime_abi mismatch", abi);
        }
    }

    if (pred.driver.isConstrained() and !pred.driver.accepts(device.driver_version)) {
        if (pred.driver.exact_raw) |raw| {
            return reject("driver_version", "driver_version mismatch", raw);
        }
        if (pred.driver.max != null) {
            if (DriverVersion.parse(device.driver_version)) |have| {
                const family_ok = pred.driver.family.len == 0 or
                    std.ascii.eqlIgnoreCase(have.family, pred.driver.family);
                if (family_ok and compareDriverParts(have.parts, pred.driver.hi()) == .gt) {
                    return reject("max_driver_version", "max_driver_version exceeded", pred.driver.max_raw);
                }
            } else |_| {}
        }
        if (pred.driver.min != null) {
            return reject("min_driver_version", "min_driver_version unsatisfied", pred.driver.min_raw);
        }
        if (pred.driver.max != null) {
            return reject("max_driver_version", "max_driver_version exceeded", pred.driver.max_raw);
        }
        return reject("driver_version", "driver_version mismatch", pred.driver.family);
    }

    if (!stringSetAccepts(pred.device_id, device.device_id)) {
        return reject("device_id", "device_id mismatch", pred.device_id[0].value);
    }

    if (!stringSetAccepts(pred.chip, device.chip)) {
        return reject("chip", "chip mismatch", pred.chip[0].value);
    }

    if (!stringSetAccepts(pred.gpu_family, device.gpu_family)) {
        return reject("gpu_family", "gpu_family mismatch", pred.gpu_family[0].value);
    }

    if (!pred.vendor.accepts(device.vendor)) {
        const detail = if (pred.vendor.firstValue()) |v| v.asString() else null;
        return reject("vendor", "vendor mismatch", detail);
    }

    if (!pred.arch.accepts(device.arch)) {
        const detail = if (pred.arch.firstValue()) |a| a.asString() else null;
        return reject("arch", "arch mismatch", detail);
    }

    if (!pred.os.accepts(device.os)) {
        const detail = if (pred.os.firstValue()) |o| o.asString() else null;
        return reject("os", "os mismatch", detail);
    }

    if (!pred.backend.accepts(device.backend)) {
        const detail = if (pred.backend.firstValue()) |b| b.asString() else null;
        return reject("backend", "backend mismatch", detail);
    }

    if (pred.endpoint.len > 0) {
        const active_ep = resolveDeviceEndpoint(explicit_endpoint, device);
        if (!endpointSetAccepts(pred.endpoint, active_ep)) {
            return reject("endpoint", "endpoint mismatch", pred.endpoint[0]);
        }
    }

    if (pred.vram_gb.isConstrained()) {
        const vram = device.vram_gb orelse {
            const key: [:0]const u8 = if (pred.vram_gb.min != null) "min_vram_gb" else "max_vram_gb";
            return reject(key, "vram_gb unknown", key);
        };
        if (pred.vram_gb.min) |lo| {
            if (vram < lo) return reject("min_vram_gb", "vram_gb below min_vram_gb", "min_vram_gb");
        }
        if (pred.vram_gb.max) |hi| {
            if (vram > hi) return reject("max_vram_gb", "vram_gb above max_vram_gb", "max_vram_gb");
        }
    }

    if (pred.gpu_cores.isConstrained()) {
        const cores = device.gpu_cores orelse {
            const key: [:0]const u8 = if (pred.gpu_cores.min != null) "min_gpu_cores" else "max_gpu_cores";
            return reject(key, "gpu_cores unknown", key);
        };
        if (pred.gpu_cores.min) |lo| {
            if (cores < lo) return reject("min_gpu_cores", "gpu_cores below min_gpu_cores", "min_gpu_cores");
        }
        if (pred.gpu_cores.max) |hi| {
            if (cores > hi) return reject("max_gpu_cores", "gpu_cores above max_gpu_cores", "max_gpu_cores");
        }
    }

    if (pred.shared_mem_kb.isConstrained()) {
        const smem = device.shared_mem_kb orelse {
            const key: [:0]const u8 = if (pred.shared_mem_kb.min != null) "min_shared_mem_kb" else "max_shared_mem_kb";
            return reject(key, "shared_mem_kb unknown", key);
        };
        if (pred.shared_mem_kb.min) |lo| {
            if (smem < lo) return reject("min_shared_mem_kb", "shared_mem_kb below min_shared_mem_kb", "min_shared_mem_kb");
        }
        if (pred.shared_mem_kb.max) |hi| {
            if (smem > hi) return reject("max_shared_mem_kb", "shared_mem_kb above max_shared_mem_kb", "max_shared_mem_kb");
        }
    }

    if (pred.wave_size.isConstrained()) {
        const wave = device.wave_size orelse {
            const key: [:0]const u8 = if (pred.wave_size.min != null and pred.wave_size.max == pred.wave_size.min)
                "wave_size"
            else if (pred.wave_size.min != null)
                "min_wave_size"
            else
                "max_wave_size";
            return reject(key, "wave_size unknown", key);
        };
        if (pred.wave_size.min) |lo| {
            if (wave < lo) return reject("min_wave_size", "wave_size below min_wave_size", "min_wave_size");
        }
        if (pred.wave_size.max) |hi| {
            if (wave > hi) return reject("max_wave_size", "wave_size above max_wave_size", "max_wave_size");
        }
    }

    if (pred.unified_memory) |want_um| {
        const actual_um = device.unified_memory orelse {
            return reject("unified_memory", "unified_memory unknown", "unified_memory");
        };
        if (actual_um != want_um) {
            return reject("unified_memory", "unified_memory mismatch", "unified_memory");
        }
    }

    for (pred.features) |need_feat| {
        if (!tokenListHas(device.features, need_feat)) {
            return reject("required_features", "missing required feature", need_feat);
        }
    }

    for (pred.tags) |need_tag| {
        if (!tokenListHas(device.tags, need_tag)) {
            return reject("required_tags", "missing required tag", need_tag);
        }
    }

    return .{ .matched = true };
}

/// True iff `outer` contains `inner` (`inner ⊆ outer`): every device accepted by `inner`
/// is guaranteed to be accepted by `outer`.
pub fn contains(outer: *const Predicate, inner: *const Predicate) bool {
    if (!stringSetContains(outer.device_id, inner.device_id)) return false;
    if (!stringSetContains(outer.chip, inner.chip)) return false;
    if (!stringSetContains(outer.gpu_family, inner.gpu_family)) return false;
    if (!outer.vendor.contains(inner.vendor)) return false;
    if (!outer.arch.contains(inner.arch)) return false;
    if (!outer.os.contains(inner.os)) return false;
    if (!outer.backend.contains(inner.backend)) return false;
    if (!endpointSetContains(outer.endpoint, inner.endpoint)) return false;
    if (outer.runtime_abi) |o_abi| {
        const i_abi = inner.runtime_abi orelse return false;
        if (!std.mem.eql(u8, o_abi, i_abi)) return false;
    }
    if (!outer.driver.contains(inner.driver)) return false;
    if (!outer.vram_gb.contains(inner.vram_gb)) return false;
    if (!outer.gpu_cores.contains(inner.gpu_cores)) return false;
    if (!outer.shared_mem_kb.contains(inner.shared_mem_kb)) return false;
    if (!outer.wave_size.contains(inner.wave_size)) return false;
    if (outer.unified_memory) |o_um| {
        const i_um = inner.unified_memory orelse return false;
        if (o_um != i_um) return false;
    }
    if (!requiredSetContains(outer.features, inner.features)) return false;
    if (!requiredSetContains(outer.tags, inner.tags)) return false;
    return true;
}

/// True iff `inner` is strictly contained inside `outer` (`inner ⊂ outer`).
pub fn strictlyInside(inner: *const Predicate, outer: *const Predicate) bool {
    return contains(outer, inner) and !contains(inner, outer);
}

/// True iff `a` and `b` can both accept at least one point in the product space of fields.
pub fn overlaps(a: *const Predicate, b: *const Predicate) bool {
    if (!stringSetOverlaps(a.device_id, b.device_id)) return false;
    if (!stringSetOverlaps(a.chip, b.chip)) return false;
    if (!stringSetOverlaps(a.gpu_family, b.gpu_family)) return false;
    if (!a.vendor.overlaps(b.vendor)) return false;
    if (!a.arch.overlaps(b.arch)) return false;
    if (!a.os.overlaps(b.os)) return false;
    if (!a.backend.overlaps(b.backend)) return false;
    if (!endpointSetOverlaps(a.endpoint, b.endpoint)) return false;
    if (a.runtime_abi != null and b.runtime_abi != null and
        !std.mem.eql(u8, a.runtime_abi.?, b.runtime_abi.?))
    {
        return false;
    }
    if (!a.driver.overlaps(b.driver)) return false;
    if (!a.vram_gb.overlaps(b.vram_gb)) return false;
    if (!a.gpu_cores.overlaps(b.gpu_cores)) return false;
    if (!a.shared_mem_kb.overlaps(b.shared_mem_kb)) return false;
    if (!a.wave_size.overlaps(b.wave_size)) return false;
    if (a.unified_memory != null and b.unified_memory != null and
        a.unified_memory.? != b.unified_memory.?)
    {
        return false;
    }
    // `features` and `tags` always overlap (a device may hold `a ∪ b`).
    return true;
}

/// Strict partial order `a ≻ b`: `tier(a) > tier(b)`, or equal tiers and `a ⊂ b`.
pub fn outranks(a: *const Predicate, b: *const Predicate) bool {
    const ta = a.tier();
    const tb = b.tier();
    if (ta != tb) return ta > tb;
    return strictlyInside(a, b);
}

// ── Whole-Set Sealing, Selection, and Chain Ordering ─────────────────────────

pub const Candidate = struct {
    predicate: Predicate,
    priority: i32 = 0,
    contract_minor: u16 = 0,
    pinned: bool = false,
    name: []const u8 = "",
};

pub const TieConflict = struct {
    first_index: usize,
    second_index: usize,
    first_name: []const u8,
    second_name: []const u8,
    tier: u8,
};

pub const SealedSet = struct {
    candidates: []const Candidate,
};

/// Whole-set validation and tie check. Runs once on the complete candidate set, never per registration.
/// Refuses any invalid candidate (including an empty predicate without `fallback: true`) and any
/// same-pinned, same-tier pair that overlaps, is not strictly nested (identical included),
/// and has equal `(priority, contract_minor)`.
pub fn seal(candidates: []const Candidate, conflict_out: ?*TieConflict) SealError!SealedSet {
    for (candidates) |*cand| {
        try cand.predicate.validate();
    }

    for (candidates, 0..) |*a, i| {
        const tier_a = a.predicate.tier();
        var j: usize = i + 1;
        while (j < candidates.len) : (j += 1) {
            const b = &candidates[j];
            if (a.pinned != b.pinned) continue;
            if (tier_a != b.predicate.tier()) continue;
            if (a.priority != b.priority or a.contract_minor != b.contract_minor) continue;
            if (!overlaps(&a.predicate, &b.predicate)) continue;
            if (strictlyInside(&a.predicate, &b.predicate) or strictlyInside(&b.predicate, &a.predicate)) {
                continue;
            }
            if (conflict_out) |out| {
                out.* = .{
                    .first_index = i,
                    .second_index = j,
                    .first_name = a.name,
                    .second_name = b.name,
                    .tier = tier_a,
                };
            }
            return error.AmbiguousTie;
        }
    }

    return .{ .candidates = candidates };
}

fn selectFromSubset(
    candidates: []const Candidate,
    active_indices: []const usize,
) ?usize {
    if (active_indices.len == 0) return null;

    // 1. Pinned filter: if any active candidate is pinned, consider only pinned candidates.
    var any_pinned = false;
    for (active_indices) |idx| {
        if (candidates[idx].pinned) {
            any_pinned = true;
            break;
        }
    }

    // 2. Highest identity tier among surviving candidates.
    var max_tier: u8 = 0;
    var have_tier = false;
    for (active_indices) |idx| {
        if (any_pinned and !candidates[idx].pinned) continue;
        const t = candidates[idx].predicate.tier();
        if (!have_tier or t > max_tier) {
            max_tier = t;
            have_tier = true;
        }
    }
    if (!have_tier) return null;

    // 3. Frontier F = highest-tier candidates minimal under containment (`strictlyInside`),
    //    then unique winner by highest `(priority, contract_minor)`.
    var winner: ?usize = null;
    for (active_indices) |idx| {
        const cand = &candidates[idx];
        if (any_pinned and !cand.pinned) continue;
        if (cand.predicate.tier() != max_tier) continue;

        var dominated = false;
        for (active_indices) |other_idx| {
            if (other_idx == idx) continue;
            const other = &candidates[other_idx];
            if (any_pinned and !other.pinned) continue;
            if (other.predicate.tier() != max_tier) continue;
            if (strictlyInside(&other.predicate, &cand.predicate)) {
                dominated = true;
                break;
            }
        }
        if (dominated) continue;

        if (winner) |w_idx| {
            const w = &candidates[w_idx];
            if (cand.priority > w.priority or
                (cand.priority == w.priority and cand.contract_minor > w.contract_minor))
            {
                winner = idx;
            }
        } else {
            winner = idx;
        }
    }
    return winner;
}

pub const SelectResult = struct {
    winner: ?usize = null,
    runner_up: ?usize = null,
};

fn selectWithEndpointExcluding(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
    exclude_idx: ?usize,
) ?usize {
    const view = device.withEndpoint(explicit_endpoint);
    const candidates = sealed.candidates;

    var any_pinned = false;
    for (candidates, 0..) |*cand, idx| {
        if (exclude_idx != null and idx == exclude_idx.?) continue;
        if (cand.pinned and accepts(&view, &cand.predicate).matched) {
            any_pinned = true;
            break;
        }
    }

    var max_tier: u8 = 0;
    var have_tier = false;
    for (candidates, 0..) |*cand, idx| {
        if (exclude_idx != null and idx == exclude_idx.?) continue;
        if (any_pinned and !cand.pinned) continue;
        if (!accepts(&view, &cand.predicate).matched) continue;
        const t = cand.predicate.tier();
        if (!have_tier or t > max_tier) {
            max_tier = t;
            have_tier = true;
        }
    }
    if (!have_tier) return null;

    var winner: ?usize = null;
    for (candidates, 0..) |*cand, idx| {
        if (exclude_idx != null and idx == exclude_idx.?) continue;
        if (any_pinned and !cand.pinned) continue;
        if (cand.predicate.tier() != max_tier) continue;
        if (!accepts(&view, &cand.predicate).matched) continue;

        var dominated = false;
        for (candidates, 0..) |*other, other_idx| {
            if (other_idx == idx) continue;
            if (exclude_idx != null and other_idx == exclude_idx.?) continue;
            if (any_pinned and !other.pinned) continue;
            if (other.predicate.tier() != max_tier) continue;
            if (!accepts(&view, &other.predicate).matched) continue;
            if (strictlyInside(&other.predicate, &cand.predicate)) {
                dominated = true;
                break;
            }
        }
        if (dominated) continue;

        if (winner) |w_idx| {
            const w = &candidates[w_idx];
            if (cand.priority > w.priority or
                (cand.priority == w.priority and cand.contract_minor > w.contract_minor))
            {
                winner = idx;
            }
        } else {
            winner = idx;
        }
    }
    return winner;
}

/// Selects the unique winning candidate index from a sealed set for `device`, or `null` if none accept.
pub fn select(sealed: SealedSet, device: *const MatchProfile) ?usize {
    return selectWithEndpointExcluding(sealed, device, null, null);
}

/// Selects the unique winning candidate index from a sealed set using `resolveDeviceEndpoint(explicit_endpoint, device)`.
pub fn selectWithEndpoint(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
) ?usize {
    return selectWithEndpointExcluding(sealed, device, explicit_endpoint, null);
}

/// Selects the unique winner and next-highest accepting runner-up from a sealed set (zero allocation).
pub fn selectWithRunnerUp(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
) SelectResult {
    const winner = selectWithEndpointExcluding(sealed, device, explicit_endpoint, null);
    const runner_up = if (winner) |w|
        selectWithEndpointExcluding(sealed, device, explicit_endpoint, w)
    else
        null;
    return .{ .winner = winner, .runner_up = runner_up };
}

/// Orders all accepting candidates least-specific-first into `out_buf` (zero heap allocation).
/// Every pair satisfies `y ≻ x => x precedes y`, the result is permutation-invariant,
/// and the final element is always equal to `selectWithEndpoint(sealed, device, explicit_endpoint)`.
pub fn chainBuf(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
    out_buf: []usize,
    scratch_buf: []usize,
) error{BufferTooSmall}![]usize {
    const view = device.withEndpoint(explicit_endpoint);
    const candidates = sealed.candidates;

    var active_len: usize = 0;
    for (candidates, 0..) |*cand, idx| {
        if (!accepts(&view, &cand.predicate).matched) continue;
        if (active_len >= out_buf.len or active_len >= scratch_buf.len) return error.BufferTooSmall;
        scratch_buf[active_len] = idx;
        active_len += 1;
    }

    // Peel the unique `select` winner from the remaining active set and place it at the end.
    // Because the winner is never outranked by any remaining candidate, placing it last yields
    // a permutation-invariant topological order of `≻` whose last element is `select(device)`.
    var remaining = active_len;
    while (remaining > 0) {
        const w = selectFromSubset(candidates, scratch_buf[0..remaining]).?;
        out_buf[remaining - 1] = w;
        var pos: usize = 0;
        while (pos < remaining) : (pos += 1) {
            if (scratch_buf[pos] == w) {
                scratch_buf[pos] = scratch_buf[remaining - 1];
                break;
            }
        }
        remaining -= 1;
    }

    return out_buf[0..active_len];
}

/// Allocates and returns the accepting candidate indices ordered least-specific-first.
pub fn chain(
    allocator: Allocator,
    sealed: SealedSet,
    device: *const MatchProfile,
) Allocator.Error![]usize {
    return chainWithEndpoint(allocator, sealed, device, null);
}

/// Allocates and returns accepting candidate indices ordered least-specific-first
/// using `resolveDeviceEndpoint(explicit_endpoint, device)`.
pub fn chainWithEndpoint(
    allocator: Allocator,
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
) Allocator.Error![]usize {
    const n = sealed.candidates.len;
    if (n == 0) return &.{};

    const out_buf = try allocator.alloc(usize, n);
    errdefer allocator.free(out_buf);
    const scratch = try allocator.alloc(usize, n);
    defer allocator.free(scratch);

    const used = chainBuf(sealed, device, explicit_endpoint, out_buf, scratch) catch unreachable;
    if (used.len == 0) {
        allocator.free(out_buf);
        return &.{};
    }
    return allocator.realloc(out_buf, used.len);
}

// ── Pattern List Memory Helpers ──────────────────────────────────────────────

fn freePatternList(allocator: Allocator, list: []const StringPattern) void {
    for (list) |pat| profile.freeStr(allocator, pat.value);
    if (list.len > 0) allocator.free(list);
}

fn clonePatternList(allocator: Allocator, list: []const StringPattern) Allocator.Error![]const StringPattern {
    if (list.len == 0) return &.{};
    const out = try allocator.alloc(StringPattern, list.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |pat| profile.freeStr(allocator, pat.value);
        allocator.free(out);
    }
    for (list, 0..) |pat, idx| {
        out[idx] = .{
            .value = try profile.dupStr(allocator, pat.value),
            .is_prefix = pat.is_prefix,
        };
        filled = idx + 1;
    }
    return out;
}

fn appendPatternOwned(
    allocator: Allocator,
    field: *[]const StringPattern,
    pat: StringPattern,
) Allocator.Error!void {
    for (field.*) |existing| {
        if (existing.is_prefix == pat.is_prefix and std.ascii.eqlIgnoreCase(existing.value, pat.value)) {
            return;
        }
    }
    const dup = try profile.dupStr(allocator, pat.value);
    errdefer profile.freeStr(allocator, dup);
    const next = try allocator.alloc(StringPattern, field.len + 1);
    if (field.len > 0) {
        @memcpy(next[0..field.len], field.*);
        allocator.free(field.*);
    }
    next[field.len] = .{ .value = dup, .is_prefix = pat.is_prefix };
    field.* = next;
}

fn appendUniqueStr(
    allocator: Allocator,
    field: *[]const []const u8,
    item: []const u8,
) Allocator.Error!void {
    for (field.*) |existing| {
        if (std.ascii.eqlIgnoreCase(existing, item)) return;
    }
    const dup = try profile.dupStr(allocator, item);
    errdefer profile.freeStr(allocator, dup);
    const next = try allocator.alloc([]const u8, field.len + 1);
    if (field.len > 0) {
        @memcpy(next[0..field.len], field.*);
        allocator.free(field.*);
    }
    next[field.len] = dup;
    field.* = next;
}

// ── YAML Target Predicate Parser ─────────────────────────────────────────────

const TargetListField = enum {
    none,
    device_id,
    chip,
    gpu_family,
    vendor,
    arch,
    os,
    backend,
    endpoint,
    features,
    tags,
};

const SeenFields = struct {
    fallback: bool = false,
    device_id: bool = false,
    chip: bool = false,
    gpu_family: bool = false,
    vendor: bool = false,
    arch: bool = false,
    os: bool = false,
    backend: bool = false,
    endpoint: bool = false,
    runtime_abi: bool = false,
    driver_exact: bool = false,
    driver_min: bool = false,
    driver_max: bool = false,
    min_vram_gb: bool = false,
    max_vram_gb: bool = false,
    min_gpu_cores: bool = false,
    max_gpu_cores: bool = false,
    shared_mem_exact: bool = false,
    min_shared_mem_kb: bool = false,
    max_shared_mem_kb: bool = false,
    wave_exact: bool = false,
    min_wave_size: bool = false,
    max_wave_size: bool = false,
    unified_memory: bool = false,
    features: bool = false,
    tags: bool = false,
};

fn addListItem(
    allocator: Allocator,
    pred: *Predicate,
    field: TargetListField,
    raw: []const u8,
) ParseError!void {
    switch (field) {
        .none => return error.InvalidYaml,
        .device_id => {
            const pat = try StringPattern.parse(raw);
            try appendPatternOwned(allocator, &pred.device_id, pat);
        },
        .chip => {
            const pat = try StringPattern.parse(raw);
            try appendPatternOwned(allocator, &pred.chip, pat);
        },
        .gpu_family => {
            const pat = try StringPattern.parse(raw);
            try appendPatternOwned(allocator, &pred.gpu_family, pat);
        },
        .vendor => {
            const v = Vendor.parse(raw) orelse return error.InvalidEnumValue;
            try pred.vendor.add(v);
        },
        .arch => {
            const a = Arch.parse(raw) orelse return error.InvalidEnumValue;
            try pred.arch.add(a);
        },
        .os => {
            const o = Os.parse(raw) orelse return error.InvalidEnumValue;
            try pred.os.add(o);
        },
        .backend => {
            const b = Backend.parse(raw) orelse return error.InvalidEnumValue;
            try pred.backend.add(b);
        },
        .endpoint => {
            try validateEndpointPattern(raw);
            try appendUniqueStr(allocator, &pred.endpoint, raw);
        },
        .features => {
            try validateExactToken(raw);
            try appendUniqueStr(allocator, &pred.features, raw);
        },
        .tags => {
            try validateExactToken(raw);
            try appendUniqueStr(allocator, &pred.tags, raw);
        },
    }
}

fn beginListOrInline(
    allocator: Allocator,
    pred: *Predicate,
    val_raw: []const u8,
    indent: usize,
    field: TargetListField,
    list_field: *TargetListField,
    list_indent: *usize,
    pending_count: *usize,
) ParseError!void {
    if (val_raw.len == 0) {
        list_field.* = field;
        list_indent.* = indent;
        pending_count.* = 0;
        return;
    }
    if (val_raw[0] == '[') {
        const items = try yaml.parseFlowListAlloc(allocator, val_raw);
        defer profile.freeStrList(allocator, items);
        if (items.len == 0) return error.EmptyConstraint;
        for (items) |it| try addListItem(allocator, pred, field, it);
        return;
    }
    const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
    defer allocator.free(u);
    try addListItem(allocator, pred, field, u);
}

fn applyDriverBound(
    allocator: Allocator,
    range: *DriverRange,
    parsed: DriverVersion,
    raw: []const u8,
    kind: enum { exact, min, max },
) ParseError!void {
    if (parsed.family.len != 0) {
        if (range.family.len == 0) {
            range.family = try profile.dupStr(allocator, parsed.family);
        } else if (!std.ascii.eqlIgnoreCase(range.family, parsed.family)) {
            return error.ConflictingConstraint;
        }
    }
    switch (kind) {
        .exact => {
            range.exact_raw = try profile.dupStr(allocator, raw);
            if (range.min) |lo| {
                if (compareDriverParts(parsed.parts, lo) == .lt) return error.InvalidInterval;
            }
            if (range.max) |hi| {
                if (compareDriverParts(parsed.parts, hi) == .gt) return error.InvalidInterval;
            }
            range.min = parsed.parts;
            range.max = parsed.parts;
        },
        .min => {
            range.min_raw = try profile.dupStr(allocator, raw);
            if (range.min) |lo| {
                if (compareDriverParts(parsed.parts, lo) == .gt) range.min = parsed.parts;
            } else {
                range.min = parsed.parts;
            }
        },
        .max => {
            range.max_raw = try profile.dupStr(allocator, raw);
            if (range.max) |hi| {
                if (compareDriverParts(parsed.parts, hi) == .lt) range.max = parsed.parts;
            } else {
                range.max = parsed.parts;
            }
        },
    }
    try range.validate();
}

/// Parses a `Predicate` from either:
/// - a full recipe YAML (extracting its top-level `target:` or `match:` section), OR
/// - a standalone target-predicate YAML document.
///
/// Enforces all devmatch syntax rules: refuses `?`, bare `*`, interior `*`, empty strings,
/// empty sets, `min > max`, `devices`/`devices_any`, duplicate keys, combining singular and
/// `*_any` forms for the same field, unknown predicate keys, and empty predicates without
/// `fallback: true`.
pub fn parseTargetYaml(allocator: Allocator, yaml_text: []const u8) ParseError!Predicate {
    var pred: Predicate = .{};
    errdefer pred.deinit(allocator);

    const body = yaml.stripBom(yaml_text);

    var has_target_section = false;
    var empty_inline_target = false;
    {
        var scan_it = std.mem.splitScalar(u8, body, '\n');
        while (scan_it.next()) |raw_line| {
            const clean = yaml.stripComment(raw_line);
            const trimmed = std.mem.trim(u8, clean, " \t\r");
            if (trimmed.len == 0) continue;
            const ind = try yaml.leadingIndent(clean);
            if (ind == 0) {
                if (yaml.findKeyColon(trimmed)) |cidx| {
                    const k = std.mem.trim(u8, trimmed[0..cidx], " \t");
                    const v = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t");
                    if (std.mem.eql(u8, k, "target") or std.mem.eql(u8, k, "match")) {
                        if (v.len == 0 or std.mem.eql(u8, v, "{}")) {
                            if (has_target_section) return error.DuplicateConstraint;
                            has_target_section = true;
                            if (std.mem.eql(u8, v, "{}")) empty_inline_target = true;
                        }
                    }
                }
            }
        }
    }
    if (empty_inline_target) return error.FallbackRequired;

    var seen: SeenFields = .{};
    var in_target = !has_target_section;
    var target_indent: ?usize = if (has_target_section) null else 0;
    var list_field: TargetListField = .none;
    var list_indent: usize = 0;
    var pending_count: usize = 0;

    var line_it = std.mem.splitScalar(u8, body, '\n');
    while (line_it.next()) |raw_line| {
        const clean = yaml.stripComment(raw_line);
        const trimmed = std.mem.trim(u8, clean, " \t\r");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "---") or std.mem.eql(u8, trimmed, "...")) continue;

        const indent = try yaml.leadingIndent(clean);

        if (has_target_section) {
            if (!in_target) {
                if (indent == 0) {
                    if (yaml.findKeyColon(trimmed)) |cidx| {
                        const k = std.mem.trim(u8, trimmed[0..cidx], " \t");
                        const v = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t");
                        if ((std.mem.eql(u8, k, "target") or std.mem.eql(u8, k, "match")) and v.len == 0) {
                            in_target = true;
                            target_indent = null;
                            list_field = .none;
                            pending_count = 0;
                        }
                    }
                }
                continue;
            }
            if (indent == 0) break;
            if (target_indent == null) {
                target_indent = indent;
            }
        }

        const base_indent = target_indent orelse 0;

        if (list_field != .none and indent >= list_indent and std.mem.startsWith(u8, trimmed, "-")) {
            if (trimmed.len == 1 or (trimmed[1] != ' ' and trimmed[1] != '\t')) {
                return error.InvalidYaml;
            }
            const item_raw = std.mem.trim(u8, trimmed[1..], " \t");
            const item = try yaml.unquoteScalarAlloc(allocator, item_raw);
            defer allocator.free(item);
            try addListItem(allocator, &pred, list_field, item);
            pending_count += 1;
            continue;
        }

        if (list_field != .none) {
            if (pending_count == 0) return error.EmptyConstraint;
            list_field = .none;
            pending_count = 0;
        }

        if (indent != base_indent) return error.InvalidYaml;

        const cidx = yaml.findKeyColon(trimmed) orelse return error.InvalidYaml;
        const key = std.mem.trim(u8, trimmed[0..cidx], " \t");
        const val_raw = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t");

        if (std.mem.eql(u8, key, "device") or
            std.mem.eql(u8, key, "devices") or
            std.mem.eql(u8, key, "devices_any"))
        {
            return error.UnsupportedPredicate;
        } else if (std.mem.eql(u8, key, "fallback")) {
            if (seen.fallback) return error.DuplicateConstraint;
            seen.fallback = true;
            pred.fallback = try yaml.parseBoolScalar(val_raw);
        } else if (std.mem.eql(u8, key, "device_id")) {
            if (seen.device_id) return error.ConflictingConstraint;
            seen.device_id = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .device_id, u);
        } else if (std.mem.eql(u8, key, "device_ids") or std.mem.eql(u8, key, "device_ids_any")) {
            if (seen.device_id) return error.ConflictingConstraint;
            seen.device_id = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .device_id, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "chip")) {
            if (seen.chip) return error.ConflictingConstraint;
            seen.chip = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .chip, u);
        } else if (std.mem.eql(u8, key, "chips") or std.mem.eql(u8, key, "chips_any")) {
            if (seen.chip) return error.ConflictingConstraint;
            seen.chip = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .chip, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "gpu_family")) {
            if (seen.gpu_family) return error.ConflictingConstraint;
            seen.gpu_family = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .gpu_family, u);
        } else if (std.mem.eql(u8, key, "gpu_families") or std.mem.eql(u8, key, "gpu_families_any")) {
            if (seen.gpu_family) return error.ConflictingConstraint;
            seen.gpu_family = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .gpu_family, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "vendor")) {
            if (seen.vendor) return error.ConflictingConstraint;
            seen.vendor = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .vendor, u);
        } else if (std.mem.eql(u8, key, "vendors") or std.mem.eql(u8, key, "vendors_any")) {
            if (seen.vendor) return error.ConflictingConstraint;
            seen.vendor = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .vendor, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "arch")) {
            if (seen.arch) return error.ConflictingConstraint;
            seen.arch = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .arch, u);
        } else if (std.mem.eql(u8, key, "arches") or std.mem.eql(u8, key, "arches_any")) {
            if (seen.arch) return error.ConflictingConstraint;
            seen.arch = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .arch, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "os")) {
            if (seen.os) return error.ConflictingConstraint;
            seen.os = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .os, u);
        } else if (std.mem.eql(u8, key, "oses") or std.mem.eql(u8, key, "oses_any")) {
            if (seen.os) return error.ConflictingConstraint;
            seen.os = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .os, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "backend")) {
            if (seen.backend) return error.ConflictingConstraint;
            seen.backend = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .backend, u);
        } else if (std.mem.eql(u8, key, "backends") or std.mem.eql(u8, key, "backends_any")) {
            if (seen.backend) return error.ConflictingConstraint;
            seen.backend = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .backend, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "endpoint")) {
            if (seen.endpoint) return error.ConflictingConstraint;
            seen.endpoint = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try addListItem(allocator, &pred, .endpoint, u);
        } else if (std.mem.eql(u8, key, "endpoints") or std.mem.eql(u8, key, "endpoints_any")) {
            if (seen.endpoint) return error.ConflictingConstraint;
            seen.endpoint = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .endpoint, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "runtime_abi")) {
            if (seen.runtime_abi) return error.DuplicateConstraint;
            seen.runtime_abi = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try validateExactToken(u);
            pred.runtime_abi = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "driver_version")) {
            if (seen.driver_exact) return error.DuplicateConstraint;
            seen.driver_exact = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            const parsed = try DriverVersion.parse(u);
            try applyDriverBound(allocator, &pred.driver, parsed, u, .exact);
        } else if (std.mem.eql(u8, key, "min_driver_version")) {
            if (seen.driver_min) return error.DuplicateConstraint;
            seen.driver_min = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            const parsed = try DriverVersion.parse(u);
            try applyDriverBound(allocator, &pred.driver, parsed, u, .min);
        } else if (std.mem.eql(u8, key, "max_driver_version")) {
            if (seen.driver_max) return error.DuplicateConstraint;
            seen.driver_max = true;
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            const parsed = try DriverVersion.parse(u);
            try applyDriverBound(allocator, &pred.driver, parsed, u, .max);
        } else if (std.mem.eql(u8, key, "min_vram_gb") or std.mem.eql(u8, key, "min_memory_gib")) {
            if (seen.min_vram_gb) return error.DuplicateConstraint;
            seen.min_vram_gb = true;
            pred.vram_gb.min = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "max_vram_gb") or std.mem.eql(u8, key, "max_memory_gib")) {
            if (seen.max_vram_gb) return error.DuplicateConstraint;
            seen.max_vram_gb = true;
            pred.vram_gb.max = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "min_gpu_cores")) {
            if (seen.min_gpu_cores) return error.DuplicateConstraint;
            seen.min_gpu_cores = true;
            pred.gpu_cores.min = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "max_gpu_cores")) {
            if (seen.max_gpu_cores) return error.DuplicateConstraint;
            seen.max_gpu_cores = true;
            pred.gpu_cores.max = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "shared_mem_kb")) {
            if (seen.shared_mem_exact or seen.min_shared_mem_kb or seen.max_shared_mem_kb) {
                return error.ConflictingConstraint;
            }
            seen.shared_mem_exact = true;
            const v = try yaml.parseU32Scalar(val_raw);
            pred.shared_mem_kb = Interval.exact(v);
        } else if (std.mem.eql(u8, key, "min_shared_mem_kb")) {
            if (seen.shared_mem_exact or seen.min_shared_mem_kb) return error.ConflictingConstraint;
            seen.min_shared_mem_kb = true;
            pred.shared_mem_kb.min = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "max_shared_mem_kb")) {
            if (seen.shared_mem_exact or seen.max_shared_mem_kb) return error.ConflictingConstraint;
            seen.max_shared_mem_kb = true;
            pred.shared_mem_kb.max = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "wave_size")) {
            if (seen.wave_exact or seen.min_wave_size or seen.max_wave_size) {
                return error.ConflictingConstraint;
            }
            seen.wave_exact = true;
            const v = try yaml.parseU32Scalar(val_raw);
            pred.wave_size = Interval.exact(v);
        } else if (std.mem.eql(u8, key, "min_wave_size")) {
            if (seen.wave_exact or seen.min_wave_size) return error.ConflictingConstraint;
            seen.min_wave_size = true;
            pred.wave_size.min = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "max_wave_size")) {
            if (seen.wave_exact or seen.max_wave_size) return error.ConflictingConstraint;
            seen.max_wave_size = true;
            pred.wave_size.max = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "unified_memory")) {
            if (seen.unified_memory) return error.DuplicateConstraint;
            seen.unified_memory = true;
            pred.unified_memory = try yaml.parseBoolScalar(val_raw);
        } else if (std.mem.eql(u8, key, "required_features") or std.mem.eql(u8, key, "features")) {
            if (seen.features) return error.DuplicateConstraint;
            seen.features = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .features, &list_field, &list_indent, &pending_count);
        } else if (std.mem.eql(u8, key, "required_tags") or std.mem.eql(u8, key, "tags")) {
            if (seen.tags) return error.DuplicateConstraint;
            seen.tags = true;
            try beginListOrInline(allocator, &pred, val_raw, indent, .tags, &list_field, &list_indent, &pending_count);
        } else {
            return error.UnknownPredicateKey;
        }
    }

    if (list_field != .none and pending_count == 0) return error.EmptyConstraint;

    try pred.validate();
    return pred;
}

test "devmatch pure-zig smoke" {
    const testing = std.testing;
    const p1: Predicate = .{
        .vendor = VendorSet.one(.apple),
        .gpu_family = &.{StringPattern.exact("apple10")},
        .features = &.{"nax_int8"},
    };
    const p2: Predicate = .{
        .vendor = VendorSet.one(.apple),
        .chip = &.{StringPattern.prefix("Apple M5 Ultra")},
        .gpu_family = &.{StringPattern.exact("apple10")},
        .features = &.{ "nax_int8", "nax_bf16" },
    };
    try p1.validate();
    try p2.validate();
    try testing.expectEqual(@as(u8, 2), p1.tier());
    try testing.expectEqual(@as(u8, 3), p2.tier());
    try testing.expect(contains(&p1, &p2));
    try testing.expect(strictlyInside(&p2, &p1));
    try testing.expect(outranks(&p2, &p1));
    try testing.expect(!outranks(&p1, &p2));

    const cands = [_]Candidate{
        .{ .predicate = p1, .name = "apple-nax" },
        .{ .predicate = p2, .name = "m5-ultra-512" },
    };
    const sealed = try seal(&cands, null);
    const dev: MatchProfile = .{
        .vendor = .apple,
        .chip = "Apple M5 Ultra",
        .gpu_family = "apple10",
        .features = &.{ "nax_int8", "nax_bf16" },
    };
    try testing.expectEqual(@as(?usize, 1), select(sealed, &dev));
}
