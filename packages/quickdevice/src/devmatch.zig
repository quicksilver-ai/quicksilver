//! Unified device capability matcher and fallback-chain selector (`devmatch`, rev 3).
//!
//! Pure Zig (`std`-only; zero libc, zero Metal/ObjC) so `quickdevice`, `quickpack` (`qpk`),
//! and core `src/` kernel/plugin registries share one device record, one exact-match language,
//! and one deterministic fallback chain.
//!
//! Design rules (rev 3):
//! - **Exact match on detected values:** A `Target` pins exact values of fields populated by
//!   `DeviceProfile` (`vendor`, `device_id`, `chip`, `gpu_family`, `memory_gb`, `gpu_cores`,
//!   `cpu_cores`, `shared_mem_kb`, `os`, `arch`, `endpoint`, `runtime_abi`, `driver_version`,
//!   `unified_memory`, plus required `features` and `tags`).
//!   The parser refuses `*`, `?`, `min_*`/`max_*`, empty values, leading/trailing whitespace,
//!   `devices`/`devices_any`, and disjunction lists (`*_any`).
//! - **One device endpoint:** `--endpoint`, else `profile.endpoint`, else `profile.endpoints[0]`.
//! - **Memory rounding rule (single source of truth):** `memory_gb` is the detected size in
//!   GiB rounded half-up: `(bytes + 512 MiB) / 1 GiB` via `bytesToMemoryGb` (`0` = unknown).
//! - **Fallback chain & whole-set seal check** (runs once per set, naming both entries on error):
//!   1. Every named `fallback` exists in the set, and there is no cycle.
//!   2. Every child pins all of its parent's fields with equal values (so matching child => matching parent).
//!   3. Any two entries not on one ancestor/descendant chain differ on at least one scalar field both pin.
//! - **Selection:** After `seal`, all entries matching a device form one contiguous root-to-deepest
//!   path. `select` / `selectFiltered` picks the deepest entry on that path (falling back to parent
//!   if filtered out); `chain` returns the exact root-to-deepest path regardless of input order.

const std = @import("std");
const qsyaml = @import("qsyaml");
pub const profile = @import("profile.zig");
pub const yaml = @import("yaml.zig");

const Allocator = std.mem.Allocator;

pub const CURRENT_SCHEMA_VERSION = profile.CURRENT_SCHEMA_VERSION;
pub const DeviceProfile = profile.DeviceProfile;
pub const Vendor = profile.Vendor;
pub const Arch = profile.Arch;
pub const Os = profile.Os;
pub const isSafeEndpointName = profile.isSafeEndpointName;
pub const isSafeCIdent = profile.isSafeCIdent;
pub const isSafeEnvVal = profile.isSafeEnvVal;

// ── Errors ───────────────────────────────────────────────────────────────────

pub const ValidateError = error{
    WildcardNotAllowed,
    EmptyValue,
    InvalidEnumValue,
    InvalidCount,
};

pub const ParseError = yaml.YamlError || ValidateError || error{
    RangeNotAllowed,
    UnsupportedPredicate,
    DuplicateConstraint,
    UnknownPredicateKey,
    EmptyTarget,
    MissingTarget,
    InvalidName,
};

pub const SealError = ValidateError || error{
    EmptyEntryName,
    DuplicateEntry,
    MissingFallback,
    FallbackCycle,
    ChildViolatesParent,
    AmbiguousOffChain,
};

// ── Memory Rounding Rule ─────────────────────────────────────────────────────

/// Single-source rounding rule for `memory_gb`: detected bytes converted to nearest GiB
/// (round half-up: `(bytes + 512 MiB) / 1 GiB`), clamped to `u32`. Returns `0` for `0` bytes.
pub fn bytesToMemoryGb(bytes: u64) u32 {
    if (bytes == 0) return 0;
    const half_gib: u64 = 512 * 1024 * 1024;
    const one_gib: u64 = 1024 * 1024 * 1024;
    const gib = (bytes +| half_gib) / one_gib;
    return @intCast(@min(gib, std.math.maxInt(u32)));
}

// ── Scalar Validation & Comparison Helpers ───────────────────────────────────

pub fn isKnown(value: []const u8) bool {
    return !profile.isUnsetString(value);
}

fn validateEnumToken(raw: []const u8) ValidateError!void {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (raw.len == 0 or trimmed.len != raw.len) return error.EmptyValue;
    if (std.mem.indexOfAny(u8, raw, "*?") != null) return error.WildcardNotAllowed;
}

pub fn validateExactValue(raw: []const u8) ValidateError!void {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (raw.len == 0 or trimmed.len != raw.len) return error.EmptyValue;
    if (std.ascii.eqlIgnoreCase(trimmed, "unknown")) return error.EmptyValue;
    if (std.mem.indexOfAny(u8, raw, "*?") != null) return error.WildcardNotAllowed;
}

pub fn validateEndpointValue(raw: []const u8) ValidateError!void {
    try validateExactValue(raw);
    if (std.ascii.eqlIgnoreCase(raw, "default")) return error.WildcardNotAllowed;
}

fn validateCount(val: ?u32) ValidateError!void {
    if (val) |v| {
        if (v == 0) return error.InvalidCount;
    }
}

/// Single recipe-name rule shared by `quickdevice check`, `qpk`, and `qs_device_select_yaml`:
/// non-empty, no surrounding whitespace, no wildcards, `<= 128` chars, and identifier-safe
/// `[A-Za-z0-9_.-]` with no leading `-` and no `..`.
pub fn validateRecipeName(raw: []const u8) ParseError!void {
    try validateExactValue(raw);
    if (raw.len > 128) return error.InvalidName;
    if (raw[0] == '-' or std.mem.eql(u8, raw, ".") or std.mem.eql(u8, raw, "..")) return error.InvalidName;
    if (std.mem.indexOf(u8, raw, "..") != null) return error.InvalidName;
    for (raw) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return error.InvalidName;
    }
}

/// Single entry-name rule for a parsed recipe: the declared name (`recipe.name` or top-level
/// `name:`) when present, else a content-derived `unnamed-<8 hex>` from the recipe YAML text.
/// The fallback depends only on the document bytes, so every tool derives the same
/// non-colliding name regardless of file path or argument order.
pub fn resolveEntryName(allocator: Allocator, parsed: *const ParsedTarget, yaml_text: []const u8) Allocator.Error![]u8 {
    if (parsed.name) |n| return allocator.dupe(u8, n);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(yaml_text, &digest, .{});
    const short: [4]u8 = digest[0..4].*;
    const hex = std.fmt.bytesToHex(short, .lower);
    return std.fmt.allocPrint(allocator, "unnamed-{s}", .{hex[0..]});
}

fn tokenListHas(tokens: []const []const u8, want: []const u8) bool {
    for (tokens) |tok| {
        if (isKnown(tok) and std.ascii.eqlIgnoreCase(tok, want)) return true;
    }
    return false;
}

// ── Unified Device Record (MatchProfile) ─────────────────────────────────────

/// Borrowed, zero-allocation capability view produced by `quickdevice` probes/profiles.
/// `quickdevice`, `qpk`, and core runtime registries read all capabilities from this record.
pub const MatchProfile = struct {
    schema_version: u32 = CURRENT_SCHEMA_VERSION,
    device_id: []const u8 = "",
    chip: []const u8 = "",
    gpu_family: []const u8 = "",
    vendor: Vendor = .unknown,
    arch: Arch = .unknown,
    os: Os = .unknown,
    /// Explicit active endpoint override (when non-empty). Takes precedence over `endpoints[0]`.
    endpoint: []const u8 = "",
    /// Probed/declared endpoint list; `endpoints[0]` is used when `endpoint` is unset.
    endpoints: []const []const u8 = &.{},
    /// Detected memory size in GiB (`null` = unknown; never 0 when known).
    memory_gb: ?u32 = null,
    gpu_cores: ?u32 = null,
    cpu_cores: ?u32 = null,
    shared_mem_kb: ?u32 = null,
    unified_memory: ?bool = null,
    runtime_abi: []const u8 = "",
    driver_version: []const u8 = "",
    features: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},

    pub fn fromDeviceProfile(p: *const DeviceProfile) MatchProfile {
        return .{
            .schema_version = p.schema_version,
            .device_id = if (profile.isUnsetString(p.device_id)) "" else p.device_id,
            .chip = if (profile.isUnsetString(p.chip)) "" else p.chip,
            .gpu_family = if (profile.isUnsetString(p.gpu_family)) "" else p.gpu_family,
            .vendor = p.vendor,
            .arch = p.arch,
            .os = p.os,
            .endpoint = "",
            .endpoints = p.endpoints,
            .memory_gb = if (profile.isUnset(.vram_gb, p.vram_gb)) null else p.vram_gb,
            .gpu_cores = if (profile.isUnset(.gpu_cores, p.gpu_cores)) null else p.gpu_cores,
            .cpu_cores = if (profile.isUnset(.cpu_cores, p.cpu_cores)) null else p.cpu_cores,
            .shared_mem_kb = if (profile.isUnset(.shared_mem_kb, p.shared_mem_kb)) null else p.shared_mem_kb,
            .unified_memory = if (!p.unified_memory and !p.present(.unified_memory)) null else p.unified_memory,
            .runtime_abi = if (profile.isUnsetString(p.runtime_abi)) "" else p.runtime_abi,
            .driver_version = if (profile.isUnsetString(p.driver_version)) "" else p.driver_version,
            .features = p.features,
            .tags = p.tags,
        };
    }

    pub fn withEndpoint(self: MatchProfile, explicit_endpoint: ?[]const u8) MatchProfile {
        var copy = self;
        copy.endpoint = resolveDeviceEndpoint(explicit_endpoint, &self);
        return copy;
    }

    /// Formats the detected profile summary for no-match diagnostics.
    pub fn formatSummary(self: *const MatchProfile, allocator: Allocator) Allocator.Error![]u8 {
        const ep = resolveDeviceEndpoint(null, self);
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        errdefer buf.deinit(allocator);

        try buf.print(allocator, "vendor={s}", .{self.vendor.asString()});
        if (isKnown(self.chip)) try buf.print(allocator, " chip=\"{s}\"", .{self.chip});
        if (isKnown(self.gpu_family)) try buf.print(allocator, " gpu_family={s}", .{self.gpu_family});
        if (self.memory_gb) |m| try buf.print(allocator, " memory_gb={d}", .{m});
        if (self.gpu_cores) |c| try buf.print(allocator, " gpu_cores={d}", .{c});
        if (self.cpu_cores) |c| try buf.print(allocator, " cpu_cores={d}", .{c});
        if (self.os != .unknown) try buf.print(allocator, " os={s}", .{self.os.asString()});
        if (self.arch != .unknown) try buf.print(allocator, " arch={s}", .{self.arch.asString()});
        if (isKnown(ep)) try buf.print(allocator, " endpoint={s}", .{ep});
        if (isKnown(self.device_id)) try buf.print(allocator, " device_id={s}", .{self.device_id});
        return buf.toOwnedSlice(allocator);
    }
};

/// Canonical device endpoint rule shared across `quickdevice` and `qpk`:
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

// ── Exact Target Predicate & Evaluation ──────────────────────────────────────

pub const Target = struct {
    vendor: ?Vendor = null,
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    gpu_family: ?[]const u8 = null,
    memory_gb: ?u32 = null,
    gpu_cores: ?u32 = null,
    cpu_cores: ?u32 = null,
    shared_mem_kb: ?u32 = null,
    os: ?Os = null,
    arch: ?Arch = null,
    endpoint: ?[]const u8 = null,
    runtime_abi: ?[]const u8 = null,
    driver_version: ?[]const u8 = null,
    unified_memory: ?bool = null,
    features: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},

    pub fn deinit(self: *Target, allocator: Allocator) void {
        if (self.device_id) |s| profile.freeStr(allocator, s);
        if (self.chip) |s| profile.freeStr(allocator, s);
        if (self.gpu_family) |s| profile.freeStr(allocator, s);
        if (self.endpoint) |s| profile.freeStr(allocator, s);
        if (self.runtime_abi) |s| profile.freeStr(allocator, s);
        if (self.driver_version) |s| profile.freeStr(allocator, s);
        profile.freeStrList(allocator, self.features);
        profile.freeStrList(allocator, self.tags);
        self.* = .{};
    }

    pub fn clone(self: *const Target, allocator: Allocator) Allocator.Error!Target {
        var out: Target = .{
            .vendor = self.vendor,
            .memory_gb = self.memory_gb,
            .gpu_cores = self.gpu_cores,
            .cpu_cores = self.cpu_cores,
            .shared_mem_kb = self.shared_mem_kb,
            .os = self.os,
            .arch = self.arch,
            .unified_memory = self.unified_memory,
        };
        errdefer out.deinit(allocator);

        if (self.device_id) |s| out.device_id = try profile.dupStr(allocator, s);
        if (self.chip) |s| out.chip = try profile.dupStr(allocator, s);
        if (self.gpu_family) |s| out.gpu_family = try profile.dupStr(allocator, s);
        if (self.endpoint) |s| out.endpoint = try profile.dupStr(allocator, s);
        if (self.runtime_abi) |s| out.runtime_abi = try profile.dupStr(allocator, s);
        if (self.driver_version) |s| out.driver_version = try profile.dupStr(allocator, s);
        out.features = try profile.cloneStrList(allocator, self.features);
        out.tags = try profile.cloneStrList(allocator, self.tags);
        return out;
    }

    pub fn isEmpty(self: *const Target) bool {
        return self.vendor == null and
            self.device_id == null and
            self.chip == null and
            self.gpu_family == null and
            self.memory_gb == null and
            self.gpu_cores == null and
            self.cpu_cores == null and
            self.shared_mem_kb == null and
            self.os == null and
            self.arch == null and
            self.endpoint == null and
            self.runtime_abi == null and
            self.driver_version == null and
            self.unified_memory == null and
            self.features.len == 0 and
            self.tags.len == 0;
    }

    pub fn validate(self: *const Target) ValidateError!void {
        if (self.vendor) |v| {
            if (v == .unknown) return error.InvalidEnumValue;
        }
        if (self.os) |o| {
            if (o == .unknown) return error.InvalidEnumValue;
        }
        if (self.arch) |a| {
            if (a == .unknown) return error.InvalidEnumValue;
        }
        if (self.device_id) |s| try validateExactValue(s);
        if (self.chip) |s| try validateExactValue(s);
        if (self.gpu_family) |s| try validateExactValue(s);
        if (self.endpoint) |s| try validateEndpointValue(s);
        if (self.runtime_abi) |s| try validateExactValue(s);
        if (self.driver_version) |s| try validateExactValue(s);
        try validateCount(self.memory_gb);
        try validateCount(self.gpu_cores);
        try validateCount(self.cpu_cores);
        try validateCount(self.shared_mem_kb);
        for (self.features) |f| try validateExactValue(f);
        for (self.tags) |t| try validateExactValue(t);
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

/// Evaluates `device` against `target` using `resolveDeviceEndpoint(null, device)` with zero allocation.
pub fn accepts(device: *const MatchProfile, target: *const Target) MatchOutcome {
    return acceptsWithEndpoint(device, null, target);
}

/// Evaluates `device` against `target` using `resolveDeviceEndpoint(explicit_endpoint, device)`.
pub fn acceptsWithEndpoint(
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
    target: *const Target,
) MatchOutcome {
    if (device.schema_version != CURRENT_SCHEMA_VERSION) {
        return reject("schema_version", "unsupported schema_version", null);
    }

    if (target.runtime_abi) |abi| {
        if (!isKnown(device.runtime_abi) or !std.mem.eql(u8, abi, device.runtime_abi)) {
            return reject("runtime_abi", "runtime_abi mismatch", abi);
        }
    }

    if (target.driver_version) |drv| {
        if (!isKnown(device.driver_version) or !std.mem.eql(u8, drv, device.driver_version)) {
            return reject("driver_version", "driver_version mismatch", drv);
        }
    }

    if (target.device_id) |want| {
        if (!isKnown(device.device_id) or !std.ascii.eqlIgnoreCase(want, device.device_id)) {
            return reject("device_id", "device_id mismatch", want);
        }
    }

    if (target.chip) |want| {
        if (!isKnown(device.chip) or !std.ascii.eqlIgnoreCase(want, device.chip)) {
            return reject("chip", "chip mismatch", want);
        }
    }

    if (target.gpu_family) |want| {
        if (!isKnown(device.gpu_family) or !std.ascii.eqlIgnoreCase(want, device.gpu_family)) {
            return reject("gpu_family", "gpu_family mismatch", want);
        }
    }

    if (target.vendor) |want| {
        if (device.vendor == .unknown or device.vendor != want) {
            return reject("vendor", "vendor mismatch", want.asString());
        }
    }

    if (target.arch) |want| {
        if (device.arch == .unknown or device.arch != want) {
            return reject("arch", "arch mismatch", want.asString());
        }
    }

    if (target.os) |want| {
        if (device.os == .unknown or device.os != want) {
            return reject("os", "os mismatch", want.asString());
        }
    }

    if (target.endpoint) |want| {
        const active_ep = resolveDeviceEndpoint(explicit_endpoint, device);
        if (!isKnown(active_ep) or !std.ascii.eqlIgnoreCase(want, active_ep)) {
            return reject("endpoint", "endpoint mismatch", want);
        }
    }

    if (target.memory_gb) |want| {
        const actual = device.memory_gb orelse return reject("memory_gb", "memory_gb unknown", "memory_gb");
        if (actual != want) return reject("memory_gb", "memory_gb mismatch", "memory_gb");
    }

    if (target.gpu_cores) |want| {
        const actual = device.gpu_cores orelse return reject("gpu_cores", "gpu_cores unknown", "gpu_cores");
        if (actual != want) return reject("gpu_cores", "gpu_cores mismatch", "gpu_cores");
    }

    if (target.cpu_cores) |want| {
        const actual = device.cpu_cores orelse return reject("cpu_cores", "cpu_cores unknown", "cpu_cores");
        if (actual != want) return reject("cpu_cores", "cpu_cores mismatch", "cpu_cores");
    }

    if (target.shared_mem_kb) |want| {
        const actual = device.shared_mem_kb orelse return reject("shared_mem_kb", "shared_mem_kb unknown", "shared_mem_kb");
        if (actual != want) return reject("shared_mem_kb", "shared_mem_kb mismatch", "shared_mem_kb");
    }

    if (target.unified_memory) |want| {
        const actual = device.unified_memory orelse return reject("unified_memory", "unified_memory unknown", "unified_memory");
        if (actual != want) return reject("unified_memory", "unified_memory mismatch", "unified_memory");
    }

    for (target.features) |need_feat| {
        if (!tokenListHas(device.features, need_feat)) {
            return reject("features", "missing required feature", need_feat);
        }
    }

    for (target.tags) |need_tag| {
        if (!tokenListHas(device.tags, need_tag)) {
            return reject("tags", "missing required tag", need_tag);
        }
    }

    return .{ .matched = true };
}

// ── Seal Relations: Child Refines Parent (Rule 2) & Off-Chain Disjointness (Rule 3) ──

fn optStrEqIgnoreCase(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null or b == null) return false;
    return std.ascii.eqlIgnoreCase(a.?, b.?);
}

fn optStrEqExact(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null or b == null) return false;
    return std.mem.eql(u8, a.?, b.?);
}

/// Seal Rule 2: true iff `child` pins every field pinned by `parent` with an equal value
/// (and requires every feature and tag required by `parent`).
/// Guarantees that for every device `d`, `accepts(d, child) => accepts(d, parent)`.
pub fn childRefinesParent(
    child: *const Target,
    parent: *const Target,
    offending_field: ?*?[:0]const u8,
) bool {
    if (parent.vendor) |pv| {
        if (child.vendor == null or child.vendor.? != pv) {
            if (offending_field) |out| out.* = "vendor";
            return false;
        }
    }
    if (parent.device_id != null and !optStrEqIgnoreCase(child.device_id, parent.device_id)) {
        if (offending_field) |out| out.* = "device_id";
        return false;
    }
    if (parent.chip != null and !optStrEqIgnoreCase(child.chip, parent.chip)) {
        if (offending_field) |out| out.* = "chip";
        return false;
    }
    if (parent.gpu_family != null and !optStrEqIgnoreCase(child.gpu_family, parent.gpu_family)) {
        if (offending_field) |out| out.* = "gpu_family";
        return false;
    }
    if (parent.memory_gb) |pv| {
        if (child.memory_gb == null or child.memory_gb.? != pv) {
            if (offending_field) |out| out.* = "memory_gb";
            return false;
        }
    }
    if (parent.gpu_cores) |pv| {
        if (child.gpu_cores == null or child.gpu_cores.? != pv) {
            if (offending_field) |out| out.* = "gpu_cores";
            return false;
        }
    }
    if (parent.cpu_cores) |pv| {
        if (child.cpu_cores == null or child.cpu_cores.? != pv) {
            if (offending_field) |out| out.* = "cpu_cores";
            return false;
        }
    }
    if (parent.shared_mem_kb) |pv| {
        if (child.shared_mem_kb == null or child.shared_mem_kb.? != pv) {
            if (offending_field) |out| out.* = "shared_mem_kb";
            return false;
        }
    }
    if (parent.os) |pv| {
        if (child.os == null or child.os.? != pv) {
            if (offending_field) |out| out.* = "os";
            return false;
        }
    }
    if (parent.arch) |pv| {
        if (child.arch == null or child.arch.? != pv) {
            if (offending_field) |out| out.* = "arch";
            return false;
        }
    }
    if (parent.endpoint != null and !optStrEqIgnoreCase(child.endpoint, parent.endpoint)) {
        if (offending_field) |out| out.* = "endpoint";
        return false;
    }
    if (parent.runtime_abi != null and !optStrEqExact(child.runtime_abi, parent.runtime_abi)) {
        if (offending_field) |out| out.* = "runtime_abi";
        return false;
    }
    if (parent.driver_version != null and !optStrEqExact(child.driver_version, parent.driver_version)) {
        if (offending_field) |out| out.* = "driver_version";
        return false;
    }
    if (parent.unified_memory) |pv| {
        if (child.unified_memory == null or child.unified_memory.? != pv) {
            if (offending_field) |out| out.* = "unified_memory";
            return false;
        }
    }
    for (parent.features) |pf| {
        if (!tokenListHas(child.features, pf)) {
            if (offending_field) |out| out.* = "features";
            return false;
        }
    }
    for (parent.tags) |pt| {
        if (!tokenListHas(child.tags, pt)) {
            if (offending_field) |out| out.* = "tags";
            return false;
        }
    }
    return true;
}

/// Seal Rule 3: true iff `a` and `b` both pin at least one scalar field with different values.
/// Exact complement of product-space overlap: `!differsOnPinnedField(a, b)` iff some device
/// can satisfy both `a` and `b`.
pub fn differsOnPinnedField(a: *const Target, b: *const Target) bool {
    if (a.vendor != null and b.vendor != null and a.vendor.? != b.vendor.?) return true;
    if (a.device_id != null and b.device_id != null and !std.ascii.eqlIgnoreCase(a.device_id.?, b.device_id.?)) return true;
    if (a.chip != null and b.chip != null and !std.ascii.eqlIgnoreCase(a.chip.?, b.chip.?)) return true;
    if (a.gpu_family != null and b.gpu_family != null and !std.ascii.eqlIgnoreCase(a.gpu_family.?, b.gpu_family.?)) return true;
    if (a.memory_gb != null and b.memory_gb != null and a.memory_gb.? != b.memory_gb.?) return true;
    if (a.gpu_cores != null and b.gpu_cores != null and a.gpu_cores.? != b.gpu_cores.?) return true;
    if (a.cpu_cores != null and b.cpu_cores != null and a.cpu_cores.? != b.cpu_cores.?) return true;
    if (a.shared_mem_kb != null and b.shared_mem_kb != null and a.shared_mem_kb.? != b.shared_mem_kb.?) return true;
    if (a.os != null and b.os != null and a.os.? != b.os.?) return true;
    if (a.arch != null and b.arch != null and a.arch.? != b.arch.?) return true;
    if (a.endpoint != null and b.endpoint != null and !std.ascii.eqlIgnoreCase(a.endpoint.?, b.endpoint.?)) return true;
    if (a.runtime_abi != null and b.runtime_abi != null and !std.mem.eql(u8, a.runtime_abi.?, b.runtime_abi.?)) return true;
    if (a.driver_version != null and b.driver_version != null and !std.mem.eql(u8, a.driver_version.?, b.driver_version.?)) return true;
    if (a.unified_memory != null and b.unified_memory != null and a.unified_memory.? != b.unified_memory.?) return true;
    return false;
}

// ── Whole-Set Sealing, Selection, and Root-to-Winner Chain ───────────────────

pub const Entry = struct {
    name: []const u8,
    fallback: ?[]const u8 = null,
    target: Target,
};

pub const ConflictKind = enum {
    invalid_entry,
    duplicate_entry,
    missing_fallback,
    fallback_cycle,
    child_violates_parent,
    ambiguous_off_chain,
};

pub const SealConflict = struct {
    kind: ConflictKind,
    first_index: usize,
    second_index: ?usize = null,
    first_name: []const u8,
    second_name: []const u8 = "",
    field: ?[:0]const u8 = null,
};

/// Single owner for formatting human-readable `SealConflict` details across `quickdevice`,
/// `c_abi`, and `quickpack`. Callers prepend only their own command/API prefix.
pub fn describeSealConflict(allocator: Allocator, conflict: SealConflict) Allocator.Error![]u8 {
    if (conflict.kind == .missing_fallback and conflict.second_name.len > 0) {
        return std.fmt.allocPrint(allocator, "'{s}' requires fallback '{s}', which is missing from the recipe set", .{
            conflict.first_name,
            conflict.second_name,
        });
    }
    if (conflict.second_name.len > 0) {
        if (conflict.field) |f| {
            return std.fmt.allocPrint(allocator, "{s} conflicts with {s} on field {s}", .{
                conflict.first_name,
                conflict.second_name,
                f,
            });
        }
        return std.fmt.allocPrint(allocator, "{s} conflicts with {s}", .{
            conflict.first_name,
            conflict.second_name,
        });
    }
    return allocator.dupe(u8, conflict.first_name);
}

pub const SealedSet = struct {
    entries: []const Entry,

    pub fn findByName(self: SealedSet, name: []const u8) ?usize {
        return findEntryByName(self.entries, name);
    }

    pub fn parentOf(self: SealedSet, index: usize) ?usize {
        const fb = self.entries[index].fallback orelse return null;
        return findEntryByName(self.entries, fb);
    }

    pub fn depthOf(self: SealedSet, index: usize) usize {
        var d: usize = 0;
        var cur = index;
        while (self.parentOf(cur)) |p| {
            d += 1;
            cur = p;
        }
        return d;
    }

    pub fn isAncestor(self: SealedSet, ancestor: usize, descendant: usize) bool {
        return isAncestorInSlice(self.entries, ancestor, descendant);
    }
};

fn findEntryByName(entries: []const Entry, name: []const u8) ?usize {
    for (entries, 0..) |*e, idx| {
        if (std.mem.eql(u8, e.name, name)) return idx;
    }
    return null;
}

fn parentIndexInSlice(entries: []const Entry, idx: usize) ?usize {
    const fb = entries[idx].fallback orelse return null;
    return findEntryByName(entries, fb);
}

fn isAncestorInSlice(entries: []const Entry, ancestor: usize, descendant: usize) bool {
    var cur: ?usize = descendant;
    var steps: usize = 0;
    while (cur) |c| {
        if (c == ancestor) return true;
        if (steps >= entries.len) return false;
        steps += 1;
        cur = parentIndexInSlice(entries, c);
    }
    return false;
}

/// Whole-set seal check (zero heap allocation). Runs once per set at load or `resolve`.
/// Refuses:
/// 0. Invalid entry targets, empty entry names, or duplicate entry names.
/// 1. Missing `fallback` target or fallback cycle.
/// 2. A child that does not repeat all of its parent's pinned fields with equal values.
/// 3. Two entries not on one ancestor/descendant chain that do not differ on any jointly pinned scalar field.
pub fn seal(entries: []const Entry, conflict_out: ?*SealConflict) SealError!SealedSet {
    // 0. Validate names, uniqueness, and target fields.
    for (entries, 0..) |*e, i| {
        if (std.mem.trim(u8, e.name, " \t\r\n").len == 0) {
            if (conflict_out) |out| out.* = .{
                .kind = .invalid_entry,
                .first_index = i,
                .first_name = e.name,
            };
            return error.EmptyEntryName;
        }
        e.target.validate() catch |err| {
            if (conflict_out) |out| out.* = .{
                .kind = .invalid_entry,
                .first_index = i,
                .first_name = e.name,
            };
            return err;
        };
        if (e.fallback) |fb| {
            if (std.mem.trim(u8, fb, " \t\r\n").len == 0) {
                if (conflict_out) |out| out.* = .{
                    .kind = .invalid_entry,
                    .first_index = i,
                    .first_name = e.name,
                    .field = "fallback",
                };
                return error.EmptyValue;
            }
        }
        var j: usize = i + 1;
        while (j < entries.len) : (j += 1) {
            if (std.mem.eql(u8, e.name, entries[j].name)) {
                if (conflict_out) |out| out.* = .{
                    .kind = .duplicate_entry,
                    .first_index = i,
                    .second_index = j,
                    .first_name = e.name,
                    .second_name = entries[j].name,
                };
                return error.DuplicateEntry;
            }
        }
    }

    // 1. Rule 1: every fallback exists, and no cycle exists.
    for (entries, 0..) |*e, i| {
        const fb = e.fallback orelse continue;
        const p_idx = findEntryByName(entries, fb) orelse {
            if (conflict_out) |out| out.* = .{
                .kind = .missing_fallback,
                .first_index = i,
                .second_index = null,
                .first_name = e.name,
                .second_name = fb,
                .field = "fallback",
            };
            return error.MissingFallback;
        };
        if (p_idx == i) {
            if (conflict_out) |out| out.* = .{
                .kind = .fallback_cycle,
                .first_index = i,
                .second_index = i,
                .first_name = e.name,
                .second_name = e.name,
                .field = "fallback",
            };
            return error.FallbackCycle;
        }
    }
    for (entries, 0..) |*e, i| {
        var cur = parentIndexInSlice(entries, i);
        var steps: usize = 0;
        while (cur) |c| {
            if (c == i) {
                const parent_idx = parentIndexInSlice(entries, i).?;
                if (conflict_out) |out| out.* = .{
                    .kind = .fallback_cycle,
                    .first_index = i,
                    .second_index = parent_idx,
                    .first_name = e.name,
                    .second_name = entries[parent_idx].name,
                    .field = "fallback",
                };
                return error.FallbackCycle;
            }
            steps += 1;
            if (steps > entries.len) {
                if (conflict_out) |out| out.* = .{
                    .kind = .fallback_cycle,
                    .first_index = i,
                    .second_index = c,
                    .first_name = e.name,
                    .second_name = entries[c].name,
                    .field = "fallback",
                };
                return error.FallbackCycle;
            }
            cur = parentIndexInSlice(entries, c);
        }
    }

    // 2. Rule 2: every child repeats all parent fields with equal values.
    for (entries, 0..) |*child, i| {
        const p_idx = parentIndexInSlice(entries, i) orelse continue;
        const parent = &entries[p_idx];
        var bad_field: ?[:0]const u8 = null;
        if (!childRefinesParent(&child.target, &parent.target, &bad_field)) {
            if (conflict_out) |out| out.* = .{
                .kind = .child_violates_parent,
                .first_index = i,
                .second_index = p_idx,
                .first_name = child.name,
                .second_name = parent.name,
                .field = bad_field,
            };
            return error.ChildViolatesParent;
        }
    }

    // 3. Rule 3: any two entries not on one chain must differ on a scalar field both pin.
    for (entries, 0..) |*a, i| {
        var j: usize = i + 1;
        while (j < entries.len) : (j += 1) {
            if (isAncestorInSlice(entries, i, j) or isAncestorInSlice(entries, j, i)) continue;
            const b = &entries[j];
            if (!differsOnPinnedField(&a.target, &b.target)) {
                if (conflict_out) |out| out.* = .{
                    .kind = .ambiguous_off_chain,
                    .first_index = i,
                    .second_index = j,
                    .first_name = a.name,
                    .second_name = b.name,
                };
                return error.AmbiguousOffChain;
            }
        }
    }

    return .{ .entries = entries };
}

fn deepestMatching(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
) ?usize {
    const view = device.withEndpoint(explicit_endpoint);
    var best: ?usize = null;
    var best_depth: usize = 0;

    for (sealed.entries, 0..) |*e, idx| {
        if (!accepts(&view, &e.target).matched) continue;
        const d = sealed.depthOf(idx);
        if (best == null or d > best_depth) {
            best = idx;
            best_depth = d;
        }
    }
    return best;
}

/// Selects the unique deepest matching entry index for `device`, or `null` if none match.
pub fn select(sealed: SealedSet, device: *const MatchProfile) ?usize {
    return deepestMatching(sealed, device, null);
}

/// Selects the unique deepest matching entry index using `resolveDeviceEndpoint(explicit_endpoint, device)`.
pub fn selectWithEndpoint(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
) ?usize {
    return deepestMatching(sealed, device, explicit_endpoint);
}

/// Selects the deepest entry on the matching root path that passes `filter_fn(ctx, entry_idx)`.
/// A vetoed entry automatically falls back to its parent along the chain.
pub fn selectFiltered(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
    ctx: anytype,
    comptime filter_fn: fn (@TypeOf(ctx), usize) bool,
) ?usize {
    var cur = deepestMatching(sealed, device, explicit_endpoint);
    while (cur) |idx| {
        if (filter_fn(ctx, idx)) return idx;
        cur = sealed.parentOf(idx);
    }
    return null;
}

/// Writes the matching root-to-deepest chain into `out_buf` (zero heap allocation).
/// The result is identical for every input permutation of `sealed.entries`, and its
/// last element is always equal to `selectWithEndpoint(sealed, device, explicit_endpoint)`.
pub fn chainBuf(
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
    out_buf: []usize,
) error{BufferTooSmall}![]usize {
    const deepest = deepestMatching(sealed, device, explicit_endpoint) orelse return out_buf[0..0];
    const len = sealed.depthOf(deepest) + 1;
    if (len > out_buf.len) return error.BufferTooSmall;

    var cur: ?usize = deepest;
    var pos: usize = len;
    while (cur) |idx| {
        pos -= 1;
        out_buf[pos] = idx;
        cur = sealed.parentOf(idx);
    }
    std.debug.assert(pos == 0);
    return out_buf[0..len];
}

/// Allocates and returns the matching root-to-deepest entry indices.
pub fn chain(
    allocator: Allocator,
    sealed: SealedSet,
    device: *const MatchProfile,
) Allocator.Error![]usize {
    return chainWithEndpoint(allocator, sealed, device, null);
}

/// Allocates and returns the matching root-to-deepest entry indices using `explicit_endpoint`.
pub fn chainWithEndpoint(
    allocator: Allocator,
    sealed: SealedSet,
    device: *const MatchProfile,
    explicit_endpoint: ?[]const u8,
) Allocator.Error![]usize {
    const deepest = deepestMatching(sealed, device, explicit_endpoint) orelse return &.{};
    const len = sealed.depthOf(deepest) + 1;
    const out = try allocator.alloc(usize, len);
    errdefer allocator.free(out);
    return chainBuf(sealed, device, explicit_endpoint, out) catch unreachable;
}

// ── YAML Target Parser (Rev 3 Exact Match + Fallback) ────────────────────────

pub const ParsedTarget = struct {
    name: ?[]const u8 = null,
    fallback: ?[]const u8 = null,
    target: Target = .{},

    pub fn deinit(self: *ParsedTarget, allocator: Allocator) void {
        if (self.name) |s| profile.freeStr(allocator, s);
        if (self.fallback) |s| profile.freeStr(allocator, s);
        self.target.deinit(allocator);
        self.* = .{};
    }
};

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

const TargetListField = enum {
    none,
    features,
    tags,
};

const SeenFields = struct {
    name: bool = false,
    fallback: bool = false,
    vendor: bool = false,
    device_id: bool = false,
    chip: bool = false,
    gpu_family: bool = false,
    memory_gb: bool = false,
    gpu_cores: bool = false,
    cpu_cores: bool = false,
    shared_mem_kb: bool = false,
    os: bool = false,
    arch: bool = false,
    endpoint: bool = false,
    runtime_abi: bool = false,
    driver_version: bool = false,
    unified_memory: bool = false,
    features: bool = false,
    tags: bool = false,
};

fn isUnsupportedDisjunctionKey(key: []const u8) bool {
    return std.mem.endsWith(u8, key, "_any") or
        std.mem.eql(u8, key, "device") or
        std.mem.eql(u8, key, "devices") or
        std.mem.eql(u8, key, "chips") or
        std.mem.eql(u8, key, "vendors") or
        std.mem.eql(u8, key, "arches") or
        std.mem.eql(u8, key, "oses") or
        std.mem.eql(u8, key, "backends") or
        std.mem.eql(u8, key, "endpoints") or
        std.mem.eql(u8, key, "gpu_families") or
        std.mem.eql(u8, key, "device_ids");
}

fn addTokenItem(
    allocator: Allocator,
    target: *Target,
    field: TargetListField,
    raw: []const u8,
) ParseError!void {
    try validateExactValue(raw);
    switch (field) {
        .none => return error.InvalidYaml,
        .features => try appendUniqueStr(allocator, &target.features, raw),
        .tags => try appendUniqueStr(allocator, &target.tags, raw),
    }
}

fn mapQsyamlTargetError(err: qsyaml.Error) ParseError {
    return switch (err) {
        qsyaml.Error.OutOfMemory => error.OutOfMemory,
        qsyaml.Error.TabForbidden => error.TabInIndentation,
        qsyaml.Error.UnterminatedString => error.UnterminatedString,
        qsyaml.Error.DuplicateKey => error.DuplicateConstraint,
        qsyaml.Error.UnexpectedNull => error.EmptyValue,
        qsyaml.Error.TypeMismatch, qsyaml.Error.IntegerOverflow => error.InvalidValue,
        else => error.InvalidYaml,
    };
}

fn findKeyLine(map: *const qsyaml.Map, key: []const u8) ?usize {
    const idx = map.entries.getIndex(key) orelse return null;
    if (idx >= map.key_spans.items.len) return null;
    return map.key_spans.items[idx].line;
}

fn parseTokenListNode(
    allocator: Allocator,
    target: *Target,
    node: *const qsyaml.Node,
    field: TargetListField,
) ParseError!void {
    switch (node.*) {
        .null_ => return error.EmptyValue,
        .scalar => {
            const s = node.asString(null, null) catch |e| return mapQsyamlTargetError(e);
            try addTokenItem(allocator, target, field, s);
        },
        .list => |*l| {
            if (l.items.items.len == 0) return error.EmptyValue;
            for (l.items.items) |*item| {
                const s = item.asString(null, null) catch |e| return mapQsyamlTargetError(e);
                try addTokenItem(allocator, target, field, s);
            }
        },
        .map => return error.InvalidYaml,
    }
}

fn parseExactStringNode(node: *const qsyaml.Node) ParseError![]const u8 {
    if (node.isNull()) return error.EmptyValue;
    return node.asString(null, null) catch |e| return mapQsyamlTargetError(e);
}

fn parsePositiveCountNode(node: *const qsyaml.Node) ParseError!u32 {
    if (node.isNull()) return error.EmptyValue;
    const v = node.asInt(u32, null, null) catch |e| return mapQsyamlTargetError(e);
    if (v == 0) return error.InvalidCount;
    return v;
}

/// Parses an exact-match `ParsedTarget` from either:
/// - a full recipe YAML (extracting `recipe.name`, optional `fallback:`, and `target:`/`match:`), OR
/// - a standalone target YAML document.
///
/// Uses the single strict-subset YAML owner (`qsyaml.parse`).
/// Refuses `*`, `?`, any `min_*`/`max_*` range key, `devices`/`devices_any` and plural
/// disjunction keys, empty values, `0` counts, duplicate keys, unknown keys, and empty targets.
pub fn parseTargetYaml(allocator: Allocator, yaml_text: []const u8) ParseError!ParsedTarget {
    var out: ParsedTarget = .{};
    errdefer out.deinit(allocator);

    var doc = qsyaml.parse(allocator, yaml_text, .{}) catch |err| {
        if (err == qsyaml.Error.EmptyDocument) return error.EmptyTarget;
        return mapQsyamlTargetError(err);
    };
    defer doc.deinit();

    const root_map = doc.asMap(null) catch |err| return mapQsyamlTargetError(err);

    const target_node_opt = root_map.get("target");
    const match_node_opt = root_map.get("match");
    if (target_node_opt != null and match_node_opt != null) return error.DuplicateConstraint;

    const target_key: ?[]const u8 = if (target_node_opt != null)
        "target"
    else if (match_node_opt != null)
        "match"
    else
        null;

    // Validate top-level `recipe:` if present (must be a block map, never an inline flow map or scalar).
    var has_recipe_section = false;
    var recipe_map_opt: ?*const qsyaml.Map = null;
    if (root_map.get("recipe")) |recipe_node| {
        const key_line = findKeyLine(root_map, "recipe") orelse 0;
        switch (recipe_node.*) {
            .map => |*rm| {
                // Inline flow map `recipe: {...}` starts on the same line as `recipe:`.
                if (rm.line == key_line) return error.InvalidYaml;
                recipe_map_opt = rm;
                has_recipe_section = true;
            },
            .null_ => {
                has_recipe_section = true;
            },
            else => return error.InvalidYaml,
        }
    }
    if (root_map.get("env") != null or root_map.get("settings") != null or root_map.get("overrides") != null) {
        has_recipe_section = true;
    }

    var seen: SeenFields = .{};
    const target_map: *const qsyaml.Map = if (target_key) |tk| blk: {
        const tn = root_map.get(tk).?;
        const tkey_line = findKeyLine(root_map, tk) orelse 0;
        switch (tn.*) {
            .null_ => return error.EmptyTarget,
            .map => |*tm| {
                if (tm.entries.count() == 0) return error.EmptyTarget;
                // Inline flow map `target: {vendor: apple}` is refused; targets must be block maps.
                if (tm.line == tkey_line) return error.MissingTarget;
                break :blk tm;
            },
            else => return error.MissingTarget,
        }
    } else blk: {
        if (has_recipe_section) return error.MissingTarget;
        break :blk root_map;
    };

    // Extract top-level and direct `recipe:` `name` and `fallback` (only when a `target:`/`match:` wrapper exists).
    if (target_key != null) {
        if (root_map.get("name")) |n| {
            seen.name = true;
            const s = try parseExactStringNode(n);
            try validateRecipeName(s);
            out.name = try profile.dupStr(allocator, s);
        }
        if (root_map.get("fallback")) |fb| {
            seen.fallback = true;
            const s = try parseExactStringNode(fb);
            try validateExactValue(s);
            out.fallback = try profile.dupStr(allocator, s);
        }
        if (recipe_map_opt) |rm| {
            if (rm.get("name")) |n| {
                if (seen.name) return error.DuplicateConstraint;
                seen.name = true;
                const s = try parseExactStringNode(n);
                try validateRecipeName(s);
                out.name = try profile.dupStr(allocator, s);
            }
            if (rm.get("fallback")) |fb| {
                if (seen.fallback) return error.DuplicateConstraint;
                seen.fallback = true;
                const s = try parseExactStringNode(fb);
                try validateExactValue(s);
                out.fallback = try profile.dupStr(allocator, s);
            }
        }
    }

    var tit = target_map.entries.iterator();
    while (tit.next()) |kv| {
        const key = kv.key_ptr.*;
        const val = kv.value_ptr;

        if (std.mem.startsWith(u8, key, "min_") or std.mem.startsWith(u8, key, "max_")) {
            return error.RangeNotAllowed;
        }
        if (isUnsupportedDisjunctionKey(key)) {
            return error.UnsupportedPredicate;
        }

        if (std.mem.eql(u8, key, "fallback")) {
            if (seen.fallback) return error.DuplicateConstraint;
            seen.fallback = true;
            const u = try parseExactStringNode(val);
            try validateExactValue(u);
            out.fallback = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "vendor")) {
            if (seen.vendor) return error.DuplicateConstraint;
            seen.vendor = true;
            const u = try parseExactStringNode(val);
            try validateEnumToken(u);
            const v = Vendor.parse(u) orelse return error.InvalidEnumValue;
            if (v == .unknown) return error.InvalidEnumValue;
            out.target.vendor = v;
        } else if (std.mem.eql(u8, key, "device_id")) {
            if (seen.device_id) return error.DuplicateConstraint;
            seen.device_id = true;
            const u = try parseExactStringNode(val);
            try validateExactValue(u);
            out.target.device_id = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "chip")) {
            if (seen.chip) return error.DuplicateConstraint;
            seen.chip = true;
            const u = try parseExactStringNode(val);
            try validateExactValue(u);
            out.target.chip = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "gpu_family")) {
            if (seen.gpu_family) return error.DuplicateConstraint;
            seen.gpu_family = true;
            const u = try parseExactStringNode(val);
            try validateExactValue(u);
            out.target.gpu_family = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "memory_gb") or std.mem.eql(u8, key, "vram_gb")) {
            if (seen.memory_gb) return error.DuplicateConstraint;
            seen.memory_gb = true;
            out.target.memory_gb = try parsePositiveCountNode(val);
        } else if (std.mem.eql(u8, key, "gpu_cores")) {
            if (seen.gpu_cores) return error.DuplicateConstraint;
            seen.gpu_cores = true;
            out.target.gpu_cores = try parsePositiveCountNode(val);
        } else if (std.mem.eql(u8, key, "cpu_cores")) {
            if (seen.cpu_cores) return error.DuplicateConstraint;
            seen.cpu_cores = true;
            out.target.cpu_cores = try parsePositiveCountNode(val);
        } else if (std.mem.eql(u8, key, "shared_mem_kb")) {
            if (seen.shared_mem_kb) return error.DuplicateConstraint;
            seen.shared_mem_kb = true;
            out.target.shared_mem_kb = try parsePositiveCountNode(val);
        } else if (std.mem.eql(u8, key, "os")) {
            if (seen.os) return error.DuplicateConstraint;
            seen.os = true;
            const u = try parseExactStringNode(val);
            try validateEnumToken(u);
            const o = Os.parse(u) orelse return error.InvalidEnumValue;
            if (o == .unknown) return error.InvalidEnumValue;
            out.target.os = o;
        } else if (std.mem.eql(u8, key, "arch")) {
            if (seen.arch) return error.DuplicateConstraint;
            seen.arch = true;
            const u = try parseExactStringNode(val);
            try validateEnumToken(u);
            const a = Arch.parse(u) orelse return error.InvalidEnumValue;
            if (a == .unknown) return error.InvalidEnumValue;
            out.target.arch = a;
        } else if (std.mem.eql(u8, key, "endpoint")) {
            if (seen.endpoint) return error.DuplicateConstraint;
            seen.endpoint = true;
            const u = try parseExactStringNode(val);
            try validateEndpointValue(u);
            out.target.endpoint = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "runtime_abi")) {
            if (seen.runtime_abi) return error.DuplicateConstraint;
            seen.runtime_abi = true;
            const u = try parseExactStringNode(val);
            try validateExactValue(u);
            out.target.runtime_abi = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "driver_version")) {
            if (seen.driver_version) return error.DuplicateConstraint;
            seen.driver_version = true;
            const u = try parseExactStringNode(val);
            try validateExactValue(u);
            out.target.driver_version = try profile.dupStr(allocator, u);
        } else if (std.mem.eql(u8, key, "unified_memory")) {
            if (seen.unified_memory) return error.DuplicateConstraint;
            seen.unified_memory = true;
            if (val.isNull()) return error.EmptyValue;
            out.target.unified_memory = val.asBool(key, null) catch |e| return mapQsyamlTargetError(e);
        } else if (std.mem.eql(u8, key, "required_features") or std.mem.eql(u8, key, "features")) {
            if (seen.features) return error.DuplicateConstraint;
            seen.features = true;
            try parseTokenListNode(allocator, &out.target, val, .features);
        } else if (std.mem.eql(u8, key, "required_tags") or std.mem.eql(u8, key, "tags")) {
            if (seen.tags) return error.DuplicateConstraint;
            seen.tags = true;
            try parseTokenListNode(allocator, &out.target, val, .tags);
        } else {
            return error.UnknownPredicateKey;
        }
    }

    if (out.target.isEmpty()) return error.EmptyTarget;
    try out.target.validate();
    return out;
}

test "devmatch rev 3 pure-zig smoke" {
    const testing = std.testing;
    const entries = [_]Entry{
        .{
            .name = "apple-metal",
            .target = .{
                .vendor = .apple,
                .os = .macos,
                .arch = .arm64,
                .endpoint = "metal",
                .features = &.{"simdgroup_matrix"},
            },
        },
        .{
            .name = "apple-nax",
            .fallback = "apple-metal",
            .target = .{
                .vendor = .apple,
                .os = .macos,
                .arch = .arm64,
                .endpoint = "metal",
                .gpu_family = "apple10",
                .features = &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
            },
        },
        .{
            .name = "m5-ultra-512",
            .fallback = "apple-nax",
            .target = .{
                .vendor = .apple,
                .os = .macos,
                .arch = .arm64,
                .endpoint = "metal",
                .chip = "Apple M5 Ultra",
                .gpu_family = "apple10",
                .memory_gb = 512,
                .gpu_cores = 80,
                .unified_memory = true,
                .features = &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
            },
        },
    };
    const sealed = try seal(&entries, null);
    const dev: MatchProfile = .{
        .vendor = .apple,
        .os = .macos,
        .arch = .arm64,
        .chip = "Apple M5 Ultra",
        .gpu_family = "apple10",
        .endpoints = &.{ "metal", "metal4", "cpu" },
        .memory_gb = bytesToMemoryGb(512 * 1024 * 1024 * 1024),
        .gpu_cores = 80,
        .unified_memory = true,
        .features = &.{ "metal4", "nax_int8", "nax_bf16", "simdgroup_matrix" },
    };
    try testing.expectEqual(@as(?usize, 2), select(sealed, &dev));
    var buf: [4]usize = undefined;
    const path = try chainBuf(sealed, &dev, null, &buf);
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, path);
}
