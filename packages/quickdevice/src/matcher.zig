//! Deterministic recipe `TargetSpec` matcher and specificity ranker for `quickdevice`.
//!
//! Matches a `DeviceProfile` against a recipe's target predicates (`device_id`, `chip`,
//! `vendor`, `arch`, `os`, `endpoint` / `endpoints_any`, `gpu_family`, `min_vram_gb`,
//! `max_vram_gb`, `min_gpu_cores`, `unified_memory`, `required_features`, `required_tags`).
//!
//! When multiple recipes match the same host, `specificity_score` breaks ties deterministically
//! so the most specific recipe always wins.

const std = @import("std");
pub const profile = @import("profile.zig");
pub const yaml = @import("yaml.zig");

const Allocator = std.mem.Allocator;
const prof = profile;
pub const CURRENT_SCHEMA_VERSION = prof.CURRENT_SCHEMA_VERSION;
pub const DeviceProfile = prof.DeviceProfile;
pub const Vendor = prof.Vendor;
pub const Arch = prof.Arch;
pub const Os = prof.Os;

pub fn isKnown(value: []const u8) bool {
    return value.len != 0 and !std.ascii.eqlIgnoreCase(value, "unknown");
}

pub fn normalizeVendor(v: []const u8) []const u8 {
    if (Vendor.parse(v)) |parsed| {
        if (parsed != .unknown) return parsed.asString();
    }
    return v;
}

pub fn normalizeArch(a: []const u8) []const u8 {
    if (Arch.parse(a)) |parsed| {
        if (parsed != .unknown) return parsed.asString();
    }
    return a;
}

pub fn normalizeOs(o: []const u8) []const u8 {
    if (Os.parse(o)) |parsed| {
        if (parsed != .unknown) return parsed.asString();
    }
    return o;
}

/// Case-insensitive glob matcher (`*` matches any sequence, `?` matches any single char).
pub fn globMatchIgnoreCase(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and
            (pattern[pi] == '?' or std.ascii.toLower(pattern[pi]) == std.ascii.toLower(text[ti])))
        {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            pi += 1;
            star_ti = ti;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') pi += 1;
    return pi == pattern.len;
}

pub fn hasGlobWildcard(pattern: []const u8) bool {
    return std.mem.indexOfAny(u8, pattern, "*?") != null;
}

pub fn endpointMatchesPrefix(pattern: []const u8, candidate: []const u8) bool {
    if (!isKnown(candidate) or !isKnown(pattern)) return false;
    if (std.ascii.eqlIgnoreCase(pattern, "default") or std.ascii.eqlIgnoreCase(pattern, candidate)) return true;
    return candidate.len > pattern.len and
        std.ascii.eqlIgnoreCase(candidate[0..pattern.len], pattern) and
        candidate[pattern.len] == '-';
}

pub fn endpointMatchesPattern(pattern: []const u8, candidate: []const u8) bool {
    if (endpointMatchesPrefix(pattern, candidate)) return true;
    return isKnown(candidate) and isKnown(pattern) and globMatchIgnoreCase(pattern, candidate);
}

pub const TargetSpec = struct {
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    /// Optional multi-pattern lists (compatible with `qpk` recipes).
    devices_any: []const []const u8 = &.{},
    chips_any: []const []const u8 = &.{},
    vendor: ?Vendor = null,
    vendors_any: []const []const u8 = &.{},
    arch: ?Arch = null,
    arches_any: []const []const u8 = &.{},
    os: ?Os = null,
    oses_any: []const []const u8 = &.{},
    endpoint: ?[]const u8 = null,
    endpoints_any: []const []const u8 = &.{},
    gpu_family: ?[]const u8 = null,
    gpu_families_any: []const []const u8 = &.{},
    runtime_abi: ?[]const u8 = null,
    driver_version: ?[]const u8 = null,
    min_driver_version: ?[]const u8 = null,
    min_vram_gb: ?u32 = null,
    max_vram_gb: ?u32 = null,
    min_gpu_cores: ?u32 = null,
    unified_memory: ?bool = null,
    required_features: []const []const u8 = &.{},
    required_tags: []const []const u8 = &.{},

    pub fn deinit(self: *TargetSpec, allocator: Allocator) void {
        if (self.driver_version) |s| prof.freeStr(allocator, s);
        if (self.min_driver_version) |s| prof.freeStr(allocator, s);
        if (self.runtime_abi) |s| prof.freeStr(allocator, s);
        if (self.device_id) |s| prof.freeStr(allocator, s);
        if (self.chip) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.devices_any);
        prof.freeStrList(allocator, self.chips_any);
        prof.freeStrList(allocator, self.vendors_any);
        prof.freeStrList(allocator, self.arches_any);
        prof.freeStrList(allocator, self.oses_any);
        if (self.endpoint) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.endpoints_any);
        if (self.gpu_family) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.gpu_families_any);
        prof.freeStrList(allocator, self.required_features);
        prof.freeStrList(allocator, self.required_tags);
        self.* = .{};
    }
};

/// Borrowed, zero-allocation capability view consumed by the unified predicate matcher.
/// Both `quickdevice.DeviceProfile` and `qpk` `HostProbe` project onto this view.
pub const MatchProfile = struct {
    schema_version: u32 = prof.CURRENT_SCHEMA_VERSION,
    runtime_abi: []const u8 = "",
    driver_version: []const u8 = "",
    device_id: []const u8 = "",
    /// Optional secondary device alias (e.g. `qpk` `--device`), checked only by `devices_any`.
    device_alias: []const u8 = "",
    chip: []const u8 = "",
    vendor: []const u8 = "",
    arch: []const u8 = "",
    os: []const u8 = "",
    gpu_family: []const u8 = "",
    endpoints: []const []const u8 = &.{},
    vram_gb: ?u32 = null,
    gpu_cores: ?u32 = null,
    unified_memory: ?bool = null,
    features: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},

    pub fn fromDeviceProfile(p: *const DeviceProfile) MatchProfile {
        return .{
            .schema_version = p.schema_version,
            .runtime_abi = p.runtime_abi,
            .driver_version = p.driver_version,
            .device_id = p.device_id,
            .chip = p.chip,
            .vendor = if (p.vendor == .unknown) "" else p.vendor.asString(),
            .arch = if (p.arch == .unknown) "" else p.arch.asString(),
            .os = if (p.os == .unknown) "" else p.os.asString(),
            .gpu_family = p.gpu_family,
            .endpoints = p.endpoints,
            .vram_gb = if (p.vram_gb == 0) null else p.vram_gb,
            .gpu_cores = if (p.gpu_cores == 0) null else p.gpu_cores,
            .unified_memory = if (!p.unified_memory and p.provenance.unified_memory == .missing) null else p.unified_memory,
            .features = p.features,
            .tags = p.tags,
        };
    }
};

pub const MatchResult = struct {
    matched: bool,
    specificity_score: u32,
    /// Stable predicate key that rejected the match (e.g. `"runtime_abi"`, `"required_features"`).
    mismatch_predicate: ?[:0]const u8 = null,
    mismatch_reason: ?[:0]const u8 = null,
    /// Optional offending predicate token (e.g. missing feature/tag name, borrowed from `TargetSpec`).
    mismatch_detail: ?[]const u8 = null,
};

fn matchesEndpointToken(endpoints: []const []const u8, want: []const u8) bool {
    if (endpoints.len == 0) return false;
    for (endpoints) |ep| {
        if (endpointMatchesPattern(want, ep)) return true;
    }
    return false;
}

fn hasMatchingToken(tokens: []const []const u8, want: []const u8) bool {
    if (!isKnown(want)) return false;
    for (tokens) |tok| {
        if (isKnown(tok) and globMatchIgnoreCase(want, tok)) return true;
    }
    return false;
}

fn reject(predicate: [:0]const u8, reason: [:0]const u8, detail: ?[]const u8) MatchResult {
    return .{
        .matched = false,
        .specificity_score = 0,
        .mismatch_predicate = predicate,
        .mismatch_reason = reason,
        .mismatch_detail = detail,
    };
}

fn driverParts(raw: []const u8) ?[4]u32 {
    var parts: [4]u32 = @splat(0);
    var it = std.mem.splitScalar(u8, raw, '.');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i >= parts.len or part.len == 0) return null;
        for (part) |c| if (!std.ascii.isDigit(c)) return null;
        parts[i] = std.fmt.parseInt(u32, part, 10) catch return null;
    }
    return parts;
}

pub fn driverAtLeast(actual: []const u8, minimum: []const u8) bool {
    if (!isKnown(actual) or !isKnown(minimum)) return false;
    const a = if (std.mem.lastIndexOfScalar(u8, actual, ' ')) |i| i + 1 else 0;
    const m = if (std.mem.lastIndexOfScalar(u8, minimum, ' ')) |i| i + 1 else 0;
    if (m != 0 and !std.ascii.eqlIgnoreCase(actual[0..a], minimum[0..m])) return false;
    const have = driverParts(actual[a..]) orelse return false;
    const need = driverParts(minimum[m..]) orelse return false;
    for (have, need) |x, y| {
        if (x != y) return x > y;
    }
    return true;
}

/// Evaluates `view` against `spec` with zero heap allocation and deterministic specificity scoring.
pub fn matchProfile(view: *const MatchProfile, spec: *const TargetSpec) MatchResult {
    var score: u32 = 0;

    if (view.schema_version != prof.CURRENT_SCHEMA_VERSION) {
        return reject("schema_version", "unsupported schema_version", null);
    }
    if (spec.runtime_abi) |abi| {
        if (abi.len == 0 or !isKnown(view.runtime_abi) or !std.mem.eql(u8, abi, view.runtime_abi)) {
            return reject("runtime_abi", "runtime_abi mismatch", abi);
        }
        score += 100;
    }
    if (spec.driver_version) |driver| {
        if (driver.len == 0 or !isKnown(view.driver_version) or !std.mem.eql(u8, driver, view.driver_version)) {
            return reject("driver_version", "driver_version mismatch", driver);
        }
        score += 100;
    }
    if (spec.min_driver_version) |minimum| {
        if (!driverAtLeast(view.driver_version, minimum)) {
            return reject("min_driver_version", "min_driver_version unsatisfied", minimum);
        }
        score += 80;
    }

    // 1. `device_id` (exact or glob)
    if (spec.device_id) |pat| {
        if (!isKnown(view.device_id) or !globMatchIgnoreCase(pat, view.device_id)) {
            return reject("device_id", "device_id mismatch", pat);
        }
        score += if (hasGlobWildcard(pat)) 400 else 1000;
    }

    // 2. `chip` / `chips_any` (exact or glob)
    if (spec.chip) |pat| {
        if (!isKnown(view.chip) or !globMatchIgnoreCase(pat, view.chip)) {
            return reject("chip", "chip mismatch", pat);
        }
        score += if (hasGlobWildcard(pat)) 350 else 800;
    }
    if (spec.chips_any.len > 0) {
        var best_chip_score: u32 = 0;
        var matched_chip = false;
        if (isKnown(view.chip)) {
            for (spec.chips_any) |pat| {
                if (globMatchIgnoreCase(pat, view.chip)) {
                    matched_chip = true;
                    const s: u32 = if (hasGlobWildcard(pat)) 350 else 800;
                    if (s > best_chip_score) best_chip_score = s;
                }
            }
        }
        if (!matched_chip) {
            return reject("chip", "chip mismatch", spec.chips_any[0]);
        }
        score += best_chip_score;
    }

    // 3. `devices_any` (matches `device_id`, `device_alias`, or `chip` via glob)
    if (spec.devices_any.len > 0) {
        var best_dev_score: u32 = 0;
        var matched_dev = false;
        for (spec.devices_any) |pat| {
            const hit_id = isKnown(view.device_id) and globMatchIgnoreCase(pat, view.device_id);
            const hit_alias = isKnown(view.device_alias) and globMatchIgnoreCase(pat, view.device_alias);
            const hit_chip = isKnown(view.chip) and globMatchIgnoreCase(pat, view.chip);
            if (hit_id or hit_alias or hit_chip) {
                matched_dev = true;
                const s: u32 = if (hasGlobWildcard(pat)) 300 else 700;
                if (s > best_dev_score) best_dev_score = s;
            }
        }
        if (!matched_dev) {
            return reject("devices", "device pattern mismatch", spec.devices_any[0]);
        }
        score += best_dev_score;
    }

    // 4. `vendor` / `vendors_any`
    if (spec.vendor) |want_vendor| {
        if (want_vendor == .unknown or !isKnown(view.vendor) or
            !std.ascii.eqlIgnoreCase(normalizeVendor(view.vendor), want_vendor.asString()))
        {
            return reject("vendor", "vendor mismatch", want_vendor.asString());
        }
        score += 150;
    }
    if (spec.vendors_any.len > 0) {
        var matched_vendor = false;
        if (isKnown(view.vendor)) {
            const norm_v = normalizeVendor(view.vendor);
            for (spec.vendors_any) |pat| {
                if (globMatchIgnoreCase(normalizeVendor(pat), norm_v)) {
                    matched_vendor = true;
                    break;
                }
            }
        }
        if (!matched_vendor) {
            return reject("vendor", "vendor mismatch", spec.vendors_any[0]);
        }
        score += 150;
    }

    // 5. `arch` / `arches_any`
    if (spec.arch) |want_arch| {
        if (want_arch == .unknown or !isKnown(view.arch) or
            !std.ascii.eqlIgnoreCase(normalizeArch(view.arch), want_arch.asString()))
        {
            return reject("arch", "arch mismatch", want_arch.asString());
        }
        score += 100;
    }
    if (spec.arches_any.len > 0) {
        var matched_arch = false;
        if (isKnown(view.arch)) {
            const norm_a = normalizeArch(view.arch);
            for (spec.arches_any) |pat| {
                if (globMatchIgnoreCase(normalizeArch(pat), norm_a)) {
                    matched_arch = true;
                    break;
                }
            }
        }
        if (!matched_arch) {
            return reject("arch", "arch mismatch", spec.arches_any[0]);
        }
        score += 100;
    }

    // 6. `os` / `oses_any`
    if (spec.os) |want_os| {
        if (want_os == .unknown or !isKnown(view.os) or
            !std.ascii.eqlIgnoreCase(normalizeOs(view.os), want_os.asString()))
        {
            return reject("os", "os mismatch", want_os.asString());
        }
        score += 100;
    }
    if (spec.oses_any.len > 0) {
        var matched_os = false;
        if (isKnown(view.os)) {
            const norm_o = normalizeOs(view.os);
            for (spec.oses_any) |pat| {
                if (globMatchIgnoreCase(normalizeOs(pat), norm_o)) {
                    matched_os = true;
                    break;
                }
            }
        }
        if (!matched_os) {
            return reject("os", "os mismatch", spec.oses_any[0]);
        }
        score += 100;
    }

    // 7. `endpoint` (single required endpoint)
    if (spec.endpoint) |want_ep| {
        if (!matchesEndpointToken(view.endpoints, want_ep)) {
            return reject("endpoint", "endpoint mismatch", want_ep);
        }
        score += if (std.ascii.eqlIgnoreCase(want_ep, "default") or hasGlobWildcard(want_ep)) 50 else 200;
    }

    // 8. `endpoints_any` (at least one must match)
    if (spec.endpoints_any.len > 0) {
        var best_ep_score: u32 = 0;
        var matched_ep = false;
        for (spec.endpoints_any) |ep| {
            if (matchesEndpointToken(view.endpoints, ep)) {
                matched_ep = true;
                const s: u32 = if (std.ascii.eqlIgnoreCase(ep, "default") or hasGlobWildcard(ep)) 50 else 200;
                if (s > best_ep_score) best_ep_score = s;
            }
        }
        if (!matched_ep) {
            return reject("endpoint", "endpoints_any mismatch", spec.endpoints_any[0]);
        }
        score += best_ep_score;
    }

    // 9. `gpu_family` / `gpu_families_any` (exact or glob)
    if (spec.gpu_family) |pat| {
        if (!isKnown(view.gpu_family) or !globMatchIgnoreCase(pat, view.gpu_family)) {
            return reject("gpu_family", "gpu_family mismatch", pat);
        }
        score += if (hasGlobWildcard(pat)) 250 else 500;
    }
    if (spec.gpu_families_any.len > 0) {
        var best_gf_score: u32 = 0;
        var matched_gf = false;
        if (isKnown(view.gpu_family)) {
            for (spec.gpu_families_any) |pat| {
                if (globMatchIgnoreCase(pat, view.gpu_family)) {
                    matched_gf = true;
                    const s: u32 = if (hasGlobWildcard(pat)) 250 else 500;
                    if (s > best_gf_score) best_gf_score = s;
                }
            }
        }
        if (!matched_gf) {
            return reject("gpu_family", "gpu_family mismatch", spec.gpu_families_any[0]);
        }
        score += best_gf_score;
    }

    // 10. `min_vram_gb` / `max_vram_gb`
    if (spec.min_vram_gb) |min_vram| {
        const vram = view.vram_gb orelse return reject("min_vram_gb", "vram_gb unknown", "min_vram_gb");
        if (vram == 0) return reject("min_vram_gb", "vram_gb unknown", "min_vram_gb");
        if (vram < min_vram) return reject("min_vram_gb", "vram_gb below min_vram_gb", "min_vram_gb");
        score += 60;
    }
    if (spec.max_vram_gb) |max_vram| {
        const vram = view.vram_gb orelse return reject("max_vram_gb", "vram_gb unknown", "max_vram_gb");
        if (vram == 0) return reject("max_vram_gb", "vram_gb unknown", "max_vram_gb");
        if (vram > max_vram) return reject("max_vram_gb", "vram_gb above max_vram_gb", "max_vram_gb");
        score += 60;
    }

    // 11. `min_gpu_cores`
    if (spec.min_gpu_cores) |min_cores| {
        const cores = view.gpu_cores orelse return reject("min_gpu_cores", "gpu_cores unknown", "min_gpu_cores");
        if (cores == 0) return reject("min_gpu_cores", "gpu_cores unknown", "min_gpu_cores");
        if (cores < min_cores) return reject("min_gpu_cores", "gpu_cores below min_gpu_cores", "min_gpu_cores");
        score += 60;
    }

    // 12. `unified_memory`
    if (spec.unified_memory) |want_um| {
        const um = view.unified_memory orelse return reject("unified_memory", "unified_memory unknown", null);
        if (um != want_um) {
            return reject("unified_memory", "unified_memory mismatch", null);
        }
        score += 80;
    }

    // 13. `required_features` (ALL must match)
    for (spec.required_features) |feat| {
        if (!hasMatchingToken(view.features, feat)) {
            return reject("required_features", "missing required feature", feat);
        }
        score += 120;
    }

    // 14. `required_tags` (ALL must match)
    for (spec.required_tags) |tag| {
        if (!hasMatchingToken(view.tags, tag)) {
            return reject("required_tags", "missing required tag", tag);
        }
        score += 150;
    }

    return .{
        .matched = true,
        .specificity_score = score,
        .mismatch_predicate = null,
        .mismatch_reason = null,
        .mismatch_detail = null,
    };
}

/// Evaluates `profile` against `spec` with zero heap allocation and deterministic specificity scoring.
pub fn match(p: *const DeviceProfile, spec: *const TargetSpec) MatchResult {
    const view = MatchProfile.fromDeviceProfile(p);
    return matchProfile(&view, spec);
}

/// Returns the index of the highest-specificity matching `TargetSpec` (first wins on equal score),
/// or `null` if none match.
pub fn selectBestTarget(p: *const DeviceProfile, specs: []const TargetSpec) ?usize {
    var best_idx: ?usize = null;
    var best_score: u32 = 0;
    for (specs, 0..) |*spec, idx| {
        const res = match(p, spec);
        if (!res.matched) continue;
        if (best_idx == null or res.specificity_score > best_score) {
            best_idx = idx;
            best_score = res.specificity_score;
        }
    }
    return best_idx;
}

// ── Recipe TargetSpec YAML Parser ────────────────────────────────────────────

const TargetListField = enum {
    none,
    devices_any,
    chips_any,
    vendors_any,
    arches_any,
    oses_any,
    endpoints_any,
    gpu_families_any,
    required_features,
    required_tags,
};

pub fn appendPattern(allocator: Allocator, field: *[]const []const u8, item: []const u8) Allocator.Error!void {
    const dup = try prof.dupStr(allocator, item);
    errdefer prof.freeStr(allocator, dup);
    const next = try allocator.alloc([]const u8, field.len + 1);
    if (field.len > 0) {
        @memcpy(next[0..field.len], field.*);
        allocator.free(field.*);
    }
    next[field.len] = dup;
    field.* = next;
}

fn appendTargetList(allocator: Allocator, field: *[]const []const u8, item: []const u8) !void {
    try appendPattern(allocator, field, item);
}

fn setOptStr(allocator: Allocator, slot: *?[]const u8, val: []const u8) !void {
    if (slot.* != null or val.len == 0) return yaml.YamlError.InvalidValue;
    slot.* = try prof.dupStr(allocator, val);
}

fn parseListOrScalarField(
    allocator: Allocator,
    val_raw: []const u8,
    indent: usize,
    target_field: TargetListField,
    list_field: *TargetListField,
    list_indent: *usize,
    out: *[]const []const u8,
) yaml.YamlError!void {
    if (val_raw.len == 0) {
        list_field.* = target_field;
        list_indent.* = indent;
    } else if (val_raw[0] == '[') {
        const items = try yaml.parseFlowListAlloc(allocator, val_raw);
        defer prof.freeStrList(allocator, items);
        for (items) |it| try appendTargetList(allocator, out, it);
    } else {
        const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
        defer allocator.free(u);
        try appendTargetList(allocator, out, u);
    }
}

/// Parses a `TargetSpec` from either:
/// - a full `quickpack` recipe YAML (extracting its `target:` or `match:` section), OR
/// - a standalone target-predicate YAML document.
pub fn parseTargetSpecFromYaml(allocator: Allocator, yaml_text: []const u8) yaml.YamlError!TargetSpec {
    var spec: TargetSpec = .{};
    errdefer spec.deinit(allocator);

    const body = yaml.stripBom(yaml_text);

    // First scan to detect whether the document has a top-level `target:` or `match:` block.
    var has_target_section = false;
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
                    if ((std.mem.eql(u8, k, "target") or std.mem.eql(u8, k, "match")) and v.len == 0) {
                        if (has_target_section) return yaml.YamlError.InvalidValue;
                        has_target_section = true;
                    }
                }
            }
        }
    }

    var in_target = !has_target_section;
    var target_indent: ?usize = if (has_target_section) null else 0;
    var list_field: TargetListField = .none;
    var list_indent: usize = 0;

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
                        }
                    }
                }
                continue;
            }
            // Leaving `target:` block when indentation drops back to 0.
            if (indent == 0) {
                break;
            }
            if (target_indent == null) {
                target_indent = indent;
            }
        }

        const expected_indent = target_indent orelse 0;

        if (list_field != .none) {
            const is_seq_item = std.mem.startsWith(u8, trimmed, "- ") or std.mem.eql(u8, trimmed, "-");
            if (indent < list_indent or (indent == list_indent and !is_seq_item)) {
                list_field = .none;
            }
        }

        if (list_field != .none) {
            if (!std.mem.startsWith(u8, trimmed, "-")) return yaml.YamlError.InvalidYaml;
            const item_raw = std.mem.trim(u8, trimmed[1..], " \t");
            const item = try yaml.unquoteScalarAlloc(allocator, item_raw);
            defer allocator.free(item);
            switch (list_field) {
                .devices_any => try appendTargetList(allocator, &spec.devices_any, item),
                .chips_any => try appendTargetList(allocator, &spec.chips_any, item),
                .vendors_any => try appendTargetList(allocator, &spec.vendors_any, item),
                .arches_any => try appendTargetList(allocator, &spec.arches_any, item),
                .oses_any => try appendTargetList(allocator, &spec.oses_any, item),
                .endpoints_any => try appendTargetList(allocator, &spec.endpoints_any, item),
                .gpu_families_any => try appendTargetList(allocator, &spec.gpu_families_any, item),
                .required_features => try appendTargetList(allocator, &spec.required_features, item),
                .required_tags => try appendTargetList(allocator, &spec.required_tags, item),
                .none => unreachable,
            }
            continue;
        }

        if (indent != expected_indent) {
            return yaml.YamlError.InvalidYaml;
        }

        const colon = yaml.findKeyColon(trimmed) orelse return yaml.YamlError.InvalidYaml;
        const key_raw = std.mem.trim(u8, trimmed[0..colon], " \t");
        const val_raw = std.mem.trim(u8, trimmed[colon + 1 ..], " \t");
        const key = try yaml.unquoteScalarAlloc(allocator, key_raw);
        defer allocator.free(key);

        if (std.mem.eql(u8, key, "runtime_abi") or std.mem.eql(u8, key, "driver_version") or std.mem.eql(u8, key, "min_driver_version")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (u.len == 0) return yaml.YamlError.InvalidValue;
            const slot = if (std.mem.eql(u8, key, "runtime_abi")) &spec.runtime_abi else if (std.mem.eql(u8, key, "driver_version")) &spec.driver_version else &spec.min_driver_version;
            if (slot.* != null) return yaml.YamlError.InvalidValue;
            try setOptStr(allocator, slot, u);
        } else if (std.mem.eql(u8, key, "device_id")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.device_id, u);
        } else if (std.mem.eql(u8, key, "chip")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.chip, u);
        } else if (std.mem.eql(u8, key, "chips")) {
            try parseListOrScalarField(allocator, val_raw, indent, .chips_any, &list_field, &list_indent, &spec.chips_any);
        } else if (std.mem.eql(u8, key, "devices") or std.mem.eql(u8, key, "devices_any") or std.mem.eql(u8, key, "device")) {
            try parseListOrScalarField(allocator, val_raw, indent, .devices_any, &list_field, &list_indent, &spec.devices_any);
        } else if (std.mem.eql(u8, key, "vendor")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (spec.vendor != null) return yaml.YamlError.InvalidValue;
            spec.vendor = Vendor.parse(u) orelse return yaml.YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "vendors")) {
            try parseListOrScalarField(allocator, val_raw, indent, .vendors_any, &list_field, &list_indent, &spec.vendors_any);
        } else if (std.mem.eql(u8, key, "arch")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (spec.arch != null) return yaml.YamlError.InvalidValue;
            spec.arch = Arch.parse(u) orelse return yaml.YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "arches")) {
            try parseListOrScalarField(allocator, val_raw, indent, .arches_any, &list_field, &list_indent, &spec.arches_any);
        } else if (std.mem.eql(u8, key, "os")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            if (spec.os != null) return yaml.YamlError.InvalidValue;
            spec.os = Os.parse(u) orelse return yaml.YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "oses")) {
            try parseListOrScalarField(allocator, val_raw, indent, .oses_any, &list_field, &list_indent, &spec.oses_any);
        } else if (std.mem.eql(u8, key, "endpoint")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.endpoint, u);
        } else if (std.mem.eql(u8, key, "endpoints") or std.mem.eql(u8, key, "endpoints_any")) {
            try parseListOrScalarField(allocator, val_raw, indent, .endpoints_any, &list_field, &list_indent, &spec.endpoints_any);
        } else if (std.mem.eql(u8, key, "gpu_family")) {
            const u = try yaml.unquoteScalarAlloc(allocator, val_raw);
            defer allocator.free(u);
            try setOptStr(allocator, &spec.gpu_family, u);
        } else if (std.mem.eql(u8, key, "gpu_families")) {
            try parseListOrScalarField(allocator, val_raw, indent, .gpu_families_any, &list_field, &list_indent, &spec.gpu_families_any);
        } else if (std.mem.eql(u8, key, "min_vram_gb") or std.mem.eql(u8, key, "min_memory_gib")) {
            if (spec.min_vram_gb != null) return yaml.YamlError.InvalidValue;
            spec.min_vram_gb = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "max_vram_gb") or std.mem.eql(u8, key, "max_memory_gib")) {
            if (spec.max_vram_gb != null) return yaml.YamlError.InvalidValue;
            spec.max_vram_gb = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "min_gpu_cores")) {
            if (spec.min_gpu_cores != null) return yaml.YamlError.InvalidValue;
            spec.min_gpu_cores = try yaml.parseU32Scalar(val_raw);
        } else if (std.mem.eql(u8, key, "unified_memory")) {
            if (spec.unified_memory != null) return yaml.YamlError.InvalidValue;
            spec.unified_memory = try yaml.parseBoolScalar(val_raw);
        } else if (std.mem.eql(u8, key, "required_features") or std.mem.eql(u8, key, "features")) {
            try parseListOrScalarField(allocator, val_raw, indent, .required_features, &list_field, &list_indent, &spec.required_features);
        } else if (std.mem.eql(u8, key, "required_tags") or std.mem.eql(u8, key, "tags")) {
            try parseListOrScalarField(allocator, val_raw, indent, .required_tags, &list_field, &list_indent, &spec.required_tags);
        } else return yaml.YamlError.InvalidValue;
    }

    if (has_target_section and target_indent == null) return yaml.YamlError.InvalidValue;
    return spec;
}
