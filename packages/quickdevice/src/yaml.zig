//! YAML & JSON serialization, parsing, and declared-over-probed overlay merge for `quickdevice`.
//!
//! Format: clean whitespace-indented YAML consistent with `quickpack.yaml`:
//! - Full-line and trailing `#` comments (outside quotes)
//! - Block lists (`- item`) and inline flow lists (`[a, b, "c"]`)
//! - Nested `overrides:` map (`key: value`) and optional top-level `device:` wrapper
//! - Explicit `ProfileOverlay` for deterministic merging of `~/.quickdevice/device.yaml`
//!   and `./quickdevice.yaml` over probed hardware defaults
//! - RFC 8259 JSON emitter (`toJson`)

const std = @import("std");
const qsyaml = @import("qsyaml");
const prof = @import("profile.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;
const KeyValue = prof.KeyValue;
const Vendor = prof.Vendor;
const Arch = prof.Arch;
const Os = prof.Os;

pub const YamlError = error{
    InvalidYaml,
    TabInIndentation,
    InvalidValue,
    UnterminatedString,
    OutOfMemory,
};

/// A project-local overlay (`./quickdevice.yaml`, origin `.project`) may not add unprobed
/// hardware capabilities or forge hardware identity. Only operator-controlled origins
/// (`.user`, `.environment`, `.explicit`) may declare capability or identity fields.
pub const UntrustedOverlayElevation = error{UntrustedOverlayElevation};

pub const OverlayError = YamlError || UntrustedOverlayElevation;

/// Explicit overlay parsed from a user-declared `quickdevice.yaml` / `~/.quickdevice/device.yaml`.
/// Every field tracks whether it was explicitly declared so `mergeDeclared` knows whether to
/// override the probed baseline (including explicit `false` or `0` or empty lists).
pub const ProfileOverlay = struct {
    schema_version: ?u32 = null,
    name: ?[]const u8 = null,
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    vendor: ?Vendor = null,
    arch: ?Arch = null,
    os: ?Os = null,
    gpu_family: ?[]const u8 = null,
    gpu_cores: ?u32 = null,
    cpu_cores: ?u32 = null,
    vram_gb: ?u32 = null,
    unified_memory: ?bool = null,
    memory_bandwidth_gbs: ?u32 = null,
    shared_mem_kb: ?u32 = null,
    max_threads_per_group: ?u32 = null,
    runtime_abi: ?[]const u8 = null,
    driver_version: ?[]const u8 = null,
    os_version: ?[]const u8 = null,

    endpoints_set: bool = false,
    endpoints: []const []const u8 = &.{},
    add_endpoints: []const []const u8 = &.{},
    remove_endpoints: []const []const u8 = &.{},

    features_set: bool = false,
    features: []const []const u8 = &.{},
    add_features: []const []const u8 = &.{},
    remove_features: []const []const u8 = &.{},

    tags_set: bool = false,
    tags: []const []const u8 = &.{},
    add_tags: []const []const u8 = &.{},

    overrides_set: bool = false,
    overrides: []const KeyValue = &.{},

    pub fn deinit(self: *ProfileOverlay, allocator: Allocator) void {
        if (self.name) |s| prof.freeStr(allocator, s);
        if (self.device_id) |s| prof.freeStr(allocator, s);
        if (self.chip) |s| prof.freeStr(allocator, s);
        if (self.gpu_family) |s| prof.freeStr(allocator, s);
        if (self.runtime_abi) |s| prof.freeStr(allocator, s);
        if (self.driver_version) |s| prof.freeStr(allocator, s);
        if (self.os_version) |s| prof.freeStr(allocator, s);
        prof.freeStrList(allocator, self.endpoints);
        prof.freeStrList(allocator, self.add_endpoints);
        prof.freeStrList(allocator, self.remove_endpoints);
        prof.freeStrList(allocator, self.features);
        prof.freeStrList(allocator, self.add_features);
        prof.freeStrList(allocator, self.remove_features);
        prof.freeStrList(allocator, self.tags);
        prof.freeStrList(allocator, self.add_tags);
        prof.freeKvList(allocator, self.overrides);
        self.* = .{};
    }
};

// ── Profile & Overlay Parsing (single owner: `qsyaml.parse`) ────────────────

fn mapQsyamlError(err: qsyaml.Error) YamlError {
    return switch (err) {
        qsyaml.Error.OutOfMemory => YamlError.OutOfMemory,
        qsyaml.Error.TabForbidden => YamlError.TabInIndentation,
        qsyaml.Error.UnterminatedString => YamlError.UnterminatedString,
        qsyaml.Error.DuplicateKey, qsyaml.Error.TypeMismatch, qsyaml.Error.IntegerOverflow, qsyaml.Error.UnexpectedNull => YamlError.InvalidValue,
        else => YamlError.InvalidYaml,
    };
}

fn appendToListField(
    allocator: Allocator,
    field: *[]const []const u8,
    item: []const u8,
) !void {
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

fn appendKvField(
    allocator: Allocator,
    field: *[]const KeyValue,
    key: []const u8,
    val: []const u8,
) !void {
    for (field.*) |kv| {
        if (std.mem.eql(u8, kv.key, key)) return YamlError.InvalidValue;
    }
    const k_dup = try prof.dupStr(allocator, key);
    errdefer prof.freeStr(allocator, k_dup);
    const v_dup = try prof.dupStr(allocator, val);
    errdefer prof.freeStr(allocator, v_dup);
    const next = try allocator.alloc(KeyValue, field.len + 1);
    if (field.len > 0) {
        @memcpy(next[0..field.len], field.*);
        allocator.free(field.*);
    }
    next[field.len] = .{ .key = k_dup, .value = v_dup };
    field.* = next;
}

fn setOptionalStr(allocator: Allocator, slot: *?[]const u8, val: []const u8) !void {
    const dup = try prof.dupStr(allocator, val);
    if (slot.*) |old| prof.freeStr(allocator, old);
    slot.* = dup;
}

fn parseListFieldNode(
    allocator: Allocator,
    node: *const qsyaml.Node,
    field: *[]const []const u8,
    replace: bool,
) YamlError!void {
    if (replace) {
        prof.freeStrList(allocator, field.*);
        field.* = &.{};
    }
    switch (node.*) {
        .null_ => {},
        .scalar => {
            const s = node.asString(null, null) catch |e| return mapQsyamlError(e);
            try appendToListField(allocator, field, s);
        },
        .list => |*l| {
            for (l.items.items) |*item| {
                const s = item.asString(null, null) catch |e| return mapQsyamlError(e);
                try appendToListField(allocator, field, s);
            }
        },
        .map => return YamlError.InvalidYaml,
    }
}

fn overrideValueToStringAlloc(allocator: Allocator, node: *const qsyaml.Node) YamlError![]u8 {
    if (node.* != .scalar) return YamlError.InvalidValue;
    if (node.asString(null, null)) |s| return allocator.dupe(u8, s) else |_| {}
    if (node.asInt(u64, null, null)) |n| return std.fmt.allocPrint(allocator, "{d}", .{n}) else |_| {}
    if (node.asBool(null, null)) |b| return allocator.dupe(u8, if (b) "true" else "false") else |_| {}
    return YamlError.InvalidValue;
}

/// Parses a `quickdevice.yaml` document into a `ProfileOverlay` (preserving explicit-vs-omitted fields)
/// using the single strict-subset YAML owner (`qsyaml.parse`).
pub fn parseOverlayYaml(allocator: Allocator, text: []const u8) YamlError!ProfileOverlay {
    var ov: ProfileOverlay = .{};
    errdefer ov.deinit(allocator);

    var doc = qsyaml.parse(allocator, text, .{}) catch |err| {
        if (err == qsyaml.Error.EmptyDocument) return ov;
        return mapQsyamlError(err);
    };
    defer doc.deinit();

    const root_map = doc.asMap(null) catch |err| return mapQsyamlError(err);
    const map: *const qsyaml.Map = blk: {
        if (root_map.get("device")) |dev_node| {
            // A `device:` wrapper with sibling root keys is refused rather than silently
            // dropping either the wrapped map or its siblings.
            if (root_map.entries.count() > 1) return YamlError.InvalidYaml;
            switch (dev_node.*) {
                .map => |*m| break :blk m,
                .null_ => return ov,
                .list => return YamlError.InvalidYaml,
                .scalar => break :blk root_map,
            }
        }
        break :blk root_map;
    };

    var it = map.entries.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const val = kv.value_ptr;

        if (std.mem.eql(u8, key, "schema_version")) {
            const v = val.asInt(u32, key, null) catch |e| return mapQsyamlError(e);
            if (v != prof.CURRENT_SCHEMA_VERSION) return YamlError.InvalidValue;
            ov.schema_version = v;
        } else if (std.mem.eql(u8, key, "name")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            try setOptionalStr(allocator, &ov.name, s);
        } else if (std.mem.eql(u8, key, "device_id")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            try setOptionalStr(allocator, &ov.device_id, s);
        } else if (std.mem.eql(u8, key, "chip")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            try setOptionalStr(allocator, &ov.chip, s);
        } else if (std.mem.eql(u8, key, "vendor")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            ov.vendor = Vendor.parse(s) orelse return YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "arch")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            ov.arch = Arch.parse(s) orelse return YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "os")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            ov.os = Os.parse(s) orelse return YamlError.InvalidValue;
        } else if (std.mem.eql(u8, key, "gpu_family")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            try setOptionalStr(allocator, &ov.gpu_family, s);
        } else if (std.mem.eql(u8, key, "gpu_cores")) {
            ov.gpu_cores = val.asInt(u32, key, null) catch |e| return mapQsyamlError(e);
        } else if (std.mem.eql(u8, key, "cpu_cores")) {
            ov.cpu_cores = val.asInt(u32, key, null) catch |e| return mapQsyamlError(e);
        } else if (std.mem.eql(u8, key, "vram_gb")) {
            ov.vram_gb = val.asInt(u32, key, null) catch |e| return mapQsyamlError(e);
        } else if (std.mem.eql(u8, key, "unified_memory")) {
            ov.unified_memory = val.asBool(key, null) catch |e| return mapQsyamlError(e);
        } else if (std.mem.eql(u8, key, "memory_bandwidth_gbs")) {
            ov.memory_bandwidth_gbs = val.asInt(u32, key, null) catch |e| return mapQsyamlError(e);
        } else if (std.mem.eql(u8, key, "shared_mem_kb")) {
            ov.shared_mem_kb = val.asInt(u32, key, null) catch |e| return mapQsyamlError(e);
        } else if (std.mem.eql(u8, key, "max_threads_per_group")) {
            ov.max_threads_per_group = val.asInt(u32, key, null) catch |e| return mapQsyamlError(e);
        } else if (std.mem.eql(u8, key, "runtime_abi")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            try setOptionalStr(allocator, &ov.runtime_abi, s);
        } else if (std.mem.eql(u8, key, "driver_version")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            try setOptionalStr(allocator, &ov.driver_version, s);
        } else if (std.mem.eql(u8, key, "os_version")) {
            const s = val.asString(key, null) catch |e| return mapQsyamlError(e);
            try setOptionalStr(allocator, &ov.os_version, s);
        } else if (std.mem.eql(u8, key, "endpoints")) {
            ov.endpoints_set = true;
            try parseListFieldNode(allocator, val, &ov.endpoints, true);
        } else if (std.mem.eql(u8, key, "add_endpoints")) {
            try parseListFieldNode(allocator, val, &ov.add_endpoints, false);
        } else if (std.mem.eql(u8, key, "remove_endpoints")) {
            try parseListFieldNode(allocator, val, &ov.remove_endpoints, false);
        } else if (std.mem.eql(u8, key, "features")) {
            ov.features_set = true;
            try parseListFieldNode(allocator, val, &ov.features, true);
        } else if (std.mem.eql(u8, key, "add_features")) {
            try parseListFieldNode(allocator, val, &ov.add_features, false);
        } else if (std.mem.eql(u8, key, "remove_features")) {
            try parseListFieldNode(allocator, val, &ov.remove_features, false);
        } else if (std.mem.eql(u8, key, "tags")) {
            ov.tags_set = true;
            try parseListFieldNode(allocator, val, &ov.tags, true);
        } else if (std.mem.eql(u8, key, "add_tags")) {
            try parseListFieldNode(allocator, val, &ov.add_tags, false);
        } else if (std.mem.eql(u8, key, "overrides")) {
            ov.overrides_set = true;
            switch (val.*) {
                .null_ => {},
                .map => |*om| {
                    var oit = om.entries.iterator();
                    while (oit.next()) |okv| {
                        const v_str = try overrideValueToStringAlloc(allocator, okv.value_ptr);
                        defer allocator.free(v_str);
                        try appendKvField(allocator, &ov.overrides, okv.key_ptr.*, v_str);
                    }
                },
                else => return YamlError.InvalidYaml,
            }
        } else if (std.mem.eql(u8, key, "capabilities")) {
            // `capabilities:` is not a profile key: features are declared with `features:`.
            // Both tools share `qsyaml` syntax here; unifying the remaining device-profile
            // schema differences between `quickdevice` and `qpk` is tracked in #620.
            return YamlError.InvalidValue;
        } else switch (val.*) {
            // Refuse unread map/list sections (e.g. `gpu:`, `memory:`, `host:`, or non-profile
            // files) instead of silently dropping their fields (#620 tracks schema unification).
            .map, .list => return YamlError.InvalidYaml,
            .scalar, .null_ => {},
        }
    }

    return ov;
}

/// Parses a standalone `quickdevice.yaml` document directly into a `DeviceProfile`.
pub fn parseProfileYaml(allocator: Allocator, text: []const u8) OverlayError!DeviceProfile {
    var ov = try parseOverlayYaml(allocator, text);
    defer ov.deinit(allocator);
    const empty_base: DeviceProfile = .{};
    return mergeDeclared(allocator, &empty_base, &ov);
}

/// Merges a user-declared `ProfileOverlay` on top of a `probed` baseline.
/// User-declared fields always win; additive lists (`add_features`, `add_tags`, `add_endpoints`)
/// and `overrides` keys merge cleanly without dropping untouched baseline fields.
pub fn mergeDeclared(
    allocator: Allocator,
    probed: *const DeviceProfile,
    declared: *const ProfileOverlay,
) OverlayError!DeviceProfile {
    return mergeFrom(allocator, probed, declared, .declared);
}

/// True when a project-local overlay attempts to add unprobed hardware capabilities, change
/// hardware capacity/identity, or forge matching-predicate labels. A project overlay may only
/// narrow the probed profile (`remove_features`, `remove_endpoints`, or a replacement list
/// whose every entry is already probed) and set non-capability display fields such as `name`.
fn projectOverlayElevates(probed: *const DeviceProfile, ov: *const ProfileOverlay) bool {
    if (ov.device_id != null or ov.chip != null or ov.vendor != null or ov.arch != null or ov.os != null or
        ov.gpu_family != null or ov.gpu_cores != null or ov.cpu_cores != null or ov.vram_gb != null or
        ov.unified_memory != null or ov.memory_bandwidth_gbs != null or ov.shared_mem_kb != null or
        ov.max_threads_per_group != null or ov.driver_version != null or ov.os_version != null or
        ov.runtime_abi != null)
    {
        return true;
    }
    if (ov.add_endpoints.len > 0 or ov.add_features.len > 0 or ov.add_tags.len > 0) return true;
    for (ov.endpoints) |ep| {
        if (!probed.hasEndpoint(ep)) return true;
    }
    for (ov.features) |f| {
        if (!probed.hasFeature(f)) return true;
    }
    for (ov.tags) |t| {
        if (!probed.hasTag(t)) return true;
    }
    return false;
}

pub fn mergeFrom(allocator: Allocator, probed: *const DeviceProfile, declared: *const ProfileOverlay, source: prof.Origin) OverlayError!DeviceProfile {
    if (probed.schema_version != prof.CURRENT_SCHEMA_VERSION or (declared.schema_version orelse probed.schema_version) != prof.CURRENT_SCHEMA_VERSION) return YamlError.InvalidValue;
    if (source == .project and projectOverlayElevates(probed, declared)) return error.UntrustedOverlayElevation;
    var merged = try probed.clone(allocator);
    merged.source = source;
    defer merged.source = .declared;
    errdefer merged.deinit(allocator);

    if (declared.schema_version) |v| merged.schema_version = v;
    inline for (@typeInfo(prof.Provenance).@"struct".field_names) |field| {
        if (@field(declared, field) != null) @field(merged.provenance, field) = source;
    }
    if (declared.runtime_abi) |v| {
        const dup = try prof.dupStr(allocator, v);
        prof.freeStr(allocator, merged.runtime_abi);
        merged.runtime_abi = dup;
    }
    if (declared.name) |v| try merged.setName(allocator, v);
    if (declared.device_id) |v| try merged.setDeviceId(allocator, v);
    if (declared.chip) |v| try merged.setChip(allocator, v);
    if (declared.vendor) |v| merged.vendor = v;
    if (declared.arch) |v| merged.arch = v;
    if (declared.os) |v| merged.os = v;
    if (declared.gpu_family) |v| try merged.setGpuFamily(allocator, v);
    if (declared.gpu_cores) |v| merged.gpu_cores = v;
    if (declared.cpu_cores) |v| merged.cpu_cores = v;
    if (declared.vram_gb) |v| merged.vram_gb = v;
    if (declared.unified_memory) |v| merged.unified_memory = v;
    if (declared.memory_bandwidth_gbs) |v| merged.memory_bandwidth_gbs = v;
    if (declared.shared_mem_kb) |v| merged.shared_mem_kb = v;
    if (declared.max_threads_per_group) |v| merged.max_threads_per_group = v;
    if (declared.driver_version) |v| try merged.setDriverVersion(allocator, v);
    if (declared.os_version) |v| try merged.setOsVersion(allocator, v);

    if (declared.endpoints_set) {
        try merged.replaceEndpoints(allocator, &.{});
        for (declared.endpoints) |ep| try merged.addEndpoint(allocator, ep);
    }
    for (declared.add_endpoints) |ep| try merged.addEndpoint(allocator, ep);
    for (declared.remove_endpoints) |ep| try merged.removeEndpoint(allocator, ep);

    if (declared.features_set) {
        try merged.replaceFeatures(allocator, &.{});
        for (declared.features) |f| try merged.addFeature(allocator, f);
    }
    for (declared.add_features) |f| try merged.addFeature(allocator, f);
    for (declared.remove_features) |f| try merged.removeFeature(allocator, f);

    if (declared.tags_set) {
        try merged.replaceTags(allocator, &.{});
        for (declared.tags) |t| try merged.addTag(allocator, t);
    }
    for (declared.add_tags) |t| try merged.addTag(allocator, t);

    for (declared.overrides) |kv| {
        try merged.setOverride(allocator, kv.key, kv.value);
    }

    // A project overlay may set a display name but may never derive a device identity from it.
    if (source != .project) {
        if (merged.name.len > 0 or merged.device_id.len > 0 or merged.chip.len > 0) {
            try merged.normalizeIdentity(allocator);
        }
    }
    return merged;
}

/// Convenience wrapper: parses `overlay_yaml` and overlays it onto `probed`.
pub fn mergeDeclaredYaml(
    allocator: Allocator,
    probed: *const DeviceProfile,
    overlay_yaml: []const u8,
) OverlayError!DeviceProfile {
    var ov = try parseOverlayYaml(allocator, overlay_yaml);
    defer ov.deinit(allocator);
    return mergeDeclared(allocator, probed, &ov);
}

// ── YAML Emitter (delegates all scalar quoting to `qsyaml.writeScalar`) ─────

fn writeYamlListField(
    w: *std.Io.Writer,
    key: []const u8,
    items: []const []const u8,
) !void {
    try w.writeAll(key);
    if (items.len == 0) {
        try w.writeAll(": []\n");
        return;
    }
    try w.writeAll(":\n");
    for (items) |it| {
        try w.writeAll("  - ");
        try qsyaml.writeScalar(w, it);
        try w.writeByte('\n');
    }
}

/// Deterministic `quickdevice.yaml` serializer using the single repo-wide scalar
/// quoting rule (`qsyaml.writeScalar`).
pub fn serializeYaml(allocator: Allocator, p: *const DeviceProfile) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.print("schema_version: {d}\n", .{p.schema_version});

    try w.writeAll("name: ");
    try qsyaml.writeScalar(w, p.name);
    try w.writeByte('\n');

    try w.writeAll("device_id: ");
    try qsyaml.writeScalar(w, p.device_id);
    try w.writeByte('\n');

    try w.writeAll("chip: ");
    try qsyaml.writeScalar(w, p.chip);
    try w.writeByte('\n');

    try w.print("vendor: {s}\n", .{p.vendor.asString()});
    try w.print("arch: {s}\n", .{p.arch.asString()});
    try w.print("os: {s}\n", .{p.os.asString()});

    try w.writeAll("gpu_family: ");
    try qsyaml.writeScalar(w, p.gpu_family);
    try w.writeByte('\n');

    try writeYamlListField(w, "endpoints", p.endpoints);

    try w.print("gpu_cores: {d}\n", .{p.gpu_cores});
    try w.print("cpu_cores: {d}\n", .{p.cpu_cores});
    try w.print("vram_gb: {d}\n", .{p.vram_gb});
    if (p.unified_memory or p.provenance.unified_memory != .missing) {
        try w.print("unified_memory: {s}\n", .{if (p.unified_memory) "true" else "false"});
    }
    try w.print("memory_bandwidth_gbs: {d}\n", .{p.memory_bandwidth_gbs});
    try w.print("shared_mem_kb: {d}\n", .{p.shared_mem_kb});
    try w.print("max_threads_per_group: {d}\n", .{p.max_threads_per_group});

    try w.writeAll("runtime_abi: ");
    try qsyaml.writeScalar(w, p.runtime_abi);
    try w.writeByte('\n');
    try w.writeAll("driver_version: ");
    try qsyaml.writeScalar(w, p.driver_version);
    try w.writeByte('\n');

    try w.writeAll("os_version: ");
    try qsyaml.writeScalar(w, p.os_version);
    try w.writeByte('\n');

    try writeYamlListField(w, "features", p.features);
    try writeYamlListField(w, "tags", p.tags);

    if (p.overrides.len == 0) {
        try w.writeAll("overrides: {}\n");
    } else {
        try w.writeAll("overrides:\n");
        for (p.overrides) |kv| {
            try w.writeAll("  ");
            try qsyaml.writeScalar(w, kv.key);
            try w.writeAll(": ");
            try qsyaml.writeScalar(w, kv.value);
            try w.writeByte('\n');
        }
    }

    return aw.toOwnedSlice();
}

/// Narrowing-only `./quickdevice.yaml` project overlay template (accepted by `probeHost`
/// under `.project` origin without tripping `UntrustedOverlayElevation`), with a one-line
/// pointer to `~/.quickdevice/device.yaml` for full host declarations.
pub fn serializeProjectOverlayTemplate(allocator: Allocator, p: *const DeviceProfile) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("# Project device overlay (narrowing only; for full host declarations use ~/.quickdevice/device.yaml)\n");
    try w.print("schema_version: {d}\n", .{p.schema_version});
    if (p.name.len > 0) {
        try w.writeAll("name: ");
        try qsyaml.writeScalar(w, p.name);
        try w.writeByte('\n');
    }
    try w.writeAll("# remove_features: []\n");
    try w.writeAll("# remove_endpoints: []\n");
    try w.writeAll("overrides: {}\n");

    return aw.toOwnedSlice();
}

// ── JSON Emitter ─────────────────────────────────────────────────────────────

fn appendFmt(out: *std.ArrayListUnmanaged(u8), allocator: Allocator, comptime fmt: []const u8, args: anytype) !void {
    const tmp = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(tmp);
    try out.appendSlice(allocator, tmp);
}

pub fn writeJsonString(out: *std.ArrayListUnmanaged(u8), allocator: Allocator, s: []const u8) !void {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try std.json.Stringify.encodeJsonString(s, .{}, &aw.writer);
    try out.appendSlice(allocator, aw.written());
}

fn writeJsonStrArray(
    out: *std.ArrayListUnmanaged(u8),
    allocator: Allocator,
    items: []const []const u8,
) !void {
    try out.append(allocator, '[');
    for (items, 0..) |it, idx| {
        if (idx > 0) try out.appendSlice(allocator, ", ");
        try writeJsonString(out, allocator, it);
    }
    try out.append(allocator, ']');
}

/// Emits a deterministic, pretty-printed RFC 8259 JSON representation of `DeviceProfile`.
pub fn toJson(allocator: Allocator, p: *const DeviceProfile) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\n");
    try out.appendSlice(allocator, "  \"provenance\": {");
    inline for (@typeInfo(prof.Provenance).@"struct".field_names) |field| {
        try appendFmt(&out, allocator, "\"{s}\":\"{s}\",", .{ field, @tagName(@field(p.provenance, field)) });
    }
    inline for (.{ "features", "endpoints", "tags" }) |field| {
        try appendFmt(&out, allocator, "\"{s}\":[", .{field});
        const origins = @field(p, field ++ "_origins").items;
        for (@field(p, field), 0..) |_, i| {
            if (i > 0) try out.append(allocator, ',');
            try writeJsonString(&out, allocator, if (i < origins.len) @tagName(origins[i]) else "missing");
        }
        try out.appendSlice(allocator, "],");
    }
    try out.appendSlice(allocator, "\"overrides\":{");
    for (p.overrides, 0..) |kv, i| {
        if (i > 0) try out.append(allocator, ',');
        try writeJsonString(&out, allocator, kv.key);
        try out.append(allocator, ':');
        try writeJsonString(&out, allocator, @tagName(kv.origin));
    }
    try out.appendSlice(allocator, "}},\n  \"runtime_abi\": ");
    try writeJsonString(&out, allocator, p.runtime_abi);
    try out.appendSlice(allocator, ",\n");
    try appendFmt(&out, allocator, "  \"schema_version\": {d},\n", .{p.schema_version});

    try out.appendSlice(allocator, "  \"name\": ");
    try writeJsonString(&out, allocator, p.name);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"device_id\": ");
    try writeJsonString(&out, allocator, p.device_id);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"chip\": ");
    try writeJsonString(&out, allocator, p.chip);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"vendor\": ");
    try writeJsonString(&out, allocator, p.vendor.asString());
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"arch\": ");
    try writeJsonString(&out, allocator, p.arch.asString());
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"os\": ");
    try writeJsonString(&out, allocator, p.os.asString());
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"gpu_family\": ");
    try writeJsonString(&out, allocator, p.gpu_family);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"endpoints\": ");
    try writeJsonStrArray(&out, allocator, p.endpoints);
    try out.appendSlice(allocator, ",\n");

    try appendFmt(&out, allocator, "  \"gpu_cores\": {d},\n", .{p.gpu_cores});
    try appendFmt(&out, allocator, "  \"cpu_cores\": {d},\n", .{p.cpu_cores});
    try appendFmt(&out, allocator, "  \"vram_gb\": {d},\n", .{p.vram_gb});
    try appendFmt(&out, allocator, "  \"unified_memory\": {s},\n", .{if (p.unified_memory) "true" else if (p.provenance.unified_memory == .missing) "null" else "false"});
    try appendFmt(&out, allocator, "  \"memory_bandwidth_gbs\": {d},\n", .{p.memory_bandwidth_gbs});
    try appendFmt(&out, allocator, "  \"shared_mem_kb\": {d},\n", .{p.shared_mem_kb});
    try appendFmt(&out, allocator, "  \"max_threads_per_group\": {d},\n", .{p.max_threads_per_group});

    try out.appendSlice(allocator, "  \"driver_version\": ");
    try writeJsonString(&out, allocator, p.driver_version);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"os_version\": ");
    try writeJsonString(&out, allocator, p.os_version);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"features\": ");
    try writeJsonStrArray(&out, allocator, p.features);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"tags\": ");
    try writeJsonStrArray(&out, allocator, p.tags);
    try out.appendSlice(allocator, ",\n");

    try out.appendSlice(allocator, "  \"overrides\": {");
    if (p.overrides.len > 0) {
        try out.append(allocator, '\n');
        for (p.overrides, 0..) |kv, idx| {
            try out.appendSlice(allocator, "    ");
            try writeJsonString(&out, allocator, kv.key);
            try out.appendSlice(allocator, ": ");
            try writeJsonString(&out, allocator, kv.value);
            if (idx + 1 < p.overrides.len) try out.append(allocator, ',');
            try out.append(allocator, '\n');
        }
        try out.appendSlice(allocator, "  }\n");
    } else {
        try out.appendSlice(allocator, "}\n");
    }
    try out.appendSlice(allocator, "}\n");

    return out.toOwnedSlice(allocator);
}

test "serializeYaml: quotes typed scalars, indicator starts, and control bytes via qsyaml (#503)" {
    const alloc = std.testing.allocator;
    var p: DeviceProfile = .{
        .name = "ctrl\x08\x0cname",
        .device_id = "?q",
        .chip = "-x",
        .vendor = .apple,
        .arch = .arm64,
        .os = .macos,
        .gpu_family = "true",
        .endpoints = &.{"metal"},
        .runtime_abi = "0x10",
        .driver_version = "1e3",
        .os_version = "26.2",
        .features = &.{ "26.2", "0x10", "-x" },
        .tags = &.{ "1e3", "ctrl\x08tag" },
        .overrides = &.{
            .{ .key = "-k", .value = "26.2" },
            .{ .key = "0x10", .value = "ctrl\x0cval" },
        },
    };
    const emitted = try serializeYaml(alloc, &p);
    defer alloc.free(emitted);

    // Raw control bytes must never appear unescaped in emitted YAML.
    try std.testing.expect(std.mem.indexOfScalar(u8, emitted, 0x08) == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, emitted, 0x0C) == null);

    // Parse back through qsyaml (the exact parser qpk uses for device profiles) and verify
    // every string field round-trips with identical bytes.
    var doc = try qsyaml.parse(alloc, emitted, .{});
    defer doc.deinit();
    const root_map = switch (doc.root) {
        .map => |*m| m,
        else => return error.TestUnexpectedResult,
    };
    try std.testing.expectEqualStrings("ctrl\x08\x0cname", (try root_map.getOptionalString("name", null)).?);
    try std.testing.expectEqualStrings("?q", (try root_map.getOptionalString("device_id", null)).?);
    try std.testing.expectEqualStrings("-x", (try root_map.getOptionalString("chip", null)).?);
    try std.testing.expectEqualStrings("true", (try root_map.getOptionalString("gpu_family", null)).?);
    try std.testing.expectEqualStrings("0x10", (try root_map.getOptionalString("runtime_abi", null)).?);
    try std.testing.expectEqualStrings("1e3", (try root_map.getOptionalString("driver_version", null)).?);
    try std.testing.expectEqualStrings("26.2", (try root_map.getOptionalString("os_version", null)).?);

    const feat_list = try root_map.getList("features", null);
    try std.testing.expectEqual(@as(usize, 3), feat_list.len);
    try std.testing.expectEqualStrings("26.2", try feat_list[0].asString("features[0]", null));
    try std.testing.expectEqualStrings("0x10", try feat_list[1].asString("features[1]", null));
    try std.testing.expectEqualStrings("-x", try feat_list[2].asString("features[2]", null));

    const tag_list = try root_map.getList("tags", null);
    try std.testing.expectEqual(@as(usize, 2), tag_list.len);
    try std.testing.expectEqualStrings("1e3", try tag_list[0].asString("tags[0]", null));
    try std.testing.expectEqualStrings("ctrl\x08tag", try tag_list[1].asString("tags[1]", null));

    const ov_map = try root_map.getMap("overrides", null);
    try std.testing.expectEqualStrings("26.2", (try ov_map.getOptionalString("-k", null)).?);
    try std.testing.expectEqualStrings("ctrl\x0cval", (try ov_map.getOptionalString("0x10", null)).?);

    // #530: forbidden C0 bytes (0x00, 0x01, DEL), C1, U+2028/U+2029, BOM, and invalid UTF-8
    // are refused by `serializeYaml` with `error.UnrepresentableScalar` instead of emitting unreadable YAML.
    for ([_][]const u8{ "a\x01b", "a\x00b", "a\x7fb", "a\xffb", "a\xc2\x85b", "a\xe2\x80\xa8b", "a\xef\xbb\xbfb" }) |bad| {
        var p_bad: DeviceProfile = .{ .name = bad };
        try std.testing.expectError(error.UnrepresentableScalar, serializeYaml(alloc, &p_bad));
    }

    // #532: `quickdevice` parses its own `serializeYaml` output through `qsyaml.parse` with zero drift,
    // including `\b` (0x08), `\f` (0x0C), `\t`, `\n`, `\r`, quotes, backslashes, and `\uXXXX` escapes.
    var parsed_qd = try parseProfileYaml(alloc, emitted);
    defer parsed_qd.deinit(alloc);
    try std.testing.expectEqualStrings("ctrl\x08\x0cname", parsed_qd.name);
    try std.testing.expectEqualStrings("?q", parsed_qd.device_id);
    try std.testing.expectEqualStrings("-x", parsed_qd.chip);
    try std.testing.expectEqualStrings("true", parsed_qd.gpu_family);
    try std.testing.expectEqualStrings("0x10", parsed_qd.runtime_abi);
    try std.testing.expectEqualStrings("1e3", parsed_qd.driver_version);
    try std.testing.expectEqualStrings("26.2", parsed_qd.os_version);
    try std.testing.expectEqualStrings("ctrl\x08tag", parsed_qd.tags[1]);
    try std.testing.expectEqualStrings("ctrl\x0cval", parsed_qd.overrides[1].value);

    // Re-serializing the parsed profile produces byte-identical YAML (no `\b` -> `\\b` drift).
    const emitted2 = try serializeYaml(alloc, &parsed_qd);
    defer alloc.free(emitted2);
    try std.testing.expectEqualStrings(emitted, emitted2);

    // `\uXXXX` escape in a profile file decodes identically under `quickdevice` and `qsyaml`.
    var u_prof = try parseProfileYaml(alloc, "schema_version: 1\nname: \"caf\\u00e9\\b\\f\"\n");
    defer u_prof.deinit(alloc);
    try std.testing.expectEqualStrings("caf\xc3\xa9\x08\x0c", u_prof.name);
}
