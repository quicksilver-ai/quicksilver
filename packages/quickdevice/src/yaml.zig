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

pub const InconsistentProfile = error{InconsistentProfile};

/// Overlay capacity policy errors (#306):
/// - `OverlayPageSizeMismatch`: an overlay declared a `page_size` differing from the probed host page size.
/// - `OverlayCapacityElevation`: an overlay attempted to widen `max_buffer_bytes` /
///   `recommended_working_set_bytes`, change `total_memory_bytes`, or fill a missing capacity fact.
pub const CapacityOverlayError = error{
    OverlayPageSizeMismatch,
    OverlayCapacityElevation,
};

pub const OverlayError = YamlError || UntrustedOverlayElevation || InconsistentProfile || CapacityOverlayError;

/// Size limit for complete device profile files (`parseCompleteProfile`, `quickdevice show/check --file`,
/// `qpk --device <file>`, `qs_device_load_file`).
pub const COMPLETE_PROFILE_MAX_BYTES: usize = 2 * 1024 * 1024;

/// Structured diagnostic returned by `parseCompleteProfile` and `validateCompleteProfile`
/// naming the offending key and reason (including the canonical key for retired aliases).
pub const ProfileDiagnostic = struct {
    key_buf: [128]u8 = undefined,
    key_len: usize = 0,
    reason_buf: [256]u8 = undefined,
    reason_len: usize = 0,

    pub fn key(self: *const ProfileDiagnostic) []const u8 {
        return self.key_buf[0..self.key_len];
    }

    pub fn reason(self: *const ProfileDiagnostic) []const u8 {
        return self.reason_buf[0..self.reason_len];
    }

    pub fn hasMessage(self: *const ProfileDiagnostic) bool {
        return self.reason_len > 0;
    }

    pub fn set(self: *ProfileDiagnostic, k: []const u8, r: []const u8) void {
        const kn = @min(k.len, self.key_buf.len);
        // The key comes from the file: an escaped line break must not reach the terminal.
        for (self.key_buf[0..kn], k[0..kn]) |*out, c| out.* = if (std.ascii.isControl(c)) '?' else c;
        self.key_len = kn;
        const rn = @min(r.len, self.reason_buf.len);
        @memcpy(self.reason_buf[0..rn], r[0..rn]);
        self.reason_len = rn;
    }
};

const UNSUPPORTED_SCHEMA_VERSION_MSG = std.fmt.comptimePrint(
    "unsupported schema_version; expected {d}",
    .{prof.CURRENT_SCHEMA_VERSION},
);

fn setUnsupportedSchemaVersionDiag(diag: ?*ProfileDiagnostic) void {
    setDiag(diag, "schema_version", UNSUPPORTED_SCHEMA_VERSION_MSG);
}

fn setDiag(diag: ?*ProfileDiagnostic, k: []const u8, r: []const u8) void {
    if (diag) |d| d.set(k, r);
}

const RetiredAlias = struct {
    alias: []const u8,
    guidance: []const u8,
};

const RETIRED_ALIASES = [_]RetiredAlias{
    .{ .alias = "id", .guidance = "retired alias 'id' is not allowed; use device_id" },
    .{ .alias = "model", .guidance = "retired alias 'model' is not allowed; use chip" },
    .{ .alias = "family", .guidance = "retired alias 'family' is not allowed; use gpu_family" },
    .{ .alias = "cores", .guidance = "retired alias 'cores' is not allowed; use gpu_cores" },
    .{ .alias = "memory_gb", .guidance = "retired alias 'memory_gb' is not allowed; use vram_gb" },
    .{ .alias = "vram_gib", .guidance = "retired alias 'vram_gib' is not allowed; use vram_gb" },
    .{ .alias = "memory_gib", .guidance = "retired alias 'memory_gib' is not allowed; use vram_gb" },
    .{ .alias = "total_gb", .guidance = "retired alias 'total_gb' is not allowed; use vram_gb" },
    .{ .alias = "supported_endpoints", .guidance = "retired alias 'supported_endpoints' is not allowed; use endpoints" },
    .{ .alias = "endpoint", .guidance = "retired alias 'endpoint' is not allowed; list the preferred endpoint first in endpoints" },
    .{ .alias = "default_endpoint", .guidance = "retired alias 'default_endpoint' is not allowed; list the preferred endpoint first in endpoints" },
};

fn retiredAliasGuidance(k: []const u8) ?[]const u8 {
    for (RETIRED_ALIASES) |entry| {
        if (std.mem.eql(u8, k, entry.alias)) return entry.guidance;
    }
    return null;
}

pub const ParseMode = enum {
    overlay,
    complete,
};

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
    page_size: ?u64 = null,
    total_memory_bytes: ?u64 = null,
    max_buffer_bytes: ?u64 = null,
    recommended_working_set_bytes: ?u64 = null,
    unified_memory: ?bool = null,
    memory_bandwidth_gbs: ?u32 = null,
    shared_mem_kb: ?u32 = null,
    slc_exclusive_bytes: ?u64 = null,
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
    remove_tags: []const []const u8 = &.{},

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
        prof.freeStrList(allocator, self.remove_tags);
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
    key: []const u8,
    node: *const qsyaml.Node,
    field: *[]const []const u8,
    replace: bool,
    allow_plain_null: bool,
    diag: ?*ProfileDiagnostic,
) YamlError!void {
    if (replace) {
        prof.freeStrList(allocator, field.*);
        field.* = &.{};
    }
    if (allow_plain_null and node.isNull()) return;
    switch (node.*) {
        .null_ => {},
        .scalar => {
            const s = node.asString(key, null) catch |e| {
                setDiag(diag, key, "expected a string or list of strings");
                return mapQsyamlError(e);
            };
            try appendToListField(allocator, field, s);
        },
        .list => |*l| {
            for (l.items.items) |*item| {
                const s = item.asString(key, null) catch |e| {
                    setDiag(diag, key, "list items must be strings");
                    return mapQsyamlError(e);
                };
                try appendToListField(allocator, field, s);
            }
        },
        .map => {
            setDiag(diag, key, "must be a list of strings, not a map");
            return YamlError.InvalidYaml;
        },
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
    return parseOverlayYamlWithMode(allocator, text, .overlay, null);
}

/// Single reader of device files. Every key is read by one branch, or the file is refused and `diag` names the key.
/// A new key needs a higher `CURRENT_SCHEMA_VERSION`, so that an older reader refuses the file for its version.
pub fn parseOverlayYamlWithMode(
    allocator: Allocator,
    text: []const u8,
    mode: ParseMode,
    diag: ?*ProfileDiagnostic,
) YamlError!ProfileOverlay {
    var ov: ProfileOverlay = .{};
    errdefer ov.deinit(allocator);

    const parse_limits: qsyaml.Limits = if (mode == .complete)
        .{ .max_bytes = COMPLETE_PROFILE_MAX_BYTES }
    else
        .{};

    var ydiag: qsyaml.Diagnostic = .{};
    var doc = qsyaml.parseWithDiag(allocator, text, parse_limits, &ydiag) catch |err| {
        if (err == qsyaml.Error.EmptyDocument) {
            if (mode == .overlay) return ov;
            setDiag(diag, "<document>", "empty device profile is not allowed");
            return YamlError.InvalidYaml;
        }
        setDiag(diag, ydiag.keyName() orelse "<yaml>", if (ydiag.detail.len > 0) ydiag.detail else "invalid YAML");
        return mapQsyamlError(err);
    };
    defer doc.deinit();

    const root_map = doc.asMap(null) catch |err| {
        setDiag(diag, "<root>", "device profile root must be a YAML mapping");
        return mapQsyamlError(err);
    };
    const map: *const qsyaml.Map = blk: {
        if (root_map.get("device")) |dev_node| {
            // A `device:` wrapper with sibling root keys is refused rather than silently
            // dropping either the wrapped map or its siblings.
            if (root_map.entries.count() > 1) {
                setDiag(diag, "device", "device wrapper cannot have sibling root keys");
                return YamlError.InvalidYaml;
            }
            if (mode == .complete and dev_node.isNull()) {
                setDiag(diag, "device", "empty device wrapper is not allowed");
                return YamlError.InvalidYaml;
            }
            switch (dev_node.*) {
                .map => |*m| break :blk m,
                .null_ => return ov,
                .list => {
                    setDiag(diag, "device", "device wrapper must be a mapping, not a list");
                    return YamlError.InvalidYaml;
                },
                .scalar => {
                    setDiag(diag, "device", "scalar 'device' is not allowed; use device_id");
                    return YamlError.InvalidYaml;
                },
            }
        }
        break :blk root_map;
    };

    // Read first: a file of another version is refused for its version, not for a key that is new in it.
    if (map.get("schema_version")) |val| {
        const v = val.asInt(u32, "schema_version", null) catch |e| {
            setDiag(diag, "schema_version", "schema_version must be a plain integer");
            return mapQsyamlError(e);
        };
        if (v != prof.CURRENT_SCHEMA_VERSION) {
            setUnsupportedSchemaVersionDiag(diag);
            return YamlError.InvalidValue;
        }
        ov.schema_version = v;
    }

    var it = map.entries.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const val = kv.value_ptr;

        if (std.mem.eql(u8, key, "schema_version")) {
            continue;
        } else if (std.mem.eql(u8, key, "name")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            try setOptionalStr(allocator, &ov.name, s);
        } else if (std.mem.eql(u8, key, "device_id")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            try setOptionalStr(allocator, &ov.device_id, s);
        } else if (std.mem.eql(u8, key, "chip")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            try setOptionalStr(allocator, &ov.chip, s);
        } else if (std.mem.eql(u8, key, "vendor")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            ov.vendor = Vendor.parse(s) orelse {
                setDiag(diag, key, "invalid vendor (expected apple, amd, nvidia, intel, or unknown)");
                return YamlError.InvalidValue;
            };
        } else if (std.mem.eql(u8, key, "arch")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            ov.arch = Arch.parse(s) orelse {
                setDiag(diag, key, "invalid arch (expected arm64, x86_64, or unknown)");
                return YamlError.InvalidValue;
            };
        } else if (std.mem.eql(u8, key, "os")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            ov.os = Os.parse(s) orelse {
                setDiag(diag, key, "invalid os (expected macos, linux, windows, or unknown)");
                return YamlError.InvalidValue;
            };
        } else if (std.mem.eql(u8, key, "gpu_family")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            try setOptionalStr(allocator, &ov.gpu_family, s);
        } else if (std.mem.eql(u8, key, "gpu_cores")) {
            ov.gpu_cores = val.asInt(u32, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "cpu_cores")) {
            ov.cpu_cores = val.asInt(u32, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "vram_gb")) {
            ov.vram_gb = val.asInt(u32, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "page_size")) {
            const ps = val.asInt(u64, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
            if (ps != 0 and !prof.isValidPageSize(ps)) {
                setDiag(diag, key, "page_size must be a power of two in [4096, 65536]");
                return YamlError.InvalidValue;
            }
            ov.page_size = ps;
        } else if (std.mem.eql(u8, key, "total_memory_bytes")) {
            ov.total_memory_bytes = val.asInt(u64, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "max_buffer_bytes")) {
            ov.max_buffer_bytes = val.asInt(u64, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "recommended_working_set_bytes")) {
            ov.recommended_working_set_bytes = val.asInt(u64, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "unified_memory")) {
            ov.unified_memory = val.asBool(key, null) catch |e| {
                setDiag(diag, key, "must be a boolean");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "memory_bandwidth_gbs")) {
            ov.memory_bandwidth_gbs = val.asInt(u32, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "shared_mem_kb")) {
            ov.shared_mem_kb = val.asInt(u32, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "slc_exclusive_bytes")) {
            ov.slc_exclusive_bytes = val.asInt(u64, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "max_threads_per_group")) {
            ov.max_threads_per_group = val.asInt(u32, key, null) catch |e| {
                setDiag(diag, key, "must be a plain non-negative integer");
                return mapQsyamlError(e);
            };
        } else if (std.mem.eql(u8, key, "runtime_abi")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            try setOptionalStr(allocator, &ov.runtime_abi, s);
        } else if (std.mem.eql(u8, key, "driver_version")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            try setOptionalStr(allocator, &ov.driver_version, s);
        } else if (std.mem.eql(u8, key, "os_version")) {
            const s = val.asString(key, null) catch |e| {
                setDiag(diag, key, "must be a string");
                return mapQsyamlError(e);
            };
            try setOptionalStr(allocator, &ov.os_version, s);
        } else if (std.mem.eql(u8, key, "endpoints")) {
            ov.endpoints_set = true;
            try parseListFieldNode(allocator, key, val, &ov.endpoints, true, mode == .complete, diag);
        } else if (std.mem.eql(u8, key, "add_endpoints")) {
            if (mode == .complete) {
                setDiag(diag, key, "overlay key is not allowed in a complete device profile");
                return YamlError.InvalidValue;
            }
            try parseListFieldNode(allocator, key, val, &ov.add_endpoints, false, false, diag);
        } else if (std.mem.eql(u8, key, "remove_endpoints")) {
            if (mode == .complete) {
                setDiag(diag, key, "overlay key is not allowed in a complete device profile");
                return YamlError.InvalidValue;
            }
            try parseListFieldNode(allocator, key, val, &ov.remove_endpoints, false, false, diag);
        } else if (std.mem.eql(u8, key, "features")) {
            ov.features_set = true;
            try parseListFieldNode(allocator, key, val, &ov.features, true, mode == .complete, diag);
        } else if (std.mem.eql(u8, key, "add_features")) {
            if (mode == .complete) {
                setDiag(diag, key, "overlay key is not allowed in a complete device profile");
                return YamlError.InvalidValue;
            }
            try parseListFieldNode(allocator, key, val, &ov.add_features, false, false, diag);
        } else if (std.mem.eql(u8, key, "remove_features")) {
            if (mode == .complete) {
                setDiag(diag, key, "overlay key is not allowed in a complete device profile");
                return YamlError.InvalidValue;
            }
            try parseListFieldNode(allocator, key, val, &ov.remove_features, false, false, diag);
        } else if (std.mem.eql(u8, key, "tags")) {
            ov.tags_set = true;
            try parseListFieldNode(allocator, key, val, &ov.tags, true, mode == .complete, diag);
        } else if (std.mem.eql(u8, key, "add_tags")) {
            if (mode == .complete) {
                setDiag(diag, key, "overlay key is not allowed in a complete device profile");
                return YamlError.InvalidValue;
            }
            try parseListFieldNode(allocator, key, val, &ov.add_tags, false, false, diag);
        } else if (std.mem.eql(u8, key, "remove_tags")) {
            if (mode == .complete) {
                setDiag(diag, key, "overlay key is not allowed in a complete device profile");
                return YamlError.InvalidValue;
            }
            try parseListFieldNode(allocator, key, val, &ov.remove_tags, false, false, diag);
        } else if (std.mem.eql(u8, key, "overrides")) {
            ov.overrides_set = true;
            if (val.* == .null_ or (mode == .complete and val.isNull())) {
                // empty overrides map (plain `null`/`~` permitted in complete profile mode only)
            } else switch (val.*) {
                .null_ => unreachable,
                .map => |*om| {
                    var oit = om.entries.iterator();
                    while (oit.next()) |okv| {
                        const v_str = overrideValueToStringAlloc(allocator, okv.value_ptr) catch |e| {
                            setDiag(diag, okv.key_ptr.*, "override value must be a string, integer, or boolean scalar");
                            return e;
                        };
                        defer allocator.free(v_str);
                        try appendKvField(allocator, &ov.overrides, okv.key_ptr.*, v_str);
                    }
                },
                else => {
                    setDiag(diag, key, "overrides must be a mapping or null");
                    return YamlError.InvalidYaml;
                },
            }
        } else if (std.mem.eql(u8, key, "capabilities")) {
            setDiag(diag, key, "capabilities is not a profile key; use features");
            return YamlError.InvalidValue;
        } else if (retiredAliasGuidance(key)) |guidance| {
            setDiag(diag, key, guidance);
            return YamlError.InvalidValue;
        } else switch (val.*) {
            .map, .list => {
                setDiag(diag, key, "unsupported map or list section; use flat top-level fields");
                return YamlError.InvalidYaml;
            },
            .scalar, .null_ => {
                setDiag(diag, key, "unknown key");
                return YamlError.InvalidValue;
            },
        }
    }

    // Invariant 4: unset scalar values in YAML read back as absent (`null`), and empty
    // lists / empty `overrides: {}` read back as absent so old-format files never clobber
    // probed baselines when used as overlays.
    inline for (std.enums.values(prof.ScalarField)) |f| {
        const slot = &@field(ov, @tagName(f));
        if (slot.*) |val| {
            if (prof.isUnset(f, val)) {
                if (prof.ScalarFieldType(f) == []const u8) {
                    prof.freeStr(allocator, val);
                }
                slot.* = null;
            }
        }
    }
    if (ov.endpoints_set and ov.endpoints.len == 0) ov.endpoints_set = false;
    if (ov.features_set and ov.features.len == 0) ov.features_set = false;
    if (ov.tags_set and ov.tags.len == 0) ov.tags_set = false;
    if (ov.overrides_set and ov.overrides.len == 0) ov.overrides_set = false;

    return ov;
}

/// Validates a complete `DeviceProfile` under S1 rules (#620):
/// - `schema_version` must equal `CURRENT_SCHEMA_VERSION`
/// - every endpoint must satisfy `profile.isSafeEndpointName` and must not be `default` or `unknown`
/// - every override key must satisfy `profile.isSafeCIdent` and value `profile.isSafeEnvVal`
pub fn validateCompleteProfile(p: *const DeviceProfile, diag: ?*ProfileDiagnostic) YamlError!void {
    if (p.schema_version != prof.CURRENT_SCHEMA_VERSION) {
        setUnsupportedSchemaVersionDiag(diag);
        return YamlError.InvalidValue;
    }
    for (p.endpoints) |ep| {
        if (!prof.isSafeEndpointName(ep) or
            std.ascii.eqlIgnoreCase(ep, "default") or
            std.ascii.eqlIgnoreCase(ep, "unknown"))
        {
            setDiag(diag, "endpoints", "invalid endpoint name (must be lowercase [a-z0-9_-], no leading '-', and not 'default' or 'unknown')");
            return YamlError.InvalidValue;
        }
    }
    for (p.overrides) |kv| {
        if (!prof.isSafeCIdent(kv.key)) {
            setDiag(diag, kv.key, "invalid override key (must be a C identifier [A-Za-z_][A-Za-z0-9_]*)");
            return YamlError.InvalidValue;
        }
        if (!prof.isSafeEnvVal(kv.value)) {
            setDiag(diag, kv.key, "invalid override value (contains NUL, CR, or LF)");
            return YamlError.InvalidValue;
        }
    }
}

/// Single owner for reading complete device profiles (#620, #866, S1).
/// Called by `quickdevice show/check/declare --file`, `qpk --device <file>`,
/// `qs_device_load_yaml`, and `qs_device_load_file`.
pub fn parseCompleteProfile(
    allocator: Allocator,
    text: []const u8,
    diag: ?*ProfileDiagnostic,
) OverlayError!DeviceProfile {
    var ov = try parseOverlayYamlWithMode(allocator, text, .complete, diag);
    defer ov.deinit(allocator);
    const empty_base: DeviceProfile = .{ .standalone = true };
    var p = try mergeDeclared(allocator, &empty_base, &ov);
    errdefer p.deinit(allocator);
    try validateCompleteProfile(&p, diag);
    return p;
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
/// narrow the probed profile (`remove_features`, `remove_endpoints`, a replacement list whose
/// every entry is already probed, or strictly narrowing `max_buffer_bytes` /
/// `recommended_working_set_bytes`) and set non-capability display fields such as `name`.
fn projectOverlayElevates(probed: *const DeviceProfile, ov: *const ProfileOverlay) bool {
    inline for (std.enums.values(prof.ScalarField)) |f| {
        if (f != .name) {
            if (@field(ov, @tagName(f))) |v| {
                if (comptime prof.isNarrowOnlyCapacityField(f)) {
                    if (!probed.present(f) or v > probed.getField(f)) return true;
                } else {
                    return true;
                }
            }
        }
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
    inline for (std.enums.values(prof.ScalarField)) |f| {
        if (@field(declared, @tagName(f))) |v| {
            if (comptime prof.isNeverOverriddenCapacityField(f)) {
                if (f == .page_size and !prof.isValidPageSize(v)) return YamlError.InvalidValue;
                if (probed.standalone) {
                    try merged.setField(allocator, f, v, source);
                } else if (!probed.present(f)) {
                    return error.OverlayCapacityElevation;
                } else if (v != probed.getField(f)) {
                    return if (f == .page_size) error.OverlayPageSizeMismatch else error.OverlayCapacityElevation;
                }
            } else if (comptime prof.isNarrowOnlyCapacityField(f)) {
                if (probed.standalone) {
                    try merged.setField(allocator, f, v, source);
                } else if (!probed.present(f) or v > probed.getField(f)) {
                    return error.OverlayCapacityElevation;
                } else if (v < probed.getField(f)) {
                    // Narrowed field keeps its probe origin; narrowing source is recorded in `narrowed_by` (#306).
                    switch (f) {
                        .max_buffer_bytes => {
                            merged.max_buffer_bytes = v;
                            merged.narrowed_by.max_buffer_bytes = source;
                        },
                        .recommended_working_set_bytes => {
                            merged.recommended_working_set_bytes = v;
                            merged.narrowed_by.recommended_working_set_bytes = source;
                        },
                        else => unreachable,
                    }
                }
            } else if (f == .vram_gb and !probed.standalone and probed.present(.total_memory_bytes)) {
                const expected_gb = prof.bytesToMemoryGb(probed.total_memory_bytes);
                if (v != expected_gb) return error.OverlayCapacityElevation;
                if (!merged.present(.vram_gb)) try merged.setField(allocator, .vram_gb, v, .derived);
            } else {
                try merged.setField(allocator, f, v, source);
            }
        }
    }

    if (declared.endpoints_set) {
        try merged.replaceEndpoints(allocator, &.{});
        for (declared.endpoints) |ep| try merged.addEndpoint(allocator, ep);
    }
    for (declared.add_endpoints) |ep| try merged.addEndpoint(allocator, ep);
    for (declared.remove_endpoints) |ep| try merged.removeEndpoint(allocator, ep);

    if (declared.features_set) {
        try merged.replaceFeatures(allocator, &.{});
        for (declared.features) |f| {
            if (prof.isAttestedFeature(f)) {
                if (probed.featureOrigin(f)) |orig| {
                    if (orig.isProbed()) {
                        try merged.addFeatureWithOrigin(allocator, f, orig);
                        continue;
                    }
                }
                // Overlays onto a probed profile may remove an attested feature, never add one (#826).
                // Standalone declared profiles (`source == .declared` on an empty baseline) retain the
                // token with `.declared` origin for YAML round-trips; `devmatch.accepts` still refuses
                // attested features without `.host`/`.metal` origin.
                if (source != .declared) continue;
            }
            try merged.addFeatureWithOrigin(allocator, f, source);
        }
    }
    for (declared.add_features) |f| {
        if (prof.isAttestedFeature(f) and !probed.hasProbedFeature(f) and source != .declared) continue;
        try merged.addFeatureWithOrigin(allocator, f, source);
    }
    for (declared.remove_features) |f| try merged.removeFeature(allocator, f);

    if (declared.tags_set) {
        try merged.replaceTags(allocator, &.{});
        for (declared.tags) |t| try merged.addTag(allocator, t);
    }
    for (declared.add_tags) |t| try merged.addTag(allocator, t);
    for (declared.remove_tags) |t| try merged.removeTag(allocator, t);

    for (declared.overrides) |kv| {
        try merged.setOverride(allocator, kv.key, kv.value);
    }

    // A project overlay may set a display name but may never derive a device identity from it.
    if (source != .project) {
        if (merged.present(.name) or merged.present(.device_id) or merged.present(.chip)) {
            try merged.normalizeIdentity(allocator);
        }
    }
    try merged.checkPresence();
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

/// Single-owner F7 merge: overlays a parsed declared `DeviceProfile` (`--device <file>` or
/// catalog `--device <id>`) onto `probed` through `mergeFrom` + `ScalarField` (#826).
/// - An explicitly empty/unknown declared fixture (all scalar fields unset and all lists empty,
///   e.g. `fixtures/unknown.yaml`) returns a clone of `declared` without inheriting live GPU facts.
/// - Same-platform declarations merge via `mergeFrom` while clearing host `os`/`arch` so
///   undeclared target OS/architecture values stay `.unknown` (`.missing`) and live
///   `.host`/`.metal` attested feature origins are preserved in one single place.
/// - Cross-vendor / cross-OS declarations start from an empty standalone profile so host
///   OS/arch/CPU facts never leak onto a declared remote device.
pub fn mergeDeclaredProfile(
    allocator: Allocator,
    probed: *const DeviceProfile,
    declared: *const DeviceProfile,
) OverlayError!DeviceProfile {
    var ov: ProfileOverlay = .{ .schema_version = declared.schema_version };
    var any_set = false;
    var declared_sets_identity = false;

    inline for (std.enums.values(prof.ScalarField)) |f| {
        const orig = declared.getOrigin(f);
        const val = declared.getField(f);
        const is_set = (orig != .missing) or (@TypeOf(val) != bool and !prof.isUnset(f, val));
        if (is_set) {
            if (comptime prof.isIdentityField(f)) declared_sets_identity = true;
            switch (f) {
                .runtime_abi => ov.runtime_abi = val,
                .name => ov.name = val,
                .device_id => ov.device_id = val,
                .chip => ov.chip = val,
                .vendor => ov.vendor = val,
                .arch => ov.arch = val,
                .os => ov.os = val,
                .gpu_family => ov.gpu_family = val,
                .gpu_cores => ov.gpu_cores = val,
                .cpu_cores => ov.cpu_cores = val,
                .vram_gb => ov.vram_gb = val,
                .page_size => ov.page_size = val,
                .total_memory_bytes => ov.total_memory_bytes = val,
                .max_buffer_bytes => ov.max_buffer_bytes = val,
                .recommended_working_set_bytes => ov.recommended_working_set_bytes = val,
                .unified_memory => ov.unified_memory = val,
                .memory_bandwidth_gbs => ov.memory_bandwidth_gbs = val,
                .shared_mem_kb => ov.shared_mem_kb = val,
                .slc_exclusive_bytes => ov.slc_exclusive_bytes = val,
                .max_threads_per_group => ov.max_threads_per_group = val,
                .driver_version => ov.driver_version = val,
                .os_version => ov.os_version = val,
            }
            any_set = true;
        }
    }

    if (declared.endpoints.len > 0) {
        ov.endpoints = declared.endpoints;
        ov.endpoints_set = true;
        any_set = true;
    }
    if (declared.features.len > 0) {
        ov.features = declared.features;
        ov.features_set = true;
        any_set = true;
    }
    if (declared.tags.len > 0) {
        ov.tags = declared.tags;
        ov.tags_set = true;
        any_set = true;
    }
    if (declared.overrides.len > 0) {
        ov.overrides = declared.overrides;
        any_set = true;
    }

    if (!any_set) {
        return declared.clone(allocator);
    }

    const same_vendor = (declared.vendor == .unknown) or (probed.vendor != .unknown and declared.vendor == probed.vendor);
    const same_os = (declared.os == .unknown) or (probed.os != .unknown and declared.os == probed.os);
    const same_hw_platform = same_vendor and same_os;

    if (same_hw_platform) {
        var base = try probed.clone(allocator);
        defer base.deinit(allocator);
        if (declared_sets_identity) {
            // Identity fields (classified by `prof.isIdentityField`) travel as one group: if the
            // declared file sets any of them, drop all probed identity fields before applying the
            // overlay so live and declared identities never mix.
            if (declared.standalone) base.standalone = true;
            inline for (std.enums.values(prof.ScalarField)) |idf| {
                if (comptime prof.isIdentityField(idf)) {
                    try base.setField(allocator, idf, prof.canonicalUnset(idf), .missing);
                }
            }
        }
        // A declared device never inherits the host's os or arch.
        try base.setField(allocator, .os, prof.canonicalUnset(.os), .missing);
        try base.setField(allocator, .arch, prof.canonicalUnset(.arch), .missing);
        return mergeFrom(allocator, &base, &ov, .declared);
    }

    // Cross-vendor / cross-OS declaration: never copy host os/arch or host OS/CPU facts.
    var host_base: DeviceProfile = .{
        .schema_version = probed.schema_version,
        .standalone = true,
    };
    defer host_base.deinit(allocator);
    return mergeFrom(allocator, &host_base, &ov, .declared);
}

// ── YAML Emitter (delegates all scalar quoting to `qsyaml.writeScalar`) ─────

fn writeYamlListField(
    w: *std.Io.Writer,
    key: []const u8,
    items: []const []const u8,
) !void {
    try w.writeAll(key);
    try w.writeAll(":\n");
    for (items) |it| {
        try w.writeAll("  - ");
        try qsyaml.writeScalar(w, it);
        try w.writeByte('\n');
    }
}

/// Deterministic complete device profile YAML serializer using the single repo-wide scalar
/// quoting rule (`qsyaml.writeScalar`) and the single `Provenance` presence table.
pub fn serializeYaml(allocator: Allocator, p: *const DeviceProfile) ![]u8 {
    try p.checkPresence();

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.print("schema_version: {d}\n", .{p.schema_version});

    inline for (std.enums.values(prof.ScalarField)) |f| {
        if (p.present(f)) {
            const fname = @tagName(f);
            const val = p.getField(f);
            const T = prof.ScalarFieldType(f);
            switch (T) {
                []const u8 => {
                    try w.writeAll(fname);
                    try w.writeAll(": ");
                    try qsyaml.writeScalar(w, val);
                    try w.writeByte('\n');
                },
                Vendor, Arch, Os => try w.print("{s}: {s}\n", .{ fname, val.asString() }),
                u32, u64 => try w.print("{s}: {d}\n", .{ fname, val }),
                bool => try w.print("{s}: {s}\n", .{ fname, if (val) "true" else "false" }),
                else => @compileError("unsupported DeviceProfile scalar field type for " ++ fname),
            }
        }
    }

    if (p.endpoints.len > 0) try writeYamlListField(w, "endpoints", p.endpoints);
    if (p.features.len > 0) try writeYamlListField(w, "features", p.features);
    if (p.tags.len > 0) try writeYamlListField(w, "tags", p.tags);

    if (p.overrides.len > 0) {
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

/// Renders a narrowing project-local overlay template accepted by `probeHost` (`.project` slot,
/// #366 / #687). Emits `name` only when present and never sets identity or hardware capacity keys.
pub fn serializeProjectOverlayTemplate(allocator: Allocator, p: *const DeviceProfile) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("# Project-local quickdevice overlay (narrowing only).\n");
    try w.writeAll("# Identity and hardware capacities come from the live probe.\n");
    try w.print("schema_version: {d}\n", .{prof.CURRENT_SCHEMA_VERSION});
    if (p.present(.name) and !prof.isUnsetString(p.name)) {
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
    try out.appendSlice(allocator, "}},\n");
    try appendFmt(&out, allocator, "  \"schema_version\": {d},\n", .{p.schema_version});

    inline for (std.enums.values(prof.ScalarField)) |f| {
        const fname = @tagName(f);
        const val = p.getField(f);
        const T = prof.ScalarFieldType(f);
        try appendFmt(&out, allocator, "  \"{s}\": ", .{fname});
        switch (T) {
            []const u8 => try writeJsonString(&out, allocator, val),
            Vendor, Arch, Os => try writeJsonString(&out, allocator, val.asString()),
            u32, u64 => try appendFmt(&out, allocator, "{d}", .{val}),
            bool => try out.appendSlice(allocator, if (!p.present(f)) "null" else if (val) "true" else "false"),
            else => @compileError("unsupported DeviceProfile scalar field type for " ++ fname),
        }
        try out.appendSlice(allocator, ",\n");
    }

    try out.appendSlice(allocator, "  \"endpoints\": ");
    try writeJsonStrArray(&out, allocator, p.endpoints);
    try out.appendSlice(allocator, ",\n");
    try appendFmt(&out, allocator, "  \"standalone\": {s},\n", .{if (p.standalone) "true" else "false"});
    try appendFmt(&out, allocator, "  \"narrowed_by\": {{\"max_buffer_bytes\":\"{s}\",\"recommended_working_set_bytes\":\"{s}\"}},\n", .{
        @tagName(p.narrowed_by.max_buffer_bytes),
        @tagName(p.narrowed_by.recommended_working_set_bytes),
    });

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
    var p = try prof.testProfile(alloc, .{
        .name = "ctrl\x08\x0cname",
        .device_id = "?q",
        .chip = "-x",
        .vendor = Vendor.apple,
        .arch = Arch.arm64,
        .os = Os.macos,
        .gpu_family = "true",
        .endpoints = &[_][]const u8{"metal"},
        .runtime_abi = "0x10",
        .driver_version = "1e3",
        .os_version = "26.2",
        .features = &[_][]const u8{ "26.2", "0x10", "-x" },
        .tags = &[_][]const u8{ "1e3", "ctrl\x08tag" },
        .overrides = &[_]KeyValue{
            .{ .key = "-k", .value = "26.2" },
            .{ .key = "0x10", .value = "ctrl\x0cval" },
        },
    }, .declared);
    defer p.deinit(alloc);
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
        var p_bad = try prof.testProfile(alloc, .{ .name = bad }, .declared);
        defer p_bad.deinit(alloc);
        try std.testing.expectError(error.UnrepresentableScalar, serializeYaml(alloc, &p_bad));
    }

    // #532: `quickdevice` parses its own `serializeYaml` output through `qsyaml.parse` with zero drift,
    // including `\b` (0x08), `\f` (0x0C), `\t`, `\n`, `\r`, quotes, backslashes, and `\uXXXX` escapes.
    // (Uses overlay parser here because this quoting test intentionally uses non-C-ident override keys `-k` / `0x10`.)
    var ov_qd = try parseOverlayYaml(alloc, emitted);
    defer ov_qd.deinit(alloc);
    const empty_base: DeviceProfile = .{ .standalone = true };
    var parsed_qd = try mergeDeclared(alloc, &empty_base, &ov_qd);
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
    var u_prof = try parseCompleteProfile(alloc, "schema_version: 1\nname: \"caf\\u00e9\\b\\f\"\n", null);
    defer u_prof.deinit(alloc);
    try std.testing.expectEqualStrings("caf\xc3\xa9\x08\x0c", u_prof.name);
}

test "#620 (Test 1): serializeYaml -> parseCompleteProfile round-trip preserves every field" {
    const alloc = std.testing.allocator;
    var cases = [_]DeviceProfile{
        try prof.testProfile(alloc, .{
            .schema_version = @as(u32, 1),
            .name = "Apple M5 Ultra (80c)",
            .device_id = "apple-m5-ultra-80c",
            .chip = "Apple M5 Ultra",
            .vendor = Vendor.apple,
            .arch = Arch.arm64,
            .os = Os.macos,
            .gpu_family = "apple10",
            .endpoints = &[_][]const u8{ "metal", "cpu" },
            .gpu_cores = @as(u32, 80),
            .cpu_cores = @as(u32, 32),
            .vram_gb = @as(u32, 512),
            .unified_memory = true,
            .memory_bandwidth_gbs = @as(u32, 819),
            .shared_mem_kb = @as(u32, 32),
            .max_threads_per_group = @as(u32, 1024),
            .runtime_abi = "qs-1",
            .driver_version = "Metal 4.0",
            .os_version = "26.2",
            .features = &[_][]const u8{ "metal4", "nax_int8", "nax_bf16" },
            .tags = &[_][]const u8{ "qualification-host", "m5-ultra" },
            .overrides = &[_]KeyValue{
                .{ .key = "TILE_SIZE", .value = "128" },
                .{ .key = "QS_MODE", .value = "strict" },
            },
        }, .declared),
        try prof.testProfile(alloc, .{
            .schema_version = @as(u32, 1),
            .name = "unknown",
            .device_id = "unknown",
            .chip = "unknown",
            .vendor = Vendor.unknown,
            .arch = Arch.unknown,
            .os = Os.unknown,
            .gpu_family = "unknown",
            .gpu_cores = @as(u32, 0),
            .cpu_cores = @as(u32, 0),
            .vram_gb = @as(u32, 0),
            .memory_bandwidth_gbs = @as(u32, 0),
            .shared_mem_kb = @as(u32, 0),
            .max_threads_per_group = @as(u32, 0),
            .runtime_abi = "",
            .driver_version = "",
            .os_version = "",
        }, .declared),
        try prof.testProfile(alloc, .{
            .schema_version = @as(u32, 1),
            .name = "AMD Strix Halo",
            .device_id = "amd-strix-halo",
            .chip = "Radeon 8060S",
            .vendor = Vendor.amd,
            .arch = Arch.x86_64,
            .os = Os.linux,
            .gpu_family = "gfx1151",
            .endpoints = &[_][]const u8{ "rdna4-gfx1201", "hip", "cpu" },
            .gpu_cores = @as(u32, 40),
            .cpu_cores = @as(u32, 16),
            .vram_gb = @as(u32, 128),
            .unified_memory = true,
            .memory_bandwidth_gbs = @as(u32, 256),
            .shared_mem_kb = @as(u32, 64),
            .max_threads_per_group = @as(u32, 1024),
            .runtime_abi = "qs-1",
            .driver_version = "ROCm 6.10",
            .os_version = "6.14",
            .features = &[_][]const u8{ "wmma", "bf16" },
            .tags = &[_][]const u8{"halo"},
            .overrides = &[_]KeyValue{
                .{ .key = "ROCM_PATH", .value = "/opt/rocm" },
            },
        }, .declared),
    };
    defer for (&cases) |*c| c.deinit(alloc);

    for (&cases) |*orig| {
        const yaml_out = try serializeYaml(alloc, orig);
        defer alloc.free(yaml_out);
        var diag: ProfileDiagnostic = .{};
        var parsed = try parseCompleteProfile(alloc, yaml_out, &diag);
        defer parsed.deinit(alloc);

        try std.testing.expectEqual(orig.schema_version, parsed.schema_version);
        try std.testing.expectEqualStrings(orig.name, parsed.name);
        try std.testing.expectEqualStrings(orig.device_id, parsed.device_id);
        try std.testing.expectEqualStrings(orig.chip, parsed.chip);
        try std.testing.expectEqual(orig.vendor, parsed.vendor);
        try std.testing.expectEqual(orig.arch, parsed.arch);
        try std.testing.expectEqual(orig.os, parsed.os);
        try std.testing.expectEqualStrings(orig.gpu_family, parsed.gpu_family);
        try std.testing.expectEqual(orig.gpu_cores, parsed.gpu_cores);
        try std.testing.expectEqual(orig.cpu_cores, parsed.cpu_cores);
        try std.testing.expectEqual(orig.vram_gb, parsed.vram_gb);
        try std.testing.expectEqual(orig.unified_memory, parsed.unified_memory);
        try std.testing.expectEqual(orig.memory_bandwidth_gbs, parsed.memory_bandwidth_gbs);
        try std.testing.expectEqual(orig.shared_mem_kb, parsed.shared_mem_kb);
        try std.testing.expectEqual(orig.max_threads_per_group, parsed.max_threads_per_group);
        try std.testing.expectEqualStrings(orig.runtime_abi, parsed.runtime_abi);
        try std.testing.expectEqualStrings(orig.driver_version, parsed.driver_version);
        try std.testing.expectEqualStrings(orig.os_version, parsed.os_version);
        try std.testing.expectEqual(orig.endpoints.len, parsed.endpoints.len);
        for (orig.endpoints, parsed.endpoints) |e1, e2| try std.testing.expectEqualStrings(e1, e2);
        try std.testing.expectEqual(orig.features.len, parsed.features.len);
        for (orig.features, parsed.features) |f1, f2| try std.testing.expectEqualStrings(f1, f2);
        try std.testing.expectEqual(orig.tags.len, parsed.tags.len);
        for (orig.tags, parsed.tags) |t1, t2| try std.testing.expectEqualStrings(t1, t2);
        try std.testing.expectEqual(orig.overrides.len, parsed.overrides.len);
        for (orig.overrides, parsed.overrides) |o1, o2| {
            try std.testing.expectEqualStrings(o1.key, o2.key);
            try std.testing.expectEqualStrings(o1.value, o2.value);
        }
    }
}

test "#2021: both modes read every known key and refuse every other key by name" {
    const alloc = std.testing.allocator;
    const modes = [_]ParseMode{ .overlay, .complete };

    inline for (@typeInfo(ProfileOverlay).@"struct".field_names) |known| {
        if (comptime std.mem.endsWith(u8, known, "_set")) continue;
        for (modes) |mode| {
            var known_diag: ProfileDiagnostic = .{};
            if (parseOverlayYamlWithMode(alloc, known ++ ": 1\n", mode, &known_diag)) |parsed| {
                var ov = parsed;
                ov.deinit(alloc);
            } else |_| try std.testing.expect(!std.mem.eql(u8, known_diag.reason(), "unknown key"));

            for (0..known.len) |i| {
                const typo = try std.mem.concat(alloc, u8, &.{ known[0..i], known[i + 1 ..] });
                defer alloc.free(typo);
                const doc_txt = try std.fmt.allocPrint(alloc, "{s}: 1\n", .{typo});
                defer alloc.free(doc_txt);
                var diag: ProfileDiagnostic = .{};
                try std.testing.expectError(YamlError.InvalidValue, parseOverlayYamlWithMode(alloc, doc_txt, mode, &diag));
                try std.testing.expectEqualStrings(typo, diag.key());
            }
        }
    }

    for (modes) |mode| {
        for (RETIRED_ALIASES) |entry| {
            const doc_txt = try std.fmt.allocPrint(alloc, "{s}: 1\n", .{entry.alias});
            defer alloc.free(doc_txt);
            var diag: ProfileDiagnostic = .{};
            try std.testing.expectError(YamlError.InvalidValue, parseOverlayYamlWithMode(alloc, doc_txt, mode, &diag));
            try std.testing.expectEqualStrings(entry.alias, diag.key());
            try std.testing.expectEqualStrings(entry.guidance, diag.reason());
        }

        for ([_][]const u8{ "", " ~", " null", " 68719476736" }) |value| {
            const doc_txt = try std.fmt.allocPrint(alloc, "recommended_working_set_byte:{s}\n", .{value});
            defer alloc.free(doc_txt);
            var diag: ProfileDiagnostic = .{};
            try std.testing.expectError(YamlError.InvalidValue, parseOverlayYamlWithMode(alloc, doc_txt, mode, &diag));
            try std.testing.expectEqualStrings("recommended_working_set_byte", diag.key());
        }

        var control_diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidValue, parseOverlayYamlWithMode(alloc, "\"a\\rb\": 1\n", mode, &control_diag));
        try std.testing.expectEqualStrings("a?b", control_diag.key());

        var device_diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidYaml, parseOverlayYamlWithMode(alloc, "device: apple-m5\n", mode, &device_diag));
        try std.testing.expectEqualStrings("device", device_diag.key());

        // A file from a newer quickdevice is refused for its version, not for a key that is new in it.
        var version_diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidValue, parseOverlayYamlWithMode(alloc, "key_of_v2: 1\nschema_version: 2\n", mode, &version_diag));
        try std.testing.expectEqualStrings("schema_version", version_diag.key());
        try std.testing.expectEqualStrings(UNSUPPORTED_SCHEMA_VERSION_MSG, version_diag.reason());
    }
}

test "#2021: a written profile with every field set is read back in both modes" {
    const alloc = std.testing.allocator;
    var p: DeviceProfile = .{ .standalone = true, .source = .declared };
    defer p.deinit(alloc);
    inline for (std.enums.values(prof.ScalarField)) |f| {
        const value: prof.ScalarFieldType(f) = switch (prof.ScalarFieldType(f)) {
            []const u8 => "x",
            Vendor => .apple,
            Arch => .arm64,
            Os => .macos,
            bool => true,
            else => if (f == .page_size) 16384 else 7,
        };
        try p.setField(alloc, f, value, .declared);
    }
    try p.addEndpoint(alloc, "metal");
    try p.addFeature(alloc, "bf16");
    try p.addTag(alloc, "t1");
    try p.setOverride(alloc, "KEY", "v");

    const written = try serializeYaml(alloc, &p);
    defer alloc.free(written);
    inline for (std.enums.values(prof.ScalarField)) |f| {
        try std.testing.expect(std.mem.indexOf(u8, written, "\n" ++ @tagName(f) ++ ": ") != null);
    }

    var ov = try parseOverlayYaml(alloc, written);
    defer ov.deinit(alloc);
    var read_back = try parseCompleteProfile(alloc, written, null);
    defer read_back.deinit(alloc);
    const rewritten = try serializeYaml(alloc, &read_back);
    defer alloc.free(rewritten);
    try std.testing.expectEqualStrings(written, rewritten);
}

test "#620 (Test 3 & Test 4): overlay remove_tags works and complete mode refuses overlays, aliases, and invalid shapes with diagnostics" {
    const alloc = std.testing.allocator;

    // Test 4a: overlay mode applies add_* and remove_* including remove_tags.
    var base: DeviceProfile = .{};
    defer base.deinit(alloc);
    try base.addEndpoint(alloc, "metal");
    try base.addEndpoint(alloc, "cpu");
    try base.addFeature(alloc, "metal4");
    try base.addTag(alloc, "keep");
    try base.addTag(alloc, "drop_me");

    var merged = try mergeDeclaredYaml(alloc, &base,
        \\add_endpoints: [cuda]
        \\remove_endpoints: [cpu]
        \\add_features: [nax_int8]
        \\remove_features: [metal4]
        \\add_tags: [added]
        \\remove_tags: [drop_me]
        \\
    );
    defer merged.deinit(alloc);
    try std.testing.expect(merged.hasEndpoint("metal"));
    try std.testing.expect(merged.hasEndpoint("cuda"));
    try std.testing.expect(!merged.hasEndpoint("cpu"));
    try std.testing.expect(merged.hasFeature("nax_int8"));
    try std.testing.expect(!merged.hasFeature("metal4"));
    try std.testing.expect(merged.hasTag("keep"));
    try std.testing.expect(merged.hasTag("added"));
    try std.testing.expect(!merged.hasTag("drop_me"));

    // Test 4b: complete mode refuses every overlay key and names it in diag.
    for ([_][]const u8{
        "add_endpoints: [metal]\n",
        "remove_endpoints: [metal]\n",
        "add_features: [metal4]\n",
        "remove_features: [metal4]\n",
        "add_tags: [t1]\n",
        "remove_tags: [t1]\n",
    }) |doc_txt| {
        var diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidValue, parseCompleteProfile(alloc, doc_txt, &diag));
        try std.testing.expect(diag.key().len > 0);
        try std.testing.expect(std.mem.startsWith(u8, doc_txt, diag.key()));
    }

    // Test 3: retired aliases name both the alias and the canonical key.
    for (RETIRED_ALIASES) |entry| {
        const doc_txt = try std.fmt.allocPrint(alloc, "{s}: 1\n", .{entry.alias});
        defer alloc.free(doc_txt);
        var diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidValue, parseCompleteProfile(alloc, doc_txt, &diag));
        try std.testing.expectEqualStrings(entry.alias, diag.key());
        try std.testing.expectEqualStrings(entry.guidance, diag.reason());
    }

    // Empty file, scalar device, and invalid endpoint/override refused with diagnostics.
    {
        var diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidYaml, parseCompleteProfile(alloc, "# empty\n", &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.reason(), "empty") != null);
    }
    {
        var diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidValue, parseCompleteProfile(alloc, "endpoints: [default]\n", &diag));
        try std.testing.expectEqualStrings("endpoints", diag.key());
    }
    {
        var diag: ProfileDiagnostic = .{};
        try std.testing.expectError(YamlError.InvalidValue, parseCompleteProfile(alloc, "endpoints: [metal]\noverrides:\n  BAD-KEY: \"1\"\n", &diag));
        try std.testing.expectEqualStrings("BAD-KEY", diag.key());
    }
}
