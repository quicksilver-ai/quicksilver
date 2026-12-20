//! Pure `std`-only parsers for versioned pack manifests:
//! - per-tensor override manifests (`{ "version": N, "tensors": { "<name>": { ... } } }`
//!   or a bare `{ "<name>": { ... } }` map), and
//! - `ple_ngram_table.json` external n-gram table descriptors.
//!
//! Unknown or malformed fields are rejected rather than ignored.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ObjectMap = std.json.ObjectMap;
const config_json = @import("config_json.zig");
const layout = @import("../layout.zig");

pub const Error = error{
    UnknownField,
    InvalidFormat,
    InvalidVersion,
    InvalidGroupSize,
    InvalidOrientation,
    InvalidScaleDType,
    InvalidStorage,
    InvalidTransform,
    InvalidZeroPoint,
    InvalidPackOrder,
    InvalidDigest,
    InvalidManifest,
    OutOfMemory,
};

pub const ScaleDType = enum {
    none,
    f32,
    bf16,
    f16,
    e8m0,
    fp8_e4m3,
    u8_lut_sel,
    u4_lut_sel,

    pub fn parse(s: []const u8) ?ScaleDType {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "f32")) return .f32;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "f16")) return .f16;
        if (std.mem.eql(u8, s, "e8m0")) return .e8m0;
        if (std.mem.eql(u8, s, "fp8_e4m3")) return .fp8_e4m3;
        if (std.mem.eql(u8, s, "u8_lut_sel")) return .u8_lut_sel;
        if (std.mem.eql(u8, s, "u4_lut_sel")) return .u4_lut_sel;
        return null;
    }
};

pub const Orientation = enum {
    row_major_nt,
    col_major_nn,

    pub fn parse(s: []const u8) ?Orientation {
        if (std.mem.eql(u8, s, "row_major_nt") or std.mem.eql(u8, s, "nt")) return .row_major_nt;
        if (std.mem.eql(u8, s, "col_major_nn") or std.mem.eql(u8, s, "nn")) return .col_major_nn;
        return null;
    }
};

pub const StorageLayout = enum {
    interleaved_blocks,
    split_tensors,
    sidecar_container,
    raw_dense,

    pub fn parse(s: []const u8) ?StorageLayout {
        if (std.mem.eql(u8, s, "interleaved_blocks")) return .interleaved_blocks;
        if (std.mem.eql(u8, s, "split_tensors")) return .split_tensors;
        if (std.mem.eql(u8, s, "sidecar_container")) return .sidecar_container;
        if (std.mem.eql(u8, s, "raw_dense")) return .raw_dense;
        return null;
    }
};

pub const TransformKind = enum {
    none,
    fwht_256,
    fwht_block,
    g_idx_perm,

    pub fn parse(s: []const u8) ?TransformKind {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "fwht_256")) return .fwht_256;
        if (std.mem.eql(u8, s, "fwht_block")) return .fwht_block;
        if (std.mem.eql(u8, s, "g_idx_perm")) return .g_idx_perm;
        return null;
    }
};

pub const ZeroPointKind = enum {
    none,
    symmetric,
    affine,

    pub fn parse(s: []const u8) ?ZeroPointKind {
        if (std.mem.eql(u8, s, "none")) return .none;
        if (std.mem.eql(u8, s, "symmetric")) return .symmetric;
        if (std.mem.eql(u8, s, "affine")) return .affine;
        return null;
    }
};

pub const PackOrder = enum {
    default,
    gemm,
    gemv,
    interleaved8,

    pub fn parse(s: []const u8) ?PackOrder {
        if (std.mem.eql(u8, s, "default")) return .default;
        if (std.mem.eql(u8, s, "gemm")) return .gemm;
        if (std.mem.eql(u8, s, "gemv")) return .gemv;
        if (std.mem.eql(u8, s, "interleaved8")) return .interleaved8;
        return null;
    }
};

pub const TensorOverride = struct {
    name: []const u8,
    format: []const u8,
    group_size: ?u32 = null,
    block_size: ?u32 = null,
    scale_dtype: ?ScaleDType = null,
    orientation: ?Orientation = null,
    storage: ?StorageLayout = null,
    transform: ?TransformKind = null,
    zero_point: ?ZeroPointKind = null,
    pack_order: ?PackOrder = null,
    rate_x8: ?u8 = null,
    precision_sensitive: ?bool = null,
    version: ?u32 = null,
    source_version: ?u32 = null,
    scales: ?[]const u8 = null,
    biases_or_zeros: ?[]const u8 = null,
    super_scales: ?[]const u8 = null,
    g_idx: ?[]const u8 = null,
    quant_map: ?[]const u8 = null,

    /// Map manifest override fields 1-to-1 into `layout.Declared` independent of the detect arm.
    /// Absent fields remain `null` so the layout rule supplies fixed values or defaults.
    pub fn declared(self: TensorOverride) layout.Declared {
        return .{
            .orientation = self.orientation,
            .group_size = self.group_size,
            .block_m = self.block_size,
            .scale_dtype = self.scale_dtype,
            .zero_point = self.zero_point,
            .transform = self.transform,
            .pack_order = self.pack_order,
            .precision_sensitive = self.precision_sensitive,
        };
    }
};

pub const TensorKeyClass = union(enum) {
    /// Tensor identity (the map key).
    identity,
    /// Input key to `layout.rule(format, storage)`.
    rule_key,
    /// Maps 1-to-1 to the named `layout.Declared` field (e.g. `"block_size"` -> `"block_m"`).
    declared: []const u8,
    /// Policy field mapped to `layout.Declared` (not a layout constraint).
    policy: []const u8,
    /// Companion tensor slot checked by `refuseUnexpectedCompanions` and the claim pass.
    companion,
    /// Refused in `detect` when non-zero until a codec-defined rate rule is established (D5).
    refused_nonzero,
    /// Non-layout metadata key documented as ignored by `detect` (D9).
    ignored_metadata,
};

pub const TensorKeyEntry = struct {
    key: []const u8,
    class: TensorKeyClass,
};

/// Single-owner classification of every `TensorOverride` field. Adding a field to
/// `TensorOverride` without classifying it here fails compilation at comptime.
pub const TENSOR_KEYS = [_]TensorKeyEntry{
    .{ .key = "name", .class = .identity },
    .{ .key = "format", .class = .rule_key },
    .{ .key = "storage", .class = .rule_key },
    .{ .key = "group_size", .class = .{ .declared = "group_size" } },
    .{ .key = "block_size", .class = .{ .declared = "block_m" } },
    .{ .key = "scale_dtype", .class = .{ .declared = "scale_dtype" } },
    .{ .key = "orientation", .class = .{ .declared = "orientation" } },
    .{ .key = "transform", .class = .{ .declared = "transform" } },
    .{ .key = "zero_point", .class = .{ .declared = "zero_point" } },
    .{ .key = "pack_order", .class = .{ .declared = "pack_order" } },
    .{ .key = "precision_sensitive", .class = .{ .policy = "precision_sensitive" } },
    .{ .key = "rate_x8", .class = .refused_nonzero },
    .{ .key = "version", .class = .ignored_metadata },
    .{ .key = "source_version", .class = .ignored_metadata },
    .{ .key = "scales", .class = .companion },
    .{ .key = "biases_or_zeros", .class = .companion },
    .{ .key = "super_scales", .class = .companion },
    .{ .key = "g_idx", .class = .companion },
    .{ .key = "quant_map", .class = .companion },
};

/// Map an `Encoding` / `layout.Declared` field name back to its manifest JSON key name
/// (e.g. `"block_m"` -> `"block_size"`).
pub fn diagnosticFieldName(encoding_field: []const u8) []const u8 {
    for (TENSOR_KEYS) |entry| {
        switch (entry.class) {
            .declared => |target| if (std.mem.eql(u8, target, encoding_field)) return entry.key,
            .policy => |target| if (std.mem.eql(u8, target, encoding_field)) return entry.key,
            else => {},
        }
    }
    return encoding_field;
}

pub const TopLevelKeyClass = enum {
    /// Validated envelope schema version (`== 1`).
    schema_version,
    /// Parsed and stored on `OverrideManifest.version`; ignored by `detect` (D9).
    ignored_metadata_u32,
    /// Parsed as string and ignored by `detect` (D9).
    ignored_metadata_string,
};

pub const TopLevelKeyEntry = struct {
    key: []const u8,
    class: TopLevelKeyClass,
};

/// Single-owner classification of reserved top-level keys in override manifests (D9).
pub const TOP_LEVEL_KEYS = [_]TopLevelKeyEntry{
    .{ .key = "schema", .class = .schema_version },
    .{ .key = "version", .class = .ignored_metadata_u32 },
    .{ .key = "format", .class = .ignored_metadata_string },
    .{ .key = "pack_name", .class = .ignored_metadata_string },
};

pub fn topLevelKeyClass(key: []const u8) ?TopLevelKeyClass {
    for (TOP_LEVEL_KEYS) |entry| {
        if (std.mem.eql(u8, entry.key, key)) return entry.class;
    }
    return null;
}

comptime {
    @setEvalBranchQuota(10_000);
    const ov_names = @typeInfo(TensorOverride).@"struct".field_names;
    const decl_names = @typeInfo(layout.Declared).@"struct".field_names;
    if (TENSOR_KEYS.len != ov_names.len) {
        @compileError("TENSOR_KEYS length must match TensorOverride field count");
    }
    for (ov_names) |fname| {
        var found = false;
        for (TENSOR_KEYS) |entry| {
            if (std.mem.eql(u8, entry.key, fname)) {
                found = true;
                break;
            }
        }
        if (!found) {
            @compileError("TensorOverride field '" ++ fname ++ "' missing from manifest.TENSOR_KEYS");
        }
    }
    var mapped_declared_count: usize = 0;
    for (TENSOR_KEYS, 0..) |entry, i| {
        for (TENSOR_KEYS[i + 1 ..]) |other| {
            if (std.mem.eql(u8, entry.key, other.key)) {
                @compileError("duplicate key in manifest.TENSOR_KEYS: " ++ entry.key);
            }
        }
        switch (entry.class) {
            .declared => |target| {
                mapped_declared_count += 1;
                var target_ok = false;
                for (decl_names) |dfname| {
                    if (std.mem.eql(u8, dfname, target)) {
                        target_ok = true;
                        break;
                    }
                }
                if (!target_ok) {
                    @compileError("manifest.TENSOR_KEYS target '" ++ target ++ "' is not a layout.Declared field");
                }
            },
            .policy => |target| {
                mapped_declared_count += 1;
                var target_ok = false;
                for (decl_names) |dfname| {
                    if (std.mem.eql(u8, dfname, target)) {
                        target_ok = true;
                        break;
                    }
                }
                if (!target_ok) {
                    @compileError("manifest.TENSOR_KEYS policy target '" ++ target ++ "' is not a layout.Declared field");
                }
            },
            else => {},
        }
    }
    if (mapped_declared_count != 8) {
        @compileError("manifest.TENSOR_KEYS declared/policy count changed; update TensorOverride.declared()");
    }
}

pub const OverrideManifest = struct {
    arena: std.heap.ArenaAllocator,
    version: u32 = 0,
    tensors: []const TensorOverride = &.{},

    pub fn deinit(self: *OverrideManifest) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const OverrideManifest, name: []const u8) ?TensorOverride {
        for (self.tensors) |entry| {
            if (std.mem.eql(u8, entry.name, name)) return entry;
        }
        return null;
    }
};

fn parseU32Field(value: *const std.json.Value, comptime err_tag: Error) Error!u32 {
    return switch (value.*) {
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else err_tag,
        .number_string => |s| std.fmt.parseInt(u32, s, 10) catch err_tag,
        else => err_tag,
    };
}

fn parseStringField(a: Allocator, value: *const std.json.Value, comptime err_tag: Error) Error![]const u8 {
    if (value.* != .string) return err_tag;
    return a.dupe(u8, value.string) catch return Error.OutOfMemory;
}

fn parseOverride(a: Allocator, name: []const u8, value: *const std.json.Value) Error!TensorOverride {
    if (value.* != .object) return Error.InvalidManifest;
    const obj = &value.object;

    const fmt_val = obj.getPtr("format") orelse return Error.InvalidFormat;
    const format = try parseStringField(a, fmt_val, Error.InvalidFormat);
    if (format.len == 0) return Error.InvalidFormat;

    var entry: TensorOverride = .{
        .name = a.dupe(u8, name) catch return Error.OutOfMemory,
        .format = format,
    };

    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const v = kv.value_ptr;
        if (std.mem.eql(u8, key, "format")) continue;
        if (std.mem.eql(u8, key, "group_size")) {
            entry.group_size = try parseU32Field(v, Error.InvalidGroupSize);
        } else if (std.mem.eql(u8, key, "block_size")) {
            const bs = try parseU32Field(v, Error.InvalidGroupSize);
            if (bs == 0) return Error.InvalidGroupSize;
            entry.block_size = bs;
        } else if (std.mem.eql(u8, key, "scale_dtype")) {
            const s = try parseStringField(a, v, Error.InvalidScaleDType);
            entry.scale_dtype = ScaleDType.parse(s) orelse return Error.InvalidScaleDType;
        } else if (std.mem.eql(u8, key, "orientation")) {
            const s = try parseStringField(a, v, Error.InvalidOrientation);
            entry.orientation = Orientation.parse(s) orelse return Error.InvalidOrientation;
        } else if (std.mem.eql(u8, key, "storage")) {
            const s = try parseStringField(a, v, Error.InvalidStorage);
            entry.storage = StorageLayout.parse(s) orelse return Error.InvalidStorage;
        } else if (std.mem.eql(u8, key, "transform")) {
            const s = try parseStringField(a, v, Error.InvalidTransform);
            entry.transform = TransformKind.parse(s) orelse return Error.InvalidTransform;
        } else if (std.mem.eql(u8, key, "zero_point")) {
            const s = try parseStringField(a, v, Error.InvalidZeroPoint);
            entry.zero_point = ZeroPointKind.parse(s) orelse return Error.InvalidZeroPoint;
        } else if (std.mem.eql(u8, key, "pack_order")) {
            const s = try parseStringField(a, v, Error.InvalidPackOrder);
            entry.pack_order = PackOrder.parse(s) orelse return Error.InvalidPackOrder;
        } else if (std.mem.eql(u8, key, "rate_x8")) {
            const n = try parseU32Field(v, Error.InvalidManifest);
            if (n > std.math.maxInt(u8)) return Error.InvalidManifest;
            entry.rate_x8 = @intCast(n);
        } else if (std.mem.eql(u8, key, "precision_sensitive")) {
            if (v.* != .bool) return Error.InvalidManifest;
            entry.precision_sensitive = v.bool;
        } else if (std.mem.eql(u8, key, "version")) {
            entry.version = try parseU32Field(v, Error.InvalidVersion);
        } else if (std.mem.eql(u8, key, "source_version")) {
            entry.source_version = try parseU32Field(v, Error.InvalidVersion);
        } else if (std.mem.eql(u8, key, "scales")) {
            entry.scales = try parseStringField(a, v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "biases_or_zeros")) {
            entry.biases_or_zeros = try parseStringField(a, v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "super_scales")) {
            entry.super_scales = try parseStringField(a, v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "g_idx")) {
            entry.g_idx = try parseStringField(a, v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "quant_map")) {
            entry.quant_map = try parseStringField(a, v, Error.InvalidManifest);
        } else {
            return Error.UnknownField;
        }
    }
    return entry;
}

fn parseTopLevelKey(
    a: Allocator,
    manifest: *OverrideManifest,
    class: TopLevelKeyClass,
    val: *const std.json.Value,
) Error!void {
    switch (class) {
        .schema_version => {
            if (try parseU32Field(val, Error.InvalidVersion) != 1) return Error.InvalidVersion;
        },
        .ignored_metadata_u32 => {
            manifest.version = try parseU32Field(val, Error.InvalidVersion);
        },
        .ignored_metadata_string => {
            _ = try parseStringField(a, val, Error.InvalidManifest);
        },
    }
}

fn parseTensorMap(
    a: Allocator,
    map: *const ObjectMap,
    out: *std.ArrayListUnmanaged(TensorOverride),
) Error!void {
    var it = map.iterator();
    while (it.next()) |kv| {
        const entry = try parseOverride(a, kv.key_ptr.*, kv.value_ptr);
        out.append(a, entry) catch return Error.OutOfMemory;
    }
}

/// Parses a per-tensor override manifest. Both a versioned envelope
/// (`{ "version": 1, "format": ..., "tensors": { ... } }`) and a bare
/// `{ "<tensor>": { "format": ... } }` map are accepted.
pub fn parseOverrides(allocator: Allocator, json: []const u8) Error!OverrideManifest {
    var manifest: OverrideManifest = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer manifest.deinit();
    const a = manifest.arena.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return Error.OutOfMemory,
        else => return Error.InvalidManifest,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return Error.InvalidManifest;
    const root = &parsed.value.object;

    var tensors: std.ArrayListUnmanaged(TensorOverride) = .empty;

    if (root.getPtr("tensors")) |tensors_val| {
        if (tensors_val.* != .object) return Error.InvalidManifest;
        var it = root.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (std.mem.eql(u8, key, "tensors")) continue;
            const class = topLevelKeyClass(key) orelse return Error.UnknownField;
            try parseTopLevelKey(a, &manifest, class, kv.value_ptr);
        }
        try parseTensorMap(a, &tensors_val.object, &tensors);
    } else {
        var it = root.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (topLevelKeyClass(key)) |class| {
                try parseTopLevelKey(a, &manifest, class, kv.value_ptr);
                continue;
            }
            if (kv.value_ptr.* != .object) return Error.InvalidManifest;
            const entry = try parseOverride(a, key, kv.value_ptr);
            tensors.append(a, entry) catch return Error.OutOfMemory;
        }
    }

    std.mem.sort(TensorOverride, tensors.items, {}, struct {
        fn lessThan(_: void, lhs: TensorOverride, rhs: TensorOverride) bool {
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.lessThan);
    manifest.tensors = tensors.items;
    return manifest;
}

pub const PleNgramFileDigest = struct {
    file: []const u8,
    sha256: []const u8,
};

pub const PleNgramTableManifest = struct {
    arena: std.heap.ArenaAllocator,
    repo: ?[]const u8 = null,
    format: config_json.PleNgramQuant = .{},
    rows: ?u64 = null,
    shards: ?u32 = null,
    total_size: ?u64 = null,
    files_sha256: []const PleNgramFileDigest = &.{},

    pub fn deinit(self: *PleNgramTableManifest) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn digestFor(self: *const PleNgramTableManifest, file: []const u8) ?[]const u8 {
        for (self.files_sha256) |entry| {
            if (std.mem.eql(u8, entry.file, file)) return entry.sha256;
        }
        return null;
    }
};

fn parseDigestString(a: Allocator, value: *const std.json.Value) Error![]const u8 {
    if (value.* != .string or value.string.len != 64) return Error.InvalidDigest;
    for (value.string) |c| if (!std.ascii.isHex(c)) return Error.InvalidDigest;
    return a.dupe(u8, value.string) catch return Error.OutOfMemory;
}

fn parseOptU64(value: *const std.json.Value, comptime err_tag: Error) Error!u64 {
    return switch (value.*) {
        .integer => |n| if (n >= 0) @intCast(n) else err_tag,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch err_tag,
        else => err_tag,
    };
}

/// Parses `ple_ngram_table.json`: `{ repo?, format?, rows, shards, total_size,
/// files_sha256: { "<file>": "<64-hex>" } }`.
pub fn parsePleNgramTable(allocator: Allocator, json: []const u8) Error!PleNgramTableManifest {
    var manifest: PleNgramTableManifest = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer manifest.deinit();
    const a = manifest.arena.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return Error.OutOfMemory,
        else => return Error.InvalidManifest,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return Error.InvalidManifest;
    const obj = &parsed.value.object;

    var digests: std.ArrayListUnmanaged(PleNgramFileDigest) = .empty;

    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        const v = kv.value_ptr;
        if (std.mem.eql(u8, key, "repo")) {
            manifest.repo = try parseStringField(a, v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "rows")) {
            manifest.rows = try parseOptU64(v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "shards")) {
            manifest.shards = try parseU32Field(v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "total_size")) {
            manifest.total_size = try parseOptU64(v, Error.InvalidManifest);
        } else if (std.mem.eql(u8, key, "format")) {
            if (v.* != .object) return Error.InvalidManifest;
            const f = &v.object;
            manifest.format = .{
                .format = try parseOptStrField(a, f, "format"),
                .row_width = try parseOptU32Field(f, "row_width"),
                .row_bytes = try parseOptU32Field(f, "row_bytes"),
                .lut = try parseOptStrField(a, f, "lut"),
                .lut_sha256 = try parseOptDigestField(a, f, "lut_sha256"),
                .rotation = try parseOptStrField(a, f, "rotation"),
                .rows = try parseOptU64Field(f, "rows"),
                .shards = try parseOptU32Field(f, "shards"),
            };
        } else if (std.mem.eql(u8, key, "files_sha256")) {
            if (v.* != .object) return Error.InvalidManifest;
            var fit = v.object.iterator();
            while (fit.next()) |fkv| {
                const file = a.dupe(u8, fkv.key_ptr.*) catch return Error.OutOfMemory;
                const digest = try parseDigestString(a, fkv.value_ptr);
                digests.append(a, .{ .file = file, .sha256 = digest }) catch return Error.OutOfMemory;
            }
        } else {
            return Error.UnknownField;
        }
    }
    std.mem.sort(PleNgramFileDigest, digests.items, {}, struct {
        fn lessThan(_: void, lhs: PleNgramFileDigest, rhs: PleNgramFileDigest) bool {
            return std.mem.lessThan(u8, lhs.file, rhs.file);
        }
    }.lessThan);
    manifest.files_sha256 = digests.items;
    return manifest;
}

fn parseOptStrField(a: Allocator, obj: *const ObjectMap, key: []const u8) Error!?[]const u8 {
    const v = obj.getPtr(key) orelse return null;
    if (v.* == .null) return null;
    if (v.* != .string) return Error.InvalidManifest;
    return a.dupe(u8, v.string) catch return Error.OutOfMemory;
}

fn parseOptU32Field(obj: *const ObjectMap, key: []const u8) Error!?u32 {
    const v = obj.getPtr(key) orelse return null;
    if (v.* == .null) return null;
    return try parseU32Field(v, Error.InvalidManifest);
}

fn parseOptU64Field(obj: *const ObjectMap, key: []const u8) Error!?u64 {
    const v = obj.getPtr(key) orelse return null;
    if (v.* == .null) return null;
    return try parseOptU64(v, Error.InvalidManifest);
}

fn parseOptDigestField(a: Allocator, obj: *const ObjectMap, key: []const u8) Error!?[]const u8 {
    const v = obj.getPtr(key) orelse return null;
    if (v.* == .null) return null;
    return try parseDigestString(a, v);
}
