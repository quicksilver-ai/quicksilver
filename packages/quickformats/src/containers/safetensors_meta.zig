//! Pure `std`-only Safetensors v1 header, dtype-tag, and metadata parser.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidHeader,
    InvalidDType,
    InvalidShape,
    OutOfMemory,
};

pub const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_DIMS: usize = 8;

/// Raw Safetensors dtype tag, including FP8 and F64 storage types that core
/// tensor dtypes may not represent directly.
pub const DTypeTag = enum {
    bool_,
    uint8,
    int8,
    uint16,
    int16,
    float16,
    bfloat16,
    f8_e4m3,
    f8_e5m2,
    uint32,
    int32,
    float32,
    uint64,
    int64,
    float64,

    pub fn parse(tag: []const u8) ?DTypeTag {
        const table = [_]struct { name: []const u8, tag: DTypeTag }{
            .{ .name = "BOOL", .tag = .bool_ },
            .{ .name = "U8", .tag = .uint8 },
            .{ .name = "I8", .tag = .int8 },
            .{ .name = "U16", .tag = .uint16 },
            .{ .name = "I16", .tag = .int16 },
            .{ .name = "F16", .tag = .float16 },
            .{ .name = "BF16", .tag = .bfloat16 },
            .{ .name = "F8_E4M3", .tag = .f8_e4m3 },
            .{ .name = "F8_E5M2", .tag = .f8_e5m2 },
            .{ .name = "U32", .tag = .uint32 },
            .{ .name = "I32", .tag = .int32 },
            .{ .name = "F32", .tag = .float32 },
            .{ .name = "U64", .tag = .uint64 },
            .{ .name = "I64", .tag = .int64 },
            .{ .name = "F64", .tag = .float64 },
        };
        for (table) |entry| {
            if (std.mem.eql(u8, tag, entry.name)) return entry.tag;
        }
        return null;
    }

    pub fn name(self: DTypeTag) []const u8 {
        return switch (self) {
            .bool_ => "BOOL",
            .uint8 => "U8",
            .int8 => "I8",
            .uint16 => "U16",
            .int16 => "I16",
            .float16 => "F16",
            .bfloat16 => "BF16",
            .f8_e4m3 => "F8_E4M3",
            .f8_e5m2 => "F8_E5M2",
            .uint32 => "U32",
            .int32 => "I32",
            .float32 => "F32",
            .uint64 => "U64",
            .int64 => "I64",
            .float64 => "F64",
        };
    }

    pub fn byteSize(self: DTypeTag) usize {
        return switch (self) {
            .bool_, .uint8, .int8, .f8_e4m3, .f8_e5m2 => 1,
            .uint16, .int16, .float16, .bfloat16 => 2,
            .uint32, .int32, .float32 => 4,
            .uint64, .int64, .float64 => 8,
        };
    }

    pub fn isFp8(self: DTypeTag) bool {
        return self == .f8_e4m3 or self == .f8_e5m2;
    }

    pub fn isFloat(self: DTypeTag) bool {
        return switch (self) {
            .float16, .bfloat16, .float32, .float64, .f8_e4m3, .f8_e5m2 => true,
            else => false,
        };
    }
};

pub const TensorHeader = struct {
    name: []const u8,
    dtype: DTypeTag,
    shape: []const u64,
    data_start: u64,
    data_end: u64,

    pub fn byteLen(self: TensorHeader) u64 {
        return self.data_end - self.data_start;
    }
};

/// Parsed Safetensors header. All strings borrow from the owned arena.
pub const Header = struct {
    arena: std.heap.ArenaAllocator,
    tensors: []const TensorHeader = &.{},
    metadata: std.StringArrayHashMapUnmanaged([]const u8) = .empty,
    /// Byte offset where the tensor payload starts (8 + header length for file buffers).
    data_base_offset: u64 = 0,

    pub fn deinit(self: *Header) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn getMetadata(self: *const Header, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    pub fn getTensor(self: *const Header, name: []const u8) ?TensorHeader {
        for (self.tensors) |tensor| {
            if (std.mem.eql(u8, tensor.name, name)) return tensor;
        }
        return null;
    }
};

fn readU64(v: *const std.json.Value) ?u64 {
    return switch (v.*) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

fn parseMetadataObject(
    a: Allocator,
    obj: *const std.json.ObjectMap,
) Error!std.StringArrayHashMapUnmanaged([]const u8) {
    var metadata: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    errdefer metadata.deinit(a);
    metadata.ensureTotalCapacity(a, std.math.cast(u32, obj.count()) orelse return Error.OutOfMemory) catch return Error.OutOfMemory;
    var it = obj.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .string) return Error.InvalidHeader;
        if (metadata.contains(kv.key_ptr.*)) return Error.InvalidHeader;
        const key = a.dupe(u8, kv.key_ptr.*) catch return Error.OutOfMemory;
        errdefer a.free(key);
        const value = a.dupe(u8, kv.value_ptr.string) catch return Error.OutOfMemory;
        errdefer a.free(value);
        metadata.putAssumeCapacity(key, value);
    }
    return metadata;
}

/// Parses a Safetensors header JSON object. When `payload_len` is provided,
/// every tensor's `data_offsets` end must fit within the payload.
pub fn parseHeaderJson(
    allocator: Allocator,
    header_json: []const u8,
    payload_len: ?u64,
) Error!Header {
    var result: Header = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer result.deinit();
    const a = result.arena.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, header_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return Error.OutOfMemory,
        else => return Error.InvalidHeader,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return Error.InvalidHeader;

    var metadata: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    var tensors: std.ArrayListUnmanaged(TensorHeader) = .empty;

    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) {
            if (kv.value_ptr.* != .object) return Error.InvalidHeader;
            metadata = try parseMetadataObject(a, &kv.value_ptr.object);
            continue;
        }
        if (kv.value_ptr.* != .object) return Error.InvalidHeader;
        const obj = &kv.value_ptr.object;

        const dt_val = obj.getPtr("dtype") orelse return Error.InvalidDType;
        if (dt_val.* != .string) return Error.InvalidDType;
        const dtype = DTypeTag.parse(dt_val.string) orelse return Error.InvalidDType;

        const shape_val = obj.getPtr("shape") orelse return Error.InvalidHeader;
        if (shape_val.* != .array) return Error.InvalidShape;
        const shape_items = shape_val.array.items;
        if (shape_items.len > MAX_DIMS) return Error.InvalidShape;
        const shape = a.alloc(u64, shape_items.len) catch return Error.OutOfMemory;
        var elem_count: u64 = 1;
        for (shape_items, 0..) |dim, i| {
            const n = readU64(&dim) orelse return Error.InvalidShape;
            shape[i] = n;
            elem_count = std.math.mul(u64, elem_count, n) catch return Error.InvalidShape;
        }

        const off_val = obj.getPtr("data_offsets") orelse return Error.InvalidHeader;
        if (off_val.* != .array or off_val.array.items.len != 2) return Error.InvalidShape;
        const start = readU64(&off_val.array.items[0]) orelse return Error.InvalidShape;
        const end = readU64(&off_val.array.items[1]) orelse return Error.InvalidShape;
        if (end < start) return Error.InvalidShape;
        if (payload_len) |limit| {
            if (end > limit) return Error.InvalidShape;
        }
        const expected = std.math.mul(u64, elem_count, dtype.byteSize()) catch return Error.InvalidShape;
        if (end - start != expected) return Error.InvalidShape;

        const name = a.dupe(u8, key) catch return Error.OutOfMemory;
        tensors.append(a, .{
            .name = name,
            .dtype = dtype,
            .shape = shape,
            .data_start = start,
            .data_end = end,
        }) catch return Error.OutOfMemory;
    }

    std.mem.sort(TensorHeader, tensors.items, {}, struct {
        fn lessThan(_: void, lhs: TensorHeader, rhs: TensorHeader) bool {
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.lessThan);

    result.tensors = tensors.items;
    result.metadata = metadata;
    return result;
}

/// Parses a complete Safetensors file buffer (8-byte little-endian header length,
/// header JSON, payload).
pub fn parseHeader(allocator: Allocator, bytes: []const u8) Error!Header {
    if (bytes.len < 8) return Error.InvalidHeader;
    const header_len = std.mem.readInt(u64, bytes[0..8], .little);
    if (header_len == 0 or header_len > MAX_HEADER_BYTES) return Error.InvalidHeader;
    const header_len_usize: usize = std.math.cast(usize, header_len) orelse return Error.InvalidHeader;
    const data_base = std.math.add(usize, 8, header_len_usize) catch return Error.InvalidHeader;
    if (data_base > bytes.len) return Error.InvalidHeader;
    var header = try parseHeaderJson(allocator, bytes[8..data_base], bytes.len - data_base);
    header.data_base_offset = data_base;
    return header;
}
