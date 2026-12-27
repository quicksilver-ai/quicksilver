//! Zero-copy GGUF v2 & v3 binary reader (`mmap` / buffer) and GGUF v3 writer.
//!
//! Implements the exact llama.cpp GGUF binary specification:
//! - Magic `0x46554747` (`"GGUF"` little-endian), versions 2 & 3
//! - All 13 GGUF metadata value types (including arbitrary-depth arrays & `general.alignment`)
//! - Exact GGML tensor type IDs (`f32`..`q8_k`, `bf16`) with `QuantFormat` conversion
//! - Overflow-checked tensor shape/byte-length and payload bounds validation
//! - Exact alignment padding (default 32 bytes) between header and tensor payloads and between tensors

const std = @import("std");
const fsopen = @import("fsopen");
const registry = @import("../registry.zig");

const Allocator = std.mem.Allocator;

pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" little-endian
pub const GGUF_VERSION_MIN: u32 = 2;
pub const GGUF_VERSION_MAX: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: u32 = 32;
pub const MAX_GGUF_DIMS: usize = 4;
pub const MAX_GGUF_BUFFER_DIMS: usize = 8;
pub const MAX_ARRAY_DEPTH: u8 = 8;
pub const HEADER_BYTES: usize = 24;

pub const ParseOptions = struct {
    duplicate_keys: enum { error_on_dup, last_wins } = .error_on_dup,
    allow_scalar_tensors: bool = false,
    max_dims: u32 = MAX_GGUF_DIMS,
    max_array_depth: u8 = MAX_ARRAY_DEPTH,
    strict_bool: bool = true,
    reject_nul_in_names: bool = false,
    /// Optional byte cap on header + metadata KV section (enforced before walking past the cap).
    max_metadata_bytes: ?usize = null,
    /// Optional cap on `kv_count` (enforced before reserving `metadata` hash map capacity).
    max_kv_count: ?u64 = null,
};

pub const GgufError = error{
    InvalidHeader,
    InvalidMagic,
    UnsupportedVersion,
    TruncatedFile,
    InvalidMetadataType,
    InvalidMetadata,
    InvalidAlignment,
    MetadataLimitExceeded,
    InvalidTensorDims,
    InvalidTensorShape,
    InvalidTensorType,
    InvalidTensorBounds,
    TensorSizeMismatch,
    DuplicateKey,
    DuplicateTensor,
    MaxNestingDepthExceeded,
    Overflow,
    OpenFailed,
    StatFailed,
    NotRegularFile,
    MmapFailed,
    OutOfMemory,
};

/// Exact GGUF metadata value type IDs (GGUF v2/v3 spec).
pub const GgufType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,

    pub fn typeName(self: GgufType) []const u8 {
        return switch (self) {
            .uint8 => "uint8",
            .int8 => "int8",
            .uint16 => "uint16",
            .int16 => "int16",
            .uint32 => "uint32",
            .int32 => "int32",
            .float32 => "float32",
            .bool_ => "bool",
            .string => "string",
            .array => "array",
            .uint64 => "uint64",
            .int64 => "int64",
            .float64 => "float64",
        };
    }
};

/// Exact llama.cpp GGML tensor type IDs.
/// `iq4_nl = 20` matches ggml-org/llama.cpp@3a4d30417d94:
/// `ggml/include/ggml.h:239` (`GGML_TYPE_IQ4_NL = 20`),
/// `ggml/src/ggml-common.h:447-452` (`QK4_NL = 32`, `sizeof(block_iq4_nl) = 2 + 16 = 18`),
/// and `ggml/src/ggml.c:881-885`.
pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq4_nl = 20,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    bf16 = 30,

    /// Number of elements per quantization block along `dims[0]`.
    /// Delegates to `registry.QuantFormat.blockSize()` for every mapped format so sizes cannot drift.
    pub fn blockSize(self: GgmlType) usize {
        if (self.toQuantFormat()) |fmt| return fmt.blockSize();
        return switch (self) {
            .i8, .i16, .i32 => 1,
            .q4_1, .q5_0, .q5_1, .q8_1, .iq4_nl => 32,
            .q8_k => 256,
            else => unreachable,
        };
    }

    /// Serialized byte size per quantization block.
    /// Delegates to `registry.QuantFormat.blockBytes()` for every mapped format so sizes cannot drift.
    pub fn blockBytes(self: GgmlType) usize {
        if (self.toQuantFormat()) |fmt| return fmt.blockBytes();
        return switch (self) {
            .i8 => 1,
            .i16 => 2,
            .i32 => 4,
            .iq4_nl => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_1 => 36,
            .q8_k => 292,
            else => unreachable,
        };
    }

    /// Convert to `QuantFormat` if supported.
    pub fn toQuantFormat(self: GgmlType) ?registry.QuantFormat {
        return switch (self) {
            .f32 => .fp32,
            .f16 => .fp16,
            .bf16 => .bf16,
            .q4_0 => .gguf_q4_0,
            .q8_0 => .gguf_q8_0,
            .q2_k => .gguf_q2_k,
            .q3_k => .gguf_q3_k,
            .q4_k => .gguf_q4_k,
            .q5_k => .gguf_q5_k,
            .q6_k => .gguf_q6_k,
            .iq4_xs => .gguf_iq4_xs,
            .q4_1, .q5_0, .q5_1, .q8_1, .q8_k, .iq4_nl, .i8, .i16, .i32 => null,
        };
    }

    /// Convert from `QuantFormat` if representable in GGUF.
    pub fn fromQuantFormat(fmt: registry.QuantFormat) ?GgmlType {
        return switch (fmt) {
            .fp32 => .f32,
            .fp16 => .f16,
            .bf16 => .bf16,
            .gguf_q4_0 => .q4_0,
            .gguf_q8_0 => .q8_0,
            .gguf_q2_k => .q2_k,
            .gguf_q3_k => .q3_k,
            .gguf_q4_k => .q4_k,
            .gguf_q5_k => .q5_k,
            .gguf_q6_k => .q6_k,
            .gguf_iq4_xs => .iq4_xs,
            else => null,
        };
    }
};

fn tensorByteLenMax(ggml_type: GgmlType, dims: []const u64, max_dims: usize) GgufError!usize {
    if (dims.len == 0 or dims.len > max_dims) return error.InvalidTensorDims;
    const bs: u64 = @intCast(ggml_type.blockSize());
    const bb: u64 = @intCast(ggml_type.blockBytes());
    if (dims[0] % bs != 0) return error.InvalidTensorShape;

    var total_blocks: u64 = dims[0] / bs;
    for (dims[1..]) |dim_v| {
        total_blocks = std.math.mul(u64, total_blocks, dim_v) catch return error.Overflow;
    }
    const bytes_u64 = std.math.mul(u64, total_blocks, bb) catch return error.Overflow;
    return std.math.cast(usize, bytes_u64) orelse return error.Overflow;
}

/// Compute exact serialized byte length for a GGML tensor (`dims[0]` is the innermost block dimension).
pub fn tensorByteLen(ggml_type: GgmlType, dims: []const u64) GgufError!usize {
    return tensorByteLenMax(ggml_type, dims, MAX_GGUF_DIMS);
}

/// Structured diagnostic populated by strict GGUF metadata getters on type mismatch.
/// Copies the key name into inline storage so diagnostics never dangle if the caller's
/// key slice is freed.
pub const MetadataDiag = struct {
    key_buf: [256]u8 = undefined,
    key_len: usize = 0,
    has_key: bool = false,
    expected: ?GgufType = null,
    expected_elem: ?GgufType = null,
    actual: ?GgufType = null,
    actual_elem: ?GgufType = null,

    pub fn keyName(self: *const MetadataDiag) []const u8 {
        if (!self.has_key) return "";
        return self.key_buf[0..self.key_len];
    }

    pub fn setTypeMismatch(
        self: *MetadataDiag,
        key: []const u8,
        expected: GgufType,
        expected_elem: ?GgufType,
        actual: GgufType,
        actual_elem: ?GgufType,
    ) void {
        const n = @min(key.len, self.key_buf.len);
        @memcpy(self.key_buf[0..n], key[0..n]);
        self.key_len = n;
        self.has_key = true;
        self.expected = expected;
        self.expected_elem = expected_elem;
        self.actual = actual;
        self.actual_elem = actual_elem;
    }

    pub fn formatMessage(self: *const MetadataDiag, buf: []u8) []const u8 {
        var tmp: [384]u8 = undefined;
        var exp_buf: [32]u8 = undefined;
        var act_buf: [32]u8 = undefined;
        const exp_str = formatTypeDesc(&exp_buf, self.expected, self.expected_elem);
        const act_str = formatTypeDesc(&act_buf, self.actual, self.actual_elem);
        const msg = std.fmt.bufPrint(&tmp, "GGUF metadata '{s}': expected {s}, got {s}", .{
            self.keyName(),
            exp_str,
            act_str,
        }) catch tmp[0..0];
        const n = @min(msg.len, buf.len);
        @memcpy(buf[0..n], msg[0..n]);
        return buf[0..n];
    }
};

fn formatTypeDesc(buf: *[32]u8, ty: ?GgufType, elem: ?GgufType) []const u8 {
    const t = ty orelse return "missing";
    if (t == .array) {
        if (elem) |e| {
            return std.fmt.bufPrint(buf, "array<{s}>", .{e.typeName()}) catch "array";
        }
    }
    return t.typeName();
}

pub const StringArrayIterator = struct {
    reader: BinaryReader,
    remaining_count: u64,

    pub fn next(self: *StringArrayIterator) GgufError!?[]const u8 {
        if (self.remaining_count == 0) return null;
        self.remaining_count -= 1;
        return try self.reader.readString();
    }
};

pub fn FixedArrayIterator(comptime T: type) type {
    const expected_elem: GgufType = comptime switch (T) {
        u64 => .uint64,
        i64 => .int64,
        u32 => .uint32,
        i32 => .int32,
        f32 => .float32,
        bool => .bool_,
        else => @compileError("unsupported GGUF FixedArrayIterator element type"),
    };
    const elem_bytes: usize = comptime switch (T) {
        bool => 1,
        else => @sizeOf(T),
    };

    return struct {
        const Self = @This();

        reader: BinaryReader,
        remaining_count: u64,

        fn init(arr: ArrayInfo) GgufError!Self {
            if (arr.elem_type != expected_elem) return error.InvalidMetadataType;
            const count = std.math.cast(usize, arr.len) orelse return error.TruncatedFile;
            const needed = std.math.mul(usize, count, elem_bytes) catch return error.TruncatedFile;
            if (arr.raw_bytes.len != needed) return error.TruncatedFile;
            return .{
                .reader = .{ .buf = arr.raw_bytes },
                .remaining_count = arr.len,
            };
        }

        pub fn next(self: *Self) GgufError!?T {
            if (self.remaining_count == 0) return null;
            self.remaining_count -= 1;
            return switch (T) {
                bool => try self.reader.readBool(true),
                f32 => try self.reader.readF32(),
                else => try self.reader.readInt(T),
            };
        }
    };
}

pub const U64ArrayIterator = FixedArrayIterator(u64);
pub const I64ArrayIterator = FixedArrayIterator(i64);
pub const U32ArrayIterator = FixedArrayIterator(u32);
pub const I32ArrayIterator = FixedArrayIterator(i32);
pub const BoolArrayIterator = FixedArrayIterator(bool);
pub const F32ArrayIterator = FixedArrayIterator(f32);

pub const ArrayInfo = struct {
    elem_type: GgufType,
    len: u64,
    /// Raw encoded array element bytes inside the backing GGUF buffer.
    raw_bytes: []const u8,

    pub fn stringIterator(self: ArrayInfo) GgufError!StringArrayIterator {
        if (self.elem_type != .string) return error.InvalidMetadataType;
        return .{
            .reader = .{ .buf = self.raw_bytes },
            .remaining_count = self.len,
        };
    }

    pub fn u64Iterator(self: ArrayInfo) GgufError!U64ArrayIterator {
        return U64ArrayIterator.init(self);
    }

    pub fn i64Iterator(self: ArrayInfo) GgufError!I64ArrayIterator {
        return I64ArrayIterator.init(self);
    }

    pub fn u32Iterator(self: ArrayInfo) GgufError!U32ArrayIterator {
        return U32ArrayIterator.init(self);
    }

    pub fn i32Iterator(self: ArrayInfo) GgufError!I32ArrayIterator {
        return I32ArrayIterator.init(self);
    }

    pub fn boolIterator(self: ArrayInfo) GgufError!BoolArrayIterator {
        return BoolArrayIterator.init(self);
    }

    pub fn f32Iterator(self: ArrayInfo) GgufError!F32ArrayIterator {
        return F32ArrayIterator.init(self);
    }
};

pub const MetadataValue = union(enum) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool_: bool,
    string: []const u8,
    array: ArrayInfo,
    uint64: u64,
    int64: i64,
    float64: f64,

    pub fn ggufType(self: MetadataValue) GgufType {
        return switch (self) {
            .uint8 => .uint8,
            .int8 => .int8,
            .uint16 => .uint16,
            .int16 => .int16,
            .uint32 => .uint32,
            .int32 => .int32,
            .float32 => .float32,
            .bool_ => .bool_,
            .string => .string,
            .array => .array,
            .uint64 => .uint64,
            .int64 => .int64,
            .float64 => .float64,
        };
    }

    /// Exact tag and raw-value equality (bit-exact for floats, raw-byte equality for arrays).
    pub fn eql(a: MetadataValue, b: MetadataValue) bool {
        if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
        return switch (a) {
            .uint8 => |v| v == b.uint8,
            .int8 => |v| v == b.int8,
            .uint16 => |v| v == b.uint16,
            .int16 => |v| v == b.int16,
            .uint32 => |v| v == b.uint32,
            .int32 => |v| v == b.int32,
            .float32 => |v| @as(u32, @bitCast(v)) == @as(u32, @bitCast(b.float32)),
            .bool_ => |v| v == b.bool_,
            .string => |v| std.mem.eql(u8, v, b.string),
            .array => |v| v.elem_type == b.array.elem_type and
                v.len == b.array.len and
                std.mem.eql(u8, v.raw_bytes, b.array.raw_bytes),
            .uint64 => |v| v == b.uint64,
            .int64 => |v| v == b.int64,
            .float64 => |v| @as(u64, @bitCast(v)) == @as(u64, @bitCast(b.float64)),
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [MAX_GGUF_BUFFER_DIMS]u64 = @splat(0),
    ggml_type: GgmlType,
    /// Byte offset relative to `GgufFile.data_offset`.
    offset: u64,
    /// Validated serialized byte length of the tensor payload.
    byte_len: usize,

    pub fn shape(self: *const TensorInfo) []const u64 {
        return self.dims[0..self.n_dims];
    }

    pub fn elementCount(self: *const TensorInfo) ?u64 {
        var prod: u64 = 1;
        for (0..self.n_dims) |idx| {
            prod = std.math.mul(u64, prod, self.dims[idx]) catch return null;
        }
        return prod;
    }
};

fn isPowerOfTwo(v: u32) bool {
    return v != 0 and (v & (v - 1)) == 0;
}

fn alignUpChecked(comptime T: type, val: T, alignment: u32) GgufError!T {
    if (!isPowerOfTwo(alignment)) return error.InvalidAlignment;
    const align_t: T = @intCast(alignment);
    const mask = align_t - 1;
    const bumped = std.math.add(T, val, mask) catch return error.Overflow;
    return bumped & ~mask;
}

fn fixedScalarSize(gguf_type: GgufType) ?usize {
    return switch (gguf_type) {
        .uint8, .int8, .bool_ => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string, .array => null,
    };
}

const BinaryReader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn remaining(self: *const BinaryReader) usize {
        return self.buf.len - self.pos;
    }

    fn readBytes(self: *BinaryReader, n: usize) GgufError![]const u8 {
        const end = std.math.add(usize, self.pos, n) catch return error.TruncatedFile;
        if (end > self.buf.len) return error.TruncatedFile;
        const slice = self.buf[self.pos..end];
        self.pos = end;
        return slice;
    }

    fn readInt(self: *BinaryReader, comptime T: type) GgufError!T {
        const bytes = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    fn readF32(self: *BinaryReader) GgufError!f32 {
        return @bitCast(try self.readInt(u32));
    }

    fn readF64(self: *BinaryReader) GgufError!f64 {
        return @bitCast(try self.readInt(u64));
    }

    fn readBool(self: *BinaryReader, strict_bool: bool) GgufError!bool {
        const raw = try self.readInt(u8);
        if (strict_bool and raw > 1) return error.InvalidMetadata;
        return raw != 0;
    }

    fn readString(self: *BinaryReader) GgufError![]const u8 {
        const len_u64 = try self.readInt(u64);
        const len_usize = std.math.cast(usize, len_u64) orelse return error.TruncatedFile;
        return self.readBytes(len_usize);
    }
};

fn skipValue(reader: *BinaryReader, val_type: GgufType, depth: u8, opts: ParseOptions) GgufError!void {
    if (depth > opts.max_array_depth) return error.MaxNestingDepthExceeded;
    switch (val_type) {
        .uint8, .int8 => _ = try reader.readBytes(1),
        .bool_ => _ = try reader.readBool(opts.strict_bool),
        .uint16, .int16 => _ = try reader.readBytes(2),
        .uint32, .int32, .float32 => _ = try reader.readBytes(4),
        .uint64, .int64, .float64 => _ = try reader.readBytes(8),
        .string => _ = try reader.readString(),
        .array => {
            const elem_raw = try reader.readInt(u32);
            const elem_type = std.enums.fromInt(GgufType, elem_raw) orelse return error.InvalidMetadataType;
            const arr_len = try reader.readInt(u64);
            try skipArrayElements(reader, elem_type, arr_len, depth + 1, opts);
        },
    }
}

fn skipArrayElements(reader: *BinaryReader, elem_type: GgufType, arr_len: u64, depth: u8, opts: ParseOptions) GgufError!void {
    if (depth > opts.max_array_depth) return error.MaxNestingDepthExceeded;
    if (elem_type == .array and opts.max_array_depth <= 1) return error.MaxNestingDepthExceeded;
    if (fixedScalarSize(elem_type)) |elem_sz| {
        const count = std.math.cast(usize, arr_len) orelse return error.TruncatedFile;
        const total = std.math.mul(usize, count, elem_sz) catch return error.TruncatedFile;
        const raw = try reader.readBytes(total);
        if (elem_type == .bool_ and opts.strict_bool) {
            for (raw) |b| {
                if (b > 1) return error.InvalidMetadata;
            }
        }
        return;
    }
    // Variable-length element (string >= 8B header, nested array >= 12B header).
    const min_elem_bytes: usize = if (elem_type == .string) 8 else 12;
    if (arr_len > reader.remaining() / min_elem_bytes) return error.TruncatedFile;
    const count: usize = @intCast(arr_len);
    for (0..count) |_| {
        try skipValue(reader, elem_type, depth, opts);
    }
}

fn parseValue(reader: *BinaryReader, val_type: GgufType, opts: ParseOptions) GgufError!MetadataValue {
    return switch (val_type) {
        .uint8 => .{ .uint8 = try reader.readInt(u8) },
        .int8 => .{ .int8 = try reader.readInt(i8) },
        .uint16 => .{ .uint16 = try reader.readInt(u16) },
        .int16 => .{ .int16 = try reader.readInt(i16) },
        .uint32 => .{ .uint32 = try reader.readInt(u32) },
        .int32 => .{ .int32 = try reader.readInt(i32) },
        .float32 => .{ .float32 = try reader.readF32() },
        .bool_ => .{ .bool_ = try reader.readBool(opts.strict_bool) },
        .string => .{ .string = try reader.readString() },
        .uint64 => .{ .uint64 = try reader.readInt(u64) },
        .int64 => .{ .int64 = try reader.readInt(i64) },
        .float64 => .{ .float64 = try reader.readF64() },
        .array => {
            const elem_raw = try reader.readInt(u32);
            const elem_type = std.enums.fromInt(GgufType, elem_raw) orelse return error.InvalidMetadataType;
            const arr_len = try reader.readInt(u64);
            const start = reader.pos;
            try skipArrayElements(reader, elem_type, arr_len, 1, opts);
            return .{ .array = .{
                .elem_type = elem_type,
                .len = arr_len,
                .raw_bytes = reader.buf[start..reader.pos],
            } };
        },
    };
}

/// Zero-copy parsed GGUF v2/v3 file (either `mmap`-backed via `open` or buffer-backed via `parseBuffer`).
pub const GgufFile = struct {
    allocator: Allocator,
    buf: []const u8,
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,
    version: u32 = 0,
    header_tensor_count: u64 = 0,
    alignment: u32 = GGUF_DEFAULT_ALIGNMENT,
    data_offset: usize = 0,
    metadata: std.StringHashMapUnmanaged(MetadataValue) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,

    /// Parse a GGUF v2 or v3 binary image from an in-memory or `mmap`ped byte slice.
    pub fn parseBuffer(allocator: Allocator, buf: []const u8) GgufError!GgufFile {
        return parseBufferWithOptions(allocator, buf, .{});
    }

    /// Parse only the GGUF v2/v3 header and metadata KV table from a byte slice without
    /// parsing tensor descriptors or payload bounds. Safe for GGUF files carrying tensor
    /// quantization types outside `GgmlType` when only metadata (e.g. tokenizer, chat template)
    /// is needed.
    pub fn parseMetadataBuffer(allocator: Allocator, buf: []const u8) GgufError!GgufFile {
        return parseMetadataBufferWithOptions(allocator, buf, .{});
    }

    /// Parse only the GGUF v2/v3 header and metadata KV table with explicit options.
    pub fn parseMetadataBufferWithOptions(allocator: Allocator, buf: []const u8, opts: ParseOptions) GgufError!GgufFile {
        var reader: BinaryReader = .{ .buf = buf };
        const parsed = try parseHeaderAndMetadata(allocator, buf, opts, &reader, false);
        return parsed.file;
    }

    const ParsedHeaderMeta = struct {
        file: GgufFile,
        tensor_count: usize,
    };

    fn parseHeaderAndMetadata(
        allocator: Allocator,
        buf: []const u8,
        opts: ParseOptions,
        reader: *BinaryReader,
        check_tensors: bool,
    ) GgufError!ParsedHeaderMeta {
        if (buf.len < HEADER_BYTES) return error.InvalidHeader;

        const capped_by_limit = if (opts.max_metadata_bytes) |lim| blk: {
            if (lim < HEADER_BYTES) return error.MetadataLimitExceeded;
            if (buf.len > lim) {
                reader.buf = buf[0..lim];
                break :blk true;
            }
            break :blk false;
        } else false;

        const magic = try reader.readInt(u32);
        if (magic != GGUF_MAGIC) return error.InvalidMagic;

        const version = try reader.readInt(u32);
        if (version < GGUF_VERSION_MIN or version > GGUF_VERSION_MAX) return error.UnsupportedVersion;

        const tensor_count_u64 = try reader.readInt(u64);
        const kv_count_u64 = try reader.readInt(u64);

        if (opts.max_kv_count) |max_kv| {
            if (kv_count_u64 > max_kv) return error.MetadataLimitExceeded;
        }

        // Quick feasibility checks before looping/allocating.
        if (kv_count_u64 > reader.remaining() / 12) {
            return if (capped_by_limit) error.MetadataLimitExceeded else error.TruncatedFile;
        }
        // Use the uncapped full-buffer remaining length so metadata byte caps do not falsely
        // reject tensor tables that live past `max_metadata_bytes`.
        if (check_tensors and tensor_count_u64 > (buf.len - reader.pos) / 24) return error.TruncatedFile;
        const tensor_count: usize = if (check_tensors) @intCast(tensor_count_u64) else 0;
        const kv_count: usize = @intCast(kv_count_u64);

        var self: GgufFile = .{
            .allocator = allocator,
            .buf = buf,
            .version = version,
            .header_tensor_count = tensor_count_u64,
        };
        errdefer self.deinitMapsOnly();

        if (kv_count > 0) {
            const kv_cap = std.math.cast(u32, kv_count) orelse return error.Overflow;
            self.metadata.ensureTotalCapacity(allocator, kv_cap) catch return error.OutOfMemory;
        }

        // 1. Parse metadata KV table strictly inside `reader.buf` (capped to `max_metadata_bytes` when set).
        for (0..kv_count) |_| {
            const key = reader.readString() catch |err| {
                if (err == error.TruncatedFile and capped_by_limit) return error.MetadataLimitExceeded;
                return err;
            };
            if (opts.reject_nul_in_names and std.mem.indexOfScalar(u8, key, 0) != null) return error.InvalidHeader;
            const val_type_raw = reader.readInt(u32) catch |err| {
                if (err == error.TruncatedFile and capped_by_limit) return error.MetadataLimitExceeded;
                return err;
            };
            const val_type = std.enums.fromInt(GgufType, val_type_raw) orelse return error.InvalidMetadataType;
            const val = parseValue(reader, val_type, opts) catch |err| {
                if (err == error.TruncatedFile and capped_by_limit) return error.MetadataLimitExceeded;
                return err;
            };

            if (std.mem.eql(u8, key, "general.alignment")) {
                switch (val) {
                    .uint32 => |a| {
                        if (!isPowerOfTwo(a)) return error.InvalidAlignment;
                        self.alignment = a;
                    },
                    else => return error.InvalidAlignment,
                }
            }

            if (self.metadata.contains(key)) {
                switch (opts.duplicate_keys) {
                    .error_on_dup => return error.DuplicateKey,
                    .last_wins => {},
                }
            }
            self.metadata.put(allocator, key, val) catch return error.OutOfMemory;
        }

        // Restore full buffer slice for subsequent tensor table parsing (if any).
        reader.buf = buf;
        return .{ .file = self, .tensor_count = tensor_count };
    }

    /// Parse a GGUF v2 or v3 binary image with explicit compatibility options.
    pub fn parseBufferWithOptions(allocator: Allocator, buf: []const u8, opts: ParseOptions) GgufError!GgufFile {
        var reader: BinaryReader = .{ .buf = buf };
        const parsed = try parseHeaderAndMetadata(allocator, buf, opts, &reader, true);
        var self = parsed.file;
        errdefer self.deinitMapsOnly();
        const tensor_count = parsed.tensor_count;

        // Re-check tensor_count against remaining bytes after metadata before reserving tensor map.
        if (tensor_count > reader.remaining() / 24) return error.TruncatedFile;
        if (tensor_count > 0) {
            const tensor_cap = std.math.cast(u32, tensor_count) orelse return error.Overflow;
            self.tensors.ensureTotalCapacity(allocator, tensor_cap) catch return error.OutOfMemory;
        }

        // 2. Parse tensor info table.
        const dim_limit: usize = @min(@as(usize, opts.max_dims), MAX_GGUF_BUFFER_DIMS);
        for (0..tensor_count) |_| {
            const name = try reader.readString();
            if (opts.reject_nul_in_names and std.mem.indexOfScalar(u8, name, 0) != null) return error.InvalidHeader;
            const n_dims = try reader.readInt(u32);
            if (n_dims > dim_limit or (n_dims == 0 and !opts.allow_scalar_tensors)) return error.InvalidTensorDims;

            var dims: [MAX_GGUF_BUFFER_DIMS]u64 = @splat(0);
            for (0..n_dims) |d_idx| {
                dims[d_idx] = try reader.readInt(u64);
            }

            const ggml_raw = try reader.readInt(u32);
            const ggml_type = std.enums.fromInt(GgmlType, ggml_raw) orelse return error.InvalidTensorType;
            const offset = try reader.readInt(u64);
            if (n_dims == 0 and ggml_type.blockSize() != 1) return error.InvalidTensorDims;
            const byte_len: usize = if (n_dims == 0)
                ggml_type.blockBytes()
            else
                try tensorByteLenMax(ggml_type, dims[0..n_dims], dim_limit);

            if (self.tensors.contains(name)) return error.DuplicateTensor;

            const info: TensorInfo = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = ggml_type,
                .offset = offset,
                .byte_len = byte_len,
            };
            self.tensors.put(allocator, name, info) catch return error.OutOfMemory;
        }

        // 3. Compute aligned tensor data base offset.
        const aligned_pos = try alignUpChecked(usize, reader.pos, self.alignment);
        if (tensor_count > 0) {
            if (aligned_pos > buf.len) return error.TruncatedFile;
            self.data_offset = aligned_pos;
        } else {
            self.data_offset = if (aligned_pos <= buf.len) aligned_pos else reader.pos;
        }

        // 4. Validate every tensor's payload bounds with overflow-checked arithmetic.
        var t_it = self.tensors.valueIterator();
        while (t_it.next()) |t| {
            const off_usize = std.math.cast(usize, t.offset) orelse return error.InvalidTensorBounds;
            const abs_start = std.math.add(usize, self.data_offset, off_usize) catch return error.InvalidTensorBounds;
            const abs_end = std.math.add(usize, abs_start, t.byte_len) catch return error.InvalidTensorBounds;
            if (abs_end > buf.len) return error.InvalidTensorBounds;
        }

        return self;
    }

    fn mapFsopenErr(err: fsopen.Error) GgufError {
        return switch (err) {
            fsopen.Error.OutOfMemory => error.OutOfMemory,
            fsopen.Error.NotRegular => error.NotRegularFile,
            fsopen.Error.TooLarge => error.Overflow,
            fsopen.Error.NotFound, fsopen.Error.AccessDenied, fsopen.Error.NotDir, fsopen.Error.IsSymlink, fsopen.Error.PathEscape => error.OpenFailed,
            fsopen.Error.Changed, fsopen.Error.ReadOnlyFs, fsopen.Error.NoSpace, fsopen.Error.FileSizeLimit, fsopen.Error.Io => error.MmapFailed,
        };
    }

    /// Open and zero-copy `mmap(PROT_READ, MAP_PRIVATE)` a `.gguf` file on disk.
    pub fn open(allocator: Allocator, path: []const u8) GgufError!GgufFile {
        var mapped = fsopen.mapReadOnly(allocator, fsopen.CWD, path, .{
            .source = .typed,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| return mapFsopenErr(err);
        errdefer mapped.close();

        if (mapped.data.len < HEADER_BYTES) return error.InvalidHeader;

        var file = try parseBuffer(allocator, mapped.data);
        file.mapped = mapped.data;
        return file;
    }

    /// Open and zero-copy `mmap` a `.gguf` file on disk, parsing only its header and metadata KV table.
    pub fn openMetadata(allocator: Allocator, path: []const u8, opts: ParseOptions) GgufError!GgufFile {
        var mapped = fsopen.mapReadOnly(allocator, fsopen.CWD, path, .{
            .source = .typed,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| return mapFsopenErr(err);
        errdefer mapped.close();

        if (mapped.data.len < HEADER_BYTES) return error.InvalidHeader;

        var file = try parseMetadataBufferWithOptions(allocator, mapped.data, opts);
        file.mapped = mapped.data;
        return file;
    }

    /// Open and zero-copy `mmap` a single-component `.gguf` entry inside an already-anchored
    /// directory (`fsopen` `.entry` policy, supporting HF Hub snapshot blob symlinks), parsing
    /// only its header and metadata KV table.
    pub fn openMetadataAt(allocator: Allocator, dir_fd: fsopen.Fd, name: []const u8, opts: ParseOptions) GgufError!GgufFile {
        var mapped = fsopen.mapReadOnly(allocator, dir_fd, name, .{
            .source = .entry,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| return mapFsopenErr(err);
        errdefer mapped.close();

        if (mapped.data.len < HEADER_BYTES) return error.InvalidHeader;

        var file = try parseMetadataBufferWithOptions(allocator, mapped.data, opts);
        file.mapped = mapped.data;
        return file;
    }

    fn deinitMapsOnly(self: *GgufFile) void {
        self.metadata.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.metadata = .empty;
        self.tensors = .empty;
    }

    /// Release metadata/tensor maps and `munmap` if opened via `open`.
    pub fn deinit(self: *GgufFile) void {
        self.deinitMapsOnly();
        if (self.mapped) |m| {
            if (m.len > 0) std.posix.munmap(m);
            self.mapped = null;
        }
        self.buf = &.{};
    }

    pub fn tensorCount(self: *const GgufFile) usize {
        return self.tensors.count();
    }

    /// Tensor count declared in the GGUF header (populated for both `open` and `openMetadata`).
    pub fn headerTensorCount(self: *const GgufFile) u64 {
        return self.header_tensor_count;
    }

    pub fn metadataCount(self: *const GgufFile) usize {
        return self.metadata.count();
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn tensorBytes(self: *const GgufFile, name: []const u8) ?[]const u8 {
        const info = self.tensors.get(name) orelse return null;
        const start = self.data_offset + @as(usize, @intCast(info.offset));
        return self.buf[start .. start + info.byte_len];
    }

    pub fn getMetadata(self: *const GgufFile, key: []const u8) ?MetadataValue {
        return self.metadata.get(key);
    }

    fn recordTypeMismatch(
        diag: ?*MetadataDiag,
        key: []const u8,
        expected: GgufType,
        expected_elem: ?GgufType,
        val: MetadataValue,
    ) void {
        if (diag) |d| {
            const actual_elem: ?GgufType = switch (val) {
                .array => |arr| arr.elem_type,
                else => null,
            };
            d.setTypeMismatch(key, expected, expected_elem, val.ggufType(), actual_elem);
        }
    }

    /// Strict optional scalar getters: return `null` ONLY when `key` is absent; return
    /// `error.InvalidMetadataType` (never `null`) and populate `diag` naming `(key, expected, actual)`
    /// when `key` is present with a different GGUF type.
    pub fn getMetadataStringStrict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?[]const u8 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .string => |s| s,
            else => {
                recordTypeMismatch(diag, key, .string, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    pub fn getMetadataU32Strict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?u32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .uint32 => |v| v,
            else => {
                recordTypeMismatch(diag, key, .uint32, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    pub fn getMetadataI32Strict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?i32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .int32 => |v| v,
            else => {
                recordTypeMismatch(diag, key, .int32, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    pub fn getMetadataU64Strict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?u64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .uint64 => |v| v,
            else => {
                recordTypeMismatch(diag, key, .uint64, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    pub fn getMetadataI64Strict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?i64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .int64 => |v| v,
            else => {
                recordTypeMismatch(diag, key, .int64, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    pub fn getMetadataF32Strict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?f32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .float32 => |v| v,
            else => {
                recordTypeMismatch(diag, key, .float32, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    pub fn getMetadataF64Strict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?f64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .float64 => |v| v,
            else => {
                recordTypeMismatch(diag, key, .float64, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    pub fn getMetadataBoolStrict(self: *const GgufFile, key: []const u8, diag: ?*MetadataDiag) GgufError!?bool {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .bool_ => |v| v,
            else => {
                recordTypeMismatch(diag, key, .bool_, null, val);
                return error.InvalidMetadataType;
            },
        };
    }

    /// Strict optional array lookup: returns `null` ONLY when `key` is absent; returns
    /// `error.InvalidMetadataType` and populates `diag` naming `(key, array<expected_elem>, actual)`
    /// when `key` is not an array or has a different element type.
    pub fn getMetadataArrayStrict(
        self: *const GgufFile,
        key: []const u8,
        expected_elem: GgufType,
        diag: ?*MetadataDiag,
    ) GgufError!?ArrayInfo {
        const val = self.metadata.get(key) orelse return null;
        switch (val) {
            .array => |arr| {
                if (arr.elem_type != expected_elem) {
                    recordTypeMismatch(diag, key, .array, expected_elem, val);
                    return error.InvalidMetadataType;
                }
                return arr;
            },
            else => {
                recordTypeMismatch(diag, key, .array, expected_elem, val);
                return error.InvalidMetadataType;
            },
        }
    }

    fn readFixedArrayAlloc(
        self: *const GgufFile,
        comptime T: type,
        comptime expected_elem: GgufType,
        allocator: Allocator,
        key: []const u8,
        diag: ?*MetadataDiag,
    ) GgufError!?[]T {
        const arr = (try self.getMetadataArrayStrict(key, expected_elem, diag)) orelse return null;
        var it = try FixedArrayIterator(T).init(arr);
        const count: usize = @intCast(arr.len);
        const out = allocator.alloc(T, count) catch return error.OutOfMemory;
        errdefer allocator.free(out);
        for (out) |*slot| {
            slot.* = (try it.next()) orelse return error.TruncatedFile;
        }
        return out;
    }

    /// Strict allocating numeric/bool array getters: return `null` ONLY when `key` is absent;
    /// return `error.InvalidMetadataType` (never `null`) and populate `diag` naming the key
    /// when `key` is stored as a non-array or an array of any other element type.
    pub fn getMetadataU64Array(self: *const GgufFile, allocator: Allocator, key: []const u8, diag: ?*MetadataDiag) GgufError!?[]u64 {
        return self.readFixedArrayAlloc(u64, .uint64, allocator, key, diag);
    }

    pub fn getMetadataI64Array(self: *const GgufFile, allocator: Allocator, key: []const u8, diag: ?*MetadataDiag) GgufError!?[]i64 {
        return self.readFixedArrayAlloc(i64, .int64, allocator, key, diag);
    }

    pub fn getMetadataU32Array(self: *const GgufFile, allocator: Allocator, key: []const u8, diag: ?*MetadataDiag) GgufError!?[]u32 {
        return self.readFixedArrayAlloc(u32, .uint32, allocator, key, diag);
    }

    pub fn getMetadataI32Array(self: *const GgufFile, allocator: Allocator, key: []const u8, diag: ?*MetadataDiag) GgufError!?[]i32 {
        return self.readFixedArrayAlloc(i32, .int32, allocator, key, diag);
    }

    pub fn getMetadataBoolArray(self: *const GgufFile, allocator: Allocator, key: []const u8, diag: ?*MetadataDiag) GgufError!?[]bool {
        return self.readFixedArrayAlloc(bool, .bool_, allocator, key, diag);
    }

    pub fn getMetadataF32Array(self: *const GgufFile, allocator: Allocator, key: []const u8, diag: ?*MetadataDiag) GgufError!?[]f32 {
        return self.readFixedArrayAlloc(f32, .float32, allocator, key, diag);
    }

    /// Lossy scalar getters kept for backward compatibility (return `null` for both missing
    /// keys and wrong types). Prefer `getMetadata*Strict` whenever a wrong type must not fall
    /// through to a default.
    pub fn getMetadataString(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn getMetadataU32(self: *const GgufFile, key: []const u8) ?u32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .uint32 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataU64(self: *const GgufFile, key: []const u8) ?u64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .uint64 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataI32(self: *const GgufFile, key: []const u8) ?i32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .int32 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataF32(self: *const GgufFile, key: []const u8) ?f32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .float32 => |v| v,
            else => null,
        };
    }

    pub fn getMetadataBool(self: *const GgufFile, key: []const u8) ?bool {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .bool_ => |v| v,
            else => null,
        };
    }
};

/// Metadata value variants supported by `GgufWriter`.
pub const MetadataEntryValue = union(enum) {
    string: []const u8,
    u32: u32,
    f32: f32,
    bool_: bool,
    u64: u64,
    i32: i32,
    i64: i64,
    f64: f64,
    string_array: []const []const u8,
    u64_array: []const u64,
    i64_array: []const i64,
    u32_array: []const u32,
    i32_array: []const i32,
    bool_array: []const bool,
    f32_array: []const f32,
};

pub const MetadataEntry = struct {
    key: []const u8,
    value: MetadataEntryValue,
};

pub const TensorSpec = struct {
    name: []const u8,
    dims: []const u64,
    ggml_type: GgmlType,
    data: []const u8,
};

const OwnedMetadataEntry = struct {
    key: []u8,
    value: OwnedMetadataValue,

    fn deinit(self: *OwnedMetadataEntry, allocator: Allocator) void {
        allocator.free(self.key);
        switch (self.value) {
            .string => |s| allocator.free(s),
            .string_array => |arr| {
                for (arr) |s| allocator.free(s);
                allocator.free(arr);
            },
            .u64_array => |arr| allocator.free(arr),
            .i64_array => |arr| allocator.free(arr),
            .u32_array => |arr| allocator.free(arr),
            .i32_array => |arr| allocator.free(arr),
            .bool_array => |arr| allocator.free(arr),
            .f32_array => |arr| allocator.free(arr),
            else => {},
        }
    }
};

const OwnedMetadataValue = union(enum) {
    string: []u8,
    u32: u32,
    f32: f32,
    bool_: bool,
    u64: u64,
    i32: i32,
    i64: i64,
    f64: f64,
    string_array: [][]u8,
    u64_array: []u64,
    i64_array: []i64,
    u32_array: []u32,
    i32_array: []i32,
    bool_array: []bool,
    f32_array: []f32,
};

const OwnedTensorSpec = struct {
    name: []u8,
    n_dims: u32,
    dims: [MAX_GGUF_DIMS]u64,
    ggml_type: GgmlType,
    data: []const u8,
};

fn writeGgufString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeInt(u64, @intCast(s.len), .little);
    try w.writeAll(s);
}

fn writeOwnedMetadata(w: *std.Io.Writer, entry: OwnedMetadataEntry) std.Io.Writer.Error!void {
    try writeGgufString(w, entry.key);
    switch (entry.value) {
        .string => |s| {
            try w.writeInt(u32, @intFromEnum(GgufType.string), .little);
            try writeGgufString(w, s);
        },
        .u32 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.uint32), .little);
            try w.writeInt(u32, v, .little);
        },
        .f32 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.float32), .little);
            try w.writeInt(u32, @bitCast(v), .little);
        },
        .bool_ => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.bool_), .little);
            try w.writeByte(if (v) 1 else 0);
        },
        .u64 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.uint64), .little);
            try w.writeInt(u64, v, .little);
        },
        .i32 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.int32), .little);
            try w.writeInt(i32, v, .little);
        },
        .i64 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.int64), .little);
            try w.writeInt(i64, v, .little);
        },
        .f64 => |v| {
            try w.writeInt(u32, @intFromEnum(GgufType.float64), .little);
            try w.writeInt(u64, @bitCast(v), .little);
        },
        .string_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.string), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |s| try writeGgufString(w, s);
        },
        .u64_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.uint64), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |v| try w.writeInt(u64, v, .little);
        },
        .i64_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.int64), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |v| try w.writeInt(i64, v, .little);
        },
        .u32_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.uint32), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |v| try w.writeInt(u32, v, .little);
        },
        .i32_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.int32), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |v| try w.writeInt(i32, v, .little);
        },
        .bool_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.bool_), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |v| try w.writeByte(if (v) 1 else 0);
        },
        .f32_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.float32), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |v| try w.writeInt(u32, @bitCast(v), .little);
        },
    }
}

/// Deterministic GGUF v3 binary serializer with exact alignment padding (default 32 bytes).
pub const GgufWriter = struct {
    allocator: Allocator,
    alignment: u32 = GGUF_DEFAULT_ALIGNMENT,
    metadata: std.ArrayListUnmanaged(OwnedMetadataEntry) = .empty,
    tensors: std.ArrayListUnmanaged(OwnedTensorSpec) = .empty,

    pub fn init(allocator: Allocator) GgufWriter {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *GgufWriter) void {
        for (self.metadata.items) |*m| m.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
        for (self.tensors.items) |t| self.allocator.free(t.name);
        self.tensors.deinit(self.allocator);
    }

    pub fn addMetadata(self: *GgufWriter, entry: MetadataEntry) GgufError!void {
        for (self.metadata.items) |existing| {
            if (std.mem.eql(u8, existing.key, entry.key)) return error.DuplicateKey;
        }
        if (std.mem.eql(u8, entry.key, "general.alignment")) {
            switch (entry.value) {
                .u32 => |a| {
                    if (!isPowerOfTwo(a)) return error.InvalidAlignment;
                },
                else => return error.InvalidAlignment,
            }
        }

        const owned_key = self.allocator.dupe(u8, entry.key) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_key);

        const owned_val: OwnedMetadataValue = switch (entry.value) {
            .string => |s| .{ .string = self.allocator.dupe(u8, s) catch return error.OutOfMemory },
            .u32 => |v| .{ .u32 = v },
            .f32 => |v| .{ .f32 = v },
            .bool_ => |v| .{ .bool_ = v },
            .u64 => |v| .{ .u64 = v },
            .i32 => |v| .{ .i32 = v },
            .i64 => |v| .{ .i64 = v },
            .f64 => |v| .{ .f64 = v },
            .string_array => |arr| blk: {
                const dup = self.allocator.alloc([]u8, arr.len) catch return error.OutOfMemory;
                var filled: usize = 0;
                errdefer {
                    for (dup[0..filled]) |s| self.allocator.free(s);
                    self.allocator.free(dup);
                }
                for (arr, 0..) |s, idx| {
                    dup[idx] = self.allocator.dupe(u8, s) catch return error.OutOfMemory;
                    filled = idx + 1;
                }
                break :blk .{ .string_array = dup };
            },
            .u64_array => |arr| .{ .u64_array = self.allocator.dupe(u64, arr) catch return error.OutOfMemory },
            .i64_array => |arr| .{ .i64_array = self.allocator.dupe(i64, arr) catch return error.OutOfMemory },
            .u32_array => |arr| .{ .u32_array = self.allocator.dupe(u32, arr) catch return error.OutOfMemory },
            .i32_array => |arr| .{ .i32_array = self.allocator.dupe(i32, arr) catch return error.OutOfMemory },
            .bool_array => |arr| .{ .bool_array = self.allocator.dupe(bool, arr) catch return error.OutOfMemory },
            .f32_array => |arr| .{ .f32_array = self.allocator.dupe(f32, arr) catch return error.OutOfMemory },
        };
        errdefer switch (owned_val) {
            .string => |s| self.allocator.free(s),
            .string_array => |arr| {
                for (arr) |s| self.allocator.free(s);
                self.allocator.free(arr);
            },
            .u64_array => |arr| self.allocator.free(arr),
            .i64_array => |arr| self.allocator.free(arr),
            .u32_array => |arr| self.allocator.free(arr),
            .i32_array => |arr| self.allocator.free(arr),
            .bool_array => |arr| self.allocator.free(arr),
            .f32_array => |arr| self.allocator.free(arr),
            else => {},
        };

        self.metadata.append(self.allocator, .{
            .key = owned_key,
            .value = owned_val,
        }) catch return error.OutOfMemory;
    }

    pub fn addMetadataString(self: *GgufWriter, key: []const u8, val: []const u8) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .string = val } });
    }

    pub fn addMetadataU32(self: *GgufWriter, key: []const u8, val: u32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .u32 = val } });
    }

    pub fn addMetadataI32(self: *GgufWriter, key: []const u8, val: i32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .i32 = val } });
    }

    pub fn addMetadataU64(self: *GgufWriter, key: []const u8, val: u64) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .u64 = val } });
    }

    pub fn addMetadataI64(self: *GgufWriter, key: []const u8, val: i64) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .i64 = val } });
    }

    pub fn addMetadataF32(self: *GgufWriter, key: []const u8, val: f32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .f32 = val } });
    }

    pub fn addMetadataF64(self: *GgufWriter, key: []const u8, val: f64) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .f64 = val } });
    }

    pub fn addMetadataBool(self: *GgufWriter, key: []const u8, val: bool) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .bool_ = val } });
    }

    pub fn addMetadataStringArray(self: *GgufWriter, key: []const u8, val: []const []const u8) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .string_array = val } });
    }

    pub fn addMetadataU64Array(self: *GgufWriter, key: []const u8, val: []const u64) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .u64_array = val } });
    }

    pub fn addMetadataI64Array(self: *GgufWriter, key: []const u8, val: []const i64) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .i64_array = val } });
    }

    pub fn addMetadataU32Array(self: *GgufWriter, key: []const u8, val: []const u32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .u32_array = val } });
    }

    pub fn addMetadataI32Array(self: *GgufWriter, key: []const u8, val: []const i32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .i32_array = val } });
    }

    pub fn addMetadataBoolArray(self: *GgufWriter, key: []const u8, val: []const bool) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .bool_array = val } });
    }

    pub fn addMetadataF32Array(self: *GgufWriter, key: []const u8, val: []const f32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .f32_array = val } });
    }

    pub fn addTensor(self: *GgufWriter, spec: TensorSpec) GgufError!void {
        for (self.tensors.items) |existing| {
            if (std.mem.eql(u8, existing.name, spec.name)) return error.DuplicateTensor;
        }
        const expected = try tensorByteLen(spec.ggml_type, spec.dims);
        if (spec.data.len != expected) return error.TensorSizeMismatch;

        const owned_name = self.allocator.dupe(u8, spec.name) catch return error.OutOfMemory;
        errdefer self.allocator.free(owned_name);

        var dims_copy: [MAX_GGUF_DIMS]u64 = @splat(0);
        for (spec.dims, 0..) |d_val, idx| {
            dims_copy[idx] = d_val;
        }

        self.tensors.append(self.allocator, .{
            .name = owned_name,
            .n_dims = @intCast(spec.dims.len),
            .dims = dims_copy,
            .ggml_type = spec.ggml_type,
            .data = spec.data,
        }) catch return error.OutOfMemory;
    }

    /// Serialize into a complete, aligned GGUF v3 binary buffer.
    pub fn toBytes(self: *const GgufWriter, allocator: Allocator) ![]u8 {
        var effective_alignment: u32 = self.alignment;
        var has_alignment_kv = false;
        for (self.metadata.items) |m| {
            if (std.mem.eql(u8, m.key, "general.alignment")) {
                has_alignment_kv = true;
                switch (m.value) {
                    .u32 => |a| effective_alignment = a,
                    else => return error.InvalidAlignment,
                }
            }
        }
        if (!isPowerOfTwo(effective_alignment)) return error.InvalidAlignment;

        const emit_auto_alignment = !has_alignment_kv and effective_alignment != GGUF_DEFAULT_ALIGNMENT;
        const kv_count: u64 = @as(u64, @intCast(self.metadata.items.len)) + (if (emit_auto_alignment) @as(u64, 1) else 0);

        // 1. Precompute relative tensor offsets (each aligned to `effective_alignment`).
        const offsets = try allocator.alloc(u64, self.tensors.items.len);
        defer allocator.free(offsets);

        var rel_offset: u64 = 0;
        for (self.tensors.items, 0..) |t, idx| {
            offsets[idx] = rel_offset;
            const padded = try alignUpChecked(u64, @intCast(t.data.len), effective_alignment);
            rel_offset = std.math.add(u64, rel_offset, padded) catch return error.Overflow;
        }
        const total_payload_bytes: usize = std.math.cast(usize, rel_offset) orelse return error.Overflow;

        // 2. Serialize header, metadata KVs, and tensor info entries.
        var aw: std.Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        const w = &aw.writer;

        try w.writeInt(u32, GGUF_MAGIC, .little);
        try w.writeInt(u32, GGUF_VERSION_MAX, .little);
        try w.writeInt(u64, @intCast(self.tensors.items.len), .little);
        try w.writeInt(u64, kv_count, .little);

        for (self.metadata.items) |m| {
            try writeOwnedMetadata(w, m);
        }
        if (emit_auto_alignment) {
            try writeGgufString(w, "general.alignment");
            try w.writeInt(u32, @intFromEnum(GgufType.uint32), .little);
            try w.writeInt(u32, effective_alignment, .little);
        }

        for (self.tensors.items, 0..) |t, idx| {
            try writeGgufString(w, t.name);
            try w.writeInt(u32, t.n_dims, .little);
            for (0..t.n_dims) |d_idx| {
                try w.writeInt(u64, t.dims[d_idx], .little);
            }
            try w.writeInt(u32, @intFromEnum(t.ggml_type), .little);
            try w.writeInt(u64, offsets[idx], .little);
        }

        // 3. Assemble aligned output buffer with zero padding between header and tensors, and between tensors.
        const header_raw_len = aw.written().len;
        const data_offset = try alignUpChecked(usize, header_raw_len, effective_alignment);
        const total_bytes = std.math.add(usize, data_offset, total_payload_bytes) catch return error.Overflow;

        const out = try allocator.alloc(u8, total_bytes);
        errdefer allocator.free(out);

        @memcpy(out[0..header_raw_len], aw.written());
        @memset(out[header_raw_len..data_offset], 0);

        for (self.tensors.items, 0..) |t, idx| {
            const start = data_offset + @as(usize, @intCast(offsets[idx]));
            const end = start + t.data.len;
            const padded_len = try alignUpChecked(usize, t.data.len, effective_alignment);
            @memcpy(out[start..end], t.data);
            @memset(out[end .. start + padded_len], 0);
        }

        return out;
    }

    /// Serialize and atomically write a GGUF v3 file to disk via `fsopen.replaceFile`.
    pub fn writeToFile(self: *const GgufWriter, allocator: Allocator, io: std.Io, path: []const u8) !void {
        _ = io;
        const bytes = try self.toBytes(allocator);
        defer allocator.free(bytes);
        try fsopen.replaceFile(allocator, fsopen.CWD, path, bytes, .{
            .source = .output,
            .max_bytes = 0,
        });
    }
};

test "error-path: GgufFile.parseBufferWithOptions" {
    const qsgate = @import("qsgate");
    var raw: std.ArrayListUnmanaged(u8) = .empty;
    defer raw.deinit(std.testing.allocator);
    const putU32 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), a: Allocator, v: u32) !void {
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(u32, &tmp, v, .little);
            try b.appendSlice(a, &tmp);
        }
    }.run;
    const putU64 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), a: Allocator, v: u64) !void {
            var tmp: [8]u8 = undefined;
            std.mem.writeInt(u64, &tmp, v, .little);
            try b.appendSlice(a, &tmp);
        }
    }.run;
    try raw.appendSlice(std.testing.allocator, "GGUF");
    try putU32(&raw, std.testing.allocator, 3);
    try putU64(&raw, std.testing.allocator, 1); // 1 0-d scalar F32 tensor
    try putU64(&raw, std.testing.allocator, 3); // 2 duplicate u32 + 1 string array
    inline for (.{ @as(u32, 1), @as(u32, 2) }) |v| {
        try putU64(&raw, std.testing.allocator, 1);
        try raw.append(std.testing.allocator, 'k');
        try putU32(&raw, std.testing.allocator, @intFromEnum(GgufType.uint32));
        try putU32(&raw, std.testing.allocator, v);
    }
    try putU64(&raw, std.testing.allocator, 2);
    try raw.appendSlice(std.testing.allocator, "vs");
    try putU32(&raw, std.testing.allocator, @intFromEnum(GgufType.array));
    try putU32(&raw, std.testing.allocator, @intFromEnum(GgufType.string));
    try putU64(&raw, std.testing.allocator, 2);
    try putU64(&raw, std.testing.allocator, 1);
    try raw.append(std.testing.allocator, 'a');
    try putU64(&raw, std.testing.allocator, 2);
    try raw.appendSlice(std.testing.allocator, "bc");
    try putU64(&raw, std.testing.allocator, 1);
    try raw.append(std.testing.allocator, 't');
    try putU32(&raw, std.testing.allocator, 0); // 0-d scalar
    try putU32(&raw, std.testing.allocator, @intFromEnum(GgmlType.f32));
    try putU64(&raw, std.testing.allocator, 0);
    while (raw.items.len % 32 != 0) try raw.append(std.testing.allocator, 0);
    try putU32(&raw, std.testing.allocator, 0x3f800000);

    const opts: ParseOptions = .{
        .duplicate_keys = .last_wins,
        .allow_scalar_tensors = true,
        .max_array_depth = 1,
        .strict_bool = false,
        .reject_nul_in_names = true,
    };
    const runs = try qsgate.run(struct {
        fn runParse(a: Allocator, bytes: []const u8, o: ParseOptions) !void {
            var gf = try GgufFile.parseBufferWithOptions(a, bytes, o);
            defer gf.deinit();
            try std.testing.expectEqual(@as(u32, 2), gf.getMetadataU32("k").?);
            const arr = gf.getMetadata("vs").?.array;
            var it = try arr.stringIterator();
            try std.testing.expectEqualStrings("a", (try it.next()).?);
            try std.testing.expectEqualStrings("bc", (try it.next()).?);
            try std.testing.expect((try it.next()) == null);
            try std.testing.expectEqual(@as(u32, 0), gf.getTensor("t").?.n_dims);
        }
    }.runParse, .{ raw.items, opts });
    try std.testing.expect(runs >= 2);
    const bad_arr: ArrayInfo = .{ .elem_type = .uint32, .len = 0, .raw_bytes = &.{} };
    try std.testing.expectError(error.InvalidMetadataType, bad_arr.stringIterator());

    // 5-D tensor is refused under default 4-D limit and accepted when max_dims = 8.
    var raw5: std.ArrayListUnmanaged(u8) = .empty;
    defer raw5.deinit(std.testing.allocator);
    try raw5.appendSlice(std.testing.allocator, "GGUF");
    try putU32(&raw5, std.testing.allocator, 3);
    try putU64(&raw5, std.testing.allocator, 1);
    try putU64(&raw5, std.testing.allocator, 0);
    try putU64(&raw5, std.testing.allocator, 2);
    try raw5.appendSlice(std.testing.allocator, "t5");
    try putU32(&raw5, std.testing.allocator, 5);
    for (0..5) |_| try putU64(&raw5, std.testing.allocator, 1);
    try putU32(&raw5, std.testing.allocator, @intFromEnum(GgmlType.f32));
    try putU64(&raw5, std.testing.allocator, 0);
    while (raw5.items.len % 32 != 0) try raw5.append(std.testing.allocator, 0);
    try putU32(&raw5, std.testing.allocator, 0x3f800000);
    try std.testing.expectError(error.InvalidTensorDims, GgufFile.parseBuffer(std.testing.allocator, raw5.items));
    var gf5 = try GgufFile.parseBufferWithOptions(std.testing.allocator, raw5.items, .{ .max_dims = MAX_GGUF_BUFFER_DIMS });
    defer gf5.deinit();
    try std.testing.expectEqual(@as(u32, 5), gf5.getTensor("t5").?.n_dims);
}

test "GgufFile.parseMetadataBuffer tolerates unknown tensor types and reads typed arrays" {
    const a = std.testing.allocator;
    var w = GgufWriter.init(a);
    defer w.deinit();
    try w.addMetadataString("tokenizer.ggml.model", "llama");
    try w.addMetadataStringArray("tokenizer.ggml.tokens", &.{ "<unk>", "<s>", "▁hi" });
    try w.addMetadataI32Array("tokenizer.ggml.token_type", &.{ 2, 3, 1 });
    try w.addMetadataF32Array("tokenizer.ggml.scores", &.{ 0.0, -1.5, -2.25 });
    const dummy_f32 = [_]u8{ 0, 0, 0x80, 0x3f };
    try w.addTensor(.{
        .name = "w",
        .dims = &.{1},
        .ggml_type = .f32,
        .data = &dummy_f32,
    });
    const bytes = try w.toBytes(a);
    defer a.free(bytes);

    // Corrupt the tensor's ggml_type to an unenumerated quant ID (99): full parseBuffer
    // fails closed with InvalidTensorType, while parseMetadataBuffer succeeds cleanly.
    var mutated = try a.dupe(u8, bytes);
    defer a.free(mutated);
    // Find tensor descriptor ("w", n_dims=1, dim0=1, ggml_type=0) near header end.
    var full = try GgufFile.parseBuffer(a, bytes);
    defer full.deinit();
    // Overwrite the u32 ggml_type immediately preceding the u64 offset=0 before data_offset.
    // Tensor descriptor layout: len(8) + "w"(1) + n_dims(4) + dim0(8) + ggml_type(4) + offset(8) = 33 bytes.
    const desc_start = std.mem.indexOf(u8, mutated, "\x01\x00\x00\x00\x00\x00\x00\x00w\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00").?;
    std.mem.writeInt(u32, mutated[desc_start + 21 ..][0..4], 99, .little);

    try std.testing.expectError(error.InvalidTensorType, GgufFile.parseBuffer(a, mutated));

    var meta = try GgufFile.parseMetadataBuffer(a, mutated);
    defer meta.deinit();
    try std.testing.expectEqual(@as(usize, 0), meta.tensorCount());
    try std.testing.expectEqual(@as(u64, 1), meta.headerTensorCount());
    try std.testing.expectEqual(@as(u64, 1), full.headerTensorCount());
    try std.testing.expectEqualStrings("llama", meta.getMetadataString("tokenizer.ggml.model").?);

    var tok_it = try meta.getMetadata("tokenizer.ggml.tokens").?.array.stringIterator();
    try std.testing.expectEqualStrings("<unk>", (try tok_it.next()).?);
    try std.testing.expectEqualStrings("<s>", (try tok_it.next()).?);
    try std.testing.expectEqualStrings("▁hi", (try tok_it.next()).?);
    try std.testing.expect((try tok_it.next()) == null);

    var tt_it = try meta.getMetadata("tokenizer.ggml.token_type").?.array.i32Iterator();
    try std.testing.expectEqual(@as(i32, 2), (try tt_it.next()).?);
    try std.testing.expectEqual(@as(i32, 3), (try tt_it.next()).?);
    try std.testing.expectEqual(@as(i32, 1), (try tt_it.next()).?);
    try std.testing.expect((try tt_it.next()) == null);

    var sc_it = try meta.getMetadata("tokenizer.ggml.scores").?.array.f32Iterator();
    try std.testing.expectEqual(@as(f32, 0.0), (try sc_it.next()).?);
    try std.testing.expectEqual(@as(f32, -1.5), (try sc_it.next()).?);
    try std.testing.expectEqual(@as(f32, -2.25), (try sc_it.next()).?);
    try std.testing.expect((try sc_it.next()) == null);

    try std.testing.expectError(error.InvalidMetadataType, meta.getMetadata("tokenizer.ggml.tokens").?.array.i32Iterator());
    try std.testing.expectError(error.InvalidMetadataType, meta.getMetadata("tokenizer.ggml.tokens").?.array.f32Iterator());
}

test "error-path: GgufFile.parseMetadataBuffer" {
    const qsgate = @import("qsgate");
    var w = GgufWriter.init(std.testing.allocator);
    defer w.deinit();
    try w.addMetadataString("tokenizer.ggml.model", "gpt2");
    try w.addMetadataStringArray("tokenizer.ggml.tokens", &.{ "a", "b" });
    const bytes = try w.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(bytes);

    const runs = try qsgate.run(struct {
        fn go(a: Allocator, b: []const u8) !void {
            var gf = try GgufFile.parseMetadataBuffer(a, b);
            defer gf.deinit();
            try std.testing.expectEqualStrings("gpt2", gf.getMetadataString("tokenizer.ggml.model").?);
        }
    }.go, .{bytes});
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.InvalidHeader, GgufFile.parseMetadataBuffer(std.testing.allocator, "short"));
}

test "error-path: GgufFile.parseMetadataBufferWithOptions" {
    const qsgate = @import("qsgate");
    var w = GgufWriter.init(std.testing.allocator);
    defer w.deinit();
    try w.addMetadataString("k", "v");
    const bytes = try w.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(bytes);

    const opts: ParseOptions = .{ .duplicate_keys = .last_wins };
    const runs = try qsgate.run(struct {
        fn go(a: Allocator, b: []const u8, o: ParseOptions) !void {
            var gf = try GgufFile.parseMetadataBufferWithOptions(a, b, o);
            defer gf.deinit();
            try std.testing.expectEqualStrings("v", gf.getMetadataString("k").?);
        }
    }.go, .{ bytes, opts });
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.InvalidMagic, GgufFile.parseMetadataBufferWithOptions(std.testing.allocator, "BAD!00000000000000000000", opts));

    // Huge kv_count rejected by max_kv_count before any map capacity allocation.
    var huge_hdr: [64]u8 = @splat(0);
    @memcpy(huge_hdr[0..4], "GGUF");
    std.mem.writeInt(u32, huge_hdr[4..8], 3, .little);
    std.mem.writeInt(u64, huge_hdr[8..16], 0, .little);
    std.mem.writeInt(u64, huge_hdr[16..24], 1_000_000_000, .little);
    try std.testing.expectError(
        error.MetadataLimitExceeded,
        GgufFile.parseMetadataBufferWithOptions(std.testing.allocator, &huge_hdr, .{ .max_kv_count = 65_536 }),
    );
    // Metadata block exceeding max_metadata_bytes rejected with MetadataLimitExceeded.
    try std.testing.expectError(
        error.MetadataLimitExceeded,
        GgufFile.parseMetadataBufferWithOptions(std.testing.allocator, bytes, .{ .max_metadata_bytes = HEADER_BYTES + 4 }),
    );
}

test "error-path: GgufFile.openMetadata" {
    const qsgate = @import("qsgate");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var w = GgufWriter.init(std.testing.allocator);
    defer w.deinit();
    try w.addMetadataString("k", "v");
    const bytes = try w.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "m.gguf", .data = bytes });
    const full_path = try tmp.dir.realPathFileAlloc(std.testing.io, "m.gguf", std.testing.allocator);
    defer std.testing.allocator.free(full_path);

    const runs = try qsgate.run(struct {
        fn go(a: Allocator, p: []const u8) !void {
            var gf = try GgufFile.openMetadata(a, p, .{});
            defer gf.deinit();
            try std.testing.expectEqualStrings("v", gf.getMetadataString("k").?);
        }
    }.go, .{full_path});
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.OpenFailed, GgufFile.openMetadata(std.testing.allocator, "/nonexistent/gguf/file.gguf", .{}));
}

test "error-path: GgufFile.openMetadataAt" {
    const qsgate = @import("qsgate");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var w = GgufWriter.init(std.testing.allocator);
    defer w.deinit();
    try w.addMetadataString("k", "v");
    const bytes = try w.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "m.gguf", .data = bytes });

    const runs = try qsgate.run(struct {
        fn go(a: Allocator, dir_fd: fsopen.Fd) !void {
            var gf = try GgufFile.openMetadataAt(a, dir_fd, "m.gguf", .{});
            defer gf.deinit();
            try std.testing.expectEqualStrings("v", gf.getMetadataString("k").?);
        }
    }.go, .{tmp.dir.handle});
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.OpenFailed, GgufFile.openMetadataAt(std.testing.allocator, tmp.dir.handle, "missing.gguf", .{}));
}

test "error-path: GgufWriter.addMetadataStringArray" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var w = GgufWriter.init(a);
            defer w.deinit();
            try w.addMetadataStringArray("arr", &.{ "x", "yz" });
            const out = try w.toBytes(a);
            defer a.free(out);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: GgufWriter.addMetadataI32Array" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var w = GgufWriter.init(a);
            defer w.deinit();
            try w.addMetadataI32Array("arr", &.{ 1, 2, 3 });
            const out = try w.toBytes(a);
            defer a.free(out);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: GgufWriter.addMetadataF32Array" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var w = GgufWriter.init(a);
            defer w.deinit();
            try w.addMetadataF32Array("arr", &.{ 0.5, -1.25 });
            const out = try w.toBytes(a);
            defer a.free(out);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}

test "GgmlType.iq4_nl = 20 geometry and hand-written GGUF v3 bytes" {
    // Verified against ggml-org/llama.cpp@3a4d30417d94:
    // ggml/include/ggml.h:239 (GGML_TYPE_IQ4_NL = 20),
    // ggml/src/ggml-common.h:447-452 (QK4_NL = 32, sizeof(block_iq4_nl) = 2 + 16 = 18),
    // ggml/src/ggml.c:881-885.
    try std.testing.expectEqual(@as(u32, 20), @intFromEnum(GgmlType.iq4_nl));
    try std.testing.expectEqual(@as(usize, 32), GgmlType.iq4_nl.blockSize());
    try std.testing.expectEqual(@as(usize, 18), GgmlType.iq4_nl.blockBytes());
    try std.testing.expect(GgmlType.iq4_nl.toQuantFormat() == null);
    try std.testing.expectEqual(@as(usize, 18), try tensorByteLen(.iq4_nl, &.{32}));
    try std.testing.expectEqual(@as(usize, 36), try tensorByteLen(.iq4_nl, &.{ 32, 2 }));
    try std.testing.expectError(error.InvalidTensorShape, tensorByteLen(.iq4_nl, &.{ 30, 1 }));

    const a = std.testing.allocator;
    var raw: std.ArrayListUnmanaged(u8) = .empty;
    defer raw.deinit(a);

    const putU32 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: u32) !void {
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(u32, &tmp, v, .little);
            try b.appendSlice(al, &tmp);
        }
    }.run;
    const putU64 = struct {
        fn run(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: u64) !void {
            var tmp: [8]u8 = undefined;
            std.mem.writeInt(u64, &tmp, v, .little);
            try b.appendSlice(al, &tmp);
        }
    }.run;

    // Hand-written GGUF v3 buffer with 1 IQ4_NL tensor of shape [32, 2] -> 2 blocks * 18B = 36B.
    try raw.appendSlice(a, "GGUF");
    try putU32(&raw, a, 3);
    try putU64(&raw, a, 1); // tensor_count
    try putU64(&raw, a, 0); // kv_count
    const tname = "blk.0.ffn_down.weight";
    try putU64(&raw, a, tname.len);
    try raw.appendSlice(a, tname);
    try putU32(&raw, a, 2); // n_dims
    try putU64(&raw, a, 32);
    try putU64(&raw, a, 2);
    try putU32(&raw, a, 20); // raw GGML_TYPE_IQ4_NL = 20
    try putU64(&raw, a, 0); // offset
    while (raw.items.len % GGUF_DEFAULT_ALIGNMENT != 0) try raw.append(a, 0);
    var payload: [36]u8 = undefined;
    for (&payload, 0..) |*byte, i| byte.* = @truncate(i * 11 + 5);
    try raw.appendSlice(a, &payload);

    var gf = try GgufFile.parseBuffer(a, raw.items);
    defer gf.deinit();
    const info = gf.getTensor(tname).?;
    try std.testing.expectEqual(GgmlType.iq4_nl, info.ggml_type);
    try std.testing.expectEqual(@as(usize, 36), info.byte_len);
    try std.testing.expectEqualSlices(u64, &.{ 32, 2 }, info.shape());
    try std.testing.expectEqualSlices(u8, &payload, gf.tensorBytes(tname).?);

    // Truncating 1 byte off the 36-byte payload fails closed.
    try std.testing.expectError(error.InvalidTensorBounds, GgufFile.parseBuffer(a, raw.items[0 .. raw.items.len - 1]));
}

test "strict GGUF typed array and scalar getters from hand-written bytes" {
    const a = std.testing.allocator;
    var raw: std.ArrayListUnmanaged(u8) = .empty;
    defer raw.deinit(a);

    const B = struct {
        fn u32le(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: u32) !void {
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(u32, &tmp, v, .little);
            try b.appendSlice(al, &tmp);
        }
        fn i32le(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: i32) !void {
            var tmp: [4]u8 = undefined;
            std.mem.writeInt(i32, &tmp, v, .little);
            try b.appendSlice(al, &tmp);
        }
        fn u64le(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: u64) !void {
            var tmp: [8]u8 = undefined;
            std.mem.writeInt(u64, &tmp, v, .little);
            try b.appendSlice(al, &tmp);
        }
        fn i64le(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: i64) !void {
            var tmp: [8]u8 = undefined;
            std.mem.writeInt(i64, &tmp, v, .little);
            try b.appendSlice(al, &tmp);
        }
        fn f32le(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: f32) !void {
            try u32le(b, al, @bitCast(v));
        }
        fn f64le(b: *std.ArrayListUnmanaged(u8), al: Allocator, v: f64) !void {
            try u64le(b, al, @bitCast(v));
        }
        fn str(b: *std.ArrayListUnmanaged(u8), al: Allocator, s: []const u8) !void {
            try u64le(b, al, s.len);
            try b.appendSlice(al, s);
        }
        fn kvHdr(b: *std.ArrayListUnmanaged(u8), al: Allocator, k: []const u8, ty: GgufType) !void {
            try str(b, al, k);
            try u32le(b, al, @intFromEnum(ty));
        }
        fn arrHdr(b: *std.ArrayListUnmanaged(u8), al: Allocator, k: []const u8, elem: GgufType, len: u64) !void {
            try kvHdr(b, al, k, .array);
            try u32le(b, al, @intFromEnum(elem));
            try u64le(b, al, len);
        }
    };

    try raw.appendSlice(a, "GGUF");
    try B.u32le(&raw, a, 3);
    try B.u64le(&raw, a, 0); // tensor_count
    try B.u64le(&raw, a, 16); // kv_count

    // 8 scalar types
    try B.kvHdr(&raw, a, "s.str", .string);
    try B.str(&raw, a, "qwen4exp");
    try B.kvHdr(&raw, a, "s.u32", .uint32);
    try B.u32le(&raw, a, 41);
    try B.kvHdr(&raw, a, "s.i32", .int32);
    try B.i32le(&raw, a, -17);
    try B.kvHdr(&raw, a, "s.u64", .uint64);
    try B.u64le(&raw, a, 0x0123_4567_89ab_cdef);
    try B.kvHdr(&raw, a, "s.i64", .int64);
    try B.i64le(&raw, a, -9_000_000_000_001);
    try B.kvHdr(&raw, a, "s.f32", .float32);
    try B.f32le(&raw, a, 1e-6);
    try B.kvHdr(&raw, a, "s.f64", .float64);
    try B.f64le(&raw, a, -3.25);
    try B.kvHdr(&raw, a, "s.bool", .bool_);
    try raw.append(a, 1);

    // 6 numeric/bool arrays + 1 empty array + 1 string array
    try B.arrHdr(&raw, a, "a.u64", .uint64, 3);
    try B.u64le(&raw, a, 0);
    try B.u64le(&raw, a, 42);
    try B.u64le(&raw, a, std.math.maxInt(u64));

    try B.arrHdr(&raw, a, "a.i64", .int64, 3);
    try B.i64le(&raw, a, std.math.minInt(i64));
    try B.i64le(&raw, a, -5);
    try B.i64le(&raw, a, std.math.maxInt(i64));

    try B.arrHdr(&raw, a, "a.u32", .uint32, 2);
    try B.u32le(&raw, a, 7);
    try B.u32le(&raw, a, 0xffff_fffe);

    try B.arrHdr(&raw, a, "a.i32", .int32, 3);
    try B.i32le(&raw, a, -1);
    try B.i32le(&raw, a, 0);
    try B.i32le(&raw, a, 4);

    try B.arrHdr(&raw, a, "a.bool", .bool_, 4);
    try raw.appendSlice(a, &.{ 1, 1, 1, 0 });

    try B.arrHdr(&raw, a, "a.f32", .float32, 3);
    try B.f32le(&raw, a, -0.0);
    try B.f32le(&raw, a, 1.5);
    try B.f32le(&raw, a, -2.25);

    try B.arrHdr(&raw, a, "a.empty_u64", .uint64, 0);

    try B.arrHdr(&raw, a, "a.str", .string, 2);
    try B.str(&raw, a, "<|endoftext|>");
    try B.str(&raw, a, "<|im_end|>");

    var gf = try GgufFile.parseBuffer(a, raw.items);
    defer gf.deinit();

    var diag: MetadataDiag = .{};
    var msg_buf: [384]u8 = undefined;

    // 1. Exact scalar reads + missing returns null.
    try std.testing.expectEqualStrings("qwen4exp", (try gf.getMetadataStringStrict("s.str", &diag)).?);
    try std.testing.expectEqual(@as(u32, 41), (try gf.getMetadataU32Strict("s.u32", &diag)).?);
    try std.testing.expectEqual(@as(i32, -17), (try gf.getMetadataI32Strict("s.i32", &diag)).?);
    try std.testing.expectEqual(@as(u64, 0x0123_4567_89ab_cdef), (try gf.getMetadataU64Strict("s.u64", &diag)).?);
    try std.testing.expectEqual(@as(i64, -9_000_000_000_001), (try gf.getMetadataI64Strict("s.i64", &diag)).?);
    try std.testing.expectEqual(@as(f32, 1e-6), (try gf.getMetadataF32Strict("s.f32", &diag)).?);
    try std.testing.expectEqual(@as(f64, -3.25), (try gf.getMetadataF64Strict("s.f64", &diag)).?);
    try std.testing.expectEqual(true, (try gf.getMetadataBoolStrict("s.bool", &diag)).?);

    try std.testing.expect((try gf.getMetadataStringStrict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataU32Strict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataI32Strict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataU64Strict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataI64Strict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataF32Strict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataF64Strict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataBoolStrict("absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataArrayStrict("absent", .uint64, &diag)) == null);
    try std.testing.expect((try gf.getMetadataU64Array(a, "absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataI64Array(a, "absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataU32Array(a, "absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataI32Array(a, "absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataBoolArray(a, "absent", &diag)) == null);
    try std.testing.expect((try gf.getMetadataF32Array(a, "absent", &diag)) == null);

    // 2. Wrong scalar types NEVER return null; they error with MetadataDiag naming the key.
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataU32Strict("s.u64", &diag));
    try std.testing.expectEqualStrings("s.u64", diag.keyName());
    try std.testing.expectEqual(@as(?GgufType, .uint32), diag.expected);
    try std.testing.expectEqual(@as(?GgufType, .uint64), diag.actual);
    try std.testing.expectEqualStrings(
        "GGUF metadata 's.u64': expected uint32, got uint64",
        diag.formatMessage(&msg_buf),
    );

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataF32Strict("s.f64", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 's.f64': expected float32, got float64", diag.formatMessage(&msg_buf));
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataBoolStrict("s.u32", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 's.u32': expected bool, got uint32", diag.formatMessage(&msg_buf));
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataStringStrict("a.str", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.str': expected string, got array<string>", diag.formatMessage(&msg_buf));
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataI32Strict("s.u32", &diag));
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataU64Strict("s.i64", &diag));
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataI64Strict("s.u64", &diag));
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataF64Strict("s.f32", &diag));

    // 3. Exact typed array reads (both allocating getters and zero-copy iterators).
    const u64s = (try gf.getMetadataU64Array(a, "a.u64", &diag)).?;
    defer a.free(u64s);
    try std.testing.expectEqualSlices(u64, &.{ 0, 42, std.math.maxInt(u64) }, u64s);

    const i64s = (try gf.getMetadataI64Array(a, "a.i64", &diag)).?;
    defer a.free(i64s);
    try std.testing.expectEqualSlices(i64, &.{ std.math.minInt(i64), -5, std.math.maxInt(i64) }, i64s);

    const u32s = (try gf.getMetadataU32Array(a, "a.u32", &diag)).?;
    defer a.free(u32s);
    try std.testing.expectEqualSlices(u32, &.{ 7, 0xffff_fffe }, u32s);

    const i32s = (try gf.getMetadataI32Array(a, "a.i32", &diag)).?;
    defer a.free(i32s);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 4 }, i32s);

    const bools = (try gf.getMetadataBoolArray(a, "a.bool", &diag)).?;
    defer a.free(bools);
    try std.testing.expectEqualSlices(bool, &.{ true, true, true, false }, bools);

    const f32s = (try gf.getMetadataF32Array(a, "a.f32", &diag)).?;
    defer a.free(f32s);
    try std.testing.expectEqual(@as(usize, 3), f32s.len);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(f32s[0]))); // -0.0 bit-exact
    try std.testing.expectEqual(@as(f32, 1.5), f32s[1]);
    try std.testing.expectEqual(@as(f32, -2.25), f32s[2]);

    const empty_u64 = (try gf.getMetadataU64Array(a, "a.empty_u64", &diag)).?;
    defer a.free(empty_u64);
    try std.testing.expectEqual(@as(usize, 0), empty_u64.len);

    // Zero-copy iterators via getMetadataArrayStrict (including string array).
    var u64_it = try (try gf.getMetadataArrayStrict("a.u64", .uint64, &diag)).?.u64Iterator();
    try std.testing.expectEqual(@as(u64, 0), (try u64_it.next()).?);
    try std.testing.expectEqual(@as(u64, 42), (try u64_it.next()).?);
    try std.testing.expectEqual(std.math.maxInt(u64), (try u64_it.next()).?);
    try std.testing.expect((try u64_it.next()) == null);

    var i64_it = try (try gf.getMetadataArrayStrict("a.i64", .int64, &diag)).?.i64Iterator();
    try std.testing.expectEqual(std.math.minInt(i64), (try i64_it.next()).?);
    try std.testing.expectEqual(@as(i64, -5), (try i64_it.next()).?);
    try std.testing.expectEqual(std.math.maxInt(i64), (try i64_it.next()).?);
    try std.testing.expect((try i64_it.next()) == null);

    var u32_it = try (try gf.getMetadataArrayStrict("a.u32", .uint32, &diag)).?.u32Iterator();
    try std.testing.expectEqual(@as(u32, 7), (try u32_it.next()).?);
    try std.testing.expectEqual(@as(u32, 0xffff_fffe), (try u32_it.next()).?);
    try std.testing.expect((try u32_it.next()) == null);

    var bool_it = try (try gf.getMetadataArrayStrict("a.bool", .bool_, &diag)).?.boolIterator();
    try std.testing.expectEqual(true, (try bool_it.next()).?);
    try std.testing.expectEqual(true, (try bool_it.next()).?);
    try std.testing.expectEqual(true, (try bool_it.next()).?);
    try std.testing.expectEqual(false, (try bool_it.next()).?);
    try std.testing.expect((try bool_it.next()) == null);

    var str_it = try (try gf.getMetadataArrayStrict("a.str", .string, &diag)).?.stringIterator();
    try std.testing.expectEqualStrings("<|endoftext|>", (try str_it.next()).?);
    try std.testing.expectEqualStrings("<|im_end|>", (try str_it.next()).?);
    try std.testing.expect((try str_it.next()) == null);

    // 4. Wrong array types (scalar vs array AND array<wrong_elem>) NEVER return null; diag names key.
    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataU64Array(a, "s.u64", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 's.u64': expected array<uint64>, got uint64", diag.formatMessage(&msg_buf));

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataU64Array(a, "a.i64", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.i64': expected array<uint64>, got array<int64>", diag.formatMessage(&msg_buf));

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataI64Array(a, "a.u64", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.u64': expected array<int64>, got array<uint64>", diag.formatMessage(&msg_buf));

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataU32Array(a, "a.i32", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.i32': expected array<uint32>, got array<int32>", diag.formatMessage(&msg_buf));

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataI32Array(a, "a.u32", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.u32': expected array<int32>, got array<uint32>", diag.formatMessage(&msg_buf));

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataBoolArray(a, "a.u32", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.u32': expected array<bool>, got array<uint32>", diag.formatMessage(&msg_buf));

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataF32Array(a, "a.i32", &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.i32': expected array<float32>, got array<int32>", diag.formatMessage(&msg_buf));

    try std.testing.expectError(error.InvalidMetadataType, gf.getMetadataArrayStrict("a.i32", .string, &diag));
    try std.testing.expectEqualStrings("GGUF metadata 'a.i32': expected array<string>, got array<int32>", diag.formatMessage(&msg_buf));

    // 5. Truncated ArrayInfo and invalid bool byte in bool array fail closed.
    const trunc_arr: ArrayInfo = .{ .elem_type = .uint64, .len = 2, .raw_bytes = &.{ 1, 2, 3, 4 } };
    try std.testing.expectError(error.TruncatedFile, trunc_arr.u64Iterator());
    const bad_bool_arr: ArrayInfo = .{ .elem_type = .bool_, .len = 2, .raw_bytes = &.{ 1, 2 } };
    var bad_bit = try bad_bool_arr.boolIterator();
    try std.testing.expectEqual(true, (try bad_bit.next()).?);
    try std.testing.expectError(error.InvalidMetadata, bad_bit.next());

    // 6. MetadataValue.ggufType and bit-exact MetadataValue.eql.
    try std.testing.expectEqual(GgufType.uint64, gf.getMetadata("s.u64").?.ggufType());
    try std.testing.expectEqual(GgufType.array, gf.getMetadata("a.u64").?.ggufType());
    try std.testing.expect(MetadataValue.eql(gf.getMetadata("s.u64").?, .{ .uint64 = 0x0123_4567_89ab_cdef }));
    try std.testing.expect(!MetadataValue.eql(gf.getMetadata("s.u64").?, .{ .int64 = 0x0123_4567_89ab_cdef }));
    try std.testing.expect(!MetadataValue.eql(.{ .float32 = 0.0 }, .{ .float32 = -0.0 }));
    try std.testing.expect(MetadataValue.eql(.{ .float32 = -0.0 }, .{ .float32 = -0.0 }));
    try std.testing.expect(!MetadataValue.eql(.{ .float64 = 0.0 }, .{ .float64 = -0.0 }));
    try std.testing.expect(MetadataValue.eql(gf.getMetadata("a.u64").?, gf.getMetadata("a.u64").?));
    try std.testing.expect(!MetadataValue.eql(gf.getMetadata("a.u64").?, gf.getMetadata("a.i64").?));
}

test "error-path: GgufFile.getMetadataStringStrict, GgufFile.getMetadataU32Strict, GgufFile.getMetadataI32Strict, GgufFile.getMetadataU64Strict, GgufFile.getMetadataI64Strict, GgufFile.getMetadataF32Strict, GgufFile.getMetadataF64Strict, GgufFile.getMetadataBoolStrict, GgufFile.getMetadataArrayStrict, GgufFile.getMetadataU64Array, GgufFile.getMetadataI64Array, GgufFile.getMetadataU32Array, GgufFile.getMetadataI32Array, GgufFile.getMetadataBoolArray, GgufFile.getMetadataF32Array, GgufWriter.addMetadataI32, GgufWriter.addMetadataU64, GgufWriter.addMetadataI64, GgufWriter.addMetadataF64, GgufWriter.addMetadataU64Array, GgufWriter.addMetadataI64Array, GgufWriter.addMetadataU32Array, GgufWriter.addMetadataBoolArray" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var w = GgufWriter.init(a);
            defer w.deinit();
            try w.addMetadataString("sstr", "ok");
            try w.addMetadataU32("su32", 7);
            try w.addMetadataI32("si32", -3);
            try w.addMetadataU64("su64", 99);
            try w.addMetadataI64("si64", -99);
            try w.addMetadataF32("sf32", 1.5);
            try w.addMetadataF64("sf64", 2.5);
            try w.addMetadataBool("sbool", true);
            try w.addMetadataU64Array("au64", &.{ 1, 2 });
            try w.addMetadataI64Array("ai64", &.{ -1, 2 });
            try w.addMetadataU32Array("au32", &.{ 3, 4 });
            try w.addMetadataI32Array("ai32", &.{ -3, 4 });
            try w.addMetadataBoolArray("abool", &.{ true, false });
            try w.addMetadataF32Array("af32", &.{ 0.5, -1.5 });
            const raw = try w.toBytes(a);
            defer a.free(raw);

            var gf = try GgufFile.parseBuffer(a, raw);
            defer gf.deinit();
            var d: MetadataDiag = .{};
            try std.testing.expectEqualStrings("ok", (try gf.getMetadataStringStrict("sstr", &d)).?);
            try std.testing.expectEqual(@as(u32, 7), (try gf.getMetadataU32Strict("su32", &d)).?);
            try std.testing.expectEqual(@as(i32, -3), (try gf.getMetadataI32Strict("si32", &d)).?);
            try std.testing.expectEqual(@as(u64, 99), (try gf.getMetadataU64Strict("su64", &d)).?);
            try std.testing.expectEqual(@as(i64, -99), (try gf.getMetadataI64Strict("si64", &d)).?);
            try std.testing.expectEqual(@as(f32, 1.5), (try gf.getMetadataF32Strict("sf32", &d)).?);
            try std.testing.expectEqual(@as(f64, 2.5), (try gf.getMetadataF64Strict("sf64", &d)).?);
            try std.testing.expectEqual(true, (try gf.getMetadataBoolStrict("sbool", &d)).?);
            try std.testing.expect((try gf.getMetadataArrayStrict("au64", .uint64, &d)) != null);
            const u64s = (try gf.getMetadataU64Array(a, "au64", &d)).?;
            defer a.free(u64s);
            const i64s = (try gf.getMetadataI64Array(a, "ai64", &d)).?;
            defer a.free(i64s);
            const u32s = (try gf.getMetadataU32Array(a, "au32", &d)).?;
            defer a.free(u32s);
            const i32s = (try gf.getMetadataI32Array(a, "ai32", &d)).?;
            defer a.free(i32s);
            const bools = (try gf.getMetadataBoolArray(a, "abool", &d)).?;
            defer a.free(bools);
            const f32s = (try gf.getMetadataF32Array(a, "af32", &d)).?;
            defer a.free(f32s);
            try std.testing.expectEqualSlices(u64, &.{ 1, 2 }, u64s);
            try std.testing.expectEqualSlices(i64, &.{ -1, 2 }, i64s);
            try std.testing.expectEqualSlices(u32, &.{ 3, 4 }, u32s);
            try std.testing.expectEqualSlices(i32, &.{ -3, 4 }, i32s);
            try std.testing.expectEqualSlices(bool, &.{ true, false }, bools);
            try std.testing.expectEqualSlices(f32, &.{ 0.5, -1.5 }, f32s);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}
