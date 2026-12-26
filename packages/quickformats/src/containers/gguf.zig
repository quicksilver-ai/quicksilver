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
};

/// Exact llama.cpp GGML tensor type IDs.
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
            .q4_1, .q5_0, .q5_1, .q8_1 => 32,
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
            .q4_1, .q5_0, .q5_1, .q8_1, .q8_k, .i8, .i16, .i32 => null,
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

pub const StringArrayIterator = struct {
    reader: BinaryReader,
    remaining_count: u64,

    pub fn next(self: *StringArrayIterator) GgufError!?[]const u8 {
        if (self.remaining_count == 0) return null;
        self.remaining_count -= 1;
        return try self.reader.readString();
    }
};

pub const I32ArrayIterator = struct {
    reader: BinaryReader,
    remaining_count: u64,

    pub fn next(self: *I32ArrayIterator) GgufError!?i32 {
        if (self.remaining_count == 0) return null;
        self.remaining_count -= 1;
        return try self.reader.readInt(i32);
    }
};

pub const F32ArrayIterator = struct {
    reader: BinaryReader,
    remaining_count: u64,

    pub fn next(self: *F32ArrayIterator) GgufError!?f32 {
        if (self.remaining_count == 0) return null;
        self.remaining_count -= 1;
        return try self.reader.readF32();
    }
};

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

    pub fn i32Iterator(self: ArrayInfo) GgufError!I32ArrayIterator {
        if (self.elem_type != .int32) return error.InvalidMetadataType;
        return .{
            .reader = .{ .buf = self.raw_bytes },
            .remaining_count = self.len,
        };
    }

    pub fn f32Iterator(self: ArrayInfo) GgufError!F32ArrayIterator {
        if (self.elem_type != .float32) return error.InvalidMetadataType;
        return .{
            .reader = .{ .buf = self.raw_bytes },
            .remaining_count = self.len,
        };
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
            fsopen.Error.Changed, fsopen.Error.ReadOnlyFs, fsopen.Error.NoSpace, fsopen.Error.Io => error.MmapFailed,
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
    f64: f64,
    string_array: []const []const u8,
    i32_array: []const i32,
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
            .i32_array => |arr| allocator.free(arr),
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
    f64: f64,
    string_array: [][]u8,
    i32_array: []i32,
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
        .i32_array => |arr| {
            try w.writeInt(u32, @intFromEnum(GgufType.array), .little);
            try w.writeInt(u32, @intFromEnum(GgufType.int32), .little);
            try w.writeInt(u64, @intCast(arr.len), .little);
            for (arr) |v| try w.writeInt(i32, v, .little);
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
            .i32_array => |arr| .{ .i32_array = self.allocator.dupe(i32, arr) catch return error.OutOfMemory },
            .f32_array => |arr| .{ .f32_array = self.allocator.dupe(f32, arr) catch return error.OutOfMemory },
        };
        errdefer switch (owned_val) {
            .string => |s| self.allocator.free(s),
            .string_array => |arr| {
                for (arr) |s| self.allocator.free(s);
                self.allocator.free(arr);
            },
            .i32_array => |arr| self.allocator.free(arr),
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

    pub fn addMetadataF32(self: *GgufWriter, key: []const u8, val: f32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .f32 = val } });
    }

    pub fn addMetadataBool(self: *GgufWriter, key: []const u8, val: bool) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .bool_ = val } });
    }

    pub fn addMetadataStringArray(self: *GgufWriter, key: []const u8, val: []const []const u8) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .string_array = val } });
    }

    pub fn addMetadataI32Array(self: *GgufWriter, key: []const u8, val: []const i32) GgufError!void {
        return self.addMetadata(.{ .key = key, .value = .{ .i32_array = val } });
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

    /// Serialize and write a GGUF v3 file to disk via `std.Io`.
    pub fn writeToFile(self: *const GgufWriter, allocator: Allocator, io: std.Io, path: []const u8) !void {
        const bytes = try self.toBytes(allocator);
        defer allocator.free(bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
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
