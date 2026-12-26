//! Pure `std`-only parser for the quantization blocks of a model `config.json`.
//!
//! Recognizes MLX (`quantization`, preferred over legacy `quantization_config`),
//! FP8 `quantization_config`, GPTQ, AWQ, compressed-tensors, bitsandbytes, and
//! HINT pack blocks (`hint4l_quant`, `hint8_quant`, `hint8_trunk`,
//! `ple_ngram_quant`, `ple_ngram_table`). Quantization blocks are read from the
//! top level first and fall back to `text_config` when a multimodal config wraps
//! model keys there.
//!
//! Unknown keys (such as writer provenance) are ignored. Malformed known fields
//! return `Error.InvalidConfig`.

const std = @import("std");
const qsyaml = @import("qsyaml");
const Allocator = std.mem.Allocator;
const ObjectMap = std.json.ObjectMap;

pub const Error = error{
    InvalidConfig,
    OutOfMemory,
};

pub const QuantMethod = enum {
    none,
    mlx,
    fp8,
    gptq,
    awq,
    compressed_tensors,
    bitsandbytes,
    hint,

    /// Single-owner parser for `quantization_config.quant_method` strings.
    pub fn parseQuantMethod(name: []const u8) ?QuantMethod {
        if (std.mem.eql(u8, name, "fp8")) return .fp8;
        if (std.mem.eql(u8, name, "gptq")) return .gptq;
        if (std.mem.eql(u8, name, "awq")) return .awq;
        if (std.mem.eql(u8, name, "compressed-tensors")) return .compressed_tensors;
        if (std.mem.eql(u8, name, "bitsandbytes")) return .bitsandbytes;
        return null;
    }
};

pub const MlxLayerKind = enum { inherit, unquantized, quantized };

pub const MlxLayer = struct {
    name: []const u8,
    kind: MlxLayerKind,
    bits: ?u32 = null,
    group_size: ?u32 = null,
    mode: ?[]const u8 = null,
};

pub const MlxQuant = struct {
    bits: ?u32 = null,
    group_size: ?u32 = null,
    mode: ?[]const u8 = null,
    layers: []const MlxLayer = &.{},

    pub fn layerOverride(self: *const MlxQuant, name: []const u8) ?MlxLayer {
        for (self.layers) |layer| {
            if (std.mem.eql(u8, layer.name, name)) return layer;
        }
        return null;
    }

    /// True iff two MLX quantization blocks agree on their core parameters (`bits`, `group_size`, `mode`).
    pub fn eqlCore(a: MlxQuant, b: MlxQuant) bool {
        if (a.bits != b.bits or a.group_size != b.group_size) return false;
        if (a.mode == null and b.mode == null) return true;
        if (a.mode != null and b.mode != null) return std.mem.eql(u8, a.mode.?, b.mode.?);
        return false;
    }
};

pub const Fp8 = struct {
    weight_block_size: ?[2]u32 = null,
    scale_fmt: []const u8 = "f32",
    scale_fmt_set: bool = false,
    activation_scheme: ?[]const u8 = null,
    expert_dtype: ?[]const u8 = null,

    pub fn usesUe8m0Scales(self: *const Fp8) bool {
        return std.mem.eql(u8, self.scale_fmt, "ue8m0");
    }

    /// Canonical `manifest.ScaleDType` name when `scale_fmt` was explicitly declared in JSON,
    /// or `null` if `scale_fmt` was omitted (so strict callers can fail closed).
    pub fn canonicalScaleDTypeName(self: *const Fp8) ?[]const u8 {
        if (!self.scale_fmt_set) return null;
        if (self.usesUe8m0Scales()) return "e8m0";
        return self.scale_fmt;
    }

    pub fn has32x32Blocks(self: *const Fp8) bool {
        const size = self.weight_block_size orelse return false;
        return size[0] == 32 and size[1] == 32;
    }

    pub fn has128x128Blocks(self: *const Fp8) bool {
        const size = self.weight_block_size orelse return false;
        return size[0] == 128 and size[1] == 128;
    }
};

pub const Gptq = struct {
    bits: ?u32 = null,
    group_size: ?u32 = null,
    desc_act: ?bool = null,
    sym: ?bool = null,
    checkpoint_format: ?[]const u8 = null,

    pub fn isV2(self: *const Gptq) bool {
        const fmt = self.checkpoint_format orelse return false;
        return std.mem.eql(u8, fmt, "gptq_v2") or std.mem.eql(u8, fmt, "v2");
    }
};

pub const Awq = struct {
    bits: ?u32 = null,
    group_size: ?u32 = null,
    zero_point: ?bool = null,
    version: ?[]const u8 = null,
};

pub const CompressedTensorsWeights = struct {
    type: ?[]const u8 = null,
    num_bits: ?u32 = null,
    symmetric: ?bool = null,
    strategy: ?[]const u8 = null,
    group_size: ?u32 = null,
    block_structure: ?[]const u32 = null,
};

pub const CompressedTensorsGroup = struct {
    name: []const u8,
    weights: ?CompressedTensorsWeights = null,
    input_activations: ?CompressedTensorsWeights = null,
    targets: ?[]const []const u8 = null,
};

pub const CompressedTensors = struct {
    groups: []const CompressedTensorsGroup = &.{},
    ignore: []const []const u8 = &.{},
};

pub const BitsAndBytes = struct {
    load_in_4bit: ?bool = null,
    load_in_8bit: ?bool = null,
    bnb_4bit_quant_type: ?[]const u8 = null,
    bnb_4bit_use_double_quant: ?bool = null,
};

pub const Hint4l = struct {
    trunk_format: ?[]const u8 = null,
    expert_format: ?[]const u8 = null,
    trunk_layout: ?[]const u8 = null,
    expert_layout: ?[]const u8 = null,
    emit_as_hint8: ?bool = null,
    hadamard: ?u32 = null,
    block_size: ?u32 = null,
    bf16_scales: ?bool = null,
    hint8_scale: ?[]const u8 = null,
    pack_name: ?[]const u8 = null,
};

pub const Hint8 = struct {
    format: ?[]const u8 = null,
    layout: ?[]const u8 = null,
    hadamard: ?u32 = null,
    block_size: ?u32 = null,
    bf16_scales: ?bool = null,
    hint8_scale: ?[]const u8 = null,
    pack_name: ?[]const u8 = null,
};

pub const Hint8Trunk = struct {
    format: ?[]const u8 = null,
    file: ?[]const u8 = null,
    sites: ?[]const []const u8 = null,
    layers: ?u32 = null,
    layers_list: ?[]const u32 = null,
    convert: ?[]const u8 = null,
    convert_bool: ?bool = null,
};

pub const PleNgramQuant = struct {
    format: ?[]const u8 = null,
    row_width: ?u32 = null,
    row_bytes: ?u32 = null,
    lut: ?[]const u8 = null,
    lut_sha256: ?[]const u8 = null,
    rotation: ?[]const u8 = null,
    rows: ?u64 = null,
    shards: ?u32 = null,
};

pub const PleNgramTable = struct {
    repo: ?[]const u8 = null,
    dir: ?[]const u8 = null,
    sha256: ?[]const u8 = null,
};

pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    quant_method: ?[]const u8 = null,
    has_quantization_block: bool = false,
    has_quantization_config_block: bool = false,
    quantization_config_method: ?[]const u8 = null,
    quantization_config_mlx: ?MlxQuant = null,
    mlx: ?MlxQuant = null,
    fp8: ?Fp8 = null,
    gptq: ?Gptq = null,
    awq: ?Awq = null,
    compressed_tensors: ?CompressedTensors = null,
    bitsandbytes: ?BitsAndBytes = null,
    hint4l_quant: ?Hint4l = null,
    hint8_quant: ?Hint8 = null,
    hint8_trunk: ?Hint8Trunk = null,
    ple_ngram_quant: ?PleNgramQuant = null,
    ple_ngram_table: ?PleNgramTable = null,

    pub fn deinit(self: *Config) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn method(self: *const Config) QuantMethod {
        if (self.mlx != null) return .mlx;
        if (self.quant_method) |name| {
            if (QuantMethod.parseQuantMethod(name)) |qm| return qm;
        }
        if (self.hint4l_quant != null or self.hint8_quant != null or self.hint8_trunk != null or
            self.ple_ngram_quant != null or self.ple_ngram_table != null) return .hint;
        return .none;
    }

    /// Parses the quantization blocks of a `config.json` payload.
    pub fn parse(allocator: Allocator, json: []const u8) Error!Config {
        var cfg: Config = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
        errdefer cfg.deinit();
        const a = cfg.arena.allocator();

        var parsed = qsyaml.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.InvalidConfig,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return Error.InvalidConfig;
        const root = &parsed.value.object;

        if (findBlock(root, "quantization")) |quant_val| {
            cfg.has_quantization_block = true;
            cfg.mlx = try parseMlx(a, quant_val);
        }
        if (findBlock(root, "quantization_config")) |qc_val| {
            cfg.has_quantization_config_block = true;
            if (qc_val.* != .object) return Error.InvalidConfig;
            if (qc_val.object.getPtr("quant_method")) |method_val| {
                const qm = try dupString(a, method_val);
                cfg.quantization_config_method = qm;
                if (!cfg.has_quantization_block) {
                    cfg.quant_method = qm;
                    try parseQuantMethodBlock(a, &cfg, &qc_val.object, qm);
                }
            } else {
                const qc_mlx = try parseMlx(a, qc_val);
                cfg.quantization_config_mlx = qc_mlx;
                if (!cfg.has_quantization_block) {
                    cfg.mlx = qc_mlx;
                }
            }
        }

        // HINT pack blocks live independently of quantization_config.
        if (findBlock(root, "hint4l_quant")) |v| cfg.hint4l_quant = try parseHint4l(a, v);
        if (findBlock(root, "hint8_quant")) |v| cfg.hint8_quant = try parseHint8(a, v);
        if (findBlock(root, "hint8_trunk")) |v| cfg.hint8_trunk = try parseHint8Trunk(a, v);
        if (findBlock(root, "ple_ngram_quant")) |v| cfg.ple_ngram_quant = try parsePleNgramQuant(a, v);
        if (findBlock(root, "ple_ngram_table")) |v| cfg.ple_ngram_table = try parsePleNgramTable(a, v);

        return cfg;
    }
};

fn findBlock(root: *const ObjectMap, key: []const u8) ?*const std.json.Value {
    if (root.getPtr(key)) |value| {
        if (value.* != .null) return value;
    }
    if (root.getPtr("text_config")) |tc| {
        if (tc.* == .object) {
            if (tc.object.getPtr(key)) |value| {
                if (value.* != .null) return value;
            }
        }
    }
    return null;
}

fn dupString(a: Allocator, value: *const std.json.Value) Error![]const u8 {
    if (value.* != .string) return Error.InvalidConfig;
    return a.dupe(u8, value.string) catch return Error.OutOfMemory;
}

fn parseOptU32(obj: *const ObjectMap, key: []const u8) Error!?u32 {
    const value = obj.getPtr(key) orelse return null;
    return switch (value.*) {
        .null => null,
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else Error.InvalidConfig,
        .number_string => |s| std.fmt.parseInt(u32, s, 10) catch return Error.InvalidConfig,
        else => Error.InvalidConfig,
    };
}

fn parseOptU64(obj: *const ObjectMap, key: []const u8) Error!?u64 {
    const value = obj.getPtr(key) orelse return null;
    return switch (value.*) {
        .null => null,
        .integer => |n| if (n >= 0) @intCast(n) else Error.InvalidConfig,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch return Error.InvalidConfig,
        else => Error.InvalidConfig,
    };
}

fn parseOptBool(obj: *const ObjectMap, key: []const u8) Error!?bool {
    const value = obj.getPtr(key) orelse return null;
    return switch (value.*) {
        .null => null,
        .bool => |b| b,
        else => Error.InvalidConfig,
    };
}

fn parseOptStr(a: Allocator, obj: *const ObjectMap, key: []const u8) Error!?[]const u8 {
    const value = obj.getPtr(key) orelse return null;
    if (value.* == .null) return null;
    if (value.* != .string) return Error.InvalidConfig;
    return a.dupe(u8, value.string) catch return Error.OutOfMemory;
}

fn parseOptDigest(a: Allocator, obj: *const ObjectMap, key: []const u8) Error!?[]const u8 {
    const text = try parseOptStr(a, obj, key) orelse return null;
    if (text.len != 64) return Error.InvalidConfig;
    for (text) |c| if (!std.ascii.isHex(c)) return Error.InvalidConfig;
    return text;
}

fn parseStringList(a: Allocator, obj: *const ObjectMap, key: []const u8) Error!?[]const []const u8 {
    const value = obj.getPtr(key) orelse return null;
    if (value.* == .null) return null;
    if (value.* != .array) return Error.InvalidConfig;
    const items = a.alloc([]const u8, value.array.items.len) catch return Error.OutOfMemory;
    for (value.array.items, 0..) |item, i| {
        if (item != .string) return Error.InvalidConfig;
        items[i] = a.dupe(u8, item.string) catch return Error.OutOfMemory;
    }
    return items;
}

fn parseU32List(a: Allocator, obj: *const ObjectMap, key: []const u8) Error!?[]const u32 {
    const value = obj.getPtr(key) orelse return null;
    if (value.* == .null) return null;
    if (value.* != .array) return Error.InvalidConfig;
    const items = a.alloc(u32, value.array.items.len) catch return Error.OutOfMemory;
    for (value.array.items, 0..) |item, i| {
        items[i] = switch (item) {
            .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else return Error.InvalidConfig,
            .number_string => |s| std.fmt.parseInt(u32, s, 10) catch return Error.InvalidConfig,
            else => return Error.InvalidConfig,
        };
    }
    return items;
}

fn parseMlx(a: Allocator, value: *const std.json.Value) Error!MlxQuant {
    if (value.* != .object) return Error.InvalidConfig;
    const obj = &value.object;
    var mlx = MlxQuant{
        .bits = try parseOptU32(obj, "bits"),
        .group_size = try parseOptU32(obj, "group_size"),
        .mode = try parseOptStr(a, obj, "mode"),
    };
    var layers: std.ArrayListUnmanaged(MlxLayer) = .empty;
    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "bits") or std.mem.eql(u8, key, "group_size") or
            std.mem.eql(u8, key, "mode") or std.mem.eql(u8, key, "quant_method")) continue;
        const name = a.dupe(u8, key) catch return Error.OutOfMemory;
        switch (kv.value_ptr.*) {
            .null => layers.append(a, .{ .name = name, .kind = .unquantized }) catch return Error.OutOfMemory,
            .bool => |flag| layers.append(a, .{
                .name = name,
                .kind = if (flag) .inherit else .unquantized,
            }) catch return Error.OutOfMemory,
            .object => {
                const layer_obj = &kv.value_ptr.object;
                if (layer_obj.count() == 0) {
                    layers.append(a, .{ .name = name, .kind = .unquantized }) catch return Error.OutOfMemory;
                    continue;
                }
                layers.append(a, .{
                    .name = name,
                    .kind = .quantized,
                    .bits = try parseOptU32(layer_obj, "bits"),
                    .group_size = try parseOptU32(layer_obj, "group_size"),
                    .mode = try parseOptStr(a, layer_obj, "mode"),
                }) catch return Error.OutOfMemory;
            },
            else => return Error.InvalidConfig,
        }
    }
    mlx.layers = layers.items;
    return mlx;
}

fn parseQuantMethodBlock(a: Allocator, cfg: *Config, obj: *const ObjectMap, method: []const u8) Error!void {
    const parsed_method = QuantMethod.parseQuantMethod(method) orelse return;
    switch (parsed_method) {
        .fp8 => {
            var fp8: Fp8 = .{};
            if (try parseU32List(a, obj, "weight_block_size")) |size| {
                if (size.len != 2) return Error.InvalidConfig;
                fp8.weight_block_size = .{ size[0], size[1] };
            }
            if (try parseOptStr(a, obj, "scale_fmt")) |fmt| {
                fp8.scale_fmt = fmt;
                fp8.scale_fmt_set = true;
            }
            fp8.activation_scheme = try parseOptStr(a, obj, "activation_scheme");
            fp8.expert_dtype = try parseOptStr(a, obj, "expert_dtype");
            cfg.fp8 = fp8;
        },
        .gptq => {
            cfg.gptq = .{
                .bits = try parseOptU32(obj, "bits"),
                .group_size = try parseOptU32(obj, "group_size"),
                .desc_act = try parseOptBool(obj, "desc_act"),
                .sym = try parseOptBool(obj, "sym"),
                .checkpoint_format = try parseOptStr(a, obj, "checkpoint_format"),
            };
        },
        .awq => {
            cfg.awq = .{
                .bits = try parseOptU32(obj, "bits"),
                .group_size = try parseOptU32(obj, "group_size"),
                .zero_point = try parseOptBool(obj, "zero_point"),
                .version = try parseOptStr(a, obj, "version"),
            };
        },
        .compressed_tensors => {
            var ct: CompressedTensors = .{
                .ignore = (try parseStringList(a, obj, "ignore")) orelse &.{},
            };
            if (obj.getPtr("config_groups")) |groups_val| {
                if (groups_val.* != .null) {
                    if (groups_val.* != .object) return Error.InvalidConfig;
                    var groups: std.ArrayListUnmanaged(CompressedTensorsGroup) = .empty;
                    var git = groups_val.object.iterator();
                    while (git.next()) |gkv| {
                        if (gkv.value_ptr.* != .object) return Error.InvalidConfig;
                        const gobj = &gkv.value_ptr.object;
                        const gname = a.dupe(u8, gkv.key_ptr.*) catch return Error.OutOfMemory;
                        var group: CompressedTensorsGroup = .{ .name = gname };
                        if (gobj.getPtr("weights")) |wv| {
                            if (wv.* != .null) group.weights = try parseCompressedWeights(a, wv);
                        }
                        if (gobj.getPtr("input_activations")) |av| {
                            if (av.* != .null) group.input_activations = try parseCompressedWeights(a, av);
                        }
                        group.targets = try parseStringList(a, gobj, "targets");
                        groups.append(a, group) catch return Error.OutOfMemory;
                    }
                    ct.groups = groups.items;
                }
            }
            cfg.compressed_tensors = ct;
        },
        .bitsandbytes => {
            cfg.bitsandbytes = .{
                .load_in_4bit = try parseOptBool(obj, "load_in_4bit"),
                .load_in_8bit = try parseOptBool(obj, "load_in_8bit"),
                .bnb_4bit_quant_type = try parseOptStr(a, obj, "bnb_4bit_quant_type"),
                .bnb_4bit_use_double_quant = try parseOptBool(obj, "bnb_4bit_use_double_quant"),
            };
        },
        .none, .mlx, .hint => unreachable,
    }
}

fn parseCompressedWeights(a: Allocator, value: *const std.json.Value) Error!CompressedTensorsWeights {
    if (value.* != .object) return Error.InvalidConfig;
    const obj = &value.object;
    return .{
        .type = try parseOptStr(a, obj, "type"),
        .num_bits = try parseOptU32(obj, "num_bits"),
        .symmetric = try parseOptBool(obj, "symmetric"),
        .strategy = try parseOptStr(a, obj, "strategy"),
        .group_size = try parseOptU32(obj, "group_size"),
        .block_structure = try parseU32List(a, obj, "block_structure"),
    };
}

fn parseHint4l(a: Allocator, value: *const std.json.Value) Error!Hint4l {
    if (value.* != .object) return Error.InvalidConfig;
    const obj = &value.object;
    return .{
        .trunk_format = try parseOptStr(a, obj, "trunk_format"),
        .expert_format = try parseOptStr(a, obj, "expert_format"),
        .trunk_layout = try parseOptStr(a, obj, "trunk_layout"),
        .expert_layout = try parseOptStr(a, obj, "expert_layout"),
        .emit_as_hint8 = try parseOptBool(obj, "emit_as_hint8"),
        .hadamard = try parseOptU32(obj, "hadamard"),
        .block_size = try parseOptU32(obj, "block_size"),
        .bf16_scales = try parseOptBool(obj, "bf16_scales"),
        .hint8_scale = try parseOptStr(a, obj, "hint8_scale"),
        .pack_name = try parseOptStr(a, obj, "pack_name"),
    };
}

fn parseHint8(a: Allocator, value: *const std.json.Value) Error!Hint8 {
    if (value.* != .object) return Error.InvalidConfig;
    const obj = &value.object;
    return .{
        .format = try parseOptStr(a, obj, "format"),
        .layout = try parseOptStr(a, obj, "layout"),
        .hadamard = try parseOptU32(obj, "hadamard"),
        .block_size = try parseOptU32(obj, "block_size"),
        .bf16_scales = try parseOptBool(obj, "bf16_scales"),
        .hint8_scale = try parseOptStr(a, obj, "hint8_scale"),
        .pack_name = try parseOptStr(a, obj, "pack_name"),
    };
}

fn parseHint8Trunk(a: Allocator, value: *const std.json.Value) Error!Hint8Trunk {
    if (value.* != .object) return Error.InvalidConfig;
    const obj = &value.object;
    var trunk: Hint8Trunk = .{
        .format = try parseOptStr(a, obj, "format"),
        .file = try parseOptStr(a, obj, "file"),
        .sites = try parseStringList(a, obj, "sites"),
    };
    if (obj.getPtr("layers")) |layers_val| {
        switch (layers_val.*) {
            .null => {},
            .integer => |n| {
                if (n < 0 or n > std.math.maxInt(u32)) return Error.InvalidConfig;
                trunk.layers = @intCast(n);
            },
            .number_string => |s| trunk.layers = std.fmt.parseInt(u32, s, 10) catch return Error.InvalidConfig,
            .array => {
                trunk.layers_list = try parseU32List(a, obj, "layers");
            },
            else => return Error.InvalidConfig,
        }
    }
    if (obj.getPtr("convert")) |convert_val| {
        switch (convert_val.*) {
            .null => {},
            .bool => |b| trunk.convert_bool = b,
            .string => |s| trunk.convert = a.dupe(u8, s) catch return Error.OutOfMemory,
            else => return Error.InvalidConfig,
        }
    }
    return trunk;
}

fn parsePleNgramQuant(a: Allocator, value: *const std.json.Value) Error!PleNgramQuant {
    if (value.* != .object) return Error.InvalidConfig;
    const obj = &value.object;
    return .{
        .format = try parseOptStr(a, obj, "format"),
        .row_width = try parseOptU32(obj, "row_width"),
        .row_bytes = try parseOptU32(obj, "row_bytes"),
        .lut = try parseOptStr(a, obj, "lut"),
        .lut_sha256 = try parseOptDigest(a, obj, "lut_sha256"),
        .rotation = try parseOptStr(a, obj, "rotation"),
        .rows = try parseOptU64(obj, "rows"),
        .shards = try parseOptU32(obj, "shards"),
    };
}

fn parsePleNgramTable(a: Allocator, value: *const std.json.Value) Error!PleNgramTable {
    if (value.* != .object) return Error.InvalidConfig;
    const obj = &value.object;
    return .{
        .repo = try parseOptStr(a, obj, "repo"),
        .dir = try parseOptStr(a, obj, "dir"),
        .sha256 = try parseOptDigest(a, obj, "sha256"),
    };
}
