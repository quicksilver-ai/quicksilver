// SPDX-License-Identifier: Apache-2.0
//! Zero-default comptime fusion contract vocabulary (`quickgroup-fusion`, FUS-1).
//!
//! Single source of truth for Kernel Groups (#221), Zero-Overhead Fusion (#223),
//! `quickformats` device-side loader nodes (#177), and fail-closed contracts (#249).
//!
//! Invariants:
//! - Reuses single-owner enums from `quicksilver` (`MathOrder`, `DType`, `BackendKind`,
//!   `MAX_METAL_BUFFERS`, `op_contract.OperandRole`) and `quickformats` (`manifest.TransformKind`,
//!   `QuantFormat`) with zero copied enums.
//! - Zero default field values on any contract, slot, or node struct: omitting any
//!   field is a Zig compile error, and unknown enum integers fail closed (`fromInt`).
//! - Carries no declared precision, fast-math, tail-safety, or cross-lane kernel facts;
//!   those return only when computed from compiled AIR by the G-AIR reader.
//! - Register counts and shared-memory sizes come exclusively from compiler statistics.

const std = @import("std");
const qs = @import("quicksilver");
const qf = @import("quickformats");

pub const ParseError = error{UnknownEnumValue};

// Single-owner re-exports (no copies).
pub const MathOrder = qs.types.MathOrder;
pub const MathMode = qs.types.MathMode;
pub const DType = qs.types.DType;
pub const BackendKind = qs.BackendKind;
pub const OperandRole = qs.op_contract.OperandRole;
pub const Error = qs.Error;
pub const FnConstants = qs.FnConstants;
pub const MAX_FN_CONSTANTS: usize = qs.FnConstants.capacity;
pub const MAX_METAL_BUFFERS: u8 = @intCast(qs.types.MAX_METAL_BUFFERS);
pub const MAX_INLINE_BYTES: usize = qs.types.MAX_INLINE_BYTES;
pub const TransformKind = qf.manifest.TransformKind;
pub const QuantFormat = qf.QuantFormat;

// Single-owner math-mode policy re-exports from `packages/quicksilver-core/backend/math_mode.zig` (#520 MM-1).
pub const KernelGroup = qs.math_mode.KernelGroup;
pub const MetalStd = qs.math_mode.MetalStd;
pub const fromOrder = qs.math_mode.fromOrder;
pub const groupMathMode = qs.math_mode.groupMathMode;
pub const pipelineMathMode = qs.math_mode.pipelineMathMode;

pub fn mathOrderFromInt(v: u8) ParseError!MathOrder {
    return std.enums.fromInt(MathOrder, v) orelse ParseError.UnknownEnumValue;
}

pub fn backendKindFromInt(v: u8) ParseError!BackendKind {
    return std.enums.fromInt(BackendKind, v) orelse ParseError.UnknownEnumValue;
}

pub fn dtypeFromInt(v: u8) ParseError!DType {
    return std.enums.fromInt(DType, v) orelse ParseError.UnknownEnumValue;
}

/// Encoder buffer binding limit taken from the runtime owner (`packages/quicksilver-core/types.zig` `MAX_METAL_BUFFERS`,
/// which both the Metal and CUDA backends in `packages/quicksilver-core/backend/` enforce as the HAL slot cap).
pub fn maxBufferBindings(backend: BackendKind) u8 {
    return switch (backend) {
        .metal, .cuda, .hip, .rdna4_hsa => MAX_METAL_BUFFERS,
    };
}

const RESERVED_CPP_IDENTIFIERS = std.StaticStringMap(void).initComptime(.{
    // C++14 keywords
    .{ "alignas", {} },   .{ "alignof", {} },       .{ "and", {} },          .{ "and_eq", {} },
    .{ "asm", {} },       .{ "auto", {} },          .{ "bitand", {} },       .{ "bitor", {} },
    .{ "bool", {} },      .{ "break", {} },         .{ "case", {} },         .{ "catch", {} },
    .{ "char", {} },      .{ "char16_t", {} },      .{ "char32_t", {} },     .{ "class", {} },
    .{ "compl", {} },     .{ "const", {} },         .{ "constexpr", {} },    .{ "const_cast", {} },
    .{ "continue", {} },  .{ "decltype", {} },      .{ "default", {} },      .{ "delete", {} },
    .{ "do", {} },        .{ "double", {} },        .{ "dynamic_cast", {} }, .{ "else", {} },
    .{ "enum", {} },      .{ "explicit", {} },      .{ "export", {} },       .{ "extern", {} },
    .{ "false", {} },     .{ "float", {} },         .{ "for", {} },          .{ "friend", {} },
    .{ "goto", {} },      .{ "if", {} },            .{ "inline", {} },       .{ "int", {} },
    .{ "long", {} },      .{ "mutable", {} },       .{ "namespace", {} },    .{ "new", {} },
    .{ "noexcept", {} },  .{ "not", {} },           .{ "not_eq", {} },       .{ "nullptr", {} },
    .{ "operator", {} },  .{ "or", {} },            .{ "or_eq", {} },        .{ "private", {} },
    .{ "protected", {} }, .{ "public", {} },        .{ "register", {} },     .{ "reinterpret_cast", {} },
    .{ "return", {} },    .{ "short", {} },         .{ "signed", {} },       .{ "sizeof", {} },
    .{ "static", {} },    .{ "static_assert", {} }, .{ "static_cast", {} },  .{ "struct", {} },
    .{ "switch", {} },    .{ "template", {} },      .{ "this", {} },         .{ "thread_local", {} },
    .{ "throw", {} },     .{ "true", {} },          .{ "try", {} },          .{ "typedef", {} },
    .{ "typeid", {} },    .{ "typename", {} },      .{ "union", {} },        .{ "unsigned", {} },
    .{ "using", {} },     .{ "virtual", {} },       .{ "void", {} },         .{ "volatile", {} },
    .{ "wchar_t", {} },   .{ "while", {} },         .{ "xor", {} },          .{ "xor_eq", {} },
    // Metal/CUDA/HIP language keywords and built-in scalar types (non-language collisions
    // with qs_kernel.h and generated symbols are prevented structurally by the `qs_`/`Qs`/`QS_`
    // prefix and `__` separator rules below).
    .{ "device", {} },    .{ "constant", {} },      .{ "threadgroup", {} },  .{ "kernel", {} },
    .{ "half", {} },      .{ "bfloat", {} },        .{ "uint", {} },
});

/// Returns true iff `name` is a valid, unreserved C++14/Metal/CUDA user identifier:
/// - `[A-Za-z_][A-Za-z0-9_]*`
/// - does not contain `__` (reserved for generated derived symbols such as `<sym>__Ctx` and `<sym>__CheckSig`)
/// - does not start with `qs_`, `Qs`, or `QS_` (case-sensitive; owned by `qs_kernel.h` and generated headers)
/// - is not a C++14 or Metal/CUDA/HIP language keyword.
pub fn isValidCppIdent(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.mem.startsWith(u8, name, "qs_") or
        std.mem.startsWith(u8, name, "Qs") or
        std.mem.startsWith(u8, name, "QS_"))
    {
        return false;
    }
    const first = name[0];
    if (!((first >= 'a' and first <= 'z') or (first >= 'A' and first <= 'Z') or first == '_')) return false;
    var prev_underscore = (first == '_');
    for (name[1..]) |ch| {
        const is_alpha = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z');
        const is_digit = (ch >= '0' and ch <= '9');
        if (!(is_alpha or is_digit or ch == '_')) return false;
        if (ch == '_' and prev_underscore) return false;
        prev_underscore = (ch == '_');
    }
    return !RESERVED_CPP_IDENTIFIERS.has(name);
}

pub const MAX_SMEM_BYTES: u32 = 32768;
pub const MAX_SMEM_DECLS: usize = 16;
pub const SMEM_DECL_ALIGN: u32 = 16;

/// Metal system attribute profile emitted for a `MapCore` device entrypoint.
pub const MetalAttrProfile = enum {
    /// Full 6 attributes (`QS_METAL_ATTRS`: tgid3, tid3, tflat, lsize3, lane, sgi).
    full,
    /// Minimal 3 attributes (`QS_METAL_MIN_ATTRS`: tgid3, lane, sgi).
    minimal,
    /// Minimal 3 attributes with 16-bit lane/sgi (`QS_METAL_MIN_U16_ATTRS`: tgid3, ushort lane, ushort sgi).
    minimal_u16,
    /// Minimal + hardware flat threadgroup index (`QS_METAL_MIN_TIDX_ATTRS`: tgid3, tflat, lane, sgi).
    minimal_tidx,
    /// 1D global grid position only (`QS_METAL_GRID1_ATTRS`: `uint qs_gid1 [[thread_position_in_grid]]`).
    grid_1d,
    /// 2D global grid position only (`QS_METAL_GRID2_ATTRS`: `uint2 qs_gid2 [[thread_position_in_grid]]`).
    grid_2d,
    /// 3D global grid position only (`QS_METAL_GRID3_ATTRS`: `uint3 qs_gid3 [[thread_position_in_grid]]`).
    grid_3d,
    /// 1D threadgroup index + flat thread index (`QS_METAL_TG1_TID_ATTRS`: `uint qs_tg1, uint qs_tflat`).
    tg1_tid,
    /// 2D threadgroup index + simd lane index (`QS_METAL_TG2_LANE_ATTRS`: `uint2 qs_tg2, uint qs_lane`).
    tg2_lane,
    /// 2D threadgroup index + simdgroup + simd lane index (`QS_METAL_TG2_LANE_SG_ATTRS`: `uint2 qs_tg2, uint qs_sgi, uint qs_lane`).
    tg2_lane_sg,
    /// 3D threadgroup index + simd lane index (`QS_METAL_TG3_LANE_ATTRS`: `uint3 qs_tg3, uint qs_lane`).
    tg3_lane,
};

/// Closed element-type vocabulary for `MapCore.smem_decls` typed threadgroup/shared arrays.
pub const SmemElemType = enum {
    u8,
    i8,
    u16,
    f16,
    bf16,
    u32,
    i32,
    f32,
    atomic_u32,

    pub fn byteSize(self: SmemElemType) u32 {
        return switch (self) {
            .u8, .i8 => 1,
            .u16, .f16, .bf16 => 2,
            .u32, .i32, .f32, .atomic_u32 => 4,
        };
    }

    pub fn byteAlign(self: SmemElemType) u32 {
        return self.byteSize();
    }

    pub fn cppTypeName(self: SmemElemType) []const u8 {
        return switch (self) {
            .u8 => "qs_u8",
            .i8 => "qs_i8",
            .u16 => "qs_u16",
            .f16 => "qs_native_f16",
            .bf16 => "qs_native_bf16",
            .u32 => "qs_u32",
            .i32 => "qs_i32",
            .f32 => "float",
            .atomic_u32 => "qs_atomic_u32",
        };
    }
};

/// One typed static threadgroup/shared array declared in `QS_KERNEL` and passed to `Core::run(...)`.
/// Zero defaults: omitting any field is a Zig compile error.
pub const SmemArrayDecl = struct {
    name: []const u8,
    elem_type: SmemElemType,
    count: u32,

    pub fn byteSize(self: SmemArrayDecl) u64 {
        return @as(u64, self.count) * @as(u64, self.elem_type.byteSize());
    }
};

/// Single-owner fail-closed validator for `MapCore.smem_decls`.
/// Returns `null` when valid, or a human-readable refusal reason on any violation.
/// Note: sums arrays as one contiguous 16-byte-aligned layout (matching `__attribute__((aligned(16)))`
/// emitted on every typed `QS_SHARED` global); backend compilers place and pad separate threadgroup
/// globals independently and enforce the hard hardware limit at pipeline compile time.
pub fn validateSmemDecls(decls: []const SmemArrayDecl) ?[]const u8 {
    if (decls.len > MAX_SMEM_DECLS) {
        return "MapCore smem_decls exceeds MAX_SMEM_DECLS (16)";
    }
    var total_bytes: u64 = 0;
    for (decls, 0..) |d, i| {
        if (d.count == 0) {
            return "MapCore smem_decls entry count must be > 0";
        }
        if (!isValidCppIdent(d.name)) {
            return "MapCore smem_decls entry name must be a valid unreserved C++ identifier";
        }
        for (decls[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, d.name)) {
                return "MapCore smem_decls contains duplicate array name";
            }
        }
        const a: u64 = @max(@as(u64, SMEM_DECL_ALIGN), @as(u64, d.elem_type.byteAlign()));
        total_bytes = (total_bytes + a - 1) & ~(a - 1);
        total_bytes += d.byteSize();
        if (total_bytes > MAX_SMEM_BYTES) {
            return "MapCore smem_decls aligned total exceeds 32768 bytes";
        }
    }
    return null;
}

pub const BackendMask = struct {
    metal: bool,
    cuda: bool,
    hip: bool,
    rdna4_hsa: bool,

    pub fn intersect(a: BackendMask, b: BackendMask) BackendMask {
        return .{
            .metal = a.metal and b.metal,
            .cuda = a.cuda and b.cuda,
            .hip = a.hip and b.hip,
            .rdna4_hsa = a.rdna4_hsa and b.rdna4_hsa,
        };
    }

    pub fn contains(self: BackendMask, backend: BackendKind) bool {
        return switch (backend) {
            .metal => self.metal,
            .cuda => self.cuda,
            .hip => self.hip,
            .rdna4_hsa => self.rdna4_hsa,
        };
    }

    pub fn isEmpty(self: BackendMask) bool {
        return !(self.metal or self.cuda or self.hip or self.rdna4_hsa);
    }
};

pub const NodeRole = enum(u8) {
    core_gemv = 0,
    core_map = 1,
    core_rope = 2,
    source_loader = 3,
    hook_prologue = 4,
    hook_epilogue = 5,
    prepass_reduce = 6,
    k_fold = 7,
    core_matmul = 8,
    block_encoder = 9,
    tee_store = 10,
    indexed_gather = 11,
    indexed_scatter = 12,
    grouped_reduce = 13,
    route_histogram = 14,
    fixed_point_scatter = 15,
    mask_hook = 16,
    stencil_conv = 17,
    dual_loader = 18,
    row_select_epilogue = 19,
    bounded_topk = 20,
    int8_attn_quant = 21,
    index_map = 22,

    pub fn fromInt(v: u8) ParseError!NodeRole {
        return std.enums.fromInt(NodeRole, v) orelse ParseError.UnknownEnumValue;
    }
};

/// Layout and simdgroup-grid config consumed exclusively by `NaxBf16MatmulCore` (zero defaults).
/// Attached only to `NaxBf16MatmulCore` graphs so INT8 `MatmulCore` rows carry zero unconsumed fields.
pub const Bf16TileLayout = struct {
    /// True for NT (`A @ B^T`, weights stored `[N, K]`); false for NN (`A @ B`, weights `[K, N]`).
    transpose_b: bool,
    /// Compile-time dimension-alignment hints enabling interior-only fast paths without edge predicates.
    align_m: bool,
    align_n: bool,
    align_k: bool,
    /// Simdgroup tiling grid (`wm * wn == nsg`, `bm % wm == 0`, `bn % wn == 0`).
    wm: u8,
    wn: u8,
};

/// Single-source comptime tile & dispatch configuration for `MatmulCore` (zero defaults).
/// Emitted directly into generated `Binding::Tile` constants — zero hand-written C++ traits.
pub const MatmulTileConfig = struct {
    bm: u16,
    bn: u16,
    fg: u16,
    nsg: u16,
    sg_b: u16,
    mode2_pipe: bool,
    paired_n: bool,
    split_k: u16,
    swz: u8,
    /// Compile-time N (or INTER for paired gate/up) specialization (0 = runtime `p.qs__op_n_dim`).
    comptime_n: u32,
    /// Compile-time K specialization (0 = runtime `p.qs__op_k_dim`).
    comptime_k: u32,
    /// Optional BF16 NAX layout/grid traits; present only for `NaxBf16MatmulCore` graphs (`null` for INT8 cores).
    bf16_layout: ?Bf16TileLayout,

    pub fn isValid(self: MatmulTileConfig) bool {
        if (self.bm == 0 or self.bn == 0 or self.fg == 0) return false;
        if (self.nsg == 0 or self.sg_b == 0 or self.split_k == 0 or self.swz > 4) return false;
        if (self.bf16_layout) |bl| {
            if (bl.wm == 0 or bl.wn == 0) return false;
            const sg_grid: u32 = @as(u32, bl.wm) * @as(u32, bl.wn);
            if (sg_grid != @as(u32, self.nsg) and sg_grid * @as(u32, self.split_k) != @as(u32, self.nsg)) return false;
            if ((self.bm % @as(u16, bl.wm)) != 0 or (self.bn % @as(u16, bl.wn)) != 0) return false;
        }
        if (self.comptime_k != 0) {
            const k_unit: u32 = @as(u32, self.fg) * @as(u32, self.split_k);
            if ((self.comptime_k % k_unit) != 0) return false;
        }
        if (self.paired_n and self.comptime_n != 0) {
            if (self.comptime_n < 256 or (self.comptime_n % 256) != 0) return false;
        }
        const threads: u32 = @as(u32, self.nsg) * 32;
        const elems: u32 = @as(u32, self.bm) * @as(u32, self.bn);
        if ((elems % threads) != 0) return false;
        const cap: u32 = elems / threads;
        return cap >= 1 and cap <= 64;
    }
};

pub const SlotPhase = enum(u8) {
    pre_core = 0,
    post_core = 1,

    pub fn fromInt(v: u8) ParseError!SlotPhase {
        return std.enums.fromInt(SlotPhase, v) orelse ParseError.UnknownEnumValue;
    }
};

/// Canonical slot identity derived strictly from the enclosing core's slot field name.
pub const SlotKind = enum(u8) {
    act = 0,
    act_prepass = 1,
    weight = 2,
    k_fold = 3,
    store = 4,
    map_in = 5,
    rope_epilogue = 6,
    prologue_chain = 7,
    epilogue_chain = 8,
    root_core = 9,
    src_index = 10,
    dst_index = 11,
    lhs_index = 12,
    rhs_index = 13,

    pub fn fromInt(v: u8) ParseError!SlotKind {
        return std.enums.fromInt(SlotKind, v) orelse ParseError.UnknownEnumValue;
    }

    pub fn phase(self: SlotKind) SlotPhase {
        return switch (self) {
            .act, .act_prepass, .weight, .k_fold, .map_in, .prologue_chain, .root_core, .src_index, .dst_index, .lhs_index, .rhs_index => .pre_core,
            .store, .rope_epilogue, .epilogue_chain => .post_core,
        };
    }
};

pub const Granularity = enum(u8) {
    element = 0,
    block_1d = 1,
    tile_2d = 2,
    row_segment = 3,

    pub fn fromInt(v: u8) ParseError!Granularity {
        return std.enums.fromInt(Granularity, v) orelse ParseError.UnknownEnumValue;
    }
};

/// Fixed-lane register vector type for KGDAG vector loader/store hooks (zero defaults).
/// Restricted to the exact lane widths used by live kernels (`lanes` in `{4, 8, 16}`).
pub const VecType = struct {
    elem: DType,
    lanes: u8,

    pub fn eql(a: VecType, b: VecType) bool {
        return a.elem == b.elem and a.lanes == b.lanes;
    }

    pub fn isValid(self: VecType) bool {
        return switch (self.elem) {
            .bfloat16 => self.lanes == 4 or self.lanes == 8,
            .float32, .uint32 => self.lanes == 4,
            .uint8 => self.lanes == 16,
            else => false,
        };
    }

    pub fn byteWidth(self: VecType) u32 {
        return @as(u32, self.lanes) * @as(u32, @intCast(self.elem.byteSize()));
    }

    pub fn cppTypeName(self: VecType) []const u8 {
        return switch (self.elem) {
            .bfloat16 => switch (self.lanes) {
                4 => "qs_bf16x4",
                8 => "qs_bf16x8",
                else => unreachable,
            },
            .float32 => switch (self.lanes) {
                4 => "qs_f32x4",
                else => unreachable,
            },
            .uint32 => switch (self.lanes) {
                4 => "qs_u32x4",
                else => unreachable,
            },
            .uint8 => switch (self.lanes) {
                16 => "qs_u8x16",
                else => unreachable,
            },
            else => unreachable,
        };
    }
};

/// Element/storage/vector value type composed strictly from single-owner `DType` and `QuantFormat`.
pub const ValueType = union(enum) {
    dtype: DType,
    quant: QuantFormat,
    vec: VecType,

    pub fn isValid(self: ValueType) bool {
        return switch (self) {
            .dtype, .quant => true,
            .vec => |v| v.isValid(),
        };
    }

    pub fn eql(a: ValueType, b: ValueType) bool {
        return switch (a) {
            .dtype => |da| switch (b) {
                .dtype => |db| da == db,
                .quant, .vec => false,
            },
            .quant => |qa| switch (b) {
                .quant => |qb| qa == qb,
                .dtype, .vec => false,
            },
            .vec => |va| switch (b) {
                .vec => |vb| va.eql(vb),
                .dtype, .quant => false,
            },
        };
    }

    /// True iff a writable/readable device buffer of element type `buf_vt` is compatible with
    /// this register/logical value type. For `.vec`, accepts scalar buffers of `vec.elem` or
    /// packed 32-bit `uint32` buffers when the vector width is a multiple of 4 bytes.
    pub fn matchesBufferType(self: ValueType, buf_vt: ValueType) bool {
        return switch (self) {
            .dtype, .quant => buf_vt.eql(self),
            .vec => |v| v.isValid() and (buf_vt.eql(.{ .dtype = v.elem }) or
                ((v.byteWidth() % 4) == 0 and buf_vt.eql(.{ .dtype = .uint32 }))),
        };
    }

    /// Exhaustive C++14 storage type mapping (no catch-all; adding a `DType` or `QuantFormat`
    /// requires updating this mapping explicitly).
    pub fn cppTypeName(self: ValueType) []const u8 {
        return switch (self) {
            .dtype => |d| switch (d) {
                .bool_, .uint8 => "qs_u8",
                .int8 => "qs_i8",
                .uint16 => "qs_u16",
                .int16 => "qs_i16",
                .uint32 => "qs_u32",
                .int32 => "qs_i32",
                .uint64 => "qs_u64",
                .int64 => "qs_i64",
                .float16 => "qs_f16",
                .float32 => "float",
                .bfloat16 => "qs_bf16",
            },
            .quant => |q| switch (q) {
                .fp32 => "float",
                .fp16 => "qs_f16",
                .bf16 => "qs_bf16",
                .hint8_h256, .gguf_q8_0, .q8_1_f32, .bitnet_i2_s => "qs_i8",
                .fp8_e4m3,
                .fp8_e5m2,
                .mxfp8_e4m3,
                .mxfp6_e3m2,
                .mxfp4,
                .nvfp4,
                .hint4l_g16_h256,
                .hint4m_g32_h256,
                .mlx_q8_g64,
                .mlx_q6_g64,
                .mlx_q4_g64,
                .mlx_q4_g32,
                .mlx_q3_g64,
                .mlx_q2_g64,
                .gguf_q6_k,
                .gguf_q5_k,
                .gguf_q4_k,
                .gguf_q4_0,
                .gguf_q3_k,
                .gguf_q2_k,
                .gguf_iq4_xs,
                .awq_int4_g128,
                .nf4_g64,
                => "qs_u8",
            },
            .vec => |v| v.cppTypeName(),
        };
    }
};

pub const ValueTypeSet = struct {
    dtypes: []const DType,
    quants: []const QuantFormat,

    pub fn contains(self: ValueTypeSet, vt: ValueType) bool {
        return switch (vt) {
            .dtype => |d| blk: {
                for (self.dtypes) |x| {
                    if (x == d) break :blk true;
                }
                break :blk false;
            },
            .quant => |q| blk: {
                for (self.quants) |x| {
                    if (x == q) break :blk true;
                }
                break :blk false;
            },
            .vec => |v| v.isValid() and self.contains(.{ .dtype = v.elem }),
        };
    }
};

/// Exact `(input -> output)` type pair for a node or slot (zero defaults).
pub const TypePair = struct {
    in: ValueType,
    out: ValueType,

    pub fn eql(a: TypePair, b: TypePair) bool {
        return a.in.eql(b.in) and a.out.eql(b.out);
    }
};

/// Width ratio between input and output logical elements (e.g. `1:1` normal, `2:1` gated).
pub const WidthRatio = struct {
    in_width: u16,
    out_width: u16,

    pub fn eql(a: WidthRatio, b: WidthRatio) bool {
        return a.in_width == b.in_width and a.out_width == b.out_width;
    }

    pub fn isValid(self: WidthRatio) bool {
        return self.in_width > 0 and self.out_width > 0;
    }
};

/// Tile shape in `(M, N, K)` elements (zero defaults; every dimension must be > 0).
pub const TileShape = struct {
    m: u16,
    n: u16,
    k: u16,

    pub fn eql(a: TileShape, b: TileShape) bool {
        return a.m == b.m and a.n == b.n and a.k == b.k;
    }

    pub fn isValid(self: TileShape) bool {
        return self.m > 0 and self.n > 0 and self.k > 0;
    }
};

pub const TransformSet = struct {
    none: bool,
    fwht_256: bool,
    fwht_block: bool,
    g_idx_perm: bool,

    pub const only_none: TransformSet = .{
        .none = true,
        .fwht_256 = false,
        .fwht_block = false,
        .g_idx_perm = false,
    };

    pub fn contains(self: TransformSet, t: TransformKind) bool {
        return switch (t) {
            .none => self.none,
            .fwht_256 => self.fwht_256,
            .fwht_block => self.fwht_block,
            .g_idx_perm => self.g_idx_perm,
        };
    }
};

pub const ContextMask = struct {
    row_idx: bool,
    col_idx: bool,
    k_idx: bool,
    batch_idx: bool,
    group_idx: bool,
    lane_idx: bool,
    warp_idx: bool,
    row_len: bool,
    head_idx: bool,

    pub const empty: ContextMask = .{
        .row_idx = false,
        .col_idx = false,
        .k_idx = false,
        .batch_idx = false,
        .group_idx = false,
        .lane_idx = false,
        .warp_idx = false,
        .row_len = false,
        .head_idx = false,
    };

    pub fn isSubsetOf(need: ContextMask, avail: ContextMask) bool {
        if (need.row_idx and !avail.row_idx) return false;
        if (need.col_idx and !avail.col_idx) return false;
        if (need.k_idx and !avail.k_idx) return false;
        if (need.batch_idx and !avail.batch_idx) return false;
        if (need.group_idx and !avail.group_idx) return false;
        if (need.lane_idx and !avail.lane_idx) return false;
        if (need.warp_idx and !avail.warp_idx) return false;
        if (need.row_len and !avail.row_len) return false;
        if (need.head_idx and !avail.head_idx) return false;
        return true;
    }
};

pub const LoadSchedule = enum(u8) {
    default = 0,
    load_before_prologue = 1,

    pub fn fromInt(v: u8) ParseError!LoadSchedule {
        return std.enums.fromInt(LoadSchedule, v) orelse ParseError.UnknownEnumValue;
    }
};

/// Buffer address space (`none` is unrepresentable for buffer operands).
pub const AddrSpace = enum(u8) {
    device_global = 1,
    constant = 2,
    threadgroup = 3,

    pub fn fromInt(v: u8) ParseError!AddrSpace {
        return std.enums.fromInt(AddrSpace, v) orelse ParseError.UnknownEnumValue;
    }
};

pub const AddrSpaceSet = struct {
    device_global: bool,
    constant: bool,
    threadgroup: bool,

    pub fn contains(self: AddrSpaceSet, a: AddrSpace) bool {
        return switch (a) {
            .device_global => self.device_global,
            .constant => self.constant,
            .threadgroup => self.threadgroup,
        };
    }
};

/// Buffer index domain (`none` is unrepresentable for buffer operands).
pub const IndexDomain = enum(u8) {
    element = 1,
    row = 2,
    col = 3,
    block = 4,
    group = 5,
    tile = 6,
    flat_param = 7,
    indexed_list = 8,
    mask = 9,
    stencil_state = 10,

    pub fn fromInt(v: u8) ParseError!IndexDomain {
        return std.enums.fromInt(IndexDomain, v) orelse ParseError.UnknownEnumValue;
    }
};

pub const IndexDomainSet = struct {
    element: bool,
    row: bool,
    col: bool,
    block: bool,
    group: bool,
    tile: bool,
    flat_param: bool,
    indexed_list: bool,
    mask: bool,
    stencil_state: bool,

    pub fn contains(self: IndexDomainSet, d: IndexDomain) bool {
        return switch (d) {
            .element => self.element,
            .row => self.row,
            .col => self.col,
            .block => self.block,
            .group => self.group,
            .tile => self.tile,
            .flat_param => self.flat_param,
            .indexed_list => self.indexed_list,
            .mask => self.mask,
            .stencil_state => self.stencil_state,
        };
    }
};

/// Buffer-only operand facts (scalars carry only their `OperandRole` tag, never a `ValueType`).
pub const BufferOperand = struct {
    value_type: ValueType,
    addr_space: AddrSpace,
    index_domain: IndexDomain,
};

pub const FusionRoleError = error{
    ScalarU64UnsupportedInFusion,
};

/// Verify that an `op_contract.OperandRole` is supported in fusion graphs.
/// `.scalar_u64` is structurally banned from fusion `OperandSpec` so 64-bit GPU device
/// addresses are unrepresentable in fusion `Params`.
pub fn checkFusionOperandRole(r: OperandRole) FusionRoleError!void {
    if (r == .scalar_u64) return FusionRoleError.ScalarU64UnsupportedInFusion;
}

/// Fusion operand specification: mirrors every `op_contract.OperandRole` except `.scalar_u64`
/// (structurally omitted so 64-bit device pointers cannot be represented in fusion `Params`).
/// Note: `.buffer_wo` is treated conservatively as writable (`QS_BUF_OUT`, same as `.buffer_rw`)
/// until AIR verification proves store-only access.
pub const OperandSpec = union(enum) {
    none: void,
    buffer_ro: BufferOperand,
    buffer_rw: BufferOperand,
    buffer_wo: BufferOperand,
    scalar_u32: void,
    scalar_i32: void,
    scalar_f32: void,

    comptime {
        // Compile-time 1-to-1 sync with `op_contract.OperandRole` minus the banned `.scalar_u64`.
        for (std.enums.values(OperandRole)) |r| {
            const name = @tagName(r);
            if (r == .scalar_u64) {
                if (@hasField(@This(), name)) {
                    @compileError("OperandSpec must not declare banned .scalar_u64 field");
                }
            } else {
                if (!@hasField(@This(), name)) {
                    @compileError("OperandSpec missing op_contract.OperandRole variant: " ++ name);
                }
            }
        }
    }

    pub fn role(self: OperandSpec) OperandRole {
        return switch (self) {
            .none => .none,
            .buffer_ro => .buffer_ro,
            .buffer_rw => .buffer_rw,
            .buffer_wo => .buffer_wo,
            .scalar_u32 => .scalar_u32,
            .scalar_i32 => .scalar_i32,
            .scalar_f32 => .scalar_f32,
        };
    }

    pub fn buffer(self: OperandSpec) ?BufferOperand {
        return switch (self) {
            .buffer_ro, .buffer_rw, .buffer_wo => |b| b,
            .none, .scalar_u32, .scalar_i32, .scalar_f32 => null,
        };
    }
};

/// Single operand declaration owned by a node (buffers and in-struct scalars; zero defaults).
/// `required` marks host launch-time nullability (consumed by FUS-3); Rule 5 validates every
/// non-`.none` buffer operand regardless of `required`.
pub const OperandDecl = struct {
    name: []const u8,
    spec: OperandSpec,
    required: bool,
};

/// Constraints imposed by a core slot on every non-`.none` buffer operand of attached children.
pub const OperandConstraints = struct {
    allowed_value_types: ValueTypeSet,
    allowed_addr_spaces: AddrSpaceSet,
    allowed_index_domains: IndexDomainSet,
    max_buffers: u8,
};

/// Slot acceptance contract declared by a core or parent link (zero defaults).
/// Slot identity (`SlotKind`) is derived strictly from the enclosing slot field name.
pub const SlotContract = struct {
    accepted_granularity: Granularity,
    accepted_tiles: []const TileShape,
    accepted_type_pairs: []const TypePair,
    accepted_width_ratio: WidthRatio,
    accepted_transforms: TransformSet,
    available_context: ContextMask,
    operand_constraints: OperandConstraints,
    supports_load_before_prologue: bool,
};

/// Single-source node contract (zero defaults; no declared precision, tail, or cross-lane flags).
pub const NodeContract = struct {
    role: NodeRole,
    in_arity: u8,
    out_arity: u8,
    granularity: Granularity,
    supported_tiles: []const TileShape,
    type_pairs: []const TypePair,
    width_ratio: WidthRatio,
    output_transform: TransformKind,
    operands: []const OperandDecl,
    needs_context: ContextMask,
    load_schedule: LoadSchedule,
    block_m: u16,
    block_k: u16,
    cpp_symbol: []const u8,
    cpp_header: []const u8,
};

/// Per-backend kernel entry metadata (device selection stays in `quickdevice` `devmatch`).
pub const DeviceImpl = struct {
    entry_symbol: []const u8,
    source_file: []const u8,
};

pub const BackendImpls = struct {
    metal: ?DeviceImpl,
    cuda: ?DeviceImpl,
    hip: ?DeviceImpl,
    rdna4_hsa: ?DeviceImpl,

    pub fn mask(self: BackendImpls) BackendMask {
        return .{
            .metal = self.metal != null,
            .cuda = self.cuda != null,
            .hip = self.hip != null,
            .rdna4_hsa = self.rdna4_hsa != null,
        };
    }

    pub fn get(self: BackendImpls, backend: BackendKind) ?DeviceImpl {
        return switch (backend) {
            .metal => self.metal,
            .cuda => self.cuda,
            .hip => self.hip,
            .rdna4_hsa => self.rdna4_hsa,
        };
    }
};

/// Host-side dimension guard for quantized NAX MatmulCore dispatches with arbitrary K block quantum (`16/32/64/256`).
pub fn validateNaxKQuantum(k: u32, quantum: u32) error{InvalidNaxKDim}!void {
    if (quantum == 0 or k == 0 or (k % quantum) != 0) return error.InvalidNaxKDim;
}

/// Host-side dimension guard for 256-wide block-quantized NAX MatmulCore dispatches.
/// Device kernels iterate `K / 256` full 256-element blocks, so `K == 0` or `K % 256 != 0`
/// would silently drop tail columns unless refused by the host dispatch wrapper.
pub fn validateNaxBlock256K(k: u32) error{InvalidNaxKDim}!void {
    return validateNaxKQuantum(k, 256);
}

/// Host-side dimension guard for 256-wide FWHT output blocks (`MOE-11` SwiGLU+FWHT256+Quant).
pub fn validateNaxBlock256Inter(inter: u32) error{InvalidNaxNDim}!void {
    if (inter == 0 or (inter % 256) != 0) return error.InvalidNaxNDim;
}

/// Zero-default Metal 4.0 AIR zero-overhead proof specification registered by each NAX kernel
/// group (`packages/quickgroup-<group>/air_proofs.zig`) and executed by
/// `tools/fusion_zero_overhead_check.zig`.
pub const Metal4AirProofSpec = struct {
    label: []const u8,
    graph_id: []const u8,
    generated_filename: []const u8,
    k_marker: []const u8,
    gen_fn: []const u8,
    dir_fn: []const u8,
    direct_tail: []const u8,
    mut_needle: []const u8,
    mut_replacement: []const u8,
    file_gen: []const u8,
    file_dir: []const u8,
    file_mut: []const u8,
    ll_gen: []const u8,
    ll_dir: []const u8,
    ll_mut: []const u8,
};

test "contract: NAX block-256 host guards refuse zero and non-multiples of 256" {
    for ([_]u32{ 0, 1, 64, 128, 255, 257, 511, 2049 }) |bad| {
        try std.testing.expectError(error.InvalidNaxKDim, validateNaxBlock256K(bad));
        try std.testing.expectError(error.InvalidNaxNDim, validateNaxBlock256Inter(bad));
    }
    for ([_]u32{ 256, 512, 768, 1024, 1536, 2048, 4096 }) |good| {
        try validateNaxBlock256K(good);
        try validateNaxBlock256Inter(good);
    }
}

test "contract: unknown enum integers fail closed" {
    try std.testing.expectError(ParseError.UnknownEnumValue, mathOrderFromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, backendKindFromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, dtypeFromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, NodeRole.fromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, SlotPhase.fromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, SlotKind.fromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, Granularity.fromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, LoadSchedule.fromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, OperandRole.fromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, AddrSpace.fromInt(0));
    try std.testing.expectError(ParseError.UnknownEnumValue, AddrSpace.fromInt(99));
    try std.testing.expectError(ParseError.UnknownEnumValue, IndexDomain.fromInt(0));
    try std.testing.expectError(ParseError.UnknownEnumValue, IndexDomain.fromInt(99));
}

test "contract: C++ identifier validator refuses keywords, qs_kernel.h prefixes, __ separators, and malformed names" {
    try std.testing.expect(isValidCppIdent("w_packed"));
    try std.testing.expect(isValidCppIdent("RmsScalePrologue"));
    try std.testing.expect(isValidCppIdent("params"));
    try std.testing.expect(isValidCppIdent("_reserved"));
    try std.testing.expect(isValidCppIdent("qsAlpha"));
    try std.testing.expect(isValidCppIdent("QSAlpha"));
    try std.testing.expect(!isValidCppIdent(""));
    try std.testing.expect(!isValidCppIdent("my-buf"));
    try std.testing.expect(!isValidCppIdent("A-B"));
    try std.testing.expect(!isValidCppIdent("0bad"));
    try std.testing.expect(!isValidCppIdent("class"));
    try std.testing.expect(!isValidCppIdent("const"));
    try std.testing.expect(!isValidCppIdent("device"));
    try std.testing.expect(!isValidCppIdent("QsChain"));
    try std.testing.expect(!isValidCppIdent("QsRmsScalePrologue_Ctx"));
    try std.testing.expect(!isValidCppIdent("qs_u32"));
    try std.testing.expect(!isValidCppIdent("qs_fma"));
    try std.testing.expect(!isValidCppIdent("QS_DEVICE"));
    try std.testing.expect(!isValidCppIdent("RmsScalePrologue__Ctx"));
    try std.testing.expect(!isValidCppIdent("RmsScalePrologue__CheckSig"));
    try std.testing.expect(!isValidCppIdent("__reserved"));
    try std.testing.expect(!isValidCppIdent("x\", \"); int injected; //"));
}

test "contract: ValueType.vec accepts only live lane widths and checks buffer compatibility" {
    const valid = [_]struct { vt: ValueType, cpp: []const u8, elem: DType }{
        .{ .vt = .{ .vec = .{ .elem = .bfloat16, .lanes = 4 } }, .cpp = "qs_bf16x4", .elem = .bfloat16 },
        .{ .vt = .{ .vec = .{ .elem = .bfloat16, .lanes = 8 } }, .cpp = "qs_bf16x8", .elem = .bfloat16 },
        .{ .vt = .{ .vec = .{ .elem = .float32, .lanes = 4 } }, .cpp = "qs_f32x4", .elem = .float32 },
        .{ .vt = .{ .vec = .{ .elem = .uint32, .lanes = 4 } }, .cpp = "qs_u32x4", .elem = .uint32 },
        .{ .vt = .{ .vec = .{ .elem = .uint8, .lanes = 16 } }, .cpp = "qs_u8x16", .elem = .uint8 },
    };
    for (valid) |tc| {
        try std.testing.expect(tc.vt.isValid());
        try std.testing.expectEqualStrings(tc.cpp, tc.vt.cppTypeName());
        try std.testing.expect(tc.vt.matchesBufferType(.{ .dtype = tc.elem }));
        try std.testing.expect(tc.vt.matchesBufferType(.{ .dtype = .uint32 }));
        try std.testing.expect(!tc.vt.matchesBufferType(.{ .dtype = .int64 }));
    }

    const invalid = [_]ValueType{
        .{ .vec = .{ .elem = .bfloat16, .lanes = 2 } },
        .{ .vec = .{ .elem = .bfloat16, .lanes = 16 } },
        .{ .vec = .{ .elem = .float32, .lanes = 8 } },
        .{ .vec = .{ .elem = .int8, .lanes = 16 } },
        .{ .vec = .{ .elem = .uint8, .lanes = 4 } },
    };
    for (invalid) |bad| {
        try std.testing.expect(!bad.isValid());
        try std.testing.expect(!bad.matchesBufferType(.{ .dtype = .uint32 }));
    }
}
