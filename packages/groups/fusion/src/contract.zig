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
pub const MAX_METAL_BUFFERS: u8 = @intCast(qs.types.MAX_METAL_BUFFERS);
pub const MAX_INLINE_BYTES: usize = qs.types.MAX_INLINE_BYTES;
pub const TransformKind = qf.manifest.TransformKind;
pub const QuantFormat = qf.QuantFormat;

/// First-class kernel group tag owning per-group D4 compile policy (`groupMathMode`).
/// Zero-default: every graph matrix entry must name its group explicitly.
pub const KernelGroup = enum {
    smoke,
    qwen4,
    nax_bf16,
    nax_int8,
};

/// Single table mapping each `KernelGroup` to its D4 bespoke reference `MathMode` override:
///   - `.qwen4` -> `.mlx_safe` (matches Stock MLX `MTLMathModeSafe` + FP contraction ON).
///   - `.smoke`, `.nax_bf16`, `.nax_int8` -> `null` (follows global `MathOrder` mapping).
pub fn groupMathMode(group: KernelGroup) ?MathMode {
    return switch (group) {
        .qwen4 => .mlx_safe,
        .smoke, .nax_bf16, .nax_int8 => null,
    };
}

/// Single owner of fusion compile `MathMode` for a graph matrix entry:
///   - Per-group D4 bespoke reference mode (`groupMathMode(group)`) applies when non-null.
///   - Otherwise maps global `MathOrder` (`.fast_lossless` -> `.fast` until D5/MM-2; `.mlx` -> `.precise`).
/// MM-1 moves this body into `math_mode.zig`, keeping `group` as its input.
pub fn pipelineMathMode(order: MathOrder, group: KernelGroup) MathMode {
    if (groupMathMode(group)) |gm| return gm;
    return switch (order) {
        .fast_lossless => .fast,
        .mlx => .precise,
    };
}

pub fn mathOrderFromInt(v: u8) ParseError!MathOrder {
    return std.enums.fromInt(MathOrder, v) orelse ParseError.UnknownEnumValue;
}

pub fn backendKindFromInt(v: u8) ParseError!BackendKind {
    return std.enums.fromInt(BackendKind, v) orelse ParseError.UnknownEnumValue;
}

pub fn dtypeFromInt(v: u8) ParseError!DType {
    return std.enums.fromInt(DType, v) orelse ParseError.UnknownEnumValue;
}

/// Encoder buffer binding limit taken from the runtime owner (`src/types.zig` `MAX_METAL_BUFFERS`,
/// which both the Metal and CUDA backends in `src/backend/` enforce as the HAL slot cap).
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

    pub fn fromInt(v: u8) ParseError!SlotKind {
        return std.enums.fromInt(SlotKind, v) orelse ParseError.UnknownEnumValue;
    }

    pub fn phase(self: SlotKind) SlotPhase {
        return switch (self) {
            .act, .act_prepass, .weight, .k_fold, .map_in, .prologue_chain, .root_core => .pre_core,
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

/// Element/storage value type composed strictly from single-owner `DType` and `QuantFormat`.
pub const ValueType = union(enum) {
    dtype: DType,
    quant: QuantFormat,

    pub fn eql(a: ValueType, b: ValueType) bool {
        return switch (a) {
            .dtype => |da| switch (b) {
                .dtype => |db| da == db,
                .quant => false,
            },
            .quant => |qa| switch (b) {
                .quant => |qb| qa == qb,
                .dtype => false,
            },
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
                .awq_int4_g128,
                .nf4_g64,
                => "qs_u8",
            },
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
/// group (`packages/groups/<group>/air_proofs.zig`) and executed by
/// `packages/groups/fusion_zero_overhead_check.zig`.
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
