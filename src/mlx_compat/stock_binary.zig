// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 binary, comparison, and logical Metal kernels
//! (`packages/groups/elem/kernels/qs_mlx_binary_{float,int,cmp}.metal`, #1362 / #1369).
//!
//! Structure follows the two-stage Stock MLX routing contract:
//! 1. Stock MLX v0.33.0 decision functions ported 1-to-1 with original names, inputs, order, and
//!    exact file:line references:
//!    - `BinaryOpType`, `get_binary_op_type` (`mlx/backend/common/binary.h:11-35`)
//!    - `get_work_per_thread` (`mlx/backend/metal/utils.h:106-109`)
//!    - `collapse_contiguous_dims` (`mlx/backend/common/utils.cpp:20-82`)
//!    - `get_kernel_name` (`mlx/backend/metal/binary.cpp:21-64`)
//!    - `get_block_dims_common` (`mlx/backend/common/utils.cpp:126-153`)
//! 2. Separate kernel-mapping & encoding step (`hasStockKernel`, `encodeBinary`) that maps
//!    Stock's chosen kernel name to its vendored Metal unit and validates via `op_contract`.

const std = @import("std");
const metal_units = @import("metal_units");
const kg_ops = @import("quickgroup_ops");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_kernel = @import("stock_kernel.zig");

pub const BinaryOp = enum {
    add,
    subtract,
    multiply,
    divide,
    floor_divide,
    maximum,
    minimum,
    logaddexp,
    power,
    remainder,
    bitwise_and,
    bitwise_xor,
    left_shift,
    right_shift,
    bitwise_or,
    equal,
    greater,
    greater_equal,
    less,
    less_equal,
    not_equal,
    nan_equal,
    logical_and,
    logical_or,
    /// Two outputs: planned and encoded by `stock_binary_two.zig`.
    divmod,
    arctan2,
    // Prebuilt fused compiled activations (`qs_mlx_compiled_{act,extra}.metal`, #1351)
    fused_swiglu,
    fused_swiglu_f32,
    fused_swiglu_oai,
    fused_geglu,
    fused_geglu_plain,
    fused_geglu_exact,
    fused_geglu_fast,

    pub fn stockName(self: BinaryOp) []const u8 {
        return switch (self) {
            .add => "Add",
            .subtract => "Subtract",
            .multiply => "Multiply",
            .divide => "Divide",
            .floor_divide => "FloorDivide",
            .maximum => "Maximum",
            .minimum => "Minimum",
            .logaddexp => "LogAddExp",
            .power => "Power",
            .remainder => "Remainder",
            .bitwise_and => "BitwiseAnd",
            .bitwise_xor => "BitwiseXor",
            .left_shift => "LeftShift",
            .right_shift => "RightShift",
            .bitwise_or => "BitwiseOr",
            .equal => "Equal",
            .greater => "Greater",
            .greater_equal => "GreaterEqual",
            .less => "Less",
            .less_equal => "LessEqual",
            .not_equal => "NotEqual",
            .nan_equal => "NaNEqual",
            .logical_and => "LogicalAnd",
            .logical_or => "LogicalOr",
            .divmod => "DivMod",
            .arctan2 => "ArcTan2",
            .fused_swiglu => "FusedSwiglu",
            .fused_swiglu_f32 => "FusedSwigluF32",
            .fused_swiglu_oai => "FusedSwigluOai",
            .fused_geglu => "FusedGeglu",
            .fused_geglu_plain => "FusedGegluPlain",
            .fused_geglu_exact => "FusedGegluExact",
            .fused_geglu_fast => "FusedGegluFast",
        };
    }

    pub fn isFusedCompiled(self: BinaryOp) bool {
        return switch (self) {
            .fused_swiglu, .fused_swiglu_f32, .fused_swiglu_oai, .fused_geglu, .fused_geglu_plain, .fused_geglu_exact, .fused_geglu_fast => true,
            else => false,
        };
    }

    pub fn hasExtraParams(self: BinaryOp) bool {
        return self == .fused_swiglu_oai;
    }

    pub fn isCompareOrLogical(self: BinaryOp) bool {
        return switch (self) {
            .equal, .greater, .greater_equal, .less, .less_equal, .not_equal, .nan_equal, .logical_and, .logical_or => true,
            else => false,
        };
    }

    pub fn fromBinaryCode(op: u32) ?BinaryOp {
        return switch (op) {
            0 => .add,
            1 => .subtract,
            2 => .multiply,
            3 => .divide,
            4 => .floor_divide,
            5 => .maximum,
            6 => .minimum,
            7 => .logaddexp,
            8 => .power,
            9 => .remainder,
            10 => .bitwise_and,
            11 => .bitwise_xor,
            12 => .left_shift,
            13 => .right_shift,
            14 => .bitwise_or,
            15 => .arctan2,
            else => null,
        };
    }

    pub fn fromCompareCode(op: u32, dt: ext.DType) ?BinaryOp {
        return switch (op) {
            0 => .equal,
            1 => .greater,
            2 => .greater_equal,
            3 => .less,
            4 => .less_equal,
            5 => .not_equal,
            6 => switch (dt) {
                .float16, .float32, .bfloat16 => .nan_equal,
                else => .equal,
            },
            else => null,
        };
    }

    pub fn fromLogicalCode(op: u32) ?BinaryOp {
        return switch (op) {
            0 => .logical_and,
            1 => .logical_or,
            2 => .not_equal, // bool != bool is logical_xor
            else => null,
        };
    }
};

/// Stock MLX v0.33.0 `type_to_name` (`mlx/backend/metal/utils.cpp:8-51`).
pub fn type_to_name(dt: ext.DType) []const u8 {
    return switch (dt) {
        .bool_ => "bool_",
        .uint8 => "uint8",
        .uint16 => "uint16",
        .uint32 => "uint32",
        .uint64 => "uint64",
        .int8 => "int8",
        .int16 => "int16",
        .int32 => "int32",
        .int64 => "int64",
        .float16 => "float16",
        .float32 => "float32",
        .bfloat16 => "bfloat16",
    };
}

/// Stock MLX v0.33.0 `BinaryOpType` (`mlx/backend/common/binary.h:11-17`).
pub const BinaryOpType = enum {
    ScalarScalar,
    ScalarVector,
    VectorScalar,
    VectorVector,
    General,
};

/// Minimal array layout flags read by `get_binary_op_type`.
pub const ArrayLayout = struct {
    data_size: u64,
    contiguous: bool,
    row_contiguous: bool,
    col_contiguous: bool,
};

/// Stock MLX v0.33.0 `get_binary_op_type` (`mlx/backend/common/binary.h:19-35`).
/// Pure decision function: knows nothing about which kernels are vendored.
pub fn get_binary_op_type(a: ArrayLayout, b: ArrayLayout) BinaryOpType {
    if (a.data_size == 1 and b.data_size == 1) {
        return .ScalarScalar;
    } else if (a.data_size == 1 and b.contiguous) {
        return .ScalarVector;
    } else if (b.data_size == 1 and a.contiguous) {
        return .VectorScalar;
    } else if ((a.row_contiguous and b.row_contiguous) or (a.col_contiguous and b.col_contiguous)) {
        return .VectorVector;
    } else {
        return .General;
    }
}

/// Stock MLX v0.33.0 `get_work_per_thread(dtype, size)` (`mlx/backend/metal/utils.h:106-109`).
pub const WPT_THRESHOLD: u64 = 1 << 16; // 65536

pub fn get_work_per_thread(dt: ext.DType, size: u64) u32 {
    if (size < WPT_THRESHOLD) return 1;
    const elem_bytes: u32 = @intCast(dt.byteSize());
    return @max(@as(u32, 1), 8 / elem_bytes);
}

pub const CollapsedBinary = struct {
    ndim: usize = 0,
    shape: [8]i32 = @splat(1),
    a_strides: [8]i64 = @splat(0),
    b_strides: [8]i64 = @splat(0),
    out_strides: [8]i64 = @splat(0),
};

/// Stock MLX v0.33.0 `collapse_contiguous_dims(a, b, out)` (`mlx/backend/common/utils.cpp:20-82`).
/// Collapses size-1 dimensions and adjacent dimensions that are jointly contiguous across
/// `(a_strides, b_strides, out_strides)` without exceeding `size_cap` (`INT32_MAX`).
pub fn collapse_contiguous_dims(
    shape: []const i32,
    a_strides: []const i64,
    b_strides: []const i64,
    out_strides: []const i64,
    size_cap: i64,
) CollapsedBinary {
    var out: CollapsedBinary = .{};
    const ndim = shape.len;
    if (ndim == 0) return out;

    var to_collapse: [18]i32 = undefined;
    var tc_len: usize = 0;

    if (shape[0] != 1) {
        to_collapse[tc_len] = 0;
        tc_len += 1;
    }
    var size: i64 = shape[0];
    for (1..ndim) |i| {
        var contiguous = true;
        size *= shape[i];
        if (a_strides[i] * shape[i] != a_strides[i - 1] or
            b_strides[i] * shape[i] != b_strides[i - 1] or
            out_strides[i] * shape[i] != out_strides[i - 1] or
            size > size_cap)
        {
            contiguous = false;
            size = shape[i];
        }
        if (!contiguous) {
            to_collapse[tc_len] = -1;
            tc_len += 1;
        }
        if (shape[i] != 1) {
            to_collapse[tc_len] = @intCast(i);
            tc_len += 1;
        }
    }
    to_collapse[tc_len] = -1;
    tc_len += 1;

    var i: usize = 0;
    while (true) {
        while (i < tc_len and to_collapse[i] == -1) : (i += 1) {}
        if (i == tc_len) break;
        var current_shape: i32 = shape[@intCast(to_collapse[i])];
        var k: usize = i + 1;
        while (to_collapse[k] != -1) : (k += 1) {
            current_shape *= shape[@intCast(to_collapse[k])];
        }
        const last_axis: usize = @intCast(to_collapse[k - 1]);
        out.shape[out.ndim] = current_shape;
        out.a_strides[out.ndim] = a_strides[last_axis];
        out.b_strides[out.ndim] = b_strides[last_axis];
        out.out_strides[out.ndim] = out_strides[last_axis];
        out.ndim += 1;
        i = k + 1;
    }

    if (out.ndim == 0) {
        out.ndim = 1;
        out.shape[0] = 1;
        out.a_strides[0] = 0;
        out.b_strides[0] = 0;
        out.out_strides[0] = 0;
    }
    return out;
}

/// Stock MLX v0.33.0 `get_block_dims_common` (`mlx/backend/common/utils.cpp:126-153`).
/// Returns power-of-two threadgroup dimensions fitting `(dim0, dim1, dim2)` with total <= 2^pow2.
pub fn get_block_dims_common(dim0: u32, dim1: u32, dim2: u32, pow2: u5) [3]u32 {
    var pows: [3]u5 = .{ 0, 0, 0 };
    var sum: u5 = 0;
    while (true) {
        const presum = sum;
        if (dim0 >= (@as(u32, 1) << (pows[0] + 1))) {
            pows[0] += 1;
            sum += 1;
        }
        if (sum == 10 or sum == pow2) break;
        if (dim1 >= (@as(u32, 1) << (pows[1] + 1))) {
            pows[1] += 1;
            sum += 1;
        }
        if (sum == 10 or sum == pow2) break;
        if (dim2 >= (@as(u32, 1) << (pows[2] + 1))) {
            pows[2] += 1;
            sum += 1;
        }
        if (sum == presum or sum == pow2) break;
    }
    return .{
        @as(u32, 1) << pows[0],
        @as(u32, 1) << pows[1],
        @as(u32, 1) << pows[2],
    };
}

/// Stock MLX v0.33.0 `get_kernel_name` (`mlx/backend/metal/binary.cpp:21-64`).
/// Writes the exact Stock MLX kernel symbol name into `buf` and returns the NUL-terminated slice.
pub fn get_kernel_name(
    buf: *[64]u8,
    bopt: BinaryOpType,
    op: BinaryOp,
    dt: ext.DType,
    large: bool,
    ndim: usize,
    work_per_thread: u32,
) [:0]const u8 {
    var prefix_buf: [16]u8 = undefined;
    var plen: usize = 0;
    const append = struct {
        fn go(dst: *[16]u8, len: *usize, s: []const u8) void {
            @memcpy(dst[len.* .. len.* + s.len], s);
            len.* += s.len;
        }
    }.go;

    switch (bopt) {
        .ScalarScalar => append(&prefix_buf, &plen, "ss"),
        .ScalarVector => append(&prefix_buf, &plen, "sv"),
        .VectorScalar => append(&prefix_buf, &plen, "vs"),
        .VectorVector => append(&prefix_buf, &plen, "vv"),
        .General => {
            append(&prefix_buf, &plen, "g");
            if (ndim <= 3) {
                const digit = std.fmt.bufPrint(prefix_buf[plen..], "{d}", .{ndim}) catch unreachable;
                plen += digit.len;
            } else {
                const gn = std.fmt.bufPrint(prefix_buf[plen..], "n{d}", .{work_per_thread}) catch unreachable;
                plen += gn.len;
            }
            if (large) append(&prefix_buf, &plen, "large");
        },
    }
    if (bopt != .General and bopt != .ScalarScalar) {
        if (large) {
            append(&prefix_buf, &plen, "2");
        } else if (work_per_thread > 1) {
            append(&prefix_buf, &plen, "n");
        }
    }

    const s = std.fmt.bufPrint(
        buf[0 .. buf.len - 1],
        "{s}_{s}{s}",
        .{ prefix_buf[0..plen], op.stockName(), type_to_name(dt) },
    ) catch unreachable;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

// ---------------------------------------------------------------------------
// Stage 2: Mapping Stock MLX's choice to vendored Quicksilver Metal units
// ---------------------------------------------------------------------------

pub const BinaryExtraParams = kg_ops.ops_abi.SwigluOaiParams;

pub const BinaryPlan = struct {
    op: BinaryOp,
    dt: ext.DType,
    bopt: BinaryOpType,
    large: bool,
    wpt: u32,
    total: u64,
    grid_2d: [2]u32 = .{ 0, 0 },
    extra_params: BinaryExtraParams = .{},
    fn_buf: [64]u8 = undefined,
    fn_len: usize = 0,
    collapsed: CollapsedBinary = .{},

    pub fn fnNameZ(self: *const BinaryPlan) [:0]const u8 {
        return self.fn_buf[0..self.fn_len :0];
    }
};

/// The dtypes stock instantiates per op (`mlx/backend/metal/kernels/binary.metal:74-110`), complex64 aside.
pub fn hasStockKernel(op: BinaryOp, dt: ext.DType) bool {
    const float = dt == .float16 or dt == .float32 or dt == .bfloat16;
    return switch (op) {
        .nan_equal, .logaddexp, .arctan2 => float,
        .fused_swiglu_f32 => dt == .float16 or dt == .bfloat16,
        .fused_swiglu, .fused_swiglu_oai, .fused_geglu, .fused_geglu_plain, .fused_geglu_exact, .fused_geglu_fast => float,
        .logical_and, .logical_or => dt == .bool_,
        .bitwise_and, .bitwise_or, .bitwise_xor => !float,
        .left_shift, .right_shift => !float and dt != .bool_,
        .divmod => false, // two outputs: `binary_two.metal`
        else => true,
    };
}

/// Which input gives the output its strides, data_size and flags. Stock MLX v0.33.0
/// `set_binary_op_output_data` (`mlx/backend/common/binary.h:41-97`); a donated input gives the same layout.
pub const OutputLayoutFrom = enum { a, b, row_contiguous };

pub fn outputLayoutFrom(bopt: BinaryOpType) OutputLayoutFrom {
    return switch (bopt) {
        .ScalarScalar, .VectorScalar, .VectorVector => .a,
        .ScalarVector => .b,
        .General => .row_contiguous,
    };
}

pub fn planBinary(
    op: BinaryOp,
    dt: ext.DType,
    ndim: usize,
    shape: []const i32,
    a_strides: []const i64,
    b_strides: []const i64,
    a_layout: ArrayLayout,
    b_layout: ArrayLayout,
    out_size: u64,
) ?BinaryPlan {
    if (!hasStockKernel(op, dt)) return null;

    const bopt = get_binary_op_type(a_layout, b_layout);
    // Elements the kernel writes: the output's data_size.
    const total: u64 = switch (outputLayoutFrom(bopt)) {
        .a => a_layout.data_size,
        .b => b_layout.data_size,
        .row_contiguous => out_size,
    };

    var plan: BinaryPlan = .{
        .op = op,
        .dt = dt,
        .bopt = bopt,
        .large = false,
        .wpt = 1,
        .total = total,
    };

    if (bopt == .General) {
        var out_strides: [8]i64 = @splat(0);
        if (ndim > 0) {
            var st: i64 = 1;
            var d = ndim;
            while (d > 0) {
                d -= 1;
                out_strides[d] = st;
                st *= shape[d];
            }
        }
        plan.collapsed = collapse_contiguous_dims(
            shape[0..ndim],
            a_strides[0..ndim],
            b_strides[0..ndim],
            out_strides[0..ndim],
            std.math.maxInt(i32),
        );

        // Stock `binary.cpp:95-97`: large if input/output address span exceeds INT32_MAX.
        var max_a: i128 = 0;
        var max_b: i128 = 0;
        for (0..plan.collapsed.ndim) |i| {
            const span: i128 = @as(i128, plan.collapsed.shape[i] - 1);
            max_a += span * @as(i128, @intCast(@abs(plan.collapsed.a_strides[i])));
            max_b += span * @as(i128, @intCast(@abs(plan.collapsed.b_strides[i])));
        }
        plan.large = (total > std.math.maxInt(i32)) or
            (max_a > std.math.maxInt(i32)) or
            (max_b > std.math.maxInt(i32));
        plan.wpt = if (plan.large) 4 else 2;
    } else {
        plan.large = total > std.math.maxInt(u32);
        plan.wpt = get_work_per_thread(dt, total);
        if (plan.large and bopt != .ScalarScalar) {
            if (op.isFusedCompiled()) return null;
            const out_st = if (outputLayoutFrom(bopt) == .b) b_strides[0..ndim] else a_strides[0..ndim];
            plan.grid_2d = stock_kernel.get_2d_grid_dims_divisor(shape[0..ndim], out_st, plan.wpt) catch return null;
        }
    }

    const name_z = get_kernel_name(
        &plan.fn_buf,
        plan.bopt,
        op,
        dt,
        plan.large,
        plan.collapsed.ndim,
        plan.wpt,
    );
    plan.fn_len = name_z.len;
    return plan;
}

// ---------------------------------------------------------------------------
// OpContract authorization for Stock binary kernels (zero OA-V1 exemptions)
// ---------------------------------------------------------------------------

const StockBinaryArg = enum { a, b, out };
const StockBinaryRoute = enum { stock };
const StockBinaryDims = struct { total: u64 };

fn stockBinaryDims(
    facts: *const op_contract.Facts(StockBinaryArg),
    d: StockBinaryDims,
) op_contract.Error!op_contract.Need(StockBinaryArg, StockBinaryDims) {
    _ = facts;
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{ .a = 1, .b = 1, .out = d.total }),
    };
}

fn comptimeConcat3Z(comptime a: []const u8, comptime b: []const u8, comptime c: []const u8) [:0]const u8 {
    comptime {
        var buf: [a.len + b.len + c.len:0]u8 = undefined;
        @memcpy(buf[0..a.len], a);
        @memcpy(buf[a.len .. a.len + b.len], b);
        @memcpy(buf[a.len + b.len .. a.len + b.len + c.len], c);
        buf[a.len + b.len + c.len] = 0;
        const final = buf;
        return &final;
    }
}

fn comptimeKernelList(comptime op: BinaryOp, comptime dt: ext.DType) []const [:0]const u8 {
    comptime {
        const base_prefixes = [_][]const u8{
            "ss_", "sv_",      "vs_",  "vv_",
            "g1_", "g1large_", "g2_",  "g2large_",
            "g3_", "g3large_", "gn2_", "gn4large_",
        };
        const large_vec_prefixes = [_][]const u8{ "sv2_", "vs2_", "vv2_" };
        const wpt_prefixes = [_][]const u8{ "svn_", "vsn_", "vvn_" };
        const op_s = op.stockName();
        const tn = type_to_name(dt);
        var list: []const [:0]const u8 = &.{};
        for (base_prefixes) |pfx| {
            list = list ++ &[_][:0]const u8{comptimeConcat3Z(pfx, op_s, tn)};
        }
        if (!op.isFusedCompiled()) {
            for (large_vec_prefixes) |pfx| {
                list = list ++ &[_][:0]const u8{comptimeConcat3Z(pfx, op_s, tn)};
            }
        }
        if (dt.byteSize() < 8) {
            for (wpt_prefixes) |pfx| {
                list = list ++ &[_][:0]const u8{comptimeConcat3Z(pfx, op_s, tn)};
            }
        }
        return list;
    }
}

fn stockBinaryContract(comptime op: BinaryOp, comptime dt: ext.DType) op_contract.OpContract(
    StockBinaryArg,
    StockBinaryRoute,
    StockBinaryDims,
    StockBinaryDims,
) {
    const out_dt: ext.DType = if (op.isCompareOrLogical()) .bool_ else dt;
    return .{
        .args = .init(.{
            .a = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .b = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = @backingInt(StockBinaryArg.a),
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }), // a contiguous input gives the output its strides
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = comptimeKernelList(op, dt) }),
        .dims = stockBinaryDims,
    };
}

/// The name points into `plan`, whose operation is `op`.
pub inline fn pipelineKey(comptime op: BinaryOp, plan: *const BinaryPlan) root.PipelineCache.StaticKey {
    return .{
        .source = metal_units.get(if (comptime op == .fused_swiglu_f32 or op == .fused_swiglu_oai) .kg_ops_mlx_compiled_extra else if (comptime op.isFusedCompiled()) .kg_ops_mlx_compiled_act else .kg_ops_mlx_all_binary).source,
        .name = plan.fnNameZ(),
        .math_mode = if (comptime op.isFusedCompiled()) .mlx_safe else .mlx_stock,
    };
}

fn encodeBinaryWithContract(
    comptime op: BinaryOp,
    comptime dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    at: ext.Tensor,
    bt: ext.Tensor,
    out_t: ext.Tensor,
    plan: BinaryPlan,
) ext.Error!void {
    const contract = comptime stockBinaryContract(op, dt);
    const facts: op_contract.Facts(StockBinaryArg) = .init(.{
        .a = at.facts(),
        .b = bt.facts(),
        .out = out_t.facts(),
    });
    const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
    const ticket = v.ticket();

    const key = pipelineKey(op, &plan);
    const pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, key.source, key.name, key.math_mode);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(at, 0);
    try enc.setTensorReadOnly(bt, 1);
    try enc.setTensor(out_t, 2);

    if (plan.bopt == .General) {
        const nd = plan.collapsed.ndim;
        const dim0_u64: u64 = if (nd > 0) @intCast(plan.collapsed.shape[nd - 1]) else 1;
        const dim1_u64: u64 = if (nd > 1) @intCast(plan.collapsed.shape[nd - 2]) else 1;
        const rest_u64: u64 = plan.total / (dim0_u64 * dim1_u64);
        var dim0: u32 = std.math.cast(u32, dim0_u64) orelse return ext.Error.InvalidShape;
        const dim1: u32 = std.math.cast(u32, dim1_u64) orelse return ext.Error.InvalidShape;
        const rest: u32 = std.math.cast(u32, rest_u64) orelse return ext.Error.InvalidShape;

        if (nd > 3) {
            var shp: [8]i32 = plan.collapsed.shape;
            var astr: [8]i64 = plan.collapsed.a_strides;
            var bstr: [8]i64 = plan.collapsed.b_strides;
            var nd_i: i32 = @intCast(nd);
            try enc.setValue([8]i32, &shp, 3);
            try enc.setValue([8]i64, &astr, 4);
            try enc.setValue([8]i64, &bstr, 5);
            try enc.setValue(i32, &nd_i, 6);
            if (comptime op.hasExtraParams()) {
                var ep = plan.extra_params;
                try enc.setValue(BinaryExtraParams, &ep, 7);
            }
            dim0 = (dim0 + plan.wpt - 1) / plan.wpt;
        } else if (nd == 1) {
            var as0: i64 = plan.collapsed.a_strides[0];
            var bs0: i64 = plan.collapsed.b_strides[0];
            try enc.setValue(i64, &as0, 3);
            try enc.setValue(i64, &bs0, 4);
            if (comptime op.hasExtraParams()) {
                var ep = plan.extra_params;
                try enc.setValue(BinaryExtraParams, &ep, 5);
            }
        } else if (nd == 2) {
            var astr: [2]i64 = .{ plan.collapsed.a_strides[0], plan.collapsed.a_strides[1] };
            var bstr: [2]i64 = .{ plan.collapsed.b_strides[0], plan.collapsed.b_strides[1] };
            try enc.setValue([2]i64, &astr, 3);
            try enc.setValue([2]i64, &bstr, 4);
            if (comptime op.hasExtraParams()) {
                var ep = plan.extra_params;
                try enc.setValue(BinaryExtraParams, &ep, 5);
            }
        } else {
            var astr: [3]i64 = .{ plan.collapsed.a_strides[0], plan.collapsed.a_strides[1], plan.collapsed.a_strides[2] };
            var bstr: [3]i64 = .{ plan.collapsed.b_strides[0], plan.collapsed.b_strides[1], plan.collapsed.b_strides[2] };
            try enc.setValue([3]i64, &astr, 3);
            try enc.setValue([3]i64, &bstr, 4);
            if (comptime op.hasExtraParams()) {
                var ep = plan.extra_params;
                try enc.setValue(BinaryExtraParams, &ep, 5);
            }
        }

        const tg = get_block_dims_common(dim0, dim1, rest, 10);
        try enc.launchThreads(ticket, .{ dim0, dim1, rest }, .{ tg[0], tg[1], tg[2] });
    } else if (plan.bopt == .ScalarScalar) {
        if (comptime op.hasExtraParams()) {
            var ep = plan.extra_params;
            try enc.setValue(BinaryExtraParams, &ep, 3);
        }
        const total32: u32 = std.math.cast(u32, plan.total) orelse return ext.Error.InvalidShape;
        const tg: u32 = @min(total32, 1024);
        try enc.launchThreads(ticket, .{ total32, 1, 1 }, .{ tg, 1, 1 });
    } else if (plan.large) {
        var sz64: i64 = std.math.cast(i64, plan.total) orelse return ext.Error.InvalidShape;
        try enc.setValue(i64, &sz64, 3);
        if (comptime op.hasExtraParams()) {
            var ep = plan.extra_params;
            try enc.setValue(BinaryExtraParams, &ep, 4);
        }
        const tg_x: u32 = @min(plan.grid_2d[0], pso.maxTotalThreadsPerThreadgroup());
        try enc.launchThreads(ticket, .{ plan.grid_2d[0], plan.grid_2d[1], 1 }, .{ tg_x, 1, 1 });
    } else {
        var sz: u32 = @intCast(plan.total);
        const nthreads: u32 = @intCast((plan.total + plan.wpt - 1) / plan.wpt);
        const tg: u32 = @min(nthreads, 1024);
        try enc.setValue(u32, &sz, 3);
        if (comptime op.hasExtraParams()) {
            var ep = plan.extra_params;
            try enc.setValue(BinaryExtraParams, &ep, 4);
        }
        try enc.launchThreads(ticket, .{ nthreads, 1, 1 }, .{ tg, 1, 1 });
    }
}

pub fn encodeBinary(
    ctx: *root.Context,
    enc: *ext.Encoder,
    at: ext.Tensor,
    bt: ext.Tensor,
    out_t: ext.Tensor,
    plan: BinaryPlan,
) ext.Error!void {
    @setEvalBranchQuota(6000);
    switch (plan.op) {
        inline else => |comptime_op| switch (plan.dt) {
            inline else => |comptime_dt| {
                if (comptime hasStockKernel(comptime_op, comptime_dt)) {
                    return encodeBinaryWithContract(comptime_op, comptime_dt, ctx, enc, at, bt, out_t, plan);
                }
                return ext.Error.UnsupportedOperation;
            },
        },
    }
}
