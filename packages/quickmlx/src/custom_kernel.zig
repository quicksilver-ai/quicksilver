//! MLX `metal_kernel`-compatible CustomKernel wrapper generator & direct Metal dispatcher.
//!
//! Allows existing TurboNAX (`.metal` + `mpp.metal` NAX) and `qwen4_hint8` custom kernel
//! bodies to compile and execute directly on Quicksilver's `Encoder` with zero MSL edits.

const std = @import("std");
const mlx_stock_metal = @import("mlx_stock_metal");
const op_contract = @import("op_contract");
const types = @import("quicksilver").types;
const device = @import("quicksilver").device;
const encoder = @import("quicksilver").encoder;
const verify_readonly = @import("quicksilver").verify_readonly;
const ops_mod = @import("quickgroup_ops_host").ops;
const Error = types.Error;
const DType = types.DType;
const MathMode = types.MathMode;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;

/// Verbatim Stock MLX 0.33.0 `metal::utils()` preamble (`packages/mlx_stock_metal/jit/utils_preamble.metal`).
pub const PRELUDE_MSL = mlx_stock_metal.UTILS_PREAMBLE_MSL;

/// Matches MLX's `max_constant_array_size = 8` for `constant` vs `device` input address space.
pub const MAX_CONSTANT_ARRAY_SIZE: usize = 8;

/// Single owner of the `constant` vs `device` input address-space threshold, shared by
/// variant naming and MSL parameter generation.
pub fn isConstantInput(t: Tensor) bool {
    return t.elemCount() < MAX_CONSTANT_ARRAY_SIZE;
}

pub const TemplateArg = union(enum) {
    int: i32,
    bool_: bool,
    dtype: DType,
    complex64: void,
};

pub const TemplateBinding = struct {
    name: []const u8,
    value: TemplateArg,
};

pub const ShapeInfo = struct {
    has_shape: bool = false,
    has_strides: bool = false,
    has_ndim: bool = false,
};

const MetalAttr = struct {
    name: []const u8,
    msl_type: []const u8,
};

const METAL_ATTRIBUTES = [_]MetalAttr{
    .{ .name = "dispatch_quadgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "dispatch_simdgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "dispatch_threads_per_threadgroup", .msl_type = "uint3" },
    .{ .name = "grid_origin", .msl_type = "uint3" },
    .{ .name = "grid_size", .msl_type = "uint3" },
    .{ .name = "quadgroup_index_in_threadgroup", .msl_type = "uint" },
    .{ .name = "quadgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "simdgroup_index_in_threadgroup", .msl_type = "uint" },
    .{ .name = "simdgroups_per_threadgroup", .msl_type = "uint" },
    .{ .name = "thread_execution_width", .msl_type = "uint" },
    .{ .name = "thread_index_in_quadgroup", .msl_type = "uint" },
    .{ .name = "thread_index_in_simdgroup", .msl_type = "uint" },
    .{ .name = "thread_index_in_threadgroup", .msl_type = "uint" },
    .{ .name = "thread_position_in_grid", .msl_type = "uint3" },
    .{ .name = "thread_position_in_threadgroup", .msl_type = "uint3" },
    .{ .name = "threadgroup_position_in_grid", .msl_type = "uint3" },
    .{ .name = "threadgroups_per_grid", .msl_type = "uint3" },
    .{ .name = "threads_per_grid", .msl_type = "uint3" },
    .{ .name = "threads_per_simdgroup", .msl_type = "uint" },
    .{ .name = "threads_per_threadgroup", .msl_type = "uint3" },
};

pub const KernelDesc = struct {
    name: []const u8,
    input_names: []const []const u8,
    output_names: []const []const u8,
    source: []const u8,
    header: []const u8 = "",
    atomic_outputs: bool = false,
    /// Defaults to `.precise` (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise`,
    /// `QS_REQUIRE_PRECISE=1`). Callers that match Stock MLX `CompileOptions{ MathMode::Safe }`
    /// pass `.mlx_safe` (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsFast`);
    /// `mlx_fast_metal_kernel_apply` compiles in `.mlx_safe` under all `MathOrder` values (#562 D1).
    math_mode: MathMode = .precise,
    /// Explicit caller declaration of input slots mutated in place (bit `i` = input `i`,
    /// `0 <= i < input_names.len`, `i < MAX_METAL_BUFFERS`). `0` means writes no inputs;
    /// declared-written inputs are emitted as `device T*`/`device T&` (never `const`, never
    /// `constant`), and every other input stays `const`.
    write_inputs: u32 = 0,
    /// Bitmask of outputs whose logical MSL type is `complex64_t` (backed by a `.uint64`
    /// 8-byte carrier `Tensor`; bit `i` corresponds to `outputs[i]`, `i < 16`).
    output_complex64_mask: u16 = 0,
};

/// Validate a caller-supplied writable-input bitmask against `num_inputs` (refusing bit 31
/// and any bit at or above `num_inputs` or `MAX_METAL_BUFFERS`).
pub fn checkDeclaredWriteInputs(declared: u32, num_inputs: usize) Error!void {
    const cap = @min(num_inputs, op_contract.MAX_METAL_BUFFERS);
    const valid_mask: u32 = if (cap == 0) 0 else (@as(u32, 1) << @as(u5, @intCast(cap))) - 1;
    if ((declared & ~valid_mask) != 0) return Error.InvalidShape;
}

/// Map a compiled custom-kernel pipeline's reflected `written_slots` bitmask (indexed by
/// Metal `[[buffer(slot)]]`) back to logical input indices (`0..inputs.len-1`) using the
/// exact `(inputs, shape_infos)` slot layout generated by `generateSource`.
/// Fails closed (`Error.UnsupportedOperation`) when reflection metadata is absent.
pub fn writtenInputsFromPipeline(
    pso: Pipeline,
    inputs: []const Tensor,
    shape_infos: []const ShapeInfo,
) Error!u32 {
    const ws = pso.written_slots orelse return Error.UnsupportedOperation;
    if (shape_infos.len < inputs.len) return Error.InvalidShape;
    var out_mask: u32 = 0;
    var slot: u32 = 0;
    for (inputs, 0..) |in_t, i| {
        if (slot < types.MAX_METAL_BUFFERS) {
            const slot_bit: u32 = @as(u32, 1) << @as(u5, @intCast(slot));
            if ((ws & slot_bit) != 0 and i < op_contract.MAX_METAL_BUFFERS) {
                out_mask |= (@as(u32, 1) << @as(u5, @intCast(i)));
            }
        }
        slot += 1;
        if (in_t.ndim > 0) {
            if (shape_infos[i].has_shape) slot += 1;
            if (shape_infos[i].has_strides) slot += 1;
            if (shape_infos[i].has_ndim) slot += 1;
        }
    }
    return out_mask;
}

pub const GeneratedKernel = struct {
    fn_name_z: [:0]u8,
    source: []u8,
    shape_infos: []ShapeInfo,

    pub fn deinit(self: *GeneratedKernel, allocator: std.mem.Allocator) void {
        allocator.free(self.fn_name_z);
        allocator.free(self.source);
        allocator.free(self.shape_infos);
    }
};

fn isIdentChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '_';
}

/// Identifier-bounded search for `needle` (prevents `threads_per_threadgroup` matching `dispatch_threads_per_threadgroup`).
fn containsIdentifier(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        const before_ok = (idx == 0) or !isIdentChar(haystack[idx - 1]);
        const end = idx + needle.len;
        const after_ok = (end == haystack.len) or !isIdentChar(haystack[end]);
        if (before_ok and after_ok) return true;
        pos = idx + 1;
    }
    return false;
}

fn outputMslName(out_t: Tensor, output_complex64_mask: u16, idx: usize) []const u8 {
    if (idx < 16 and (output_complex64_mask & (@as(u16, 1) << @as(u4, @intCast(idx)))) != 0) {
        return "complex64_t";
    }
    return out_t.dtype.mslName();
}

/// Write the deterministic mangled kernel variant name for `(kernel_name, inputs, outputs, template_args, write_inputs)`.
/// Single source of truth shared by `generateSource` and callers keying compiled PSO caches so
/// variant rules (`ndim == 0` scalar `"s"`, non-written `isConstantInput(in_t)` `constant` `"c"`,
/// input/output dtypes, template arg bindings, and non-zero `_w<mask>` suffix) cannot drift from
/// generated MSL. When `write_inputs == 0`, the name is unchanged from MLX.
pub fn writeVariantName(
    writer: *std.Io.Writer,
    kernel_name: []const u8,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
    write_inputs: u32,
) std.Io.Writer.Error!void {
    return writeVariantNameWithComplex(writer, kernel_name, inputs, outputs, template_args, write_inputs, 0);
}

pub fn writeVariantNameWithComplex(
    writer: *std.Io.Writer,
    kernel_name: []const u8,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
    write_inputs: u32,
    output_complex64_mask: u16,
) std.Io.Writer.Error!void {
    try writer.print("{s}{s}", .{ op_contract.CUSTOM_KERNEL_PREFIX, kernel_name });
    for (template_args) |ta| {
        switch (ta.value) {
            .int => |v| {
                if (v < 0) {
                    try writer.print("_m{d}", .{@as(i64, -@as(i64, v))});
                } else {
                    try writer.print("_{d}", .{v});
                }
            },
            .bool_ => |b| {
                try writer.writeAll(if (b) "_t" else "_f");
            },
            .dtype => |dt| {
                try writer.print("_{s}", .{dt.mslName()});
            },
            .complex64 => {
                try writer.writeAll("_complex64_t");
            },
        }
    }
    for (inputs, 0..) |in_t, i| {
        const is_written = op_contract.isWriteInputSlot(write_inputs, i);
        try writer.print("_{s}", .{in_t.dtype.mslName()});
        if (in_t.ndim == 0) {
            try writer.writeAll("s");
        } else if (!is_written and isConstantInput(in_t)) {
            try writer.writeAll("c");
        }
    }
    for (outputs, 0..) |out_t, i| {
        try writer.print("_{s}", .{outputMslName(out_t, output_complex64_mask, i)});
    }
    if (write_inputs != 0) {
        try writer.print("_w{x}", .{write_inputs});
    }
}

/// Generate standalone MSL source & mangled entry point for a `KernelDesc`.
pub fn generateSource(
    allocator: std.mem.Allocator,
    desc: KernelDesc,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
) Error!GeneratedKernel {
    if (inputs.len != desc.input_names.len or outputs.len != desc.output_names.len or outputs.len == 0) {
        return Error.InvalidShape;
    }
    try checkDeclaredWriteInputs(desc.write_inputs, inputs.len);
    for (inputs, 0..) |in_t, i| {
        if (op_contract.isWriteInputSlot(desc.write_inputs, i) and in_t.mtlBuf() == null and in_t.inlinePtr() != null) {
            return Error.UnsupportedOperation;
        }
    }

    const shape_infos = allocator.alloc(ShapeInfo, inputs.len) catch return Error.OutOfMemory;
    errdefer allocator.free(shape_infos);
    computeShapeInfosWithHeader(desc.header, desc.source, desc.input_names, shape_infos);

    // Build deterministic mangled kernel name using Zig 0.17.1 `std.Io.Writer.Allocating`.
    var name_aw: std.Io.Writer.Allocating = .init(allocator);
    defer name_aw.deinit();
    writeVariantNameWithComplex(&name_aw.writer, desc.name, inputs, outputs, template_args, desc.write_inputs, desc.output_complex64_mask) catch return Error.OutOfMemory;

    // Build full MSL source.
    var src_aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer src_aw.deinit();
    const sw = &src_aw.writer;

    sw.writeAll(PRELUDE_MSL) catch return Error.OutOfMemory;
    sw.writeAll("\n") catch return Error.OutOfMemory;
    if (desc.header.len > 0) {
        sw.writeAll(desc.header) catch return Error.OutOfMemory;
        sw.writeAll("\n") catch return Error.OutOfMemory;
    }

    const fn_name = name_aw.written();

    var used_attrs: [METAL_ATTRIBUTES.len]usize = undefined;
    var n_attrs: usize = 0;
    for (METAL_ATTRIBUTES, 0..) |attr, idx| {
        if (containsIdentifier(desc.source, attr.name)) {
            used_attrs[n_attrs] = idx;
            n_attrs += 1;
        }
    }

    var params_aw: std.Io.Writer.Allocating = .init(allocator);
    defer params_aw.deinit();
    const pw = &params_aw.writer;

    var inst_params_aw: std.Io.Writer.Allocating = .init(allocator);
    defer inst_params_aw.deinit();
    const ipw = &inst_params_aw.writer;

    var buf_idx: u32 = 0;
    for (inputs, 0..) |in_t, i| {
        const iname = desc.input_names[i];
        const is_written = op_contract.isWriteInputSlot(desc.write_inputs, i);
        const ref_ch: []const u8 = if (in_t.ndim == 0) "&" else "*";
        if (is_written) {
            // Declared-written inputs are always non-const `device` (never `constant`).
            pw.print("  device {s}{s} {s} [[buffer({d})]],\n", .{
                in_t.dtype.mslName(),
                ref_ch,
                iname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  device {s}{s},\n", .{
                in_t.dtype.mslName(),
                ref_ch,
            }) catch return Error.OutOfMemory;
        } else {
            const loc = if (isConstantInput(in_t)) "constant" else "device";
            pw.print("  const {s} {s}{s} {s} [[buffer({d})]],\n", .{
                loc,
                in_t.dtype.mslName(),
                ref_ch,
                iname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  const {s} {s}{s},\n", .{
                loc,
                in_t.dtype.mslName(),
                ref_ch,
            }) catch return Error.OutOfMemory;
        }
        buf_idx += 1;
        if (in_t.ndim > 0) {
            if (shape_infos[i].has_shape) {
                pw.print("  const constant int* {s}_shape [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                ipw.writeAll("  const constant int*,\n") catch return Error.OutOfMemory;
                buf_idx += 1;
            }
            if (shape_infos[i].has_strides) {
                pw.print("  const constant int64_t* {s}_strides [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                ipw.writeAll("  const constant int64_t*,\n") catch return Error.OutOfMemory;
                buf_idx += 1;
            }
            if (shape_infos[i].has_ndim) {
                pw.print("  const constant int& {s}_ndim [[buffer({d})]],\n", .{ iname, buf_idx }) catch return Error.OutOfMemory;
                ipw.writeAll("  const constant int&,\n") catch return Error.OutOfMemory;
                buf_idx += 1;
            }
        }
    }

    for (outputs, 0..) |out_t, i| {
        const oname = desc.output_names[i];
        const omsl = outputMslName(out_t, desc.output_complex64_mask, i);
        if (desc.atomic_outputs) {
            pw.print("  device atomic<{s}>* {s} [[buffer({d})]]", .{
                omsl,
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  device atomic<{s}>*", .{omsl}) catch return Error.OutOfMemory;
        } else {
            pw.print("  device {s}* {s} [[buffer({d})]]", .{
                omsl,
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  device {s}*", .{omsl}) catch return Error.OutOfMemory;
        }
        buf_idx += 1;
        if (i + 1 < outputs.len or n_attrs > 0) {
            pw.writeAll(",\n") catch return Error.OutOfMemory;
            ipw.writeAll(",\n") catch return Error.OutOfMemory;
        }
    }

    if (buf_idx > types.MAX_METAL_BUFFERS) {
        return Error.BufferSlotOverflow;
    }

    for (used_attrs[0..n_attrs], 0..) |attr_idx, i| {
        const attr = METAL_ATTRIBUTES[attr_idx];
        pw.print("  {s} {s} [[{s}]]", .{ attr.msl_type, attr.name, attr.name }) catch return Error.OutOfMemory;
        ipw.print("  {s}", .{attr.msl_type}) catch return Error.OutOfMemory;
        if (i + 1 < n_attrs) {
            pw.writeAll(",\n") catch return Error.OutOfMemory;
            ipw.writeAll(",\n") catch return Error.OutOfMemory;
        }
    }

    if (template_args.len > 0) {
        // Emit a real C++ template kernel + explicit `[[host_name]]` instantiation so
        // `if constexpr (sizeof(IN_T) == 2)` inside dependent branches discards untaken branches!
        sw.writeAll("template <") catch return Error.OutOfMemory;
        for (template_args, 0..) |ta, ti| {
            if (ti > 0) sw.writeAll(", ") catch return Error.OutOfMemory;
            switch (ta.value) {
                .int => sw.print("int {s}", .{ta.name}) catch return Error.OutOfMemory,
                .bool_ => sw.print("bool {s}", .{ta.name}) catch return Error.OutOfMemory,
                .dtype, .complex64 => sw.print("typename {s}", .{ta.name}) catch return Error.OutOfMemory,
            }
        }
        sw.print(">\n[[kernel]] void {s}_impl(\n", .{fn_name}) catch return Error.OutOfMemory;
        sw.writeAll(params_aw.written()) catch return Error.OutOfMemory;
        sw.writeAll(") {\n") catch return Error.OutOfMemory;
        sw.writeAll(desc.source) catch return Error.OutOfMemory;
        sw.writeAll("\n}\n") catch return Error.OutOfMemory;

        sw.print("template [[host_name(\"{s}\")]] [[kernel]] void {s}_impl<", .{ fn_name, fn_name }) catch return Error.OutOfMemory;
        for (template_args, 0..) |ta, ti| {
            if (ti > 0) sw.writeAll(", ") catch return Error.OutOfMemory;
            switch (ta.value) {
                .int => |v| sw.print("{d}", .{v}) catch return Error.OutOfMemory,
                .bool_ => |b| sw.writeAll(if (b) "true" else "false") catch return Error.OutOfMemory,
                .dtype => |dt| sw.writeAll(dt.mslName()) catch return Error.OutOfMemory,
                .complex64 => sw.writeAll("complex64_t") catch return Error.OutOfMemory,
            }
        }
        sw.writeAll(">(\n") catch return Error.OutOfMemory;
        sw.writeAll(inst_params_aw.written()) catch return Error.OutOfMemory;
        sw.writeAll(");\n") catch return Error.OutOfMemory;
    } else {
        sw.print("[[kernel]] void {s}(\n", .{fn_name}) catch return Error.OutOfMemory;
        sw.writeAll(params_aw.written()) catch return Error.OutOfMemory;
        sw.writeAll(") {\n") catch return Error.OutOfMemory;
        sw.writeAll(desc.source) catch return Error.OutOfMemory;
        sw.writeAll("\n}\n") catch return Error.OutOfMemory;
    }

    const fn_name_z = allocator.dupeSentinel(u8, fn_name, 0) catch return Error.OutOfMemory;
    errdefer allocator.free(fn_name_z);
    const source_owned = src_aw.toOwnedSlice() catch return Error.OutOfMemory;

    return .{
        .fn_name_z = fn_name_z,
        .source = source_owned,
        .shape_infos = shape_infos,
    };
}

/// Precompute `_shape`/`_strides`/`_ndim` usage flags once per kernel definition,
/// scanning ONLY active, non-comment preprocessor branches (`#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif`)
/// seeded with macros from `header` + `source` (and conservatively scanning both branches on unknown macros).
/// Prevents inactive `#if` branches in multi-kernel `.metal` files (e.g. `QSA_KERNEL == 37` with
/// `#define QSA_TREE_BATCH_NO_STRIDES 1` at 29 inputs + 2 outputs = 31 Metal buffers) from adding
/// phantom `_shape`/`_strides`/`_ndim` buffer slots that trigger `Error.BufferSlotOverflow`.
var g_prelude_macros_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_prelude_macros_ready: std.atomic.Value(bool) = .init(false);
var g_prelude_macros: MacroTable = .{};

fn seedPreludeMacros(macros: *MacroTable) void {
    if (!g_prelude_macros_ready.load(.acquire)) {
        _ = std.c.pthread_mutex_lock(&g_prelude_macros_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_prelude_macros_mu);
        if (!g_prelude_macros_ready.load(.monotonic)) {
            var tbl: MacroTable = .{};
            // Derive seed macros once from `PRELUDE_MSL` (Stock MLX `metal::utils()`) instead of
            // maintaining a hand-copied list or re-scanning the 55 KB prelude on every `generateSource`,
            // plus `<metal_stdlib>`'s built-in `METAL_FUNC`.
            tbl.define("METAL_FUNC", null);
            scanShapeInfosActive(PRELUDE_MSL, &.{}, &tbl, true, &.{}, false);
            g_prelude_macros = tbl;
            g_prelude_macros_ready.store(true, .release);
        }
    }
    macros.* = g_prelude_macros;
}

fn isBuiltinCompilerMacro(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "__");
}

pub fn computeShapeInfosWithHeader(
    header: []const u8,
    source: []const u8,
    input_names: []const []const u8,
    out: []ShapeInfo,
) void {
    const n = @min(input_names.len, out.len);
    for (out[0..n]) |*si| si.* = .{};
    var macros: MacroTable = .{};
    seedPreludeMacros(&macros);
    if (header.len > 0) {
        // Header runs at file scope: collect macros and scan active `#define` RHS (which may expand
        // inside the kernel body), but do NOT match file-scope helper locals/params like `Q_strides`.
        scanShapeInfosActive(header, input_names[0..n], &macros, true, out[0..n], false);
    }
    scanShapeInfosActive(source, input_names[0..n], &macros, true, out[0..n], true);
}

/// Precompute `_shape`/`_strides`/`_ndim` usage flags once per kernel definition (no separate header).
pub fn computeShapeInfos(source: []const u8, input_names: []const []const u8, out: []ShapeInfo) void {
    computeShapeInfosWithHeader("", source, input_names, out);
}

fn isIdentByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

const MacroEntry = struct {
    name: []const u8 = "",
    defined: bool = false,
    int_val: ?i64 = null,
};

const MacroTable = struct {
    const MAX_MACROS: usize = 256;
    entries: [MAX_MACROS]MacroEntry = @splat(.{}),
    len: usize = 0,
    overflowed: bool = false,

    fn define(self: *MacroTable, name: []const u8, val: ?i64) void {
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.defined = true;
                e.int_val = val;
                return;
            }
        }
        if (self.len < MAX_MACROS) {
            self.entries[self.len] = .{ .name = name, .defined = true, .int_val = val };
            self.len += 1;
        } else {
            self.overflowed = true;
        }
    }

    fn undef(self: *MacroTable, name: []const u8) void {
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.defined = false;
                e.int_val = null;
                return;
            }
        }
    }

    fn lookup(self: *const MacroTable, name: []const u8) ?MacroEntry {
        for (self.entries[0..self.len]) |e| {
            if (e.defined and std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }
};

/// Stack-only recursive-descent C-preprocessor integer expression evaluator (`#if` / `#elif` / `#define`).
/// Returns `null` whenever an expression depends on an unknown/non-integer macro so callers
/// stay 100% conservative (zero false negatives).
const PpExprParser = struct {
    s: []const u8,
    pos: usize = 0,
    macros: *const MacroTable,
    unknown_is_zero: bool,

    fn skipWs(self: *PpExprParser) void {
        while (self.pos < self.s.len) {
            const c = self.s[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
                self.pos += 1;
            } else if (self.pos + 1 < self.s.len and c == '/' and self.s[self.pos + 1] == '/') {
                self.pos = self.s.len;
            } else if (self.pos + 1 < self.s.len and c == '/' and self.s[self.pos + 1] == '*') {
                self.pos += 2;
                while (self.pos + 1 < self.s.len and !(self.s[self.pos] == '*' and self.s[self.pos + 1] == '/')) {
                    self.pos += 1;
                }
                if (self.pos + 1 < self.s.len) self.pos += 2 else self.pos = self.s.len;
            } else {
                break;
            }
        }
    }

    fn match2(self: *PpExprParser, a: u8, b: u8) bool {
        self.skipWs();
        if (self.pos + 1 < self.s.len and self.s[self.pos] == a and self.s[self.pos + 1] == b) {
            self.pos += 2;
            return true;
        }
        return false;
    }

    fn match1Not(self: *PpExprParser, a: u8, not_next: u8) bool {
        self.skipWs();
        if (self.pos < self.s.len and self.s[self.pos] == a) {
            if (self.pos + 1 < self.s.len and self.s[self.pos + 1] == not_next) return false;
            self.pos += 1;
            return true;
        }
        return false;
    }

    fn eval(self: *PpExprParser) ?i64 {
        const res = self.parseOr();
        self.skipWs();
        if (self.pos < self.s.len) return null;
        return res;
    }

    fn parseOr(self: *PpExprParser) ?i64 {
        var lhs = self.parseAnd();
        while (self.match2('|', '|')) {
            const rhs = self.parseAnd();
            if (lhs) |lv| {
                if (lv != 0) {
                    lhs = 1;
                } else if (rhs) |rv| {
                    lhs = if (rv != 0) 1 else 0;
                } else {
                    lhs = null;
                }
            } else if (rhs) |rv| {
                lhs = if (rv != 0) 1 else null;
            } else {
                lhs = null;
            }
        }
        return lhs;
    }

    fn parseAnd(self: *PpExprParser) ?i64 {
        var lhs = self.parseBitOr();
        while (self.match2('&', '&')) {
            const rhs = self.parseBitOr();
            if (lhs) |lv| {
                if (lv == 0) {
                    lhs = 0;
                } else if (rhs) |rv| {
                    lhs = if (rv != 0) 1 else 0;
                } else {
                    lhs = null;
                }
            } else if (rhs) |rv| {
                lhs = if (rv == 0) 0 else null;
            } else {
                lhs = null;
            }
        }
        return lhs;
    }

    fn parseBitOr(self: *PpExprParser) ?i64 {
        var lhs = self.parseBitXor();
        while (self.match1Not('|', '|')) {
            const rhs = self.parseBitXor();
            lhs = if (lhs != null and rhs != null) (lhs.? | rhs.?) else null;
        }
        return lhs;
    }

    fn parseBitXor(self: *PpExprParser) ?i64 {
        var lhs = self.parseBitAnd();
        while (self.match1Not('^', '=')) {
            const rhs = self.parseBitAnd();
            lhs = if (lhs != null and rhs != null) (lhs.? ^ rhs.?) else null;
        }
        return lhs;
    }

    fn parseBitAnd(self: *PpExprParser) ?i64 {
        var lhs = self.parseEq();
        while (self.match1Not('&', '&')) {
            const rhs = self.parseEq();
            lhs = if (lhs != null and rhs != null) (lhs.? & rhs.?) else null;
        }
        return lhs;
    }

    fn parseEq(self: *PpExprParser) ?i64 {
        var lhs = self.parseRel();
        while (true) {
            if (self.match2('=', '=')) {
                const rhs = self.parseRel();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? == rhs.?)) else null;
            } else if (self.match2('!', '=')) {
                const rhs = self.parseRel();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? != rhs.?)) else null;
            } else break;
        }
        return lhs;
    }

    fn parseRel(self: *PpExprParser) ?i64 {
        var lhs = self.parseShift();
        while (true) {
            if (self.match2('<', '=')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? <= rhs.?)) else null;
            } else if (self.match2('>', '=')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? >= rhs.?)) else null;
            } else if (self.match1Not('<', '<')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? < rhs.?)) else null;
            } else if (self.match1Not('>', '>')) {
                const rhs = self.parseShift();
                lhs = if (lhs != null and rhs != null) @as(i64, @intFromBool(lhs.? > rhs.?)) else null;
            } else break;
        }
        return lhs;
    }

    fn parseShift(self: *PpExprParser) ?i64 {
        var lhs = self.parseAdd();
        while (true) {
            if (self.match2('<', '<')) {
                const rhs = self.parseAdd();
                lhs = if (lhs != null and rhs != null and rhs.? >= 0 and rhs.? < 63)
                    (lhs.? << @as(u6, @intCast(rhs.?)))
                else
                    null;
            } else if (self.match2('>', '>')) {
                const rhs = self.parseAdd();
                lhs = if (lhs != null and rhs != null and rhs.? >= 0 and rhs.? < 63)
                    (lhs.? >> @as(u6, @intCast(rhs.?)))
                else
                    null;
            } else break;
        }
        return lhs;
    }

    fn parseAdd(self: *PpExprParser) ?i64 {
        var lhs = self.parseMul();
        while (true) {
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == '+') {
                self.pos += 1;
                const rhs = self.parseMul();
                lhs = if (lhs != null and rhs != null) (lhs.? +% rhs.?) else null;
            } else if (self.pos < self.s.len and self.s[self.pos] == '-') {
                self.pos += 1;
                const rhs = self.parseMul();
                lhs = if (lhs != null and rhs != null) (lhs.? -% rhs.?) else null;
            } else break;
        }
        return lhs;
    }

    fn parseMul(self: *PpExprParser) ?i64 {
        var lhs = self.parseUnary();
        while (true) {
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == '*') {
                self.pos += 1;
                const rhs = self.parseUnary();
                lhs = if (lhs != null and rhs != null) (lhs.? *% rhs.?) else null;
            } else if (self.pos < self.s.len and self.s[self.pos] == '/' and
                !(self.pos + 1 < self.s.len and (self.s[self.pos + 1] == '/' or self.s[self.pos + 1] == '*')))
            {
                self.pos += 1;
                const rhs = self.parseUnary();
                lhs = if (lhs != null and rhs != null and rhs.? != 0) @divTrunc(lhs.?, rhs.?) else null;
            } else if (self.pos < self.s.len and self.s[self.pos] == '%') {
                self.pos += 1;
                const rhs = self.parseUnary();
                lhs = if (lhs != null and rhs != null and rhs.? != 0) @rem(lhs.?, rhs.?) else null;
            } else break;
        }
        return lhs;
    }

    fn parseUnary(self: *PpExprParser) ?i64 {
        self.skipWs();
        if (self.pos >= self.s.len) return null;
        const c = self.s[self.pos];
        if (c == '!' and !(self.pos + 1 < self.s.len and self.s[self.pos + 1] == '=')) {
            self.pos += 1;
            const v = self.parseUnary() orelse return null;
            return if (v == 0) 1 else 0;
        }
        if (c == '~') {
            self.pos += 1;
            const v = self.parseUnary() orelse return null;
            return ~v;
        }
        if (c == '+') {
            self.pos += 1;
            return self.parseUnary();
        }
        if (c == '-') {
            self.pos += 1;
            const v = self.parseUnary() orelse return null;
            return -%v;
        }
        return self.parsePrimary();
    }

    fn parsePrimary(self: *PpExprParser) ?i64 {
        self.skipWs();
        if (self.pos >= self.s.len) return null;
        const c = self.s[self.pos];
        if (c == '(') {
            self.pos += 1;
            const v = self.parseOr();
            self.skipWs();
            if (self.pos < self.s.len and self.s[self.pos] == ')') {
                self.pos += 1;
                return v;
            }
            return null;
        }
        if (c >= '0' and c <= '9') {
            var base: u8 = 10;
            if (c == '0' and self.pos + 1 < self.s.len and (self.s[self.pos + 1] == 'x' or self.s[self.pos + 1] == 'X')) {
                base = 16;
                self.pos += 2;
            }
            const start = self.pos;
            while (self.pos < self.s.len) {
                const ch = self.s[self.pos];
                const ok = (ch >= '0' and ch <= '9') or
                    (base == 16 and ((ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F')));
                if (!ok) break;
                self.pos += 1;
            }
            const digits = self.s[start..self.pos];
            // Skip integer suffixes like u/U/l/L.
            while (self.pos < self.s.len and (self.s[self.pos] == 'u' or self.s[self.pos] == 'U' or self.s[self.pos] == 'l' or self.s[self.pos] == 'L')) {
                self.pos += 1;
            }
            if (digits.len == 0) return null;
            return std.fmt.parseInt(i64, digits, base) catch null;
        }
        if (isIdentStart(c)) {
            const start = self.pos;
            while (self.pos < self.s.len and isIdentByte(self.s[self.pos])) : (self.pos += 1) {}
            const ident = self.s[start..self.pos];
            if (std.mem.eql(u8, ident, "defined")) {
                self.skipWs();
                const has_paren = (self.pos < self.s.len and self.s[self.pos] == '(');
                if (has_paren) {
                    self.pos += 1;
                    self.skipWs();
                }
                const ns = self.pos;
                while (self.pos < self.s.len and isIdentByte(self.s[self.pos])) : (self.pos += 1) {}
                const nm = self.s[ns..self.pos];
                if (has_paren) {
                    self.skipWs();
                    if (self.pos < self.s.len and self.s[self.pos] == ')') self.pos += 1 else return null;
                }
                if (nm.len == 0) return null;
                if (self.macros.lookup(nm) != null) return 1;
                if (self.macros.overflowed or isBuiltinCompilerMacro(nm)) return null;
                return if (self.unknown_is_zero) 0 else null;
            }
            if (std.mem.eql(u8, ident, "true")) return 1;
            if (std.mem.eql(u8, ident, "false")) return 0;
            if (self.macros.lookup(ident)) |e| return e.int_val;
            if (self.macros.overflowed or isBuiltinCompilerMacro(ident)) return null;
            return if (self.unknown_is_zero) 0 else null;
        }
        return null;
    }
};

fn evalPpExpr(expr: []const u8, macros: *const MacroTable, unknown_is_zero: bool) ?i64 {
    var p: PpExprParser = .{ .s = expr, .macros = macros, .unknown_is_zero = unknown_is_zero };
    return p.eval();
}

const PpFrame = struct {
    parent_active: bool = true,
    branch_active: bool = true,
    taken_known: bool = false,
    uncertain: bool = false,
};

fn skipQuotedLiteral(s: []const u8, start: usize) usize {
    const quote = s[start];
    var i = start + 1;
    while (i < s.len) {
        if (s[i] == '\\' and i + 1 < s.len) {
            i += 2;
            continue;
        }
        if (s[i] == quote) return i + 1;
        i += 1;
    }
    return s.len;
}

/// Scan active, non-comment code (and active `#define` RHS) for `<input>_shape` / `_strides` /
/// `_ndim` references so `generateSource` emits the matching metadata parameters (matching MLX).
fn scanShapeInfosActive(
    src: []const u8,
    input_names: []const []const u8,
    macros: *MacroTable,
    unknown_is_zero: bool,
    shape_infos: []ShapeInfo,
    shape_scan_code: bool,
) void {
    var stack: [64]PpFrame = @splat(.{});
    var depth: usize = 0;
    var in_blk = false;

    var line_start: usize = 0;
    while (line_start < src.len) {
        var line_nl = std.mem.indexOfScalarPos(u8, src, line_start, '\n') orelse src.len;
        var line_end = if (line_nl < src.len) line_nl + 1 else src.len;
        var line = src[line_start..line_nl];
        const cur_active = (depth == 0) or stack[depth - 1].branch_active;

        // Check whether this line starts a preprocessor directive (outside a block comment).
        var is_directive = false;
        if (!in_blk) {
            var p: usize = 0;
            while (p < line.len and (line[p] == ' ' or line[p] == '\t' or line[p] == '\r')) : (p += 1) {}
            if (p < line.len and line[p] == '#') {
                is_directive = true;
                // Splice backslash-continued physical lines (`\` immediately before `\n` or `\r\n`)
                // into a single logical preprocessor directive line (C/MSL translation phase 2).
                while (line_nl < src.len) {
                    var last = line_nl;
                    while (last > line_start and src[last - 1] == '\r') : (last -= 1) {}
                    if (last > line_start and src[last - 1] == '\\') {
                        const next_nl = std.mem.indexOfScalarPos(u8, src, line_end, '\n') orelse src.len;
                        line_nl = next_nl;
                        line_end = if (next_nl < src.len) next_nl + 1 else src.len;
                    } else break;
                }
                line = src[line_start..line_nl];
                // Advance block comment state across this directive line (normally unchanged unless /* ... */ opens).
                var ci = p + 1;
                while (ci < line.len) {
                    if (in_blk) {
                        if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                            in_blk = false;
                            ci += 2;
                        } else ci += 1;
                    } else if (line[ci] == '"' or line[ci] == '\'') {
                        ci = skipQuotedLiteral(line, ci);
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') {
                        break;
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                        in_blk = true;
                        ci += 2;
                    } else {
                        ci += 1;
                    }
                }

                // Parse directive keyword and rest of line.
                var kw_s = p + 1;
                while (kw_s < line.len and (line[kw_s] == ' ' or line[kw_s] == '\t')) : (kw_s += 1) {}
                var kw_e = kw_s;
                while (kw_e < line.len and isIdentByte(line[kw_e])) : (kw_e += 1) {}
                const kw = line[kw_s..kw_e];
                var rest = line[kw_e..];
                while (rest.len > 0 and (rest[0] == ' ' or rest[0] == '\t')) rest = rest[1..];
                // Trim trailing CR/spaces.
                while (rest.len > 0 and (rest[rest.len - 1] == ' ' or rest[rest.len - 1] == '\t' or rest[rest.len - 1] == '\r')) {
                    rest = rest[0 .. rest.len - 1];
                }

                if (std.mem.eql(u8, kw, "if")) {
                    if (depth < stack.len) {
                        if (!cur_active) {
                            stack[depth] = .{ .parent_active = false, .branch_active = false, .taken_known = true, .uncertain = false };
                        } else if (evalPpExpr(rest, macros, unknown_is_zero)) |v| {
                            const take = (v != 0);
                            stack[depth] = .{ .parent_active = true, .branch_active = take, .taken_known = take, .uncertain = false };
                        } else {
                            stack[depth] = .{ .parent_active = true, .branch_active = true, .taken_known = false, .uncertain = true };
                        }
                        depth += 1;
                    }
                } else if (std.mem.eql(u8, kw, "ifdef") or std.mem.eql(u8, kw, "ifndef")) {
                    const is_ifdef = std.mem.eql(u8, kw, "ifdef");
                    var ne: usize = 0;
                    while (ne < rest.len and isIdentByte(rest[ne])) : (ne += 1) {}
                    const mname = rest[0..ne];
                    if (depth < stack.len) {
                        if (!cur_active) {
                            stack[depth] = .{ .parent_active = false, .branch_active = false, .taken_known = true, .uncertain = false };
                        } else if (macros.lookup(mname) != null) {
                            stack[depth] = .{ .parent_active = true, .branch_active = is_ifdef, .taken_known = is_ifdef, .uncertain = false };
                        } else if (unknown_is_zero and !macros.overflowed and !isBuiltinCompilerMacro(mname)) {
                            const take = !is_ifdef;
                            stack[depth] = .{ .parent_active = true, .branch_active = take, .taken_known = take, .uncertain = false };
                        } else {
                            stack[depth] = .{ .parent_active = true, .branch_active = true, .taken_known = false, .uncertain = true };
                        }
                        depth += 1;
                    }
                } else if (std.mem.eql(u8, kw, "elif")) {
                    if (depth > 0) {
                        const f = &stack[depth - 1];
                        if (!f.parent_active or f.taken_known) {
                            f.branch_active = false;
                        } else if (evalPpExpr(rest, macros, unknown_is_zero)) |v| {
                            if (v != 0) {
                                f.branch_active = true;
                                f.taken_known = true;
                            } else {
                                f.branch_active = false;
                            }
                        } else {
                            f.branch_active = true;
                            f.uncertain = true;
                        }
                    }
                } else if (std.mem.eql(u8, kw, "else")) {
                    if (depth > 0) {
                        const f = &stack[depth - 1];
                        if (!f.parent_active or f.taken_known) {
                            f.branch_active = false;
                        } else {
                            f.branch_active = true;
                            f.taken_known = true;
                        }
                    }
                } else if (std.mem.eql(u8, kw, "endif")) {
                    if (depth > 0) depth -= 1;
                } else if (std.mem.eql(u8, kw, "define") and cur_active) {
                    var ne: usize = 0;
                    while (ne < rest.len and isIdentByte(rest[ne])) : (ne += 1) {}
                    const mname = rest[0..ne];
                    const is_func_macro = (ne < rest.len and rest[ne] == '(');
                    // Scan active `#define` RHS for `<iname>_shape`/`_strides`/`_ndim` references
                    // (e.g. `#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)`).
                    {
                        var di: usize = ne;
                        var d_blk = false;
                        while (di < rest.len) {
                            if (d_blk) {
                                if (di + 1 < rest.len and rest[di] == '*' and rest[di + 1] == '/') {
                                    d_blk = false;
                                    di += 2;
                                } else di += 1;
                                continue;
                            }
                            if (rest[di] == '"' or rest[di] == '\'') {
                                di = skipQuotedLiteral(rest, di);
                                continue;
                            }
                            if (di + 1 < rest.len and rest[di] == '/' and rest[di + 1] == '/') break;
                            if (di + 1 < rest.len and rest[di] == '/' and rest[di + 1] == '*') {
                                d_blk = true;
                                di += 2;
                                continue;
                            }
                            if (isIdentStart(rest[di])) {
                                const ds = di;
                                while (di < rest.len and isIdentByte(rest[di])) : (di += 1) {}
                                const dtok = rest[ds..di];
                                if (std.mem.endsWith(u8, dtok, "_shape")) {
                                    const base = dtok[0 .. dtok.len - "_shape".len];
                                    for (input_names, 0..) |in_nm, ii| {
                                        if (ii < shape_infos.len and std.mem.eql(u8, base, in_nm)) shape_infos[ii].has_shape = true;
                                    }
                                } else if (std.mem.endsWith(u8, dtok, "_strides")) {
                                    const base = dtok[0 .. dtok.len - "_strides".len];
                                    for (input_names, 0..) |in_nm, ii| {
                                        if (ii < shape_infos.len and std.mem.eql(u8, base, in_nm)) shape_infos[ii].has_strides = true;
                                    }
                                } else if (std.mem.endsWith(u8, dtok, "_ndim")) {
                                    const base = dtok[0 .. dtok.len - "_ndim".len];
                                    for (input_names, 0..) |in_nm, ii| {
                                        if (ii < shape_infos.len and std.mem.eql(u8, base, in_nm)) shape_infos[ii].has_ndim = true;
                                    }
                                }
                                continue;
                            }
                            di += 1;
                        }
                    }
                    if (mname.len > 0) {
                        if (is_func_macro) {
                            // Record function-like macros as defined (non-integer) so `#ifdef FOO`
                            // and `#if defined(FOO)` evaluate true instead of pruning active branches.
                            macros.define(mname, null);
                        } else {
                            var any_uncertain = false;
                            for (stack[0..depth]) |fr| {
                                if (fr.uncertain) {
                                    any_uncertain = true;
                                    break;
                                }
                            }
                            var val_slice = rest[ne..];
                            while (val_slice.len > 0 and (val_slice[0] == ' ' or val_slice[0] == '\t')) val_slice = val_slice[1..];
                            const val: ?i64 = if (any_uncertain)
                                null
                            else if (val_slice.len == 0)
                                1
                            else
                                evalPpExpr(val_slice, macros, unknown_is_zero);
                            macros.define(mname, val);
                        }
                    }
                } else if (std.mem.eql(u8, kw, "undef") and cur_active) {
                    var ne: usize = 0;
                    while (ne < rest.len and isIdentByte(rest[ne])) : (ne += 1) {}
                    if (ne > 0) macros.undef(rest[0..ne]);
                }
            }
        }

        if (!is_directive) {
            if (!cur_active or !shape_scan_code) {
                // Only maintain block-comment state across skipped lines.
                var ci: usize = 0;
                while (ci < line.len) {
                    if (in_blk) {
                        if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                            in_blk = false;
                            ci += 2;
                        } else ci += 1;
                    } else if (line[ci] == '"' or line[ci] == '\'') {
                        ci = skipQuotedLiteral(line, ci);
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') {
                        break;
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                        in_blk = true;
                        ci += 2;
                    } else {
                        ci += 1;
                    }
                }
            } else {
                // Scan active, non-comment code on this line for `_shape`/`_strides`/`_ndim`.
                var ci: usize = 0;
                while (ci < line.len) {
                    if (in_blk) {
                        if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                            in_blk = false;
                            ci += 2;
                        } else ci += 1;
                        continue;
                    }
                    if (line[ci] == '"' or line[ci] == '\'') {
                        ci = skipQuotedLiteral(line, ci);
                        continue;
                    }
                    if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') break;
                    if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                        in_blk = true;
                        ci += 2;
                        continue;
                    }

                    const ch = line[ci];
                    if (isIdentStart(ch)) {
                        const is_s = ci;
                        while (ci < line.len and isIdentByte(line[ci])) : (ci += 1) {}
                        const tok = line[is_s..ci];
                        if (std.mem.endsWith(u8, tok, "_shape")) {
                            const base = tok[0 .. tok.len - "_shape".len];
                            for (input_names, 0..) |in_nm, ii| {
                                if (ii < shape_infos.len and std.mem.eql(u8, base, in_nm)) shape_infos[ii].has_shape = true;
                            }
                        } else if (std.mem.endsWith(u8, tok, "_strides")) {
                            const base = tok[0 .. tok.len - "_strides".len];
                            for (input_names, 0..) |in_nm, ii| {
                                if (ii < shape_infos.len and std.mem.eql(u8, base, in_nm)) shape_infos[ii].has_strides = true;
                            }
                        } else if (std.mem.endsWith(u8, tok, "_ndim")) {
                            const base = tok[0 .. tok.len - "_ndim".len];
                            for (input_names, 0..) |in_nm, ii| {
                                if (ii < shape_infos.len and std.mem.eql(u8, base, in_nm)) shape_infos[ii].has_ndim = true;
                            }
                        }
                        continue;
                    }
                    ci += 1;
                }
            }
        }
        line_start = line_end;
    }
}

pub const CustomKernelArg = enum(u8) {
    output0 = 0,
};

pub const CustomKernelRoute = enum(u8) {
    metal = 0,
};

pub const CustomKernelScalars = struct {
    inputs: []const Tensor,
    outputs: []const Tensor,
    shape_infos: ?[]const ShapeInfo,
    expected_in_names: ?usize,
    expected_out_names: ?usize,
    grid_threads: [3]u32,
};

pub const CustomKernelDims = struct {
    slot_count: u32,
};

fn customKernelDims(
    _: *const op_contract.Facts(CustomKernelArg),
    s: CustomKernelScalars,
) op_contract.Error!op_contract.Need(CustomKernelArg, CustomKernelDims) {
    if (s.outputs.len == 0) return error.InvalidShape;
    if (s.expected_in_names) |n_in| {
        if (s.inputs.len != n_in) return error.InvalidShape;
    }
    if (s.expected_out_names) |n_out| {
        if (s.outputs.len != n_out) return error.InvalidShape;
    }
    if (s.shape_infos) |sis| {
        if (sis.len < s.inputs.len) return error.InvalidShape;
    }
    if (s.grid_threads[0] == 0 or s.grid_threads[1] == 0 or s.grid_threads[2] == 0) {
        return error.InvalidShape;
    }
    var slots: u64 = 0;
    for (s.inputs, 0..) |in_t, i| {
        // Generated MSL passes `<name>_shape` as `const constant int*` (signed 32-bit), so every
        // individual dimension is bounded to `i32` by `Tensor.shape`'s type (with `< 0` rejected
        // by `checkedElemCountWithLimit`), while the total element count may exceed `u32::max`
        // for custom Metal kernels using 64-bit `ulong` byte indexing over multi-GB lookup tables.
        comptime std.debug.assert(@TypeOf(in_t.shape[0]) == i32);
        const in_f = in_t.facts();
        if ((in_f.byte_offset & (in_f.dtype.byteSize() - 1)) != 0) return error.InvalidShape;
        _ = try op_contract.computeSpanWithLimit(in_f, std.math.maxInt(u64));
        slots += 1;
        if (s.shape_infos) |sis| {
            if (in_t.ndim > 0) {
                if (sis[i].has_shape) slots += 1;
                if (sis[i].has_strides) slots += 1;
                if (sis[i].has_ndim) slots += 1;
            }
        }
    }
    var out0_elems: u64 = 0;
    for (s.outputs, 0..) |out_t, i| {
        const out_f = out_t.facts();
        if ((out_f.byte_offset & (out_f.dtype.byteSize() - 1)) != 0) return error.InvalidShape;
        const sp = try op_contract.computeSpan(out_f);
        if (i == 0) out0_elems = sp.elems;
        slots += 1;
    }
    if (slots > std.math.maxInt(u32)) return error.InvalidShape;
    return .{
        .dims = .{ .slot_count = @intCast(slots) },
        .elems = .init(.{ .output0 = out0_elems }),
    };
}

/// Family-level argument contract for runtime-generated custom Metal kernels (`qs_ck_*`).
/// Authorizes `op_contract.CUSTOM_KERNEL_FAMILY_NAME`; pipelines compiled from non-`qs_ck_*`
/// entry points (and default `kernel_id = 0` pipelines) fail closed with `UnvalidatedDispatch`.
pub const custom_kernel_contract: op_contract.OpContract(
    CustomKernelArg,
    CustomKernelRoute,
    CustomKernelScalars,
    CustomKernelDims,
) = .{
    .args = .init(.{
        .output0 = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.any,
            .dtype_as = null,
            .layout = .init(.{ .metal = .strided }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{op_contract.CUSTOM_KERNEL_FAMILY_NAME},
    }),
    .dims = customKernelDims,
};

fn customKernelRoute(dev: Device) Error!CustomKernelRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchPsoRwMetalWithInit(
    enc: *Encoder,
    pso: Pipeline,
    shape_infos: []const ShapeInfo,
    inputs: []const Tensor,
    outputs: []const Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    input_names: ?[]const []const u8,
    v: op_contract.Validated(CustomKernelRoute, CustomKernelDims),
    allow_empty_grid: bool,
    init_ctx: anytype,
    comptime encodeInit: anytype,
) Error!void {
    if (v.dims.slot_count > types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
    const ticket = v.ticket();
    // Verify family kernel ID and specialization constraints before any optional init fills so
    // a refused pipeline makes zero backend calls even when `init_value != null`.
    op_contract.checkBind(ticket, pso.kernel_id) catch return Error.UnvalidatedDispatch;
    if (pso.has_fn_consts or pso.fn_consts != null) return Error.UnvalidatedDispatch;
    // Ordering reads compiled Metal reflection (`written_slots`); refuse pipelines without it.
    const written_slots = pso.written_slots orelse return Error.UnsupportedOperation;
    // In `-Dverify-readonly-inputs` mode, refuse unauthorized live encoders before any optional
    // init fill; `Encoder.checkCustomKernelDispatchAllowed` also enforces this at launch.
    if (comptime verify_readonly.VERIFY_READONLY_INPUTS) {
        if (enc.raw != null and !enc.isVerifyIsolatedCustomAllowed()) return Error.UnsupportedOperation;
    }
    const empty_grid = (grid_threads[0] == 0 or grid_threads[1] == 0 or grid_threads[2] == 0);
    if (!empty_grid) {
        const req_tg_total: u64 = @as(u64, tg_threads[0]) *| @as(u64, tg_threads[1]) *| @as(u64, tg_threads[2]);
        if (req_tg_total == 0 or req_tg_total > pso.max_tg_threads) return Error.ThreadgroupSizeExceeded;
        // Pre-validate inline metadata slots (`shape`, `strides`, `ndim`) against `written_slots`
        // (matching `Encoder.checkInlineSlotAllowed`) before encoding any init fills.
        var check_slot: u32 = 0;
        for (inputs, 0..) |in_t, i| {
            check_slot += 1;
            if (in_t.ndim > 0) {
                if (shape_infos[i].has_shape) {
                    if ((written_slots & (@as(u32, 1) << @as(u5, @intCast(check_slot)))) != 0) return Error.UnsupportedOperation;
                    check_slot += 1;
                }
                if (shape_infos[i].has_strides) {
                    if ((written_slots & (@as(u32, 1) << @as(u5, @intCast(check_slot)))) != 0) return Error.UnsupportedOperation;
                    check_slot += 1;
                }
                if (shape_infos[i].has_ndim) {
                    if ((written_slots & (@as(u32, 1) << @as(u5, @intCast(check_slot)))) != 0) return Error.UnsupportedOperation;
                    check_slot += 1;
                }
            }
        }
    }
    const ran_init = try encodeInit(init_ctx, enc, outputs);
    if (allow_empty_grid and empty_grid) return;
    // Under `live XOR recording`, `enc.raw != null` iff `enc.recorder == null`.
    if (ran_init and enc.raw != null) enc.memoryBarrierBuffers();
    try enc.bindPipeline(ticket, pso);
    var slot: u32 = 0;
    for (inputs, 0..) |in_t, i| {
        const is_written = (slot < types.MAX_METAL_BUFFERS) and
            ((written_slots & (@as(u32, 1) << @as(u5, @intCast(slot)))) != 0);
        if (is_written) {
            try enc.setTensor(in_t, slot);
        } else if (comptime verify_readonly.VERIFY_READONLY_INPUTS) {
            const nm: []const u8 = if (input_names) |names| (if (i < names.len) names[i] else "") else "";
            try enc.setTensorReadOnlyNamed(in_t, slot, nm);
        } else {
            try enc.setTensorReadOnly(in_t, slot);
        }
        slot += 1;
        if (in_t.ndim > 0) {
            if (shape_infos[i].has_shape) {
                try enc.setBytes(@ptrCast(&in_t.shape[0]), @as(usize, in_t.ndim) * @sizeOf(i32), slot);
                slot += 1;
            }
            if (shape_infos[i].has_strides) {
                try enc.setBytes(@ptrCast(&in_t.strides[0]), @as(usize, in_t.ndim) * @sizeOf(i64), slot);
                slot += 1;
            }
            if (shape_infos[i].has_ndim) {
                const nd: i32 = @intCast(in_t.ndim);
                try enc.setValue(i32, &nd, slot);
                slot += 1;
            }
        }
    }
    for (outputs) |out_t| {
        try enc.setTensor(out_t, slot);
        slot += 1;
    }
    try enc.launchThreads(ticket, grid_threads, tg_threads);
}

/// Single-owner custom-kernel PSO dispatch that runs all route, contract, slot-budget,
/// family-ID, reflection, and verify-mode checks BEFORE invoking `encodeInit` so a refused
/// dispatch makes zero backend calls.
pub fn dispatchPsoRwWithInit(
    dev: Device,
    enc: *Encoder,
    pso: Pipeline,
    shape_infos: []const ShapeInfo,
    inputs: []const Tensor,
    outputs: []const Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    input_names: []const []const u8,
    allow_empty_grid: bool,
    init_ctx: anytype,
    comptime encodeInit: anytype,
) Error!void {
    const r = try customKernelRoute(dev);
    const facts: op_contract.Facts(CustomKernelArg) = .init(.{
        .output0 = if (outputs.len > 0) outputs[0].facts() else null,
    });
    const empty_grid = (grid_threads[0] == 0 or grid_threads[1] == 0 or grid_threads[2] == 0);
    const scalars: CustomKernelScalars = .{
        .inputs = inputs,
        .outputs = outputs,
        .shape_infos = shape_infos,
        .expected_in_names = null,
        .expected_out_names = null,
        .grid_threads = if (allow_empty_grid and empty_grid) .{ 1, 1, 1 } else grid_threads,
    };
    const v = try op_contract.validate(&custom_kernel_contract, r, &facts, scalars);
    switch (v.route) {
        .metal => try dispatchPsoRwMetalWithInit(
            enc,
            pso,
            shape_infos,
            inputs,
            outputs,
            grid_threads,
            tg_threads,
            if (input_names.len > 0) input_names else null,
            v,
            allow_empty_grid,
            init_ctx,
            encodeInit,
        ),
    }
}

/// Fast-path dispatch for a pre-cached `Pipeline` and precomputed `shape_infos` (zero allocations),
/// reading written slots from the pipeline's Metal reflection (`pso.written_slots`).
/// Under `-Dverify-readonly-inputs`, refuses caller-owned live encoders (`enc.raw != null`).
pub fn dispatchPsoRw(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    pso: Pipeline,
    shape_infos: []const ShapeInfo,
    inputs: []const Tensor,
    outputs: []const Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    init_value: ?f32,
) Error!void {
    return dispatchPsoRwNamed(dev, cache, enc, pso, shape_infos, inputs, outputs, grid_threads, tg_threads, init_value, &.{});
}

const FillAnyCtx = struct {
    dev: Device,
    cache: *PipelineCache,
    init_value: ?f32,
};

fn fillAnyInit(fc: FillAnyCtx, e: *Encoder, outs: []const Tensor) Error!bool {
    const iv = fc.init_value orelse return false;
    for (outs) |out_t| {
        try ops_mod.fillAny(fc.dev, fc.cache, e, out_t, iv);
    }
    return true;
}

/// Same as `dispatchPsoRw`, carrying input names for `-Dverify-readonly-inputs` diagnostics on
/// recorder-only encoders (`ReplayGraph`) and isolated verify encoders (`CommandBuffer.beginIsolatedForVerify`).
pub fn dispatchPsoRwNamed(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    pso: Pipeline,
    shape_infos: []const ShapeInfo,
    inputs: []const Tensor,
    outputs: []const Tensor,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    init_value: ?f32,
    input_names: []const []const u8,
) Error!void {
    return dispatchPsoRwWithInit(
        dev,
        enc,
        pso,
        shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        input_names,
        false,
        FillAnyCtx{ .dev = dev, .cache = cache, .init_value = init_value },
        fillAnyInit,
    );
}

var g_ck_fail_log_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_ck_fail_log_hashes: [256]u64 = @splat(0);
var g_ck_fail_log_len: usize = 0;

/// Format a custom-kernel compile error including the backend compiler's diagnostic text
/// (`qs_metal_last_error()` on Metal) for `mlx_set_error_handler` / `takeError` (#1060).
pub fn formatCompileError(buf: []u8, err: Error, dev: Device) []const u8 {
    const detail = device.lastErrorFor(dev.vt);
    if (detail.len == 0) return @errorName(err);
    return std.fmt.bufPrint(buf, "{s}: {s}", .{ @errorName(err), detail }) catch blk: {
        const prefix = @errorName(err);
        if (buf.len <= prefix.len + 2) break :blk prefix;
        @memcpy(buf[0..prefix.len], prefix);
        buf[prefix.len] = ':';
        buf[prefix.len + 1] = ' ';
        const rem = buf.len - (prefix.len + 2);
        const take = @min(detail.len, rem);
        @memcpy(buf[prefix.len + 2 .. prefix.len + 2 + take], detail[0..take]);
        break :blk buf[0 .. prefix.len + 2 + take];
    };
}

/// Logs a custom-kernel compile failure once per unique `(fn_name, error, detail)` key.
/// Deduplicates up to 256 distinct failure keys; once the fixed table is full, subsequent
/// unseen failures fall back to logging directly (never allocating or dropping diagnostics).
fn logCompileFailureOnce(fn_name: []const u8, err: Error, dev: Device) void {
    const detail = device.lastErrorFor(dev.vt);
    var h = std.hash.Wyhash.init(0x5153_434b_4641_494c);
    h.update(fn_name);
    h.update(&.{0});
    h.update(@errorName(err));
    h.update(&.{0});
    h.update(detail);
    const key = h.final();

    _ = std.c.pthread_mutex_lock(&g_ck_fail_log_mu);
    var already = false;
    for (g_ck_fail_log_hashes[0..g_ck_fail_log_len]) |seen| {
        if (seen == key) {
            already = true;
            break;
        }
    }
    if (!already and g_ck_fail_log_len < g_ck_fail_log_hashes.len) {
        g_ck_fail_log_hashes[g_ck_fail_log_len] = key;
        g_ck_fail_log_len += 1;
    }
    _ = std.c.pthread_mutex_unlock(&g_ck_fail_log_mu);

    if (!already) {
        if (detail.len > 0) {
            std.debug.print("[quicksilver] custom_kernel compile failed ({s}, {s}): {s}\n", .{ fn_name, @errorName(err), detail });
        } else {
            std.debug.print("[quicksilver] custom_kernel compile failed ({s}, {s})\n", .{ fn_name, @errorName(err) });
        }
    }
}

/// Single custom-kernel compile entry (#1060): compiles a generated custom-kernel source via
/// `cache.getOrCompile` and logs the backend compiler diagnostic once per `(fn_name, error)` on failure.
pub fn compileGenerated(
    dev: Device,
    cache: *PipelineCache,
    gen: *const GeneratedKernel,
    math_mode: MathMode,
) Error!Pipeline {
    return cache.getOrCompile(dev, gen.source, gen.fn_name_z, math_mode) catch |e| {
        logCompileFailureOnce(gen.fn_name_z, e, dev);
        return e;
    };
}

fn dispatchWithInitMetal(
    allocator: std.mem.Allocator,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    desc: KernelDesc,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    init_value: ?f32,
    v: op_contract.Validated(CustomKernelRoute, CustomKernelDims),
) Error!void {
    try checkDeclaredWriteInputs(desc.write_inputs, inputs.len);
    var gen = try generateSource(allocator, desc, inputs, outputs, template_args);
    defer gen.deinit(allocator);

    const pso: Pipeline = try compileGenerated(dev, cache, &gen, desc.math_mode);
    return dispatchPsoRwMetalWithInit(
        enc,
        pso,
        gen.shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        desc.input_names,
        v,
        false,
        FillAnyCtx{ .dev = dev, .cache = cache, .init_value = init_value },
        fillAnyInit,
    );
}

/// Compile (with caching) and encode a `KernelDesc` directly onto `enc`, optionally
/// pre-filling outputs with `init_value` (matches MLX `set_init_value(c, val)`).
pub fn dispatchWithInit(
    allocator: std.mem.Allocator,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    desc: KernelDesc,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
    init_value: ?f32,
) Error!void {
    const r = try customKernelRoute(dev);
    const facts: op_contract.Facts(CustomKernelArg) = .init(.{
        .output0 = if (outputs.len > 0) outputs[0].facts() else null,
    });
    const scalars: CustomKernelScalars = .{
        .inputs = inputs,
        .outputs = outputs,
        .shape_infos = null,
        .expected_in_names = desc.input_names.len,
        .expected_out_names = desc.output_names.len,
        .grid_threads = grid_threads,
    };
    const v = try op_contract.validate(&custom_kernel_contract, r, &facts, scalars);
    switch (v.route) {
        .metal => try dispatchWithInitMetal(
            allocator,
            dev,
            cache,
            enc,
            desc,
            inputs,
            outputs,
            template_args,
            grid_threads,
            tg_threads,
            init_value,
            v,
        ),
    }
}

pub fn dispatch(
    allocator: std.mem.Allocator,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    desc: KernelDesc,
    inputs: []const Tensor,
    outputs: []const Tensor,
    template_args: []const TemplateBinding,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
) Error!void {
    return dispatchWithInit(allocator, dev, cache, enc, desc, inputs, outputs, template_args, grid_threads, tg_threads, null);
}

test "custom_kernel CbC: checkDeclaredWriteInputs, generateSource signature, writtenInputsFromPipeline, and hashBytesExcludingSpans (#875)" {
    const a = std.testing.allocator;
    const scalar_t = try Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{}, .float32);
    const small_t = try Tensor.initContiguous(@ptrFromInt(0x20000), 0, null, &.{4}, .float32);
    const dev_t = try Tensor.initContiguous(@ptrFromInt(0x30000), 0, null, &.{16}, .float32);
    const out_t = try Tensor.initContiguous(@ptrFromInt(0x40000), 0, null, &.{16}, .float32);
    var inline_val: f32 = 1.0;
    const inline_t = try Tensor.initInline(@ptrCast(&inline_val), &.{1}, .float32);

    // checkDeclaredWriteInputs refuses out-of-range bits and bit 31.
    try checkDeclaredWriteInputs(0b0011, 2);
    try std.testing.expectError(Error.InvalidShape, checkDeclaredWriteInputs(0b0100, 2));
    try std.testing.expectError(Error.InvalidShape, checkDeclaredWriteInputs(0x8000_0000, 31));
    try std.testing.expectError(Error.InvalidShape, checkDeclaredWriteInputs(0xFFFF_FFFF, 31));

    // Inline written input is refused by generateSource.
    const bad_inline_desc: KernelDesc = .{
        .name = "bad_inline_write",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "x[0] = 1; y[0] = 0;",
        .write_inputs = 1,
    };
    try std.testing.expectError(
        Error.UnsupportedOperation,
        generateSource(a, bad_inline_desc, &.{inline_t}, &.{out_t}, &.{}),
    );

    // Declared-written inputs emit `device T&` / `device T*` (never `const`, never `constant`)
    // and append `_w<mask>` to the variant name; non-written inputs stay `const`.
    const rw_desc: KernelDesc = .{
        .name = "cbc_sig",
        .input_names = &.{ "sc", "sm", "ro" },
        .output_names = &.{"y"},
        .source = "sc = 1.0f; sm[0] = ro[0]; y[0] = sm[0] + float(sm_shape[0]);",
        .write_inputs = 0b011, // sc (scalar) and sm (small <8) written; ro read-only
    };
    var gen = try generateSource(a, rw_desc, &.{ scalar_t, small_t, dev_t }, &.{out_t}, &.{});
    defer gen.deinit(a);

    // Written small input drops "c" suffix; `_w3` appended.
    try std.testing.expectEqualStrings("qs_ck_cbc_sig_floats_float_float_float_w3", gen.fn_name_z);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "  device float& sc [[buffer(0)]],") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "  device float* sm [[buffer(1)]],") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "  const constant int* sm_shape [[buffer(2)]],") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "  const device float* ro [[buffer(3)]],") != null);

    // writtenInputsFromPipeline maps reflected buffer slots back to logical input indices
    // (skipping interleaved `_shape` slot 2) and refuses `written_slots == null`.
    var dummy_pso: Pipeline = .{
        .vt = undefined,
        .raw = @ptrFromInt(0x1),
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .written_slots = null,
        .math_mode = .precise,
        .kernel_id = op_contract.kernelId(op_contract.CUSTOM_KERNEL_FAMILY_NAME),
    };
    try std.testing.expectError(Error.UnsupportedOperation, writtenInputsFromPipeline(dummy_pso, &.{ scalar_t, small_t, dev_t }, gen.shape_infos));
    // Slots 0 (sc), 1 (sm), 4 (y) written -> logical input bits 0 and 1.
    dummy_pso.written_slots = (1 << 0) | (1 << 1) | (1 << 4);
    try std.testing.expectEqual(@as(u32, 0b011), try writtenInputsFromPipeline(dummy_pso, &.{ scalar_t, small_t, dev_t }, gen.shape_infos));
    // If slot 3 (ro) were also reflected writable -> logical input bit 2 set.
    dummy_pso.written_slots = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4);
    try std.testing.expectEqual(@as(u32, 0b111), try writtenInputsFromPipeline(dummy_pso, &.{ scalar_t, small_t, dev_t }, gen.shape_infos));

    // hashBytesExcludingSpans ignores mutations inside excluded spans, detects mutations outside,
    // and fails closed (`BufferSlotOverflow`) if more than 64 excluded spans are supplied.
    var buf_bytes = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const excl = [_]verify_readonly.ByteSpan{ .{ .start = 6, .end = 9 }, .{ .start = 2, .end = 5 }, .{ .start = 4, .end = 7 } };
    const h0 = try verify_readonly.hashBytesExcludingSpans(&buf_bytes, &excl);
    // Mutate bytes inside merged excluded range [2..9) -> hash MUST stay identical.
    buf_bytes[2] ^= 0xff;
    buf_bytes[5] ^= 0xff;
    buf_bytes[8] ^= 0xff;
    try std.testing.expectEqual(h0, try verify_readonly.hashBytesExcludingSpans(&buf_bytes, &excl));
    // Mutate byte outside excluded range (index 9) -> hash MUST change.
    buf_bytes[9] ^= 0x01;
    try std.testing.expect(h0 != try verify_readonly.hashBytesExcludingSpans(&buf_bytes, &excl));
    const too_many: [65]verify_readonly.ByteSpan = @splat(.{ .start = 0, .end = 1 });
    try std.testing.expectError(Error.BufferSlotOverflow, verify_readonly.hashBytesExcludingSpans(&buf_bytes, &too_many));
}

test "isConstantInput boundary agrees between generated variant name and MSL address space" {
    const a = std.testing.allocator;
    const scalar_t = try Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{}, .float32);
    const small_t = try Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{MAX_CONSTANT_ARRAY_SIZE - 1}, .float32);
    const exact_t = try Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{MAX_CONSTANT_ARRAY_SIZE}, .float32);
    const out_t = try Tensor.initContiguous(@ptrFromInt(0x20000), 0, null, &.{16}, .float32);

    try std.testing.expect(isConstantInput(scalar_t));
    try std.testing.expect(isConstantInput(small_t));
    try std.testing.expect(!isConstantInput(exact_t));

    const desc: KernelDesc = .{
        .name = "const_thresh",
        .input_names = &.{ "sc", "sm", "ex" },
        .output_names = &.{"y"},
        .source = "y[0] = sc + sm[0] + ex[0];",
    };
    var gen = try generateSource(a, desc, &.{ scalar_t, small_t, exact_t }, &.{out_t}, &.{});
    defer gen.deinit(a);

    try std.testing.expect(std.mem.startsWith(u8, gen.fn_name_z, op_contract.CUSTOM_KERNEL_PREFIX));
    try std.testing.expectEqual(
        op_contract.kernelId(op_contract.CUSTOM_KERNEL_FAMILY_NAME),
        op_contract.pipelineKernelId(gen.fn_name_z),
    );
    try std.testing.expectEqualStrings("qs_ck_const_thresh_floats_floatc_float_float", gen.fn_name_z);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const constant float& sc [[buffer(0)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const constant float* sm [[buffer(1)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const device float* ex [[buffer(2)]]") != null);
}

test "custom_kernel #1060: PRELUDE_MSL is verbatim Stock MLX utils() and seedPreludeMacros derives from it" {
    try std.testing.expect(std.mem.indexOf(u8, PRELUDE_MSL, "Auto generated source for mlx/backend/metal/kernels/utils.h") != null);
    try std.testing.expect(std.mem.indexOf(u8, PRELUDE_MSL, "bfloat16_t") != null);
    try std.testing.expect(std.mem.indexOf(u8, PRELUDE_MSL, "complex64_t") != null);
    try std.testing.expect(std.mem.indexOf(u8, PRELUDE_MSL, "precise") != null);

    var macros: MacroTable = .{};
    seedPreludeMacros(&macros);
    try std.testing.expect(!macros.overflowed);
    try std.testing.expect(macros.lookup("METAL_FUNC") != null);
    try std.testing.expect(macros.lookup("MLX_MTL_PRAGMA_UNROLL") != null);
    try std.testing.expect(macros.lookup("MTL_CONST") != null);
}

test "custom_kernel #1703: complex64 output and template arg emit complex64_t MSL and variant name" {
    const a = std.testing.allocator;
    const in_t = try Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{1}, .float32);
    const out_c64_carrier = try Tensor.initContiguous(@ptrFromInt(0x20000), 0, null, &.{4}, .uint64);
    const desc: KernelDesc = .{
        .name = "c64_out",
        .input_names = &.{"src"},
        .output_names = &.{"dst"},
        .source = "dst[thread_position_in_grid.x] = T(src[0]);",
        .output_complex64_mask = 1,
    };
    const targs = [_]TemplateBinding{.{ .name = "T", .value = .complex64 }};
    var gen = try generateSource(a, desc, &.{in_t}, &.{out_c64_carrier}, &targs);
    defer gen.deinit(a);

    try std.testing.expectEqualStrings("qs_ck_c64_out_complex64_t_floatc_complex64_t", gen.fn_name_z);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "device complex64_t* dst [[buffer(1)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "template <typename T>") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "_impl<complex64_t>(") != null);
}

test "custom_kernel #1703: refused dispatchPsoRwWithInit runs zero init fills and zero backend calls" {
    const qs_root = @import("quicksilver");
    const VTable = qs_root.backend.VTable;
    var metal_vt: VTable = undefined;
    @memset(std.mem.asBytes(&metal_vt), 0);
    metal_vt.kind = .metal;
    var cuda_vt: VTable = undefined;
    @memset(std.mem.asBytes(&cuda_vt), 0);
    cuda_vt.kind = .cuda;
    var metal_dev: Device = undefined;
    @memset(std.mem.asBytes(&metal_dev), 0);
    metal_dev.vt = &metal_vt;
    metal_dev.raw = @ptrFromInt(0x1000);
    var cuda_dev: Device = undefined;
    @memset(std.mem.asBytes(&cuda_dev), 0);
    cuda_dev.vt = &cuda_vt;
    cuda_dev.raw = @ptrFromInt(0x1000);
    var enc: Encoder = .{ .vt = &metal_vt, .raw = null };
    const out_t = try Tensor.initContiguous(@ptrFromInt(0x20000), 0, null, &.{4}, .float32);
    const valid_kid = op_contract.kernelId(op_contract.CUSTOM_KERNEL_FAMILY_NAME);

    var init_calls: usize = 0;
    const countInit = struct {
        fn run(cnt: *usize, _: *Encoder, _: []const Tensor) Error!bool {
            cnt.* += 1;
            return true;
        }
    }.run;

    // 1. Non-Metal route refused before init.
    const good_pso: Pipeline = .{
        .vt = &metal_vt,
        .raw = @ptrFromInt(0x3000),
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
        .kernel_id = valid_kid,
        .written_slots = 0,
    };
    try std.testing.expectError(Error.UnsupportedOperation, dispatchPsoRwWithInit(
        cuda_dev,
        &enc,
        good_pso,
        &.{},
        &.{},
        &.{out_t},
        .{ 1, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 2. Empty outputs refused by contract before init.
    try std.testing.expectError(Error.InvalidShape, dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        good_pso,
        &.{},
        &.{},
        &.{},
        .{ 1, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 3. Zero grid with allow_empty_grid=false refused before init.
    try std.testing.expectError(Error.InvalidShape, dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        good_pso,
        &.{},
        &.{},
        &.{out_t},
        .{ 0, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        false,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 4. Non-family kernel_id refused before init (even on allow_empty_grid=true + empty grid).
    const bad_kid_pso: Pipeline = .{
        .vt = &metal_vt,
        .raw = @ptrFromInt(0x3000),
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
        .kernel_id = 0,
        .written_slots = 0,
    };
    try std.testing.expectError(Error.UnvalidatedDispatch, dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        bad_kid_pso,
        &.{},
        &.{},
        &.{out_t},
        .{ 0, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 5. Missing reflection written_slots refused before init.
    const no_refl_pso: Pipeline = .{
        .vt = &metal_vt,
        .raw = @ptrFromInt(0x3000),
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
        .kernel_id = valid_kid,
        .written_slots = null,
    };
    try std.testing.expectError(Error.UnsupportedOperation, dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        no_refl_pso,
        &.{},
        &.{},
        &.{out_t},
        .{ 0, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 6. Pipeline with function constants refused before init.
    var fc_pso = good_pso;
    fc_pso.has_fn_consts = true;
    try std.testing.expectError(Error.UnvalidatedDispatch, dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        fc_pso,
        &.{},
        &.{},
        &.{out_t},
        .{ 1, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 7. Threadgroup size exceeding pso.max_tg_threads (or zero) refused before init.
    try std.testing.expectError(Error.ThreadgroupSizeExceeded, dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        good_pso,
        &.{},
        &.{},
        &.{out_t},
        .{ 1, 1, 1 },
        .{ 512, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 8. Inline metadata slot (`shape` at slot 1) marked written in reflection refused before init.
    var bad_inline_pso = good_pso;
    bad_inline_pso.written_slots = @as(u32, 1) << 1;
    const shape_info_with_shape = [_]ShapeInfo{.{ .has_shape = true }};
    try std.testing.expectError(Error.UnsupportedOperation, dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        bad_inline_pso,
        &shape_info_with_shape,
        &.{out_t},
        &.{out_t},
        .{ 1, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    ));
    try std.testing.expectEqual(@as(usize, 0), init_calls);

    // 9. Valid empty grid with allow_empty_grid=true runs init once and returns with zero launch dispatches.
    try dispatchPsoRwWithInit(
        metal_dev,
        &enc,
        good_pso,
        &.{},
        &.{},
        &.{out_t},
        .{ 0, 1, 1 },
        .{ 1, 1, 1 },
        &.{},
        true,
        &init_calls,
        countInit,
    );
    try std.testing.expectEqual(@as(usize, 1), init_calls);
    try std.testing.expectEqual(@as(u32, 0), enc.dispatch_count);
}
