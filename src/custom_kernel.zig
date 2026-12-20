//! MLX `metal_kernel`-compatible CustomKernel wrapper generator & direct Metal dispatcher.
//!
//! Allows existing TurboNAX (`.metal` + `mpp.metal` NAX) and `qwen4_hint8` custom kernel
//! bodies to compile and execute directly on Quicksilver's `Encoder` with zero MSL edits.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const ops_mod = @import("ops.zig");
const Error = types.Error;
const DType = types.DType;
const MathMode = types.MathMode;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;

pub const PRELUDE_MSL = @embedFile("metal/qs_prelude.h");

/// Matches MLX's `max_constant_array_size = 8` for `constant` vs `device` input address space.
pub const MAX_CONSTANT_ARRAY_SIZE: usize = 8;

pub const TemplateArg = union(enum) {
    int: i32,
    bool_: bool,
    dtype: DType,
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
    /// Optional explicit writable input bitmask (`bit i == 1` => `input_names[i]` may be mutated
    /// in place). When non-null, `generateSource` emits non-`const` `device T*` for declared
    /// writable input slots and `effectiveWriteInMask` / `computeWriteInMaskDesc` returns this
    /// mask directly instead of running the conservative static scanner.
    write_in_mask: ?u32 = null,
    /// Matches Stock MLX `CompileOptions{ MathMode::Safe }` (`MTLMathModeSafe`) so custom Metal
    /// kernels compile with IEEE-safe math by default; `mlx_fast_metal_kernel_apply` overrides
    /// to `.fast` under `MathOrder.fast_lossless` and `.precise` under `MathOrder.mlx`.
    math_mode: MathMode = .precise,
};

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

/// Identifier-bounded search for `needle` outside `//` line comments, `/* ... */` block comments,
/// and quoted literals (prevents `threads_per_threadgroup` matching `dispatch_threads_per_threadgroup`,
/// and prevents comments mentioning Metal attributes from injecting unwanted kernel parameters).
fn containsIdentifier(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    var in_blk = false;
    while (i < haystack.len) {
        if (in_blk) {
            if (i + 1 < haystack.len and haystack[i] == '*' and haystack[i + 1] == '/') {
                in_blk = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if (haystack[i] == '"' or haystack[i] == '\'') {
            i = skipQuotedLiteral(haystack, i);
            continue;
        }
        if (i + 1 < haystack.len and haystack[i] == '/' and haystack[i + 1] == '/') {
            while (i < haystack.len and haystack[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < haystack.len and haystack[i] == '/' and haystack[i + 1] == '*') {
            in_blk = true;
            i += 2;
            continue;
        }
        if (isIdentChar(haystack[i])) {
            const start = i;
            while (i < haystack.len and isIdentChar(haystack[i])) : (i += 1) {}
            if (std.mem.eql(u8, haystack[start..i], needle)) return true;
            continue;
        }
        i += 1;
    }
    return false;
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

    const shape_infos = allocator.alloc(ShapeInfo, inputs.len) catch return Error.OutOfMemory;
    errdefer allocator.free(shape_infos);
    computeShapeInfosWithHeader(desc.header, desc.source, desc.input_names, shape_infos);

    // Build deterministic mangled kernel name using Zig 0.17.1 `std.Io.Writer.Allocating`.
    // Sanitize `desc.name` to `[A-Za-z0-9_]` and append a short hex hash of the raw name if
    // modified so names like `"a-b"` and `"a_b"` always produce distinct valid MSL identifiers.
    var name_aw: std.Io.Writer.Allocating = .init(allocator);
    defer name_aw.deinit();
    const nw = &name_aw.writer;
    nw.writeAll("qs_ck_") catch return Error.OutOfMemory;
    var name_modified = false;
    for (desc.name) |c| {
        if (isIdentChar(c)) {
            nw.writeByte(c) catch return Error.OutOfMemory;
        } else {
            nw.writeByte('_') catch return Error.OutOfMemory;
            name_modified = true;
        }
    }
    if (name_modified) {
        const name_hash: u32 = @truncate(std.hash.Wyhash.hash(0, desc.name));
        nw.print("_h{x:0>8}", .{name_hash}) catch return Error.OutOfMemory;
    }
    const declared_write_mask: u32 = desc.write_in_mask orelse 0;
    for (template_args) |ta| {
        switch (ta.value) {
            .int => |v| {
                if (v < 0) {
                    nw.print("_m{d}", .{@as(i64, -@as(i64, v))}) catch return Error.OutOfMemory;
                } else {
                    nw.print("_{d}", .{v}) catch return Error.OutOfMemory;
                }
            },
            .bool_ => |b| {
                nw.writeAll(if (b) "_t" else "_f") catch return Error.OutOfMemory;
            },
            .dtype => |dt| {
                nw.print("_{s}", .{dt.mslName()}) catch return Error.OutOfMemory;
            },
        }
    }
    for (inputs, 0..) |in_t, i| {
        const is_decl_write = (desc.write_in_mask != null) and
            ((i >= 31 and declared_write_mask == 0xFFFF_FFFF) or
                (i < 31 and ((declared_write_mask >> @as(u5, @intCast(i))) & 1) != 0));
        nw.print("_{s}", .{in_t.dtype.mslName()}) catch return Error.OutOfMemory;
        if (is_decl_write) {
            nw.writeAll(if (in_t.ndim == 0) "sw" else "w") catch return Error.OutOfMemory;
        } else if (in_t.ndim == 0) {
            nw.writeAll("s") catch return Error.OutOfMemory;
        } else if (in_t.elemCount() < MAX_CONSTANT_ARRAY_SIZE) {
            nw.writeAll("c") catch return Error.OutOfMemory;
        }
    }
    for (outputs) |out_t| {
        nw.print("_{s}", .{out_t.dtype.mslName()}) catch return Error.OutOfMemory;
    }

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
        const is_decl_write = (desc.write_in_mask != null) and
            ((i >= 31 and declared_write_mask == 0xFFFF_FFFF) or
                (i < 31 and ((declared_write_mask >> @as(u5, @intCast(i))) & 1) != 0));
        const loc = if (!is_decl_write and in_t.elemCount() < MAX_CONSTANT_ARRAY_SIZE) "constant" else "device";
        const qual = if (is_decl_write) "" else "const ";
        const ref_ch: []const u8 = if (in_t.ndim == 0) "&" else "*";
        pw.print("  {s}{s} {s}{s} {s} [[buffer({d})]],\n", .{
            qual,
            loc,
            in_t.dtype.mslName(),
            ref_ch,
            iname,
            buf_idx,
        }) catch return Error.OutOfMemory;
        ipw.print("  {s}{s} {s}{s},\n", .{
            qual,
            loc,
            in_t.dtype.mslName(),
            ref_ch,
        }) catch return Error.OutOfMemory;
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
        if (desc.atomic_outputs) {
            pw.print("  device atomic<{s}>* {s} [[buffer({d})]]", .{
                out_t.dtype.mslName(),
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  device atomic<{s}>*", .{out_t.dtype.mslName()}) catch return Error.OutOfMemory;
        } else {
            pw.print("  device {s}* {s} [[buffer({d})]]", .{
                out_t.dtype.mslName(),
                oname,
                buf_idx,
            }) catch return Error.OutOfMemory;
            ipw.print("  device {s}*", .{out_t.dtype.mslName()}) catch return Error.OutOfMemory;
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
                .dtype => sw.print("typename {s}", .{ta.name}) catch return Error.OutOfMemory,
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
fn seedPreludeMacros(macros: *MacroTable) void {
    // Pre-seed macros always defined by `PRELUDE_MSL` (`metal/qs_prelude.h`).
    macros.define("METAL_FUNC", null);
    macros.define("MLX_MTL_PRAGMA_UNROLL", null);
}

fn isBuiltinCompilerMacro(name: []const u8) bool {
    if (name.len >= 2 and name[0] == '_' and (name[1] == '_' or (name[1] >= 'A' and name[1] <= 'Z'))) return true;
    const prefixes = [_][]const u8{
        "METAL_", "TARGET_", "MSL_",  "FLT_",   "DBL_",  "HALF_",
        "INT_",   "UINT_",   "CHAR_", "SHRT_",  "LONG_", "LLONG_",
        "ULLONG_", "SIZE_",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, name, p)) return true;
    }
    return false;
}

/// Returns true if `src` contains a non-system `#include` / `#include_next` / `#import`
/// directive (anything other than `<...>`) that could define unseen preprocessor macros.
fn hasLocalIncludeDirective(src: []const u8) bool {
    var pos: usize = 0;
    var in_blk = false;
    while (pos < src.len) {
        var line_nl = std.mem.indexOfScalarPos(u8, src, pos, '\n') orelse src.len;
        var line_end = if (line_nl < src.len) line_nl + 1 else src.len;
        var line = src[pos..line_nl];
        var probe_blk = in_blk;
        var p: usize = 0;
        while (p < line.len) {
            if (probe_blk) {
                if (p + 1 < line.len and line[p] == '*' and line[p + 1] == '/') {
                    probe_blk = false;
                    p += 2;
                } else p += 1;
            } else if (line[p] == ' ' or line[p] == '\t' or line[p] == '\r') {
                p += 1;
            } else if (p + 1 < line.len and line[p] == '/' and line[p + 1] == '*') {
                probe_blk = true;
                p += 2;
            } else break;
        }
        if (!probe_blk and p < line.len and line[p] == '#') {
            in_blk = false;
            // Splice backslash-continued directive lines.
            while (line_nl < src.len) {
                var last = line_nl;
                while (last > pos and src[last - 1] == '\r') : (last -= 1) {}
                if (last > pos and src[last - 1] == '\\') {
                    const next_nl = std.mem.indexOfScalarPos(u8, src, line_end, '\n') orelse src.len;
                    line_nl = next_nl;
                    line_end = if (next_nl < src.len) next_nl + 1 else src.len;
                } else break;
            }
            line = src[pos..line_nl];
            const kw_s = skipWsAndComments(line, p + 1, line.len);
            var kw_e = kw_s;
            while (kw_e < line.len and isIdentByte(line[kw_e])) : (kw_e += 1) {}
            const kw = line[kw_s..kw_e];
            if (std.mem.eql(u8, kw, "include") or std.mem.eql(u8, kw, "include_next") or std.mem.eql(u8, kw, "import")) {
                const target_s = skipWsAndComments(line, kw_e, line.len);
                if (target_s >= line.len or line[target_s] != '<') return true;
            }
            advanceBlockCommentState(line[p + 1 ..], &in_blk);
        } else {
            advanceBlockCommentState(line, &in_blk);
        }
        pos = line_end;
    }
    return false;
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
        _ = scanSourceActive(header, input_names[0..n], &.{}, &macros, null, true, false, out[0..n], false, true);
    }
    _ = scanSourceActive(source, input_names[0..n], &.{}, &macros, null, true, false, out[0..n], true, false);
}

/// Precompute `_shape`/`_strides`/`_ndim` usage flags once per kernel definition (no separate header).
pub fn computeShapeInfos(source: []const u8, input_names: []const []const u8, out: []ShapeInfo) void {
    computeShapeInfosWithHeader("", source, input_names, out);
}

/// Infer which input tensor slots may be mutated in place by a custom Metal kernel.
/// Bit `i` is 1 if input `i` must be bound read-write (`setTensor`), or 0 if strictly
/// read-only (`setTensorReadOnly`) for concurrent `ReplayGraph` overlap.
fn isIdentByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

const MacroEntry = struct {
    name: []const u8 = "",
    defined: bool = false,
    uncertain: bool = false,
    depends_on_macro: bool = false,
    int_val: ?i64 = null,
};

const MacroTable = struct {
    const MAX_MACROS: usize = 256;
    entries: [MAX_MACROS]MacroEntry = @splat(.{}),
    len: usize = 0,
    overflowed: bool = false,

    fn invalidateDerivedValues(self: *MacroTable) void {
        for (self.entries[0..self.len]) |*e| {
            if (e.depends_on_macro) e.int_val = null;
        }
    }

    fn define(self: *MacroTable, name: []const u8, val: ?i64) void {
        self.defineWithDep(name, val, false);
    }

    fn defineWithDep(self: *MacroTable, name: []const u8, val: ?i64, depends_on_macro: bool) void {
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                self.invalidateDerivedValues();
                e.defined = true;
                e.uncertain = false;
                e.depends_on_macro = depends_on_macro;
                e.int_val = val;
                return;
            }
        }
        if (self.len < MAX_MACROS) {
            self.entries[self.len] = .{
                .name = name,
                .defined = true,
                .uncertain = false,
                .depends_on_macro = depends_on_macro,
                .int_val = val,
            };
            self.len += 1;
        } else {
            self.overflowed = true;
        }
    }

    fn defineUncertain(self: *MacroTable, name: []const u8) void {
        self.invalidateDerivedValues();
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.defined = true;
                e.uncertain = true;
                e.depends_on_macro = false;
                e.int_val = null;
                return;
            }
        }
        if (self.len < MAX_MACROS) {
            self.entries[self.len] = .{ .name = name, .defined = true, .uncertain = true, .depends_on_macro = false, .int_val = null };
            self.len += 1;
        } else {
            self.overflowed = true;
        }
    }

    fn undef(self: *MacroTable, name: []const u8) void {
        self.invalidateDerivedValues();
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.defined = false;
                e.uncertain = false;
                e.depends_on_macro = false;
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

const MacroCastReq = struct {
    param_mask: u32 = 0,
    has_fixed_io: bool = false,
};

const MacroCastReqList = struct {
    const MAX_REQS: usize = 8;
    items: [MAX_REQS]MacroCastReq = @splat(.{}),
    len: usize = 0,
    overflowed: bool = false,

    fn add(self: *MacroCastReqList, param_mask: u32, has_fixed_io: bool) void {
        if (param_mask == 0) return;
        for (self.items[0..self.len]) |*it| {
            if (it.param_mask == param_mask and it.has_fixed_io == has_fixed_io) return;
        }
        if (self.len < MAX_REQS) {
            self.items[self.len] = .{ .param_mask = param_mask, .has_fixed_io = has_fixed_io };
            self.len += 1;
        } else {
            self.overflowed = true;
        }
    }
};

const WriteMacroEntry = struct {
    name: []const u8 = "",
    param_count: u8 = 0,
    is_object_macro: bool = false,
    reqs: MacroCastReqList = .{},
    fixed_mask: u32 = 0,
    mutates_param_mask: u32 = 0,
    saw_inplace_state: bool = false,
    saw_inplace_ident: bool = false,
    uses_output_name: bool = false,
    active: bool = false,
};

const ActiveDefineBody = struct {
    name: []const u8 = "",
    params: []const u8 = "",
    body: []const u8 = "",
    has_token_paste: bool = false,
    active: bool = false,
};

/// Returns true iff `db` (which contains `##`) can potentially synthesize identifier `target_name`
/// via preprocessor token pasting (e.g. `A##B`, `PREFIX_##X` where `target_name` starts with
/// `PREFIX_`, `X##_SUFFIX` where `target_name` ends with `_SUFFIX`, or literal `A##B == target_name`).
/// Benign local-variable pasting like `i##_cap` / `i##_go` / `i##_ids` in `mpp.metal` only conflicts
/// if `target_name` actually ends with `_cap` / `_go` / `_ids`.
fn tokenPasteCanSynthesize(db: ActiveDefineBody, target_name: []const u8) bool {
    if (!db.has_token_paste) return false;
    const s = db.body;
    var i: usize = 0;
    var in_blk = false;
    while (i < s.len) {
        if (in_blk) {
            if (i + 1 < s.len and s[i] == '*' and s[i + 1] == '/') {
                in_blk = false;
                i += 2;
            } else i += 1;
            continue;
        }
        const c = s[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(s, i);
            continue;
        }
        if (i + 1 < s.len and c == '/' and s[i + 1] == '/') {
            while (i < s.len and s[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < s.len and c == '/' and s[i + 1] == '*') {
            in_blk = true;
            i += 2;
            continue;
        }
        if (c == '#' and i + 1 < s.len and s[i + 1] == '#') {
            // Find LHS token immediately before `##`
            var le: usize = i;
            while (le > 0 and (s[le - 1] == ' ' or s[le - 1] == '\t')) : (le -= 1) {}
            var ls: usize = le;
            while (ls > 0 and isIdentByte(s[ls - 1])) : (ls -= 1) {}
            const lhs = s[ls..le];
            // Find RHS token immediately after `##`
            var rs: usize = i + 2;
            while (rs < s.len and (s[rs] == ' ' or s[rs] == '\t')) : (rs += 1) {}
            var re: usize = rs;
            while (re < s.len and isIdentByte(s[re])) : (re += 1) {}
            const rhs = s[rs..re];
            const lhs_is_param = lhs.len == 0 or isInParamList(db.params, lhs);
            const rhs_is_param = rhs.len == 0 or isInParamList(db.params, rhs);
            if (lhs_is_param and rhs_is_param) return true;
            if (!lhs_is_param and rhs_is_param) {
                if (std.mem.startsWith(u8, target_name, lhs)) return true;
            } else if (lhs_is_param and !rhs_is_param) {
                if (std.mem.endsWith(u8, target_name, rhs)) return true;
            } else {
                if (lhs.len + rhs.len == target_name.len and
                    std.mem.startsWith(u8, target_name, lhs) and
                    std.mem.endsWith(u8, target_name, rhs))
                {
                    return true;
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    return false;
}

/// Returns true iff `slice` contains preprocessor token-pasting `##` outside comments and strings.
fn sliceHasTokenPaste(slice: []const u8) bool {
    var i: usize = 0;
    var in_blk = false;
    while (i < slice.len) {
        if (in_blk) {
            if (i + 1 < slice.len and slice[i] == '*' and slice[i + 1] == '/') {
                in_blk = false;
                i += 2;
            } else i += 1;
            continue;
        }
        const c = slice[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(slice, i);
            continue;
        }
        if (i + 1 < slice.len and c == '/' and slice[i + 1] == '/') {
            while (i < slice.len and slice[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < slice.len and c == '/' and slice[i + 1] == '*') {
            in_blk = true;
            i += 2;
            continue;
        }
        if (c == '#' and i + 1 < slice.len and slice[i + 1] == '#') return true;
        i += 1;
    }
    return false;
}

/// Tracks active function-like `#define` macros whose mutable device casts target macro parameters
/// (e.g. `#define H4_M17_STORE2(Y_PTR_, OFF_, ...) *(device uint*)((Y_PTR_) + (OFF_)) = ...`),
/// so call sites can be attributed precisely against the actual arguments passed while failing
/// closed on unknown targets, arity mismatches, nested unattributed casts, forward-referenced or
/// redefined macros, or table overflow.
const WriteMacroTable = struct {
    const MAX_ENTRIES: usize = 64;
    const MAX_DEFINE_BODIES: usize = 512;
    entries: [MAX_ENTRIES]WriteMacroEntry = @splat(.{}),
    len: usize = 0,
    overflowed: bool = false,
    define_bodies: [MAX_DEFINE_BODIES]ActiveDefineBody = @splat(.{}),
    define_bodies_len: usize = 0,
    define_bodies_overflowed: bool = false,

    fn define(
        self: *WriteMacroTable,
        name: []const u8,
        param_count: u8,
        is_object_macro: bool,
        reqs: MacroCastReqList,
        fixed_mask: u32,
        mutates_param_mask: u32,
        saw_inplace_state: bool,
        saw_inplace_ident: bool,
        uses_output_name: bool,
    ) void {
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.param_count = param_count;
                e.is_object_macro = is_object_macro;
                e.reqs = reqs;
                e.fixed_mask = fixed_mask;
                e.mutates_param_mask = mutates_param_mask;
                e.saw_inplace_state = saw_inplace_state;
                e.saw_inplace_ident = saw_inplace_ident;
                e.uses_output_name = uses_output_name;
                e.active = true;
                return;
            }
        }
        if (self.len < MAX_ENTRIES) {
            self.entries[self.len] = .{
                .name = name,
                .param_count = param_count,
                .is_object_macro = is_object_macro,
                .reqs = reqs,
                .fixed_mask = fixed_mask,
                .mutates_param_mask = mutates_param_mask,
                .saw_inplace_state = saw_inplace_state,
                .saw_inplace_ident = saw_inplace_ident,
                .uses_output_name = uses_output_name,
                .active = true,
            };
            self.len += 1;
        } else {
            self.overflowed = true;
        }
    }

    fn undef(self: *WriteMacroTable, name: []const u8) void {
        for (self.entries[0..self.len]) |*e| {
            if (std.mem.eql(u8, e.name, name)) {
                e.active = false;
                return;
            }
        }
    }

    fn lookup(self: *const WriteMacroTable, name: []const u8) ?WriteMacroEntry {
        for (self.entries[0..self.len]) |e| {
            if (e.active and std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    fn hasConflictingWriteMacroForPaste(self: *const WriteMacroTable, db: ActiveDefineBody) bool {
        if (self.overflowed) return true;
        for (self.entries[0..self.len]) |e| {
            if (e.active and tokenPasteCanSynthesize(db, e.name)) return true;
        }
        return false;
    }

    fn hasConflictingTokenPasteFor(self: *const WriteMacroTable, target_name: []const u8) bool {
        if (self.define_bodies_overflowed) return true;
        for (self.define_bodies[0..self.define_bodies_len]) |db| {
            if (db.active and db.has_token_paste and tokenPasteCanSynthesize(db, target_name)) return true;
        }
        return false;
    }

    fn recordDefineBody(self: *WriteMacroTable, name: []const u8, params: []const u8, body: []const u8, is_uncertain: bool) void {
        // Record bodies containing an identifier or token-pasting `##` (skip pure numeric constants).
        var has_ident = false;
        for (body) |b| {
            if (isIdentStart(b)) {
                has_ident = true;
                break;
            }
        }
        const has_tp = sliceHasTokenPaste(body);
        if (!has_ident and !has_tp) {
            if (!is_uncertain) self.undefDefineBody(name);
            return;
        }
        if (!is_uncertain) {
            // Replace existing active entries for `name` deterministically.
            var replaced = false;
            for (self.define_bodies[0..self.define_bodies_len]) |*db| {
                if (std.mem.eql(u8, db.name, name)) {
                    if (!replaced) {
                        db.params = params;
                        db.body = body;
                        db.has_token_paste = has_tp;
                        db.active = true;
                        replaced = true;
                    } else {
                        db.active = false;
                    }
                }
            }
            if (replaced) return;
        }
        if (self.define_bodies_len < MAX_DEFINE_BODIES) {
            self.define_bodies[self.define_bodies_len] = .{
                .name = name,
                .params = params,
                .body = body,
                .has_token_paste = has_tp,
                .active = true,
            };
            self.define_bodies_len += 1;
        } else {
            self.define_bodies_overflowed = true;
        }
    }

    fn undefDefineBody(self: *WriteMacroTable, name: []const u8) void {
        for (self.define_bodies[0..self.define_bodies_len]) |*db| {
            if (std.mem.eql(u8, db.name, name)) {
                db.active = false;
            }
        }
    }

    fn isReferencedInEarlierDefine(self: *const WriteMacroTable, name: []const u8) bool {
        if (self.define_bodies_overflowed) return true;
        for (self.define_bodies[0..self.define_bodies_len]) |db| {
            if (!db.active) continue;
            if (std.mem.eql(u8, db.name, name)) continue;
            if (containsIdentifier(db.body, name)) return true;
        }
        return false;
    }

    /// Returns true iff `ident` matches an active `#define` body that can hide pointer-difference
    /// rebasing (`- out + x`), comma/ternary/assignment discarding (`, x`, `= x`, `? ...`),
    /// token pasting (`##`), or scalar-op poisoning (`* 0 + x`, `== out`) inside a cast/alias/offset.
    fn isSuspiciousDefineMacro(
        self: *const WriteMacroTable,
        ident: []const u8,
        output_names: []const []const u8,
        aliases: ?*const LocalAliasTable,
        has_matched_out: bool,
        in_offset_after_add_sub: bool,
        depth: usize,
    ) bool {
        if (depth >= 4) return true;
        if (self.define_bodies_overflowed) return has_matched_out;
        var found = false;
        for (self.define_bodies[0..self.define_bodies_len]) |db| {
            if (!db.active or !std.mem.eql(u8, db.name, ident)) continue;
            found = true;
            if (db.has_token_paste) return true;
            const body = db.body;
            var i: usize = 0;
            var pd: usize = 0;
            var bd: usize = 0;
            var prev_is_addr = false;
            var prev_is_value = false;
            while (i < body.len) {
                const c = body[i];
                if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
                    i += 1;
                    continue;
                }
                if (c == '"' or c == '\'') {
                    i = skipQuotedLiteral(body, i);
                    prev_is_addr = false;
                    prev_is_value = true;
                    continue;
                }
                if (i + 1 < body.len and c == '/' and body[i + 1] == '/') {
                    while (i < body.len and body[i] != '\n') : (i += 1) {}
                    continue;
                }
                if (i + 1 < body.len and c == '/' and body[i + 1] == '*') {
                    i += 2;
                    while (i + 1 < body.len and !(body[i] == '*' and body[i + 1] == '/')) : (i += 1) {}
                    if (i + 1 < body.len) i += 2 else break;
                    continue;
                }
                if (c == '(') {
                    pd += 1;
                    prev_is_addr = false;
                    prev_is_value = false;
                    i += 1;
                    continue;
                }
                if (c == ')') {
                    if (pd > 0) pd -= 1;
                    prev_is_addr = false;
                    prev_is_value = true;
                    i += 1;
                    continue;
                }
                if (c == '[') {
                    bd += 1;
                    prev_is_addr = false;
                    prev_is_value = false;
                    i += 1;
                    continue;
                }
                if (c == ']') {
                    if (bd > 0) bd -= 1;
                    prev_is_addr = false;
                    prev_is_value = true;
                    i += 1;
                    continue;
                }
                if (pd == 0 and bd == 0) {
                    if (c == ',' or c == '?') return true;
                    if (isAssignOpAt(body, i, body.len)) return true;
                    if (has_matched_out) {
                        const is_lower_scalar = (c == '<' or c == '>' or c == '|' or c == '^' or
                            (c == '=' and i + 1 < body.len and body[i + 1] == '=') or
                            (c == '!' and i + 1 < body.len and body[i + 1] == '=') or
                            (c == '&' and ((i + 1 < body.len and body[i + 1] == '&') or prev_is_value)));
                        const is_mul_div_mod = (c == '*' or c == '/' or c == '%');
                        if (is_lower_scalar) return true;
                        if (is_mul_div_mod and !in_offset_after_add_sub) return true;
                    }
                }
                if (c == '&' and !(i + 1 < body.len and body[i + 1] == '&')) {
                    prev_is_addr = !prev_is_value;
                    prev_is_value = false;
                    i += 1;
                    continue;
                }
                if (isIdentStart(c)) {
                    const ks = i;
                    while (i < body.len and isIdentByte(body[i])) : (i += 1) {}
                    const tok = body[ks..i];
                    const was_addr = prev_is_addr;
                    prev_is_addr = false;
                    prev_is_value = true;
                    if (bd == 0) {
                        const after_t = skipWsAndComments(body, i, body.len);
                        const is_sub = (after_t < body.len and body[after_t] == '[');
                        if (!is_sub or was_addr) {
                            for (output_names) |out_nm| {
                                if (std.mem.eql(u8, tok, out_nm)) return true;
                            }
                            if (aliases) |atbl| {
                                if (atbl.lookup(tok) != null) return true;
                            }
                        }
                        if (!std.mem.eql(u8, tok, ident)) {
                            if (self.isSuspiciousDefineMacro(tok, output_names, aliases, has_matched_out, in_offset_after_add_sub, depth + 1)) {
                                return true;
                            }
                        }
                    }
                    continue;
                }
                if (c >= '0' and c <= '9') {
                    prev_is_addr = false;
                    prev_is_value = true;
                    while (i < body.len and (isIdentByte(body[i]) or body[i] == '.')) : (i += 1) {}
                    continue;
                }
                prev_is_addr = false;
                prev_is_value = false;
                i += 1;
            }
        }
        return if (found) false else false;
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
    referenced_macro: bool = false,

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
                lhs = if (lhs != null and rhs != null and rhs.? != 0 and !(lhs.? == std.math.minInt(i64) and rhs.? == -1))
                    @divTrunc(lhs.?, rhs.?)
                else
                    null;
            } else if (self.pos < self.s.len and self.s[self.pos] == '%') {
                self.pos += 1;
                const rhs = self.parseUnary();
                lhs = if (lhs != null and rhs != null and rhs.? != 0 and !(lhs.? == std.math.minInt(i64) and rhs.? == -1))
                    @rem(lhs.?, rhs.?)
                else
                    null;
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
            const eff_base: u8 = if (base == 10 and digits.len > 1 and digits[0] == '0') 8 else base;
            return std.fmt.parseInt(i64, digits, eff_base) catch null;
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
                self.referenced_macro = true;
                if (self.macros.lookup(nm)) |e| return if (e.uncertain) null else 1;
                if (self.macros.overflowed or isBuiltinCompilerMacro(nm)) return null;
                return if (self.unknown_is_zero) 0 else null;
            }
            if (std.mem.eql(u8, ident, "true")) return 1;
            if (std.mem.eql(u8, ident, "false")) return 0;
            self.referenced_macro = true;
            if (self.macros.lookup(ident)) |e| return if (e.uncertain) null else e.int_val;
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

fn evalPpExprTracked(expr: []const u8, macros: *const MacroTable, unknown_is_zero: bool) struct { val: ?i64, referenced_macro: bool } {
    var p: PpExprParser = .{ .s = expr, .macros = macros, .unknown_is_zero = unknown_is_zero };
    const v = p.eval();
    return .{ .val = v, .referenced_macro = p.referenced_macro };
}

const PpFrame = struct {
    parent_active: bool = true,
    branch_active: bool = true,
    taken_known: bool = false,
    uncertain: bool = false,
};

const ScanResult = struct {
    mask: u32 = 0,
    saw_inplace_state: bool = false,
    saw_inplace_ident: bool = false,
    saw_output_cast: bool = false,
};

/// Returns true if `slice` contains a plain/compound assignment `=` (not `==`, `!=`, `<=`, `>=`)
/// or an increment/decrement operator (`++` / `--`) outside comments and string literals.
fn sliceHasAssignment(slice: []const u8) bool {
    var i: usize = 0;
    var in_blk = false;
    while (i < slice.len) {
        if (in_blk) {
            if (i + 1 < slice.len and slice[i] == '*' and slice[i + 1] == '/') {
                in_blk = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if (slice[i] == '"' or slice[i] == '\'') {
            i = skipQuotedLiteral(slice, i);
            continue;
        }
        if (i + 1 < slice.len and slice[i] == '/' and slice[i + 1] == '/') {
            while (i < slice.len and slice[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < slice.len and slice[i] == '/' and slice[i + 1] == '*') {
            in_blk = true;
            i += 2;
            continue;
        }
        if (slice[i] == '=') {
            const prev = if (i > 0) slice[i - 1] else 0;
            const next = if (i + 1 < slice.len) slice[i + 1] else 0;
            const is_shift_assign = (prev == '<' or prev == '>') and i >= 2 and slice[i - 2] == prev;
            if (is_shift_assign or (next != '=' and prev != '=' and prev != '!' and prev != '<' and prev != '>')) {
                return true;
            }
        }
        if (i + 1 < slice.len and ((slice[i] == '+' and slice[i + 1] == '+') or (slice[i] == '-' and slice[i + 1] == '-'))) {
            return true;
        }
        i += 1;
    }
    return false;
}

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

fn skipWsAndComments(s: []const u8, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit) {
        const c = s[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            i += 1;
        } else if (i + 1 < limit and c == '/' and s[i + 1] == '/') {
            while (i < limit and s[i] != '\n') : (i += 1) {}
        } else if (i + 1 < limit and c == '/' and s[i + 1] == '*') {
            i += 2;
            while (i + 1 < limit and !(s[i] == '*' and s[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < limit) i += 2 else i = limit;
        } else {
            break;
        }
    }
    return i;
}

fn skipInlineWsAndBlockComments(s: []const u8, start: usize) usize {
    var i = start;
    while (i < s.len) {
        const c = s[i];
        if (c == ' ' or c == '\t') {
            i += 1;
        } else if (c == '\\') {
            var k = i + 1;
            if (k < s.len and s[k] == '\r') k += 1;
            if (k < s.len and s[k] == '\n') {
                i = k + 1;
            } else {
                break;
            }
        } else if (i + 1 < s.len and c == '/' and s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.len and !(s[i] == '*' and s[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < s.len) i += 2 else i = s.len;
        } else {
            break;
        }
    }
    return i;
}

fn findMatchingCloseParen(s: []const u8, open_pos: usize, max_span: usize) ?usize {
    const lim = @min(s.len, open_pos + max_span);
    var i = open_pos + 1;
    var depth: usize = 1;
    while (i < lim) {
        const c = s[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(s[0..lim], i);
            continue;
        }
        if (i + 1 < lim and c == '/' and s[i + 1] == '/') {
            while (i < lim and s[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < lim and c == '/' and s[i + 1] == '*') {
            i += 2;
            while (i + 1 < lim and !(s[i] == '*' and s[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < lim) i += 2 else return null;
            continue;
        }
        if (c == ';' or c == '{' or c == '}') return null;
        if (c == '(') {
            depth += 1;
        } else if (c == ')') {
            depth -= 1;
            if (depth == 0) return i;
        }
        i += 1;
    }
    return null;
}

fn findMatchingCloseAngle(s: []const u8, open_pos: usize, max_span: usize) ?usize {
    const lim = @min(s.len, open_pos + max_span);
    var i = open_pos + 1;
    var depth: usize = 1;
    var p_depth: usize = 0;
    while (i < lim) {
        const c = s[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(s[0..lim], i);
            continue;
        }
        if (i + 1 < lim and c == '/' and s[i + 1] == '/') {
            while (i < lim and s[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < lim and c == '/' and s[i + 1] == '*') {
            i += 2;
            while (i + 1 < lim and !(s[i] == '*' and s[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < lim) i += 2 else return null;
            continue;
        }
        if (c == ';' or c == '{' or c == '}') return null;
        if (c == '(') {
            p_depth += 1;
        } else if (c == ')') {
            if (p_depth == 0) return null;
            p_depth -= 1;
        } else if (p_depth == 0) {
            if (c == '<') {
                depth += 1;
            } else if (c == '>') {
                depth -= 1;
                if (depth == 0) return i;
            }
        }
        i += 1;
    }
    return null;
}

const CastKind = enum {
    not_device_cast,
    readonly,
    mutable,
};

fn isCvOrRestrictQual(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "const") or
        std.mem.eql(u8, tok, "volatile") or
        std.mem.eql(u8, tok, "restrict") or
        std.mem.eql(u8, tok, "__restrict") or
        std.mem.eql(u8, tok, "__restrict__");
}

/// Classify the type inside a C-style cast `(<inner>)` or `reinterpret_cast<<inner>>`:
/// - Handles `device` in any qualifier position (`device float*`, `float device*`, `volatile device float*`).
/// - Handles comments, nested `(...)` (e.g. `decltype(x)`), nested `<...>` templates, and `&` references.
/// - Only treats `const` appearing BEFORE the rightmost `*`/`&` as a read-only pointee, so top-level
///   `const` pointers (`device float* const`) are strictly classified as `.mutable`.
/// - Rejects function parameter declarations like `(device float* ptr)` by requiring only cv/restrict
///   qualifiers after the rightmost `*`/`&` and zero top-level commas.
fn classifyDeviceCastType(inner: []const u8) CastKind {
    var i: usize = 0;
    var paren_depth: usize = 0;
    var angle_depth: usize = 0;
    var has_device = false;
    var saw_const_before_first_ptr = false;
    var has_const_before_ptr = false;
    var last_ptr_seen = false;
    var only_quals_after_ptr = true;

    while (i < inner.len) {
        const c = inner[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(inner, i);
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '/') {
            while (i < inner.len and inner[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '*') {
            i += 2;
            while (i + 1 < inner.len and !(inner[i] == '*' and inner[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < inner.len) i += 2 else return .not_device_cast;
            continue;
        }
        if (c == ';' or c == '{' or c == '}') return .not_device_cast;
        if (c == '(') {
            // Abstract parenthesized pointer/reference/array declarator: `(device float (*))`,
            // `(device float ((*)))`, `(device float (*)[4])`, `(device float (* const)[4])`,
            // `(device float (&)[4])`, `(const device float (*&))`.
            if (paren_depth == 0 and angle_depth == 0) {
                if (findMatchingCloseParen(inner, i, 256)) |close_p| {
                    var gi: usize = i + 1;
                    var grp_has_ptr = false;
                    var grp_only_ptr_quals = true;
                    var grp_const_before_ptr = saw_const_before_first_ptr;
                    var grp_cur_const = false;
                    while (gi < close_p) {
                        const gc = inner[gi];
                        if (gc == ' ' or gc == '\t' or gc == '\r' or gc == '\n' or gc == '\\' or gc == '(' or gc == ')') {
                            gi += 1;
                            continue;
                        }
                        if (gi + 1 < close_p and gc == '/' and inner[gi + 1] == '/') {
                            while (gi < close_p and inner[gi] != '\n') : (gi += 1) {}
                            continue;
                        }
                        if (gi + 1 < close_p and gc == '/' and inner[gi + 1] == '*') {
                            gi += 2;
                            while (gi + 1 < close_p and !(inner[gi] == '*' and inner[gi + 1] == '/')) : (gi += 1) {}
                            if (gi + 1 < close_p) gi += 2 else {
                                grp_only_ptr_quals = false;
                                break;
                            }
                            continue;
                        }
                        if (gc == '*' or gc == '&') {
                            if (!grp_has_ptr) {
                                grp_const_before_ptr = grp_const_before_ptr or grp_cur_const;
                                grp_has_ptr = true;
                            } else {
                                grp_const_before_ptr = grp_const_before_ptr and grp_cur_const;
                            }
                            grp_cur_const = false;
                            gi += 1;
                            continue;
                        }
                        if (isIdentStart(gc)) {
                            const gks = gi;
                            while (gi < close_p and isIdentByte(inner[gi])) : (gi += 1) {}
                            const gtok = inner[gks..gi];
                            if (std.mem.eql(u8, gtok, "const")) {
                                grp_cur_const = true;
                            } else if (isCvOrRestrictQual(gtok)) {
                                // ok
                            } else {
                                grp_only_ptr_quals = false;
                                break;
                            }
                            continue;
                        }
                        grp_only_ptr_quals = false;
                        break;
                    }
                    if (grp_has_ptr and grp_only_ptr_quals) {
                        var after_grp = skipWsAndComments(inner, close_p + 1, inner.len);
                        var dims_ok = true;
                        while (after_grp < inner.len and inner[after_grp] == '[') {
                            var bd: usize = 1;
                            after_grp += 1;
                            while (after_grp < inner.len and bd > 0) {
                                const bc = inner[after_grp];
                                if (bc == '"' or bc == '\'') {
                                    after_grp = skipQuotedLiteral(inner, after_grp);
                                    continue;
                                }
                                if (bc == '[') bd += 1 else if (bc == ']') bd -= 1;
                                after_grp += 1;
                            }
                            if (bd != 0) {
                                dims_ok = false;
                                break;
                            }
                            after_grp = skipWsAndComments(inner, after_grp, inner.len);
                        }
                        if (dims_ok) {
                            if (!last_ptr_seen) {
                                has_const_before_ptr = grp_const_before_ptr;
                                last_ptr_seen = true;
                            } else {
                                has_const_before_ptr = has_const_before_ptr and grp_const_before_ptr;
                            }
                            saw_const_before_first_ptr = false;
                            only_quals_after_ptr = true;
                            i = after_grp;
                            continue;
                        }
                    }
                }
            }
            paren_depth += 1;
            i += 1;
            continue;
        }
        if (c == ')') {
            if (paren_depth == 0) return .not_device_cast;
            paren_depth -= 1;
            i += 1;
            continue;
        }
        if (paren_depth == 0) {
            if (c == '<') {
                angle_depth += 1;
                i += 1;
                continue;
            }
            if (c == '>') {
                if (angle_depth > 0) angle_depth -= 1;
                i += 1;
                continue;
            }
            if (angle_depth == 0) {
                if (c == ',') return .not_device_cast;
                if (c == '*' or c == '&') {
                    if (!last_ptr_seen) {
                        has_const_before_ptr = saw_const_before_first_ptr;
                        last_ptr_seen = true;
                    } else {
                        // Multiple indirection (e.g. `const device float* device*`): every pointer
                        // level must be const-qualified before its `*` to be `.readonly`.
                        has_const_before_ptr = has_const_before_ptr and saw_const_before_first_ptr;
                    }
                    saw_const_before_first_ptr = false;
                    only_quals_after_ptr = true;
                    i += 1;
                    continue;
                }
                if (isIdentStart(c)) {
                    const ks = i;
                    while (i < inner.len and isIdentByte(inner[i])) : (i += 1) {}
                    const tok = inner[ks..i];
                    if (std.mem.eql(u8, tok, "device")) {
                        has_device = true;
                        if (last_ptr_seen) only_quals_after_ptr = false;
                    } else if (std.mem.eql(u8, tok, "const")) {
                        saw_const_before_first_ptr = true;
                    } else if (isCvOrRestrictQual(tok)) {
                        // Valid cv/restrict qualifier before or after `*`/`&`.
                    } else if (last_ptr_seen) {
                        // Trailing non-qualifier identifier (e.g. parameter name in `(device float* dst)`).
                        only_quals_after_ptr = false;
                    }
                    continue;
                }
                if (c != ' ' and c != '\t' and c != '\r' and c != '\n' and c != '\\' and c != ':') {
                    if (last_ptr_seen) only_quals_after_ptr = false;
                }
            }
        }
        i += 1;
    }

    if (paren_depth != 0 or angle_depth != 0) return .not_device_cast;
    if (!has_device or !last_ptr_seen or !only_quals_after_ptr) return .not_device_cast;
    return if (has_const_before_ptr) .readonly else .mutable;
}

/// Extract the first template argument from `inner` (between `<` and `>`) and check whether
/// it contains top-level `device` / `const` identifiers outside comments.
fn firstTemplateArgDeviceInfo(inner: []const u8) struct { has_device: bool, has_const: bool } {
    var i: usize = 0;
    var p_depth: usize = 0;
    var a_depth: usize = 0;
    var has_device = false;
    var has_const = false;
    while (i < inner.len) {
        const c = inner[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(inner, i);
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '/') {
            while (i < inner.len and inner[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '*') {
            i += 2;
            while (i + 1 < inner.len and !(inner[i] == '*' and inner[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < inner.len) i += 2 else break;
            continue;
        }
        if (c == '(') {
            p_depth += 1;
            i += 1;
            continue;
        }
        if (c == ')') {
            if (p_depth > 0) p_depth -= 1;
            i += 1;
            continue;
        }
        if (p_depth == 0) {
            if (c == '<') {
                a_depth += 1;
                i += 1;
                continue;
            }
            if (c == '>') {
                if (a_depth > 0) a_depth -= 1;
                i += 1;
                continue;
            }
            if (a_depth == 0) {
                if (c == ',') break;
                if (isIdentStart(c)) {
                    const ks = i;
                    while (i < inner.len and isIdentByte(inner[i])) : (i += 1) {}
                    const tok = inner[ks..i];
                    if (std.mem.eql(u8, tok, "device")) has_device = true;
                    if (std.mem.eql(u8, tok, "const")) has_const = true;
                    continue;
                }
            }
        }
        i += 1;
    }
    return .{ .has_device = has_device, .has_const = has_const };
}

const LocalPtrAlias = struct {
    name: []const u8 = "",
    in_mask: u32 = 0,
    is_output_only: bool = false,
};

const LocalAliasTable = struct {
    items: [256]LocalPtrAlias = @splat(.{}),
    len: usize = 0,

    fn lookup(self: *const LocalAliasTable, ident: []const u8) ?LocalPtrAlias {
        var i: usize = self.len;
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.items[i].name, ident)) return self.items[i];
        }
        return null;
    }

    fn record(self: *LocalAliasTable, name: []const u8, in_mask: u32, is_output_only: bool) void {
        if (name.len == 0) return;
        for (self.items[0..self.len]) |*ent| {
            if (std.mem.eql(u8, ent.name, name)) {
                // Always union across reassignments and uncertain `#if`/`#else` branches
                // so a later output-only branch never erases an input-pointer alias.
                ent.in_mask |= in_mask;
                ent.is_output_only = ent.is_output_only and is_output_only and (ent.in_mask == 0);
                return;
            }
        }
        if (self.len < self.items.len) {
            self.items[self.len] = .{ .name = name, .in_mask = in_mask, .is_output_only = is_output_only };
            self.len += 1;
        }
    }

    fn recordUnknown(self: *LocalAliasTable, name: []const u8) void {
        if (name.len == 0) return;
        for (self.items[0..self.len]) |*ent| {
            if (std.mem.eql(u8, ent.name, name)) {
                ent.in_mask = 0xFFFF_FFFF;
                ent.is_output_only = false;
                return;
            }
        }
    }
};

fn isNonTypeKeyword(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "return") or std.mem.eql(u8, tok, "if") or
        std.mem.eql(u8, tok, "while") or std.mem.eql(u8, tok, "for") or
        std.mem.eql(u8, tok, "else") or std.mem.eql(u8, tok, "case") or
        std.mem.eql(u8, tok, "do") or std.mem.eql(u8, tok, "co_return") or
        std.mem.eql(u8, tok, "co_yield") or std.mem.eql(u8, tok, "co_await") or
        std.mem.eql(u8, tok, "throw") or std.mem.eql(u8, tok, "delete") or
        std.mem.eql(u8, tok, "new") or std.mem.eql(u8, tok, "and") or
        std.mem.eql(u8, tok, "or") or std.mem.eql(u8, tok, "not") or
        std.mem.eql(u8, tok, "bitand") or std.mem.eql(u8, tok, "bitor") or
        std.mem.eql(u8, tok, "xor") or std.mem.eql(u8, tok, "compl") or
        std.mem.eql(u8, tok, "not_eq") or std.mem.eql(u8, tok, "and_eq") or
        std.mem.eql(u8, tok, "or_eq") or std.mem.eql(u8, tok, "xor_eq") or
        std.mem.eql(u8, tok, "sizeof") or std.mem.eql(u8, tok, "alignof") or
        std.mem.eql(u8, tok, "noexcept") or std.mem.eql(u8, tok, "requires");
}

fn isOnlyWsCommentsAndOpenParens(src: []const u8, start: usize, end: usize) bool {
    var mid = start;
    while (mid < end) {
        mid = skipWsAndComments(src, mid, end);
        if (mid >= end) break;
        if (src[mid] == '(') {
            mid += 1;
        } else {
            return false;
        }
    }
    return true;
}

/// Returns true iff `inner` (between `<` and `>`) contains a top-level single `&` reference declarator.
fn hasTopLevelRefAmp(inner: []const u8) bool {
    var i: usize = 0;
    var pd: usize = 0;
    var ad: usize = 0;
    while (i < inner.len) {
        const c = inner[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(inner, i);
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '/') {
            while (i < inner.len and inner[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '*') {
            i += 2;
            while (i + 1 < inner.len and !(inner[i] == '*' and inner[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < inner.len) i += 2 else break;
            continue;
        }
        if (c == '(') pd += 1 else if (c == ')' and pd > 0) pd -= 1 else if (c == '<') ad += 1 else if (c == '>' and ad > 0) ad -= 1 else if (pd == 0 and ad == 0 and c == '&') {
            if (i + 1 < inner.len and inner[i + 1] == '&') {
                // Rvalue reference `T&&` is still a reference cast.
                return true;
            }
            return true;
        }
        i += 1;
    }
    return false;
}

/// Returns true iff `src[pos..end]` begins with a plain or compound assignment operator
/// (`=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`, excluding `==`, `!=`, `<=`, `>=`).
fn isAssignOpAt(src: []const u8, pos: usize, end: usize) bool {
    if (pos >= end) return false;
    const c = src[pos];
    if (c == '=') {
        if (pos + 1 < end and src[pos + 1] == '=') return false;
        if (pos > 0) {
            const p = src[pos - 1];
            if (p == '=' or p == '!' or p == '<' or p == '>') return false;
        }
        return true;
    }
    if (pos + 1 < end and src[pos + 1] == '=') {
        return c == '+' or c == '-' or c == '*' or c == '/' or c == '%' or c == '&' or c == '|' or c == '^';
    }
    if (pos + 2 < end and src[pos + 2] == '=') {
        return (c == '<' and src[pos + 1] == '<') or (c == '>' and src[pos + 1] == '>');
    }
    return false;
}

/// Returns true iff `src[pos..end]` begins with a scalar-producing binary operator
/// (`==`, `!=`, `<`, `>`, `<=`, `>=`, `&&`, `||`, `&`, `|`, `^`, `*`, `/`, `%`).
fn isScalarBinaryOpAt(src: []const u8, pos: usize, end: usize) bool {
    if (pos >= end) return false;
    const c = src[pos];
    return switch (c) {
        '<', '>', '&', '|', '^', '*', '/', '%' => true,
        '=' => (pos + 1 < end and src[pos + 1] == '='),
        '!' => (pos + 1 < end and src[pos + 1] == '='),
        else => false,
    };
}

fn skipTernaryFalseBranchToCloseParen(src: []const u8, colon_pos: usize) ?usize {
    var k = colon_pos + 1;
    var pd: usize = 0;
    while (k < src.len) {
        const c = src[k];
        if (c == '"' or c == '\'') {
            k = skipQuotedLiteral(src, k);
            continue;
        }
        if (k + 1 < src.len and c == '/' and src[k + 1] == '/') {
            while (k < src.len and src[k] != '\n') : (k += 1) {}
            continue;
        }
        if (k + 1 < src.len and c == '/' and src[k + 1] == '*') {
            k += 2;
            while (k + 1 < src.len and !(src[k] == '*' and src[k + 1] == '/')) : (k += 1) {}
            if (k + 1 < src.len) k += 2 else return null;
            continue;
        }
        if (c == '(') {
            pd += 1;
            k += 1;
            continue;
        }
        if (c == ')') {
            if (pd == 0) return k;
            pd -= 1;
            k += 1;
            continue;
        }
        if (c == ';' and pd == 0) return null;
        k += 1;
    }
    return null;
}

/// Returns true iff `src[start..end]` (the remainder of an additive/subtractive offset expression
/// after a matched output pointer base) contains any unsubscripted (or `&out[0]` address-taken)
/// `output_names` or `aliases` identifier, or `##` — catching pointer-difference re-basing like
/// `((device float*)out + (x - out))[0] = 1.0f`, `((device float*)out - out + x)[0] = 1.0f`,
/// `((device float*)out + (x - &out[0]))[0] = 1.0f`, and `p += (x - out);`.
fn hasSuspiciousPointerOffset(
    src: []const u8,
    start: usize,
    end: usize,
    output_names: []const []const u8,
    aliases: ?*const LocalAliasTable,
    write_macros: ?*const WriteMacroTable,
) bool {
    var k = start;
    var pd: usize = 0;
    var bd: usize = 0;
    var brace_depth: usize = 0;
    var prev_is_addr = false;
    var prev_is_value = false;
    var addr_paren_mask: u64 = 0;
    var cast_paren_mask: u64 = 0;
    while (k < end) {
        const c = src[k];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            k += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            k = skipQuotedLiteral(src[0..end], k);
            prev_is_addr = false;
            prev_is_value = true;
            continue;
        }
        if (k + 1 < end and c == '/' and src[k + 1] == '/') {
            while (k < end and src[k] != '\n') : (k += 1) {}
            continue;
        }
        if (k + 1 < end and c == '/' and src[k + 1] == '*') {
            k += 2;
            while (k + 1 < end and !(src[k] == '*' and src[k + 1] == '/')) : (k += 1) {}
            if (k + 1 < end) k += 2 else break;
            continue;
        }
        if (c == '{') {
            brace_depth += 1;
            prev_is_addr = false;
            prev_is_value = false;
            k += 1;
            continue;
        }
        if (c == '}') {
            if (brace_depth > 0) {
                brace_depth -= 1;
                prev_is_addr = false;
                prev_is_value = true;
                k += 1;
                continue;
            }
            if (pd == 0 and bd == 0) break;
            prev_is_addr = false;
            prev_is_value = true;
            k += 1;
            continue;
        }
        if (c == '(') {
            if (pd < 64) {
                const bit = @as(u64, 1) << @as(u6, @intCast(pd));
                if (prev_is_addr) addr_paren_mask |= bit else addr_paren_mask &= ~bit;
                const is_dev_cast = blk_dc: {
                    if (findMatchingCloseParen(src[0..end], k, 512)) |cp| {
                        const inner = src[k + 1 .. cp];
                        if (classifyDeviceCastType(inner) != .not_device_cast or isRefCastParen(inner)) break :blk_dc true;
                    }
                    break :blk_dc false;
                };
                if (is_dev_cast) cast_paren_mask |= bit else cast_paren_mask &= ~bit;
            }
            pd += 1;
            prev_is_addr = false;
            prev_is_value = false;
            k += 1;
            continue;
        }
        if (c == ')') {
            if (pd == 0) break;
            pd -= 1;
            var was_cast = false;
            var was_addr_p = false;
            if (pd < 64) {
                const bit = @as(u64, 1) << @as(u6, @intCast(pd));
                was_cast = (cast_paren_mask & bit) != 0;
                was_addr_p = (addr_paren_mask & bit) != 0;
                addr_paren_mask &= ~bit;
                cast_paren_mask &= ~bit;
            }
            prev_is_addr = was_cast and was_addr_p;
            prev_is_value = !was_cast;
            k += 1;
            continue;
        }
        if (c == '[') {
            bd += 1;
            prev_is_addr = false;
            prev_is_value = false;
            k += 1;
            continue;
        }
        if (c == ']') {
            if (bd == 0) break;
            bd -= 1;
            prev_is_addr = false;
            prev_is_value = true;
            k += 1;
            continue;
        }
        if (pd == 0 and bd == 0 and brace_depth == 0) {
            if (c == ';' or c == '=' or c == ',') break;
        }
        if (c == '#' and k + 1 < end and src[k + 1] == '#') return true;
        if (c == '&' and !(k + 1 < end and src[k + 1] == '&')) {
            prev_is_addr = !prev_is_value;
            prev_is_value = false;
            k += 1;
            continue;
        }
        if ((c == '+' and k + 1 < end and src[k + 1] == '+') or
            (c == '-' and k + 1 < end and src[k + 1] == '-'))
        {
            prev_is_addr = false;
            k += 2;
            continue;
        }
        if (c == '.' or (c == '-' and k + 1 < end and src[k + 1] == '>')) {
            k += if (c == '.') @as(usize, 1) else @as(usize, 2);
            k = skipWsAndComments(src, k, end);
            while (k < end and isIdentByte(src[k])) : (k += 1) {}
            prev_is_addr = false;
            prev_is_value = true;
            continue;
        }
        if (isIdentStart(c)) {
            const ks = k;
            while (k < end and isIdentByte(src[k])) : (k += 1) {}
            const tok = src[ks..k];
            const was_addr = prev_is_addr or (addr_paren_mask != 0);
            if (std.mem.eql(u8, tok, "static_cast") or std.mem.eql(u8, tok, "reinterpret_cast") or std.mem.eql(u8, tok, "const_cast")) {
                const ang = skipWsAndComments(src, k, end);
                if (ang < end and src[ang] == '<') {
                    if (findMatchingCloseAngle(src, ang, 256)) |ae| {
                        if (ae < end) k = ae + 1;
                    }
                }
                // Preserve unary `&` across C++ reference casts like `&static_cast<const device float&>(out[0])`.
                prev_is_addr = was_addr;
                prev_is_value = false;
                continue;
            }
            prev_is_addr = false;
            prev_is_value = true;
            if (bd == 0) {
                const after_t = skipWsAndComments(src, k, end);
                const is_sub = (after_t < end and src[after_t] == '[');
                if (!is_sub or was_addr) {
                    for (output_names) |out_nm| {
                        if (std.mem.eql(u8, tok, out_nm)) return true;
                    }
                    if (aliases) |atbl| {
                        if (atbl.lookup(tok) != null) return true;
                    }
                    if (write_macros) |wmt| {
                        if (wmt.isSuspiciousDefineMacro(tok, output_names, aliases, true, true, 0)) return true;
                    }
                }
            }
            continue;
        }
        if (c >= '0' and c <= '9') {
            prev_is_addr = false;
            prev_is_value = true;
            while (k < end and (isIdentByte(src[k]) or src[k] == '.')) : (k += 1) {}
            continue;
        }
        prev_is_addr = false;
        prev_is_value = false;
        k += 1;
    }
    return false;
}

/// Returns true iff `prefix` (before a tracked alias name `dp` in `<prefix> dp = ...;`) is strictly
/// a dereference write (`*dp = ...;`, `*(device uint4*)dp = ...;`, `if (cond) *(device uint4*)dp = ...;`)
/// and NOT a pointer reassignment or comma expression (`*other, dp = x;`).
fn isPureDerefPrefix(prefix: []const u8) bool {
    var i: usize = 0;
    // Skip optional leading `if/while/for (...)` or `else` control headers.
    while (i < prefix.len) {
        i = skipWsAndComments(prefix, i, prefix.len);
        if (i >= prefix.len) return false;
        if (isIdentStart(prefix[i])) {
            const ks = i;
            while (i < prefix.len and isIdentByte(prefix[i])) : (i += 1) {}
            const kw = prefix[ks..i];
            if (std.mem.eql(u8, kw, "else")) continue;
            if (std.mem.eql(u8, kw, "if") or std.mem.eql(u8, kw, "while") or std.mem.eql(u8, kw, "for")) {
                const lp = skipWsAndComments(prefix, i, prefix.len);
                if (lp >= prefix.len or prefix[lp] != '(') return false;
                const rp = findMatchingCloseParen(prefix, lp, 512) orelse return false;
                i = rp + 1;
                continue;
            }
            return false;
        }
        break;
    }
    var saw_star = false;
    while (i < prefix.len) {
        i = skipWsAndComments(prefix, i, prefix.len);
        if (i >= prefix.len) break;
        if (prefix[i] == '*') {
            saw_star = true;
            i += 1;
            continue;
        }
        if (prefix[i] == '(') {
            const cp = findMatchingCloseParen(prefix, i, 512) orelse return false;
            if (classifyDeviceCastType(prefix[i + 1 .. cp]) == .not_device_cast) return false;
            i = cp + 1;
            continue;
        }
        return false;
    }
    return saw_star;
}

/// Returns true iff `inner` (between `(` and `)`) is a C-style reference cast `(T&)` / `(T&&)`
/// (ends with `&` after optional cv/restrict qualifiers, with no top-level expression operators).
fn isRefCastParen(inner: []const u8) bool {
    var i: usize = 0;
    var pd: usize = 0;
    var ad: usize = 0;
    var last_is_amp = false;
    var saw_any_type_tok = false;
    while (i < inner.len) {
        const c = inner[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            i += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(inner, i);
            last_is_amp = false;
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '/') {
            while (i < inner.len and inner[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < inner.len and c == '/' and inner[i + 1] == '*') {
            i += 2;
            while (i + 1 < inner.len and !(inner[i] == '*' and inner[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < inner.len) i += 2 else return false;
            continue;
        }
        if (c == '(') {
            // Abstract parenthesized reference declarator: `(const device float* (&))`,
            // `(const device float (*&))`, `(const device float* ((&)))`, `(const device float* (/*c*/ &))`.
            if (pd == 0 and ad == 0 and saw_any_type_tok) {
                if (findMatchingCloseParen(inner, i, 256)) |cp| {
                    var gi: usize = i + 1;
                    var grp_last_amp = false;
                    var grp_ok = true;
                    while (gi < cp) {
                        const gc = inner[gi];
                        if (gc == ' ' or gc == '\t' or gc == '\r' or gc == '\n' or gc == '\\' or gc == '(' or gc == ')') {
                            gi += 1;
                            continue;
                        }
                        if (gi + 1 < cp and gc == '/' and inner[gi + 1] == '/') {
                            while (gi < cp and inner[gi] != '\n') : (gi += 1) {}
                            continue;
                        }
                        if (gi + 1 < cp and gc == '/' and inner[gi + 1] == '*') {
                            gi += 2;
                            while (gi + 1 < cp and !(inner[gi] == '*' and inner[gi + 1] == '/')) : (gi += 1) {}
                            if (gi + 1 < cp) gi += 2 else {
                                grp_ok = false;
                                break;
                            }
                            continue;
                        }
                        if (gc == '&') {
                            grp_last_amp = true;
                            gi += 1;
                            continue;
                        }
                        if (gc == '*') {
                            grp_last_amp = false;
                            gi += 1;
                            continue;
                        }
                        if (isIdentStart(gc)) {
                            const gks = gi;
                            while (gi < cp and isIdentByte(inner[gi])) : (gi += 1) {}
                            if (!isCvOrRestrictQual(inner[gks..gi])) {
                                grp_ok = false;
                                break;
                            }
                            continue;
                        }
                        grp_ok = false;
                        break;
                    }
                    if (grp_last_amp and grp_ok) {
                        var after_grp = skipWsAndComments(inner, cp + 1, inner.len);
                        var dims_ok = true;
                        while (after_grp < inner.len and inner[after_grp] == '[') {
                            var bd: usize = 1;
                            after_grp += 1;
                            while (after_grp < inner.len and bd > 0) {
                                const bc = inner[after_grp];
                                if (bc == '"' or bc == '\'') {
                                    after_grp = skipQuotedLiteral(inner, after_grp);
                                    continue;
                                }
                                if (bc == '[') bd += 1 else if (bc == ']') bd -= 1;
                                after_grp += 1;
                            }
                            if (bd != 0) {
                                dims_ok = false;
                                break;
                            }
                            after_grp = skipWsAndComments(inner, after_grp, inner.len);
                        }
                        if (dims_ok) {
                            last_is_amp = true;
                            i = after_grp;
                            continue;
                        }
                    }
                }
            }
            pd += 1;
            i += 1;
            continue;
        }
        if (c == ')') {
            if (pd == 0) return false;
            pd -= 1;
            i += 1;
            continue;
        }
        if (pd == 0) {
            if (c == '<') {
                ad += 1;
                i += 1;
                continue;
            }
            if (c == '>') {
                if (ad == 0) return false;
                ad -= 1;
                i += 1;
                continue;
            }
            if (ad == 0) {
                if (c == ';' or c == '{' or c == '}' or c == ',' or c == '=' or c == '?' or c == '+' or c == '-' or c == '|' or c == '!' or c == '^' or c == '/' or c == '%') {
                    return false;
                }
                if (c == '&') {
                    if (!saw_any_type_tok) return false;
                    last_is_amp = true;
                    i += if (i + 1 < inner.len and inner[i + 1] == '&') @as(usize, 2) else @as(usize, 1);
                    continue;
                }
                if (c == '*' or c == ':') {
                    last_is_amp = false;
                    i += 1;
                    continue;
                }
                if (isIdentStart(c)) {
                    const ks = i;
                    while (i < inner.len and isIdentByte(inner[i])) : (i += 1) {}
                    const tok = inner[ks..i];
                    if (isCvOrRestrictQual(tok)) {
                        // trailing cv/restrict after `&` keeps last_is_amp
                    } else {
                        saw_any_type_tok = true;
                        last_is_amp = false;
                    }
                    continue;
                }
                return false;
            }
        }
        i += 1;
    }
    return pd == 0 and ad == 0 and saw_any_type_tok and last_is_amp;
}

/// Computes a bitmask of macro parameters in `macro_params` that are directly reassigned,
/// incremented/decremented, address-taken (`&P`), bound by reference (`auto& r = P` / `auto& r{P}`),
/// assigned via ternary LHS (`(cond ? P : Q) = x`), or passed bare to a call inside `body`.
fn computeMacroMutatedParams(body: []const u8, macro_params: []const u8) u32 {
    if (macro_params.len == 0 or body.len == 0) return 0;
    var mask: u32 = 0;
    var i: usize = 0;
    var prev_prefix_mut = false; // `++`, `--`, unary `&`, or C-style ref cast `(T&)`
    var prev_is_star = false;
    var prev_call_head = false;
    var prev_is_value = false;
    var prev_brace_init_head = false;
    var prev_ref_lhs_tok = false;
    var seen_ref_amp = false;
    var in_ref_init = false;
    var arg_start = false;
    var pdepth: usize = 0;
    var brace_depth: usize = 0;
    var call_mask: u64 = 0;
    var group_mask: u64 = 0;
    var cast_mask: u64 = 0;
    var deref_mask: u64 = 0;
    var addr_paren_mask: u64 = 0;
    var ref_cast_mask: u64 = 0;
    var brace_init_mask: u64 = 0;
    while (i < body.len) {
        const c = body[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            i += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(body, i);
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = false;
            arg_start = false;
            continue;
        }
        if (i + 1 < body.len and c == '/' and body[i + 1] == '/') {
            while (i < body.len and body[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < body.len and c == '/' and body[i + 1] == '*') {
            i += 2;
            while (i + 1 < body.len and !(body[i] == '*' and body[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < body.len) i += 2 else break;
            continue;
        }
        if (c == '(') {
            if (prev_is_star and !prev_call_head) {
                // Preserve leading `*` across immediate C-style device pointer cast `*(device T*)(P) = ...`.
                if (findMatchingCloseParen(body, i, 512)) |cp| {
                    if (classifyDeviceCastType(body[i + 1 .. cp]) != .not_device_cast) {
                        prev_call_head = false;
                        prev_is_value = false;
                        prev_brace_init_head = false;
                        arg_start = false;
                        i = cp + 1;
                        continue;
                    }
                }
            }
            if (pdepth < 64) {
                const bit = @as(u64, 1) << @as(u6, @intCast(pdepth));
                const is_cast_p = blk_cp: {
                    if (prev_call_head) break :blk_cp false;
                    if (findMatchingCloseParen(body, i, 512)) |cp| {
                        if (classifyDeviceCastType(body[i + 1 .. cp]) != .not_device_cast) break :blk_cp true;
                    }
                    break :blk_cp false;
                };
                const is_ref_cast_p = blk_rcp: {
                    if (prev_call_head) break :blk_rcp false;
                    if (findMatchingCloseParen(body, i, 512)) |cp| {
                        if (isRefCastParen(body[i + 1 .. cp])) break :blk_rcp true;
                    }
                    break :blk_rcp false;
                };
                if (prev_call_head) call_mask |= bit else call_mask &= ~bit;
                if (!prev_call_head and arg_start) group_mask |= bit else group_mask &= ~bit;
                if (is_cast_p) cast_mask |= bit else cast_mask &= ~bit;
                if (prev_is_star and !prev_call_head) deref_mask |= bit else deref_mask &= ~bit;
                if (prev_prefix_mut and !prev_call_head) addr_paren_mask |= bit else addr_paren_mask &= ~bit;
                if (is_ref_cast_p) ref_cast_mask |= bit else ref_cast_mask &= ~bit;
            }
            pdepth += 1;
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_brace_init_head = false;
            arg_start = true;
            i += 1;
            continue;
        }
        if (c == ')') {
            var was_cast_p = false;
            var was_ref_cast_p = false;
            if (pdepth > 0) {
                pdepth -= 1;
                if (pdepth < 64) {
                    const bit = @as(u64, 1) << @as(u6, @intCast(pdepth));
                    was_cast_p = (cast_mask & bit) != 0;
                    was_ref_cast_p = (ref_cast_mask & bit) != 0;
                    call_mask &= ~bit;
                    group_mask &= ~bit;
                    cast_mask &= ~bit;
                    deref_mask &= ~bit;
                    addr_paren_mask &= ~bit;
                    ref_cast_mask &= ~bit;
                }
            }
            const after_rp = skipWsAndComments(body, i + 1, body.len);
            if (!(after_rp < body.len and (body[after_rp] == '=' or body[after_rp] == ')'))) {
                seen_ref_amp = false;
                in_ref_init = false;
            }
            prev_prefix_mut = was_ref_cast_p;
            prev_is_star = false;
            prev_call_head = !was_cast_p and !was_ref_cast_p;
            prev_is_value = !was_cast_p and !was_ref_cast_p;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = false;
            arg_start = false;
            i += 1;
            continue;
        }
        if (c == '{') {
            if (brace_depth < 64) {
                const bbit = @as(u64, 1) << @as(u6, @intCast(brace_depth));
                if (prev_brace_init_head) brace_init_mask |= bbit else brace_init_mask &= ~bbit;
            }
            brace_depth += 1;
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = false;
            seen_ref_amp = false;
            in_ref_init = false;
            arg_start = true;
            i += 1;
            continue;
        }
        if (c == '}') {
            if (brace_depth > 0) {
                brace_depth -= 1;
                if (brace_depth < 64) {
                    brace_init_mask &= ~(@as(u64, 1) << @as(u6, @intCast(brace_depth)));
                }
            }
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = false;
            seen_ref_amp = false;
            in_ref_init = false;
            arg_start = false;
            i += 1;
            continue;
        }
        if (c == ';') {
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = false;
            seen_ref_amp = false;
            in_ref_init = false;
            arg_start = false;
            i += 1;
            continue;
        }
        if (c == ',') {
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = true;
            seen_ref_amp = false;
            in_ref_init = false;
            arg_start = true;
            i += 1;
            continue;
        }
        if (c == '?' or (c == ':' and !(i + 1 < body.len and body[i + 1] == ':'))) {
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = false;
            arg_start = true;
            i += 1;
            continue;
        }
        if (c == '=') {
            const prev_c: u8 = if (i > 0) body[i - 1] else 0;
            const next_c: u8 = if (i + 1 < body.len) body[i + 1] else 0;
            const is_plain_eq = (next_c != '=' and prev_c != '=' and prev_c != '!' and prev_c != '<' and prev_c != '>' and
                prev_c != '+' and prev_c != '-' and prev_c != '*' and prev_c != '/' and prev_c != '%' and prev_c != '&' and prev_c != '|' and prev_c != '^');
            const in_bi = brace_depth > 0 and brace_depth <= 64 and
                (brace_init_mask & (@as(u64, 1) << @as(u6, @intCast(brace_depth - 1)))) != 0;
            if (is_plain_eq) {
                in_ref_init = seen_ref_amp;
                seen_ref_amp = false;
            }
            prev_prefix_mut = false;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_brace_init_head = is_plain_eq;
            prev_ref_lhs_tok = false;
            arg_start = is_plain_eq and in_bi;
            i += if (i + 1 < body.len and body[i + 1] == '=') @as(usize, 2) else @as(usize, 1);
            continue;
        }
        if ((c == '+' and i + 1 < body.len and body[i + 1] == '+') or
            (c == '-' and i + 1 < body.len and body[i + 1] == '-'))
        {
            prev_prefix_mut = !prev_is_value;
            prev_is_star = false;
            prev_call_head = false;
            prev_brace_init_head = false;
            prev_ref_lhs_tok = false;
            arg_start = false;
            i += 2;
            continue;
        }
        if (c == '&') {
            if (i + 1 < body.len and body[i + 1] == '&') {
                if (prev_ref_lhs_tok) seen_ref_amp = true;
                prev_prefix_mut = false;
                prev_is_star = false;
                prev_brace_init_head = false;
                prev_ref_lhs_tok = false;
                prev_call_head = false;
                prev_is_value = false;
                arg_start = false;
                i += 2;
                continue;
            }
            if (prev_ref_lhs_tok) seen_ref_amp = true;
            prev_prefix_mut = !prev_is_value;
            prev_is_star = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_brace_init_head = true;
            prev_ref_lhs_tok = false;
            arg_start = false;
            i += 1;
            continue;
        }
        if (isIdentStart(c)) {
            const ks = i;
            while (i < body.len and isIdentByte(body[i])) : (i += 1) {}
            const tok = body[ks..i];
            const was_prefix_mut = prev_prefix_mut;
            const was_star = prev_is_star;
            const was_arg_start = arg_start;
            const was_ref_init = in_ref_init;
            if (std.mem.eql(u8, tok, "static_cast") or std.mem.eql(u8, tok, "reinterpret_cast") or std.mem.eql(u8, tok, "const_cast")) {
                const ang = skipWsAndComments(body, i, body.len);
                var is_ref_cast = false;
                if (ang < body.len and body[ang] == '<') {
                    if (findMatchingCloseAngle(body, ang, 512)) |ae| {
                        is_ref_cast = hasTopLevelRefAmp(body[ang + 1 .. ae]);
                        i = ae + 1;
                    }
                }
                prev_prefix_mut = is_ref_cast;
                prev_is_star = false;
                arg_start = false;
                prev_call_head = false;
                prev_brace_init_head = false;
                prev_ref_lhs_tok = false;
                prev_is_value = false;
                continue;
            }
            prev_prefix_mut = false;
            prev_is_star = false;
            arg_start = false;
            prev_call_head = !isNonTypeKeyword(tok) and
                !std.mem.eql(u8, tok, "sizeof") and !std.mem.eql(u8, tok, "alignof") and !std.mem.eql(u8, tok, "decltype");
            prev_brace_init_head = !isNonTypeKeyword(tok);
            prev_ref_lhs_tok = !isNonTypeKeyword(tok);
            prev_is_value = true;
            if (findMacroParamIndex(macro_params, tok)) |pidx| {
                const bit = @as(u32, 1) << pidx;
                const in_bi = brace_depth > 0 and brace_depth <= 64 and
                    (brace_init_mask & (@as(u64, 1) << @as(u6, @intCast(brace_depth - 1)))) != 0;
                if (was_prefix_mut or addr_paren_mask != 0 or was_ref_init) {
                    mask |= bit;
                } else {
                    const nxt = skipWsAndComments(body, i, body.len);
                    // Postfix `++`/`--` has higher precedence than unary `*` (`*(device float*)P++` mutates `P`).
                    const is_direct_incdec = (nxt + 1 < body.len and ((body[nxt] == '+' and body[nxt + 1] == '+') or (body[nxt] == '-' and body[nxt + 1] == '-')));
                    // Unwrap grouping parens like `(P) = (Q)`, `((P))++`, or ternary LHS `(c ? P : Q) = x`,
                    // tracking `crossed_deref` per-unwrap so `*(P = Q)` still catches the inner mutation!
                    var chk_d = pdepth;
                    var unwrapped_nxt = nxt;
                    var crossed_deref = was_star;
                    while (unwrapped_nxt < body.len) {
                        if (body[unwrapped_nxt] == ')') {
                            if (chk_d > 0) {
                                const pbit = if (chk_d <= 64) (@as(u64, 1) << @as(u6, @intCast(chk_d - 1))) else 0;
                                if (chk_d > 64 or (call_mask & pbit) != 0) break;
                                if ((deref_mask & pbit) != 0) crossed_deref = true;
                                chk_d -= 1;
                            } else break;
                            unwrapped_nxt = skipWsAndComments(body, unwrapped_nxt + 1, body.len);
                            continue;
                        }
                        if (body[unwrapped_nxt] == ':' and chk_d > 0) {
                            const pbit = if (chk_d <= 64) (@as(u64, 1) << @as(u6, @intCast(chk_d - 1))) else 0;
                            if (chk_d > 64 or (call_mask & pbit) != 0) break;
                            if (skipTernaryFalseBranchToCloseParen(body, unwrapped_nxt)) |cp| {
                                if ((deref_mask & pbit) != 0) crossed_deref = true;
                                chk_d -= 1;
                                unwrapped_nxt = skipWsAndComments(body, cp + 1, body.len);
                                continue;
                            }
                        }
                        break;
                    }
                    if (is_direct_incdec or (!crossed_deref and isAssignOrMutateOpAt(body, unwrapped_nxt))) {
                        mask |= bit;
                    } else if (in_bi and was_arg_start and nxt < body.len and (body[nxt] == ',' or body[nxt] == '}' or body[nxt] == ':')) {
                        mask |= bit;
                    } else if (was_arg_start and pdepth > 0) {
                        var cd = pdepth;
                        var cn = nxt;
                        while (cd > 0) {
                            const pbit = if (cd <= 64) (@as(u64, 1) << @as(u6, @intCast(cd - 1))) else 0;
                            if (cd > 64 or (call_mask & pbit) != 0) {
                                if (cn < body.len and (body[cn] == ',' or body[cn] == ')' or body[cn] == ':')) {
                                    mask |= bit;
                                }
                                break;
                            }
                            if ((group_mask & pbit) != 0 and cn < body.len) {
                                if (body[cn] == ')') {
                                    cd -= 1;
                                    cn = skipWsAndComments(body, cn + 1, body.len);
                                    continue;
                                }
                                if (body[cn] == ':') {
                                    if (skipTernaryFalseBranchToCloseParen(body, cn)) |cp| {
                                        cd -= 1;
                                        cn = skipWsAndComments(body, cp + 1, body.len);
                                        continue;
                                    }
                                }
                            }
                            break;
                        }
                        if (cd == 0 and in_bi and cn < body.len and (body[cn] == ',' or body[cn] == '}' or body[cn] == ':')) {
                            mask |= bit;
                        }
                    }
                }
            }
            continue;
        }
        prev_prefix_mut = false;
        prev_is_star = (c == '*' and !prev_is_value);
        prev_call_head = false;
        prev_is_value = (c >= '0' and c <= '9') or c == ']';
        prev_brace_init_head = (c == '>' or c == ']' or c == '*');
        prev_ref_lhs_tok = (c == '>' or c == ']' or c == '*');
        arg_start = false;
        i += 1;
    }
    return mask;
}

/// Inspect ONE `;`-delimited active statement starting at `full_src[stmt_start..seg_end]` (with
/// multi-line RHS lookahead up to `;` in `full_src`) for a local pointer declaration, reference
/// binding, or reassignment initialized from kernel inputs/outputs.
/// Called sequentially by `scanCodeSegment` at statement boundaries so earlier mutations on the
/// same line (e.g. `metal::swap(p, q); const device float* r = p;`) always update `aliases` first.
fn recordLocalPtrAliasOneStmt(
    full_src: []const u8,
    stmt_start: usize,
    seg_end: usize,
    start_in_blk: bool,
    input_names: []const []const u8,
    output_names: []const []const u8,
    aliases: *LocalAliasTable,
    write_macros: ?*const WriteMacroTable,
) void {
    if (stmt_start >= seg_end) return;
    const line = full_src[stmt_start..seg_end];
    var sub_start: usize = 0;
    if (start_in_blk) {
        var k: usize = 0;
        while (k + 1 < line.len and !(line[k] == '*' and line[k + 1] == '/')) : (k += 1) {}
        if (k + 1 >= line.len) return;
        sub_start = k + 2;
    }
    var sub_end: usize = sub_start;
    while (sub_end < line.len) {
        const c = line[sub_end];
        if (c == '"' or c == '\'') {
            sub_end = skipQuotedLiteral(line, sub_end);
            continue;
        }
        if (sub_end + 1 < line.len and c == '/' and line[sub_end + 1] == '/') {
            sub_end = line.len;
            break;
        }
        if (sub_end + 1 < line.len and c == '/' and line[sub_end + 1] == '*') {
            sub_end += 2;
            while (sub_end + 1 < line.len and !(line[sub_end] == '*' and line[sub_end + 1] == '/')) : (sub_end += 1) {}
            if (sub_end + 1 < line.len) sub_end += 2 else sub_end = line.len;
            continue;
        }
        if (c == ';') break;
        sub_end += 1;
    }
    const stmt = line[sub_start..sub_end];
    if (stmt.len == 0) return;

    // Find first top-level `=` (excluding `==`, `!=`, `<=`, `>=`, `+=`, `-=`, etc.).
    var eq_pos: ?usize = null;
    var p_depth: usize = 0;
    var b_depth: usize = 0;
    var i: usize = 0;
    while (i < stmt.len) {
        const c = stmt[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(stmt, i);
            continue;
        }
        if (i + 1 < stmt.len and c == '/' and stmt[i + 1] == '/') break;
        if (i + 1 < stmt.len and c == '/' and stmt[i + 1] == '*') {
            i += 2;
            while (i + 1 < stmt.len and !(stmt[i] == '*' and stmt[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < stmt.len) i += 2 else break;
            continue;
        }
        if (c == '(') p_depth += 1 else if (c == ')' and p_depth > 0) p_depth -= 1 else if (c == '[') b_depth += 1 else if (c == ']' and b_depth > 0) b_depth -= 1 else if ((c == '{' or c == '}') and p_depth == 0 and b_depth == 0) {
            break;
        } else if (c == '=' and p_depth == 0 and b_depth == 0) {
            const prev_c: u8 = if (i > 0) stmt[i - 1] else 0;
            const next_c: u8 = if (i + 1 < stmt.len) stmt[i + 1] else 0;
            if (next_c != '=' and prev_c != '=' and prev_c != '!' and prev_c != '<' and prev_c != '>' and
                prev_c != '+' and prev_c != '-' and prev_c != '*' and prev_c != '/' and prev_c != '%' and prev_c != '&' and prev_c != '|' and prev_c != '^')
            {
                eq_pos = i;
                break;
            }
        }
        i += 1;
    }

    const ep = eq_pos orelse {
        // Track uninitialized pointer declarations (e.g. `const device float* p;`) so a later
        // ternary/unknown assignment (`if (c) p = cond ? MY_X : MY_Y;`) still poisons `p`,
        // while ordinary scalar variables (`uint h_head; h_head = cond ? a : b;`) never enter `aliases`.
        var u_last_s: usize = 0;
        var u_last_e: usize = 0;
        var u_last_ident = false;
        var u_has_star = false;
        var u_has_dev = false;
        var ui: usize = 0;
        while (ui < stmt.len) {
            const uc = stmt[ui];
            if (uc == ' ' or uc == '\t' or uc == '\r' or uc == '\n' or uc == '\\') {
                ui += 1;
                continue;
            }
            if (uc == '"' or uc == '\'') {
                ui = skipQuotedLiteral(stmt, ui);
                u_last_ident = false;
                continue;
            }
            if (ui + 1 < stmt.len and uc == '/' and stmt[ui + 1] == '/') break;
            if (ui + 1 < stmt.len and uc == '/' and stmt[ui + 1] == '*') {
                ui += 2;
                while (ui + 1 < stmt.len and !(stmt[ui] == '*' and stmt[ui + 1] == '/')) : (ui += 1) {}
                if (ui + 1 < stmt.len) ui += 2 else break;
                continue;
            }
            if (isIdentStart(uc)) {
                if (u_last_ident and std.mem.eql(u8, stmt[u_last_s..u_last_e], "device")) u_has_dev = true;
                u_last_s = ui;
                while (ui < stmt.len and isIdentByte(stmt[ui])) : (ui += 1) {}
                u_last_e = ui;
                u_last_ident = true;
                continue;
            }
            if (u_last_ident and std.mem.eql(u8, stmt[u_last_s..u_last_e], "device")) u_has_dev = true;
            u_last_ident = false;
            if (uc == '*') u_has_star = true;
            ui += 1;
        }
        if (u_last_ident and u_last_s < u_last_e and u_has_dev and u_has_star) {
            const unm = stmt[u_last_s..u_last_e];
            var is_io_nm = false;
            for (input_names) |in_nm| if (std.mem.eql(u8, unm, in_nm)) {
                is_io_nm = true;
                break;
            };
            if (!is_io_nm) for (output_names) |out_nm| if (std.mem.eql(u8, unm, out_nm)) {
                is_io_nm = true;
                break;
            };
            if (!is_io_nm and aliases.lookup(unm) == null) {
                aliases.record(unm, 0, false);
            }
        }
        return;
    };
    // Scan `stmt[0..ep]` forward skipping comments/strings so `p /* c */ = x;` updates `p`
    // and `auto& r = p;` detects reference bindings.
    var last_id_s: usize = 0;
    var last_id_e: usize = 0;
    var last_was_ident = false;
    var prefix_tok_cnt: usize = 0;
    var has_star = false;
    var has_ref_amp = false;
    var has_dev = false;
    var has_auto = false;
    var li: usize = 0;
    while (li < ep) {
        const lc = stmt[li];
        if (lc == ' ' or lc == '\t' or lc == '\r' or lc == '\n' or lc == '\\') {
            li += 1;
            continue;
        }
        if (lc == '"' or lc == '\'') {
            li = skipQuotedLiteral(stmt[0..ep], li);
            last_was_ident = false;
            prefix_tok_cnt += 1;
            continue;
        }
        if (li + 1 < ep and lc == '/' and stmt[li + 1] == '/') break;
        if (li + 1 < ep and lc == '/' and stmt[li + 1] == '*') {
            li += 2;
            while (li + 1 < ep and !(stmt[li] == '*' and stmt[li + 1] == '/')) : (li += 1) {}
            if (li + 1 < ep) li += 2 else break;
            continue;
        }
        if (isIdentStart(lc)) {
            if (last_was_ident) {
                const prev_t = stmt[last_id_s..last_id_e];
                if (std.mem.eql(u8, prev_t, "device")) has_dev = true;
                if (std.mem.eql(u8, prev_t, "auto")) has_auto = true;
                prefix_tok_cnt += 1;
            }
            last_id_s = li;
            while (li < ep and isIdentByte(stmt[li])) : (li += 1) {}
            last_id_e = li;
            last_was_ident = true;
            continue;
        }
        if (last_was_ident) {
            const prev_t = stmt[last_id_s..last_id_e];
            if (std.mem.eql(u8, prev_t, "device")) has_dev = true;
            if (std.mem.eql(u8, prev_t, "auto")) has_auto = true;
            prefix_tok_cnt += 1;
        }
        last_was_ident = false;
        if (lc == '*') has_star = true;
        if (lc == '&' and !(li + 1 < ep and stmt[li + 1] == '&')) has_ref_amp = true;
        prefix_tok_cnt += 1;
        li += 1;
    }
    if (!last_was_ident or last_id_s == last_id_e) {
        // Complex LHS (e.g. `(cond ? p : q) = x;`): invalidate any tracked alias assigned directly
        // as an lvalue pointer (not dereferenced via `*` / `*(...)` and not subscripted via `[`).
        var ci: usize = 0;
        var l_pd: usize = 0;
        var l_bd: usize = 0;
        var l_deref_mask: u64 = 0;
        var l_prev_star = false;
        while (ci < ep) {
            const lc = stmt[ci];
            if (lc == ' ' or lc == '\t' or lc == '\r' or lc == '\n' or lc == '\\') {
                ci += 1;
                continue;
            }
            if (lc == '"' or lc == '\'') {
                ci = skipQuotedLiteral(stmt[0..ep], ci);
                l_prev_star = false;
                continue;
            }
            if (ci + 1 < ep and lc == '/' and stmt[ci + 1] == '/') break;
            if (ci + 1 < ep and lc == '/' and stmt[ci + 1] == '*') {
                ci += 2;
                while (ci + 1 < ep and !(stmt[ci] == '*' and stmt[ci + 1] == '/')) : (ci += 1) {}
                if (ci + 1 < ep) ci += 2 else break;
                continue;
            }
            if (lc == '(') {
                // Preserve leading `*` across an immediate C-style device pointer cast
                // (e.g. `*(device char4*)(ob + t * D + 4 * u) = ...;`) so dereferenced writes
                // through an output alias never poison `ob` as a direct pointer reassignment.
                if (l_prev_star) {
                    if (findMatchingCloseParen(stmt[0..ep], ci, 512)) |close_p| {
                        if (classifyDeviceCastType(stmt[ci + 1 .. close_p]) != .not_device_cast) {
                            ci = close_p + 1;
                            continue;
                        }
                    }
                }
                if (l_pd < 64) {
                    const bit = @as(u64, 1) << @as(u6, @intCast(l_pd));
                    if (l_prev_star) l_deref_mask |= bit else l_deref_mask &= ~bit;
                }
                l_pd += 1;
                l_prev_star = false;
                ci += 1;
                continue;
            }
            if (lc == ')') {
                if (l_pd > 0) {
                    l_pd -= 1;
                    if (l_pd < 64) l_deref_mask &= ~(@as(u64, 1) << @as(u6, @intCast(l_pd)));
                }
                l_prev_star = false;
                ci += 1;
                continue;
            }
            if (lc == '[') {
                l_bd += 1;
                l_prev_star = false;
                ci += 1;
                continue;
            }
            if (lc == ']') {
                if (l_bd > 0) l_bd -= 1;
                l_prev_star = false;
                ci += 1;
                continue;
            }
            if (lc == '*') {
                l_prev_star = true;
                ci += 1;
                continue;
            }
            if (isIdentStart(lc)) {
                const ks = ci;
                while (ci < ep and isIdentByte(stmt[ci])) : (ci += 1) {}
                const tok = stmt[ks..ci];
                const was_star = l_prev_star;
                l_prev_star = false;
                if (l_bd == 0 and !was_star and l_deref_mask == 0) {
                    var rem_p = l_pd;
                    var after_id = skipWsAndComments(stmt, ci, ep);
                    while (rem_p > 0 and after_id < ep and stmt[after_id] == ')') {
                        rem_p -= 1;
                        after_id = skipWsAndComments(stmt, after_id + 1, ep);
                    }
                    const is_sub = (after_id < ep and stmt[after_id] == '[');
                    if (!is_sub and aliases.lookup(tok) != null) {
                        aliases.recordUnknown(tok);
                    }
                }
                continue;
            }
            l_prev_star = false;
            ci += 1;
        }
        return;
    }
    const var_name = stmt[last_id_s..last_id_e];
    // Never shadow a kernel input or output parameter name.
    for (input_names) |in_nm| if (std.mem.eql(u8, var_name, in_nm)) return;
    for (output_names) |out_nm| if (std.mem.eql(u8, var_name, out_nm)) return;

    const tracked_existing = (aliases.lookup(var_name) != null);
    const is_ref_decl = has_ref_amp;
    // Unparenthesized dereference writes (`*dp = ...;`, `*(device uint4*)dp = ...;`) write to the
    // pointee, NOT the pointer variable `dp` itself — do not treat them as reassignments of `dp`.
    if (tracked_existing and !is_ref_decl and prefix_tok_cnt > 0 and isPureDerefPrefix(stmt[0..last_id_s])) {
        return;
    }
    const is_reassign = !is_ref_decl and ((prefix_tok_cnt == 0) or tracked_existing);
    if (is_ref_decl and tracked_existing) {
        aliases.recordUnknown(var_name);
    }
    var is_auto_decl = false;
    if (!is_reassign and !is_ref_decl) {
        is_auto_decl = !has_star and !has_dev and has_auto;
        if (!has_star and !has_dev and !is_auto_decl) return;
    }

    // Scan full multi-line RHS from `full_src[rhs_abs_start..rhs_abs_end]` up to `;`.
    const rhs_abs_start = stmt_start + sub_start + ep + 1;
    const rhs_abs_limit = @min(full_src.len, rhs_abs_start + 512);
    const rhs = full_src[rhs_abs_start..rhs_abs_limit];

    var in_mask: u32 = 0;
    var saw_in = false;
    var saw_out = false;
    var saw_term = false;
    var saw_ptr_syntax = false;
    var seen_base_ptr = false;
    var skip_offset_term = false;
    var r_pdepth: usize = 0;
    var r_bdepth: usize = 0;
    var r_brace_depth: usize = 0;
    var call_paren_mask: u64 = 0;
    var deref_paren_mask: u64 = 0;
    var cast_paren_mask: u64 = 0;
    var scalar_paren_mask: u64 = 0;
    var addr_paren_mask: u64 = 0;
    var minus_paren_mask: u64 = 0;
    var prev_call_head = false;
    var prev_is_value = false;
    var prev_is_scalar_op = false;
    var just_closed_non_dev_paren = false;
    var saw_ternary = false;
    var saw_top_comma = false;
    var prev_is_addr = false;
    var prev_is_deref = false;
    var prev_is_minus = false;
    var matched_out_depth: ?usize = null;
    var matched_out_count: usize = 0;
    var ri: usize = 0;
    while (ri < rhs.len) {
        const c = rhs[ri];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            ri += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            ri = skipQuotedLiteral(rhs, ri);
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            continue;
        }
        if (ri + 1 < rhs.len and c == '/' and rhs[ri + 1] == '/') {
            while (ri < rhs.len and rhs[ri] != '\n') : (ri += 1) {}
            continue;
        }
        if (ri + 1 < rhs.len and c == '/' and rhs[ri + 1] == '*') {
            ri += 2;
            while (ri + 1 < rhs.len and !(rhs[ri] == '*' and rhs[ri + 1] == '/')) : (ri += 1) {}
            if (ri + 1 < rhs.len) ri += 2 else break;
            continue;
        }
        if (c == '{') {
            r_brace_depth += 1;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            ri += 1;
            continue;
        }
        if (c == '}') {
            if (r_brace_depth > 0) {
                r_brace_depth -= 1;
                prev_is_addr = false;
                prev_is_deref = false;
                prev_call_head = false;
                prev_is_value = true;
                prev_is_scalar_op = false;
                just_closed_non_dev_paren = false;
                prev_is_minus = false;
                ri += 1;
                continue;
            }
            saw_term = true;
            break;
        }
        if (c == ';') {
            saw_term = true;
            break;
        }
        if (c == '(') {
            if (r_pdepth >= 64) {
                saw_top_comma = true;
                break;
            }
            const bit = @as(u64, 1) << @as(u6, @intCast(r_pdepth));
            if (prev_call_head) call_paren_mask |= bit else call_paren_mask &= ~bit;
            if (prev_is_deref) deref_paren_mask |= bit else deref_paren_mask &= ~bit;
            if (prev_is_scalar_op or just_closed_non_dev_paren) scalar_paren_mask |= bit else scalar_paren_mask &= ~bit;
            if (prev_is_addr) addr_paren_mask |= bit else addr_paren_mask &= ~bit;
            if (prev_is_minus) minus_paren_mask |= bit else minus_paren_mask &= ~bit;
            const is_dev_cast_p = blk_dc: {
                if (prev_call_head) break :blk_dc false;
                if (findMatchingCloseParen(rhs, ri, 512)) |cp| {
                    const inner = rhs[ri + 1 .. cp];
                    if (classifyDeviceCastType(inner) != .not_device_cast or isRefCastParen(inner)) {
                        saw_ptr_syntax = true;
                        break :blk_dc true;
                    }
                }
                break :blk_dc false;
            };
            if (is_dev_cast_p) cast_paren_mask |= bit else cast_paren_mask &= ~bit;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_is_minus = false;
            just_closed_non_dev_paren = false;
            r_pdepth += 1;
            ri += 1;
            continue;
        }
        if (c == ')') {
            var was_cast_paren = false;
            var was_deref_p = false;
            var was_scalar_p = false;
            var was_addr_p = false;
            var was_minus_p = false;
            if (r_pdepth > 0) {
                r_pdepth -= 1;
                const bit = @as(u64, 1) << @as(u6, @intCast(r_pdepth));
                was_cast_paren = (cast_paren_mask & bit) != 0;
                was_deref_p = (deref_paren_mask & bit) != 0;
                was_scalar_p = (scalar_paren_mask & bit) != 0;
                was_addr_p = (addr_paren_mask & bit) != 0;
                was_minus_p = (minus_paren_mask & bit) != 0;
                call_paren_mask &= ~bit;
                deref_paren_mask &= ~bit;
                cast_paren_mask &= ~bit;
                scalar_paren_mask &= ~bit;
                addr_paren_mask &= ~bit;
                minus_paren_mask &= ~bit;
            }
            prev_is_addr = was_cast_paren and was_addr_p;
            prev_is_deref = was_cast_paren and was_deref_p;
            prev_call_head = false;
            prev_is_value = !was_cast_paren;
            prev_is_scalar_op = was_cast_paren and was_scalar_p;
            prev_is_minus = was_cast_paren and was_minus_p;
            just_closed_non_dev_paren = !was_cast_paren;
            ri += 1;
            continue;
        }
        if (c == '[') {
            r_bdepth += 1;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            ri += 1;
            continue;
        }
        if (c == ']') {
            if (r_bdepth > 0) r_bdepth -= 1;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            ri += 1;
            continue;
        }
        if ((c == '+' and ri + 1 < rhs.len and rhs[ri + 1] == '+') or
            (c == '-' and ri + 1 < rhs.len and rhs[ri + 1] == '-'))
        {
            // Preserve `prev_is_value` so postfix `a++ & out[0]` keeps binary `&` classification.
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            ri += 2;
            continue;
        }
        if (c == '&') {
            if (ri + 1 < rhs.len and rhs[ri + 1] == '&') {
                if (r_bdepth == 0) {
                    if (matched_out_depth) |md| if (r_pdepth <= md) {
                        saw_out = false;
                        seen_base_ptr = false;
                        skip_offset_term = false;
                        matched_out_depth = null;
                        matched_out_count = 0;
                    };
                }
                prev_is_addr = false;
                prev_is_deref = false;
                prev_call_head = false;
                prev_is_value = false;
                prev_is_scalar_op = true;
                just_closed_non_dev_paren = false;
                prev_is_minus = false;
                ri += 2;
                continue;
            }
            const is_unary_addr = !prev_is_value;
            if (!is_unary_addr and r_bdepth == 0) {
                if (matched_out_depth) |md| if (r_pdepth <= md) {
                    saw_out = false;
                    seen_base_ptr = false;
                    skip_offset_term = false;
                    matched_out_depth = null;
                    matched_out_count = 0;
                };
            }
            if (is_unary_addr) saw_ptr_syntax = true;
            prev_is_addr = is_unary_addr;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = !is_unary_addr;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            ri += 1;
            continue;
        }
        if (c == '*') {
            if (prev_is_value) {
                if (r_bdepth == 0) {
                    if (matched_out_depth) |md| if (r_pdepth < md or (r_pdepth == md and !skip_offset_term)) {
                        saw_out = false;
                        seen_base_ptr = false;
                        skip_offset_term = false;
                        matched_out_depth = null;
                        matched_out_count = 0;
                    };
                }
                prev_is_deref = false;
                prev_is_scalar_op = true;
            } else {
                if (r_pdepth > 0) saw_ptr_syntax = true;
                prev_is_deref = true;
                prev_is_scalar_op = false;
            }
            prev_is_addr = false;
            prev_call_head = false;
            prev_is_value = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            ri += 1;
            continue;
        }
        if (c == ':' and ri + 1 < rhs.len and rhs[ri + 1] == ':') {
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            ri += 2;
            continue;
        }
        if (r_bdepth == 0 and r_brace_depth == 0 and isAssignOpAt(rhs, ri, rhs.len)) {
            saw_ternary = true;
            seen_base_ptr = false;
            skip_offset_term = false;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            ri += 1;
            continue;
        }
        if (r_bdepth == 0 and (c == '?' or c == ':')) {
            // Allow parenthesized scalar offset ternaries after a matched base pointer
            // (e.g. `device int8_t* ob = q + (CONTIG ? off1 : off2);`); poison any top-level
            // or pre-offset ternary (`cond ? ptr1 : ptr2` or `(cond ? out : MY_X) + off`).
            if (!skip_offset_term or r_pdepth == 0) {
                saw_ternary = true;
                seen_base_ptr = false;
                skip_offset_term = false;
            }
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            ri += 1;
            continue;
        }
        if (r_bdepth == 0 and c == ',') {
            const in_immediate_call = (r_pdepth > 0 and r_pdepth <= 64 and
                (call_paren_mask & (@as(u64, 1) << @as(u6, @intCast(r_pdepth - 1)))) != 0);
            if (!in_immediate_call) {
                saw_top_comma = true;
                seen_base_ptr = false;
                skip_offset_term = false;
            }
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            ri += 1;
            continue;
        }
        // After matching a base pointer (`(device T*)out + offsets[tid]`), ignore scalar offset terms
        // until top-level `?`, `:`, `,`, or `;` so read-only index/offset buffers never taint output aliases,
        // while still poisoning pointer-difference re-basing (`out + (x - out)`, `out - out + x`).
        if (r_pdepth == 0 and r_bdepth == 0 and seen_base_ptr and (c == '+' or c == '-')) {
            skip_offset_term = true;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            ri += 1;
            continue;
        }
        if (c == '.' or (c == '-' and ri + 1 < rhs.len and rhs[ri + 1] == '>')) {
            ri += if (c == '.') @as(usize, 1) else @as(usize, 2);
            ri = skipWsAndComments(rhs, ri, rhs.len);
            while (ri < rhs.len and isIdentByte(rhs[ri])) : (ri += 1) {}
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = true;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            continue;
        }
        if (isIdentStart(c)) {
            const ks = ri;
            while (ri < rhs.len and isIdentByte(rhs[ri])) : (ri += 1) {}
            const tok = rhs[ks..ri];
            const was_addr = prev_is_addr or (addr_paren_mask != 0);
            const was_deref = prev_is_deref;
            const was_scalar_op = prev_is_scalar_op;
            const was_non_dev_cast = just_closed_non_dev_paren;
            const was_minus = prev_is_minus or (minus_paren_mask != 0);
            prev_is_addr = false;
            prev_is_deref = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            if (std.mem.eql(u8, tok, "reinterpret_cast") or std.mem.eql(u8, tok, "static_cast") or std.mem.eql(u8, tok, "const_cast")) {
                if (std.mem.eql(u8, tok, "reinterpret_cast")) saw_ptr_syntax = true;
                var is_dev_ptr_cast = false;
                const ang = skipWsAndComments(rhs, ri, rhs.len);
                if (ang < rhs.len and rhs[ang] == '<') {
                    if (findMatchingCloseAngle(rhs, ang, 256)) |ae| {
                        const t_in = rhs[ang + 1 .. ae];
                        is_dev_ptr_cast = (classifyDeviceCastType(t_in) != .not_device_cast) or isRefCastParen(t_in);
                        ri = ae + 1;
                    }
                }
                // Non-pointer C++ casts like `reinterpret_cast<ulong>(out)` must set `call_paren_mask`
                // so `out` inside cannot masquerade as a pointer base; propagate unary/cast flags across
                // device pointer/reference casts (`*static_cast<const device int*>(out)`, `(bool)static_cast<...>(out)`).
                prev_call_head = !is_dev_ptr_cast;
                prev_is_addr = was_addr and is_dev_ptr_cast;
                prev_is_deref = was_deref and is_dev_ptr_cast;
                prev_is_scalar_op = (was_scalar_op or was_non_dev_cast) and is_dev_ptr_cast;
                prev_is_minus = was_minus and is_dev_ptr_cast;
                prev_is_value = false;
                continue;
            }
            prev_call_head = true;
            prev_is_value = true;
            if (std.mem.eql(u8, tok, "device")) {
                saw_ptr_syntax = true;
                prev_is_value = false;
                continue;
            }
            if (is_ref_decl) {
                if (aliases.lookup(tok) != null) {
                    aliases.recordUnknown(tok);
                }
                continue;
            }
            if (r_bdepth == 0 and skip_offset_term) {
                // Reject pointer-difference re-basing (`out + (x - out)`, `out - (out - x)`,
                // `out - out + x`, `out + (x - &out[0])`) while keeping scalar offsets zero-FP.
                const after_off_tok = skipWsAndComments(rhs, ri, rhs.len);
                const is_off_sub = (after_off_tok < rhs.len and rhs[after_off_tok] == '[');
                if (!is_off_sub or was_addr) {
                    var hit_ptr_in_off = false;
                    for (output_names) |out_nm| {
                        if (std.mem.eql(u8, tok, out_nm)) {
                            hit_ptr_in_off = true;
                            break;
                        }
                    }
                    if (!hit_ptr_in_off and aliases.lookup(tok) != null) {
                        hit_ptr_in_off = true;
                    }
                    if (!hit_ptr_in_off) if (write_macros) |wmt| {
                        if (wmt.isSuspiciousDefineMacro(tok, output_names, aliases, saw_out, true, 0)) {
                            hit_ptr_in_off = true;
                        }
                    };
                    if (hit_ptr_in_off) {
                        saw_ternary = true;
                        seen_base_ptr = false;
                        skip_offset_term = false;
                    }
                }
            } else if (r_bdepth == 0 and !skip_offset_term) {
                var rem_p = r_pdepth;
                var after_tok = skipWsAndComments(rhs, ri, rhs.len);
                while (rem_p > 0 and after_tok < rhs.len and rhs[after_tok] == ')') {
                    rem_p -= 1;
                    after_tok = skipWsAndComments(rhs, after_tok + 1, rhs.len);
                }
                const is_subscripted = (after_tok < rhs.len and rhs[after_tok] == '[');
                const in_call_or_deref = (call_paren_mask != 0) or (deref_paren_mask != 0) or was_deref;
                const in_scalar_ctx = (scalar_paren_mask != 0) or (r_brace_depth != 0) or was_scalar_op or was_non_dev_cast or isScalarBinaryOpAt(rhs, after_tok, rhs.len);
                var matched = false;
                for (input_names, 0..) |in_nm, ii| {
                    if (std.mem.eql(u8, tok, in_nm)) {
                        // `auto v = x[0];` is a scalar load unless `&x[0]` / pointer cast.
                        if (is_subscripted and !saw_ptr_syntax) {
                            matched = true;
                            break;
                        }
                        in_mask = if (ii >= 31) 0xFFFF_FFFF else (in_mask | (@as(u32, 1) << @as(u5, @intCast(ii))));
                        saw_in = true;
                        seen_base_ptr = true;
                        saw_ptr_syntax = true;
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    for (output_names) |out_nm| {
                        if (std.mem.eql(u8, tok, out_nm)) {
                            // Never treat `*out`, `*(0 + out)`, `pick(out, ...)`, `(ulong)out`, `(!out)`,
                            // `(out == out)`, or `out[0]` (without unary `&`) as an output pointer base.
                            if (in_call_or_deref or in_scalar_ctx or (is_subscripted and !was_addr)) {
                                matched = true;
                                break;
                            }
                            if (matched_out_count > 0 or was_minus) {
                                saw_ternary = true;
                                seen_base_ptr = false;
                                skip_offset_term = false;
                            } else {
                                saw_out = true;
                                seen_base_ptr = true;
                                saw_ptr_syntax = true;
                                matched_out_count = 1;
                                matched_out_depth = r_pdepth;
                            }
                            matched = true;
                            break;
                        }
                    }
                }
                if (!matched) {
                    if (aliases.lookup(tok)) |al| {
                        if (al.in_mask != 0) {
                            if (is_subscripted and !saw_ptr_syntax) {
                                matched = true;
                            } else {
                                in_mask |= al.in_mask;
                                saw_in = true;
                                seen_base_ptr = true;
                                saw_ptr_syntax = true;
                            }
                        } else if (al.is_output_only) {
                            if (in_call_or_deref or in_scalar_ctx or (is_subscripted and !was_addr)) {
                                matched = true;
                            } else if (matched_out_count > 0 or was_minus) {
                                saw_ternary = true;
                                seen_base_ptr = false;
                                skip_offset_term = false;
                            } else {
                                saw_out = true;
                                seen_base_ptr = true;
                                saw_ptr_syntax = true;
                                matched_out_count = 1;
                                matched_out_depth = r_pdepth;
                            }
                        }
                    } else if (write_macros) |wmt| {
                        if (wmt.isSuspiciousDefineMacro(tok, output_names, aliases, saw_out, false, 0)) {
                            saw_ternary = true;
                            seen_base_ptr = false;
                            skip_offset_term = false;
                        }
                    }
                }
            }
            continue;
        }
        if (c >= '0' and c <= '9') {
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            while (ri < rhs.len and (isIdentByte(rhs[ri]) or rhs[ri] == '.')) : (ri += 1) {}
            continue;
        }
        const is_lower_bin_scalar = (c == '<' or c == '>' or c == '|' or c == '^' or
            (c == '=' and ri + 1 < rhs.len and rhs[ri + 1] == '=') or
            (c == '!' and ri + 1 < rhs.len and rhs[ri + 1] == '='));
        const is_mul_div_mod = (c == '/' or c == '%');
        if ((is_lower_bin_scalar or is_mul_div_mod) and r_bdepth == 0) {
            if (matched_out_depth) |md| if (r_pdepth < md or (r_pdepth == md and (is_lower_bin_scalar or !skip_offset_term))) {
                saw_out = false;
                seen_base_ptr = false;
                skip_offset_term = false;
                matched_out_depth = null;
                matched_out_count = 0;
            };
        }
        const is_scalar_op = (c == '!' or c == '~' or c == '/' or c == '%' or c == '^' or c == '|' or c == '<' or c == '>' or c == '=');
        prev_is_addr = false;
        prev_is_deref = false;
        prev_call_head = (c == '>');
        prev_is_value = false;
        prev_is_scalar_op = is_scalar_op;
        just_closed_non_dev_paren = false;
        prev_is_minus = (c == '-');
        ri += 1;
    }
    if (is_ref_decl) return;
    if (is_auto_decl and !saw_ptr_syntax) return;
    if ((!saw_term and rhs_abs_limit < full_src.len) or saw_ternary or saw_top_comma) {
        // Truncated >512B RHS, ternary `?`/`:`, or comma expression: poison `var_name` whenever it
        // is a pointer declaration, an already-tracked alias, or touches any input/output/pointer
        // expression — never pollute `aliases` with pure scalar assignments like `h_head = cond ? a : b;`.
        if (tracked_existing or has_dev or has_star or saw_in or saw_out or saw_ptr_syntax) {
            aliases.record(var_name, 0xFFFF_FFFF, false);
        }
        return;
    }
    if (saw_in) {
        aliases.record(var_name, in_mask, false);
    } else if (saw_out) {
        aliases.record(var_name, 0, true);
    } else if (is_reassign) {
        aliases.recordUnknown(var_name);
    }
}

/// Check whether `pos` in `src` lies inside argument 0 or argument 1 of an enclosing
/// `.run(A, B, C)` / `.load(...)` call (or unevaluated `decltype`/`sizeof`/`alignof`),
/// scanning forward from statement start so comments never spoof a call and in-arg mutations fail closed.
fn isInsideReadOnlyMppCallArg(src: []const u8, pos: usize) bool {
    const stmt_start = findStatementBounds(src, pos, pos).start;
    const MppFrame = struct {
        open_pos: usize = 0,
        callee: []const u8 = "",
        is_member_call: bool = false,
        comma_cnt: usize = 0,
    };
    var stack: [32]MppFrame = @splat(.{});
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    var prev_ident: []const u8 = "";
    var prev_is_member = false;
    var saw_member_dot = false;
    var saw_member_template = false;
    var k: usize = stmt_start;
    while (k < pos) {
        const c = src[k];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            k += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            k = skipQuotedLiteral(src[0..pos], k);
            prev_ident = "";
            prev_is_member = false;
            saw_member_dot = false;
            saw_member_template = false;
            continue;
        }
        if (k + 1 < pos and c == '/' and src[k + 1] == '/') {
            while (k < pos and src[k] != '\n') : (k += 1) {}
            continue;
        }
        if (k + 1 < pos and c == '/' and src[k + 1] == '*') {
            k += 2;
            while (k + 1 < pos and !(src[k] == '*' and src[k + 1] == '/')) : (k += 1) {}
            if (k + 1 < pos) k += 2 else break;
            continue;
        }
        if (c == '.' or (k + 1 < pos and c == '-' and src[k + 1] == '>')) {
            k += if (c == '.') @as(usize, 1) else @as(usize, 2);
            prev_ident = "";
            prev_is_member = false;
            saw_member_dot = true;
            saw_member_template = false;
            continue;
        }
        if (c == '[') {
            bdepth += 1;
            prev_ident = "";
            prev_is_member = false;
            saw_member_dot = false;
            saw_member_template = false;
            k += 1;
            continue;
        }
        if (c == ']') {
            if (bdepth > 0) bdepth -= 1;
            prev_ident = "";
            prev_is_member = false;
            saw_member_dot = false;
            saw_member_template = false;
            k += 1;
            continue;
        }
        if (c == '(') {
            if (bdepth == 0) {
                if (pdepth < stack.len) {
                    stack[pdepth] = .{
                        .open_pos = k,
                        .callee = prev_ident,
                        .is_member_call = prev_is_member,
                        .comma_cnt = 0,
                    };
                }
                pdepth += 1;
            }
            prev_ident = "";
            prev_is_member = false;
            saw_member_dot = false;
            saw_member_template = false;
            k += 1;
            continue;
        }
        if (c == ')') {
            if (bdepth == 0 and pdepth > 0) pdepth -= 1;
            prev_ident = "";
            prev_is_member = false;
            saw_member_dot = false;
            saw_member_template = false;
            k += 1;
            continue;
        }
        if (c == ',' and bdepth == 0 and pdepth > 0 and pdepth <= stack.len) {
            stack[pdepth - 1].comma_cnt += 1;
            prev_ident = "";
            prev_is_member = false;
            saw_member_dot = false;
            saw_member_template = false;
            k += 1;
            continue;
        }
        if (isIdentStart(c)) {
            const ks = k;
            while (k < pos and isIdentByte(src[k])) : (k += 1) {}
            const tok = src[ks..k];
            if (saw_member_dot and std.mem.eql(u8, tok, "template")) {
                saw_member_dot = false;
                saw_member_template = true;
                prev_ident = "";
                prev_is_member = false;
                continue;
            }
            const was_member_template = saw_member_template;
            prev_ident = tok;
            prev_is_member = saw_member_dot or saw_member_template;
            saw_member_dot = false;
            saw_member_template = false;
            // Skip balanced template args `<KT, HS>` ONLY on `.template slice<...>(...)` or outer `.run`/`.load` (`pdepth == 0`) followed by `(`.
            if (bdepth == 0 and prev_is_member and
                ((was_member_template and std.mem.eql(u8, tok, "slice")) or (pdepth == 0 and (std.mem.eql(u8, tok, "run") or std.mem.eql(u8, tok, "load")))))
            {
                const ang = skipWsAndComments(src, k, pos);
                if (ang < pos and src[ang] == '<') {
                    if (findMatchingCloseAngle(src, ang, 256)) |ae| {
                        if (ae < pos and isCleanTemplateArgSlice(src[ang + 1 .. ae])) {
                            const post_ang = skipWsAndComments(src, ae + 1, pos);
                            if (post_ang < pos and src[post_ang] == '(') {
                                k = ae + 1;
                            }
                        }
                    }
                }
            }
            continue;
        }
        prev_ident = "";
        prev_is_member = false;
        saw_member_dot = false;
        saw_member_template = false;
        k += 1;
    }

    if (bdepth != 0 or pdepth == 0 or pdepth > stack.len) return false;
    const fr = stack[pdepth - 1];
    if (fr.callee.len == 0) return false;
    const close_p = findMatchingCloseParen(src, fr.open_pos, 1024) orelse return false;
    if (pos >= close_p) return false;
    if (sliceHasAssignment(src[fr.open_pos + 1 .. close_p])) return false;

    if (!fr.is_member_call and (std.mem.eql(u8, fr.callee, "decltype") or std.mem.eql(u8, fr.callee, "sizeof") or std.mem.eql(u8, fr.callee, "alignof"))) {
        return true;
    }
    if (!fr.is_member_call) return false;
    if (std.mem.eql(u8, fr.callee, "load")) return true;
    if (std.mem.eql(u8, fr.callee, "run")) return fr.comma_cnt < 2;
    return false;
}

fn isAssignOrMutateOpAt(src: []const u8, pos: usize) bool {
    if (pos >= src.len) return false;
    const c = src[pos];
    const n: u8 = if (pos + 1 < src.len) src[pos + 1] else 0;
    const n2: u8 = if (pos + 2 < src.len) src[pos + 2] else 0;
    if (c == '=' and n != '=') return true;
    if ((c == '+' or c == '-') and (n == c or n == '=')) return true;
    if ((c == '*' or c == '/' or c == '%' or c == '|' or c == '&' or c == '^') and n == '=') return true;
    if ((c == '<' and n == '<' and n2 == '=') or (c == '>' and n == '>' and n2 == '=')) return true;
    return false;
}

/// Strictly fail-closed read-only whitelist for Metal 4 MPP `tensor` variable `var_name` in `src`.
/// Returns `false` ONLY if EVERY non-declaration occurrence of `var_name` in `src` is a proven
/// read-only use:
/// - arg 0 or arg 1 of `.run(A, B, C)` or any arg of `.load(...)`,
/// - read-only metadata `.get_extent` / `.extents` / `.get_stride` / `.rank` / `.dynamic_extent` / `.size`,
/// - `.slice(...)` / `.template slice<...>(...)` passed directly to `.run(A, B, ...)` or bound to
///   a local variable whose own uses recursively pass `isTensorVarWritten`,
/// - pure subscript read `var_name[...]` not followed by assignment/increment/member-access.
/// Any `.store(...)`, 3rd arg of `.run(...)`, `.at(...)`, `.data()`, compound subscript write,
/// helper call, or unparsed span fails closed and returns `true`.
fn isTensorVarWritten(src: []const u8, var_name: []const u8, depth: u8) bool {
    if (var_name.len == 0 or depth >= 4) return true;
    var i: usize = 0;
    // Track comment/string-free preceding token directly in the forward loop so backward scans
    // can never walk into `//` or `/* ... */` comments.
    var prev_tok: []const u8 = "";
    var prev_tok_clean = false;
    var assigned_lhs: []const u8 = "";
    var prev_ch: u8 = 0;
    var prev_is_arrow = false;
    var prev_is_incdec = false;
    while (i < src.len) {
        const c = src[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            i += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(src, i);
            prev_tok = "";
            prev_tok_clean = false;
            assigned_lhs = "";
            prev_ch = '"';
            prev_is_arrow = false;
            prev_is_incdec = false;
            continue;
        }
        if (i + 1 < src.len and c == '/' and src[i + 1] == '/') {
            while (i < src.len and src[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < src.len and c == '/' and src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.len and !(src[i] == '*' and src[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < src.len) i += 2 else break;
            continue;
        }
        if (isIdentStart(c)) {
            const ks = i;
            while (i < src.len and isIdentByte(src[i])) : (i += 1) {}
            const tok = src[ks..i];
            const ptok = prev_tok;
            const pch = prev_ch;
            const parrow = prev_is_arrow;
            const pincdec = prev_is_incdec;
            const plhs = assigned_lhs;
            prev_tok = tok;
            prev_tok_clean = (pch != '.' and !parrow and pch != '>' and pch != '*' and pch != '&' and pch != ']');
            assigned_lhs = "";
            prev_ch = 0;
            prev_is_arrow = false;
            prev_is_incdec = false;
            if (!std.mem.eql(u8, tok, var_name)) continue;

            // Ignore member field access `.var_name` / `->var_name`.
            if (pch == '.' or parrow) {
                continue;
            }
            // Address-of / pre-inc / pre-dec on tensor var -> fail closed.
            if (pch == '&' or pincdec) return true;

            const after = skipWsAndComments(src, i, src.len);
            // 1. Declaration site:
            //    - `tensor<...> var_name(` / `Type var_name(` / `Type var_name{`
            //    - `auto var_name = ...` / `Type var_name = ...`
            const is_decl_assign = after < src.len and (src[after] == '(' or src[after] == '{' or (src[after] == '=' and (after + 1 >= src.len or src[after + 1] != '=')));
            if (pch == '>' and is_decl_assign) {
                continue;
            }
            if (ptok.len > 0 and is_decl_assign) {
                if (!isNonTypeKeyword(ptok)) {
                    continue;
                }
            }

            // 2. Member access `var_name.foo...`
            if (after < src.len and src[after] == '.') {
                var mp = skipWsAndComments(src, after + 1, src.len);
                if (mp >= src.len or !isIdentStart(src[mp])) return true;
                var me = mp;
                while (me < src.len and isIdentByte(src[me])) : (me += 1) {}
                var mname = src[mp..me];
                if (std.mem.eql(u8, mname, "template")) {
                    mp = skipWsAndComments(src, me, src.len);
                    if (mp >= src.len or !isIdentStart(src[mp])) return true;
                    me = mp;
                    while (me < src.len and isIdentByte(src[me])) : (me += 1) {}
                    mname = src[mp..me];
                }
                if (std.mem.eql(u8, mname, "get_extent") or std.mem.eql(u8, mname, "extents") or
                    std.mem.eql(u8, mname, "get_stride") or std.mem.eql(u8, mname, "rank") or
                    std.mem.eql(u8, mname, "dynamic_extent") or std.mem.eql(u8, mname, "size"))
                {
                    continue;
                }
                if (std.mem.eql(u8, mname, "slice")) {
                    // Parse `.slice<...>(...)` (supporting chained `.slice`) so trailing subscript/store writes fail closed.
                    var sc = skipWsAndComments(src, me, src.len);
                    var slice_post: ?usize = null;
                    while (true) {
                        if (sc < src.len and src[sc] == '<') {
                            const ae = findMatchingCloseAngle(src, sc, 256) orelse break;
                            sc = skipWsAndComments(src, ae + 1, src.len);
                        }
                        if (sc >= src.len or src[sc] != '(') break;
                        const pe = findMatchingCloseParen(src, sc, 512) orelse break;
                        const post = skipWsAndComments(src, pe + 1, src.len);
                        if (post < src.len and src[post] == '.') {
                            var nm_s = skipWsAndComments(src, post + 1, src.len);
                            var nm_e = nm_s;
                            while (nm_e < src.len and isIdentByte(src[nm_e])) : (nm_e += 1) {}
                            var next_m = src[nm_s..nm_e];
                            if (std.mem.eql(u8, next_m, "template")) {
                                nm_s = skipWsAndComments(src, nm_e, src.len);
                                nm_e = nm_s;
                                while (nm_e < src.len and isIdentByte(src[nm_e])) : (nm_e += 1) {}
                                next_m = src[nm_s..nm_e];
                            }
                            if (std.mem.eql(u8, next_m, "slice")) {
                                sc = skipWsAndComments(src, nm_e, src.len);
                                continue;
                            }
                        }
                        slice_post = post;
                        break;
                    }
                    if (slice_post) |post| {
                        // Direct read-only operand inside `.run(A, B, C)` or `.load(...)` with clean `,`/`)` terminator.
                        if (post < src.len and (src[post] == ',' or src[post] == ')') and isInsideReadOnlyMppCallArg(src, ks)) {
                            continue;
                        }
                        // Or assigned to a named local `auto sub = var_name.slice<...>(...);`
                        // (check recursively whether `sub` is ever written!).
                        if (pch == '=' and plhs.len > 0 and !std.mem.eql(u8, plhs, var_name) and post < src.len and src[post] == ';') {
                            if (isTensorVarWritten(src, plhs, depth + 1)) return true;
                            continue;
                        }
                    }
                    return true;
                }
                // Any other member (`.at`, `.data`, unknown method) -> fail closed!
                return true;
            }

            // 3. Direct operand in arg 0/1 of `.run(A, B, C)`, `.load(...)`, or unevaluated `decltype`/`sizeof`/`alignof`.
            // Require clean `,`/`)` terminator so `op.load(tDst[0, 0] = 1.0f)` fails closed.
            if (after < src.len and (src[after] == ',' or src[after] == ')') and isInsideReadOnlyMppCallArg(src, ks)) continue;

            // 4. Anything else (`.store(var)`, 3rd arg of `.run`, `var[...]`, helper call, macro, etc.) -> fail closed!
            return true;
        }
        if (c == '=') {
            const prev_c: u8 = if (i > 0) src[i - 1] else 0;
            const next_c: u8 = if (i + 1 < src.len) src[i + 1] else 0;
            const is_plain_eq = (next_c != '=' and prev_c != '=' and prev_c != '!' and prev_c != '<' and prev_c != '>' and
                prev_c != '+' and prev_c != '-' and prev_c != '*' and prev_c != '/' and prev_c != '&' and prev_c != '|' and prev_c != '^');
            assigned_lhs = if (is_plain_eq and prev_tok_clean and prev_tok.len > 0) prev_tok else "";
            prev_tok = "";
            prev_tok_clean = false;
            prev_ch = if (is_plain_eq) '=' else 0;
            prev_is_arrow = false;
            prev_is_incdec = false;
            i += 1;
            continue;
        }
        if (i + 1 < src.len and c == '-' and src[i + 1] == '>') {
            prev_tok = "";
            prev_tok_clean = false;
            assigned_lhs = "";
            prev_ch = 0;
            prev_is_arrow = true;
            prev_is_incdec = false;
            i += 2;
            continue;
        }
        if (i + 1 < src.len and ((c == '+' and src[i + 1] == '+') or (c == '-' and src[i + 1] == '-'))) {
            prev_tok = "";
            prev_tok_clean = false;
            assigned_lhs = "";
            prev_ch = 0;
            prev_is_arrow = false;
            prev_is_incdec = true;
            i += 2;
            continue;
        }
        prev_tok = "";
        prev_tok_clean = false;
        assigned_lhs = "";
        prev_ch = if (c == ';' or c == '{' or c == '}' or c == ',') 0 else c;
        prev_is_arrow = false;
        prev_is_incdec = false;
        i += 1;
    }
    return false;
}

fn isCleanTemplateArgSlice(s: []const u8) bool {
    var i: usize = 0;
    var has_tok = false;
    while (i < s.len) {
        const c = s[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '\\') {
            i += 1;
            continue;
        }
        if (c == '"' or c == '\'') return false;
        if (i + 1 < s.len and c == '/' and s[i + 1] == '/') {
            while (i < s.len and s[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < s.len and c == '/' and s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.len and !(s[i] == '*' and s[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < s.len) i += 2 else return false;
            continue;
        }
        if (c == ';' or c == '=' or c == '?' or c == '!' or c == '^' or c == '%' or c == '{' or c == '}' or c == '[' or c == ']') return false;
        if (c == '&' and i + 1 < s.len and s[i + 1] == '&') return false;
        if (c == '|') return false;
        if (c == ':') {
            if (i + 1 < s.len and s[i + 1] == ':') {
                i += 2;
                continue;
            }
            return false;
        }
        has_tok = true;
        i += 1;
    }
    return has_tok;
}

/// Inspect the statement prefix immediately before `abs_pos` to determine whether `abs_pos`
/// lies syntactically INSIDE an enclosing `decltype(...)` (unevaluated C++ context), an
/// enclosing read-only `tensor<const device ...>(...)`, or a named Metal 4 MPP `tensor`
/// constructor (`tensor<device ...> var_name(...)` or `auto var_name = tensor(...)`).
fn enclosingContextKind(prefix: []const u8) struct {
    in_decltype: bool,
    in_const_device_tensor: bool,
    tensor_var_name: []const u8,
    tensor_ctor_open_pos: ?usize,
    call_open_pos: ?usize,
    call_name: []const u8,
    call_prev_tok: []const u8,
    call_prev_punct: u8,
    call_assigned_var: []const u8,
    last_assigned_var: []const u8,
} {
    const Frame = struct {
        is_decltype: bool = false,
        is_const_dev_tensor: bool = false,
        is_call_frame: bool = false,
        seen_comma: bool = false,
        open_pos: usize = 0,
        tensor_var_name: []const u8 = "",
        call_name: []const u8 = "",
        call_prev_tok: []const u8 = "",
        call_prev_punct: u8 = 0,
        call_assigned_var: []const u8 = "",
    };
    var stack: [64]Frame = @splat(.{});
    var depth: usize = 0;

    var i: usize = 0;
    var pending_decltype = false;
    var pending_const_tensor = false;
    var pending_const_tensor_after_ident = false;
    var pending_dev_tensor = false;
    var pending_tensor_var: []const u8 = "";
    var last_assigned_var: []const u8 = "";
    var prev_ident: []const u8 = "";
    var prev2_ident: []const u8 = "";
    var prev_was_ident = false;
    var prev_ident_before_punct: u8 = 0;
    var prev_ident_assigned_var: []const u8 = "";
    var decl_head_clean = true;
    var last_punct: u8 = 0;
    var at_line_start = true;

    while (i < prefix.len) {
        const c = prefix[i];
        if (c == '\n') {
            at_line_start = true;
            i += 1;
            continue;
        }
        if (c == ' ' or c == '\t' or c == '\r' or c == '\\') {
            i += 1;
            continue;
        }
        // Skip preprocessor directive lines (`#if`, `#elif`, `#else`, `#endif`, `#pragma`, `#define`)
        // so directive tokens like `#elif HC_MODE == 6` never pollute `decl_head_clean` or `prev_ident`.
        if (at_line_start and c == '#') {
            while (i < prefix.len) {
                if (prefix[i] == '\\' and i + 1 < prefix.len and prefix[i + 1] == '\n') {
                    i += 2;
                    continue;
                }
                if (prefix[i] == '\\' and i + 2 < prefix.len and prefix[i + 1] == '\r' and prefix[i + 2] == '\n') {
                    i += 3;
                    continue;
                }
                if (prefix[i] == '\n') {
                    i += 1;
                    break;
                }
                i += 1;
            }
            at_line_start = true;
            continue;
        }
        at_line_start = false;
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(prefix, i);
            last_assigned_var = "";
            pending_decltype = false;
            pending_const_tensor = false;
            pending_const_tensor_after_ident = false;
            pending_dev_tensor = false;
            pending_tensor_var = "";
            prev2_ident = "";
            prev_ident = "";
            prev_was_ident = false;
            prev_ident_before_punct = 0;
            prev_ident_assigned_var = "";
            if (depth == 0) decl_head_clean = false;
            last_punct = 0;
            continue;
        }
        if (i + 1 < prefix.len and c == '/' and prefix[i + 1] == '/') {
            while (i < prefix.len and prefix[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < prefix.len and c == '/' and prefix[i + 1] == '*') {
            i += 2;
            while (i + 1 < prefix.len and !(prefix[i] == '*' and prefix[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < prefix.len) i += 2 else break;
            continue;
        }
        // Skip member access `.field` / `->field` so `s.tW = tensor(...)` or `p->tW = tensor(...)`
        // never records `tW` as a standalone local variable in `last_assigned_var`.
        if (c == '.' or (c == '-' and i + 1 < prefix.len and prefix[i + 1] == '>')) {
            i += if (c == '.') @as(usize, 1) else @as(usize, 2);
            i = skipWsAndComments(prefix, i, prefix.len);
            while (i < prefix.len and isIdentByte(prefix[i])) : (i += 1) {}
            last_assigned_var = "";
            pending_decltype = false;
            pending_const_tensor = false;
            pending_const_tensor_after_ident = false;
            pending_dev_tensor = false;
            pending_tensor_var = "";
            prev2_ident = "";
            prev_ident = "";
            prev_was_ident = false;
            prev_ident_before_punct = 0;
            prev_ident_assigned_var = "";
            if (depth == 0) decl_head_clean = false;
            last_punct = '.';
            continue;
        }
        if (c == ':' and i + 1 < prefix.len and prefix[i + 1] == ':') {
            pending_decltype = false;
            pending_const_tensor = false;
            pending_const_tensor_after_ident = false;
            pending_dev_tensor = false;
            pending_tensor_var = "";
            prev2_ident = "";
            prev_ident = "";
            prev_was_ident = false;
            prev_ident_before_punct = 0;
            prev_ident_assigned_var = "";
            last_punct = ':';
            i += 2;
            continue;
        }
        if (c == '=') {
            const prev_c: u8 = if (i > 0) prefix[i - 1] else 0;
            const next_c: u8 = if (i + 1 < prefix.len) prefix[i + 1] else 0;
            const is_plain_eq = (next_c != '=' and prev_c != '=' and prev_c != '!' and prev_c != '<' and prev_c != '>' and
                prev_c != '+' and prev_c != '-' and prev_c != '*' and prev_c != '/' and prev_c != '&' and prev_c != '|' and prev_c != '^');
            if (is_plain_eq and depth == 0 and prev_ident.len > 0) {
                last_assigned_var = prev_ident;
            } else {
                last_assigned_var = "";
            }
            if (depth == 0) decl_head_clean = false;
            pending_decltype = false;
            pending_const_tensor = false;
            pending_const_tensor_after_ident = false;
            pending_dev_tensor = false;
            pending_tensor_var = "";
            prev2_ident = "";
            prev_ident = "";
            prev_was_ident = false;
            prev_ident_before_punct = 0;
            prev_ident_assigned_var = "";
            last_punct = if (is_plain_eq) '=' else 0;
            i += 1;
            continue;
        }
        if (c == '(') {
            const is_tensor_frame = pending_const_tensor or pending_const_tensor_after_ident or pending_dev_tensor or (pending_tensor_var.len > 0);
            const is_call_frame = !pending_decltype and !is_tensor_frame and
                (prev_was_ident or last_punct == '.' or last_punct == '>' or last_punct == ']' or last_punct == ')');
            if (depth < stack.len) {
                stack[depth] = .{
                    .is_decltype = pending_decltype,
                    .is_const_dev_tensor = pending_const_tensor or pending_const_tensor_after_ident,
                    .is_call_frame = is_call_frame,
                    .open_pos = i,
                    .tensor_var_name = pending_tensor_var,
                    .call_name = prev_ident,
                    .call_prev_tok = if (depth == 0 and decl_head_clean) prev2_ident else "",
                    .call_prev_punct = prev_ident_before_punct,
                    .call_assigned_var = prev_ident_assigned_var,
                };
            }
            depth += 1;
            last_assigned_var = "";
            pending_decltype = false;
            pending_const_tensor = false;
            pending_const_tensor_after_ident = false;
            pending_dev_tensor = false;
            pending_tensor_var = "";
            prev2_ident = "";
            prev_ident = "";
            prev_was_ident = false;
            prev_ident_before_punct = 0;
            prev_ident_assigned_var = "";
            last_punct = '(';
            i += 1;
            continue;
        }
        if (c == ')') {
            if (depth > 0) depth -= 1;
            if (depth == 0) decl_head_clean = false;
            last_assigned_var = "";
            pending_decltype = false;
            pending_const_tensor = false;
            pending_const_tensor_after_ident = false;
            pending_dev_tensor = false;
            pending_tensor_var = "";
            prev2_ident = "";
            prev_ident = "";
            prev_was_ident = false;
            prev_ident_before_punct = 0;
            prev_ident_assigned_var = "";
            last_punct = ')';
            i += 1;
            continue;
        }
        if (c == ',') {
            if (depth > 0 and depth <= stack.len) {
                stack[depth - 1].seen_comma = true;
            }
            if (depth == 0) decl_head_clean = false;
            last_assigned_var = "";
            pending_decltype = false;
            pending_const_tensor = false;
            pending_const_tensor_after_ident = false;
            pending_dev_tensor = false;
            pending_tensor_var = "";
            prev2_ident = "";
            prev_ident = "";
            prev_was_ident = false;
            prev_ident_before_punct = 0;
            prev_ident_assigned_var = "";
            last_punct = ',';
            i += 1;
            continue;
        }
        if (isIdentStart(c)) {
            const ks = i;
            while (i < prefix.len and isIdentByte(prefix[i])) : (i += 1) {}
            const tok = prefix[ks..i];
            const lp_before = last_punct;
            last_punct = 0;
            if (std.mem.eql(u8, tok, "decltype") or std.mem.eql(u8, tok, "sizeof") or std.mem.eql(u8, tok, "alignof")) {
                pending_decltype = true;
                pending_const_tensor = false;
                pending_const_tensor_after_ident = false;
                pending_dev_tensor = false;
                pending_tensor_var = "";
                prev2_ident = "";
                prev_ident = "";
                prev_was_ident = false;
                prev_ident_before_punct = 0;
                prev_ident_assigned_var = "";
            } else if (std.mem.eql(u8, tok, "tensor")) {
                pending_decltype = false;
                pending_const_tensor = false;
                pending_const_tensor_after_ident = false;
                pending_dev_tensor = false;
                pending_tensor_var = "";
                prev2_ident = "";
                prev_ident = "";
                prev_was_ident = false;
                prev_ident_before_punct = 0;
                prev_ident_assigned_var = "";
                const ang_s = skipWsAndComments(prefix, i, prefix.len);
                if (ang_s < prefix.len and prefix[ang_s] == '<') {
                    if (findMatchingCloseAngle(prefix, ang_s, 512)) |ang_e| {
                        const tinfo = firstTemplateArgDeviceInfo(prefix[ang_s + 1 .. ang_e]);
                        if (tinfo.has_device and tinfo.has_const) {
                            pending_const_tensor = true;
                        } else if (tinfo.has_device) {
                            pending_dev_tensor = true;
                            if (last_assigned_var.len > 0) pending_tensor_var = last_assigned_var;
                        }
                        i = ang_e + 1;
                    }
                } else if (ang_s < prefix.len and prefix[ang_s] == '(' and (lp_before == '=' or lp_before == ':')) {
                    // `auto qt = tensor((device T*)q, ...);` or `auto qt = metal::tensor((device T*)q, ...);`
                    if (last_assigned_var.len > 0) pending_tensor_var = last_assigned_var;
                }
            } else if (pending_const_tensor) {
                // Allow `tensor<const device T, ...> view_name((device T*)ptr, ...);`
                pending_const_tensor = false;
                pending_const_tensor_after_ident = true;
                pending_decltype = false;
                prev_was_ident = false;
            } else if (pending_dev_tensor) {
                // Allow `tensor<device T, ...> view_name((device T*)ptr, ...);`
                pending_dev_tensor = false;
                pending_tensor_var = tok;
                pending_decltype = false;
                prev_was_ident = false;
            } else {
                pending_decltype = false;
                pending_const_tensor = false;
                pending_const_tensor_after_ident = false;
                pending_dev_tensor = false;
                pending_tensor_var = "";
                const nxt_after = skipWsAndComments(prefix, i, prefix.len);
                const followed_by_scope = (nxt_after + 1 < prefix.len and prefix[nxt_after] == ':' and prefix[nxt_after + 1] == ':');
                const prior_id = prev_ident;
                prev2_ident = prior_id;
                prev_ident_before_punct = lp_before;
                prev_ident_assigned_var = if (lp_before == '=') last_assigned_var else "";
                prev_ident = if (lp_before == '*' or lp_before == '&' or lp_before == ']' or lp_before == '.') "" else tok;
                prev_was_ident = true;
                // Keep `last_assigned_var` only across namespace qualifiers (`auto t = metal::tensor<...>(...)`),
                // clearing it for any other RHS identifier so `int r = sink << tensor<...>(...)` cannot leak `"r"`.
                if (!followed_by_scope) last_assigned_var = "";
            }
            continue;
        }
        if (depth == 0) decl_head_clean = false;
        last_assigned_var = "";
        pending_decltype = false;
        pending_const_tensor = false;
        pending_const_tensor_after_ident = false;
        pending_dev_tensor = false;
        pending_tensor_var = "";
        prev2_ident = "";
        prev_ident = "";
        prev_was_ident = false;
        prev_ident_before_punct = 0;
        prev_ident_assigned_var = "";
        last_punct = c;
        i += 1;
    }

    var in_decltype = false;
    var in_const_device_tensor = false;
    var tensor_var_name: []const u8 = "";
    var tensor_ctor_open_pos: ?usize = null;
    var call_open_pos: ?usize = null;
    var call_name: []const u8 = "";
    var call_prev_tok: []const u8 = "";
    var call_prev_punct: u8 = 0;
    var call_assigned_var: []const u8 = "";
    const lim = @min(depth, stack.len);
    for (stack[0..lim]) |fr| {
        if (fr.is_decltype) in_decltype = true;
    }
    // Walk outward from innermost enclosing paren frame, stopping at any nested function-call frame
    // or comma-delimited argument boundary so grouping parens `((device T*)q)` inherit the enclosing
    // tensor ctor while `mutate((device T*)q)` and arg 1+ do not.
    if (depth <= stack.len) {
        var fi: usize = lim;
        while (fi > 0) {
            fi -= 1;
            const fr = stack[fi];
            if (fr.seen_comma) break;
            if (fr.is_const_dev_tensor) {
                in_const_device_tensor = true;
                if (tensor_ctor_open_pos == null) tensor_ctor_open_pos = fr.open_pos;
            }
            if (fr.tensor_var_name.len > 0 and tensor_var_name.len == 0) {
                tensor_var_name = fr.tensor_var_name;
                if (tensor_ctor_open_pos == null) tensor_ctor_open_pos = fr.open_pos;
            }
            if (fr.is_call_frame) {
                if (call_open_pos == null) {
                    call_open_pos = fr.open_pos;
                    call_name = fr.call_name;
                    call_prev_tok = fr.call_prev_tok;
                    call_prev_punct = fr.call_prev_punct;
                    call_assigned_var = fr.call_assigned_var;
                }
                break;
            }
        }
    }
    return .{
        .in_decltype = in_decltype,
        .in_const_device_tensor = in_const_device_tensor,
        .tensor_var_name = tensor_var_name,
        .tensor_ctor_open_pos = tensor_ctor_open_pos,
        .call_open_pos = call_open_pos,
        .call_name = call_name,
        .call_prev_tok = call_prev_tok,
        .call_prev_punct = call_prev_punct,
        .call_assigned_var = call_assigned_var,
        .last_assigned_var = if (depth == 0) last_assigned_var else "",
    };
}

const ParsedMacroParams = struct {
    names: [31][]const u8 = @splat(""),
    len: u8 = 0,
    valid: bool = true,
};

fn parseMacroParams(param_list: []const u8) ParsedMacroParams {
    var out: ParsedMacroParams = .{};
    var i: usize = 0;
    var expect_param = false;
    while (i < param_list.len) {
        i = skipWsAndComments(param_list, i, param_list.len);
        if (i >= param_list.len) {
            if (expect_param) out.valid = false;
            break;
        }
        if (!isIdentStart(param_list[i])) {
            out.valid = false;
            break;
        }
        const ks = i;
        while (i < param_list.len and isIdentByte(param_list[i])) : (i += 1) {}
        const name = param_list[ks..i];
        if (out.len >= 31) {
            out.valid = false;
            break;
        }
        for (out.names[0..out.len]) |prev| {
            if (std.mem.eql(u8, prev, name)) {
                out.valid = false;
                break;
            }
        }
        if (!out.valid) break;
        out.names[out.len] = name;
        out.len += 1;
        expect_param = false;
        i = skipWsAndComments(param_list, i, param_list.len);
        if (i < param_list.len) {
            if (param_list[i] == ',') {
                i += 1;
                expect_param = true;
            } else {
                out.valid = false;
                break;
            }
        }
    }
    return out;
}

fn findMacroParamIndex(param_list: []const u8, ident: []const u8) ?u5 {
    if (param_list.len == 0 or ident.len == 0) return null;
    var i: usize = 0;
    var idx: usize = 0;
    while (i < param_list.len) {
        i = skipWsAndComments(param_list, i, param_list.len);
        if (i >= param_list.len) break;
        if (isIdentStart(param_list[i])) {
            const ks = i;
            while (i < param_list.len and isIdentByte(param_list[i])) : (i += 1) {}
            if (std.mem.eql(u8, param_list[ks..i], ident)) {
                return if (idx < 31) @as(u5, @intCast(idx)) else null;
            }
            idx += 1;
        } else {
            i += 1;
        }
    }
    return null;
}

fn isInParamList(param_list: []const u8, ident: []const u8) bool {
    if (param_list.len == 0 or ident.len == 0) return false;
    var i: usize = 0;
    while (i < param_list.len) {
        i = skipWsAndComments(param_list, i, param_list.len);
        if (i >= param_list.len) break;
        if (isIdentStart(param_list[i])) {
            const ks = i;
            while (i < param_list.len and isIdentByte(param_list[i])) : (i += 1) {}
            if (std.mem.eql(u8, param_list[ks..i], ident)) return true;
        } else {
            i += 1;
        }
    }
    return false;
}

const MacroCallArg = struct { s: usize = 0, e: usize = 0 };

/// Split top-level comma-separated macro invocation arguments inside `src[args_start..args_end]`.
/// Returns the argument count, or `null` on unbalanced parens or > 31 args.
fn splitMacroCallArgs(src: []const u8, args_start: usize, args_end: usize, out_args: *[31]MacroCallArg) ?u8 {
    var count: usize = 0;
    var cur_s = args_start;
    var pdepth: usize = 0;
    var i = args_start;
    while (i < args_end) {
        const c = src[i];
        if (c == '"' or c == '\'') {
            i = skipQuotedLiteral(src[0..args_end], i);
            continue;
        }
        if (i + 1 < args_end and c == '/' and src[i + 1] == '/') {
            while (i < args_end and src[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < args_end and c == '/' and src[i + 1] == '*') {
            i += 2;
            while (i + 1 < args_end and !(src[i] == '*' and src[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < args_end) i += 2 else return null;
            continue;
        }
        if (c == '(') {
            pdepth += 1;
        } else if (c == ')') {
            if (pdepth == 0) return null;
            pdepth -= 1;
        } else if (c == ',' and pdepth == 0) {
            if (count >= 31) return null;
            out_args[count] = .{ .s = cur_s, .e = i };
            count += 1;
            cur_s = i + 1;
        }
        i += 1;
    }
    if (pdepth != 0 or count >= 31) return null;
    out_args[count] = .{ .s = cur_s, .e = args_end };
    count += 1;
    return @intCast(count);
}

/// Core operand scanner shared by direct cast attribution (`stop_at_add_sub = true`) and
/// deferred write-macro call-site argument attribution (`stop_at_add_sub = false`).
fn scanCastOperandPart(
    src: []const u8,
    op_start: usize,
    op_end: usize,
    stop_at_add_sub: bool,
    input_names: []const []const u8,
    output_names: []const []const u8,
    macro_params: []const u8,
    aliases: ?*const LocalAliasTable,
    write_macros: ?*const WriteMacroTable,
    matched_io: *bool,
    macro_param_mask_out: ?*u32,
    out: *ScanResult,
) void {
    var j = op_start;
    var paren_depth: usize = 0;
    var bracket_depth: usize = 0;
    var brace_depth: usize = 0;
    var call_paren_mask: u64 = 0;
    var deref_paren_mask: u64 = 0;
    var cast_paren_mask: u64 = 0;
    var scalar_paren_mask: u64 = 0;
    var addr_paren_mask: u64 = 0;
    var minus_paren_mask: u64 = 0;
    var prev_call_head = false;
    var prev_is_value = false;
    var prev_is_scalar_op = false;
    var just_closed_non_dev_paren = false;
    var seen_any_token = false;
    var prev_is_addr = false;
    var prev_is_deref = false;
    var prev_is_minus = false;
    var matched_out_depth: ?usize = null;
    var matched_out_count: usize = 0;
    var seen_add_sub_at_md = false;

    while (j < op_end) {
        const oc = src[j];
        if (oc == ' ' or oc == '\t' or oc == '\r' or oc == '\n' or oc == '\\') {
            j += 1;
            continue;
        }
        if (oc == '"' or oc == '\'') {
            j = skipQuotedLiteral(src[0..op_end], j);
            seen_any_token = true;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            continue;
        }
        if (oc == '/' and j + 1 < op_end and src[j + 1] == '/') {
            while (j < op_end and src[j] != '\n') : (j += 1) {}
            continue;
        }
        if (oc == '/' and j + 1 < op_end and src[j + 1] == '*') {
            j += 2;
            while (j + 1 < op_end and !(src[j] == '*' and src[j + 1] == '/')) : (j += 1) {}
            if (j + 1 < op_end) j += 2 else j = op_end;
            continue;
        }
        if (oc == '{') {
            brace_depth += 1;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            j += 1;
            continue;
        }
        if (oc == '}') {
            if (brace_depth > 0) {
                brace_depth -= 1;
                seen_any_token = true;
                prev_is_addr = false;
                prev_is_deref = false;
                prev_call_head = false;
                prev_is_value = true;
                prev_is_scalar_op = false;
                just_closed_non_dev_paren = false;
                prev_is_minus = false;
                j += 1;
                continue;
            }
            if (paren_depth == 0 and bracket_depth == 0) break;
            seen_any_token = true;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            j += 1;
            continue;
        }
        if (oc == '(') {
            if (paren_depth >= 64) {
                out.mask = 0xFFFF_FFFF;
                return;
            }
            const bit = @as(u64, 1) << @as(u6, @intCast(paren_depth));
            if (prev_call_head) call_paren_mask |= bit else call_paren_mask &= ~bit;
            if (prev_is_deref) deref_paren_mask |= bit else deref_paren_mask &= ~bit;
            if (prev_is_scalar_op or just_closed_non_dev_paren) scalar_paren_mask |= bit else scalar_paren_mask &= ~bit;
            if (prev_is_addr) addr_paren_mask |= bit else addr_paren_mask &= ~bit;
            if (prev_is_minus) minus_paren_mask |= bit else minus_paren_mask &= ~bit;
            const is_dev_cast_p = blk_dc: {
                if (prev_call_head) break :blk_dc false;
                if (findMatchingCloseParen(src[0..op_end], j, 512)) |cp| {
                    const inner = src[j + 1 .. cp];
                    if (classifyDeviceCastType(inner) != .not_device_cast or isRefCastParen(inner)) {
                        break :blk_dc true;
                    }
                }
                break :blk_dc false;
            };
            if (is_dev_cast_p) cast_paren_mask |= bit else cast_paren_mask &= ~bit;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_is_minus = false;
            just_closed_non_dev_paren = false;
            paren_depth += 1;
            j += 1;
            continue;
        }
        if (oc == ')') {
            if (paren_depth == 0) break;
            paren_depth -= 1;
            const bit = @as(u64, 1) << @as(u6, @intCast(paren_depth));
            const was_cast_paren = (cast_paren_mask & bit) != 0;
            const was_deref_p = (deref_paren_mask & bit) != 0;
            const was_scalar_p = (scalar_paren_mask & bit) != 0;
            const was_addr_p = (addr_paren_mask & bit) != 0;
            const was_minus_p = (minus_paren_mask & bit) != 0;
            call_paren_mask &= ~bit;
            deref_paren_mask &= ~bit;
            cast_paren_mask &= ~bit;
            scalar_paren_mask &= ~bit;
            addr_paren_mask &= ~bit;
            minus_paren_mask &= ~bit;
            prev_is_addr = was_cast_paren and was_addr_p;
            prev_is_deref = was_cast_paren and was_deref_p;
            prev_call_head = false;
            prev_is_value = !was_cast_paren;
            prev_is_scalar_op = was_cast_paren and was_scalar_p;
            prev_is_minus = was_cast_paren and was_minus_p;
            just_closed_non_dev_paren = !was_cast_paren;
            j += 1;
            continue;
        }
        if (oc == '[') {
            bracket_depth += 1;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            j += 1;
            continue;
        }
        if (oc == ']') {
            if (bracket_depth == 0) break;
            bracket_depth -= 1;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            j += 1;
            continue;
        }
        if (paren_depth == 0 and bracket_depth == 0 and brace_depth == 0) {
            if (oc == ';') break;
            if (stop_at_add_sub and (oc == '=' or oc == ',')) break;
        }
        // Embedded assignment `(p = MY_X)` inside a cast operand or macro argument can overwrite
        // an output-only alias with an unresolved input before dereferencing: fail closed.
        if (bracket_depth == 0 and brace_depth == 0 and (paren_depth > 0 or !stop_at_add_sub) and isAssignOpAt(src, j, op_end)) {
            out.mask = 0xFFFF_FFFF;
            return;
        }
        // Comma operator inside grouping parens `(out, MY_X)` (or top-level macro arg) can discard
        // a matched output and evaluate to an unresolved macro/input: fail closed.
        if (oc == ',' and bracket_depth == 0) {
            const in_immediate_call = (paren_depth > 0 and paren_depth <= 64 and
                (call_paren_mask & (@as(u64, 1) << @as(u6, @intCast(paren_depth - 1)))) != 0);
            if (!in_immediate_call) {
                out.mask = 0xFFFF_FFFF;
                return;
            }
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            j += 1;
            continue;
        }
        // Ternary `?` inside a cast operand can mix an output arm with an unknown/aliased input arm:
        // fail closed so one resolved arm can never mask an unresolved arm.
        if (oc == '?' and bracket_depth == 0) {
            out.mask = 0xFFFF_FFFF;
            return;
        }
        // Token pasting `##` in a cast operand can synthesize an unseen buffer name: fail closed.
        if (oc == '#' and j + 1 < op_end and src[j + 1] == '#') {
            out.mask = 0xFFFF_FFFF;
            return;
        }
        // Skip member access field identifiers (`.field` / `->field`) so struct fields are never confused with inputs.
        if (oc == '.' or (oc == '-' and j + 1 < op_end and src[j + 1] == '>')) {
            j += if (oc == '.') @as(usize, 1) else @as(usize, 2);
            j = skipWsAndComments(src, j, op_end);
            while (j < op_end and isIdentByte(src[j])) : (j += 1) {}
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = true;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            continue;
        }
        // Handle `++` / `--` while preserving `prev_is_value` so `a++ & out[0]` stays binary `&`.
        if ((oc == '+' and j + 1 < op_end and src[j + 1] == '+') or
            (oc == '-' and j + 1 < op_end and src[j + 1] == '-'))
        {
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            j += 2;
            continue;
        }
        // Stop at binary `+`/`-` only outside parens/brackets once we have passed the unary
        // cast operand (e.g. `(device float*) s_dst + soff[0]` marks only `s_dst`, whereas
        // parenthesized `(soff[0] + s_dst)` and macro arguments scan all operands conservatively).
        // When only an output pointer was matched so far, reject pointer-difference re-basing
        // (`((device float*)out + (x - out))[0] = 1.0f`, `((device float*)out - out + x)[0] = 1.0f`).
        if (stop_at_add_sub and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0 and (oc == '+' or oc == '-') and seen_any_token) {
            if (matched_io.* and out.mask == 0 and hasSuspiciousPointerOffset(src, j + 1, op_end, output_names, aliases, write_macros)) {
                out.mask = 0xFFFF_FFFF;
                return;
            }
            break;
        }
        if (oc == '&') {
            if (j + 1 < op_end and src[j + 1] == '&') {
                if (bracket_depth == 0 and out.mask == 0) {
                    if (matched_out_depth) |md| if (paren_depth <= md) {
                        matched_io.* = false;
                        matched_out_depth = null;
                        matched_out_count = 0;
                    };
                }
                prev_is_addr = false;
                prev_is_deref = false;
                prev_call_head = false;
                prev_is_value = false;
                prev_is_scalar_op = true;
                just_closed_non_dev_paren = false;
                prev_is_minus = false;
                j += 2;
                continue;
            }
            const is_unary_addr = !prev_is_value;
            if (!is_unary_addr and bracket_depth == 0 and out.mask == 0) {
                if (matched_out_depth) |md| if (paren_depth <= md) {
                    matched_io.* = false;
                    matched_out_depth = null;
                    matched_out_count = 0;
                };
            }
            prev_is_addr = is_unary_addr;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = false;
            prev_is_scalar_op = !is_unary_addr;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            j += 1;
            continue;
        }
        if (oc == '*') {
            if (prev_is_value) {
                if (bracket_depth == 0 and out.mask == 0) {
                    if (matched_out_depth) |md| if (paren_depth < md or (paren_depth == md and !seen_add_sub_at_md)) {
                        matched_io.* = false;
                        matched_out_depth = null;
                        matched_out_count = 0;
                        seen_add_sub_at_md = false;
                    };
                }
                prev_is_deref = false;
                prev_is_scalar_op = true;
            } else {
                prev_is_deref = true;
                prev_is_scalar_op = false;
            }
            prev_is_addr = false;
            prev_call_head = false;
            prev_is_value = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            j += 1;
            continue;
        }
        if (isIdentStart(oc)) {
            const ks = j;
            while (j < op_end and isIdentByte(src[j])) : (j += 1) {}
            const was_addr = prev_is_addr or (addr_paren_mask != 0);
            const was_deref = prev_is_deref;
            const was_scalar_op = prev_is_scalar_op;
            const was_non_dev_cast = just_closed_non_dev_paren;
            const was_minus = prev_is_minus or (minus_paren_mask != 0);
            prev_is_addr = false;
            prev_is_deref = false;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            const ident = src[ks..j];
            if (std.mem.eql(u8, ident, "reinterpret_cast") or std.mem.eql(u8, ident, "static_cast") or std.mem.eql(u8, ident, "const_cast")) {
                var is_dev_ptr_cast = false;
                const ang = skipWsAndComments(src, j, op_end);
                if (ang < op_end and src[ang] == '<') {
                    if (findMatchingCloseAngle(src, ang, 256)) |ae| {
                        if (ae < op_end) {
                            const t_in = src[ang + 1 .. ae];
                            is_dev_ptr_cast = (classifyDeviceCastType(t_in) != .not_device_cast) or isRefCastParen(t_in);
                            j = ae + 1;
                        }
                    }
                }
                prev_call_head = !is_dev_ptr_cast;
                prev_is_addr = was_addr and is_dev_ptr_cast;
                prev_is_deref = was_deref and is_dev_ptr_cast;
                prev_is_scalar_op = (was_scalar_op or was_non_dev_cast) and is_dev_ptr_cast;
                prev_is_minus = was_minus and is_dev_ptr_cast;
                prev_is_value = false;
                continue;
            }
            if (std.mem.eql(u8, ident, "device")) {
                prev_call_head = false;
                prev_is_value = false;
                continue;
            }
            prev_call_head = true;
            prev_is_value = true;
            if (bracket_depth == 0) {
                seen_any_token = true;
                if (isInParamList(macro_params, ident)) {
                    if (macro_param_mask_out) |pm| {
                        if (findMacroParamIndex(macro_params, ident)) |pidx| {
                            pm.* |= (@as(u32, 1) << pidx);
                            continue;
                        }
                    }
                    out.mask = 0xFFFF_FFFF;
                    return;
                }
                var is_input = false;
                for (input_names, 0..) |in_nm, ii| {
                    if (std.mem.eql(u8, ident, in_nm)) {
                        if (ii >= 31) {
                            out.mask = 0xFFFF_FFFF;
                            return;
                        }
                        out.mask |= (@as(u32, 1) << @as(u5, @intCast(ii)));
                        matched_io.* = true;
                        is_input = true;
                        break;
                    }
                }
                if (!is_input) {
                    var rem_p = paren_depth;
                    var after_id = skipWsAndComments(src, j, op_end);
                    while (rem_p > 0 and after_id < op_end and src[after_id] == ')') {
                        rem_p -= 1;
                        after_id = skipWsAndComments(src, after_id + 1, op_end);
                    }
                    const is_scalar_or_call_arg = was_deref or (deref_paren_mask != 0) or (call_paren_mask != 0) or
                        (scalar_paren_mask != 0) or (brace_depth != 0) or was_scalar_op or was_non_dev_cast or
                        isScalarBinaryOpAt(src, after_id, op_end) or
                        (!was_addr and after_id < op_end and src[after_id] == '[');
                    var is_output = false;
                    for (output_names) |out_nm| {
                        if (std.mem.eql(u8, ident, out_nm)) {
                            if (!is_scalar_or_call_arg) {
                                if (matched_out_count > 0 or was_minus) {
                                    out.mask = 0xFFFF_FFFF;
                                    return;
                                }
                                matched_io.* = true;
                                out.saw_output_cast = true;
                                matched_out_count = 1;
                                matched_out_depth = paren_depth;
                                seen_add_sub_at_md = false;
                            }
                            is_output = true;
                            break;
                        }
                    }
                    if (!is_output) {
                        var hit_alias = false;
                        if (aliases) |atbl| {
                            if (atbl.lookup(ident)) |al| {
                                hit_alias = true;
                                if (al.in_mask != 0) {
                                    out.mask |= al.in_mask;
                                    matched_io.* = true;
                                } else if (al.is_output_only and !is_scalar_or_call_arg) {
                                    if (matched_out_count > 0 or was_minus) {
                                        out.mask = 0xFFFF_FFFF;
                                        return;
                                    }
                                    matched_io.* = true;
                                    matched_out_count = 1;
                                    matched_out_depth = paren_depth;
                                    seen_add_sub_at_md = false;
                                }
                            }
                        }
                        if (!hit_alias) if (write_macros) |wmt| {
                            if (wmt.isSuspiciousDefineMacro(ident, output_names, aliases, matched_out_count > 0, seen_add_sub_at_md, 0)) {
                                out.mask = 0xFFFF_FFFF;
                                return;
                            }
                        };
                    }
                }
            }
            continue;
        }
        if (oc >= '0' and oc <= '9') {
            seen_any_token = true;
            prev_is_addr = false;
            prev_is_deref = false;
            prev_call_head = false;
            prev_is_value = true;
            prev_is_scalar_op = false;
            just_closed_non_dev_paren = false;
            prev_is_minus = false;
            while (j < op_end and (isIdentByte(src[j]) or src[j] == '.')) : (j += 1) {}
            continue;
        }
        if ((oc == '+' or oc == '-') and bracket_depth == 0) {
            if (matched_out_depth) |md| if (paren_depth == md) {
                seen_add_sub_at_md = true;
            };
        }
        const is_lower_bin_scalar = (oc == '<' or oc == '>' or oc == '|' or oc == '^' or
            (oc == '=' and j + 1 < op_end and src[j + 1] == '=') or
            (oc == '!' and j + 1 < op_end and src[j + 1] == '='));
        const is_mul_div_mod = (oc == '/' or oc == '%');
        if ((is_lower_bin_scalar or is_mul_div_mod) and bracket_depth == 0 and out.mask == 0) {
            if (matched_out_depth) |md| if (paren_depth < md or (paren_depth == md and (is_lower_bin_scalar or !seen_add_sub_at_md))) {
                matched_io.* = false;
                matched_out_depth = null;
                matched_out_count = 0;
                seen_add_sub_at_md = false;
            };
        }
        const is_scalar_op = (oc == '!' or oc == '~' or oc == '/' or oc == '%' or oc == '^' or oc == '|' or oc == '<' or oc == '>' or oc == '=');
        prev_is_addr = false;
        prev_is_deref = false;
        prev_call_head = (oc == '>');
        prev_is_value = false;
        prev_is_scalar_op = is_scalar_op;
        just_closed_non_dev_paren = false;
        prev_is_minus = (oc == '-');
        j += 1;
    }
}

/// Attribute the pointer/reference operand starting at `op_start` (immediately after a mutable
/// device cast `)` or mutable `tensor<device ...>(`) up to `stmt_end`.
/// Strictly FAIL-CLOSED:
/// - Sets bit `i` for any matched `input_names[i]` (failing closed to `0xFFFF_FFFF` if `i >= 31`).
/// - Recognizes `output_names` as valid non-input write targets (unless shadowed by `macro_params`).
/// - Stops at binary `+`/`-` (at `bracket_depth == 0`) once any token has been seen at `paren_depth == 0`
///   (by C/MSL cast precedence), so `(device float*) s_dst + soff[0]` marks ONLY `s_dst` (NOT `soff`).
/// - Inside a deferrable `#define` (`macro_cast_reqs != null`), records macro-parameter references per
///   cast requirement for call-site attribution; otherwise fails closed to `0xFFFF_FFFF`.
fn attributeCastOperand(
    src: []const u8,
    op_start: usize,
    stmt_end: usize,
    input_names: []const []const u8,
    output_names: []const []const u8,
    macro_params: []const u8,
    aliases: ?*const LocalAliasTable,
    write_macros: ?*const WriteMacroTable,
    macro_cast_reqs: ?*MacroCastReqList,
    out: *ScanResult,
) void {
    var matched_io = false;
    var used_param_mask: u32 = 0;
    scanCastOperandPart(
        src,
        op_start,
        stmt_end,
        true,
        input_names,
        output_names,
        macro_params,
        aliases,
        write_macros,
        &matched_io,
        if (macro_cast_reqs != null) &used_param_mask else null,
        out,
    );
    if (out.mask == 0xFFFF_FFFF) return;
    if (used_param_mask != 0) {
        if (macro_cast_reqs) |reqs| {
            reqs.add(used_param_mask, matched_io);
            if (reqs.overflowed) out.mask = 0xFFFF_FFFF;
            return;
        }
        out.mask = 0xFFFF_FFFF;
        return;
    }
    if (!matched_io) {
        out.mask = 0xFFFF_FFFF;
    }
}

fn findStatementBounds(src: []const u8, start_anchor: usize, end_anchor: usize) struct { start: usize, end: usize } {
    // Scan forward from `back_limit` to `start_anchor` so `//` line comments, `/* ... */`
    // block comments, quoted strings, and balanced `{...}` initializers (e.g. `array<int,2>{1,K}`)
    // never falsely truncate the statement prefix.
    const back_limit: usize = if (start_anchor > 512) start_anchor - 512 else 0;
    var stmt_start: usize = back_limit;
    var bi = back_limit;
    var b_brace: usize = 0;
    while (bi < start_anchor) {
        const c = src[bi];
        if (c == '"' or c == '\'') {
            bi = skipQuotedLiteral(src[0..start_anchor], bi);
            continue;
        }
        if (bi + 1 < start_anchor and c == '/' and src[bi + 1] == '/') {
            while (bi < start_anchor and src[bi] != '\n') : (bi += 1) {}
            continue;
        }
        if (bi + 1 < start_anchor and c == '/' and src[bi + 1] == '*') {
            bi += 2;
            while (bi + 1 < start_anchor and !(src[bi] == '*' and src[bi + 1] == '/')) : (bi += 1) {}
            if (bi + 1 < start_anchor) bi += 2 else break;
            continue;
        }
        if (bi + 1 < start_anchor and c == '*' and src[bi + 1] == '/') {
            // If `back_limit` sliced mid-way into a >512B `/* ... */` block comment, discard
            // everything up through `*/` so comment text never enters `prefix`.
            stmt_start = bi + 2;
            b_brace = 0;
            bi += 2;
            continue;
        }
        if (c == '{') {
            b_brace += 1;
            stmt_start = bi + 1;
        } else if (c == '}') {
            if (b_brace > 0) b_brace -= 1;
            if (b_brace == 0) stmt_start = bi + 1;
        } else if (c == ';' and b_brace == 0) {
            stmt_start = bi + 1;
        }
        bi += 1;
    }

    const fwd_limit: usize = @min(src.len, end_anchor + 1024);
    var stmt_end: usize = fwd_limit;
    var fwd = end_anchor;
    var f_brace: usize = 0;
    while (fwd < fwd_limit) {
        const fc = src[fwd];
        if (fc == '"' or fc == '\'') {
            fwd = skipQuotedLiteral(src[0..fwd_limit], fwd);
            continue;
        }
        if (fwd + 1 < fwd_limit and fc == '/' and src[fwd + 1] == '/') {
            while (fwd < fwd_limit and src[fwd] != '\n') : (fwd += 1) {}
            continue;
        }
        if (fwd + 1 < fwd_limit and fc == '/' and src[fwd + 1] == '*') {
            fwd += 2;
            while (fwd + 1 < fwd_limit and !(src[fwd] == '*' and src[fwd + 1] == '/')) : (fwd += 1) {}
            if (fwd + 1 < fwd_limit) fwd += 2 else break;
            continue;
        }
        if (fc == '{') {
            f_brace += 1;
        } else if (fc == '}') {
            if (f_brace > 0) {
                f_brace -= 1;
            } else {
                stmt_end = fwd;
                break;
            }
        } else if (fc == ';' and f_brace == 0) {
            stmt_end = fwd;
            break;
        }
        fwd += 1;
    }
    return .{ .start = stmt_start, .end = stmt_end };
}

fn advanceBlockCommentState(slice: []const u8, in_blk: *bool) void {
    var k: usize = 0;
    while (k < slice.len) {
        if (in_blk.*) {
            if (k + 1 < slice.len and slice[k] == '*' and slice[k + 1] == '/') {
                in_blk.* = false;
                k += 2;
            } else k += 1;
        } else if (slice[k] == '"' or slice[k] == '\'') {
            k = skipQuotedLiteral(slice, k);
        } else if (k + 1 < slice.len and slice[k] == '/' and slice[k + 1] == '/') {
            break;
        } else if (k + 1 < slice.len and slice[k] == '/' and slice[k + 1] == '*') {
            in_blk.* = true;
            k += 2;
        } else {
            k += 1;
        }
    }
}

const CodeSegState = struct {
    in_blk: bool = false,
    prev_is_addr: bool = false,
    prev_is_star: bool = false,
    prev_is_value: bool = false,
    pdepth: usize = 0,
    seen_expr_sep: bool = false,
    call_mask: u64 = 0,
    group_arg_mask: u64 = 0,
    deref_mask: u64 = 0,
    addr_paren_mask: u64 = 0,
    ref_cast_mask: u64 = 0,
    brace_depth: usize = 0,
    brace_init_mask: u64 = 0,
    prev_call_head: bool = false,
    prev_brace_init_head: bool = false,
    next_paren_is_wm: bool = false,
    arg_start: bool = false,
    prev_ref_lhs_tok: bool = false,
    prev_was_and_and: bool = false,
    seen_ref_amp: bool = false,
    in_ref_init: bool = false,
};

/// Scan active non-comment code inside `full_src[seg_start..seg_end]` (with multi-line cast/template
/// lookahead into `full_src`), updating `seg_st`, `shape_infos`, and `out`.
/// Returns `true` if `out.mask` hit fail-closed `0xFFFF_FFFF` so callers can exit immediately.
fn scanCodeSegment(
    full_src: []const u8,
    seg_start: usize,
    seg_end: usize,
    input_names: []const []const u8,
    output_names: []const []const u8,
    macro_params: []const u8,
    aliases: ?*LocalAliasTable,
    write_macros: ?*const WriteMacroTable,
    macro_cast_reqs: ?*MacroCastReqList,
    in_macro_body: bool,
    in_header_code: bool,
    do_cast_scan: bool,
    shape_infos: ?[]ShapeInfo,
    shape_scan_code: bool,
    seg_st: *CodeSegState,
    out: *ScanResult,
) bool {
    const seg = full_src[seg_start..seg_end];
    if (do_cast_scan) {
        if (aliases) |atbl| {
            recordLocalPtrAliasOneStmt(full_src, seg_start, seg_end, seg_st.in_blk, input_names, output_names, atbl, write_macros);
        }
    }
    var ci: usize = 0;
    while (ci < seg.len) {
        if (seg_st.in_blk) {
            if (ci + 1 < seg.len and seg[ci] == '*' and seg[ci + 1] == '/') {
                seg_st.in_blk = false;
                ci += 2;
            } else ci += 1;
            continue;
        }
        const ch = seg[ci];
        if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n' or ch == '\\') {
            ci += 1;
            continue;
        }
        if (ch == '"' or ch == '\'') {
            ci = skipQuotedLiteral(seg, ci);
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = true;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = false;
            continue;
        }
        if (ci + 1 < seg.len and ch == '/' and seg[ci + 1] == '/') break;
        if (ci + 1 < seg.len and ch == '/' and seg[ci + 1] == '*') {
            seg_st.in_blk = true;
            ci += 2;
            continue;
        }
        if (ch == '&') {
            if (ci + 1 < seg.len and seg[ci + 1] == '&') {
                if (seg_st.prev_ref_lhs_tok) seg_st.seen_ref_amp = true;
                seg_st.prev_is_addr = false;
                seg_st.prev_brace_init_head = false;
                seg_st.prev_ref_lhs_tok = false;
                seg_st.prev_was_and_and = true;
                ci += 2;
            } else {
                if (seg_st.prev_ref_lhs_tok) seg_st.seen_ref_amp = true;
                seg_st.prev_is_addr = true;
                seg_st.prev_brace_init_head = true;
                seg_st.prev_ref_lhs_tok = false;
                seg_st.prev_was_and_and = false;
                ci += 1;
            }
            seg_st.prev_call_head = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = false;
            continue;
        }
        if (ch == ')') {
            var was_ref_cast = false;
            if (seg_st.pdepth > 0) {
                seg_st.pdepth -= 1;
                if (seg_st.pdepth < 64) {
                    const bit = @as(u64, 1) << @as(u6, @intCast(seg_st.pdepth));
                    was_ref_cast = (seg_st.ref_cast_mask & bit) != 0;
                    seg_st.call_mask &= ~bit;
                    seg_st.group_arg_mask &= ~bit;
                    seg_st.deref_mask &= ~bit;
                    seg_st.addr_paren_mask &= ~bit;
                    seg_st.ref_cast_mask &= ~bit;
                }
            }
            const after_rp = skipWsAndComments(full_src, seg_start + ci + 1, full_src.len);
            if (!(after_rp < full_src.len and (full_src[after_rp] == '=' or full_src[after_rp] == ')'))) {
                seg_st.seen_ref_amp = false;
                seg_st.in_ref_init = false;
            }
            seg_st.prev_is_addr = was_ref_cast;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = !was_ref_cast;
            seg_st.prev_call_head = !was_ref_cast;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = false;
            seg_st.prev_ref_lhs_tok = false;
            seg_st.prev_was_and_and = false;
            ci += 1;
            continue;
        }
        if (ch == ',') {
            if (seg_st.pdepth == 0) seg_st.seen_expr_sep = true;
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = false;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = true;
            seg_st.prev_ref_lhs_tok = true;
            seg_st.prev_was_and_and = false;
            seg_st.seen_ref_amp = false;
            seg_st.in_ref_init = false;
            ci += 1;
            continue;
        }
        if (ch == '?' or (ch == ':' and !(ci + 1 < seg.len and seg[ci + 1] == ':'))) {
            if (ch == '?' and seg_st.pdepth == 0) seg_st.seen_expr_sep = true;
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = false;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = true;
            seg_st.prev_ref_lhs_tok = false;
            seg_st.prev_was_and_and = false;
            ci += 1;
            continue;
        }
        if (ch == '=') {
            const abs_i = seg_start + ci;
            const prev_c: u8 = if (abs_i > 0) full_src[abs_i - 1] else 0;
            const next_c: u8 = if (abs_i + 1 < full_src.len) full_src[abs_i + 1] else 0;
            const is_plain_eq = (next_c != '=' and prev_c != '=' and prev_c != '!' and prev_c != '<' and prev_c != '>' and
                prev_c != '+' and prev_c != '-' and prev_c != '*' and prev_c != '/' and prev_c != '%' and prev_c != '&' and prev_c != '|' and prev_c != '^');
            if (seg_st.pdepth == 0 and is_plain_eq) {
                seg_st.seen_expr_sep = true;
            }
            const in_brace_init_eq = seg_st.brace_depth > 0 and
                (seg_st.brace_depth <= 64 and (seg_st.brace_init_mask & (@as(u64, 1) << @as(u6, @intCast(seg_st.brace_depth - 1)))) != 0);
            if (is_plain_eq) {
                seg_st.in_ref_init = seg_st.seen_ref_amp;
                seg_st.seen_ref_amp = false;
            }
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = false;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = is_plain_eq;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = is_plain_eq and in_brace_init_eq;
            seg_st.prev_ref_lhs_tok = false;
            ci += if (ci + 1 < seg.len and seg[ci + 1] == '=') @as(usize, 2) else @as(usize, 1);
            continue;
        }
        if (ch == '{') {
            if (seg_st.brace_depth < 64) {
                const bbit = @as(u64, 1) << @as(u6, @intCast(seg_st.brace_depth));
                if (seg_st.prev_brace_init_head) seg_st.brace_init_mask |= bbit else seg_st.brace_init_mask &= ~bbit;
            }
            seg_st.brace_depth += 1;
            seg_st.seen_expr_sep = false;
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = false;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = true;
            seg_st.prev_ref_lhs_tok = false;
            seg_st.seen_ref_amp = false;
            seg_st.in_ref_init = false;
            ci += 1;
            // Scan a single-line block statement immediately following `{` (e.g. `if (c) { device T* p = OUT; ... }`).
            if (do_cast_scan) {
                if (aliases) |atbl| {
                    recordLocalPtrAliasOneStmt(full_src, seg_start + ci, seg_end, false, input_names, output_names, atbl, write_macros);
                }
            }
            continue;
        }
        if (ch == '}') {
            if (seg_st.brace_depth > 0) {
                seg_st.brace_depth -= 1;
                if (seg_st.brace_depth < 64) {
                    seg_st.brace_init_mask &= ~(@as(u64, 1) << @as(u6, @intCast(seg_st.brace_depth)));
                }
            }
            seg_st.seen_expr_sep = false;
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = true;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = false;
            seg_st.prev_ref_lhs_tok = false;
            seg_st.seen_ref_amp = false;
            seg_st.in_ref_init = false;
            ci += 1;
            if (do_cast_scan) {
                if (aliases) |atbl| {
                    recordLocalPtrAliasOneStmt(full_src, seg_start + ci, seg_end, false, input_names, output_names, atbl, write_macros);
                }
            }
            continue;
        }
        if (ch == ';') {
            seg_st.seen_expr_sep = false;
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = false;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.arg_start = false;
            seg_st.prev_ref_lhs_tok = false;
            seg_st.seen_ref_amp = false;
            seg_st.in_ref_init = false;
            ci += 1;
            // Scan the next `;`-delimited sub-statement on this line AFTER earlier mutations ran.
            if (do_cast_scan) {
                if (aliases) |atbl| {
                    recordLocalPtrAliasOneStmt(full_src, seg_start + ci, seg_end, false, input_names, output_names, atbl, write_macros);
                }
            }
            continue;
        }
        if (isIdentStart(ch)) {
            const is_s = ci;
            while (ci < seg.len and isIdentByte(seg[ci])) : (ci += 1) {}
            const tok = seg[is_s..ci];
            const was_addr = seg_st.prev_is_addr or (seg_st.addr_paren_mask != 0);
            const was_star = seg_st.prev_is_star;
            const was_arg_start = seg_st.arg_start;
            const was_ref_init = seg_st.in_ref_init;
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = !isNonTypeKeyword(tok);
            seg_st.arg_start = false;
            seg_st.next_paren_is_wm = false;
            seg_st.prev_was_and_and = false;
            const is_cpp_cast = std.mem.eql(u8, tok, "reinterpret_cast") or std.mem.eql(u8, tok, "static_cast") or std.mem.eql(u8, tok, "const_cast");
            seg_st.prev_call_head = !is_cpp_cast and !std.mem.eql(u8, tok, "tensor") and !std.mem.eql(u8, tok, "decltype") and
                !std.mem.eql(u8, tok, "sizeof") and !std.mem.eql(u8, tok, "alignof") and !isNonTypeKeyword(tok);
            seg_st.prev_brace_init_head = !isNonTypeKeyword(tok);
            seg_st.prev_ref_lhs_tok = !isNonTypeKeyword(tok);
            if (do_cast_scan) {
                if (aliases) |atbl| {
                    if (atbl.lookup(tok)) |al| {
                        if (al.is_output_only) {
                            // Invalidate if address-taken (`&p` / `&(cond ? p : q)` / `(T&)(cond ? p : q)`),
                            // bound by reference (`if (auto& r = p)`, multi-declarator `*&r = p`), passed by
                            // bare reference to a non-write-macro call (`metal::swap(p, q)` / `metal::swap((cond ? p : q), r)`),
                            // bound in a brace initializer (`auto& r{p};` / `auto& r{(cond ? p : q)};` / `{.r = p}`),
                            // or reassigned (including inner `*(p = x)` / `((cond ? p : q) = x)`).
                            if (was_addr or was_ref_init) {
                                atbl.recordUnknown(tok);
                            } else {
                                var nxt = skipWsAndComments(full_src, seg_start + ci, full_src.len);
                                const in_brace_init = seg_st.brace_depth > 0 and
                                    (seg_st.brace_depth <= 64 and (seg_st.brace_init_mask & (@as(u64, 1) << @as(u6, @intCast(seg_st.brace_depth - 1)))) != 0);
                                var invalidated = false;
                                if (in_brace_init and was_arg_start and nxt < full_src.len and (full_src[nxt] == ',' or full_src[nxt] == '}' or full_src[nxt] == ':')) {
                                    atbl.recordUnknown(tok);
                                    invalidated = true;
                                }
                                if (!invalidated and was_arg_start and seg_st.pdepth > 0) {
                                    // Walk out through grouping parens & parenthesized ternaries at `arg_start`
                                    // (e.g. `metal::swap((cond ? p : q), r)`, `auto& r{(cond ? p : q)};`).
                                    var chk_d = seg_st.pdepth;
                                    var chk_nxt = nxt;
                                    while (chk_d > 0) {
                                        const bit = if (chk_d <= 64) (@as(u64, 1) << @as(u6, @intCast(chk_d - 1))) else 0;
                                        if (chk_d > 64 or (seg_st.call_mask & bit) != 0) {
                                            if (chk_nxt < full_src.len and (full_src[chk_nxt] == ',' or full_src[chk_nxt] == ')' or full_src[chk_nxt] == ':')) {
                                                atbl.recordUnknown(tok);
                                                invalidated = true;
                                            }
                                            break;
                                        }
                                        if ((seg_st.group_arg_mask & bit) != 0 and chk_nxt < full_src.len) {
                                            if (full_src[chk_nxt] == ')') {
                                                chk_d -= 1;
                                                chk_nxt = skipWsAndComments(full_src, chk_nxt + 1, full_src.len);
                                                continue;
                                            }
                                            if (full_src[chk_nxt] == ':') {
                                                if (skipTernaryFalseBranchToCloseParen(full_src, chk_nxt)) |cp| {
                                                    chk_d -= 1;
                                                    chk_nxt = skipWsAndComments(full_src, cp + 1, full_src.len);
                                                    continue;
                                                }
                                            }
                                        }
                                        break;
                                    }
                                    if (!invalidated and chk_d == 0 and in_brace_init and
                                        chk_nxt < full_src.len and (full_src[chk_nxt] == ',' or full_src[chk_nxt] == '}' or full_src[chk_nxt] == ':'))
                                    {
                                        atbl.recordUnknown(tok);
                                        invalidated = true;
                                    }
                                }
                                if (!invalidated) {
                                    // Per-unwrap `crossed_deref`: `*(device uint4*)(out_ptr) = ...` crosses a
                                    // dereference paren (pointee write, NOT reassignment), whereas `*(p = x)`
                                    // assigns BEFORE crossing the dereference paren (real reassignment!).
                                    var skipped_rp = false;
                                    var crossed_deref = was_star;
                                    var ad = seg_st.pdepth;
                                    while (nxt < full_src.len) {
                                        if (full_src[nxt] == ')') {
                                            skipped_rp = true;
                                            if (ad > 0) {
                                                const bit = if (ad <= 64) (@as(u64, 1) << @as(u6, @intCast(ad - 1))) else 0;
                                                if (ad <= 64 and (seg_st.deref_mask & bit) != 0) crossed_deref = true;
                                                ad -= 1;
                                            }
                                            nxt = skipWsAndComments(full_src, nxt + 1, full_src.len);
                                            continue;
                                        }
                                        if (full_src[nxt] == ':' and ad > 0) {
                                            if (skipTernaryFalseBranchToCloseParen(full_src, nxt)) |cp| {
                                                skipped_rp = true;
                                                const bit = if (ad <= 64) (@as(u64, 1) << @as(u6, @intCast(ad - 1))) else 0;
                                                if (ad <= 64 and (seg_st.deref_mask & bit) != 0) crossed_deref = true;
                                                ad -= 1;
                                                nxt = skipWsAndComments(full_src, cp + 1, full_src.len);
                                                continue;
                                            }
                                        }
                                        break;
                                    }
                                    if (!crossed_deref) {
                                        if (nxt < full_src.len and full_src[nxt] == '=' and (nxt + 1 >= full_src.len or full_src[nxt + 1] != '=')) {
                                            if (nxt >= seg_end or seg_st.pdepth > 0 or skipped_rp or seg_st.seen_expr_sep) {
                                                atbl.recordUnknown(tok);
                                            }
                                        } else if (nxt + 1 < full_src.len and (full_src[nxt] == '+' or full_src[nxt] == '-') and full_src[nxt + 1] == '=') {
                                            // Catch pointer-difference re-basing via compound assignment (`p += (x - out);`, `(cond ? p : q) += (x - out);`).
                                            const bnd = findStatementBounds(full_src, seg_start + is_s, nxt + 2);
                                            if (hasSuspiciousPointerOffset(full_src, nxt + 2, bnd.end, output_names, atbl, write_macros)) {
                                                atbl.recordUnknown(tok);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (shape_scan_code) if (shape_infos) |sis| {
                if (std.mem.endsWith(u8, tok, "_shape")) {
                    const base = tok[0 .. tok.len - "_shape".len];
                    for (input_names, 0..) |in_nm, ii| {
                        if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_shape = true;
                    }
                } else if (std.mem.endsWith(u8, tok, "_strides")) {
                    const base = tok[0 .. tok.len - "_strides".len];
                    for (input_names, 0..) |in_nm, ii| {
                        if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_strides = true;
                    }
                } else if (std.mem.endsWith(u8, tok, "_ndim")) {
                    const base = tok[0 .. tok.len - "_ndim".len];
                    for (input_names, 0..) |in_nm, ii| {
                        if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_ndim = true;
                    }
                }
            };
            if (!do_cast_scan) continue;
            if (write_macros) |wmt| {
                if (wmt.lookup(tok)) |wm| {
                    if (wm.saw_inplace_state) out.saw_inplace_state = true;
                    if (wm.saw_inplace_ident) out.saw_inplace_ident = true;
                    if (wm.uses_output_name) {
                        out.saw_output_cast = true;
                        if (in_header_code) {
                            // Header helper functions have their own parameter names and cannot
                            // reference kernel output bindings via a deferred macro.
                            out.mask = 0xFFFF_FFFF;
                            return true;
                        }
                    }
                    if (wm.fixed_mask != 0) {
                        out.mask |= wm.fixed_mask;
                        if (out.mask == 0xFFFF_FFFF) return true;
                    }
                    if (wm.is_object_macro) {
                        continue;
                    }
                    const lp = skipWsAndComments(full_src, seg_start + ci, full_src.len);
                    if (lp >= full_src.len or full_src[lp] != '(') {
                        out.mask = 0xFFFF_FFFF;
                        return true;
                    }
                    const rp = findMatchingCloseParen(full_src, lp, 2048) orelse {
                        out.mask = 0xFFFF_FFFF;
                        return true;
                    };
                    var call_args: [31]MacroCallArg = @splat(.{});
                    if (wm.param_count == 0) {
                        if (skipWsAndComments(full_src, lp + 1, rp) != rp) {
                            out.mask = 0xFFFF_FFFF;
                            return true;
                        }
                    } else {
                        const n_args = splitMacroCallArgs(full_src, lp + 1, rp, &call_args) orelse {
                            out.mask = 0xFFFF_FFFF;
                            return true;
                        };
                        if (n_args != wm.param_count) {
                            out.mask = 0xFFFF_FFFF;
                            return true;
                        }
                    }
                    // Suppress call-ref invalidation ONLY for this write-macro's own `(` AND only when
                    // the macro body never mutates/rebinds its parameters.
                    seg_st.next_paren_is_wm = (wm.mutates_param_mask == 0);
                    // Pre-apply any alias invalidations inside the call arguments (e.g.
                    // `STORE(p, (metal::swap(p, q), 1.0f))` or `STORE(p, (p = x, 1.0f))`) BEFORE
                    // attributing `wm.reqs` against `aliases`.
                    if (aliases) |atbl| {
                        if (wm.reqs.len > 0 and lp + 1 < rp) {
                            var pre_st: CodeSegState = .{
                                .pdepth = 1,
                                .call_mask = if (wm.mutates_param_mask != 0) 1 else 0,
                                .arg_start = true,
                            };
                            var pre_out: ScanResult = .{};
                            if (scanCodeSegment(full_src, lp + 1, rp, input_names, output_names, macro_params, atbl, null, null, false, in_header_code, true, null, false, &pre_st, &pre_out)) {
                                out.mask = 0xFFFF_FFFF;
                                return true;
                            }
                        }
                    }
                    for (wm.reqs.items[0..wm.reqs.len]) |req| {
                        if (in_header_code and req.has_fixed_io) {
                            out.mask = 0xFFFF_FFFF;
                            return true;
                        }
                        var req_matched_io = req.has_fixed_io;
                        var outer_param_mask: u32 = 0;
                        var pi: usize = 0;
                        while (pi < wm.param_count) : (pi += 1) {
                            if ((req.param_mask & (@as(u32, 1) << @as(u5, @intCast(pi)))) != 0) {
                                scanCastOperandPart(
                                    full_src,
                                    call_args[pi].s,
                                    call_args[pi].e,
                                    false,
                                    input_names,
                                    output_names,
                                    macro_params,
                                    aliases,
                                    write_macros,
                                    &req_matched_io,
                                    if (macro_cast_reqs != null) &outer_param_mask else null,
                                    out,
                                );
                                if (out.mask == 0xFFFF_FFFF) return true;
                            }
                        }
                        if (outer_param_mask != 0) {
                            if (macro_cast_reqs) |reqs| {
                                reqs.add(outer_param_mask, req_matched_io);
                                if (reqs.overflowed) {
                                    out.mask = 0xFFFF_FFFF;
                                    return true;
                                }
                            } else {
                                out.mask = 0xFFFF_FFFF;
                                return true;
                            }
                        } else if (!req_matched_io) {
                            out.mask = 0xFFFF_FFFF;
                            return true;
                        }
                    }
                    // Continue scanning inside the macro arguments so nested casts / macro calls are also checked.
                    continue;
                }
            }
            if (std.mem.eql(u8, tok, "const_cast")) {
                out.mask = 0xFFFF_FFFF;
                return true;
            }
            if (std.mem.eql(u8, tok, "reinterpret_cast") or std.mem.eql(u8, tok, "static_cast")) {
                const is_reint = std.mem.eql(u8, tok, "reinterpret_cast");
                const rp = skipWsAndComments(full_src, seg_start + ci, full_src.len);
                if (rp < full_src.len and full_src[rp] == '<') {
                    if (findMatchingCloseAngle(full_src, rp, 512)) |close_ang| {
                        if (is_reint) {
                            const rinner = full_src[rp + 1 .. close_ang];
                            const rkind = classifyDeviceCastType(rinner);
                            if (rkind == .mutable or (rkind == .not_device_cast and containsIdentifier(rinner, "device"))) {
                                const arg_p = skipWsAndComments(full_src, close_ang + 1, full_src.len);
                                if (arg_p < full_src.len and full_src[arg_p] == '(') {
                                    const bounds = findStatementBounds(full_src, seg_start + is_s, arg_p + 1);
                                    const rc_end = if (findMatchingCloseParen(full_src, arg_p, 1024)) |rp_end|
                                        @min(bounds.end, rp_end + 1)
                                    else
                                        bounds.end;
                                    attributeCastOperand(full_src, arg_p, rc_end, input_names, output_names, macro_params, aliases, write_macros, macro_cast_reqs, out);
                                    if (out.mask == 0xFFFF_FFFF) return true;
                                } else {
                                    out.mask = 0xFFFF_FFFF;
                                    return true;
                                }
                            }
                        }
                        // Skip `<...>` on same line so `reinterpret_cast<ulong>(out_ptr)` never treats `>` as a call head;
                        // however, reference casts (`static_cast<const device float*&>(p)`) MUST keep `prev_call_head = true`
                        // so `p` is invalidated when passed to a reference cast.
                        if (close_ang < seg_end) {
                            const is_ref_cast = hasTopLevelRefAmp(full_src[rp + 1 .. close_ang]);
                            ci = (close_ang - seg_start) + 1;
                            seg_st.prev_call_head = is_ref_cast;
                            seg_st.prev_brace_init_head = false;
                            continue;
                        }
                    } else if (is_reint) {
                        out.mask = 0xFFFF_FFFF;
                        return true;
                    }
                }
            }
            if (std.mem.eql(u8, tok, "tensor")) {
                const abs_tok_start = seg_start + is_s;
                const tp = skipWsAndComments(full_src, seg_start + ci, full_src.len);
                if (tp < full_src.len and full_src[tp] == '<') {
                    if (findMatchingCloseAngle(full_src, tp, 512)) |close_ang| {
                        const tinfo = firstTemplateArgDeviceInfo(full_src[tp + 1 .. close_ang]);
                        if (tinfo.has_device and !tinfo.has_const) {
                            // Non-const `tensor<device T, ...> var_name(...)`:
                            // Read-only MPP operand views (`tA`, `tB`, `tQ`, `tK`, `tV`, `Qt`) are never
                            // passed to `.store(...)`, `run(..., var)`, or `var[...] = ...` and must not
                            // mark read-only inputs or `const_arena` buffers as written.
                            var after_ang = skipWsAndComments(full_src, close_ang + 1, full_src.len);
                            var var_name: []const u8 = "";
                            if (after_ang < full_src.len and isIdentStart(full_src[after_ang])) {
                                const vs = after_ang;
                                while (after_ang < full_src.len and isIdentByte(full_src[after_ang])) : (after_ang += 1) {}
                                var_name = full_src[vs..after_ang];
                                after_ang = skipWsAndComments(full_src, after_ang, full_src.len);
                            }
                            if (after_ang < full_src.len and (full_src[after_ang] == '(' or full_src[after_ang] == '{')) {
                                const bounds = findStatementBounds(full_src, abs_tok_start, after_ang + 1);
                                const ctx = enclosingContextKind(full_src[bounds.start..abs_tok_start]);
                                const eff_var_name = if (var_name.len > 0) var_name else ctx.last_assigned_var;
                                const is_written = in_macro_body or (eff_var_name.len == 0) or isTensorVarWritten(full_src, eff_var_name, 0);
                                if (!ctx.in_decltype and is_written) {
                                    var arg_start = skipWsAndComments(full_src, after_ang + 1, bounds.end);
                                    if (arg_start < bounds.end and full_src[arg_start] == '(') {
                                        if (findMatchingCloseParen(full_src, arg_start, 512)) |cast_close| {
                                            if (classifyDeviceCastType(full_src[arg_start + 1 .. cast_close]) != .not_device_cast) {
                                                arg_start = cast_close + 1;
                                            }
                                        }
                                    }
                                    attributeCastOperand(full_src, arg_start, bounds.end, input_names, output_names, macro_params, aliases, write_macros, macro_cast_reqs, out);
                                    if (out.mask == 0xFFFF_FFFF) return true;
                                }
                            }
                        }
                    } else {
                        out.mask = 0xFFFF_FFFF;
                        return true;
                    }
                }
            }
            if (std.mem.eql(u8, tok, "INPLACE_STATE")) {
                out.saw_inplace_state = true;
            } else if (std.mem.indexOf(u8, tok, "inplace") != null or std.mem.indexOf(u8, tok, "InPlace") != null) {
                out.saw_inplace_ident = true;
            }
            continue;
        }

        if (ch == '(') {
            if (do_cast_scan) {
                const abs_pos = seg_start + ci;
                if (findMatchingCloseParen(full_src, abs_pos, 512)) |abs_close| {
                    const inner = full_src[abs_pos + 1 .. abs_close];
                    const kind = classifyDeviceCastType(inner);
                    if (kind == .mutable) {
                        const bounds = findStatementBounds(full_src, abs_pos, abs_close + 1);
                        const prefix = full_src[bounds.start..abs_pos];
                        const suffix = full_src[abs_close + 1 .. bounds.end];
                        const ctx = enclosingContextKind(prefix);
                        const is_readonly_tensor_ctor = !in_macro_body and (ctx.tensor_var_name.len > 0) and !isTensorVarWritten(full_src, ctx.tensor_var_name, 0);
                        // Also recognize typedef'd Metal 4 MPP tensor operand views:
                        //   Form A: `w_tensor tW((device T*)x, dextents<...>);` -> 2 identifiers before `(`, var is `tW`
                        //   Form B: `auto tW = w_tensor((device T*)x, dextents<...>);` -> plain `=` before tensor alias `w_tensor(`, var is `tW`
                        // Single-identifier calls like `store_tile((device T*)x, dextents<...>, acc);` fail closed (`false`).
                        const is_readonly_typedef_tensor = blk_rt: {
                            if (in_macro_body or sliceHasAssignment(suffix)) break :blk_rt false;
                            const has_extents = (std.mem.indexOf(u8, suffix, "dextents<") != null or
                                std.mem.indexOf(u8, suffix, "extents<") != null or
                                std.mem.indexOf(u8, suffix, "b_extents(") != null or
                                std.mem.indexOf(u8, suffix, "extents_t(") != null);
                            if (!has_extents) break :blk_rt false;
                            // Obtain enclosing call/ctor `(` and comment-free preceding token metadata from
                            // `enclosingContextKind` (rejects `(` or identifiers inside comments, and arg 1+).
                            const lp = ctx.call_open_pos orelse break :blk_rt false;
                            if (ctx.call_name.len == 0) break :blk_rt false;
                            const id1 = ctx.call_name;
                            // Reject anything except whitespace, comments, and grouping `(` between `(` and the cast
                            // (prevents `w_tensor tW(out + ++*(device int*)x, dextents<...>())` bypasses).
                            if (!isOnlyWsCommentsAndOpenParens(prefix, lp + 1, prefix.len)) break :blk_rt false;
                            var tv: []const u8 = "";
                            if (ctx.call_prev_punct == '=') {
                                // Form B: `auto tW = w_tensor(...)` — require plain `=`, tensor alias name, and clean LHS var.
                                if (std.mem.indexOf(u8, id1, "tensor") == null and std.mem.indexOf(u8, id1, "Tensor") == null) break :blk_rt false;
                                if (ctx.call_assigned_var.len == 0) break :blk_rt false;
                                tv = ctx.call_assigned_var;
                            } else if (ctx.call_prev_tok.len > 0) {
                                // Form A: `w_tensor tW(...)` (non-templated typedef tensor declaration).
                                if (isNonTypeKeyword(ctx.call_prev_tok)) {
                                    break :blk_rt false;
                                }
                                tv = id1;
                            } else {
                                break :blk_rt false;
                            }
                            break :blk_rt !isTensorVarWritten(full_src, tv, 0);
                        };
                        const clean_tensor_arg_prefix = if (ctx.tensor_ctor_open_pos) |ctor_lp|
                            isOnlyWsCommentsAndOpenParens(prefix, ctor_lp + 1, prefix.len)
                        else
                            false;
                        const arg_prefix_mut = if (ctx.tensor_ctor_open_pos) |ctor_lp|
                            sliceHasAssignment(prefix[ctor_lp + 1 ..])
                        else if (ctx.call_open_pos) |call_lp|
                            sliceHasAssignment(prefix[call_lp + 1 ..])
                        else
                            false;
                        const is_readonly_ctx = ctx.in_decltype or ((((ctx.in_const_device_tensor or is_readonly_tensor_ctor) and clean_tensor_arg_prefix) or is_readonly_typedef_tensor) and !sliceHasAssignment(suffix) and !arg_prefix_mut);
                        if (!is_readonly_ctx) {
                            attributeCastOperand(full_src, abs_close + 1, bounds.end, input_names, output_names, macro_params, aliases, write_macros, macro_cast_reqs, out);
                            if (out.mask == 0xFFFF_FFFF) return true;
                        }
                        if (abs_close < seg_end) {
                            const is_rc = isRefCastParen(inner);
                            seg_st.prev_is_addr = is_rc;
                            // Preserve `prev_is_star` across a C-style device cast `*(device T*)(out_ptr) = ...`
                            // so `(out_ptr)` inherits `deref_mask` and does not poison `out_ptr` as a reassignment.
                            if (is_rc) seg_st.prev_is_star = false;
                            seg_st.prev_is_value = false;
                            seg_st.prev_call_head = false;
                            seg_st.prev_brace_init_head = false;
                            seg_st.next_paren_is_wm = false;
                            seg_st.arg_start = false;
                            seg_st.prev_was_and_and = false;
                            ci = (abs_close - seg_start) + 1;
                            continue;
                        }
                    }
                }
            }
            if (seg_st.prev_was_and_and) {
                // `if (a && (q = p))`: `&&` before `(` is logical AND, not a forwarding reference declarator.
                seg_st.seen_ref_amp = false;
            }
            const is_call = seg_st.prev_call_head and !seg_st.next_paren_is_wm;
            if (seg_st.pdepth < 64) {
                const bit = @as(u64, 1) << @as(u6, @intCast(seg_st.pdepth));
                if (is_call) seg_st.call_mask |= bit else seg_st.call_mask &= ~bit;
                if (!is_call and seg_st.arg_start) seg_st.group_arg_mask |= bit else seg_st.group_arg_mask &= ~bit;
                if (seg_st.prev_is_star and !is_call) seg_st.deref_mask |= bit else seg_st.deref_mask &= ~bit;
                if (seg_st.prev_is_addr and !is_call) seg_st.addr_paren_mask |= bit else seg_st.addr_paren_mask &= ~bit;
                const is_ref_cast_p = blk_rcp: {
                    if (is_call or seg_st.prev_call_head) break :blk_rcp false;
                    const abs_p = seg_start + ci;
                    if (findMatchingCloseParen(full_src, abs_p, 512)) |cp| {
                        if (isRefCastParen(full_src[abs_p + 1 .. cp])) break :blk_rcp true;
                    }
                    break :blk_rcp false;
                };
                if (is_ref_cast_p) seg_st.ref_cast_mask |= bit else seg_st.ref_cast_mask &= ~bit;
            }
            seg_st.pdepth += 1;
            seg_st.prev_is_addr = false;
            seg_st.prev_is_star = false;
            seg_st.prev_is_value = false;
            seg_st.prev_call_head = false;
            seg_st.prev_brace_init_head = false;
            seg_st.next_paren_is_wm = false;
            seg_st.prev_was_and_and = false;
            // Preserve `prev_ref_lhs_tok` across `(` so `auto (&r) = p;` / `T (&r) = p;` still recognizes `&`.
            seg_st.arg_start = true;
            ci += 1;
            continue;
        }
        seg_st.prev_is_addr = false;
        seg_st.prev_is_star = (ch == '*' and !seg_st.prev_is_value);
        seg_st.prev_is_value = (ch >= '0' and ch <= '9') or ch == ']';
        seg_st.prev_call_head = (ch == '>' or ch == ']');
        seg_st.prev_brace_init_head = (ch == '>' or ch == ']' or ch == '*');
        seg_st.prev_ref_lhs_tok = (ch == '>' or ch == ']' or ch == '*');
        seg_st.prev_was_and_and = false;
        seg_st.next_paren_is_wm = false;
        seg_st.arg_start = false;
        ci += 1;
    }
    return false;
}

/// Scan `src` for non-const device casts / mutable Metal 4 `tensor<device ...>` views in active,
/// non-comment code and active `#define` RHS bodies, setting bit `i` for matching `input_names[i]`
/// and failing closed to `0xFFFF_FFFF` for any unattributed / aliased / macro-parameter write.
/// Respects `#if`/`#elif`/`#else`/`#endif` directives using `macros` populated from `header` + `src`.
fn scanSourceActive(
    src: []const u8,
    input_names: []const []const u8,
    output_names: []const []const u8,
    macros: *MacroTable,
    write_macros: ?*WriteMacroTable,
    unknown_is_zero: bool,
    do_cast_scan: bool,
    shape_infos: ?[]ShapeInfo,
    shape_scan_code: bool,
    is_header: bool,
) ScanResult {
    var out: ScanResult = .{};
    var stack: [64]PpFrame = @splat(.{});
    var depth: usize = 0;
    var seg_st: CodeSegState = .{};
    var aliases: LocalAliasTable = .{};

    if (do_cast_scan and macros.overflowed) {
        out.mask = 0xFFFF_FFFF;
        return out;
    }

    var line_start: usize = 0;
    while (line_start < src.len) {
        var line_nl = std.mem.indexOfScalarPos(u8, src, line_start, '\n') orelse src.len;
        var line_end = if (line_nl < src.len) line_nl + 1 else src.len;
        var line = src[line_start..line_nl];
        const cur_active = (depth == 0) or stack[depth - 1].branch_active;

        // Check whether this line starts a preprocessor directive, skipping leading whitespace
        // and closed `/* ... */` block comments before `#`.
        var is_directive = false;
        var dir_hash_pos: usize = 0;
        {
            var probe_blk = seg_st.in_blk;
            var p: usize = 0;
            while (p < line.len) {
                if (probe_blk) {
                    if (p + 1 < line.len and line[p] == '*' and line[p + 1] == '/') {
                        probe_blk = false;
                        p += 2;
                    } else {
                        p += 1;
                    }
                } else if (line[p] == ' ' or line[p] == '\t' or line[p] == '\r') {
                    p += 1;
                } else if (p + 1 < line.len and line[p] == '/' and line[p + 1] == '*') {
                    probe_blk = true;
                    p += 2;
                } else {
                    break;
                }
            }
            if (!probe_blk and p < line.len and line[p] == '#') {
                is_directive = true;
                dir_hash_pos = p;
                seg_st.in_blk = false;
            }
        }

        if (is_directive) {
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
            var ci = dir_hash_pos + 1;
            while (ci < line.len) {
                if (seg_st.in_blk) {
                    if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                        seg_st.in_blk = false;
                        ci += 2;
                    } else ci += 1;
                } else if (line[ci] == '"' or line[ci] == '\'') {
                    ci = skipQuotedLiteral(line, ci);
                } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') {
                    break;
                } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                    seg_st.in_blk = true;
                    ci += 2;
                } else {
                    ci += 1;
                }
            }

            // Parse directive keyword and rest of line (skipping inline `/* ... */` comments).
            const kw_s = skipInlineWsAndBlockComments(line, dir_hash_pos + 1);
            var kw_e = kw_s;
            while (kw_e < line.len and isIdentByte(line[kw_e])) : (kw_e += 1) {}
            const kw = line[kw_s..kw_e];
            const rest_s = skipInlineWsAndBlockComments(line, kw_e);
            var rest = line[rest_s..];
            // Trim trailing CR/spaces.
            while (rest.len > 0 and (rest[rest.len - 1] == ' ' or rest[rest.len - 1] == '\t' or rest[rest.len - 1] == '\r')) {
                rest = rest[0 .. rest.len - 1];
            }

            if (std.mem.eql(u8, kw, "if")) {
                if (depth >= stack.len) {
                    if (do_cast_scan) {
                        out.mask = 0xFFFF_FFFF;
                        return out;
                    }
                } else {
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
                if (depth >= stack.len) {
                    if (do_cast_scan) {
                        out.mask = 0xFFFF_FFFF;
                        return out;
                    }
                } else {
                    if (!cur_active) {
                        stack[depth] = .{ .parent_active = false, .branch_active = false, .taken_known = true, .uncertain = false };
                    } else if (macros.lookup(mname)) |ent| {
                        if (ent.uncertain) {
                            stack[depth] = .{ .parent_active = true, .branch_active = true, .taken_known = false, .uncertain = true };
                        } else {
                            stack[depth] = .{ .parent_active = true, .branch_active = is_ifdef, .taken_known = is_ifdef, .uncertain = false };
                        }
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
                // Skip backslash-newline line splices (`\` + `\r?\n`) before checking for function-like `(`.
                var after_name = ne;
                while (after_name < rest.len and rest[after_name] == '\\') {
                    var k = after_name + 1;
                    if (k < rest.len and rest[k] == '\r') k += 1;
                    if (k < rest.len and rest[k] == '\n') {
                        after_name = k + 1;
                    } else break;
                }
                const is_func_macro = (after_name < rest.len and rest[after_name] == '(');
                var body_start = after_name;
                var macro_params: []const u8 = "";
                if (is_func_macro) {
                    if (findMatchingCloseParen(rest, after_name, rest.len - after_name)) |rp| {
                        macro_params = rest[after_name + 1 .. rp];
                        body_start = rp + 1;
                    } else if (do_cast_scan) {
                        out.mask = 0xFFFF_FFFF;
                        return out;
                    }
                }
                // Scan active `#define` RHS for `<iname>_shape`/`_strides`/`_ndim` references
                // (e.g. `#define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / TOPK)`).
                if (shape_infos) |sis| {
                    var di: usize = body_start;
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
                                    if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_shape = true;
                                }
                            } else if (std.mem.endsWith(u8, dtok, "_strides")) {
                                const base = dtok[0 .. dtok.len - "_strides".len];
                                for (input_names, 0..) |in_nm, ii| {
                                    if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_strides = true;
                                }
                            } else if (std.mem.endsWith(u8, dtok, "_ndim")) {
                                const base = dtok[0 .. dtok.len - "_ndim".len];
                                for (input_names, 0..) |in_nm, ii| {
                                    if (ii < sis.len and std.mem.eql(u8, base, in_nm)) sis[ii].has_ndim = true;
                                }
                            }
                            continue;
                        }
                        di += 1;
                    }
                }
                var any_uncertain = false;
                for (stack[0..depth]) |fr| {
                    if (fr.uncertain) {
                        any_uncertain = true;
                        break;
                    }
                }
                // Scan active `#define` RHS body for non-const device casts / mutable tensor views
                // (catches macro-wrapped in-place writes like `dsv41_hc_expand_norm_into` and
                // defers function-like write macros like `H4_M17_STORE2(Y_PTR_, OFF_, ...)` to call sites).
                if (do_cast_scan) {
                    if (any_uncertain and mname.len > 0) {
                        if (write_macros) |wmt| {
                            if (wmt.lookup(mname) != null) {
                                out.mask = 0xFFFF_FFFF;
                                return out;
                            }
                        }
                    }
                    var macro_reqs: MacroCastReqList = .{};
                    const parsed_params = if (is_func_macro) parseMacroParams(macro_params) else ParsedMacroParams{};
                    const body = if (body_start < rest.len) rest[body_start..] else "";
                    const body_has_tp = sliceHasTokenPaste(body);
                    const can_defer = !any_uncertain and mname.len > 0 and
                        write_macros != null and (!is_func_macro or parsed_params.valid) and
                        !body_has_tp;
                    if (body_has_tp) if (write_macros) |wmt| {
                        // A `##` token-pasting macro defined while a matching deferred write macro is
                        // active could synthesize and invoke that write macro undetected: fail closed.
                        const cand_db: ActiveDefineBody = .{
                            .name = mname,
                            .params = if (is_func_macro) macro_params else "",
                            .body = body,
                            .has_token_paste = true,
                            .active = true,
                        };
                        if (wmt.hasConflictingWriteMacroForPaste(cand_db)) {
                            out.mask = 0xFFFF_FFFF;
                            return out;
                        }
                    };
                    var macro_out: ScanResult = .{};
                    if (body.len > 0) {
                        var macro_seg_st: CodeSegState = .{};
                        const hit_fc = scanCodeSegment(
                            body,
                            0,
                            body.len,
                            input_names,
                            output_names,
                            macro_params,
                            null,
                            write_macros,
                            if (can_defer and is_func_macro and parsed_params.len > 0) &macro_reqs else null,
                            true,
                            false,
                            true,
                            null,
                            false,
                            &macro_seg_st,
                            if (can_defer) &macro_out else &out,
                        );
                        if (!can_defer and hit_fc) {
                            return out;
                        }
                    }
                    if (!any_uncertain and mname.len > 0) {
                        if (write_macros) |wmt| {
                            const has_deferred_effect = can_defer and (macro_reqs.len > 0 or macro_out.mask != 0 or macro_out.saw_inplace_state or macro_out.saw_inplace_ident or macro_out.saw_output_cast);
                            if (has_deferred_effect) {
                                // Fail closed if any earlier active `#define` body already referenced `mname`
                                // OR defines a `##` token-pasting macro that could synthesize `mname`.
                                if (wmt.isReferencedInEarlierDefine(mname) or wmt.hasConflictingTokenPasteFor(mname)) {
                                    out.mask = 0xFFFF_FFFF;
                                    return out;
                                }
                                const mut_mask = if (is_func_macro) computeMacroMutatedParams(body, macro_params) else 0;
                                wmt.define(
                                    mname,
                                    if (is_func_macro) parsed_params.len else 0,
                                    !is_func_macro,
                                    macro_reqs,
                                    macro_out.mask,
                                    mut_mask,
                                    macro_out.saw_inplace_state,
                                    macro_out.saw_inplace_ident,
                                    macro_out.saw_output_cast,
                                );
                                if (wmt.overflowed) {
                                    out.mask = 0xFFFF_FFFF;
                                    return out;
                                }
                            } else {
                                wmt.undef(mname);
                            }
                        }
                    }
                    if (mname.len > 0) {
                        if (write_macros) |wmt| {
                            wmt.recordDefineBody(mname, if (is_func_macro) macro_params else "", body, any_uncertain);
                        }
                    }
                }
                if (mname.len > 0) {
                    if (any_uncertain) {
                        // A macro defined inside an uncertain `#if` branch may or may not be defined
                        // at compile time: mark it uncertain so later `#ifndef` / `!defined(...)` stay conservative.
                        macros.defineUncertain(mname);
                    } else if (is_func_macro) {
                        // Record function-like macros as defined (non-integer) so `#ifdef FOO`
                        // and `#if defined(FOO)` evaluate true instead of pruning active branches.
                        macros.define(mname, null);
                    } else {
                        var val_slice = rest[after_name..];
                        while (val_slice.len > 0 and (val_slice[0] == ' ' or val_slice[0] == '\t')) val_slice = val_slice[1..];
                        if (val_slice.len == 0) {
                            macros.defineWithDep(mname, 1, false);
                        } else {
                            // Never fold unresolved identifiers to 0 when caching `#define` values:
                            // C/MSL evaluates macros lazily at `#if` time, so forward-referenced or
                            // later-redefined dependencies must stay unresolved (`int_val = null`).
                            const ev = evalPpExprTracked(val_slice, macros, false);
                            macros.defineWithDep(mname, ev.val, ev.referenced_macro);
                        }
                    }
                    if (do_cast_scan and macros.overflowed) {
                        out.mask = 0xFFFF_FFFF;
                        return out;
                    }
                }
            } else if (std.mem.eql(u8, kw, "undef") and cur_active) {
                var ne: usize = 0;
                while (ne < rest.len and isIdentByte(rest[ne])) : (ne += 1) {}
                if (ne > 0) {
                    var any_uncertain = false;
                    for (stack[0..depth]) |fr| {
                        if (fr.uncertain) {
                            any_uncertain = true;
                            break;
                        }
                    }
                    if (any_uncertain) {
                        macros.defineUncertain(rest[0..ne]);
                    } else {
                        macros.undef(rest[0..ne]);
                        if (write_macros) |wmt| {
                            wmt.undef(rest[0..ne]);
                            wmt.undefDefineBody(rest[0..ne]);
                        }
                    }
                }
            }
        } else {
            if (!cur_active or (!do_cast_scan and (!shape_scan_code or shape_infos == null))) {
                // Only maintain block-comment state across skipped lines.
                var ci: usize = 0;
                while (ci < line.len) {
                    if (seg_st.in_blk) {
                        if (ci + 1 < line.len and line[ci] == '*' and line[ci + 1] == '/') {
                            seg_st.in_blk = false;
                            ci += 2;
                        } else ci += 1;
                    } else if (line[ci] == '"' or line[ci] == '\'') {
                        ci = skipQuotedLiteral(line, ci);
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') {
                        break;
                    } else if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                        seg_st.in_blk = true;
                        ci += 2;
                    } else {
                        ci += 1;
                    }
                }
            } else {
                // C++ helper functions in `desc.header` have their own parameter names and cannot
                // reference kernel output bindings (only `#define` bodies above can); pass `&.{}`
                // for non-macro header code so helper parameters named `out` fail closed.
                const code_out_names = if (is_header) &[_][]const u8{} else output_names;
                if (scanCodeSegment(src, line_start, line_nl, input_names, code_out_names, "", &aliases, write_macros, null, false, is_header, do_cast_scan, shape_infos, shape_scan_code, &seg_st, &out)) {
                    if (std.c.getenv("QUICKSILVER_GRAPH_DEBUG") != null) {
                        const snippet = line[0..@min(line.len, 140)];
                        const pk_info = aliases.lookup("pk_b");
                        std.debug.print("[qs-ck-dbg-line] fail-closed at: {s} (aliases_len={d} pk_b={any})\n", .{ snippet, aliases.len, pk_info });
                    }
                    return out;
                }
            }
        }
        line_start = line_end;
    }
    if (do_cast_scan and macros.overflowed) {
        out.mask = 0xFFFF_FFFF;
    }
    return out;
}

/// Parse explicit `// @qs_write_inputs: name1, name2` (or `none` / empty for 0) comment annotations
/// from `header` and `source`. Returns `null` if no annotation is present; fails closed to
/// `0xFFFF_FFFF` if an unknown input name or index >= 31 is referenced.
fn parseWriteInputsAnnotationInText(text: []const u8, input_names: []const []const u8, found: *bool, mask: *u32) void {
    const tag = "@qs_write_inputs:";
    var in_blk = false;
    var pos: usize = 0;
    while (pos < text.len) {
        const nl = std.mem.indexOfScalarPos(u8, text, pos, '\n') orelse text.len;
        const line = text[pos..nl];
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
            if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '*') {
                in_blk = true;
                ci += 2;
                continue;
            }
            if (ci + 1 < line.len and line[ci] == '/' and line[ci + 1] == '/') {
                const comment = std.mem.trim(u8, line[ci + 2 ..], " \t\r");
                if (std.mem.startsWith(u8, comment, tag)) {
                    found.* = true;
                    const body = std.mem.trim(u8, comment[tag.len..], " \t\r");
                    var it = std.mem.tokenizeAny(u8, body, ", \t\r");
                    while (it.next()) |tok| {
                        if (std.ascii.eqlIgnoreCase(tok, "none")) continue;
                        if (std.mem.eql(u8, tok, "*") or std.ascii.eqlIgnoreCase(tok, "all")) {
                            mask.* = 0xFFFF_FFFF;
                            continue;
                        }
                        var matched = false;
                        for (input_names, 0..) |in_nm, ii| {
                            if (std.mem.eql(u8, tok, in_nm)) {
                                if (ii >= 31) {
                                    mask.* = 0xFFFF_FFFF;
                                } else {
                                    mask.* |= (@as(u32, 1) << @as(u5, @intCast(ii)));
                                }
                                matched = true;
                                break;
                            }
                        }
                        if (!matched) {
                            mask.* = 0xFFFF_FFFF;
                        }
                    }
                }
                break;
            }
            ci += 1;
        }
        pos = if (nl < text.len) nl + 1 else text.len;
    }
}

fn parseWriteInputsAnnotation(header: []const u8, source: []const u8, input_names: []const []const u8) ?u32 {
    var found = false;
    var mask: u32 = 0;
    parseWriteInputsAnnotationInText(header, input_names, &found, &mask);
    parseWriteInputsAnnotationInText(source, input_names, &found, &mask);
    return if (found) mask else null;
}

fn stateInOrAllMask(input_names: []const []const u8) u32 {
    var ip_mask: u32 = 0;
    for (input_names, 0..) |in_nm, ii| {
        if (std.mem.eql(u8, in_nm, "state_in")) {
            if (ii >= 31) return 0xFFFF_FFFF;
            ip_mask |= (@as(u32, 1) << @as(u5, @intCast(ii)));
        }
    }
    return if (ip_mask == 0) 0xFFFF_FFFF else ip_mask;
}

pub fn computeWriteInMask(source: []const u8, input_names: []const []const u8) u32 {
    if (parseWriteInputsAnnotation("", source, input_names)) |ann_mask| {
        return ann_mask;
    }
    var macros: MacroTable = .{};
    var write_macros: WriteMacroTable = .{};
    seedPreludeMacros(&macros);
    const res = scanSourceActive(source, input_names, &.{}, &macros, &write_macros, false, true, null, false, false);
    var mask = res.mask;
    if (mask == 0xFFFF_FFFF or macros.overflowed or write_macros.overflowed) return 0xFFFF_FFFF;
    const inplace_zero = if (macros.lookup("INPLACE_STATE")) |e| (e.int_val != null and e.int_val.? == 0) else false;
    if ((res.saw_inplace_state and !inplace_zero) or res.saw_inplace_ident) {
        mask |= stateInOrAllMask(input_names);
    }
    return mask;
}

/// Resolve the effective writable-input mask for `desc`:
/// 1. Explicit `desc.write_in_mask` when provided.
/// 2. Explicit `// @qs_write_inputs: ...` annotation in `desc.header` / `desc.source`.
/// 3. Strictly fail-closed static scan (`computeWriteInMaskDesc`).
pub fn effectiveWriteInMask(desc: KernelDesc) u32 {
    return computeWriteInMaskDesc(desc);
}

/// Full `KernelDesc` variant respecting `desc.write_in_mask` and `// @qs_write_inputs:` first,
/// otherwise scanning the complete translation unit (`PRELUDE_MSL` + `desc.header` + `desc.source`,
/// falling back to `unknown_is_zero = false` if a local `#include "..."` is present) and failing
/// closed to `0xFFFF_FFFF` on any unattributed mutable device cast or overflow.
pub fn computeWriteInMaskDesc(desc: KernelDesc) u32 {
    if (desc.write_in_mask) |explicit_mask| return explicit_mask;
    if (parseWriteInputsAnnotation(desc.header, desc.source, desc.input_names)) |ann_mask| {
        return ann_mask;
    }
    const unknown_is_zero = !hasLocalIncludeDirective(desc.header) and !hasLocalIncludeDirective(desc.source);
    var macros: MacroTable = .{};
    var write_macros: WriteMacroTable = .{};
    seedPreludeMacros(&macros);
    const hdr_res = scanSourceActive(desc.header, desc.input_names, desc.output_names, &macros, &write_macros, unknown_is_zero, true, null, false, true);
    if (hdr_res.mask == 0xFFFF_FFFF or macros.overflowed or write_macros.overflowed) {
        if (std.c.getenv("QUICKSILVER_GRAPH_DEBUG") != null) {
            std.debug.print("[qs-ck-dbg] kernel={s} write_in_mask=0xffffffff (hdr=0x{x} m_ovf={} wm_ovf={})\n", .{
                desc.name, hdr_res.mask, macros.overflowed, write_macros.overflowed,
            });
        }
        return 0xFFFF_FFFF;
    }
    const src_res = scanSourceActive(desc.source, desc.input_names, desc.output_names, &macros, &write_macros, unknown_is_zero, true, null, false, false);
    if (src_res.mask == 0xFFFF_FFFF or macros.overflowed or write_macros.overflowed) {
        if (std.c.getenv("QUICKSILVER_GRAPH_DEBUG") != null) {
            std.debug.print("[qs-ck-dbg] kernel={s} write_in_mask=0xffffffff (src=0x{x} m_ovf={} wm_ovf={})\n", .{
                desc.name, src_res.mask, macros.overflowed, write_macros.overflowed,
            });
        }
        return 0xFFFF_FFFF;
    }

    var mask = hdr_res.mask | src_res.mask;
    const inplace_zero = if (macros.lookup("INPLACE_STATE")) |e| (e.int_val != null and e.int_val.? == 0) else false;
    const inplace_macro_on = if (macros.lookup("INPLACE_STATE")) |e| (e.int_val == null or e.int_val.? != 0) else false;
    const name_inplace = (std.mem.indexOf(u8, desc.name, "inplace") != null) or
        (std.mem.indexOf(u8, desc.name, "InPlace") != null);
    if (inplace_macro_on or ((hdr_res.saw_inplace_state or src_res.saw_inplace_state) and !inplace_zero) or
        hdr_res.saw_inplace_ident or src_res.saw_inplace_ident or name_inplace)
    {
        mask |= stateInOrAllMask(desc.input_names);
    }
    if (mask != 0 and std.c.getenv("QUICKSILVER_GRAPH_DEBUG") != null) {
        std.debug.print("[qs-ck-dbg] kernel={s} write_in_mask=0x{x} (hdr=0x{x} src=0x{x} ip={}/{})\n", .{
            desc.name, mask, hdr_res.mask, src_res.mask, inplace_macro_on, name_inplace,
        });
    }
    return mask;
}

/// Fast-path dispatch for a pre-cached `Pipeline` and precomputed `shape_infos` (zero allocations),
/// binding inputs read-only (`setTensorReadOnly`) unless their bit is set in `write_in_mask`.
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
    write_in_mask: u32,
) Error!void {
    if (shape_infos.len < inputs.len) return Error.InvalidShape;
    if (init_value) |iv| {
        for (outputs) |out_t| {
            try ops_mod.fillAny(dev, cache, enc, out_t, iv);
        }
        // During ReplayGraph capture (`enc.recorder != null`), `replay.zig` tracks WAW edges
        // between `fillAny` (writing each `out_t`) and this dispatch (writing each `out_t`),
        // inserting only the local fill -> kernel edge instead of a full-graph fence.
        // On serial tracked encoders (`!enc.needs_explicit_barriers`), Metal orders dispatches automatically.
        if (enc.recorder == null and enc.needs_explicit_barriers) enc.memoryBarrierBuffers();
    }
    enc.setPipeline(pso);
    var slot: u32 = 0;
    for (inputs, 0..) |in_t, i| {
        const is_in_write = (i >= 31) or (((write_in_mask >> @as(u5, @intCast(i))) & 1) != 0);
        if (is_in_write) {
            try enc.setTensor(in_t, slot);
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
    try enc.dispatchThreads(grid_threads, tg_threads);
}

/// Fast-path dispatch for a pre-cached `Pipeline` and precomputed `shape_infos` (zero allocations).
/// Conservatively binds all inputs read-write (`write_in_mask = 0xFFFF_FFFF`); use `dispatchPsoRw`
/// with `computeWriteInMask` / `computeWriteInMaskDesc` for concurrent `ReplayGraph` scheduling.
pub fn dispatchPso(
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
    return dispatchPsoRw(
        dev,
        cache,
        enc,
        pso,
        shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        init_value,
        0xFFFF_FFFF,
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
    var gen = try generateSource(allocator, desc, inputs, outputs, template_args);
    defer gen.deinit(allocator);

    const pso: Pipeline = try cache.getOrCompile(dev, gen.source, gen.fn_name_z, desc.math_mode);
    const write_in_mask = effectiveWriteInMask(desc);
    return dispatchPsoRw(
        dev,
        cache,
        enc,
        pso,
        gen.shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        init_value,
        write_in_mask,
    );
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

test "computeWriteInMaskDesc eliminates false positives while catching real in-place writes" {
    // 1. Metal 4 tensor view ctors: read-only MPP operand views (`tW`, `tB`, `tA`, `tQ` never
    //    passed to `.store(...)` / `.run(..., var)` / `var[...]=`) stay read-only (`0`), while
    //    any written `tensor<device ...> tDst` (`acc.store(tDst)`) is caught accurately!
    const tensor_src =
        \\using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
        \\w_tensor tW((device int8_t*)down_q + off, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
        \\b_tensor tB((device int8_t*)wq + off, b_extents(), array<int, 2>{1, K});
        \\auto c0 = decltype(mat_i8_t((device int8_t*)up_q, dextents<int32_t, 2>(K, BN)));
        \\const device bfloat* p = (device const bfloat*)x_rot;
    ;
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "test_tensor_views",
        .input_names = &.{ "down_q", "wq", "up_q", "x_rot" },
        .output_names = &.{"out"},
        .source = tensor_src,
    }));
    const written_tensor_src =
        \\tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)x, dextents<int32_t, 2>(K, M));
        \\tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tDst((device bfloat*)dst_pool, dextents<int32_t, 2>(N, M));
        \\acc.store(tDst);
    ;
    try std.testing.expectEqual(@as(u32, 0b0010), computeWriteInMaskDesc(.{
        .name = "test_written_tensor_view",
        .input_names = &.{ "x", "dst_pool" },
        .output_names = &.{"out"},
        .source = written_tensor_src,
    }));
    const const_tensor_src =
        \\auto tA = tensor<const device int8_t, dextents<int32_t, 2>, tensor_inline>((device int8_t*)down_q + off, dextents<int32_t, 2>(K, BN));
        \\auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(out, dextents<int32_t, 2>(M, N));
    ;
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "test_const_tensor_views",
        .input_names = &.{ "down_q", "off" },
        .output_names = &.{"out"},
        .source = const_tensor_src,
    }));

    // 2. Inactive `#if` / `#elif` branches writing outputs that are inputs in the active mode must NOT mark inputs writable.
    const multimode_src =
        \\#if HC_MODE == 1
        \\*(device vec<bfloat, 4>*)(n4 + off) = out0;
        \\*(device float4*)(inv_rms + m) = v;
        \\*(device vec<bfloat, 4>*)(h_next + off) = w0;
        \\#elif HC_MODE == 2
        \\const float xv = float(n4[idx]) * inv_rms[m];
        \\#elif HC_MODE == 6
        \\a_tensor tX0((device int8_t*)act_q, dextents<int32_t, 2>(256, 32), array<int32_t, 2>({1, 256}));
        \\#endif
    ;
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "hc_mode2",
        .input_names = &.{ "n4", "inv_rms", "h_next", "act_q" },
        .output_names = &.{"inj"},
        .source = multimode_src,
        .header = "#define HC_MODE 2\n",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "hc_mode6",
        .input_names = &.{ "n4", "inv_rms", "h_next", "act_q" },
        .output_names = &.{"mixed"},
        .source = multimode_src,
        .header = "#define HC_MODE 6\n",
    }));
    // When HC_MODE == 1 IS active, writes to `n4`, `inv_rms`, `h_next` ARE detected (bits 0, 1, 2 = 0b0111).
    try std.testing.expectEqual(@as(u32, 0b0111), computeWriteInMaskDesc(.{
        .name = "hc_mode1",
        .input_names = &.{ "n4", "inv_rms", "h_next", "act_q" },
        .output_names = &.{"out"},
        .source = multimode_src,
        .header = "#define HC_MODE 1\n",
    }));

    // 3. Real in-place writes (`kv_pool`, `dst_pool`, `const_cast`, `INPLACE_STATE`) are strictly caught.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "kv_scatter",
        .input_names = &.{ "kv_pool", "src_k" },
        .output_names = &.{"dummy"},
        .source = "((device T*)kv_pool)[dst_idx] = src_k[src_off];",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "const_cast_write",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "const_cast<device float*>(x)[0] = 1.0f;",
    }));
    // Comments mentioning `(device T*)x`, `const_cast`, or `InPlace` must NOT cause false positives.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "comment_only",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "// tileInPlace: ((device T*)x)[0] = 1; const_cast\n/* (device T*)x = 0; */\n",
    }));

    // 4. Hardened cast parser catches `&buf[idx]`, multi-line `(device\n T*)`, `reinterpret_cast<device T*>`, and `inplace` ident.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "addr_cast",
        .input_names = &.{ "kv_pool", "src_k" },
        .output_names = &.{"dummy"},
        .source = "*(device float*)(&kv_pool[dst_idx]) = src_k[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0b0010), computeWriteInMaskDesc(.{
        .name = "multiline_cast",
        .input_names = &.{ "a", "b" },
        .output_names = &.{"out"},
        .source = "((device\n  float*)(off + b))[0] = a[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "reinterpret_device_write",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "reinterpret_cast<device float*>(x)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "reinterpret_device_output_safe",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "reinterpret_cast<device float*>(y)[0] = x[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "reinterpret_const_device_read",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "y[0] = reinterpret_cast<const device float*>(x)[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "inplace_ident_fallback",
        .input_names = &.{"buf"},
        .output_names = &.{"out"},
        .source = "const int do_inplace = 1; out[0] = buf[0];",
    }));

    // 5. P0-1: active `#define` macro RHS casts & `WriteMacroTable` call-site attribution.
    try std.testing.expectEqual(@as(u32, 0b0010), computeWriteInMaskDesc(.{
        .name = "macro_param_write_exact",
        .input_names = &.{ "x", "h_next" },
        .output_names = &.{"out"},
        .header = "#define STORE_V(dst, i, v) do { ((device float*)(dst))[(i)] = (v); } while (0)\n",
        .source = "STORE_V(h_next, 0, x[0]);",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "macro_param_write_output_only",
        .input_names = &.{ "x", "h_next" },
        .output_names = &.{"out"},
        .header = "#define STORE_V(dst, i, v) do { *(device uint*)((dst) + (i)) = (v); } while (0)\n",
        .source = "STORE_V(out, size_t(0) + size_t(1), x[0]);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "macro_param_write_unknown_fail_closed",
        .input_names = &.{ "x", "h_next" },
        .output_names = &.{"out"},
        .header = "#define STORE_V(dst, i, v) do { ((device float*)(dst))[(i)] = (v); } while (0)\n",
        .source = "STORE_V(unknown_ptr, 0, x[0]);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "macro_param_write_arity_mismatch",
        .input_names = &.{ "x", "h_next" },
        .output_names = &.{"out"},
        .header = "#define STORE_V(dst, i, v) do { ((device float*)(dst))[(i)] = (v); } while (0)\n",
        .source = "STORE_V(out, 0);",
    }));
    try std.testing.expectEqual(@as(u32, 0b0010), computeWriteInMaskDesc(.{
        .name = "macro_direct_input_write",
        .input_names = &.{ "x", "h_next" },
        .output_names = &.{"out"},
        .header = "#define STORE_H(i, v) (((device float*)h_next)[(i)] = (v))\n",
        .source = "STORE_H(0, x[0]);",
    }));
    // Macro param shadowing an output name must still attribute the actual argument (`x`, bit 0).
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "macro_param_shadows_output",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE_ANY(out, v) (((device float*)(out))[0] = (v))\n",
        .source = "STORE_ANY(x, 1.0f);",
    }));
    // Forward-referenced and redefined write macros must fail closed.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "macro_forward_ref_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header =
        \\#define OUTER(P_) INNER(P_)
        \\#define INNER(Q_) (*(device float*)(Q_) = 1.0f)
        ,
        .source = "OUTER(x);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "macro_redef_after_outer_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header =
        \\#define INNER(A_, B_) (*(device float*)(A_) = 1.0f)
        \\#define OUTER(P_, Q_) INNER(P_, Q_)
        \\#define INNER(A_, B_) (*(device float*)(B_) = 1.0f)
        ,
        .source = "OUTER(out, x);",
    }));
    // Block comment containing `)` inside macro param list must not bypass shadowing check.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "macro_param_comment_rparen",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE(/* ) */ out) *(device float*)(out) = 1.0f\n",
        .source = "STORE(x);",
    }));
    // Block comment mentioning output in param list must not spuriously fail closed.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "macro_param_comment_mention_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE(/* out */ p) *(device float*)(out) = (p)\n",
        .source = "STORE(x[0]);",
    }));
    // `##` token pasting and newline/comment after `.`/`->` must fail closed.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "token_paste_in_cast_fail_closed",
        .input_names = &.{"out_in"},
        .output_names = &.{"out"},
        .header = "#define STORE(V) *(device float*)(out##_in) = (V)\n",
        .source = "STORE(1.0f);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "member_newline_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "*(device float*)(s.\nout) = x[0];",
    }));
    // `++`/`--` mutations inside tensor/typedef-tensor ctors and multi-arg context leak must be caught.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "tensor_ctor_plusplus_arg0",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tW(out + ++*(device int*)x, dextents<int32_t, 2>(4, 4));",
    }));
    // `++` in arg 1 triggers `sliceHasAssignment(suffix)`, failing closed on arg 0 (`x`) as well as `y` (`0b0011`).
    try std.testing.expectEqual(@as(u32, 0b0011), computeWriteInMaskDesc(.{
        .name = "tensor_ctor_plusplus_arg1",
        .input_names = &.{ "x", "y" },
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tW((device float*)x, ((*(device int*)y)++, 1));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "typedef_tensor_ctor_plusplus_arg0",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "w_tensor tW(out + ++*(device int*)x, dextents<int32_t, 2>(4, 4));",
    }));
    // `H4_M17_STORE2` + `#ifndef H4_WITH_SHARED / #define H4_WITH_SHARED 0` prunes dead `Y_SH` branch cleanly.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "h4_m17_store2_ifndef_default",
        .input_names = &.{ "X_ROT", "SCORES" },
        .output_names = &.{"Y"},
        .source =
        \\#ifndef H4_WITH_SHARED
        \\#define H4_WITH_SHARED 0
        \\#endif
        \\#define H4_M17_STORE2(Y_PTR_, OFF_, O0_, O1_, HAS_N1_) \
        \\  do { *(device uint*)((Y_PTR_) + (OFF_)) = 0u; } while (0)
        \\#if H4_WITH_SHARED == 2
        \\H4_M17_STORE2(Y_SH, 0u, 0.0f, 0.0f, true);
        \\#endif
        \\H4_M17_STORE2(Y, size_t(0), 0.0f, 0.0f, true);
        ,
    }));
    // Re-audit P1-1..P1-5 + P2-1..P2-2 regression gates.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "tensor_ctor_grouped_plusplus",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tW(out + ++*((device int*)x), dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "tensor_ctor_shift_assign",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<const device float, dextents<int32_t, 2>> tW(out + (((device int*)x)[0] <<= 1), dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "typedef_tensor_comment_lparen",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "mutate(// a b(\n(device float*)x, dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "forward_ref_define_pp_expr",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source =
        \\#define DO_WRITE ENABLE_WRITE
        \\#define ENABLE_WRITE 1
        \\#if DO_WRITE
        \\((device float*)x)[0] = 1.0f;
        \\#endif
        ,
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "redefined_dep_pp_expr",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source =
        \\#define MODE 0
        \\#define IS_W (MODE == 1)
        \\#undef MODE
        \\#define MODE 1
        \\#if IS_W
        \\((device float*)x)[0] = 1.0f;
        \\#endif
        ,
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "ternary_cast_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(cond ? out : MY_X) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "output_subscript_offset_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + int(out[0])) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "block_comment_local_include",
        .input_names = &.{ "x", "y" },
        .output_names = &.{"out"},
        .header = "/* c */ #include \"local_cfg.h\"\n",
        .source =
        \\#if UNKNOWN_SWITCH
        \\((device float*)x)[0] = 1.0f;
        \\#endif
        ,
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "backslash_splice_func_macro",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE\\\n(out) *(device float*)(out) = 1.0f\n",
        .source = "STORE(x);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "paren_reassign_output_alias",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out; (p) = x; ((device float*)p)[0] = 1.0f;",
    }));
    // Re-audit 2 regression gates: member/template call inside tensor ctor, comment before call,
    // alias ternary/subscript/comma, directive line splice, `*out` / `(out)[0]`.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "member_call_inside_tensor_ctor",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<const device float, dextents<int32_t, 2>> tW(out + s.mutate((device int*)x), dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "template_call_inside_tensor_ctor",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tW(out + mutate<int>((device int*)x), dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "comment_before_mutate_call",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "// write into x\nmutate((device float*)x, dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_ternary_unknown",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "device float* p = cond ? out : MY_X; ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_readonly_cast_out_subscript",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device float* p = (const device float*)(MY_X + int(out[0])); ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_comma_reassign",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out; p = out + 0, p = x; ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "define_spliced_before_name",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define \\\nSTORE(out) *(device float*)(out) = 1.0f\n",
        .source = "STORE(x);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "deref_out_and_paren_out_subscript",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + *out + (out)[0]) = 1.0f;",
    }));

    // 6. P0-2 fail-closed idioms: local alias (accurate input bit, output-only safe, helper fail-closed),
    //    qualifier order, volatile, comments in cast, reference casts, nested parens, top-level const pointer.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "local_input_alias_exact",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = x; ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "local_output_alias_safe",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "device float* o_ptr = (device float*)out + 4;\n*(device float4*)(o_ptr + 8) = float4(x[0]);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "helper_fn_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "inline void put(const device float* p, float v) { ((device float*)p)[0] = v; }\n",
        .source = "put(x, 1.0f);",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "output_cast_safe",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "((device float4*)out)[0] = float4(x[0]);",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "qualifier_order_and_volatile",
        .input_names = &.{ "dst", "src" },
        .output_names = &.{"out"},
        .source = "((float volatile device /* c */ *)dst)[0] = src[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "reference_cast_and_nested_parens",
        .input_names = &.{ "dst", "src" },
        .output_names = &.{"out"},
        .source = "(device float&)dst[0] = ((device decltype(src[0])*)dst)[1];",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "top_level_const_ptr_cast",
        .input_names = &.{ "dst", "src" },
        .output_names = &.{"out"},
        .source = "((device float* const)dst)[0] = src[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "reinterpret_top_level_const_ptr",
        .input_names = &.{"dst"},
        .output_names = &.{"out"},
        .source = "reinterpret_cast<device float* const>(dst)[0] = 1.0f;",
    }));
    // P2-1: `(device float*) s_dst + soff[0]` marks ONLY `s_dst` (bit 0), NOT `soff` (bit 1).
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "ptr_arith_only_base",
        .input_names = &.{ "s_dst", "soff" },
        .output_names = &.{"out"},
        .source = "auto p = (device float*) s_dst + soff[0]; p[0] = 1.0f;",
    }));

    // 7. P0-3: uncertain compiler/local-include `#if` scans both branches conservatively + leading `/* ... */ #define`.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "builtin_pp_scans_both",
        .input_names = &.{ "x", "y" },
        .output_names = &.{"out"},
        .source =
        \\#if __METAL_VERSION__ >= 320
        \\((device float*)x)[0] = 1.0f;
        \\#else
        \\out[0] = y[0];
        \\#endif
        ,
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "local_include_unknown_pp_scans_both",
        .input_names = &.{ "x", "y" },
        .output_names = &.{"out"},
        .header = "#include \"local_cfg.h\"\n",
        .source =
        \\#if UNKNOWN_SWITCH
        \\((device float*)x)[0] = 1.0f;
        \\#else
        \\out[0] = y[0];
        \\#endif
        ,
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMask(
        \\#if UNKNOWN_SWITCH
        \\((device float*)x)[0] = 1.0f;
        \\#else
        \\out[0] = y[0];
        \\#endif
    , &.{ "x", "y" }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "block_comment_before_define",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "/* hdr */ #define MODE 2\n",
        .source =
        \\#if MODE == 1
        \\((device float*)x)[0] = 1.0f;
        \\#else
        \\out[0] = x[0];
        \\#endif
        ,
    }));

    // 8. Explicit `KernelDesc.write_in_mask` & `// @qs_write_inputs:` override + `generateSource` hygiene.
    try std.testing.expectEqual(@as(u32, 0b0010), effectiveWriteInMask(.{
        .name = "explicit_mask",
        .input_names = &.{ "a", "b" },
        .output_names = &.{"out"},
        .source = "((device float*)a)[0] = 1.0f;",
        .write_in_mask = 0b0010,
    }));
    try std.testing.expectEqual(@as(u32, 0b0010), effectiveWriteInMask(.{
        .name = "annotated_mask",
        .input_names = &.{ "a", "b" },
        .output_names = &.{"out"},
        .source = "// @qs_write_inputs: b\n((device float*)b)[0] = a[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0), effectiveWriteInMask(.{
        .name = "annotated_none",
        .input_names = &.{"a"},
        .output_names = &.{"out"},
        .source = "// @qs_write_inputs: none\nw_tensor t((device int8_t*)a, ext);",
    }));

    // Audit 3 P1-5: name sanitization prevents collisions and comment-only attrs are not injected.
    const t_in = try Tensor.initContiguous(null, 0, null, &.{16}, .float32);
    const t_out = try Tensor.initContiguous(null, 0, null, &.{16}, .float32);
    var gen_dash = try generateSource(std.testing.allocator, .{
        .name = "a-b",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "// thread_position_in_grid in comment\ny[0] = x[0];",
        .write_in_mask = 0b1,
    }, &.{t_in}, &.{t_out}, &.{});
    defer gen_dash.deinit(std.testing.allocator);
    var gen_us = try generateSource(std.testing.allocator, .{
        .name = "a_b",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "y[0] = x[0];",
        .write_in_mask = 0b1,
    }, &.{t_in}, &.{t_out}, &.{});
    defer gen_us.deinit(std.testing.allocator);
    try std.testing.expect(!std.mem.eql(u8, gen_dash.fn_name_z, gen_us.fn_name_z));
    try std.testing.expect(std.mem.indexOf(u8, gen_dash.fn_name_z, "-") == null);
    try std.testing.expect(std.mem.indexOf(u8, gen_dash.source, "[[thread_position_in_grid]]") == null);
    try std.testing.expect(std.mem.indexOf(u8, gen_dash.source, "  device float* x [[buffer(0)]]") != null);

    // P2-2: matched input at index >= 31 fails closed to `0xFFFF_FFFF`.
    var many_inputs: [32][]const u8 = @splat("in_pad");
    many_inputs[31] = "in31";
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "idx31_fail_closed",
        .input_names = &many_inputs,
        .output_names = &.{"out"},
        .source = "((device float*)in31)[0] = 1.0f;",
    }));

    // Clean-gate audit regressions:
    // - `((device float4*)out)[0]` stays attributed to output (0), not falsely treated as scalar `out[0]`.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "paren_cast_out_subscript",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "((device float4*)(out))[0] = float4(x[0]);",
    }));
    // - Ternary / comma / deref `*out` / chained `q = p = x` / comment-separated `& /*c*/ p` aliases fail closed.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_ternary_macro_fail_closed",
        .input_names = &.{ "x", "y" },
        .output_names = &.{"out"},
        .header = "#define MY_Y y\n",
        .source = "device float* p = cond ? x : MY_Y; ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_deref_out_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device float* p = (const device float*)(MY_X + int(*out)); ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_chained_assign_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out; const device float* q = p = x; ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_ternary_assign_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device float* p = out; cond ? p = MY_X : out; ((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_addr_comment_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out; take_ptr(& /* c */ p, x); ((device float*)p)[0] = 1.0f;",
    }));
    // - `1 * mutate(...)`, `s.template mutate(...)`, `0 > mutate(...)`, `do mutate(...)` all fail closed.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "mul_call_inside_const_tensor",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<const device float, dextents<int32_t, 2>> tW(out + 1 * mutate((device int*)x), dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "template_member_call_inside_const_tensor",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<const device float, dextents<int32_t, 2>> tW(out + s.template mutate((device int*)x), dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "gt_call_not_template_decl",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "0 > mutate((device float*)x, dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "do_call_not_typedef_decl",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "do mutate((device float*)x, dextents<int32_t, 2>(4, 4)); while (0);",
    }));

    // Clean-gate audit 2 regressions (Findings 1-6):
    // F1a: comment spoof inside `.store(/* op.load( */ tDst)` must fail closed.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "mpp_store_comment_load_spoof",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tDst((device float*)x, dextents<int32_t, 2>(4, 4));\nacc.store(/* op.load( */ tDst);",
    }));
    // F1b: in-arg subscript write inside `.load(tDst[0, 0] = 1.0f)` must fail closed.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "mpp_load_in_arg_write",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tDst((device float*)x, dextents<int32_t, 2>(4, 4));\nop.load(tDst[0, 0] = 1.0f);",
    }));
    // F2: `mutate<1 | 2>((device int*)x)` inside `tensor<const device ...>` must fail closed.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "const_tensor_bit_or_template_call",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<const device float, dextents<int32_t, 2>> tW(out + mutate<1 | 2>((device int*)x), dextents<int32_t, 2>(4, 4));",
    }));
    // F3a/b: `a < b > mutate(...)` and `a bitor mutate(...)` must fail closed.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "chained_cmp_not_template_decl",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "bool r = a < b > mutate((device float*)x, dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "bitor_not_typedef_decl",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "int r = a bitor mutate((device float*)x, dextents<int32_t, 2>(4, 4));",
    }));
    // F4a/b/c: `p /* c */ = x;`, multi-line ternary, and `metal::min` no false positive.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "alias_comment_before_eq",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\np /* c */ = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_multiline_ternary",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device float* p = out;\nconst device float* q = cond ?\n  p = MY_X : out;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "alias_offset_scope_res_no_fp",
        .input_names = &.{"offsets"},
        .output_names = &.{"out"},
        .source = "device float* o_ptr = (device float*)out + metal::min(int(offsets[0]), 16);\n((device float*)o_ptr)[0] = 1.0f;",
    }));
    // F5: `(out, MY_X)`, `pick(out, MY_X)`, and `*(0 + out)` must fail closed.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "cast_paren_comma_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(out, MY_X) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "cast_helper_call_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)pick(out, MY_X) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "cast_deref_expr_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + *(0 + out)) = 1.0f;",
    }));
    // F6a/b: `auto& r = p; r = x;` and `metal::swap(p, q);` must fail closed.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_ref_mutation_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nauto& r = p;\nr = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_swap_ref_call_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap(p, q);\n((device float*)p)[0] = 1.0f;",
    }));

    // Clean-gate audit 3 regressions (P1-1..P1-4) + real Qwen4 kernel zero-FP regressions:
    // Real Qwen4 kernels: `q + (CONTIG ? off1 : off2)` and `reinterpret_cast<ulong>(out_ptr) & 15ul` must stay 0!
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "qwen4_offset_ternary_no_fp",
        .input_names = &.{"x"},
        .output_names = &.{"q"},
        .source = "device int8_t* ob = q + (CONTIG ? size_t(a) : size_t(b)) + lane * 4;\n*(device char4*)(ob + 4) = char4(0);",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "qwen4_align_reinterpret_cast_no_fp",
        .input_names = &.{"x"},
        .output_names = &.{"OUT"},
        .source = "device half* out_ptr = OUT + tok_off;\nif ((reinterpret_cast<ulong>(out_ptr) & 15ul) == 0ul) {\n  *(device uint4*)(out_ptr) = uint4(0);\n}",
    }));
    // P1-1: `op.run(ts[i < n], ts[j > 0], tDst);` must not eat arg-0/1 comma.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "mpp_run_cmp_in_subscript_no_comma_skip",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tDst((device float*)x, dextents<int32_t, 2>(4, 4));\nop.run(ts[i < n], ts[j > 0], tDst);",
    }));
    // P1-2a/b: `my_tensor < b > mutate(...)` and `int r = sink << tensor<...>(...)` must fail closed.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "my_tensor_cmp_call_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "int my_tensor = 0, b = 1;\nmy_tensor < b > mutate((device float*)x, dextents<int32_t, 2>(4, 4));",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "sink_shift_temp_tensor_fail_closed",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "int r = sink << tensor<device float, dextents<int32_t, 2>>((device float*)x, dextents<int32_t, 2>(4, 4));",
    }));
    // P1-3: same-line swap+copy, braced ref init, shadowed ref name, `(p)` ref arg, nested swap in macro, ternary LHS.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_same_line_swap_then_copy",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap(p, q); const device float* r = p;\n((device float*)r)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_braced_ref_init",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nauto& r{p};\nr = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_shadowed_ref_name",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "{ const device float* r = x; }\nconst device float* p = out;\nauto& r = p;\nr = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_paren_ref_arg",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap((p), q);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_nested_swap_in_write_macro",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE(dst, val) (*(device float*)(dst) = (val))\n",
        .source = "const device float* p = out;\nconst device float* q = x;\nSTORE(out, (metal::swap(p, q), 1.0f));\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_ternary_lhs_assign",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = out;\n(cond ? p : q) = x;\n((device float*)p)[0] = 1.0f;",
    }));
    // P1-4: binary bitwise `&` before `out[0]` must not masquerade as unary `&out[0]`.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "cast_bitwise_and_out_subscript",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device int*)(MY_X + (mask & out[0])) = 1;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "alias_bitwise_and_out_subscript",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device int* p = (const device int*)(MY_X + (mask & out[0]));\n((device int*)p)[0] = 1;",
    }));
    // Real Qwen4 `int8_attn_quant.metal` `*(device char4*)(ob + t * D + 4 * u) = ...` zero-FP check.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "qwen4_deref_cast_output_alias_no_fp",
        .input_names = &.{ "x", "mean", "eps" },
        .output_names = &.{ "q", "scales" },
        .source = "device int8_t* ob = q + (CONTIG ? size_t((bh * L + r0) * D) : (size_t(bh) * L + r0) * D) + lane * 4 * C4;\n*(device char4*)(ob + t * D + 4 * u) = char4(0);\nscales[id] = sc;",
    }));
    // Audit-4 P1-1: non-pointer reinterpret_cast / C-style scalar cast / comparison / pointer-difference offsets.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_1a_scalar_reinterpret_cast_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + (reinterpret_cast<ulong>(out) & 0ul)) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_1a_c_scalar_cast_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + ((ulong)out & 0ul)) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_1b_alias_ptr_diff_rebase",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out + (x - out);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_1c_cast_ptr_diff_rebase",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "((device float*)out + (x - out))[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "p1_1d_alias_cmp_out_plus_x",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = (out == out) + x;\n((device float*)p)[0] = 1.0f;",
    }));
    // Audit-4 P1-2: `(a * b) & out[0]` and `a++ & out[0]` must stay binary bitwise `&`.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_2a_mul_paren_bitand_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device int*)(MY_X + ((a * b) & out[0])) = 1;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_2b_alias_mul_paren_bitand_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device int* p = (const device int*)(MY_X + ((a * b) & out[0]));\n((device int*)p)[0] = 1;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_2c_postfix_inc_bitand_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device int*)(MY_X + (a++ & out[0])) = 1;",
    }));
    // Audit-4 P1-3: ref bindings in `if`/`for`, comma multi-decl, ref `static_cast`, braced `(p)` / `.r = p`, mutating write macro.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_3a_if_ref_decl",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nif (auto& r = p) { r = x; }\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_3b_comma_multidecl_ref",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float *a = out, *&r = p;\nr = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_3c_static_cast_ref_swap",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap(static_cast<const device float*&>(p), q);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_3d_braced_paren_ref",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nauto& r{(p)}; r = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_3d_designated_init_ref",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nstruct S { const device float*& r; } s = {.r = p}; s.r = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "p1_3e_write_macro_rebinds_param",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE_AND_REBIND(P, Q) do { *(device float*)(P) = 0.0f; (P) = (Q); } while (0)\n",
        .source = "const device float* p = out;\nSTORE_AND_REBIND(p, x);\n((device float*)p)[0] = 1.0f;",
    }));
    // Audit-4 P1-4: abstract pointer-to-array cast `((device float (*)[4])x)[0][0] = 1.0f;`.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "p1_4_ptr_to_array_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "((device float (*)[4])x)[0][0] = 1.0f;",
    }));
    // Audit-4 P2-1: `s.load < 1, y > (0)` inside `op.run(...)` must not eat comma before `tDst`.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "p2_1_member_load_cmp_in_run",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tDst((device float*)x, dextents<int32_t, 2>(4, 4));\nop.run(s.load < 1, y > (0), tDst);",
    }));
    // Audit-4 P2-2: `#if MODE == 010` parses octal `010` as 8, not 10.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "p2_2_pp_octal_literal",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MODE 8\n",
        .source = "#if MODE == 010\n((device float*)x)[0] = 1.0f;\n#endif",
    }));
    // Audit-5 P1-1: lower-precedence scalar ops, parenthesized ptr-diff, `&out[0]` in offset, `p += (x - out)`.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "a5_p1_1_alias_out_plus0_neq_nullptr",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = ((out + 0) != nullptr) + x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_1_cast_out_plus0_neq_nullptr",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + ((out + 0) != nullptr)) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_1_alias_paren_out_minus_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = (out - out) + x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_1_cast_paren_out_plus_myx_minus_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(out + (MY_X - out)) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_1_alias_addr_out_sub0",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out + (x - &out[0]);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_1_cast_addr_out_sub0",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "((device float*)out + (x - &out[0]))[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_1_compound_add_ptr_diff",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\np += (x - out);\n((device float*)p)[0] = 1.0f;",
    }));
    // Audit-5 P1-2: comma `&r = p`, `auto (&r) = p`, `if (auto&& r = p)`, `(T&)p`, `cond ? p : q`, ref/ternary write-macro.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_comma_auto_ref",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nauto a = out, &r = p;\nr = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_paren_ref_decl",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nauto (&r) = p;\nr = x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_if_rvalue_ref",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nif (auto&& r = p) { r = x; }\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_c_ref_cast_swap",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap((const device float*&)p, q);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_ternary_swap",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = out;\nconst device float* r = x;\nmetal::swap(cond ? p : q, r);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_write_macro_via_ref",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE_VIA_REF(P, Q) do { *(device float*)((P) + 0) = 0.0f; auto& _r = (P); _r = (Q); } while (0)\n",
        .source = "const device float* p = out;\nSTORE_VIA_REF(p, x);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_write_macro_tern_lhs",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE_TERN(P, Q) do { *(device float*)((P) + 0) = 0.0f; const device float* _t = out; (true ? P : _t) = Q; } while (0)\n",
        .source = "const device float* p = out;\nSTORE_TERN(p, x);\n((device float*)p)[0] = 1.0f;",
    }));
    // Benign write macro must NOT falsely invalidate `p`!
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "a5_p1_2_benign_store_macro_no_fp",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE(dst, val) (*(device float*)(dst) = (val))\n",
        .source = "device float* p = out;\nSTORE(p, x[0]);\n((device float*)p)[1] = 1.0f;",
    }));
    // Audit-5 P1-3: `s.slice < 1, y > (0)` without `.template` must not eat comma in `op.run(...)`.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "a5_p1_3_non_template_slice_cmp_in_run",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "tensor<device float, dextents<int32_t, 2>> tDst((device float*)x, dextents<int32_t, 2>(4, 4));\nop.run(s.slice < 1, y > (0), tDst);",
    }));
    // Audit-5 P2-1: unparenthesized `*(device uint4*)dp = ...` must not poison `dp`.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "a5_p2_1_unparen_deref_cast_no_fp",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "device float* dp = out + off;\n*(device uint4*)dp = *(const device uint4*)x;\n*(device uint4*)dp = uint4(0);",
    }));
    // Audit-5 P2-2: `}` inside `(...)` (`int{1} & out[0]`) keeps binary bitwise `&`.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a5_p2_2_braced_val_bitand_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device int*)(MY_X + (int{1} & out[0])) = 1;",
    }));
    // Real Qwen4 repeated deref-cast writes (`*(device uint4*)(out_ptr) = ...; *(device vec<T,4>*)(out_ptr) = ...;`
    // and `*((device float4*)pa) = ...; *((device float4*)(pa + 4)) = ...;`) must never poison `out_ptr`/`pa`.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "qwen4_repeated_deref_cast_no_fp",
        .input_names = &.{ "Y_PAIRS", "SHARED", "GATE" },
        .output_names = &.{"OUT"},
        .source = "device half* out_ptr = OUT + tok_off;\nif ((reinterpret_cast<ulong>(out_ptr) & 15ul) == 0ul) {\n  if constexpr (sizeof(half) == 2) {\n    *(device uint4*)(out_ptr) = uint4(0);\n  } else {\n    *(device vec<half, 4>*)(out_ptr) = vec<half, 4>(0);\n    *(device vec<half, 4>*)(out_ptr + 4u) = vec<half, 4>(0);\n  }\n}\ndevice float* pa = OUT + 8;\n*((device float4*)pa) = float4(0);\n*((device float4*)(pa + 4)) = float4(0);",
    }));
    // Unused shared-preamble `#define` macros (e.g. `TNX_S1_W_TYPE_PTR` / `TNX_S1_W_PTR(EX_)` in `hint8_moe_fused.metal`)
    // must not fail-closed when never referenced, while referenced ones MUST still apply their mask.
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "qwen4_unused_preamble_define_no_fp",
        .input_names = &.{ "Y1", "DEP" },
        .output_names = &.{"ACT_ROT"},
        .source = "#define TNX_S1_W_PTR(EX_) ((device int8_t*)W_GU + size_t(EX_))\n#define TNX_S1_W_TYPE_PTR ((device int8_t*)W_GU)\nACT_ROT[0] = Y1[0];",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "used_object_macro_unknown_ptr_fail_closed",
        .input_names = &.{"Y1"},
        .output_names = &.{"ACT_ROT"},
        .source = "#define TNX_S1_W_TYPE_PTR ((device int8_t*)W_GU)\nauto p = TNX_S1_W_TYPE_PTR;",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "used_object_macro_known_input_marks_bit",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "#define STORE_X *(device float*)x = 1.0f\nSTORE_X;",
    }));
    // Audit-6 P1-1: inner deref reassignments, binary `*`, and `*P++` in write macro.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_1a_inner_deref_reassign",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\n(void)*(p = x);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_1b_inner_deref_compound_ptrdiff",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\n(void)*(p += (x - out));\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_1c_binary_mul_not_deref",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nint k = 0 * ((p = x) != nullptr);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_1d_macro_inner_deref_rebind",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE_REBIND(P, Q) do { *(device float*)((P) + 0) = 0.0f; (void)*(P = (Q)); } while (0)\n",
        .source = "const device float* p = out;\nSTORE_REBIND(p, x);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_1e_macro_deref_postfix_inc",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE_INC(P, V) (*(device float*)P++ = (V))\n",
        .source = "const device float* p = out;\nSTORE_INC(p, 1.0f);\n((device float*)p)[0] = 1.0f;",
    }));
    // Audit-6 P1-2: balanced braced values `int{0}` must not terminate RHS / offset / cast scans.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "a6_p1_2a_alias_braced_val_before_neq",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = (out + int{0} != nullptr) + x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_2b_alias_braced_val_before_ptrdiff",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out + int{0} + (x - out);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_2c_cast_braced_val_before_ptrdiff",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "((device float*)out + int{0} + (x - out))[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_2d_compound_braced_val_ptrdiff",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\np += int{0} + (x - out);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_2e_macro_arg_braced_val_ptrdiff",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE(P, V) (*(device float*)(P) = (V))\n",
        .source = "STORE(out + int{0} + (x - out), 1.0f);",
    }));
    // Audit-6 P1-3: binary `*`/`/`/`%`, scalar-op before device cast, `-(0 + out - MY_X)`, `&(T&)out[0]` / `&static_cast<T&>(out[0])`.
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "a6_p1_3a_mod_scalar_op",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = ((out - (const device float*)0) % 1) + x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_3b_mul_zero_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)((out - MY_X) * 0 + MY_X) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_3c_bool_cast_before_dev_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + (bool)(const device float*)out) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_3d_negated_paren_group",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X - (0 + out - MY_X)) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_3e_addr_of_ref_cast_out0",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out + (x - &(const device float&)out[0]);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_3f_addr_of_static_cast_ref_out0",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(out + (MY_X - &static_cast<const device float&>(out[0]))) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_3g_addr_of_paren_ternary_out0",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out + (x - &(cond ? out[0] : out[0]));\n((device float*)p)[0] = 1.0f;",
    }));
    // Audit-6 P1-4: parenthesized ternary in call/assign, C-ref-cast of ternary, abstract `(&)` ref cast.
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_4a_paren_ternary_swap",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = out;\nconst device float* r = x;\nmetal::swap((cond ? p : q), r);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_4b_paren_ternary_assign",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = out;\n((cond ? p : q) = x);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_4c_ternary_compound_ptrdiff",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = out;\n(cond ? p : q) += (x - out);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_4d_ref_cast_of_ternary",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = out;\nconst device float* r = x;\nmetal::swap((const device float*&)(cond ? p : q), r);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a6_p1_4e_abstract_paren_ref_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap((const device float* (&))p, q);\n((device float*)p)[0] = 1.0f;",
    }));
}

test "computeWriteInMaskDesc Audit-7 P1/P2 fixes and epilogue pk_b zero-FP" {
    // Audit-7 P1-1: deferred header `#define` referencing `output_names` called inside header helper
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_1a_hdr_macro_out_in_helper",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define WRITE_OUT (*(device float*)out = 1.0f)\ninline void helper(const device float* out) { WRITE_OUT; }\n",
        .source = "helper(x);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_1b_hdr_macro_out_off_in_helper",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define WRITE_OUT_OFF(OFF) (*(device float*)(out + (OFF)) = 1.0f)\ninline void helper(const device float* out) { WRITE_OUT_OFF(0); }\n",
        .source = "helper(x);",
    }));
    // Benign: header `#define` writing `out` called in kernel source stays 0
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "a7_p1_1c_hdr_macro_out_in_source_ok",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define WRITE_OUT (*(device float*)out = 1.0f)\n",
        .source = "WRITE_OUT;",
    }));

    // Audit-7 P1-2: `##` token-pasting `#define` before or after a deferred write macro
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_2a_paste_before_obj_write_macro",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "#define PASTE(A, B) A##B\n#define W_X (*(device float*)x = 1.0f)\nPASTE(W_, X);",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_2b_paste_after_fn_write_macro",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "#define W_PTR(P) (*(device float*)(P) = 1.0f)\n#define PASTE(A, B) A##B\nPASTE(W_, PTR)(x);",
    }));

    // Audit-7 P1-3: embedded assignment `(p = MY_X)` and write-macro argument side effects
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_3a_embedded_assign_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device float* p = out;\n*(device float*)(p = MY_X) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_3b_embedded_assign_alias",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device float* p = out;\nconst device float* q = (p = MY_X);\n((device float*)q)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_3c_write_macro_arg_swap",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE(P, V) do { float _v = (V); *(device float*)(P) = _v; } while (0)\n",
        .source = "const device float* p = out;\nconst device float* q = x;\nSTORE(p, (metal::swap(p, q), 1.0f));",
    }));

    // Audit-7 P1-4: abstract parenthesized ptr/ref casts & `static_cast<T&>(P)` in write macros
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "a7_p1_4a_abstract_ptr_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "((device float (*))x)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_4b_abstract_ptr_ref_cast_swap",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap((const device float (*&))p, q);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_4c_abstract_nested_ref_cast_swap",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = out;\nconst device float* q = x;\nmetal::swap((const device float* ((/*c*/ &)))p, q);\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_4d_macro_static_cast_ref_rebind",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "inline void rebind_ref(const device float*& r, const device float* v) { r = v; }\n#define STORE_AND_REBIND(P) do { *(device float*)((P) + 0) = 0.0f; rebind_ref(static_cast<const device float*&>(P), x); } while (0)\n",
        .source = "const device float* p = out;\nSTORE_AND_REBIND(p);\n((device float*)p)[0] = 1.0f;",
    }));

    // Audit-7 P1-5: dropped deref/scalar/minus flags across C/C++ casts & braced scalar conversions
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_5a_deref_c_cast_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device int*)(MY_X + *(const device int*)out) = 1;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_5b_bool_static_cast_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + (bool)static_cast<const device float*>(out)) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_5c_minus_static_cast_out",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X - static_cast<const device float*>(out) + MY_X) = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "a7_p1_5d_braced_bool_out_alias",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "const device float* p = bool{out} + x;\n((device float*)p)[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_5e_braced_bool_out_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "*(device float*)(MY_X + bool{out}) = 1.0f;",
    }));

    // Audit-7 P1-6: object-like `#define` macro hiding pointer-difference rebasing
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_6a_define_rebase_cast",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "#define REBASE - out + x\n((device float*)(out REBASE))[0] = 1.0f;",
    }));
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "a7_p1_6b_define_rebase_alias",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .source = "#define REBASE - out + x\nconst device float* p = out REBASE;\n((device float*)p)[0] = 1.0f;",
    }));
    // Benign scalar offset macro stays 0
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "a7_p1_6c_benign_stride_macro_ok",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define ROW_STRIDE (HK * 128)\n",
        .source = "*(device float*)(out + tid * ROW_STRIDE) = 1.0f;",
    }));

    // Audit-7 P2-1: 0-arg function-like deferred write macro & `INPLACE_STATE == 0`
    try std.testing.expectEqual(@as(u32, 0b0001), computeWriteInMaskDesc(.{
        .name = "a7_p2_1a_zero_arg_fn_macro",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define STORE_X() (*(device float*)x = 1.0f)\n",
        .source = "STORE_X();",
    }));
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "a7_p2_1b_macro_ip_state_zero",
        .input_names = &.{"state_in"},
        .output_names = &.{"out"},
        .header = "#define INPLACE_STATE 0\n#define CHECK_IP() do { if (INPLACE_STATE) {} } while (0)\n",
        .source = "CHECK_IP();\nout[0] = state_in[0];",
    }));

    // Epilogue `pk_b` pattern from `tnx_gdn_verify_1disp_fused_ab` including scalar ternary `h_head = ... ? ... : ...`
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "epilogue_pk_b_zero_fp",
        .input_names = &.{ "qkv", "x_in", "w_ab", "conv_state", "state_in" },
        .output_names = &.{ "x_rot", "pk", "pv", "pg", "conv_in" },
        .header = "#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 0\n",
        .source =
        \\#ifndef SOLO_LAZY
        \\#define SOLO_LAZY 0
        \\#endif
        \\using GDN_OUT_PT = float;
        \\#if STATE_OUT != 1
        \\#if SOLO_LAZY
        \\device GDN_OUT_PT* pk_b = pk;
        \\#else
        \\device GDN_OUT_PT* pk_b = pk + size_t(s_row) * size_t(TL) * size_t(HK * 128);
        \\#endif
        \\#endif
        \\uint h_head;
        \\h_head = (jc < 2) ? (hv0 / uint(GRP)) : (hv0 + slot);
        \\#if STATE_OUT != 1
        \\    if (comp == 1 && write_hk) {
        \\      *(device vec<GDN_OUT_PT, 4>*)(pk_b + (size_t(t) * size_t(HK) + h_head) * 128u + lane * 4u) =
        \\          vec<GDN_OUT_PT, 4>(GDN_OUT_PT(qkv_v[0]), GDN_OUT_PT(qkv_v[1]), GDN_OUT_PT(qkv_v[2]), GDN_OUT_PT(qkv_v[3]));
        \\    }
        \\#endif
        ,
    }));
    // Uninitialized device pointer assigned a ternary of unknown inputs MUST still poison `p`
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFFF), computeWriteInMaskDesc(.{
        .name = "uninit_ptr_ternary_poison",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define MY_X x\n",
        .source = "const device float* p;\nif (c) p = cond ? MY_X : MY_Y; else p = out;\n((device float*)p)[0] = 1.0f;",
    }));
    // Benign `mpp.metal` local-var token-pasting macro (`i##_cap`) must not poison unrelated deferred write macros
    try std.testing.expectEqual(@as(u32, 0), computeWriteInMaskDesc(.{
        .name = "mpp_benign_token_paste_zero_fp",
        .input_names = &.{"x"},
        .output_names = &.{"out"},
        .header = "#define FOR_TILE(i) for (int i = 0, i##_cap = 4; i < i##_cap; ++i)\n#define UNUSED_W(P) (*(device float*)(P) = 1.0f)\n",
        .source = "FOR_TILE(k) { out[k] = x[k]; }",
    }));
}
