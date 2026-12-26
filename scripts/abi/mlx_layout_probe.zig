// SPDX-License-Identifier: Apache-2.0
//! Reflects every public `mlx_*` type in `packages/quickmlx/src/abi_types.zig` and prints its
//! target ABI layout (size, alignment, field offsets/sizes, and enum values) in the exact
//! canonical format printed by `scripts/abi/mlx-c-layout.c`.
//!
//! Uses explicit compile-time checks (no computed `@field` or `@offsetOf`) and asserts
//! exhaustiveness against `@typeInfo(abi_types).@"struct".decl_names`.

const std = @import("std");
const abi_types = @import("abi_types");

fn normalizedEnumTag(name: []const u8) []const u8 {
    if (name.len > 0 and name[name.len - 1] == '_') {
        return name[0 .. name.len - 1];
    }
    return name;
}

const FieldInfo = struct {
    name: []const u8,
    offset: usize,
    size: usize,
};

fn verifyStruct(comptime name: []const u8, comptime T: type, comptime fields: []const FieldInfo) void {
    const info = @typeInfo(T).@"struct";
    if (info.layout != .@"extern") @compileError("public mlx_* struct must be extern: " ++ name);
    if (info.field_names.len != fields.len) @compileError("field count mismatch for " ++ name);
    inline for (info.field_names, fields) |actual, expected| {
        if (!std.mem.eql(u8, actual, expected.name)) @compileError("field name mismatch for " ++ name);
    }
}

fn emitStruct(
    gpa: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    comptime name: []const u8,
    comptime T: type,
    comptime fields: []const FieldInfo,
) !void {
    comptime verifyStruct(name, T, fields);
    const hdr = try std.fmt.allocPrint(gpa, "S {s} size={d} align={d} ", .{ name, @sizeOf(T), @alignOf(T) });
    defer gpa.free(hdr);
    try out.appendSlice(gpa, hdr);
    inline for (fields, 0..) |f, i| {
        if (i > 0) try out.append(gpa, ',');
        const part = try std.fmt.allocPrint(gpa, "{s}@{d}:{d}", .{ f.name, f.offset, f.size });
        defer gpa.free(part);
        try out.appendSlice(gpa, part);
    }
    try out.append(gpa, '\n');
}

fn emitCtxStruct(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), comptime name: []const u8, comptime T: type) !void {
    try emitStruct(gpa, out, name, T, &.{
        .{ .name = "ctx", .offset = @offsetOf(T, "ctx"), .size = @sizeOf(@FieldType(T, "ctx")) },
    });
}

fn emitIterStruct(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), comptime name: []const u8, comptime T: type) !void {
    try emitStruct(gpa, out, name, T, &.{
        .{ .name = "ctx", .offset = @offsetOf(T, "ctx"), .size = @sizeOf(@FieldType(T, "ctx")) },
        .{ .name = "map_ctx", .offset = @offsetOf(T, "map_ctx"), .size = @sizeOf(@FieldType(T, "map_ctx")) },
    });
}

fn emitOptionalStruct(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), comptime name: []const u8, comptime T: type) !void {
    try emitStruct(gpa, out, name, T, &.{
        .{ .name = "value", .offset = @offsetOf(T, "value"), .size = @sizeOf(@FieldType(T, "value")) },
        .{ .name = "has_value", .offset = @offsetOf(T, "has_value"), .size = @sizeOf(@FieldType(T, "has_value")) },
    });
}

fn emitEnum(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), comptime name: []const u8, comptime T: type) !void {
    const en = @typeInfo(T).@"enum";
    const hdr = try std.fmt.allocPrint(gpa, "E {s} size={d} align={d} ", .{ name, @sizeOf(T), @alignOf(T) });
    defer gpa.free(hdr);
    try out.appendSlice(gpa, hdr);
    inline for (en.field_names, en.field_values, 0..) |fname, fval, i| {
        if (i > 0) try out.append(gpa, ',');
        const part = try std.fmt.allocPrint(gpa, "{s}={d}", .{ normalizedEnumTag(fname), fval });
        defer gpa.free(part);
        try out.appendSlice(gpa, part);
    }
    try out.append(gpa, '\n');
}

fn emitTypedef(gpa: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), comptime name: []const u8, comptime T: type) !void {
    const line = try std.fmt.allocPrint(gpa, "T {s} size={d} align={d}\n", .{ name, @sizeOf(T), @alignOf(T) });
    defer gpa.free(line);
    try out.appendSlice(gpa, line);
}

const checked_names = [_][]const u8{
    "mlx_array",
    "mlx_closure",
    "mlx_compile_cache",
    "mlx_device",
    "mlx_device_info",
    "mlx_device_type",
    "mlx_dtype",
    "mlx_error_handler_func",
    "mlx_fast_cuda_kernel",
    "mlx_fast_cuda_kernel_config",
    "mlx_fast_metal_kernel",
    "mlx_fast_metal_kernel_config",
    "mlx_fft_norm",
    "mlx_io_gguf",
    "mlx_io_reader",
    "mlx_io_vtable",
    "mlx_io_writer",
    "mlx_map_string_to_array",
    "mlx_map_string_to_array_iterator",
    "mlx_map_string_to_string",
    "mlx_map_string_to_string_iterator",
    "mlx_optional_dtype",
    "mlx_optional_float",
    "mlx_optional_int",
    "mlx_stream",
    "mlx_stream_thread_local",
    "mlx_string",
    "mlx_vector_array",
    "mlx_vector_string",
};

comptime {
    @setEvalBranchQuota(100_000);
    const decl_names = @typeInfo(abi_types).@"struct".decl_names;
    var mlx_count: usize = 0;
    for (decl_names) |dname| {
        if (!std.mem.startsWith(u8, dname, "mlx_")) continue;
        mlx_count += 1;
        var found = false;
        for (checked_names) |c| {
            if (std.mem.eql(u8, c, dname)) {
                found = true;
                break;
            }
        }
        if (!found) @compileError("abi_types.zig public type missing from mlx_layout_probe.zig: " ++ dname);
    }
    if (mlx_count != checked_names.len) {
        @compileError("checked_names count does not match abi_types.zig public mlx_* declarations");
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);

    try emitCtxStruct(gpa, &out, "mlx_array", abi_types.mlx_array);
    try emitCtxStruct(gpa, &out, "mlx_closure", abi_types.mlx_closure);
    try emitCtxStruct(gpa, &out, "mlx_compile_cache", abi_types.mlx_compile_cache);
    try emitCtxStruct(gpa, &out, "mlx_device", abi_types.mlx_device);
    try emitCtxStruct(gpa, &out, "mlx_device_info", abi_types.mlx_device_info);
    try emitEnum(gpa, &out, "mlx_device_type", abi_types.mlx_device_type);
    try emitEnum(gpa, &out, "mlx_dtype", abi_types.mlx_dtype);
    try emitTypedef(gpa, &out, "mlx_error_handler_func", abi_types.mlx_error_handler_func);
    try emitCtxStruct(gpa, &out, "mlx_fast_cuda_kernel", abi_types.mlx_fast_cuda_kernel);
    try emitCtxStruct(gpa, &out, "mlx_fast_cuda_kernel_config", abi_types.mlx_fast_cuda_kernel_config);
    try emitCtxStruct(gpa, &out, "mlx_fast_metal_kernel", abi_types.mlx_fast_metal_kernel);
    try emitCtxStruct(gpa, &out, "mlx_fast_metal_kernel_config", abi_types.mlx_fast_metal_kernel_config);
    try emitEnum(gpa, &out, "mlx_fft_norm", abi_types.mlx_fft_norm);
    try emitCtxStruct(gpa, &out, "mlx_io_gguf", abi_types.mlx_io_gguf);
    try emitCtxStruct(gpa, &out, "mlx_io_reader", abi_types.mlx_io_reader);
    try emitStruct(gpa, &out, "mlx_io_vtable", abi_types.mlx_io_vtable, &.{
        .{ .name = "is_open", .offset = @offsetOf(abi_types.mlx_io_vtable, "is_open"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "is_open")) },
        .{ .name = "good", .offset = @offsetOf(abi_types.mlx_io_vtable, "good"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "good")) },
        .{ .name = "tell", .offset = @offsetOf(abi_types.mlx_io_vtable, "tell"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "tell")) },
        .{ .name = "seek", .offset = @offsetOf(abi_types.mlx_io_vtable, "seek"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "seek")) },
        .{ .name = "read", .offset = @offsetOf(abi_types.mlx_io_vtable, "read"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "read")) },
        .{ .name = "read_at_offset", .offset = @offsetOf(abi_types.mlx_io_vtable, "read_at_offset"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "read_at_offset")) },
        .{ .name = "write", .offset = @offsetOf(abi_types.mlx_io_vtable, "write"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "write")) },
        .{ .name = "label", .offset = @offsetOf(abi_types.mlx_io_vtable, "label"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "label")) },
        .{ .name = "free", .offset = @offsetOf(abi_types.mlx_io_vtable, "free"), .size = @sizeOf(@FieldType(abi_types.mlx_io_vtable, "free")) },
    });
    try emitCtxStruct(gpa, &out, "mlx_io_writer", abi_types.mlx_io_writer);
    try emitCtxStruct(gpa, &out, "mlx_map_string_to_array", abi_types.mlx_map_string_to_array);
    try emitIterStruct(gpa, &out, "mlx_map_string_to_array_iterator", abi_types.mlx_map_string_to_array_iterator);
    try emitCtxStruct(gpa, &out, "mlx_map_string_to_string", abi_types.mlx_map_string_to_string);
    try emitIterStruct(gpa, &out, "mlx_map_string_to_string_iterator", abi_types.mlx_map_string_to_string_iterator);
    try emitOptionalStruct(gpa, &out, "mlx_optional_dtype", abi_types.mlx_optional_dtype);
    try emitOptionalStruct(gpa, &out, "mlx_optional_float", abi_types.mlx_optional_float);
    try emitOptionalStruct(gpa, &out, "mlx_optional_int", abi_types.mlx_optional_int);
    try emitCtxStruct(gpa, &out, "mlx_stream", abi_types.mlx_stream);
    try emitCtxStruct(gpa, &out, "mlx_stream_thread_local", abi_types.mlx_stream_thread_local);
    try emitCtxStruct(gpa, &out, "mlx_string", abi_types.mlx_string);
    try emitCtxStruct(gpa, &out, "mlx_vector_array", abi_types.mlx_vector_array);
    try emitCtxStruct(gpa, &out, "mlx_vector_string", abi_types.mlx_vector_string);

    try std.Io.File.stdout().writeStreamingAll(io, out.items);
}
