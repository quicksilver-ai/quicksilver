// SPDX-License-Identifier: Apache-2.0
//! Safetensors files for tests that need weights nobody has read yet.

const std = @import("std");
const m = @import("quickmlx").mlx;

const Array = m.mlx_array;

fn ok(rc: c_int) !void {
    if (rc != 0) return error.MlxCallFailed;
}

pub fn free(arrays: []Array) void {
    for (arrays) |*a| {
        _ = m.mlx_array_free(a.*);
        a.* = .{};
    }
}

pub const WeightFiles = struct {
    /// `sub_path` of the test's `std.testing.tmpDir`.
    folder: []const u8,

    fn path(self: WeightFiles, buf: *[256]u8, name: []const u8) ![:0]const u8 {
        return std.fmt.bufPrintSentinel(buf, ".zig-cache/tmp/{s}/{s}.safetensors", .{ self.folder, name }, 0);
    }

    pub fn save(self: WeightFiles, name: []const u8, arrays: []const Array) !void {
        const map = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(map);
        const meta = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(meta);
        for (arrays, 0..) |a, i| {
            var key: [16]u8 = undefined;
            try ok(m.mlx_map_string_to_array_insert(map, try std.fmt.bufPrintSentinel(&key, "{d}", .{i}, 0), a));
        }
        var buf: [256]u8 = undefined;
        try ok(m.mlx_save_safetensors(try self.path(&buf, name), map, meta));
    }

    /// The first arrays of the file, unread. The caller frees them.
    pub fn load(self: WeightFiles, name: []const u8, out: []Array) !void {
        @memset(out, .{});
        errdefer free(out);
        var map: m.mlx_map_string_to_array = .{};
        defer _ = m.mlx_map_string_to_array_free(map);
        var meta: m.mlx_map_string_to_string = .{};
        defer _ = m.mlx_map_string_to_string_free(meta);
        var buf: [256]u8 = undefined;
        try ok(m.mlx_load_safetensors(&map, &meta, try self.path(&buf, name), m.mlx_default_gpu_stream_new()));
        for (out, 0..) |*o, i| {
            var key: [16]u8 = undefined;
            try ok(m.mlx_map_string_to_array_get(o, map, try std.fmt.bufPrintSentinel(&key, "{d}", .{i}, 0)));
        }
    }

    /// `n` arrays of this shape with the numbers 0, 1, 2 and so on through all of them.
    pub fn saveNumbers(self: WeightFiles, name: []const u8, comptime n: usize, shape: []const c_int, dt: m.mlx_dtype) !void {
        const s = m.mlx_default_gpu_stream_new();
        var size: f64 = 1;
        for (shape) |d| size *= @floatFromInt(d);
        var all: [n]Array = @splat(.{});
        defer free(&all);
        for (&all, 0..) |*a, i| {
            var line: Array = .{};
            defer _ = m.mlx_array_free(line);
            const first = @as(f64, @floatFromInt(i)) * size;
            try ok(m.mlx_arange(&line, first, first + size, 1, .float32, s));
            var shaped: Array = .{};
            defer _ = m.mlx_array_free(shaped);
            try ok(m.mlx_reshape(&shaped, line, shape.ptr, shape.len, s));
            try ok(m.mlx_astype(a, shaped, dt, s));
        }
        try self.save(name, &all);
    }
};
