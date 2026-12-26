//! Stock MLX's dtype promotion. The table is the promote section of dtype_rules.tsv, generated from
//! the parity oracle by scripts/abi/dtype-rules.py; mlx_compat decides promoted dtypes only through
//! this file.
const std = @import("std");
const ext = @import("quicksilver").ext;
const mlx = @import("mlx.zig");

const mlx_dtype = mlx.mlx_dtype;
const count = std.enums.values(mlx_dtype).len;

const table: [count][count]mlx_dtype = parse(@embedFile("dtype_rules.tsv"));

fn named(comptime name: []const u8) mlx_dtype {
    if (std.mem.eql(u8, name, "bool")) return .bool_;
    return std.meta.stringToEnum(mlx_dtype, name) orelse @compileError("dtype_rules.tsv: unknown dtype " ++ name);
}

fn parse(comptime text: []const u8) [count][count]mlx_dtype {
    @setEvalBranchQuota(200_000);
    var out: [count][count]mlx_dtype = undefined;
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    var row: usize = 0;
    var seen_header = false;
    while (lines.next()) |line| {
        if (line[0] == '#') continue;
        if (row == count) break; // the sections after promote are for the Python binding
        var cells = std.mem.splitScalar(u8, line, '\t');
        const head = cells.next().?;
        if (!seen_header and !std.mem.eql(u8, head, "promote")) @compileError("dtype_rules.tsv: the first section must be promote");
        var col: usize = 0;
        while (cells.next()) |cell| : (col += 1) {
            if (col == count) @compileError("dtype_rules.tsv: too many columns");
            const dt = named(cell);
            if (!seen_header) {
                if (@intFromEnum(dt) != col) @compileError("dtype_rules.tsv: columns must follow mlx_dtype order");
            } else out[row][col] = dt;
        }
        if (col != count) @compileError("dtype_rules.tsv: too few columns");
        if (!seen_header) {
            seen_header = true;
            continue;
        }
        if (@intFromEnum(named(head)) != row) @compileError("dtype_rules.tsv: rows must follow mlx_dtype order");
        row += 1;
    }
    if (row != count) @compileError("dtype_rules.tsv: expected one row per dtype");
    return out;
}

/// promote_types(a, b) over the dtypes Quicksilver stores. The table maps them to themselves
/// (checked at compile time), so the result is always storable.
pub fn promote(a: ext.DType, b: ext.DType) ext.DType {
    const out = table[@intCast(@intFromEnum(mlx.fromQsDType(a)))][@intCast(@intFromEnum(mlx.fromQsDType(b)))];
    return mlx.toQsDType(out) catch unreachable;
}

pub fn promoteMlx(a: mlx_dtype, b: mlx_dtype) mlx_dtype {
    return table[@intCast(@intFromEnum(a))][@intCast(@intFromEnum(b))];
}

comptime {
    for (std.enums.values(ext.DType)) |a| for (std.enums.values(ext.DType)) |b| {
        const out = table[@intFromEnum(mlx.fromQsDType(a))][@intFromEnum(mlx.fromQsDType(b))];
        _ = mlx.toQsDType(out) catch @compileError("dtype_rules.tsv promotes two stored dtypes to one Quicksilver cannot store");
    };
}
