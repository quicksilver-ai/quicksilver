// SPDX-License-Identifier: Apache-2.0
//! Row family `hv` (HV-1) and its tests (#1457).

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // One owner turns a strided view plus an index into a host element (#1457):
        // `packages/quickmlx/src/host_view.zig`. Elsewhere in `packages/quickmlx/src/`, an `@intCast` / `@bitCast`
        // of an offset- or stride-named operand may not become a slice index, `@as(usize, ...)`, a
        // `usize` local or a `usize` call argument: a reversed view's negative stride panics there or
        // reads out of bounds. Non-host values (GPU byte offsets) convert with `std.math.cast`.
        .id = "HV-1",
        .added_by = "host-view-1457",
        .scope = &.{"packages/quickmlx/"},
        .except = &.{
            .{
                .path = "packages/quickmlx/test/gpu/fusion_mlx.zig",
                .names = &.{"off"},
                .reason = "the reference of a strided parity test: it must not use the code under test",
            },
        },
        .owners = &.{
            .{ .path = "packages/quickmlx/src/host_view.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .no_offset_to_unsigned_index,
    },
};

test "HV-1: refuses offset and stride casts to unsigned indices outside host_view.zig (#1457)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const row = findLiveRow("HV-1") orelse return error.MissingHv1Row;
    // Single-file checks also report the owner file as unseen; count only HV-1 findings.
    const hv1Count = struct {
        fn f(rep: *const zc.Report) usize {
            var n: usize = 0;
            for (rep.findings.items) |fd| {
                if (std.mem.eql(u8, fd.row_id, "HV-1")) n += 1;
            }
            return n;
        }
    }.f;
    try std.testing.expectEqual(@as(usize, 0), row.allow.len);
    const single = [_]zc.Row{row};

    // The planted cases: every form the #1457 sites used before the migration.
    const red_cases = [_][]const u8{
        // padHostF64 / concatenateHostF64: `dp[@intCast(d_off)] = sp[@intCast(s_off)]`.
        "pub fn f(dp: [*]f64, sp: [*]const f64, d_off: i64, s_off: i64) void { dp[@intCast(d_off)] = sp[@intCast(s_off)]; }\n",
        // The hand-rolled signed shift: `base - @as(usize, @intCast(-off))`.
        "pub fn f(base: [*]const f64, off: i64) [*]const f64 { return base - @as(usize, @intCast(-off)); }\n",
        // stock_fft `ap[@intCast(stridedOff(shp, astr, i))]`.
        "fn stridedOff(s: []const i32, t: []const i64, i: usize) i64 { _ = s; _ = t; return @intCast(i); }\npub fn f(ap: [*]const u64, shp: []const i32, astr: []const i64, i: usize) u64 { return ap[@intCast(stridedOff(shp, astr, i))]; }\n",
        // stock_fft CPU FFT axis loops: `src_ptr[@intCast(s_base + k * src_ax_str)]`.
        "pub fn f(src_ptr: [*]const f32, s_base: i64, src_ax_str: i64, k: i64) f32 { return src_ptr[@intCast(s_base + k * src_ax_str)]; }\n",
        // A stride into a `usize` local, and into `std.math.mul(usize, ...)`.
        "pub fn f(strides: []const i64) usize { const ax_stride: usize = @intCast(strides[0]); return ax_stride; }\n",
        "const std = @import(\"std\");\npub fn f(out_elem_off: i64) !usize { return std.math.mul(usize, @intCast(out_elem_off), 8); }\n",
        // `@bitCast`, grouped, and a slice bound.
        "pub fn f(sp: [*]const u8, off: i64) u8 { return sp[(@bitCast(off))]; }\n",
        "pub fn f(sp: []const u8, offset: i64) []const u8 { return sp[@intCast(offset)..]; }\n",
    };
    for (red_cases) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "HV-1"));
    }

    // The owner may shift signed offsets itself.
    {
        const owner_src = red_cases[1];
        var rep = try zc.checkSource(a, "packages/quickmlx/src/host_view.zig", owner_src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), hv1Count(&rep));
    }

    // Plain shape and index casts, checked conversions and non-usize targets pass.
    const green_src =
        \\const std = @import("std");
        \\pub fn f(sp: [*]const f64, shape: []const i32, ax: c_int, i: i64, strides: []const i64) !f64 {
        \\    const dim: usize = @intCast(shape[0]);
        \\    const a: usize = @intCast(ax);
        \\    const st = std.math.cast(usize, strides[0]) orelse return error.InvalidShape;
        \\    const s32: i32 = @intCast(strides[0]);
        \\    _ = s32;
        \\    return sp[@intCast(i)] + @as(f64, @floatFromInt(dim + a + st));
        \\}
        \\
    ;
    try expectCleanParse(a, green_src);
    var rep = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", green_src, &single, NO_ALLOW);
    defer rep.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), hv1Count(&rep));

    // Outside packages/quickmlx/src/ the row does not apply.
    var rep_out = try zc.checkSource(a, "packages/quickgroup-ops-host/src/ops.zig", red_cases[0], &single, NO_ALLOW);
    defer rep_out.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), hv1Count(&rep_out));
}
