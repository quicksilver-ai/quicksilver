// SPDX-License-Identifier: Apache-2.0
//! Host compile-failure verifier for `op_contract` comptime declaration checks:
//! verifies that invalid `OpContract` declarations fail compilation with the
//! expected `@compileError` diagnostics (`in_place_with` on `buffer_wo`/`buffer_ro`,
//! non-contiguous `Arg` enum values).

const std = @import("std");

fn runExpectCompileFail(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    op_contract_root: []const u8,
    work_dir: []const u8,
    label: []const u8,
    src: []const u8,
    expected_needle: []const u8,
) !void {
    const cwd = std.Io.Dir.cwd();
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/{s}.zig", .{ work_dir, label });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = src });

    const m_root = try std.fmt.allocPrint(allocator, "-Mroot={s}", .{zig_path});
    defer allocator.free(m_root);
    const m_oc = try std.fmt.allocPrint(allocator, "-Mop_contract={s}", .{op_contract_root});
    defer allocator.free(m_oc);

    const res = try std.process.run(allocator, io, .{
        .argv = &.{
            zig_exe,
            "build-obj",
            "-fno-emit-bin",
            "--dep",
            "op_contract",
            m_root,
            m_oc,
        },
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    const exited_zero = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (exited_zero) {
        std.debug.print("[op-contract-neg-check] FAIL ({s}): compiled unexpectedly\n", .{label});
        return error.UnexpectedCompileSuccess;
    }
    if (std.mem.indexOf(u8, res.stderr, expected_needle) == null) {
        std.debug.print(
            "[op-contract-neg-check] FAIL ({s}): stderr missing `{s}`\n--- stderr ---\n{s}\n",
            .{ label, expected_needle, res.stderr },
        );
        return error.MissingExpectedDiagnostic;
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) {
        std.debug.print("usage: op-contract-neg-check <zig_exe> <op_contract_root> <stamp_out>\n", .{});
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const op_contract_root = args[2];
    const stamp_out = args[3];

    const work_dir = try std.fmt.allocPrint(allocator, "{s}.work", .{stamp_out});
    defer allocator.free(work_dir);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(init.io, work_dir);

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_in_place_buffer_wo",
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0, y = 1 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1, .y = 1 }) };
        \\}
        \\const bad: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\        .y = .{ .role = .buffer_wo, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = 0 },
        \\    }),
        \\    .dims = dims,
        \\};
        \\comptime { oc.assertValidDecl(&bad); }
    ,
        "in_place_with is allowed only on role == .buffer_rw",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_in_place_buffer_ro",
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0, y = 1 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1, .y = 1 }) };
        \\}
        \\const bad: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\        .y = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = 0 },
        \\    }),
        \\    .dims = dims,
        \\};
        \\comptime { oc.assertValidDecl(&bad); }
    ,
        "in_place_with is allowed only on role == .buffer_rw",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_noncontiguous_arg_enum",
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0, y = 2 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1, .y = 1 }) };
        \\}
        \\const bad: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\        .y = .{ .role = .buffer_wo, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\    }),
        \\    .dims = dims,
        \\};
        \\comptime { oc.assertValidDecl(&bad); }
    ,
        "Arg enum values must be contiguous 0..N-1",
    );

    try cwd.writeFile(init.io, .{ .sub_path = stamp_out, .data = "ok\n" });
}
