// SPDX-License-Identifier: Apache-2.0
//! Host compile-failure verifier for `quickgroup-fusion` negative fixtures:
//! 1. Verifies `bad_graph_comptime.zig` fails Zig comptime with `parent=`, `child=`,
//!    `slot=`, `rule=`, and `reason=` in compiler stderr.
//! 2. Verifies `neg_sig_mismatch.cpp` fails C++14 compilation via `CheckSig`.

const std = @import("std");

fn runExpectFail(
    allocator: std.mem.Allocator,
    io: std.Io,
    label: []const u8,
    argv: []const []const u8,
    required_needles: []const []const u8,
) !void {
    const res = try std.process.run(allocator, io, .{
        .argv = argv,
        .stdout_limit = .limited(2 * 1024 * 1024),
        .stderr_limit = .limited(2 * 1024 * 1024),
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    const exited_zero = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (exited_zero) {
        std.debug.print("[expect-compile-fail] FAIL ({s}): command succeeded unexpectedly\n", .{label});
        return error.UnexpectedCompileSuccess;
    }

    for (required_needles) |needle| {
        if (std.mem.indexOf(u8, res.stderr, needle) == null) {
            std.debug.print(
                "[expect-compile-fail] FAIL ({s}): stderr missing required diagnostic `{s}`\n--- stderr ---\n{s}\n",
                .{ label, needle, res.stderr },
            );
            return error.MissingExpectedDiagnostic;
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 12) {
        std.debug.print(
            "usage: qs-fusion-neg-check <zig_exe> <bad_zig> <fusion_root> <qs_root> <qs_metal_c> <qf_root> <common_inc> <gen_dir> <neg_cpp> <neg_matrix_cpp> <stamp_out>\n",
            .{},
        );
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const bad_zig = args[2];
    const fusion_root = args[3];
    const qs_root = args[4];
    const qs_metal_c = args[5];
    const qf_root = args[6];
    const common_inc = args[7];
    const gen_dir = args[8];
    const neg_cpp = args[9];
    const neg_matrix_cpp = args[10];
    const stamp_out = args[11];
    const obj_out = try std.fmt.allocPrint(allocator, "{s}.o", .{stamp_out});
    defer allocator.free(obj_out);
    const obj_out2 = try std.fmt.allocPrint(allocator, "{s}.m.o", .{stamp_out});
    defer allocator.free(obj_out2);

    const m_root = try std.fmt.allocPrint(allocator, "-Mroot={s}", .{bad_zig});
    defer allocator.free(m_root);
    const m_fusion = try std.fmt.allocPrint(allocator, "-Mquickgroup_fusion={s}", .{fusion_root});
    defer allocator.free(m_fusion);
    const m_qs = try std.fmt.allocPrint(allocator, "-Mquicksilver={s}", .{qs_root});
    defer allocator.free(m_qs);
    const m_metal_c = try std.fmt.allocPrint(allocator, "-Mqs_metal_c={s}", .{qs_metal_c});
    defer allocator.free(m_metal_c);
    const m_qf = try std.fmt.allocPrint(allocator, "-Mquickformats={s}", .{qf_root});
    defer allocator.free(m_qf);

    // 1. Negative Zig comptime graph check.
    try runExpectFail(
        allocator,
        init.io,
        "bad_graph_comptime.zig",
        &.{
            zig_exe,
            "build-obj",
            "-fno-emit-bin",
            "--dep",
            "quickgroup_fusion",
            m_root,
            "--dep",
            "quicksilver",
            "--dep",
            "quickformats",
            m_fusion,
            "--dep",
            "qs_metal_c",
            m_qs,
            m_metal_c,
            m_qf,
        },
        &.{ "parent=", "child=", "slot=", "rule=", "reason=" },
    );

    // 2. Negative C++14 CheckSig mismatch check.
    try runExpectFail(
        allocator,
        init.io,
        "neg_sig_mismatch.cpp",
        &.{
            zig_exe,
            "c++",
            "-std=c++14",
            "-c",
            "-o",
            obj_out,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            common_inc,
            "-I",
            gen_dir,
            neg_cpp,
        },
        &.{"HookT::apply signature mismatch"},
    );

    // 3. Negative C++14 umbrella macro CheckSig check on a non-RmsScale node (QsFwhtBlock16x16).
    try runExpectFail(
        allocator,
        init.io,
        "neg_matrix_hook_mismatch.cpp",
        &.{
            zig_exe,
            "c++",
            "-std=c++14",
            "-c",
            "-o",
            obj_out2,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            common_inc,
            "-I",
            gen_dir,
            neg_matrix_cpp,
        },
        &.{ "fwht_block_16x16", "HookT::apply signature mismatch" },
    );

    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(init.io, .{ .sub_path = stamp_out, .data = "ok\n" });
}
