// SPDX-License-Identifier: Apache-2.0
//! Zero-overhead IR / Metal AIR proof for `quickgroup-fusion` (#223 box 1, PR 1a).
//!
//! Compiles three variants derived from the build-time generated `smoke_map_identity_metal.metal`:
//!   (A) Generated `qs_fus__smoke_map_identity` (MapCore + empty prologue/epilogue hooks).
//!   (B) Direct `qs_direct__smoke_map_identity` (same core body called directly, zero hooks).
//!   (C) Mutant `qs_fus__smoke_map_identity` with `+ 0.0f` inserted into the load path.
//!
//! Proves:
//!   1. `body(A) == body(B)` modulo function name (byte-identical optimized IR / AIR).
//!   2. `body(A) != body(C)` (the `+ 0.0f` mutant changes the IR / AIR and is caught).
//!
//! Always runs freestanding LLVM IR comparison via `zig c++` (works on macOS + Linux CI with
//! zero `xcrun`). When `QS_METAL_BIN` and `QS_LLVM_DIS_BIN` are provided (e.g. from pinned
//! toolchain resolution), also runs the exact same proof on Apple Metal `.air` via `llvm-dis`.

const std = @import("std");

fn runCmd(allocator: std.mem.Allocator, io: std.Io, argv: []const []const u8) !void {
    const res = try std.process.run(allocator, io, .{ .argv = argv });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("[zero-overhead] command failed rc={d}: {s}\n{s}\n", .{ code, argv[0], res.stderr });
            return error.CompilerFailed;
        },
        else => return error.CompilerFailed,
    }
}

/// Extract the LLVM IR function definition `define ... @<fn_name>(...) { ... }` and normalize
/// only the function name so two identical functions with different symbols compare byte-equal.
fn extractNormalizedFnIr(
    allocator: std.mem.Allocator,
    ir_text: []const u8,
    fn_name: []const u8,
) ![]u8 {
    const needle = try std.fmt.allocPrint(allocator, "@{s}(", .{fn_name});
    defer allocator.free(needle);

    var pos: usize = 0;
    var fn_start: ?usize = null;
    while (std.mem.indexOfPos(u8, ir_text, pos, "define ")) |dpos| {
        const line_end = std.mem.indexOfScalarPos(u8, ir_text, dpos, '\n') orelse ir_text.len;
        if (std.mem.indexOf(u8, ir_text[dpos..line_end], needle) != null) {
            fn_start = dpos;
            break;
        }
        pos = line_end;
    }
    const start = fn_start orelse {
        std.debug.print("[zero-overhead] missing IR definition for @{s}\n", .{fn_name});
        return error.MissingFunctionInIr;
    };
    const end_marker = std.mem.indexOfPos(u8, ir_text, start, "\n}\n") orelse
        return error.MalformedFunctionInIr;
    const raw_fn = ir_text[start .. end_marker + 3];

    // Replace ONLY the function symbol `@<fn_name>` with `@__NORM_FN__` (and strip any `#N`
    // attribute-group / `!dbg` / `!tbaa` numeric metadata IDs that differ purely by module numbering?
    // Keep all instructions and attributes intact; only normalize the function name itself).
    const sym_pat = try std.fmt.allocPrint(allocator, "@{s}", .{fn_name});
    defer allocator.free(sym_pat);
    return std.mem.replaceOwned(u8, allocator, raw_fn, sym_pat, "@__NORM_FN__");
}

fn buildDirectSource(allocator: std.mem.Allocator, generated_src: []const u8) ![]u8 {
    const k_marker = "QS_KERNEL qs_fus__smoke_map_identity(";
    const k_pos = std.mem.indexOf(u8, generated_src, k_marker) orelse
        return error.MissingGeneratedKernelMarker;
    const prefix = generated_src[0..k_pos];
    const direct_body =
        \\QS_KERNEL qs_direct__smoke_map_identity(
        \\    QS_ARGS__smoke_map_identity__metal
        \\    QS_METAL_ATTRS
        \\) {
        \\    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        \\    if (idx >= qs__params.qs__op_total_elems) return;
        \\    const float v = qs_bf16_to_f32(qs__op_x_in[idx]);
        \\    qs__op_out_buf[idx] = qs_f32_to_bf16_rne(v);
        \\}
        \\
    ;
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, direct_body });
}

fn buildPlusZeroMutant(allocator: std.mem.Allocator, generated_src: []const u8) ![]u8 {
    const old_stmt = "return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]);";
    const new_stmt = "return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]) + 0.0f;";
    if (std.mem.indexOf(u8, generated_src, old_stmt) == null) {
        return error.MissingMutantAnchor;
    }
    return std.mem.replaceOwned(u8, allocator, generated_src, old_stmt, new_stmt);
}

fn checkPairAndMutant(
    label: []const u8,
    ir_gen: []const u8,
    ir_direct: []const u8,
    ir_mutant: []const u8,
) !void {
    if (!std.mem.eql(u8, ir_gen, ir_direct)) {
        std.debug.print("[zero-overhead] FAIL ({s}): generated empty-hook IR differs from direct core!\n--- GENERATED ---\n{s}\n--- DIRECT ---\n{s}\n", .{
            label,
            ir_gen,
            ir_direct,
        });
        return error.EmptyHookOverheadDetected;
    }
    if (std.mem.eql(u8, ir_gen, ir_mutant)) {
        std.debug.print("[zero-overhead] FAIL ({s}): +0.0f mutant produced identical IR (diff did not catch it)!\n", .{label});
        return error.MutantSurvived;
    }
    std.debug.print("[zero-overhead] PASS ({s}): empty-hook == direct ({d} bytes), +0.0f mutant caught ({d} bytes)\n", .{
        label,
        ir_gen.len,
        ir_mutant.len,
    });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 4) {
        std.debug.print("usage: zero_overhead_check <zig_exe> <smoke_map_identity_metal.metal> <out_ok_path>\n", .{});
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const gen_path = args[2];
    const out_ok_path = args[3];

    const cwd = std.Io.Dir.cwd();
    const gen_src = try cwd.readFileAlloc(io, gen_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(gen_src);

    const direct_src = try buildDirectSource(allocator, gen_src);
    defer allocator.free(direct_src);

    const mutant_src = try buildPlusZeroMutant(allocator, gen_src);
    defer allocator.free(mutant_src);

    const work_dir = std.fs.path.dirname(out_ok_path) orelse ".";
    try cwd.createDirPath(io, work_dir);

    const p_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_gen.metal" });
    defer allocator.free(p_gen);
    const p_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_direct.metal" });
    defer allocator.free(p_dir);
    const p_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_mutant.metal" });
    defer allocator.free(p_mut);
    try cwd.writeFile(io, .{ .sub_path = p_gen, .data = gen_src });
    try cwd.writeFile(io, .{ .sub_path = p_dir, .data = direct_src });
    try cwd.writeFile(io, .{ .sub_path = p_mut, .data = mutant_src });

    // 1. Always-on portable freestanding NVPTX LLVM IR proof via `zig c++` (macOS + Linux CI).
    {
        const ll_gen_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_gen_nvptx.ll" });
        defer allocator.free(ll_gen_p);
        const ll_dir_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_dir_nvptx.ll" });
        defer allocator.free(ll_dir_p);
        const ll_mut_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_mut_nvptx.ll" });
        defer allocator.free(ll_mut_p);

        const common = [_][]const u8{
            zig_exe,
            "c++",
            "-x",
            "c++",
            "-target",
            "nvptx64-cuda",
            "-mcpu=sm_86",
            "-std=c++14",
            "-O2",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-fdenormal-fp-math=ieee",
            "-DQS_REQUIRE_PRECISE=1",
            "-Wno-unused-command-line-argument",
            "-emit-llvm",
            "-S",
        };
        try runCmd(allocator, io, &(common ++ [_][]const u8{ p_gen, "-o", ll_gen_p }));
        try runCmd(allocator, io, &(common ++ [_][]const u8{ p_dir, "-o", ll_dir_p }));
        try runCmd(allocator, io, &(common ++ [_][]const u8{ p_mut, "-o", ll_mut_p }));

        const t_gen = try cwd.readFileAlloc(io, ll_gen_p, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(t_gen);
        const t_dir = try cwd.readFileAlloc(io, ll_dir_p, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(t_dir);
        const t_mut = try cwd.readFileAlloc(io, ll_mut_p, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(t_mut);

        const n_gen = try extractNormalizedFnIr(allocator, t_gen, "qs_fus__smoke_map_identity");
        defer allocator.free(n_gen);
        const n_dir = try extractNormalizedFnIr(allocator, t_dir, "qs_direct__smoke_map_identity");
        defer allocator.free(n_dir);
        const n_mut = try extractNormalizedFnIr(allocator, t_mut, "qs_fus__smoke_map_identity");
        defer allocator.free(n_mut);

        try checkPairAndMutant("nvptx-llvm-ir", n_gen, n_dir, n_mut);
    }

    // 2. Optional Apple Metal AIR + llvm-dis proof when pinned binaries are passed via env
    //    (zero bare `xcrun` calls inside tests/build).
    const metal_env = std.c.getenv("QS_METAL_BIN");
    const dis_env = std.c.getenv("QS_LLVM_DIS_BIN");
    if (metal_env != null and dis_env != null) {
        const metal_bin = std.mem.span(metal_env.?);
        const dis_bin = std.mem.span(dis_env.?);
        if (metal_bin.len > 0 and dis_bin.len > 0) {
            const air_gen_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_gen.air" });
            defer allocator.free(air_gen_p);
            const air_dir_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_dir.air" });
            defer allocator.free(air_dir_p);
            const air_mut_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_mut.air" });
            defer allocator.free(air_mut_p);
            const ll_gen_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_gen_air.ll" });
            defer allocator.free(ll_gen_p);
            const ll_dir_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_dir_air.ll" });
            defer allocator.free(ll_dir_p);
            const ll_mut_p = try std.fs.path.join(allocator, &.{ work_dir, "zo_mut_air.ll" });
            defer allocator.free(ll_mut_p);

            const mflags = [_][]const u8{
                metal_bin,
                "-std=metal3.2",
                "-O2",
                "-fmetal-math-mode=safe",
                "-DQS_REQUIRE_PRECISE=1",
                "-c",
            };
            try runCmd(allocator, io, &(mflags ++ [_][]const u8{ p_gen, "-o", air_gen_p }));
            try runCmd(allocator, io, &(mflags ++ [_][]const u8{ p_dir, "-o", air_dir_p }));
            try runCmd(allocator, io, &(mflags ++ [_][]const u8{ p_mut, "-o", air_mut_p }));

            try runCmd(allocator, io, &.{ dis_bin, "-opaque-pointers=0", air_gen_p, "-o", ll_gen_p });
            try runCmd(allocator, io, &.{ dis_bin, "-opaque-pointers=0", air_dir_p, "-o", ll_dir_p });
            try runCmd(allocator, io, &.{ dis_bin, "-opaque-pointers=0", air_mut_p, "-o", ll_mut_p });

            const t_gen = try cwd.readFileAlloc(io, ll_gen_p, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(t_gen);
            const t_dir = try cwd.readFileAlloc(io, ll_dir_p, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(t_dir);
            const t_mut = try cwd.readFileAlloc(io, ll_mut_p, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(t_mut);

            const n_gen = try extractNormalizedFnIr(allocator, t_gen, "qs_fus__smoke_map_identity");
            defer allocator.free(n_gen);
            const n_dir = try extractNormalizedFnIr(allocator, t_dir, "qs_direct__smoke_map_identity");
            defer allocator.free(n_dir);
            const n_mut = try extractNormalizedFnIr(allocator, t_mut, "qs_fus__smoke_map_identity");
            defer allocator.free(n_mut);

            try checkPairAndMutant("metal-air-llvm-dis", n_gen, n_dir, n_mut);
        }
    }

    try cwd.writeFile(io, .{ .sub_path = out_ok_path, .data = "ok\n" });
}
