// SPDX-License-Identifier: Apache-2.0
//! Host compile-failure verifier for `op_contract` comptime declaration checks and
//! `DispatchTicket` type-level enforcement:
//! - `OpContract` structural checks (`in_place_with` role, contiguous `Arg`, required `.kernels`,
//!   non-empty & duplicate-free route kernel lists).
//! - `DispatchTicket` empty literal refusal (`.{}` fails to compile) and test-only
//!   `mintTestTicket` refusal outside `zig test`.
//! - Ticketed `Encoder` dispatch refusal (`Encoder.bindPipeline`, `Encoder.launchThreadgroups`,
//!   `Encoder.launchThreads` fail to compile when called without a ticket, with a positive
//!   control proving the same module graph compiles cleanly when a validated ticket is supplied).

const std = @import("std");

const CoreDep = struct {
    name: []const u8,
    path: []const u8,
};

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

fn runWithCore(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    qs_root: []const u8,
    qs_metal_c: []const u8,
    precompiled_stub: []const u8,
    core_deps: []const CoreDep,
    work_dir: []const u8,
    label: []const u8,
    src: []const u8,
    expected_needle: ?[]const u8,
) !void {
    const cwd = std.Io.Dir.cwd();
    const zig_path = try std.fmt.allocPrint(allocator, "{s}/{s}.zig", .{ work_dir, label });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = src });

    var owned_flags: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_flags.items) |s| allocator.free(s);
        owned_flags.deinit(allocator);
    }
    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);

    const m_root = try std.fmt.allocPrint(allocator, "-Mroot={s}", .{zig_path});
    try owned_flags.append(allocator, m_root);
    const m_qs = try std.fmt.allocPrint(allocator, "-Mquicksilver={s}", .{qs_root});
    try owned_flags.append(allocator, m_qs);
    const m_metal_c = try std.fmt.allocPrint(allocator, "-Mqs_metal_c={s}", .{qs_metal_c});
    try owned_flags.append(allocator, m_metal_c);
    const m_precomp = try std.fmt.allocPrint(allocator, "-Mprecompiled_metallibs={s}", .{precompiled_stub});
    try owned_flags.append(allocator, m_precomp);

    try argv.appendSlice(allocator, &.{
        zig_exe,
        "build-obj",
        "-fno-emit-bin",
        "--dep",
        "quicksilver",
        "--dep",
        "op_contract",
        m_root,
        "--dep",
        "qs_metal_c",
        "--dep",
        "precompiled_metallibs",
    });
    var has_fsopen = false;
    var has_kg_hdr = false;
    for (core_deps) |d| {
        if (std.mem.eql(u8, d.name, "fsopen")) has_fsopen = true;
        if (std.mem.eql(u8, d.name, "quickgroup_common_header")) has_kg_hdr = true;
        try argv.appendSlice(allocator, &.{ "--dep", d.name });
    }
    try argv.appendSlice(allocator, &.{ m_qs, m_metal_c, m_precomp });
    for (core_deps) |d| {
        if (has_fsopen and std.mem.eql(u8, d.name, "quickformats")) {
            try argv.appendSlice(allocator, &.{ "--dep", "fsopen" });
        }
        if (has_kg_hdr and std.mem.eql(u8, d.name, "quickgroup_llm")) {
            try argv.appendSlice(allocator, &.{ "--dep", "quickgroup_common_header" });
        }
        const m_flag = try std.fmt.allocPrint(allocator, "-M{s}={s}", .{ d.name, d.path });
        try owned_flags.append(allocator, m_flag);
        try argv.append(allocator, m_flag);
    }

    const res = try std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(2 * 1024 * 1024),
        .stderr_limit = .limited(2 * 1024 * 1024),
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    const exited_zero = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (expected_needle) |needle| {
        if (exited_zero) {
            std.debug.print("[op-contract-neg-check] FAIL ({s}): compiled unexpectedly\n", .{label});
            return error.UnexpectedCompileSuccess;
        }
        if (std.mem.indexOf(u8, res.stderr, needle) == null) {
            std.debug.print(
                "[op-contract-neg-check] FAIL ({s}): stderr missing `{s}`\n--- stderr ---\n{s}\n",
                .{ label, needle, res.stderr },
            );
            return error.MissingExpectedDiagnostic;
        }
    } else if (!exited_zero) {
        std.debug.print(
            "[op-contract-neg-check] FAIL ({s}): positive control failed to compile\n--- stderr ---\n{s}\n",
            .{ label, res.stderr },
        );
        return error.PositiveControlCompileFailed;
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 6 or (args.len - 6) % 3 != 0) {
        std.debug.print(
            "usage: op-contract-neg-check <zig_exe> <op_contract_root> <qs_root> <qs_metal_c> <stamp_out> [--core-dep <name> <path>]...\n",
            .{},
        );
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const op_contract_root = args[2];
    const qs_root = args[3];
    const qs_metal_c = args[4];
    const stamp_out = args[5];

    var core_deps: std.ArrayListUnmanaged(CoreDep) = .empty;
    defer core_deps.deinit(allocator);
    var arg_i: usize = 6;
    while (arg_i < args.len) : (arg_i += 3) {
        if (!std.mem.eql(u8, args[arg_i], "--core-dep")) {
            std.debug.print("unexpected flag '{s}' (expected --core-dep)\n", .{args[arg_i]});
            std.process.exit(2);
        }
        try core_deps.append(allocator, .{ .name = args[arg_i + 1], .path = args[arg_i + 2] });
    }

    const work_dir = try std.fmt.allocPrint(allocator, "{s}.work", .{stamp_out});
    defer allocator.free(work_dir);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(init.io, work_dir);

    const precompiled_stub = try std.fmt.allocPrint(allocator, "{s}/precompiled_metallibs.zig", .{work_dir});
    defer allocator.free(precompiled_stub);
    try cwd.writeFile(init.io, .{
        .sub_path = precompiled_stub,
        .data =
        \\pub const Entry = struct {
        \\    name: []const u8,
        \\    source_sha256: [32]u8,
        \\    lang_ver: u32,
        \\    math_mode: c_int,
        \\    metallib: []const u8,
        \\};
        \\pub const entries: []const Entry = &.{};
        \\
        ,
    });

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
        \\    .kernels = .init(.{ .metal = &.{"k0"} }),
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
        \\    .kernels = .init(.{ .metal = &.{"k0"} }),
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
        \\    .kernels = .init(.{ .metal = &.{"k0"} }),
        \\    .dims = dims,
        \\};
        \\comptime { oc.assertValidDecl(&bad); }
    ,
        "Arg enum values must be contiguous 0..N-1",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_missing_kernels_field",
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
        \\}
        \\const bad: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\    }),
        \\    .dims = dims,
        \\};
        \\comptime { _ = bad; }
    ,
        "missing struct field: kernels",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_empty_route_kernels",
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
        \\}
        \\const bad: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\    }),
        \\    .kernels = .init(.{ .metal = &.{} }),
        \\    .dims = dims,
        \\};
        \\comptime { oc.assertValidDecl(&bad); }
    ,
        "OpContract route kernel list must be non-empty",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_duplicate_route_kernels",
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
        \\}
        \\const bad: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\    }),
        \\    .kernels = .init(.{ .metal = &.{ "dup_k", "dup_k" } }),
        \\    .dims = dims,
        \\};
        \\comptime { oc.assertValidDecl(&bad); }
    ,
        "OpContract duplicate or colliding kernel id in route kernel list",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_custom_kernel_non_family",
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
        \\}
        \\const bad: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\    }),
        \\    .kernels = .init(.{ .metal = &.{"qs_ck_specific_kernel"} }),
        \\    .dims = dims,
        \\};
        \\comptime { oc.assertValidDecl(&bad); }
    ,
        "OpContract custom_kernel routes must authorize CUSTOM_KERNEL_FAMILY_NAME",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "bad_empty_ticket_literal",
        \\const oc = @import("op_contract");
        \\pub export fn trigger() void {
        \\    const t: oc.DispatchTicket = .{};
        \\    _ = t;
        \\}
    ,
        "missing struct field: dispatch_ticket_kernels",
    );

    try runExpectCompileFail(
        allocator,
        init.io,
        zig_exe,
        op_contract_root,
        work_dir,
        "test_mint_outside_test",
        \\const oc = @import("op_contract");
        \\pub export fn trigger() void {
        \\    _ = oc.mintTestTicket();
        \\}
    ,
        "op_contract.mintTestTicket is test-only",
    );

    // Positive control: full core module graph compiles cleanly when a validated ticket is supplied.
    try runWithCore(
        allocator,
        init.io,
        zig_exe,
        qs_root,
        qs_metal_c,
        precompiled_stub,
        core_deps.items,
        work_dir,
        "positive_control_with_ticket",
        \\const qs = @import("quicksilver");
        \\const oc = @import("op_contract");
        \\const Arg = enum(u8) { x = 0 };
        \\const Route = enum(u8) { metal = 0 };
        \\fn dims(_: *const oc.Facts(Arg), _: void) oc.Error!oc.Need(Arg, void) {
        \\    return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
        \\}
        \\const contract: oc.OpContract(Arg, Route, void, void) = .{
        \\    .args = .init(.{
        \\        .x = .{ .role = .buffer_ro, .required = true, .rank = oc.Rank.any, .dtypes = oc.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        \\    }),
        \\    .kernels = .init(.{ .metal = &.{"k_ok"} }),
        \\    .dims = dims,
        \\};
        \\fn runOk(enc: *qs.Encoder, pso: qs.Pipeline, f: *const oc.Facts(Arg)) qs.Error!void {
        \\    const v = try oc.validate(&contract, .metal, f, {});
        \\    const t = v.ticket();
        \\    try enc.bindPipeline(t, pso);
        \\    try enc.launchThreadgroups(t, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        \\    try enc.launchThreads(t, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        \\}
        \\comptime { _ = &runOk; }
    ,
        null,
    );

    // Ticketed Encoder methods fail to compile when called without a ticket.
    try runWithCore(
        allocator,
        init.io,
        zig_exe,
        qs_root,
        qs_metal_c,
        precompiled_stub,
        core_deps.items,
        work_dir,
        "bind_pipeline_no_ticket",
        \\const qs = @import("quicksilver");
        \\fn runBad(enc: *qs.Encoder, pso: qs.Pipeline) qs.Error!void {
        \\    try enc.bindPipeline(pso);
        \\}
        \\comptime { _ = &runBad; }
    ,
        "expected 2 argument(s), found 1",
    );

    try runWithCore(
        allocator,
        init.io,
        zig_exe,
        qs_root,
        qs_metal_c,
        precompiled_stub,
        core_deps.items,
        work_dir,
        "launch_threadgroups_no_ticket",
        \\const qs = @import("quicksilver");
        \\fn runBad(enc: *qs.Encoder) qs.Error!void {
        \\    try enc.launchThreadgroups(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        \\}
        \\comptime { _ = &runBad; }
    ,
        "expected 3 argument(s), found 2",
    );

    try runWithCore(
        allocator,
        init.io,
        zig_exe,
        qs_root,
        qs_metal_c,
        precompiled_stub,
        core_deps.items,
        work_dir,
        "launch_threads_no_ticket",
        \\const qs = @import("quicksilver");
        \\fn runBad(enc: *qs.Encoder) qs.Error!void {
        \\    try enc.launchThreads(.{ 1, 1, 1 }, .{ 1, 1, 1 });
        \\}
        \\comptime { _ = &runBad; }
    ,
        "expected 3 argument(s), found 2",
    );

    // Positive control: public `ext.Registry` kernel-group methods compile cleanly.
    try runWithCore(
        allocator,
        init.io,
        zig_exe,
        qs_root,
        qs_metal_c,
        precompiled_stub,
        core_deps.items,
        work_dir,
        "positive_control_registry_kernel_api",
        \\const qs = @import("quicksilver");
        \\fn runOk(reg: *qs.ext.Registry, desc: qs.kernel_groups.KernelDescriptor) qs.Error!void {
        \\    try reg.registerKernel(desc);
        \\    try reg.freeze();
        \\    _ = try reg.kernelCount();
        \\}
        \\comptime { _ = &runOk; }
    ,
        null,
    );

    // Direct `reg.kernel_state.*` calls from outside `plugin_registry.zig` must fail to compile
    // so callers cannot bypass `build_mu`, freeze phase, or reader-lease discipline.
    try runWithCore(
        allocator,
        init.io,
        zig_exe,
        qs_root,
        qs_metal_c,
        precompiled_stub,
        core_deps.items,
        work_dir,
        "registry_kernel_state_bypass_register",
        \\const std = @import("std");
        \\const qs = @import("quicksilver");
        \\const DummyErr = struct {
        \\    pub fn setFmt(comptime _: []const u8, _: anytype) void {}
        \\};
        \\fn runBad(reg: *qs.ext.Registry, desc: qs.kernel_groups.KernelDescriptor) qs.Error!void {
        \\    try reg.kernel_state.register(std.heap.page_allocator, desc, DummyErr);
        \\}
        \\comptime { _ = &runBad; }
    ,
        "is not marked 'pub'",
    );

    try runWithCore(
        allocator,
        init.io,
        zig_exe,
        qs_root,
        qs_metal_c,
        precompiled_stub,
        core_deps.items,
        work_dir,
        "registry_kernel_state_bypass_seal",
        \\const std = @import("std");
        \\const qs = @import("quicksilver");
        \\const DummyErr = struct {
        \\    pub fn setFmt(comptime _: []const u8, _: anytype) void {}
        \\};
        \\fn runBad(reg: *qs.ext.Registry) qs.Error!void {
        \\    try reg.kernel_state.sealAll(std.heap.page_allocator, DummyErr);
        \\}
        \\comptime { _ = &runBad; }
    ,
        "is not marked 'pub'",
    );

    try cwd.writeFile(init.io, .{ .sub_path = stamp_out, .data = "ok\n" });
}
