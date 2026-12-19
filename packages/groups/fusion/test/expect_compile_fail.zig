// SPDX-License-Identifier: Apache-2.0
//! Host compile-failure verifier for `quickgroup-fusion` negative fixtures:
//! 1. Verifies `bad_graph_comptime.zig` fails Zig comptime with structured diagnostics.
//! 2. Verifies `neg_sig_mismatch.cpp` and `neg_matrix_hook_mismatch.cpp` fail C++14 `CheckSig`.
//! 3. Verifies both the per-row and umbrella `QS_HOST_ABI_CHECK` `#error` guards fire.
//! 4. Verifies every generated `verify_row_abi` assertion (`buffer_ro` constness, `buffer_rw`
//!    writability, dense slot indices, `slot_params`, and all 4 scalar types) fires on its own.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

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

fn compileSyntheticCppExpectFail(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    common_inc: []const u8,
    extra_inc: []const u8,
    work_dir: []const u8,
    name: []const u8,
    cpp_src: []const u8,
    required_needles: []const []const u8,
) !void {
    const cwd = std.Io.Dir.cwd();
    const cpp_path = try std.fmt.allocPrint(allocator, "{s}/{s}.cpp", .{ work_dir, name });
    defer allocator.free(cpp_path);
    const obj_path = try std.fmt.allocPrint(allocator, "{s}/{s}.o", .{ work_dir, name });
    defer allocator.free(obj_path);

    try cwd.writeFile(io, .{ .sub_path = cpp_path, .data = cpp_src });
    try runExpectFail(
        allocator,
        io,
        name,
        &.{
            zig_exe,
            "c++",
            "-std=c++14",
            "-c",
            "-o",
            obj_path,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            common_inc,
            "-I",
            extra_inc,
            cpp_path,
        },
        required_needles,
    );
}

fn emitMutatedHeaderExpectFail(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    common_inc: []const u8,
    work_dir: []const u8,
    name: []const u8,
    root: fusion.tree.Root,
    abi: fusion.params.RootAbiLayout,
    required_needles: []const []const u8,
) !void {
    const hdr = try fusion.codegen.emitRootHeader(allocator, root, abi, .fast_lossless, .metal);
    defer allocator.free(hdr);

    const cwd = std.Io.Dir.cwd();
    const hdr_name = try std.fmt.allocPrint(allocator, "{s}.hpp", .{name});
    defer allocator.free(hdr_name);
    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ work_dir, hdr_name });
    defer allocator.free(hdr_path);
    try cwd.writeFile(io, .{ .sub_path = hdr_path, .data = hdr });

    const cpp_src = try std.fmt.allocPrint(
        allocator,
        "#define QS_HOST_ABI_CHECK 1\n#include \"{s}\"\n",
        .{hdr_name},
    );
    defer allocator.free(cpp_src);

    try compileSyntheticCppExpectFail(
        allocator,
        io,
        zig_exe,
        common_inc,
        work_dir,
        work_dir,
        name,
        cpp_src,
        required_needles,
    );
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 11 or ((args.len - 11) % 3) != 0) {
        std.debug.print(
            "usage: qs-fusion-neg-check <zig_exe> <bad_zig> <fusion_root> <qs_root> <qs_metal_c> <common_inc> <gen_dir> <neg_cpp> <neg_matrix_cpp> <stamp_out> [--core-dep <name> <path>]...\n",
            .{},
        );
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const bad_zig = args[2];
    const fusion_root = args[3];
    const qs_root = args[4];
    const qs_metal_c = args[5];
    const common_inc = args[6];
    const gen_dir = args[7];
    const neg_cpp = args[8];
    const neg_matrix_cpp = args[9];
    const stamp_out = args[10];

    const CoreDep = struct {
        name: []const u8,
        path: []const u8,
    };
    var core_deps: std.ArrayListUnmanaged(CoreDep) = .empty;
    defer core_deps.deinit(allocator);
    var has_fsopen = false;
    var has_kg_hdr = false;
    var arg_i: usize = 11;
    while (arg_i < args.len) : (arg_i += 3) {
        if (!std.mem.eql(u8, args[arg_i], "--core-dep")) {
            std.debug.print("unexpected flag '{s}' (expected --core-dep)\n", .{args[arg_i]});
            std.process.exit(2);
        }
        const dep_name = args[arg_i + 1];
        if (std.mem.eql(u8, dep_name, "fsopen")) has_fsopen = true;
        if (std.mem.eql(u8, dep_name, "quickgroup_common_header")) has_kg_hdr = true;
        try core_deps.append(allocator, .{ .name = dep_name, .path = args[arg_i + 2] });
    }

    const work_dir = try std.fmt.allocPrint(allocator, "{s}.work", .{stamp_out});
    defer allocator.free(work_dir);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(init.io, work_dir);

    const obj_out = try std.fmt.allocPrint(allocator, "{s}/neg_sig.o", .{work_dir});
    defer allocator.free(obj_out);
    const obj_out2 = try std.fmt.allocPrint(allocator, "{s}/neg_matrix.o", .{work_dir});
    defer allocator.free(obj_out2);

    const m_root = try std.fmt.allocPrint(allocator, "-Mroot={s}", .{bad_zig});
    defer allocator.free(m_root);
    const m_fusion = try std.fmt.allocPrint(allocator, "-Mquickgroup_fusion={s}", .{fusion_root});
    defer allocator.free(m_fusion);
    const m_qs = try std.fmt.allocPrint(allocator, "-Mquicksilver={s}", .{qs_root});
    defer allocator.free(m_qs);
    const m_metal_c = try std.fmt.allocPrint(allocator, "-Mqs_metal_c={s}", .{qs_metal_c});
    defer allocator.free(m_metal_c);

    var owned_flags: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_flags.items) |s| allocator.free(s);
        owned_flags.deinit(allocator);
    }
    var zig_argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer zig_argv.deinit(allocator);

    try zig_argv.appendSlice(allocator, &.{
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
    });
    for (core_deps.items) |d| {
        try zig_argv.appendSlice(allocator, &.{ "--dep", d.name });
    }
    try zig_argv.appendSlice(allocator, &.{ m_qs, m_metal_c });
    for (core_deps.items) |d| {
        if (has_fsopen and std.mem.eql(u8, d.name, "quickformats")) {
            try zig_argv.appendSlice(allocator, &.{ "--dep", "fsopen" });
        }
        if (has_kg_hdr and std.mem.eql(u8, d.name, "quickgroup_llm")) {
            try zig_argv.appendSlice(allocator, &.{ "--dep", "quickgroup_common_header" });
        }
        const m_flag = try std.fmt.allocPrint(allocator, "-M{s}={s}", .{ d.name, d.path });
        try owned_flags.append(allocator, m_flag);
        try zig_argv.append(allocator, m_flag);
    }

    // 1. Negative Zig comptime graph check.
    try runExpectFail(
        allocator,
        init.io,
        "bad_graph_comptime.zig",
        zig_argv.items,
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

    // 3. Negative C++14 umbrella macro CheckSig check on a non-RmsScale node (FwhtBlock16x16).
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

    // 4. Negative C++14 checks: bare host without QS_HOST_ABI_CHECK fails closed on both
    //    dual-mode per-row header (via qs_kernel.h target guard) and host-only umbrella header.
    try compileSyntheticCppExpectFail(
        allocator,
        init.io,
        zig_exe,
        common_inc,
        gen_dir,
        work_dir,
        "neg_no_host_guard_row",
        "#include \"linear_rms_scale_metal.hpp\"\n",
        &.{"Unsupported target for qs_kernel.h"},
    );
    try compileSyntheticCppExpectFail(
        allocator,
        init.io,
        zig_exe,
        common_inc,
        gen_dir,
        work_dir,
        "neg_no_host_guard_umbrella",
        "#include \"all_matrix_headers.hpp\"\n",
        &.{"Generated fusion ABI umbrella header is host-check only"},
    );

    // 5. Individual negative C++14 checks for every verify_row_abi assertion.
    const rms_root = fusion.graphs.graph_linear_rms_scale.single;
    const rms_base = comptime fusion.params.deriveRootAbiLayout(rms_root, .metal);

    var ro_idx: ?usize = null;
    var rw_idx: ?usize = null;
    for (rms_base.buffers, 0..) |b, i| {
        if (b.isConst() and ro_idx == null) ro_idx = i;
        if (!b.isConst() and rw_idx == null) rw_idx = i;
    }
    const ro_i = ro_idx orelse return error.MissingRoBuffer;
    const rw_i = rw_idx orelse return error.MissingRwBuffer;

    // 5a. buffer_ro emitted non-const -> only "buffer_ro must be const" fires.
    {
        var bufs: [rms_base.buffers.len]fusion.params.BufferBinding = undefined;
        @memcpy(&bufs, rms_base.buffers);
        bufs[ro_i].role = .buffer_rw;
        var abi = rms_base;
        abi.buffers = &bufs;
        try emitMutatedHeaderExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            work_dir,
            "neg_abi_ro_const",
            rms_root,
            abi,
            &.{"buffer_ro must be const"},
        );
    }

    // 5b. buffer_rw emitted const -> only "buffer_rw must be writable" fires.
    {
        var bufs: [rms_base.buffers.len]fusion.params.BufferBinding = undefined;
        @memcpy(&bufs, rms_base.buffers);
        bufs[rw_i].role = .buffer_ro;
        var abi = rms_base;
        abi.buffers = &bufs;
        try emitMutatedHeaderExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            work_dir,
            "neg_abi_rw_writable",
            rms_root,
            abi,
            &.{"buffer_rw must be writable"},
        );
    }

    // 5c. buffer_ro slot index non-dense -> only "buffer_ro slot must be dense 0..N-1" fires.
    {
        var bufs: [rms_base.buffers.len]fusion.params.BufferBinding = undefined;
        @memcpy(&bufs, rms_base.buffers);
        bufs[ro_i].index = 99;
        var abi = rms_base;
        abi.buffers = &bufs;
        try emitMutatedHeaderExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            work_dir,
            "neg_abi_ro_dense",
            rms_root,
            abi,
            &.{"buffer_ro slot must be dense 0..N-1"},
        );
    }

    // 5d. buffer_rw slot index non-dense -> only "buffer_rw slot must be dense 0..N-1" fires.
    {
        var bufs: [rms_base.buffers.len]fusion.params.BufferBinding = undefined;
        @memcpy(&bufs, rms_base.buffers);
        bufs[rw_i].index = 99;
        var abi = rms_base;
        abi.buffers = &bufs;
        try emitMutatedHeaderExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            work_dir,
            "neg_abi_rw_dense",
            rms_root,
            abi,
            &.{"buffer_rw slot must be dense 0..N-1"},
        );
    }

    // 5e. slot_params != buffer_count -> only "Params slot must equal buffer_count" fires.
    {
        var abi = rms_base;
        abi.params_buffer_index = 99;
        try emitMutatedHeaderExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            work_dir,
            "neg_abi_params_slot",
            rms_root,
            abi,
            &.{"Params slot must equal buffer_count"},
        );
    }

    // 5f-5g. Same-size wrong C++ scalar types on rope_append_kv (u32, i32) so sizeof/alignof/offsetof
    //        all pass and ONLY the individual RowAbiVerifyVisitor scalar assert fires.
    //        (.scalar_u64 is structurally omitted from fusion OperandSpec.)
    const rope_root = fusion.graphs.graph_rope_append_kv.single;
    const rope_base = comptime fusion.params.deriveRootAbiLayout(rope_root, .metal);
    const rope_cases = [_]struct {
        label: []const u8,
        role: fusion.contract.OperandRole,
        wrong_cpp: []const u8,
        needle: []const u8,
    }{
        .{ .label = "neg_abi_scalar_u32", .role = .scalar_u32, .wrong_cpp = "qs_i32", .needle = "scalar_u32 must be qs_u32" },
        .{ .label = "neg_abi_scalar_i32", .role = .scalar_i32, .wrong_cpp = "qs_u32", .needle = "scalar_i32 must be qs_i32" },
    };
    for (rope_cases) |tc| {
        var fields: [rope_base.param_fields.len]fusion.params.ParamFieldLayout = undefined;
        @memcpy(&fields, rope_base.param_fields);
        var found = false;
        for (&fields) |*f| {
            if (f.role == tc.role) {
                f.cpp_type = tc.wrong_cpp;
                found = true;
                break;
            }
        }
        if (!found) return error.MissingScalarField;
        var abi = rope_base;
        abi.param_fields = &fields;
        try emitMutatedHeaderExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            work_dir,
            tc.label,
            rope_root,
            abi,
            &.{tc.needle},
        );
    }

    // 5i. Same-size wrong C++ scalar type for scalar_f32 (down_proj_hint8_residual.residual_alpha).
    {
        const dp_root = fusion.graphs.graph_down_proj_hint8_residual.single;
        const dp_base = comptime fusion.params.deriveRootAbiLayout(dp_root, .metal);
        var fields: [dp_base.param_fields.len]fusion.params.ParamFieldLayout = undefined;
        @memcpy(&fields, dp_base.param_fields);
        var found = false;
        for (&fields) |*f| {
            if (f.role == .scalar_f32) {
                f.cpp_type = "qs_u32";
                found = true;
                break;
            }
        }
        if (!found) return error.MissingScalarField;
        var abi = dp_base;
        abi.param_fields = &fields;
        try emitMutatedHeaderExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            work_dir,
            "neg_abi_scalar_f32",
            dp_root,
            abi,
            &.{"scalar_f32 must be float"},
        );
    }

    // 6. Negative Zig comptime check: oversize Params (> MAX_INLINE_BYTES) fails to compile.
    {
        const bad_inline_path = try std.fs.path.join(allocator, &.{ work_dir, "neg_max_inline_bytes.zig" });
        defer allocator.free(bad_inline_path);
        const bad_inline_src =
            \\const fusion = @import("quickgroup_fusion");
            \\comptime {
            \\    // RopeAppendKvParams is 12 bytes; limit 8 proves deriveRootAbiLayout's MAX_INLINE_BYTES guard fires.
            \\    _ = fusion.params.deriveRootAbiLayoutWithLimit(fusion.graphs.graph_rope_append_kv.single, .metal, 8);
            \\}
            \\pub export fn trigger() void {}
            \\
        ;
        try cwd.writeFile(init.io, .{ .sub_path = bad_inline_path, .data = bad_inline_src });
        const m_bad_inline = try std.fmt.allocPrint(allocator, "-Mroot={s}", .{bad_inline_path});
        defer allocator.free(m_bad_inline);
        var inline_argv: std.ArrayList([]const u8) = .empty;
        defer inline_argv.deinit(allocator);
        try inline_argv.appendSlice(allocator, zig_argv.items);
        // Replace `-Mroot=<bad_graph_comptime.zig>` (index 5) with our oversize-Params fixture.
        inline_argv.items[5] = m_bad_inline;
        try runExpectFail(
            allocator,
            init.io,
            "neg_max_inline_bytes.zig",
            inline_argv.items,
            &.{"Root Params struct exceeds qs.types.MAX_INLINE_BYTES"},
        );
    }

    // 7. Negative C++14 check on the SHIPPED `smoke_bf16_hooks.qkh.hpp`: mutating
    //    `ScaleF32Hook::apply` to take `qs_bf16` instead of `float` must fail CheckSig.
    {
        const shipped_hooks_src = try cwd.readFileAlloc(
            init.io,
            "packages/groups/fusion/kernels/smoke_bf16_hooks.qkh.hpp",
            allocator,
            .limited(1024 * 1024),
        );
        defer allocator.free(shipped_hooks_src);

        const orig_sig = "static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx)";
        const bad_sig = "static QS_DEVICE QS_FORCEINLINE float apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx)";
        if (std.mem.indexOf(u8, shipped_hooks_src, orig_sig) == null) {
            return error.MissingScaleF32HookAnchor;
        }
        const mutated_hooks = try std.mem.replaceOwned(u8, allocator, shipped_hooks_src, orig_sig, bad_sig);
        defer allocator.free(mutated_hooks);

        const mut_hooks_path = try std.fs.path.join(allocator, &.{ work_dir, "mutated_smoke_bf16_hooks.qkh.hpp" });
        defer allocator.free(mut_hooks_path);
        try cwd.writeFile(init.io, .{ .sub_path = mut_hooks_path, .data = mutated_hooks });

        const cpp_src =
            \\#define QS_HOST_ABI_CHECK 1
            \\#include "smoke_map_scaled_metal.hpp"
            \\#include "mutated_smoke_bf16_hooks.qkh.hpp"
            \\bool check_shipped_scale_hook() {
            \\    return qs_gen__smoke_map_scaled__metal::Binding::VerifyHooks<void>::ok;
            \\}
            \\
        ;
        const cpp_path = try std.fs.path.join(allocator, &.{ work_dir, "neg_shipped_scale_hook.cpp" });
        defer allocator.free(cpp_path);
        const obj_path = try std.fs.path.join(allocator, &.{ work_dir, "neg_shipped_scale_hook.o" });
        defer allocator.free(obj_path);
        try cwd.writeFile(init.io, .{ .sub_path = cpp_path, .data = cpp_src });

        try runExpectFail(
            allocator,
            init.io,
            "neg_shipped_scale_hook.cpp",
            &.{
                zig_exe,
                "c++",
                "-std=c++14",
                "-c",
                "-o",
                obj_path,
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                common_inc,
                "-I",
                gen_dir,
                "-I",
                work_dir,
                cpp_path,
            },
            &.{"HookT::apply signature mismatch"},
        );
    }

    // 8. Negative Zig comptime check: tee_store with out_arity == 3 fails assertValidGraph at comptime.
    {
        const bad_tee_path = try std.fs.path.join(allocator, &.{ work_dir, "neg_tee_arity.zig" });
        defer allocator.free(bad_tee_path);
        const bad_tee_src =
            \\const fusion = @import("quickgroup_fusion");
            \\comptime {
            \\    var bad_store = fusion.graphs.node_x3_bf16_tee_store;
            \\    bad_store.contract.out_arity = 3;
            \\    var bad_graph = fusion.graphs.graph_x3_tee_store;
            \\    bad_graph.single.map.slots.store = &bad_store;
            \\    fusion.tree.assertValidGraph(bad_graph, .fast_lossless, .metal);
            \\}
            \\pub export fn trigger() void {}
            \\
        ;
        try cwd.writeFile(init.io, .{ .sub_path = bad_tee_path, .data = bad_tee_src });
        const m_bad_tee = try std.fmt.allocPrint(allocator, "-Mroot={s}", .{bad_tee_path});
        defer allocator.free(m_bad_tee);
        var tee_argv: std.ArrayList([]const u8) = .empty;
        defer tee_argv.deinit(allocator);
        try tee_argv.appendSlice(allocator, zig_argv.items);
        tee_argv.items[5] = m_bad_tee;
        try runExpectFail(
            allocator,
            init.io,
            "neg_tee_arity.zig",
            tee_argv.items,
            &.{"tee_store (X3) must declare out_arity == 2"},
        );
    }

    try cwd.writeFile(init.io, .{ .sub_path = stamp_out, .data = "ok\n" });
}
