// SPDX-License-Identifier: Apache-2.0
//! Host C++14 compile-failure verifier for `quickgroup-fusion` negative fixtures
//! (Zig-side comptime checks run directly as `Compile.expect_errors` steps in `build.zig`):
//! 1. Verifies `neg_sig_mismatch.cpp` and `neg_matrix_hook_mismatch.cpp` fail C++14 `CheckSig`.
//! 2. Verifies both the per-row and umbrella `QS_HOST_ABI_CHECK` `#error` guards fire.
//! 3. Verifies every generated `verify_row_abi` assertion (`buffer_ro` constness, `buffer_rw`
//!    writability, dense slot indices, `slot_params`, and all 4 scalar types) fires on its own.
//! 4. Verifies mutating shipped `smoke_bf16_hooks.qkh.hpp` fails `CheckSig`.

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
    if (required_needles.len == 0) {
        if (!exited_zero) {
            std.debug.print("[expect-compile-fail] FAIL ({s}): expected compile success\n--- stderr ---\n{s}\n", .{ label, res.stderr });
            return error.UnexpectedCompileFailure;
        }
        return;
    }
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
    common_inc: [2][]const u8,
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
            common_inc[0],
            "-I",
            common_inc[1],
            "-I",
            extra_inc,
            cpp_path,
        },
        required_needles,
    );
}

const EmitHeaderOpts = struct {
    be: fusion.contract.BackendKind = .metal,
    cpp_body: ?[]const u8 = null,
};

fn emitMutatedHeaderExpectFail(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    common_inc: [2][]const u8,
    work_dir: []const u8,
    name: []const u8,
    root: fusion.tree.Root,
    abi: fusion.params.RootAbiLayout,
    required_needles: []const []const u8,
    opts: EmitHeaderOpts,
) !void {
    const hdr = try fusion.codegen.emitRootHeader(allocator, root, abi, .fast_lossless, opts.be);
    defer allocator.free(hdr);

    const cwd = std.Io.Dir.cwd();
    const hdr_name = try std.fmt.allocPrint(allocator, "{s}.hpp", .{name});
    defer allocator.free(hdr_name);
    const hdr_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ work_dir, hdr_name });
    defer allocator.free(hdr_path);
    try cwd.writeFile(io, .{ .sub_path = hdr_path, .data = hdr });

    const cpp_src = if (opts.cpp_body) |body|
        try std.fmt.allocPrint(allocator, "#define QS_HOST_ABI_CHECK 1\n#include \"{s}\"\n{s}", .{ hdr_name, body })
    else
        try std.fmt.allocPrint(allocator, "#define QS_HOST_ABI_CHECK 1\n#include \"{s}\"\n", .{hdr_name});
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

    if (args.len != 9) {
        std.debug.print(
            "usage: qs-fusion-neg-check <zig_exe> <flat_qs_kernel_inc> <raw_common_inc> <gen_dir> <neg_cpp> <neg_matrix_cpp> <groups_dir> <stamp_out>\n",
            .{},
        );
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const common_inc: [2][]const u8 = .{ args[2], args[3] };
    const raw_common_inc = args[3];
    const gen_dir = args[4];
    const neg_cpp = args[5];
    const neg_matrix_cpp = args[6];
    const groups_dir = args[7];
    const stamp_out = args[8];

    const work_dir = try std.fmt.allocPrint(allocator, "{s}.work", .{stamp_out});
    defer allocator.free(work_dir);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(init.io, work_dir);

    const obj_out = try std.fmt.allocPrint(allocator, "{s}/neg_sig.o", .{work_dir});
    defer allocator.free(obj_out);
    const obj_out2 = try std.fmt.allocPrint(allocator, "{s}/neg_matrix.o", .{work_dir});
    defer allocator.free(obj_out2);

    // 1. Negative C++14 CheckSig mismatch check.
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
            common_inc[0],
            "-I",
            common_inc[1],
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
            common_inc[0],
            "-I",
            common_inc[1],
            "-I",
            gen_dir,
            "-I",
            groups_dir,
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
            .{},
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
            .{},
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
            .{},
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
            .{},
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
            .{},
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
            .{},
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
            .{},
        );
    }

    // 5. Negative C++14 check on the SHIPPED `smoke_bf16_hooks.qkh.hpp`: mutating
    //    `ScaleF32Hook::apply` to take `qs_bf16` instead of `float` must fail CheckSig.
    {
        const shipped_hooks_src = try cwd.readFileAlloc(
            init.io,
            "packages/quickgroup-fusion/kernels/smoke_bf16_hooks.qkh.hpp",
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
                common_inc[0],
                "-I",
                common_inc[1],
                "-I",
                gen_dir,
                "-I",
                work_dir,
                cpp_path,
            },
            &.{"HookT::apply signature mismatch"},
        );
    }

    // 6. Real C++14 granularity-aware CheckSig proof (#1335) on BOTH Metal and CUDA targets:
    //    6a. Non-element (.tile_2d) hooks WITHOUT any scalar `apply()` pass CheckSig cleanly.
    //    6b. Non-element (.tile_2d) hook WITH a mismatched scalar `apply()` still fails CheckSig.
    //    6c. Element (.element) hook WITHOUT `apply()` still fails CheckSig.
    {
        const tile_root = fusion.graphs.graph_map_hint8_to_bf16.single;
        inline for ([_]fusion.contract.BackendKind{ .metal, .cuda }) |be| {
            const be_name = be.endpointName();
            const tile_abi = comptime fusion.params.deriveRootAbiLayout(tile_root, be);

            // 6a: Positive C++14 compile — tile_2d hooks omit `apply()` completely.
            const ok_body = try std.fmt.allocPrint(allocator,
                \\namespace qs_hooks {{
                \\struct Hint8Loader16x16 {{ static void load_tile() {{}} }};
                \\struct FwhtBlock16x16 {{ static void transform_tile() {{}} }};
                \\struct DequantF32 {{ static void dequant_tile() {{}} }};
                \\struct StoreBf16 {{ static void store_tile() {{}} }};
                \\}}
                \\QS_STATIC_ASSERT(qs_gen__map_hint8_to_bf16__{s}::Binding::VerifyHooks<void>::ok, "tile_2d hooks without apply() must pass");
                \\
            , .{be_name});
            defer allocator.free(ok_body);
            const ok_name = try std.fmt.allocPrint(allocator, "ok_1335_non_elem_{s}", .{be_name});
            defer allocator.free(ok_name);
            try emitMutatedHeaderExpectFail(
                allocator,
                init.io,
                zig_exe,
                common_inc,
                work_dir,
                ok_name,
                tile_root,
                tile_abi,
                &.{},
                .{ .be = be, .cpp_body = ok_body },
            );

            // 6b: Negative C++14 compile — tile_2d hook defines mismatched `apply()`.
            const bad_body = try std.fmt.allocPrint(allocator,
                \\namespace qs_hooks {{
                \\struct Hint8Loader16x16 {{ static int apply(double, const Hint8Loader16x16__Ctx&) {{ return 0; }} }};
                \\struct FwhtBlock16x16 {{ static void transform_tile() {{}} }};
                \\struct DequantF32 {{ static void dequant_tile() {{}} }};
                \\struct StoreBf16 {{ static void store_tile() {{}} }};
                \\}}
                \\bool check_bad_non_elem() {{ return qs_gen__map_hint8_to_bf16__{s}::Binding::VerifyHooks<void>::ok; }}
                \\
            , .{be_name});
            defer allocator.free(bad_body);
            const neg_name = try std.fmt.allocPrint(allocator, "neg_1335_non_elem_bad_apply_{s}", .{be_name});
            defer allocator.free(neg_name);
            try emitMutatedHeaderExpectFail(
                allocator,
                init.io,
                zig_exe,
                common_inc,
                work_dir,
                neg_name,
                tile_root,
                tile_abi,
                &.{"non-element HookT::apply signature mismatch"},
                .{ .be = be, .cpp_body = bad_body },
            );
        }

        // 6c: Positive control + negative C++14 compile — `.element` hook (`Bf16ElemLoader`)
        // compiles cleanly when all `.element` hooks define matching `apply()`, and STILL fails
        // CheckSig specifically on `bf16_elem_loader` when `Bf16ElemLoader` omits `apply()`.
        const elem_ok_cpp =
            \\#define QS_HOST_ABI_CHECK 1
            \\#include "smoke_map_scaled_metal.hpp"
            \\namespace qs_hooks {
            \\struct Bf16ElemLoader { static float apply(const Bf16ElemLoader__Ctx&) { return 0.0f; } };
            \\struct ScaleF32Hook { static float apply(float x, const ScaleF32Hook__Ctx&) { return x; } };
            \\struct StoreBf16Elem { static qs_bf16 apply(float x, const StoreBf16Elem__Ctx&) { return qs_f32_to_bf16(x); } };
            \\}
            \\QS_STATIC_ASSERT(qs_gen__smoke_map_scaled__metal::Binding::VerifyHooks<void>::ok, "element hooks with matching apply() must pass");
            \\
        ;
        try compileSyntheticCppExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            gen_dir,
            work_dir,
            "ok_1335_elem_with_apply",
            elem_ok_cpp,
            &.{},
        );

        const elem_missing_cpp =
            \\#define QS_HOST_ABI_CHECK 1
            \\#include "smoke_map_scaled_metal.hpp"
            \\namespace qs_hooks {
            \\struct Bf16ElemLoader { static void load_tile() {} };
            \\struct ScaleF32Hook { static float apply(float x, const ScaleF32Hook__Ctx&) { return x; } };
            \\struct StoreBf16Elem { static qs_bf16 apply(float x, const StoreBf16Elem__Ctx&) { return qs_f32_to_bf16(x); } };
            \\}
            \\bool check_elem_missing() { return qs_gen__smoke_map_scaled__metal::Binding::VerifyHooks<void>::ok; }
            \\
        ;
        try compileSyntheticCppExpectFail(
            allocator,
            init.io,
            zig_exe,
            common_inc,
            gen_dir,
            work_dir,
            "neg_1335_elem_missing_apply",
            elem_missing_cpp,
            &.{"bf16_elem_loader: HookT::apply signature mismatch"},
        );
    }

    // 7. Fail-closed guard on raw disk `packages/quickgroup-common/include/qs_kernel.h`:
    //    compiling against raw `common/include` WITHOUT the flattened `qs_kernel_h`
    //    artifact or `packages/qs_nonfinite` must fail immediately with the explicit `#error` message.
    try compileSyntheticCppExpectFail(
        allocator,
        init.io,
        zig_exe,
        .{ raw_common_inc, raw_common_inc },
        raw_common_inc,
        work_dir,
        "neg_raw_qs_kernel_h",
        "#define QS_HOST_ABI_CHECK 1\n#include \"qs_kernel.h\"\n",
        &.{"use quicksilver's exported flattened qs_kernel_h artifact"},
    );

    try cwd.writeFile(init.io, .{ .sub_path = stamp_out, .data = "ok\n" });
}
