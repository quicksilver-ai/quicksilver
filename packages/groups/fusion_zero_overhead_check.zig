// SPDX-License-Identifier: Apache-2.0
//! Zero-overhead IR / Metal AIR proof and `--device-msl` AOT compilation check
//! for `quickgroup-fusion` (#223 box 1, PR 1a).
//!
//! 1. Compiles every generated `--device-msl` row (`smoke_map_identity`, `smoke_map_scaled`,
//!    `smoke_rope_empty`) with the row's own `MathOrder` -> `MathMode` flags:
//!    - Always on (macOS + Linux CI): freestanding NVPTX LLVM IR via `zig c++`.
//!    - On macOS: pinned Apple `metal` resolved strictly via
//!      `scripts/ci/fetch-pinned.sh --verify metal-toolchain` (6-field TSV parsed by
//!      `quickgroup_common.metal_verify_record.parse`; field 0 = `metal`).
//!      Under `CI`, any non-zero `--verify` exit fails closed (never skips). Outside `CI`,
//!      absence prints an explicit `SKIP` line.
//! 2. Zero-overhead proofs (both NVPTX LLVM IR and Apple Metal AIR via `metal -S -emit-llvm`):
//!    - `smoke_map_identity`: generated `qs_fus__smoke_map_identity` (empty prologue/epilogue
//!      chains) vs real `::qs_cores::MapCore::run<DirectMapBinding>` baseline + `+ 1.0f` mutant.
//!    - `smoke_rope_empty`: generated `qs_fus__smoke_rope_empty` (empty optional `.epilogue = null`
//!      slot) vs real `::qs_cores::RopeCore::run<DirectRopeBinding>` baseline + `+ 1.0f` mutant.
//!    - Compares BOTH the normalized function IR body AND every referenced `attributes #N = { ... }`
//!      group verbatim.

const std = @import("std");
const builtin = @import("builtin");
const math_mode_mod = @import("math_mode");
const fusion = @import("quickgroup_fusion");
const kg_common = @import("quickgroup_common");
const nax_int8_graphs = @import("nax_int8_graphs");
const nax_bf16_graphs = @import("nax_bf16_graphs");
const nax_graphs = @import("nax_graphs");
const ops_graphs = @import("ops_graphs");
const elem_graphs = @import("elem_graphs");
const llm_graphs = @import("llm_graphs");
const nax_bf16_air_proofs = @import("nax_bf16_air_proofs");
const nax_int8_air_proofs = @import("nax_int8_air_proofs");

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

/// Extract the LLVM IR function definition `define ... @<fn_name>(...) ... #K { ... }` PLUS
/// every `attributes #K = { ... }` group referenced on the function header line, normalizing
/// only the function symbol (`@<fn_name>` -> `@__NORM_FN__`) and attribute-group numbers
/// (`#K` -> `#__ATTR_0__`, ...). All instructions, types, and attribute contents stay verbatim.
fn extractNormalizedFnAndAttrsIr(
    allocator: std.mem.Allocator,
    ir_text: []const u8,
    fn_name: []const u8,
) ![]u8 {
    const needle = try std.fmt.allocPrint(allocator, "@{s}(", .{fn_name});
    defer allocator.free(needle);

    var pos: usize = 0;
    var fn_start: ?usize = null;
    var header_end: usize = 0;
    while (std.mem.indexOfPos(u8, ir_text, pos, "define ")) |dpos| {
        const line_end = std.mem.indexOfScalarPos(u8, ir_text, dpos, '\n') orelse ir_text.len;
        if (std.mem.indexOf(u8, ir_text[dpos..line_end], needle) != null) {
            fn_start = dpos;
            header_end = line_end;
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
    const header_line = ir_text[start..header_end];

    // Collect every `#<digits>` attribute group referenced on the function header line.
    var attr_ids: [8][]const u8 = undefined;
    var attr_count: usize = 0;
    var scan: usize = 0;
    while (std.mem.indexOfScalarPos(u8, header_line, scan, '#')) |hpos| {
        var j = hpos + 1;
        while (j < header_line.len and header_line[j] >= '0' and header_line[j] <= '9') : (j += 1) {}
        if (j > hpos + 1 and attr_count < attr_ids.len) {
            attr_ids[attr_count] = header_line[hpos..j]; // e.g. "#0"
            attr_count += 1;
        }
        scan = j;
    }

    const sym_pat = try std.fmt.allocPrint(allocator, "@{s}", .{fn_name});
    defer allocator.free(sym_pat);
    var norm_fn = try std.mem.replaceOwned(u8, allocator, raw_fn, sym_pat, "@__NORM_FN__");
    defer allocator.free(norm_fn);

    // Normalize C++ mangled function-local static/threadgroup symbol prefixes (`@_ZZ<len><fn_name>`).
    const local_pat = try std.fmt.allocPrint(allocator, "@_ZZ{d}{s}", .{ fn_name.len, fn_name });
    defer allocator.free(local_pat);
    if (std.mem.indexOf(u8, norm_fn, local_pat) != null) {
        const next_local = try std.mem.replaceOwned(u8, allocator, norm_fn, local_pat, "@_ZZ__NORM_FN__");
        allocator.free(norm_fn);
        norm_fn = next_local;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    // Normalize attribute group IDs in the function header and append each resolved attribute body.
    var attr_lines: std.ArrayList(u8) = .empty;
    defer attr_lines.deinit(allocator);
    for (attr_ids[0..attr_count], 0..) |aid, idx| {
        const norm_id = try std.fmt.allocPrint(allocator, "#__ATTR_{d}__", .{idx});
        defer allocator.free(norm_id);

        const next_fn = try std.mem.replaceOwned(u8, allocator, norm_fn, aid, norm_id);
        allocator.free(norm_fn);
        norm_fn = next_fn;

        const attr_prefix = try std.fmt.allocPrint(allocator, "attributes {s} = ", .{aid});
        defer allocator.free(attr_prefix);
        if (std.mem.indexOf(u8, ir_text, attr_prefix)) |apos| {
            const aline_end = std.mem.indexOfScalarPos(u8, ir_text, apos, '\n') orelse ir_text.len;
            const body = ir_text[apos + attr_prefix.len .. aline_end];
            try attr_lines.appendSlice(allocator, "attributes ");
            try attr_lines.appendSlice(allocator, norm_id);
            try attr_lines.appendSlice(allocator, " = ");
            try attr_lines.appendSlice(allocator, body);
            try attr_lines.append(allocator, '\n');
        }
    }

    try out.appendSlice(allocator, norm_fn);
    try out.appendSlice(allocator, attr_lines.items);
    return out.toOwnedSlice(allocator);
}

/// Real `MapCore` baseline (Item 7): calls the shipped `::qs_cores::MapCore::run` directly
/// with a minimal `DirectMapBinding` (zero hook structs or `eval_*` chain wrappers).
fn buildDirectMapSource(allocator: std.mem.Allocator, generated_src: []const u8) ![]u8 {
    const k_marker = "QS_KERNEL qs_fus__smoke_map_identity(";
    const k_pos = std.mem.indexOf(u8, generated_src, k_marker) orelse
        return error.MissingGeneratedKernelMarker;
    const prefix = generated_src[0..k_pos];
    const direct_body =
        \\struct QsDirectMapBinding {
        \\    typedef ::qs_gen__smoke_map_identity__metal::Coord Coord;
        \\    static QS_DEVICE QS_FORCEINLINE float eval_in(
        \\        QS_CONST_REF(::qs_gen__smoke_map_identity__metal::Bindings) b,
        \\        QS_PARAM_REF(::qs_gen__smoke_map_identity__metal::Params),
        \\        QS_CONST_REF(Coord) c
        \\    ) {
        \\        return qs_bf16_to_f32(b.qs__op_x_in[c.col_idx]);
        \\    }
        \\    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_store(
        \\        float v,
        \\        QS_CONST_REF(::qs_gen__smoke_map_identity__metal::Bindings) b,
        \\        QS_PARAM_REF(::qs_gen__smoke_map_identity__metal::Params),
        \\        QS_CONST_REF(Coord) c
        \\    ) {
        \\        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        \\        b.qs__op_out_buf[c.col_idx] = out;
        \\        return out;
        \\    }
        \\};
        \\QS_KERNEL qs_direct__smoke_map_identity(
        \\    QS_ARGS__smoke_map_identity__metal
        \\    QS_METAL_ATTRS
        \\) {
        \\    ::qs_gen__smoke_map_identity__metal::Bindings qs__b = { qs__op_x_in, qs__op_out_buf };
        \\    ::qs_cores::MapCore::template run<QsDirectMapBinding>(qs__b, qs__params QS_METAL_PASS_ATTRS);
        \\}
        \\
    ;
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, direct_body });
}

fn buildMapMutant(allocator: std.mem.Allocator, generated_src: []const u8) ![]u8 {
    const old_stmt = "return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]);";
    const new_stmt = "return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]) + 1.0f;";
    if (std.mem.indexOf(u8, generated_src, old_stmt) == null) {
        return error.MissingMutantAnchor;
    }
    return std.mem.replaceOwned(u8, allocator, generated_src, old_stmt, new_stmt);
}

/// Real `RopeCore` baseline (Item 7): calls the shipped `::qs_cores::RopeCore::run` directly
/// with a minimal `DirectRopeBinding` bypassing the generated empty-slot `eval_epilogue` template.
fn buildDirectRopeSource(allocator: std.mem.Allocator, generated_src: []const u8) ![]u8 {
    const k_marker = "QS_KERNEL qs_fus__smoke_rope_empty(";
    const k_pos = std.mem.indexOf(u8, generated_src, k_marker) orelse
        return error.MissingGeneratedKernelMarker;
    const prefix = generated_src[0..k_pos];
    const direct_body =
        \\struct QsDirectRopeBinding {
        \\    typedef ::qs_gen__smoke_rope_empty__metal::Coord Coord;
        \\    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_epilogue(
        \\        qs_bf16 v,
        \\        QS_CONST_REF(::qs_gen__smoke_rope_empty__metal::Bindings),
        \\        QS_PARAM_REF(::qs_gen__smoke_rope_empty__metal::Params),
        \\        QS_CONST_REF(Coord)
        \\    ) {
        \\        return v;
        \\    }
        \\};
        \\QS_KERNEL qs_direct__smoke_rope_empty(
        \\    QS_ARGS__smoke_rope_empty__metal
        \\    QS_METAL_ATTRS
        \\) {
        \\    ::qs_gen__smoke_rope_empty__metal::Bindings qs__b = { qs__op_q_in, qs__op_q_out };
        \\    ::qs_cores::RopeCore::template run<QsDirectRopeBinding>(qs__b, qs__params QS_METAL_PASS_ATTRS);
        \\}
        \\
    ;
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, direct_body });
}

fn buildRopeMutant(allocator: std.mem.Allocator, generated_src: []const u8) ![]u8 {
    const old_stmt = "        return qs__v;\n";
    const new_stmt = "        return qs_f32_to_bf16_rne(qs_bf16_to_f32(qs__v) + 1.0f);\n";
    if (std.mem.indexOf(u8, generated_src, old_stmt) == null) {
        return error.MissingMutantAnchor;
    }
    return std.mem.replaceOwned(u8, allocator, generated_src, old_stmt, new_stmt);
}

fn checkMutantDiffers(
    label: []const u8,
    ir_gen: []const u8,
    ir_mutant: []const u8,
) !void {
    if (std.mem.eql(u8, ir_gen, ir_mutant)) {
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL ({s}): +1.0f mutant produced identical IR (diff did not catch it)!\n", .{label});
        }
        return error.MutantSurvived;
    }
}

fn checkPairAndMutant(
    label: []const u8,
    ir_gen: []const u8,
    ir_direct: []const u8,
    ir_mutant: []const u8,
) !void {
    if (!std.mem.eql(u8, ir_gen, ir_direct)) {
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL ({s}): generated IR/attrs differ from direct core!\n--- GENERATED ---\n{s}\n--- DIRECT ---\n{s}\n", .{
                label,
                ir_gen,
                ir_direct,
            });
        }
        return error.EmptyHookOverheadDetected;
    }
    try checkMutantDiffers(label, ir_gen, ir_mutant);
    if (!builtin.is_test) {
        std.debug.print("[zero-overhead] PASS ({s}): empty-hook == direct ({d} bytes incl. attrs), +1.0f mutant caught ({d} bytes)\n", .{
            label,
            ir_gen.len,
            ir_mutant.len,
        });
    }
}

fn mathModeForGraphId(graph_id: []const u8) !fusion.contract.MathMode {
    const all_device_graphs =
        fusion.graphs.DEVICE_SMOKE_GRAPHS ++
        nax_int8_graphs.DEVICE_SMOKE_GRAPHS ++
        nax_bf16_graphs.DEVICE_SMOKE_GRAPHS ++
        nax_graphs.DEVICE_SMOKE_GRAPHS ++
        ops_graphs.DEVICE_SMOKE_GRAPHS ++
        elem_graphs.DEVICE_SMOKE_GRAPHS ++
        llm_graphs.DEVICE_SMOKE_GRAPHS;
    for (all_device_graphs) |entry| {
        switch (entry.graph) {
            .single => |r| if (std.mem.eql(u8, r.id(), graph_id)) return fusion.contract.pipelineMathMode(entry.math_order, entry.group),
            .two_stage => |ts| if (std.mem.eql(u8, ts.stage1.id(), graph_id) or std.mem.eql(u8, ts.stage2.id(), graph_id)) return fusion.contract.pipelineMathMode(entry.math_order, entry.group),
            .horizontal => |h| {
                if (std.mem.eql(u8, h.id, graph_id)) return fusion.contract.pipelineMathMode(entry.math_order, entry.group);
                for (h.branches) |br| {
                    if (std.mem.eql(u8, br.root.id(), graph_id)) return fusion.contract.pipelineMathMode(entry.math_order, entry.group);
                }
            },
        }
    }
    return error.UnknownDeviceSmokeGraph;
}

const VerifiedMetal = struct {
    metal_bin: []u8,
    developer_dir: []u8,

    fn deinit(self: VerifiedMetal, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_bin);
        allocator.free(self.developer_dir);
    }
};

const MetalVerifyResult = union(enum) {
    ok: VerifiedMetal,
    absent: struct { rc: u8, stderr: []u8 },
};

/// Parses exact 6-field single-line TSV stdout from `fetch-pinned.sh --verify metal-toolchain`
/// via the single-owner `quickgroup_common.metal_verify_record.parse` parser.
fn parseMetalVerifyStdout(stdout: []const u8) !kg_common.metal_verify_record.MetalVerifyRecord {
    return kg_common.metal_verify_record.parse(stdout) catch
        return error.MalformedMetalVerifyOutput;
}

fn verifyPinnedMetalToolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    fetch_pinned_sh: []const u8,
) !MetalVerifyResult {
    const res = try std.process.run(allocator, io, .{
        .argv = &.{ "bash", fetch_pinned_sh, "--verify", "metal-toolchain" },
    });
    defer allocator.free(res.stdout);
    errdefer allocator.free(res.stderr);

    const rc: u8 = switch (res.term) {
        .exited => |code| code,
        else => 255,
    };
    if (rc != 0) {
        return .{ .absent = .{ .rc = rc, .stderr = res.stderr } };
    }

    const rec = try parseMetalVerifyStdout(res.stdout);
    const owned_bin = try allocator.dupe(u8, rec.metal_bin);
    errdefer allocator.free(owned_bin);
    const owned_dev = try allocator.dupe(u8, rec.developer_dir);
    allocator.free(res.stderr);
    return .{ .ok = .{ .metal_bin = owned_bin, .developer_dir = owned_dev } };
}

fn compileNvptxIr(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    math_mode: fusion.contract.MathMode,
    src_path: []const u8,
    out_ll_path: []const u8,
) !void {
    const mm_spec = try math_mode_mod.spec(math_mode, .zig_nvptx);
    var cmd: std.ArrayList([]const u8) = .empty;
    defer cmd.deinit(allocator);
    try cmd.appendSlice(allocator, &.{
        zig_exe, "c++", "-target", "nvptx64-cuda", "-x", "c++", "-std=c++14",
        "-O2", "-ffreestanding", "-fno-exceptions", "-fno-rtti",
    });
    try cmd.appendSlice(allocator, mm_spec.cli_flags);
    try cmd.appendSlice(allocator, &.{ "-S", "-emit-llvm", src_path, "-o", out_ll_path });
    try runCmd(allocator, io, cmd.items);
}

fn compileMetalAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    metal_bin: []const u8,
    sdk_path: []const u8,
    metal_std: []const u8,
    math_mode: fusion.contract.MathMode,
    emit_text_ir: bool,
    werror: bool,
    src_path: []const u8,
    out_path: []const u8,
) !void {
    const mm_spec = try math_mode_mod.spec(math_mode, .metal_cli);
    const std_flag = try std.fmt.allocPrint(allocator, "-std={s}", .{metal_std});
    defer allocator.free(std_flag);
    var cmd: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cmd.deinit(allocator);
    try kg_common.metal_verify_record.cli.appendMetalCompileArgs(allocator, &cmd, .{
        .metal_bin = metal_bin,
        .flags = .{
            .sdk_path = sdk_path,
            .std_flag = std_flag,
            .opt_flag = "-O2",
            .math_flags = mm_spec.cli_flags,
        },
        .output_kind = if (emit_text_ir) .llvm_ir else .air_object,
        .src_path = src_path,
        .out_path = out_path,
    });
    if (werror) try cmd.append(allocator, "-Werror");
    try runCmd(allocator, io, cmd.items);
}

fn checkAirHygiene(
    ir_text: []const u8,
    expected_kernel_sym: []const u8,
    is_metal4: bool,
) !void {
    // 1. Refuse any outlined user helper `define` (only the kernel entry + Metal 4.0 `metal::`/`mpp::` tensor intrinsics).
    var pos: usize = 0;
    var found_kernel = false;
    while (std.mem.indexOfPos(u8, ir_text, pos, "define ")) |dpos| {
        const line_end = std.mem.indexOfScalarPos(u8, ir_text, dpos, '\n') orelse ir_text.len;
        const line = ir_text[dpos..line_end];
        if (std.mem.indexOfScalar(u8, line, '@')) |at| {
            const after = line[at + 1 ..];
            const sym_end = std.mem.indexOfAny(u8, after, " (") orelse after.len;
            const sym = after[0..sym_end];
            if (std.mem.eql(u8, sym, expected_kernel_sym)) {
                found_kernel = true;
            } else if (is_metal4 and (std.mem.startsWith(u8, sym, "_ZN5metal") or std.mem.startsWith(u8, sym, "_ZN3mpp"))) {
                // Metal 4.0 tensor / cooperative_tensor intrinsic wrapper.
            } else {
                if (!builtin.is_test) {
                    std.debug.print("[zero-overhead] FAIL (air-hygiene): unexpected outlined define @{s} in {s}\n", .{ sym, expected_kernel_sym });
                }
                return error.OutlinedHelperCallDetected;
            }
        }
        pos = line_end;
    }
    if (!found_kernel) return error.MissingFunctionInIr;

    // 2. Refuse unexpected private stack allocas (spills). Only hardware simdgroup_matrix (Metal 3.2)
    //    and Metal 4.0 tensor/matmul2d descriptor/cooperative_tensor handles are permitted.
    var line_it = std.mem.splitScalar(u8, ir_text, '\n');
    while (line_it.next()) |line| {
        if (std.mem.indexOf(u8, line, " alloca ") == null) continue;
        if (std.mem.indexOf(u8, line, "struct.metal::simdgroup_matrix") != null) continue;
        if (is_metal4 and (std.mem.indexOf(u8, line, "struct.mpp::tensor_ops::matmul2d_descriptor") != null or
            std.mem.indexOf(u8, line, "struct.metal::array") != null or
            std.mem.indexOf(u8, line, "alloca [2 x i32]") != null or
            std.mem.indexOf(u8, line, "alloca i8, i64 %") != null))
        {
            continue;
        }
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL (air-hygiene): unexpected private stack alloca in {s}: {s}\n", .{ expected_kernel_sym, line });
        }
        return error.UnexpectedAllocaInMetalAir;
    }
}

fn checkMetalFpContractPolicy(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    metal_bin: []const u8,
    sdk_path: []const u8,
) !void {
    const probe_body =
        \\QS_KERNEL qs_zo_fp_contract_probe(
        \\    QS_BUF_IN(float, a, 0),
        \\    QS_BUF_IN(float, b, 1),
        \\    QS_BUF_IN(float, c, 2),
        \\    QS_BUF_OUT(float, out_fma, 3),
        \\    QS_BUF_OUT(float, out_div, 4)
        \\    QS_METAL_ATTRS
        \\) {
        \\    const qs_u32 i = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        \\    out_fma[i] = a[i] * b[i] + c[i];
        \\    out_div[i] = a[i] / b[i];
        \\}
        \\
    ;

    const mlx_safe_mode = fusion.contract.pipelineMathMode(.fast_lossless, .qwen4);
    if (mlx_safe_mode != .mlx_safe) return error.UnexpectedQwen4MathMode;
    const strict_mode = fusion.contract.pipelineMathMode(.mlx, .smoke);
    if (strict_mode != .precise) return error.UnexpectedStrictMathMode;

    // Compile the EXACT SAME portable source (`qs_kernel.h` + probe) under `.mlx_safe` vs `.precise`
    // to prove `MathMode.mlx_safe` vs `MathMode.precise` alone governs FP contraction + strict division.
    const src_probe = try kg_common.assemblePortableUnits(allocator, &.{
        .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER },
        .{ .name = "fp_contract_probe.qk.hpp", .source = probe_body },
    });
    defer allocator.free(src_probe);

    const nf_probe_body =
        \\QS_KERNEL qs_zo_nf_is_nan(QS_BUF_IN(float, x, 0), QS_BUF_OUT(qs_u32, out, 1) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_is_nan_f32(x[i]) ? 1u : 0u;
        \\}
        \\QS_KERNEL qs_zo_nf_is_nonfinite(QS_BUF_IN(float, x, 0), QS_BUF_OUT(qs_u32, out, 1) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = (qs_is_nonfinite_f32(x[i]) || !qs_isfinite(x[i])) ? 1u : 0u;
        \\}
        \\QS_KERNEL qs_zo_nf_max(QS_BUF_IN(float, a, 0), QS_BUF_IN(float, b, 1), QS_BUF_OUT(float, out, 2) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_fmax_mlx_ge(qs_max_nan_f32(a[i], b[i]), b[i]);
        \\}
        \\QS_KERNEL qs_zo_nf_min(QS_BUF_IN(float, a, 0), QS_BUF_IN(float, b, 1), QS_BUF_OUT(float, out, 2) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_fmin_mlx_le(qs_min_nan_f32(a[i], b[i]), b[i]);
        \\}
        \\QS_KERNEL qs_zo_nf_clamp(QS_BUF_IN(float, x, 0), QS_BUF_IN(float, lo, 1), QS_BUF_IN(float, hi, 2), QS_BUF_OUT(float, out, 3) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_clamp_nan_f32(x[i], lo[i], hi[i]);
        \\}
        \\QS_KERNEL qs_zo_nf_relu(QS_BUF_IN(float, x, 0), QS_BUF_OUT(float, out, 1) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_relu_nan_f32(x[i]);
        \\}
        \\QS_KERNEL qs_zo_nf_safe_div(QS_BUF_IN(float, num, 0), QS_BUF_IN(float, den, 1), QS_BUF_OUT(float, out, 2) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_safe_div_or_zero_f32(num[i], den[i]);
        \\}
        \\QS_KERNEL qs_zo_nf_simd_max(QS_BUF_IN(float, x, 0), QS_BUF_OUT(float, out, 1) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_simd_max_nan_f32(x[i]);
        \\}
        \\QS_KERNEL qs_zo_nf_simd_min(QS_BUF_IN(float, x, 0), QS_BUF_OUT(float, out, 1) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_simd_min_nan_f32(x[i]);
        \\}
        \\QS_KERNEL qs_zo_nf_int8_scale(QS_BUF_IN(float, x, 0), QS_BUF_IN(float, y, 1), QS_BUF_OUT(float, out, 2) QS_METAL_GRID1_ATTRS) {
        \\    const qs_u32 i = QS_GRID1_X();
        \\    out[i] = qs_floor_scale_f32(qs_simd_absmax_f32(qs_absmax_bits_f32(qs_abs_bits_f32(x[i]), y[i])), 1e-20f);
        \\}
        \\QS_KERNEL qs_zo_nf_det2_poison(QS_BUF_OUT(qs_u32, ovf, 0) QS_METAL_GRID1_ATTRS) {
        \\    if (QS_GRID1_X() == 0u) qs_det2_mark_poison(ovf);
        \\}
        \\
    ;
    const nf_src = try kg_common.assemblePortableUnits(allocator, &.{
        .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER },
        .{ .name = "nonfinite_probe.qk.hpp", .source = nf_probe_body },
    });
    defer allocator.free(nf_src);

    const p_probe = try std.fs.path.join(allocator, &.{ work_dir, "zo_fp_contract_probe.metal" });
    defer allocator.free(p_probe);
    const p_nf = try std.fs.path.join(allocator, &.{ work_dir, "zo_nonfinite_probe.metal" });
    defer allocator.free(p_nf);
    const ll_mlx_safe = try std.fs.path.join(allocator, &.{ work_dir, "zo_fp_mlx_safe_air.ll" });
    defer allocator.free(ll_mlx_safe);
    const ll_precise = try std.fs.path.join(allocator, &.{ work_dir, "zo_fp_precise_air.ll" });
    defer allocator.free(ll_precise);

    for ([_]struct { path: []const u8, data: []const u8 }{
        .{ .path = p_probe, .data = src_probe },
        .{ .path = p_nf, .data = nf_src },
    }) |f| {
        try cwd.writeFile(io, .{ .sub_path = f.path, .data = f.data });
    }

    try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", mlx_safe_mode, true, false, p_probe, ll_mlx_safe);
    try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", strict_mode, true, false, p_probe, ll_precise);

    var fp_irs: [2][]u8 = undefined;
    for ([2][]const u8{ ll_mlx_safe, ll_precise }, 0..) |lp, idx| {
        fp_irs[idx] = try cwd.readFileAlloc(io, lp, allocator, .limited(4 * 1024 * 1024));
    }
    defer allocator.free(fp_irs[0]);
    defer allocator.free(fp_irs[1]);

    const ir_safe = try extractNormalizedFnAndAttrsIr(allocator, fp_irs[0], "qs_zo_fp_contract_probe");
    defer allocator.free(ir_safe);
    const ir_strict = try extractNormalizedFnAndAttrsIr(allocator, fp_irs[1], "qs_zo_fp_contract_probe");
    defer allocator.free(ir_strict);

    // mlx_safe (Qwen4 D4): MTLMathModeSafe + QS_FP_CONTRACT_ON -> emits FMA and strict IEEE fdiv (no fast-math fdiv).
    if (std.mem.indexOf(u8, ir_safe, "@air.fma.f32(") == null and std.mem.indexOf(u8, ir_safe, "@llvm.fmuladd.f32(") == null) {
        std.debug.print("[zero-overhead] FAIL (metal-air-mlx-safe): mlx_safe did not contract a*b+c to FMA:\n{s}\n", .{ir_safe});
        return error.MlxSafeMissingFma;
    }
    if (std.mem.indexOf(u8, ir_safe, "fdiv float ") == null or std.mem.indexOf(u8, ir_safe, "fdiv fast ") != null) {
        std.debug.print("[zero-overhead] FAIL (metal-air-mlx-safe): mlx_safe did not keep strict IEEE fdiv:\n{s}\n", .{ir_safe});
        return error.MlxSafeLostStrictDiv;
    }
    // precise: MTLMathModeSafe + #pragma STDC FP_CONTRACT OFF -> no FMA contraction, separate fmul + fadd.
    if (std.mem.indexOf(u8, ir_strict, "@air.fma.f32(") != null or std.mem.indexOf(u8, ir_strict, "@llvm.fmuladd.f32(") != null) {
        std.debug.print("[zero-overhead] FAIL (metal-air-mlx-safe): precise unexpectedly contracted a*b+c to FMA:\n{s}\n", .{ir_strict});
        return error.PreciseUnexpectedFma;
    }
    if (std.mem.indexOf(u8, ir_strict, "fmul float ") == null or std.mem.indexOf(u8, ir_strict, "fadd float ") == null) {
        std.debug.print("[zero-overhead] FAIL (metal-air-mlx-safe): precise missing separate fmul+fadd:\n{s}\n", .{ir_strict});
        return error.PreciseMissingSeparateOps;
    }
    std.debug.print("[zero-overhead] PASS (metal-air-mlx-safe): mlx_safe emits FMA + strict fdiv; precise keeps separate fmul+fadd\n", .{});

    // Compiled Metal 4.0 AIR proof for `src/metal/qs_nonfinite.h` under `.precise`, `.mlx_safe`
    // (`MTLMathModeSafe`), and `.fast` (`-fmetal-math-mode=fast`): 0 warnings, 0 allocas,
    // 0 NaN-dropping `fast_fmax`/`fast_fmin`, and integer/safe-select/simd_any guards preserved.
    const NfCase = struct {
        label: []const u8,
        mode: fusion.contract.MathMode,
        ll_name: []const u8,
    };
    for ([_]NfCase{
        .{ .label = "precise", .mode = .precise, .ll_name = "zo_nonfinite_precise_air.ll" },
        .{ .label = "mlx_safe", .mode = .mlx_safe, .ll_name = "zo_nonfinite_mlx_safe_air.ll" },
        .{ .label = "fast", .mode = .fast, .ll_name = "zo_nonfinite_fast_air.ll" },
    }) |tc| {
        const ll_nf = try std.fs.path.join(allocator, &.{ work_dir, tc.ll_name });
        defer allocator.free(ll_nf);
        try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal4.0", tc.mode, true, false, p_nf, ll_nf);
        const ir_nf = try cwd.readFileAlloc(io, ll_nf, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(ir_nf);
        try verifyNonfiniteAirIr(ir_nf, tc.label, tc.mode != .fast);
    }
    std.debug.print("[zero-overhead] PASS (metal4-nonfinite-air): qs_nonfinite.h verified under Metal 4.0 precise, mlx_safe & fast (0 allocas, 0 fast_fmax/fast_fmin, guards preserved)\n", .{});
}

fn findFnBodySlice(ir_full: []const u8, fn_name: []const u8) ![]const u8 {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, ir_full, pos, "define ")) |dpos| {
        const line_end = std.mem.indexOfScalarPos(u8, ir_full, dpos, '\n') orelse ir_full.len;
        const header = ir_full[dpos..line_end];
        if (std.mem.indexOfScalar(u8, header, '@')) |at| {
            const after = header[at + 1 ..];
            if (std.mem.startsWith(u8, after, fn_name) and after.len > fn_name.len and after[fn_name.len] == '(') {
                const end_marker = std.mem.indexOfPos(u8, ir_full, dpos, "\n}\n") orelse return error.MalformedFunctionInIr;
                return ir_full[dpos .. end_marker + 3];
            }
        }
        pos = line_end;
    }
    return error.MissingFunctionInIr;
}

fn isZeroFloatLit(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "0.000000e+00") or std.mem.eql(u8, tok, "0.0");
}

/// Verifies a Metal safe-math float select ReLU guard in AIR:
///   - `fcmp` MUST carry NO fast-math flags (`nnan`, `ninf`, `fast`, etc.): the predicate token
///     appears immediately after `fcmp `.
///   - Only NaN-preserving ReLU forms against `+0.0` are accepted:
///       * `%c = fcmp ole float %x, 0.0` paired with `select i1 %c, float 0.0, float %x`
///         (`ole` is false on NaN, so the false arm preserves `%x` verbatim)
///       * `%c = fcmp ugt float %x, 0.0` paired with `select i1 %c, float %x, float 0.0`
///         (`ugt` is true on NaN, so the true arm preserves `%x` verbatim)
fn hasSafeReluFloatSelectGuard(fn_ir: []const u8) bool {
    var line_it = std.mem.splitScalar(u8, fn_ir, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        const eq = std.mem.indexOf(u8, line, " = fcmp ") orelse continue;
        const cmp_ssa = std.mem.trim(u8, line[0..eq], " \t");
        if (cmp_ssa.len == 0 or cmp_ssa[0] != '%') continue;

        const after_fcmp = line[eq + " = fcmp ".len ..];
        const PredKind = enum { ole, ugt };
        const pred: PredKind = if (std.mem.startsWith(u8, after_fcmp, "ole float "))
            .ole
        else if (std.mem.startsWith(u8, after_fcmp, "ugt float "))
            .ugt
        else
            continue;

        const ops_str = after_fcmp["ole float ".len..];
        const comma = std.mem.indexOfScalar(u8, ops_str, ',') orelse continue;
        const x_ssa = std.mem.trim(u8, ops_str[0..comma], " \t");
        const rhs_end = std.mem.indexOfAny(u8, ops_str[comma + 1 ..], ",;") orelse (ops_str.len - comma - 1);
        const rhs_tok = std.mem.trim(u8, ops_str[comma + 1 .. comma + 1 + rhs_end], " \t");
        if (x_ssa.len == 0 or x_ssa[0] != '%' or !isZeroFloatLit(rhs_tok)) continue;

        var sel_it = std.mem.splitScalar(u8, fn_ir, '\n');
        while (sel_it.next()) |raw_sel| {
            const sline = std.mem.trim(u8, raw_sel, " \t\r");
            const seq = std.mem.indexOf(u8, sline, " = select i1 ") orelse continue;
            const after_sel = sline[seq + " = select i1 ".len ..];
            if (!std.mem.startsWith(u8, after_sel, cmp_ssa)) continue;
            const rest0 = after_sel[cmp_ssa.len..];
            if (!std.mem.startsWith(u8, rest0, ", float ")) continue;
            const rest1 = rest0[", float ".len..];
            const c1 = std.mem.indexOf(u8, rest1, ", float ") orelse continue;
            const true_val = std.mem.trim(u8, rest1[0..c1], " \t");
            const rest2 = rest1[c1 + ", float ".len ..];
            const end2 = std.mem.indexOfAny(u8, rest2, ",;") orelse rest2.len;
            const false_val = std.mem.trim(u8, rest2[0..end2], " \t");
            const ok = switch (pred) {
                .ole => isZeroFloatLit(true_val) and std.mem.eql(u8, false_val, x_ssa),
                .ugt => std.mem.eql(u8, true_val, x_ssa) and isZeroFloatLit(false_val),
            };
            if (ok) return true;
        }
    }
    return false;
}

fn verifyNonfiniteAirIr(ir_full: []const u8, label: []const u8, is_safe_math: bool) !void {
    if (std.mem.indexOf(u8, ir_full, " alloca ") != null) {
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL (metal4-nonfinite-{s}): unexpected alloca in AIR\n", .{label});
        }
        return error.UnexpectedAllocaInMetalAir;
    }
    for ([_][]const u8{ "@air.fast_fmax", "@air.fast_fmin", "@air.fmax", "@air.fmin" }) |banned| {
        if (std.mem.indexOf(u8, ir_full, banned) != null) {
            if (!builtin.is_test) {
                std.debug.print("[zero-overhead] FAIL (metal4-nonfinite-{s}): NaN-dropping intrinsic '{s}' emitted\n", .{ label, banned });
            }
            return error.NonfiniteHeaderFoldedToFmax;
        }
    }
    for ([_][]const u8{
        "qs_zo_nf_is_nan",
        "qs_zo_nf_is_nonfinite",
        "qs_zo_nf_max",
        "qs_zo_nf_min",
        "qs_zo_nf_clamp",
        "qs_zo_nf_relu",
        "qs_zo_nf_safe_div",
    }) |fn_name| {
        const fn_ir = try findFnBodySlice(ir_full, fn_name);
        const has_int_guard = std.mem.indexOf(u8, fn_ir, "icmp ") != null;
        const has_safe_relu = is_safe_math and std.mem.eql(u8, fn_name, "qs_zo_nf_relu") and hasSafeReluFloatSelectGuard(fn_ir);
        if (!has_int_guard and !has_safe_relu) {
            if (!builtin.is_test) {
                std.debug.print("[zero-overhead] FAIL (metal4-nonfinite-{s}): {s} lost non-finite guard:\n{s}\n", .{ label, fn_name, fn_ir });
            }
            return error.NonfiniteHeaderLostBitGuard;
        }
    }
    for ([_][]const u8{ "qs_zo_nf_simd_max", "qs_zo_nf_simd_min" }) |fn_name| {
        const fn_ir = try findFnBodySlice(ir_full, fn_name);
        if (std.mem.indexOf(u8, fn_ir, "@air.simd_any(") == null) {
            if (!builtin.is_test) {
                std.debug.print("[zero-overhead] FAIL (metal4-nonfinite-{s}): {s} lost @air.simd_any NaN guard:\n{s}\n", .{ label, fn_name, fn_ir });
            }
            return error.NonfiniteHeaderLostBitGuard;
        }
    }
    // The int8 scale has no test of its own for NaN: its maxima must be uint ones, one for the second value and one
    // for the floor, and nothing may compare floats.
    const scale_ir = try findFnBodySlice(ir_full, "qs_zo_nf_int8_scale");
    if (countSubstring(scale_ir, "@air.max.u.i32(") != 2 or
        countSubstring(scale_ir, "@air.simd_max.u.i32(") != 1 or
        std.mem.indexOf(u8, scale_ir, "fcmp ") != null)
    {
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL (metal4-nonfinite-{s}): qs_zo_nf_int8_scale needs 2 uint max, 1 uint simd_max and no fcmp:\n{s}\n", .{ label, scale_ir });
        }
        return error.NonfiniteHeaderLostBitGuard;
    }
}

fn maxAllowedAllocasForLlm(graph_id: []const u8) usize {
    if (std.mem.eql(u8, graph_id, "llm_moe_route_topk_bf16") or
        std.mem.eql(u8, graph_id, "llm_moe_route_topk_bf16_out_bf16"))
    {
        return 1;
    }
    if (std.mem.eql(u8, graph_id, "llm_paged_gqa_attn_bf16") or
        std.mem.eql(u8, graph_id, "llm_dense_gqa_attn_bf16"))
    {
        return 2;
    }
    return 0;
}

fn countSubstring(haystack: []const u8, needle: []const u8) usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        count += 1;
        pos = idx + needle.len;
    }
    return count;
}

fn checkLlmAirHygiene(graph_id: []const u8, ir_text: []const u8, max_allocas: usize) !void {
    const defines = countSubstring(ir_text, "\ndefine ") + (if (std.mem.startsWith(u8, ir_text, "define ")) @as(usize, 1) else 0);
    if (defines != 1) {
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL (llm-air {s}): expected 1 define, got {d}\n", .{ graph_id, defines });
        }
        return error.UnexpectedOutlinedFunction;
    }
    const allocas = countSubstring(ir_text, " = alloca ");
    if (allocas > max_allocas) {
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL (llm-air {s}): allocas={d} exceeds cap={d}\n", .{ graph_id, allocas, max_allocas });
        }
        return error.AllocaBudgetExceeded;
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 5) {
        std.debug.print(
            "usage: zero_overhead_check <zig_exe> <fetch_pinned_sh> <gen_dev_dir> <out_ok_path>\n",
            .{},
        );
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const fetch_pinned_sh = args[2];
    const dev_dir_path = args[3];
    const out_ok_path = args[4];

    const map_id_path = try std.fs.path.join(allocator, &.{ dev_dir_path, "smoke_map_identity_metal.metal" });
    defer allocator.free(map_id_path);
    const map_sc_path = try std.fs.path.join(allocator, &.{ dev_dir_path, "smoke_map_scaled_metal.metal" });
    defer allocator.free(map_sc_path);
    const map_typed_path = try std.fs.path.join(allocator, &.{ dev_dir_path, "smoke_map_typed_smem_tidx_metal.metal" });
    defer allocator.free(map_typed_path);
    const rope_empty_path = try std.fs.path.join(allocator, &.{ dev_dir_path, "smoke_rope_empty_metal.metal" });
    defer allocator.free(rope_empty_path);

    const cwd = std.Io.Dir.cwd();
    const work_dir = std.fs.path.dirname(out_ok_path) orelse ".";
    try cwd.createDirPath(io, work_dir);

    const map_id_mode = try mathModeForGraphId("smoke_map_identity");
    const map_sc_mode = try mathModeForGraphId("smoke_map_scaled");
    const map_typed_mode = try mathModeForGraphId("smoke_map_typed_smem_tidx");
    const rope_empty_mode = try mathModeForGraphId("smoke_rope_empty");

    const map_id_src = try cwd.readFileAlloc(io, map_id_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(map_id_src);
    const map_dir_src = try buildDirectMapSource(allocator, map_id_src);
    defer allocator.free(map_dir_src);
    const map_mut_src = try buildMapMutant(allocator, map_id_src);
    defer allocator.free(map_mut_src);

    const rope_src = try cwd.readFileAlloc(io, rope_empty_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(rope_src);
    const rope_dir_src = try buildDirectRopeSource(allocator, rope_src);
    defer allocator.free(rope_dir_src);
    const rope_mut_src = try buildRopeMutant(allocator, rope_src);
    defer allocator.free(rope_mut_src);

    const p_map_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_gen.metal" });
    defer allocator.free(p_map_gen);
    const p_map_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_direct.metal" });
    defer allocator.free(p_map_dir);
    const p_map_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_mutant.metal" });
    defer allocator.free(p_map_mut);
    try cwd.writeFile(io, .{ .sub_path = p_map_gen, .data = map_id_src });
    try cwd.writeFile(io, .{ .sub_path = p_map_dir, .data = map_dir_src });
    try cwd.writeFile(io, .{ .sub_path = p_map_mut, .data = map_mut_src });

    const p_rope_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_gen.metal" });
    defer allocator.free(p_rope_gen);
    const p_rope_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_direct.metal" });
    defer allocator.free(p_rope_dir);
    const p_rope_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_mutant.metal" });
    defer allocator.free(p_rope_mut);
    try cwd.writeFile(io, .{ .sub_path = p_rope_gen, .data = rope_src });
    try cwd.writeFile(io, .{ .sub_path = p_rope_dir, .data = rope_dir_src });
    try cwd.writeFile(io, .{ .sub_path = p_rope_mut, .data = rope_mut_src });

    // 1. Always-on NVPTX LLVM IR AOT compile of EVERY `--device-msl` row + BOTH zero-overhead proofs.
    {
        const ll_map_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_gen_nvptx.ll" });
        defer allocator.free(ll_map_gen);
        const ll_map_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_dir_nvptx.ll" });
        defer allocator.free(ll_map_dir);
        const ll_map_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_mut_nvptx.ll" });
        defer allocator.free(ll_map_mut);
        const ll_map_sc = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_sc_nvptx.ll" });
        defer allocator.free(ll_map_sc);
        const ll_map_typed = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_typed_nvptx.ll" });
        defer allocator.free(ll_map_typed);
        const ll_rope_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_gen_nvptx.ll" });
        defer allocator.free(ll_rope_gen);
        const ll_rope_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_dir_nvptx.ll" });
        defer allocator.free(ll_rope_dir);
        const ll_rope_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_mut_nvptx.ll" });
        defer allocator.free(ll_rope_mut);

        try compileNvptxIr(allocator, io, zig_exe, map_id_mode, p_map_gen, ll_map_gen);
        try compileNvptxIr(allocator, io, zig_exe, map_id_mode, p_map_dir, ll_map_dir);
        try compileNvptxIr(allocator, io, zig_exe, map_id_mode, p_map_mut, ll_map_mut);
        try compileNvptxIr(allocator, io, zig_exe, map_sc_mode, map_sc_path, ll_map_sc);
        try compileNvptxIr(allocator, io, zig_exe, map_typed_mode, map_typed_path, ll_map_typed);
        try compileNvptxIr(allocator, io, zig_exe, rope_empty_mode, p_rope_gen, ll_rope_gen);
        try compileNvptxIr(allocator, io, zig_exe, rope_empty_mode, p_rope_dir, ll_rope_dir);
        try compileNvptxIr(allocator, io, zig_exe, rope_empty_mode, p_rope_mut, ll_rope_mut);

        // Verify smoke_map_scaled and smoke_map_typed_smem_tidx emitted their real NVPTX kernel symbols
        // (and all 9 typed shared globals compile cleanly on CUDA/NVPTX with align 16).
        for ([_]struct { path: []const u8, sym: []const u8, check_typed: bool }{
            .{ .path = ll_map_sc, .sym = "qs_fus__smoke_map_scaled", .check_typed = false },
            .{ .path = ll_map_typed, .sym = "qs_fus__smoke_map_typed_smem_tidx", .check_typed = true },
        }) |item| {
            const ir_txt = try cwd.readFileAlloc(io, item.path, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(ir_txt);
            const norm = try extractNormalizedFnAndAttrsIr(allocator, ir_txt, item.sym);
            defer allocator.free(norm);
            if (item.check_typed) {
                inline for (fusion.graphs.SMOKE_TYPED_SMEM_DECLS) |decl| {
                    const sym_needle = "qs__tg_" ++ decl.name;
                    if (std.mem.indexOf(u8, ir_txt, sym_needle) == null) {
                        std.debug.print("[zero-overhead] FAIL (nvptx-typed-smem): missing shared global {s}\n", .{sym_needle});
                        return error.MissingTypedSmemGlobal;
                    }
                }
                std.debug.print("[zero-overhead] PASS (nvptx-typed-smem-tidx): all 9 SmemElemType shared globals compiled ({d} bytes)\n", .{norm.len});
            }
        }

        // Proof 1: MapCore (empty prologue/epilogue chains) == real MapCore direct baseline.
        {
            const ir_g = try cwd.readFileAlloc(io, ll_map_gen, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(ir_g);
            const ir_d = try cwd.readFileAlloc(io, ll_map_dir, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(ir_d);
            const ir_m = try cwd.readFileAlloc(io, ll_map_mut, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(ir_m);
            const ng = try extractNormalizedFnAndAttrsIr(allocator, ir_g, "qs_fus__smoke_map_identity");
            defer allocator.free(ng);
            const nd = try extractNormalizedFnAndAttrsIr(allocator, ir_d, "qs_direct__smoke_map_identity");
            defer allocator.free(nd);
            const nm = try extractNormalizedFnAndAttrsIr(allocator, ir_m, "qs_fus__smoke_map_identity");
            defer allocator.free(nm);
            try checkPairAndMutant("nvptx-map-identity", ng, nd, nm);
        }

        // Proof 2: RopeCore (empty optional `.epilogue = null` slot) == real RopeCore direct baseline.
        {
            const ir_g = try cwd.readFileAlloc(io, ll_rope_gen, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(ir_g);
            const ir_d = try cwd.readFileAlloc(io, ll_rope_dir, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(ir_d);
            const ir_m = try cwd.readFileAlloc(io, ll_rope_mut, allocator, .limited(4 * 1024 * 1024));
            defer allocator.free(ir_m);
            const ng = try extractNormalizedFnAndAttrsIr(allocator, ir_g, "qs_fus__smoke_rope_empty");
            defer allocator.free(ng);
            const nd = try extractNormalizedFnAndAttrsIr(allocator, ir_d, "qs_direct__smoke_rope_empty");
            defer allocator.free(nd);
            const nm = try extractNormalizedFnAndAttrsIr(allocator, ir_m, "qs_fus__smoke_rope_empty");
            defer allocator.free(nm);
            try checkPairAndMutant("nvptx-rope-empty-slot", ng, nd, nm);
        }
    }

    // 2. Apple Metal AIR AOT compile of EVERY `--device-msl` row + BOTH zero-overhead AIR proofs
    //    via `scripts/ci/fetch-pinned.sh --verify metal-toolchain` (no env-var bypass; no libc getenv).
    if (builtin.os.tag == .macos) {
        const ci_val = init.environ_map.get("CI");
        const in_ci = (ci_val != null and ci_val.?.len > 0);
        switch (try verifyPinnedMetalToolchain(allocator, io, fetch_pinned_sh)) {
            .ok => |tc| {
                defer tc.deinit(allocator);
                const metal_bin = tc.metal_bin;
                const sdk_path = try kg_common.metal_verify_record.cli.resolveSdkPath(allocator, io, tc.developer_dir);
                defer allocator.free(sdk_path);
                const air_map_id = try std.fs.path.join(allocator, &.{ work_dir, "smoke_map_identity.air" });
                defer allocator.free(air_map_id);
                const air_map_sc = try std.fs.path.join(allocator, &.{ work_dir, "smoke_map_scaled.air" });
                defer allocator.free(air_map_sc);
                const air_map_typed = try std.fs.path.join(allocator, &.{ work_dir, "smoke_map_typed_smem_tidx.air" });
                defer allocator.free(air_map_typed);
                const ll_map_typed_air = try std.fs.path.join(allocator, &.{ work_dir, "smoke_map_typed_smem_tidx.ll" });
                defer allocator.free(ll_map_typed_air);
                const air_rope = try std.fs.path.join(allocator, &.{ work_dir, "smoke_rope_empty.air" });
                defer allocator.free(air_rope);

                // AOT compile every `--device-msl` Metal row to `.air`.
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", map_id_mode, false, false, map_id_path, air_map_id);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", map_sc_mode, false, false, map_sc_path, air_map_sc);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", map_typed_mode, false, false, map_typed_path, air_map_typed);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", map_typed_mode, true, false, map_typed_path, ll_map_typed_air);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", rope_empty_mode, false, false, rope_empty_path, air_rope);

                // Zero-overhead Metal AIR textual IR proofs (direct `metal -S -emit-llvm`, no `llvm-dis`).
                const ll_map_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_gen_air.ll" });
                defer allocator.free(ll_map_gen);
                const ll_map_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_dir_air.ll" });
                defer allocator.free(ll_map_dir);
                const ll_map_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_mut_air.ll" });
                defer allocator.free(ll_map_mut);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", map_id_mode, true, false, p_map_gen, ll_map_gen);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", map_id_mode, true, false, p_map_dir, ll_map_dir);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", map_id_mode, true, false, p_map_mut, ll_map_mut);
                {
                    var map_irs: [2][]u8 = undefined;
                    const map_paths = [2][]const u8{ ll_map_typed_air, ll_map_gen };
                    for (map_paths, 0..) |mp, i| {
                        map_irs[i] = try cwd.readFileAlloc(io, mp, allocator, .limited(4 * 1024 * 1024));
                    }
                    defer allocator.free(map_irs[0]);
                    defer allocator.free(map_irs[1]);
                    {
                        const ir_typed_air = map_irs[0];
                        const n_typed_air = try extractNormalizedFnAndAttrsIr(allocator, ir_typed_air, "qs_fus__smoke_map_typed_smem_tidx");
                        defer allocator.free(n_typed_air);
                        if (std.mem.indexOf(u8, ir_typed_air, "air.thread_index_in_threadgroup") == null) {
                            std.debug.print("[zero-overhead] FAIL (metal-air-typed-smem-tidx): missing air.thread_index_in_threadgroup\n", .{});
                            return error.MissingMetalTidxAttr;
                        }
                        if (std.mem.indexOf(u8, n_typed_air, "alloca ") != null) {
                            std.debug.print("[zero-overhead] FAIL (metal-air-typed-smem-tidx): unexpected alloca in Metal AIR\n", .{});
                            return error.UnexpectedAllocaInMetalAir;
                        }
                        inline for (fusion.graphs.SMOKE_TYPED_SMEM_DECLS) |decl| {
                            const sym_needle = "qs__tg_" ++ decl.name;
                            const line_pos = std.mem.indexOf(u8, ir_typed_air, sym_needle) orelse {
                                std.debug.print("[zero-overhead] FAIL (metal-air-typed-smem-tidx): missing {s}\n", .{sym_needle});
                                return error.MissingTypedSmemGlobal;
                            };
                            const line_end = std.mem.indexOfScalarPos(u8, ir_typed_air, line_pos, '\n') orelse ir_typed_air.len;
                            if (std.mem.indexOf(u8, ir_typed_air[line_pos..line_end], "align 16") == null) {
                                std.debug.print("[zero-overhead] FAIL (metal-air-typed-smem-tidx): {s} missing align 16\n", .{sym_needle});
                                return error.MissingAlign16OnTypedSmem;
                            }
                        }
                        std.debug.print("[zero-overhead] PASS (metal-air-typed-smem-tidx): all 9 SmemElemType addrspace(3) globals align 16 + tidx + 0 allocas ({d} bytes)\n", .{n_typed_air.len});
                    }
                    const ir_g = map_irs[1];
                    const ir_d = try cwd.readFileAlloc(io, ll_map_dir, allocator, .limited(4 * 1024 * 1024));
                    defer allocator.free(ir_d);
                    const ir_m = try cwd.readFileAlloc(io, ll_map_mut, allocator, .limited(4 * 1024 * 1024));
                    defer allocator.free(ir_m);
                    const ng = try extractNormalizedFnAndAttrsIr(allocator, ir_g, "qs_fus__smoke_map_identity");
                    defer allocator.free(ng);
                    const nd = try extractNormalizedFnAndAttrsIr(allocator, ir_d, "qs_direct__smoke_map_identity");
                    defer allocator.free(nd);
                    const nm = try extractNormalizedFnAndAttrsIr(allocator, ir_m, "qs_fus__smoke_map_identity");
                    defer allocator.free(nm);
                    try checkPairAndMutant("metal-air-map-identity", ng, nd, nm);
                }

                const ll_rope_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_gen_air.ll" });
                defer allocator.free(ll_rope_gen);
                const ll_rope_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_dir_air.ll" });
                defer allocator.free(ll_rope_dir);
                const ll_rope_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_mut_air.ll" });
                defer allocator.free(ll_rope_mut);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", rope_empty_mode, true, false, p_rope_gen, ll_rope_gen);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", rope_empty_mode, true, false, p_rope_dir, ll_rope_dir);
                try compileMetalAir(allocator, io, metal_bin, sdk_path, "metal3.2", rope_empty_mode, true, false, p_rope_mut, ll_rope_mut);
                {
                    const ir_g = try cwd.readFileAlloc(io, ll_rope_gen, allocator, .limited(4 * 1024 * 1024));
                    defer allocator.free(ir_g);
                    const ir_d = try cwd.readFileAlloc(io, ll_rope_dir, allocator, .limited(4 * 1024 * 1024));
                    defer allocator.free(ir_d);
                    const ir_m = try cwd.readFileAlloc(io, ll_rope_mut, allocator, .limited(4 * 1024 * 1024));
                    defer allocator.free(ir_m);
                    const ng = try extractNormalizedFnAndAttrsIr(allocator, ir_g, "qs_fus__smoke_rope_empty");
                    defer allocator.free(ng);
                    const nd = try extractNormalizedFnAndAttrsIr(allocator, ir_d, "qs_direct__smoke_rope_empty");
                    defer allocator.free(nd);
                    const nm = try extractNormalizedFnAndAttrsIr(allocator, ir_m, "qs_fus__smoke_rope_empty");
                    defer allocator.free(nm);
                    try checkPairAndMutant("metal-air-rope-empty-slot", ng, nd, nm);
                }

                // Compiled Metal AIR proof for `.mlx_safe` (FMA + strict IEEE fdiv) vs `.precise` (separate fmul+fadd),
                // plus Metal 4.0 AIR proof for `src/metal/qs_nonfinite.h` under `.mlx_safe` and `.fast`.
                try checkMetalFpContractPolicy(allocator, io, cwd, work_dir, metal_bin, sdk_path);

                // Proofs 3+: Metal 4.0 NAX MatmulCore zero-overhead proofs registered per kernel group
                // (`packages/groups/nax_int8/air_proofs.zig` and `packages/groups/nax_bf16/air_proofs.zig`).
                // Each entry compares generated `qs_fus__*` (full `InstBinding`/`Binding` template
                // dispatch) against a minimal hand-written direct binding calling `::run` directly,
                // plus a `+1.0f` mutant. Kept in one shared loop so all proofs share the same file-I/O
                // call sites in `main`.
                const ops_rope_dyn_proof = [_]fusion.contract.Metal4AirProofSpec{.{
                    .label = "metal3-air-ops-rope-dynamic-src-index",
                    .graph_id = "ops_rope_dynamic_bf16",
                    .generated_filename = "ops_rope_dynamic_bf16_metal.metal",
                    .k_marker = "QS_KERNEL qs_fus__ops_rope_dynamic_bf16(",
                    .gen_fn = "qs_fus__ops_rope_dynamic_bf16",
                    .dir_fn = "qs_direct__ops_rope_dynamic_bf16",
                    .direct_tail =
                    \\struct QsDirectOpsRopeDynBinding {
                    \\    typedef ::qs_gen__ops_rope_dynamic_bf16__metal::Coord Coord;
                    \\    typedef ::qs_hooks::OpsNormBf16InputLoader in_t;
                    \\    typedef ::qs_hooks::OpsDirectBf16Store store_t;
                    \\    template <typename Qs__V, typename Qs__Params>
                    \\    static QS_DEVICE QS_FORCEINLINE qs_i32 eval_src_index(
                    \\        Qs__V,
                    \\        QS_CONST_REF(::qs_gen__ops_rope_dynamic_bf16__metal::Bindings) b,
                    \\        QS_PARAM_REF(Qs__Params) p,
                    \\        QS_CONST_REF(Coord) c
                    \\    ) {
                    \\        return b.qs__op_offsets[c.batch_idx * p.qs__op_offset_stride_b];
                    \\    }
                    \\};
                    \\QS_KERNEL qs_direct__ops_rope_dynamic_bf16(
                    \\    QS_ARGS__ops_rope_dynamic_bf16__metal
                    \\    QS_METAL_GRID3_ATTRS
                    \\) {
                    \\    ::qs_gen__ops_rope_dynamic_bf16__metal::Bindings qs__b = { qs__op_offsets, qs__op_x_in, qs__op_y_out };
                    \\    ::qs_cores::OpsRopeNativeBf16Core::template run<QsDirectOpsRopeDynBinding>(qs__b, qs__params QS_METAL_GRID3_PASS_ATTRS);
                    \\}
                    \\
                    ,
                    .mut_needle = "const int pos_i = off + int(s);",
                    .mut_replacement = "const int pos_i = off + int(s) + 1;",
                    .file_gen = "zo_ops_rope_dyn_gen.metal",
                    .file_dir = "zo_ops_rope_dyn_dir.metal",
                    .file_mut = "zo_ops_rope_dyn_mut.metal",
                    .ll_gen = "zo_ops_rope_dyn_gen.ll",
                    .ll_dir = "zo_ops_rope_dyn_dir.ll",
                    .ll_mut = "zo_ops_rope_dyn_mut.ll",
                }};
                const metal_air_proofs = nax_int8_air_proofs.AIR_PROOFS ++ nax_bf16_air_proofs.AIR_PROOFS ++ ops_rope_dyn_proof;

                for (metal_air_proofs) |proof| {
                    const src_path = try std.fs.path.join(allocator, &.{ dev_dir_path, proof.generated_filename });
                    defer allocator.free(src_path);
                    const mode = try mathModeForGraphId(proof.graph_id);
                    const mstd: []const u8 = if (std.mem.startsWith(u8, proof.label, "metal4-")) "metal4.0" else "metal3.2";

                    const src = try cwd.readFileAlloc(io, src_path, allocator, .limited(4 * 1024 * 1024));
                    defer allocator.free(src);
                    const k_pos = std.mem.indexOf(u8, src, proof.k_marker) orelse return error.MissingGeneratedKernelMarker;
                    const dir_src = try std.mem.concat(allocator, u8, &.{ src[0..k_pos], proof.direct_tail });
                    defer allocator.free(dir_src);

                    if (std.mem.indexOf(u8, src, proof.mut_needle) == null) return error.NaxMutantTargetNotFound;
                    const mut_src = try std.mem.replaceOwned(u8, allocator, src, proof.mut_needle, proof.mut_replacement);
                    defer allocator.free(mut_src);

                    const p_gen = try std.fs.path.join(allocator, &.{ work_dir, proof.file_gen });
                    defer allocator.free(p_gen);
                    const p_dir = try std.fs.path.join(allocator, &.{ work_dir, proof.file_dir });
                    defer allocator.free(p_dir);
                    const p_mut = try std.fs.path.join(allocator, &.{ work_dir, proof.file_mut });
                    defer allocator.free(p_mut);
                    try cwd.writeFile(io, .{ .sub_path = p_gen, .data = src });
                    try cwd.writeFile(io, .{ .sub_path = p_dir, .data = dir_src });
                    try cwd.writeFile(io, .{ .sub_path = p_mut, .data = mut_src });

                    const ll_gen = try std.fs.path.join(allocator, &.{ work_dir, proof.ll_gen });
                    defer allocator.free(ll_gen);
                    const ll_dir = try std.fs.path.join(allocator, &.{ work_dir, proof.ll_dir });
                    defer allocator.free(ll_dir);
                    const ll_mut = try std.fs.path.join(allocator, &.{ work_dir, proof.ll_mut });
                    defer allocator.free(ll_mut);
                    try compileMetalAir(allocator, io, metal_bin, sdk_path, mstd, mode, true, false, p_gen, ll_gen);
                    try compileMetalAir(allocator, io, metal_bin, sdk_path, mstd, mode, true, false, p_dir, ll_dir);
                    try compileMetalAir(allocator, io, metal_bin, sdk_path, mstd, mode, true, false, p_mut, ll_mut);

                    const ir_g = try cwd.readFileAlloc(io, ll_gen, allocator, .limited(8 * 1024 * 1024));
                    defer allocator.free(ir_g);
                    var ir_dm: [2][]u8 = undefined;
                    for ([2][]const u8{ ll_dir, ll_mut }, 0..) |lp, li| {
                        ir_dm[li] = try cwd.readFileAlloc(io, lp, allocator, .limited(8 * 1024 * 1024));
                    }
                    defer allocator.free(ir_dm[0]);
                    defer allocator.free(ir_dm[1]);
                    const ng = try extractNormalizedFnAndAttrsIr(allocator, ir_g, proof.gen_fn);
                    defer allocator.free(ng);
                    const nd = try extractNormalizedFnAndAttrsIr(allocator, ir_dm[0], proof.dir_fn);
                    defer allocator.free(nd);
                    const nm = try extractNormalizedFnAndAttrsIr(allocator, ir_dm[1], proof.gen_fn);
                    defer allocator.free(nm);
                    try checkPairAndMutant(proof.label, ng, nd, nm);
                }

                // Exhaustive AIR hygiene (private-memory allocas & outlined calls) for all `nax` (Metal 4.0),
                // `ops`, `elem`, and `llm` (Metal 3.2) KGDAG units in a single shared loop.
                const GroupAirSpec = struct {
                    rid: []const u8,
                    mode: fusion.contract.MathMode,
                    is_metal4: bool,
                    is_elem_llm: bool,
                };
                const nax_ops_count = nax_graphs.DEVICE_SMOKE_GRAPHS.len + ops_graphs.DEVICE_SMOKE_GRAPHS.len;
                const elem_llm_count = elem_graphs.DEVICE_SMOKE_GRAPHS.len + llm_graphs.DEVICE_SMOKE_GRAPHS.len;
                const group_hygiene = comptime blk: {
                    const combined =
                        nax_graphs.DEVICE_SMOKE_GRAPHS ++
                        ops_graphs.DEVICE_SMOKE_GRAPHS ++
                        elem_graphs.DEVICE_SMOKE_GRAPHS ++
                        llm_graphs.DEVICE_SMOKE_GRAPHS;
                    var list: [combined.len]GroupAirSpec = undefined;
                    for (combined, 0..) |entry, idx| {
                        const r = entry.graph.single;
                        const is_m4 = switch (r) {
                            .matmul => true,
                            .map => |m| m.metal_std == .metal4_0,
                            .gemv => |g| g.metal_std == .metal4_0,
                            .rope => false,
                        };
                        list[idx] = .{
                            .rid = r.id(),
                            .mode = fusion.contract.pipelineMathMode(entry.math_order, entry.group),
                            .is_metal4 = is_m4,
                            .is_elem_llm = idx >= nax_ops_count,
                        };
                    }
                    break :blk list;
                };
                for (group_hygiene) |item| {
                    const fname = try std.fmt.allocPrint(allocator, "{s}_metal.metal", .{item.rid});
                    defer allocator.free(fname);
                    const src_path = try std.fs.path.join(allocator, &.{ dev_dir_path, fname });
                    defer allocator.free(src_path);
                    const ll_name = try std.fmt.allocPrint(allocator, "hygiene_{s}.ll", .{item.rid});
                    defer allocator.free(ll_name);
                    const ll_path = try std.fs.path.join(allocator, &.{ work_dir, ll_name });
                    defer allocator.free(ll_path);
                    try compileMetalAir(
                        allocator,
                        io,
                        metal_bin,
                        sdk_path,
                        if (item.is_metal4) "metal4.0" else "metal3.2",
                        item.mode,
                        true,
                        item.is_elem_llm,
                        src_path,
                        ll_path,
                    );
                    const ir = try cwd.readFileAlloc(io, ll_path, allocator, .limited(8 * 1024 * 1024));
                    defer allocator.free(ir);
                    if (item.is_elem_llm) {
                        try checkLlmAirHygiene(item.rid, ir, maxAllowedAllocasForLlm(item.rid));
                    } else {
                        const ksym = try std.fmt.allocPrint(allocator, "qs_fus__{s}", .{item.rid});
                        defer allocator.free(ksym);
                        try checkAirHygiene(ir, ksym, item.is_metal4);
                    }
                }
                std.debug.print("[zero-overhead] PASS (metal-air-nax-ops-hygiene): {d} nax+ops units verified (0 user spills, 0 outlined helpers)\n", .{nax_ops_count});
                std.debug.print("[zero-overhead] PASS (metal-air-elem-llm-hygiene): {d}/{d} units defines=1, warns=0, allocas<=cap\n", .{ elem_llm_count, elem_llm_count });
            },
            .absent => |info| {
                defer allocator.free(info.stderr);
                if (in_ci) {
                    std.debug.print(
                        "[zero-overhead] FAIL (metal-air): fetch-pinned.sh --verify metal-toolchain failed in CI (rc={d}):\n{s}\n",
                        .{ info.rc, info.stderr },
                    );
                    return error.MetalToolchainVerifyFailedInCi;
                }
                std.debug.print(
                    "[zero-overhead] SKIP (metal-air): fetch-pinned.sh --verify metal-toolchain returned rc={d} outside CI\n",
                    .{info.rc},
                );
            },
        }
    } else {
        std.debug.print("[zero-overhead] SKIP (metal-air): non-macOS host\n", .{});
    }

    try cwd.writeFile(io, .{ .sub_path = out_ok_path, .data = "ok\n" });
}

test "zero-overhead: checkAirHygiene rejects outlined helpers and private spills" {
    const clean_ir =
        \\define void @qs_fus__ops_rms_norm_bf16() {
        \\  ret void
        \\}
        \\
    ;
    try checkAirHygiene(clean_ir, "qs_fus__ops_rms_norm_bf16", false);

    const outlined_ir =
        \\define void @qs_fus__ops_rms_norm_bf16() {
        \\  ret void
        \\}
        \\define float @qs_helper_outlined() {
        \\  ret float 0.0
        \\}
        \\
    ;
    try std.testing.expectError(error.OutlinedHelperCallDetected, checkAirHygiene(outlined_ir, "qs_fus__ops_rms_norm_bf16", false));

    const spill_ir =
        \\define void @qs_fus__ops_rms_norm_bf16() {
        \\  %s = alloca [16 x float], align 4
        \\  ret void
        \\}
        \\
    ;
    try std.testing.expectError(error.UnexpectedAllocaInMetalAir, checkAirHygiene(spill_ir, "qs_fus__ops_rms_norm_bf16", false));
}

test "zero-overhead: verifyNonfiniteAirIr catches alloca, fast_fmax folding, and missing bit/simd_any guards" {
    const a = std.testing.allocator;
    const valid_ir =
        \\define void @qs_zo_nf_is_nan() {
        \\  %c = icmp ugt i32 0, 2139095040
        \\  ret void
        \\}
        \\define void @qs_zo_nf_is_nonfinite() {
        \\  %c = icmp eq i32 0, 2139095040
        \\  ret void
        \\}
        \\define void @qs_zo_nf_max() {
        \\  %c = icmp slt i32 0, 1
        \\  ret void
        \\}
        \\define void @qs_zo_nf_min() {
        \\  %c = icmp sgt i32 0, 1
        \\  ret void
        \\}
        \\define void @qs_zo_nf_clamp() {
        \\  %c = icmp ugt i32 0, 2139095040
        \\  ret void
        \\}
        \\define void @qs_zo_nf_relu() {
        \\  %c = icmp ult i32 0, 2139095040
        \\  ret void
        \\}
        \\define void @qs_zo_nf_safe_div() {
        \\  %c = icmp eq i32 0, 0
        \\  ret void
        \\}
        \\define void @qs_zo_nf_simd_max() {
        \\  %c = call i1 @air.simd_any(i1 false)
        \\  ret void
        \\}
        \\define void @qs_zo_nf_simd_min() {
        \\  %c = call i1 @air.simd_any(i1 false)
        \\  ret void
        \\}
        \\define void @qs_zo_nf_int8_scale() {
        \\  %m = call i32 @air.max.u.i32(i32 1, i32 2)
        \\  %s = call i32 @air.simd_max.u.i32(i32 %m)
        \\  %f = call i32 @air.max.u.i32(i32 %s, i32 507307272)
        \\  ret void
        \\}
        \\
    ;
    try verifyNonfiniteAirIr(valid_ir, "unit-valid-safe", true);
    try verifyNonfiniteAirIr(valid_ir, "unit-valid-fast", false);

    // Mutant 1: private stack alloca fails closed.
    const alloca_ir = try std.mem.replaceOwned(u8, a, valid_ir, "%c = icmp slt i32 0, 1", "%s = alloca i32");
    defer a.free(alloca_ir);
    try std.testing.expectError(error.UnexpectedAllocaInMetalAir, verifyNonfiniteAirIr(alloca_ir, "unit-alloca", true));

    // Mutant 2: NaN-dropping @air.fast_fmax fails closed.
    const fmax_ir = try std.mem.replaceOwned(u8, a, valid_ir, "%c = icmp slt i32 0, 1", "%m = call float @air.fast_fmax.f32(float 0.0, float 1.0)");
    defer a.free(fmax_ir);
    try std.testing.expectError(error.NonfiniteHeaderFoldedToFmax, verifyNonfiniteAirIr(fmax_ir, "unit-fmax", true));

    // Mutant 3: dropped bit compare in scalar helper fails closed.
    const no_icmp_ir = try std.mem.replaceOwned(u8, a, valid_ir, "%c = icmp ult i32 0, 2139095040", "%x = add i32 0, 1");
    defer a.free(no_icmp_ir);
    try std.testing.expectError(error.NonfiniteHeaderLostBitGuard, verifyNonfiniteAirIr(no_icmp_ir, "unit-no-icmp", true));

    // Mutant 4: dropped @air.simd_any guard fails closed.
    const no_simd_any_ir = try std.mem.replaceOwned(u8, a, valid_ir, "%c = call i1 @air.simd_any(i1 false)", "%x = add i32 0, 1");
    defer a.free(no_simd_any_ir);
    try std.testing.expectError(error.NonfiniteHeaderLostBitGuard, verifyNonfiniteAirIr(no_simd_any_ir, "unit-no-simd-any", true));

    // Mutant 5: the int8 scale with a float simd max, a float compare for the floor, or one max too many fails closed.
    for ([_][2][]const u8{
        .{ "@air.simd_max.u.i32(i32 %m)", "@air.simd_max.f32(float %m)" },
        .{ "%f = call i32 @air.max.u.i32(i32 %s, i32 507307272)", "%f = fcmp ogt float %s, 0.0" },
        .{ "%m = call i32 @air.max.u.i32(i32 1, i32 2)", "%z = call i32 @air.max.u.i32(i32 0, i32 1)\n  %m = call i32 @air.max.u.i32(i32 %z, i32 2)" },
    }) |edit| {
        const bad_ir = try std.mem.replaceOwned(u8, a, valid_ir, edit[0], edit[1]);
        defer a.free(bad_ir);
        try std.testing.expectError(error.NonfiniteHeaderLostBitGuard, verifyNonfiniteAirIr(bad_ir, "unit-int8-scale", true));
    }

    // Safe-math float select form in qs_zo_nf_relu (`fcmp ole` / `fcmp ugt` with NO fast-math flags):
    //   - Accepted in safe math (`is_safe_math = true`).
    //   - Refused in `.fast` (`is_safe_math = false`), where integer bit compare stays required.
    const safe_relu_ole = try std.mem.replaceOwned(
        u8,
        a,
        valid_ir,
        "%c = icmp ult i32 0, 2139095040",
        "%7 = fcmp ole float %6, 0.000000e+00\n  %8 = select i1 %7, float 0.000000e+00, float %6",
    );
    defer a.free(safe_relu_ole);
    try verifyNonfiniteAirIr(safe_relu_ole, "unit-relu-ole-safe", true);
    try std.testing.expectError(error.NonfiniteHeaderLostBitGuard, verifyNonfiniteAirIr(safe_relu_ole, "unit-relu-ole-fast", false));

    const safe_relu_ugt = try std.mem.replaceOwned(
        u8,
        a,
        valid_ir,
        "%c = icmp ult i32 0, 2139095040",
        "%7 = fcmp ugt float %6, 0.000000e+00\n  %8 = select i1 %7, float %6, float 0.000000e+00",
    );
    defer a.free(safe_relu_ugt);
    try verifyNonfiniteAirIr(safe_relu_ugt, "unit-relu-ugt-safe", true);
    try std.testing.expectError(error.NonfiniteHeaderLostBitGuard, verifyNonfiniteAirIr(safe_relu_ugt, "unit-relu-ugt-fast", false));

    // Negative tests for safe-math float select form:
    //   - Any fast-math flag (`nnan`, `ninf`, `fast`) MUST be refused even in safe math.
    //   - Inverted select arms or NaN-dropping predicate (`ogt`) MUST be refused.
    for ([_][]const u8{
        "%7 = fcmp nnan ole float %6, 0.000000e+00\n  %8 = select i1 %7, float 0.000000e+00, float %6",
        "%7 = fcmp ninf ole float %6, 0.000000e+00\n  %8 = select i1 %7, float 0.000000e+00, float %6",
        "%7 = fcmp fast ole float %6, 0.000000e+00\n  %8 = select i1 %7, float 0.000000e+00, float %6",
        "%7 = fcmp ole float %6, 0.000000e+00\n  %8 = select i1 %7, float %6, float 0.000000e+00",
        "%7 = fcmp ogt float %6, 0.000000e+00\n  %8 = select i1 %7, float %6, float 0.000000e+00",
    }) |bad_relu| {
        const bad_ir = try std.mem.replaceOwned(u8, a, valid_ir, "%c = icmp ult i32 0, 2139095040", bad_relu);
        defer a.free(bad_ir);
        try std.testing.expectError(error.NonfiniteHeaderLostBitGuard, verifyNonfiniteAirIr(bad_ir, "unit-relu-bad", true));
    }
}

test "zero-overhead: mutant detector catches identical IR and passes on differing IR" {
    const base_ir = "define void @__NORM_FN__() #__ATTR_0__ {\n  ret void\n}\n";
    const diff_ir = "define void @__NORM_FN__() #__ATTR_0__ {\n  %1 = fadd float 0.0, 1.0\n  ret void\n}\n";

    // Equal IR inputs MUST fail with MutantSurvived.
    try std.testing.expectError(error.MutantSurvived, checkMutantDiffers("unit-eq", base_ir, base_ir));
    try std.testing.expectError(error.MutantSurvived, checkPairAndMutant("unit-eq-pair", base_ir, base_ir, base_ir));

    // Different mutant IR passes; differing direct baseline fails with EmptyHookOverheadDetected.
    try checkMutantDiffers("unit-diff", base_ir, diff_ir);
    try checkPairAndMutant("unit-ok-pair", base_ir, base_ir, diff_ir);
    try std.testing.expectError(error.EmptyHookOverheadDetected, checkPairAndMutant("unit-overhead", base_ir, diff_ir, diff_ir));
}

test "zero-overhead: checkLlmAirHygiene enforces defines==1 and alloca budget" {
    const clean_ir = "define void @k() {\n  ret void\n}\n";
    const one_alloca_ir = "define void @k() {\n  %a = alloca [16 x float]\n  ret void\n}\n";
    const two_defines_ir = "define void @helper() {\n  ret void\n}\ndefine void @k() {\n  ret void\n}\n";

    try checkLlmAirHygiene("llm_combine_bf16", clean_ir, maxAllowedAllocasForLlm("llm_combine_bf16"));
    try checkLlmAirHygiene("llm_moe_route_topk_bf16", one_alloca_ir, maxAllowedAllocasForLlm("llm_moe_route_topk_bf16"));
    try std.testing.expectEqual(@as(usize, 2), maxAllowedAllocasForLlm("llm_paged_gqa_attn_bf16"));
    try std.testing.expectError(error.UnexpectedOutlinedFunction, checkLlmAirHygiene("k", "", 0));
    try std.testing.expectError(error.UnexpectedOutlinedFunction, checkLlmAirHygiene("k", two_defines_ir, 0));
    try std.testing.expectError(error.AllocaBudgetExceeded, checkLlmAirHygiene("k", one_alloca_ir, 0));
}

test "zero-overhead: verifyPinnedMetalToolchain conforms to metal_verify_record single-owner rules" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    for (kg_common.metal_verify_record.conformance_cases) |tc| {
        if (tc.expected_error != null) {
            try std.testing.expectError(error.MalformedMetalVerifyOutput, parseMetalVerifyStdout(tc.input));
        } else {
            const rec = try parseMetalVerifyStdout(tc.input);
            try std.testing.expectEqualStrings("/tc/bin/metal", rec.metal_bin);
            try std.testing.expectEqualStrings("/dev/dir", rec.developer_dir);
        }
    }

    // End-to-end verifyPinnedMetalToolchain with fake --verify scripts printing a real executable
    // path in field 0: 7 fields and multi-line must both fail directly with MalformedMetalVerifyOutput.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    try tmp.dir.writeFile(io, .{
        .sub_path = "fake_7fields.sh",
        .data = "#!/usr/bin/env bash\nprintf '/usr/bin/true\\t/usr/bin/true\\t32023.921\\t32023.921.5\\t/tmp\\t/dev\\tEXTRA\\n'\n",
    });
    const fake_7 = try std.fs.path.join(a, &.{ tmp_abs, "fake_7fields.sh" });
    defer a.free(fake_7);
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        verifyPinnedMetalToolchain(a, io, fake_7),
    );

    try tmp.dir.writeFile(io, .{
        .sub_path = "fake_multiline.sh",
        .data = "#!/usr/bin/env bash\nprintf '/usr/bin/true\\t/usr/bin/true\\t32023.921\\t32023.921.5\\t/tmp\\t/dev\\nline2\\n'\n",
    });
    const fake_ml = try std.fs.path.join(a, &.{ tmp_abs, "fake_multiline.sh" });
    defer a.free(fake_ml);
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        verifyPinnedMetalToolchain(a, io, fake_ml),
    );

    try tmp.dir.writeFile(io, .{
        .sub_path = "fake_ok.sh",
        .data = "#!/usr/bin/env bash\nprintf '/usr/bin/true\\t/usr/bin/true\\t32023.921\\t32023.921.5\\t/tmp\\t/dev\\n'\n",
    });
    const fake_ok = try std.fs.path.join(a, &.{ tmp_abs, "fake_ok.sh" });
    defer a.free(fake_ok);
    const res = try verifyPinnedMetalToolchain(a, io, fake_ok);
    switch (res) {
        .ok => |tc| {
            defer tc.deinit(a);
            try std.testing.expectEqualStrings("/usr/bin/true", tc.metal_bin);
            try std.testing.expectEqualStrings("/dev", tc.developer_dir);
        },
        .absent => |info| {
            a.free(info.stderr);
            return error.TestUnexpectedResult;
        },
    }
}

test "zero-overhead (#962): verifyPinnedMetalToolchain malformed stdout with non-empty stderr has no double free" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    try tmp.dir.writeFile(io, .{
        .sub_path = "fake_malformed_with_stderr.sh",
        .data = "#!/usr/bin/env bash\nprintf 'diagnostic warning on stderr\\n' >&2\nprintf '/usr/bin/true\\t/usr/bin/true\\t32023.921\\t32023.921.5\\t/tmp\\t/dev\\tEXTRA\\n'\n",
    });
    const fake_script = try std.fs.path.join(a, &.{ tmp_abs, "fake_malformed_with_stderr.sh" });
    defer a.free(fake_script);
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        verifyPinnedMetalToolchain(a, io, fake_script),
    );
}
