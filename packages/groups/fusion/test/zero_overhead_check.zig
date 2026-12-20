// SPDX-License-Identifier: Apache-2.0
//! Zero-overhead IR / Metal AIR proof and `--device-msl` AOT compilation check
//! for `quickgroup-fusion` (#223 box 1, PR 1a).
//!
//! 1. Compiles every generated `--device-msl` row (`smoke_map_identity`, `smoke_map_scaled`,
//!    `smoke_rope_empty`) with the row's own `MathOrder` -> `MathMode` flags:
//!    - Always on (macOS + Linux CI): freestanding NVPTX LLVM IR via `zig c++`.
//!    - On macOS: pinned Apple `metal` resolved strictly via
//!      `scripts/ci/fetch-pinned.sh --verify metal-toolchain` (5-field TSV; field 0 = `metal`).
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
const fusion = @import("quickgroup_fusion");
const kg_common = @import("quickgroup_common");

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
    inline for (fusion.graphs.DEVICE_SMOKE_GRAPHS) |entry| {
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

const MetalVerifyResult = union(enum) {
    ok: []u8, // owned path to pinned `metal` binary
    absent: struct { rc: u8, stderr: []u8 },
};

/// Parses exact 6-field single-line TSV stdout from `fetch-pinned.sh --verify metal-toolchain`:
/// `metal_bin \t metallib_bin \t admitted_ver \t full_ver \t installed_dir \t developer_dir`.
fn parseMetalVerifyStdout(stdout: []const u8) ![]const u8 {
    const trimmed = std.mem.trim(u8, stdout, " \t\r\n");
    if (std.mem.indexOfAny(u8, trimmed, "\r\n") != null) return error.MalformedMetalVerifyOutput;
    var fields = std.mem.splitScalar(u8, trimmed, '\t');
    const metal_bin = fields.next() orelse return error.MalformedMetalVerifyOutput;
    _ = fields.next() orelse return error.MalformedMetalVerifyOutput;
    _ = fields.next() orelse return error.MalformedMetalVerifyOutput;
    _ = fields.next() orelse return error.MalformedMetalVerifyOutput;
    _ = fields.next() orelse return error.MalformedMetalVerifyOutput;
    const dev_dir = fields.next() orelse return error.MalformedMetalVerifyOutput;
    if (fields.next() != null) return error.MalformedMetalVerifyOutput;
    if (metal_bin.len == 0 or dev_dir.len == 0) return error.MalformedMetalVerifyOutput;
    return metal_bin;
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
    allocator.free(res.stderr);

    const metal_bin = try parseMetalVerifyStdout(res.stdout);
    return .{ .ok = try allocator.dupe(u8, metal_bin) };
}

fn compileNvptxIr(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    math_mode: fusion.contract.MathMode,
    src_path: []const u8,
    out_ll_path: []const u8,
) !void {
    switch (math_mode) {
        .fast => try runCmd(allocator, io, &.{
            zig_exe, "c++", "-target", "nvptx64-cuda", "-x", "c++", "-std=c++14",
            "-O2", "-ffreestanding", "-fno-exceptions", "-fno-rtti",
            "-ffast-math", "-DQS_FAST_MATH=1",
            "-S", "-emit-llvm", src_path, "-o", out_ll_path,
        }),
        .precise, .relaxed => try runCmd(allocator, io, &.{
            zig_exe, "c++", "-target", "nvptx64-cuda", "-x", "c++", "-std=c++14",
            "-O2", "-ffreestanding", "-fno-exceptions", "-fno-rtti",
            "-DQS_REQUIRE_PRECISE=1",
            "-S", "-emit-llvm", src_path, "-o", out_ll_path,
        }),
        .mlx_safe => return error.UnsupportedOperation,
    }
}

fn compileMetalAir(
    allocator: std.mem.Allocator,
    io: std.Io,
    metal_bin: []const u8,
    metal_std: []const u8,
    math_mode: fusion.contract.MathMode,
    emit_text_ir: bool,
    src_path: []const u8,
    out_path: []const u8,
) !void {
    const mode_flag = switch (math_mode) {
        .fast => "-fmetal-math-mode=fast",
        .relaxed => "-fmetal-math-mode=relaxed",
        .precise, .mlx_safe => "-fmetal-math-mode=safe",
    };
    const emit_flags: []const []const u8 = if (emit_text_ir) &.{ "-S", "-emit-llvm" } else &.{"-c"};
    const std_flag = try std.fmt.allocPrint(allocator, "-std={s}", .{metal_std});
    defer allocator.free(std_flag);
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{ metal_bin, std_flag, "-O2", mode_flag });
    switch (math_mode) {
        .fast => try argv.append(allocator, "-DQS_FAST_MATH=1"),
        .relaxed => {},
        .precise => try argv.append(allocator, "-DQS_REQUIRE_PRECISE=1"),
        .mlx_safe => try argv.appendSlice(allocator, &.{ "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1" }),
    }
    try argv.appendSlice(allocator, emit_flags);
    try argv.appendSlice(allocator, &.{ src_path, "-o", out_path });
    try runCmd(allocator, io, argv.items);
}

fn checkMetalFpContractPolicy(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    work_dir: []const u8,
    metal_bin: []const u8,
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

    const p_probe = try std.fs.path.join(allocator, &.{ work_dir, "zo_fp_contract_probe.metal" });
    defer allocator.free(p_probe);
    const ll_mlx_safe = try std.fs.path.join(allocator, &.{ work_dir, "zo_fp_mlx_safe_air.ll" });
    defer allocator.free(ll_mlx_safe);
    const ll_precise = try std.fs.path.join(allocator, &.{ work_dir, "zo_fp_precise_air.ll" });
    defer allocator.free(ll_precise);

    try cwd.writeFile(io, .{ .sub_path = p_probe, .data = src_probe });

    try compileMetalAir(allocator, io, metal_bin, "metal3.2", mlx_safe_mode, true, p_probe, ll_mlx_safe);
    try compileMetalAir(allocator, io, metal_bin, "metal3.2", strict_mode, true, p_probe, ll_precise);

    const ir_safe_full = try cwd.readFileAlloc(io, ll_mlx_safe, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(ir_safe_full);
    const ir_strict_full = try cwd.readFileAlloc(io, ll_precise, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(ir_strict_full);

    const ir_safe = try extractNormalizedFnAndAttrsIr(allocator, ir_safe_full, "qs_zo_fp_contract_probe");
    defer allocator.free(ir_safe);
    const ir_strict = try extractNormalizedFnAndAttrsIr(allocator, ir_strict_full, "qs_zo_fp_contract_probe");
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
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 13) {
        std.debug.print(
            "usage: zero_overhead_check <zig_exe> <fetch_pinned_sh> <smoke_map_identity.metal> <smoke_map_scaled.metal> <smoke_rope_empty.metal> <nax_gemm_i8_b256f_bf16.metal> <nax_bf16_gemm_nt_bf16.metal> <nax_bf16_gemm_q4_g64_bf16.metal> <nax_int8_gemm_hint4l_g16_bf16.metal> <nax_bf16_gemm_q4_g64_residual_bf16.metal> <nax_int8_gemm_q8_0_bf16.metal> <out_ok_path>\n",
            .{},
        );
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const fetch_pinned_sh = args[2];
    const map_id_path = args[3];
    const map_sc_path = args[4];
    const rope_empty_path = args[5];
    const nax_matmul_path = args[6];
    const nax_bf16_path = args[7];
    const nax_bf16_q4_path = args[8];
    const nax_hint4l_path = args[9];
    const nax_bf16_q4_res_path = args[10];
    const nax_q80_path = args[11];
    const out_ok_path = args[12];

    const cwd = std.Io.Dir.cwd();
    const work_dir = std.fs.path.dirname(out_ok_path) orelse ".";
    try cwd.createDirPath(io, work_dir);

    const map_id_mode = try mathModeForGraphId("smoke_map_identity");
    const map_sc_mode = try mathModeForGraphId("smoke_map_scaled");
    const rope_empty_mode = try mathModeForGraphId("smoke_rope_empty");
    const nax_matmul_mode = try mathModeForGraphId("nax_gemm_i8_b256f_bf16");
    const nax_bf16_mode = try mathModeForGraphId("nax_bf16_gemm_nt_bf16");
    const nax_bf16_q4_mode = try mathModeForGraphId("nax_bf16_gemm_q4_g64_bf16");
    const nax_hint4l_mode = try mathModeForGraphId("nax_int8_gemm_hint4l_g16_bf16");
    const nax_bf16_q4_res_mode = try mathModeForGraphId("nax_bf16_gemm_q4_g64_residual_bf16");
    const nax_q80_mode = try mathModeForGraphId("nax_int8_gemm_q8_0_bf16");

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
        try compileNvptxIr(allocator, io, zig_exe, rope_empty_mode, p_rope_gen, ll_rope_gen);
        try compileNvptxIr(allocator, io, zig_exe, rope_empty_mode, p_rope_dir, ll_rope_dir);
        try compileNvptxIr(allocator, io, zig_exe, rope_empty_mode, p_rope_mut, ll_rope_mut);

        // Verify smoke_map_scaled emitted its real kernel symbol too.
        const ir_sc = try cwd.readFileAlloc(io, ll_map_sc, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(ir_sc);
        const n_sc = try extractNormalizedFnAndAttrsIr(allocator, ir_sc, "qs_fus__smoke_map_scaled");
        defer allocator.free(n_sc);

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
            .ok => |metal_bin| {
                defer allocator.free(metal_bin);
                const air_map_id = try std.fs.path.join(allocator, &.{ work_dir, "smoke_map_identity.air" });
                defer allocator.free(air_map_id);
                const air_map_sc = try std.fs.path.join(allocator, &.{ work_dir, "smoke_map_scaled.air" });
                defer allocator.free(air_map_sc);
                const air_rope = try std.fs.path.join(allocator, &.{ work_dir, "smoke_rope_empty.air" });
                defer allocator.free(air_rope);

                // AOT compile every `--device-msl` Metal row to `.air`.
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", map_id_mode, false, map_id_path, air_map_id);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", map_sc_mode, false, map_sc_path, air_map_sc);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", rope_empty_mode, false, rope_empty_path, air_rope);

                // Zero-overhead Metal AIR textual IR proofs (direct `metal -S -emit-llvm`, no `llvm-dis`).
                const ll_map_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_gen_air.ll" });
                defer allocator.free(ll_map_gen);
                const ll_map_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_dir_air.ll" });
                defer allocator.free(ll_map_dir);
                const ll_map_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_map_mut_air.ll" });
                defer allocator.free(ll_map_mut);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", map_id_mode, true, p_map_gen, ll_map_gen);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", map_id_mode, true, p_map_dir, ll_map_dir);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", map_id_mode, true, p_map_mut, ll_map_mut);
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
                    try checkPairAndMutant("metal-air-map-identity", ng, nd, nm);
                }

                const ll_rope_gen = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_gen_air.ll" });
                defer allocator.free(ll_rope_gen);
                const ll_rope_dir = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_dir_air.ll" });
                defer allocator.free(ll_rope_dir);
                const ll_rope_mut = try std.fs.path.join(allocator, &.{ work_dir, "zo_rope_mut_air.ll" });
                defer allocator.free(ll_rope_mut);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", rope_empty_mode, true, p_rope_gen, ll_rope_gen);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", rope_empty_mode, true, p_rope_dir, ll_rope_dir);
                try compileMetalAir(allocator, io, metal_bin, "metal3.2", rope_empty_mode, true, p_rope_mut, ll_rope_mut);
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

                // Compiled Metal AIR proof for `.mlx_safe` (FMA + strict IEEE fdiv) vs `.precise` (separate fmul+fadd).
                try checkMetalFpContractPolicy(allocator, io, cwd, work_dir, metal_bin);

                // Proofs 3+: Metal 4.0 NAX MatmulCore zero-overhead proofs (direct-tensor b256f,
                // composable dense BF16 NT, MLX affine Q4-G64, swappable in-TGP HINT4L_G16,
                // Q4-G64 residual epilogue, and native INT8 GGUF Q8_0).
                // Each entry compares generated `qs_fus__*` (full `InstBinding`/`Binding` template
                // dispatch) against a minimal hand-written direct binding calling `::run` directly,
                // plus a `+1.0f` mutant. Kept in one shared loop so all proofs share the same file-I/O
                // call sites in `main`.
                const Metal4AirProof = struct {
                    label: []const u8,
                    src_path: []const u8,
                    mode: fusion.contract.MathMode,
                    k_marker: []const u8,
                    gen_fn: []const u8,
                    dir_fn: []const u8,
                    direct_tail: []const u8,
                    mut_needle: []const u8,
                    mut_replacement: []const u8,
                    file_gen: []const u8,
                    file_dir: []const u8,
                    file_mut: []const u8,
                    ll_gen: []const u8,
                    ll_dir: []const u8,
                    ll_mut: []const u8,
                };
                const metal4_proofs = [_]Metal4AirProof{
                    .{
                        .label = "metal4-air-nax-matmul-b256f",
                        .src_path = nax_matmul_path,
                        .mode = nax_matmul_mode,
                        .k_marker = "QS_KERNEL qs_fus__nax_gemm_i8_b256f_bf16(",
                        .gen_fn = "qs_fus__nax_gemm_i8_b256f_bf16",
                        .dir_fn = "qs_direct__nax_gemm_i8_b256f_bf16",
                        .direct_tail =
                        \\struct QsDirectNaxBinding {
                        \\    typedef ::qs_gen__nax_gemm_i8_b256f_bf16__metal::Binding::Tile Tile;
                        \\    typedef ::qs_hooks::Int8DenseActLoader act_t;
                        \\    typedef ::qs_hooks::Int8TileWeightLoader weight_t;
                        \\    typedef ::qs_hooks::B256fScaleFold k_fold_t;
                        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
                        \\};
                        \\QS_KERNEL qs_direct__nax_gemm_i8_b256f_bf16(
                        \\    QS_BUF_IN(qs_i8, qs__op_x_q, 0),
                        \\    QS_BUF_IN(qs_i8, qs__op_w_q, 1),
                        \\    QS_BUF_IN(float, qs__op_x_s, 2),
                        \\    QS_BUF_IN(float, qs__op_w_s, 3),
                        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
                        \\    QS_PARAM(::qs_gen__nax_gemm_i8_b256f_bf16__metal::Params, p, 5)
                        \\    QS_METAL_MIN_ATTRS
                        \\) {
                        \\    ::qs_gen__nax_gemm_i8_b256f_bf16__metal::Bindings b;
                        \\    b.qs__op_x_q = qs__op_x_q;
                        \\    b.qs__op_w_q = qs__op_w_q;
                        \\    b.qs__op_x_s = qs__op_x_s;
                        \\    b.qs__op_w_s = qs__op_w_s;
                        \\    b.qs__op_y_out = qs__op_y_out;
                        \\    threadgroup qs_u8 qs__tg_smem[qs_cores::NaxMatmulCore::smem_bytes<QsDirectNaxBinding>()] __attribute__((aligned(16)));
                        \\    ::qs_cores::NaxMatmulCore::run<QsDirectNaxBinding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
                        \\}
                        \\
                        ,
                        .mut_needle = "return metal::fma(c_val, sxb[r] * swb[n], acc);",
                        .mut_replacement = "return metal::fma(c_val, sxb[r] * swb[n], acc) + 1.0f;",
                        .file_gen = "zo_nax_gen.metal",
                        .file_dir = "zo_nax_dir.metal",
                        .file_mut = "zo_nax_mut.metal",
                        .ll_gen = "zo_nax_gen_air.ll",
                        .ll_dir = "zo_nax_dir_air.ll",
                        .ll_mut = "zo_nax_mut_air.ll",
                    },
                    .{
                        .label = "metal4-air-nax-bf16-nt",
                        .src_path = nax_bf16_path,
                        .mode = nax_bf16_mode,
                        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_nt_bf16(",
                        .gen_fn = "qs_fus__nax_bf16_gemm_nt_bf16",
                        .dir_fn = "qs_direct__nax_bf16_gemm_nt_bf16",
                        .direct_tail =
                        \\struct QsDirectNaxBf16Binding {
                        \\    typedef ::qs_gen__nax_bf16_gemm_nt_bf16__metal::Binding::Tile Tile;
                        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
                        \\    typedef ::qs_hooks::Bf16DenseWeightLoader weight_t;
                        \\    typedef ::QsIdentityHook k_fold_t;
                        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
                        \\};
                        \\QS_KERNEL qs_direct__nax_bf16_gemm_nt_bf16(
                        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
                        \\    QS_BUF_IN(qs_bf16, qs__op_w_in, 1),
                        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 2),
                        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_nt_bf16__metal::Params, qs__params, 3)
                        \\    QS_METAL_MIN_ATTRS
                        \\) {
                        \\    ::qs_gen__nax_bf16_gemm_nt_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_in, qs__op_y_out };
                        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Binding>()) __attribute__((aligned(16)));
                        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
                        \\}
                        \\
                        ,
                        .mut_needle = "dT[i] = bfloat(cT[i]);",
                        .mut_replacement = "dT[i] = bfloat(cT[i] + 1.0f);",
                        .file_gen = "zo_nax_bf16_gen.metal",
                        .file_dir = "zo_nax_bf16_dir.metal",
                        .file_mut = "zo_nax_bf16_mut.metal",
                        .ll_gen = "zo_nax_bf16_gen_air.ll",
                        .ll_dir = "zo_nax_bf16_dir_air.ll",
                        .ll_mut = "zo_nax_bf16_mut_air.ll",
                    },
                    .{
                        .label = "metal4-air-nax-bf16-q4-g64",
                        .src_path = nax_bf16_q4_path,
                        .mode = nax_bf16_q4_mode,
                        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_q4_g64_bf16(",
                        .gen_fn = "qs_fus__nax_bf16_gemm_q4_g64_bf16",
                        .dir_fn = "qs_direct__nax_bf16_gemm_q4_g64_bf16",
                        .direct_tail =
                        \\struct QsDirectNaxBf16Q4Binding {
                        \\    typedef ::qs_gen__nax_bf16_gemm_q4_g64_bf16__metal::Binding::Tile Tile;
                        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
                        \\    typedef ::qs_hooks::MlxAffineQ4G64WeightLoader weight_t;
                        \\    typedef ::QsIdentityHook k_fold_t;
                        \\    typedef ::qs_hooks::NaxBf16StoreBf16 store_t;
                        \\};
                        \\QS_KERNEL qs_direct__nax_bf16_gemm_q4_g64_bf16(
                        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
                        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
                        \\    QS_BUF_IN(qs_bf16, qs__op_w_scales, 2),
                        \\    QS_BUF_IN(qs_bf16, qs__op_w_biases, 3),
                        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 4),
                        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_q4_g64_bf16__metal::Params, qs__params, 5)
                        \\    QS_METAL_MIN_ATTRS
                        \\) {
                        \\    ::qs_gen__nax_bf16_gemm_q4_g64_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_scales, qs__op_w_biases, qs__op_y_out };
                        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Q4Binding>()) __attribute__((aligned(16)));
                        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Q4Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
                        \\}
                        \\
                        ,
                        .mut_needle = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));",
                        .mut_replacement = "const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb) + 1.0f);",
                        .file_gen = "zo_nax_bf16_q4_gen.metal",
                        .file_dir = "zo_nax_bf16_q4_dir.metal",
                        .file_mut = "zo_nax_bf16_q4_mut.metal",
                        .ll_gen = "zo_nax_bf16_q4_gen_air.ll",
                        .ll_dir = "zo_nax_bf16_q4_dir_air.ll",
                        .ll_mut = "zo_nax_bf16_q4_mut_air.ll",
                    },
                    .{
                        .label = "metal4-air-nax-int8-hint4l-g16",
                        .src_path = nax_hint4l_path,
                        .mode = nax_hint4l_mode,
                        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemm_hint4l_g16_bf16(",
                        .gen_fn = "qs_fus__nax_int8_gemm_hint4l_g16_bf16",
                        .dir_fn = "qs_direct__nax_int8_gemm_hint4l_g16_bf16",
                        .direct_tail =
                        \\struct QsDirectNaxHint4lBinding {
                        \\    typedef ::qs_gen__nax_int8_gemm_hint4l_g16_bf16__metal::Binding::Tile Tile;
                        \\    typedef ::qs_hooks::Int8DenseActLoader act_t;
                        \\    typedef ::qs_hooks::Hint4lG16TgpWeightLoader weight_t;
                        \\    typedef ::qs_hooks::B256fScaleFold k_fold_t;
                        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
                        \\};
                        \\QS_KERNEL qs_direct__nax_int8_gemm_hint4l_g16_bf16(
                        \\    QS_BUF_IN(qs_i8, qs__op_x_q, 0),
                        \\    QS_BUF_IN(qs_u8, qs__op_w_packed, 1),
                        \\    QS_BUF_IN(qs_u64, qs__op_mscales, 2),
                        \\    QS_BUF_IN(float, qs__op_x_s, 3),
                        \\    QS_BUF_IN(float, qs__op_w_s, 4),
                        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 5),
                        \\    QS_PARAM(::qs_gen__nax_int8_gemm_hint4l_g16_bf16__metal::Params, p, 6)
                        \\    QS_METAL_MIN_ATTRS
                        \\) {
                        \\    ::qs_gen__nax_int8_gemm_hint4l_g16_bf16__metal::Bindings b;
                        \\    b.qs__op_x_q = qs__op_x_q;
                        \\    b.qs__op_w_packed = qs__op_w_packed;
                        \\    b.qs__op_mscales = qs__op_mscales;
                        \\    b.qs__op_x_s = qs__op_x_s;
                        \\    b.qs__op_w_s = qs__op_w_s;
                        \\    b.qs__op_y_out = qs__op_y_out;
                        \\    threadgroup qs_u8 qs__tg_smem[qs_cores::NaxMatmulCore::smem_bytes<QsDirectNaxHint4lBinding>()] __attribute__((aligned(16)));
                        \\    ::qs_cores::NaxMatmulCore::run<QsDirectNaxHint4lBinding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
                        \\}
                        \\
                        ,
                        .mut_needle = "return metal::fma(c_val, sxb[r] * swb[n], acc);",
                        .mut_replacement = "return metal::fma(c_val, sxb[r] * swb[n], acc) + 1.0f;",
                        .file_gen = "zo_nax_h4_gen.metal",
                        .file_dir = "zo_nax_h4_dir.metal",
                        .file_mut = "zo_nax_h4_mut.metal",
                        .ll_gen = "zo_nax_h4_gen_air.ll",
                        .ll_dir = "zo_nax_h4_dir_air.ll",
                        .ll_mut = "zo_nax_h4_mut_air.ll",
                    },
                    .{
                        .label = "metal4-air-nax-bf16-q4-g64-residual",
                        .src_path = nax_bf16_q4_res_path,
                        .mode = nax_bf16_q4_res_mode,
                        .k_marker = "QS_KERNEL qs_fus__nax_bf16_gemm_q4_g64_residual_bf16(",
                        .gen_fn = "qs_fus__nax_bf16_gemm_q4_g64_residual_bf16",
                        .dir_fn = "qs_direct__nax_bf16_gemm_q4_g64_residual_bf16",
                        .direct_tail =
                        \\struct QsDirectNaxBf16Q4ResidualBinding {
                        \\    typedef ::qs_gen__nax_bf16_gemm_q4_g64_residual_bf16__metal::Binding::Tile Tile;
                        \\    typedef ::qs_hooks::NaxBf16ActLoader act_t;
                        \\    typedef ::qs_hooks::MlxAffineQ4G64WeightLoader weight_t;
                        \\    typedef ::QsIdentityHook k_fold_t;
                        \\    typedef ::qs_hooks::NaxBf16ResidualAddStore store_t;
                        \\};
                        \\QS_KERNEL qs_direct__nax_bf16_gemm_q4_g64_residual_bf16(
                        \\    QS_BUF_IN(qs_bf16, qs__op_x_in, 0),
                        \\    QS_BUF_IN(qs_u32, qs__op_w_q, 1),
                        \\    QS_BUF_IN(qs_bf16, qs__op_w_scales, 2),
                        \\    QS_BUF_IN(qs_bf16, qs__op_w_biases, 3),
                        \\    QS_BUF_IN(qs_bf16, qs__op_residual, 4),
                        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 5),
                        \\    QS_PARAM(::qs_gen__nax_bf16_gemm_q4_g64_residual_bf16__metal::Params, qs__params, 6)
                        \\    QS_METAL_MIN_ATTRS
                        \\) {
                        \\    ::qs_gen__nax_bf16_gemm_q4_g64_residual_bf16__metal::Bindings qs__b = { qs__op_x_in, qs__op_w_q, qs__op_w_scales, qs__op_w_biases, qs__op_residual, qs__op_y_out };
                        \\    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::NaxBf16MatmulCore::template smem_bytes<QsDirectNaxBf16Q4ResidualBinding>()) __attribute__((aligned(16)));
                        \\    ::qs_cores::NaxBf16MatmulCore::template run<QsDirectNaxBf16Q4ResidualBinding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
                        \\}
                        \\
                        ,
                        .mut_needle = "dT[i] = bfloat(cT[i] + float(dT[i]));",
                        .mut_replacement = "dT[i] = bfloat(cT[i] + float(dT[i]) + 1.0f);",
                        .file_gen = "zo_nax_bf16_q4_res_gen.metal",
                        .file_dir = "zo_nax_bf16_q4_res_dir.metal",
                        .file_mut = "zo_nax_bf16_q4_res_mut.metal",
                        .ll_gen = "zo_nax_bf16_q4_res_gen_air.ll",
                        .ll_dir = "zo_nax_bf16_q4_res_dir_air.ll",
                        .ll_mut = "zo_nax_bf16_q4_res_mut_air.ll",
                    },
                    .{
                        .label = "metal4-air-nax-int8-q8-0",
                        .src_path = nax_q80_path,
                        .mode = nax_q80_mode,
                        .k_marker = "QS_KERNEL qs_fus__nax_int8_gemm_q8_0_bf16(",
                        .gen_fn = "qs_fus__nax_int8_gemm_q8_0_bf16",
                        .dir_fn = "qs_direct__nax_int8_gemm_q8_0_bf16",
                        .direct_tail =
                        \\struct QsDirectNaxQ80Binding {
                        \\    typedef ::qs_gen__nax_int8_gemm_q8_0_bf16__metal::Binding::Tile Tile;
                        \\    typedef ::qs_hooks::Int8DenseActLoader act_t;
                        \\    typedef ::qs_hooks::GgufQ80Int8TgpWeightLoader weight_t;
                        \\    typedef ::qs_hooks::GgufQ80InlineScaleFold k_fold_t;
                        \\    typedef ::qs_hooks::NaxStoreBf16 store_t;
                        \\};
                        \\QS_KERNEL qs_direct__nax_int8_gemm_q8_0_bf16(
                        \\    QS_BUF_IN(qs_i8, qs__op_x_q, 0),
                        \\    QS_BUF_IN(qs_i8, qs__op_w_packed, 1),
                        \\    QS_BUF_IN(float, qs__op_x_scale, 2),
                        \\    QS_BUF_OUT(qs_bf16, qs__op_y_out, 3),
                        \\    QS_PARAM(::qs_gen__nax_int8_gemm_q8_0_bf16__metal::Params, p, 4)
                        \\    QS_METAL_MIN_ATTRS
                        \\) {
                        \\    ::qs_gen__nax_int8_gemm_q8_0_bf16__metal::Bindings b;
                        \\    b.qs__op_x_q = qs__op_x_q;
                        \\    b.qs__op_w_packed = qs__op_w_packed;
                        \\    b.qs__op_x_scale = qs__op_x_scale;
                        \\    b.qs__op_y_out = qs__op_y_out;
                        \\    threadgroup qs_u8 qs__tg_smem[qs_cores::NaxMatmulCore::smem_bytes<QsDirectNaxQ80Binding>()] __attribute__((aligned(16)));
                        \\    ::qs_cores::NaxMatmulCore::run<QsDirectNaxQ80Binding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
                        \\}
                        \\
                        ,
                        .mut_needle = "return metal::fma(c_val, sxb[r] * swb[n], acc);",
                        .mut_replacement = "return metal::fma(c_val, sxb[r] * swb[n], acc) + 1.0f;",
                        .file_gen = "zo_nax_q80_gen.metal",
                        .file_dir = "zo_nax_q80_dir.metal",
                        .file_mut = "zo_nax_q80_mut.metal",
                        .ll_gen = "zo_nax_q80_gen_air.ll",
                        .ll_dir = "zo_nax_q80_dir_air.ll",
                        .ll_mut = "zo_nax_q80_mut_air.ll",
                    },
                };

                for (metal4_proofs) |proof| {
                    const src = try cwd.readFileAlloc(io, proof.src_path, allocator, .limited(4 * 1024 * 1024));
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
                    try compileMetalAir(allocator, io, metal_bin, "metal4.0", proof.mode, true, p_gen, ll_gen);
                    try compileMetalAir(allocator, io, metal_bin, "metal4.0", proof.mode, true, p_dir, ll_dir);
                    try compileMetalAir(allocator, io, metal_bin, "metal4.0", proof.mode, true, p_mut, ll_mut);

                    const ir_g = try cwd.readFileAlloc(io, ll_gen, allocator, .limited(8 * 1024 * 1024));
                    defer allocator.free(ir_g);
                    const ir_d = try cwd.readFileAlloc(io, ll_dir, allocator, .limited(8 * 1024 * 1024));
                    defer allocator.free(ir_d);
                    const ir_m = try cwd.readFileAlloc(io, ll_mut, allocator, .limited(8 * 1024 * 1024));
                    defer allocator.free(ir_m);
                    const ng = try extractNormalizedFnAndAttrsIr(allocator, ir_g, proof.gen_fn);
                    defer allocator.free(ng);
                    const nd = try extractNormalizedFnAndAttrsIr(allocator, ir_d, proof.dir_fn);
                    defer allocator.free(nd);
                    const nm = try extractNormalizedFnAndAttrsIr(allocator, ir_m, proof.gen_fn);
                    defer allocator.free(nm);
                    try checkPairAndMutant(proof.label, ng, nd, nm);
                }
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

test "zero-overhead: verifyPinnedMetalToolchain refuses 6-field and multi-line verify stdout" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Direct parser checks: valid 6 fields pass; 5 fields, 7 fields, empty field 0, and multi-line fail.
    try std.testing.expectEqualStrings(
        "/usr/bin/true",
        try parseMetalVerifyStdout("/usr/bin/true\t/usr/bin/true\t32023.921\t32023.921.5\t/tmp/metal\t/dev/dir\n"),
    );
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        parseMetalVerifyStdout("/usr/bin/true\t/usr/bin/true\t32023.921\t32023.921.5\t/tmp/metal\n"),
    );
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        parseMetalVerifyStdout("/usr/bin/true\t/usr/bin/true\t32023.921\t32023.921.5\t/tmp/metal\t/dev/dir\tEXTRA\n"),
    );
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        parseMetalVerifyStdout("\t/usr/bin/true\t32023.921\t32023.921.5\t/tmp/metal\t/dev/dir\n"),
    );
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        parseMetalVerifyStdout("/usr/bin/true\t/usr/bin/true\t32023.921\t32023.921.5\t/tmp/metal\t/dev/dir\nsecond-line\n"),
    );
    try std.testing.expectError(
        error.MalformedMetalVerifyOutput,
        parseMetalVerifyStdout("/usr/bin/true\t/usr/bin/true\t32023.921\t32023.921.5\t/tmp/metal\t/dev/dir\r\nsecond-line\r\n"),
    );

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
        .ok => |p| {
            defer a.free(p);
            try std.testing.expectEqualStrings("/usr/bin/true", p);
        },
        .absent => |info| {
            a.free(info.stderr);
            return error.TestUnexpectedResult;
        },
    }
}
