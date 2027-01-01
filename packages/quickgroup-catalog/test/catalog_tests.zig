// SPDX-License-Identifier: Apache-2.0
//! Unit tests for `packages/quickgroup-catalog/` (`metal_units`, `precompiled_catalog`, `aot_hook`).
//! Moved from `src/tests.zig` in #1644 PR 12 with test names preserved verbatim.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(qs.Error, qs.backend.ReplayCmd, qs.backend.ReplayBind, qs.backend.ReplayPatchTensor);

test "metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs" {
    const mu = catalog.metal_units;
    const pc = catalog.precompiled_catalog;

    // Every unit must have a unique non-empty name, non-empty bytes, and non-empty modes.
    try std.testing.expect(mu.units.len >= 14);
    for (mu.units, 0..) |u, i| {
        try std.testing.expect(u.name.len > 0);
        try std.testing.expect(u.source.len > 0);
        try std.testing.expect(u.modes.len > 0);
        for (mu.units[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, u.name, other.name));
        }
    }

    // B-T8: compileOptions is the single owner of AOT/JIT math flags and macros across all 3 modes (no relaxed).
    const opt_prec = mu.compileOptions(.precise, .metal3_2);
    try std.testing.expectEqualStrings("-std=metal3.2", opt_prec.std_flag);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", opt_prec.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", opt_prec.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.safe, opt_prec.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.precise, opt_prec.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_REQUIRE_PRECISE, opt_prec.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00030002), opt_prec.lang_ver);
    try std.testing.expectEqual(@as(usize, 1), opt_prec.macros.len);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", opt_prec.macros[0]);

    const opt_mlx = mu.compileOptions(.mlx_safe, .metal3_2);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", opt_mlx.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", opt_mlx.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.safe, opt_mlx.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.fast, opt_mlx.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_REQUIRE_PRECISE | mu.MACRO_FP_CONTRACT_ON, opt_mlx.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00030002), opt_mlx.lang_ver);
    try std.testing.expectEqual(@as(usize, 2), opt_mlx.macros.len);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", opt_mlx.macros[0]);
    try std.testing.expectEqualStrings("-DQS_FP_CONTRACT_ON=1", opt_mlx.macros[1]);

    const opt_stock = mu.compileOptions(.mlx_stock, .metal3_2);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", opt_stock.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", opt_stock.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.safe, opt_stock.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.precise, opt_stock.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_REQUIRE_PRECISE | mu.MACRO_FP_CONTRACT_ON, opt_stock.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00030002), opt_stock.lang_ver);
    try std.testing.expectEqual(@as(usize, 2), opt_stock.macros.len);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", opt_stock.macros[0]);
    try std.testing.expectEqualStrings("-DQS_FP_CONTRACT_ON=1", opt_stock.macros[1]);

    const opt_fast = mu.compileOptions(.fast, .metal4_0);
    try std.testing.expectEqualStrings("-std=metal4.0", opt_fast.std_flag);
    try std.testing.expectEqualStrings("-fmetal-math-mode=fast", opt_fast.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", opt_fast.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.fast, opt_fast.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.fast, opt_fast.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_FAST_MATH, opt_fast.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00040000), opt_fast.lang_ver);
    try std.testing.expectEqual(@as(usize, 1), opt_fast.macros.len);
    try std.testing.expectEqualStrings("-DQS_FAST_MATH=1", opt_fast.macros[0]);

    // #520 MM-3: committed `packages/groups/common/math-mode-args.tsv` matches `math_mode.spec` byte-for-byte.
    {
        const a = std.testing.allocator;
        const io = std.testing.io;
        const on_disk = try std.Io.Dir.cwd().readFileAlloc(io, "packages/groups/common/math-mode-args.tsv", a, .limited(64 * 1024));
        defer a.free(on_disk);

        var expected: std.ArrayListUnmanaged(u8) = .empty;
        defer expected.deinit(a);
        try expected.appendSlice(
            a,
            "# Single-owner compiler flags derived from src/backend/math_mode.zig (#520 MM-3).\n" ++
                "# Verified byte-for-byte against math_mode.spec(mode, target).cli_flags by qs-test.\n",
        );
        const rows = [_]struct { target: qs.math_mode.Target, mode: qs.MathMode }{
            .{ .target = .metal_cli, .mode = .fast },
            .{ .target = .metal_cli, .mode = .precise },
            .{ .target = .metal_cli, .mode = .mlx_safe },
            .{ .target = .metal_cli, .mode = .mlx_stock },
            .{ .target = .nvrtc, .mode = .fast },
            .{ .target = .nvrtc, .mode = .precise },
            .{ .target = .zig_nvptx, .mode = .fast },
            .{ .target = .zig_nvptx, .mode = .precise },
        };
        for (rows) |r| {
            const sp = try qs.math_mode.spec(r.mode, r.target);
            try expected.appendSlice(a, @tagName(r.target));
            try expected.append(a, '\t');
            try expected.appendSlice(a, r.mode.name());
            try expected.append(a, '\t');
            for (sp.cli_flags, 0..) |fl, i| {
                if (i > 0) try expected.append(a, ' ');
                try expected.appendSlice(a, fl);
            }
            try expected.append(a, '\n');
        }
        try std.testing.expectEqualStrings(expected.items, on_disk);
    }

    // Runtime kernel-group bundle bytes match the table byte-for-byte (KGDAG llm core/transcendental, argmax_partials, fusion standalone).
    const kg_fusion_standalone = @import("quickgroup_fusion_standalone_msl");
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_moe_group_dedup).source, kg_fusion_standalone.MOE_GROUP_DEDUP_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_head_pick).source, kg_fusion_standalone.HEAD_PICK_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_rdna_decode_ops).source, kg_fusion_standalone.RDNA_DECODE_OPS_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_rdna_qwen4_aux).source, kg_fusion_standalone.RDNA_QWEN4_AUX_MSL);

    // MathMode is the single owner type from `src/backend/math_mode.zig` (zero copies).
    comptime {
        if (mu.MathMode != qs.types.MathMode) @compileError("metal_units.MathMode must be identical to types.MathMode");
        if (mu.MathMode != qs.math_mode.MathMode) @compileError("metal_units.MathMode must be identical to math_mode.MathMode");
    }

    // Single-owner table entry counts hold regardless of -Dprecompile-metal (#723 + #851).
    // Derive the expected static precompiled count from `mu.units` and `mu.UnitId` rather than
    // a hand-counted literal that goes stale whenever a new unit lands in `metal_units.zig`.
    const kg_fusion_msl = @import("quickgroup_fusion_msl");
    const precompiled_metallibs = @import("precompiled_metallibs");
    try std.testing.expectEqual(std.enums.values(mu.UnitId).len, mu.static_units.len);
    for (std.enums.values(mu.UnitId)) |id| {
        try std.testing.expectEqual(id, mu.get(id).id.?);
    }
    var observed_static_precompiled: usize = 0;
    for (mu.units) |u| {
        if (!u.is_generated and u.aot == .precompiled) {
            try std.testing.expect(u.modes.len > 0);
            for (u.modes) |m| try std.testing.expect(mu.expectsPrecompiled(u.source, m));
            observed_static_precompiled += u.modes.len;
        }
    }
    try std.testing.expect(observed_static_precompiled > 0);
    try std.testing.expectEqual(observed_static_precompiled, mu.expectedStaticPrecompiledEntryCount());
    try std.testing.expect(mu.generated_fusion_unit_count > 0);
    try std.testing.expectEqual(kg_fusion_msl.units.len, mu.generated_fusion_unit_count);
    try std.testing.expectEqual(
        mu.expectedStaticPrecompiledEntryCount() + mu.expectedGeneratedPrecompiledEntryCount(),
        mu.expectedPrecompiledEntryCount(),
    );

    // Every generated fusion unit emitted by qs-fusion-gen must be in the single `metal_units.units`
    // table with matching source bytes and declared math modes (#851).
    for (kg_fusion_msl.units) |fu| {
        var found = false;
        for (mu.units) |u| {
            if (u.is_generated and std.mem.eql(u8, u.name, fu.name)) {
                found = true;
                try std.testing.expectEqualStrings(fu.source, u.source);
                for (fu.modes) |fm| {
                    try std.testing.expect(mu.expectsPrecompiled(fu.source, mu.fusionMathMode(fm)));
                }
                break;
            }
        }
        if (!found) {
            std.debug.print("generated fusion unit '{s}' missing from metal_units.units\n", .{fu.name});
            return error.MissingGeneratedMetalUnit;
        }
    }

    // When precompilation is active (macOS default build), every static AND generated fusion
    // `(unit, mode)` entry must exist in `precompiled_metallibs` with valid MTLB bytes.
    if (precompiled_metallibs.precompile_enabled) {
        try std.testing.expectEqual(mu.expectedPrecompiledEntryCount(), precompiled_metallibs.entries.len);
        for (mu.units) |u| {
            if (u.aot != .precompiled) continue;
            const expected_sha = mu.sourceSha256(u.source);
            const expected_lv = u.metal_std.langVer();
            for (u.modes) |mode| {
                var matched_entry: ?precompiled_metallibs.Entry = null;
                for (precompiled_metallibs.entries) |e| {
                    if (e.math_mode == @backingInt(mode) and
                        e.lang_ver == expected_lv and
                        std.mem.eql(u8, &e.source_sha256, &expected_sha))
                    {
                        matched_entry = e;
                        break;
                    }
                }
                const entry = matched_entry orelse {
                    std.debug.print("missing precompiled metallib for unit '{s}' mode={s}\n", .{ u.name, mode.name() });
                    return error.MissingPrecompiledMetallib;
                };
                try std.testing.expect(std.mem.startsWith(u8, entry.metallib, "MTLB"));
            }
        }
    }

    // expectsPrecompiled recognizes static .rodata slices for declared modes and rejects undeclared modes / inline MSL.
    try std.testing.expect(mu.expectsPrecompiled(mu.getFusion("qs_fus__elem_gather_mm_bf16").source, .mlx_safe));
    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__elem_gather_mm_bf16").source, .precise));
    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__elem_gather_mm_bf16").source, .fast));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_copy).source, .precise));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_layout).source, .precise));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_matmul_mlx).source, .mlx_safe));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_sdpa).source, .mlx_safe));
    try std.testing.expect(mu.expectsPrecompiled(mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax").source, .mlx_safe));
    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax").source, .fast));

    // Single-owner math_mode.MathMode is shared directly by metal_units and runtime (no bridge needed).
    comptime std.debug.assert(mu.MathMode == qs.MathMode);
    for (std.enums.values(mu.UnitId)) |id| {
        try std.testing.expectEqual(mu.get(id).modes[0], mu.primaryMode(id));
    }
    try std.testing.expect(mu.elemUnitFor("qs_nonexistent_elem_kernel") == null);
    try std.testing.expect(mu.expectsPrecompiled(mu.getFusion("qs_fus__llm_fused_gate_up_bf16").source, .mlx_safe));

    // PR 0b (#922): every migrated Metal unit inlines qs_kernel.h with no unexpanded include marker,
    // and elemUnitFor resolves every quickgroup-elem entry to its single-owner Unit.
    for ([_]mu.UnitId{
        .kg_ops_copy,
        .kg_ops_layout,
        .kg_ops_matmul_mlx,
        .kg_ops_sdpa,
        .qs_mlx_nax_splitk_accum,
    }) |uid| {
        const src = mu.get(uid).source;
        try std.testing.expect(std.mem.indexOf(u8, src, "QS_KERNEL_H") != null);
        try std.testing.expect(std.mem.indexOf(u8, src, "#include \"qs_kernel.h\"") == null);
    }
    try std.testing.expectEqual(mu.MathMode.mlx_safe, mu.elemUnitFor("qs_fus__elem_gather_mm_bf16").?.modes[0]);
    try std.testing.expectEqual(mu.MathMode.mlx_safe, mu.elemUnitFor("qs_fus__elem_gather_qmm_affine_bf16").?.modes[0]);
    try std.testing.expect(mu.elemUnitFor("qs_nonexistent_elem_entry") == null);

    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__llm_fused_gate_up_bf16").source, .precise));
    // #520 MM-2b: Sites 1, 2, 4, 5, 6 dropped `.fast` AOT variants (compile primaryMode + `.mlx_stock` only).
    {
        const fu = mu.getFusion("qs_fus__ops_bf16_gemm_nt");
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .precise));
        try std.testing.expect(!mu.expectsPrecompiled(fu.source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .mlx_stock));
    }
    {
        const fu = mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax");
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .mlx_safe));
        try std.testing.expect(!mu.expectsPrecompiled(fu.source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .mlx_stock));
    }
    inline for (.{
        .qs_mlx_nax_qmm,
        .qs_mlx_nax_gemm_thin,
        .qs_mlx_nax_gemm_splitk,
        .qs_mlx_nax_gemm_fused,
        .qs_mlx_nax_splitk_accum,
    }) |uid| {
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, mu.primaryMode(uid)));
        try std.testing.expect(!mu.expectsPrecompiled(mu.get(uid).source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .mlx_stock));
    }
    // Site 7 (`qs_mlx_nax_sdpa`) retains `.fast` AOT variant per #520 D5 exception.
    inline for (.{.qs_mlx_nax_sdpa}) |uid| {
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .mlx_stock));
    }
    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__llm_greedy_argmax_bf16").source, .mlx_stock));
    try std.testing.expect(!mu.expectsPrecompiled("kernel void inline_only() {}", .precise));

    // T5 (exact lang_ver matching, no 0/<= wildcard), positive loud-miss telemetry, and B-T7 dynamic registry growth.
    // (C/Zig parity for QS_MTL_MATH_MODE_*, QS_MTL_FP_FUNCTIONS_*, and QS_MACRO_* is pinned at comptime in src/backend/metal.zig.)
    if (comptime @import("builtin").os.tag == .macos) {
        const mc = qs.backend.metal.c;

        // Exact lang_ver matching: 0 wildcard is deleted and entry < runtime does NOT match.
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0, 0x00030002 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0, 0x00040000 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0, 0 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00030002, 0x00040000 }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00030002, 0x00030002 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040000, 0x00030002 }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040000, 0x00040000 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040000, 0x00040001 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040001, 0x00040000 }));

        // Registering lang_ver == 0 fails closed.
        const zero_lv_lib = "MTLBzero";
        const zero_sha: [32]u8 = @splat(0xCC);
        try std.testing.expectEqual(@as(c_int, -1), mc.C.call(.qs_library_register_precompiled, .{ &zero_sha, 0, 1, zero_lv_lib.ptr, zero_lv_lib.len }));

        // Positive loud-miss test: a cataloged precompiled (source, mode) with hit=false increments
        // missCount() by exactly 1; hit=true, uncataloged source, or undeclared mode must not fire.
        const before_misses = pc.missCount();
        try std.testing.expect(!pc.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .precise, true, "qs_hit", false));
        try std.testing.expect(!pc.checkPrecompiledHitOrMissForTest(true, "kernel void inline_only() {}", .precise, false, "qs_inline", false));
        try std.testing.expect(!pc.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .fast, false, "qs_undeclared_mode", false));
        try std.testing.expectEqual(before_misses, pc.missCount());
        try std.testing.expect(pc.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .precise, false, "qs_miss_positive", false));
        try std.testing.expectEqual(before_misses + 1, pc.missCount());

        // B-T7 (X05): dynamic registry grows cleanly beyond the old 128-entry cap.
        // Note: dummy entries remain in the process-wide registry (no subsequent test in this binary counts entries).
        const dummy_lib = "MTLBdummy";
        var i: u32 = 0;
        while (i < 140) : (i += 1) {
            var sha: [32]u8 = @splat(0xEE);
            std.mem.writeInt(u32, sha[0..4], i, .little);
            const rc = mc.C.call(.qs_library_register_precompiled, .{ &sha, 0x00030002, 1, dummy_lib.ptr, dummy_lib.len });
            try std.testing.expectEqual(@as(c_int, 0), rc);
        }
        try std.testing.expect(mc.C.call(.qs_library_precompiled_count, .{}) >= 140);
    }
}

test "metal_units D1a (#1644): no metal3_2 catalog unit contains a __METAL_VERSION__ guard above 320, and planted guards fail red" {
    const mu = catalog.metal_units;
    var checked: usize = 0;
    for (mu.units) |u| {
        if (u.metal_std != .metal3_2) continue;
        checked += 1;
        if (mu.hasMetalVersionGuardAbove320(u.source)) {
            std.debug.print("D1a failure: metal3_2 unit '{s}' has __METAL_VERSION__ guard > 320\n", .{u.name});
            return error.TestUnexpectedResult;
        }
    }
    try std.testing.expect(checked > 0);

    // Safe guards (identical for 320 and 400+) pass.
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__)\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 320)\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ >= 310\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if 320 <= __METAL_VERSION__\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("// #if __METAL_VERSION__ >= 400\n"));

    // Red-first negative tests: guards that branch differently between 3.2 (320) and 4.x (400+) fail.
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ >= 400\n#endif\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)\n#endif\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#elif __METAL_VERSION__ > 320\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ == 320\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ < 400\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if 400 <= __METAL_VERSION__\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__) && \\\n    (__METAL_VERSION__ >= 400)\n"));
}

test "precompiled_catalog (#1644): compileUnit routes through PipelineCache and expectedRegisteredCountForApiVersion is monotonic" {
    const pc = catalog.precompiled_catalog;
    const mu = catalog.metal_units;
    const hal = qs.backend;

    // #1644 PR 12 Condition 1: quicksilver and quickgroup_catalog share one exact aot_hook module instance.
    comptime std.debug.assert(qs.aot_hook.Impl == catalog.aot_hook);

    const Spy = struct {
        var compile_calls: usize = 0;
        var dummy_pso: u8 = 0;

        fn devInit(_: hal.BackendConfig, _: *hal.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x1000);
        }
        fn noop1(_: *anyopaque) void {}
        fn noop2(_: *anyopaque, _: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x2000);
        }
        fn bufAlloc(_: *anyopaque, _: usize, _: qs.MemoryDomain) qs.Error!hal.RawBuffer {
            return qs.Error.UnsupportedOperation;
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufRetain(_: *anyopaque) ?*anyopaque {
            return null;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!hal.CompiledKernel {
            compile_calls += 1;
            return .{ .raw = @ptrCast(&dummy_pso), .max_threads_per_block = 256, .warp_size = 32, .static_tg_memory_bytes = 0 };
        }
        fn regA(_: *anyopaque, _: []const u8, _: []const qs.PrecompiledEntry) qs.Error!void {}
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x3000);
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrFromInt(0x4000);
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdEnc(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x5000);
        }
        fn setBuf(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn setBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn setShm(_: *anyopaque, _: usize, _: u32) void {}
        fn launch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn addHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {}
        fn commit(_: *anyopaque) qs.Error!void {}
        fn wait(_: *anyopaque, _: u64) qs.Error!hal.Timing {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }

        const vt: hal.VTable = .{
            .kind = .metal,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = noop1,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRetain,
            .bufferRelease = noop1,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = compile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = regA,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = evCreate,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdEv,
            .cmdSignalEvent = cmdEv,
            .cmdBeginCompute = cmdEnc,
            .cmdBeginComputeConcurrent = null,
            ._raw_enc_vt = (&RawEncVt{
                .encSetKernel = noop2,
                .encSetBuffer = setBuf,
                .encSetBuffers = null,
                .encReplayBatch = null,
                .encSetBytes = setBytes,
                .encSetSharedMem = setShm,
                .encBarrier = noop1,
                .encLaunchBlocks = launch,
                .encLaunchThreads = launch,
                .encEnd = noop1,
            }).erase(),
            .cmdAddCompletedHandler = addHandler,
            .cmdCommitAsync = commit,
            .cmdWait = wait,
            .cmdCommitAndWait = wait,
            .cmdRelease = noop1,
            .lastError = lastErr,
        };
    };

    const copy_src = mu.get(.kg_ops_copy).source;
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    const env_snap = try qs.config.snapshot();
    const dev: qs.Device = .{
        .vt = &Spy.vt,
        .raw = @ptrFromInt(0x1000),
        .info = .{ .backend = .metal, .api_version = 0x00040001 },
        .env = env_snap,
    };

    // First call compiles once; second call hits PipelineCache fast path without re-calling backend.
    Spy.compile_calls = 0;
    const p1 = try pc.compileUnit(&cache, dev, .msl, copy_src, "qs_embed_take_bf16", .precise);
    const p2 = try pc.compileUnit(&cache, dev, .msl, copy_src, "qs_embed_take_bf16", .precise);
    try std.testing.expectEqual(@as(usize, 1), Spy.compile_calls);
    try std.testing.expectEqual(p1.raw, p2.raw);

    // Monotonic registration counts across Metal 3.2 and Metal 4.1.
    const cnt_32 = pc.expectedRegisteredCountForApiVersion(0x00030002);
    const cnt_41 = pc.expectedRegisteredCountForApiVersion(0x00040001);
    try std.testing.expect(cnt_32 <= cnt_41);
    try std.testing.expectEqual(@as(usize, 0), pc.expectedRegisteredCountForApiVersion(0));

    // Condition (2) (#1644): ensureRegisteredVTable is a strict no-op for non-Metal and mock vtables.
    const NoopProbe = struct {
        var reg_calls: usize = 0;
        var last_lang_ver: u32 = 0;
        fn reg(_: *anyopaque, _: []const u8, entries: []const qs.PrecompiledEntry) qs.Error!void {
            reg_calls += 1;
            if (entries.len > 0) last_lang_ver = entries[0].lang_ver;
        }
    };
    var cuda_vt = Spy.vt;
    cuda_vt.kind = .cuda;
    cuda_vt.kernelRegisterPrecompiled = NoopProbe.reg;
    var null_reg_vt = Spy.vt;
    null_reg_vt.kernelRegisterPrecompiled = null;
    var zero_api_vt = Spy.vt;
    zero_api_vt.kernelRegisterPrecompiled = NoopProbe.reg;

    NoopProbe.reg_calls = 0;
    try pc.ensureRegisteredVTable(&cuda_vt, @ptrFromInt(0x1000), 0x00040001);
    try pc.ensureRegisteredVTable(&null_reg_vt, @ptrFromInt(0x1000), 0x00040001);
    try pc.ensureRegisteredVTable(&zero_api_vt, @ptrFromInt(0x1000), 0);
    try std.testing.expectEqual(@as(usize, 0), NoopProbe.reg_calls);

    // Point (a) (#1644): host effectiveMetalLangVer shares one latched value with metal.zig compiles.
    const prev_lv = hal.swapMetalLangVerForTest(0x00030002);
    defer _ = hal.swapMetalLangVerForTest(prev_lv);
    try std.testing.expectEqual(@as(u32, 0x00030002), hal.effectiveMetalLangVer(0x00040001));
    try std.testing.expectEqual(@as(u32, 0), hal.effectiveMetalLangVer(0));
    _ = hal.swapMetalLangVerForTest(0);
    try std.testing.expectEqual(@as(u32, 0x00040001), hal.effectiveMetalLangVer(0x00040001));

    // D3 (#1644): staticUnitSha256 matches build-time digest for static units and returns null for heap copies;
    // SourceShaHint matches exact (ptr, len) across shared catalog.aot_hook -> qs.aot_hook and ignores heap copies.
    const copy_sha_expected = mu.sourceSha256(copy_src);
    const copy_dup = try std.testing.allocator.dupe(u8, copy_src);
    defer std.testing.allocator.free(copy_dup);
    if (comptime pc.precompile_enabled) {
        var sha_checked: usize = 0;
        for (mu.units) |u| {
            const hint = pc.staticUnitSha256(u.source) orelse continue;
            const actual = mu.sourceSha256(u.source);
            try std.testing.expectEqualSlices(u8, &actual, hint);
            sha_checked += 1;
        }
        try std.testing.expect(sha_checked > 0);
        const static_sha = pc.staticUnitSha256(copy_src) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u8, &copy_sha_expected, static_sha);
    }
    try std.testing.expect(pc.staticUnitSha256(copy_dup) == null);
    const prev_hint = catalog.aot_hook.pushSourceShaHint(copy_src, copy_sha_expected);
    defer catalog.aot_hook.popSourceShaHint(prev_hint);
    try std.testing.expectEqualSlices(u8, &copy_sha_expected, qs.aot_hook.matchSourceShaHint(copy_src).?);
    try std.testing.expect(qs.aot_hook.matchSourceShaHint(copy_dup) == null);
}

test "metal_units declared subset: getDeclared/findDeclared enforce owner manifests and track dispatches" {
    const mu = catalog.metal_units;
    const ops_kernels = mu.ops_kernels;
    const mlx_nax_qmm_kernels = mu.mlx_nax_qmm_kernels;
    const llm_linear_kernels = mu.llm_linear_kernels;
    const ext_llm_kernels = mu.ext_llm_kernels;
    const kv_kernels = mu.kv_kernels;
    const compiled_kernels = mu.compiled_kernels;

    try std.testing.expectEqual(@as(usize, 59), ops_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 2), mlx_nax_qmm_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 13), llm_linear_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 13), ext_llm_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 4), kv_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 13), compiled_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 91), mu.CORE_RUNTIME_DECLARED_KERNELS.len);
    try std.testing.expect(compiled_kernels.isDeclared("qs_fus__mlx_b2_swiglu_vv_bf16"));
    try std.testing.expect(compiled_kernels.isDeclared("qs_fus__mlx_q4_swiglu_nax_bf16"));
    try std.testing.expect(!compiled_kernels.isDeclared("qs_fus__mlx_u1_celu1_v_f32"));
    try std.testing.expect(!compiled_kernels.isDeclared("qs_fus__mlx_q4_swiglu_nax_f16"));

    // Declared kernel lookup succeeds and undeclared kernel name is rejected by findDeclared.
    const u_ops = mu.findDeclared(&ops_kernels.OPS_MATMUL, "qs_fus__ops_bf16_gemm_nt") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("qs_fus__ops_bf16_gemm_nt", u_ops.fn_name.?);
    try std.testing.expectEqual(@as(?mu.Unit, null), mu.findDeclared(&ops_kernels.OPS_MATMUL, "qs_fus__nax_bf16_gemm_nt_nax"));
    const u_gelu = mu.findDeclared(&ops_kernels.OPS_GELU, "qs_fus__mlx_u1_gelu_v_bf16") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("qs_fus__mlx_u1_gelu_v_bf16", u_gelu.fn_name.?);

    const u_nax = mu.getDeclared(&ops_kernels.NAX_OPS, "qs_fus__nax_bf16_gemm_nt_nax");
    try std.testing.expectEqualStrings("qs_fus__nax_bf16_gemm_nt_nax", u_nax.fn_name.?);

    const summary = mu.declaredDispatchSummary();
    try std.testing.expectEqual(@as(usize, 91), summary.declared_core);
    try std.testing.expect(summary.dispatched_core >= 2);
}

test "precompiled_catalog (#1697): checkJitLogForTest counts ring-buffer overflow as miss without panicking" {
    const MockLog = struct {
        const CAP: usize = 4;
        const State = struct {
            total: u64 = 0,
            names: [CAP][]const u8 = @splat(""),
            fn record(self: *@This(), name: []const u8) void {
                self.names[@intCast(self.total % CAP)] = name;
                self.total += 1;
            }
        };

        fn entry(dev_raw: *anyopaque, index: u64, out_total: *u64, out_name: []u8) []const u8 {
            const st: *State = @ptrCast(@alignCast(dev_raw));
            out_total.* = st.total;
            if (out_name.len == 0) return "";
            if (index < st.total and (st.total - index) <= CAP) {
                const src = st.names[@intCast(index % CAP)];
                const n = @min(src.len, out_name.len);
                @memcpy(out_name[0..n], src[0..n]);
                return out_name[0..n];
            }
            return "";
        }

        const vtable: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = undefined,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = undefined,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = entry,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            ._raw_enc_vt = qs.backend.stubVTable(.metal)._raw_enc_vt,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    var st: MockLog.State = .{};
    const dev: qs.Device = .{
        .vt = &MockLog.vtable,
        .raw = @ptrCast(&st),
        .info = std.mem.zeroes(qs.DeviceInfo),
        .env = try qs.config.snapshot(),
    };

    st.record("earlier_kernel");
    const mark = dev.markRuntimeCompiles();
    st.record("bg_unrelated_1");
    st.record("target_k");
    st.record("bg_unrelated_2");
    st.record("bg_overflow_3");
    st.record("bg_overflow_4");

    // The catalog counts a compile that it cannot check as a miss. It is not certain, so a debug build does not panic.
    const cat = catalog.precompiled_catalog;
    const source = catalog.metal_units.get(.kg_ops_copy).source;
    const before = cat.missCount();
    try std.testing.expect(cat.checkJitLogForTest(dev, mark, source, .precise, "target_k", true));
    try std.testing.expectEqual(before + 1, cat.missCount());
    try std.testing.expect(!cat.checkJitLogForTest(dev, dev.markRuntimeCompiles(), source, .precise, "target_k", true));
    try std.testing.expectEqual(before + 1, cat.missCount());
}
