// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-llm` — Portable `.qk.hpp` `qs.llm` kernel group (single-owner source and ABI).

const std = @import("std");
const common_header = @import("quickgroup_common_header");

pub const CORE_SOURCE: []const u8 = @embedFile("kernels/qs_llm_core.qk.hpp");

fn assembleStaticMsl(comptime header_src: []const u8, comptime kernel_src: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        const marker = "#include \"qs_kernel.h\"";
        if (std.mem.indexOf(u8, kernel_src, marker)) |idx| {
            return kernel_src[0..idx] ++ header_src ++ "\n" ++ kernel_src[idx + marker.len ..];
        }
        return header_src ++ "\n" ++ kernel_src;
    }
}

/// Static compile-time assembled MSL translation unit for `PipelineCache.getOrCompileBundle`.
pub const CORE_MSL: []const u8 = assembleStaticMsl(common_header.QS_KERNEL_HEADER, CORE_SOURCE);

pub const CORE_ENTRIES = [_][:0]const u8{
    "qs_llm_greedy_argmax_bf16",
    "qs_llm_greedy_argmax_f32",
    "qs_llm_gdn_step_bf16",
    "qs_llm_combine_bf16",
};

// ── Single-source ABI param structs matching `qs_llm_core.qk.hpp` (zero defaults) ──

pub const ArgmaxParams = extern struct {
    B: u32,
    V: u32,
};

pub const GdnStepParams = extern struct {
    B: u32,
    H: u32,
    DK: u32,
    DV: u32,
};

pub const CombineParams = extern struct {
    tokens: u32,
    routes: u32,
    width: u32,
};

comptime {
    if (@sizeOf(ArgmaxParams) != 8) @compileError("ArgmaxParams ABI size mismatch");
    if (@offsetOf(ArgmaxParams, "B") != 0) @compileError("ArgmaxParams.B offset mismatch");
    if (@offsetOf(ArgmaxParams, "V") != 4) @compileError("ArgmaxParams.V offset mismatch");

    if (@sizeOf(GdnStepParams) != 16) @compileError("GdnStepParams ABI size mismatch");
    if (@offsetOf(GdnStepParams, "B") != 0) @compileError("GdnStepParams.B offset mismatch");
    if (@offsetOf(GdnStepParams, "H") != 4) @compileError("GdnStepParams.H offset mismatch");
    if (@offsetOf(GdnStepParams, "DK") != 8) @compileError("GdnStepParams.DK offset mismatch");
    if (@offsetOf(GdnStepParams, "DV") != 12) @compileError("GdnStepParams.DV offset mismatch");

    if (@sizeOf(CombineParams) != 12) @compileError("CombineParams ABI size mismatch");
    if (@offsetOf(CombineParams, "tokens") != 0) @compileError("CombineParams.tokens offset mismatch");
    if (@offsetOf(CombineParams, "routes") != 4) @compileError("CombineParams.routes offset mismatch");
    if (@offsetOf(CombineParams, "width") != 8) @compileError("CombineParams.width offset mismatch");
}
