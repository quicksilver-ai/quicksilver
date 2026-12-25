// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for `quickgroup-formats` (#519 D1).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;

/// Minimal ABI parameter block for `qs_fmt_decode_fp8_e5m2_bf16` (zero dead fields).
pub const Fp8E5M2DecodeParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    num_elems: u32,
    group_size: u32,
};

/// Minimal ABI parameter block for GGUF Q4_0 / Q8_0 / Q4_K decode kernels (zero dead fields).
pub const GgufDecodeParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    num_elems: u32,
};

/// Minimal ABI parameter block for `qs_fmt_quant_q8_1_f32` (zero dead fields).
pub const Q8_1F32QuantParams = extern struct {
    pub const qs_kernel_abi: kernel_abi.ParamsTag = .generated;

    num_elems: u32,
};

pub const PARAMS_TYPES = .{
    Fp8E5M2DecodeParams,
    GgufDecodeParams,
    Q8_1F32QuantParams,
};

pub const HEADER_PATH: []const u8 = "packages/groups/formats/kernels/qs_formats_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_formats_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/groups/formats/qs_formats_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_FORMATS_ABI_H\n#define QS_FORMATS_ABI_H\n\n" ++
    kernel_abi.portableStructNamed(Fp8E5M2DecodeParams, "QsFp8E5M2DecodeParams") ++ "\n" ++
    kernel_abi.portableStructNamed(GgufDecodeParams, "QsGgufDecodeParams") ++ "\n" ++
    kernel_abi.portableStructNamed(Q8_1F32QuantParams, "QsQ8_1F32QuantParams") ++
    "\n#endif\n";
