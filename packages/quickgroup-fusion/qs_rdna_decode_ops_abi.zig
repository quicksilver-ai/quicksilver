// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for standalone `.qk.hpp` Qwen4 RDNA Form A decode kernels
//! in `quickgroup-fusion` (`qs_fusion_rdna_decode_ops.qk.hpp`, #519 D1, #207).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const GdnNormGateQ8Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    v_heads: u32,
    out_row_stride_elems: u32,
    out_offset_elems: u32,
    z_row_stride_elems: u32,
    out_q8_row_stride_bytes: u32,
    eps: f32,
    _pad: u32,
};

pub const PleConvAddParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    channels: u32,
    write_checkpoints: u32,
    _pad: u32,
};

pub const HcCombNormQ8Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    dim: u32,
    inject_stride_elems: u32,
    shexp_gate_stride_elems: u32,
    has_shexp: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};

pub const PARAMS_TYPES = .{
    GdnNormGateQ8Params,
    PleConvAddParams,
    HcCombNormQ8Params,
};

pub const HEADER_PATH: []const u8 = "packages/quickgroup-fusion/kernels/qs_rdna_decode_ops_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_rdna_decode_ops_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/quickgroup-fusion/qs_rdna_decode_ops_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_RDNA_DECODE_OPS_ABI_H\n#define QS_RDNA_DECODE_OPS_ABI_H\n\n" ++
    kernel_abi.portableStructNamed(GdnNormGateQ8Params, "QsGdnNormGateQ8Params") ++ "\n" ++
    kernel_abi.portableStructNamed(PleConvAddParams, "QsPleConvAddParams") ++ "\n" ++
    kernel_abi.portableStructNamed(HcCombNormQ8Params, "QsHcCombNormQ8Params") ++
    "\n#endif\n";
