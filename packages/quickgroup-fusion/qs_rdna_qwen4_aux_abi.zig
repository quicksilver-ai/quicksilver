// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for standalone `.qk.hpp` Qwen4 RDNA Form A auxiliary
//! kernels in `quickgroup-fusion` (`qs_fusion_rdna_qwen4_aux.qk.hpp`, #519 D1, #207).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const InitHcParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    dim: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const HcNormQ8Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    dim: u32,
    write_q8: u32,
    eps: f32,
};

pub const HcPreMixQ8Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    dim: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const ScaleSiluQ8Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    in_stride_elems: u32,
    n_elems: u32,
    _pad: u32 = 0,
};

pub const Conv4SiluParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    channels: u32,
    write_checkpoints: u32,
    in_row_stride: u32 = 0,
    out_row_stride: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const PleGateParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    dim: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const QsaQkRopeParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    pos0: u32,
    rope_theta: f32,
    eps: f32,
};

pub const QsaIprepParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    pos0: u32,
    rope_theta: f32,
    eps: f32,
};

pub const QsaPoolF16Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    first_block: u32,
    n_blocks: u32,
    rope_theta: f32 = 10_000_000.0,
    eps: f32 = 1.0e-6,
};

pub const MoeRouterParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const SwigluQ8Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    n_elems: u32,
    write_q8: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const RowDotParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    K: u32,
    out_stride_elems: u32,
    _pad: u32 = 0,
};

pub const GemvBf16Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    M: u32,
    K: u32,
    y_stride_elems: u32,
    x_stride_elems: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const RmsNormQ8Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    dim: u32,
    write_q8: u32,
    eps: f32,
};

pub const DfQkNormRopeParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    pos0: u32,
    mode: u32,
    rope_theta: f32,
    eps: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const CopyStridedParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    cols: u32,
    src_stride: u32,
    dst_stride: u32,
};

pub const PARAMS_TYPES = .{
    InitHcParams,
    HcNormQ8Params,
    HcPreMixQ8Params,
    ScaleSiluQ8Params,
    Conv4SiluParams,
    PleGateParams,
    QsaQkRopeParams,
    QsaIprepParams,
    QsaPoolF16Params,
    MoeRouterParams,
    SwigluQ8Params,
    RowDotParams,
    GemvBf16Params,
    RmsNormQ8Params,
    DfQkNormRopeParams,
    CopyStridedParams,
};

pub const HEADER_PATH: []const u8 = "packages/quickgroup-fusion/kernels/qs_rdna_qwen4_aux_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_rdna_qwen4_aux_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/quickgroup-fusion/qs_rdna_qwen4_aux_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_RDNA_QWEN4_AUX_ABI_H\n#define QS_RDNA_QWEN4_AUX_ABI_H\n\n" ++
    kernel_abi.portableStructNamed(InitHcParams, "QsInitHcParams") ++ "\n" ++
    kernel_abi.portableStructNamed(HcNormQ8Params, "QsHcNormQ8Params") ++ "\n" ++
    kernel_abi.portableStructNamed(HcPreMixQ8Params, "QsHcPreMixQ8Params") ++ "\n" ++
    kernel_abi.portableStructNamed(ScaleSiluQ8Params, "QsScaleSiluQ8Params") ++ "\n" ++
    kernel_abi.portableStructNamed(Conv4SiluParams, "QsConv4SiluParams") ++ "\n" ++
    kernel_abi.portableStructNamed(PleGateParams, "QsPleGateParams") ++ "\n" ++
    kernel_abi.portableStructNamed(QsaQkRopeParams, "QsQsaQkRopeParams") ++ "\n" ++
    kernel_abi.portableStructNamed(QsaIprepParams, "QsQsaIprepParams") ++ "\n" ++
    kernel_abi.portableStructNamed(QsaPoolF16Params, "QsQsaPoolF16Params") ++ "\n" ++
    kernel_abi.portableStructNamed(MoeRouterParams, "QsMoeRouterParams") ++ "\n" ++
    kernel_abi.portableStructNamed(SwigluQ8Params, "QsSwigluQ8Params") ++ "\n" ++
    kernel_abi.portableStructNamed(RowDotParams, "QsRowDotParams") ++ "\n" ++
    kernel_abi.portableStructNamed(GemvBf16Params, "QsGemvBf16Params") ++ "\n" ++
    kernel_abi.portableStructNamed(RmsNormQ8Params, "QsRmsNormQ8Params") ++ "\n" ++
    kernel_abi.portableStructNamed(DfQkNormRopeParams, "QsDfQkNormRopeParams") ++ "\n" ++
    kernel_abi.portableStructNamed(CopyStridedParams, "QsCopyStridedParams") ++
    "\n#endif\n";
