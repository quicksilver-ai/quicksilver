// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for standalone `.qk.hpp` RDNA routing & picker kernels
//! in `quickgroup-fusion` (`qs_fusion_moe_group_dedup.qk.hpp`, `qs_fusion_head_pick.qk.hpp`, #519 D1).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const MoeGroupParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    C: u32,
    K: u32,
    E: u32,
    _pad: u32,
};

pub const MoeDedupParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    K: u32,
    out_cap: u32,
    _pad: u32,
};

pub const HeadPickTopHParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    n_chunks: u32,
    H: u32,
    _pad: u32,
};

pub const HeadPickTop4x64Params = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    B: u32,
    n_chunks: u32,
};

pub const EmbedQ5kIdxParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    vocab: u32,
    dim: u32,
};

pub const PARAMS_TYPES = .{
    MoeGroupParams,
    MoeDedupParams,
    HeadPickTopHParams,
    HeadPickTop4x64Params,
    EmbedQ5kIdxParams,
};

pub const HEADER_PATH: []const u8 = "packages/quickgroup-fusion/kernels/qs_routing_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_routing_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/quickgroup-fusion/qs_routing_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_ROUTING_ABI_H\n#define QS_ROUTING_ABI_H\n\n" ++
    kernel_abi.portableStructNamed(MoeGroupParams, "QsMoeGroupParams") ++ "\n" ++
    kernel_abi.portableStructNamed(MoeDedupParams, "QsMoeDedupParams") ++ "\n" ++
    kernel_abi.portableStructNamed(HeadPickTopHParams, "QsHeadPickTopHParams") ++ "\n" ++
    kernel_abi.portableStructNamed(HeadPickTop4x64Params, "QsHeadPickTop4x64Params") ++ "\n" ++
    kernel_abi.portableStructNamed(EmbedQ5kIdxParams, "QsEmbedQ5kIdxParams") ++
    "\n#endif\n";
