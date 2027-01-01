// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for `quickgroup-elem` (`elem_gather_mm_core.qkh.hpp`, #519 D1).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const QsGatherMmParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    N: u32,
    K: u32,
    E: u32,
    lhs_rows: u32,
    has_lhs_idx: u32,
    has_rhs_idx: u32,
    transpose_w: u32,
    group_size: u32,
    bits: u32,
    lhs_is_u32: u32,
    rhs_is_u32: u32,
};

pub const PARAMS_TYPES = .{
    QsGatherMmParams,
};

pub const HEADER_PATH: []const u8 = "packages/quickgroup-elem/kernels/qs_elem_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_elem_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/quickgroup-elem/qs_elem_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_ELEM_ABI_H\n#define QS_ELEM_ABI_H\n\n" ++
    kernel_abi.portableStruct(QsGatherMmParams) ++
    "\n#endif\n";
