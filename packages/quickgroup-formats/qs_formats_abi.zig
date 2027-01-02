// SPDX-License-Identifier: Apache-2.0
//! Single-owner host/device launch ABI for `quickgroup-formats` (#519 D1).

const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

/// Minimal ABI parameter block for `qs_fmt_quant_q8_1_f32` (zero dead fields).
pub const Q8_1F32QuantParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    num_elems: u32,
};

pub const PARAMS_TYPES = .{
    Q8_1F32QuantParams,
};

pub const HEADER_PATH: []const u8 = "packages/quickgroup-formats/kernels/qs_formats_abi.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_formats_abi.h\"";

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/quickgroup-formats/qs_formats_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_FORMATS_ABI_H\n#define QS_FORMATS_ABI_H\n\n" ++
    kernel_abi.portableStructNamed(Q8_1F32QuantParams, "QsQ8_1F32QuantParams") ++
    "\n#endif\n";
