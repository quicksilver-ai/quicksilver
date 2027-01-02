// SPDX-License-Identifier: Apache-2.0
//! Single-owner Zig launch ABI leaf for `quickgroup-common` smoke & owner-probe kernels (`#519` D1).

const kernel_abi = @import("kernel_abi.zig");
const op_contract = @import("op_contract");

pub const SmokeParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    rows: u32,
    width: u32,
    scale: f32,
    pad: u32 = 0,
};

pub const OwnerProbeParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    count: u32,
    _pad: u32 = 0,
};

pub const PARAMS_TYPES = .{
    SmokeParams,
    OwnerProbeParams,
};

pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/quickgroup-common/qs_smoke_abi.zig (#519 D1). Do not edit by hand.\n" ++
    "#ifndef QS_SMOKE_ABI_H\n#define QS_SMOKE_ABI_H\n\n" ++
    kernel_abi.portableStructNamed(SmokeParams, "QsSmokeParams") ++ "\n" ++
    kernel_abi.portableStructNamed(OwnerProbeParams, "QsOwnerProbeParams") ++
    "\n#endif\n";
