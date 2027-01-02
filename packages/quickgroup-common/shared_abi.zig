// SPDX-License-Identifier: Apache-2.0
//! Cross-group shared launch ABI definitions (`#519` D1).
//!
//! `QsGemmParams` is shared across `quickgroup-ops` (`ops_matmul_core.qkh.hpp`,
//! `qs_ops_matmul_mlx.qk.hpp`), `quickgroup-nax` (`nax_ops_core.qkh.hpp`), `packages/quickgroup-ops-host/src/ops.zig`,
//! and `packages/quickgroup-ops-host/src/mlx_nax_qmm.zig` (resolving both word-4 `swizzle_log`/`_pad` drift and
//! the `QsMlxQmvParams`/`QsGemmParams` cross-pair).

const kernel_abi = @import("kernel_abi.zig");
const op_contract = @import("op_contract");

pub const QsGemmParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    M: u32,
    N: u32,
    K: u32,
    swizzle_log: u32 = 0,
};

pub const PARAMS_TYPES = .{
    QsGemmParams,
};

pub const MSL_HEADER: []const u8 =
    "// Generated from packages/quickgroup-common/shared_abi.zig (#519 D1)\n" ++
    kernel_abi.mslStruct(QsGemmParams);

pub const PORTABLE_HEADER: []const u8 =
    "// Generated from packages/quickgroup-common/shared_abi.zig (#519 D1)\n" ++
    kernel_abi.portableStruct(QsGemmParams);
