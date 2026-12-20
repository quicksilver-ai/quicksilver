// SPDX-License-Identifier: Apache-2.0
//! Fast 8-bit attention contract and configuration types (`packages/groups/attn/`).
//! Mirrors `bf16.zig` so PR-11 (`kernels/int8/`: 256-Q8 NAX SDPA, Flash-INT8, sparse block INT8)
//! plugs cleanly into the same package root without renaming or restructuring.

const shared = @import("shared.zig");

pub const Int8QuantLayout = enum(u8) {
    /// Per-tile / per-block symmetric INT8 Q and K with float32 scales; BF16 P@V.
    q8_qk_bf16_v,
    /// Full INT8 Q, K, and V with per-block float32 scales (Flash-INT8).
    q8_qkv,
};

pub const Int8AttnConfig = struct {
    head_dim: u32,
    block_q: u32 = 32,
    block_k: u32 = 32,
    layout: Int8QuantLayout = .q8_qk_bf16_v,

    pub fn fitsSramBudget(self: Int8AttnConfig, xchg_bytes: usize) bool {
        _ = self;
        return xchg_bytes <= shared.TGP_SRAM_LIMIT_BYTES;
    }
};
