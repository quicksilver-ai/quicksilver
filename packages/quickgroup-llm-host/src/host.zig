// SPDX-License-Identifier: Apache-2.0
//! `quickgroup_llm_host`: the host code that dispatches the kernels of `quickgroup-llm`.
//!   - `llm`: the fused LLM operations.
//!   - `kv`: the paged KV-cache operations. Only `quickllm.kv_pool.KvPool` calls them.

pub const llm = @import("llm.zig");
pub const kv = @import("kv.zig");

// Zig skips a file that no code uses. This makes every build with this module run the compile-time check of
// `op_contract.LEDGER_GOVERNED_KERNELS`, which replay relies on.
comptime {
    _ = kv;
}

test {
    _ = llm;
}
