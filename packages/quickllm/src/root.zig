// SPDX-License-Identifier: Apache-2.0

//! `quickllm` — the native LLM interface on the Quicksilver runtime.
//!
//! - `llm`: `Step` records the operations of a model into one command buffer. The comment at the top
//!   of `llm.zig` gives the contract.
//! - `kv_pool`: `KvPool` owns the GPU buffers of the paged KV cache of one `quickcache.Ledger`.

pub const llm = @import("llm.zig");
pub const kv_pool = @import("kv_pool.zig");
