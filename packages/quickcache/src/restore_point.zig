// SPDX-License-Identifier: Apache-2.0

//! Pure restore-point policy for per-sequence KV and recurrent (SSM/GDN) state (#1023, #409).
//!
//! Single owner deciding the restored position for all per-sequence state kinds
//! on both prefix-cache attach/restore and sequence rewind/rollback.

/// Per-sequence state kinds declared once by the model (no default; `.unset` / 0 is invalid).
/// Non-exhaustive `enum(u32)` so FFI callers passing 0 or unknown values are validated
/// cleanly at runtime without undefined behavior.
pub const StateKinds = enum(u32) {
    /// Invalid sentinel (always rejected by `isValid()` / `InvalidConfig`; never a default).
    unset = 0,
    /// Attention-only model (KV cache only; no recurrent/SSM state).
    attention_only = 1,
    /// Hybrid model (both KV cache and recurrent SSM/GDN state).
    hybrid = 2,
    _,

    pub fn isValid(self: StateKinds) bool {
        return self == .attention_only or self == .hybrid;
    }

    pub fn fromRaw(raw: u32) ?StateKinds {
        return switch (raw) {
            1 => .attention_only,
            2 => .hybrid,
            else => null,
        };
    }

    pub fn hasRecurrent(self: StateKinds) bool {
        return self == .hybrid;
    }
};

/// A recurrent (SSM/GDN) state checkpoint valid at exact token offset `token_pos`.
pub const RecurrentCheckpoint = struct {
    token_pos: u32,
    state_handle: u64,
};

/// Unified restore decision shared across KV cache and recurrent state.
pub const RestorePoint = struct {
    /// Single restored token position shared by KV cache and recurrent state.
    token_pos: u32 = 0,
    /// Recurrent checkpoint handle valid at `token_pos` (0 when attention-only or position 0).
    recurrent_handle: u64 = 0,
};

/// The most prompt tokens that a new request may take from a cache. Its last token must always run, because the
/// logits of that token give the first new token.
pub fn maxRestoreTokens(prompt_len: u32) u32 {
    return prompt_len -| 1;
}

/// Single owner deciding the restored position for all per-sequence state kinds
/// on both prefix-cache restore and sequence rewind/rollback.
///
/// - Attention-only (`!kinds.hasRecurrent()`): restores `token_pos = kv_limit`, `recurrent_handle = 0`.
/// - Hybrid (`kinds.hasRecurrent()`): selects the deepest valid checkpoint (`state_handle != 0`)
///   at `token_pos <= kv_limit` and restores BOTH KV and recurrent state to `checkpoint.token_pos`
///   (or `0` with handle `0` if none exists at `<= kv_limit`).
pub fn restorePoint(
    kinds: StateKinds,
    kv_limit: u32,
    checkpoints: []const RecurrentCheckpoint,
) RestorePoint {
    if (!kinds.hasRecurrent()) {
        return .{ .token_pos = kv_limit, .recurrent_handle = 0 };
    }
    var best_pos: u32 = 0;
    var best_handle: u64 = 0;
    for (checkpoints) |cp| {
        if (cp.state_handle == 0) continue;
        if (cp.token_pos <= kv_limit and (best_handle == 0 or cp.token_pos >= best_pos)) {
            best_pos = cp.token_pos;
            best_handle = cp.state_handle;
        }
    }
    if (best_handle == 0) {
        return .{ .token_pos = 0, .recurrent_handle = 0 };
    }
    return .{ .token_pos = best_pos, .recurrent_handle = best_handle };
}
