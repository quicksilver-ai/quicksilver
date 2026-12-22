// SPDX-License-Identifier: Apache-2.0

//! Pure restore-point policy for per-sequence KV and recurrent (SSM/GDN) state (#1023).
//!
//! Deliberately carries zero `quickbatch` types in its public API so it moves directly
//! into `packages/qskv` without a signature rewrite.

/// Per-sequence state kinds tracked for a loaded model.
pub const StateKinds = packed struct(u8) {
    kv: bool = true,
    recurrent: bool = false,
    _pad: u6 = 0,

    pub const kv_only: StateKinds = .{ .kv = true, .recurrent = false };
    pub const hybrid: StateKinds = .{ .kv = true, .recurrent = true };
    pub const recurrent_only: StateKinds = .{ .kv = false, .recurrent = true };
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
    /// Recurrent checkpoint handle valid at `token_pos` (0 when KV-only or position 0).
    recurrent_handle: u64 = 0,
};

/// Single owner deciding the restored position for all per-sequence state kinds
/// on both radix prefix-cache restore and slot rollback.
///
/// - KV-only (`!kinds.recurrent`): restores `token_pos = kv_limit`, `recurrent_handle = 0`.
/// - Hybrid / recurrent (`kinds.recurrent`): selects the deepest valid checkpoint
///   (`state_handle != 0`) at `token_pos <= kv_limit` and restores BOTH KV and recurrent
///   state to `checkpoint.token_pos` (or `0` with handle `0` if none exists at `<= kv_limit`).
pub fn restorePoint(
    kinds: StateKinds,
    kv_limit: u32,
    checkpoints: []const RecurrentCheckpoint,
) RestorePoint {
    if (!kinds.recurrent) {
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
