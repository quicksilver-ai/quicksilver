// SPDX-License-Identifier: Apache-2.0

//! `qslifecycle` — Shared pure-std lifecycle primitives for Quicksilver and its serving packages:
//! - `handle.zig`: generation-tagged `Handle` (`packed struct(u64)`) and slab-backed `SlotTable(T)`
//! - `issued.zig`: monotonic non-wrapping `Issuer(T)` for non-reused tokens
//! - `killable_ref.zig`: lock-free reader-counting teardown gate (`KillableRef`)

pub const handle = @import("handle.zig");
pub const issued = @import("issued.zig");
pub const killable_ref = @import("killable_ref.zig");

pub const Handle = handle.Handle;
pub const LookupState = handle.LookupState;
pub const RetireIfResult = handle.RetireIfResult;
pub const SlotTable = handle.SlotTable;
pub const Issuer = issued.Issuer;
pub const KillableRef = killable_ref.KillableRef;

/// Whether a request with this temperature takes the most likely token (the limit of mlx-serve).
/// It is here because `quickengine` and `quickdraft` must agree on it and share no other package.
pub fn isGreedyTemperature(temperature: f32) bool {
    return temperature < 0.01;
}

test {
    _ = handle;
    _ = issued;
    _ = killable_ref;
}
