// SPDX-License-Identifier: Apache-2.0
//! The rule that a process runs one model at a time (#1627), and its message.
//!
//! An engine library has its own copy of every variable, so the program that opens engines and each engine have a slot of
//! their own. Both claim it before the open allocates or changes anything.

const std = @import("std");

pub const ModelSlot = struct {
    taken: std.atomic.Value(bool) = .init(false),

    pub const refusal = "this process already runs a model; start another process for the second one";

    /// False if a model has the slot.
    pub fn claim(self: *ModelSlot) bool {
        return !self.taken.swap(true, .acquire);
    }

    /// After a failed open, or when a closed model has given everything back.
    pub fn release(self: *ModelSlot) void {
        const was_taken = self.taken.swap(false, .release);
        std.debug.assert(was_taken);
    }
};
