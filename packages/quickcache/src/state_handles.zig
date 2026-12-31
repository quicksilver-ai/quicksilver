// SPDX-License-Identifier: Apache-2.0

//! `StateHandles` — When the engine may free a copy of its recurrent state.
//!
//! The engine names each copy with a handle. A sequence keeps handles as checkpoints, and the prefix cache keeps them
//! for later requests, so one handle can be in several places. This table counts the places. Every place that stores a
//! handle calls `keep`, and `drop` when it forgets it. A handle without a place waits here until `take` gives it back.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const StateHandles = struct {
    /// Handle to the number of places that keep it.
    places: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    pub fn deinit(self: *StateHandles, allocator: Allocator) void {
        self.places.deinit(allocator);
    }

    /// Makes room for one new handle, so that the next `keep` cannot fail.
    pub fn reserve(self: *StateHandles, allocator: Allocator) error{OutOfMemory}!void {
        try self.places.ensureUnusedCapacity(allocator, 1);
    }

    /// Also true for a handle that only waits for `take`.
    pub fn isKnown(self: *const StateHandles, handle: u64) bool {
        return self.places.contains(handle);
    }

    /// A new handle needs `reserve` first. 0 means "no handle" here and in `drop`.
    pub fn keep(self: *StateHandles, handle: u64) void {
        if (handle == 0) return;
        const entry = self.places.getOrPutAssumeCapacity(handle);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        entry.value_ptr.* += 1;
    }

    pub fn drop(self: *StateHandles, handle: u64) void {
        if (handle == 0) return;
        self.places.getPtr(handle).?.* -= 1;
    }

    /// Moves handles without a place into `out` and returns how many. Each one comes out once.
    pub fn take(self: *StateHandles, out: []u64) usize {
        var n: usize = 0;
        var it = self.places.iterator();
        while (n < out.len) {
            const entry = it.next() orelse break;
            if (entry.value_ptr.* > 0) continue;
            out[n] = entry.key_ptr.*;
            n += 1;
        }
        for (out[0..n]) |handle| _ = self.places.remove(handle);
        return n;
    }
};
