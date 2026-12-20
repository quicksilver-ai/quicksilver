// SPDX-License-Identifier: Apache-2.0
//! `quicksilver.wave_engine.WaveEngine` — Single Dynamic Intra-CB Write/Read Order Owner.
//!
//! Extracts the 512-entry `ConcurrentBarrierTracker` out of `src/mlx_compat/mlx.zig` into a
//! dedicated single-owner module (Epic #464 P1, #482):
//! - Computes dynamic intra-CB `memoryBarrierBuffers()` requirements for live eager dispatches and
//!   at `NativeGraph.replayIntoOpenStream` entry/exit boundaries using bounded linear-scan sets
//!   (`BARRIER_TRACK_CAP = 512`) keyed on opaque `buf_raw: usize` (`@intFromPtr(buf_raw)`).
//! - Disjoint from `ReplayGraph`'s static capture-time scheduler (`src/replay.zig`), which bakes
//!   static intra-graph barriers once at capture time over immutable `ReplayCmd` lists.
//! - Skips CPU-copied `setBytes` inline-bytes tensors (`buf_raw == 0 and is_inline`), forces a
//!   conservative barrier via the overflow path on unexpected `buf_raw == 0` non-inline refs,
//!   records writable inputs/outputs solely in `dirty_writes` (covering RAW/WAR/WAW), sets
//!   `read_any_managed` on managed outputs, and skips per-slot `recent_reads` tracking for
//!   immutable `.managed_payload` reads (using the 1-bit `read_any_managed`/`dirty_has_managed`
//!   fast path).
//! - Note: O(1) slot/epoch tracking, overlapping sub-buffer alias refusal, and `.heavy` SLC
//!   barriers remain follow-up work under #482.

const std = @import("std");

pub const BARRIER_TRACK_CAP: usize = 512;

/// Opaque buffer access descriptor passed to `WaveEngine`.
/// `buf_raw == 0` with `is_inline == true` represents a CPU-copied `setBytes` inline buffer
/// (skipped). `buf_raw == 0` with `is_inline == false` triggers a conservative barrier.
pub const BufferRef = struct {
    buf_raw: usize,
    is_inline: bool = false,
    is_managed: bool = false,
    is_write: bool = false,

    pub fn fromPtr(ptr: ?*anyopaque, is_inline: bool, is_managed: bool, is_write: bool) BufferRef {
        return .{
            .buf_raw = if (ptr) |p| @intFromPtr(p) else 0,
            .is_inline = is_inline,
            .is_managed = is_managed,
            .is_write = is_write,
        };
    }
};

/// Dynamic intra-CB hazard tracker for `MTLDispatchTypeConcurrent` encoders.
pub const WaveEngine = struct {
    enabled: bool = false,
    dirty_writes: [BARRIER_TRACK_CAP]usize = undefined,
    dirty_len: u16 = 0,
    recent_reads: [BARRIER_TRACK_CAP]usize = undefined,
    reads_len: u16 = 0,
    dirty_has_managed: bool = false,
    read_any_managed: bool = false,
    barrier_count: u32 = 0,

    pub fn reset(self: *WaveEngine) void {
        self.dirty_len = 0;
        self.reads_len = 0;
        self.dirty_has_managed = false;
        self.read_any_managed = false;
    }

    pub fn barrierCount(self: *const WaveEngine) u32 {
        return self.barrier_count;
    }

    pub fn hasPendingActivity(self: *const WaveEngine) bool {
        return self.dirty_len > 0 or self.reads_len > 0 or self.dirty_has_managed or self.read_any_managed;
    }

    pub fn copyDirtyPtrs(self: *const WaveEngine, dst: []*anyopaque) usize {
        var n: usize = 0;
        for (self.dirty_writes[0..self.dirty_len]) |k| {
            if (k == 0 or n >= dst.len) continue;
            dst[n] = @ptrFromInt(k);
            n += 1;
        }
        return n;
    }

    pub fn copyReadPtrs(self: *const WaveEngine, dst: []*anyopaque) usize {
        var n: usize = 0;
        for (self.recent_reads[0..self.reads_len]) |k| {
            if (k == 0 or n >= dst.len) continue;
            dst[n] = @ptrFromInt(k);
            n += 1;
        }
        return n;
    }

    inline fn containsRaw(slice: []const usize, key: usize) bool {
        for (slice) |k| {
            if (k == key) return true;
        }
        return false;
    }

    inline fn addUnique(arr: *[BARRIER_TRACK_CAP]usize, len: *u16, key: usize) bool {
        const cur: usize = len.*;
        for (arr[0..cur]) |k| {
            if (k == key) return true;
        }
        if (cur >= BARRIER_TRACK_CAP) return false;
        arr[cur] = key;
        len.* = @intCast(cur + 1);
        return true;
    }

    /// Evaluate RAW/WAR/WAW hazards for one eager op and update tracked sets.
    /// Returns `true` iff the caller must emit `memoryBarrierBuffers()` before dispatching the op.
    /// When `conservative_all_inputs` is `true` (e.g. `write_in_mask == 0xFFFF_FFFF` with non-empty
    /// inputs), forces a barrier whenever prior activity exists in the open wave.
    pub fn prepareOp(
        self: *WaveEngine,
        refs: []const BufferRef,
        conservative_all_inputs: bool,
    ) bool {
        if (!self.enabled) return false;

        var need_barrier = false;
        const dirty_slice = self.dirty_writes[0..self.dirty_len];
        const reads_slice = self.recent_reads[0..self.reads_len];

        if (conservative_all_inputs and self.hasPendingActivity()) {
            need_barrier = true;
        }

        if (!need_barrier) {
            for (refs) |r| {
                if (r.buf_raw == 0) {
                    if (r.is_inline) continue;
                    // Unexpected non-inline null handle: force conservative barrier if any prior wave activity.
                    if (self.hasPendingActivity()) {
                        need_barrier = true;
                        break;
                    }
                    continue;
                }
                if (r.is_managed and !r.is_write) {
                    // Immutable weight-read fast path: skip O(N) scan when no managed buffer was written.
                    if (self.dirty_has_managed and containsRaw(dirty_slice, r.buf_raw)) {
                        need_barrier = true;
                        break;
                    }
                    continue;
                }
                if (containsRaw(dirty_slice, r.buf_raw)) {
                    need_barrier = true;
                    break;
                }
                if (r.is_write and ((r.is_managed and self.read_any_managed) or containsRaw(reads_slice, r.buf_raw))) {
                    need_barrier = true;
                    break;
                }
            }
        }

        if (need_barrier) {
            self.barrier_count += 1;
            self.reset();
        }

        var overflow = false;
        for (refs) |r| {
            if (r.buf_raw == 0) {
                if (r.is_inline) continue;
                // Non-inline unknown buffer cannot be tracked by key: force overflow barrier semantics.
                overflow = true;
                break;
            }
            if (r.is_managed and !r.is_write) {
                self.read_any_managed = true;
                continue;
            }
            if (r.is_managed) {
                self.read_any_managed = true;
                self.dirty_has_managed = true;
            }
            if (!r.is_write) {
                if (!addUnique(&self.recent_reads, &self.reads_len, r.buf_raw)) {
                    overflow = true;
                    break;
                }
            } else {
                // Writable input or output: record in dirty_writes (triggers both RAW and WAW).
                if (!addUnique(&self.dirty_writes, &self.dirty_len, r.buf_raw)) {
                    overflow = true;
                    break;
                }
            }
        }

        if (overflow) {
            if (!need_barrier) {
                need_barrier = true;
                self.barrier_count += 1;
            }
            self.reset();
            for (refs) |r| {
                if (r.buf_raw == 0) continue;
                if (r.is_managed and !r.is_write) {
                    self.read_any_managed = true;
                    continue;
                }
                if (r.is_managed) {
                    self.read_any_managed = true;
                    self.dirty_has_managed = true;
                }
                if (!r.is_write) {
                    _ = addUnique(&self.recent_reads, &self.reads_len, r.buf_raw);
                } else {
                    _ = addUnique(&self.dirty_writes, &self.dirty_len, r.buf_raw);
                }
            }
        }

        return need_barrier;
    }

    /// Entry RAW/WAW/WAR check before replaying a `NativeGraph` into an open concurrent encoder.
    /// Returns `true` iff the caller must emit `memoryBarrierBuffers()` before replaying.
    pub fn prepareGraphReplay(
        self: *WaveEngine,
        refs: []const BufferRef,
        ext_writes: []const *anyopaque,
        mutable_reads: []const *anyopaque,
        exec_arena_raw: usize,
        has_managed_retained: bool,
        ext_write_has_managed: bool,
    ) bool {
        if (!self.enabled) return false;
        if (!self.hasPendingActivity()) return false;

        var need_barrier = false;
        const dirty_slice = self.dirty_writes[0..self.dirty_len];
        const reads_slice = self.recent_reads[0..self.reads_len];

        if ((has_managed_retained and self.dirty_has_managed) or
            (ext_write_has_managed and self.read_any_managed))
        {
            need_barrier = true;
        }
        if (!need_barrier and exec_arena_raw != 0) {
            if (containsRaw(dirty_slice, exec_arena_raw) or containsRaw(reads_slice, exec_arena_raw)) {
                need_barrier = true;
            }
        }
        if (!need_barrier) {
            for (refs) |r| {
                if (r.buf_raw == 0) {
                    if (r.is_inline) continue;
                    need_barrier = true;
                    break;
                }
                if (containsRaw(dirty_slice, r.buf_raw)) {
                    need_barrier = true;
                    break;
                }
                if (r.is_write and ((r.is_managed and self.read_any_managed) or containsRaw(reads_slice, r.buf_raw))) {
                    need_barrier = true;
                    break;
                }
            }
        }
        if (!need_barrier) {
            for (ext_writes) |eb| {
                const k = @intFromPtr(eb);
                if (containsRaw(dirty_slice, k) or containsRaw(reads_slice, k)) {
                    need_barrier = true;
                    break;
                }
            }
        }
        if (!need_barrier) {
            for (mutable_reads) |mb| {
                const k = @intFromPtr(mb);
                if (containsRaw(dirty_slice, k)) {
                    need_barrier = true;
                    break;
                }
            }
        }

        if (need_barrier) {
            self.barrier_count += 1;
            self.reset();
        }
        return need_barrier;
    }

    /// Exit state update after replaying a `NativeGraph` into an open concurrent encoder.
    /// Returns `true` iff tracking overflowed and the caller must emit a post-graph barrier.
    pub fn finishGraphReplay(
        self: *WaveEngine,
        internal_barriers: u32,
        refs: []const BufferRef,
        ext_writes: []const *anyopaque,
        mutable_reads: []const *anyopaque,
        exec_arena_raw: usize,
        has_managed_retained: bool,
        ext_write_has_managed: bool,
    ) bool {
        if (!self.enabled) return false;
        if (internal_barriers > 0) {
            self.barrier_count += internal_barriers;
            self.reset();
        }

        if (has_managed_retained) self.read_any_managed = true;
        if (ext_write_has_managed) {
            self.read_any_managed = true;
            self.dirty_has_managed = true;
        }

        var overflow = false;
        if (exec_arena_raw != 0) {
            if (!addUnique(&self.recent_reads, &self.reads_len, exec_arena_raw) or
                !addUnique(&self.dirty_writes, &self.dirty_len, exec_arena_raw))
            {
                overflow = true;
            }
        }
        if (!overflow) {
            for (refs) |r| {
                if (r.buf_raw == 0) {
                    if (r.is_inline) continue;
                    overflow = true;
                    break;
                }
                if (r.is_managed) self.read_any_managed = true;
                if (r.is_write) {
                    if (r.is_managed) self.dirty_has_managed = true;
                    if (!addUnique(&self.dirty_writes, &self.dirty_len, r.buf_raw)) {
                        overflow = true;
                        break;
                    }
                } else if (!r.is_managed) {
                    if (!addUnique(&self.recent_reads, &self.reads_len, r.buf_raw)) {
                        overflow = true;
                        break;
                    }
                }
            }
        }
        if (!overflow) {
            for (ext_writes) |eb| {
                const k = @intFromPtr(eb);
                if (!addUnique(&self.dirty_writes, &self.dirty_len, k)) {
                    overflow = true;
                    break;
                }
            }
        }
        if (!overflow) {
            for (mutable_reads) |mb| {
                const k = @intFromPtr(mb);
                if (!addUnique(&self.recent_reads, &self.reads_len, k)) {
                    overflow = true;
                    break;
                }
            }
        }

        if (overflow) {
            self.barrier_count += 1;
            self.reset();
            return true;
        }
        return false;
    }
};
