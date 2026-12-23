// SPDX-License-Identifier: Apache-2.0
//! Order window of the eager `mlx_*` stream (#579): holds back the GPU commands of up to `cap` operations of the open
//! command buffer and sends independent ones next to each other, so that fewer of them wait for a memory barrier. Stock
//! MLX gets the same effect from ordering its lazy graph.
//!
//! - It sits below `Encoder`: the stream's encoder gets `table`, a copy of the backend's vtable whose encoder calls
//!   record into the current operation. Nothing above it changes: checks, holds, dispatch counts and commit rule run when
//!   the operation is encoded, as without the window.
//! - `wave_engine` stays the one owner of the hazard rule: it says which operations conflict and which need no barrier.
//! - An operation never passes one it depends on. A buffer that is bound but not declared counts as written.
//! - `encEnd` emits everything, so every commit, eval, synchronize and host read sees all work encoded.
//! - Records have a fixed size. An operation that does not fit is sent directly, between two barriers.

const std = @import("std");
const root = @import("../root.zig");
const wave = root.wave_engine;
const VTable = root.backend.VTable;

/// Window of the eager `mlx_*` stream, in operations. Gemma 3 4B decode, with no false waits from the pool: 163 tok/s at 8,
/// 165 at 16.
pub const EAGER_CAP = 16;
pub const MAX_CAP = 16;
const MAX_CMDS = 128;
const MAX_BYTES = 4096;
const MAX_REFS = 64;

const Cmd = union(enum) {
    kernel: *anyopaque,
    buffer: struct { buf: *anyopaque, offset: usize, slot: u32 },
    bytes: struct { start: usize, len: usize, slot: u32 },
    shared: struct { len: usize, slot: u32 },
    barrier,
    blocks: struct { grid: [3]u32, block: [3]u32 },
    threads: struct { grid: [3]u32, block: [3]u32 },
};

const Op = struct {
    cmds: [MAX_CMDS]Cmd = undefined,
    n_cmds: usize = 0,
    bytes: [MAX_BYTES]u8 align(16) = undefined,
    n_bytes: usize = 0,
    refs: [MAX_REFS]wave.BufferRef = undefined,
    n_refs: usize = 0,
    has_barrier: bool = false,

    fn refSlice(self: *const Op) []const wave.BufferRef {
        return self.refs[0..self.n_refs];
    }
};

/// The window whose encoder is open. The mlx_* ABI has one eager stream, and its mutex covers every call here.
var g_open: ?*Window = null;

pub const Window = struct {
    real: *const VTable,
    table: VTable,
    engine: *wave.WaveEngine,
    /// Operations held back. 0 is off, and the encoder keeps the backend's table. A stream that encodes eagerly sets it.
    cap: usize = 0,
    raw: ?*anyopaque = null,
    ops: [MAX_CAP + 1]Op = @splat(.{}),
    /// Held operations in program order, then the free ones, as indices into `ops`.
    order: [MAX_CAP + 1]u8 = undefined,
    held: usize = 0,
    /// The operation being recorded is `order[held]`; without one, encoder calls go straight to the backend.
    recording: bool = false,
    /// The current operation went out directly, so the next one needs a barrier.
    spilled: bool = false,
    shared_mask: u32 = 0,
    /// Counters, for tests and diagnosis.
    n_ops: u64 = 0,
    n_barriers: u64 = 0,
    n_moved: u64 = 0,
    n_undeclared: u64 = 0,
    n_spilled: u64 = 0,

    pub fn init(self: *Window, real: *const VTable, engine: *wave.WaveEngine, cap: usize) void {
        self.* = .{ .real = real, .table = real.*, .engine = engine, .cap = @min(cap, MAX_CAP) };
        for (&self.order, 0..) |*o, i| o.* = @intCast(i);
        self.table.encSetKernel = encSetKernel;
        self.table.encSetBuffer = encSetBuffer;
        self.table.encSetBuffers = null; // batched paths take the per-command calls instead
        self.table.encReplayBatch = null;
        self.table.encSetBytes = encSetBytes;
        self.table.encSetSharedMem = encSetSharedMem;
        self.table.encBarrier = encBarrier;
        self.table.encLaunchBlocks = encLaunchBlocks;
        self.table.encLaunchThreads = encLaunchThreads;
        self.table.encEnd = encEnd;
    }

    pub fn deinit(self: *Window) void {
        if (g_open == self) g_open = null;
    }

    /// Takes over a new encoder of the stream. Commands of an encoder that was dropped without `encEnd` are dropped too.
    pub fn open(self: *Window, enc: *root.ext.Encoder) void {
        if (self.cap == 0) return;
        self.raw = enc.raw;
        self.held = 0;
        self.recording = false;
        self.spilled = false;
        self.shared_mask = 0;
        g_open = self;
        enc.vt = &self.table;
    }

    /// Starts recording the next operation, whose declared accesses are `refs`.
    pub fn beginOp(self: *Window, enc: *root.ext.Encoder, refs: []const wave.BufferRef) void {
        self.closeOp();
        while (self.held >= self.cap) self.emitNext();
        // Each operation must bring its own pipeline and threadgroup memory: its neighbour can change.
        enc.invalidateCachedState();
        const op = &self.ops[self.order[self.held]];
        op.n_cmds = 0;
        op.n_bytes = 0;
        op.n_refs = 0;
        op.has_barrier = false;
        self.recording = true;
        self.n_ops += 1;
        if (refs.len > MAX_REFS) return self.spill();
        @memcpy(op.refs[0..refs.len], refs);
        op.n_refs = refs.len;
    }

    /// Emits everything that is held, in an order the declared accesses allow.
    pub fn flush(self: *Window) void {
        self.closeOp();
        while (self.held > 0) self.emitNext();
    }

    /// Gives the encoder back to the backend for commands that must not be held, a graph replay's.
    pub fn beginDirect(self: *Window, enc: *root.ext.Encoder) void {
        self.flush();
        self.clearSharedMem();
        enc.vt = self.real;
    }

    pub fn endDirect(self: *Window, enc: *root.ext.Encoder) void {
        // A replay that verifies a custom kernel ends the encoder and opens a new one.
        self.raw = enc.raw;
        g_open = self;
        self.shared_mask = enc.bound_tgmem_mask;
        enc.vt = &self.table;
    }

    fn clearSharedMem(self: *Window) void {
        while (self.shared_mask != 0) {
            const slot: u5 = @intCast(@ctz(self.shared_mask));
            self.real.encSetSharedMem(self.raw.?, 0, slot);
            self.shared_mask &= self.shared_mask - 1;
        }
    }

    fn closeOp(self: *Window) void {
        if (self.spilled) {
            self.spilled = false;
            self.fence();
        }
        if (!self.recording) return;
        const op = &self.ops[self.order[self.held]];
        for (op.cmds[0..op.n_cmds]) |c| switch (c) {
            .buffer => |b| {
                const key = @intFromPtr(b.buf);
                for (op.refSlice()) |r| {
                    if (r.buf_raw == key) break;
                } else {
                    self.n_undeclared += 1;
                    if (op.n_refs == MAX_REFS) {
                        self.spill();
                        return self.closeOp();
                    }
                    op.refs[op.n_refs] = .{ .buf_raw = key, .is_write = true };
                    op.n_refs += 1;
                }
            },
            .barrier => op.has_barrier = true,
            else => {},
        };
        self.recording = false;
        self.held += 1;
    }

    /// Sends the operation being recorded without holding it, and the rest of its commands as they come.
    fn spill(self: *Window) void {
        const op = &self.ops[self.order[self.held]]; // before `emitNext` changes `held`
        self.recording = false;
        while (self.held > 0) self.emitNext();
        self.fence();
        self.clearSharedMem();
        self.send(op);
        self.spilled = true;
        self.n_spilled += 1;
    }

    /// A barrier that no declared access asked for.
    fn fence(self: *Window) void {
        self.real.encBarrier(self.raw.?);
        self.engine.barrier_count += 1;
        self.engine.reset();
        self.n_barriers += 1;
    }

    fn emitNext(self: *Window) void {
        var pick: usize = 0;
        search: for (0..self.held) |i| {
            const op = &self.ops[self.order[i]];
            for (self.order[0..i]) |j| {
                if (wave.opsConflict(op.refSlice(), self.ops[j].refSlice())) continue :search;
            }
            if (self.engine.needsBarrier(op.refSlice())) continue;
            pick = i;
            break;
        }
        const id = self.order[pick];
        if (pick > 0) self.n_moved += 1;
        self.held -= 1;
        std.mem.copyForwards(u8, self.order[pick..self.held], self.order[pick + 1 .. self.held + 1]);
        self.order[self.held] = id; // free again; `order[held]` is recorded next
        self.emit(&self.ops[id]);
    }

    fn emit(self: *Window, op: *const Op) void {
        const raw = self.raw.?;
        if (self.engine.prepareOp(op.refSlice())) {
            self.real.encBarrier(raw);
            self.n_barriers += 1;
        }
        self.clearSharedMem();
        self.send(op);
        if (op.has_barrier) {
            // Everything before the operation's own last barrier is finished; the operation itself is not.
            self.engine.reset();
            _ = self.engine.prepareOp(op.refSlice());
        }
    }

    fn send(self: *Window, op: *const Op) void {
        const raw = self.raw.?;
        for (op.cmds[0..op.n_cmds]) |c| switch (c) {
            .kernel => |k| self.real.encSetKernel(raw, k),
            .buffer => |b| self.real.encSetBuffer(raw, b.buf, b.offset, b.slot),
            .bytes => |b| self.real.encSetBytes(raw, op.bytes[b.start..].ptr, b.len, b.slot),
            .shared => |s| {
                self.real.encSetSharedMem(raw, s.len, s.slot);
                const bit = @as(u32, 1) << @intCast(s.slot);
                if (s.len > 0) self.shared_mask |= bit else self.shared_mask &= ~bit;
            },
            .barrier => self.real.encBarrier(raw),
            .blocks => |d| self.real.encLaunchBlocks(raw, d.grid, d.block),
            .threads => |d| self.real.encLaunchThreads(raw, d.grid, d.block),
        };
    }

    /// False if the command must go to the backend now.
    fn record(self: *Window, cmd: Cmd) bool {
        if (!self.recording) return false;
        const op = &self.ops[self.order[self.held]];
        if (op.n_cmds == MAX_CMDS) {
            self.spill();
            return false;
        }
        op.cmds[op.n_cmds] = cmd;
        op.n_cmds += 1;
        return true;
    }
};

/// The window that holds commands for `enc`; null for every other encoder, native sessions included.
pub fn forEncoder(enc: *const root.ext.Encoder) ?*Window {
    if (enc.vt.encEnd != &encEnd) return null;
    return windowOf(enc.raw orelse return null);
}

fn windowOf(enc: *anyopaque) *Window {
    const w = g_open.?;
    if (w.raw != enc) @panic("order window: commands for another encoder");
    return w;
}

fn encSetKernel(enc: *anyopaque, kernel: *anyopaque) void {
    const w = windowOf(enc);
    if (!w.record(.{ .kernel = kernel })) w.real.encSetKernel(enc, kernel);
}

fn encSetBuffer(enc: *anyopaque, buf: *anyopaque, offset: usize, slot: u32) void {
    const w = windowOf(enc);
    if (!w.record(.{ .buffer = .{ .buf = buf, .offset = offset, .slot = slot } })) w.real.encSetBuffer(enc, buf, offset, slot);
}

fn encSetBytes(enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void {
    const w = windowOf(enc);
    if (w.recording) {
        const op = &w.ops[w.order[w.held]];
        const start = std.mem.alignForward(usize, op.n_bytes, 16);
        if (start + len > MAX_BYTES) {
            w.spill();
        } else if (w.record(.{ .bytes = .{ .start = start, .len = len, .slot = slot } })) {
            @memcpy(op.bytes[start..][0..len], @as([*]const u8, @ptrCast(ptr))[0..len]);
            op.n_bytes = start + len;
            return;
        }
    }
    w.real.encSetBytes(enc, ptr, len, slot);
}

fn encSetSharedMem(enc: *anyopaque, len: usize, slot: u32) void {
    const w = windowOf(enc);
    if (w.record(.{ .shared = .{ .len = len, .slot = slot } })) return;
    w.real.encSetSharedMem(enc, len, slot);
    const bit = @as(u32, 1) << @intCast(slot);
    if (len > 0) w.shared_mask |= bit else w.shared_mask &= ~bit;
}

fn encBarrier(enc: *anyopaque) void {
    const w = windowOf(enc);
    if (!w.record(.barrier)) w.real.encBarrier(enc);
}

fn encLaunchBlocks(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    const w = windowOf(enc);
    if (!w.record(.{ .blocks = .{ .grid = grid, .block = block } })) w.real.encLaunchBlocks(enc, grid, block);
}

fn encLaunchThreads(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    const w = windowOf(enc);
    if (!w.record(.{ .threads = .{ .grid = grid, .block = block } })) w.real.encLaunchThreads(enc, grid, block);
}

fn encEnd(enc: *anyopaque) void {
    const w = windowOf(enc);
    w.flush();
    w.raw = null;
    g_open = null;
    w.real.encEnd(enc);
}
