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
//! - Fusion (#1351): an operation and the one or two that make its inputs can have a stand-by, one operation that does the
//!   work of all of them. The stand-by goes out instead if, when they are about to be sent, nobody can read those inputs
//!   any more (`tryFuse`). Otherwise all go out unchanged. While no held operation is tagged, it costs one test per operation.
//! - Records have a fixed size. An operation that does not fit is sent directly, between two barriers.

const std = @import("std");
const raw_enc = @import("raw_encoder_vtable");
const root = @import("quicksilver");
const wave = root.wave_engine;
const VTable = root.backend.VTable;
const RawEncVt = raw_enc.Table(root.Error, root.backend.ReplayCmd, root.backend.ReplayBind, root.backend.ReplayPatchTensor);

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

/// Stand-bys that can wait at the same time.
const MAX_ALTS = 2;
const N_OPS = MAX_CAP + 1 + MAX_ALTS;

/// Results that may be fused away, by `id % VALUES`. More than the operations a window holds.
const VALUES = 32;
const Value = struct {
    id: u32 = 0,
    /// Operations that read the result.
    reads: u8 = 0,
};
/// Ids go on across windows, so an old mark in `g_freed` never fits a new result. The stream's mutex covers it.
var g_last_value: u32 = 0;
/// The id of each result whose array was freed. Any thread can free one.
var g_freed: [VALUES]std.atomic.Value(u32) = @splat(.init(0));

/// Fusions of all windows, for tests and diagnosis.
var g_fused: std.atomic.Value(u64) = .init(0);

pub fn fusedCount() u64 {
    return g_fused.load(.monotonic);
}

/// The array that held result `id` is gone: no handle, view or lazy value refers to it.
pub fn noteFreed(id: u32) void {
    g_freed[id % VALUES].store(id, .release);
}

const Op = struct {
    /// Result this operation writes, if it may be fused. 0 for none.
    value: u32 = 0,
    undeclared: bool = false,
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

    fn declares(self: *const Op, buf: usize) bool {
        for (self.refSlice()) |r| if (r.buf_raw == buf) return true;
        return false;
    }

    fn writes(self: *const Op, buf: usize) bool {
        for (self.refSlice()) |r| if (r.is_write and r.buf_raw == buf) return true;
        return false;
    }

    fn declare(self: *Op, r: wave.BufferRef) bool {
        if (self.n_refs == MAX_REFS) return false;
        self.refs[self.n_refs] = r;
        self.n_refs += 1;
        return true;
    }
};

/// The window whose encoder is open. The mlx_* ABI has one eager stream, and its mutex covers every call here.
var g_open: ?*Window = null;

const Alt = struct {
    /// Indices into `ops`: the stand-by, and the operations it replaces.
    op: u8,
    last: u8,
    /// The operations that make inputs of `last`, and the ids of their results.
    n: u8,
    src: [2]u8 = undefined,
    values: [2]u32 = undefined,

    fn has(self: *const Alt, op: u8) bool {
        return std.mem.indexOfScalar(u8, self.src[0..self.n], op) != null;
    }
};

pub const Window = struct {
    real: *const VTable,
    real_enc: *const RawEncVt,
    table: VTable,
    enc_table: RawEncVt,
    engine: *wave.WaveEngine,
    /// Operations held back. 0 is off, and the encoder keeps the backend's table. A stream that encodes eagerly sets it.
    cap: usize = 0,
    raw: ?*anyopaque = null,
    ops: [N_OPS]Op = @splat(.{}),
    /// Held operations in program order, then the free ones, then the `n_alts` stand-bys, as indices into `ops`.
    order: [N_OPS]u8 = undefined,
    alts: [MAX_ALTS]Alt = undefined,
    n_alts: usize = 0,
    /// The stand-by being recorded, as an index into `ops`.
    alt_rec: ?u8 = null,
    alt_ok: bool = false,
    values: [VALUES]Value = @splat(.{}),
    /// Operations with a `value`, held or being recorded. At 0 no read or write matters to a fusion.
    n_tagged: u32 = 0,
    held: usize = 0,
    /// The operation being recorded is `order[held]`; without one, encoder calls go straight to the backend.
    recording: bool = false,
    /// Where commands are recorded: the current operation, or its stand-by. It points into `ops`, so a window never moves.
    rec: *Op = undefined,
    /// The current operation went out directly, so the next one needs a barrier.
    spilled: bool = false,
    shared_mask: u32 = 0,
    /// Counters, for tests and diagnosis.
    n_ops: u64 = 0,
    n_barriers: u64 = 0,
    n_moved: u64 = 0,
    n_undeclared: u64 = 0,
    n_spilled: u64 = 0,
    n_fused: u64 = 0,
    n_alt_dropped: u64 = 0,

    pub fn init(self: *Window, real: *const VTable, engine: *wave.WaveEngine, cap: usize) void {
        const real_enc = RawEncVt.unwrap(real._raw_enc_vt);
        self.* = .{
            .real = real,
            .real_enc = real_enc,
            .table = real.*,
            .enc_table = real_enc.*,
            .engine = engine,
            .cap = @min(cap, MAX_CAP),
        };
        for (&self.order, 0..) |*o, i| o.* = @intCast(i);
        self.enc_table.encSetKernel = encSetKernel;
        self.enc_table.encSetBuffer = encSetBuffer;
        self.enc_table.encSetBuffers = null; // batched paths take the per-command calls instead
        self.enc_table.encReplayBatch = null;
        self.enc_table.encSetBytes = encSetBytes;
        self.enc_table.encSetSharedMem = encSetSharedMem;
        self.enc_table.encBarrier = encBarrier;
        self.enc_table.encLaunchBlocks = encLaunchBlocks;
        self.enc_table.encLaunchThreads = encLaunchThreads;
        self.enc_table.encEnd = encEnd;
        self.table._raw_enc_vt = self.enc_table.erase();
    }

    pub fn deinit(self: *Window) void {
        if (g_open == self) g_open = null;
    }

    /// Takes over a new encoder of the stream. Commands of an encoder that was dropped without `encEnd` are dropped too.
    pub fn open(self: *Window, enc: *root.ext.Encoder) void {
        if (self.cap == 0) return;
        self.raw = enc.raw;
        self.held = 0;
        self.n_alts = 0;
        self.alt_rec = null;
        self.n_tagged = 0;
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
        self.rec = op;
        op.n_cmds = 0;
        op.n_bytes = 0;
        op.n_refs = 0;
        op.has_barrier = false;
        op.value = 0;
        op.undeclared = false;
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
            self.real_enc.encSetSharedMem(self.raw.?, 0, slot);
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
                    op.undeclared = true;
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
        self.untag(op);
        self.spilled = true;
        self.n_spilled += 1;
    }

    pub const fenceForTest = if (@import("builtin").is_test) fence else {};

    /// A barrier that no declared access asked for.
    fn fence(self: *Window) void {
        self.real_enc.encBarrier(self.raw.?);
        self.engine.barrier_count += 1;
        self.engine.reset();
        self.n_barriers += 1;
    }

    // ── Fusion ───────────────────────────────────────────────────────────────

    /// The operation being recorded writes a result that may be fused away. Returns the result's id.
    pub fn tagValue(self: *Window) u32 {
        if (!self.recording) return 0;
        self.n_tagged += 1;
        g_last_value +%= 1;
        if (g_last_value == 0) g_last_value = 1;
        const id = g_last_value;
        self.values[id % VALUES] = .{ .id = id };
        self.rec.value = id;
        return id;
    }

    /// `op` is not held any more.
    fn untag(self: *Window, op: *Op) void {
        if (op.value == 0) return;
        op.value = 0;
        self.n_tagged -= 1;
    }

    /// An operation reads result `id`.
    pub fn noteRead(self: *Window, id: u32) void {
        const v = &self.values[id % VALUES];
        if (v.id == id) v.reads +|= 1;
    }

    fn heldPos(self: *const Window, op: u8) ?usize {
        return std.mem.indexOfScalar(u8, self.order[0..self.held], op);
    }

    fn heldValue(self: *const Window, id: u32) ?u8 {
        if (id == 0) return null;
        for (self.order[0..self.held]) |o| if (self.ops[o].value == id) return o;
        return null;
    }

    /// Starts recording a stand-by for the operation being recorded and for those that write results `ids`, which it reads.
    /// False if one of those was already sent. The caller encodes the stand-by next.
    pub fn beginAlt(self: *Window, enc: *root.ext.Encoder, ids: []const u32) bool {
        if (!self.recording or self.alt_rec != null or self.n_alts == MAX_ALTS) return false;
        const id = self.order[N_OPS - 1 - self.n_alts];
        const last = self.order[self.held];
        var a: Alt = .{ .op = id, .last = last, .n = @intCast(ids.len) };
        for (ids, 0..) |value, i| {
            a.src[i] = self.heldValue(value) orelse return false;
            a.values[i] = value;
        }
        if (ids.len == 2 and ids[0] == ids[1]) return false;
        const alt = &self.ops[id];
        alt.* = .{ .cmds = undefined, .bytes = undefined, .refs = undefined };
        // It reads what the others read, but not their results, and writes what the last one writes.
        for (a.src[0..a.n]) |o| {
            for (self.ops[o].refSlice()) |r| if (!r.is_write and !alt.declare(r)) return false;
        }
        // The result can have taken the buffer of an input that was freed since. Then only separate operations are right.
        for (self.ops[last].refSlice()) |r| if (r.is_write and alt.declares(r.buf_raw)) return false;
        for (self.ops[last].refSlice()) |r| {
            const made = for (a.src[0..a.n]) |o| {
                if (self.ops[o].writes(r.buf_raw)) break true;
            } else false;
            if ((r.is_write or !made) and !alt.declare(r)) return false;
        }
        self.alts[self.n_alts] = a;
        self.alt_rec = id;
        self.rec = alt;
        self.alt_ok = true;
        enc.invalidateCachedState();
        return true;
    }

    /// The stand-by is complete, or `ok` is false and it is dropped.
    pub fn endAlt(self: *Window, enc: *root.ext.Encoder, ok: bool) void {
        const alt = self.rec;
        self.rec = &self.ops[self.order[self.held]];
        self.alt_rec = null;
        const declared = for (alt.cmds[0..alt.n_cmds]) |c| switch (c) {
            .buffer => |b| if (!alt.declares(@intFromPtr(b.buf))) break false,
            .barrier => break false,
            else => {},
        } else true;
        if (ok and self.alt_ok and declared) self.n_alts += 1;
        enc.invalidateCachedState();
    }

    /// Puts each stand-by whose moment has come in the place of its last operation, and drops the others.
    ///
    /// The others then run later than recorded, so no operation between them and the last one may write what they read or
    /// touch what they write. Nobody may read their results but the last one: the arrays are freed, and it is the only
    /// operation that read them. A freed array cannot come back, so the answer does not change.
    fn tryFuse(self: *Window) void {
        var i: usize = 0;
        while (i < self.n_alts) {
            const a = self.alts[i];
            if (!self.stillHeld(a)) {
                self.n_alt_dropped += 1;
                self.dropAlt(i);
                continue;
            }
            const ready = for (a.values[0..a.n]) |v| {
                if (!self.unreadable(v)) break false;
            } else true;
            if (!ready or !self.canMove(a)) {
                i += 1;
                continue;
            }
            self.order[self.heldPos(a.last).?] = a.op;
            // The stand-by's own place at the end takes the last operation, so `dropAlt` frees that one.
            self.order[N_OPS - 1 - i] = a.last;
            self.untag(&self.ops[a.last]);
            for (a.src[0..a.n]) |o| {
                self.untag(&self.ops[o]);
                self.freeHeld(self.heldPos(o).?);
            }
            self.dropAlt(i);
            self.n_fused += 1;
            _ = g_fused.fetchAdd(1, .monotonic);
        }
    }

    /// The operations the stand-by was made for are all still held. The last one is sent after the others.
    fn stillHeld(self: *const Window, a: Alt) bool {
        for (a.src[0..a.n], a.values[0..a.n]) |o, v| if (self.ops[o].value != v) return false;
        return self.heldPos(a.last) != null;
    }

    fn unreadable(self: *const Window, id: u32) bool {
        const v = self.values[id % VALUES];
        return v.id == id and v.reads == 1 and g_freed[id % VALUES].load(.acquire) == id;
    }

    fn canMove(self: *const Window, a: Alt) bool {
        const last = &self.ops[a.last];
        if (last.undeclared or last.has_barrier) return false;
        for (a.src[0..a.n]) |o| {
            const src = &self.ops[o];
            if (src.undeclared or src.has_barrier) return false;
            for (self.order[self.heldPos(o).? + 1 .. self.heldPos(a.last).?]) |between| {
                if (!a.has(between) and wave.opsConflict(self.ops[between].refSlice(), src.refSlice())) return false;
            }
        }
        return true;
    }

    /// Takes the operation at `pos` out of the held ones without sending it. Nothing is being recorded at that time.
    fn freeHeld(self: *Window, pos: usize) void {
        const id = self.order[pos];
        self.held -= 1;
        std.mem.copyForwards(u8, self.order[pos..self.held], self.order[pos + 1 .. self.held + 1]);
        self.order[self.held] = id;
    }

    /// Stand-by `i` is not needed any more. The free operations before the stand-bys take its place.
    fn dropAlt(self: *Window, i: usize) void {
        self.n_alts -= 1;
        if (i != self.n_alts) {
            self.alts[i] = self.alts[self.n_alts];
            std.mem.swap(u8, &self.order[N_OPS - 1 - i], &self.order[N_OPS - 1 - self.n_alts]);
        }
    }

    fn emitNext(self: *Window) void {
        if (self.n_alts > 0) self.tryFuse();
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
        self.untag(&self.ops[id]);
    }

    fn emit(self: *Window, op: *const Op) void {
        const raw = self.raw.?;
        if (self.engine.prepareOp(op.refSlice())) {
            self.real_enc.encBarrier(raw);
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
            .kernel => |k| self.real_enc.encSetKernel(raw, k),
            .buffer => |b| self.real_enc.encSetBuffer(raw, b.buf, b.offset, b.slot),
            .bytes => |b| self.real_enc.encSetBytes(raw, op.bytes[b.start..].ptr, b.len, b.slot),
            .shared => |s| {
                self.real_enc.encSetSharedMem(raw, s.len, s.slot);
                const bit = @as(u32, 1) << @intCast(s.slot);
                if (s.len > 0) self.shared_mask |= bit else self.shared_mask &= ~bit;
            },
            .barrier => self.real_enc.encBarrier(raw),
            .blocks => |d| self.real_enc.encLaunchBlocks(raw, d.grid, d.block),
            .threads => |d| self.real_enc.encLaunchThreads(raw, d.grid, d.block),
        };
    }

    /// A stand-by that does not fit a record is never sent. True: the command must not go to the backend either.
    fn failAlt(self: *Window) bool {
        self.alt_ok = false;
        return true;
    }

    /// False if the command must go to the backend now.
    fn record(self: *Window, cmd: Cmd) bool {
        if (!self.recording) return false;
        const op = self.rec;
        if (op.n_cmds == MAX_CMDS) {
            if (self.alt_rec != null) return self.failAlt();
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
    if (RawEncVt.unwrap(enc.vt._raw_enc_vt).encEnd != &encEnd) return null;
    return windowOf(enc.raw orelse return null);
}

fn windowOf(enc: *anyopaque) *Window {
    const w = g_open.?;
    if (w.raw != enc) @panic("order window: commands for another encoder");
    return w;
}

fn encSetKernel(enc: *anyopaque, kernel: *anyopaque) void {
    const w = windowOf(enc);
    if (!w.record(.{ .kernel = kernel })) w.real_enc.encSetKernel(enc, kernel);
}

fn encSetBuffer(enc: *anyopaque, buf: *anyopaque, offset: usize, slot: u32) void {
    const w = windowOf(enc);
    if (!w.record(.{ .buffer = .{ .buf = buf, .offset = offset, .slot = slot } })) w.real_enc.encSetBuffer(enc, buf, offset, slot);
}

fn encSetBytes(enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void {
    const w = windowOf(enc);
    if (w.recording) {
        const op = w.rec;
        const start = std.mem.alignForward(usize, op.n_bytes, 16);
        if (start + len > MAX_BYTES) {
            if (w.alt_rec != null) {
                _ = w.failAlt();
                return;
            }
            w.spill();
        } else if (w.record(.{ .bytes = .{ .start = start, .len = len, .slot = slot } })) {
            @memcpy(op.bytes[start..][0..len], @as([*]const u8, @ptrCast(ptr))[0..len]);
            op.n_bytes = start + len;
            return;
        }
    }
    w.real_enc.encSetBytes(enc, ptr, len, slot);
}

fn encSetSharedMem(enc: *anyopaque, len: usize, slot: u32) void {
    const w = windowOf(enc);
    if (w.record(.{ .shared = .{ .len = len, .slot = slot } })) return;
    w.real_enc.encSetSharedMem(enc, len, slot);
    const bit = @as(u32, 1) << @intCast(slot);
    if (len > 0) w.shared_mask |= bit else w.shared_mask &= ~bit;
}

fn encBarrier(enc: *anyopaque) void {
    const w = windowOf(enc);
    if (!w.record(.barrier)) w.real_enc.encBarrier(enc);
}

fn encLaunchBlocks(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    const w = windowOf(enc);
    if (!w.record(.{ .blocks = .{ .grid = grid, .block = block } })) w.real_enc.encLaunchBlocks(enc, grid, block);
}

fn encLaunchThreads(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    const w = windowOf(enc);
    if (!w.record(.{ .threads = .{ .grid = grid, .block = block } })) w.real_enc.encLaunchThreads(enc, grid, block);
}

fn encEnd(enc: *anyopaque) void {
    const w = windowOf(enc);
    w.flush();
    w.raw = null;
    g_open = null;
    w.real_enc.encEnd(enc);
}
