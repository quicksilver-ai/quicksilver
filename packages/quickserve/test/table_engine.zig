// SPDX-License-Identifier: Apache-2.0
//! An engine library for `scripts/test-qsrv-kl-eval.py`: a small model on quickengine's own runtime, which also writes
//! the prompt logits. The weights are one table, `weights.bin` in the model folder: a row of `VOCAB` f32 scores for each
//! input token. The scores after a token are the table's row of that token.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const qe = @import("quickengine");

const VOCAB = 16;
/// Shorter than the test's prompt, so that the runtime reads and dumps it in several parts.
const CHUNK = 5;

const Table = [VOCAB][VOCAB]f32;

const Model = struct {
    table: Table = undefined,
    busy: bool = false,
    generation: u32 = 1,
};

/// One process opens one model.
var g_model: Model = .{};

fn self(model: *anyopaque) *Model {
    return @ptrCast(@alignCast(model));
}

fn probe(_: qe.Str, _: qe.Str, _: *qe.Verdict) callconv(.c) bool {
    return true;
}

fn loadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
    bytes.* = @sizeOf(Table);
    return .ok;
}

fn readTable(dir: []const u8, out: *Table) !void {
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    defer arena.deinit();
    const path = try std.fs.path.join(arena.allocator(), &.{ dir, "weights.bin" });
    const bytes = try fsopen.readAlloc(arena.allocator(), fsopen.CWD, path, .{ .source = .typed, .max_bytes = @sizeOf(Table) });
    if (bytes.len != @sizeOf(Table)) return error.WrongSize;
    @memcpy(std.mem.asBytes(out), bytes);
}

fn open(o: *const qe.Open, info: *qe.QsModelInfo, why: *qe.Verdict) callconv(.c) ?*anyopaque {
    g_model = .{};
    readTable(o.model_dir.slice(), &g_model.table) catch |err| {
        why.* = .named(.failed, @errorName(err));
        return null;
    };
    info.* = .{ .vocab_size = VOCAB, .context_window = 64, .prefill_chunk_size = CHUNK };
    return &g_model;
}

fn close(_: *anyopaque) callconv(.c) void {}

fn allocSlot(model: *anyopaque, _: u64, _: qe.Span(u32), _: *const qe.CacheHint, slot: *u64, cached: *u32) callconv(.c) qe.Verdict {
    const m = self(model);
    if (m.busy) return .refuse(.busy, "the table model has one slot");
    m.busy = true;
    slot.* = @as(u64, m.generation) << 32;
    cached.* = 0;
    return .ok;
}

fn freeSlot(model: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {
    self(model).busy = false;
    self(model).generation += 1;
}

fn rewindSlot(_: *anyopaque, _: u64, _: u32) callconv(.c) qe.Verdict {
    return .ok;
}

/// One row of scores for each token, or for the last one only if the buffer has no room for more.
fn score(m: *const Model, tokens: []const u32, scores: []f32, written: *usize) qe.Verdict {
    if (tokens.len == 0 or scores.len < VOCAB) return .refuse(.failed, "no room for a row of scores");
    const rows = if (scores.len >= tokens.len * VOCAB) tokens else tokens[tokens.len - 1 ..];
    for (rows, 0..) |token, i| {
        if (token >= VOCAB) return .refuse(.failed, "the token is outside the vocabulary");
        @memcpy(scores[i * VOCAB ..][0..VOCAB], &m.table[token]);
    }
    written.* = rows.len * VOCAB;
    return .ok;
}

fn prefill(model: *anyopaque, _: u64, tokens: qe.Span(u32), _: u32, _: bool, scores: ?[*]f32, cap: usize, written: *usize) callconv(.c) qe.Verdict {
    written.* = 0;
    const buffer = scores orelse return .ok;
    return score(self(model), tokens.slice(), buffer[0..cap], written);
}

fn decodeStep(model: *anyopaque, _: qe.Span(u64), tokens: qe.Span(u32), scores: [*]f32, cap: usize, written: *usize) callconv(.c) qe.Verdict {
    return score(self(model), tokens.slice(), scores[0..cap], written);
}

fn memoryStats(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
    out.* = .{ .active = @sizeOf(Table), .peak = @sizeOf(Table) };
}

const vtable: qe.QsModelVtable = .{
    .name = qe.QsModelVtable.encodeName("table"),
    .model_version = qe.QsModelVtable.encodeVersion("0.1.0"),
    .probe = probe,
    .load_bytes = loadBytes,
    .open = open,
    .close = close,
    .alloc_slot = allocSlot,
    .free_slot = freeSlot,
    .rewind_slot = rewindSlot,
    .prefill = prefill,
    .decode_step = decodeStep,
    .memory_stats = memoryStats,
};

fn register() callconv(.c) void {
    if (qe.qs_engine_register_model(&vtable) != qe.QS_ENGINE_OK)
        std.debug.print("table engine: {s}\n", .{qe.lastRegisterError()});
}

const init_section = if (builtin.os.tag == .macos) "__DATA,__mod_init_func" else ".init_array";

/// The system runs `register` when qsrv loads this library.
export const table_engine_init: *const fn () callconv(.c) void linksection(init_section) = &register;
