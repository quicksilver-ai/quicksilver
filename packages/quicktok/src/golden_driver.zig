// SPDX-License-Identifier: Apache-2.0

//! NDJSON golden-test driver CLI for pure-Zig `packages/quicktok`.
//!
//! Invoked by `scripts/quicktok/gen_golden.py --driver <path>` to verify exact
//! byte/ID parity against HuggingFace `tokenizers` and `transformers` without
//! any C-ABI or FFI layer.
//!
//! Protocol: one JSON request object per line on stdin, one JSON response object
//! per line on stdout. Commands:
//! - `{"op":"open_tokenizer","model_dir":"..."}`
//! - `{"op":"vocab_size","with_added":true}`
//! - `{"op":"encode","text":"...","add_special_tokens":false,"encode_special_tokens":false}`
//! - `{"op":"decode","ids":[...],"skip_special_tokens":false}`
//! - `{"op":"decode_stream","ids":[...],"skip_special_tokens":false}`
//! - `{"op":"normalize","raw_request":"..."}`
//! - `{"op":"open_template","model_dir":"...","variant":null}`
//! - `{"op":"render","normalized_request":"...","now_unix":1700000000}`

const std = @import("std");
const qt = @import("quicktok");

const Allocator = std.mem.Allocator;

fn writeResponse(writer: *std.Io.Writer, allocator: Allocator, val: std.json.Value) !void {
    const encoded = try std.json.Stringify.valueAlloc(allocator, val, .{});
    defer allocator.free(encoded);
    try writer.writeAll(encoded);
    try writer.writeByte('\n');
    try writer.flush();
}

fn writeError(writer: *std.Io.Writer, allocator: Allocator, err: anyerror) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const detail = qt.lastErrorAlloc(aa) catch "";
    var obj: std.json.ObjectMap = .empty;
    try obj.put(aa, "ok", .{ .bool = false });
    try obj.put(aa, "error", .{ .string = @errorName(err) });
    try obj.put(aa, "detail", .{ .string = detail });
    try writeResponse(writer, allocator, .{ .object = obj });
}

fn handleLine(
    io: std.Io,
    gpa: Allocator,
    writer: *std.Io.Writer,
    tok_slot: *?qt.Tokenizer,
    tpl_slot: *?qt.Template,
    line: []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, aa, line, .{}) catch |err| {
        try writeError(writer, gpa, err);
        return;
    };
    if (parsed != .object) {
        try writeError(writer, gpa, error.InvalidArg);
        return;
    }
    const req = parsed.object;
    const op_val = req.get("op") orelse {
        try writeError(writer, gpa, error.InvalidArg);
        return;
    };
    if (op_val != .string) {
        try writeError(writer, gpa, error.InvalidArg);
        return;
    }
    const op = op_val.string;

    if (std.mem.eql(u8, op, "open_tokenizer")) {
        const dir_val = req.get("model_dir") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (dir_val != .string) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        if (tok_slot.*) |*prev| {
            prev.deinit();
            tok_slot.* = null;
        }
        tok_slot.* = qt.Tokenizer.openModelDir(io, gpa, dir_val.string) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "vocab_size")) {
        const tok = &(tok_slot.* orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        });
        const with_added = if (req.get("with_added")) |v| (v == .bool and v.bool) else true;
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try obj.put(aa, "vocab_size", .{ .integer = tok.vocabSize(with_added) });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "encode")) {
        const tok = &(tok_slot.* orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        });
        const text_v = req.get("text") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        const add_v = req.get("add_special_tokens") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        const enc_v = req.get("encode_special_tokens") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (text_v != .string or add_v != .bool or enc_v != .bool) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        const ids = tok.encodeAlloc(aa, text_v.string, .{
            .add_special_tokens = add_v.bool,
            .encode_special_tokens = enc_v.bool,
        }) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        var arr = std.json.Array.init(aa);
        try arr.ensureTotalCapacity(ids.len);
        for (ids) |id| arr.appendAssumeCapacity(.{ .integer = id });
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try obj.put(aa, "ids", .{ .array = arr });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "decode")) {
        const tok = &(tok_slot.* orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        });
        const ids_v = req.get("ids") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        const skip_v = req.get("skip_special_tokens") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (ids_v != .array or skip_v != .bool) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        const ids = try aa.alloc(u32, ids_v.array.items.len);
        for (ids_v.array.items, 0..) |iv, idx| {
            if (iv != .integer or iv.integer < 0 or iv.integer > std.math.maxInt(u32)) {
                try writeError(writer, gpa, error.InvalidArg);
                return;
            }
            ids[idx] = @intCast(iv.integer);
        }
        const text = tok.decodeAlloc(aa, ids, skip_v.bool) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try obj.put(aa, "text", .{ .string = text });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "decode_stream")) {
        const tok = &(tok_slot.* orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        });
        const ids_v = req.get("ids") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        const skip_v = req.get("skip_special_tokens") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (ids_v != .array or skip_v != .bool) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        var stream = tok.newDecodeStream(skip_v.bool) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        defer stream.deinit();

        var deltas = std.json.Array.init(aa);
        try deltas.ensureTotalCapacity(ids_v.array.items.len);
        for (ids_v.array.items) |iv| {
            if (iv != .integer or iv.integer < 0 or iv.integer > std.math.maxInt(u32)) {
                try writeError(writer, gpa, error.InvalidArg);
                return;
            }
            const step_opt = stream.step(@intCast(iv.integer)) catch |err| {
                try writeError(writer, gpa, err);
                return;
            };
            const d = if (step_opt) |s| try aa.dupe(u8, s) else "";
            deltas.appendAssumeCapacity(.{ .string = d });
        }
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try obj.put(aa, "deltas", .{ .array = deltas });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "normalize")) {
        const raw_v = req.get("raw_request") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (raw_v != .string) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        const norm = qt.normalizeChatRequestAlloc(aa, raw_v.string) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try obj.put(aa, "normalized", .{ .string = norm });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "open_template")) {
        const dir_val = req.get("model_dir") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (dir_val != .string) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        const variant: ?[]const u8 = if (req.get("variant")) |vv| switch (vv) {
            .null => null,
            .string => |s| s,
            else => {
                try writeError(writer, gpa, error.InvalidArg);
                return;
            },
        } else null;
        if (tpl_slot.*) |*prev| {
            prev.deinit();
            tpl_slot.* = null;
        }
        tpl_slot.* = qt.Template.openModelDir(gpa, dir_val.string, variant) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "render")) {
        const tpl = &(tpl_slot.* orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        });
        const req_v = req.get("normalized_request") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (req_v != .string) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        const now_unix: ?i64 = if (req.get("now_unix")) |nv| switch (nv) {
            .null => null,
            .integer => |n| n,
            else => {
                try writeError(writer, gpa, error.InvalidArg);
                return;
            },
        } else null;
        const rendered = tpl.renderAlloc(aa, req_v.string, now_unix) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try obj.put(aa, "rendered", .{ .string = rendered });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else if (std.mem.eql(u8, op, "render_encode_spans")) {
        const tok = &(tok_slot.* orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        });
        const tpl = &(tpl_slot.* orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        });
        const req_v = req.get("normalized_request") orelse {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        };
        if (req_v != .string) {
            try writeError(writer, gpa, error.InvalidArg);
            return;
        }
        const now_unix: ?i64 = if (req.get("now_unix")) |nv| switch (nv) {
            .null => null,
            .integer => |n| n,
            else => {
                try writeError(writer, gpa, error.InvalidArg);
                return;
            },
        } else null;
        const add_sp = if (req.get("add_special_tokens")) |v| (v == .bool and v.bool) else false;
        var spans = tpl.renderSpansAlloc(gpa, req_v.string, now_unix) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        defer spans.deinit(gpa);
        const ids = tok.encodeSpansAlloc(gpa, &spans, .{
            .add_special_tokens = add_sp,
            .encode_special_tokens = false,
        }) catch |err| {
            try writeError(writer, gpa, err);
            return;
        };
        defer gpa.free(ids);
        var id_arr = std.json.Array.init(aa);
        try id_arr.ensureTotalCapacity(ids.len);
        for (ids) |id| id_arr.appendAssumeCapacity(.{ .integer = id });
        var obj: std.json.ObjectMap = .empty;
        try obj.put(aa, "ok", .{ .bool = true });
        try obj.put(aa, "rendered", .{ .string = spans.bytes });
        try obj.put(aa, "ids", .{ .array = id_arr });
        try writeResponse(writer, gpa, .{ .object = obj });
    } else {
        try writeError(writer, gpa, error.InvalidArg);
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var tok_slot: ?qt.Tokenizer = null;
    defer if (tok_slot) |*t| t.deinit();
    var tpl_slot: ?qt.Template = null;
    defer if (tpl_slot) |*t| t.deinit();

    var rbuf: [64 * 1024]u8 = undefined;
    var stdin_reader = std.Io.File.stdin().reader(io, &rbuf);
    var wbuf: [64 * 1024]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writerStreaming(io, &wbuf);

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(gpa);

    while (true) {
        line_buf.clearRetainingCapacity();
        while (true) {
            const b = stdin_reader.interface.takeByte() catch |err| switch (err) {
                error.EndOfStream => {
                    if (line_buf.items.len > 0) {
                        try handleLine(io, gpa, &stdout_writer.interface, &tok_slot, &tpl_slot, line_buf.items);
                    }
                    return;
                },
                else => return err,
            };
            if (b == '\n') break;
            if (b != '\r') try line_buf.append(gpa, b);
        }
        const trimmed = std.mem.trim(u8, line_buf.items, " \t");
        if (trimmed.len == 0) continue;
        try handleLine(io, gpa, &stdout_writer.interface, &tok_slot, &tpl_slot, trimmed);
    }
}
