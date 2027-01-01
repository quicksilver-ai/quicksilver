// SPDX-License-Identifier: Apache-2.0

//! Measures the token table and the mask with the tokenizer of a real model, without the model.
//! Usage: quickgrammar-bench <folder with the tokenizer> <number of logits>

const std = @import("std");
const quicktok = @import("quicktok");
const quickgrammar = @import("quickgrammar");

const Allocator = std.mem.Allocator;
const token_mask = quickgrammar.token_mask;
const json_schema = quickgrammar.json_schema;

const Case = struct { name: []const u8, schema: []const u8, doc: []const u8 };

const cases = [_]Case{
    .{
        .name = "any object",
        .schema = "{\"type\":\"object\",\"additionalProperties\":true}",
        .doc = "{\"title\": \"Two words \\u00e9 \\n and more\", \"n\": [1, -2.5e3, true, null], \"in\": {\"a\": {\"b\": []}}}",
    },
    .{
        .name = "fixed fields",
        .schema =
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},
        \\ "color":{"enum":["red","green","blue"]},"tags":{"type":"array","items":{"type":"string"}}},
        \\ "required":["name","age","color","tags"],"additionalProperties":false}
        ,
        .doc = "{\"name\": \"Ada Lovelace\", \"age\": 36, \"color\": \"green\", \"tags\": [\"math\", \"code\"]}",
    },
    .{
        .name = "bounded strings",
        .schema =
        \\{"type":"object","properties":{"s":{"type":"string","minLength":2,"maxLength":40}},
        \\ "required":["s"],"additionalProperties":false}
        ,
        .doc = "{\"s\": \"each room left has its own cached set\"}",
    },
};

/// Counts the live bytes of the allocations under it, and the most there were.
const Counting = struct {
    child: Allocator,
    live: usize = 0,
    peak: usize = 0,

    fn allocator(self: *Counting) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn moved(self: *Counting, old: usize, new: usize) void {
        self.live = self.live - old + new;
        self.peak = @max(self.peak, self.live);
    }
    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        const p = self.child.rawAlloc(len, al, ra) orelse return null;
        self.moved(0, len);
        return p;
    }
    fn resize(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, len: usize, ra: usize) bool {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        if (!self.child.rawResize(mem, al, len, ra)) return false;
        self.moved(mem.len, len);
        return true;
    }
    fn remap(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        const p = self.child.rawRemap(mem, al, len, ra) orelse return null;
        self.moved(mem.len, len);
        return p;
    }
    fn free(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, ra: usize) void {
        const self: *Counting = @ptrCast(@alignCast(ctx));
        self.child.rawFree(mem, al, ra);
        self.live -= mem.len;
    }
};

fn nowNs(io: std.Io) u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

fn us(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1000;
}

/// The mask before every byte of the document. A run begins with an empty cache only if the table is new.
fn measure(io: std.Io, gpa: Allocator, out: *std.Io.Writer, table: *const quickgrammar.TokenTable, case: Case, mask: []bool, round: []const u8) !void {
    const parsed = try quicktok.json.parseFromSlice(std.json.Value, gpa, case.schema, .{});
    defer parsed.deinit();
    const t0 = nowNs(io);
    var schema = try json_schema.parse(gpa, parsed.value);
    defer schema.deinit();
    const compile_ns = nowNs(io) - t0;
    var grammar = try token_mask.Grammar.init(gpa, &schema);
    defer grammar.deinit();

    const times = try gpa.alloc(u64, case.doc.len);
    defer gpa.free(times);
    var worst: usize = 0;
    for (case.doc, times, 0..) |byte, *t, i| {
        const start = nowNs(io);
        const r = token_mask.buildMask(&grammar, &table.tokens, mask);
        t.* = nowNs(io) - start;
        if (r.allowed == 0) return error.NoTokenFits;
        if (t.* > times[worst]) worst = i;
        if (!grammar.acceptByte(byte)) return error.DocumentRefused;
    }
    if (!grammar.isComplete()) return error.DocumentNotComplete;
    const worst_ns = times[worst];
    std.mem.sort(u64, times, {}, std.sort.asc(u64));
    try out.print("MASK schema=\"{s}\" round={s} steps={d} median_us={d:.1} p90_us={d:.1} worst_us={d:.1} worst_after=\"{s}\" compile_us={d:.1}\n", .{
        case.name,                    round,                         times.len,
        us(times[times.len / 2]),     us(times[times.len * 9 / 10]), us(worst_ns),
        case.doc[worst -| 12..worst], us(compile_ns),
    });
}

fn tokenTexts(a: Allocator, tok: *const quicktok.Tokenizer, rows: usize) ![]?[]const u8 {
    const texts = try a.alloc(?[]const u8, rows);
    for (texts, 0..) |*text, id| text.* = try tok.decodeTokenRawBytesAlloc(a, @intCast(id));
    for (try tok.addedTokensAlloc(a)) |added| if (added.id < rows) {
        texts[added.id] = null;
    };
    return texts;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    const dir = args.next() orelse return error.MissingFolder;
    const rows = try std.fmt.parseInt(usize, args.next() orelse return error.MissingRows, 10);

    var buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buf);
    const out = &stdout.interface;

    const t0 = nowNs(io);
    var tok = try quicktok.Tokenizer.openModelDir(io, gpa, dir);
    defer tok.deinit();
    const t1 = nowNs(io);
    var counting: Counting = .{ .child = gpa };
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const texts = try tokenTexts(arena.allocator(), &tok, rows);
    const table = try quickgrammar.TokenTable.create(counting.allocator(), texts, rows);
    defer table.destroy(counting.allocator());
    const t2 = nowNs(io);
    try out.print("TABLE rows={d} tokenizer_ms={d:.1} table_ms={d:.1} held_bytes={d} peak_bytes={d}\n", .{
        rows, us(t1 - t0) / 1000, us(t2 - t1) / 1000, counting.live, counting.peak,
    });

    const mask = try gpa.alloc(bool, rows);
    defer gpa.free(mask);
    for ([_][]const u8{ "first", "second" }) |round| {
        for (cases) |case| try measure(io, gpa, out, table, case, mask, round);
    }
    try out.flush();
}
