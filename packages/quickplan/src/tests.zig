// SPDX-License-Identifier: Apache-2.0
//! Unit tests of the memory plan.

const std = @import("std");
const qp = @import("quickplan");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const expectEqualStrings = std.testing.expectEqualStrings;

const KIB: u64 = 1024;
const MAX = std.math.maxInt(u64);

test "quickplan: an arena has at least one page and whole pages, for each page size" {
    for ([_]u64{ 4 * KIB, 16 * KIB }) |page| {
        try expectEqual(page, qp.arenaBytes(0, page).?);
        try expectEqual(page, qp.arenaBytes(1, page).?);
        try expectEqual(page, qp.arenaBytes(page, page).?);
        try expectEqual(2 * page, qp.arenaBytes(page + 1, page).?);
        try expectEqual(@as(?u64, null), qp.arenaBytes(MAX, page));
    }
    try expectEqual(@as(?u64, null), qp.arenaBytes(100, 0));
    try expectEqual(@as(?u64, null), qp.arenaBytes(100, 300));
}

test "quickplan: slots start at 256 bytes and have at least 16" {
    var layout: qp.Layout = .{};
    try expectEqual(@as(u64, 0), layout.place(4).?);
    try expectEqual(@as(u64, 16), layout.end);
    try expectEqual(@as(u64, 256), layout.place(256).?);
    try expectEqual(@as(u64, 512), layout.place(257).?);
    try expectEqual(@as(u64, 769), layout.end);
    try expectEqual(@as(u64, 1024), layout.place(0).?);

    // A slot that does not fit leaves the layout as it was.
    const before = layout.end;
    try expectEqual(@as(?u64, null), layout.place(MAX));
    try expectEqual(before, layout.end);
}

test "quickplan: no budget and an empty budget are different" {
    var buf: qp.MessageBuffer = undefined;
    try expectEqual(@as(?u64, null), qp.budgetFromOpen(0));
    try expectEqual(@as(?u64, 5), qp.budgetFromOpen(5));

    try expect(qp.fits(MAX, null) and qp.fits(0, 0) and qp.fits(100, 100));
    try expect(!qp.fits(1, 0) and !qp.fits(101, 100));
    try expect(qp.overBudget(.before_open, MAX, null, &buf) == null);
    try expect(qp.overBudget(.before_open, 0, 0, &buf) == null);
    try expect(qp.overBudget(.before_open, 1, 0, &buf) != null);

    try expect(qp.overBudget(.before_open, 100, 100, &buf) == null);
}

test "quickplan: the refusal gives both sizes in GiB, and they always differ" {
    const gib: u64 = 1 << 30;
    var buf: qp.MessageBuffer = undefined;
    try expectEqualStrings("the model needs 40.50 GiB of memory, but the limit is 32.00 GiB", qp.overBudget(.before_open, 40 * gib + gib / 2, 32 * gib, &buf).?);
    try expectEqualStrings("the loaded model holds 40.50 GiB of memory, but the limit is 32.00 GiB", qp.overBudget(.after_open, 40 * gib + gib / 2, 32 * gib, &buf).?);

    // One byte too much, with the limit on a hundredth of a GiB and just below one.
    try expectEqualStrings("the model needs 32.01 GiB of memory, but the limit is 32.00 GiB", qp.overBudget(.before_open, 32 * gib + 1, 32 * gib, &buf).?);
    try expectEqualStrings("the model needs 32.00 GiB of memory, but the limit is 31.99 GiB", qp.overBudget(.before_open, 32 * gib, 32 * gib - 1, &buf).?);
}

test "quickplan: the budget after weights and scratch stops at 0 and never wraps" {
    try expectEqual(@as(?u64, null), qp.budgetAfter(null, 80, 12));
    try expectEqual(@as(?u64, 8), qp.budgetAfter(100, 80, 12));
    try expectEqual(@as(?u64, 0), qp.budgetAfter(100, 90, 12));
    try expectEqual(@as(?u64, 0), qp.budgetAfter(100, MAX, MAX));
    try expectEqual(@as(?u64, 0), qp.budgetAfter(0, 0, 0));
}

test "quickplan: one clamped context length" {
    try expectEqual(@as(u32, 4096), qp.contextLength(8192, 4096));
    try expectEqual(@as(u32, 2048), qp.contextLength(2048, 4096));
    try expectEqual(@as(u32, 8192), qp.contextLength(8192, 0));
    try expectEqual(@as(u32, 32768), qp.contextLength(0, 0));
    try expectEqual(@as(u32, 32768), qp.contextLength(0, 262144));
    try expectEqual(@as(u32, 4096), qp.contextLength(0, 4096));
}

const Example = struct {
    plan: qp.MemoryPlan,
    weights: qp.PartId,
    scratch: qp.PartId,
    turn: qp.PartId,
    rows: qp.PartId,
    staging: qp.PartId,

    /// 5 + 1 pages of GPU memory, 2 pages of cache, 100 bytes of rows and 7 bytes of other host memory.
    fn init(page: u64, shared_memory: bool) !Example {
        var plan = try qp.MemoryPlan.init(page, shared_memory);
        const ex: Example = .{
            .weights = try plan.addPart("weights", .gpu),
            .scratch = try plan.addPart("scratch", .gpu),
            .turn = try plan.addPart("kept turn", .gpu_cache),
            .rows = try plan.addPart("row cache", .host_budget),
            .staging = try plan.addPart("staging", .host),
            .plan = undefined,
        };
        try plan.add(ex.weights, page + 1); // two files, 2 + 3 pages
        try plan.add(ex.weights, 2 * page + 1);
        try plan.add(ex.scratch, 1);
        try plan.add(ex.turn, 2 * page);
        try plan.add(ex.rows, 100);
        try plan.add(ex.staging, 7);
        var out = ex;
        out.plan = plan;
        return out;
    }

    fn reserve(self: *const Example) !qp.Reserved {
        var got = self.plan.count();
        try got.add(self.weights, 2 * self.plan.page);
        try got.add(self.weights, 3 * self.plan.page);
        try got.add(self.scratch, self.plan.page);
        try got.add(self.turn, 2 * self.plan.page);
        return got;
    }
};

test "quickplan: each allocation is rounded on its own, and host memory is not rounded" {
    for ([_]u64{ 4 * KIB, 16 * KIB }) |page| {
        const ex = try Example.init(page, true);
        try expectEqual(5 * page, ex.plan.slice()[0].bytes);
        try expectEqual(@as(u64, 100), ex.plan.slice()[3].bytes);
        try expectEqual(8 * page + 100, ex.plan.loadBytes());
        try expectEqual(@as(u64, 7), ex.plan.hostBytes());
    }
}

test "quickplan: host_budget counts only if GPU and host share memory" {
    const ex = try Example.init(4 * KIB, false);
    try expectEqual(8 * 4 * KIB, ex.plan.loadBytes());
    try expectEqual(@as(u64, 107), ex.plan.hostBytes());
}

test "quickplan: memory_stats add up to the plan, and trim lowers only the cache" {
    const page = 4 * KIB;
    const ex = try Example.init(page, true);

    const held = ex.plan.stats(true);
    try expectEqual(2 * page, held.cache);
    try expectEqual(ex.plan.loadBytes(), held.peak);
    try expectEqual(held.peak, held.reserved());

    const trimmed = ex.plan.stats(false);
    try expectEqual(@as(u64, 0), trimmed.cache);
    try expectEqual(held.active, trimmed.active);
    try expectEqual(held.peak, trimmed.peak);
    try expectEqual(held.peak - 2 * page, trimmed.reserved());
}

test "quickplan: the budget check uses the same total as load_bytes" {
    const ex = try Example.init(4 * KIB, true);
    var buf: qp.MessageBuffer = undefined;
    try expect(ex.plan.overBudgetBeforeOpen(null, &buf) == null);
    try expect(ex.plan.overBudgetBeforeOpen(ex.plan.loadBytes(), &buf) == null);
    try expect(ex.plan.overBudgetBeforeOpen(ex.plan.loadBytes() - 1, &buf) != null);
}

test "quickplan: the check after loading names the part that differs" {
    for ([_]u64{ 4 * KIB, 16 * KIB }) |page| {
        const ex = try Example.init(page, true);
        const same = try ex.reserve();
        try expect(ex.plan.verify(&same) == null);

        // Too much and too little are both refused, in GPU and in cache parts.
        var more = same;
        try more.add(ex.scratch, 1);
        const m = ex.plan.verify(&more) orelse return error.TestUnexpectedResult;
        try expectEqualStrings("scratch", m.part);
        try expectEqual(page, m.planned);
        try expectEqual(2 * page, m.reserved);

        var less = ex.plan.count();
        try less.add(ex.weights, 5 * page);
        try less.add(ex.scratch, page);
        const missing = ex.plan.verify(&less) orelse return error.TestUnexpectedResult;
        try expectEqualStrings("kept turn", missing.part);
    }

    var buf: qp.MessageBuffer = undefined;
    const m: qp.Mismatch = .{ .part = "scratch", .planned = 4096, .reserved = 8192 };
    try expectEqualStrings("scratch: reserved 8192 bytes, but the memory plan has 4096 bytes", m.message(&buf));
}

test "quickplan: the longest messages fit in the buffer" {
    var buf: qp.MessageBuffer = undefined;
    const name: [qp.MAX_NAME_BYTES]u8 = @splat('n');
    const m: qp.Mismatch = .{ .part = &name, .planned = MAX, .reserved = MAX };
    try expect(std.mem.endsWith(u8, m.message(&buf), "bytes"));
    try expectEqualStrings("the loaded model holds 17179869184.00 GiB of memory, but the limit is 17179869183.99 GiB", qp.overBudget(.after_open, MAX, MAX - 1, &buf).?);
}

test "quickplan: a wrong plan is refused and stays unchanged" {
    try expectError(error.InvalidPageSize, qp.MemoryPlan.init(0, true));
    try expectError(error.InvalidPageSize, qp.MemoryPlan.init(300, true));

    var plan = try qp.MemoryPlan.init(4 * KIB, true);
    const weights = try plan.addPart("weights", .gpu);
    const host = try plan.addPart("host", .host);
    try expectError(error.InvalidPartName, plan.addPart("weights", .host));
    try expectError(error.InvalidPartName, plan.addPart("", .gpu));
    const long: [qp.MAX_NAME_BYTES + 1]u8 = @splat('n');
    try expectError(error.InvalidPartName, plan.addPart(&long, .gpu));
    try expectError(error.UnknownPart, plan.add(.{ .index = 2 }, 1));

    try plan.add(host, MAX - 8 * KIB);
    try plan.add(weights, 1);
    try expectError(error.SizeOverflow, plan.add(weights, 4 * KIB + 1));
    try expectError(error.SizeOverflow, plan.add(weights, MAX));
    try expectEqual(4 * KIB, plan.loadBytes());

    var got = plan.count();
    try expectError(error.UnknownPart, got.add(.{ .index = qp.MAX_PARTS }, 1));
    try expectError(error.SizeOverflow, got.add(weights, MAX));

    const names = "abcdefghijklmnop";
    for (2..qp.MAX_PARTS) |i| _ = try plan.addPart(names[i..][0..1], .gpu);
    try expectError(error.TooManyParts, plan.addPart("one more", .gpu));
}
