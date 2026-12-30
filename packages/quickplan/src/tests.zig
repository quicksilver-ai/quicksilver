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

test "quickplan: effectiveBudget combines user cap, quickdevice ceiling, and live free with 0 empty and null unknown" {
    const GIB: u64 = 1024 * 1024 * 1024;
    try expectEqual(@as(?u64, null), qp.effectiveBudget(null, null, null));
    // Open.memory_budget == 0 translates via budgetFromOpen to null (no user cap), never a refusal.
    try expectEqual(@as(?u64, 28 * GIB), qp.effectiveBudget(qp.budgetFromOpen(0), 28 * GIB, 31 * GIB));
    // Live free == 0 means nothing left (0), never "all total VRAM".
    try expectEqual(@as(?u64, 0), qp.effectiveBudget(null, 28 * GIB, 0));
    try expectEqual(@as(?u64, 0), qp.effectiveBudget(32 * GIB, 28 * GIB, 0));
    // Tightest of (user_budget, device_ceiling, device_free) wins.
    try expectEqual(@as(?u64, 28 * GIB), qp.effectiveBudget(null, 28 * GIB, 31 * GIB));
    try expectEqual(@as(?u64, 24 * GIB), qp.effectiveBudget(24 * GIB, 28 * GIB, 31 * GIB));
    try expectEqual(@as(?u64, 20 * GIB), qp.effectiveBudget(24 * GIB, 28 * GIB, 20 * GIB));
    try expectEqual(@as(?u64, 24 * GIB), qp.effectiveBudget(24 * GIB, 28 * GIB, null));
}

test "quickplan: fitSlabs sizes resident fast path, exact discrete spill, unified host_budget, free=0 refusal, changed free between load_bytes and open, and verify rounding parity" {
    const GIB: u64 = 1024 * 1024 * 1024;
    const PAGE: u64 = 4096;
    const SLAB: u64 = 1_843_200; // 450 * 4096 bytes (~1.76 MiB expert blob)
    const TOTAL_SLABS: u64 = 10240;
    const MIN_SLABS: u64 = 256;

    // Build a discrete fixed-parts plan: 15 GiB fixed GPU + 11 GiB host_budget (ignored on discrete).
    var fixed_discrete = try qp.MemoryPlan.init(PAGE, false);
    const w_d = try fixed_discrete.addPart("weights", .gpu);
    const kv_d = try fixed_discrete.addPart("slot_state", .gpu);
    const ple_d = try fixed_discrete.addPart("ple_cache", .host_budget);
    try fixed_discrete.add(w_d, 3 * GIB);
    try fixed_discrete.add(kv_d, 12 * GIB);
    try fixed_discrete.add(ple_d, 11 * GIB);
    try expectEqual(15 * GIB, fixed_discrete.loadBytes());

    // 1. 96 GiB card (quickdevice derivedWorkingSet = 84 GiB, live free = 95 GiB): all 10,240 slabs fit.
    const b96 = qp.effectiveBudget(qp.budgetFromOpen(0), 84 * GIB, 95 * GIB);
    const fit_96 = try qp.fitSlabs(&fixed_discrete, b96, SLAB, TOTAL_SLABS, MIN_SLABS);
    try expect(!fit_96.streaming);
    try expectEqual(TOTAL_SLABS, fit_96.resident_slabs);
    try expectEqual(@as(u64, 0), fit_96.spilled_slabs);
    try expectEqual(TOTAL_SLABS * SLAB, fit_96.pool_bytes);

    // 2. 32 GiB card (quickdevice ceiling = 28 GiB, live free = 31 GiB -> 28 GiB limit, 13 GiB for experts):
    //    exact floor(13 GiB / 1_843_200) = 7,573 resident slabs, 2,667 spilled slabs.
    const b32 = qp.effectiveBudget(qp.budgetFromOpen(0), 28 * GIB, 31 * GIB);
    const fit_32 = try qp.fitSlabs(&fixed_discrete, b32, SLAB, TOTAL_SLABS, MIN_SLABS);
    try expect(fit_32.streaming);
    try expectEqual(@as(u64, 7573), fit_32.resident_slabs);
    try expectEqual(@as(u64, TOTAL_SLABS - 7573), fit_32.spilled_slabs);
    try expectEqual(@as(u64, 7573) * SLAB, fit_32.pool_bytes);

    // Finalizing the single MemoryPlan matches fit_32 and passes plan.verify(&reserved).
    var final_32 = fixed_discrete;
    try final_32.add(w_d, fit_32.pool_bytes);
    try expect(qp.fits(final_32.loadBytes(), b32));
    try expect(!qp.fits(final_32.loadBytes() + SLAB, b32));
    var got_32 = final_32.count();
    try got_32.add(w_d, 3 * GIB);
    try got_32.add(w_d, fit_32.raw_bytes);
    try got_32.add(kv_d, 12 * GIB);
    try expect(final_32.verify(&got_32) == null);

    // 3. free == 0 fails closed with BelowMinSlabs and sizes in overBudget message.
    const b_zero = qp.effectiveBudget(qp.budgetFromOpen(0), 28 * GIB, 0);
    try expectError(error.BelowMinSlabs, qp.fitSlabs(&fixed_discrete, b_zero, SLAB, TOTAL_SLABS, MIN_SLABS));
    var min_plan = fixed_discrete;
    try min_plan.add(w_d, MIN_SLABS * SLAB);
    var msg: qp.MessageBuffer = undefined;
    const refusal_zero = min_plan.overBudgetBeforeOpen(b_zero, &msg) orelse return error.TestUnexpectedResult;
    try expect(std.mem.indexOf(u8, refusal_zero, "exceeds memory_budget (0 bytes)") != null);

    // 4. Changed free memory between load_bytes (device_free = null) and open:
    //    (a) load_bytes sees ceiling 28 GiB -> 7,573 slabs; open sees 20 GiB free -> streams with 2,912 >= 256 slabs.
    const b_load = qp.effectiveBudget(qp.budgetFromOpen(0), 28 * GIB, null);
    const fit_load = try qp.fitSlabs(&fixed_discrete, b_load, SLAB, TOTAL_SLABS, MIN_SLABS);
    try expectEqual(@as(u64, 7573), fit_load.resident_slabs);
    const b_open_tight = qp.effectiveBudget(qp.budgetFromOpen(0), 28 * GIB, 20 * GIB);
    const fit_open_tight = try qp.fitSlabs(&fixed_discrete, b_open_tight, SLAB, TOTAL_SLABS, MIN_SLABS);
    try expect(fit_open_tight.streaming and fit_open_tight.resident_slabs >= MIN_SLABS);
    try expectEqual(@as(u64, 2912), fit_open_tight.resident_slabs);
    //    (b) open sees only 15.2 GiB free (below fixed + 256 slabs) -> refuses with sizes, never shrinks below 256.
    const b_open_oom = qp.effectiveBudget(qp.budgetFromOpen(0), 28 * GIB, 15 * GIB + 200 * 1024 * 1024);
    try expectError(error.BelowMinSlabs, qp.fitSlabs(&fixed_discrete, b_open_oom, SLAB, TOTAL_SLABS, MIN_SLABS));
    const refusal_open = min_plan.overBudgetBeforeOpen(b_open_oom, &msg) orelse return error.TestUnexpectedResult;
    try expect(std.mem.indexOf(u8, refusal_open, "exceeds memory_budget") != null);
    try expect(std.mem.indexOf(u8, refusal_open, "bytes)") != null);

    // 5. Non-page-multiple slab size: fitSlabs rounds via arenaBytes and matches MemoryPlan.add + verify.
    var np = try qp.MemoryPlan.init(PAGE, false);
    const np_w = try np.addPart("weights", .gpu);
    try np.add(np_w, PAGE);
    const np_fit = try qp.fitSlabs(&np, 4 * PAGE, 5000, 10, 1);
    try expectEqual(@as(u64, 2), np_fit.resident_slabs); // 2 * 5000 = 10000 -> rounds to 3 * 4096 = 12288
    try expectEqual(@as(u64, 3 * PAGE), np_fit.pool_bytes);
    try np.add(np_w, np_fit.pool_bytes);
    var np_got = np.count();
    try np_got.add(np_w, PAGE);
    try np_got.add(np_w, np_fit.raw_bytes);
    try expect(np.verify(&np_got) == null);

    // 6. Unified memory (shared_memory = true): host_budget counts against quickdevice's unified ceiling.
    var fixed_unified = try qp.MemoryPlan.init(PAGE, true);
    const w_u = try fixed_unified.addPart("weights", .gpu);
    const kv_u = try fixed_unified.addPart("slot_state", .gpu);
    const ple_u = try fixed_unified.addPart("ple_cache", .host_budget);
    try fixed_unified.add(w_u, 3 * GIB);
    try fixed_unified.add(kv_u, 12 * GIB);
    try fixed_unified.add(ple_u, 11 * GIB);
    try expectEqual(26 * GIB, fixed_unified.loadBytes());
    const fit_u30 = try qp.fitSlabs(&fixed_unified, qp.effectiveBudget(null, 30 * GIB, 30 * GIB), SLAB, TOTAL_SLABS, MIN_SLABS);
    try expect(fit_u30.streaming);
    try expectEqual(@as(u64, 2330), fit_u30.resident_slabs);
    const fit_u128 = try qp.fitSlabs(&fixed_unified, qp.effectiveBudget(null, 112 * GIB, 120 * GIB), SLAB, TOTAL_SLABS, MIN_SLABS);
    try expect(!fit_u128.streaming);
    try expectEqual(TOTAL_SLABS, fit_u128.resident_slabs);

    // 7. Invalid slab specs and overflow fail closed.
    try expectError(error.InvalidSlabSpec, qp.fitSlabs(&fixed_discrete, b32, 0, TOTAL_SLABS, MIN_SLABS));
    try expectError(error.InvalidSlabSpec, qp.fitSlabs(&fixed_discrete, b32, SLAB, 0, MIN_SLABS));
    try expectError(error.InvalidSlabSpec, qp.fitSlabs(&fixed_discrete, b32, SLAB, TOTAL_SLABS, 0));
    try expectError(error.InvalidSlabSpec, qp.fitSlabs(&fixed_discrete, b32, SLAB, TOTAL_SLABS, TOTAL_SLABS + 1));
    try expectError(error.SizeOverflow, qp.fitSlabs(&fixed_discrete, b32, MAX, 2, 1));
}
