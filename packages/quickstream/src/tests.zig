//! Headless unit tests for `quickstream` (LayerPrefetchPlan/WindowStreamer,
//! VramSlabPool, DmaQueue, TransferRing, SpscTokenRing, Utf8StreamBuffer, StopSequenceMatcher, formatSseDelta).

const std = @import("std");
const qst = @import("quickstream");

test "quickstream.weight_stream (#395): unused ShardIndex and IndexError stay deleted" {
    comptime {
        if (@hasDecl(qst, "ShardIndex") or @hasDecl(qst, "IndexError")) {
            @compileError("quickstream must not re-export ShardIndex or IndexError (#395)");
        }
        if (@hasDecl(qst.weight_stream, "ShardIndex") or @hasDecl(qst.weight_stream, "IndexError")) {
            @compileError("quickstream.weight_stream must not define ShardIndex or IndexError (#395)");
        }
    }
}

test "quickstream.weight_stream: LayerPrefetchPlan madvise and WindowStreamer prefetch/evict window" {
    var plan = qst.LayerPrefetchPlan.init(std.testing.allocator);
    defer plan.deinit();

    const layer_bytes: usize = 100;
    for (0..6) |i| {
        try plan.addLayer(@intCast(i), i * layer_bytes, layer_bytes);
    }
    try std.testing.expectEqual(@as(usize, 6), plan.layerCount());
    try std.testing.expectEqual(@as(usize, 600), plan.totalBytes());
    try std.testing.expectEqual(@as(usize, 200), plan.rangeForLayer(2).?.offset);

    // Safe no-op on len == 0 even with arbitrary pointer.
    var dummy: [1]u8 = .{0};
    try qst.LayerPrefetchPlan.adviseWillNeed(&dummy, 0, 0);
    try qst.LayerPrefetchPlan.adviseDontNeed(&dummy, 0, 0);

    // Live page-aligned madvise on a real OS-mapped page buffer (both aligned and unaligned offset).
    const page_sz = std.heap.pageSize();
    const mapped = try std.heap.page_allocator.alloc(u8, page_sz * 2);
    defer std.heap.page_allocator.free(mapped);
    try qst.LayerPrefetchPlan.adviseWillNeed(mapped.ptr, 128, page_sz);
    try qst.LayerPrefetchPlan.adviseDontNeed(mapped.ptr, 128, page_sz);

    // Sliding window: 6 layers * 100 B, lookahead = 2 (wants 3 layers), budget = 300 B.
    var streamer = try qst.WindowStreamer.init(std.testing.allocator, &plan, 2, 300);
    defer streamer.deinit();

    var s0 = try streamer.advanceToLayer(0);
    defer s0.deinit();
    try std.testing.expectEqual(@as(u32, 0), streamer.active_layer);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, s0.prefetch);
    try std.testing.expectEqual(@as(usize, 0), s0.evict.len);
    try std.testing.expectEqual(@as(usize, 300), streamer.resident_bytes);

    var s1 = try streamer.advanceToLayer(1);
    defer s1.deinit();
    try std.testing.expectEqualSlices(u32, &.{0}, s1.evict);
    try std.testing.expectEqualSlices(u32, &.{3}, s1.prefetch);
    try std.testing.expectEqual(@as(usize, 300), streamer.resident_bytes);
    try std.testing.expect(!streamer.isResident(0));
    try std.testing.expect(streamer.isResident(3));

    var s2 = try streamer.advanceToLayer(2);
    defer s2.deinit();
    try std.testing.expectEqualSlices(u32, &.{1}, s2.evict);
    try std.testing.expectEqualSlices(u32, &.{4}, s2.prefetch);

    var s3 = try streamer.advanceToLayer(3);
    defer s3.deinit();
    try std.testing.expectEqualSlices(u32, &.{2}, s3.evict);
    try std.testing.expectEqualSlices(u32, &.{5}, s3.prefetch);

    // Layer 4 window {4, 5} is already completely resident -> no churn.
    var s4 = try streamer.advanceToLayer(4);
    defer s4.deinit();
    try std.testing.expectEqual(@as(usize, 0), s4.evict.len);
    try std.testing.expectEqual(@as(usize, 0), s4.prefetch.len);

    // Next token wraps back to layer 0: evicts {3, 4, 5} in deterministic LRU order and prefetches {0, 1, 2}.
    var wrap = try streamer.advanceToLayer(0);
    defer wrap.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 5 }, wrap.evict);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, wrap.prefetch);
    try std.testing.expectEqual(@as(usize, 300), streamer.resident_bytes);

    // Tight budget (200 B < 3-layer window) still strictly enforces resident_bytes <= max_resident_bytes.
    var tight = try qst.WindowStreamer.init(std.testing.allocator, &plan, 2, 200);
    defer tight.deinit();
    var ts0 = try tight.advanceToLayer(0);
    defer ts0.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, ts0.prefetch);
    try std.testing.expectEqual(@as(usize, 200), tight.resident_bytes);

    try std.testing.expectError(error.InvalidLayer, streamer.advanceToLayer(99));
}

test "quickstream.transfer_ring: double and triple-buffered zero-alloc staging lifecycle" {
    try std.testing.expectError(error.InvalidConfig, qst.TransferRing.init(std.testing.allocator, 0, 64));
    try std.testing.expectError(error.InvalidConfig, qst.TransferRing.init(std.testing.allocator, 2, 0));

    // Double-buffered ring (2 slots x 64 bytes).
    var dbl = try qst.TransferRing.init(std.testing.allocator, 2, 64);
    defer dbl.deinit();

    const a = dbl.acquireStaging().?;
    try std.testing.expectEqual(@as(usize, 0), a.slot_idx);
    try std.testing.expectEqual(qst.SlotState.staging, a.state);
    @memcpy(a.buf[0..5], "alpha");
    try dbl.markInFlight(a.slot_idx, 1, 5);

    const b = dbl.acquireStaging().?;
    try std.testing.expectEqual(@as(usize, 1), b.slot_idx);
    @memcpy(b.buf[0..4], "beta");
    try dbl.markInFlight(b.slot_idx, 2, 4);

    // Both slots in flight -> acquireStaging returns null, releaseSlot rejects in-flight DMA slot.
    try std.testing.expect(dbl.acquireStaging() == null);
    try std.testing.expectEqual(@as(usize, 2), dbl.inFlightCount());
    try std.testing.expectError(error.SlotInFlight, dbl.releaseSlot(0));
    try std.testing.expect(dbl.peekReady() == null);

    // Complete generation 1 -> only slot 0 becomes ready.
    try std.testing.expectEqual(@as(usize, 1), dbl.completeGeneration(1));
    try std.testing.expectEqual(@as(usize, 1), dbl.inFlightCount());
    const r0 = dbl.peekReady().?;
    try std.testing.expectEqual(@as(usize, 0), r0.slot_idx);
    try std.testing.expectEqual(@as(u64, 1), r0.generation);
    try std.testing.expectEqualStrings("alpha", r0.payload());
    try dbl.releaseSlot(r0.slot_idx);

    // Freed slot 0 can immediately be re-acquired for generation 3 while generation 2 is in flight!
    const c = dbl.acquireStaging().?;
    try std.testing.expectEqual(@as(usize, 0), c.slot_idx);
    try std.testing.expectError(error.PayloadTooLarge, dbl.markInFlight(c.slot_idx, 3, 65));
    @memcpy(c.buf[0..5], "gamma");
    try dbl.markInFlight(c.slot_idx, 3, 5);

    // Cumulative fence gen=3 completes both gen 2 (slot 1) and gen 3 (slot 0); peekReady returns FIFO by gen!
    try std.testing.expectEqual(@as(usize, 2), dbl.completeGeneration(3));
    try std.testing.expectEqual(@as(usize, 0), dbl.inFlightCount());

    const r1 = dbl.peekReady().?;
    try std.testing.expectEqual(@as(u64, 2), r1.generation);
    try std.testing.expectEqualStrings("beta", r1.payload());
    try dbl.releaseSlot(r1.slot_idx);

    const r2 = dbl.peekReady().?;
    try std.testing.expectEqual(@as(u64, 3), r2.generation);
    try std.testing.expectEqualStrings("gamma", r2.payload());
    try dbl.releaseSlot(r2.slot_idx);
    try std.testing.expect(dbl.peekReady() == null);

    // Triple-buffered ring (3 slots x 32 bytes): stage 3 concurrent slots and round-robin recycle.
    var tri = try qst.TransferRing.init(std.testing.allocator, 3, 32);
    defer tri.deinit();
    for (0..3) |i| {
        const s = tri.acquireStaging().?;
        try std.testing.expectEqual(i, s.slot_idx);
        try tri.markInFlight(s.slot_idx, @as(u64, @intCast(i + 10)), 8);
    }
    try std.testing.expect(tri.acquireStaging() == null);
    try std.testing.expectEqual(@as(usize, 3), tri.inFlightCount());
    try std.testing.expectEqual(@as(usize, 3), tri.completeGeneration(12));
    for (0..3) |i| {
        const ready = tri.peekReady().?;
        try std.testing.expectEqual(@as(u64, @intCast(i + 10)), ready.generation);
        try tri.releaseSlot(ready.slot_idx);
    }
    try std.testing.expectEqual(@as(usize, 3), tri.idleCount());
}

test "quickstream.token_stream: SpscTokenRing wrap-around, full, empty, and reset" {
    const Ring4 = qst.SpscTokenRing(4);
    var ring = Ring4.init();

    try std.testing.expect(ring.isEmpty());
    try std.testing.expect(!ring.isFull());
    try std.testing.expectEqual(@as(usize, 0), ring.len());
    try std.testing.expect(ring.tryPop() == null);

    // Fill all 4 slots.
    for (0..4) |i| {
        const ok = ring.tryPush(.{
            .token_id = @intCast(100 + i),
            .logprob = -0.25 * @as(f32, @floatFromInt(i)),
            .finish_reason = if (i == 3) .stop else .none,
            .timestamp_ns = @intCast(1000 + i),
        });
        try std.testing.expect(ok);
    }
    try std.testing.expect(ring.isFull());
    try std.testing.expectEqual(@as(usize, 4), ring.len());
    // 5th push fails when full.
    try std.testing.expect(!ring.tryPush(.{ .token_id = 999 }));

    // Pop 2, push 2 to exercise wrap-around across the ring boundary, repeatedly.
    var next_push: u32 = 104;
    var next_expect: u32 = 100;
    for (0..10) |_| {
        for (0..2) |_| {
            const ev = ring.tryPop().?;
            try std.testing.expectEqual(next_expect, ev.token_id);
            next_expect += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), ring.len());
        for (0..2) |_| {
            try std.testing.expect(ring.tryPush(.{ .token_id = next_push, .timestamp_ns = next_push }));
            next_push += 1;
        }
        try std.testing.expect(ring.isFull());
    }

    // Drain remaining 4 items.
    for (0..4) |_| {
        const ev = ring.tryPop().?;
        try std.testing.expectEqual(next_expect, ev.token_id);
        next_expect += 1;
    }
    try std.testing.expect(ring.isEmpty());
    try std.testing.expect(ring.tryPop() == null);

    // Reset clears buffered elements.
    try std.testing.expect(ring.tryPush(.{ .token_id = 7 }));
    ring.reset();
    try std.testing.expect(ring.isEmpty());
    try std.testing.expect(ring.tryPop() == null);
}

test "quickstream.token_stream: Utf8StreamBuffer holds split 4-byte emoji across 3 pushes" {
    var ubuf = qst.Utf8StreamBuffer.init(std.testing.allocator);
    defer ubuf.deinit();

    // U+1F680 ROCKET '🚀' = F0 9F 9A 80, split across 3 chunks: [F0], [9F, 9A], [80, '!'].
    const p1 = try ubuf.push("Go \xF0");
    defer std.testing.allocator.free(p1);
    try std.testing.expectEqualStrings("Go ", p1);
    try std.testing.expectEqual(@as(usize, 1), ubuf.pendingLen());

    const p2 = try ubuf.push("\x9F\x9A");
    defer std.testing.allocator.free(p2);
    try std.testing.expectEqualStrings("", p2);
    try std.testing.expectEqual(@as(usize, 3), ubuf.pendingLen());

    const p3 = try ubuf.push("\x80!");
    defer std.testing.allocator.free(p3);
    try std.testing.expectEqualStrings("🚀!", p3);
    try std.testing.expectEqual(@as(usize, 0), ubuf.pendingLen());

    // Split 2-byte ('é' = C3 A9) and 3-byte ('中' = E4 B8 AD) codepoints.
    const c1 = try ubuf.push("\xC3");
    defer std.testing.allocator.free(c1);
    try std.testing.expectEqualStrings("", c1);

    const c2 = try ubuf.push("\xA9\xE4\xB8");
    defer std.testing.allocator.free(c2);
    try std.testing.expectEqualStrings("é", c2);

    const c3 = try ubuf.push("\xAD");
    defer std.testing.allocator.free(c3);
    try std.testing.expectEqualStrings("中", c3);

    // Stream ending mid-codepoint flushes U+FFFD cleanly via flushRemainder().
    const trunc = try ubuf.push("\xF0\x9F");
    defer std.testing.allocator.free(trunc);
    try std.testing.expectEqualStrings("", trunc);
    try std.testing.expectEqual(@as(usize, 2), ubuf.pendingLen());

    const rem = try ubuf.flushRemainder();
    defer std.testing.allocator.free(rem);
    try std.testing.expectEqualStrings("\u{FFFD}", rem);
    try std.testing.expectEqual(@as(usize, 0), ubuf.pendingLen());

    // Empty flushRemainder returns empty slice.
    const empty_rem = try ubuf.flushRemainder();
    defer std.testing.allocator.free(empty_rem);
    try std.testing.expectEqualStrings("", empty_rem);
}

test "quickstream.token_stream: StopSequenceMatcher holds partial prefix and detects split stop" {
    var matcher = try qst.StopSequenceMatcher.init(std.testing.allocator, &.{ "<|im_end|>", "\nUser:" });
    defer matcher.deinit();

    // False-alarm partial prefix: "<|im" held, then resolved by "age" -> released intact.
    var r1 = try matcher.checkAndHold("Look <|im");
    defer r1.deinit();
    try std.testing.expectEqualStrings("Look ", r1.emit);
    try std.testing.expect(r1.matched_stop == null);
    try std.testing.expectEqual(@as(usize, 4), matcher.pendingLen());

    var r2 = try matcher.checkAndHold("age ok");
    defer r2.deinit();
    try std.testing.expectEqualStrings("<|image ok", r2.emit);
    try std.testing.expect(r2.matched_stop == null);
    try std.testing.expectEqual(@as(usize, 0), matcher.pendingLen());

    // True stop split across 3 chunks: "Done<|im" + "_en" + "d|>ignored".
    var r3 = try matcher.checkAndHold("Done<|im");
    defer r3.deinit();
    try std.testing.expectEqualStrings("Done", r3.emit);
    try std.testing.expect(r3.matched_stop == null);

    var r4 = try matcher.checkAndHold("_en");
    defer r4.deinit();
    try std.testing.expectEqualStrings("", r4.emit);
    try std.testing.expect(r4.matched_stop == null);

    var r5 = try matcher.checkAndHold("d|>ignored");
    defer r5.deinit();
    try std.testing.expectEqualStrings("", r5.emit);
    try std.testing.expectEqualStrings("<|im_end|>", r5.matched_stop.?);
    try std.testing.expect(matcher.isStopped());

    // Subsequent pushes after stop remain suppressed.
    var r6 = try matcher.checkAndHold("more tokens");
    defer r6.deinit();
    try std.testing.expectEqualStrings("", r6.emit);
    try std.testing.expectEqualStrings("<|im_end|>", r6.matched_stop.?);

    // Flush returns held partial prefix when generation ends without matching a stop.
    matcher.reset();
    var r7 = try matcher.checkAndHold("Hi\nUs");
    defer r7.deinit();
    try std.testing.expectEqualStrings("Hi", r7.emit);
    const tail = try matcher.flush();
    defer std.testing.allocator.free(tail);
    try std.testing.expectEqualStrings("\nUs", tail);
}

test "quickstream.token_stream: formatSseDelta escapes JSON and formats OpenAI chunks" {
    const raw_content = "line1\n\"quoted\"\\slash\t\x07🚀";
    const chunk = try qst.formatSseDelta(
        std.testing.allocator,
        "chatcmpl-42",
        "qwen4-35b-hint8",
        raw_content,
        .none,
    );
    defer std.testing.allocator.free(chunk);

    try std.testing.expect(std.mem.startsWith(u8, chunk, "data: "));
    try std.testing.expect(std.mem.endsWith(u8, chunk, "\n\n"));

    // Parse the JSON body to prove strict RFC 8259 validity and exact escaping round-trip.
    const json_body = chunk["data: ".len .. chunk.len - "\n\n".len];
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json_body, .{});
    defer parsed.deinit();

    const root_obj = parsed.value.object;
    try std.testing.expectEqualStrings("chatcmpl-42", root_obj.get("id").?.string);
    try std.testing.expectEqualStrings("chat.completion.chunk", root_obj.get("object").?.string);
    try std.testing.expectEqualStrings("qwen4-35b-hint8", root_obj.get("model").?.string);

    const choice0 = root_obj.get("choices").?.array.items[0].object;
    try std.testing.expectEqual(@as(i64, 0), choice0.get("index").?.integer);
    try std.testing.expectEqualStrings(raw_content, choice0.get("delta").?.object.get("content").?.string);
    try std.testing.expect(choice0.get("finish_reason").? == .null);

    // Terminal stop chunk with null content and finish_reason="stop".
    const end_chunk = try qst.formatSseDelta(
        std.testing.allocator,
        "chatcmpl-42",
        "qwen4-35b-hint8",
        null,
        .stop,
    );
    defer std.testing.allocator.free(end_chunk);
    const end_body = end_chunk["data: ".len .. end_chunk.len - "\n\n".len];
    var parsed_end = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, end_body, .{});
    defer parsed_end.deinit();

    const end_choice0 = parsed_end.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqual(@as(usize, 0), end_choice0.get("delta").?.object.count());
    try std.testing.expectEqualStrings("stop", end_choice0.get("finish_reason").?.string);
}

test "quickstream.weight_stream: inward MADV_DONTNEED vs outward MADV_WILLNEED page alignment" {
    const page_sz: usize = 4096;

    // Outward alignment (MADV_WILLNEED): expands to cover both boundary pages.
    const will = (try qst.computeMadviseRange(page_sz + 128, page_sz, page_sz, false)).?;
    try std.testing.expectEqual(page_sz, will.start);
    try std.testing.expectEqual(page_sz * 2, will.len);

    // Inward alignment (MADV_DONTNEED): shrinks strictly inside full pages.
    // A 1-page range straddling a page boundary has zero full pages strictly inside -> null (no-op).
    try std.testing.expect((try qst.computeMadviseRange(page_sz + 128, page_sz, page_sz, true)) == null);

    // A sub-page range inside a single page -> null (no-op).
    try std.testing.expect((try qst.computeMadviseRange(page_sz + 128, page_sz - 256, page_sz, true)) == null);

    // A range spanning [page1 + 128, page4 - 128) covers strictly [page2, page3).
    const dont = (try qst.computeMadviseRange(page_sz + 128, page_sz * 3 - 256, page_sz, true)).?;
    try std.testing.expectEqual(page_sz * 2, dont.start);
    try std.testing.expectEqual(page_sz, dont.len);

    // Exact page-aligned range stays exact for both inward and outward.
    const exact_in = (try qst.computeMadviseRange(page_sz * 4, page_sz * 2, page_sz, true)).?;
    try std.testing.expectEqual(page_sz * 4, exact_in.start);
    try std.testing.expectEqual(page_sz * 2, exact_in.len);

    // Live 3-page OS buffer: inward MADV_DONTNEED must never disturb boundary pages 0 or 2.
    const os_page = std.heap.pageSize();
    const buf = try std.heap.page_allocator.alloc(u8, os_page * 3);
    defer std.heap.page_allocator.free(buf);
    @memset(buf[0..os_page], 0xA5);
    @memset(buf[os_page .. os_page * 2], 0x3C);
    @memset(buf[os_page * 2 .. os_page * 3], 0x5A);

    try qst.LayerPrefetchPlan.adviseDontNeed(buf.ptr, 128, os_page * 3 - 256);
    try std.testing.expectEqual(@as(u8, 0xA5), buf[0]);
    try std.testing.expectEqual(@as(u8, 0xA5), buf[os_page - 1]);
    try std.testing.expectEqual(@as(u8, 0x5A), buf[os_page * 2]);
    try std.testing.expectEqual(@as(u8, 0x5A), buf[os_page * 3 - 1]);
}

test "quickstream.weight_stream: duplicate layer rejection, protected pre-check, disjoint evict/prefetch, and OOM safety" {
    var plan = qst.LayerPrefetchPlan.init(std.testing.allocator);
    defer plan.deinit();

    // Duplicate layer_id must be rejected cleanly.
    try plan.addLayer(0, 0, 150);
    try std.testing.expectError(error.DuplicateLayer, plan.addLayer(0, 150, 150));
    try plan.addLayer(1, 150, 100);
    try plan.addLayer(2, 250, 150);
    try plan.addLayer(3, 400, 50);
    try plan.addLayer(4, 450, 50);

    // Scenario A: protected layers [active_idx..target_idx) prevent target_idx from fitting ->
    // non-window layer 4 must NOT be needlessly evicted.
    var s_prot = try qst.WindowStreamer.init(std.testing.allocator, &plan, 1, 200);
    defer s_prot.deinit();
    var step_a0 = try s_prot.advanceToLayer(4);
    defer step_a0.deinit();
    try std.testing.expect(s_prot.isResident(4));
    try std.testing.expectEqual(@as(usize, 50), s_prot.resident_bytes);

    // Advance to layer 0 (150 B, lookahead 1 -> layer 1 = 100 B).
    // Layer 0 fits alongside layer 4 (150 + 50 = 200). Layer 1 (100 B) cannot fit alongside
    // protected layer 0 (150 B + 100 B = 250 > 200), so layer 4 MUST remain resident!
    var step_a1 = try s_prot.advanceToLayer(0);
    defer step_a1.deinit();
    try std.testing.expectEqualSlices(u32, &.{0}, step_a1.prefetch);
    try std.testing.expectEqual(@as(usize, 0), step_a1.evict.len);
    try std.testing.expect(s_prot.isResident(0));
    try std.testing.expect(s_prot.isResident(4));
    try std.testing.expectEqual(@as(usize, 200), s_prot.resident_bytes);

    // Scenario B: step.evict and step.prefetch must ALWAYS be strictly disjoint even when
    // lookahead layers (layers 2 and 3) are evicted to make room for layer 0.
    var s_disjoint = try qst.WindowStreamer.init(std.testing.allocator, &plan, 3, 200);
    defer s_disjoint.deinit();
    var step_b0 = try s_disjoint.advanceToLayer(2);
    defer step_b0.deinit();
    try std.testing.expect(s_disjoint.isResident(2));
    try std.testing.expect(s_disjoint.isResident(3));
    try std.testing.expectEqual(@as(usize, 200), s_disjoint.resident_bytes);

    var step_b1 = try s_disjoint.advanceToLayer(0);
    defer step_b1.deinit();
    for (step_b1.evict) |ev_id| {
        for (step_b1.prefetch) |pf_id| {
            try std.testing.expect(ev_id != pf_id);
        }
    }
    try std.testing.expect(s_disjoint.isResident(0));
    try std.testing.expect(s_disjoint.resident_bytes <= s_disjoint.max_resident_bytes);

    // Scenario C: overflow-free max_resident_bytes = maxInt(usize).
    var plan_big = qst.LayerPrefetchPlan.init(std.testing.allocator);
    defer plan_big.deinit();
    try plan_big.addLayer(0, 0, 100);
    try plan_big.addLayer(1, 100, std.math.maxInt(usize));
    var s_big = try qst.WindowStreamer.init(std.testing.allocator, &plan_big, 1, std.math.maxInt(usize));
    defer s_big.deinit();
    var sb0 = try s_big.advanceToLayer(0);
    defer sb0.deinit();
    try std.testing.expect(s_big.isResident(0));
    try std.testing.expect(!s_big.isResident(1));
    try std.testing.expectEqual(@as(usize, 100), s_big.resident_bytes);

    // Scenario D: OOM safety — failing allocation leaves streamer state unchanged.
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    var s_oom = try qst.WindowStreamer.init(fa.allocator(), &plan, 2, 200);
    defer s_oom.deinit();
    try std.testing.expectError(error.OutOfMemory, s_oom.advanceToLayer(0));
    try std.testing.expectEqual(@as(usize, 0), s_oom.resident_bytes);
    try std.testing.expectEqual(@as(usize, 0), s_oom.residentLayerCount());
}

test "quickstream.token_stream: SpscTokenRing.len wraparound clamp and Utf8StreamBuffer.push OOM rollback" {
    const Ring4 = qst.SpscTokenRing(4);
    var ring = Ring4.init();
    // Simulate indices wrapping right across maxInt(usize) -> 0 without underflow.
    ring.head.store(std.math.maxInt(usize) - 1, .release);
    ring.tail.store(1, .release);
    try std.testing.expectEqual(@as(usize, 3), ring.len());

    // Even if a concurrent snapshot temporarily observes (t -% h) > capacity, len() clamps to capacity.
    ring.head.store(0, .release);
    ring.tail.store(10, .release);
    try std.testing.expectEqual(@as(usize, 4), ring.len());

    // Utf8StreamBuffer.push OOM rollback preserves previously held incomplete bytes intact.
    var ubuf = qst.Utf8StreamBuffer.init(std.testing.allocator);
    defer ubuf.deinit();
    const p1 = try ubuf.push("\xF0\x9F");
    defer std.testing.allocator.free(p1);
    try std.testing.expectEqual(@as(usize, 2), ubuf.pendingLen());

    // Pre-reserve pending so appendSlice succeeds while `out` allocation fails on FailingAllocator.
    try ubuf.pending.ensureTotalCapacity(std.testing.allocator, 16);
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const orig_alloc = ubuf.allocator;
    ubuf.allocator = fa.allocator();
    try std.testing.expectError(error.OutOfMemory, ubuf.push("\x9A\x80!"));
    ubuf.allocator = orig_alloc;

    // Pending must be rolled back to exact pre-call 2 bytes (`\xF0\x9F`) so next push succeeds!
    try std.testing.expectEqual(@as(usize, 2), ubuf.pendingLen());
    const p2 = try ubuf.push("\x9A\x80!");
    defer std.testing.allocator.free(p2);
    try std.testing.expectEqualStrings("🚀!", p2);
    try std.testing.expectEqual(@as(usize, 0), ubuf.pendingLen());
}

test "quickstream.transfer_ring: initWithBacking wraps caller-owned pinned memory without freeing it" {
    var pinned_mem: [4 * 64]u8 = @splat(0);
    var ring = try qst.TransferRing.initWithBacking(std.testing.allocator, 4, 64, &pinned_mem);
    defer ring.deinit();

    try std.testing.expect(!ring.owns_backing);
    try std.testing.expectEqual(@as(usize, 4), ring.slotCount());
    const s0 = ring.acquireStaging().?;
    @memcpy(s0.buf[0..4], "CUDA");
    try ring.markInFlight(s0.slot_idx, 10, 4);
    try std.testing.expectEqual(@as(u64, 10), ring.oldestInFlight().?.generation);
    try std.testing.expectEqualStrings("CUDA", pinned_mem[0..4]);

    // Undersized external backing is rejected fail-closed.
    try std.testing.expectError(
        error.InvalidConfig,
        qst.TransferRing.initWithBacking(std.testing.allocator, 4, 64, pinned_mem[0..128]),
    );
}

test "quickstream.dma_queue: staged H2D DMA, ring backpressure recycle, compute wait, and failing-fence slot safety" {
    const allocator = std.testing.allocator;
    var mock = try qst.MockDmaBackend.init(allocator, 4096, 0x10000);
    defer mock.deinit();
    mock.auto_complete = false;

    var pinned_backing: [2 * 256]u8 = @splat(0);
    var ring = try qst.TransferRing.initWithBacking(allocator, 2, 256, &pinned_backing);
    defer ring.deinit();

    var q = qst.DmaQueue.init(&mock, qst.MockDmaBackend.vtable(), &ring);

    const payload_a = "expert-slab-A-0123456789";
    const payload_b = "expert-slab-B-9876543210";
    const payload_c = "expert-slab-C-abcdefghij";

    _ = try q.stageAndCopyH2DAsync(0x10000, payload_a);
    _ = try q.stageAndCopyH2DAsync(0x10100, payload_b);
    try std.testing.expectEqual(@as(usize, 2), ring.inFlightCount());

    // Third staged copy fills the 2-slot ring -> automatically syncs oldest fence (f1) and recycles slot 0.
    const f3 = try q.stageAndCopyH2DAsync(0x10200, payload_c);
    try std.testing.expectEqual(@as(u64, 1), q.telemetry.ring_stalls);
    try std.testing.expectEqual(@as(usize, 2), ring.inFlightCount());

    var dummy_stream: u8 = 0;
    try q.waitOnCompute(&dummy_stream, f3);
    try std.testing.expectEqual(@as(u64, 1), mock.wait_count);
    try std.testing.expectEqual(f3, mock.last_wait_fence);

    try q.syncFence(f3);
    try std.testing.expectEqual(@as(usize, 0), ring.inFlightCount());
    try std.testing.expectEqual(@as(usize, 2), ring.idleCount());

    // Verify exact payload written to mock VRAM.
    try std.testing.expectEqualStrings(payload_c, try mock.readVram(0x10200, payload_c.len));
    try std.testing.expectEqual(@as(u64, 3), q.telemetry.h2d_ops);
    try std.testing.expectError(error.InvalidFence, q.syncFence(0));
    try std.testing.expectError(error.InvalidFence, q.syncFence(999));

    // B4 case 1: recordFence fails AFTER copyH2DAsync queued -> syncStream MUST run before slot returns to idle.
    mock.fail_next_fence = true;
    try std.testing.expectError(error.FenceFailed, q.stageAndCopyH2DAsync(0x10300, payload_a));
    try std.testing.expectEqual(@as(u64, 4), q.telemetry.h2d_ops);
    try std.testing.expectEqual(@as(u64, 1), mock.sync_stream_count);
    try std.testing.expectEqual(@as(usize, 2), ring.idleCount());

    // B4 case 2: recordFence fails AND syncStream fails -> slot MUST NOT return to idle (still held out of
    // circulation so the next stage cannot overwrite DMA-in-flight bytes).
    mock.fail_next_fence = true;
    mock.fail_next_sync_stream = true;
    try std.testing.expectError(error.FenceFailed, q.stageAndCopyH2DAsync(0x10400, payload_b));
    try std.testing.expectEqual(@as(u64, 5), q.telemetry.h2d_ops);
    try std.testing.expectEqual(@as(u64, 2), mock.sync_stream_count);
    try std.testing.expectEqual(@as(usize, 1), ring.idleCount());
    try std.testing.expectEqual(@as(usize, 0), ring.inFlightCount());
}

test "quickstream.vram_pool: VramSlabPool LRU eviction, pin protection, abortPromote rollback, sticky restore, and i32 bounds" {
    const allocator = std.testing.allocator;
    // S5: refuse total_logical or capacity_slabs exceeding maxInt(i32).
    const over_i32: u32 = @as(u32, @intCast(std.math.maxInt(i32))) + 1;
    try std.testing.expectError(error.InvalidConfig, qst.VramSlabPool.init(allocator, 0x1000, 4096, over_i32, 1, 1));
    try std.testing.expectError(error.InvalidConfig, qst.VramSlabPool.init(allocator, 0x1000, 4096, 2, 1 << 30, 1));

    // 4 groups x 4 slabs = 16 logical slabs, 8 VRAM capacity slots.
    var pool = try qst.VramSlabPool.init(allocator, 0x1000_0000, 4096, 4, 4, 8);
    defer pool.deinit();

    try pool.populateInitial(8);
    try std.testing.expect(pool.isGroupFullyResident(0));
    try std.testing.expect(pool.isGroupFullyResident(1));
    try std.testing.expect(!pool.isGroupFullyResident(2));
    try std.testing.expectEqual(@as(u32, 8), pool.resident_count);

    // Touch slab 0 so slab 1 becomes the oldest LRU victim; pin slab 1 so slab 2 is chosen instead.
    switch (try pool.acquireOrEvict(0)) {
        .hit => |s| try std.testing.expectEqual(@as(u32, 0), s),
        .miss_promote => return error.TestUnexpectedResult,
    }
    try std.testing.expect(pool.pin(1));

    // Promote logical slab 8 (group 2, local 0) -> must evict slab 2 (slot 2), NOT pinned slab 1!
    switch (try pool.acquireOrEvict(8)) {
        .miss_promote => |m| {
            try std.testing.expectEqual(@as(u32, 2), m.slot);
            try std.testing.expectEqual(@as(?u32, 2), m.evicted_logical_id);
        },
        .hit => return error.TestUnexpectedResult,
    }
    try std.testing.expectEqual(@as(?u32, null), pool.lookup(2));
    try std.testing.expectEqual(@as(?u32, 2), pool.lookup(8));
    try std.testing.expect(!pool.isGroupFullyResident(0));
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 2 * 4096), pool.slotDeviceAddr(2));

    // B5: failed fill rollback via abortPromote marks logical slab absent, frees slot 2, and
    // forces the next acquireOrEvict(8) to miss cleanly into slot 2 (never returning stale data).
    try pool.abortPromote(2);
    try std.testing.expectEqual(@as(?u32, null), pool.lookup(8));
    try std.testing.expectEqual(@as(i32, -1), pool.slot_owner[2]);
    try std.testing.expectEqual(@as(u32, 7), pool.resident_count);
    try std.testing.expectEqual(@as(u32, 0), pool.group_resident_count[2]);
    try std.testing.expectError(error.InvalidConfig, pool.abortPromote(2)); // already free
    try std.testing.expectError(error.CannotEvictPinned, pool.abortPromote(1)); // pinned
    try std.testing.expectError(error.InvalidSlabId, pool.abortPromote(99)); // out of range
    switch (try pool.acquireOrEvict(8)) {
        .miss_promote => |m| {
            try std.testing.expectEqual(@as(u32, 2), m.slot);
            try std.testing.expectEqual(@as(?u32, null), m.evicted_logical_id);
        },
        .hit => return error.TestUnexpectedResult,
    }

    // Pinning all active slots causes fail-closed AllSlotsPinned on a miss.
    pool.unpinAll();
    for (0..pool.active_slabs) |s| {
        const owner: u32 = @intCast(pool.slot_owner[s]);
        try std.testing.expect(pool.pin(owner));
    }
    try std.testing.expectError(error.AllSlotsPinned, pool.acquireOrEvict(9));
    pool.unpinAll();

    // Sticky prefix protects leading full groups from Belady sequential-scan thrashing.
    try pool.populateInitial(8);
    try pool.setStickyPrefix(4); // protect group 0 (slabs 0..3), keep slots 4..7 evictable
    for (8..16) |lid| {
        const out = try pool.acquireOrEvict(@intCast(lid));
        switch (out) {
            .miss_promote => |m| try std.testing.expect(m.slot >= 4),
            .hit => return error.TestUnexpectedResult,
        }
    }
    try std.testing.expect(pool.isGroupFullyResident(0));
    try std.testing.expectError(error.InvalidConfig, pool.setStickyPrefix(8));

    // Self-healing sticky prefix after global-LRU decode scrambles slots 0..3.
    try pool.setStickyPrefix(0);
    for (8..12) |lid| _ = try pool.acquireOrEvict(@intCast(lid));
    try std.testing.expect(!pool.isGroupFullyResident(0));
    var restored_slots: usize = 0;
    for (0..4) |s| {
        if (try pool.restoreSlot1to1(@intCast(s))) restored_slots += 1;
    }
    try std.testing.expect(restored_slots > 0);
    try std.testing.expect(pool.isGroupFullyResident(0));
    for (0..4) |s| {
        try std.testing.expectEqual(@as(?u32, @intCast(s)), pool.lookup(@intCast(s)));
    }

    // Contiguous group assignment into evictable window keeps pool & LRU 100% coherent.
    try pool.setStickyPrefix(4);
    try pool.assignContiguousGroup(3, 4); // map group 3 (slabs 12..15) into slots 4..7
    try std.testing.expect(pool.isGroupFullyResident(0));
    try std.testing.expect(pool.isGroupFullyResident(3));
    for (0..4) |i| {
        try std.testing.expectEqual(@as(?u32, @intCast(4 + i)), pool.lookup(@intCast(12 + i)));
    }
    try pool.setStickyPrefix(0);
    switch (try pool.acquireOrEvict(12)) {
        .hit => |s| try std.testing.expectEqual(@as(u32, 4), s),
        .miss_promote => return error.TestUnexpectedResult,
    }

    // Frequency-aware second-chance eviction: hot slab (hit 3x -> freq=3) survives a sweep of
    // one-off cold slabs (freq=0) instead of being evicted by pure LRU.
    var fpool = try qst.VramSlabPool.init(allocator, 0x2000_0000, 4096, 4, 4, 4);
    defer fpool.deinit();
    try fpool.populateInitial(4);
    for (0..3) |_| _ = try fpool.acquireOrEvict(0);
    for (4..10) |cold| _ = try fpool.acquireOrEvict(@intCast(cold));
    try std.testing.expect(fpool.lookup(0) != null);
}

fn checkVramPoolInvariants(allocator: std.mem.Allocator, pool: *const qst.VramSlabPool) !void {
    // 1. Bijection between residency[] and slot_owner[], exact resident_count and group_resident_count.
    var occ_count: u32 = 0;
    const grp_counts = try allocator.alloc(u32, pool.num_groups);
    defer allocator.free(grp_counts);
    @memset(grp_counts, 0);

    for (0..pool.active_slabs) |s| {
        const owner = pool.slot_owner[s];
        if (owner >= 0) {
            const lid: u32 = @intCast(owner);
            try std.testing.expect(lid < pool.total_logical_slabs);
            try std.testing.expectEqual(@as(i32, @intCast(s)), pool.residency[lid]);
            occ_count += 1;
            grp_counts[lid / pool.slabs_per_group] += 1;
        }
    }
    try std.testing.expectEqual(occ_count, pool.resident_count);
    for (0..pool.total_logical_slabs) |lid| {
        const s = pool.residency[lid];
        if (s >= 0) {
            try std.testing.expect(@as(u32, @intCast(s)) < pool.active_slabs);
            try std.testing.expectEqual(@as(i32, @intCast(lid)), pool.slot_owner[@intCast(s)]);
        }
    }
    for (0..pool.num_groups) |g| {
        try std.testing.expectEqual(grp_counts[g], pool.group_resident_count[g]);
    }

    // 2. Intrusive LRU holds exactly occupied evictable slots [sticky_slabs .. active_slabs).
    const seen_lru = try allocator.alloc(bool, pool.capacity_slabs);
    defer allocator.free(seen_lru);
    @memset(seen_lru, false);
    var cur = pool.lru_head;
    var prev: i32 = -1;
    var lru_len: usize = 0;
    while (cur >= 0) {
        const s: u32 = @intCast(cur);
        try std.testing.expect(s >= pool.sticky_slabs and s < pool.active_slabs);
        try std.testing.expect(!seen_lru[s]);
        try std.testing.expect(pool.in_lru[s]);
        try std.testing.expect(pool.slot_owner[s] >= 0);
        try std.testing.expectEqual(prev, pool.lru_prev[s]);
        seen_lru[s] = true;
        prev = cur;
        cur = pool.lru_next[s];
        lru_len += 1;
        try std.testing.expect(lru_len <= pool.active_slabs);
    }
    try std.testing.expectEqual(prev, pool.lru_tail);

    // 3. free_stack holds exactly free evictable slots [sticky_slabs .. active_slabs).
    const seen_free = try allocator.alloc(bool, pool.capacity_slabs);
    defer allocator.free(seen_free);
    @memset(seen_free, false);
    for (0..pool.free_top) |i| {
        const s = pool.free_stack[i];
        try std.testing.expect(s >= pool.sticky_slabs and s < pool.active_slabs);
        try std.testing.expect(!seen_free[s]);
        try std.testing.expect(pool.slot_owner[s] < 0);
        seen_free[s] = true;
    }

    // 4. Disjoint partition of evictable slots; sticky slots are in neither LRU nor free_stack.
    for (0..pool.active_slabs) |s_usize| {
        const s: u32 = @intCast(s_usize);
        if (s < pool.sticky_slabs) {
            try std.testing.expect(!pool.in_lru[s]);
            try std.testing.expect(!seen_lru[s]);
            try std.testing.expect(!seen_free[s]);
        } else {
            try std.testing.expectEqual(seen_lru[s], pool.in_lru[s]);
            if (pool.slot_owner[s] >= 0) {
                try std.testing.expect(seen_lru[s] and !seen_free[s]);
            } else {
                try std.testing.expect(!seen_lru[s] and seen_free[s]);
            }
        }
    }
}

test "quickstream.vram_pool: randomized invariant suite across 3000 pool configurations" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5153_2216_0007);
    const rand = prng.random();

    for (0..3000) |_| {
        const ng: u32 = rand.intRangeAtMost(u32, 2, 6);
        const spg: u32 = rand.intRangeAtMost(u32, 2, 4);
        const total = ng * spg;
        const cap: u32 = rand.intRangeAtMost(u32, spg, total);
        var pool = try qst.VramSlabPool.init(allocator, 0x10000, 4096, ng, spg, cap);
        defer pool.deinit();
        if (rand.boolean()) try pool.populateInitial(rand.intRangeAtMost(u32, 0, cap));
        try checkVramPoolInvariants(allocator, &pool);

        for (0..60) |_| {
            const op = rand.intRangeAtMost(u8, 0, 6);
            switch (op) {
                0, 1 => {
                    const out = pool.acquireOrEvict(rand.uintLessThan(u32, total)) catch continue;
                    // Exercise abortPromote rollback on a subset of miss promotions.
                    if (out == .miss_promote and rand.uintLessThan(u8, 4) == 0) {
                        _ = pool.abortPromote(out.miss_promote.slot) catch {};
                    }
                },
                2 => _ = pool.pin(rand.uintLessThan(u32, total)),
                3 => pool.unpinAll(),
                4 => _ = pool.restoreSlot1to1(rand.uintLessThan(u32, pool.active_slabs)) catch {},
                5 => {
                    if (pool.active_slabs > 1) {
                        _ = pool.setStickyPrefix(rand.uintLessThan(u32, pool.active_slabs)) catch {};
                    }
                },
                6 => {
                    if (pool.active_slabs >= pool.sticky_slabs + spg) {
                        const start = rand.intRangeAtMost(u32, pool.sticky_slabs, pool.active_slabs - spg);
                        _ = pool.assignContiguousGroup(rand.uintLessThan(u32, ng), start) catch {};
                    }
                },
                else => unreachable,
            }
            try checkVramPoolInvariants(allocator, &pool);
        }
    }
}
