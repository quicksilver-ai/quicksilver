// SPDX-License-Identifier: Apache-2.0
//! Host conformance tests for `quickgroup-llm`:
//! - Verifies compile-time `CORE_MSL` matches `quickgroup_common.assemblePortableMsl` byte-for-byte.
//! - Verifies every declared entry exists in `CORE_SOURCE` with zero `metal::` usage.
//! - Exercises the single-owner CPU reference oracle (`quicksilver.llm_ref`) for every moved op
//!   (`greedyArgmax` BF16/F32, `gdnStep`, `combine`) on the host in `zig build test`.

const std = @import("std");
const qs = @import("quicksilver");
const kg_common = @import("quickgroup_common");
const kg_llm = @import("quickgroup_llm");

test "quickgroup-llm: static CORE_MSL matches assemblePortableMsl and exports all portable entries" {
    const assembled = try kg_common.assemblePortableMsl(
        std.testing.allocator,
        kg_common.QS_KERNEL_HEADER,
        kg_llm.CORE_SOURCE,
    );
    defer std.testing.allocator.free(assembled);
    try std.testing.expectEqualStrings(assembled, kg_llm.CORE_MSL);

    try std.testing.expect(std.mem.indexOf(u8, kg_llm.CORE_SOURCE, "metal::") == null);
    for (kg_llm.CORE_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.CORE_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, kg_llm.CORE_MSL, entry) != null);
    }
}

test "quickgroup-llm: host CPU reference greedyArgmax (bf16 & f32, tie-breaking, negatives, multi-batch)" {
    // BF16: row 0 ties at index 3 and 7 -> lowest index (3) wins; row 1 all negative -> max is -0.25 at index 5.
    var logits_bf16: [2 * 8]u16 = undefined;
    for (&logits_bf16) |*v| v.* = qs.f32ToBf16(-2.0);
    logits_bf16[3] = qs.f32ToBf16(4.5);
    logits_bf16[7] = qs.f32ToBf16(4.5);
    logits_bf16[8 + 5] = qs.f32ToBf16(-0.25);

    var ids: [2]i32 = undefined;
    var vals: [2]f32 = undefined;
    try qs.llm_ref.greedyArgmax(u16, &logits_bf16, &ids, &vals, 2, 8);
    try std.testing.expectEqual(@as(i32, 3), ids[0]);
    try std.testing.expectEqual(@as(f32, 4.5), vals[0]);
    try std.testing.expectEqual(@as(i32, 5), ids[1]);
    try std.testing.expectEqual(@as(f32, -0.25), vals[1]);

    // F32: distinct fine-grained float32 values with exact tie at indices 1 and 6.
    const logits_f32 = [_]f32{
        -10.0, 3.1415925, 3.1415920, -1.0, 0.0, 2.5, 3.1415925, 1.0,
        -5.0,  -4.0,      -3.0,      -2.0, -1.5, -6.0, -7.0,    -8.0,
    };
    try qs.llm_ref.greedyArgmax(f32, &logits_f32, &ids, &vals, 2, 8);
    try std.testing.expectEqual(@as(i32, 1), ids[0]);
    try std.testing.expectEqual(@as(f32, 3.1415925), vals[0]);
    try std.testing.expectEqual(@as(i32, 4), ids[1]);
    try std.testing.expectEqual(@as(f32, -1.5), vals[1]);
}

test "quickgroup-llm: host CPU reference gdnStep updates [B, H, DV, DK] state and output" {
    const B: usize = 2;
    const H: usize = 2;
    const DK: usize = 4;
    const DV: usize = 3;

    var q: [B * H * DK]u16 = undefined;
    var k: [B * H * DK]u16 = undefined;
    var v: [B * H * DV]u16 = undefined;
    var state: [B * H * DV * DK]f32 = @splat(0.0);
    var out: [B * H * DV]u16 = undefined;

    for (&q) |*x| x.* = qs.f32ToBf16(1.0);
    for (&k) |*x| x.* = qs.f32ToBf16(0.5);
    for (&v, 0..) |*x, i| x.* = qs.f32ToBf16(@floatFromInt((i % DV) + 1));
    const decay = [_]f32{ 0.5, 0.25, 0.75, 1.0 };
    const beta = [_]f32{ 1.0, 0.5, 1.0, 0.25 };

    // Step 1 from zero state: pred = 0, delta = beta * v, s_new = 0.5 * delta, out = DK * s_new = 2 * beta * v.
    try qs.llm_ref.gdnStep(&q, &k, &v, &decay, &beta, &state, &out, B, H, DK, DV);
    for (0..B * H) |bh| {
        for (0..DV) |dv| {
            const expected: f32 = 2.0 * beta[bh] * @as(f32, @floatFromInt(dv + 1));
            try std.testing.expectEqual(qs.f32ToBf16(expected), out[bh * DV + dv]);
        }
    }

    // Step 2 with updated V verifies in-place state decay and recurrence (`s_dec = 0.25`, `pred = 0.5`, `delta = 1.5`, `s_new = 1.0`).
    v[0] = qs.f32ToBf16(2.0);
    try qs.llm_ref.gdnStep(&q, &k, &v, &decay, &beta, &state, &out, B, H, DK, DV);
    try std.testing.expectEqual(@as(f32, 1.0), state[0]);
    try std.testing.expectEqual(qs.f32ToBf16(4.0), out[0]);
}

test "quickgroup-llm: host CPU reference combine accumulates in route order" {
    const tokens: usize = 2;
    const routes: usize = 3;
    const width: usize = 5;

    var x: [tokens * routes * width]u16 = undefined;
    for (&x, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
    const weights = [_]f32{
        0.5,  0.25, 0.25,
        0.1,  0.6,  0.3,
    };
    var out: [tokens * width]u16 = undefined;
    try qs.llm_ref.combine(&x, &weights, &out, tokens, routes, width);

    for (0..tokens) |t| {
        for (0..width) |c| {
            var acc: f32 = 0.0;
            for (0..routes) |r| {
                const route_idx = t * routes + r;
                acc = @mulAdd(f32, qs.bf16ToF32(x[route_idx * width + c]), weights[route_idx], acc);
            }
            try std.testing.expectEqual(qs.f32ToBf16(acc), out[t * width + c]);
        }
    }
}
