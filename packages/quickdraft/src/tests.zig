//! Comprehensive headless CPU unit test suite for `quickdraft`.
//!
//! Covers:
//! 1. 512-node `TreeDraft` topology, non-topological parent flattening, preorder flattening,
//!    causal masks (`u8`, `bool`, packed `u64` bitset, additive `f32`), ancestor paths,
//!    path extraction, cycle/disconnected error detection, and longest-accepted-path resolution.
//! 2. Greedy & stochastic verification (linear & branching), EOS guards, token budget caps,
//!    `Philox4x32` determinism, residual fallback safety, and statistical distribution invariance.
//! 3. Batched verification (ragged & uniform-padded).
//! 4. Adaptive EV width planning (`AcceptanceTracker`, IRLS `VerifyBudget`, `StepCosts`,
//!    `ComputeKneeConfig`, `AdaptiveWidthPlan`, `SplashGroupPlanner`, `allocateSplashTreeBudget`).
//! 5. Drafter backends (`DFlash2Controller`, `MtpController`, `SuffixIndex` lookup/PLD, `RoundController`)
//!    and `B = 64` `BatchDraftPool` pack/unpack/commit/rewind.
//! 6. Pinned C ABI `extern struct` size/offset checks and end-to-end `qd_*` FFI tests.

const std = @import("std");
const cabi_error = @import("cabi_error");
const qd = @import("quickdraft");
const Handle = qd.Handle;

/// The list of the last packed group and its results, for the tests that have only one group at a time.
var packed_slots: [64]qd.PackedSlot = undefined;
var verified_slots: [64]qd.VerifiedSlot = undefined;

// ── 1. Tree Representation, Topology, Flattening & Masks ─────────────────────

test "quickdraft.tree: 512-node bitset capacity, masks, ancestor paths, and path extraction" {
    // Build a deep + branching 300-node tree (> 128 and > 256 to exercise all 8 u64 words).
    var tree = qd.TreeDraft.initRoot(1000);
    var cur: u16 = 0;
    for (1..260) |i| {
        cur = try tree.addChild(cur, @intCast(1000 + i), 0.9);
    }
    // Add a side branch off node 10 reaching node 260..299.
    var side: u16 = 10;
    for (0..40) |k| {
        side = try tree.addChild(side, @intCast(5000 + k), 0.5);
    }
    try std.testing.expectEqual(@as(u16, 300), tree.len);
    try std.testing.expectEqual(@as(u16, 259), tree.max_depth);

    // Ancestor bitset checks across u64 word boundaries (word 0, word 4).
    try std.testing.expect(tree.isAncestor(0, 259));
    try std.testing.expect(tree.isAncestor(10, 299));
    try std.testing.expect(tree.isAncestor(259, 259));
    try std.testing.expect(!tree.isAncestor(11, 299));
    try std.testing.expect(!tree.isAncestor(260, 259));

    // Packed bitset causal mask check.
    const words_per_row: usize = (300 + 63) / 64; // 5 words
    const bitset = try std.testing.allocator.alloc(u64, 300 * words_per_row);
    defer std.testing.allocator.free(bitset);
    try tree.buildCausalMaskBitset(bitset, words_per_row);
    // Node 299 sees node 10 (word 0, bit 10) and itself (word 4, bit 43), NOT node 11.
    const row299 = bitset[299 * words_per_row .. 300 * words_per_row];
    try std.testing.expect((row299[0] & (@as(u64, 1) << 10)) != 0);
    try std.testing.expect((row299[0] & (@as(u64, 1) << 11)) == 0);
    try std.testing.expect((row299[4] & (@as(u64, 1) << (299 - 256))) != 0);

    // Path extraction from side leaf 299 -> length 11 + 40 = 51 nodes.
    var path_nodes: [qd.MAX_TREE_NODES]u16 = undefined;
    const plen = try tree.extractPath(299, &path_nodes);
    try std.testing.expectEqual(@as(usize, 51), plen);
    try std.testing.expectEqual(@as(u16, 0), path_nodes[0]);
    try std.testing.expectEqual(@as(u16, 10), path_nodes[10]);
    try std.testing.expectEqual(@as(u16, 260), path_nodes[11]);
    try std.testing.expectEqual(@as(u16, 299), path_nodes[50]);
}

test "quickdraft.tree: non-topological parent flattening, cycle rejection, preorder, and longest path" {
    // Non-topological input: root is at index 2!
    //   idx 2 (tok=10, parent=-1)
    //     ├── idx 0 (tok=20, parent=2, prob=0.3) -> idx 4 (tok=40, parent=0, prob=0.9)
    //     └── idx 3 (tok=30, parent=2, prob=0.7) -> idx 1 (tok=50, parent=3, prob=0.8)
    const tokens = [_]i32{ 20, 50, 10, 30, 40 };
    const parents = [_]i32{ 2, 3, -1, 2, 0 };
    const probs = [_]f32{ 0.3, 0.8, 1.0, 0.7, 0.9 };

    const flat = try qd.TreeDraft.fromParentPointers(&tokens, &parents, &probs);
    try std.testing.expectEqual(@as(u16, 5), flat.len);
    try std.testing.expectEqual(@as(i32, 10), flat.nodes[0].token_id);
    try std.testing.expectEqual(@as(u16, 2), flat.max_depth);
    // Topological invariant: every non-root parent < node index.
    for (1..flat.len) |i| {
        try std.testing.expect(flat.nodes[i].parent.? < @as(u16, @intCast(i)));
    }

    // Preorder flatten puts the higher-prob branch (10 -> 30 -> 50) on consecutive indices 0, 1, 2!
    const pre = try flat.preorderFlatten(null);
    try std.testing.expectEqual(@as(i32, 10), pre.nodes[0].token_id);
    try std.testing.expectEqual(@as(i32, 30), pre.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 50), pre.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 20), pre.nodes[3].token_id);
    try std.testing.expectEqual(@as(i32, 40), pre.nodes[4].token_id);

    // Causal masks (`u8`, `bool`, additive `f32`) agree with ancestor relationship.
    var mask_u8: [25]u8 = undefined;
    var mask_bool: [25]bool = undefined;
    var mask_f32: [25]f32 = undefined;
    try pre.buildCausalMaskU8(&mask_u8);
    try pre.buildCausalMaskBool(&mask_bool);
    try pre.buildCausalMaskAdditiveF32(&mask_f32, -1e9);
    // Node 4 (tok=40) sees {0, 3, 4}, NOT {1, 2}.
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 0, 1, 1 }, mask_u8[20..25]);
    try std.testing.expectEqualSlices(bool, &.{ true, false, false, true, true }, mask_bool[20..25]);
    try std.testing.expectEqual(@as(f32, 0.0), mask_f32[20]);
    try std.testing.expectEqual(@as(f32, -1e9), mask_f32[21]);

    // Ancestor path table [5, 3].
    var anc_paths: [15]i32 = undefined;
    try pre.buildAncestorPaths(&anc_paths, 3);
    try std.testing.expectEqualSlices(i32, &.{ 0, 3, 4 }, anc_paths[12..15]);

    // Longest accepted path resolver: both depth-2 paths accepted -> higher cumulative log_prob (0->1->2) wins!
    const acc_all = [_]bool{ true, true, true, true, true };
    const bonuses = [_]i32{ 100, 101, 777, 103, 888 };
    const resolved = try pre.resolveLongestAcceptedPath(&acc_all, &bonuses, &.{});
    try std.testing.expectEqualSlices(u16, &.{ 0, 1, 2 }, resolved.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50, 777 }, resolved.emittedTokens());
    try std.testing.expect(!resolved.kv_compact_needed);

    // Cycle detection rejects invalid parent graph.
    const cyc_toks = [_]i32{ 1, 2, 3 };
    const cyc_pars = [_]i32{ -1, 2, 1 };
    try std.testing.expectError(error.CycleDetected, qd.TreeDraft.fromParentPointers(&cyc_toks, &cyc_pars, null));
}

// ── 2. Exact Deterministic Greedy & Stochastic Verification ──────────────────

test "quickdraft.verify: branching greedy verify, EOS guard, token budget cap, and KV compaction flag" {
    //       0 (root=10)
    //      / \
    //  1(20)  2(30)
    //   |      |
    //  3(40)  4(50)
    var tree = qd.SpecTree.initRoot(10);
    const n1 = try tree.addChild(0, 20, 0.6);
    const n2 = try tree.addChild(0, 30, 0.4);
    const n3 = try tree.addChild(n1, 40, 0.8);
    const n4 = try tree.addChild(n2, 50, 0.7);
    try std.testing.expectEqual(@as(u16, 1), n1);
    try std.testing.expectEqual(@as(u16, 2), n2);
    try std.testing.expectEqual(@as(u16, 3), n3);
    try std.testing.expectEqual(@as(u16, 4), n4);

    var toks: [5]i32 = undefined;
    var pos: [5]i32 = undefined;
    _ = try tree.fillTokenAndPositions(100, &toks, &pos);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40, 50 }, &toks);
    try std.testing.expectEqualSlices(i32, &.{ 100, 101, 101, 102, 102 }, &pos);

    // Greedy verify takes right branch (0 -> 2 -> 4) -> non-contiguous -> kv_compact_needed = true!
    const target_argmax = [_]i32{ 30, 999, 50, 888, 99 };
    const vr = try qd.verifyGreedy(&tree, &target_argmax);
    try std.testing.expectEqualSlices(u16, &.{ 0, 2, 4 }, vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50, 99 }, vr.emittedTokens());
    try std.testing.expectEqual(@as(usize, 2), vr.draftAcceptedCount());
    try std.testing.expect(vr.kv_compact_needed);

    // EOS stop guard: target predicts 50 (=EOS) after node 2 -> stops before walking into node 4!
    const eos_vr = try qd.verifyGreedyWithOptions(&tree, &target_argmax, .{ .eos_tokens = &.{50} });
    try std.testing.expect(eos_vr.stopped_on_eos);
    try std.testing.expectEqualSlices(u16, &.{ 0, 2 }, eos_vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50 }, eos_vr.emittedTokens());

    // Output token budget cap: `max_emit_tokens = 2` caps accepted drafts to 1 + 1 bonus = 2 tokens.
    const cap_vr = try qd.verifyGreedyWithOptions(&tree, &target_argmax, .{ .max_emit_tokens = 2 });
    try std.testing.expectEqualSlices(u16, &.{ 0, 2 }, cap_vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 30, 50 }, cap_vr.emittedTokens());

    // #465 addendum: biased precomputed/residual verifier family is deleted.
    try std.testing.expect(!@hasDecl(qd, "verifyStochasticPrecomputed"));
    try std.testing.expect(!@hasDecl(qd, "verifyBatchStochasticPrecomputed"));
    try std.testing.expect(!@hasDecl(qd, "verifySpeculative"));
    try std.testing.expect(!@hasDecl(qd, "computeResidualProbs"));
    try std.testing.expect(!@hasDecl(qd, "sampleResidual"));
    try std.testing.expect(!@hasDecl(qd.c_abi, "qd_verify_stochastic_precomputed"));
    try std.testing.expect(!@hasDecl(qd.c_abi, "qd_verify_residual_sample"));
}

test "quickdraft.verify: Philox4x32 bit-exact determinism and single EOS rule parity" {
    const r1 = qd.Philox4x32.init(.{ .request_id = 42, .round_id = 7 });
    const r2 = qd.Philox4x32.init(.{ .request_id = 42, .round_id = 7 });
    const r3 = qd.Philox4x32.init(.{ .request_id = 42, .round_id = 8 });

    for (0..16) |i| {
        const idx: u32 = @intCast(i);
        const draw1 = r1.uniformF32(idx);
        const draw2 = r2.uniformF32(idx);
        try std.testing.expectEqual(@as(u32, @bitCast(draw1)), @as(u32, @bitCast(draw2)));
        try std.testing.expect(draw1 >= 0.0 and draw1 < 1.0);
        try std.testing.expect(std.math.isFinite(r1.gumbelF32(idx)));
    }
    try std.testing.expect(r1.nextU32(0) != r3.nextU32(0));

    // One EOS rule across greedy and stochastic: root(0) -> child 1 (tok=1) -> child 2 (tok=2=EOS) -> child 3 (tok=3).
    // When target puts 100% probability on tok=1 at root and tok=2 (EOS) at node 1, BOTH greedy and stochastic
    // stop at terminal_node=1, accepted_nodes={0, 1}, emitted={1, 2}, bonus_token=2, stopped_on_eos=true.
    const V: usize = 4;
    const eos_tree = try qd.TreeDraft.fromLinearDraft(0, &.{ 1, 2, 3 });
    const greedy_targets = [_]i32{ 1, 2, 3, 0 };
    const g_eos = try qd.verifyGreedyWithOptions(&eos_tree, &greedy_targets, .{ .eos_tokens = &.{2} });
    var t_probs: [4 * V]f32 = @splat(0.0);
    t_probs[0 * V + 1] = 1.0;
    t_probs[1 * V + 2] = 1.0;
    t_probs[2 * V + 3] = 1.0;
    t_probs[3 * V + 0] = 1.0;
    const s_eos = try qd.verifyStochasticFullVocab(
        &eos_tree,
        V,
        &t_probs,
        null,
        .point_mass,
        .{ .request_id = 99, .round_id = 1 },
        .{ .eos_tokens = &.{2} },
        null,
    );
    try std.testing.expect(g_eos.stopped_on_eos);
    try std.testing.expect(s_eos.stopped_on_eos);
    try std.testing.expectEqual(g_eos.terminal_node, s_eos.terminal_node);
    try std.testing.expectEqual(g_eos.bonus_token, s_eos.bonus_token);
    try std.testing.expectEqualSlices(u16, g_eos.acceptedNodes(), s_eos.acceptedNodes());
    try std.testing.expectEqualSlices(i32, g_eos.emittedTokens(), s_eos.emittedTokens());
    try std.testing.expectEqualSlices(u16, &.{ 0, 1 }, s_eos.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 1, 2 }, s_eos.emittedTokens());
}

test "quickdraft.verify: exact distribution invariance (linear Leviathan & branching SpecInfer)" {
    const V: usize = 4;
    const p_target = [_]f32{ 0.40, 0.30, 0.20, 0.10 };
    const q_draft = [_]f32{ 0.10, 0.50, 0.30, 0.10 };
    const trials: usize = 30000;

    // A) Linear chain (root -> 1 draft drawn from q_draft): empirical first emitted token MUST match p_target!
    var counts_lin: [V]usize = @splat(0);
    var t_rows_lin: [2 * V]f32 = undefined;
    @memcpy(t_rows_lin[0..V], &p_target);
    @memcpy(t_rows_lin[V .. 2 * V], &p_target);
    var d_rows_lin: [2 * V]f32 = undefined;
    @memcpy(d_rows_lin[0..V], &q_draft);
    @memcpy(d_rows_lin[V .. 2 * V], &q_draft);

    for (0..trials) |t| {
        const draft_rng = qd.Philox4x32.init(.{ .request_id = 1001, .round_id = @intCast(t) });
        const draft_tok = try qd.sampleCategorical(&q_draft, draft_rng.uniformF32(0));
        const draft_arr = [_]i32{draft_tok};
        const tree = try qd.TreeDraft.fromLinearDraft(0, &draft_arr);
        const vr = try qd.verifyStochasticFullVocab(
            &tree,
            V,
            &t_rows_lin,
            &d_rows_lin,
            .q_rows,
            .{ .request_id = 2002, .round_id = @intCast(t) },
            .{},
            null,
        );
        const emitted0: usize = @intCast(vr.emitted_tokens[0]);
        counts_lin[emitted0] += 1;
    }

    for (0..V) |vi| {
        const emp: f64 = @as(f64, @floatFromInt(counts_lin[vi])) / @as(f64, @floatFromInt(trials));
        try std.testing.expect(@abs(emp - @as(f64, p_target[vi])) < 0.012);
    }

    // B) Branching tree (root -> two deterministic distinct candidate siblings 1 and 2, `draft_probs == null`):
    // SpecInfer one-hot sequential rejection MUST preserve p_target exactly!
    var counts_tree: [V]usize = @splat(0);
    var btree = qd.TreeDraft.initRoot(0);
    _ = try btree.addChild(0, 1, 1.0);
    _ = try btree.addChild(0, 2, 1.0);
    var t_rows_tree: [3 * V]f32 = undefined;
    for (0..3) |r| @memcpy(t_rows_tree[r * V .. (r + 1) * V], &p_target);

    for (0..trials) |t| {
        const vr = try qd.verifyStochasticFullVocab(
            &btree,
            V,
            &t_rows_tree,
            null,
            .point_mass,
            .{ .request_id = 3003, .round_id = @intCast(t) },
            .{},
            null,
        );
        const emitted0: usize = @intCast(vr.emitted_tokens[0]);
        counts_tree[emitted0] += 1;
    }

    for (0..V) |vi| {
        const emp: f64 = @as(f64, @floatFromInt(counts_tree[vi])) / @as(f64, @floatFromInt(trials));
        try std.testing.expect(@abs(emp - @as(f64, p_target[vi])) < 0.012);
    }
}

test "quickdraft.verify (#465): ProposalKind validation and batch seed derived from (slot_handle, round)" {
    const V: usize = 4;
    const tree = try qd.TreeDraft.fromLinearDraft(0, &.{1});
    const t_rows = [_]f32{ 0.4, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1 };
    const q_good = [_]f32{ 0.25, 0.25, 0.25, 0.25, 0.1, 0.5, 0.3, 0.1 };
    const seed: qd.VerifySeed = .{ .request_id = 7, .round_id = 1 };

    // 1. point_mass refuses non-null q rows; q_rows refuses null q rows.
    try std.testing.expectError(
        qd.VerifyError.InvalidProposal,
        qd.verifyStochasticFullVocab(&tree, V, &t_rows, &q_good, .point_mass, seed, .{}, null),
    );
    try std.testing.expectError(
        qd.VerifyError.InvalidProposal,
        qd.verifyStochasticFullVocab(&tree, V, &t_rows, null, .q_rows, seed, .{}, null),
    );

    // 2. q_rows refuses NaN, Inf, negative, unnormalized, and q[drafted_tok] == 0.
    const bad_q_rows = [_][2 * V]f32{
        .{ 0.25, 0.25, 0.25, 0.25, 0.1, std.math.nan(f32), 0.3, 0.1 }, // NaN
        .{ 0.25, 0.25, 0.25, 0.25, 0.1, std.math.inf(f32), 0.3, 0.1 }, // +Inf
        .{ 0.25, 0.25, 0.25, 0.25, -0.1, 0.6, 0.3, 0.2 }, // negative
        .{ 0.25, 0.25, 0.25, 0.25, 0.1, 0.2, 0.2, 0.1 }, // sum = 0.6 != 1
        .{ 0.25, 0.25, 0.25, 0.25, 0.5, 0.0, 0.3, 0.2 }, // q[drafted=1] == 0
    };
    for (bad_q_rows) |bad_q| {
        try std.testing.expectError(
            qd.VerifyError.InvalidProposal,
            qd.verifyStochasticFullVocab(&tree, V, &t_rows, &bad_q, .q_rows, seed, .{}, null),
        );
    }

    // 3. Batch stochastic verification derives seed from (slot_handle, round); refuses invalid handle or round == 0.
    const bad_handle_slot = [_]qd.BatchVerifySlot{.{
        .slot_handle = qd.Handle.invalid,
        .round = 1,
        .tree = &tree,
    }};
    try std.testing.expectError(
        qd.VerifyError.InvalidSeed,
        qd.verifyBatchStochasticFullVocab(&bad_handle_slot, V, &t_rows, null, .point_mass, &.{}, null, &verified_slots),
    );
    const zero_round_slot = [_]qd.BatchVerifySlot{.{
        .slot_handle = .{ .slot = 0, .generation = 1 },
        .round = 0,
        .tree = &tree,
    }};
    try std.testing.expectError(
        qd.VerifyError.InvalidSeed,
        qd.verifyBatchStochasticFullVocab(&zero_round_slot, V, &t_rows, null, .point_mass, &.{}, null, &verified_slots),
    );

    const h: qd.Handle = .{ .slot = 3, .generation = 5 };
    const good_slot = [_]qd.BatchVerifySlot{.{
        .slot_handle = h,
        .round = 9,
        .tree = &tree,
    }};
    const bvr = try qd.verifyBatchStochasticFullVocab(&good_slot, V, &t_rows, &q_good, .q_rows, &.{}, null, &verified_slots);
    const direct = try qd.verifyStochasticFullVocab(
        &tree,
        V,
        &t_rows,
        &q_good,
        .q_rows,
        .{ .request_id = h.toU64(), .round_id = 9 },
        .{},
        null,
    );
    try std.testing.expectEqualSlices(i32, direct.emittedTokens(), bvr.slots[0].result.emittedTokens());
    try std.testing.expectEqualSlices(u16, direct.acceptedNodes(), bvr.slots[0].result.acceptedNodes());
}

// ── 3. Adaptive EV Width & Splash-Tree Planner ───────────────────────────────

const Label = qd.planner.ObservedLabel;
const positions = qd.planner.MAX_TRACKED_DEPTH;

/// The posterior's mode by plain Newton steps over the dense Hessian, solved by Gauss-Jordan elimination. No caps.
fn referenceFit(labels: []const Label, prior: qd.AcceptancePrior) [1 + positions]f64 {
    const n = 1 + positions;
    var at: [n]f64 = undefined;
    at[0] = prior.slope;
    for (at[1..], prior.bias) |*a, b| a.* = b;
    const from = at;
    for (0..100) |_| {
        var system: [n][n + 1]f64 = @splat(@splat(0.0));
        for (labels) |label| {
            var x: [n]f64 = @splat(0.0);
            x[0] = label.raw_logit;
            x[1 + label.pos] = 1.0;
            var z: f64 = 0.0;
            for (at, x) |a, v| z += a * v;
            const p = 1.0 / (1.0 + @exp(-z));
            for (0..n) |i| {
                system[i][n] += (p - @as(f64, @floatFromInt(label.accepted))) * x[i];
                for (0..n) |k| system[i][k] += p * (1.0 - p) * x[i] * x[k];
            }
        }
        for (0..n) |i| {
            const precision = if (i == 0) prior.slope_precision else prior.bias_precision;
            system[i][n] += precision * (at[i] - from[i]);
            system[i][i] += precision;
        }
        for (0..n) |column| {
            const pivot = system[column][column];
            for (&system[column]) |*v| v.* /= pivot;
            for (0..n) |row| {
                if (row == column) continue;
                const factor = system[row][column];
                for (&system[row], system[column]) |*v, c| v.* -= factor * c;
            }
        }
        var largest: f64 = 0.0;
        for (&at, system) |*a, row| {
            a.* -= row[n];
            largest = @max(largest, @abs(row[n]));
        }
        if (largest < 1e-12) break;
    }
    return at;
}

fn fitDistance(a: qd.planner.CalibParams, b: [1 + positions]f64) f64 {
    var largest = @abs(a.slope - b[0]);
    for (a.bias, b[1..]) |x, y| largest = @max(largest, @abs(x - y));
    return largest;
}

fn paramsOf(p: qd.planner.CalibParams) [1 + positions]f64 {
    var out: [1 + positions]f64 = undefined;
    out[0] = p.slope;
    for (out[1..], p.bias) |*o, b| o.* = b;
    return out;
}

/// `count` uncapped labels of 7 positions, drawn from a known acceptance model.
fn drawLabels(out: []Label, slope: f64, bias: [7]f64) void {
    var prng = std.Random.DefaultPrng.init(0x7e51f1);
    const random = prng.random();
    for (out) |*label| {
        const pos = random.uintLessThan(u8, 7);
        const x: f32 = @floatCast(std.math.clamp(1.5 + 2.0 * random.floatNorm(f64), -13.0, 13.0));
        const p = 1.0 / (1.0 + @exp(-(slope * x + bias[pos])));
        label.* = .{ .raw_logit = x, .pos = pos, .accepted = @intFromBool(random.float(f64) < p) };
    }
}

test "quickdraft.planner: the acceptance fit is the posterior's mode, for both priors" {
    var labels: [qd.planner.history_cap]Label = undefined;
    const truth = [7]f64{ 0.8, 0.6, 0.4, 0.4, 0.3, 0.3, 0.2 };
    drawLabels(&labels, 0.85, truth);
    for ([_]qd.AcceptancePrior{ .dflash2, .{} }) |prior| {
        const start = qd.planner.CalibStream.init(prior).params;
        for ([_]usize{ 3, 64, labels.len }) |count| {
            const fit = qd.planner.fitAcceptance(labels[0..count], start, prior);
            try std.testing.expect(fitDistance(fit, referenceFit(labels[0..count], prior)) < 1e-6);
            const again = qd.planner.fitAcceptance(labels[0..count], fit, prior);
            try std.testing.expect(fitDistance(again, paramsOf(fit)) < 1e-6);
        }
        const all = qd.planner.fitAcceptance(&labels, start, prior);
        try std.testing.expectApproxEqAbs(@as(f32, 0.85), all.slope, 0.1);
        for (truth, all.bias[0..7]) |want, got| try std.testing.expect(@abs(want - got) < 0.3);
        // No label has a later position, so those keep the prior.
        try std.testing.expectEqualSlices(f32, prior.bias[7..], all.bias[7..]);
    }
}

test "quickdraft.planner: a label tells the fit nothing once its cap bounds its chance" {
    const prior: qd.AcceptancePrior = .dflash2;
    const start = qd.planner.CalibStream.init(prior).params;
    var labels: [1024 + 50]Label = undefined;
    drawLabels(labels[0..1024], 0.85, .{ 0.8, 0.6, 0.4, 0.4, 0.3, 0.3, 0.2 });
    const fit = qd.planner.fitAcceptance(labels[0..1024], start, prior);
    for (labels[1024..], 0..) |*label, i| {
        label.* = .{ .raw_logit = 1.0, .pos = @intCast(i % 7), .accepted = @intCast(i % 2), .cap = 1e-3 };
    }
    const bounded = qd.planner.fitAcceptance(&labels, start, prior);
    try std.testing.expect(fitDistance(bounded, paramsOf(fit)) < 1e-6);
    // Under their caps they count like any other.
    @memset(labels[1024..], .{ .raw_logit = 0.0, .pos = 0, .accepted = 0, .cap = 0.9 });
    const under = qd.planner.fitAcceptance(&labels, start, prior);
    try std.testing.expect(under.bias[0] < fit.bias[0] - 0.05);
}

test "quickdraft.planner: the fit stays finite when every label is extreme and disagrees with the start" {
    var labels: [qd.planner.history_cap]Label = undefined;
    for (&labels, 0..) |*label, i| {
        const high = i % 2 == 0;
        label.* = .{
            .raw_logit = if (high) 13.8 else -13.8,
            .pos = @intCast(i % positions),
            .accepted = @intFromBool(!high),
            .cap = if (i % 3 == 0) 0.0 else 1.0,
        };
    }
    for ([_]qd.AcceptancePrior{ .dflash2, .{} }) |prior| {
        const fit = qd.planner.fitAcceptance(&labels, qd.planner.CalibStream.init(prior).params, prior);
        for (paramsOf(fit)) |v| try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(fit.calibratedProb(1, 1.0) < 0.5);
    }
}

test "quickdraft.planner: a tree labels each row under the target's path, siblings included" {
    // The target takes 11 after the anchor, 14 after row 1 and 16 after row 4.
    var tree = qd.TreeDraft.initRoot(10);
    const rows = [_]struct { parent: u16, token: i32, prob: f32, cap: f32 }{
        .{ .parent = 0, .token = 11, .prob = 0.6, .cap = 1.0 },
        .{ .parent = 0, .token = 12, .prob = 0.3, .cap = 0.45 },
        .{ .parent = 1, .token = 13, .prob = 0.5, .cap = 0.7 },
        .{ .parent = 1, .token = 14, .prob = 0.2, .cap = -1.0 }, // accepted, but without a valid cap
        .{ .parent = 2, .token = 15, .prob = 0.4, .cap = 1.0 }, // off the path
        .{ .parent = 4, .token = 16, .prob = 0.7, .cap = 1.0 },
        .{ .parent = 6, .token = 17, .prob = 0.2, .cap = 1.0 }, // past the target's tokens
        .{ .parent = 4, .token = 18, .prob = 0.25, .cap = std.math.nan(f32) },
    };
    for (rows) |r| tree.nodes[try tree.addChild(r.parent, r.token, r.prob)].accept_cap = r.cap;

    var budget = qd.VerifyBudget.initWithPrior(.dflash2);
    const greedy = &budget.greedy;
    try std.testing.expectEqual(@as(usize, 4), greedy.recordTree(&tree, &.{ 11, 14, 16 }));
    const x = qd.planner.logitF64;
    const want = [_]Label{
        .{ .raw_logit = @floatCast(x(@as(f32, 0.6))), .pos = 0, .accepted = 1 },
        .{ .raw_logit = @floatCast(x(@as(f32, 0.3))), .pos = 0, .accepted = 0, .cap = 0.45 },
        .{ .raw_logit = @floatCast(x(@as(f32, 0.5))), .pos = 1, .accepted = 0, .cap = 0.7 },
        .{ .raw_logit = @floatCast(x(@as(f32, 0.7))), .pos = 2, .accepted = 1 },
    };
    try std.testing.expectEqualSlices(Label, &want, greedy.labels[0..greedy.len]);

    // One token of the target labels only the anchor's children, and none labels nothing.
    try std.testing.expectEqual(@as(usize, 2), greedy.recordTree(&tree, &.{11}));
    try std.testing.expectEqual(@as(usize, 0), greedy.recordTree(&tree, &.{}));
    try std.testing.expectEqual(@as(u64, 2), greedy.total_cycles);

    // The rows keep their caps when the tree is renumbered, so its labels stay the same.
    const flat = try tree.preorderFlatten(null);
    try std.testing.expectEqual(@as(usize, 4), budget.sampled.recordTree(&flat, &.{ 11, 14, 16 }));
    var caps: f32 = 0.0;
    for (budget.sampled.labels[0..4]) |label| caps += label.cap;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 + 0.45 + 0.7 + 1.0), caps, 1e-6);

    // A probability that was written past `addChild` and is none gives no label.
    for ([_]f32{ -1.0, 1.5, std.math.nan(f32) }, 0..) |prob, i| {
        tree.nodes[try tree.addChild(4, @intCast(19 + i), 0.5)].draft_prob = prob;
    }
    try std.testing.expectEqual(@as(usize, 4), greedy.recordTree(&tree, &.{ 11, 14, 16 }));

    // A chain gives the same labels through both entries.
    const probs = [_]f32{ 0.9, 0.6, 0.8 };
    const chain = try qd.TreeDraft.fromLinearDraftProbs(1, &.{ 2, 3, 4 }, &probs);
    var by_tree = qd.VerifyBudget.init();
    var by_count = qd.VerifyBudget.init();
    try std.testing.expectEqual(@as(usize, 2), by_tree.greedy.recordTree(&chain, &.{ 2, 9 }));
    try std.testing.expectEqual(@as(usize, 2), by_count.recordOutcome(&probs, 1, false));
    try std.testing.expectEqualSlices(Label, by_count.greedy.labels[0..2], by_tree.greedy.labels[0..2]);
}

test "quickdraft.planner: a budget starts at its prior, fits each policy apart, and a reset keeps the prior" {
    var budget = qd.VerifyBudget.initWithPrior(.dflash2);
    // 0.9 at the first and third position: sigmoid(0.7 * ln 9) and sigmoid(0.7 * ln 9 - 0.8).
    try std.testing.expectApproxEqAbs(@as(f32, 0.8232), budget.calibratedProb(0, 0.9, false), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6766), budget.calibratedProb(2, 0.9, true), 1e-4);
    // Without a prior the draft's probability is the chance itself, to the bit.
    try std.testing.expectEqual(@as(f32, 0.9), qd.VerifyBudget.init().calibratedProb(2, 0.9, false));

    const prior = budget.sampled.params;
    const chain: [7]f32 = @splat(0.6);
    for (0..qd.planner.refit_interval) |_| _ = budget.recordOutcome(&chain, chain.len, false);
    try std.testing.expect(budget.isFitted(false) and !budget.isFitted(true));
    for (budget.greedy.params.bias[0..7], prior.bias[0..7]) |up, from| try std.testing.expect(up > from);
    try std.testing.expectEqual(prior, budget.sampled.params);

    budget.resetAll();
    try std.testing.expectEqual(prior, budget.greedy.params);
    try std.testing.expectEqual(@as(usize, 0), budget.greedy.len);
}

test "quickdraft.planner: IRLS calibration, StepCosts, compute-knee protection, and Splash-Tree allocation" {
    // 1. Observed-label eligibility + online IRLS convergence + bit-exact determinism.
    var vb_a = qd.VerifyBudget.init();
    var vb_b = qd.VerifyBudget.init();
    const raw_over = [_]f32{ 0.85, 0.80 };
    for (0..128) |cyc| {
        const acc: usize = if ((cyc % 20) < 7) 1 else 0; // 35% true rate vs 85% raw
        _ = vb_a.recordOutcome(&raw_over, acc, false);
        _ = vb_b.recordOutcome(&raw_over, acc, false);
    }
    try std.testing.expect(vb_a.isFitted(false));
    const cal0 = vb_a.calibratedProb(0, 0.85, false);
    try std.testing.expect(cal0 > 0.25 and cal0 < 0.45);
    try std.testing.expectEqual(@as(u32, @bitCast(vb_a.greedy.params.slope)), @as(u32, @bitCast(vb_b.greedy.params.slope)));

    // 2. StepCosts warmup/spike rejection & monotone interpolation + AdaptiveWidthPlan compute knee.
    var sc = qd.StepCosts.init();
    // Warm up B=64 across W=1..8 with a compute knee jump after W=5 (W=6 jumps > 1.6x).
    const lat64 = [_]f32{ 20.0, 22.0, 24.0, 26.0, 29.0, 52.0, 68.0, 85.0 };
    for (lat64, 0..) |ms, i| {
        const w: u8 = @intCast(i + 1);
        try std.testing.expect(!sc.observe(64, w, 900.0, false)); // warmup 1
        try std.testing.expect(!sc.observe(64, w, 700.0, false)); // warmup 2
        for (0..3) |_| try std.testing.expect(sc.observe(64, w, ms, false));
    }
    // Post-trust spike > 2.5x is rejected cleanly.
    try std.testing.expect(!sc.observe(64, 4, 150.0, false));
    try std.testing.expectApproxEqAbs(@as(f32, 26.0), sc.predictMs(64, 4, 10.0, 2.0), 1e-4);

    // Compute knee token cap: max_batch_tokens_knee = 256 clamps B=64 to W <= 4!
    const plan_capped = qd.AdaptiveWidthPlan{
        .knee = .{ .max_batch_tokens_knee = 256, .max_pooled_width = 8 },
    };
    const vb_cold = qd.VerifyBudget.init();
    const high_probs = [_]f32{ 0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80 };
    const dec_capped = plan_capped.select(64, 1, 8, 2, &high_probs, false, &vb_cold, &sc);
    try std.testing.expect(dec_capped.knee_clamped);
    try std.testing.expect(dec_capped.chosen_w <= 4);

    // With 512 token knee, latency cliff at W=6 (52ms vs 29ms) stops expansion at W=5!
    const plan_cliff = qd.AdaptiveWidthPlan{
        .knee = .{ .max_batch_tokens_knee = 512, .max_pooled_width = 8, .max_step_jump_ratio = 1.60 },
    };
    const dec_cliff = plan_cliff.select(64, 1, 8, 1, &high_probs, false, &vb_cold, &sc);
    try std.testing.expectEqual(@as(u8, 5), dec_cliff.chosen_w);
    try std.testing.expect(dec_cliff.knee_clamped);

    // 3. SplashGroupPlanner B=64 pooled selection converges on optimal W=5 over W=4..6.
    var gp = qd.SplashGroupPlanner.init();
    for ([_]struct { w: u8, ms: f32, acc: u32 }{
        .{ .w = 4, .ms = 26.0, .acc = 64 * 3 }, // 3/26 = 0.115
        .{ .w = 5, .ms = 28.0, .acc = 64 * 4 }, // 4/28 = 0.143 (winner!)
        .{ .w = 6, .ms = 48.0, .acc = 64 * 4 }, // 4/48 = 0.083
    }) |arm| {
        // 2 warmup + 3 trusted samples
        for (0..5) |_| gp.recordRound(64, arm.w, arm.ms, arm.acc, false);
    }
    const chosen_gp = gp.chooseWidthInRange(64, 4, 4, 6);
    try std.testing.expectEqual(@as(u8, 5), chosen_gp);

    // 4. Splash-Tree fan-out budget allocator: high confidence allocates deeper; uncertain branches wider!
    const sharp_probs = [_]f32{ 0.95, 0.92, 0.90, 0.88, 0.85, 0.80 };
    const flat_probs = [_]f32{ 0.45, 0.40, 0.35, 0.30, 0.25, 0.20 };
    const topo_sharp = try qd.allocateSplashTreeBudget(.{
        .node_budget = 16,
        .max_depth = 6,
        .max_branch_per_node = 4,
        .min_marginal_ev = 0.01,
    }, &sharp_probs);
    const topo_flat = try qd.allocateSplashTreeBudget(.{
        .node_budget = 16,
        .max_depth = 6,
        .max_branch_per_node = 4,
        .min_marginal_ev = 0.01,
    }, &flat_probs);
    try std.testing.expectEqual(@as(u16, 16), topo_sharp.node_count);
    try std.testing.expect(topo_sharp.expected_tokens > topo_flat.expected_tokens);
    try std.testing.expect(topo_sharp.max_depth_used >= topo_flat.max_depth_used);
    try std.testing.expect(topo_flat.nodes_per_depth[1] >= topo_sharp.nodes_per_depth[1]);
}

/// Two requests that draft 0 to 3 tokens each. A round of `w` rows takes `times[w]` ms, and each next draft is right
/// with `chance`: as a fraction that adds up over the rounds, or drawn.
const GroupSim = struct {
    planner: qd.SplashGroupPlanner = .{},
    chance: f32,
    random: ?std.Random = null,
    width: u8 = 0,
    rounds: u32 = 0,
    ms: f64 = 0.0,
    tokens: f64 = 0.0,
    left_over: f64 = 0.0,
    /// The rounds that were not plain, counted from the start.
    tries: [2048]u32 = undefined,
    n_tries: usize = 0,

    const times = [_]f32{ 0.0, 6.9, 12.5, 14.6, 16.5 };

    fn patient(chance: f32) GroupSim {
        return .{ .chance = chance, .planner = .{ .max_reprobe_wait = 512, .step_costs = .{ .warmup_samples = 0 } } };
    }

    fn accepted(self: *GroupSim, w: u8) u32 {
        if (self.random) |random| {
            var sum: u32 = 2;
            for (0..2) |_| {
                for (1..w) |_| {
                    if (random.float(f32) >= self.chance) break;
                    sum += 1;
                }
            }
            return sum;
        }
        var each: f64 = 0.0;
        for (0..w) |i| each += std.math.pow(f64, self.chance, @floatFromInt(i));
        const exact = 2.0 * each + self.left_over;
        self.left_over = exact - @floor(exact);
        return @intFromFloat(@floor(exact));
    }

    fn run(self: *GroupSim, n: usize) void {
        for (0..n) |_| {
            self.width = self.planner.chooseWidthInRange(2, self.width, 1, 4);
            if (self.width > 1) {
                self.tries[self.n_tries] = self.rounds;
                self.n_tries += 1;
            }
            const got = self.accepted(self.width);
            self.rounds += 1;
            self.ms += times[self.width];
            self.tokens += @floatFromInt(got);
            self.planner.recordRound(2, self.width, times[self.width], got, false);
        }
    }

    fn againstPlain(self: *const GroupSim) f64 {
        return self.tokens / self.ms / (2.0 / times[1]) - 1.0;
    }
};

test "quickdraft.planner: a group tries another width every 64 rounds, or waits twice as long after each lost try" {
    var today: GroupSim = .{ .chance = 0.0 };
    today.run(1024);
    // 5 rounds for each of 4 widths, and then a try after every 64 plain rounds.
    try std.testing.expectEqual(@as(usize, 15 + 15), today.n_tries);
    for (today.tries[15..today.n_tries], 0..) |at, i| {
        try std.testing.expectEqual(@as(u32, @intCast(20 + 64 + 65 * i)), at);
    }

    var patient: GroupSim = .patient(0.0);
    patient.run(2048);
    // 3 rounds for each width, and waits of 64, 128, 256, 512 and 512 rounds.
    try std.testing.expectEqualSlices(u32, &.{ 76, 205, 462, 975, 1488, 2001 }, patient.tries[9..patient.n_tries]);

    // A limit below the first wait changes nothing.
    var low: GroupSim = .{ .chance = 0.0, .planner = .{ .max_reprobe_wait = 0 } };
    low.run(1024);
    try std.testing.expectEqualSlices(u32, today.tries[0..today.n_tries], low.tries[0..low.n_tries]);
}

test "quickdraft.planner: a group waits 64 rounds again after a won try or a near miss, not after a clear loss" {
    var sim: GroupSim = .patient(0.0);
    sim.run(1000);
    const lane = sim.planner.laneStateConst(2).?;
    try std.testing.expectEqual(@as(u32, 512), lane.reprobe_wait);
    // Drafts are always right from now on: the next try wins and stays.
    sim.chance = 1.0;
    while (lane.reprobe_wait != 64) {
        try std.testing.expect(sim.rounds < 1000 + 512 + 3);
        sim.run(1);
    }
    sim.run(1);
    try std.testing.expect(sim.width > 1);

    var gp: qd.SplashGroupPlanner = .{ .max_reprobe_wait = 512, .step_costs = .{ .warmup_samples = 0 } };
    const plainRounds = struct {
        fn run(p: *qd.SplashGroupPlanner, n: usize) !void {
            for (0..n) |_| {
                try std.testing.expectEqual(@as(u8, 1), p.chooseWidthInRange(2, 1, 1, 2));
                p.recordRound(2, 1, 6.9, 2, false);
            }
        }
    }.run;
    for (0..3) |_| gp.recordRound(2, 1, 6.9, 2, false);
    for (0..3) |_| gp.recordRound(2, 2, 12.5, 2, false);
    // The first round of this try looks good, the two after it do not: a clear loss.
    try plainRounds(&gp, 64);
    for ([_]u32{ 4, 2, 2 }) |got| {
        try std.testing.expectEqual(@as(u8, 2), gp.chooseWidthInRange(2, 1, 1, 2));
        gp.recordRound(2, 2, 12.5, got, false);
    }
    try std.testing.expectEqual(@as(u32, 128), gp.laneStateConst(2).?.reprobe_wait);

    // One round at 83 % of the present rate: a near miss, and plain steps go on.
    try plainRounds(&gp, 128);
    try std.testing.expectEqual(@as(u8, 2), gp.chooseWidthInRange(2, 1, 1, 2));
    gp.recordRound(2, 2, 12.5, 3, false);
    try std.testing.expectEqual(@as(u32, 64), gp.laneStateConst(2).?.reprobe_wait);
    try std.testing.expectEqual(@as(u8, 1), gp.chooseWidthInRange(2, 2, 1, 2));
}

test "quickdraft.planner: a reset of the group planner keeps its settings and forgets its rounds" {
    var gp: qd.SplashGroupPlanner = .{
        .max_reprobe_wait = 512,
        .hysteresis = 0.1,
        .knee = .{ .max_pooled_width = 3 },
        .step_costs = .{ .warmup_samples = 0 },
    };
    const fresh = gp;
    gp.recordRound(2, 1, 6.9, 2, false);
    try std.testing.expect(gp.laneStateConst(2) != null);
    gp.reset();
    try std.testing.expectEqualDeep(fresh, gp);
}

test "quickdraft.planner: longer waits and no throw-away rounds halve the cost of poor drafts and keep the good ones" {
    // 1,024 rounds of a fresh planner with drawn drafts: the mean against plain steps.
    const mean = struct {
        fn of(start: GroupSim) f64 {
            var sum: f64 = 0.0;
            for (0..100) |seed| {
                var prng = std.Random.DefaultPrng.init(seed);
                var sim = start;
                sim.random = prng.random();
                sim.run(1024);
                sum += sim.againstPlain();
            }
            return sum / 100.0;
        }
    }.of;
    try std.testing.expect(mean(.{ .chance = 0.3 }) < -0.02);
    try std.testing.expect(mean(.patient(0.3)) > -0.0125);
    try std.testing.expect(mean(.patient(0.765)) > mean(.{ .chance = 0.765 }) - 0.01);
}

// ── 4. Drafter Backends (DFlash2, MTP, N-gram) & B=64 Pool ───────────────────

test "quickdraft.drafters: DFlash2 mask block, lattice tree, sliding-window eviction, and MTP tree pruning" {
    const pool = try qd.BatchDraftPool.create(std.testing.allocator, 8);
    defer pool.destroy();

    // Registering a controller-backed kind before attaching its controller must be refused.
    try std.testing.expectError(error.InvalidState, pool.registerSlot(14, 100, 42, .dflash2));
    try std.testing.expectError(error.InvalidState, pool.registerSlot(14, 100, 42, .mtp));

    // Attach DFlash2 controller to pool (borrows KillableRef).
    var df = try qd.DFlash2Controller.init(.{
        .block_size = 8,
        .mask_token_id = 9999,
        .sliding_window = 16,
        .selector_top_k = 2,
        .max_tree_nodes = 10,
    });
    try df.attach(pool);
    defer df.deinit();

    const h = try pool.registerSlot(14, 100, 42, .dflash2);

    var blk_toks: [8]i32 = undefined;
    var blk_pos: [8]i32 = undefined;
    const w = try df.buildMaskBlock(h, 42, 6, &blk_toks, &blk_pos);
    try std.testing.expectEqual(@as(u16, 6), w);
    try std.testing.expectEqualSlices(i32, &.{ 42, 9999, 9999, 9999, 9999, 9999 }, blk_toks[0..6]);
    try std.testing.expectEqualSlices(i32, &.{ 14, 15, 16, 17, 18, 19 }, blk_pos[0..6]);

    // Build best-first DFlash2 lattice tree (3 draft steps, top_k=2).
    const c_toks = [_]i32{ 101, 102, 201, 202, 301, 302 };
    const c_probs = [_]f32{ 0.75, 0.25, 0.80, 0.20, 0.70, 0.30 };
    var df_tree: qd.TreeDraft = .{};
    try df.buildDraftTreeFromCandidates(42, 3, 2, &c_toks, &c_probs, null, 8, &df_tree);
    try std.testing.expectEqual(@as(u16, 8), df_tree.len);
    // Preorder places likeliest path 42 -> 101 -> 201 -> 301 on consecutive indices 0, 1, 2, 3!
    try std.testing.expectEqual(@as(i32, 42), df_tree.nodes[0].token_id);
    try std.testing.expectEqual(@as(i32, 101), df_tree.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 201), df_tree.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 301), df_tree.nodes[3].token_id);

    // Pack and commit through the pool's single commit entry point:
    // 3 accepted drafts -> n_commit = 4 -> kv_pos: 14 -> 18, sliding_window=16 evicts 2!
    var p_toks: [16]i32 = undefined;
    var p_pos: [16]i32 = undefined;
    const pb = try pool.packTrees(&.{h}, &.{&df_tree}, false, &p_toks, &p_pos, null, &packed_slots);
    const target_argmax = [_]i32{ 101, 201, 301, 404, 0, 0, 0, 0 };
    const vr = try qd.verifyGreedy(&df_tree, &target_argmax);
    const op = try pool.commitSingleSlot(h, pb.slots[0].round, &vr);
    try std.testing.expectEqual(@as(u32, 14), op.kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 18), op.kv_new_pos);
    try std.testing.expectEqual(@as(u32, 22), op.kv_rewind_from); // 14 + tree len 8
    try std.testing.expectEqual(@as(u32, 18), op.kv_rewind_to);
    try std.testing.expectEqual(@as(u32, 2), op.cond_evicted_this_round);
    try std.testing.expectEqual(@as(u32, 16), op.cond_window_len);
    try std.testing.expectEqual(@as(u32, 2), op.cond_window_start);

    // D09: double commit with same round MUST be refused and window/counters MUST advance only once!
    try std.testing.expectError(error.InvalidState, pool.commitSingleSlot(h, pb.slots[0].round, &vr));
    const st_after = pool.slotState(h).?;
    try std.testing.expectEqual(@as(u32, 18), st_after.kv_pos);
    try std.testing.expectEqual(@as(u64, 1), st_after.ext.dflash2.total_rounds);
    try std.testing.expectEqual(@as(u64, 3), st_after.ext.dflash2.total_accepted_drafts);
    try std.testing.expectEqual(@as(u32, 2), st_after.ext.dflash2.cond_window_start);

    // D10: DFlash2 vtableDraft with unknown handle MUST be refused with StaleSlot, never registered!
    var dummy_tree: qd.TreeDraft = .{};
    try std.testing.expectError(error.StaleSlot, df.drafter().draft(.{
        .slot_handle = .{ .slot = 55, .generation = 1 },
        .anchor_token = 42,
        .max_nodes = 4,
    }, &dummy_tree));

    // MTP sequential & tree pruning + pool controller hooks test.
    var mtp = try qd.MtpController.init(.{
        .num_heads = 4,
        .top_k = 2,
        .max_nodes = 12,
        .min_branch_prob = 0.10,
        .log_prob_threshold = -1.5,
    });
    try mtp.attach(pool);
    defer mtp.deinit();

    var mtp_seq: qd.TreeDraft = .{};
    // Step 0: ln(0.8)=-0.223; Step 1: -0.223+ln(0.6)=-0.734; Step 2: -0.734+ln(0.2)=-2.34 < -1.5 -> PRUNED!
    try mtp.expandSequential(50, &.{ 51, 52, 53, 54 }, &.{ 0.8, 0.6, 0.2, 0.9 }, &mtp_seq);
    try std.testing.expectEqual(@as(u16, 3), mtp_seq.len); // root + 2 drafts

    var mtp_tree: qd.TreeDraft = .{};
    const steps = [_]qd.MtpStepCandidates{
        .{ .tokens = &.{ 10, 11 }, .probs = &.{ 0.70, 0.30 } },
        .{ .tokens = &.{ 20, 21 }, .probs = &.{ 0.80, 0.20 } },
    };
    try mtp.expandTree(50, &steps, &mtp_tree);
    try std.testing.expect(mtp_tree.len >= 4);
    try std.testing.expectEqual(@as(i32, 10), mtp_tree.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 20), mtp_tree.nodes[2].token_id);

    // MTP pool slot lifecycle + D09 double-commit refusal + D10 unknown handle refusal.
    const hm = try pool.registerSlot(20, 50, 50, .mtp);
    try mtp.drafter().draft(.{ .slot_handle = hm, .anchor_token = 50, .max_nodes = 4 }, &dummy_tree);
    try std.testing.expectError(error.StaleSlot, mtp.drafter().draft(.{
        .slot_handle = Handle.invalid,
        .anchor_token = 50,
    }, &dummy_tree));
    const pb_m = try pool.packTrees(&.{hm}, &.{&mtp_seq}, false, &p_toks, &p_pos, null, &packed_slots);
    const vr_m = try qd.verifyGreedy(&mtp_seq, &.{ 51, 52, 99 });
    _ = try pool.commitSingleSlot(hm, pb_m.slots[0].round, &vr_m);
    try std.testing.expectError(error.InvalidState, pool.commitSingleSlot(hm, pb_m.slots[0].round, &vr_m));
    try std.testing.expectError(error.StaleSlot, pool.commitSingleSlot(Handle.invalid, 1, &vr_m));
    try std.testing.expectEqual(@as(u32, 23), pool.slotState(hm).?.kv_pos);
    try std.testing.expectEqual(@as(u64, 1), pool.slotState(hm).?.ext.mtp.total_rounds);
    try std.testing.expectEqual(@as(u64, 2), pool.slotState(hm).?.ext.mtp.total_accepted_drafts);
}

test "quickdraft.lookup: SuffixIndex tail lookup, matchBest, tailAgreement, deferred prompt, bounded capacity, and Drafter vtable" {
    // 1. Variable-order lookupTail: longest suffix, latest tie-break, and self-query exclusion.
    var idx = qd.SuffixIndex.init(std.testing.allocator);
    defer idx.deinit();

    try idx.extendI32(&.{ 1, 2, 100, 200, 1, 2, 50, 60, 1, 2 });
    var out: [4]i32 = undefined;
    const m1 = idx.lookupTail(&.{ 1, 2 }, 2, 4, 2, &out);
    try std.testing.expectEqual(@as(usize, 2), m1.len);
    try std.testing.expectEqual(@as(u8, 2), m1.matched_order);
    try std.testing.expectEqual(@as(usize, 4), m1.match_pos);
    try std.testing.expectEqualSlices(i32, &.{ 50, 60 }, out[0..m1.len]);

    try idx.extendI32(&.{ 7, 8, 9, 10, 77, 88, 99, 9, 10, 11, 22 });
    const m2 = idx.lookupTail(&.{ 7, 8, 9, 10 }, 2, 4, 3, &out);
    try std.testing.expectEqual(@as(u8, 4), m2.matched_order);
    try std.testing.expectEqualSlices(i32, &.{ 77, 88, 99 }, out[0..m2.len]);

    // 2. match vs matchBest (mlx-serve mtp_lookup.zig exact semantics): earlier occurrence with deeper suffix wins.
    var best_ix = qd.SuffixIndex.initWithConfig(std.testing.allocator, .{ .vtable_min_suffix = 4 });
    defer best_ix.deinit();
    try best_ix.extend(&.{ 9, 9, 9, 1, 2, 3, 4, 50, 51, 52, 53, 54, 7, 1, 2, 3, 4, 60, 61, 70, 9, 9, 9, 1, 2, 3 });
    const latest = best_ix.match(4, 4).?;
    try std.testing.expectEqual(@as(u32, 60), latest.draft[0]);
    try std.testing.expectEqual(@as(u32, 4), latest.suffix);
    const best = best_ix.matchBest(4, 4).?;
    try std.testing.expectEqualSlices(u32, &.{ 50, 51, 52, 53 }, best.draft);
    try std.testing.expectEqual(@as(u32, 7), best.suffix);

    // 3. Committed-only tailAgreement(): 0 when tail never appeared earlier, grows as suffix matches.
    var tail_ix = qd.SuffixIndex.init(std.testing.allocator);
    defer tail_ix.deinit();
    try tail_ix.extend(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    try std.testing.expectEqual(@as(u32, 0), tail_ix.tailAgreement());
    try tail_ix.extend(&.{ 0, 3, 4, 5, 6 });
    try std.testing.expectEqual(@as(u32, 4), tail_ix.tailAgreement());
    try tail_ix.extend(&.{7});
    try std.testing.expectEqual(@as(u32, 5), tail_ix.tailAgreement());

    // 4. Deferred prompt indexing stays off TTFT until first flush / copyAheadTree / extend.
    var def_ix = qd.SuffixIndex.initWithConfig(std.testing.allocator, .{ .vtable_min_suffix = 4 });
    defer def_ix.deinit();
    try def_ix.deferPrompt(&.{ 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30 });
    try std.testing.expect(def_ix.hasDeferredPrompt());
    try std.testing.expectEqual(@as(usize, 11), def_ix.len());
    try std.testing.expectEqual(@as(usize, 0), def_ix.toks.items.len); // not indexed yet!
    var tree: qd.TreeDraft = .{};
    const cm = (try def_ix.copyAheadTree(40, 3, 4, &tree)).?;
    try std.testing.expect(!def_ix.hasDeferredPrompt());
    try std.testing.expectEqual(@as(u32, 4), cm.suffix);
    try std.testing.expect(tree.isLinearChain());
    try std.testing.expectEqual(@as(u16, 4), tree.len);
    try std.testing.expectEqual(@as(i32, 40), tree.nodes[0].token_id);
    try std.testing.expectEqual(@as(i32, 50), tree.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 60), tree.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 70), tree.nodes[3].token_id);

    // 5. Polymorphic Drafter vtable dispatch emits linked-list TreeDraft.
    const iface = best_ix.drafter();
    try std.testing.expectEqual(qd.DrafterKind.ngram, iface.kind());
    var vtree: qd.TreeDraft = .{};
    try iface.draft(.{
        .slot_handle = Handle.invalid,
        .anchor_token = 4,
        .max_nodes = 4,
    }, &vtree);
    try std.testing.expect(vtree.isLinearChain());
    try std.testing.expectEqual(@as(u16, 4), vtree.len);
    try std.testing.expectEqual(@as(i32, 50), vtree.nodes[1].token_id);

    // 6. Bounded capacity retains trailing tokens and rebuilds 4-gram chain cleanly.
    var cap_ix = qd.SuffixIndex.initWithConfig(std.testing.allocator, .{ .max_tokens = 12 });
    defer cap_ix.deinit();
    try cap_ix.extend(&.{ 1, 2, 3, 4, 80, 81, 100, 101, 102, 103, 104, 105 });
    try cap_ix.extend(&.{ 5, 6, 7, 8, 90, 91, 5, 6, 7 });
    try std.testing.expectEqual(@as(usize, 12), cap_ix.len());
    try std.testing.expect(cap_ix.match(4, 2) == null); // evicted
    const kept_m = cap_ix.matchBest(8, 2).?;
    try std.testing.expectEqualSlices(u32, &.{ 90, 91 }, kept_m.draft);
}

test "quickdraft.drafters: B=64 BatchDraftPool ragged & padded pack, batch verify, unpack & KV rewind" {
    const B: usize = 64;
    const pool = try qd.BatchDraftPool.create(std.testing.allocator, B);
    defer pool.destroy();

    var df = try qd.DFlash2Controller.init(.{});
    try df.attach(pool);
    defer df.deinit();

    var trees: [B]qd.TreeDraft = undefined;
    var tree_ptrs: [B]*const qd.TreeDraft = undefined;
    var slot_handles: [B]Handle = undefined;

    for (0..B) |i| {
        const init_kv: u32 = @intCast(32 + i * 2);
        slot_handles[i] = try pool.registerSlot(init_kv, 100, @intCast(1000 + i), .dflash2);

        // Varying draft lengths (width 4 for even slots, width 6 for odd slots).
        if (i % 2 == 0) {
            trees[i] = try qd.TreeDraft.fromLinearDraft(@intCast(1000 + i), &.{ 10, 20, 30 });
        } else {
            trees[i] = try qd.TreeDraft.fromLinearDraft(@intCast(1000 + i), &.{ 10, 20, 30, 40, 50 });
        }
        tree_ptrs[i] = &trees[i];
    }
    try std.testing.expectEqual(@as(u16, 64), pool.activeCount());

    // 1. Uniform-padded pack: 64 * 6 = 384 contiguous tokens.
    var pad_toks: [B * 6]i32 = undefined;
    var pad_pos: [B * 6]i32 = undefined;
    var pad_par: [B * 6]i32 = undefined;
    const packed_batch = try pool.packTrees(&slot_handles, &tree_ptrs, true, &pad_toks, &pad_pos, &pad_par, &packed_slots);
    try std.testing.expectEqual(B, packed_batch.slots.len);
    try std.testing.expectEqual(@as(u16, 6), packed_batch.uniform_width);
    try std.testing.expectEqual(B * 6, packed_batch.total_tokens);

    // 2. Build target argmax predictions across all 384 packed rows:
    //    Even slots accept 2 drafts (10, 20) + bonus 901 -> 3 emitted, rewind from kv+4 to kv+3.
    //    Odd slots accept all 5 drafts + bonus 902 -> 6 emitted, zero rewind!
    var target_argmax: [B * 6]i32 = @splat(999);
    var v_slots: [B]qd.BatchVerifySlot = undefined;
    for (0..B) |i| {
        const off = packed_batch.slots[i].offset;
        v_slots[i] = .{
            .slot_handle = packed_batch.slots[i].slot_handle,
            .round = packed_batch.slots[i].round,
            .tree = tree_ptrs[i],
            .row_offset = off,
        };
        if (i % 2 == 0) {
            target_argmax[off + 0] = 10;
            target_argmax[off + 1] = 20;
            target_argmax[off + 2] = 901; // rejects 30
            target_argmax[off + 3] = 999;
        } else {
            target_argmax[off + 0] = 10;
            target_argmax[off + 1] = 20;
            target_argmax[off + 2] = 30;
            target_argmax[off + 3] = 40;
            target_argmax[off + 4] = 50;
            target_argmax[off + 5] = 902;
        }
    }

    const batch_vr = try qd.verifyBatchGreedy(&v_slots, &target_argmax, &.{}, &verified_slots);
    try std.testing.expectEqual(B, batch_vr.slots.len);
    // 32 even * 2 + 32 odd * 5 = 64 + 160 = 224 accepted drafts; +64 bonus = 288 emitted tokens.
    try std.testing.expectEqual(@as(usize, 224), batch_vr.total_accepted_drafts);
    try std.testing.expectEqual(@as(usize, 288), batch_vr.total_emitted_tokens);

    // 3. Unpack and commit KV maps across all 64 slots.
    var kv_ops: [B]qd.SlotKvOp = undefined;
    const summary = try pool.unpackAndCommit(&packed_batch, &batch_vr, &kv_ops);
    try std.testing.expectEqual(@as(usize, 64), summary.slot_count);
    try std.testing.expectEqual(@as(usize, 224), summary.total_accepted_drafts);
    try std.testing.expectEqual(@as(usize, 288), summary.total_emitted_tokens);

    // Check slot 0 (even: anchor_kv=32, logical_w=4, padded stride=6, committed=3 -> rewind 38 -> 35).
    try std.testing.expectEqual(@as(u32, 32), kv_ops[0].kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 35), kv_ops[0].kv_new_pos);
    try std.testing.expectEqual(@as(u32, 38), kv_ops[0].kv_rewind_from);
    try std.testing.expectEqual(@as(u32, 35), kv_ops[0].kv_rewind_to);
    try std.testing.expectEqual(@as(i32, 901), pool.slotState(slot_handles[0]).?.anchor_token);

    // Check slot 1 (odd: anchor_kv=34, pending=6, committed=6 -> rewind 40 -> 40, no rollback).
    try std.testing.expectEqual(@as(u32, 34), kv_ops[1].kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 40), kv_ops[1].kv_new_pos);
    try std.testing.expectEqual(@as(u32, 40), kv_ops[1].kv_rewind_from);
    try std.testing.expectEqual(@as(u32, 40), kv_ops[1].kv_rewind_to);
    try std.testing.expectEqual(@as(i32, 902), pool.slotState(slot_handles[1]).?.anchor_token);
}

// ── 5. Area 6a State-Machine, Atomicity, Round Token & Planner Tests ─────────

test "quickdraft.drafters: a pool of far more than 64 requests, with several groups packed at the same time" {
    const a = std.testing.allocator;
    const n = 1000;
    const per_group = 400; // groups of 400, 400 and 200
    const pool = try qd.BatchDraftPool.create(a, n);
    defer pool.destroy();
    try std.testing.expectError(error.InvalidConfig, qd.BatchDraftPool.create(a, std.math.maxInt(u16)));

    const handles = try a.alloc(Handle, n);
    defer a.free(handles);
    const trees = try a.alloc(qd.TreeDraft, n);
    defer a.free(trees);
    const tree_refs = try a.alloc(*const qd.TreeDraft, n);
    defer a.free(tree_refs);
    const slots = try a.alloc(qd.PackedSlot, n);
    defer a.free(slots);
    const verified = try a.alloc(qd.VerifiedSlot, n);
    defer a.free(verified);
    const kv_ops = try a.alloc(qd.SlotKvOp, per_group);
    defer a.free(kv_ops);
    const toks = try a.alloc(i32, 3 * n);
    defer a.free(toks);
    const pos = try a.alloc(i32, 3 * n);
    defer a.free(pos);
    for (handles, trees, tree_refs, 0..) |*h, *t, *r, i| {
        h.* = try pool.registerSlot(@intCast(i), 100, @intCast(i), .ngram);
        t.* = try qd.TreeDraft.fromLinearDraft(@intCast(i), if (i % 2 == 0) &.{7} else &.{ 7, 8 });
        r.* = t;
    }
    try std.testing.expectError(error.PoolFull, pool.registerSlot(0, 100, 0, .ngram));

    // A list that is too short changes nothing.
    try std.testing.expectError(error.BufferTooSmall, pool.packTrees(handles[0..2], tree_refs[0..2], false, toks, pos, null, slots[0..1]));
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(handles[0]).?.state);

    var groups: [3]qd.PackedDraftBatch = undefined;
    for (&groups, 0..) |*g, k| {
        const from = k * per_group;
        const to = @min(n, from + per_group);
        g.* = try pool.packTrees(handles[from..to], tree_refs[from..to], false, toks[3 * from ..], pos[3 * from ..], null, slots[from..]);
        try std.testing.expectEqual((to - from) / 2 * 5, g.total_tokens);
    }
    // The last group is done first. Its results come in the reverse order.
    for (0..3) |back| {
        const k = 2 - back;
        const from = k * per_group;
        const g = &groups[k];
        const argmax = try a.alloc(i32, g.total_tokens);
        defer a.free(argmax);
        const checks = try a.alloc(qd.BatchVerifySlot, g.slots.len);
        defer a.free(checks);
        for (g.slots, 0..) |s, i| {
            try std.testing.expect(Handle.eql(handles[from + i], s.slot_handle));
            try std.testing.expectEqual(@as(u16, if (i % 2 == 0) 2 else 3), s.width);
            argmax[s.offset] = 7;
            argmax[s.offset + 1] = if (s.width == 3) 8 else 9;
            if (s.width == 3) argmax[s.offset + 2] = 9;
            checks[g.slots.len - 1 - i] = .{ .slot_handle = s.slot_handle, .round = s.round, .tree = tree_refs[from + i], .row_offset = s.offset };
        }
        try std.testing.expectError(error.BatchTooLarge, qd.verifyBatchGreedy(checks, argmax, &.{}, verified[0 .. checks.len - 1]));
        const results = try qd.verifyBatchGreedy(checks, argmax, &.{}, verified);
        const sum = try pool.unpackAndCommit(g, &results, kv_ops);
        try std.testing.expectEqual(g.slots.len / 2 * 3, sum.total_accepted_drafts);
        try std.testing.expectEqual(g.slots.len / 2 * 5, sum.total_emitted_tokens);
        for (kv_ops[0..g.slots.len], from..) |op, i| {
            try std.testing.expect(Handle.eql(handles[i], op.slot_handle));
            try std.testing.expectEqual(@as(u32, @intCast(i + 2 + i % 2)), op.kv_new_pos);
        }
        // The groups before it are still open.
        if (k > 0) try std.testing.expectEqual(qd.SlotState.@"packed", pool.slotState(handles[0]).?.state);
    }

    pool.reset();
    try std.testing.expectEqual(@as(u16, 0), pool.activeCount());
    for (handles) |h| try std.testing.expectError(error.StaleSlot, pool.removeSlot(h));
    _ = try pool.registerSlot(0, 100, 0, .ngram);
}

test "quickdraft.drafters (#384/#385/D03/D05/D07/D08/D13): full state-event table, atomicity, abort, reset, and table growth" {
    const pool = try qd.BatchDraftPool.create(std.testing.allocator, 2);
    defer pool.destroy();

    const t1 = try qd.TreeDraft.fromLinearDraft(10, &.{ 11, 12 });
    const t2 = try qd.TreeDraft.fromLinearDraft(20, &.{ 21, 22 });
    const vr_ok = try qd.verifyGreedy(&t1, &.{ 11, 12, 99 });
    var toks: [16]i32 = undefined;
    var pos: [16]i32 = undefined;

    // 1. Register up to max_slots -> PoolFull on 3rd.
    const h1 = try pool.registerSlot(100, 10, 10, .ngram);
    const h2 = try pool.registerSlot(200, 2, 20, .ngram);
    try std.testing.expectError(error.PoolFull, pool.registerSlot(300, 10, 30, .ngram));
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h1).?.state);

    // 2. ready + commit / abort -> InvalidState (no mutation, #385).
    try std.testing.expectError(error.InvalidState, pool.commitSingleSlot(h1, 1, &vr_ok));
    try std.testing.expectError(error.InvalidState, pool.abort(h1, 1));
    try std.testing.expectEqual(@as(u32, 100), pool.slotState(h1).?.kv_pos);

    // 3. #384 / D13: packTrees failing on 2nd slot (stale handle or buffer too small) leaves h1 UNCHANGED!
    try std.testing.expectError(
        error.StaleSlot,
        pool.packTrees(&.{ h1, Handle.invalid }, &.{ &t1, &t2 }, false, &toks, &pos, null, &packed_slots),
    );
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h1).?.state);
    try std.testing.expectEqual(@as(u16, 0), pool.slotState(h1).?.pending_width);
    try std.testing.expectEqual(@as(u32, 0), pool.slotState(h1).?.active_round);

    var tiny: [2]i32 = undefined;
    try std.testing.expectError(
        error.BufferTooSmall,
        pool.packTrees(&.{ h1, h2 }, &.{ &t1, &t2 }, false, &tiny, &tiny, null, &packed_slots),
    );
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h1).?.state);
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h2).?.state);

    // 4. D05: duplicate handle {h1, h1} in packTrees -> InvalidState, nothing mutated!
    try std.testing.expectError(
        error.InvalidState,
        pool.packTrees(&.{ h1, h1 }, &.{ &t1, &t1 }, false, &toks, &pos, null, &packed_slots),
    );
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h1).?.state);

    // 5. Pack h1 at round r1, then abort(h1, r1) -> ready; second abort refused; r1 commit refused!
    const pb_r1 = try pool.packTrees(&.{h1}, &.{&t1}, false, &toks, &pos, null, &packed_slots);
    const r1 = pb_r1.slots[0].round;
    try std.testing.expectEqual(qd.SlotState.@"packed", pool.slotState(h1).?.state);
    // Already-packed slot cannot be re-packed.
    try std.testing.expectError(
        error.InvalidState,
        pool.packTrees(&.{h1}, &.{&t1}, false, &toks, &pos, null, &packed_slots),
    );
    // Wrong round abort/commit refused.
    try std.testing.expectError(error.InvalidState, pool.abort(h1, r1 + 99));
    try std.testing.expectError(error.InvalidState, pool.commitSingleSlot(h1, r1 + 99, &vr_ok));
    try pool.abort(h1, r1);
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h1).?.state);
    try std.testing.expectEqual(@as(u16, 0), pool.slotState(h1).?.pending_width);
    try std.testing.expectEqual(@as(u32, 100), pool.slotState(h1).?.kv_pos);
    try std.testing.expectError(error.InvalidState, pool.abort(h1, r1));
    try std.testing.expectError(error.InvalidState, pool.commitSingleSlot(h1, r1, &vr_ok));

    // 6. Re-pack h1 and h2 at round r2 -> D03: stale r1 commit refused even while h1 is packed at r2!
    const pb_r2 = try pool.packTrees(&.{ h1, h2 }, &.{ &t1, &t2 }, false, &toks, &pos, null, &packed_slots);
    try std.testing.expect(pb_r2.slots[0].round != r1);
    try std.testing.expectError(error.InvalidState, pool.commitSingleSlot(h1, r1, &vr_ok));

    // 7. D08 & Change 11: unpackAndCommit with stale round r1 paired with r2 packed batch commits NOTHING!
    const argmax_swap = [_]i32{ 11, 12, 99, 21, 88, 77 }; // h1=3 emitted, h2=2 emitted
    const bad_vslots = [_]qd.BatchVerifySlot{
        .{ .slot_handle = h2, .round = pb_r2.slots[1].round, .tree = &t2, .row_offset = pb_r2.slots[1].offset },
        .{ .slot_handle = h1, .round = r1, .tree = &t1, .row_offset = pb_r2.slots[0].offset }, // STALE round!
    };
    const bad_bvr = try qd.verifyBatchGreedy(&bad_vslots, &argmax_swap, &.{}, &verified_slots);
    var ops: [2]qd.SlotKvOp = undefined;
    try std.testing.expectError(error.InvalidState, pool.unpackAndCommit(&pb_r2, &bad_bvr, &ops));
    try std.testing.expectEqual(@as(u32, 100), pool.slotState(h1).?.kv_pos);
    try std.testing.expectEqual(@as(u32, 200), pool.slotState(h2).?.kv_pos);
    try std.testing.expectEqual(qd.SlotState.@"packed", pool.slotState(h1).?.state);
    try std.testing.expectEqual(qd.SlotState.@"packed", pool.slotState(h2).?.state);

    // 8. D07: Swapped verify result order with matching (handle, round) commits h1 -> 103 and h2 -> 202 (finished)!
    const good_vslots = [_]qd.BatchVerifySlot{
        .{ .slot_handle = h2, .round = pb_r2.slots[1].round, .tree = &t2, .row_offset = pb_r2.slots[1].offset },
        .{ .slot_handle = h1, .round = pb_r2.slots[0].round, .tree = &t1, .row_offset = pb_r2.slots[0].offset },
    };
    const good_bvr = try qd.verifyBatchGreedy(&good_vslots, &argmax_swap, &.{}, &verified_slots);
    _ = try pool.unpackAndCommit(&pb_r2, &good_bvr, &ops);
    try std.testing.expectEqual(@as(u32, 103), pool.slotState(h1).?.kv_pos);
    try std.testing.expectEqual(@as(u32, 202), pool.slotState(h2).?.kv_pos);
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h1).?.state);
    try std.testing.expectEqual(qd.SlotState.finished, pool.slotState(h2).?.state);

    // 9. finished + pack / commit / abort -> InvalidState (#385).
    try std.testing.expectError(error.InvalidState, pool.packTrees(&.{h2}, &.{&t2}, false, &toks, &pos, null, &packed_slots));
    try std.testing.expectError(error.InvalidState, pool.commitSingleSlot(h2, pb_r2.slots[1].round, &vr_ok));
    try std.testing.expectError(error.InvalidState, pool.abort(h2, pb_r2.slots[1].round));

    // 10. R3: reset() ends all live generations so pre-reset handles are StaleSlot even after re-register!
    pool.reset();
    try std.testing.expectEqual(@as(u16, 0), pool.activeCount());
    try std.testing.expectError(error.StaleSlot, pool.removeSlot(h1));
    try std.testing.expectError(error.StaleSlot, pool.commitSingleSlot(h1, pb_r2.slots[0].round, &vr_ok));
    const h1_new = try pool.registerSlot(500, 10, 10, .ngram);
    try std.testing.expect(!Handle.eql(h1, h1_new));
    try std.testing.expectError(error.StaleSlot, pool.commitSingleSlot(h1, pb_r2.slots[0].round, &vr_ok));
    try std.testing.expectEqual(@as(u32, 500), pool.slotState(h1_new).?.kv_pos);

    // 11. R7: retiring slots at maxInt(u32) grows SlotTable past max_slots without losing capacity.
    const h_max = pool.slots.setGenerationForTest(h1_new, std.math.maxInt(u32));
    try pool.removeSlot(h_max);
    const ha = try pool.registerSlot(10, 5, 1, .ngram);
    const hb = try pool.registerSlot(20, 5, 2, .ngram);
    try std.testing.expect(ha.slot != h_max.slot);
    try std.testing.expect(hb.slot != h_max.slot);
    try std.testing.expectError(error.PoolFull, pool.registerSlot(30, 5, 3, .ngram));
}

test "quickdraft.planner (Change 7): reused slot index with new Handle starts fresh per-slot EMA" {
    var pl = qd.SpecPlanner.init(.{});
    const h_old: Handle = .{ .slot = 0, .generation = 1 };
    const h_new: Handle = .{ .slot = 0, .generation = 2 };
    const probs = [_]f32{ 0.9, 0.9, 0.9 };
    _ = pl.recordDraftOutcome(h_old, &probs, 3, false);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), pl.tracker.slotAcceptedEma(h_old), 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), pl.tracker.slotAcceptedEma(h_new));

    _ = pl.recordDraftOutcome(h_new, &probs, 1, false);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), pl.tracker.slotAcceptedEma(h_new), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), pl.tracker.slotAcceptedEma(h_old), 1e-6);
}

// ── 6. Pinned C ABI v2 Audits, Layout & End-to-End FFI Verification ──────────

test "quickdraft.c_abi: cabi_error auditExports, auditNonExportModule, and auditHeaderDeclarations" {
    const c = qd.c_abi;
    const c_abi_src: [:0]const u8 = @embedFile("c_abi.zig");
    const report = try cabi_error.auditExports(std.testing.allocator, c_abi_src, .{
        .slot_ident = "Err",
        .getter_name = "qd_last_error",
        .expected_exports = c.exported_symbols,
        .infallible_exports = c.infallible_symbols,
        .forbid_at_export = true,
    });
    try std.testing.expect(report.getter_found);
    try std.testing.expectEqual(c.exported_symbols.len, report.export_count);

    try cabi_error.auditNonExportModule(@embedFile("tree.zig"));
    try cabi_error.auditNonExportModule(@embedFile("verify.zig"));
    try cabi_error.auditNonExportModule(@embedFile("planner.zig"));
    try cabi_error.auditNonExportModule(@embedFile("drafters.zig"));
    try cabi_error.auditNonExportModule(@embedFile("lookup.zig"));
    try cabi_error.auditNonExportModule(@embedFile("rounds.zig"));
    try cabi_error.auditNonExportModule(@embedFile("session.zig"));
    try cabi_error.auditNonExportModule(@embedFile("tree_draft.zig"));
    try cabi_error.auditNonExportModule(@embedFile("root.zig"));

    const header_src = @embedFile("quickdraft_header");
    const header_count = try cabi_error.auditHeaderDeclarations(
        std.testing.allocator,
        header_src,
        "qd_",
        c.exported_symbols,
    );
    try std.testing.expectEqual(c.exported_symbols.len, header_count);
}

test "quickdraft.c_abi: QdPlannerConfig defaults match SpecPlanner.init(.{})" {
    const c = qd.c_abi;
    const expected = qd.planner.SpecPlanner.init(.{});

    const cfg: c.QdPlannerConfig = .{};
    const p_cfg = c.qd_planner_create(&cfg) orelse return error.UnexpectedNull;
    defer c.qd_planner_destroy(p_cfg);
    const p_null = c.qd_planner_create(null) orelse return error.UnexpectedNull;
    defer c.qd_planner_destroy(p_null);

    for ([_]*qd.planner.SpecPlanner{ @ptrCast(@alignCast(p_cfg)), @ptrCast(@alignCast(p_null)) }) |got| {
        try std.testing.expectEqual(expected.tracker.alpha, got.tracker.alpha);
        try std.testing.expect(std.meta.eql(expected.width_plan, got.width_plan));
        try std.testing.expect(std.meta.eql(expected.group_planner.knee, got.group_planner.knee));
        try std.testing.expectEqual(expected.group_planner.hysteresis, got.group_planner.hysteresis);
    }
}

test "quickdraft.c_abi: extern struct size/offset pins, end-to-end qd_* FFI v4, ABI refusal, proposal_kind & qd_last_error" {
    const c = qd.c_abi;

    // Pinned ABI v4 layout checks matching `include/quickdraft.h`.
    try std.testing.expectEqual(@as(usize, 3104), @sizeOf(c.QdVerifyResult));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c.QdVerifyResult, "accepted_nodes"));
    try std.testing.expectEqual(@as(usize, 1040), @offsetOf(c.QdVerifyResult, "emitted_tokens"));
    try std.testing.expectEqual(@as(usize, 3088), @offsetOf(c.QdVerifyResult, "slot_handle"));
    try std.testing.expectEqual(@as(usize, 3096), @offsetOf(c.QdVerifyResult, "round"));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c.QdPlannerConfig));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(c.QdPlannerConfig, "abi_version"));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c.QdWidthDecision));
    try std.testing.expectEqual(@as(usize, 6184), @sizeOf(c.QdSplashBudgetResult));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(c.QdSlotConfig));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c.QdSlotConfig, "abi_version"));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c.QdPackedSlot));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(c.QdPackedBatchInfo));
    try std.testing.expectEqual(@as(usize, 1056), @sizeOf(c.QdSlotKvOp));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(c.QdSlotKvOp, "compact_src_rows"));

    // Version exports and old-ABI refusal (v4 and 0 refused; v5 accepted).
    try std.testing.expectEqual(@as(u32, 5), c.qd_abi_version());
    try std.testing.expectEqual(c.QD_VERSION_PACKED, c.qd_version());
    try std.testing.expectEqualStrings("0.5.0", std.mem.span(c.qd_version_string()));
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_check_abi(4));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c.qd_last_error()), "QD_ABI_VERSION=5") != null);
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_check_abi(0));
    try std.testing.expectEqual(c.QD_OK, c.qd_check_abi(c.QD_ABI_VERSION));
    try std.testing.expectEqualStrings("", std.mem.span(c.qd_last_error()));

    // Old ABI version refused in qd_planner_create.
    var bad_planner_cfg: c.QdPlannerConfig = .{};
    bad_planner_cfg.abi_version = 2;
    try std.testing.expectEqual(@as(?*c.QdPlanner, null), c.qd_planner_create(&bad_planner_cfg));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c.qd_last_error()), "QD_ABI_VERSION=5") != null);

    // Tree + Verify via C ABI (greedy + stochastic vocab with QdProposalKind).
    const t = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(t);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(t, 10));
    var c1: u16 = 0;
    var c2: u16 = 0;
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(t, 0, 20, 0.7, &c1));
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(t, c1, 30, 0.8, &c2));
    try std.testing.expectEqual(@as(u16, 3), c.qd_tree_len(t));
    try std.testing.expectEqual(@as(u16, 2), c.qd_tree_max_depth(t));

    const argmax = [_]i32{ 20, 30, 99 };
    var vres: c.QdVerifyResult = .{};
    try std.testing.expectEqual(c.QD_OK, c.qd_verify_greedy(t, &argmax, argmax.len, null, 0, c.QD_EMIT_NO_LIMIT, &vres));
    try std.testing.expectEqual(@as(u32, 3), vres.accepted_nodes_len);
    try std.testing.expectEqual(@as(u32, 3), vres.emitted_len);
    try std.testing.expectEqual(@as(i32, 99), vres.bonus_token);

    // Stochastic vocab C ABI: proposal_kind validation.
    const t_sv = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(t_sv);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(t_sv, 0));
    var sv_c1: u16 = 0;
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(t_sv, 0, 1, 0.5, &sv_c1));
    const sv_tp = [_]f32{ 0.4, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1 };
    const sv_qp = [_]f32{ 0.25, 0.25, 0.25, 0.25, 0.1, 0.5, 0.3, 0.1 };
    var sv_out: c.QdVerifyResult = .{};
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_verify_stochastic_vocab(t_sv, 4, &sv_tp, &sv_qp, c.QD_PROPOSAL_POINT_MASS, 7, 1, null, 0, c.QD_EMIT_NO_LIMIT, &sv_out));
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_verify_stochastic_vocab(t_sv, 4, &sv_tp, null, c.QD_PROPOSAL_Q_ROWS, 7, 1, null, 0, c.QD_EMIT_NO_LIMIT, &sv_out));
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_verify_stochastic_vocab(t_sv, 4, &sv_tp, null, 99, 7, 1, null, 0, c.QD_EMIT_NO_LIMIT, &sv_out));
    try std.testing.expectEqual(c.QD_OK, c.qd_verify_stochastic_vocab(t_sv, 4, &sv_tp, null, c.QD_PROPOSAL_POINT_MASS, 7, 1, null, 0, c.QD_EMIT_NO_LIMIT, &sv_out));
    try std.testing.expectEqual(c.QD_OK, c.qd_verify_stochastic_vocab(t_sv, 4, &sv_tp, &sv_qp, c.QD_PROPOSAL_Q_ROWS, 7, 1, null, 0, c.QD_EMIT_NO_LIMIT, &sv_out));

    // Planner via C ABI.
    const pl = c.qd_planner_create(null) orelse return error.UnexpectedNull;
    defer c.qd_planner_destroy(pl);
    var splash: c.QdSplashBudgetResult = .{};
    const dp = [_]f32{ 0.9, 0.8, 0.7, 0.6 };
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_planner_allocate_splash_tree(pl, 12, 4, 3, 0.4, 0.01, &dp, dp.len, false, &splash),
    );
    try std.testing.expectEqual(@as(u16, 12), splash.node_count);
    try std.testing.expect(splash.expected_tokens > 2.5);

    // N-gram via C ABI.
    const ng = c.qd_ngram_create(2, 4, 10) orelse return error.UnexpectedNull;
    defer c.qd_ngram_destroy(ng);
    const hist = [_]i32{ 5, 6, 7, 8, 9, 5, 6 };
    try std.testing.expectEqual(c.QD_OK, c.qd_ngram_ingest(ng, &hist, hist.len));
    var draft_out: [3]i32 = undefined;
    var matched_ord: u8 = 0;
    const tail_q = [_]i32{ 5, 6 };
    const n_found = c.qd_ngram_lookup(ng, &tail_q, tail_q.len, 3, &draft_out, &matched_ord);
    try std.testing.expectEqual(@as(c_int, 3), n_found);
    try std.testing.expectEqual(@as(u8, 2), matched_ord);
    try std.testing.expectEqualSlices(i32, &.{ 7, 8, 9 }, &draft_out);

    // Batch pool via C ABI v4: old ABI version refused before touching pool.
    const pool = c.qd_batch_pool_create(8) orelse return error.UnexpectedNull;
    defer c.qd_batch_pool_destroy(pool);

    const old_abi_slot_cfg = c.QdSlotConfig{
        .initial_kv_pos = 16,
        .max_new_tokens = 64,
        .anchor_token = 10,
        .drafter_kind = 2,
        .abi_version = 2,
    };
    var slot_h: u64 = c.QD_HANDLE_INVALID;
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_batch_pool_register_slot(pool, &old_abi_slot_cfg, &slot_h));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c.qd_last_error()), "QD_ABI_VERSION=5") != null);

    // Registering controller-backed kind without an attached controller returns QD_ERR_INVALID_STATE.
    const bad_cfg = c.QdSlotConfig{
        .initial_kv_pos = 16,
        .max_new_tokens = 64,
        .anchor_token = 10,
        .drafter_kind = 0, // dflash2 (unattached)
    };
    try std.testing.expectEqual(c.QD_ERR_INVALID_STATE, c.qd_batch_pool_register_slot(pool, &bad_cfg, &slot_h));
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);

    // Register ngram slot -> succeeds and clears qd_last_error.
    const scfg = c.QdSlotConfig{
        .initial_kv_pos = 16,
        .max_new_tokens = 64,
        .anchor_token = 10,
        .drafter_kind = 2, // ngram
    };
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(pool, &scfg, &slot_h));
    try std.testing.expect(slot_h != c.QD_HANDLE_INVALID);
    try std.testing.expectEqualStrings("", std.mem.span(c.qd_last_error()));
    try std.testing.expectEqual(@as(u16, 1), c.qd_batch_pool_active_count(pool));

    // Pack round r1, then abort round r1, assert second abort fails with QD_ERR_INVALID_STATE.
    const shs = [_]u64{slot_h};
    const tptrs = [_]?*const c.QdTree{t};
    var p_toks: [8]i32 = undefined;
    var p_pos: [8]i32 = undefined;
    var p_par: [8]i32 = undefined;
    var p_slots1: [1]c.QdPackedSlot = undefined;
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_batch_pool_pack_trees(pool, &shs, &tptrs, 1, false, &p_toks, &p_pos, &p_par, 8, &p_slots1, null),
    );
    const r1 = p_slots1[0].round;
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_abort_slot(pool, slot_h, r1));
    try std.testing.expectEqual(c.QD_ERR_INVALID_STATE, c.qd_batch_pool_abort_slot(pool, slot_h, r1));
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);

    // Pack round r2.
    var p_info2: c.QdPackedBatchInfo = .{};
    var p_slots2: [1]c.QdPackedSlot = undefined;
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_batch_pool_pack_trees(pool, &shs, &tptrs, 1, false, &p_toks, &p_pos, &p_par, 8, &p_slots2, &p_info2),
    );
    try std.testing.expectEqual(@as(u32, 3), p_info2.total_tokens);
    try std.testing.expectEqual(@as(u16, 3), p_slots2[0].width);
    const r2 = p_slots2[0].round;
    try std.testing.expect(r2 != r1);

    // Zero slot_handle (forgot to copy) MUST be refused with QD_ERR_STALE_SLOT.
    var kv_op: c.QdSlotKvOp = .{};
    var vres_zero = vres;
    vres_zero.slot_handle = 0;
    vres_zero.round = r2;
    try std.testing.expectEqual(c.QD_ERR_STALE_SLOT, c.qd_batch_pool_commit_slot(pool, &vres_zero, &kv_op));
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);

    // D03 through C ABI: r1 verify result presented after re-pack at r2 MUST fail with QD_ERR_INVALID_STATE.
    var vres_r1 = vres;
    vres_r1.slot_handle = slot_h;
    vres_r1.round = r1;
    try std.testing.expectEqual(c.QD_ERR_INVALID_STATE, c.qd_batch_pool_commit_slot(pool, &vres_r1, &kv_op));
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);

    // Matching (slot_handle, r2) commits cleanly and clears qd_last_error!
    var vres_r2 = vres;
    vres_r2.slot_handle = p_slots2[0].slot_handle.toU64();
    vres_r2.round = r2;
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_commit_slot(pool, &vres_r2, &kv_op));
    try std.testing.expectEqualStrings("", std.mem.span(c.qd_last_error()));
    try std.testing.expectEqual(slot_h, kv_op.slot_handle);
    try std.testing.expectEqual(@as(u32, 16), kv_op.kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 19), kv_op.kv_new_pos);
    try std.testing.expectEqual(@as(u16, 2), kv_op.accepted_drafts);

    // Remove slot and verify stale remove returns QD_ERR_STALE_SLOT + last error.
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_remove_slot(pool, slot_h));
    try std.testing.expectEqual(c.QD_ERR_STALE_SLOT, c.qd_batch_pool_remove_slot(pool, slot_h));
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);
}

test "quickdraft.tree: buildCausalMaskBitset and buildAncestorPaths reject overflowing row size" {
    const c = qd.c_abi;
    const t = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(t);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(t, 10));
    var child: u16 = 0;
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(t, 0, 20, 0.7, &child));

    const huge: usize = @as(usize, 1) << 63;
    var one_word: [1]u64 = undefined;
    // n = 2; n * (1 << 63) overflows usize and must be refused, not wrap.
    try std.testing.expectEqual(c.QD_ERR_INVALID_SHAPE, c.qd_tree_build_mask_bitset(t, &one_word, huge, one_word.len));

    // Valid controls around the exact n * words_per_row boundary (n = 2).
    var three_words: [3]u64 = @splat(0xdead);
    try std.testing.expectEqual(c.QD_ERR_INVALID_SHAPE, c.qd_tree_build_mask_bitset(t, &three_words, 2, three_words.len));
    var four_words: [4]u64 = @splat(0xdead);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_build_mask_bitset(t, &four_words, 2, four_words.len));
    try std.testing.expectEqual(@as(u64, 0b01), four_words[0]);
    try std.testing.expectEqual(@as(u64, 0), four_words[1]);
    try std.testing.expectEqual(@as(u64, 0b11), four_words[2]);
    try std.testing.expectEqual(@as(u64, 0), four_words[3]);

    var tree = qd.TreeDraft.initRoot(10);
    _ = try tree.addChild(0, 20, 0.7);
    var one_path: [1]i32 = undefined;
    try std.testing.expectError(qd.TreeError.InvalidShape, tree.buildAncestorPaths(&one_path, huge));
    try std.testing.expectError(qd.TreeError.InvalidShape, tree.buildAncestorPaths(&one_path, 2)); // stride ok but n * stride = 4 > 1
    var four_paths: [4]i32 = @splat(9);
    try tree.buildAncestorPaths(&four_paths, 2);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 1 }, &four_paths);
}

test "quickdraft.pool: packTrees refuses kv_pos + depth i32 overflow without mutating slots (Zig & C ABI)" {
    // 1. Zig API: kv_pos = INT32_MAX with 2-node tree (depth 1) and kv_pos = 2^31 with 1-node tree.
    const pool = try qd.BatchDraftPool.create(std.testing.allocator, 8);
    defer pool.destroy();
    const h_ok = try pool.registerSlot(10, 32, 30, .ngram);
    const h_max = try pool.registerSlot(std.math.maxInt(i32), 32, 20, .ngram);
    const h_hi = try pool.registerSlot(@as(u32, std.math.maxInt(i32)) + 1, 32, 10, .ngram);
    const h_fit = try pool.registerSlot(std.math.maxInt(i32) - 1, 32, 20, .ngram);

    var t1 = qd.TreeDraft.initRoot(10);
    var t2 = qd.TreeDraft.initRoot(20);
    _ = try t2.addChild(0, 21, 0.9); // max_depth = 1
    var t3 = qd.TreeDraft.initRoot(30);
    const c1 = try t3.addChild(0, 31, 0.9);
    _ = try t3.addChild(c1, 32, 0.8); // max_depth = 2

    var toks: [16]i32 = undefined;
    var pos: [16]i32 = undefined;
    var par: [16]i32 = undefined;

    // Single slot at INT32_MAX with depth-1 tree -> InvalidShape, slot stays .ready with active_round == 0.
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        pool.packTrees(&.{h_max}, &.{&t2}, false, &toks, &pos, &par, &packed_slots),
    );
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h_max).?.state);
    try std.testing.expectEqual(@as(u32, 0), pool.slotState(h_max).?.active_round);

    // Multi-slot batch [h_ok, h_max] (padded) -> InvalidShape, zero partial mutation on h_ok or h_max.
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        pool.packTrees(&.{ h_ok, h_max }, &.{ &t3, &t2 }, true, &toks, &pos, &par, &packed_slots),
    );
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h_ok).?.state);
    try std.testing.expectEqual(@as(u32, 0), pool.slotState(h_ok).?.active_round);
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h_max).?.state);
    try std.testing.expectEqual(@as(u32, 0), pool.slotState(h_max).?.active_round);

    // kv_pos = 2^31 (cannot fit in i32 even at depth 0) -> InvalidShape, slot stays .ready.
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        pool.packTrees(&.{h_hi}, &.{&t1}, false, &toks, &pos, &par, &packed_slots),
    );
    try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h_hi).?.state);
    try std.testing.expectEqual(@as(u32, 0), pool.slotState(h_hi).?.active_round);

    // Exact boundary control: kv_pos = INT32_MAX - 1 with depth-1 tree (padded to width 3) succeeds.
    const packed_ok = try pool.packTrees(&.{ h_ok, h_fit }, &.{ &t3, &t2 }, true, &toks, &pos, &par, &packed_slots);
    try std.testing.expectEqual(@as(usize, 2), packed_ok.slots.len);
    try std.testing.expectEqual(@as(i32, std.math.maxInt(i32) - 1), pos[3]);
    try std.testing.expectEqual(@as(i32, std.math.maxInt(i32)), pos[4]);
    try std.testing.expectEqual(@as(i32, std.math.maxInt(i32)), pos[5]); // pad_pos = base_pos + max_depth

    // 2. C ABI: register at INT32_MAX and 2^31 -> QD_ERR_INVALID_SHAPE, slot remains .ready.
    const c = qd.c_abi;
    const cpool = c.qd_batch_pool_create(4) orelse return error.UnexpectedNull;
    defer c.qd_batch_pool_destroy(cpool);

    const ct1 = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(ct1);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(ct1, 10));

    const ct2 = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(ct2);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(ct2, 20));
    var ch: u16 = 0;
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(ct2, 0, 21, 0.9, &ch));

    var ch_max: u64 = c.QD_HANDLE_INVALID;
    const cfg_max = c.QdSlotConfig{
        .initial_kv_pos = std.math.maxInt(i32),
        .max_new_tokens = 32,
        .anchor_token = 20,
        .drafter_kind = 2, // ngram
    };
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(cpool, &cfg_max, &ch_max));

    var ch_hi: u64 = c.QD_HANDLE_INVALID;
    const cfg_hi = c.QdSlotConfig{
        .initial_kv_pos = @as(u32, std.math.maxInt(i32)) + 1,
        .max_new_tokens = 32,
        .anchor_token = 10,
        .drafter_kind = 2, // ngram
    };
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(cpool, &cfg_hi, &ch_hi));

    var p_slots: [1]c.QdPackedSlot = undefined;
    var p_info: c.QdPackedBatchInfo = .{};

    // INT32_MAX + depth 1 -> QD_ERR_INVALID_SHAPE and non-empty qd_last_error.
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_SHAPE,
        c.qd_batch_pool_pack_trees(cpool, &[_]u64{ch_max}, &[_]?*const c.QdTree{ct2}, 1, false, &toks, &pos, &par, toks.len, &p_slots, &p_info),
    );
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);

    // 2^31 + depth 0 -> QD_ERR_INVALID_SHAPE.
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_SHAPE,
        c.qd_batch_pool_pack_trees(cpool, &[_]u64{ch_hi}, &[_]?*const c.QdTree{ct1}, 1, false, &toks, &pos, &par, toks.len, &p_slots, &p_info),
    );
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);

    // Slot ch_max is still .ready (round 1): packing a depth-0 tree (INT32_MAX + 0) succeeds.
    const ct0 = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(ct0);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(ct0, 20));
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_batch_pool_pack_trees(cpool, &[_]u64{ch_max}, &[_]?*const c.QdTree{ct0}, 1, false, &toks, &pos, &par, toks.len, &p_slots, &p_info),
    );
    try std.testing.expectEqual(@as(u32, 1), p_slots[0].round);
    try std.testing.expectEqual(@as(i32, std.math.maxInt(i32)), pos[0]);
}

test "quickdraft.pool (#1100 PR1): closed pool, 0-emit/malformed verify, capped commit consistency, anchor check, and padded rewind" {
    // 1. Anchor mismatch in packTrees refused with zero mutations across the batch (Zig & C ABI).
    {
        const pool = try qd.BatchDraftPool.create(std.testing.allocator, 4);
        defer pool.destroy();
        const h1 = try pool.registerSlot(10, 16, 100, .ngram);
        const h2 = try pool.registerSlot(20, 16, 200, .ngram);

        const t1_ok = try qd.TreeDraft.fromLinearDraft(100, &.{ 101, 102 });
        const t2_bad = try qd.TreeDraft.fromLinearDraft(999, &.{ 201, 202 }); // root 999 != slot anchor 200
        var toks: [16]i32 = undefined;
        var pos: [16]i32 = undefined;

        try std.testing.expectError(
            qd.DrafterError.InvalidState,
            pool.packTrees(&.{ h1, h2 }, &.{ &t1_ok, &t2_bad }, false, &toks, &pos, null, &packed_slots),
        );
        // Zero partial mutation on h1 or h2.
        try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h1).?.state);
        try std.testing.expectEqual(@as(u32, 0), pool.slotState(h1).?.active_round);
        try std.testing.expectEqual(@as(i32, 100), pool.slotState(h1).?.anchor_token);
        try std.testing.expectEqual(qd.SlotState.ready, pool.slotState(h2).?.state);
        try std.testing.expectEqual(@as(i32, 200), pool.slotState(h2).?.anchor_token);

        // C ABI refuses anchor mismatch with QD_ERR_INVALID_STATE and non-empty qd_last_error.
        const c = qd.c_abi;
        const cpool = c.qd_batch_pool_create(2) orelse return error.UnexpectedNull;
        defer c.qd_batch_pool_destroy(cpool);
        const ct_bad = c.qd_tree_create() orelse return error.UnexpectedNull;
        defer c.qd_tree_destroy(ct_bad);
        try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(ct_bad, 999));
        var ch: u64 = c.QD_HANDLE_INVALID;
        const scfg = c.QdSlotConfig{ .initial_kv_pos = 10, .max_new_tokens = 8, .anchor_token = 100, .drafter_kind = 2 };
        try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(cpool, &scfg, &ch));
        var p_slots: [1]c.QdPackedSlot = undefined;
        var p_info: c.QdPackedBatchInfo = .{};
        try std.testing.expectEqual(
            c.QD_ERR_INVALID_STATE,
            c.qd_batch_pool_pack_trees(cpool, &[_]u64{ch}, &[_]?*const c.QdTree{ct_bad}, 1, false, &toks, &pos, null, toks.len, &p_slots, &p_info),
        );
        try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);
    }

    // 2. Zero-emitted and malformed VerifyResult refused in commitSingleSlot, unpackAndCommit, and C ABI.
    {
        const pool = try qd.BatchDraftPool.create(std.testing.allocator, 4);
        defer pool.destroy();
        const h1 = try pool.registerSlot(50, 10, 10, .ngram);
        const h2 = try pool.registerSlot(60, 10, 20, .ngram);
        const t1 = try qd.TreeDraft.fromLinearDraft(10, &.{ 11, 12 }); // logical len 3
        const t2 = try qd.TreeDraft.fromLinearDraft(20, &.{ 21, 22, 23, 24 }); // logical len 5
        var toks: [16]i32 = undefined;
        var pos: [16]i32 = undefined;

        // Pack padded to uniform_width = 5.
        const pb = try pool.packTrees(&.{ h1, h2 }, &.{ &t1, &t2 }, true, &toks, &pos, null, &packed_slots);
        try std.testing.expectEqual(@as(u16, 5), pb.uniform_width);

        // 2a. max_emit_tokens == 0 is refused directly by verify (InvalidShape), AND a synthetic
        //     0-emitted VerifyResult is still refused by BatchDraftPool without mutating the slot!
        try std.testing.expectError(
            qd.VerifyError.InvalidShape,
            qd.verifyGreedyWithOptions(&t1, &.{ 11, 12, 99 }, .{ .max_emit_tokens = 0 }),
        );
        var vr_zero_budget: qd.VerifyResult = .{ .accepted_nodes_len = 1, .emitted_len = 0 };
        vr_zero_budget.accepted_nodes[0] = 0;
        try std.testing.expectError(
            qd.DrafterError.InvalidShape,
            pool.commitSingleSlot(h1, pb.slots[0].round, &vr_zero_budget),
        );
        try std.testing.expectEqual(qd.SlotState.@"packed", pool.slotState(h1).?.state);
        try std.testing.expectEqual(@as(u32, 50), pool.slotState(h1).?.kv_pos);
        try std.testing.expectEqual(@as(i32, 10), pool.slotState(h1).?.anchor_token);

        // 2b. Zeroed VerifyResult refused.
        const vr_empty: qd.VerifyResult = .{};
        try std.testing.expectError(qd.DrafterError.InvalidShape, pool.commitSingleSlot(h1, pb.slots[0].round, &vr_empty));

        // 2c. Accepted node pointing at a padding row (index 3 >= logical pending_width 3, even though stride is 5) refused!
        var vr_pad_oob: qd.VerifyResult = .{
            .accepted_nodes_len = 4,
            .emitted_len = 4,
            .bonus_token = 77,
        };
        vr_pad_oob.accepted_nodes[0] = 0;
        vr_pad_oob.accepted_nodes[1] = 1;
        vr_pad_oob.accepted_nodes[2] = 2;
        vr_pad_oob.accepted_nodes[3] = 3; // padding row!
        try std.testing.expectError(qd.DrafterError.InvalidShape, pool.commitSingleSlot(h1, pb.slots[0].round, &vr_pad_oob));

        // 2d. accepted_nodes[0] != 0 or non-monotonic accepted_nodes refused.
        var vr_bad_root = try qd.verifyGreedy(&t1, &.{ 11, 99, 88 });
        vr_bad_root.accepted_nodes[0] = 1;
        try std.testing.expectError(qd.DrafterError.InvalidShape, pool.commitSingleSlot(h1, pb.slots[0].round, &vr_bad_root));

        // 2e. unpackAndCommit with one valid slot (h2) and one 0-emit slot (h1) fails atomically with ZERO mutation!
        const bvr: qd.BatchVerifyResult = .{ .slots = &.{
            .{ .slot_handle = h2, .round = pb.slots[1].round, .result = try qd.verifyGreedy(&t2, &.{ 21, 22, 99, 88, 77 }) },
            .{ .slot_handle = h1, .round = pb.slots[0].round, .result = vr_zero_budget },
        } };
        var ops: [2]qd.SlotKvOp = undefined;
        try std.testing.expectError(qd.DrafterError.InvalidShape, pool.unpackAndCommit(&pb, &bvr, &ops));
        try std.testing.expectEqual(qd.SlotState.@"packed", pool.slotState(h2).?.state);
        try std.testing.expectEqual(@as(u32, 60), pool.slotState(h2).?.kv_pos);

        // 2f. Valid padded commit on h1 rewinds from kv_anchor + uniform_width (50 + 5 = 55), not 50 + 3 = 53!
        const vr_valid = try qd.verifyGreedy(&t1, &.{ 11, 99, 88 }); // 1 draft accepted + bonus 99 -> 2 committed
        const op1 = try pool.commitSingleSlot(h1, pb.slots[0].round, &vr_valid);
        try std.testing.expectEqual(@as(u32, 50), op1.kv_anchor_pos);
        try std.testing.expectEqual(@as(u32, 52), op1.kv_new_pos);
        try std.testing.expectEqual(@as(u32, 55), op1.kv_rewind_from);
        try std.testing.expectEqual(@as(u32, 52), op1.kv_rewind_to);

        // 2g. C ABI refuses zeroed QdVerifyResult with QD_ERR_INVALID_SHAPE and leaves slot intact.
        const c = qd.c_abi;
        const cpool = c.qd_batch_pool_create(2) orelse return error.UnexpectedNull;
        defer c.qd_batch_pool_destroy(cpool);
        const ct = c.qd_tree_create() orelse return error.UnexpectedNull;
        defer c.qd_tree_destroy(ct);
        try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(ct, 10));
        var ch_h: u64 = c.QD_HANDLE_INVALID;
        const scfg = c.QdSlotConfig{ .initial_kv_pos = 12, .max_new_tokens = 8, .anchor_token = 10, .drafter_kind = 2 };
        try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(cpool, &scfg, &ch_h));
        var p_slots: [1]c.QdPackedSlot = undefined;
        var p_info: c.QdPackedBatchInfo = .{};
        try std.testing.expectEqual(
            c.QD_OK,
            c.qd_batch_pool_pack_trees(cpool, &[_]u64{ch_h}, &[_]?*const c.QdTree{ct}, 1, false, &toks, &pos, null, toks.len, &p_slots, &p_info),
        );
        var zero_cvr: c.QdVerifyResult = .{ .slot_handle = ch_h, .round = p_slots[0].round };
        var c_op: c.QdSlotKvOp = .{};
        try std.testing.expectEqual(c.QD_ERR_INVALID_SHAPE, c.qd_batch_pool_commit_slot(cpool, &zero_cvr, &c_op));
        try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);
    }

    // 3. max_new_tokens truncation keeps compact_len, kv_compact_needed, accepted_drafts, anchor_token, and controller ext consistent.
    {
        const pool = try qd.BatchDraftPool.create(std.testing.allocator, 4);
        defer pool.destroy();
        var df = try qd.DFlash2Controller.init(.{ .sliding_window = 32 });
        try df.attach(pool);
        defer df.deinit();
        var mtp = try qd.MtpController.init(.{ .num_heads = 3 });
        try mtp.attach(pool);
        defer mtp.deinit();

        // Branching tree: 0(100) -> 1(101), 2(102) -> 3(103); target accepts non-contiguous path [0, 2, 3] + bonus 999.
        var branch = qd.TreeDraft.initRoot(100);
        _ = try branch.addChild(0, 101, 0.6);
        const right = try branch.addChild(0, 102, 0.4);
        _ = try branch.addChild(right, 103, 0.8);
        const vr_branch = try qd.verifyGreedy(&branch, &.{ 102, 777, 103, 999 });
        try std.testing.expectEqual(@as(usize, 3), vr_branch.accepted_nodes_len);
        try std.testing.expectEqual(@as(usize, 3), vr_branch.emitted_len);
        try std.testing.expect(vr_branch.kv_compact_needed);

        // 3a. DFlash2 slot with max_new_tokens = 1 -> truncates [0, 2, 3] to [0] (contiguous -> kv_compact_needed == false!).
        const h_df = try pool.registerSlot(10, 1, 100, .dflash2);
        var toks: [8]i32 = undefined;
        var pos: [8]i32 = undefined;
        const pb_df = try pool.packTrees(&.{h_df}, &.{&branch}, false, &toks, &pos, null, &packed_slots);
        const op_df = try pool.commitSingleSlot(h_df, pb_df.slots[0].round, &vr_branch);
        try std.testing.expectEqual(@as(u32, 11), op_df.kv_new_pos);
        try std.testing.expectEqual(@as(u16, 1), op_df.emitted_len);
        try std.testing.expectEqual(@as(u16, 0), op_df.accepted_drafts);
        try std.testing.expectEqual(@as(u16, 1), op_df.compact_len);
        try std.testing.expectEqual(@as(u16, 0), op_df.compact_src_rows[0]);
        try std.testing.expect(!op_df.kv_compact_needed);
        try std.testing.expect(op_df.finished);
        // Anchor is last emitted token (102), NOT discarded bonus_token (999); DFlash2 ext matches!
        try std.testing.expectEqual(@as(i32, 102), pool.slotState(h_df).?.anchor_token);
        try std.testing.expectEqual(@as(i32, 102), pool.slotState(h_df).?.ext.dflash2.last_anchor_token);
        try std.testing.expectEqual(@as(u64, 0), pool.slotState(h_df).?.ext.dflash2.total_accepted_drafts);
        try std.testing.expectEqual(@as(u16, 0), pool.slotState(h_df).?.last_accepted_drafts);

        // 3b. MTP slot with max_new_tokens = 2 -> truncates [0, 2, 3] to [0, 2] (still non-contiguous -> compact_needed == true, 1 draft!).
        const h_mtp = try pool.registerSlot(20, 2, 100, .mtp);
        const pb_mtp = try pool.packTrees(&.{h_mtp}, &.{&branch}, false, &toks, &pos, null, &packed_slots);
        const op_mtp = try pool.commitSingleSlot(h_mtp, pb_mtp.slots[0].round, &vr_branch);
        try std.testing.expectEqual(@as(u32, 22), op_mtp.kv_new_pos);
        try std.testing.expectEqual(@as(u16, 2), op_mtp.emitted_len);
        try std.testing.expectEqual(@as(u16, 1), op_mtp.accepted_drafts);
        try std.testing.expectEqual(@as(u16, 2), op_mtp.compact_len);
        try std.testing.expectEqualSlices(u16, &.{ 0, 2 }, op_mtp.compact_src_rows[0..op_mtp.compact_len]);
        try std.testing.expect(op_mtp.kv_compact_needed);
        try std.testing.expect(op_mtp.finished);
        try std.testing.expectEqual(@as(i32, 103), pool.slotState(h_mtp).?.anchor_token);
        try std.testing.expectEqual(@as(u64, 1), pool.slotState(h_mtp).?.ext.mtp.total_accepted_drafts);
        try std.testing.expectEqual(@as(u16, 1), pool.slotState(h_mtp).?.last_accepted_drafts);
    }

    // 4. Closed pool refuses every mutating/lookup operation without mutating state.
    {
        const pool = try qd.BatchDraftPool.create(std.testing.allocator, 4);
        defer {
            pool.closed = false;
            pool.destroy();
        }
        const h = try pool.registerSlot(10, 16, 55, .ngram);
        const t = try qd.TreeDraft.fromLinearDraft(55, &.{ 56, 57 });
        var toks: [8]i32 = undefined;
        var pos: [8]i32 = undefined;
        const pb = try pool.packTrees(&.{h}, &.{&t}, false, &toks, &pos, null, &packed_slots);
        const vr = try qd.verifyGreedy(&t, &.{ 56, 57, 99 });
        const bvr: qd.BatchVerifyResult = .{ .slots = &.{.{ .slot_handle = h, .round = pb.slots[0].round, .result = vr }} };
        var ops: [1]qd.SlotKvOp = undefined;

        // Simulate release-mode closed state (borrowed destroy() marks closed=true without freeing).
        pool.closed = true;
        try std.testing.expectEqual(@as(u16, 0), pool.activeCount());
        try std.testing.expectEqual(@as(?*const qd.PoolSlot, null), pool.slotState(h));
        try std.testing.expectError(qd.DrafterError.InvalidState, pool.registerSlot(0, 8, 1, .ngram));
        try std.testing.expectError(qd.DrafterError.InvalidState, pool.beginDraft(h, .ngram));
        try std.testing.expectError(qd.DrafterError.InvalidState, pool.packTrees(&.{h}, &.{&t}, false, &toks, &pos, null, &packed_slots));
        try std.testing.expectError(qd.DrafterError.InvalidState, pool.abort(h, pb.slots[0].round));
        try std.testing.expectError(qd.DrafterError.InvalidState, pool.commitSingleSlot(h, pb.slots[0].round, &vr));
        try std.testing.expectError(qd.DrafterError.InvalidState, pool.unpackAndCommit(&pb, &bvr, &ops));
        try std.testing.expectError(qd.DrafterError.InvalidState, pool.removeSlot(h));
        pool.reset(); // no-op when closed
        // Verify internal slot was untouched while closed.
        pool.closed = false;
        try std.testing.expectEqual(qd.SlotState.@"packed", pool.slotState(h).?.state);
        try std.testing.expectEqual(@as(u32, 10), pool.slotState(h).?.kv_pos);
    }
}

// ── 7. Best-First Marginal-EV Speculative Tree Expansion ─────────────────────

test "quickdraft.drafters: expandBestFirstTree exact EV cutoff, min_nodes floor, and step_cost_ms == 0 disable" {
    // depth_cap = 2, top_k = 2:
    //   d=0 (from root slot 0): cand[0]=10 (p=0.80), cand[1]=20 (p=0.30)
    //   d=1 from slot 0 (tok 10): cand[0]=101 (p=0.50 -> sc=0.40), cand[1]=102 (p=0.25 -> sc=0.20)
    //   d=1 from slot 1 (tok 20): cand[0]=101 (p=0.50 -> sc=0.15), cand[1]=102 (p=0.20 -> sc=0.06)
    const cands = [_]i32{
        10,  20,
        101, 102,
    };
    const probs = [_]f32{
        // d=0, parent_slot=0
        0.80, 0.30,
        // d=0, parent_slot=1 (unused by root)
        0.00, 0.00,
        // d=1, parent_slot=0
        0.50, 0.25,
        // d=1, parent_slot=1
        0.50, 0.20,
    };

    // 1. Exact marginal-EV pruning with default step_cost_ms=1.40, base_cost_ms=7.5, min_nodes=3:
    //    - Start: len=1, ev_sum=1.0
    //    - Pick (u=0, j=0, tok=10, sc=0.80): len=1 < min_nodes -> add -> len=2, ev_sum=1.80
    //    - Pick (u=1, j=0, tok=101, sc=0.40): len=2 < min_nodes -> add -> len=3, ev_sum=2.20
    //    - Pick (u=0, j=1, tok=20, sc=0.30): len=3 >= 3, cur_cost=7.5+3*1.4=11.7,
    //      min_gain = 2.20 * 1.4 / 11.7 = 0.26324786... <= 0.30 -> add -> len=4, ev_sum=2.50
    //    - Next best is (u=1, j=1, tok=102, sc=0.20): len=4 >= 3, cur_cost=7.5+4*1.4=13.1,
    //      min_gain = 2.50 * 1.4 / 13.1 = 0.26717557... > 0.20 -> STOP!
    var tree: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        1,
        &cands,
        &probs,
        2,
        2,
        .{ .max_nodes = 8, .max_children = 3, .min_nodes = 3, .step_cost_ms = 1.40, .base_cost_ms = 7.5 },
        .{},
        &.{},
        &tree,
    );
    try std.testing.expectEqual(@as(u16, 4), tree.len);
    try std.testing.expectEqual(@as(i32, 1), tree.nodes[0].token_id);
    try std.testing.expectEqual(@as(?u16, null), tree.nodes[0].parent);
    try std.testing.expectEqual(@as(f32, 1.0), tree.nodes[0].draft_prob);
    try std.testing.expectEqual(@as(f32, 1.0), tree.nodes[0].reach_prob);
    try std.testing.expectEqual(@as(f32, 0.0), tree.nodes[0].log_prob);

    try std.testing.expectEqual(@as(i32, 10), tree.nodes[1].token_id);
    try std.testing.expectEqual(@as(?u16, 0), tree.nodes[1].parent);
    try std.testing.expectEqual(@as(f32, 0.80), tree.nodes[1].draft_prob);

    try std.testing.expectEqual(@as(i32, 101), tree.nodes[2].token_id);
    try std.testing.expectEqual(@as(?u16, 1), tree.nodes[2].parent);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), tree.nodes[2].reach_prob, 1e-6);
    try std.testing.expect(tree.nodes[2].log_prob < 0.0);

    try std.testing.expectEqual(@as(i32, 20), tree.nodes[3].token_id);
    try std.testing.expectEqual(@as(?u16, 0), tree.nodes[3].parent);
    try std.testing.expectApproxEqAbs(@as(f32, 0.30), tree.nodes[3].reach_prob, 1e-6);
    try std.testing.expect(tree.nodes[3].log_prob < 0.0);

    // 2. Raising min_nodes=5 forces accepting the 0.20 node before EV pruning stops at 0.15.
    var tree_min5: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        1,
        &cands,
        &probs,
        2,
        2,
        .{ .max_nodes = 8, .max_children = 3, .min_nodes = 5, .step_cost_ms = 1.40, .base_cost_ms = 7.5 },
        .{},
        &.{},
        &tree_min5,
    );
    try std.testing.expectEqual(@as(u16, 5), tree_min5.len);
    try std.testing.expectEqual(@as(i32, 102), tree_min5.nodes[4].token_id);
    try std.testing.expectEqual(@as(?u16, 1), tree_min5.nodes[4].parent);
    try std.testing.expectApproxEqAbs(@as(f32, 0.20), tree_min5.nodes[4].reach_prob, 1e-6);
    try std.testing.expect(tree_min5.nodes[4].log_prob < 0.0);

    // 3. step_cost_ms == 0.0 disables EV pruning and expands all 7 reachable nodes (root + 2 + 4).
    var tree_no_ev: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        1,
        &cands,
        &probs,
        2,
        2,
        .{ .max_nodes = 8, .max_children = 3, .min_nodes = 1, .step_cost_ms = 0.0, .base_cost_ms = 7.5 },
        .{},
        &.{},
        &tree_no_ev,
    );
    try std.testing.expectEqual(@as(u16, 7), tree_no_ev.len);
    try std.testing.expectEqual(@as(i32, 101), tree_no_ev.nodes[5].token_id);
    try std.testing.expectEqual(@as(?u16, 3), tree_no_ev.nodes[5].parent);
    try std.testing.expectEqual(@as(i32, 102), tree_no_ev.nodes[6].token_id);
    try std.testing.expectEqual(@as(?u16, 3), tree_no_ev.nodes[6].parent);
}

test "quickdraft.drafters: expandBestFirstTree topology, max_children, dedup, stop cutoff, calibration, and tie-breaking" {
    // 1. max_children=2 with top_k=3 + stop token leaf cutoff (tok=99 stops expansion) + NaN/<=0 skip.
    const cands = [_]i32{
        99,  20,  30,
        201, 202, 203,
    };
    const probs = [_]f32{
        // d=0, slot=0: tok 99 (stop, p=0.9), tok 20 (p=0.7), tok 30 (p=0.6 -> blocked by max_children=2!)
        0.90,              0.70, 0.60,
        0.00,              0.00, 0.00,
        0.00,              0.00, 0.00,
        // d=1, slot=0 (under stop tok 99): very high probs, MUST NOT be expanded!
        0.99,              0.98, 0.97,
        // d=1, slot=1 (under tok 20): NaN and <=0 skipped, 202 (0.50) and 203 (0.40) valid
        std.math.nan(f32), 0.50, 0.40,
        // d=1, slot=2 (under tok 30)
        0.80,              0.70, 0.60,
    };

    var t1: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        7,
        &cands,
        &probs,
        2,
        3,
        .{ .max_nodes = 8, .max_children = 2, .min_nodes = 1, .step_cost_ms = 0.0 },
        .{},
        &.{99},
        &t1,
    );
    // Expected nodes: 0(7), 1(99, p=0, stop leaf), 2(20, p=0), 3(202, p=2), 4(203, p=2).
    // Root stops at 2 children (so tok 30 is excluded), stop tok 99 gets 0 children, NaN at j=0 skipped.
    try std.testing.expectEqual(@as(u16, 5), t1.len);
    try std.testing.expectEqual(@as(i32, 99), t1.nodes[1].token_id);
    try std.testing.expectEqual(@as(?u16, 0), t1.nodes[1].parent);
    try std.testing.expectEqual(@as(i32, 20), t1.nodes[2].token_id);
    try std.testing.expectEqual(@as(?u16, 0), t1.nodes[2].parent);
    try std.testing.expectEqual(@as(i32, 202), t1.nodes[3].token_id);
    try std.testing.expectEqual(@as(?u16, 2), t1.nodes[3].parent);
    try std.testing.expectEqual(@as(i32, 203), t1.nodes[4].token_id);
    try std.testing.expectEqual(@as(?u16, 2), t1.nodes[4].parent);
    // Topological order & ancestor invariants.
    for (1..t1.len) |i| {
        const p = t1.nodes[i].parent.?;
        try std.testing.expect(p < @as(u16, @intCast(i)));
        try std.testing.expectEqual(t1.nodes[p].depth + 1, t1.nodes[i].depth);
        try std.testing.expect(t1.isAncestor(p, @intCast(i)));
        try std.testing.expect(t1.isAncestor(0, @intCast(i)));
    }
    try std.testing.expect(!t1.isAncestor(1, 3));

    // 2. Sibling deduplication: duplicate token 55 under root is added only once,
    //    while token 55 under a child (different parent) IS allowed.
    const dup_cands = [_]i32{
        55, 55, 66,
        55, 77, 55,
    };
    const dup_probs = [_]f32{
        0.80, 0.75, 0.50,
        0.00, 0.00, 0.00,
        0.00, 0.00, 0.00,
        0.60, 0.40, 0.55,
        0.00, 0.00, 0.00,
        0.50, 0.30, 0.20,
    };
    var t_dup: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        1,
        &dup_cands,
        &dup_probs,
        2,
        3,
        .{ .max_nodes = 16, .max_children = 3, .min_nodes = 1, .step_cost_ms = 0.0 },
        .{},
        &.{},
        &t_dup,
    );
    // Root gets {55, 66} (2 unique children); child 55 gets {55, 77}; child 66 gets {55, 77} -> 1 + 2 + 2 + 2 = 7 nodes!
    try std.testing.expectEqual(@as(u16, 7), t_dup.len);
    for (1..t_dup.len) |i| {
        for (i + 1..t_dup.len) |j| {
            if (t_dup.nodes[i].parent == t_dup.nodes[j].parent) {
                try std.testing.expect(t_dup.nodes[i].token_id != t_dup.nodes[j].token_id);
            }
        }
    }

    // 3. EdgeCalibration (slope + decay): verify 0-ULP f64 score & decay shifting depth->width.
    //    d=0: tok 10 (p=0.80), tok 20 (p=0.50)
    //    d=1 from slot 0: tok 101 (p=0.70)
    //    Without decay (slope=1.0, decay=1.0): sc(101) = 0.8*0.7 = 0.56 > sc(20) = 0.50 -> 101 precedes 20!
    //    With slope=1.5, decay=0.6:
    //      sc(10) = 0.8^1.5 = 0.7155417527999327
    //      sc(20) = 0.5^1.5 = 0.3535533905932738  (d=0: NO decay!)
    //      sc(101) = sc(10) * (0.7^1.5 * 0.6) = 0.251445107... < sc(20) -> 20 precedes 101!
    const cal_cands = [_]i32{ 10, 20, 101, 102 };
    const cal_probs = [_]f32{
        0.80, 0.50,
        0.00, 0.00,
        0.70, 0.00,
        0.00, 0.00,
    };
    var t_uncal: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        1,
        &cal_cands,
        &cal_probs,
        2,
        2,
        .{ .max_nodes = 4, .max_children = 2, .step_cost_ms = 0.0 },
        .{ .slope = 1.0, .decay = 1.0 },
        &.{},
        &t_uncal,
    );
    try std.testing.expectEqual(@as(i32, 101), t_uncal.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 20), t_uncal.nodes[3].token_id);

    var t_cal: qd.TreeDraft = .{};
    const calib = qd.EdgeCalibration{ .slope = 1.5, .decay = 0.6, .true_mass = true };
    try qd.expandBestFirstTree(
        1,
        &cal_cands,
        &cal_probs,
        2,
        2,
        .{ .max_nodes = 4, .max_children = 2, .step_cost_ms = 0.0 },
        calib,
        &.{},
        &t_cal,
    );
    try std.testing.expectEqual(@as(i32, 10), t_cal.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 20), t_cal.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 101), t_cal.nodes[3].token_id);

    const exp_s10 = std.math.pow(f64, @as(f64, @as(f32, 0.80)), @as(f64, @as(f32, 1.5)));
    const exp_s20 = std.math.pow(f64, @as(f64, @as(f32, 0.50)), @as(f64, @as(f32, 1.5)));
    const exp_s101 = exp_s10 * (std.math.pow(f64, @as(f64, @as(f32, 0.70)), @as(f64, @as(f32, 1.5))) * @as(f64, @as(f32, 0.6)));
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(exp_s10)))), @as(u32, @bitCast(t_cal.nodes[1].reach_prob)));
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(exp_s20)))), @as(u32, @bitCast(t_cal.nodes[2].reach_prob)));
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(exp_s101)))), @as(u32, @bitCast(t_cal.nodes[3].reach_prob)));

    // 4. Deterministic strict `>` tie-breaking in ascending `(u, j)` order.
    const tie_cands = [_]i32{ 11, 22, 33, 44 };
    const tie_probs = [_]f32{
        0.50, 0.50,
        0.00, 0.00,
        1.00, 1.00,
        1.00, 1.00,
    };
    var t_tie: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        1,
        &tie_cands,
        &tie_probs,
        2,
        2,
        .{ .max_nodes = 5, .max_children = 2, .step_cost_ms = 0.0 },
        .{},
        &.{},
        &t_tie,
    );
    // Iter 1: u=0, j=0 (tok 11, 0.5) beats u=0, j=1 (tok 22, 0.5) -> node 1 = (p=0, tok=11).
    // Iter 2: u=0, j=1 (tok 22, 0.5) ties with u=1, j=0 (tok 33, 0.5); smaller u=0 wins -> node 2 = (p=0, tok=22).
    // Iter 3: u=1, j=0 (tok 33, 0.5) beats u=1, j=1 & u=2 -> node 3 = (p=1, tok=33).
    // Iter 4: u=1, j=1 (tok 44, 0.5) beats u=2, j=0 -> node 4 = (p=1, tok=44).
    try std.testing.expectEqual(@as(i32, 11), t_tie.nodes[1].token_id);
    try std.testing.expectEqual(@as(?u16, 0), t_tie.nodes[1].parent);
    try std.testing.expectEqual(@as(i32, 22), t_tie.nodes[2].token_id);
    try std.testing.expectEqual(@as(?u16, 0), t_tie.nodes[2].parent);
    try std.testing.expectEqual(@as(i32, 33), t_tie.nodes[3].token_id);
    try std.testing.expectEqual(@as(?u16, 1), t_tie.nodes[3].parent);
    try std.testing.expectEqual(@as(i32, 44), t_tie.nodes[4].token_id);
    try std.testing.expectEqual(@as(?u16, 1), t_tie.nodes[4].parent);

    // 5. Degenerate early-return cases yield 1-node root tree.
    var t_deg: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(42, &.{}, &.{}, 0, 0, .{ .max_nodes = 8 }, .{}, &.{}, &t_deg);
    try std.testing.expectEqual(@as(u16, 1), t_deg.len);
    try std.testing.expectEqual(@as(i32, 42), t_deg.nodes[0].token_id);
    try std.testing.expectEqual(@as(f32, 1.0), t_deg.nodes[0].draft_prob);

    try qd.expandBestFirstTree(43, &tie_cands, &tie_probs, 2, 2, .{ .max_nodes = 1 }, .{}, &.{}, &t_deg);
    try std.testing.expectEqual(@as(u16, 1), t_deg.len);
    try std.testing.expectEqual(@as(i32, 43), t_deg.nodes[0].token_id);

    try qd.expandBestFirstTree(44, &tie_cands, &tie_probs, 2, 2, .{ .max_nodes = 8, .max_children = 0 }, .{}, &.{}, &t_deg);
    try std.testing.expectEqual(@as(u16, 1), t_deg.len);
    try std.testing.expectEqual(@as(i32, 44), t_deg.nodes[0].token_id);

    // 6. DFlash2Controller.expandBestFirstTree respects controller max_tree_nodes cap.
    const df = try qd.DFlash2Controller.init(.{ .max_tree_nodes = 3 });
    var t_df: qd.TreeDraft = .{};
    try df.expandBestFirstTree(
        1,
        &tie_cands,
        &tie_probs,
        2,
        2,
        .{ .max_nodes = 8, .max_children = 2, .step_cost_ms = 0.0 },
        .{},
        &.{},
        &t_df,
    );
    try std.testing.expectEqual(@as(u16, 3), t_df.len);
    try std.testing.expectEqual(@as(i32, 11), t_df.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 22), t_df.nodes[2].token_id);
}

test "quickdraft.drafters: expandBestFirstTree end-to-end roundtrip with BatchDraftPool and verifyGreedyWithOptions" {
    const pool = try qd.BatchDraftPool.create(std.testing.allocator, 4);
    defer pool.destroy();

    var df = try qd.DFlash2Controller.init(.{
        .block_size = 8,
        .sliding_window = 32,
        .max_tree_nodes = 8,
    });
    try df.attach(pool);
    defer df.deinit();

    const h = try pool.registerSlot(20, 64, 100, .dflash2);

    // Expand branching tree:
    //   0(100) -> 1(201, p=0.70) -> 3(301, p=0.60, sc=0.42)
    //          -> 2(202, p=0.50) -> 4(302, p=0.70, sc=0.35)
    const cands = [_]i32{ 201, 202, 301, 302 };
    const probs = [_]f32{
        0.70, 0.50,
        0.00, 0.00,
        0.60, 0.10,
        0.10, 0.70,
    };
    var tree: qd.TreeDraft = .{};
    try df.expandBestFirstTree(
        100,
        &cands,
        &probs,
        2,
        2,
        .{ .max_nodes = 5, .max_children = 2, .min_nodes = 5, .step_cost_ms = 0.0 },
        .{},
        &.{},
        &tree,
    );
    try std.testing.expectEqual(@as(u16, 5), tree.len);
    try std.testing.expectEqual(@as(i32, 201), tree.nodes[1].token_id);
    try std.testing.expectEqual(@as(i32, 202), tree.nodes[2].token_id);
    try std.testing.expectEqual(@as(i32, 301), tree.nodes[3].token_id);
    try std.testing.expectEqual(@as(i32, 302), tree.nodes[4].token_id);

    // Pack into BatchDraftPool.
    var p_toks: [8]i32 = undefined;
    var p_pos: [8]i32 = undefined;
    var p_par: [8]i32 = undefined;
    const pb = try pool.packTrees(&.{h}, &.{&tree}, false, &p_toks, &p_pos, &p_par, &packed_slots);
    try std.testing.expectEqual(@as(usize, 5), pb.total_tokens);
    try std.testing.expectEqualSlices(i32, &.{ 100, 201, 202, 301, 302 }, p_toks[0..5]);
    try std.testing.expectEqualSlices(i32, &.{ 20, 21, 21, 22, 22 }, p_pos[0..5]);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 0, 1, 2 }, p_par[0..5]);

    // Target verifies right branch 0 -> 2(202) -> 4(302) + bonus 999 (non-contiguous -> kv_compact_needed!).
    const target_argmax = [_]i32{ 202, 888, 302, 777, 999 };
    const vr = try qd.verifyGreedyWithOptions(&tree, &target_argmax, .{ .eos_tokens = &.{999} });
    try std.testing.expectEqualSlices(u16, &.{ 0, 2, 4 }, vr.acceptedNodes());
    try std.testing.expectEqualSlices(i32, &.{ 202, 302, 999 }, vr.emittedTokens());
    try std.testing.expect(vr.kv_compact_needed);
    try std.testing.expect(vr.stopped_on_eos);

    // Commit through BatchDraftPool.
    const op = try pool.commitSingleSlot(h, pb.slots[0].round, &vr);
    try std.testing.expectEqual(@as(u32, 20), op.kv_anchor_pos);
    try std.testing.expectEqual(@as(u32, 23), op.kv_new_pos);
    try std.testing.expectEqual(@as(u32, 25), op.kv_rewind_from);
    try std.testing.expectEqual(@as(u32, 23), op.kv_rewind_to);
    try std.testing.expectEqual(@as(u16, 2), op.accepted_drafts);
    try std.testing.expectEqual(@as(u16, 3), op.emitted_len);
    try std.testing.expect(op.kv_compact_needed);
    try std.testing.expect(op.finished);
    try std.testing.expectEqualSlices(u16, &.{ 0, 2, 4 }, op.compact_src_rows[0..op.compact_len]);
    try std.testing.expectEqual(qd.SlotState.finished, pool.slotState(h).?.state);
    try std.testing.expectEqual(@as(u64, 2), pool.slotState(h).?.ext.dflash2.total_accepted_drafts);
}

test "quickdraft.drafters: expandBestFirstTree fail-closed negative tests leave out_tree untouched" {
    const valid_cands = [_]i32{ 10, 20 };
    const valid_probs = [_]f32{ 0.6, 0.4, 0.0, 0.0 };

    var sentinel = qd.TreeDraft.initRoot(777);
    _ = try sentinel.addChild(0, 888, 0.5);

    // InvalidConfig: max_nodes == 0 or > MAX_TREE_NODES.
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &valid_cands, &valid_probs, 1, 2, .{ .max_nodes = 0 }, .{}, &.{}, &sentinel),
    );
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &valid_cands, &valid_probs, 1, 2, .{ .max_nodes = qd.MAX_TREE_NODES + 1 }, .{}, &.{}, &sentinel),
    );
    // InvalidConfig: negative or non-finite budget/calib floats.
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &valid_cands, &valid_probs, 1, 2, .{ .step_cost_ms = -0.1 }, .{}, &.{}, &sentinel),
    );
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &valid_cands, &valid_probs, 1, 2, .{ .base_cost_ms = std.math.nan(f32) }, .{}, &.{}, &sentinel),
    );
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &valid_cands, &valid_probs, 1, 2, .{}, .{ .slope = -1.0 }, &.{}, &sentinel),
    );
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &valid_cands, &valid_probs, 1, 2, .{}, .{ .decay = std.math.inf(f32) }, &.{}, &sentinel),
    );

    // InvalidShape: short cand_tokens, short edge_probs, or multiplying overflow.
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        qd.expandBestFirstTree(1, valid_cands[0..1], &valid_probs, 1, 2, .{}, .{}, &.{}, &sentinel),
    );
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        qd.expandBestFirstTree(1, &valid_cands, valid_probs[0..3], 1, 2, .{}, .{}, &.{}, &sentinel),
    );
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        qd.expandBestFirstTree(1, &valid_cands, &valid_probs, std.math.maxInt(usize), 2, .{}, .{}, &.{}, &sentinel),
    );

    // Controller wrapper also fails closed on invalid max_nodes.
    const df = try qd.DFlash2Controller.init(.{});
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        df.expandBestFirstTree(1, &valid_cands, &valid_probs, 1, 2, .{ .max_nodes = 0 }, .{}, &.{}, &sentinel),
    );

    // Verify sentinel tree was NEVER mutated by any rejected call.
    try std.testing.expectEqual(@as(u16, 2), sentinel.len);
    try std.testing.expectEqual(@as(i32, 777), sentinel.nodes[0].token_id);
    try std.testing.expectEqual(@as(i32, 888), sentinel.nodes[1].token_id);
}

test "quickdraft.drafters: expandBestFirstTree 0-ULP parity vs naive reference across >64 nodes (multi-word bitset)" {
    // 10 depths x top_k=4, exercising multi-word active_parents (up to 160 nodes across words 0..2),
    // duplicates, stop tokens, non-finite/zero probs, calibration, and marginal-EV cutoffs.
    const R: usize = 10;
    const K: usize = 4;
    var cands: [R * K]i32 = undefined;
    var probs: [R * K * K]f32 = undefined;

    for (0..R) |d| {
        for (0..K) |j| {
            // Intentional duplicate at j==3 on even depths to stress sibling dedup.
            cands[d * K + j] = if ((d % 2 == 0) and j == 3)
                cands[d * K + 0]
            else
                @intCast(1000 + d * 16 + j);
        }
        for (0..K) |ps| {
            for (0..K) |j| {
                const idx = (d * K + ps) * K + j;
                if (d == 3 and ps == 1 and j == 2) {
                    probs[idx] = std.math.nan(f32);
                } else if (d == 5 and ps == 2 and j == 3) {
                    probs[idx] = -0.1;
                } else {
                    // Deterministic varied probabilities in (0.15, 0.92).
                    const h = (d * 31 + ps * 17 + j * 13) % 19;
                    probs[idx] = 0.20 + @as(f32, @floatFromInt(h)) * 0.038;
                }
            }
        }
    }

    const stops = [_]i32{ 1000 + 2 * 16 + 1, 1000 + 6 * 16 + 2 };

    const Case = struct {
        budget: qd.TreeBudget,
        calib: qd.EdgeCalibration,
    };
    const cases = [_]Case{
        // Multi-word (>128 nodes) expansion without EV pruning.
        .{
            .budget = .{ .max_nodes = 160, .max_children = 3, .min_nodes = 3, .step_cost_ms = 0.0, .base_cost_ms = 7.5 },
            .calib = .{ .slope = 1.0, .decay = 1.0 },
        },
        // Calibrated multi-word expansion with marginal-EV cutoff.
        .{
            .budget = .{ .max_nodes = 160, .max_children = 3, .min_nodes = 12, .step_cost_ms = 0.35, .base_cost_ms = 7.5 },
            .calib = .{ .slope = 1.15, .decay = 0.92, .true_mass = true },
        },
        // Default budget (max_nodes=8, step_cost_ms=1.40, base_cost_ms=7.5).
        .{
            .budget = .{},
            .calib = .{},
        },
    };

    for (cases) |tc| {
        var got: qd.TreeDraft = .{};
        try qd.expandBestFirstTree(42, &cands, &probs, R, K, tc.budget, tc.calib, &stops, &got);

        // Verbatim naive reference matching `mlx-serve` `buildBestFirstTreeEv`.
        const target_w: usize = tc.budget.max_nodes;
        var ref_tokens: [qd.MAX_TREE_NODES]i32 = @splat(0);
        var ref_parents: [qd.MAX_TREE_NODES]i32 = @splat(-1);
        var ref_is_stop: [qd.MAX_TREE_NODES]bool = @splat(false);
        var ref_raw_probs: [qd.MAX_TREE_NODES]f32 = @splat(0.0);
        var ref_cum_scores: [qd.MAX_TREE_NODES]f64 = @splat(0.0);
        var ref_depth: [qd.MAX_TREE_NODES]usize = @splat(0);
        var ref_cand_slot: [qd.MAX_TREE_NODES]usize = @splat(0);
        var ref_child_cnt: [qd.MAX_TREE_NODES]usize = @splat(0);
        var ref_len: usize = 1;
        ref_tokens[0] = 42;
        ref_raw_probs[0] = 1.0;
        ref_cum_scores[0] = 1.0;
        var ev_sum: f64 = 1.0;

        const no_calib = (tc.calib.slope == 1.0 and tc.calib.decay == 1.0);
        const slope_f64: f64 = @floatCast(tc.calib.slope);
        const decay_f64: f64 = @floatCast(tc.calib.decay);

        while (ref_len < target_w) {
            var found = false;
            var best_u: usize = 0;
            var best_j: usize = 0;
            var best_tok: i32 = 0;
            var best_sc: f64 = -1.0;
            var best_raw_p: f32 = 0.0;

            for (0..ref_len) |u| {
                const d = ref_depth[u];
                if (d >= R or ref_is_stop[u] or ref_child_cnt[u] >= tc.budget.max_children) continue;
                const row_off = (d * K + ref_cand_slot[u]) * K;
                const u_i32: i32 = @intCast(u);
                for (0..K) |j| {
                    const tok = cands[d * K + j];
                    var dup = false;
                    for (1..ref_len) |ci| {
                        if (ref_parents[ci] == u_i32 and ref_tokens[ci] == tok) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const p_raw_f32 = probs[row_off + j];
                    const p_raw: f64 = @floatCast(p_raw_f32);
                    if (!std.math.isFinite(p_raw) or p_raw <= 0.0) continue;
                    const edge_w: f64 = if (no_calib)
                        p_raw
                    else
                        std.math.pow(f64, @max(p_raw, 1e-12), slope_f64) * (if (d > 0) decay_f64 else 1.0);
                    const sc = ref_cum_scores[u] * edge_w;
                    if (!found or sc > best_sc) {
                        found = true;
                        best_u = u;
                        best_j = j;
                        best_tok = tok;
                        best_sc = sc;
                        best_raw_p = p_raw_f32;
                    }
                }
            }
            if (!found) break;
            if (tc.budget.step_cost_ms > 0.0 and ref_len >= tc.budget.min_nodes) {
                const cur_cost = @as(f64, tc.budget.base_cost_ms) + @as(f64, @floatFromInt(ref_len)) * @as(f64, tc.budget.step_cost_ms);
                const min_gain = (ev_sum * @as(f64, tc.budget.step_cost_ms)) / cur_cost;
                if (best_sc < min_gain) break;
            }

            const idx = ref_len;
            ref_tokens[idx] = best_tok;
            ref_parents[idx] = @intCast(best_u);
            ref_is_stop[idx] = (std.mem.indexOfScalar(i32, &stops, best_tok) != null);
            ref_raw_probs[idx] = best_raw_p;
            ref_cum_scores[idx] = best_sc;
            ref_depth[idx] = ref_depth[best_u] + 1;
            ref_cand_slot[idx] = best_j;
            ref_child_cnt[best_u] += 1;
            ev_sum += best_sc;
            ref_len += 1;
        }

        try std.testing.expectEqual(@as(u16, @intCast(ref_len)), got.len);
        if (tc.budget.step_cost_ms == 0.0) {
            try std.testing.expectEqual(@as(u16, 160), got.len); // Confirms multi-word bitset (>128 nodes) exercised!
        }
        for (0..ref_len) |i| {
            try std.testing.expectEqual(ref_tokens[i], got.nodes[i].token_id);
            const got_parent: i32 = if (got.nodes[i].parent) |p| @as(i32, p) else -1;
            try std.testing.expectEqual(ref_parents[i], got_parent);
            try std.testing.expectEqual(@as(u16, @intCast(ref_depth[i])), got.nodes[i].depth);
            try std.testing.expectEqual(@as(u32, @bitCast(ref_raw_probs[i])), @as(u32, @bitCast(got.nodes[i].draft_prob)));
            const exp_sc_f32: f32 = @floatCast(ref_cum_scores[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(exp_sc_f32)), @as(u32, @bitCast(got.nodes[i].reach_prob)));
            try std.testing.expect(got.nodes[i].log_prob <= 0.0);
        }
    }
}

test "quickdraft.drafters (#2358): calibrated expandBestFirstTree matches Splash TreeEntries reference 0-ULP across mass caps, negative slope, ties, duplicates, and >64 nodes" {
    const R: usize = 8;
    const K: usize = 5;
    var cands: [R * K]i32 = undefined;
    var probs: [R * K * K]f32 = undefined;

    for (0..R) |d| {
        for (0..K) |j| {
            // Duplicate candidate token at j==4 on even depths to verify canonical highest-q dedup.
            cands[d * K + j] = if ((d % 2 == 0) and j == 4)
                cands[d * K + 1]
            else
                @intCast(2000 + d * 16 + j);
        }
        for (0..K) |ps| {
            for (0..K) |j| {
                const idx = (d * K + ps) * K + j;
                if (d == 2 and ps == 1 and j == 3) {
                    probs[idx] = std.math.nan(f32);
                } else if (d == 4 and ps == 0 and j == 2) {
                    probs[idx] = 0.0;
                } else if (d == 0 and ps == 0) {
                    // Sum > 1.0 under root to force sibling mass conservation & cap saturation.
                    const root_p = [_]f32{ 0.80, 0.55, 0.45, 0.25, 0.90 };
                    probs[idx] = root_p[j];
                } else {
                    const h = (d * 23 + ps * 11 + j * 7) % 13;
                    probs[idx] = 0.25 + @as(f32, @floatFromInt(h)) * 0.055;
                }
            }
        }
    }

    const stops = [_]i32{ 2000 + 1 * 16 + 2, 2000 + 3 * 16 + 0 };

    const dflash2_params = qd.VerifyBudget.initWithPrior(.dflash2).params(false);
    const identity_params: qd.CalibParams = .{};
    const zero_slope_params: qd.CalibParams = .{ .fitted = true, .slope = 0.0, .bias = @splat(-0.2) };
    const neg_slope_params: qd.CalibParams = .{ .fitted = true, .slope = -0.8, .bias = @splat(-0.1) };

    const Case = struct {
        budget: qd.TreeBudget,
        acc: qd.CalibParams,
    };
    const cases = [_]Case{
        // Splash fixed-row budget (16 rows, 4 children) with DFlash2 prior.
        .{ .budget = qd.TreeBudget.splash, .acc = dflash2_params },
        // Identity calibration (slope=1, bias=0): pure sibling mass conservation (sum <= 1.0).
        .{ .budget = qd.TreeBudget.splash, .acc = identity_params },
        // Zero slope: equal calibrated probs across siblings, testing earliest-pushed tie-breaking.
        .{ .budget = qd.TreeBudget.splash, .acc = zero_slope_params },
        // Negative slope: exercises non-monotone rank order against literal TreeEntries queue.
        .{ .budget = qd.TreeBudget.splash, .acc = neg_slope_params },
        // Multi-word (>64 nodes) calibrated expansion with and without marginal-EV cutoff.
        .{
            .budget = .{ .max_nodes = 96, .max_children = qd.SPLASH_TREE_CHILDREN, .min_nodes = 8, .step_cost_ms = 0.0, .base_cost_ms = 0.0 },
            .acc = dflash2_params,
        },
        .{
            .budget = .{ .max_nodes = 96, .max_children = qd.SPLASH_TREE_CHILDREN, .min_nodes = 8, .step_cost_ms = 0.25, .base_cost_ms = 7.5 },
            .acc = dflash2_params,
        },
    };

    const RefEntry = struct {
        parent: usize,
        cand_j: usize,
        tok: i32,
        q: f32,
        cap: f64,
        own: f64,
        score: f64,
        open: bool,
    };

    for (cases) |tc| {
        var got: qd.TreeDraft = .{};
        try qd.expandBestFirstTree(42, &cands, &probs, R, K, tc.budget, .{ .acceptance = tc.acc }, &stops, &got);

        // Literal Splash `TreeEntries` reference: push up to `max_children` likeliest distinct
        // children on each node insertion, pop highest `score` breaking ties by earliest pushed.
        var entries: [qd.MAX_TREE_NODES * K]RefEntry = undefined;
        var entries_len: usize = 0;

        var ref_tok: [qd.MAX_TREE_NODES]i32 = @splat(0);
        var ref_par: [qd.MAX_TREE_NODES]i32 = @splat(-1);
        var ref_dep: [qd.MAX_TREE_NODES]usize = @splat(0);
        var ref_slot: [qd.MAX_TREE_NODES]usize = @splat(0);
        var ref_q: [qd.MAX_TREE_NODES]f32 = @splat(0.0);
        var ref_sc: [qd.MAX_TREE_NODES]f64 = @splat(0.0);
        var ref_cap: [qd.MAX_TREE_NODES]f64 = @splat(1.0);
        var ref_len: usize = 1;
        ref_tok[0] = 42;
        ref_q[0] = 1.0;
        ref_sc[0] = 1.0;
        ref_cap[0] = 1.0;
        var ev_sum: f64 = 1.0;

        const pushChildren = struct {
            fn call(
                ent: *[qd.MAX_TREE_NODES * K]RefEntry,
                ent_len: *usize,
                parent: usize,
                d: usize,
                ps: usize,
                parent_score: f64,
                c_arr: []const i32,
                p_arr: []const f32,
                max_ch: usize,
                acc: qd.CalibParams,
            ) void {
                const cbase = d * K;
                const roff = (cbase + ps) * K;
                var used_j: [K]bool = @splat(false);
                var used_tok: [K]i32 = undefined;
                var used_tok_n: usize = 0;
                var left: f64 = 1.0;
                const limit = @min(max_ch, K);
                for (0..limit) |_| {
                    var best_j: ?usize = null;
                    var best_p: f32 = 0.0;
                    for (0..K) |j| {
                        if (used_j[j]) continue;
                        const pj = p_arr[roff + j];
                        if (!std.math.isFinite(pj) or pj <= 0.0) continue;
                        const tj = c_arr[cbase + j];
                        var dup = false;
                        for (used_tok[0..used_tok_n]) |ut| {
                            if (ut == tj) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        if (best_j == null or pj > best_p) {
                            best_j = j;
                            best_p = pj;
                        }
                    }
                    const j = best_j orelse break;
                    used_j[j] = true;
                    const tj = c_arr[cbase + j];
                    used_tok[used_tok_n] = tj;
                    used_tok_n += 1;

                    const cap = left;
                    const cal_p: f64 = @floatCast(acc.calibratedProb(d, best_p));
                    const own = @min(cal_p, cap);
                    left = @max(0.0, left - own);

                    ent[ent_len.*] = .{
                        .parent = parent,
                        .cand_j = j,
                        .tok = tj,
                        .q = best_p,
                        .cap = cap,
                        .own = own,
                        .score = parent_score * own,
                        .open = true,
                    };
                    ent_len.* += 1;
                }
            }
        }.call;

        pushChildren(&entries, &entries_len, 0, 0, 0, 1.0, &cands, &probs, tc.budget.max_children, tc.acc);

        while (ref_len < tc.budget.max_nodes) {
            var best_idx: ?usize = null;
            var best_sc: f64 = -1.0;
            for (0..entries_len) |ei| {
                if (!entries[ei].open) continue;
                if (best_idx == null or entries[ei].score > best_sc) {
                    best_idx = ei;
                    best_sc = entries[ei].score;
                }
            }
            const ei = best_idx orelse break;
            if (tc.budget.step_cost_ms > 0.0 and ref_len >= tc.budget.min_nodes) {
                const cur_cost = @as(f64, tc.budget.base_cost_ms) + @as(f64, @floatFromInt(ref_len)) * @as(f64, tc.budget.step_cost_ms);
                const min_gain = (ev_sum * @as(f64, tc.budget.step_cost_ms)) / cur_cost;
                if (best_sc < min_gain) break;
            }

            entries[ei].open = false;
            const e = entries[ei];
            const idx = ref_len;
            ref_tok[idx] = e.tok;
            ref_par[idx] = @intCast(e.parent);
            ref_dep[idx] = ref_dep[e.parent] + 1;
            ref_slot[idx] = e.cand_j;
            ref_q[idx] = e.q;
            ref_sc[idx] = e.score;
            ref_cap[idx] = e.cap;
            ref_len += 1;
            ev_sum += e.score;

            const is_stop = (std.mem.indexOfScalar(i32, &stops, e.tok) != null);
            if (!is_stop and ref_dep[idx] < R) {
                pushChildren(&entries, &entries_len, idx, ref_dep[idx], e.cand_j, e.score, &cands, &probs, tc.budget.max_children, tc.acc);
            }
        }

        try std.testing.expectEqual(@as(u16, @intCast(ref_len)), got.len);
        if (tc.budget.max_nodes == 96 and tc.budget.step_cost_ms == 0.0) {
            try std.testing.expectEqual(@as(u16, 96), got.len);
        }

        // Verify 0-ULP bit identity on every node and strict sibling mass conservation (sum(own) <= 1.0).
        var sibling_own_sum: [qd.MAX_TREE_NODES]f64 = @splat(0.0);
        for (0..ref_len) |i| {
            try std.testing.expectEqual(ref_tok[i], got.nodes[i].token_id);
            const got_par: i32 = if (got.nodes[i].parent) |p| @as(i32, p) else -1;
            try std.testing.expectEqual(ref_par[i], got_par);
            try std.testing.expectEqual(@as(u16, @intCast(ref_dep[i])), got.nodes[i].depth);
            try std.testing.expectEqual(@as(u32, @bitCast(ref_q[i])), @as(u32, @bitCast(got.nodes[i].draft_prob)));
            const exp_sc: f32 = @floatCast(ref_sc[i]);
            const exp_cap: f32 = @floatCast(ref_cap[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(exp_sc)), @as(u32, @bitCast(got.nodes[i].reach_prob)));
            try std.testing.expectEqual(@as(u32, @bitCast(exp_cap)), @as(u32, @bitCast(got.nodes[i].accept_cap)));
            if (got.nodes[i].parent) |p| {
                const cal_p: f64 = @floatCast(tc.acc.calibratedProb(got.nodes[p].depth, got.nodes[i].draft_prob));
                const own: f64 = @min(cal_p, @as(f64, @floatCast(got.nodes[i].accept_cap)));
                sibling_own_sum[p] += own;
            }
        }
        for (0..ref_len) |u| {
            try std.testing.expect(sibling_own_sum[u] <= 1.0 + 1e-6);
        }
    }

    // Explicit root cap saturation check under identity calibration:
    // root candidates after canonical dedup: j=4 (tok=2001, q=0.90), j=0 (tok=2000, q=0.80), j=2 (tok=2002, q=0.45), j=3 (tok=2003, q=0.25).
    // caps: 1.0 -> 0.1 -> 0.0 -> 0.0; own: 0.90, 0.10, 0.0, 0.0; sum(own) == 1.0.
    var t_sat: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(42, &cands, &probs, 1, K, qd.TreeBudget.splash, .{ .acceptance = identity_params }, &.{}, &t_sat);
    try std.testing.expectEqual(@as(u16, 5), t_sat.len);
    try std.testing.expectEqual(@as(i32, 2001), t_sat.nodes[1].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), t_sat.nodes[1].accept_cap, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.90), t_sat.nodes[1].reach_prob, 1e-6);
    try std.testing.expectEqual(@as(i32, 2000), t_sat.nodes[2].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.10), t_sat.nodes[2].accept_cap, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.10), t_sat.nodes[2].reach_prob, 1e-6);
    try std.testing.expectEqual(@as(i32, 2002), t_sat.nodes[3].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), t_sat.nodes[3].accept_cap, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), t_sat.nodes[3].reach_prob, 1e-6);
    try std.testing.expectEqual(@as(i32, 2003), t_sat.nodes[4].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), t_sat.nodes[4].accept_cap, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), t_sat.nodes[4].reach_prob, 1e-6);
}

test "quickdraft.drafters (#2358): calibrated expandBestFirstTree -> verify -> VerifyBudget.recordTree -> refit loop and fail-closed checks" {
    const cands = [_]i32{
        10, 20, 30,
        40, 50, 60,
    };
    const probs = [_]f32{
        0.85, 0.70, 0.30,
        0.00, 0.00, 0.00,
        0.00, 0.00, 0.00,
        0.80, 0.60, 0.20,
        0.75, 0.50, 0.10,
        0.40, 0.20, 0.10,
    };

    // 1. Default EdgeCalibration (acceptance == null) leaves every accept_cap at 1.0 (legacy bit-identity).
    var t_legacy: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(1, &cands, &probs, 2, 3, .{ .max_nodes = 8, .max_children = 3, .step_cost_ms = 0.0 }, .{}, &.{}, &t_legacy);
    for (t_legacy.slice()) |node| {
        try std.testing.expectEqual(@as(f32, 1.0), node.accept_cap);
    }

    // 2. Closed loop: expand with DFlash2 prior -> verify -> recordTree -> refit -> re-expand.
    var budget = qd.VerifyBudget.initWithPrior(.dflash2);
    const prior_params = budget.params(false);
    var tree_before: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(1, &cands, &probs, 2, 3, qd.TreeBudget.splash, .{ .acceptance = prior_params }, &.{}, &tree_before);
    // Siblings under root must have strictly decreasing accept_cap < 1.0 for later siblings.
    var saw_capped_sibling = false;
    for (tree_before.slice()[1..]) |node| {
        if (node.accept_cap < 1.0) saw_capped_sibling = true;
    }
    try std.testing.expect(saw_capped_sibling);

    // Target consistently accepts the top path (10 -> 40 -> 999) for 64 rounds.
    var target_argmax: [qd.MAX_TREE_NODES]i32 = @splat(999);
    for (tree_before.slice(), 0..) |node, i| {
        if (i == 0) target_argmax[i] = 10 else if (node.token_id == 10 and node.parent == 0) target_argmax[i] = 40;
    }
    const vr = try qd.verifyGreedyWithOptions(&tree_before, target_argmax[0..tree_before.len], .{});
    try std.testing.expectEqualSlices(i32, &.{ 10, 40, 999 }, vr.emittedTokens());

    for (0..qd.planner.refit_interval) |_| {
        const added = budget.recordTree(&tree_before, vr.emittedTokens(), false);
        try std.testing.expect(added > 0);
    }
    try std.testing.expect(budget.isFitted(false));
    try std.testing.expect(!budget.isFitted(true));
    const fitted_params = budget.params(false);
    try std.testing.expect(!std.meta.eql(prior_params, fitted_params));

    var tree_after: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(1, &cands, &probs, 2, 3, qd.TreeBudget.splash, .{ .acceptance = fitted_params }, &.{}, &tree_after);
    try std.testing.expectEqual(tree_before.len, tree_after.len);
    try std.testing.expect(tree_after.nodes[1].reach_prob != tree_before.nodes[1].reach_prob);

    // 3. Fail-closed negative tests: non-finite CalibParams leave out_tree untouched.
    var sentinel = qd.TreeDraft.initRoot(777);
    _ = try sentinel.addChild(0, 888, 0.5);
    var bad_slope = prior_params;
    bad_slope.slope = std.math.nan(f32);
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &cands, &probs, 2, 3, qd.TreeBudget.splash, .{ .acceptance = bad_slope }, &.{}, &sentinel),
    );
    var bad_bias = prior_params;
    bad_bias.bias[7] = std.math.inf(f32);
    try std.testing.expectError(
        qd.DrafterError.InvalidConfig,
        qd.expandBestFirstTree(1, &cands, &probs, 2, 3, qd.TreeBudget.splash, .{ .acceptance = bad_bias }, &.{}, &sentinel),
    );
    try std.testing.expectEqual(@as(u16, 2), sentinel.len);
    try std.testing.expectEqual(@as(i32, 777), sentinel.nodes[0].token_id);
    try std.testing.expectEqual(@as(i32, 888), sentinel.nodes[1].token_id);

    // 4. Malformed parent ordering (parent >= row) fails closed in CalibStream.recordTree.
    var bad_tree = qd.TreeDraft.initRoot(10);
    _ = try bad_tree.addChild(0, 11, 0.8);
    bad_tree.nodes[1].parent = 1; // invalid: parent >= row
    var fresh = qd.VerifyBudget.initWithPrior(.dflash2);
    try std.testing.expectEqual(@as(usize, 0), fresh.recordTree(&bad_tree, &.{ 11, 12 }, false));
    try std.testing.expectEqual(@as(usize, 0), fresh.greedy.len);
    try std.testing.expectEqual(@as(u64, 0), fresh.greedy.total_cycles);
}

test "quickdraft.c_abi (#2358): additive calibrated tree expansion and planner C ABI v5" {
    const c = qd.c_abi;

    // Additive struct sizes and offsets (existing ABI v5 structs unchanged).
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(c.QdTreeBudget));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c.QdTreeBudget, "abi_version"));
    try std.testing.expectEqual(@as(usize, 76), @sizeOf(c.QdCalibParams));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(c.QdCalibParams, "abi_version"));

    const pl = c.qd_planner_create(null) orelse return error.UnexpectedNull;
    defer c.qd_planner_destroy(pl);
    try std.testing.expectEqual(c.QD_OK, c.qd_planner_set_dflash2_prior(pl));

    var cp: c.QdCalibParams = .{};
    try std.testing.expectEqual(c.QD_OK, c.qd_planner_get_calib_params(pl, false, &cp));
    try std.testing.expectEqual(c.QD_ABI_VERSION, cp.abi_version);
    try std.testing.expectEqual(@as(u8, 0), cp.fitted);
    try std.testing.expectEqual(qd.AcceptancePrior.dflash2.slope, cp.slope);
    try std.testing.expectEqualSlices(f32, &qd.AcceptancePrior.dflash2.bias, &cp.bias);

    const cands = [_]i32{ 10, 20, 30, 40, 50, 60 };
    const probs = [_]f32{
        0.85, 0.70, 0.30,
        0.00, 0.00, 0.00,
        0.00, 0.00, 0.00,
        0.80, 0.60, 0.20,
        0.75, 0.50, 0.10,
        0.40, 0.20, 0.10,
    };
    const c_budget = c.QdTreeBudget{
        .max_nodes = qd.SPLASH_TARGET_VERIFY_ROWS,
        .max_children = qd.SPLASH_TREE_CHILDREN,
        .min_nodes = 1,
        .step_cost_ms = 0.0,
        .base_cost_ms = 0.0,
        .abi_version = c.QD_ABI_VERSION,
    };

    const t_c = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(t_c);

    // 1. calib == NULL matches uncalibrated Zig expansion bit-for-bit.
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_tree_expand_best_first(1, &cands, &probs, 2, 3, &c_budget, null, null, 0, t_c),
    );
    var t_zig_uncal: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(1, &cands, &probs, 2, 3, qd.TreeBudget.splash, .{}, &.{}, &t_zig_uncal);
    try std.testing.expectEqual(t_zig_uncal.len, c.qd_tree_len(t_c));
    var caps_buf: [16]f32 = @splat(-1.0);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_fill_caps(t_c, &caps_buf, caps_buf.len));
    for (0..t_zig_uncal.len) |i| {
        try std.testing.expectEqual(@as(f32, 1.0), caps_buf[i]);
    }

    // 2. calib != NULL matches calibrated Zig expansion bit-for-bit (tokens, caps, recordTree).
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_tree_expand_best_first(1, &cands, &probs, 2, 3, &c_budget, &cp, null, 0, t_c),
    );
    var t_zig_cal: qd.TreeDraft = .{};
    try qd.expandBestFirstTree(
        1,
        &cands,
        &probs,
        2,
        3,
        qd.TreeBudget.splash,
        .{ .acceptance = qd.VerifyBudget.initWithPrior(.dflash2).params(false) },
        &.{},
        &t_zig_cal,
    );
    try std.testing.expectEqual(t_zig_cal.len, c.qd_tree_len(t_c));
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_fill_caps(t_c, &caps_buf, caps_buf.len));
    for (0..t_zig_cal.len) |i| {
        try std.testing.expectEqual(@as(u32, @bitCast(t_zig_cal.nodes[i].accept_cap)), @as(u32, @bitCast(caps_buf[i])));
    }

    const targets = [_]i32{ 10, 40, 999 };
    for (0..qd.planner.refit_interval) |_| {
        const recorded = c.qd_planner_record_tree_outcome(pl, t_c, &targets, targets.len, false);
        try std.testing.expect(recorded > 0);
    }
    try std.testing.expectEqual(c.QD_OK, c.qd_planner_get_calib_params(pl, false, &cp));
    try std.testing.expectEqual(@as(u8, 1), cp.fitted);

    // 3. Fail-closed C ABI negative checks leave qd_last_error() non-empty.
    var bad_budget = c_budget;
    bad_budget.abi_version = 4;
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_ARG,
        c.qd_tree_expand_best_first(1, &cands, &probs, 2, 3, &bad_budget, &cp, null, 0, t_c),
    );
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c.qd_last_error()), "QD_ABI_VERSION=5") != null);

    var bad_calib = cp;
    bad_calib.abi_version = 0;
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_ARG,
        c.qd_tree_expand_best_first(1, &cands, &probs, 2, 3, &c_budget, &bad_calib, null, 0, t_c),
    );
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);

    try std.testing.expectEqual(
        c.QD_ERR_INVALID_ARG,
        c.qd_tree_expand_best_first(1, null, &probs, 2, 3, &c_budget, &cp, null, 0, t_c),
    );
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_SHAPE,
        c.qd_tree_fill_caps(t_c, &caps_buf, 1),
    );
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_planner_set_dflash2_prior(null));
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_planner_get_calib_params(pl, false, null));
    try std.testing.expectEqual(c.QD_ERR_INVALID_ARG, c.qd_planner_record_tree_outcome(pl, t_c, null, 1, false));

    // Malformed tree parent ordering refused with QD_ERR_INVALID_TREE.
    const t_bad: *qd.TreeDraft = @ptrCast(@alignCast(t_c));
    t_bad.nodes[1].parent = 1;
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_TREE,
        c.qd_planner_record_tree_outcome(pl, t_c, &targets, targets.len, false),
    );
    try std.testing.expect(std.mem.span(c.qd_last_error()).len > 0);
}

// ── 8. #1100 PR 2: Tree Extensions, Lookup/PLD Parity & Round-Ladder Replay ─

test "quickdraft.tree (#1100 PR2): isLinearChain, fillGdnTreeTable exact layout, and resolveLongestAcceptedPath EOS parity" {
    // 1. isLinearChain
    var empty: qd.TreeDraft = .{};
    try std.testing.expect(!empty.isLinearChain());
    const root_only = qd.TreeDraft.initRoot(7);
    try std.testing.expect(root_only.isLinearChain());
    const linear = try qd.TreeDraft.fromLinearDraft(10, &.{ 11, 12, 13 });
    try std.testing.expect(linear.isLinearChain());

    // Branching tree: 0(10) -> 1(11) -> 2(12), and 0(10) -> 3(13) -> 4(14)
    var branch = qd.TreeDraft.initRoot(10);
    const n1 = try branch.addChild(0, 11, 0.8);
    _ = try branch.addChild(n1, 12, 0.7);
    const n3 = try branch.addChild(0, 13, 0.6);
    _ = try branch.addChild(n3, 14, 0.5);
    try std.testing.expect(!branch.isLinearChain());

    // 2. fillGdnTreeTable exact [6 * TL] layout for linear (TL=4) and branching (TL=5).
    var gdn_lin: [6 * 4]i32 = undefined;
    try linear.fillGdnTreeTable(&gdn_lin);
    // parents: [-1, 0, 1, 2]
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 2 }, gdn_lin[0..4]);
    // conv1d taps (4 per node):
    //   t=0 (d=0): [0, 1, 2, 3]
    //   t=1 (d=1): [1, 2, 3, 4]
    //   t=2 (d=2): [2, 3, 4, 5]
    //   t=3 (d=3): [3, 4, 5, 6]
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3 }, gdn_lin[4..8]);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4 }, gdn_lin[8..12]);
    try std.testing.expectEqualSlices(i32, &.{ 2, 3, 4, 5 }, gdn_lin[12..16]);
    try std.testing.expectEqualSlices(i32, &.{ 3, 4, 5, 6 }, gdn_lin[16..20]);
    // keep flags: all 0 on linear chain (every child u == parent + 1)
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 0 }, gdn_lin[20..24]);

    var gdn_br: [6 * 5]i32 = undefined;
    try branch.fillGdnTreeTable(&gdn_br);
    // parents: [-1, 0, 1, 0, 3]
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 0, 3 }, gdn_br[0..5]);
    // node 3 (parent=0, d=1): taps [1, 2, 3 (root 0), 6 (3+3)]
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 6 }, gdn_br[5 + 3 * 4 .. 5 + 4 * 4]);
    // node 4 (parent=3, d=2): taps [2, 3 (root 0), 6 (3+3), 7 (3+4)]
    try std.testing.expectEqualSlices(i32, &.{ 2, 3, 6, 7 }, gdn_br[5 + 4 * 4 .. 5 + 5 * 4]);
    // keep flags: node 0 has child 3 != 1 -> keep[0] == 1; all others 0
    try std.testing.expectEqualSlices(i32, &.{ 1, 0, 0, 0, 0 }, gdn_br[25..30]);

    var too_small: [5]i32 = undefined;
    try std.testing.expectError(qd.TreeError.InvalidShape, linear.fillGdnTreeTable(&too_small));
    try std.testing.expectError(qd.TreeError.EmptyTree, empty.fillGdnTreeTable(&gdn_lin));

    // 3. resolveLongestAcceptedPath EOS alignment with verifyGreedyWithOptions:
    //    EOS child is emitted as terminal bonus_token and NEVER committed into accepted_nodes.
    var eos_tree = qd.TreeDraft.initRoot(10);
    const d1 = try eos_tree.addChild(0, 11, 0.9);
    _ = try eos_tree.addChild(d1, 999, 0.8); // 999 == EOS
    const mask = [_]bool{ true, true, true };
    const bonuses = [_]i32{ 500, 501, 502 };
    const rp = try eos_tree.resolveLongestAcceptedPath(&mask, &bonuses, &.{999});
    const vr = try qd.verifyGreedyWithOptions(&eos_tree, &.{ 11, 999, 502 }, .{ .eos_tokens = &.{999} });
    try std.testing.expectEqualSlices(u16, vr.acceptedNodes(), rp.acceptedNodes());
    try std.testing.expectEqualSlices(i32, vr.emittedTokens(), rp.emittedTokens());
    try std.testing.expectEqual(vr.bonus_token, rp.bonus_token);
    try std.testing.expectEqual(vr.draftAcceptedCount(), rp.draftAcceptedCount());
    try std.testing.expectEqual(vr.kvCommitLen(), rp.kvCommitLen());
    try std.testing.expectEqual(vr.stopped_on_eos, rp.stopped_on_eos);
    try std.testing.expectEqual(@as(usize, 2), rp.accepted_nodes_len);
    try std.testing.expectEqual(@as(usize, 1), rp.draftAcceptedCount());
    try std.testing.expectEqual(@as(i32, 999), rp.bonus_token);
}

test "quickdraft.lookup (#1100 PR2): mlx-serve gate + PLD helpers parity" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = qd.SuffixMatch{ .draft = &d, .suffix = qd.lookup.STRONG_SUFFIX };
    const ordinary = qd.SuffixMatch{ .draft = &d, .suffix = qd.lookup.MIN_SUFFIX };

    // Exact mlx-serve mtp_lookup.zig gate checks:
    try std.testing.expectEqual(qd.lookup.MAX_DRAFT_STRONG, qd.lookup.gate(strong, 100, 8.4, 4.6, 6, true, .{}));
    try std.testing.expectEqual(qd.lookup.MAX_DRAFT, qd.lookup.gate(.{ .draft = &d, .suffix = 15 }, 100, 8.4, 4.6, 6, true, .{}));
    try std.testing.expectEqual(@as(u32, 0), qd.lookup.gate(.{ .draft = &d, .suffix = qd.lookup.MIN_SUFFIX - 1 }, 100, 14, 0, 6, true, .{}));
    try std.testing.expectEqual(@as(u32, 0), qd.lookup.gate(strong, 100, 3.5, 4.6, 6, false, .{}));
    try std.testing.expectEqual(@as(u32, 11), qd.lookup.gate(strong, 100, 9.0, 1.0, 3, false, .{}));
    try std.testing.expectEqual(@as(u32, 5), qd.lookup.gate(strong, 5, 9.0, 1.0, 3, true, .{}));

    // Measured costs override cold fit:
    var cheap = qd.LookupCosts{ .mtp_ms = 31.5 };
    cheap.lookup_ms[6] = 20.0;
    try std.testing.expectEqual(@as(u32, 6), qd.lookup.gate(ordinary, 100, 4.0, 5.3, 6, false, cheap));
    var dear = qd.LookupCosts{ .mtp_ms = 21.45 };
    dear.lookup_ms[11] = 200.0;
    try std.testing.expectEqual(@as(u32, 0), qd.lookup.gate(strong, 100, 9.0, 1.0, 3, false, dear));

    // Stateless PLD helpers (PldLookup, ngramRepeatScore, tailMatchFraction, backedCopy, tailWindow).
    const committed = [_]u32{ 1, 2, 100, 200, 1, 2, 50, 60, 1, 2 };
    const pld = qd.PldLookup{ .committed = &committed, .key_len = 2 };
    try std.testing.expectEqualSlices(u32, &.{ 50, 60 }, pld.findMatch(&.{ 1, 2 }, 2).?);
    try std.testing.expect(pld.findMatch(&.{ 1, 2, 3 }, 2) == null);

    const rep_toks = [_]u32{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3 };
    try std.testing.expectEqual(@as(f32, 1.0), try qd.lookup.ngramRepeatScore(std.testing.allocator, &rep_toks, 3));
    try std.testing.expectError(qd.LookupError.NgramLenTooLarge, qd.lookup.ngramRepeatScore(std.testing.allocator, &rep_toks, 9));

    var echo: [64]u32 = undefined;
    for (echo[0..32], 0..) |*t, i| t.* = @intCast(i + 100);
    for (echo[32..48], 0..) |*t, i| t.* = @intCast(i + 9000);
    for (echo[48..64], 0..) |*t, i| t.* = @intCast(i + 100);
    try std.testing.expect(qd.lookup.tailMatchFraction(&echo, 16, 3) > 0.7);
    const bc = qd.lookup.backedCopy(&echo, 4, 8).?;
    try std.testing.expectEqual(@as(usize, 16), bc.match);
    try std.testing.expectEqualSlices(u32, &.{ 116, 117, 118, 119 }, bc.draft);

    var wbuf: [4]u32 = undefined;
    qd.lookup.tailWindow(&wbuf, &.{ 1, 2, 3 }, &.{ 4, 5 }, 9);
    try std.testing.expectEqualSlices(u32, &.{ 3, 4, 5, 9 }, &wbuf);
}

test "quickdraft.rounds (#1100 PR2): chooseRows 2% tie, Timing/Ladder/parseFixed, RoundAcceptance idle fade, RoundController, and DepthBounds" {
    // 1. chooseRows exact mlx-serve 2% tie preference:
    var costs: qd.RoundCosts = @splat(20.0);
    costs[1] = 10.0;
    costs[2] = 12.0;
    costs[3] = 12.2;
    try std.testing.expectEqual(@as(u32, 2), qd.rounds.chooseRows(&.{ 0.5, 0.0958 }, &costs).rows);
    try std.testing.expectEqual(@as(u32, 3), qd.rounds.chooseRows(&.{ 0.5, 0.5 }, &costs).rows);
    try std.testing.expectEqual(@as(u32, 1), qd.rounds.chooseRows(&.{ 0.1, 0.9 }, &costs).rows);
    try std.testing.expectEqual(@as(u32, 1), qd.rounds.chooseRows(&.{ std.math.nan(f32), 0.9 }, &costs).rows);

    // 2. RoundAcceptance conditional shrinkage + idle() fade back to prior:
    var acc: qd.RoundAcceptance = .{ .prior = qd.RoundAcceptance.SAMPLED };
    var p: [7]f32 = undefined;
    acc.fill(&p);
    for (p) |x| try std.testing.expectApproxEqAbs(@as(f32, 0.7), x, 1e-6);
    for (0..40) |_| acc.observe(7, 1);
    acc.fill(&p);
    try std.testing.expect(p[0] > 0.9 and p[1] < 0.15);
    try std.testing.expectApproxEqAbs(acc.overall(), p[2], 1e-6);
    for (0..60) |_| acc.idle();
    try std.testing.expect(acc.overall() > 0.68); // faded back toward 0.7 prior

    // 3. Calibration 12-bin logistic vs head prior:
    var cal_log: qd.RoundCalibration = .{};
    const p_lo = cal_log.probability(0.5);
    const p_hi = cal_log.probability(0.99);
    try std.testing.expect(p_hi > p_lo);
    cal_log.observe(0.99, false);
    try std.testing.expect(cal_log.probability(0.99) < p_hi);
    const cal_head: qd.RoundCalibration = .{ .head = true };
    try std.testing.expectApproxEqAbs(@as(f32, 0.82), cal_head.probability(0.82), 1e-6);

    // 4. Startup Timing schedule -> RoundLadder (2 plain + 16 copy + block draft cells, 5 reps each):
    var tm: qd.RoundTiming = .{ .block = 7 };
    try std.testing.expectEqual(@as(u32, 25), tm.cells());
    try std.testing.expect(tm.ladder() == null);
    while (tm.next()) |r| {
        const ms: f32 = switch (r.kind) {
            .plain => 10.0,
            .copy => 11.0 + 1.0 * @as(f32, @floatFromInt(r.drafts)),
            .draft => 12.5 + 1.0 * @as(f32, @floatFromInt(r.drafts)),
        };
        tm.took(ms);
    }
    const lad = tm.ladder().?;
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), lad.plain, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 12.5), lad.drafts[0], 1e-6); // copies[0](11.0) + drafter(1.5)
    try std.testing.expectEqual(@as(usize, 8), lad.roundMs().len);

    // 5. RoundController chooses copy vs draft vs plain consistently:
    var ctl: qd.RoundController = .{
        .ladder = lad,
        .acc = .{ .prior = qd.RoundAcceptance.GREEDY },
    };
    const r_copy = ctl.choose(7, qd.CopyStats.STRONG, 15);
    try std.testing.expectEqual(qd.RoundTiming.Kind.copy, r_copy.kind);
    try std.testing.expect(r_copy.drafts >= 1);
    const r_draft = ctl.choose(7, 0, 0);
    try std.testing.expectEqual(qd.RoundTiming.Kind.draft, r_draft.kind);
    try std.testing.expect(r_draft.drafts >= 1);
    // Repeated 0-accept drafts drive controller to .plain; idle() restores drafting.
    for (0..30) |_| ctl.acc.observe(7, 0);
    try std.testing.expectEqual(qd.RoundTiming.Kind.plain, ctl.choose(7, 0, 0).kind);
    for (0..50) |_| ctl.acc.idle();
    try std.testing.expectEqual(qd.RoundTiming.Kind.draft, ctl.choose(7, 0, 0).kind);

    // 6. RoundLadder.parseFixed valid (both `/` and `,`) + fail-closed malformed inputs:
    const parsed = try qd.RoundLadder.parseFixed(
        "9.0;10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25;11.5/12.5/13.5/14.5",
    );
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), parsed.plain, 1e-6);
    try std.testing.expectEqual(@as(u32, 3), parsed.block);
    try std.testing.expectApproxEqAbs(@as(f32, 14.5), parsed.drafts[3], 1e-6);
    try std.testing.expectError(qd.LadderParseError.InvalidFormat, qd.RoundLadder.parseFixed("9.0;10/11"));
    try std.testing.expectError(qd.LadderParseError.NonPositiveValue, qd.RoundLadder.parseFixed("0;1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16;1"));
    try std.testing.expectError(qd.LadderParseError.InvalidCount, qd.RoundLadder.parseFixed("9;1/2/3;1/2"));
    try std.testing.expectError(qd.LadderParseError.InvalidNumber, qd.RoundLadder.parseFixed("abc;1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16;1"));

    // 7. DepthBounds full matrix:
    try (qd.DepthBounds{ .min = 2, .max = 7 }).validate();
    try std.testing.expectError(qd.DepthBoundsError.MinAboveMax, (qd.DepthBounds{ .min = 5, .max = 4 }).validate());
    try std.testing.expectEqual(@as(?u32, 4), (qd.DepthBounds{ .min = 4, .max = 4 }).pinned());
    try std.testing.expectEqual(@as(?u32, null), (qd.DepthBounds{ .min = 4, .max = 0 }).pinned());
    try std.testing.expectEqual(@as(u32, 2), (qd.DepthBounds{ .min = 2, .max = 7 }).plannerWidth(1, 7));
    try std.testing.expectEqual(@as(u32, 0), (qd.DepthBounds{ .min = 2, .max = 7 }).plannerWidth(0, 7));
    try std.testing.expectEqual(@as(u32, 4), (qd.DepthBounds{ .min = 4, .max = 4 }).plannerWidth(0, 6));
    try std.testing.expectEqual(@as(u32, 4), (qd.DepthBounds{ .max = 4 }).lookupCap(8));
    try std.testing.expectEqual(@as(u32, 1), try qd.DepthBounds.parseClamped("0", 8));
    try std.testing.expectError(qd.DepthBoundsError.NotADepth, qd.DepthBounds.parseDepth("0", 8));
}

test "quickdraft.session: draft_tie sets the draft choice only, default 2 %" {
    // At 0.9 acceptance 4 drafts have 1 % more tokens per ms than 3: 4.0951 / 11.79 against 3.439 / 10.
    const lad = try qd.RoundLadder.parseFixed("6;6/7/8/9/10.1/11/12/13/14/15/16/17/18/19/20/21;7/8/9/10/11.79");
    const cases = [_]struct { tie: ?f32, drafts: u32 }{
        .{ .tie = null, .drafts = 3 },
        .{ .tie = qd.rounds.ROW_TIE, .drafts = 3 },
        .{ .tie = 0.005, .drafts = 4 },
        .{ .tie = 0, .drafts = 4 },
    };
    for ([_]qd.CopyRule{ .copy_stats, .mtp_lookup }) |rule| {
        for (cases) |case| {
            var cfg: qd.RoundSessionConfig = .{
                .prompt_len = 4,
                .max_tokens = 64,
                .context_window = 256,
                .raw_block = 5,
                .first_token = 7,
                .ladder = lad,
                .copy_rule = rule,
            };
            if (case.tie) |t| cfg.draft_tie = t;
            var sess = try qd.RoundSession.init(std.testing.allocator, cfg);
            defer sess.deinit();
            const plan = try sess.planRound();
            try std.testing.expectEqual(case.drafts, plan.draft.cap);
        }
    }

    // The copy choice keeps 2 %: 4 copied tokens at 0.9 have 1.8 % more tokens per ms than 3.
    var copy_lad = lad;
    copy_lad.copies[3] = 9;
    copy_lad.copies[4] = 10.53;
    const strict: qd.RoundController = .{ .ladder = copy_lad, .acc = .{ .prior = 0.9 }, .draft_tie = 0 };
    try std.testing.expectEqual(@as(u32, 4), strict.copied(qd.CopyStats.STRONG, 4).rows);
    try std.testing.expectEqual(@as(u32, 5), strict.drafted(4).rows);

    for ([_]f32{ -0.01, 1, std.math.nan(f32), std.math.inf(f32) }) |bad| {
        try std.testing.expectError(qd.SessionError.InvalidConfig, qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 4,
            .max_tokens = 64,
            .context_window = 256,
            .ladder = lad,
            .draft_tie = bad,
        }));
    }
}

// ── 9. #1100 PR 3: Acceptance Modes, Lazy Stochastic Verify & RoundSession ──

test "quickdraft.verify (#1100 PR3): AcceptanceMode (exact default, opt-in typical/tokenv3, copy stays exact) and verifyTreeStochasticLazy parity" {
    // 1. Parse & mode metadata (exact is default; conflicting or out-of-range refused).
    try std.testing.expectEqual(qd.AcceptanceMode.exact, try qd.verify.parseAcceptanceMode(null, null));
    try std.testing.expectEqual(qd.AcceptanceMode{ .typical = .{ .delta = 0.2, .eps = 1.0 } }, try qd.verify.parseAcceptanceMode("0.2", null));
    try std.testing.expectEqual(qd.AcceptanceMode{ .tokenv3 = 0.95 }, try qd.verify.parseAcceptanceMode(null, "0.95"));
    try std.testing.expectError(qd.VerifyError.ConflictingAcceptanceModes, qd.verify.parseAcceptanceMode("0.2", "0.95"));
    try std.testing.expectError(qd.VerifyError.InvalidAcceptanceValue, qd.verify.parseAcceptanceMode("0", null));
    try std.testing.expectError(qd.VerifyError.InvalidAcceptanceValue, qd.verify.parseAcceptanceMode(null, "1.1"));
    try std.testing.expectEqualStrings("exact", qd.verify.acceptanceModeName(.exact));
    try std.testing.expectEqual(qd.AcceptanceMode.exact, qd.verify.acceptanceModeFromName("exact").?);
    try std.testing.expect(qd.verify.acceptanceModeFromName("unknown") == null);

    // Copied drafts ALWAYS stay .exact under draftRule.
    const typ_mode: qd.AcceptanceMode = .{ .typical = .{ .delta = 0.2, .eps = 0.09 } };
    try std.testing.expectEqual(qd.AcceptanceMode.exact, qd.draftRule(typ_mode, true));
    try std.testing.expectEqual(typ_mode, qd.draftRule(typ_mode, false));

    // 2. Typical threshold + eps cap + non-finite guards.
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), qd.verify.typicalThreshold(&.{ 0.5, 0.5, 0.0 }, 0.2, 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.09), qd.verify.typicalThreshold(&.{ 1.0, 0.0 }, 0.3, 0.09), 1e-12);
    try std.testing.expect(!qd.verify.typicalAccept(0.1, 0.1));
    try std.testing.expect(qd.verify.typicalAccept(0.100001, 0.1));
    try std.testing.expect(qd.verify.typicalAccept(1.0, 1.0));
    try std.testing.expect(!qd.verify.typicalAccept(std.math.nan(f32), 0.5));
    try std.testing.expectEqual(@as(f32, 0.0), qd.verify.specAcceptProb(std.math.nan(f32), 0.5));

    // 3. TokenV3 Equation 11 oracle check.
    const p3 = [_]f64{ 0.8, 0.19, 0.01 };
    const q3 = [_]f64{ 0.1, 0.2, 0.7 };
    var pi3: [3]f64 = undefined;
    try qd.verify.tokenV3Target(&p3, &q3, 0.95, &pi3);
    try std.testing.expectApproxEqAbs(@as(f64, 0.66), pi3[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.333), pi3[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.007), pi3[2], 1e-12);

    // 4. verifyTreeStochasticLazy bit-exact parity with verifyStochasticFullVocab (.point_mass) + lazy visit check.
    const RowDist = struct {
        probs: []const f32,

        pub fn probOf(self: @This(), tok: i32) f64 {
            if (tok < 0 or @as(usize, @intCast(tok)) >= self.probs.len) return 0.0;
            return @floatCast(self.probs[@intCast(tok)]);
        }

        pub fn sampleResidual(self: @This(), rejected: []const i32, rem_mass: f64, u: f64) i32 {
            var buf: [8]f32 = @splat(0.0);
            for (self.probs, 0..) |pv, idx| {
                var is_rej = false;
                for (rejected) |r| {
                    if (r == @as(i32, @intCast(idx))) {
                        is_rej = true;
                        break;
                    }
                }
                if (!is_rej and rem_mass > qd.verify.RESIDUAL_FLOOR) {
                    buf[idx] = @floatCast(@as(f64, @floatCast(pv)) / rem_mass);
                } else if (!is_rej) {
                    buf[idx] = pv;
                }
            }
            return qd.sampleCategorical(buf[0..self.probs.len], @floatCast(u)) catch 0;
        }

        pub fn typicalThreshold(self: @This(), delta: f64, eps: f64) f64 {
            var p64: [8]f64 = undefined;
            for (self.probs, 0..) |pv, i| p64[i] = @floatCast(pv);
            return qd.verify.typicalThreshold(p64[0..self.probs.len], delta, eps);
        }

        pub fn peakProb(self: @This()) f64 {
            var pk: f64 = 0.0;
            for (self.probs) |pv| pk = @max(pk, @as(f64, @floatCast(pv)));
            return pk;
        }
    };

    const Provider = struct {
        vocab: usize,
        rows: []const f32,
        visited: usize = 0,

        pub fn prepareRow(self: *@This(), node_idx: u16) RowDist {
            self.visited += 1;
            const start = @as(usize, node_idx) * self.vocab;
            return .{ .probs = self.rows[start .. start + self.vocab] };
        }
    };

    var tree = qd.TreeDraft.initRoot(0);
    const c1 = try tree.addChild(0, 1, 0.7);
    _ = try tree.addChild(c1, 2, 0.8);
    _ = try tree.addChild(0, 3, 0.3);

    const vocab: usize = 4;
    const tprobs = [_]f32{
        // node 0: favors tok 1 (0.7) and tok 3 (0.2)
        0.05, 0.70, 0.05, 0.20,
        // node 1: favors tok 2 (0.8)
        0.05, 0.05, 0.80, 0.10,
        // node 2: favors tok 3 (0.6)
        0.10, 0.10, 0.20, 0.60,
        // node 3: favors tok 0 (0.9)
        0.90, 0.05, 0.03, 0.02,
    };

    for (1..17) |round_id| {
        const seed = qd.VerifySeed{ .request_id = 42, .round_id = round_id, .stream_id = 0 };
        const full_vr = try qd.verifyStochasticFullVocab(&tree, vocab, &tprobs, null, .point_mass, seed, .{}, null);
        var prov = Provider{ .vocab = vocab, .rows = &tprobs };
        const lazy_vr = try qd.verifyTreeStochasticLazy(Provider, RowDist, &tree, &prov, seed, .{});
        try std.testing.expectEqualSlices(u16, full_vr.acceptedNodes(), lazy_vr.acceptedNodes());
        try std.testing.expectEqualSlices(i32, full_vr.emittedTokens(), lazy_vr.emittedTokens());
        try std.testing.expectEqual(full_vr.bonus_token, lazy_vr.bonus_token);
        try std.testing.expectEqual(full_vr.kv_compact_needed, lazy_vr.kv_compact_needed);
        // Lazy verifier visits ONLY the accepted nodes (never unvisited sibling branches!).
        try std.testing.expectEqual(lazy_vr.accepted_nodes_len, prov.visited);
    }

    // Opt-in .typical deterministically accepts 0 -> 1(p=0.7) -> 2(p=0.8) regardless of PRNG;
    // is_copy = true overrides .typical back to .exact.
    var prov_typ = Provider{ .vocab = vocab, .rows = &tprobs };
    const vr_typ = try qd.verifyTreeStochasticLazy(Provider, RowDist, &tree, &prov_typ, .{ .request_id = 1, .round_id = 1 }, .{
        .acceptance = .{ .typical = .{ .delta = 0.2, .eps = 1.0 } },
    });
    try std.testing.expectEqualSlices(u16, &.{ 0, 1, 2 }, vr_typ.acceptedNodes());

    // max_emit_tokens = 0 refused on all verifiers.
    try std.testing.expectError(
        qd.VerifyError.InvalidShape,
        qd.verifyStochasticFullVocab(&tree, vocab, &tprobs, null, .point_mass, .{ .request_id = 1, .round_id = 1 }, .{ .max_emit_tokens = 0 }, null),
    );
    var prov_z = Provider{ .vocab = vocab, .rows = &tprobs };
    try std.testing.expectError(
        qd.VerifyError.InvalidShape,
        qd.verifyTreeStochasticLazy(Provider, RowDist, &tree, &prov_z, .{ .request_id = 1, .round_id = 1 }, .{ .max_emit_tokens = 0 }),
    );
}

test "quickdraft.session (#1100 PR3): SamplingProfile, boundary terminations, context clamp, staysPlain, copy/draft/plain replay, and EOS-after-room" {
    // 1. SamplingProfile.selectArm parity with dsparkArmFor.
    try std.testing.expectEqual(qd.SpecArm.greedy, (qd.SamplingProfile{ .temperature = 0.0 }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.greedy, (qd.SamplingProfile{ .temperature = 0.8, .top_k = 1 }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.stochastic, (qd.SamplingProfile{ .temperature = 0.7 }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.greedy, (qd.SamplingProfile{ .temperature = 0.005, .thinking_temperature = 0.0099 }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.stochastic, (qd.SamplingProfile{ .temperature = 0.01 }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.off, (qd.SamplingProfile{ .temperature = 0.0, .penalized = true }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.off, (qd.SamplingProfile{ .temperature = 0.0, .has_constraint = true }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.off, (qd.SamplingProfile{ .temperature = 0.0, .logprobs_n = 1 }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.off, (qd.SamplingProfile{ .temperature = 0.0, .thinking_temperature = 0.6 }).selectArm());
    try std.testing.expectEqual(qd.SpecArm.greedy, (qd.SamplingProfile{ .temperature = 0.0, .top_k = 1, .thinking_temperature = 0.6 }).selectArm());

    // 2. Boundary terminations on t1 (no throwaway forward).
    {
        var s0 = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 16,
            .max_tokens = 0,
            .context_window = 1024,
            .first_token = 42,
        });
        defer s0.deinit();
        try std.testing.expect(!s0.isActive());
        try std.testing.expectEqual(qd.FinishReason.length, s0.finish_reason);
        try std.testing.expectEqual(@as(u32, 0), s0.streamed);

        var s_eos = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 16,
            .max_tokens = 10,
            .context_window = 1024,
            .first_token = 999,
            .eos_tokens = &.{999},
        });
        defer s_eos.deinit();
        try std.testing.expect(!s_eos.isActive());
        try std.testing.expectEqual(qd.FinishReason.stop, s_eos.finish_reason);
        try std.testing.expectEqual(@as(u32, 0), s_eos.streamed);

        var s1 = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 16,
            .max_tokens = 1,
            .context_window = 1024,
            .first_token = 42,
            .eos_tokens = &.{999},
        });
        defer s1.deinit();
        try std.testing.expect(!s1.isActive());
        try std.testing.expectEqual(qd.FinishReason.length, s1.finish_reason);
        try std.testing.expectEqual(@as(u32, 1), s1.streamed);
    }

    // 3. Three-state Policy: plain_only when ladder == null & !every_round; unconditional_draft when every_round.
    {
        var sp = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 10,
            .max_tokens = 20,
            .context_window = 1024,
            .raw_block = 8,
            .first_token = 5,
            .ladder = null,
            .every_round = false,
        });
        defer sp.deinit();
        try std.testing.expect(sp.staysPlain());
        try std.testing.expectEqual(qd.RoundPlan.plain, try sp.planRound());

        var su = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 10,
            .max_tokens = 20,
            .context_window = 1024,
            .raw_block = 8,
            .first_token = 5,
            .ladder = null,
            .every_round = true,
        });
        defer su.deinit();
        try std.testing.expect(!su.staysPlain());
        const pu = try su.planRound();
        try std.testing.expect(pu == .draft);
        try std.testing.expectEqual(@as(u32, 7), pu.draft.cap);
        try std.testing.expectEqual(@as(usize, 0), pu.draft.round_ms.len);
    }

    // 4. Context window clamp: pos + 1 + drafts <= context_window (never overshoots by 1 row).
    {
        var sc = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 98,
            .max_tokens = 50,
            .context_window = 100,
            .raw_block = 8,
            .first_token = 7,
            .every_round = true,
        });
        defer sc.deinit();
        // pos=98, ctx=100 -> anchor takes 98, only 1 draft fits at 99 -> budget == 1!
        try std.testing.expectEqual(@as(u32, 1), sc.roundBudget());
        const p = try sc.planRound();
        try std.testing.expectEqual(@as(u32, 1), p.draft.cap);
    }

    // 5. Controlled session: deferred prompt -> copy-ahead (linked-list TreeDraft + forced .exact) ->
    //    draft -> plain idle fade -> out-of-budget trailing EOS ends .length (NOT .stop)!
    {
        const lad = try qd.RoundLadder.parseFixed(
            "10.0;11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26;12.5,13.5,14.5,15.5,16.5,17.5,18.5,19.5",
        );
        // Prompt repeats a 16-token span [100..115] followed by [200..207], ending with [100..114] (15 tokens);
        // first_token = 115 completes the 16-token STRONG_SUFFIX!
        var prompt: [39]u32 = undefined;
        for (0..16) |i| prompt[i] = @intCast(100 + i);
        for (0..8) |i| prompt[16 + i] = @intCast(200 + i);
        for (0..15) |i| prompt[24 + i] = @intCast(100 + i);

        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 39,
            .max_tokens = 6,
            .context_window = 1024,
            .raw_block = 8,
            .first_token = 115,
            .eos_tokens = &.{999},
            .sampling = .{ .temperature = 0.0 },
            .acceptance_mode = .{ .typical = .{ .delta = 0.2 } },
            .ladder = lad,
            .prompt_tokens = &prompt,
            .defer_prompt_index = true,
        });
        defer sess.deinit();

        // Deferred prompt has NOT been hashed yet at init (off TTFT).
        try std.testing.expect(sess.lookup.hasDeferredPrompt());
        try std.testing.expectEqual(@as(u32, 1), sess.streamed);

        // Round 1: flushes deferred prompt, matches STRONG_SUFFIX=16, selects .copy as linked-list TreeDraft,
        // and effectiveAcceptanceMode forces .exact on copy!
        const p1 = try sess.planRound();
        try std.testing.expect(!sess.lookup.hasDeferredPrompt());
        try std.testing.expect(p1 == .copy);
        try std.testing.expectEqual(@as(u32, 16), p1.copy.suffix);
        try std.testing.expect(p1.copy.tree.isLinearChain());
        try std.testing.expectEqual(@as(i32, 115), p1.copy.tree.nodes[0].token_id);
        try std.testing.expectEqual(@as(i32, 200), p1.copy.tree.nodes[1].token_id);
        try std.testing.expectEqual(qd.AcceptanceMode.exact, sess.effectiveAcceptanceMode(&p1));

        // Accept 2 drafts (200, 201) + bonus 300 -> 3 streamed (total streamed = 4, pos = 42, completion = 3).
        const c1 = try sess.commitSpec(&p1, &.{ 200, 201 }, 300, p1.copy.drafts, &.{999});
        try std.testing.expectEqualSlices(i32, &.{ 200, 201, 300 }, c1.emittedTokens());
        try std.testing.expectEqual(qd.FinishReason.none, c1.finish_reason);
        try std.testing.expectEqual(@as(u32, 4), sess.streamed);
        try std.testing.expectEqual(@as(u32, 3), sess.completion_tokens);
        try std.testing.expectEqual(@as(u32, 42), sess.pos);
        try std.testing.expectEqual(@as(i32, 300), sess.anchor);

        // Round 2: no copy match for anchor 300 -> chooses .draft with budget = min(15, 6 - 4 - 1 = 1) = 1
        // (sized against `streamed` so no verify row is wasted at the budget boundary).
        try std.testing.expectEqual(@as(u32, 1), sess.roundBudget());
        const p2 = try sess.planRound();
        try std.testing.expect(p2 == .draft);
        try std.testing.expectEqual(@as(u32, 1), p2.draft.cap);
        try std.testing.expectEqual(@as(usize, 8), p2.draft.round_ms.len);
        // Non-copy draft keeps session's opt-in acceptance mode.
        try std.testing.expect(sess.effectiveAcceptanceMode(&p2) == .typical);

        // PR 5b plan-authority enforcement:
        // - Refuses acc > plan.draft.cap (2 > 1) and verified_drafts > cap without mutating state.
        // - Refuses forged plan kind (.copy instead of .draft) and plain commit while .draft is pending.
        try std.testing.expectError(qd.SessionError.InvalidShape, sess.commitSpec(&p2, &.{ 301, 302 }, 999, 1, &.{999}));
        try std.testing.expectError(qd.SessionError.InvalidShape, sess.commitSpec(&p2, &.{301}, 302, 2, &.{999}));
        const forged_copy = qd.RoundPlan{ .copy = .{ .drafts = 1, .suffix = 16, .tree = .{} } };
        try std.testing.expectError(qd.SessionError.InvalidState, sess.commitSpec(&forged_copy, &.{301}, 302, 1, &.{999}));
        try std.testing.expectError(qd.SessionError.InvalidState, sess.commitPlain(301, &.{999}));
        try std.testing.expectEqual(@as(u32, 4), sess.streamed);

        // Valid commit within plan cap (1 accepted draft + bonus 302): emits [301, 302], ends .length!
        const c2 = try sess.commitSpec(&p2, &.{301}, 302, 1, &.{999});
        try std.testing.expectEqualSlices(i32, &.{ 301, 302 }, c2.emittedTokens());
        try std.testing.expect(!c2.hit_eos);
        try std.testing.expectEqual(qd.FinishReason.length, c2.finish_reason);
        try std.testing.expect(!sess.isActive());
        try std.testing.expectEqual(@as(u32, 6), sess.streamed);
        try std.testing.expectError(qd.SessionError.InvalidState, sess.commitPlain(400, &.{999}));
        try std.testing.expectError(qd.SessionError.InvalidState, sess.commitSpec(&p2, &.{301}, 302, 1, &.{999}));
    }

    // 6. Plain step indexes committed anchor (NOT next_token) and fades losing acceptance via idle().
    {
        const lad = try qd.RoundLadder.parseFixed(
            "10.0;11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26;12.5,13.5,14.5,15.5,16.5,17.5,18.5,19.5",
        );
        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 4,
            .max_tokens = 100,
            .context_window = 1024,
            .raw_block = 8,
            .first_token = 10,
            .ladder = lad,
            .prompt_tokens = &.{ 1, 2, 3, 4 },
            .defer_prompt_index = false,
        });
        defer sess.deinit();

        const p_init = try sess.planRound();
        try std.testing.expect(p_init == .draft);
        // Explicit abort clears the pending draft plan so plain fallback is legal.
        sess.clearPendingPlan();
        // Drive acceptance down to 0 so staysPlain becomes true.
        for (0..30) |_| sess.policy.controlled.acc.observe(7, 0);
        try std.testing.expect(sess.staysPlain());
        try std.testing.expectEqual(qd.RoundPlan.plain, try sess.planRound());

        const cp = try sess.commitPlain(11, &.{});
        try std.testing.expectEqualSlices(i32, &.{11}, cp.emittedTokens());
        // Lookup indexed committed anchor `10`, NOT pending `11`!
        try std.testing.expectEqual(@as(usize, 5), sess.lookup.len());
        try std.testing.expectEqual(@as(u32, 10), sess.lookup.toks.items[4]);
        // Plain steps fade acceptance back toward prior until drafting resumes.
        for (0..50) |_| _ = try sess.commitPlain(12, &.{});
        try std.testing.expect(!sess.staysPlain());
        try std.testing.expect((try sess.planRound()) == .draft);
    }
}

test "quickdraft.verify & session (PR 5): typical full-p bonus draw and skipped lookup indexing" {
    // 1. Typical acceptance draws first-reject bonus from full `p` (Medusa rule), NOT residual `p \ rejected`.
    {
        const FullDrawRow = struct {
            saw_sample_full: *bool,
            pub fn probOf(_: @This(), tok: i32) f64 {
                return switch (tok) {
                    1 => 0.05,
                    2 => 0.95,
                    else => 0.0,
                };
            }
            pub fn typicalThreshold(_: @This(), _: f64, _: f64) f64 {
                return 0.2;
            }
            pub fn sampleFull(self: @This(), _: f64) i32 {
                self.saw_sample_full.* = true;
                return 1; // rejected token itself CAN be drawn from full `p`
            }
            pub fn sampleResidual(_: @This(), _: []const i32, _: f64, _: f64) i32 {
                unreachable;
            }
        };
        const Provider = struct {
            saw_sample_full: *bool,
            pub fn prepareRow(self: *@This(), _: u16) FullDrawRow {
                return .{ .saw_sample_full = self.saw_sample_full };
            }
        };

        var saw_full = false;
        var prov = Provider{ .saw_sample_full = &saw_full };
        const t = try qd.TreeDraft.fromLinearDraft(10, &.{1});
        const vr = try qd.verifyTreeStochasticLazy(Provider, FullDrawRow, &t, &prov, .{ .request_id = 1, .round_id = 1 }, .{
            .acceptance = .{ .typical = .{ .delta = 0.2 } },
        });
        try std.testing.expect(saw_full);
        try std.testing.expectEqual(@as(usize, 1), vr.accepted_nodes_len);
        try std.testing.expectEqual(@as(i32, 1), vr.bonus_token);

        // Fallback when RowDist has no `sampleFull`: calls `sampleResidual(&.{}, 1.0, u)` (empty rejected!).
        const FallbackRow = struct {
            rej_len: *usize,
            rem_seen: *f64,
            pub fn probOf(_: @This(), tok: i32) f64 {
                return if (tok == 1) 0.05 else 0.95;
            }
            pub fn typicalThreshold(_: @This(), _: f64, _: f64) f64 {
                return 0.2;
            }
            pub fn sampleResidual(self: @This(), rejected: []const i32, rem_mass: f64, _: f64) i32 {
                self.rej_len.* = rejected.len;
                self.rem_seen.* = rem_mass;
                return 2;
            }
        };
        const FallbackProv = struct {
            rej_len: *usize,
            rem_seen: *f64,
            pub fn prepareRow(self: *@This(), _: u16) FallbackRow {
                return .{ .rej_len = self.rej_len, .rem_seen = self.rem_seen };
            }
        };
        var rej_len: usize = 99;
        var rem_seen: f64 = 0.0;
        var fprov = FallbackProv{ .rej_len = &rej_len, .rem_seen = &rem_seen };
        _ = try qd.verifyTreeStochasticLazy(FallbackProv, FallbackRow, &t, &fprov, .{ .request_id = 1, .round_id = 2 }, .{
            .acceptance = .{ .typical = .{ .delta = 0.2 } },
        });
        try std.testing.expectEqual(@as(usize, 0), rej_len);
        try std.testing.expectEqual(@as(f64, 1.0), rem_seen);
    }

    // 2. Non-controlled sessions (`.plain_only` and `.unconditional_draft`) skip SuffixIndex work.
    {
        var plain_sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 4,
            .max_tokens = 16,
            .context_window = 1024,
            .raw_block = 8,
            .first_token = 10,
            .prompt_tokens = &.{ 1, 2, 3, 4 },
            .defer_prompt_index = false,
        });
        defer plain_sess.deinit();
        try std.testing.expectEqual(@as(usize, 0), plain_sess.lookup.len());
        _ = try plain_sess.commitPlain(11, &.{});
        try std.testing.expectEqual(@as(usize, 0), plain_sess.lookup.len());

        var uncond_sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 4,
            .max_tokens = 16,
            .context_window = 1024,
            .raw_block = 8,
            .first_token = 10,
            .every_round = true,
            .prompt_tokens = &.{ 1, 2, 3, 4 },
            .defer_prompt_index = true,
        });
        defer uncond_sess.deinit();
        try std.testing.expect(!uncond_sess.lookup.hasDeferredPrompt());
        const p = try uncond_sess.planRound();
        try std.testing.expect(p == .draft);
        _ = try uncond_sess.commitSpec(&p, &.{20}, 21, 1, &.{});
        try std.testing.expectEqual(@as(usize, 0), uncond_sess.lookup.len());
    }
}

test "quickdraft.drafters (PR 5): MtpController depth_bounds, callback drafting & DFlash2Controller overflow/callback" {
    // 1. MtpController rejects invalid depth_bounds and clamps effectiveDepth cleanly.
    try std.testing.expectError(qd.DrafterError.InvalidConfig, qd.MtpController.init(.{
        .num_heads = 4,
        .depth_bounds = .{ .min = 5, .max = 2 },
    }));
    var mtp = try qd.MtpController.init(.{
        .num_heads = 6,
        .max_nodes = 16,
        .depth_bounds = .{ .min = 2, .max = 4 },
    });
    try std.testing.expectEqual(@as(u32, 2), mtp.effectiveDepth(1));
    try std.testing.expectEqual(@as(u32, 3), mtp.effectiveDepth(3));
    try std.testing.expectEqual(@as(u32, 4), mtp.effectiveDepth(6));

    // 2. Attach MtpController & DFlash2Controller to pool, exercise callback drafting + negative checks.
    const pool = try qd.BatchDraftPool.create(std.testing.allocator, 4);
    defer pool.destroy();
    try mtp.attach(pool);
    defer mtp.deinit();

    var df = try qd.DFlash2Controller.init(.{ .block_size = 8, .mask_token_id = 999, .max_tree_nodes = 16 });
    try df.attach(pool);
    defer df.deinit();

    const h_mtp = try pool.registerSlot(10, 32, 42, .mtp);
    const MtpCbState = struct {
        bad_root: bool = false,
        calls: usize = 0,
        fn draft(
            ctx: *anyopaque,
            ctl: *qd.MtpController,
            req: qd.DraftRequest,
            kv_pos: u32,
            max_depth: u32,
            out_tree: *qd.TreeDraft,
        ) anyerror!void {
            const st: *@This() = @ptrCast(@alignCast(ctx));
            st.calls += 1;
            try std.testing.expectEqual(@as(u32, 10), kv_pos);
            try std.testing.expectEqual(@as(u32, 4), max_depth);
            const root = if (st.bad_root) req.anchor_token + 1 else req.anchor_token;
            try ctl.expandSequential(root, &.{ 101, 102, 103 }, &.{ 0.9, 0.8, 0.7 }, out_tree);
        }
    };
    var cb_st: MtpCbState = .{};
    mtp.setDraftCallback(@ptrCast(&cb_st), MtpCbState.draft);

    var tree: qd.TreeDraft = .{};
    try mtp.drafter().draft(.{
        .slot_handle = h_mtp,
        .anchor_token = 42,
        .max_nodes = 8,
        .max_depth = 6,
    }, &tree);
    try std.testing.expectEqual(@as(usize, 1), cb_st.calls);
    try std.testing.expectEqual(@as(u16, 4), tree.len);
    try std.testing.expectEqual(@as(u16, 4), pool.slotState(h_mtp).?.ext.mtp.pending_nodes);

    // Bad-root callback output is refused cleanly without corrupting out_tree.
    cb_st.bad_root = true;
    var untouched = qd.TreeDraft.initRoot(777);
    try std.testing.expectError(qd.DrafterError.InvalidShape, mtp.drafter().draft(.{
        .slot_handle = h_mtp,
        .anchor_token = 42,
        .max_nodes = 8,
        .max_depth = 6,
    }, &untouched));
    try std.testing.expectEqual(@as(i32, 777), untouched.nodes[0].token_id);

    // 3. DFlash2Controller buildMaskBlock refuses i32 position overflow & supports runner callback.
    const h_ovf = try pool.registerSlot(@intCast(std.math.maxInt(i32) - 1), 16, 5, .dflash2);
    var blk_toks: [8]i32 = undefined;
    var blk_pos: [8]i32 = undefined;
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        df.buildMaskBlock(h_ovf, 5, 4, &blk_toks, &blk_pos),
    );

    const h_df = try pool.registerSlot(20, 16, 55, .dflash2);
    const DfCb = struct {
        fn draft(
            _: *anyopaque,
            _: *qd.DFlash2Controller,
            req: qd.DraftRequest,
            kv_pos: u32,
            out_tree: *qd.TreeDraft,
        ) anyerror!void {
            try std.testing.expectEqual(@as(u32, 20), kv_pos);
            out_tree.* = try qd.TreeDraft.fromLinearDraft(req.anchor_token, &.{ 56, 57 });
        }
    };
    var dummy: u8 = 0;
    df.setDraftCallback(@ptrCast(&dummy), DfCb.draft);
    var df_tree: qd.TreeDraft = .{};
    try df.drafter().draft(.{ .slot_handle = h_df, .anchor_token = 55, .max_nodes = 8 }, &df_tree);
    try std.testing.expectEqual(@as(u16, 3), df_tree.len);
    try std.testing.expectEqual(@as(i32, 57), df_tree.nodes[2].token_id);
    // Callback returning more nodes than req.max_nodes is refused cleanly.
    try std.testing.expectError(
        qd.DrafterError.InvalidShape,
        df.drafter().draft(.{ .slot_handle = h_df, .anchor_token = 55, .max_nodes = 2 }, &df_tree),
    );
    df.clearDraftCallback();
}

test "quickdraft.planner (PR 5): grouped .prime barrier, probing, recovery, and knee_clamped" {
    // 1. groupAction & groupEntry
    try std.testing.expectEqual(qd.GroupAction.plain, qd.groupAction(0, false));
    try std.testing.expectEqual(qd.GroupAction.plain, qd.groupAction(0, true));
    try std.testing.expectEqual(qd.GroupAction.prime, qd.groupAction(2, true));
    try std.testing.expectEqual(qd.GroupAction.speculate, qd.groupAction(2, false));

    try std.testing.expectEqual(qd.GroupEntry.wait_predraft, qd.groupEntry(false, true));
    try std.testing.expectEqual(qd.GroupEntry.wait_predraft, qd.groupEntry(true, true));
    try std.testing.expectEqual(qd.GroupEntry.drain, qd.groupEntry(true, false));
    try std.testing.expectEqual(qd.GroupEntry.choose, qd.groupEntry(false, false));

    // 2. groupProbeWidth & shouldProbeGroup
    try std.testing.expectEqual(@as(?u8, 1), qd.groupProbeWidth(0, 300, 4));
    try std.testing.expectEqual(@as(?u8, 2), qd.groupProbeWidth(4, 300, 4));
    try std.testing.expectEqual(@as(?u8, 4), qd.groupProbeWidth(12, 300, 4));
    try std.testing.expect(qd.groupProbeWidth(16, 300, 4) == null);
    try std.testing.expect(qd.groupProbeWidth(0, 31, 4) == null);
    try std.testing.expect(qd.shouldProbeGroup(&.{ 2, 0 }, 11));
    try std.testing.expect(!qd.shouldProbeGroup(&.{ 2, 0 }, 12));
    try std.testing.expect(qd.shouldProbeGroup(&.{ 0, 0 }, 12));

    // 3. GroupRecovery: 48 -> 384 gap bursts, capped at 8 rounds, sustained spec resets burst.
    var rec: qd.GroupRecovery = .{};
    rec.observe(30, false);
    try std.testing.expect(rec.width(77, 200, 4, 12) == null);
    try std.testing.expectEqual(@as(?u8, 2), rec.width(78, 200, 4, 12));
    for (0..4) |r| {
        const comp: u32 = 78 + @as(u32, @intCast(r)) * 2;
        try std.testing.expectEqual(@as(?u8, 2), rec.width(comp, 200, 4, 12));
        rec.observe(comp + 2, true);
    }
    try std.testing.expect(rec.width(469, 160, 4, 12) == null);
    try std.testing.expectEqual(@as(?u8, 2), rec.width(470, 160, 4, 12));
    for (0..4) |r| rec.observe(472 + @as(u32, @intCast(r)) * 2, true);
    try std.testing.expect(rec.width(2000, 160, 4, 12) == null); // capped at 8

    // 4. planGroupExecution: clean split vs .prime barrier vs refusal on >64 or >16.
    const split = qd.planGroupExecution(&.{ 0, 2, 0, 4 }, &.{ true, false, true, false });
    try std.testing.expect(!split.prime);
    try std.testing.expectEqualSlices(usize, &.{ 0, 2 }, split.plainRows());
    try std.testing.expectEqualSlices(usize, &.{ 1, 3 }, split.speculativeRows());
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false }, split.capture[0..4]);

    const primed = qd.planGroupExecution(&.{ 0, 2, 4 }, &.{ false, true, false });
    try std.testing.expect(primed.prime);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, primed.plainRows());
    try std.testing.expectEqual(@as(usize, 0), primed.speculativeRows().len);
    try std.testing.expectEqualSlices(bool, &.{ false, true, true }, primed.capture[0..3]);

    const too_many: [qd.MAX_GROUP_ROWS + 1]u8 = @splat(1);
    const stale_many: [qd.MAX_GROUP_ROWS + 1]bool = @splat(false);
    try std.testing.expectEqual(@as(usize, 0), qd.planGroupExecution(&too_many, &stale_many).n);
    try std.testing.expectEqual(@as(usize, 0), qd.planGroupExecution(&.{17}, &.{false}).n);

    // 5. SpecPlanner.chooseWidth reflects SplashGroupPlanner.MAX_GROUP_WIDTH in knee_clamped.
    var sp = qd.SpecPlanner.init(.{
        .knee = .{ .max_batch_tokens_knee = 1024, .max_pooled_width = 16 },
    });
    const dec = sp.chooseWidth(2, 2, 1, 16, false);
    try std.testing.expect(dec.knee_clamped);
    try std.testing.expect(dec.chosen_w <= qd.planner.MAX_GROUP_WIDTH);
}

test "quickdraft.c_abi: max_emit 0 is refused by both verify calls" {
    const c = qd.c_abi;
    const t = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(t);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_reset(t, 0));
    var child: u16 = 0;
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_add_child(t, 0, 1, 0.5, &child));

    const argmax = [_]i32{ 1, 2 };
    const probs = [_]f32{ 0, 1, 0, 0, 0, 0, 1, 0 };
    var res: c.QdVerifyResult = .{};

    // A caller that has 0 tokens left must not get tokens.
    const greedy_rc = c.qd_verify_greedy(t, &argmax, argmax.len, null, 0, 0, &res);
    try std.testing.expectEqual(@as(u32, 0), res.emitted_len);
    try std.testing.expectEqual(c.QD_ERR_INVALID_SHAPE, greedy_rc);
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c.qd_last_error()), "max_emit") != null);

    const vocab_rc = c.qd_verify_stochastic_vocab(t, 4, &probs, null, c.QD_PROPOSAL_POINT_MASS, 7, 1, null, 0, 0, &res);
    try std.testing.expectEqual(@as(u32, 0), res.emitted_len);
    try std.testing.expectEqual(c.QD_ERR_INVALID_SHAPE, vocab_rc);
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c.qd_last_error()), "max_emit") != null);

    // 1 is a limit of one token, and the named constant is no limit.
    for ([_]usize{ 1, c.QD_EMIT_NO_LIMIT }, [_]u32{ 1, 2 }) |max_emit, want| {
        try std.testing.expectEqual(c.QD_OK, c.qd_verify_greedy(t, &argmax, argmax.len, null, 0, max_emit, &res));
        try std.testing.expectEqual(want, res.emitted_len);
        try std.testing.expectEqual(c.QD_OK, c.qd_verify_stochastic_vocab(t, 4, &probs, null, c.QD_PROPOSAL_POINT_MASS, 7, 1, null, 0, max_emit, &res));
        try std.testing.expectEqual(want, res.emitted_len);
    }
}

test "quickdraft.c_abi (PR 5): additive ABI v3 layout pins, controllers, pool reset, GDN, SuffixIndex & RoundSession" {
    const c = qd.c_abi;

    // 1. Additive ABI v3 struct pins (v4 and v5 did not change them).
    try std.testing.expectEqual(@as(u32, 5), c.qd_abi_version());
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c.QdDFlash2Config));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(c.QdDFlash2Config, "abi_version"));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c.QdMtpConfig));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(c.QdMtpConfig, "abi_version"));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(c.QdRoundSessionConfig));
    try std.testing.expectEqual(@as(usize, 60), @offsetOf(c.QdRoundSessionConfig, "abi_version"));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c.QdRoundPlan));
    try std.testing.expectEqual(@as(usize, 2072), @sizeOf(c.QdSinkCommitPlan));

    // 2. Old ABI version (v2) refused on every new config struct.
    var bad_df: c.QdDFlash2Config = .{ .abi_version = 2 };
    try std.testing.expectEqual(@as(?*c.QdDFlash2, null), c.qd_dflash2_create(&bad_df));
    var bad_mtp: c.QdMtpConfig = .{ .abi_version = 2 };
    try std.testing.expectEqual(@as(?*c.QdMtp, null), c.qd_mtp_create(&bad_mtp));
    var bad_sess: c.QdRoundSessionConfig = .{ .abi_version = 2 };
    try std.testing.expectEqual(@as(?*c.QdRoundSession, null), c.qd_round_session_create(&bad_sess, null, null, 0, null, 0));

    // 3. Attach QdDFlash2 & QdMtp to QdBatchPool so .dflash2/.mtp slots register + commit + reset cleanly via FFI!
    const pool = c.qd_batch_pool_create(4) orelse return error.UnexpectedNull;
    defer c.qd_batch_pool_destroy(pool);

    const df_cfg: c.QdDFlash2Config = .{ .block_size = 8, .sliding_window = 64 };
    const df = c.qd_dflash2_create(&df_cfg) orelse return error.UnexpectedNull;
    defer c.qd_dflash2_destroy(df);
    try std.testing.expectEqual(c.QD_OK, c.qd_dflash2_attach(df, pool));

    const mtp_cfg: c.QdMtpConfig = .{ .num_heads = 4, .min_depth = 1, .max_depth = 4 };
    const mtp = c.qd_mtp_create(&mtp_cfg) orelse return error.UnexpectedNull;
    defer c.qd_mtp_destroy(mtp);
    try std.testing.expectEqual(c.QD_OK, c.qd_mtp_attach(mtp, pool));

    var h_df: u64 = c.QD_HANDLE_INVALID;
    const sc_df: c.QdSlotConfig = .{ .initial_kv_pos = 10, .max_new_tokens = 16, .anchor_token = 7, .drafter_kind = 0 };
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(pool, &sc_df, &h_df));
    var h_mtp: u64 = c.QD_HANDLE_INVALID;
    const sc_mtp: c.QdSlotConfig = .{ .initial_kv_pos = 20, .max_new_tokens = 16, .anchor_token = 9, .drafter_kind = 1 };
    try std.testing.expectEqual(c.QD_OK, c.qd_batch_pool_register_slot(pool, &sc_mtp, &h_mtp));
    try std.testing.expectEqual(@as(u16, 2), c.qd_batch_pool_active_count(pool));

    c.qd_batch_pool_reset(pool);
    try std.testing.expectEqual(@as(u16, 0), c.qd_batch_pool_active_count(pool));
    try std.testing.expectEqual(c.QD_ERR_STALE_SLOT, c.qd_batch_pool_remove_slot(pool, h_df));

    // 4. Tree linear-chain & GDN table FFI exports.
    const t = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(t);
    const lin = [_]i32{ 11, 12, 13 };
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_from_linear(t, 10, &lin, lin.len));
    try std.testing.expect(c.qd_tree_is_linear_chain(t));
    var gdn_tbl: [24]i32 = @splat(-99);
    try std.testing.expectEqual(c.QD_OK, c.qd_tree_fill_gdn_table(t, &gdn_tbl, gdn_tbl.len));
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 2 }, gdn_tbl[0..4]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 0 }, gdn_tbl[20..24]);

    // 5. SuffixIndex FFI: deferred prompt -> copy_ahead_tree -> tail_agreement -> reset.
    const idx = c.qd_suffix_index_create(0) orelse return error.UnexpectedNull;
    defer c.qd_suffix_index_destroy(idx);
    var prompt_i32: [39]i32 = undefined;
    for (0..16) |i| prompt_i32[i] = @intCast(100 + i);
    for (0..8) |i| prompt_i32[16 + i] = @intCast(200 + i);
    for (0..15) |i| prompt_i32[24 + i] = @intCast(100 + i);
    try std.testing.expectEqual(c.QD_OK, c.qd_suffix_index_defer_prompt(idx, &prompt_i32, prompt_i32.len));

    const copy_t = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(copy_t);
    var matched_suf: u32 = 0;
    const n_draft = c.qd_suffix_index_copy_ahead_tree(idx, 115, 7, 16, copy_t, &matched_suf);
    try std.testing.expectEqual(@as(c_int, 7), n_draft);
    try std.testing.expectEqual(@as(u32, 16), matched_suf);
    try std.testing.expect(c.qd_tree_is_linear_chain(copy_t));
    try std.testing.expectEqual(@as(u16, 8), c.qd_tree_len(copy_t));

    const commit_tok = [_]i32{115};
    try std.testing.expectEqual(c.QD_OK, c.qd_suffix_index_extend(idx, &commit_tok, 1));
    try std.testing.expectEqual(@as(u32, 16), c.qd_suffix_index_tail_agreement(idx));
    c.qd_suffix_index_reset(idx);
    try std.testing.expectEqual(@as(u32, 0), c.qd_suffix_index_tail_agreement(idx));

    // 6. RoundSession FFI: controlled ladder -> copy plan -> qd_verify_greedy -> commit_verify -> commit_plain -> .length.
    const lad_str: [*:0]const u8 = "10.0;11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26;12.5,13.5,14.5,15.5,16.5,17.5,18.5,19.5";
    const eos_arr = [_]i32{999};
    const sess_cfg: c.QdRoundSessionConfig = .{
        .prompt_len = 39,
        .max_tokens = 5,
        .context_window = 1024,
        .raw_block = 8,
        .first_token = 115,
        .temperature = 0.0,
        .acceptance_mode = c.QD_ACCEPT_TYPICAL,
        .acceptance_value = 0.2,
        .acceptance_eps = 1.0,
        .defer_prompt_index = 1,
    };
    const sess = c.qd_round_session_create(&sess_cfg, lad_str, &prompt_i32, prompt_i32.len, &eos_arr, eos_arr.len) orelse return error.UnexpectedNull;
    defer c.qd_round_session_destroy(sess);

    try std.testing.expect(c.qd_round_session_is_active(sess));
    try std.testing.expectEqual(@as(u32, 3), c.qd_round_session_round_budget(sess));

    var plan: c.QdRoundPlan = .{};
    const plan_tree = c.qd_tree_create() orelse return error.UnexpectedNull;
    defer c.qd_tree_destroy(plan_tree);
    try std.testing.expectEqual(c.QD_OK, c.qd_round_session_plan_round(sess, &plan, plan_tree));
    try std.testing.expectEqual(c.QD_ROUND_PLAN_COPY, plan.kind);
    // Copied draft forces .exact even though session opted into .typical!
    try std.testing.expectEqual(c.QD_ACCEPT_EXACT, plan.effective_acceptance_mode);
    try std.testing.expectEqual(@as(u32, 16), plan.suffix);
    try std.testing.expectEqual(@as(u16, 4), c.qd_tree_len(plan_tree)); // root 115 + 3 drafts

    // Verify greedy: accept 2 drafts (200, 201) + bonus 300.
    const argmax = [_]i32{ 200, 201, 300, 400 };
    var vr: c.QdVerifyResult = .{};
    try std.testing.expectEqual(c.QD_OK, c.qd_verify_greedy(plan_tree, &argmax, argmax.len, &eos_arr, eos_arr.len, c.QD_EMIT_NO_LIMIT, &vr));

    var commit1: c.QdSinkCommitPlan = .{};
    // Forged C plan (tampered kind or cap) and duplicate commit without re-planning are refused.
    var bad_plan = plan;
    bad_plan.kind = c.QD_ROUND_PLAN_DRAFT;
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_STATE,
        c.qd_round_session_commit_verify(sess, &bad_plan, &vr, plan.drafts_or_cap, &eos_arr, eos_arr.len, &commit1),
    );
    try std.testing.expectEqual(
        c.QD_OK,
        c.qd_round_session_commit_verify(sess, &plan, &vr, plan.drafts_or_cap, &eos_arr, eos_arr.len, &commit1),
    );
    try std.testing.expectEqual(
        c.QD_ERR_INVALID_STATE,
        c.qd_round_session_commit_verify(sess, &plan, &vr, plan.drafts_or_cap, &eos_arr, eos_arr.len, &commit1),
    );
    try std.testing.expectEqual(@as(u32, 3), commit1.emitted_len);
    try std.testing.expectEqualSlices(i32, &.{ 200, 201, 300 }, commit1.emitted_tokens[0..3]);
    try std.testing.expectEqual(c.QD_FINISH_NONE, commit1.finish_reason);
    // Streamed is now 4 of 5 -> round_budget == 0 -> stays_plain == true!
    try std.testing.expectEqual(@as(u32, 0), c.qd_round_session_round_budget(sess));
    try std.testing.expect(c.qd_round_session_stays_plain(sess));

    var commit2: c.QdSinkCommitPlan = .{};
    try std.testing.expectEqual(c.QD_OK, c.qd_round_session_commit_plain(sess, 301, &eos_arr, eos_arr.len, &commit2));
    try std.testing.expectEqual(@as(u32, 1), commit2.emitted_len);
    try std.testing.expectEqual(@as(i32, 301), commit2.emitted_tokens[0]);
    try std.testing.expectEqual(c.QD_FINISH_LENGTH, commit2.finish_reason);
    try std.testing.expect(!c.qd_round_session_is_active(sess));
}

// ── 11. mlx-serve mtp_lookup.zig Passage + copyAfter + RoundSession copy-gate tests ──

fn expectCopy4(idx: *qd.SuffixIndex, t1: u32, want: []const u32) !void {
    const m = idx.copyAfter(t1, 4, qd.lookup.MIN_SUFFIX);
    try std.testing.expectEqualSlices(u32, want, if (m) |x| x.draft else &.{});
}

fn quotingIndex(passage: []const u32) !qd.SuffixIndex {
    var idx = qd.SuffixIndex.init(std.testing.allocator);
    errdefer idx.deinit();
    const quote = [qd.lookup.MIN_SUFFIX]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    try idx.extend(&quote);
    try idx.extend(passage);
    try idx.extend(quote[0 .. quote.len - 1]);
    return idx;
}

test "quickdraft.lookup copy: a replaced token is learned from two that agree, used from then on, dropped when the old one returns" {
    var idx = try quotingIndex(&.{ 1, 7, 2, 3, 7, 4, 7, 5, 7, 6, 8, 9 });
    defer idx.deinit();
    try expectCopy4(&idx, 17, &.{ 1, 7, 2, 3 });
    try idx.extend(&.{ 17, 1 });
    try expectCopy4(&idx, 70, &.{});
    try idx.extend(&.{70});
    try expectCopy4(&idx, 2, &.{});
    try std.testing.expect(!idx.copying());
    try idx.extend(&.{2});
    try expectCopy4(&idx, 3, &.{ 70, 4, 70, 5 });
    // A round may ask twice.
    try expectCopy4(&idx, 3, &.{ 70, 4, 70, 5 });
    try idx.extend(&.{ 3, 70, 4 });
    try std.testing.expect(idx.copying());
    try expectCopy4(&idx, 7, &.{ 5, 7, 6, 8 });
    try idx.extend(&.{ 7, 5 });
    try expectCopy4(&idx, 7, &.{ 6, 8, 9, 10 });
}

test "quickdraft.lookup copy: the new token next to its second use counts as agreement" {
    var idx = try quotingIndex(&.{ 7, 2, 7, 3, 7, 4 });
    defer idx.deinit();
    try expectCopy4(&idx, 17, &.{ 7, 2, 7, 3 });
    try idx.extend(&.{ 17, 70, 2 });
    try expectCopy4(&idx, 70, &.{ 3, 70, 4, 10 });
}

test "quickdraft.lookup copy: a deletion before a run of one token teaches no replacement" {
    var idx = try quotingIndex(&.{ 7, 2, 2, 2, 3, 4 });
    defer idx.deinit();
    try expectCopy4(&idx, 17, &.{ 7, 2, 2, 2 });
    try idx.extend(&.{ 17, 2, 2, 2, 3 });
    try std.testing.expectEqual(@as(usize, 0), idx.replaced.count());
}

test "quickdraft.lookup copy: a passage found again drops a replacement its own token takes back" {
    var idx = try quotingIndex(&.{ 7, 7, 1, 2 });
    defer idx.deinit();
    try idx.replaced.put(std.testing.allocator, 7, 70);
    try idx.extend(&.{17});
    try std.testing.expectEqualSlices(u32, &.{ 7, 1, 2, 10 }, idx.copyAfter(7, 4, qd.lookup.MIN_SUFFIX).?.draft);
}

test "quickdraft.lookup copy: an insertion, a deletion and two changes in a row end the copy and teach nothing" {
    for ([_][3]u32{ .{ 99, 1, 2 }, .{ 2, 3, 4 }, .{ 98, 99, 3 } }) |reply| {
        var idx = try quotingIndex(&.{ 1, 2, 3, 4, 5, 6 });
        defer idx.deinit();
        try expectCopy4(&idx, 17, &.{ 1, 2, 3, 4 });
        try idx.extend(&.{17});
        try idx.extend(reply[0..2]);
        try expectCopy4(&idx, reply[2], &.{});
        try std.testing.expect(idx.passage.at == null and idx.replaced.count() == 0);
    }
}

test "quickdraft.lookup copy: a followed passage agrees further back with each token" {
    var idx = try quotingIndex(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    defer idx.deinit();
    try std.testing.expectEqual(qd.lookup.MIN_SUFFIX, idx.copyAfter(17, 4, qd.lookup.MIN_SUFFIX).?.suffix);
    try std.testing.expectEqual(@as(?qd.SuffixMatch, null), idx.copyAfter(17, 4, qd.lookup.MIN_SUFFIX + 1));
    // The replaced 1 is in the count, so no exact occurrence goes back that far.
    try idx.extend(&.{ 17, 91, 2, 3, 4, 5, 6 });
    try std.testing.expectEqual(@as(?qd.SuffixMatch, null), idx.copyAfter(7, 4, qd.lookup.STRONG_SUFFIX));
    try idx.extend(&.{7});
    try std.testing.expectEqual(qd.lookup.STRONG_SUFFIX, idx.copyAfter(8, 4, qd.lookup.STRONG_SUFFIX).?.suffix);
}

test "quickdraft.session: MIN_SUFFIX=8, decoupled copy_max_drafts > native_block, Passage replay parity, and EMA gate pruning" {
    // 1. MIN_SUFFIX=8 match with raw_block=5 (4 MTP drafts) can copy up to copy_max_drafts=7 (and 14 on strong).
    {
        var lad = try qd.RoundLadder.parseFixed(
            "10.0;10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25;12,13,14,15,16",
        );
        // Leave slots 8..14 untimed (+inf) to verify suffix=8 caps at MAX_DRAFT=7 and uses timed copies[7].
        for (8..qd.rounds.MAX_ROWS) |k| lad.copies[k] = std.math.inf(f32);

        // Prompt has 8-token match [100..107] followed by [200..215], ending with [100..106]; anchor=107 completes suffix=8.
        var prompt: [31]u32 = undefined;
        for (0..8) |i| prompt[i] = @intCast(100 + i);
        for (0..16) |i| prompt[8 + i] = @intCast(200 + i);
        for (0..7) |i| prompt[24 + i] = @intCast(100 + i);

        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 31,
            .max_tokens = 64,
            .context_window = 1024,
            .raw_block = 5, // native_block = 4 MTP drafts
            .copy_rule = .mtp_lookup,
            .copy_max_drafts = 14, // asks up to 14, but ladder only timed up to 7
            .first_token = 107,
            .ladder = lad,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer sess.deinit();

        const p1 = try sess.planRound();
        try std.testing.expect(p1 == .copy);
        try std.testing.expectEqual(@as(u32, 8), p1.copy.suffix);
        // Ordinary match (suffix=8 < 16) caps at MAX_DRAFT=7 (> native_block=4!).
        try std.testing.expectEqual(@as(u32, 7), p1.copy.drafts);

        // Default `.copy_stats` keeps the exact pre-PR behavior (requires STRONG_SUFFIX=16, stateless matchBest):
        // the exact same suffix=8 prompt must NOT copy and must NOT engage Passage!
        var default_sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 31,
            .max_tokens = 64,
            .context_window = 1024,
            .raw_block = 5,
            .first_token = 107,
            .ladder = lad,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer default_sess.deinit();
        const dp1 = try default_sess.planRound();
        try std.testing.expect(dp1 == .draft);
        try std.testing.expect(default_sess.lookup.passage.at == null);
    }

    // 2. Weak copy rounds are pruned when lookup_ema drops below mtp_ema rate; driftStep recovers later.
    {
        const lad = try qd.RoundLadder.parseFixed(
            "10.0;10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25;12,13,14,15,16",
        );
        var prompt: [31]u32 = undefined;
        for (0..8) |i| prompt[i] = @intCast(100 + i);
        for (0..16) |i| prompt[8 + i] = @intCast(200 + i);
        for (0..7) |i| prompt[24 + i] = @intCast(100 + i);

        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 31,
            .max_tokens = 64,
            .context_window = 1024,
            .raw_block = 5,
            .copy_rule = .mtp_lookup,
            .copy_max_drafts = 7,
            .first_token = 107,
            .ladder = lad,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer sess.deinit();

        // Simulate strong MTP EMA (3.8 accepted / 16ms = 0.30 tok/ms) vs weak lookup EMA (1.0 accepted / 13ms = 0.15 tok/ms).
        sess.mtp_ema = 3.8;
        sess.lookup_ema = 1.0;
        sess.lookup_streak = false;
        const p = try sess.planRound();
        try std.testing.expect(p == .draft);
        try std.testing.expectEqual(@as(u32, 4), p.draft.cap);
    }

    // 3. Exact greedy token parity with plain decode across a copied passage containing a renamed token.
    {
        const lad = try qd.RoundLadder.parseFixed(
            "10.0;10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25;12,13,14,15,16",
        );
        // Prompt: [10..17] + [1, 7, 2, 3, 7, 4, 7, 5, 7, 6, 8, 9] + [10..16]
        const prompt = [_]u32{
            10, 11, 12, 13, 14, 15, 16, 17,
            1,  7,  2,  3,  7,  4,  7,  5,
            7,  6,  8,  9,  10, 11, 12, 13,
            14, 15, 16,
        };
        // Ground-truth reply renames 7 -> 70 throughout the copied span:
        const target = [_]i32{ 17, 1, 70, 2, 3, 70, 4, 70, 5, 70, 6, 8, 9, 999 };

        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = prompt.len,
            .max_tokens = 32,
            .context_window = 1024,
            .raw_block = 5,
            .copy_rule = .mtp_lookup,
            .copy_max_drafts = 7,
            .first_token = target[0],
            .eos_tokens = &.{999},
            .ladder = lad,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer sess.deinit();

        var emitted: std.ArrayList(i32) = .empty;
        defer emitted.deinit(std.testing.allocator);
        try emitted.append(std.testing.allocator, target[0]);
        var idx: usize = 0; // index of current anchor in `target`
        while (sess.isActive()) {
            const plan = try sess.planRound();
            switch (plan) {
                .plain => {
                    idx += 1;
                    const cp = try sess.commitPlain(target[idx], &.{999});
                    try emitted.appendSlice(std.testing.allocator, cp.emittedTokens());
                },
                .copy => |cp| {
                    var argmax: [qd.rounds.MAX_ROWS]i32 = undefined;
                    const rows: usize = cp.tree.len;
                    for (0..rows) |r| {
                        argmax[r] = if (idx + 1 + r < target.len) target[idx + 1 + r] else 999;
                    }
                    const vr = try qd.verifyGreedy(&cp.tree, argmax[0..rows]);
                    const commit_p = try sess.commitVerifyResult(&plan, &vr, cp.drafts, &.{999});
                    try emitted.appendSlice(std.testing.allocator, commit_p.emittedTokens());
                    idx += 1 + commit_p.accepted_drafts;
                },
                .draft => |dr| {
                    // Simulate MTP guessing wrong token (0) so only anchor commits + bonus token advances by 1.
                    var d_toks: [qd.rounds.MAX_DRAFTS]i32 = @splat(0);
                    const tree = try qd.TreeDraft.fromLinearDraft(sess.anchor, d_toks[0..dr.cap]);
                    var argmax: [qd.rounds.MAX_ROWS]i32 = @splat(0);
                    argmax[0] = target[idx + 1];
                    const vr = try qd.verifyGreedy(&tree, argmax[0..tree.len]);
                    const commit_p = try sess.commitVerifyResult(&plan, &vr, dr.cap, &.{999});
                    try emitted.appendSlice(std.testing.allocator, commit_p.emittedTokens());
                    idx += 1 + commit_p.accepted_drafts;
                },
            }
        }
        // All 13 non-EOS tokens match plain decode exactly, and EOS (999) terminates with `.stop`.
        try std.testing.expectEqualSlices(i32, target[0 .. target.len - 1], emitted.items);
        try std.testing.expectEqual(qd.FinishReason.stop, sess.finish_reason);
        // Passage rename tracking must fire >= 2 copy rounds (initial copy + renamed continuation)!
        try std.testing.expect(sess.copy_rounds >= 2);
        try std.testing.expect(sess.spec_rounds < target.len - 1);
    }

    // 4. Strong suffix (>= 16) + full-accept streak escalates copy width to MAX_DRAFT_STRONG = 14 even when raw_block = 5.
    {
        const lad = try qd.RoundLadder.parseFixed(
            "10.0;10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25;12,13,14,15,16",
        );
        // Prompt: [100..115] (16 tokens) + [200..223] (24 tokens) + [100..114] (15 tokens)
        var prompt: [55]u32 = undefined;
        for (0..16) |i| prompt[i] = @intCast(100 + i);
        for (0..24) |i| prompt[16 + i] = @intCast(200 + i);
        for (0..15) |i| prompt[40 + i] = @intCast(100 + i);

        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 55,
            .max_tokens = 64,
            .context_window = 1024,
            .raw_block = 5, // 4 MTP drafts
            .copy_rule = .mtp_lookup,
            .copy_max_drafts = 14,
            .first_token = 115,
            .ladder = lad,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer sess.deinit();

        // First copy round (not on streak): sized = ceil(7.0) + 2 = 9.
        const p1 = try sess.planRound();
        try std.testing.expect(p1 == .copy);
        try std.testing.expectEqual(@as(u32, 16), p1.copy.suffix);
        try std.testing.expectEqual(@as(u32, 9), p1.copy.drafts);

        // Full accept of all 9 drafts sets lookup_streak = true -> next round escalates to MAX_DRAFT_STRONG = 14!
        const acc9 = [_]i32{ 200, 201, 202, 203, 204, 205, 206, 207, 208 };
        _ = try sess.commitSpec(&p1, &acc9, 209, 9, &.{});
        try std.testing.expect(sess.lookup_streak);

        const p2 = try sess.planRound();
        try std.testing.expect(p2 == .copy);
        try std.testing.expectEqual(@as(u32, 26), p2.copy.suffix);
        try std.testing.expectEqual(qd.lookup.MAX_DRAFT_STRONG, p2.copy.drafts);
    }

    // 5. Upstream `mlx-serve` `mtp/chain.zig:341-354` replay parity:
    //    `RoundSession(.mtp_lookup)` produces the exact same `k` at every round as calling
    //    `lookup.gate()` directly with upstream's EMAs (`lookup_ema=7.0`, `mtp_ema=0.0`,
    //    `streak=false`), `remaining = budget`, and untimed `+inf` slots falling back to
    //    `verifyCost(k+1) * unit`.
    {
        var lad = try qd.RoundLadder.parseFixed(
            "10.0;10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25;12,13,14,15,16",
        );
        // Leave copy widths 8..14 untimed (+inf) so gate uses its built-in `verifyCost * unit` fit.
        for (8..qd.rounds.MAX_ROWS) |k| lad.copies[k] = std.math.inf(f32);

        // Prompt: [100..115] (16 tokens) + [200..239] (40 tokens) + [100..114] (15 tokens)
        var prompt: [71]u32 = undefined;
        for (0..16) |i| prompt[i] = @intCast(100 + i);
        for (0..40) |i| prompt[16 + i] = @intCast(200 + i);
        for (0..15) |i| prompt[56 + i] = @intCast(100 + i);

        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 71,
            .max_tokens = 64,
            .context_window = 1024,
            .raw_block = 5, // native_block = 4
            .copy_rule = .mtp_lookup,
            .copy_max_drafts = qd.lookup.MAX_DRAFT_STRONG, // verify can run up to 14
            .first_token = 115,
            .ladder = lad,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer sess.deinit();

        // Independent shadow of upstream `mlx-serve` `mtp/chain.zig` state:
        var ref_idx = qd.SuffixIndex.init(std.testing.allocator);
        defer ref_idx.deinit();
        try ref_idx.extend(&prompt);
        var ref_lookup_ema: f32 = @floatFromInt(qd.lookup.MAX_DRAFT);
        var ref_mtp_ema: f32 = 0.0;
        var ref_streak: bool = false;
        var ref_costs: qd.LookupCosts = .{ .mtp_ms = lad.drafts[4] };
        for (1..8) |k| ref_costs.lookup_ms[k] = lad.copies[k]; // 8..14 stay null -> verifyCost fit

        // Round 1 (cold mtp_ema=0, suffix=16, untimed k=9 -> verifyCost fit):
        const m1 = ref_idx.copyAfter(115, qd.lookup.MAX_DRAFT_STRONG, qd.lookup.MIN_SUFFIX);
        const want_k1 = qd.lookup.gate(m1, sess.roundBudget(), ref_lookup_ema, ref_mtp_ema, 4, ref_streak, ref_costs);
        const p1 = try sess.planRound();
        try std.testing.expectEqual(@as(u32, 9), want_k1);
        try std.testing.expect(p1 == .copy);
        try std.testing.expectEqual(want_k1, p1.copy.drafts);

        // Full accept of all 9 drafts -> streak=true, commit [115, 200..208], next anchor=209:
        const acc1 = [_]i32{ 200, 201, 202, 203, 204, 205, 206, 207, 208 };
        _ = try sess.commitSpec(&p1, &acc1, 209, 9, &.{});
        try ref_idx.extend(&.{ 115, 200, 201, 202, 203, 204, 205, 206, 207, 208 });
        ref_streak = true;
        ref_lookup_ema = qd.lookup.emaStep(ref_lookup_ema, 9);

        // Round 2 (streak=true, untimed k=14 -> verifyCost fit escalates to MAX_DRAFT_STRONG=14):
        const m2 = ref_idx.copyAfter(209, qd.lookup.MAX_DRAFT_STRONG, qd.lookup.MIN_SUFFIX);
        const want_k2 = qd.lookup.gate(m2, sess.roundBudget(), ref_lookup_ema, ref_mtp_ema, 4, ref_streak, ref_costs);
        const p2 = try sess.planRound();
        try std.testing.expectEqual(qd.lookup.MAX_DRAFT_STRONG, want_k2);
        try std.testing.expect(p2 == .copy);
        try std.testing.expectEqual(want_k2, p2.copy.drafts);

        // Partial accept (1 draft accepted: 210, bonus 900 breaks match) -> streak=false:
        _ = try sess.commitSpec(&p2, &.{210}, 900, 14, &.{});
        try ref_idx.extend(&.{ 209, 210 });
        ref_streak = false;
        ref_lookup_ema = qd.lookup.emaStep(ref_lookup_ema, 1);

        // Round 3 (anchor=900 has no match -> .draft, accept 4 -> mtp_ema rises & lookup_ema drifts):
        const m3 = ref_idx.copyAfter(900, qd.lookup.MAX_DRAFT_STRONG, qd.lookup.MIN_SUFFIX);
        const want_k3 = qd.lookup.gate(m3, sess.roundBudget(), ref_lookup_ema, ref_mtp_ema, 4, ref_streak, ref_costs);
        const p3 = try sess.planRound();
        try std.testing.expectEqual(@as(u32, 0), want_k3);
        try std.testing.expect(p3 == .draft);
        _ = try sess.commitSpec(&p3, &.{ 100, 101, 102, 103 }, 104, 4, &.{});
        try ref_idx.extend(&.{ 900, 100, 101, 102, 103 });
        ref_mtp_ema = qd.lookup.emaStep(ref_mtp_ema, 4);
        ref_lookup_ema = qd.lookup.driftStep(ref_lookup_ema);

        // Confirm exact float parity of EMAs and streak between RoundSession and upstream shadow:
        try std.testing.expectEqual(ref_lookup_ema, sess.lookup_ema);
        try std.testing.expectEqual(ref_mtp_ema, sess.mtp_ema);
        try std.testing.expectEqual(ref_streak, sess.lookup_streak);
    }
}

test "quickdraft.lookup copy: extend is atomic on OOM (FailingAllocator at every allocation index)" {
    // Exercise an extend() that grows toks/prev/next AND learns a replacement (replaced.put) while
    // failing every possible allocation index 0..N. On every OutOfMemory, toks.len, next.count(),
    // prev.items.len, passage, and replaced.count() must remain completely unchanged.
    const commit_seq = [_]u32{ 17, 1, 70, 2, 3, 70, 4, 70, 5, 70, 6, 8, 9 };
    var saw_oom = false;
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
        var idx = qd.SuffixIndex.init(fa.allocator());
        defer idx.deinit();

        const quote = [qd.lookup.MIN_SUFFIX]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
        const passage = [_]u32{ 1, 7, 2, 3, 7, 4, 7, 5, 7, 6, 8, 9 };
        try idx.extend(&quote);
        try idx.extend(&passage);
        try idx.extend(quote[0 .. quote.len - 1]);
        // Engage passage cursor via copyAfter(17) so extend(&commit_seq) will follow() and learn 7->70.
        try std.testing.expect(idx.copyAfter(17, 4, qd.lookup.MIN_SUFFIX) != null);

        const toks_before = idx.toks.items.len;
        const next_before = idx.next.count();
        const prev_before = idx.prev.items.len;
        const passage_before = idx.passage;
        const replaced_before = idx.replaced.count();

        const base_allocs = fa.alloc_index;
        fa.fail_index = base_allocs + fail_idx;
        if (idx.extend(&commit_seq)) |_| {
            // Reached past the last allocation needed by extend(&commit_seq): verify success and stop.
            try std.testing.expectEqual(toks_before + commit_seq.len, idx.toks.items.len);
            try std.testing.expectEqual(@as(usize, 1), idx.replaced.count());
            break;
        } else |err| {
            try std.testing.expectEqual(qd.LookupError.OutOfMemory, err);
            saw_oom = true;
            try std.testing.expectEqual(toks_before, idx.toks.items.len);
            try std.testing.expectEqual(next_before, idx.next.count());
            try std.testing.expectEqual(prev_before, idx.prev.items.len);
            try std.testing.expectEqual(passage_before, idx.passage);
            try std.testing.expectEqual(replaced_before, idx.replaced.count());
        }
    }
    try std.testing.expect(saw_oom);
}

test "quickdraft.lookup: copyAheadTree stays stateless (does not engage passage or cap at MAX_COPY)" {
    var idx = qd.SuffixIndex.init(std.testing.allocator);
    defer idx.deinit();
    var prompt: [50]u32 = undefined;
    for (0..8) |i| prompt[i] = @intCast(100 + i);
    for (0..24) |i| prompt[8 + i] = @intCast(200 + i);
    for (0..7) |i| prompt[32 + i] = @intCast(100 + i);
    try idx.extend(prompt[0..39]);

    var tree: qd.TreeDraft = .{};
    const m = (try idx.copyAheadTree(107, 20, qd.lookup.MIN_SUFFIX, &tree)).?;
    try std.testing.expectEqual(@as(usize, 20), m.draft.len);
    try std.testing.expectEqual(@as(u16, 21), tree.len);
    try std.testing.expect(idx.passage.at == null);
    try std.testing.expectEqual(@as(usize, 0), idx.replaced.count());
}

fn makeTreeTestLadder(plain: f32, copy_ms: [7]f32, draft_ms: [7]f32) qd.RoundLadder {
    var copies: [qd.rounds.MAX_ROWS]f32 = @splat(std.math.inf(f32));
    copies[0] = plain;
    for (copy_ms, 0..) |ms, i| copies[1 + i] = ms;
    var drafts: [qd.rounds.MAX_ROWS]f32 = @splat(std.math.inf(f32));
    drafts[0] = plain + 1.0;
    for (draft_ms, 0..) |ms, i| drafts[1 + i] = ms;
    return .{
        .plain = plain,
        .copies = copies,
        .drafts = drafts,
        .block = 7,
    };
}

test "quickdraft.session (DraftShape.tree): refused by name with copy_stats" {
    const ladder = makeTreeTestLadder(
        6.0,
        .{ 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0 },
        .{ 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0 },
    );
    try std.testing.expectError(
        qd.SessionError.UnsupportedDraftShape,
        qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 16,
            .max_tokens = 64,
            .context_window = 256,
            .raw_block = 8,
            .first_token = 10,
            .ladder = ladder,
            .copy_rule = .copy_stats,
            .draft_shape = .tree,
        }),
    );
}

test "quickdraft.session (DraftShape.tree): single width owner for lookup.gate and .draft, allows k=1..6 copies, stays active" {
    // Build a prompt with a 16-token suffix followed by 5 tokens (`500..504`) so copyAfter returns k=5 (< 7).
    var prompt: [36]u32 = undefined;
    for (0..16) |i| prompt[i] = @intCast(100 + i);
    for (0..5) |i| prompt[16 + i] = @intCast(500 + i);
    for (0..15) |i| prompt[21 + i] = @intCast(100 + i);

    // 1) Expensive width-7 tree (`drafts[7] = 28.0 ms`, where linear RoundAcceptance would choose plain rows==1)
    //    vs fast copy (`copies[5] = 8.0 ms`): with `lookup_ema = 3.0` (so `lookup.gate` sizes `k = ceil(3)+2 = 5 < 7`),
    //    staysPlain must be false, k=5 copy (< tree width 7) must fire (proving floorFor does not block k=1..6),
    //    and on a non-matching anchor `.draft` must return full tree width `cap = 7` (never shrunk or turned plain).
    {
        const ladder = makeTreeTestLadder(
            6.0,
            .{ 6.5, 6.8, 7.2, 7.6, 8.0, 8.5, 9.0 },
            .{ 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0 },
        );
        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = @intCast(prompt.len),
            .max_tokens = 64,
            .context_window = 256,
            .raw_block = 8,
            .first_token = 115, // completes the 16-token suffix 100..115
            .ladder = ladder,
            .copy_rule = .mtp_lookup,
            .draft_shape = .tree,
            .copy_min_suffix = qd.lookup.STRONG_SUFFIX,
            .copy_max_drafts = 7,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer sess.deinit();
        sess.lookup_ema = 3.0; // sizes lookup.gate to k = ceil(3.0) + 2 = 5 (< tree width 7)

        try std.testing.expect(!sess.staysPlain());
        const p1 = try sess.planRound();
        try std.testing.expect(p1 == .copy);
        try std.testing.expectEqual(@as(u32, 5), p1.copy.drafts);
        try std.testing.expectEqual(@as(u32, 16), p1.copy.suffix);

        // Partial accept breaks the copy match (next anchor = 999 has no match -> must return `.draft` cap = 7).
        _ = try sess.commitSpec(&p1, &.{ 500, 501 }, 999, 5, &.{});
        try std.testing.expect(!sess.staysPlain());
        const p2 = try sess.planRound();
        try std.testing.expect(p2 == .draft);
        try std.testing.expectEqual(@as(u32, 7), p2.draft.cap);
        _ = try sess.commitSpec(&p2, &.{ 901, 902, 903 }, 904, 7, &.{});
        try std.testing.expect(sess.mtp_ema > 0.0);
    }

    // 2) Fast width-7 tree (`drafts[7] = 8.0 ms`) vs slow copy (`copies[7] = 26.0 ms`):
    //    warm `mtp_ema` via real high-accept `.draft(7)` commits that land on anchor `115`
    //    (matching the 16-token suffix `100..115` in `prompt`), then assert unconditionally that
    //    `lookup.gate` compares against `ladder.drafts[7]` and rejects the slow copy in favor of `.draft(7)`.
    {
        const ladder = makeTreeTestLadder(
            6.0,
            .{ 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0 },
            .{ 7.0, 7.2, 7.4, 7.6, 7.8, 7.9, 8.0 },
        );
        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = @intCast(prompt.len),
            .max_tokens = 64,
            .context_window = 256,
            .raw_block = 8,
            .first_token = 999,
            .ladder = ladder,
            .copy_rule = .mtp_lookup,
            .draft_shape = .tree,
            .copy_min_suffix = qd.lookup.STRONG_SUFFIX,
            .copy_max_drafts = 7,
            .prompt_tokens = &prompt,
            .defer_prompt_index = false,
        });
        defer sess.deinit();

        // Three high-accept tree rounds ending on anchor 115 with committed suffix 100..114.
        const r0 = try sess.planRound();
        try std.testing.expect(r0 == .draft);
        try std.testing.expectEqual(@as(u32, 7), r0.draft.cap);
        _ = try sess.commitSpec(&r0, &.{ 801, 802, 803, 100, 101, 102 }, 103, 7, &.{});

        const r1 = try sess.planRound();
        try std.testing.expect(r1 == .draft);
        try std.testing.expectEqual(@as(u32, 7), r1.draft.cap);
        _ = try sess.commitSpec(&r1, &.{ 104, 105, 106, 107, 108, 109 }, 110, 7, &.{});

        const r2 = try sess.planRound();
        try std.testing.expect(r2 == .draft);
        try std.testing.expectEqual(@as(u32, 7), r2.draft.cap);
        _ = try sess.commitSpec(&r2, &.{ 111, 112, 113, 114 }, 115, 7, &.{});

        // Anchor 115 matches the 16-token suffix 100..115, yet `copies[7]=26 ms` loses to
        // `drafts[7]=8 ms` at the warmed `mtp_ema`: `planRound` must strictly choose `.draft(7)`.
        try std.testing.expect(sess.lookup.copyAfter(115, 7, qd.lookup.STRONG_SUFFIX) != null);
        const p_fast_tree = try sess.planRound();
        try std.testing.expect(p_fast_tree == .draft);
        try std.testing.expectEqual(@as(u32, 7), p_fast_tree.draft.cap);
    }
}

test "quickdraft.session (DraftShape.tree): cap shrinks with max_tokens and context_window, commitSpec enforces bounds" {
    const ladder = makeTreeTestLadder(
        6.0,
        .{ 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0 },
        .{ 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0 },
    );

    // 1) Shrink via max_tokens: max_tokens=4, streamed=1 -> budget = 4 - 1 - 1 = 2 (< tree width 7).
    {
        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 16,
            .max_tokens = 4,
            .context_window = 256,
            .raw_block = 8,
            .first_token = 10,
            .ladder = ladder,
            .copy_rule = .mtp_lookup,
            .draft_shape = .tree,
            .copy_min_suffix = qd.lookup.STRONG_SUFFIX,
            .copy_max_drafts = 7,
        });
        defer sess.deinit();

        const p = try sess.planRound();
        try std.testing.expect(p == .draft);
        try std.testing.expectEqual(@as(u32, 2), p.draft.cap);

        // Over-limit draft count or accepted tokens refused fail-closed:
        try std.testing.expectError(qd.SessionError.InvalidShape, sess.commitSpec(&p, &.{ 11, 12, 13 }, 14, 3, &.{999}));
        try std.testing.expectError(qd.SessionError.InvalidShape, sess.commitSpec(&p, &.{ 11, 12 }, 13, 3, &.{999}));

        // Valid shrunk round accepted (2 drafts + 1 bonus = 3 tokens -> streamed 1 + 3 == max_tokens 4, .length):
        const sc = try sess.commitSpec(&p, &.{ 11, 12 }, 13, 2, &.{999});
        try std.testing.expectEqual(@as(usize, 3), sc.emitted_len);
        try std.testing.expectEqual(qd.FinishReason.length, sc.finish_reason);
        try std.testing.expectEqual(@as(u32, 4), sess.streamed);
        try std.testing.expect(!sess.isActive());

        // No further token accepted after max_tokens:
        try std.testing.expectError(qd.SessionError.InvalidState, sess.commitSpec(&p, &.{}, 14, 0, &.{999}));
    }

    // 2) Shrink via context_window: prompt_len=97, context_window=100 -> ctx_cap = 100 - 97 - 1 = 2 (< 7).
    {
        var sess = try qd.RoundSession.init(std.testing.allocator, .{
            .prompt_len = 97,
            .max_tokens = 64,
            .context_window = 100,
            .raw_block = 8,
            .first_token = 10,
            .ladder = ladder,
            .copy_rule = .mtp_lookup,
            .draft_shape = .tree,
            .copy_min_suffix = qd.lookup.STRONG_SUFFIX,
            .copy_max_drafts = 7,
        });
        defer sess.deinit();

        const p = try sess.planRound();
        try std.testing.expect(p == .draft);
        try std.testing.expectEqual(@as(u32, 2), p.draft.cap);

        // Any round exceeding context_window refused:
        try std.testing.expectError(qd.SessionError.InvalidShape, sess.commitSpec(&p, &.{ 11, 12, 13 }, 14, 2, &.{999}));

        // Valid shrunk round fills context_window exactly (pos = 97 + 3 = 100 -> .context_limit):
        const sc = try sess.commitSpec(&p, &.{ 11, 12 }, 13, 2, &.{999});
        try std.testing.expectEqual(@as(u32, 100), sess.pos);
        try std.testing.expectEqual(qd.FinishReason.context_limit, sc.finish_reason);
        try std.testing.expect(!sess.isActive());

        // No further commit accepted past context_window:
        try std.testing.expectError(qd.SessionError.InvalidState, sess.commitPlain(14, &.{999}));
    }
}

test "quickdraft.session (DraftShape.chain): matches recorded base 1e9d43978 MTP sequence bit-for-bit" {
    // Recorded on base 1e9d43978 (before DraftShape was added):
    //   p0=copy(7,suf=16) p1=copy(7,suf=24) p2=draft(4) p3=draft(3) p4=plain fin=length
    //   lookup_ema=0x40b1e69b (5.5594) mtp_ema=0x3fb851ec (1.44) streak=false
    var prompt: [46]u32 = undefined;
    for (0..16) |i| prompt[i] = @intCast(100 + i);
    for (0..15) |i| prompt[16 + i] = @intCast(300 + i);
    for (0..15) |i| prompt[31 + i] = @intCast(100 + i);

    var mtp_ladder = makeTreeTestLadder(
        5.5,
        .{ 6.8, 7.6, 8.1, 8.4, 9.1, 9.8, 10.5 },
        .{ 7.0, 8.3, 9.2, 9.9, std.math.inf(f32), std.math.inf(f32), std.math.inf(f32) },
    );
    mtp_ladder.block = 4;

    var sess = try qd.RoundSession.init(std.testing.allocator, .{
        .prompt_len = @intCast(prompt.len),
        .max_tokens = 21,
        .context_window = 256,
        .raw_block = 5,
        .first_token = 115,
        .ladder = mtp_ladder,
        .copy_rule = .mtp_lookup,
        .copy_min_suffix = qd.lookup.STRONG_SUFFIX,
        .copy_max_drafts = 7,
        .prompt_tokens = &prompt,
        .defer_prompt_index = false,
    });
    defer sess.deinit();

    // Round 0: full copy(7, suf=16) accepting 300..306, bonus 307
    const p0 = try sess.planRound();
    try std.testing.expect(p0 == .copy);
    try std.testing.expectEqual(@as(u32, 7), p0.copy.drafts);
    try std.testing.expectEqual(@as(u32, 16), p0.copy.suffix);
    _ = try sess.commitSpec(&p0, &.{ 300, 301, 302, 303, 304, 305, 306 }, 307, 7, &.{});

    // Round 1: streak copy(7, suf=24) partial accept (2 accepted: 308, 309; bonus 900 breaks match)
    const p1 = try sess.planRound();
    try std.testing.expect(p1 == .copy);
    try std.testing.expectEqual(@as(u32, 7), p1.copy.drafts);
    try std.testing.expectEqual(@as(u32, 24), p1.copy.suffix);
    _ = try sess.commitSpec(&p1, &.{ 308, 309 }, 900, 7, &.{});

    // Round 2: miss -> .draft(4), accept 4 (901..904, bonus 905)
    const p2 = try sess.planRound();
    try std.testing.expect(p2 == .draft);
    try std.testing.expectEqual(@as(u32, 4), p2.draft.cap);
    _ = try sess.commitSpec(&p2, &.{ 901, 902, 903, 904 }, 905, 4, &.{});

    // Round 3: miss -> .draft(3) shrunk by remaining budget
    const p3 = try sess.planRound();
    try std.testing.expect(p3 == .draft);
    try std.testing.expectEqual(@as(u32, 3), p3.draft.cap);
    _ = try sess.commitSpec(&p3, &.{ 906, 907 }, 908, 3, &.{});

    // Round 4: remaining budget = 0 -> .plain ending .length
    const p4 = try sess.planRound();
    try std.testing.expect(p4 == .plain);
    const sc4 = try sess.commitPlain(909, &.{});
    try std.testing.expectEqual(qd.FinishReason.length, sc4.finish_reason);

    // Exact IEEE-754 float bit parity against base 1e9d43978:
    try std.testing.expectEqual(@as(u32, 0x40b1e69b), @as(u32, @bitCast(sess.lookup_ema)));
    try std.testing.expectEqual(@as(u32, 0x3fb851ec), @as(u32, @bitCast(sess.mtp_ema)));
    try std.testing.expectEqual(false, sess.lookup_streak);
}
