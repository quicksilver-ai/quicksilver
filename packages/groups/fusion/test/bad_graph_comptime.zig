// SPDX-License-Identifier: Apache-2.0
// Negative Zig comptime fixture (Item 8): places an epilogue node in `.act` slot and
// invokes `tree.assertValidGraph`. Compilation MUST fail with a `@compileError` naming
// `parent=`, `child=`, `slot=`, `rule=`, and `reason=`.

const fusion = @import("quickgroup_fusion");

const bad_graph: fusion.tree.Graph = blk: {
    var g = fusion.graphs.graph_linear_rms_scale;
    g.single.gemv.slots.act = &fusion.graphs.node_residual_add;
    break :blk g;
};

comptime {
    _ = fusion.tree.assertValidGraph(bad_graph, .fast_lossless, .metal);
}

export fn _keep() void {}
