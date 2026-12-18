// SPDX-License-Identifier: Apache-2.0
//! Module root for `qwen4-fus-bench` so `src/controls.zig` can embed `reference/` within the package root.

test {
    _ = @import("src/tests_bench.zig");
}
