// SPDX-License-Identifier: Apache-2.0
//! Module root for `qwen4-fus-parity` so `src/controls.zig` can embed `reference/` within the package root.

test {
    _ = @import("src/harness.zig");
    _ = @import("src/controls.zig");
    _ = @import("src/candidates_pr1b.zig");
    _ = @import("src/tests_parity.zig");
}
