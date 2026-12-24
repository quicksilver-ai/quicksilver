// SPDX-License-Identifier: Apache-2.0
//! Module root for `qwen4-fus-parity` so `src/controls.zig` can embed `reference/` within the package root.

test {
    _ = @import("src/harness.zig");
    _ = @import("src/controls.zig");
    _ = @import("src/candidates_pr1b.zig");
    _ = @import("src/candidates_pr2.zig");
    _ = @import("src/candidates_pr3a.zig");
    _ = @import("src/candidates_pr3b.zig");
    _ = @import("reference/turbonax/sign_lut.zig");
    _ = @import("src/tests_parity.zig");
    // MUST remain last so all qwen4-fus-parity tests record their live dispatches before MU-2 verifies them.
    _ = @import("src/mu2_coverage_gate.zig");
}
