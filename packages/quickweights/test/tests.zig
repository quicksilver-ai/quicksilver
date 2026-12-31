// SPDX-License-Identifier: Apache-2.0
//! Headless CPU tests of the runtime's memory budget and page size together with the weight loader.

test {
    _ = @import("pagesize_slice_b_tests.zig");
    _ = @import("memory_budget_owner_tests.zig");
}
