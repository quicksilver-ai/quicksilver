// SPDX-License-Identifier: Apache-2.0
//! Shared test helpers. Built only into test artifacts.

pub const test_operands = @import("test_operands.zig");
pub const gpu_common = @import("gpu_common.zig");
pub const counting_mock = @import("counting_mock.zig");
pub const llm_ref = @import("llm_ref.zig");
pub const rms_reference = @import("rms_reference.zig");
pub const weight_files = @import("weight_files.zig");

test {
    _ = @import("llm_ref_tests.zig");
    _ = test_operands;
    _ = gpu_common;
    _ = counting_mock;
}
