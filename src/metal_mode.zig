// SPDX-License-Identifier: Apache-2.0
//! Single-owner bridge between `metal_units.MathMode` and runtime `types.MathMode`.
//!
//! All runtime callers read unit math modes through `runtimeMode`, `toRuntime`, or
//! `fromRuntime` here instead of duplicating enum switches. When `metal_units` adopts
//! the shared `math_mode.MathMode` directly, this file collapses to identity.

const metal_units = @import("metal_units");
const types = @import("types.zig");

/// Convert a `metal_units.MathMode` into the runtime `types.MathMode`.
pub fn toRuntime(m: metal_units.MathMode) types.MathMode {
    return switch (m) {
        .fast => .fast,
        .precise => .precise,
        .relaxed => .relaxed,
        .mlx_safe => .mlx_safe,
    };
}

/// Convert a runtime `types.MathMode` into `metal_units.MathMode`.
pub fn fromRuntime(m: types.MathMode) metal_units.MathMode {
    return switch (m) {
        .fast => .fast,
        .precise => .precise,
        .relaxed => .relaxed,
        .mlx_safe => .mlx_safe,
    };
}

/// Primary (safe/default) runtime `types.MathMode` declared for `id` in `metal_units`.
pub fn runtimeMode(id: metal_units.UnitId) types.MathMode {
    return toRuntime(metal_units.primaryMode(id));
}
