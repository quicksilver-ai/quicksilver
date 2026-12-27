// SPDX-License-Identifier: Apache-2.0
//! Quicksilver precompiled Metal kernel catalog (`quickgroup-catalog`, #1644 PR 12).
//!
//! Exports the single-owner static/generated Metal unit table (`metal_units`),
//! AOT precompiled catalog compiler/miss telemetry (`precompiled_catalog`), and
//! the shared device registration / SHA-hint hook leaf (`aot_hook`).

pub const metal_units = @import("metal_units");
pub const precompiled_catalog = @import("precompiled_catalog.zig");
pub const aot_hook = @import("aot_hook");
