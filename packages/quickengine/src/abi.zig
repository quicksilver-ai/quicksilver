// SPDX-License-Identifier: Apache-2.0
//! The module `quickengine_abi`: the parts of quickengine for an engine that brings its own runtime.
//! A program takes this module or `quickengine`, not both: they share their files.

pub const close_contract = @import("close_contract.zig");
pub const engine_abi = @import("engine_abi.zig");
pub const engine_handles = @import("engine_handles.zig");
pub const logits_dump = @import("logits_dump.zig");
pub const model_slot = @import("model_slot.zig");
pub const model_vtable = @import("model_vtable.zig");
pub const options_schema = @import("options_schema.zig");
pub const sampler = @import("sampler.zig");

test {
    _ = close_contract;
    _ = engine_abi;
    _ = engine_handles;
    _ = logits_dump;
    _ = model_slot;
    _ = model_vtable;
    _ = options_schema;
    _ = sampler;
}
