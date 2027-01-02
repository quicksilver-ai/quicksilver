// SPDX-License-Identifier: Apache-2.0
//! Owner-rule table and shrink-only `ZC-COMPUTED` allowlist seed for `tools/zigcheck/`.
//!
//! Each row family lives in `tools/zigcheck/rows/<family>.zig` alongside its tests.
//! This file only joins the family modules in sorted order (one line per family).

const std = @import("std");
const root = @import("root.zig");
const Row = root.Row;
const Allow = root.Allow;

const Family = struct {
    name: []const u8,
    mod: type,
};

/// Row-family modules, strictly sorted by name (one line per family).
pub const families = [_]Family{
    .{ .name = "a4a", .mod = @import("rows/a4a.zig") },
    .{ .name = "c1", .mod = @import("rows/c1.zig") },
    .{ .name = "cap", .mod = @import("rows/cap.zig") },
    .{ .name = "codec", .mod = @import("rows/codec.zig") },
    .{ .name = "cu", .mod = @import("rows/cu.zig") },
    .{ .name = "env", .mod = @import("rows/env.zig") },
    .{ .name = "ep1", .mod = @import("rows/ep1.zig") },
    .{ .name = "fs", .mod = @import("rows/fs.zig") },
    .{ .name = "fus", .mod = @import("rows/fus.zig") },
    .{ .name = "hv", .mod = @import("rows/hv.zig") },
    .{ .name = "json", .mod = @import("rows/json.zig") },
    .{ .name = "kv", .mod = @import("rows/kv.zig") },
    .{ .name = "lg", .mod = @import("rows/lg.zig") },
    .{ .name = "li", .mod = @import("rows/li.zig") },
    .{ .name = "llm_ref", .mod = @import("rows/llm_ref.zig") },
    .{ .name = "me", .mod = @import("rows/me.zig") },
    .{ .name = "mem", .mod = @import("rows/mem.zig") },
    .{ .name = "mo", .mod = @import("rows/mo.zig") },
    .{ .name = "mp", .mod = @import("rows/mp.zig") },
    .{ .name = "mu", .mod = @import("rows/mu.zig") },
    .{ .name = "oa", .mod = @import("rows/oa.zig") },
    .{ .name = "objc_pool", .mod = @import("rows/objc_pool.zig") },
    .{ .name = "og", .mod = @import("rows/og.zig") },
    .{ .name = "plg", .mod = @import("rows/plg.zig") },
    .{ .name = "ps", .mod = @import("rows/ps.zig") },
    .{ .name = "qa", .mod = @import("rows/qa.zig") },
    .{ .name = "qd", .mod = @import("rows/qd.zig") },
    .{ .name = "qe", .mod = @import("rows/qe.zig") },
    .{ .name = "qp_or", .mod = @import("rows/qp_or.zig") },
    .{ .name = "qpk", .mod = @import("rows/qpk.zig") },
    .{ .name = "qs_enc", .mod = @import("rows/qs_enc.zig") },
    .{ .name = "rep", .mod = @import("rows/rep.zig") },
    .{ .name = "rt", .mod = @import("rows/rt.zig") },
    .{ .name = "stdio", .mod = @import("rows/stdio.zig") },
    .{ .name = "tl", .mod = @import("rows/tl.zig") },
    .{ .name = "tns", .mod = @import("rows/tns.zig") },
    .{ .name = "to", .mod = @import("rows/to.zig") },
    .{ .name = "tp", .mod = @import("rows/tp.zig") },
    .{ .name = "ver", .mod = @import("rows/ver.zig") },
};

/// Re-exported for callers inspecting `FS-N`'s std-path allowlist directly.
pub const ALLOWED_STD_PATHS = @import("rows/fs.zig").ALLOWED_STD_PATHS;

/// Shrink-only allowlist of computed `@field(obj, expr)` sites in the tree, sorted by file path.
/// Every entry is keyed by file and declaration path (never line numbers) with an exact count;
/// reducing or deleting a site fails with `ZC-STALE` until its count is lowered or removed.
pub const computed_allow = [_]Allow{
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/contract.zig", .decl = "OperandSpec" },
        .name = "@hasField",
        .count = 2,
        .reason = "comptime 1-to-1 sync proof between OperandSpec and op_contract.OperandRole minus banned scalar_u64",
        .remover = "none: fusion single-source OperandRole sync proof",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/gen_table.zig", .decl = "moduleGraph" },
        .name = "@field",
        .count = 1,
        .reason = "comptime auto-collection of graph_* declarations in group graphs.zig modules",
        .remover = "none: fusion auto-collected graph table reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/gen_table.zig", .decl = "moduleHasDecl" },
        .name = "@hasDecl",
        .count = 1,
        .reason = "comptime orphan meta_* validation against matching graph_* declaration",
        .remover = "none: fusion auto-collected graph table reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/gen_table.zig", .decl = "moduleMeta" },
        .name = "@field",
        .count = 1,
        .reason = "comptime per-graph meta_* lookup in group graphs.zig modules",
        .remover = "none: fusion auto-collected graph table reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/gen_table.zig", .decl = "moduleMeta" },
        .name = "@hasDecl",
        .count = 1,
        .reason = "comptime per-graph meta_* presence check in group graphs.zig modules",
        .remover = "none: fusion auto-collected graph table reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/params.zig", .decl = "HostParamsType" },
        .name = "@Struct",
        .count = 1,
        .reason = "comptime host Params extern struct synthesis from collected Root scalar operand names",
        .remover = "none: fusion single-source host Params synthesis",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/params.zig", .decl = "deriveRootAbiLayoutWithLimit" },
        .name = "@offsetOf",
        .count = 1,
        .reason = "comptime host Params struct ABI offset derivation over @typeInfo fields",
        .remover = "none: fusion comptime ABI layout derivation",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/root.zig", .decl = "assertModuleZeroDefaults" },
        .name = "@field",
        .count = 1,
        .reason = "comptime module decl reflection for zero-default contract invariant check",
        .remover = "none: fusion zero-default comptime reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/root.zig", .decl = "assertTypeZeroDefaults" },
        .name = "@field",
        .count = 3,
        .reason = "comptime nested decl reflection for zero-default contract invariant check",
        .remover = "none: fusion zero-default comptime reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "" },
        .name = "@field",
        .count = 1,
        .reason = "file-scope comptime proof mapping Root union variants to RootTag",
        .remover = "none: fusion traversal owner comptime reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "visitorHasErrorReturn" },
        .name = "@field",
        .count = 1,
        .reason = "comptime visitor hook return-type inspection in single traversal owner",
        .remover = "none: fusion traversal owner comptime reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "visitorHasErrorReturn" },
        .name = "@hasDecl",
        .count = 1,
        .reason = "comptime visitor hook existence inspection in single traversal owner",
        .remover = "none: fusion traversal owner comptime reflection",
    },
    .{
        .site = .{ .path = "packages/quickgroup-fusion/src/tree.zig", .decl = "walk" },
        .name = "@field",
        .count = 2,
        .reason = "comptime core slot and slot_contract dispatch in single traversal owner",
        .remover = "none: fusion traversal owner comptime reflection",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/c_abi.zig", .decl = "forceExports" },
        .name = "@field",
        .count = 1,
        .reason = "comptime symbol retention over exported_symbols",
        .remover = "ZC2 / c_abi_symbols",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/cabi_error.zig", .decl = "Slot.callStatus" },
        .name = "@field",
        .count = 1,
        .reason = "generic error-set dispatch in shared C-ABI slot",
        .remover = "Class B cabi_error PR",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "applyChipFacts" },
        .name = "@field",
        .count = 1,
        .reason = "comptime field-table copy from catalog entry into DeviceProfile via setField",
        .remover = "none: single-source Provenance catalog copy",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/profile.zig", .decl = "" },
        .name = "@hasField",
        .count = 2,
        .reason = "comptime 1-to-1 sync proof between DeviceProfile scalar fields and Provenance",
        .remover = "none: single-owner DeviceProfile/Provenance sync proof",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/profile.zig", .decl = "DeviceProfile.getField" },
        .name = "@field",
        .count = 1,
        .reason = "single-owner ScalarField getter over Provenance field table",
        .remover = "none: single-owner DeviceProfile presence reflection",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/profile.zig", .decl = "DeviceProfile.getOrigin" },
        .name = "@field",
        .count = 1,
        .reason = "single-owner Provenance origin getter over ScalarField table",
        .remover = "none: single-owner DeviceProfile presence reflection",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/profile.zig", .decl = "DeviceProfile.setField" },
        .name = "@field",
        .count = 2,
        .reason = "single-owner ScalarField writer updating DeviceProfile value and Provenance together",
        .remover = "none: single-owner DeviceProfile presence reflection",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/profile.zig", .decl = "ScalarFieldType" },
        .name = "@FieldType",
        .count = 1,
        .reason = "single-owner ScalarField type lookup on DeviceProfile",
        .remover = "none: single-owner DeviceProfile presence reflection",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/profile.zig", .decl = "testProfile" },
        .name = "@field",
        .count = 2,
        .reason = "test helper mapping init struct fields to setField calls",
        .remover = "none: testProfile builder over Provenance",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/profile.zig", .decl = "testProfile" },
        .name = "@hasField",
        .count = 1,
        .reason = "test helper checking whether an init field belongs to Provenance",
        .remover = "none: testProfile builder over Provenance",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/device_file.zig", .decl = "addFlags" },
        .name = "@field",
        .count = 1,
        .reason = "comptime DECLARE_SCALAR_FLAGS loop writes the overlay field of each flag",
        .remover = "none: single-source flag table",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/device_file.zig", .decl = "otherKey" },
        .name = "@field",
        .count = 2,
        .reason = "compares every field of a written device file with what the command meant (#2362)",
        .remover = "none: a new field must be compared too",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "ProfileOverlay.getField" },
        .name = "@field",
        .count = 1,
        .reason = "single-owner ScalarField getter over the fields of an overlay",
        .remover = "none: single-owner ProfileOverlay field getter",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "mergeFrom" },
        .name = "@field",
        .count = 1,
        .reason = "comptime ScalarField merge over declared overlay fields via setField",
        .remover = "none: single-source Provenance overlay merge",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "parseOverlayYamlWithMode" },
        .name = "@field",
        .count = 1,
        .reason = "comptime ScalarField unset-value normalization at end of YAML parse",
        .remover = "none: single-source Provenance unset normalization",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "projectOverlayElevates" },
        .name = "@field",
        .count = 1,
        .reason = "comptime ScalarField check over Provenance minus name",
        .remover = "none: single-source Provenance elevation check",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "toJson" },
        .name = "@field",
        .count = 3,
        .reason = "comptime provenance/origins JSON serialization",
        .remover = "overrides PR 1 (qsyaml)",
    },
    .{
        .site = .{ .path = "packages/quickengine/src/engine_abi.zig", .decl = "Engine.badSlot" },
        .name = "@field",
        .count = 2,
        .reason = "comptime walk over Engine.required_slots and optional_slots, so that a refusal can name the slot (#2146)",
        .remover = "none: single-source engine slot lists",
    },
    .{
        .site = .{ .path = "packages/quickengine/src/engine_abi.zig", .decl = "missing" },
        .name = "@field",
        .count = 2,
        .reason = "comptime capability bit comparison",
        .remover = "quickengine refactor",
    },
    .{
        .site = .{ .path = "packages/quickengine/src/engine_abi.zig", .decl = "refusal" },
        .name = "@field",
        .count = 2,
        .reason = "comptime capability refusal bit comparison",
        .remover = "quickengine refactor",
    },
    .{
        .site = .{ .path = "packages/quickformats/src/containers/manifest.zig", .decl = "TensorOverride.declared" },
        .name = "@field",
        .count = 2,
        .reason = "reflective 1-to-1 copy from TensorOverride into layout.Declared driven by TENSOR_KEYS",
        .remover = "none: quickformats single-owner manifest key mapping (#710)",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/objc_pool.zig", .decl = "Caller.Bound" },
        .name = "@field",
        .count = 1,
        .reason = "single-owner comptime dispatch lookup in objc_pool.Caller (#906)",
        .remover = "none: objc_pool autorelease-pool call boundary (#906)",
    },
    .{
        .site = .{ .path = "packages/quickformats/src/layout.zig", .decl = "Declared" },
        .name = "@Struct",
        .count = 1,
        .reason = "comptime optional-field Declared synthesis directly from descriptor.Encoding",
        .remover = "none: quickformats single-owner layout synthesis (#710)",
    },
    .{
        .site = .{ .path = "packages/quickformats/src/layout.zig", .decl = "Rule" },
        .name = "@Struct",
        .count = 1,
        .reason = "comptime FieldRule struct synthesis directly from descriptor.Encoding",
        .remover = "none: quickformats single-owner layout synthesis (#710)",
    },
    .{
        .site = .{ .path = "packages/quickformats/src/layout.zig", .decl = "admit" },
        .name = "@field",
        .count = 5,
        .reason = "reflective field-by-field Encoding validation and construction in single layout owner",
        .remover = "none: quickformats single-owner layout admission (#710)",
    },
    .{
        .site = .{ .path = "packages/quickformats/src/layout.zig", .decl = "matchesRuleFixed" },
        .name = "@field",
        .count = 2,
        .reason = "reflective fixed-field verification for Encoding.canDecodeCpu",
        .remover = "none: quickformats single-owner layout verification (#710)",
    },
    .{
        .site = .{ .path = "packages/quickpack/src/manifest_edit.zig", .decl = "fieldPtr" },
        .name = "@field",
        .count = 2,
        .reason = "field-by-field comparison of two manifests, so that a new field cannot be forgotten",
        .remover = "none: single field walk of manifest_edit (#2054)",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .decl = "bind" },
        .name = "@field",
        .count = 1,
        .reason = "comptime dlsym struct field binder",
        .remover = "cuda-rdna track",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "comptimeAssertSameLayout" },
        .name = "@hasField",
        .count = 1,
        .reason = "comptime Zig-vs-C-header ABI layout parity check over @typeInfo fields",
        .remover = "none: translate-c ABI parity check",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "comptimeAssertSameLayout" },
        .name = "@offsetOf",
        .count = 2,
        .reason = "comptime Zig-vs-C-header ABI offset parity check over @typeInfo fields",
        .remover = "none: translate-c ABI parity check",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "comptimeAssertSameLayout" },
        .name = "@FieldType",
        .count = 4,
        .reason = "comptime Zig-vs-C-header ABI field size/align parity check over @typeInfo fields",
        .remover = "none: translate-c ABI parity check",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "" },
        .name = "@field",
        .count = 2,
        .reason = "comptime SLOT_MAP full-forwarding proof in file-scope comptime block (hal.VTable + RawEncoderVTable)",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/plugin_export.zig", .decl = "" },
        .name = "@field",
        .count = 1,
        .reason = "comptime SLOT_MAP full-forwarding proof in file-scope comptime block (QsBackendVTable)",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/public_api_enc_audit_test.zig", .decl = "inspectDecl" },
        .name = "@field",
        .count = 1,
        .reason = "comptime public-API namespace walk recursing into public type decls (#1747 B1)",
        .remover = "none: permanent public-API encoder-hook audit walk",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/public_api_enc_audit_test.zig", .decl = "walkNamespace" },
        .name = "@field",
        .count = 1,
        .reason = "comptime public-API namespace walk inspecting @TypeOf of every public decl (#1747 B1)",
        .remover = "none: permanent public-API encoder-hook audit walk",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "bindDynamicVTableLocked" },
        .name = "@field",
        .count = 3,
        .reason = "comptime SLOT_MAP optional-slot binding from C plugin vtable (hal.VTable + RawEncoderVTable)",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "dynSlotAdapter" },
        .name = "@FieldType",
        .count = 1,
        .reason = "comptime SLOT_MAP C slot type derivation for dynamic trampoline adapter",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "dynSlotAdapter.S.slotFn" },
        .name = "@field",
        .count = 1,
        .reason = "comptime SLOT_MAP C slot lookup binding each hal slot strictly to its paired C slot",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/plugin_export.zig", .decl = "expSlotAdapter" },
        .name = "@FieldType",
        .count = 1,
        .reason = "comptime SLOT_MAP return type derivation for C ABI exporter adapter",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/plugin_export.zig", .decl = "expSlotAdapter" },
        .name = "@field",
        .count = 2,
        .reason = "comptime SLOT_MAP hal/raw-encoder slot lookup binding each C slot strictly to its paired slot",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/plugin_export.zig", .decl = "exportZigVTable" },
        .name = "@field",
        .count = 1,
        .reason = "comptime SLOT_MAP population of exported QsBackendVTable",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "firstSlotDefect" },
        .name = "@field",
        .count = 1,
        .reason = "comptime SLOT_MAP mandatory slot null and B09 acceptCode check",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "HalSlotType" },
        .name = "@FieldType",
        .count = 2,
        .reason = "comptime SLOT_MAP slot type lookup across hal.VTable and RawEncoderVTable",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "isRawEncSlot" },
        .name = "@hasField",
        .count = 1,
        .reason = "comptime SLOT_MAP partition between hal.VTable and RawEncoderVTable",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "makeDynamicRawEncVTable" },
        .name = "@field",
        .count = 1,
        .reason = "comptime SLOT_MAP population of dynamic RawEncoderVTable",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/backend/registry.zig", .decl = "makeDynamicVTable" },
        .name = "@field",
        .count = 1,
        .reason = "comptime SLOT_MAP population of dynamic hal.VTable",
        .remover = "none: backend vtable single-source SLOT_MAP reflection",
    },
    .{
        .site = .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.groupedLinear" },
        .name = "@field",
        .count = 2,
        .reason = "comptime tensor bank field slicing",
        .remover = "native LLM v1",
    },
    .{
        .site = .{ .path = "packages/quickmlx/src/api.zig", .decl = "" },
        .name = "@hasDecl",
        .count = 1,
        .reason = "comptime 1-to-1 ErrFrame facade completeness proof over raw mlx.zig pub decls (#1231)",
        .remover = "none: quickmlx single-owner ErrFrame completeness proof",
    },
    .{
        .site = .{ .path = "packages/quickmlx/src/api.zig", .decl = "" },
        .name = "@field",
        .count = 3,
        .reason = "comptime ErrFrame facade wrapping verification over raw mlx.zig pub decls (#1231)",
        .remover = "none: quickmlx single-owner ErrFrame completeness proof",
    },
    .{
        .site = .{ .path = "packages/quickmlx/src/c_abi.zig", .decl = "" },
        .name = "@field",
        .count = 1,
        .reason = "comptime mlx_* @export loop in file-scope root comptime block (decl \"\" keys root comptime only)",
        .remover = "ZC2 / c_abi_symbols",
    },
    .{
        .site = .{ .path = "packages/quickmlx/src/c_abi.zig", .decl = "" },
        .name = "@export",
        .count = 1,
        .reason = "comptime mlx_* @export loop in file-scope root comptime block (decl \"\" keys root comptime only)",
        .remover = "ZC2 / c_abi_symbols",
    },
    .{
        .site = .{ .path = "packages/quickmlx/src/c_abi.zig", .decl = "cFunctions" },
        .name = "@field",
        .count = 1,
        .reason = "comptime list of the mlx_* function types that a test compares with the mlx-c headers (#2063)",
        .remover = "none: completeness check of the mlx_* export list",
    },
    .{
        .site = .{ .path = "packages/quickmlx/src/compile_trace.zig", .decl = "declared" },
        .name = "@field",
        .count = 2,
        .reason = "comptime lookup of an exported function or its mx.compile recipe by the one C API name (#1351)",
        .remover = "none: one lookup of a function by its C API name",
    },
    .{
        .site = .{ .path = "packages/quickmlx/src/compile_trace.zig", .decl = "declares" },
        .name = "@hasDecl",
        .count = 1,
        .reason = "comptime question whether an exported function has an mx.compile recipe (#1351)",
        .remover = "none: one lookup of a function by its C API name",
    },
    .{
        .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "probeAllModuleContracts" },
        .name = "@field",
        .count = 2,
        .reason = "comptime module decl reflection discovering every pub OpContract for alignment probing",
        .remover = "none: test-only contract-table alignment discovery",
    },
    .{
        .site = .{ .path = "packages/qs_test_support/src/test_operands.zig", .decl = "Case.dimsAllow" },
        .name = "@field",
        .count = 1,
        .reason = "comptime named-dim anti-degeneracy validation over caller anonymous dim struct",
        .remover = "none: test-only named-dim owner reflection",
    },
    .{
        .site = .{ .path = "packages/quicksilver-core/tests.zig", .decl = "test:PG-V2a (#531): validatePluginVTable refuses every mandatory SLOT_MAP slot when NULL per kind" },
        .name = "@field",
        .count = 2,
        .reason = "comptime SLOT_MAP sweep nulling each C vtable slot per kind in validator test",
        .remover = "none: SLOT_MAP per-slot null validation test",
    },
};

const total_row_count: usize = blk: {
    var n: usize = 0;
    for (families) |fam| n += fam.mod.rows.len;
    break :blk n;
};

/// Active Zig source owner rules, joined from `tools/zigcheck/rows/<family>.zig`.
pub const rows: [total_row_count]Row = blk: {
    @setEvalBranchQuota(200_000);
    for (families[1..], 1..) |fam, idx| {
        if (std.mem.order(u8, families[idx - 1].name, fam.name) != .lt) {
            @compileError("tools/zigcheck/table.zig families must be strictly sorted by name: '" ++ families[idx - 1].name ++ "' >= '" ++ fam.name ++ "'");
        }
    }
    var out: [total_row_count]Row = undefined;
    var i: usize = 0;
    for (families) |fam| {
        for (fam.mod.rows) |r| {
            for (out[0..i]) |prev| {
                if (std.mem.eql(u8, prev.id, r.id)) {
                    @compileError("duplicate zigcheck row id: " ++ r.id);
                }
            }
            out[i] = r;
            i += 1;
        }
    }
    break :blk out;
};

test {
    _ = @import("rows/a4a.zig");
    _ = @import("rows/c1.zig");
    _ = @import("rows/cap.zig");
    _ = @import("rows/codec.zig");
    _ = @import("rows/cu.zig");
    _ = @import("rows/env.zig");
    _ = @import("rows/ep1.zig");
    _ = @import("rows/fs.zig");
    _ = @import("rows/fus.zig");
    _ = @import("rows/hv.zig");
    _ = @import("rows/json.zig");
    _ = @import("rows/kv.zig");
    _ = @import("rows/lg.zig");
    _ = @import("rows/li.zig");
    _ = @import("rows/llm_ref.zig");
    _ = @import("rows/me.zig");
    _ = @import("rows/mem.zig");
    _ = @import("rows/mo.zig");
    _ = @import("rows/mp.zig");
    _ = @import("rows/mu.zig");
    _ = @import("rows/oa.zig");
    _ = @import("rows/objc_pool.zig");
    _ = @import("rows/og.zig");
    _ = @import("rows/plg.zig");
    _ = @import("rows/ps.zig");
    _ = @import("rows/qa.zig");
    _ = @import("rows/qd.zig");
    _ = @import("rows/qe.zig");
    _ = @import("rows/qp_or.zig");
    _ = @import("rows/qpk.zig");
    _ = @import("rows/qs_enc.zig");
    _ = @import("rows/rep.zig");
    _ = @import("rows/rt.zig");
    _ = @import("rows/stdio.zig");
    _ = @import("rows/tl.zig");
    _ = @import("rows/tns.zig");
    _ = @import("rows/to.zig");
    _ = @import("rows/tp.zig");
    _ = @import("rows/ver.zig");
}
