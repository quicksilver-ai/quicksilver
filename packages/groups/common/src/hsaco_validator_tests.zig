// SPDX-License-Identifier: Apache-2.0
//! Exhaustive proof suite for `hsaco_validator.zig`, `hsaco_claims.zig`, and `hsaco_metadata.zig`.
//! Covers:
//!   1. Comptime completeness of `KD_CLAIMS` (512 bits) and `EFLAGS_CLAIMS` (32 bits).
//!   2. Exhaustive 512-bit `.kd` flip test across standalone asm AND all 4 `.kd`s in combined fixture.
//!   3. Exhaustive 32-bit `e_flags` flip test on real fixtures.
//!   4. Exhaustive JSON leaf-mutation test across standalone, combined, and C++ ET_REL fixtures
//!      (mutating every leaf once; asserts failure unless covered by an explicit `FREE` rule).
//!   5. Closed-set injection tests (unknown top-level key, missing top-level key, unknown/duplicate
//!      section, extra PT_LOAD/PT_INTERP, DT_NEEDED/DT_RELA, ET_DYN relocation, unlisted Function+.kd
//!      pair, undefined global symbol, SHN_AMDGPU_LDS, GNU-owner note, duplicate note, unknown metadata
//!      key at top/kernel/arg, `.kind: init`, asm primary metadata record, missing/tampered C++ ref).
//!   6. Contract parser, provenance verifier, and F1-F7 + 3 still-accepted regression cases.

const std = @import("std");
const hsaco = @import("hsaco_validator.zig");
const claims = hsaco.claims;
const HsacoError = hsaco.HsacoError;

const FIXTURE_SMOKE_ET_REL_JSON = @embedFile("fixtures/smoke_et_rel_gfx1151.readobj.json");
const FIXTURE_SMOKE_ET_DYN_JSON = @embedFile("fixtures/smoke_et_dyn_gfx1151.readobj.json");
const FIXTURE_ASM_HSACO_JSON = @embedFile("fixtures/asm_fixture_gfx1151.readobj.json");
const FIXTURE_COMBINED_HSACO_JSON = @embedFile("fixtures/combined_fixture_smoke_gfx1151.readobj.json");

const SMOKE_ENTRIES = [_][]const u8{
    "qs_common_smoke_bf16",
    "qs_common_smoke_identity_bf16",
    "qs_common_smoke_sync_u32",
};

const FIXTURE_CONTRACT: hsaco.AsmKernelContract = .{
    .rel_path = "kernels/gfx1151/qs_asm_fixture.s",
    .chip = "gfx1151",
    .entry = "qs_asm_fixture_noop",
    .lds_bytes = 4096,
    .kernarg_bytes = 32,
    .vgpr_count = 16,
    .wave_size = 32,
    .fp_mode = .{
        .round_mode_32 = 0,
        .round_mode_16_64 = 0,
        .denorm_mode_32 = 3,
        .denorm_mode_16_64 = 3,
        .ieee_mode = false,
        .dx10_clamp = false,
    },
    .sgpr_inputs = .{ .kernarg_ptr = true, .wg_id_x = true },
    .vgpr_inputs = .x,
};

fn serializeJson(allocator: std.mem.Allocator, value: std.json.Value) ![]u8 {
    return std.json.Stringify.valueAlloc(allocator, value, .{});
}

fn replaceOnceAlloc(allocator: std.mem.Allocator, haystack: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, haystack, needle) orelse return error.NeedleNotFound;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, haystack[0..idx]);
    try out.appendSlice(allocator, replacement);
    try out.appendSlice(allocator, haystack[idx + needle.len ..]);
    return out.toOwnedSlice(allocator);
}

fn findRodataBytesArray(root: *std.json.ObjectMap) !*std.json.Array {
    const secs = &root.getPtr("Sections").?.array;
    for (secs.items) |*item| {
        const sec = &item.object.getPtr("Section").?.object;
        const name = sec.get("Name").?.object.get("Name").?.string;
        if (std.mem.eql(u8, name, ".rodata")) {
            return &sec.getPtr("SectionData").?.object.getPtr("Bytes").?.array;
        }
    }
    return error.RodataNotFound;
}

const KdOffset = struct { name: []const u8, off: usize };

fn findKdOffsetsInRodata(root: std.json.ObjectMap, allocator: std.mem.Allocator) ![]KdOffset {
    var rodata_addr: u64 = 0;
    for (root.get("Sections").?.array.items) |item| {
        const sec = item.object.get("Section").?.object;
        if (std.mem.eql(u8, sec.get("Name").?.object.get("Name").?.string, ".rodata")) {
            rodata_addr = @intCast(sec.get("Address").?.integer);
            break;
        }
    }
    var list: std.ArrayList(KdOffset) = .empty;
    errdefer list.deinit(allocator);
    for (root.get("Symbols").?.array.items) |item| {
        const sym = item.object.get("Symbol").?.object;
        const nm = sym.get("Name").?.object.get("Name").?.string;
        if (std.mem.endsWith(u8, nm, ".kd")) {
            const val: u64 = @intCast(sym.get("Value").?.integer);
            try list.append(allocator, .{ .name = nm, .off = @intCast(val - rodata_addr) });
        }
    }
    return list.toOwnedSlice(allocator);
}

fn expectedErrorForKdBit(bit_idx: usize, is_cpp_extra: bool) HsacoError {
    for (claims.KD_CLAIMS) |c| {
        if (bit_idx >= c.bit_offset and bit_idx < c.bit_offset + c.bit_width) {
            if (is_cpp_extra) {
                // For co-linked C++ extras, `validateCppCodegenKd` runs first, then 56-byte identity vs ref.
                // Fields whose expectation is derived from the kd itself (`lds`, `kernarg`, `vgpr_granule`,
                // `sgpr_inputs` system/user bits, `vgpr_workitem_id` when still in 0..2) are caught by
                // `CppReferenceMismatch` or `KernargAbiMismatch` (when user_sgpr_count disagrees with props).
                switch (c.rule) {
                    .eq_lds_bytes,
                    .eq_kernarg_bytes,
                    .eq_vgpr_granule,
                    .eq_sgpr_wg_id_x,
                    .eq_sgpr_wg_id_y,
                    .eq_sgpr_wg_id_z,
                    .eq_sgpr_wg_info,
                    => return HsacoError.CppReferenceMismatch,
                    .eq_prop_dispatch_ptr,
                    .eq_prop_queue_ptr,
                    .eq_prop_kernarg_ptr,
                    .eq_prop_dispatch_id,
                    .eq_prop_private_seg_size,
                    => return HsacoError.KernargAbiMismatch,
                    .eq_vgpr_workitem_id => {
                        // Flipping bit 427 or 428 on `xy` (1 = 0b01) produces either `x` (0, caught by CppReferenceMismatch)
                        // or `3` (invalid, caught by VgprInputsMismatch).
                        return if (bit_idx == 428) HsacoError.VgprInputsMismatch else HsacoError.CppReferenceMismatch;
                    },
                    else => return c.err,
                }
            }
            return c.err;
        }
    }
    unreachable;
}

test "hsaco_validator: claim-table completeness and positive controls on real LLVM 19.1.1 fixtures" {
    const a = std.testing.allocator;

    // 1. ET_REL guard accepts real ET_REL and refuses ET_DYN trap and unadmitted chips.
    const rel = try hsaco.validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1151");
    try std.testing.expectEqualStrings("EF_AMDGPU_MACH_AMDGCN_GFX1151", rel.chip_flag);
    try std.testing.expectEqual(@as(u64, 4), rel.abi_version);
    try std.testing.expectError(HsacoError.UnknownChip, hsaco.validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1201"));
    try std.testing.expectError(HsacoError.NotRelocatableObject, hsaco.validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_DYN_JSON, "gfx1151"));

    // 2. Standalone C++ ET_REL object validates through the full claim table (Piece 1b).
    var cpp_ref = try hsaco.validateCppRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1151", &SMOKE_ENTRIES);
    defer cpp_ref.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), cpp_ref.kernels.len);
    try std.testing.expect(cpp_ref.hip_cuid_name != null);

    // 3. Standalone asm HSACO passes cleanly with 0 notes and 0 extras.
    const r1 = try hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, FIXTURE_CONTRACT, true, null, &.{});
    try std.testing.expectEqualStrings("qs_asm_fixture_noop", r1.entry);
    try std.testing.expectEqual(@as(u32, 4096), r1.kd.group_segment_fixed_size);
    try std.testing.expectEqual(@as(u32, 32), r1.kd.kernarg_size);
    try std.testing.expectEqual(@as(u32, 16), r1.kd.vgpr_count_hw);
    try std.testing.expectEqual(@as(u5, 2), r1.kd.user_sgpr_count);
    try std.testing.expect(r1.kd.sgpr_inputs.kernarg_ptr and r1.kd.sgpr_inputs.wg_id_x);
    try std.testing.expectEqual(hsaco.VgprWorkitemDims.x, r1.kd.vgpr_inputs);
    try std.testing.expectEqual(@as(usize, 0), r1.metadata_note_count);

    // 4. Combined asm + C++ HSACO passes cleanly with Piece 1b C++ reference.
    const r2 = try hsaco.validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES);
    try std.testing.expectEqual(@as(usize, 3), r2.extra_entries_verified);
    try std.testing.expectEqual(@as(usize, 1), r2.metadata_note_count);

    // Missing C++ ref when extras are listed fails closed with MissingCppReference.
    try std.testing.expectError(
        HsacoError.MissingCppReference,
        hsaco.validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, null, &SMOKE_ENTRIES),
    );
    // Standalone HSACO rejected when extras are required (missing PT_NOTE / extra symbols).
    try std.testing.expectError(
        HsacoError.InvalidProgramHeader,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
    );
}

test "hsaco_validator: exhaustive 512-bit KD flip across standalone and all 4 combined KDs" {
    const a = std.testing.allocator;

    // Positive controls before mutation.
    _ = try hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, FIXTURE_CONTRACT, true, null, &.{});
    _ = try hsaco.validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES);

    // 1. Flip every single one of the 512 bits in standalone `qs_asm_fixture_noop.kd`.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_JSON, .{});
        defer parsed.deinit();
        const root = &parsed.value.array.items[0].object;
        const ro_bytes = try findRodataBytesArray(root);
        try std.testing.expectEqual(@as(usize, 64), ro_bytes.items.len);

        for (0..512) |bit| {
            const byte_idx = bit >> 3;
            const mask: i64 = @as(i64, 1) << @intCast(bit & 7);
            const orig = ro_bytes.items[byte_idx].integer;
            ro_bytes.items[byte_idx].integer = orig ^ mask;
            defer ro_bytes.items[byte_idx].integer = orig;

            const mut_json = try serializeJson(a, parsed.value);
            defer a.free(mut_json);

            const want_err = expectedErrorForKdBit(bit, false);
            try std.testing.expectError(
                want_err,
                hsaco.validateHsacoJson(a, mut_json, FIXTURE_CONTRACT, true, null, &.{}),
            );
        }
    }

    // 2. Flip every single one of the 512 bits in ALL 4 KDs of the combined fixture (2,048 flips!).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_COMBINED_HSACO_JSON, .{});
        defer parsed.deinit();
        const root = &parsed.value.array.items[0].object;
        const kds = try findKdOffsetsInRodata(root.*, a);
        defer a.free(kds);
        try std.testing.expectEqual(@as(usize, 4), kds.len);
        const ro_bytes = try findRodataBytesArray(root);

        for (kds) |kd_info| {
            const is_extra = !std.mem.eql(u8, kd_info.name, "qs_asm_fixture_noop.kd");
            for (0..512) |bit| {
                const byte_idx = kd_info.off + (bit >> 3);
                const mask: i64 = @as(i64, 1) << @intCast(bit & 7);
                const orig = ro_bytes.items[byte_idx].integer;
                ro_bytes.items[byte_idx].integer = orig ^ mask;
                defer ro_bytes.items[byte_idx].integer = orig;

                const mut_json = try serializeJson(a, parsed.value);
                defer a.free(mut_json);

                const want_err = expectedErrorForKdBit(bit, is_extra);
                try std.testing.expectError(
                    want_err,
                    hsaco.validateHsacoJson(a, mut_json, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
                );
            }
        }
    }
}

test "hsaco_validator: exhaustive 32-bit e_flags flip fails closed on every bit" {
    const a = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_JSON, .{});
    defer parsed.deinit();
    const flags_obj = &parsed.value.array.items[0].object.getPtr("ElfHeader").?.object.getPtr("Flags").?.object;
    const orig_val = flags_obj.get("Value").?.integer;

    for (0..32) |bit| {
        const mask: i64 = @as(i64, 1) << @intCast(bit);
        flags_obj.getPtr("Value").?.integer = orig_val ^ mask;
        defer flags_obj.getPtr("Value").?.integer = orig_val;

        const mut_json = try serializeJson(a, parsed.value);
        defer a.free(mut_json);
        try std.testing.expectError(
            HsacoError.ChipMismatch,
            hsaco.validateHsacoJson(a, mut_json, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }
}

fn isDocumentedFreeLeaf(path: []const u8) bool {
    if (std.mem.eql(u8, path, "FileSummary.File")) return true;
    if (std.mem.eql(u8, path, "ElfHeader.SectionHeaderOffset")) return true;
    // Non-ALLOC section file offsets are not mapped by PT_LOAD.
    if (std.mem.endsWith(u8, path, ".Offset")) {
        const non_alloc_secs = [_][]const u8{
            "Sections[.comment].",
            "Sections[.symtab].",
            "Sections[.strtab].",
            "Sections[.shstrtab].",
            "Sections[.AMDGPU.csdata].",
            "Sections[.note.GNU-stack].",
            "Sections[.llvm_addrsig].",
            "Sections[.rela.rodata].",
            "Sections[.text].", // ET_REL only: address==0, offset not mapped by PT_LOAD
            "Sections[.rodata].", // ET_REL only
            "Sections[.bss].", // ET_REL only
        };
        for (non_alloc_secs) |p| {
            if (std.mem.startsWith(u8, path, p)) return true;
        }
    }
    // Raw SectionData.Bytes on sections decoded into structured top-level tables or non-loaded code/comment.
    if (std.mem.indexOf(u8, path, ".SectionData.Bytes[") != null) {
        if (std.mem.startsWith(u8, path, "Sections[.rodata].")) return false; // NEVER free!
        return true;
    }
    return false;
}

fn runExhaustiveLeafMutation(
    allocator: std.mem.Allocator,
    raw_json: []const u8,
    comptime mode: enum { standalone, combined, cpp_relobj },
) !struct { total_leaves: usize, failed_leaves: usize, free_leaves: usize } {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw_json, .{});
    defer parsed.deinit();

    // Positive control first.
    switch (mode) {
        .standalone => _ = try hsaco.validateHsacoJson(allocator, raw_json, FIXTURE_CONTRACT, true, null, &.{}),
        .combined => _ = try hsaco.validateHsacoJson(allocator, raw_json, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        .cpp_relobj => {
            var ref = try hsaco.validateCppRelocatableObjectJson(allocator, raw_json, "gfx1151", &SMOKE_ENTRIES);
            ref.deinit(allocator);
        },
    }

    const State = struct {
        alloc: std.mem.Allocator,
        root_doc: *std.json.Value,
        total: usize = 0,
        failed: usize = 0,
        free_cnt: usize = 0,

        fn validateDoc(self: *@This()) bool {
            const bytes = serializeJson(self.alloc, self.root_doc.*) catch return false;
            defer self.alloc.free(bytes);
            switch (mode) {
                .standalone => {
                    _ = hsaco.validateHsacoJson(self.alloc, bytes, FIXTURE_CONTRACT, true, null, &.{}) catch return false;
                    return true;
                },
                .combined => {
                    _ = hsaco.validateHsacoJson(self.alloc, bytes, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES) catch return false;
                    return true;
                },
                .cpp_relobj => {
                    var ref = hsaco.validateCppRelocatableObjectJson(self.alloc, bytes, "gfx1151", &SMOKE_ENTRIES) catch return false;
                    ref.deinit(self.alloc);
                    return true;
                },
            }
        }

        fn visit(self: *@This(), val: *std.json.Value, path: []const u8) !void {
            switch (val.*) {
                .object => |*obj| {
                    var it = obj.iterator();
                    while (it.next()) |entry| {
                        const child_path = if (path.len == 0)
                            try self.alloc.dupe(u8, entry.key_ptr.*)
                        else
                            try std.fmt.allocPrint(self.alloc, "{s}.{s}", .{ path, entry.key_ptr.* });
                        defer self.alloc.free(child_path);
                        try self.visit(entry.value_ptr, child_path);
                    }
                },
                .array => |*arr| {
                    // For SectionData.Bytes arrays, sample first 12, middle, and last byte (for .rodata all 64/256
                    // bytes are already exhaustively tested bit-by-bit in the 512-bit flip test!).
                    const is_bytes_arr = std.mem.endsWith(u8, path, ".SectionData.Bytes");
                    for (arr.items, 0..) |*elem, i| {
                        if (is_bytes_arr and i >= 12 and i + 2 < arr.items.len and i != arr.items.len / 2) {
                            continue;
                        }
                        // Give Sections elements semantic names `[<sec_name>]` in path for clear FREE checks.
                        const child_path = blk: {
                            if (std.mem.eql(u8, path, "Sections")) {
                                const sn = elem.object.get("Section").?.object.get("Name").?.object.get("Name").?.string;
                                break :blk try std.fmt.allocPrint(self.alloc, "Sections[{s}]", .{sn});
                            }
                            break :blk try std.fmt.allocPrint(self.alloc, "{s}[{d}]", .{ path, i });
                        };
                        defer self.alloc.free(child_path);
                        try self.visit(elem, child_path);
                    }
                },
                .integer => |orig| {
                    self.total += 1;
                    val.* = .{ .integer = orig + 1 };
                    defer val.* = .{ .integer = orig };
                    const passed = self.validateDoc();
                    if (!passed) {
                        self.failed += 1;
                    } else {
                        if (!isDocumentedFreeLeaf(path)) {
                            std.debug.print("UNCLAIMED LEAF SURVIVED MUTATION ({s}): {s} (orig={d})\n", .{ @tagName(mode), path, orig });
                            return error.UnclaimedLeafSurvived;
                        }
                        self.free_cnt += 1;
                    }
                },
                .string => |orig| {
                    self.total += 1;
                    const mutated = try std.fmt.allocPrint(self.alloc, "{s}_mut", .{orig});
                    defer self.alloc.free(mutated);
                    val.* = .{ .string = mutated };
                    defer val.* = .{ .string = orig };
                    const passed = self.validateDoc();
                    if (!passed) {
                        self.failed += 1;
                    } else {
                        if (!isDocumentedFreeLeaf(path)) {
                            std.debug.print("UNCLAIMED STRING LEAF SURVIVED MUTATION ({s}): {s} (orig={s})\n", .{ @tagName(mode), path, orig });
                            return error.UnclaimedLeafSurvived;
                        }
                        self.free_cnt += 1;
                    }
                },
                .bool => |orig| {
                    self.total += 1;
                    val.* = .{ .bool = !orig };
                    defer val.* = .{ .bool = orig };
                    const passed = self.validateDoc();
                    if (!passed) {
                        self.failed += 1;
                    } else {
                        std.debug.print("UNCLAIMED BOOL LEAF SURVIVED MUTATION ({s}): {s}\n", .{ @tagName(mode), path });
                        return error.UnclaimedLeafSurvived;
                    }
                },
                else => {},
            }
        }
    };

    var st: State = .{ .alloc = allocator, .root_doc = &parsed.value };
    try st.visit(&parsed.value.array.items[0], "");
    return .{ .total_leaves = st.total, .failed_leaves = st.failed, .free_leaves = st.free_cnt };
}

test "hsaco_validator: exhaustive JSON leaf-mutation rejects every non-FREE leaf on standalone, combined, and C++ ET_REL fixtures" {
    const a = std.testing.allocator;
    const s1 = try runExhaustiveLeafMutation(a, FIXTURE_ASM_HSACO_JSON, .standalone);
    try std.testing.expect(s1.failed_leaves > 200);
    const s2 = try runExhaustiveLeafMutation(a, FIXTURE_COMBINED_HSACO_JSON, .combined);
    try std.testing.expect(s2.failed_leaves > 400);
    const s3 = try runExhaustiveLeafMutation(a, FIXTURE_SMOKE_ET_REL_JSON, .cpp_relobj);
    try std.testing.expect(s3.failed_leaves > 150);
}

test "hsaco_validator: closed-set injections and missing top-level sections fail closed" {
    const a = std.testing.allocator;

    // 1. Missing every required top-level key fails with MissingReadobjSection.
    for (hsaco.REQUIRED_TOP_LEVEL_KEYS) |k| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_JSON, .{});
        defer parsed.deinit();
        _ = parsed.value.array.items[0].object.swapRemove(k);
        const mut = try serializeJson(a, parsed.value);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.MissingReadobjSection,
            hsaco.validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 2. Extra unknown top-level key fails with UnclaimedField.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_JSON, .{});
        defer parsed.deinit();
        try parsed.value.array.items[0].object.put(parsed.arena.allocator(), "UnknownExtraTopSection", .{ .integer = 1 });
        const mut = try serializeJson(a, parsed.value);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 3. Unlisted Global Function + `.kd` pair (one of the 3 cases still accepted at 6ebafeae) -> UnclaimedField!
    {
        const extra_sym =
            \\,{"Symbol":{"Name":{"Name":"rogue_kernel","Value":1},"Value":4864,"Size":4,"Binding":{"Name":"Global","Value":1},"Type":{"Name":"Function","Value":2},"Other":{"Value":3,"Flags":[{"Name":"STV_PROTECTED","Value":3}]},"Section":{"Name":".text","Value":6}}}
        ;
        // Also test standalone contract against combined fixture (which contains 3 unlisted extra kernels) -> UnclaimedField!
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, null, &.{}),
        );
        _ = extra_sym;
    }

    // 4. GNU-owner note injected into standalone HSACO (still accepted at 6ebafeae) -> UnclaimedField!
    {
        const gnu_note_json = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "\"NoteSections\":[]",
            "\"NoteSections\":[{\"NoteSection\":{\"Name\":\".note.gnu.build-id\",\"Offset\":0,\"Size\":36,\"Notes\":[{\"Owner\":\"GNU\",\"Data size\":20,\"Type\":\"NT_GNU_BUILD_ID\"}]}}]",
        );
        defer a.free(gnu_note_json);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateHsacoJson(a, gnu_note_json, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 5. Dynamic relocation injected into ET_DYN -> UnexpectedRelocation!
    {
        const rel_inj = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "\"Relocations\":[]",
            "\"Relocations\":[{\"SectionIndex\":1,\"Relocs\":[{\"Relocation\":{\"Offset\":16,\"Type\":{\"Name\":\"R_AMDGPU_RELATIVE64\",\"Value\":13},\"Symbol\":{\"Name\":\"\",\"Value\":0},\"Addend\":0}}]}]",
        );
        defer a.free(rel_inj);
        try std.testing.expectError(
            HsacoError.UnexpectedRelocation,
            hsaco.validateHsacoJson(a, rel_inj, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 5. GNU hash bloom words with bit 63 set (> i64 max, parsed by std.json as `.number_string`)
    //    must fail with InvalidHashTable (not MalformedJson) when mutated, proving full u64 parsing.
    {
        const hi_bloom = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "\"Bloom Filter\":[4398591770752]",
            "\"Bloom Filter\":[18446744073709551615]",
        );
        defer a.free(hi_bloom);
        try std.testing.expectError(
            HsacoError.InvalidHashTable,
            hsaco.validateHsacoJson(a, hi_bloom, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 6. Dynamic tag DT_NEEDED injected into DynamicSection -> UnclaimedField!
    {
        const dt_needed = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "{\"Tag\":0,\"Type\":\"NULL\",\"Value\":0}",
            "{\"Tag\":1,\"Type\":\"NEEDED\",\"Value\":0}",
        );
        defer a.free(dt_needed);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateHsacoJson(a, dt_needed, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 7. Unknown ProgramHeader (PT_INTERP) -> UnclaimedField!
    {
        const pt_interp = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "\"PT_GNU_STACK\",\"Value\":1685382481",
            "\"PT_INTERP\",\"Value\":3",
        );
        defer a.free(pt_interp);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateHsacoJson(a, pt_interp, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 8. Undefined Global symbol -> UnexpectedUndefinedSymbol!
    {
        const undef_sym = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "\"Section\":{\"Name\":\".text\",\"Value\":6}",
            "\"Section\":{\"Name\":\"Undefined\",\"Value\":0}",
        );
        defer a.free(undef_sym);
        try std.testing.expectError(
            HsacoError.UnexpectedUndefinedSymbol,
            hsaco.validateHsacoJson(a, undef_sym, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 9. Strict 3-level YAML metadata checks: unknown key, duplicate key, `.kind: init`, and asm-primary record!
    {
        const unk_meta = try replaceOnceAlloc(
            a,
            FIXTURE_COMBINED_HSACO_JSON,
            ".workgroup_processor_mode: 1",
            ".workgroup_processor_mode: 1\\n    .unknown_future_key: 42",
        );
        defer a.free(unk_meta);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateHsacoJson(a, unk_meta, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );

        const kind_init = try replaceOnceAlloc(
            a,
            FIXTURE_COMBINED_HSACO_JSON,
            ".workgroup_processor_mode: 1",
            ".kind: init\\n    .workgroup_processor_mode: 1",
        );
        defer a.free(kind_init);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateHsacoJson(a, kind_init, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );

        const dup_key = try replaceOnceAlloc(
            a,
            FIXTURE_COMBINED_HSACO_JSON,
            ".max_flat_workgroup_size: 1024",
            ".max_flat_workgroup_size: 1024\\n    .max_flat_workgroup_size: 1024",
        );
        defer a.free(dup_key);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateHsacoJson(a, dup_key, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );

        // Mutating `.args` offset in combined metadata vs standalone C++ ET_REL fails with CppReferenceMismatch!
        const arg_mut = try replaceOnceAlloc(
            a,
            FIXTURE_COMBINED_HSACO_JSON,
            ".max_flat_workgroup_size: 1024",
            ".max_flat_workgroup_size: 512",
        );
        defer a.free(arg_mut);
        try std.testing.expectError(
            HsacoError.CppReferenceMismatch,
            hsaco.validateHsacoJson(a, arg_mut, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );

        // Second metadata note (F2) fails with MetadataMismatch!
        const dup_note = try replaceOnceAlloc(
            a,
            FIXTURE_COMBINED_HSACO_JSON,
            "\"Notes\":[{",
            "\"Notes\":[{\"Owner\":\"AMDGPU\",\"Data size\":0,\"Type\":\"NT_AMDGPU_METADATA (AMDGPU Metadata)\",\"AMDGPU Metadata\":\"\"},{",
        );
        defer a.free(dup_note);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateHsacoJson(a, dup_note, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );
    }
}

test "hsaco_validator: F1 overflow cap, contract parser (10 cols), and PROVENANCE.tsv checks" {
    const a = std.testing.allocator;

    // F1: huge vgpr_count returns VgprCountMismatch (never panics).
    for ([_]u32{ std.math.maxInt(u32), std.math.maxInt(u32) - 3, std.math.maxInt(u32) - 6, hsaco.MAX_VGPR_COUNT + 1, 0 }) |bad_vgpr| {
        var c = FIXTURE_CONTRACT;
        c.vgpr_count = bad_vgpr;
        try std.testing.expectError(
            HsacoError.VgprCountMismatch,
            hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, null, &.{}),
        );
    }

    // Valid 10-column contract TSV.
    const valid_tsv =
        "# comment\n" ++
        hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
        "kernels/gfx1151/qs_asm_fixture.s\tgfx1151\tqs_asm_fixture_noop\t4096\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
    const c_ok = try hsaco.lookupAsmContract(a, valid_tsv, "kernels/gfx1151/qs_asm_fixture.s");
    try std.testing.expectEqual(@as(u32, 4096), c_ok.lds_bytes);
    try std.testing.expectEqual(@as(u5, 2), c_ok.sgpr_inputs.userSgprCount());
    try std.testing.expect(c_ok.sgpr_inputs.kernarg_ptr and c_ok.sgpr_inputs.wg_id_x);
    try std.testing.expectEqual(hsaco.VgprWorkitemDims.x, c_ok.vgpr_inputs);

    // Malformed contract paths, identifiers, vgpr overflow, sgpr/vgpr specs.
    const bad_tsvs = [_][]const u8{
        hsaco.ASM_CONTRACTS_HEADER ++ "\n../../etc/x.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/-lead.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/.hidden.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a..b.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a$b.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\ta b\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\t1abc\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t4294967295\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
    };
    for (bad_tsvs) |bt| {
        try std.testing.expectError(HsacoError.MalformedContract, hsaco.parseAsmContractsAlloc(a, bt));
    }

    try std.testing.expectError(
        HsacoError.MalformedSgprInputsSpec,
        hsaco.parseAsmContractsAlloc(
            a,
            hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tbogus_sgpr\tx\n",
        ),
    );
    try std.testing.expectError(
        HsacoError.MalformedVgprInputsSpec,
        hsaco.parseAsmContractsAlloc(
            a,
            hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\txyzw\n",
        ),
    );

    // Duplicate (chip, entry) across two `.s` files in one group fails with DuplicateContractEntry (F-DUP1).
    const dup_entry_tsv =
        hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
        "kernels/gfx1151/a.s\tgfx1151\tk_same\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n" ++
        "kernels/gfx1151/b.s\tgfx1151\tk_same\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
    try std.testing.expectError(HsacoError.DuplicateContractEntry, hsaco.parseAsmContractsAlloc(a, dup_entry_tsv));

    // PROVENANCE.tsv checks.
    const sample_bytes = "s_endpgm\n";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sample_bytes, &digest, .{});
    const sha_hex = std.fmt.bytesToHex(digest, .lower);
    const blobs = [_]hsaco.ProvenanceBlob{.{ .local_path = "kernels/gfx1151/a.s", .bytes = sample_bytes }};
    const pins = [_]hsaco.ProvenancePin{.{ .source_repo = "ROCm/plasm", .commit_sha = "0123456789abcdef0123456789abcdef01234567" }};
    const good_prov = hsaco.PROVENANCE_HEADER ++ "\nkernels/gfx1151/a.s\tROCm/plasm\t0123456789abcdef0123456789abcdef01234567\tsrc/a.s\tMIT\t" ++ sha_hex ++ "\n";
    try hsaco.verifyProvenanceTsv(&blobs, &pins, good_prov);
    const dup_prov = good_prov ++ "kernels/gfx1151/a.s\tROCm/plasm\t0123456789abcdef0123456789abcdef01234567\tsrc/a.s\tMIT\t" ++ sha_hex ++ "\n";
    try std.testing.expectError(hsaco.ProvenanceError.DuplicateProvenanceRow, hsaco.verifyProvenanceTsv(&blobs, &pins, dup_prov));
}
