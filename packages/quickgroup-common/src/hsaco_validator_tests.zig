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
const qsyaml = @import("qsyaml");
const hsaco = @import("hsaco_validator.zig");
const claims = hsaco.claims;
const HsacoError = hsaco.HsacoError;

const FIXTURE_SMOKE_ET_REL_JSON = @embedFile("fixtures/smoke_et_rel_gfx1151.readobj.json");
const FIXTURE_SMOKE_ET_DYN_JSON = @embedFile("fixtures/smoke_et_dyn_gfx1151.readobj.json");
const FIXTURE_ASM_HSACO_JSON = @embedFile("fixtures/asm_fixture_gfx1151.readobj.json");
const FIXTURE_COMBINED_HSACO_JSON = @embedFile("fixtures/combined_fixture_smoke_gfx1151.readobj.json");
const FIXTURE_SMOKE_ET_REL_GFX1201_JSON = @embedFile("fixtures/smoke_et_rel_gfx1201.readobj.json");
const FIXTURE_ASM_HSACO_GFX1201_JSON = @embedFile("fixtures/asm_fixture_gfx1201.readobj.json");
const FIXTURE_COMBINED_HSACO_GFX1201_JSON = @embedFile("fixtures/combined_fixture_smoke_gfx1201.readobj.json");
const FIXTURE_SMOKE_ET_REL_GFX942_JSON = @embedFile("fixtures/smoke_et_rel_gfx942.readobj.json");
const FIXTURE_ASM_HSACO_GFX942_JSON = @embedFile("fixtures/asm_fixture_gfx942.readobj.json");
const FIXTURE_COMBINED_HSACO_GFX942_JSON = @embedFile("fixtures/combined_fixture_smoke_gfx942.readobj.json");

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
    try std.testing.expectError(HsacoError.ChipMismatch, hsaco.validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1201"));
    try std.testing.expectError(HsacoError.UnknownChip, hsaco.validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1250"));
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

fn runExhaustiveLeafMutation(
    allocator: std.mem.Allocator,
    raw_json: []const u8,
    comptime mode: enum { standalone, combined, cpp_relobj },
) !struct { total_leaves: usize, failed_leaves: usize, free_leaves: usize } {
    var parsed = try qsyaml.json.parseFromSlice(std.json.Value, allocator, raw_json, .{});
    defer parsed.deinit();

    const is_relobj = (mode == .cpp_relobj);
    var cpp_ref_opt: ?hsaco.CppReferenceReport = if (mode == .combined)
        try hsaco.validateCppRelocatableObjectJson(allocator, FIXTURE_SMOKE_ET_REL_JSON, "gfx1151", &SMOKE_ENTRIES)
    else
        null;
    defer if (cpp_ref_opt) |*cr| cr.deinit(allocator);

    // Positive control first (through the full JSON entry point as well).
    switch (mode) {
        .standalone => _ = try hsaco.validateHsacoJson(allocator, raw_json, FIXTURE_CONTRACT, true, null, &.{}),
        .combined => _ = try hsaco.validateHsacoJson(allocator, raw_json, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        .cpp_relobj => {
            var ref = try hsaco.validateCppRelocatableObjectJson(allocator, raw_json, "gfx1151", &SMOKE_ENTRIES);
            ref.deinit(allocator);
        },
    }

    var iter_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer iter_arena.deinit();

    const State = struct {
        alloc: std.mem.Allocator,
        iter_arena: *std.heap.ArenaAllocator,
        root_obj: *std.json.ObjectMap,
        cpp_ref: ?*const hsaco.CppReferenceReport,
        total: usize = 0,
        failed: usize = 0,
        free_cnt: usize = 0,
        free_counts: [claims.FREE_LEAF_CLAIMS.len]usize = @splat(0),

        fn validateDoc(self: *@This()) bool {
            _ = self.iter_arena.reset(.retain_capacity);
            const ia = self.iter_arena.allocator();
            switch (mode) {
                .standalone => {
                    _ = hsaco.validateHsacoRoot(ia, self.root_obj.*, FIXTURE_CONTRACT, true, null, &.{}) catch return false;
                    return true;
                },
                .combined => {
                    _ = hsaco.validateHsacoRoot(ia, self.root_obj.*, FIXTURE_CONTRACT, true, self.cpp_ref, &SMOKE_ENTRIES) catch return false;
                    return true;
                },
                .cpp_relobj => {
                    var body = hsaco.validateCppRelocatableObjectRoot(ia, self.root_obj.*, "gfx1151", &SMOKE_ENTRIES) catch return false;
                    body.deinit(ia);
                    return true;
                },
            }
        }

        fn recordFreeOrFail(self: *@This(), path: []const u8) !void {
            const matched = claims.matchFreeLeafClaim(path, is_relobj) orelse {
                std.debug.print("UNCLAIMED LEAF SURVIVED MUTATION ({s}): {s}\n", .{ @tagName(mode), path });
                return error.UnclaimedLeafSurvived;
            };
            const idx: usize = (@intFromPtr(matched) - @intFromPtr(claims.FREE_LEAF_CLAIMS.ptr)) / @sizeOf(claims.FreeLeafClaim);
            self.free_counts[idx] += 1;
            self.free_cnt += 1;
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
                    // Exhaustive: visit EVERY element of EVERY array (including every byte of SectionData.Bytes; zero sampling).
                    for (arr.items, 0..) |*elem, i| {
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
                    const is_byte = std.mem.indexOf(u8, path, ".SectionData.Bytes[") != null;
                    val.* = .{ .integer = if (is_byte and orig == 255) 254 else orig + 1 };
                    defer val.* = .{ .integer = orig };
                    if (!self.validateDoc()) {
                        self.failed += 1;
                    } else {
                        try self.recordFreeOrFail(path);
                    }
                },
                .number_string => |orig| {
                    self.total += 1;
                    const mutated = try std.fmt.allocPrint(self.alloc, "{s}1", .{orig});
                    defer self.alloc.free(mutated);
                    val.* = .{ .number_string = mutated };
                    defer val.* = .{ .number_string = orig };
                    if (!self.validateDoc()) {
                        self.failed += 1;
                    } else {
                        try self.recordFreeOrFail(path);
                    }
                },
                .string => |orig| {
                    self.total += 1;
                    const mutated = try std.fmt.allocPrint(self.alloc, "{s}_mut", .{orig});
                    defer self.alloc.free(mutated);
                    val.* = .{ .string = mutated };
                    defer val.* = .{ .string = orig };
                    if (!self.validateDoc()) {
                        self.failed += 1;
                    } else {
                        try self.recordFreeOrFail(path);
                    }
                },
                .bool => |orig| {
                    self.total += 1;
                    val.* = .{ .bool = !orig };
                    defer val.* = .{ .bool = orig };
                    if (!self.validateDoc()) {
                        self.failed += 1;
                    } else {
                        try self.recordFreeOrFail(path);
                    }
                },
                else => {},
            }
        }
    };

    const cpp_ref_ptr: ?*const hsaco.CppReferenceReport = if (cpp_ref_opt) |*cr| cr else null;
    var st: State = .{ .alloc = allocator, .iter_arena = &iter_arena, .root_obj = &parsed.value.array.items[0].object, .cpp_ref = cpp_ref_ptr };
    try st.visit(&parsed.value.array.items[0], "");

    // Print every FREE leaf category matched on this fixture for review auditability.
    std.debug.print(
        "[hsaco-leaf-audit] mode={s} total={d} claimed_failed={d} free={d}\n",
        .{ @tagName(mode), st.total, st.failed, st.free_cnt },
    );
    for (claims.FREE_LEAF_CLAIMS, 0..) |cl, ci| {
        if (st.free_counts[ci] > 0) {
            std.debug.print(
                "[hsaco-leaf-audit]   FREE({s}) count={d} scope={s} reason={s}\n",
                .{ cl.pattern, st.free_counts[ci], @tagName(cl.scope), cl.reason },
            );
        }
    }
    return .{ .total_leaves = st.total, .failed_leaves = st.failed, .free_leaves = st.free_cnt };
}

test "hsaco_validator: exhaustive JSON leaf-mutation rejects every non-FREE leaf on standalone, combined, and C++ ET_REL fixtures" {
    const a = std.testing.allocator;
    // Verify FREE_LEAF_CLAIMS scope boundaries directly (no hand-written copy):
    // `.text`/`.rodata`/`.bss` Offset is FREE only in ET_REL, NEVER in ET_DYN;
    // `.rodata`, `.shstrtab`, `.strtab`, `.dynstr`, and `.note[0..20]` bytes are NEVER FREE.
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.text].Section.Offset", true) != null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.text].Section.Offset", false) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.rodata].Section.Offset", true) != null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.rodata].Section.Offset", false) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.bss].Section.Offset", true) != null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.bss].Section.Offset", false) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.rodata].Section.SectionData.Bytes[0]", false) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.rodata].Section.SectionData.Bytes[53]", false) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.rodata].Section.SectionData.Bytes[53]", true) != null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.rodata].Section.SectionData.Bytes[52]", true) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.shstrtab].Section.SectionData.Bytes[0]", false) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.strtab].Section.SectionData.Bytes[0]", false) == null);
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.dynstr].Section.SectionData.Bytes[0]", false) == null);
    for (0..20) |b| {
        var buf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "Sections[.note].Section.SectionData.Bytes[{d}]", .{b});
        try std.testing.expect(claims.matchFreeLeafClaim(p, false) == null);
        try std.testing.expect(claims.matchFreeLeafClaim(p, true) == null);
    }
    try std.testing.expect(claims.matchFreeLeafClaim("Sections[.note].Section.SectionData.Bytes[20]", false) != null);

    // Zero-sampling exhaustive leaf mutation across all 3 fixtures (every scalar & every byte!).
    const s1 = try runExhaustiveLeafMutation(a, FIXTURE_ASM_HSACO_JSON, .standalone);
    try std.testing.expect(s1.failed_leaves > 400);
    try std.testing.expectEqual(s1.total_leaves, s1.failed_leaves + s1.free_leaves);
    const s2 = try runExhaustiveLeafMutation(a, FIXTURE_COMBINED_HSACO_JSON, .combined);
    try std.testing.expect(s2.failed_leaves > 1000);
    try std.testing.expectEqual(s2.total_leaves, s2.failed_leaves + s2.free_leaves);
    const s3 = try runExhaustiveLeafMutation(a, FIXTURE_SMOKE_ET_REL_JSON, .cpp_relobj);
    try std.testing.expect(s3.failed_leaves > 600);
    try std.testing.expectEqual(s3.total_leaves, s3.failed_leaves + s3.free_leaves);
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

    // Valid 11-column contract TSV (RDNA `-` sgpr_count + CDNA3 explicit sgpr_count).
    const valid_tsv =
        "# comment\n" ++
        hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
        "kernels/gfx1151/qs_asm_fixture.s\tgfx1151\tqs_asm_fixture_noop\t4096\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n" ++
        "kernels/gfx942/qs_asm_fixture.s\tgfx942\tqs_asm_fixture_noop\t4096\t32\t16\t24\t64\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
    const c_ok = try hsaco.lookupAsmContract(a, valid_tsv, "kernels/gfx1151/qs_asm_fixture.s");
    try std.testing.expectEqual(@as(u32, 4096), c_ok.lds_bytes);
    try std.testing.expectEqual(@as(?u32, null), c_ok.sgpr_count);
    try std.testing.expectEqual(@as(u5, 2), c_ok.sgpr_inputs.userSgprCount());
    try std.testing.expect(c_ok.sgpr_inputs.kernarg_ptr and c_ok.sgpr_inputs.wg_id_x);
    try std.testing.expectEqual(hsaco.VgprWorkitemDims.x, c_ok.vgpr_inputs);

    const c_942_ok = try hsaco.lookupAsmContract(a, valid_tsv, "kernels/gfx942/qs_asm_fixture.s");
    try std.testing.expectEqual(@as(?u32, 24), c_942_ok.sgpr_count);
    try std.testing.expectEqual(@as(u32, 64), c_942_ok.wave_size);

    // Malformed contract paths, identifiers, vgpr overflow, sgpr_count rules, sgpr/vgpr specs.
    const bad_tsvs = [_][]const u8{
        hsaco.ASM_CONTRACTS_HEADER ++ "\n../../etc/x.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/-lead.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/.hidden.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a..b.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a$b.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\ta b\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\t1abc\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t4294967295\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        // CDNA3 requires explicit sgpr_count in 1..=GFX942_SPEC.max_sgpr_count; RDNA refuses non-`-` sgpr_count.
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx942/a.s\tgfx942\tk_a\t0\t32\t16\t-\t64\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx942/a.s\tgfx942\tk_a\t0\t32\t16\t0\t64\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx942/a.s\tgfx942\tk_a\t0\t32\t16\t105\t64\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t16\t24\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
    };
    for (bad_tsvs) |bt| {
        try std.testing.expectError(HsacoError.MalformedContract, hsaco.parseAsmContractsAlloc(a, bt));
    }

    try std.testing.expectError(
        HsacoError.UnsupportedWaveSize,
        hsaco.parseAsmContractsAlloc(
            a,
            hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx942/a.s\tgfx942\tk_a\t0\t32\t16\t24\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n",
        ),
    );
    try std.testing.expectError(
        HsacoError.MalformedSgprInputsSpec,
        hsaco.parseAsmContractsAlloc(
            a,
            hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tbogus_sgpr\tx\n",
        ),
    );
    try std.testing.expectError(
        HsacoError.MalformedVgprInputsSpec,
        hsaco.parseAsmContractsAlloc(
            a,
            hsaco.ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\txyzw\n",
        ),
    );

    // Duplicate (chip, entry) across two `.s` files in one group fails with DuplicateContractEntry (F-DUP1).
    const dup_entry_tsv =
        hsaco.ASM_CONTRACTS_HEADER ++ "\n" ++
        "kernels/gfx1151/a.s\tgfx1151\tk_same\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n" ++
        "kernels/gfx1151/b.s\tgfx1151\tk_same\t0\t32\t16\t-\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\tkernarg_ptr,wg_id_x\tx\n";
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

fn removeSymbolFromSymtab(parsed: *std.json.Parsed(std.json.Value), target_name: []const u8) !void {
    const root = &parsed.value.array.items[0].object;
    const syms_arr = &root.getPtr("Symbols").?.array;
    var removed = false;
    for (syms_arr.items, 0..) |item, i| {
        const name = item.object.get("Symbol").?.object.get("Name").?.object.get("Name").?.string;
        if (std.mem.eql(u8, name, target_name)) {
            _ = syms_arr.orderedRemove(i);
            removed = true;
            break;
        }
    }
    try std.testing.expect(removed);

    // Keep `.symtab` Size and SectionData.Bytes length consistent with Symbols.len * 24 so the
    // validator reaches `validateSymtabAndExtractKernels`'s missing-symbol checks directly.
    const secs_arr = &root.getPtr("Sections").?.array;
    for (secs_arr.items) |*s_wrap| {
        const sec = &s_wrap.object.getPtr("Section").?.object;
        const sname = sec.get("Name").?.object.get("Name").?.string;
        if (std.mem.eql(u8, sname, ".symtab")) {
            const new_sz: i64 = @intCast(syms_arr.items.len * 24);
            sec.getPtr("Size").?.integer = new_sz;
            const b_arr = &sec.getPtr("SectionData").?.object.getPtr("Bytes").?.array;
            b_arr.items.len = @intCast(new_sz);
            break;
        }
    }
}

test "hsaco_validator: exact-error coverage for missing symbols, consistent RWX PT_LOAD, metadata .args/top-level keys, and GNU hash shift >= 32" {
    const a = std.testing.allocator;

    // 1a. MissingEntrySymbol (standalone primary Function removed while `.kd` stays).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_JSON, .{});
        defer parsed.deinit();
        try removeSymbolFromSymtab(&parsed, "qs_asm_fixture_noop");
        const mut = try serializeJson(a, parsed.value);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.MissingEntrySymbol,
            hsaco.validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 1a. MissingDescriptorSymbol (standalone primary `.kd` removed while Function stays).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_JSON, .{});
        defer parsed.deinit();
        try removeSymbolFromSymtab(&parsed, "qs_asm_fixture_noop.kd");
        const mut = try serializeJson(a, parsed.value);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.MissingDescriptorSymbol,
            hsaco.validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 1a. MissingExtraEntrySymbol (C++ ET_REL with absent 4th listed kernel -> kills ki==0 mutant).
    {
        const four_entries = [_][]const u8{
            SMOKE_ENTRIES[0],
            SMOKE_ENTRIES[1],
            SMOKE_ENTRIES[2],
            "qs_absent_extra_kernel",
        };
        try std.testing.expectError(
            HsacoError.MissingExtraEntrySymbol,
            hsaco.validateCppRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1151", &four_entries),
        );
    }

    // 1a. MissingExtraEntrySymbol (C++ ET_REL & combined ET_DYN with extra Function removed while `.kd` stays -> kills ki==0 mutant).
    {
        var parsed_rel = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_SMOKE_ET_REL_JSON, .{});
        defer parsed_rel.deinit();
        try removeSymbolFromSymtab(&parsed_rel, "qs_common_smoke_sync_u32");
        const mut_rel = try serializeJson(a, parsed_rel.value);
        defer a.free(mut_rel);
        try std.testing.expectError(
            HsacoError.MissingExtraEntrySymbol,
            hsaco.validateCppRelocatableObjectJson(a, mut_rel, "gfx1151", &SMOKE_ENTRIES),
        );

        var parsed_comb = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_COMBINED_HSACO_JSON, .{});
        defer parsed_comb.deinit();
        try removeSymbolFromSymtab(&parsed_comb, "qs_common_smoke_sync_u32");
        const mut_comb = try serializeJson(a, parsed_comb.value);
        defer a.free(mut_comb);
        try std.testing.expectError(
            HsacoError.MissingExtraEntrySymbol,
            hsaco.validateHsacoJson(a, mut_comb, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );
    }

    // 1b. Consistent RWX PT_LOAD (`Flags.Value == 7` AND `Flags.Flags == [PF_X, PF_W, PF_R]`):
    //     passes `readAndVerifyFlags` cleanly and hits the explicit `flags != 4/5/6` RWX refusal.
    //     Case (i): existing RX `.text` PT_LOAD flipped to consistent RWX.
    {
        const rwx_text = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "\"Flags\":{\"Value\":5,\"Flags\":[{\"Name\":\"PF_R\",\"Value\":4},{\"Name\":\"PF_X\",\"Value\":1}]}",
            "\"Flags\":{\"Value\":7,\"Flags\":[{\"Name\":\"PF_R\",\"Value\":4},{\"Name\":\"PF_W\",\"Value\":2},{\"Name\":\"PF_X\",\"Value\":1}]}",
        );
        defer a.free(rwx_text);
        try std.testing.expectError(
            HsacoError.InvalidProgramHeader,
            hsaco.validateHsacoJson(a, rwx_text, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    //     Case (ii): extra consistent RWX PT_LOAD appended (PT_PHDR & ProgramHeaderCount updated consistently).
    //     Without the explicit RWX check (`flags == 7` mutant), this reaches orphan-segment `UnclaimedField`
    //     instead of `InvalidProgramHeader`, killing the `flags == 7` mutant directly.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_JSON, .{});
        defer parsed.deinit();
        const root = &parsed.value.array.items[0].object;
        const eh = &root.getPtr("ElfHeader").?.object;
        const orig_phnum = eh.get("ProgramHeaderCount").?.integer;
        eh.getPtr("ProgramHeaderCount").?.integer = orig_phnum + 1;

        const phs = &root.getPtr("ProgramHeaders").?.array;
        // Update PT_PHDR FileSize/MemSize to (orig_phnum + 1) * 56 so PT_PHDR stays valid.
        const ph0 = &phs.items[0].object.getPtr("ProgramHeader").?.object;
        ph0.getPtr("FileSize").?.integer = (orig_phnum + 1) * 56;
        ph0.getPtr("MemSize").?.integer = (orig_phnum + 1) * 56;

        const extra_rwx_json =
            \\{"ProgramHeader":{"Type":{"Name":"PT_LOAD","Value":1},"Offset":20480,"VirtualAddress":20480,"PhysicalAddress":20480,"FileSize":4096,"MemSize":4096,"Flags":{"Value":7,"Flags":[{"Name":"PF_R","Value":4},{"Name":"PF_W","Value":2},{"Name":"PF_X","Value":1}]},"Alignment":4096}}
        ;
        var extra_parsed = try std.json.parseFromSlice(std.json.Value, a, extra_rwx_json, .{});
        defer extra_parsed.deinit();
        try phs.append(extra_parsed.value);

        const mut = try serializeJson(a, parsed.value);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.InvalidProgramHeader,
            hsaco.validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // 1c. Unknown `.args` key at indent 8 (`.bogus: 1`) and unknown top-level key at indent 0 (`amdhsa.bogus: 1`):
    //     both must fail with exact `UnclaimedField` (kills `ArgBuilder.apply` else-branch mutant).
    {
        const bogus_arg_key = try replaceOnceAlloc(
            a,
            FIXTURE_SMOKE_ET_REL_JSON,
            "        .size:           8\\n",
            "        .size:           8\\n        .bogus:          1\\n",
        );
        defer a.free(bogus_arg_key);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateCppRelocatableObjectJson(a, bogus_arg_key, "gfx1151", &SMOKE_ENTRIES),
        );

        const bogus_arg_comb = try replaceOnceAlloc(
            a,
            FIXTURE_COMBINED_HSACO_JSON,
            "        .size:           8\\n",
            "        .size:           8\\n        .bogus:          1\\n",
        );
        defer a.free(bogus_arg_comb);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateHsacoJson(a, bogus_arg_comb, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );

        const bogus_top_key = try replaceOnceAlloc(
            a,
            FIXTURE_SMOKE_ET_REL_JSON,
            "amdhsa.target:",
            "amdhsa.bogus: 1\\namdhsa.target:",
        );
        defer a.free(bogus_top_key);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateCppRelocatableObjectJson(a, bogus_top_key, "gfx1151", &SMOKE_ENTRIES),
        );
    }

    // Nit 1: GNU hash `Shift Count` in 32..63 must return `InvalidHashTable` (never panic on u32 shift `@intCast`).
    for ([_]u32{ 32, 33, 63, 64 }) |bad_shift| {
        var buf: [64]u8 = undefined;
        const rep = try std.fmt.bufPrint(&buf, "\"Shift Count\":{d}", .{bad_shift});
        const bad_shift_json = try replaceOnceAlloc(
            a,
            FIXTURE_ASM_HSACO_JSON,
            "\"Shift Count\":26",
            rep,
        );
        defer a.free(bad_shift_json);
        try std.testing.expectError(
            HsacoError.InvalidHashTable,
            hsaco.validateHsacoJson(a, bad_shift_json, FIXTURE_CONTRACT, true, null, &.{}),
        );
    }

    // Follow-up from #1107 L1: omitting required `.args` key from a kernel metadata record
    // must fail closed with `MetadataMismatch` (both standalone C++ ET_REL and combined ET_DYN).
    {
        const stripFirstArgsBlock = struct {
            fn run(alloc: std.mem.Allocator, raw: []const u8) ![]u8 {
                const start_needle = "  - .args:\\n";
                const end_needle = "\\n    .group_segment_fixed_size:";
                const s_idx = std.mem.indexOf(u8, raw, start_needle) orelse return error.NeedleNotFound;
                const e_rel = std.mem.indexOf(u8, raw[s_idx..], end_needle) orelse return error.NeedleNotFound;
                const e_idx = s_idx + e_rel + "\\n    ".len;
                const repl = "  - ";
                var out = try alloc.alloc(u8, raw.len - (e_idx - s_idx) + repl.len);
                @memcpy(out[0..s_idx], raw[0..s_idx]);
                @memcpy(out[s_idx .. s_idx + repl.len], repl);
                @memcpy(out[s_idx + repl.len ..], raw[e_idx..]);
                return out;
            }
        }.run;

        const no_args_rel = try stripFirstArgsBlock(a, FIXTURE_SMOKE_ET_REL_JSON);
        defer a.free(no_args_rel);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateCppRelocatableObjectJson(a, no_args_rel, "gfx1151", &SMOKE_ENTRIES),
        );

        const no_args_comb = try stripFirstArgsBlock(a, FIXTURE_COMBINED_HSACO_JSON);
        defer a.free(no_args_comb);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateHsacoJson(a, no_args_comb, FIXTURE_CONTRACT, true, FIXTURE_SMOKE_ET_REL_JSON, &SMOKE_ENTRIES),
        );
    }
}

test "hsaco_validator: gfx1201 (RDNA 4) claim-table admission, standalone + combined fixtures, and cross-chip rejection" {
    const a = std.testing.allocator;
    const contract_1201: hsaco.AsmKernelContract = .{
        .rel_path = "kernels/gfx1201/qs_asm_fixture.s",
        .chip = "gfx1201",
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

    // Positive: gfx1201 standalone, C++ ET_REL, and combined HSACO all pass full claim-table validation.
    var cpp_ref_1201 = try hsaco.validateCppRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_GFX1201_JSON, "gfx1201", &SMOKE_ENTRIES);
    defer cpp_ref_1201.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), cpp_ref_1201.kernels.len);
    const st_1201 = try hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX1201_JSON, contract_1201, true, null, &.{});
    try std.testing.expectEqual(@as(u32, 4096), st_1201.kd.group_segment_fixed_size);
    try std.testing.expectEqual(@as(u32, 32), st_1201.kd.kernarg_size);

    const comb_1201 = try hsaco.validateHsacoJson(
        a,
        FIXTURE_COMBINED_HSACO_GFX1201_JSON,
        contract_1201,
        true,
        FIXTURE_SMOKE_ET_REL_GFX1201_JSON,
        &SMOKE_ENTRIES,
    );
    try std.testing.expectEqual(@as(u32, 4096), comb_1201.kd.group_segment_fixed_size);

    // Cross-chip rejection: gfx1201 binary under gfx1151 contract and gfx1151 binary under gfx1201 contract.
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX1201_JSON, FIXTURE_CONTRACT, true, null, &.{}),
    );
    // Reserved-zero GFX12 rsrc1 IEEE/DX10 rejection: contract declaring ieee=1 on gfx1201 fails closed.
    var bad_ieee_1201 = contract_1201;
    bad_ieee_1201.fp_mode.ieee_mode = true;
    try std.testing.expectError(
        HsacoError.FpModeMismatch,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX1201_JSON, bad_ieee_1201, true, null, &.{}),
    );
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, contract_1201, true, null, &.{}),
    );
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        hsaco.validateCppRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_GFX1201_JSON, "gfx1151", &SMOKE_ENTRIES),
    );

    // Unadmitted chip (gfx1250) still fails closed as UnknownChip.
    var contract_1250 = contract_1201;
    contract_1250.chip = "gfx1250";
    try std.testing.expectError(
        HsacoError.UnknownChip,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX1201_JSON, contract_1250, true, null, &.{}),
    );
}

test "hsaco_validator: gfx942 (CDNA 3) claim-table admission, standalone + combined fixtures, wave32 refusal, and cross-chip rejection" {
    const a = std.testing.allocator;
    const contract_942: hsaco.AsmKernelContract = .{
        .rel_path = "kernels/gfx942/qs_asm_fixture.s",
        .chip = "gfx942",
        .entry = "qs_asm_fixture_noop",
        .lds_bytes = 4096,
        .kernarg_bytes = 32,
        .vgpr_count = 16,
        .sgpr_count = 24,
        .wave_size = 64,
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

    // Positive: gfx942 standalone, C++ ET_REL (wave64 + agpr_count=0 + sgpr/accum granules), and combined HSACO pass.
    var cpp_ref_942 = try hsaco.validateCppRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_GFX942_JSON, "gfx942", &SMOKE_ENTRIES);
    defer cpp_ref_942.deinit(a);
    try std.testing.expectEqual(@as(usize, 3), cpp_ref_942.kernels.len);
    for (cpp_ref_942.kernels) |k| {
        try std.testing.expect(!k.kd.enable_wavefront_size32);
        try std.testing.expectEqual(@as(u1, 0), k.kd.wgp_mode);
        try std.testing.expectEqual(@as(?u32, 0), k.meta.agpr_count);
    }

    const st_942 = try hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX942_JSON, contract_942, true, null, &.{});
    try std.testing.expectEqual(@as(u32, 4096), st_942.kd.group_segment_fixed_size);
    try std.testing.expectEqual(@as(u32, 32), st_942.kd.kernarg_size);
    try std.testing.expect(!st_942.kd.enable_wavefront_size32);
    try std.testing.expectEqual(@as(u6, 3), st_942.kd.accum_offset_granule);
    try std.testing.expectEqual(@as(u4, 2), st_942.kd.sgpr_granule);

    const comb_942 = try hsaco.validateHsacoJson(
        a,
        FIXTURE_COMBINED_HSACO_GFX942_JSON,
        contract_942,
        true,
        FIXTURE_SMOKE_ET_REL_GFX942_JSON,
        &SMOKE_ENTRIES,
    );
    try std.testing.expectEqual(@as(u32, 4096), comb_942.kd.group_segment_fixed_size);
    try std.testing.expectEqual(@as(usize, 3), comb_942.extra_entries_verified);

    // Wave32 refusal: gfx942 is wave64-only, so contract wave_size=32 fails closed.
    var bad_wave32 = contract_942;
    bad_wave32.wave_size = 32;
    try std.testing.expectError(
        HsacoError.UnsupportedWaveSize,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX942_JSON, bad_wave32, true, null, &.{}),
    );

    // SGPR contract discipline: gfx942 requires explicit sgpr_count in 1..=GFX942_SPEC.max_sgpr_count; gfx1151 rejects non-null sgpr_count.
    var missing_sgpr = contract_942;
    missing_sgpr.sgpr_count = null;
    try std.testing.expectError(
        HsacoError.MalformedContract,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX942_JSON, missing_sgpr, true, null, &.{}),
    );
    var bad_zero_sgpr = contract_942;
    bad_zero_sgpr.sgpr_count = 0;
    try std.testing.expectError(
        HsacoError.MalformedContract,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX942_JSON, bad_zero_sgpr, true, null, &.{}),
    );
    var bad_hi_sgpr = contract_942;
    bad_hi_sgpr.sgpr_count = claims.GFX942_SPEC.max_sgpr_count + 1;
    try std.testing.expectError(
        HsacoError.MalformedContract,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX942_JSON, bad_hi_sgpr, true, null, &.{}),
    );
    var bad_rdna_sgpr = FIXTURE_CONTRACT;
    bad_rdna_sgpr.sgpr_count = 16;
    try std.testing.expectError(
        HsacoError.MalformedContract,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, bad_rdna_sgpr, true, null, &.{}),
    );

    // `.agpr_count` is CDNA-only: non-CDNA (gfx1151) metadata carrying `.agpr_count` fails closed
    // with `UnclaimedField`, and nonzero `.agpr_count` on gfx942 fails closed with `MetadataMismatch`.
    {
        const agpr_on_rdna = try replaceOnceAlloc(
            a,
            FIXTURE_SMOKE_ET_REL_JSON,
            "    .vgpr_count:     ",
            "    .agpr_count:     7\\n    .vgpr_count:     ",
        );
        defer a.free(agpr_on_rdna);
        try std.testing.expectError(
            HsacoError.UnclaimedField,
            hsaco.validateCppRelocatableObjectJson(a, agpr_on_rdna, "gfx1151", &SMOKE_ENTRIES),
        );

        const nonzero_agpr_cdna = try replaceOnceAlloc(
            a,
            FIXTURE_SMOKE_ET_REL_GFX942_JSON,
            "  - .agpr_count:     0\\n",
            "  - .agpr_count:     1\\n",
        );
        defer a.free(nonzero_agpr_cdna);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateCppRelocatableObjectJson(a, nonzero_agpr_cdna, "gfx942", &SMOKE_ENTRIES),
        );

        // Mismatched `.sgpr_count` vs KD `rsrc1.GRANULATED_WAVEFRONT_SGPR_COUNT` fails closed (kills L6 mutant).
        const bad_sgpr_meta_cdna = try replaceOnceAlloc(
            a,
            FIXTURE_SMOKE_ET_REL_GFX942_JSON,
            "    .sgpr_count:     36\\n",
            "    .sgpr_count:     44\\n",
        );
        defer a.free(bad_sgpr_meta_cdna);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateCppRelocatableObjectJson(a, bad_sgpr_meta_cdna, "gfx942", &SMOKE_ENTRIES),
        );

        // Near-u32-max `.sgpr_count` must fail closed with `MetadataMismatch` (never panic in alignForward).
        const overflow_sgpr_cdna = try replaceOnceAlloc(
            a,
            FIXTURE_SMOKE_ET_REL_GFX942_JSON,
            "    .sgpr_count:     36\\n",
            "    .sgpr_count:     4294967289\\n",
        );
        defer a.free(overflow_sgpr_cdna);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateCppRelocatableObjectJson(a, overflow_sgpr_cdna, "gfx942", &SMOKE_ENTRIES),
        );
    }

    // High-VGPR CDNA3 case (`vgpr_count = 68`, `accum_offset_granule = 16`, `rsrc3_mid2 = 1`, `rsrc3_lo4 = 0`):
    // exercises upper 2 bits of `rsrc3.ACCUM_OFFSET` [5:4] (`rsrc3_mid2`, killing `>> 4 -> 0` mutant).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_GFX942_JSON, .{});
        defer parsed.deinit();
        const root = &parsed.value.array.items[0].object;
        const ro_bytes = try findRodataBytesArray(root);
        // Byte 44 = rsrc3[7:0]: set ACCUM_OFFSET = 16 (0x10: lo4=0, mid2=1).
        // Byte 48 = rsrc1[7:0]: set vgpr_granule[5:0] = (align8(68)/8)-1 = 8 (72/8 - 1), preserving sgpr_granule[1:0] in bits [7:6].
        const orig_b44 = ro_bytes.items[44].integer;
        const orig_b48 = ro_bytes.items[48].integer;
        ro_bytes.items[44].integer = 0x10;
        ro_bytes.items[48].integer = (orig_b48 & 0xC0) | 8;
        defer {
            ro_bytes.items[44].integer = orig_b44;
            ro_bytes.items[48].integer = orig_b48;
        }
        const hi_vgpr_json = try serializeJson(a, parsed.value);
        defer a.free(hi_vgpr_json);

        var contract_68 = contract_942;
        contract_68.vgpr_count = 68;
        const r68 = try hsaco.validateHsacoJson(a, hi_vgpr_json, contract_68, true, null, &.{});
        try std.testing.expectEqual(@as(u6, 16), r68.kd.accum_offset_granule);
        try std.testing.expectEqual(@as(u6, 8), r68.kd.vgpr_granule);

        // Zeroing bit 4 of rsrc3 (`rsrc3_mid2`) while contract expects vgpr_count=68 fails closed.
        ro_bytes.items[44].integer = 0x00;
        const bad_mid2_json = try serializeJson(a, parsed.value);
        defer a.free(bad_mid2_json);
        try std.testing.expectError(
            HsacoError.KdRsrc3Mismatch,
            hsaco.validateHsacoJson(a, bad_mid2_json, contract_68, true, null, &.{}),
        );
    }

    // Cross-chip rejection: gfx942 binary under gfx1151/gfx1201 contracts and vice versa.
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_GFX942_JSON, FIXTURE_CONTRACT, true, null, &.{}),
    );
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        hsaco.validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, contract_942, true, null, &.{}),
    );
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        hsaco.validateCppRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_GFX942_JSON, "gfx1151", &SMOKE_ENTRIES),
    );

    // Exhaustive 512-bit KD flip on gfx942 standalone fixture (covers CDNA3 rsrc3.ACCUM_OFFSET,
    // rsrc1.SGPR_GRANULE, rsrc1.WGP_MODE, props.ENABLE_WAVEFRONT_SIZE32, and all reserved bits).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_GFX942_JSON, .{});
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
                hsaco.validateHsacoJson(a, mut_json, contract_942, true, null, &.{}),
            );
        }
    }

    // Exhaustive 32-bit e_flags flip on gfx942 standalone fixture (covers MACH_GFX942, XNACK_V4, SRAMECC_V4).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, FIXTURE_ASM_HSACO_GFX942_JSON, .{});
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
                hsaco.validateHsacoJson(a, mut_json, contract_942, true, null, &.{}),
            );
        }
    }
}

/// Replaces every `.args:` sequence block inside `AMDGPU Metadata` with `.args: []`
/// (preserving all other keys, including leading `.agpr_count: 0` on gfx942).
fn emptyAllMetadataArgsAlloc(allocator: std.mem.Allocator, json_bytes: []const u8) ![]u8 {
    var parsed = try qsyaml.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();

    const root = &parsed.value.array.items[0].object;
    const note_secs = &root.getPtr("NoteSections").?.array;
    var rewritten: ?[]u8 = null;
    defer if (rewritten) |buf| allocator.free(buf);

    for (note_secs.items) |*ns_item| {
        const notes = &ns_item.object.getPtr("NoteSection").?.object.getPtr("Notes").?.array;
        for (notes.items) |*note_item| {
            if (note_item.object.getPtr("AMDGPU Metadata")) |yaml_val| {
                const yaml = yaml_val.string;
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(allocator);

                var skipping_args = false;
                var lines = std.mem.splitScalar(u8, yaml, '\n');
                var first = true;
                while (lines.next()) |line| {
                    if (skipping_args) {
                        var indent: usize = 0;
                        while (indent < line.len and line[indent] == ' ') : (indent += 1) {}
                        if (indent >= 6) continue;
                        skipping_args = false;
                    }
                    if (!first) try out.append(allocator, '\n');
                    first = false;
                    if (std.mem.eql(u8, line, "  - .args:")) {
                        try out.appendSlice(allocator, "  - .args: []");
                        skipping_args = true;
                    } else if (std.mem.eql(u8, line, "    .args:")) {
                        try out.appendSlice(allocator, "    .args: []");
                        skipping_args = true;
                    } else {
                        try out.appendSlice(allocator, line);
                    }
                }
                rewritten = try out.toOwnedSlice(allocator);
                yaml_val.* = .{ .string = rewritten.? };
            }
        }
    }
    try std.testing.expect(rewritten != null);
    return serializeJson(allocator, parsed.value);
}

fn minimalMetadataYamlAlloc(
    allocator: std.mem.Allocator,
    chip_name: []const u8,
    ka_size: u32,
    sgpr_count: u32,
    wave_size: u32,
    is_cdna: bool,
) ![]u8 {
    const agpr_prefix = if (is_cdna) "  - .agpr_count:     0\n    .args: []\n" else "  - .args: []\n";
    return std.fmt.allocPrint(
        allocator,
        "---\n" ++
            "amdhsa.kernels:\n" ++
            "{s}" ++
            "    .group_segment_fixed_size: 0\n" ++
            "    .kernarg_segment_align: 8\n" ++
            "    .kernarg_segment_size: {d}\n" ++
            "    .max_flat_workgroup_size: 256\n" ++
            "    .name:           qs_zero_ka_probe\n" ++
            "    .private_segment_fixed_size: 0\n" ++
            "    .sgpr_count:     {d}\n" ++
            "    .symbol:         qs_zero_ka_probe.kd\n" ++
            "    .vgpr_count:     8\n" ++
            "    .wavefront_size: {d}\n" ++
            "amdhsa.target:   amdgcn-amd-amdhsa--{s}\n" ++
            "amdhsa.version:\n" ++
            "  - 1\n" ++
            "  - 2\n" ++
            "...\n",
        .{ agpr_prefix, ka_size, sgpr_count, wave_size, chip_name },
    );
}

test "hsaco_validator: #1344 Finding C — empty .args rejected when kernarg_segment_size > 0, accepted when == 0" {
    const a = std.testing.allocator;

    const contract_1201: hsaco.AsmKernelContract = .{
        .rel_path = "kernels/gfx1201/qs_asm_fixture.s",
        .chip = "gfx1201",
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
    const contract_942: hsaco.AsmKernelContract = .{
        .rel_path = "kernels/gfx942/qs_asm_fixture.s",
        .chip = "gfx942",
        .entry = "qs_asm_fixture_noop",
        .lds_bytes = 4096,
        .kernarg_bytes = 32,
        .vgpr_count = 16,
        .sgpr_count = 24,
        .wave_size = 64,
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

    const cases = [_]struct {
        chip: []const u8,
        spec: claims.ChipSpec,
        wave: u32,
        is_cdna: bool,
        rel_json: []const u8,
        comb_json: []const u8,
        contract: hsaco.AsmKernelContract,
    }{
        .{
            .chip = "gfx1151",
            .spec = claims.GFX1151_SPEC,
            .wave = 32,
            .is_cdna = false,
            .rel_json = FIXTURE_SMOKE_ET_REL_JSON,
            .comb_json = FIXTURE_COMBINED_HSACO_JSON,
            .contract = FIXTURE_CONTRACT,
        },
        .{
            .chip = "gfx1201",
            .spec = claims.GFX1201_SPEC,
            .wave = 32,
            .is_cdna = false,
            .rel_json = FIXTURE_SMOKE_ET_REL_GFX1201_JSON,
            .comb_json = FIXTURE_COMBINED_HSACO_GFX1201_JSON,
            .contract = contract_1201,
        },
        .{
            .chip = "gfx942",
            .spec = claims.GFX942_SPEC,
            .wave = 64,
            .is_cdna = true,
            .rel_json = FIXTURE_SMOKE_ET_REL_GFX942_JSON,
            .comb_json = FIXTURE_COMBINED_HSACO_GFX942_JSON,
            .contract = contract_942,
        },
    };

    for (cases) |c| {
        const empty_rel = try emptyAllMetadataArgsAlloc(a, c.rel_json);
        defer a.free(empty_rel);
        const empty_comb = try emptyAllMetadataArgsAlloc(a, c.comb_json);
        defer a.free(empty_comb);

        // cpp-relobj: .args: [] with kernarg_segment_size > 0 MUST reject MetadataMismatch.
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateCppRelocatableObjectJson(a, empty_rel, c.chip, &SMOKE_ENTRIES),
        );

        // combined: .args: [] in both combined and reference MUST reject MetadataMismatch.
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateHsacoJson(a, empty_comb, c.contract, true, empty_rel, &SMOKE_ENTRIES),
        );

        // Positive control: kernarg_segment_size == 0 with .args: [] MUST stay accepted.
        const zero_ka_yaml = try minimalMetadataYamlAlloc(a, c.chip, 0, 16, c.wave, c.is_cdna);
        defer a.free(zero_ka_yaml);
        var parsed_ok = try hsaco.metadata.parseStrictYaml(a, zero_ka_yaml, c.spec);
        defer parsed_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), parsed_ok.kernels.len);
        try std.testing.expectEqual(@as(u32, 0), parsed_ok.kernels[0].kernarg_segment_size);
        try std.testing.expectEqual(@as(usize, 0), parsed_ok.kernels[0].args.len);

        // Direct parseStrictYaml negative control: kernarg_segment_size > 0 with .args: [].
        const nonzero_ka_yaml = try minimalMetadataYamlAlloc(a, c.chip, 8, 16, c.wave, c.is_cdna);
        defer a.free(nonzero_ka_yaml);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.metadata.parseStrictYaml(a, nonzero_ka_yaml, c.spec),
        );
    }
}

test "hsaco_validator: #1344 Finding D — per-chip max_sgpr_count upper bound on gfx1151, gfx1201, and gfx942" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(u32, 106), claims.GFX1151_SPEC.max_sgpr_count);
    try std.testing.expectEqual(@as(u32, 106), claims.GFX1201_SPEC.max_sgpr_count);
    try std.testing.expectEqual(@as(u32, 104), claims.GFX942_SPEC.max_sgpr_count);

    // RDNA (gfx1151, gfx1201): ChipSpec.max_sgpr_count accepted, max_sgpr_count + 1 rejected.
    const rdna_cases = [_]struct {
        chip: []const u8,
        spec: claims.ChipSpec,
        rel_json: []const u8,
    }{
        .{ .chip = "gfx1151", .spec = claims.GFX1151_SPEC, .rel_json = FIXTURE_SMOKE_ET_REL_JSON },
        .{ .chip = "gfx1201", .spec = claims.GFX1201_SPEC, .rel_json = FIXTURE_SMOKE_ET_REL_GFX1201_JSON },
    };

    for (rdna_cases) |rc| {
        const at_max_str = try std.fmt.allocPrint(a, "    .sgpr_count:     {d}\\n", .{rc.spec.max_sgpr_count});
        defer a.free(at_max_str);
        const at_max = try replaceOnceAlloc(a, rc.rel_json, "    .sgpr_count:     23\\n", at_max_str);
        defer a.free(at_max);
        var ok = try hsaco.validateCppRelocatableObjectJson(a, at_max, rc.chip, &SMOKE_ENTRIES);
        defer ok.deinit(a);
        try std.testing.expectEqual(rc.spec.max_sgpr_count, ok.kernels[0].meta.sgpr_count);

        const over_max_str = try std.fmt.allocPrint(a, "    .sgpr_count:     {d}\\n", .{rc.spec.max_sgpr_count + 1});
        defer a.free(over_max_str);
        const over_max = try replaceOnceAlloc(a, rc.rel_json, "    .sgpr_count:     23\\n", over_max_str);
        defer a.free(over_max);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            hsaco.validateCppRelocatableObjectJson(a, over_max, rc.chip, &SMOKE_ENTRIES),
        );
    }

    // CDNA3 (gfx942): metadata parser itself enforces ChipSpec.max_sgpr_count.
    const cdna_at_max = try minimalMetadataYamlAlloc(a, "gfx942", 0, claims.GFX942_SPEC.max_sgpr_count, 64, true);
    defer a.free(cdna_at_max);
    var cdna_ok = try hsaco.metadata.parseStrictYaml(a, cdna_at_max, claims.GFX942_SPEC);
    defer cdna_ok.deinit(a);
    try std.testing.expectEqual(claims.GFX942_SPEC.max_sgpr_count, cdna_ok.kernels[0].sgpr_count);

    const cdna_over_max = try minimalMetadataYamlAlloc(a, "gfx942", 0, claims.GFX942_SPEC.max_sgpr_count + 1, 64, true);
    defer a.free(cdna_over_max);
    try std.testing.expectError(
        HsacoError.MetadataMismatch,
        hsaco.metadata.parseStrictYaml(a, cdna_over_max, claims.GFX942_SPEC),
    );
}
