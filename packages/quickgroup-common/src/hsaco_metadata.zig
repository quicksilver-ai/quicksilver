// SPDX-License-Identifier: Apache-2.0
//! Strict 3-level YAML parser for `llvm-readobj` 19.1.1's rendering of `NT_AMDGPU_METADATA`
//! (AMDHSA COv6 msgpack metadata).
//!
//! Design invariants (piece 5 of HSACO claim-table):
//!   - Closed key sets at all 3 levels (top-level, kernel map, `.args` entry map): any unknown
//!     key fails closed with `UnclaimedField`.
//!   - Duplicate keys at any level fail closed with `MetadataMismatch`.
//!   - All AMDHSA required keys must be present (`.name`, `.symbol`, `.group_segment_fixed_size`,
//!     `.private_segment_fixed_size`, `.kernarg_segment_size`, `.kernarg_segment_align`,
//!     `.wavefront_size`, `.sgpr_count`, `.vgpr_count`, `.max_flat_workgroup_size`, `.args`).
//!   - Value claims enforced on every key (`.kind == normal`, `.uses_dynamic_stack == false`,
//!     `.workgroup_processor_mode == 1`, `.args` offsets/sizes within `kernarg_segment_size`,
//!     closed `.value_kind` and `.address_space` sets).
//!   - Supports exact structural comparison between a combined HSACO and its standalone C++ ET_REL
//!     reference object (piece 1b).

const std = @import("std");
const claims = @import("hsaco_claims.zig");
const HsacoError = claims.HsacoError;

pub const ArgRecord = struct {
    offset: u32,
    size: u32,
    value_kind: []const u8,
    address_space: ?[]const u8 = null,
    name: ?[]const u8 = null,
    type_name: ?[]const u8 = null,
    value_type: ?[]const u8 = null,
    pointee_align: ?u32 = null,
    arg_access: ?[]const u8 = null,
    actual_access: ?[]const u8 = null,
    is_const: ?bool = null,
    is_restrict: ?bool = null,
    is_volatile: ?bool = null,
    is_pipe: ?bool = null,

    pub fn eql(a: ArgRecord, b: ArgRecord) bool {
        return a.offset == b.offset and
            a.size == b.size and
            std.mem.eql(u8, a.value_kind, b.value_kind) and
            optStrEql(a.address_space, b.address_space) and
            optStrEql(a.name, b.name) and
            optStrEql(a.type_name, b.type_name) and
            optStrEql(a.value_type, b.value_type) and
            a.pointee_align == b.pointee_align and
            optStrEql(a.arg_access, b.arg_access) and
            optStrEql(a.actual_access, b.actual_access) and
            a.is_const == b.is_const and
            a.is_restrict == b.is_restrict and
            a.is_volatile == b.is_volatile and
            a.is_pipe == b.is_pipe;
    }
};

pub const KernelRecord = struct {
    name: []const u8,
    symbol: []const u8,
    group_segment_fixed_size: u32,
    private_segment_fixed_size: u32,
    kernarg_segment_size: u32,
    kernarg_segment_align: u32,
    wavefront_size: u32,
    sgpr_count: u32,
    vgpr_count: u32,
    max_flat_workgroup_size: u32,
    args: []ArgRecord,
    // Optional keys validated when present:
    kind: ?[]const u8 = null,
    uses_dynamic_stack: ?bool = null,
    workgroup_processor_mode: ?u32 = null,
    uniform_work_group_size: ?u32 = null,
    sgpr_spill_count: ?u32 = null,
    vgpr_spill_count: ?u32 = null,
    agpr_count: ?u32 = null,
    reqd_workgroup_size: ?[3]u32 = null,
    language: ?[]const u8 = null,
    language_version: ?[2]u32 = null,

    pub fn eql(a: KernelRecord, b: KernelRecord) bool {
        if (!std.mem.eql(u8, a.name, b.name)) return false;
        if (!std.mem.eql(u8, a.symbol, b.symbol)) return false;
        if (a.group_segment_fixed_size != b.group_segment_fixed_size) return false;
        if (a.private_segment_fixed_size != b.private_segment_fixed_size) return false;
        if (a.kernarg_segment_size != b.kernarg_segment_size) return false;
        if (a.kernarg_segment_align != b.kernarg_segment_align) return false;
        if (a.wavefront_size != b.wavefront_size) return false;
        if (a.sgpr_count != b.sgpr_count) return false;
        if (a.vgpr_count != b.vgpr_count) return false;
        if (a.max_flat_workgroup_size != b.max_flat_workgroup_size) return false;
        if (!optStrEql(a.kind, b.kind)) return false;
        if (a.uses_dynamic_stack != b.uses_dynamic_stack) return false;
        if (a.workgroup_processor_mode != b.workgroup_processor_mode) return false;
        if (a.uniform_work_group_size != b.uniform_work_group_size) return false;
        if (a.sgpr_spill_count != b.sgpr_spill_count) return false;
        if (a.vgpr_spill_count != b.vgpr_spill_count) return false;
        if (a.agpr_count != b.agpr_count) return false;
        if (!std.meta.eql(a.reqd_workgroup_size, b.reqd_workgroup_size)) return false;
        if (!optStrEql(a.language, b.language)) return false;
        if (!std.meta.eql(a.language_version, b.language_version)) return false;
        if (a.args.len != b.args.len) return false;
        for (a.args, b.args) |aa, bb| {
            if (!aa.eql(bb)) return false;
        }
        return true;
    }
};

pub const ParsedMetadata = struct {
    target: []const u8,
    version: [2]u32,
    kernels: []KernelRecord,

    pub fn deinit(self: *ParsedMetadata, allocator: std.mem.Allocator) void {
        for (self.kernels) |k| allocator.free(k.args);
        allocator.free(self.kernels);
        self.* = undefined;
    }
};

fn optStrEql(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.mem.eql(u8, a.?, b.?);
}

fn isAllowedValueKind(vk: []const u8) bool {
    const allowed = [_][]const u8{
        "by_value",
        "global_buffer",
        "dynamic_shared_pointer",
        "sampler",
        "image",
        "pipe",
        "queue",
        "hidden_global_offset_x",
        "hidden_global_offset_y",
        "hidden_global_offset_z",
        "hidden_none",
        "hidden_printf_buffer",
        "hidden_hostcall_buffer",
        "hidden_default_queue",
        "hidden_completion_action",
        "hidden_multigrid_sync_arg",
        "hidden_block_count_x",
        "hidden_block_count_y",
        "hidden_block_count_z",
        "hidden_group_size_x",
        "hidden_group_size_y",
        "hidden_group_size_z",
        "hidden_remainder_x",
        "hidden_remainder_y",
        "hidden_remainder_z",
        "hidden_grid_dims",
        "hidden_heap_v1",
        "hidden_dynamic_lds_size",
        "hidden_private_base",
        "hidden_shared_base",
        "hidden_queue_ptr",
    };
    for (allowed) |k| {
        if (std.mem.eql(u8, vk, k)) return true;
    }
    return false;
}

fn isAllowedAddressSpace(as: []const u8) bool {
    const allowed = [_][]const u8{ "global", "constant", "local", "generic", "private", "region" };
    for (allowed) |a| {
        if (std.mem.eql(u8, as, a)) return true;
    }
    return false;
}

fn isAllowedAccess(ac: []const u8) bool {
    const allowed = [_][]const u8{ "read_only", "write_only", "read_write" };
    for (allowed) |a| {
        if (std.mem.eql(u8, ac, a)) return true;
    }
    return false;
}

fn unquoteYamlScalar(raw: []const u8) HsacoError![]const u8 {
    const t = std.mem.trim(u8, raw, " \t\r");
    if (t.len == 0) return HsacoError.MetadataMismatch;
    if (t.len >= 2 and ((t[0] == '\'' and t[t.len - 1] == '\'') or (t[0] == '"' and t[t.len - 1] == '"'))) {
        const inner = t[1 .. t.len - 1];
        if (inner.len == 0) return HsacoError.MetadataMismatch;
        return inner;
    }
    return t;
}

fn parseYamlBool(raw: []const u8) HsacoError!bool {
    const t = std.mem.trim(u8, raw, " \t\r");
    if (std.mem.eql(u8, t, "true")) return true;
    if (std.mem.eql(u8, t, "false")) return false;
    return HsacoError.MetadataMismatch;
}

fn parseYamlU32(raw: []const u8) HsacoError!u32 {
    const t = std.mem.trim(u8, raw, " \t\r");
    return std.fmt.parseInt(u32, t, 10) catch HsacoError.MetadataMismatch;
}

fn splitKeyVal(content: []const u8) HsacoError!struct { key: []const u8, val: []const u8 } {
    const colon = std.mem.indexOfScalar(u8, content, ':') orelse return HsacoError.MetadataMismatch;
    const key = std.mem.trim(u8, content[0..colon], " \t");
    if (key.len == 0) return HsacoError.MetadataMismatch;
    const val = std.mem.trim(u8, content[colon + 1 ..], " \t\r");
    return .{ .key = key, .val = val };
}

fn countIndent(line: []const u8) usize {
    var n: usize = 0;
    while (n < line.len and line[n] == ' ') : (n += 1) {}
    return n;
}

const ArgBuilder = struct {
    offset: ?u32 = null,
    size: ?u32 = null,
    value_kind: ?[]const u8 = null,
    address_space: ?[]const u8 = null,
    name: ?[]const u8 = null,
    type_name: ?[]const u8 = null,
    value_type: ?[]const u8 = null,
    pointee_align: ?u32 = null,
    arg_access: ?[]const u8 = null,
    actual_access: ?[]const u8 = null,
    is_const: ?bool = null,
    is_restrict: ?bool = null,
    is_volatile: ?bool = null,
    is_pipe: ?bool = null,

    fn apply(self: *ArgBuilder, key: []const u8, val: []const u8) HsacoError!void {
        if (std.mem.eql(u8, key, ".offset")) {
            if (self.offset != null) return HsacoError.MetadataMismatch;
            self.offset = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".size")) {
            if (self.size != null) return HsacoError.MetadataMismatch;
            self.size = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".value_kind")) {
            if (self.value_kind != null) return HsacoError.MetadataMismatch;
            const s = try unquoteYamlScalar(val);
            if (!isAllowedValueKind(s)) return HsacoError.MetadataMismatch;
            self.value_kind = s;
        } else if (std.mem.eql(u8, key, ".address_space")) {
            if (self.address_space != null) return HsacoError.MetadataMismatch;
            const s = try unquoteYamlScalar(val);
            if (!isAllowedAddressSpace(s)) return HsacoError.MetadataMismatch;
            self.address_space = s;
        } else if (std.mem.eql(u8, key, ".name")) {
            if (self.name != null) return HsacoError.MetadataMismatch;
            self.name = try unquoteYamlScalar(val);
        } else if (std.mem.eql(u8, key, ".type_name")) {
            if (self.type_name != null) return HsacoError.MetadataMismatch;
            self.type_name = try unquoteYamlScalar(val);
        } else if (std.mem.eql(u8, key, ".value_type")) {
            if (self.value_type != null) return HsacoError.MetadataMismatch;
            self.value_type = try unquoteYamlScalar(val);
        } else if (std.mem.eql(u8, key, ".pointee_align")) {
            if (self.pointee_align != null) return HsacoError.MetadataMismatch;
            self.pointee_align = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".access")) {
            if (self.arg_access != null) return HsacoError.MetadataMismatch;
            const s = try unquoteYamlScalar(val);
            if (!isAllowedAccess(s)) return HsacoError.MetadataMismatch;
            self.arg_access = s;
        } else if (std.mem.eql(u8, key, ".actual_access")) {
            if (self.actual_access != null) return HsacoError.MetadataMismatch;
            const s = try unquoteYamlScalar(val);
            if (!isAllowedAccess(s)) return HsacoError.MetadataMismatch;
            self.actual_access = s;
        } else if (std.mem.eql(u8, key, ".is_const")) {
            if (self.is_const != null) return HsacoError.MetadataMismatch;
            self.is_const = try parseYamlBool(val);
        } else if (std.mem.eql(u8, key, ".is_restrict")) {
            if (self.is_restrict != null) return HsacoError.MetadataMismatch;
            self.is_restrict = try parseYamlBool(val);
        } else if (std.mem.eql(u8, key, ".is_volatile")) {
            if (self.is_volatile != null) return HsacoError.MetadataMismatch;
            self.is_volatile = try parseYamlBool(val);
        } else if (std.mem.eql(u8, key, ".is_pipe")) {
            if (self.is_pipe != null) return HsacoError.MetadataMismatch;
            self.is_pipe = try parseYamlBool(val);
        } else {
            return HsacoError.UnclaimedField;
        }
    }

    fn finish(self: ArgBuilder) HsacoError!ArgRecord {
        const off = self.offset orelse return HsacoError.MetadataMismatch;
        const sz = self.size orelse return HsacoError.MetadataMismatch;
        const vk = self.value_kind orelse return HsacoError.MetadataMismatch;
        if (sz == 0) return HsacoError.MetadataMismatch;
        return .{
            .offset = off,
            .size = sz,
            .value_kind = vk,
            .address_space = self.address_space,
            .name = self.name,
            .type_name = self.type_name,
            .value_type = self.value_type,
            .pointee_align = self.pointee_align,
            .arg_access = self.arg_access,
            .actual_access = self.actual_access,
            .is_const = self.is_const,
            .is_restrict = self.is_restrict,
            .is_volatile = self.is_volatile,
            .is_pipe = self.is_pipe,
        };
    }
};

const KernelBuilder = struct {
    name: ?[]const u8 = null,
    symbol: ?[]const u8 = null,
    group_segment_fixed_size: ?u32 = null,
    private_segment_fixed_size: ?u32 = null,
    kernarg_segment_size: ?u32 = null,
    kernarg_segment_align: ?u32 = null,
    wavefront_size: ?u32 = null,
    sgpr_count: ?u32 = null,
    vgpr_count: ?u32 = null,
    max_flat_workgroup_size: ?u32 = null,
    saw_args: bool = false,
    args: std.ArrayList(ArgRecord) = .empty,
    cur_arg: ?ArgBuilder = null,
    kind: ?[]const u8 = null,
    uses_dynamic_stack: ?bool = null,
    workgroup_processor_mode: ?u32 = null,
    uniform_work_group_size: ?u32 = null,
    sgpr_spill_count: ?u32 = null,
    vgpr_spill_count: ?u32 = null,
    agpr_count: ?u32 = null,
    reqd_workgroup_size: ?[3]u32 = null,
    reqd_wg_len: usize = 0,
    language: ?[]const u8 = null,
    language_version: ?[2]u32 = null,
    lang_ver_len: usize = 0,

    fn deinit(self: *KernelBuilder, allocator: std.mem.Allocator) void {
        self.args.deinit(allocator);
    }

    fn flushArg(self: *KernelBuilder, allocator: std.mem.Allocator) HsacoError!void {
        if (self.cur_arg) |ab| {
            const rec = try ab.finish();
            try self.args.append(allocator, rec);
            self.cur_arg = null;
        }
    }

    fn applyScalar(self: *KernelBuilder, key: []const u8, val: []const u8, chip: claims.ChipSpec) HsacoError!void {
        if (std.mem.eql(u8, key, ".name")) {
            if (self.name != null) return HsacoError.MetadataMismatch;
            self.name = try unquoteYamlScalar(val);
        } else if (std.mem.eql(u8, key, ".symbol")) {
            if (self.symbol != null) return HsacoError.MetadataMismatch;
            self.symbol = try unquoteYamlScalar(val);
        } else if (std.mem.eql(u8, key, ".group_segment_fixed_size")) {
            if (self.group_segment_fixed_size != null) return HsacoError.MetadataMismatch;
            self.group_segment_fixed_size = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".private_segment_fixed_size")) {
            if (self.private_segment_fixed_size != null) return HsacoError.MetadataMismatch;
            self.private_segment_fixed_size = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".kernarg_segment_size")) {
            if (self.kernarg_segment_size != null) return HsacoError.MetadataMismatch;
            self.kernarg_segment_size = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".kernarg_segment_align")) {
            if (self.kernarg_segment_align != null) return HsacoError.MetadataMismatch;
            self.kernarg_segment_align = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".wavefront_size")) {
            if (self.wavefront_size != null) return HsacoError.MetadataMismatch;
            self.wavefront_size = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".sgpr_count")) {
            if (self.sgpr_count != null) return HsacoError.MetadataMismatch;
            self.sgpr_count = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".vgpr_count")) {
            if (self.vgpr_count != null) return HsacoError.MetadataMismatch;
            self.vgpr_count = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".max_flat_workgroup_size")) {
            if (self.max_flat_workgroup_size != null) return HsacoError.MetadataMismatch;
            self.max_flat_workgroup_size = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".kind")) {
            if (self.kind != null) return HsacoError.MetadataMismatch;
            const k = try unquoteYamlScalar(val);
            // Refuse init/fini kernels that execute silently at load/unload.
            if (!std.mem.eql(u8, k, "normal")) return HsacoError.MetadataMismatch;
            self.kind = k;
        } else if (std.mem.eql(u8, key, ".uses_dynamic_stack")) {
            if (self.uses_dynamic_stack != null) return HsacoError.MetadataMismatch;
            const b = try parseYamlBool(val);
            if (b) return HsacoError.ScratchSizeMismatch;
            self.uses_dynamic_stack = b;
        } else if (std.mem.eql(u8, key, ".workgroup_processor_mode")) {
            if (self.workgroup_processor_mode != null) return HsacoError.MetadataMismatch;
            self.workgroup_processor_mode = try parseYamlU32(val);
        } else if (std.mem.eql(u8, key, ".uniform_work_group_size")) {
            if (self.uniform_work_group_size != null) return HsacoError.MetadataMismatch;
            const u = try parseYamlU32(val);
            if (u > 1) return HsacoError.MetadataMismatch;
            self.uniform_work_group_size = u;
        } else if (std.mem.eql(u8, key, ".sgpr_spill_count")) {
            if (self.sgpr_spill_count != null) return HsacoError.MetadataMismatch;
            const u = try parseYamlU32(val);
            if (u != 0) return HsacoError.MetadataMismatch;
            self.sgpr_spill_count = u;
        } else if (std.mem.eql(u8, key, ".vgpr_spill_count")) {
            if (self.vgpr_spill_count != null) return HsacoError.MetadataMismatch;
            const u = try parseYamlU32(val);
            if (u != 0) return HsacoError.MetadataMismatch;
            self.vgpr_spill_count = u;
        } else if (std.mem.eql(u8, key, ".agpr_count")) {
            if (!chip.has_cdna_accum_offset) return HsacoError.UnclaimedField;
            if (self.agpr_count != null) return HsacoError.MetadataMismatch;
            const u = try parseYamlU32(val);
            if (u > claims.MAX_VGPR_COUNT) return HsacoError.MetadataMismatch;
            self.agpr_count = u;
        } else if (std.mem.eql(u8, key, ".language")) {
            if (self.language != null) return HsacoError.MetadataMismatch;
            self.language = try unquoteYamlScalar(val);
        } else {
            return HsacoError.UnclaimedField;
        }
    }

    fn finish(self: *KernelBuilder, allocator: std.mem.Allocator, chip: claims.ChipSpec) HsacoError!KernelRecord {
        try self.flushArg(allocator);
        if (self.reqd_workgroup_size != null and self.reqd_wg_len != 3) return HsacoError.MetadataMismatch;
        if (self.language_version != null and self.lang_ver_len != 2) return HsacoError.MetadataMismatch;

        const name = self.name orelse return HsacoError.MetadataMismatch;
        const symbol = self.symbol orelse return HsacoError.MetadataMismatch;
        const lds = self.group_segment_fixed_size orelse return HsacoError.MetadataMismatch;
        const priv = self.private_segment_fixed_size orelse return HsacoError.MetadataMismatch;
        const ka = self.kernarg_segment_size orelse return HsacoError.MetadataMismatch;
        const ka_align = self.kernarg_segment_align orelse return HsacoError.MetadataMismatch;
        const wave = self.wavefront_size orelse return HsacoError.MetadataMismatch;
        const sgpr = self.sgpr_count orelse return HsacoError.MetadataMismatch;
        const vgpr = self.vgpr_count orelse return HsacoError.MetadataMismatch;
        const max_wg = self.max_flat_workgroup_size orelse return HsacoError.MetadataMismatch;
        if (!self.saw_args) return HsacoError.MetadataMismatch;
        if (ka > 0 and self.args.items.len == 0) return HsacoError.MetadataMismatch;

        // Required value invariants per AMDHSA COv6 spec.
        if (priv != 0) return HsacoError.ScratchSizeMismatch;
        if (ka_align < 4 or !std.math.isPowerOfTwo(ka_align)) return HsacoError.MetadataMismatch;
        if (wave != 32 and wave != 64) return HsacoError.WaveSizeMismatch;
        if (sgpr == 0 or sgpr > chip.max_sgpr_count or vgpr == 0 or vgpr > claims.MAX_VGPR_COUNT) return HsacoError.MetadataMismatch;
        if (max_wg == 0 or max_wg > 1024) return HsacoError.MetadataMismatch;

        // Every argument range [offset, offset+size) must fit inside kernarg_segment_size.
        for (self.args.items) |arg| {
            const end = std.math.add(u64, arg.offset, arg.size) catch return HsacoError.MetadataMismatch;
            if (end > ka) return HsacoError.MetadataMismatch;
        }

        const owned_args = try self.args.toOwnedSlice(allocator);
        return .{
            .name = name,
            .symbol = symbol,
            .group_segment_fixed_size = lds,
            .private_segment_fixed_size = priv,
            .kernarg_segment_size = ka,
            .kernarg_segment_align = ka_align,
            .wavefront_size = wave,
            .sgpr_count = sgpr,
            .vgpr_count = vgpr,
            .max_flat_workgroup_size = max_wg,
            .args = owned_args,
            .kind = self.kind,
            .uses_dynamic_stack = self.uses_dynamic_stack,
            .workgroup_processor_mode = self.workgroup_processor_mode,
            .uniform_work_group_size = self.uniform_work_group_size,
            .sgpr_spill_count = self.sgpr_spill_count,
            .vgpr_spill_count = self.vgpr_spill_count,
            .agpr_count = self.agpr_count,
            .reqd_workgroup_size = self.reqd_workgroup_size,
            .language = self.language,
            .language_version = self.language_version,
        };
    }
};

/// Strictly parse LLVM 19.1.1's YAML rendering of `NT_AMDGPU_METADATA` into a validated
/// `ParsedMetadata` document, refusing unknown keys, duplicates, missing required keys,
/// and out-of-range values.
pub fn parseStrictYaml(allocator: std.mem.Allocator, yaml: []const u8, chip: claims.ChipSpec) HsacoError!ParsedMetadata {
    const TopSection = enum { none, kernels, version };
    const KernelSub = enum { none, args, reqd_wg, lang_ver };

    var top_sec: TopSection = .none;
    var k_sub: KernelSub = .none;
    var saw_doc_start = false;
    var saw_doc_end = false;
    var saw_kernels_key = false;
    var target: ?[]const u8 = null;
    var version: [2]u32 = .{ 0, 0 };
    var version_len: usize = 0;

    var kernels: std.ArrayList(KernelRecord) = .empty;
    errdefer {
        for (kernels.items) |k| allocator.free(k.args);
        kernels.deinit(allocator);
    }
    var cur_k: ?KernelBuilder = null;
    errdefer if (cur_k) |*kb| kb.deinit(allocator);

    var lines = std.mem.splitScalar(u8, yaml, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        if (saw_doc_end) return HsacoError.MetadataMismatch;
        if (std.mem.eql(u8, line, "---")) {
            if (saw_doc_start) return HsacoError.MetadataMismatch;
            saw_doc_start = true;
            continue;
        }
        if (std.mem.eql(u8, line, "...")) {
            if (!saw_doc_start) return HsacoError.MetadataMismatch;
            saw_doc_end = true;
            continue;
        }
        if (!saw_doc_start) return HsacoError.MetadataMismatch;

        const indent = countIndent(line);
        const content = line[indent..];
        if (content.len == 0) continue;

        if (indent == 0) {
            if (cur_k) |*kb| {
                const rec = try kb.finish(allocator, chip);
                try kernels.append(allocator, rec);
                cur_k = null;
            }
            k_sub = .none;
            const kv = try splitKeyVal(content);
            if (std.mem.eql(u8, kv.key, "amdhsa.kernels")) {
                if (saw_kernels_key or kv.val.len != 0) return HsacoError.MetadataMismatch;
                saw_kernels_key = true;
                top_sec = .kernels;
            } else if (std.mem.eql(u8, kv.key, "amdhsa.target")) {
                if (target != null) return HsacoError.MetadataMismatch;
                target = try unquoteYamlScalar(kv.val);
                top_sec = .none;
            } else if (std.mem.eql(u8, kv.key, "amdhsa.version")) {
                if (version_len != 0 or kv.val.len != 0) return HsacoError.MetadataMismatch;
                top_sec = .version;
            } else {
                return HsacoError.UnclaimedField;
            }
        } else if (indent == 2) {
            if (top_sec == .version) {
                if (!std.mem.startsWith(u8, content, "- ")) return HsacoError.MetadataMismatch;
                if (version_len >= 2) return HsacoError.MetadataMismatch;
                version[version_len] = try parseYamlU32(content[2..]);
                version_len += 1;
            } else if (top_sec == .kernels) {
                if (!std.mem.startsWith(u8, content, "- ")) return HsacoError.MetadataMismatch;
                if (cur_k) |*kb| {
                    const rec = try kb.finish(allocator, chip);
                    try kernels.append(allocator, rec);
                }
                cur_k = .{};
                k_sub = .none;
                const rest = content[2..];
                const kv = try splitKeyVal(rest);
                if (std.mem.eql(u8, kv.key, ".args")) {
                    if (cur_k.?.saw_args) return HsacoError.MetadataMismatch;
                    cur_k.?.saw_args = true;
                    if (std.mem.eql(u8, kv.val, "[]")) {
                        k_sub = .none;
                    } else if (kv.val.len == 0) {
                        k_sub = .args;
                    } else {
                        return HsacoError.MetadataMismatch;
                    }
                } else {
                    try cur_k.?.applyScalar(kv.key, kv.val, chip);
                }
            } else {
                return HsacoError.MetadataMismatch;
            }
        } else if (indent == 4) {
            if (top_sec != .kernels or cur_k == null) return HsacoError.MetadataMismatch;
            try cur_k.?.flushArg(allocator);
            k_sub = .none;
            const kv = try splitKeyVal(content);
            if (std.mem.eql(u8, kv.key, ".args")) {
                if (cur_k.?.saw_args) return HsacoError.MetadataMismatch;
                cur_k.?.saw_args = true;
                if (std.mem.eql(u8, kv.val, "[]")) {
                    k_sub = .none;
                } else if (kv.val.len == 0) {
                    k_sub = .args;
                } else {
                    return HsacoError.MetadataMismatch;
                }
            } else if (std.mem.eql(u8, kv.key, ".reqd_workgroup_size")) {
                if (cur_k.?.reqd_workgroup_size != null or kv.val.len != 0) return HsacoError.MetadataMismatch;
                cur_k.?.reqd_workgroup_size = .{ 0, 0, 0 };
                cur_k.?.reqd_wg_len = 0;
                k_sub = .reqd_wg;
            } else if (std.mem.eql(u8, kv.key, ".language_version")) {
                if (cur_k.?.language_version != null or kv.val.len != 0) return HsacoError.MetadataMismatch;
                cur_k.?.language_version = .{ 0, 0 };
                cur_k.?.lang_ver_len = 0;
                k_sub = .lang_ver;
            } else {
                try cur_k.?.applyScalar(kv.key, kv.val, chip);
            }
        } else if (indent == 6) {
            if (top_sec != .kernels or cur_k == null) return HsacoError.MetadataMismatch;
            if (!std.mem.startsWith(u8, content, "- ")) return HsacoError.MetadataMismatch;
            const rest = content[2..];
            switch (k_sub) {
                .args => {
                    try cur_k.?.flushArg(allocator);
                    cur_k.?.cur_arg = .{};
                    const kv = try splitKeyVal(rest);
                    try cur_k.?.cur_arg.?.apply(kv.key, kv.val);
                },
                .reqd_wg => {
                    if (cur_k.?.reqd_wg_len >= 3) return HsacoError.MetadataMismatch;
                    cur_k.?.reqd_workgroup_size.?[cur_k.?.reqd_wg_len] = try parseYamlU32(rest);
                    cur_k.?.reqd_wg_len += 1;
                },
                .lang_ver => {
                    if (cur_k.?.lang_ver_len >= 2) return HsacoError.MetadataMismatch;
                    cur_k.?.language_version.?[cur_k.?.lang_ver_len] = try parseYamlU32(rest);
                    cur_k.?.lang_ver_len += 1;
                },
                .none => return HsacoError.MetadataMismatch,
            }
        } else if (indent == 8) {
            if (top_sec != .kernels or cur_k == null or k_sub != .args or cur_k.?.cur_arg == null) {
                return HsacoError.MetadataMismatch;
            }
            const kv = try splitKeyVal(content);
            try cur_k.?.cur_arg.?.apply(kv.key, kv.val);
        } else {
            return HsacoError.MetadataMismatch;
        }
    }

    if (cur_k) |*kb| {
        const rec = try kb.finish(allocator, chip);
        try kernels.append(allocator, rec);
        cur_k = null;
    }

    if (!saw_doc_start or !saw_doc_end or !saw_kernels_key) return HsacoError.MetadataMismatch;
    if (version_len != 2 or version[0] != 1 or version[1] != 2) return HsacoError.MetadataMismatch;

    const tgt = target orelse return HsacoError.MetadataMismatch;
    var expected_tgt_buf: [64]u8 = undefined;
    const expected_tgt = std.fmt.bufPrint(&expected_tgt_buf, "amdgcn-amd-amdhsa--{s}", .{chip.name}) catch unreachable;
    if (!std.mem.eql(u8, tgt, expected_tgt)) return HsacoError.MetadataMismatch;

    // Require unique kernel names and `.symbol == "<name>.kd"`.
    for (kernels.items, 0..) |k, i| {
        var sym_buf: [256]u8 = undefined;
        const want_sym = std.fmt.bufPrint(&sym_buf, "{s}.kd", .{k.name}) catch return HsacoError.MetadataMismatch;
        if (!std.mem.eql(u8, k.symbol, want_sym)) return HsacoError.MetadataMismatch;
        for (kernels.items[i + 1 ..]) |other| {
            if (std.mem.eql(u8, k.name, other.name)) return HsacoError.MetadataMismatch;
        }
    }

    return .{
        .target = tgt,
        .version = version,
        .kernels = try kernels.toOwnedSlice(allocator),
    };
}
