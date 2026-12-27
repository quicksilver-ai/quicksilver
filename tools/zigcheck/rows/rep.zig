// SPDX-License-Identifier: Apache-2.0
//! Row family `rep` (REP-LOC-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Single-owner binding-location write fence (#1022): outside `src/replay.zig`,
        // `SlotBinding` location fields (`bind_buf`, `offset_or_len`, `host_lo`, `host_hi`,
        // `span_back`, `span_len`) may be read or declared on structs, never written directly
        // (`assign_lhs`, `assign_compound_lhs`, `struct_init_field_name`, `unary_address_of`).
        .id = "REP-LOC-1",
        .added_by = "binding-metadata-owner",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "src/replay.zig" },
        },
        .include_tests = false,
        .rule = .{
            .no_binop_on_field = .{
                .fields = &.{ "bind_buf", "offset_or_len", "host_lo", "host_hi", "span_back", "span_len" },
                .passing_positions = &.{
                    .root,                    .container_field_decl,    .container_field_type, .container_field_align,
                    .container_field_default, .struct_init_field_value, .struct_init_type,     .array_init_elem,
                    .array_init_type,         .var_init,                .var_type_or_attr,     .assign_rhs,
                    .assign_compound_rhs,     .call_callee,             .call_arg,             .builtin_arg,
                    .field_access_base,       .index_base,              .index_key,            .slice_base,
                    .slice_bound,             .compare,                 .binop_arith,          .binop_bitwise,
                    .binop_bool,              .binop_other,             .unary_deref,          .unary_try,
                    .unary_other,             .catch_lhs,               .catch_rhs,            .return_val,
                    .break_or_continue_val,   .defer_or_errdefer,       .if_cond,              .if_branch,
                    .while_part,              .for_part,                .switch_cond,          .switch_case,
                    .block_stmt,              .type_expr,               .destructure,          .asm_part,
                    .decl_other,
                },
            },
        },
    },
};

test "REP-LOC-1: single-owner binding-location write fence catches writes and allows reads" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const rep = findLiveRow("REP-LOC-1") orelse return error.MissingRepLocRow;
    const single = [_]zc.Row{rep};

    const bad_cases = [_][]const u8{
        "pub fn f(b: anytype, p: ?*anyopaque) void { b.bind_buf = p; }\n",
        "pub fn f(b: anytype) void { b.offset_or_len = 64; }\n",
        "pub fn f(b: anytype) void { b.offset_or_len += 16; }\n",
        "pub fn f(b: anytype) void { b.host_lo = 1; }\n",
        "pub fn f(b: anytype) void { b.host_hi = 2; }\n",
        "pub fn f(b: anytype) void { b.span_back = 0; }\n",
        "pub fn f(b: anytype) void { b.span_len = 128; }\n",
        "pub fn f() void { const s = .{ .bind_buf = null, .offset_or_len = 0 }; _ = s; }\n",
        "pub fn f(b: anytype) usize { const p = &b.offset_or_len; return p.*; }\n",
    };
    for (bad_cases) |src| {
        try expectCleanParse(a, src);
        var r_bad = try zc.checkSource(a, "src/bad_binding_write.zig", src, &single, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "REP-LOC-1"));

        var r_owner = try zc.checkSource(a, "src/replay.zig", src, &single, NO_ALLOW);
        defer r_owner.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_owner.findings.items.len);
    }

    const clean_reads =
        \\pub const Mirror = struct {
        \\    bind_buf: ?*anyopaque = null,
        \\    offset_or_len: usize = 0,
        \\    host_lo: usize = 0,
        \\    host_hi: usize = 0,
        \\    span_back: usize = 0,
        \\    span_len: usize = 0,
        \\};
        \\pub fn inspect(b: anytype, cap: ?*anyopaque) usize {
        \\    if (b.bind_buf == cap) return b.offset_or_len + b.span_len;
        \\    const span_len: usize = b.host_hi -| b.host_lo;
        \\    return span_len + b.span_back;
        \\}
        \\
    ;
    var rep_no_owner = rep;
    rep_no_owner.owners = &.{};
    const single_no_owner = [_]zc.Row{rep_no_owner};
    try expectCleanParse(a, clean_reads);
    var r_ok = try zc.checkSource(a, "src/clean_reader.zig", clean_reads, &single_no_owner, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}
