// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");

const alloc = std.testing.allocator;

const qsyaml_src = @embedFile("qsyaml.zig");
const yaml_subset_doc_rel = "docs/YAML-SUBSET.md";
const max_doc_bytes: usize = 256 * 1024;

const heading = "## Normative Subset Table";
const expected_header = "| Topic | Accept | Refuse |";
const expected_separator = "|---|---|---|";

fn extractNormativeSubsetTable(a: std.mem.Allocator, src: []const u8, comptime strip_doc_comment: bool) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);

    var it = std.mem.splitScalar(u8, src, '\n');
    var found_heading = false;
    var in_table = false;
    var row_count: usize = 0;

    while (it.next()) |raw_line| {
        const trimmed_cr = std.mem.trimEnd(u8, raw_line, "\r");
        const line = if (strip_doc_comment) blk: {
            if (!std.mem.startsWith(u8, trimmed_cr, "//!")) {
                if (in_table) break;
                if (found_heading) return error.MissingTable;
                break;
            }
            const after = trimmed_cr[3..];
            break :blk if (after.len > 0 and after[0] == ' ') after[1..] else after;
        } else trimmed_cr;

        if (!found_heading) {
            if (std.mem.eql(u8, line, heading)) {
                found_heading = true;
            }
            continue;
        }

        if (!in_table) {
            if (line.len == 0) continue;
            if (line[0] != '|') return error.MissingTable;
            in_table = true;
        } else if (line.len == 0 or line[0] != '|') {
            break;
        }

        if (out.items.len > 0) try out.append(a, '\n');
        try out.appendSlice(a, line);
        row_count += 1;
    }

    if (!found_heading) return error.MissingHeading;
    if (row_count < 3) return error.MissingTable;
    return out.toOwnedSlice(a);
}

fn countUnescapedPipes(line: []const u8) usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        if (line[i] == '\\' and i + 1 < line.len and line[i + 1] == '|') {
            i += 1;
            continue;
        }
        if (line[i] == '|') count += 1;
    }
    return count;
}

fn validateTableShape(table: []const u8) !usize {
    var it = std.mem.splitScalar(u8, table, '\n');
    const hdr = it.next() orelse return error.MissingTable;
    const sep = it.next() orelse return error.MissingTable;
    try std.testing.expectEqualStrings(expected_header, hdr);
    try std.testing.expectEqualStrings(expected_separator, sep);

    var data_rows: usize = 0;
    while (it.next()) |row| {
        try std.testing.expect(row.len >= 2);
        try std.testing.expectEqual(@as(u8, '|'), row[0]);
        try std.testing.expectEqual(@as(u8, '|'), row[row.len - 1]);
        // Every 3-column GFM row must have exactly 4 unescaped `|` delimiters.
        try std.testing.expectEqual(@as(usize, 4), countUnescapedPipes(row));
        data_rows += 1;
    }
    return data_rows;
}

test "qsyaml (A9): Normative Subset Table in qsyaml.zig and docs/YAML-SUBSET.md are identical" {
    const code_table = try extractNormativeSubsetTable(alloc, qsyaml_src, true);
    defer alloc.free(code_table);

    const yaml_subset_doc = try fsopen.readAlloc(alloc, fsopen.CWD, yaml_subset_doc_rel, .{
        .source = .project,
        .max_bytes = max_doc_bytes,
    });
    defer alloc.free(yaml_subset_doc);

    const doc_table = try extractNormativeSubsetTable(alloc, yaml_subset_doc, false);
    defer alloc.free(doc_table);

    try std.testing.expectEqualStrings(code_table, doc_table);

    const code_rows = try validateTableShape(code_table);
    try std.testing.expectEqual(@as(usize, 15), code_rows);
}

test "qsyaml (A9): parser matches reconciled Normative Subset Table behaviors" {
    // Plain scalars: trailing `:` is refused (`qsyaml.zig` validatePlainScalar).
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "key: trailing:\n", .{}));

    // Documents: lone `---` with optional trailing `#` comment is accepted; non-comment text refused.
    {
        var d = try qsyaml.parse(alloc, "--- # leading doc marker comment\na: ok\n", .{});
        defer d.deinit();
        try std.testing.expectEqualStrings("ok", try (try d.asMap(null)).getString("a", null));
    }
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "--- a: 1\n", .{}));

    // Flow keys: quoted `"k":v` accepted; plain `k:v` refused; plain `k:` before `,` or `}` produces Null.
    {
        var d = try qsyaml.parse(alloc, "m: {\"k\":v, a:, b:}\n", .{});
        defer d.deinit();
        const m = try (try d.asMap(null)).getMap("m", null);
        try std.testing.expectEqualStrings("v", try m.getString("k", null));
        try std.testing.expectEqual(@as(?[]const u8, null), try m.getNullableString("a", null));
        try std.testing.expectEqual(@as(?[]const u8, null), try m.getNullableString("b", null));
    }
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "m: {k:v}\n", .{}));

    // Tabs / block scalars: tabs anywhere in a block scalar (indentation or body) are refused.
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "s: |\n  a\tb\n", .{}));
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "s: |\n\tab\n", .{}));
}
