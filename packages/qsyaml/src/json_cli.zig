// SPDX-License-Identifier: Apache-2.0
//! `qsyaml-to-json`: reads a single strict-subset YAML document from stdin, parses it with
//! `qsyaml.parseWithDiag`, and emits its typed JSON representation to stdout.
//!
//! Uses `qsyaml`'s exact typed-scalar contract (no second typing engine):
//! - `.null_` or plain `null`/`~` -> JSON `null`
//! - plain `true`/`false` -> JSON boolean
//! - plain strict non-negative ASCII integer -> JSON integer
//! - quoted/block scalar or plain non-typed scalar -> JSON string
//! - any other typed plain scalar (e.g. `yes`, `no`, `on`, `off`, `01`, `-1`, `1.5`) -> `TypeMismatch`

const std = @import("std");
const qsyaml = @import("qsyaml");

const Allocator = std.mem.Allocator;

fn readStdinBounded(allocator: Allocator, io: std.Io, max_bytes: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const stdin_file = std.Io.File.stdin();
    var chunk: [4096]u8 = undefined;
    while (true) {
        var iov = [_][]u8{&chunk};
        const n = stdin_file.readStreaming(io, &iov) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) break;
        if (out.items.len + n > max_bytes) return error.StreamTooLong;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return out.toOwnedSlice(allocator);
}

pub fn writeNodeJson(w: anytype, node: *const qsyaml.Node, diag: ?*qsyaml.Diagnostic) qsyaml.Error!void {
    switch (node.*) {
        .null_ => {
            w.writeAll("null") catch return error.OutOfMemory;
        },
        .scalar => |sc| {
            if (sc.style == .plain) {
                if (node.isNull()) {
                    w.writeAll("null") catch return error.OutOfMemory;
                    return;
                }
                if (std.mem.eql(u8, sc.text, "true") or std.mem.eql(u8, sc.text, "false")) {
                    w.writeAll(sc.text) catch return error.OutOfMemory;
                    return;
                }
                if (qsyaml.isStrictNonNegInt(sc.text)) {
                    w.writeAll(sc.text) catch return error.OutOfMemory;
                    return;
                }
            }
            const s = try node.asString(null, diag);
            std.json.Stringify.encodeJsonString(s, .{}, w) catch return error.OutOfMemory;
        },
        .list => |*l| {
            w.writeAll("[") catch return error.OutOfMemory;
            for (l.items.items, 0..) |*item, i| {
                if (i > 0) w.writeAll(",") catch return error.OutOfMemory;
                try writeNodeJson(w, item, diag);
            }
            w.writeAll("]") catch return error.OutOfMemory;
        },
        .map => |*m| {
            w.writeAll("{") catch return error.OutOfMemory;
            const keys = m.entries.keys();
            const vals = m.entries.values();
            for (keys, vals, 0..) |k, *v, i| {
                if (i > 0) w.writeAll(",") catch return error.OutOfMemory;
                std.json.Stringify.encodeJsonString(k, .{}, w) catch return error.OutOfMemory;
                w.writeAll(":") catch return error.OutOfMemory;
                try writeNodeJson(w, v, diag);
            }
            w.writeAll("}") catch return error.OutOfMemory;
        },
    }
}

pub fn yamlToJsonAlloc(a: Allocator, yaml_bytes: []const u8, diag: ?*qsyaml.Diagnostic) qsyaml.Error![]u8 {
    var doc = try qsyaml.parseWithDiag(a, yaml_bytes, .{}, diag);
    defer doc.deinit();

    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    try writeNodeJson(&aw.writer, &doc.root, diag);
    aw.writer.writeAll("\n") catch return error.OutOfMemory;
    return aw.toOwnedSlice() catch return error.OutOfMemory;
}

fn printDiag(err: anyerror, diag: *const qsyaml.Diagnostic) void {
    if (diag.keyName()) |k| {
        std.debug.print("qsyaml-to-json: {s} at {d}:{d} (key={s}): {s}\n", .{
            @errorName(err),
            diag.line,
            diag.col,
            k,
            diag.detail,
        });
    } else if (diag.line > 0) {
        std.debug.print("qsyaml-to-json: {s} at {d}:{d}: {s}\n", .{
            @errorName(err),
            diag.line,
            diag.col,
            diag.detail,
        });
    } else {
        std.debug.print("qsyaml-to-json: {s}\n", .{@errorName(err)});
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 1) {
        std.debug.print("usage: qsyaml-to-json < input.yaml\n", .{});
        std.process.exit(2);
    }

    const input = readStdinBounded(a, io, qsyaml.DEFAULT_MAX_BYTES + 1) catch |err| switch (err) {
        error.StreamTooLong => {
            std.debug.print("qsyaml-to-json: MaxBytesExceeded: input exceeds {d} bytes\n", .{qsyaml.DEFAULT_MAX_BYTES});
            std.process.exit(1);
        },
        else => return err,
    };
    defer a.free(input);

    var diag: qsyaml.Diagnostic = .{};
    const json_bytes = yamlToJsonAlloc(a, input, &diag) catch |err| {
        printDiag(err, &diag);
        std.process.exit(1);
    };
    defer a.free(json_bytes);

    try std.Io.File.stdout().writeStreamingAll(io, json_bytes);
}

test "qsyaml-to-json serializes maps, lists, bools, ints, nulls, and quoted/block strings" {
    const a = std.testing.allocator;
    const src =
        \\"on": push
        \\name: "CI"
        \\timeout: 20
        \\enabled: true
        \\disabled: false
        \\empty:
        \\items:
        \\  - "123"
        \\  - 456
        \\  - plain
        \\script: |
        \\  echo "hi"
        \\
    ;
    var diag: qsyaml.Diagnostic = .{};
    const out = try yamlToJsonAlloc(a, src, &diag);
    defer a.free(out);
    try std.testing.expectEqualStrings(
        "{\"on\":\"push\",\"name\":\"CI\",\"timeout\":20,\"enabled\":true,\"disabled\":false,\"empty\":null,\"items\":[\"123\",456,\"plain\"],\"script\":\"echo \\\"hi\\\"\\n\"}\n",
        out,
    );
}

test "qsyaml-to-json refuses typed plain keys, duplicate keys, anchors, tags, merge keys, multi-doc, and empty input" {
    const a = std.testing.allocator;
    const cases = [_]struct { yaml: []const u8, err: qsyaml.Error }{
        .{ .yaml = "on: push\n", .err = error.InvalidYaml },
        .{ .yaml = "jobs:\n  on:\n    x: 1\n  true:\n    x: 2\n", .err = error.InvalidYaml },
        .{ .yaml = "jobs:\n  build:\n    x: 1\n  build:\n    x: 2\n", .err = error.DuplicateKey },
        .{ .yaml = "jobs:\n  \"on\":\n    x: 1\n  'on':\n    x: 2\n", .err = error.DuplicateKey },
        .{ .yaml = "x: &a\n  k: 1\ny:\n  <<: *a\n", .err = error.InvalidYaml },
        .{ .yaml = "x: !!str hello\n", .err = error.InvalidYaml },
        .{ .yaml = "x: yes\n", .err = error.TypeMismatch },
        .{ .yaml = "a: 1\n---\nb: 2\n", .err = error.MultipleDocuments },
        .{ .yaml = "", .err = error.EmptyDocument },
    };
    for (cases) |tc| {
        var diag: qsyaml.Diagnostic = .{};
        try std.testing.expectError(tc.err, yamlToJsonAlloc(a, tc.yaml, &diag));
    }
}
