// SPDX-License-Identifier: Apache-2.0

//! Unit tests for `packages/quickterm`.

const std = @import("std");
const qt = @import("quickterm");

test "quickterm: renderChoices and readChoice support 2 sections, unavailable items, re-prompt, and non-TTY auto-select" {
    const gpa = std.testing.allocator;

    const compat = [_]qt.ChoiceItem{
        .{ .label = "metal/apple10", .selectable = true },
        .{ .label = "metal/apple10@long-context", .detail = "variant long-context", .selectable = true },
    };
    const incompat = [_]qt.ChoiceItem{
        .{ .label = "cuda/sm90", .detail = "endpoint: metal != cuda", .selectable = true },
        .{ .label = "metal/apple10-nax", .selectable = false, .unavailable_reason = "missing attested feature nax" },
    };
    const sections = [_]qt.ChoiceSection{
        .{ .heading = "Compatible recipes", .items = &compat },
        .{ .heading = "Non-compatible recipes", .items = &incompat },
    };

    // 1. Non-TTY auto-selects default (0) immediately without reading.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        const sel = try qt.readChoice(&r, &aw.writer, "Choose recipe", &sections, 0, false);
        try std.testing.expectEqual(@as(usize, 0), sel.section_index);
        try std.testing.expectEqual(@as(usize, 0), sel.item_index);
        try std.testing.expectEqual(@as(usize, 0), sel.flat_index);
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);
    }

    // 2. TTY Enter picks default (0) and renders both sections + unavailable marker.
    {
        var r = std.Io.Reader.fixed("\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        const sel = try qt.readChoice(&r, &aw.writer, "Choose recipe", &sections, 0, true);
        try std.testing.expectEqual(@as(usize, 0), sel.flat_index);
        const out = aw.written();
        try std.testing.expect(std.mem.indexOf(u8, out, "Compatible recipes:") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "[1] metal/apple10 (default)") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "[2] metal/apple10@long-context") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "Non-compatible recipes:") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "[3] cuda/sm90 - endpoint: metal != cuda") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "[-] metal/apple10-nax [unavailable: missing attested feature nax]") != null);
    }

    // 3. TTY rejects unavailable choice 4, out-of-range 99, bad text, then accepts selectable 3.
    {
        var r = std.Io.Reader.fixed("4\n99\nfoo\n3\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        const sel = try qt.readChoice(&r, &aw.writer, "Choose recipe", &sections, 0, true);
        try std.testing.expectEqual(@as(usize, 1), sel.section_index);
        try std.testing.expectEqual(@as(usize, 0), sel.item_index);
        try std.testing.expectEqual(@as(usize, 2), sel.flat_index);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "unavailable: missing attested feature nax") != null);
    }
}

test "quickterm: formatStatusLine prints chain, values count, and available variants" {
    const gpa = std.testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    const chain = [_][]const u8{ "metal/default", "metal/apple10" };
    const variants = [_][]const u8{ "long-context", "low-mem" };
    try qt.formatStatusLine(&aw.writer, .{
        .tool = "qsrv",
        .device = "apple-m5-ultra-512",
        .backend = "metal",
        .chain = &chain,
        .values_set = 3,
        .available_variants = &variants,
    });
    try std.testing.expectEqualStrings(
        "qsrv: device=apple-m5-ultra-512 backend=metal chain=metal/default -> metal/apple10 values=3; variants available: long-context (--variant long-context), low-mem (--variant low-mem)\n",
        aw.written(),
    );
}

test "quickterm: readChoiceOptional with null default rejects empty Enter and requires explicit number" {
    const gpa = std.testing.allocator;
    const rows = [_]qt.ChoiceItem{
        .{ .label = "cuda/linux/x86_64", .detail = "no recipe (unsupported)", .selectable = true },
        .{ .label = "cuda/linux/arm64", .detail = "no recipe (unsupported)", .selectable = true },
    };
    const notes = [_]qt.ChoiceItem{
        .{ .label = "recipe: sm86-rtx-3090", .selectable = false, .unavailable_reason = "unsupported" },
    };
    const sections = [_]qt.ChoiceSection{
        .{ .heading = "Unsupported targets", .items = &rows },
        .{ .heading = "Recipes without OS/arch", .items = &notes },
    };

    // Non-TTY with null default fails closed instead of auto-selecting row 1.
    {
        var r = std.Io.Reader.fixed("");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectError(
            error.InvalidDefault,
            qt.readChoiceOptional(&r, &aw.writer, "Choose target", &sections, null, false),
        );
    }

    // Empty Enter repeats the prompt and never selects a row; explicit "2" selects row 2.
    {
        var r = std.Io.Reader.fixed("\n\n2\n");
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        const sel = try qt.readChoiceOptional(&r, &aw.writer, "Choose target", &sections, null, true);
        try std.testing.expectEqual(@as(usize, 0), sel.section_index);
        try std.testing.expectEqual(@as(usize, 1), sel.item_index);
        const out = aw.written();
        try std.testing.expect(std.mem.indexOf(u8, out, "(default)") == null);
        try std.testing.expect(std.mem.indexOf(u8, out, "Pick [1-2]: ") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "Please enter a number between 1 and 2.\n") != null);
    }
}

test "quickterm: readChoiceOrNone returns null on Enter without a default, and still takes a number or a default" {
    const gpa = std.testing.allocator;
    const rows = [_]qt.ChoiceItem{ .{ .label = "a" }, .{ .label = "b" } };
    const sections = [_]qt.ChoiceSection{.{ .heading = "Rows", .items = &rows }};
    const cases = [_]struct { input: []const u8, default: ?usize, want: ?usize }{
        .{ .input = "\n", .default = null, .want = null },
        .{ .input = "9\n2\n", .default = null, .want = 1 },
        .{ .input = "\n", .default = 1, .want = 1 },
    };
    for (cases) |c| {
        var r = std.Io.Reader.fixed(c.input);
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        const sel = try qt.readChoiceOrNone(&r, &aw.writer, "Choose", &sections, c.default);
        try std.testing.expectEqual(c.want, if (sel) |s| s.flat_index else null);
        try std.testing.expectEqual(c.default == null, std.mem.indexOf(u8, aw.written(), "Pick [1-2], or press Enter for none: ") != null);
    }
}

test "quickterm (#826 S1d golden): qpk backend menu and qsrv recipe menu share exact layout and canonical status-line format" {
    const gpa = std.testing.allocator;

    // 1. Golden menu layout: qpk backend menu (multi-GPU) vs qsrv recipe menu.
    {
        const qpk_gpu0 = [_]qt.ChoiceItem{
            .{ .label = "cuda", .detail = "device 0000:01:00.0 (NVIDIA GeForce RTX 3090)", .selectable = true },
        };
        const qpk_gpu1 = [_]qt.ChoiceItem{
            .{ .label = "rdna4", .detail = "device 0000:02:00.0 (AMD Radeon RX 9070 XT)", .selectable = true },
            .{ .label = "hip", .detail = "device 0000:02:00.0 (AMD Radeon RX 9070 XT)", .selectable = true },
        };
        const qpk_sections = [_]qt.ChoiceSection{
            .{ .heading = "0000:01:00.0 (NVIDIA GeForce RTX 3090)", .items = &qpk_gpu0 },
            .{ .heading = "0000:02:00.0 (AMD Radeon RX 9070 XT)", .items = &qpk_gpu1 },
        };

        var qpk_aw: std.Io.Writer.Allocating = .init(gpa);
        defer qpk_aw.deinit();
        try qt.renderChoices(&qpk_aw.writer, "Choose a device and backend", &qpk_sections, 0);
        const expected_qpk =
            \\Choose a device and backend
            \\  0000:01:00.0 (NVIDIA GeForce RTX 3090):
            \\    [1] cuda (default) - device 0000:01:00.0 (NVIDIA GeForce RTX 3090)
            \\  0000:02:00.0 (AMD Radeon RX 9070 XT):
            \\    [2] rdna4 - device 0000:02:00.0 (AMD Radeon RX 9070 XT)
            \\    [3] hip - device 0000:02:00.0 (AMD Radeon RX 9070 XT)
            \\
        ;
        try std.testing.expectEqualStrings(expected_qpk, qpk_aw.written());

        const qsrv_compat = [_]qt.ChoiceItem{
            .{ .label = "metal/apple10", .detail = "Apple10 NAX default", .selectable = true },
        };
        const qsrv_incompat = [_]qt.ChoiceItem{
            .{ .label = "metal/apple10-m5-ultra-512", .selectable = false, .unavailable_reason = "memory_gb: 128 != 512" },
        };
        const qsrv_sections = [_]qt.ChoiceSection{
            .{ .heading = "Compatible recipes", .items = &qsrv_compat },
            .{ .heading = "Incompatible recipes", .items = &qsrv_incompat },
        };
        var qsrv_aw: std.Io.Writer.Allocating = .init(gpa);
        defer qsrv_aw.deinit();
        try qt.renderChoices(&qsrv_aw.writer, "Choose a serving recipe", &qsrv_sections, 0);
        const expected_qsrv =
            \\Choose a serving recipe
            \\  Compatible recipes:
            \\    [1] metal/apple10 (default) - Apple10 NAX default
            \\  Incompatible recipes:
            \\    [-] metal/apple10-m5-ultra-512 [unavailable: memory_gb: 128 != 512]
            \\
        ;
        try std.testing.expectEqualStrings(expected_qsrv, qsrv_aw.written());
    }

    // 2. Canonical #826 S1d status-line format for qpk (with overlay note) and qsrv.
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qt.formatStatusLine(&aw.writer, .{
            .tool = "qpk",
            .gpu_family = "apple10",
            .chip = "Apple M5 Max",
            .origin = "probed",
            .backend = "metal",
            .overlay_note = "project overlay ./quickdevice.yaml removed metal4",
        });
        try std.testing.expectEqualStrings(
            "qpk: device apple10 \"Apple M5 Max\" (probed), backend metal (project overlay ./quickdevice.yaml removed metal4)\n",
            aw.written(),
        );
    }
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        const chain = [_][]const u8{ "metal/default", "metal/apple10" };
        try qt.formatStatusLine(&aw.writer, .{
            .tool = "qsrv",
            .gpu_family = "apple10",
            .chip = "Apple M5 Max",
            .origin = "probed",
            .backend = "metal",
            .chain = &chain,
            .values_set = 4,
        });
        try std.testing.expectEqualStrings(
            "qsrv: device apple10 \"Apple M5 Max\" (probed), backend metal; chain=metal/default -> metal/apple10 values=4\n",
            aw.written(),
        );
    }
}
