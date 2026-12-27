// SPDX-License-Identifier: Apache-2.0

//! Shared zero-dependency terminal UI for Quicksilver CLIs (`qsrv`, `qpk`).
//!
//! Single owner of:
//! - Multi-section numbered choice menus (`renderChoices`, `readChoice`), supporting
//!   compatible/non-compatible sections, default selection on Enter, unselectable items
//!   with reasons (e.g. missing attested hardware features), and non-blocking non-TTY auto-select.
//! - Startup status line formatting (`formatStatusLine`) including available `--variant` flags.

const std = @import("std");
const builtin = @import("builtin");

/// Returns true iff POSIX file descriptor `fd` refers to a terminal (TTY).
pub fn isTty(fd: std.posix.fd_t) bool {
    if (comptime builtin.os.tag == .windows) return false;
    return std.c.isatty(fd) != 0;
}

/// Returns true iff standard input (fd 0) is attached to an interactive terminal.
pub fn stdinIsTty() bool {
    return isTty(std.Io.File.stdin().handle);
}

pub const ChoiceItem = struct {
    label: []const u8,
    detail: ?[]const u8 = null,
    selectable: bool = true,
    unavailable_reason: ?[]const u8 = null,
};

pub const ChoiceSection = struct {
    heading: []const u8,
    items: []const ChoiceItem,
};

pub const ChoiceSelection = struct {
    section_index: usize,
    item_index: usize,
    /// 0-based index across all items in `sections` in order.
    flat_index: usize,
};

pub const StatusLine = struct {
    tool: []const u8 = "qsrv",
    device: []const u8 = "",
    /// Canonical #826 S1d fields (`<tool>: device <family> "<chip>" (<origin>), backend <b>; ...`).
    /// When any of `gpu_family`, `chip`, or `origin` is non-empty, `formatStatusLine` emits the
    /// canonical `<tool>: device <family> "<chip>" (<origin>), backend <b>...` format.
    gpu_family: []const u8 = "",
    chip: []const u8 = "",
    origin: []const u8 = "",
    backend: []const u8 = "",
    /// Optional overlay-change note appended in parentheses (e.g. `"project overlay ./quickdevice.yaml removed metal4"`).
    overlay_note: []const u8 = "",
    /// Optional trailing detail after `; ` (e.g. `"no usable GPU backend; using cpu"`).
    detail: []const u8 = "",
    chain: []const []const u8 = &.{},
    values_set: usize = 0,
    available_variants: []const []const u8 = &.{},
};

pub const ReadChoiceError = error{
    NoSelectableChoices,
    InvalidDefault,
    EndOfStream,
    ReadFailed,
    WriteFailed,
};

/// Map a 0-based flat item index across `sections` to `(section_index, item_index)`.
pub fn resolveFlatIndex(sections: []const ChoiceSection, flat_index: usize) ?ChoiceSelection {
    var cur: usize = 0;
    for (sections, 0..) |sec, si| {
        if (flat_index < cur + sec.items.len) {
            return .{
                .section_index = si,
                .item_index = flat_index - cur,
                .flat_index = flat_index,
            };
        }
        cur += sec.items.len;
    }
    return null;
}

/// Render a multi-section choice menu to `writer`.
/// Every item across sections gets a 1-based flat number (`1..N`) when selectable,
/// or `[-]` when `selectable == false`. When `default_index` is non-null, that 0-based
/// flat index is tagged `(default)`.
pub fn renderChoicesOptional(
    writer: *std.Io.Writer,
    title: []const u8,
    sections: []const ChoiceSection,
    default_index: ?usize,
) std.Io.Writer.Error!void {
    if (title.len > 0) {
        try writer.print("{s}\n", .{title});
    }
    var flat: usize = 0;
    for (sections) |sec| {
        if (sec.items.len == 0) continue;
        if (sec.heading.len > 0) {
            try writer.print("  {s}:\n", .{sec.heading});
        }
        for (sec.items) |item| {
            const is_default = if (default_index) |di| (flat == di and item.selectable) else false;
            if (item.selectable) {
                try writer.print("    [{d}] {s}", .{ flat + 1, item.label });
                if (is_default) {
                    try writer.writeAll(" (default)");
                }
                if (item.detail) |d| {
                    if (d.len > 0) {
                        try writer.print(" - {s}", .{d});
                    }
                }
                try writer.writeAll("\n");
            } else {
                try writer.print("    [-] {s} [unavailable", .{item.label});
                if (item.unavailable_reason) |r| {
                    if (r.len > 0) {
                        try writer.print(": {s}", .{r});
                    }
                } else if (item.detail) |d| {
                    if (d.len > 0) {
                        try writer.print(": {s}", .{d});
                    }
                }
                try writer.writeAll("]\n");
            }
            flat += 1;
        }
    }
}

/// Render a multi-section choice menu to `writer` with a required `default_index`.
pub fn renderChoices(
    writer: *std.Io.Writer,
    title: []const u8,
    sections: []const ChoiceSection,
    default_index: usize,
) std.Io.Writer.Error!void {
    return renderChoicesOptional(writer, title, sections, default_index);
}

/// Prompt for a choice from `sections` on a TTY.
/// - When `default_index` is non-null: empty Enter selects `default_index`, and
///   `is_tty == false` auto-selects `default_index` without reading `reader`.
/// - When `default_index` is null: an explicit number is required (empty Enter repeats
///   the prompt and never selects a row), and `is_tty == false` fails closed with
///   `error.InvalidDefault`.
pub fn readChoiceOptional(
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
    title: []const u8,
    sections: []const ChoiceSection,
    default_index: ?usize,
    is_tty: bool,
) ReadChoiceError!ChoiceSelection {
    return (try promptChoice(reader, writer, title, sections, default_index, is_tty, .ask_again)) orelse unreachable;
}

/// Prompt for a choice from `sections` on a TTY. Empty Enter selects `default_index`;
/// when `default_index` is null, empty Enter returns null and selects no row.
pub fn readChoiceOrNone(
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
    title: []const u8,
    sections: []const ChoiceSection,
    default_index: ?usize,
) ReadChoiceError!?ChoiceSelection {
    return promptChoice(reader, writer, title, sections, default_index, true, .choose_none);
}

/// Returns null only with `.choose_none` and a null `default_index`.
fn promptChoice(
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
    title: []const u8,
    sections: []const ChoiceSection,
    default_index: ?usize,
    is_tty: bool,
    enter_without_default: enum { ask_again, choose_none },
) ReadChoiceError!?ChoiceSelection {
    var total_items: usize = 0;
    var selectable_count: usize = 0;
    var max_selectable_num: usize = 0;
    for (sections) |sec| {
        for (sec.items) |it| {
            total_items += 1;
            if (it.selectable) {
                selectable_count += 1;
                max_selectable_num = total_items;
            }
        }
    }
    if (selectable_count == 0) return error.NoSelectableChoices;

    const default_sel_opt: ?ChoiceSelection = if (default_index) |di| blk_def: {
        const sel = resolveFlatIndex(sections, di) orelse return error.InvalidDefault;
        if (!sections[sel.section_index].items[sel.item_index].selectable) {
            return error.InvalidDefault;
        }
        break :blk_def sel;
    } else null;

    if (!is_tty) {
        return default_sel_opt orelse return error.InvalidDefault;
    }

    renderChoicesOptional(writer, title, sections, default_index) catch return error.WriteFailed;

    while (true) {
        if (default_index) |di| {
            writer.print("Select [1-{d}] (default {d}): ", .{ total_items, di + 1 }) catch return error.WriteFailed;
        } else switch (enter_without_default) {
            .ask_again => writer.print("Pick [1-{d}]: ", .{max_selectable_num}) catch return error.WriteFailed,
            .choose_none => writer.print("Pick [1-{d}], or press Enter for none: ", .{max_selectable_num}) catch return error.WriteFailed,
        }
        writer.flush() catch return error.WriteFailed;

        const raw_line = reader.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                _ = reader.discardDelimiterInclusive('\n') catch |derr| switch (derr) {
                    error.EndOfStream => return error.EndOfStream,
                    else => return error.ReadFailed,
                };
                writer.writeAll("Input too long; enter a choice number.\n") catch return error.WriteFailed;
                continue;
            },
            else => return error.ReadFailed,
        } orelse return error.EndOfStream;

        const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
        if (trimmed.len == 0) {
            if (default_sel_opt) |default_sel| {
                return default_sel;
            }
            if (enter_without_default == .choose_none) return null;
            writer.print("Please enter a number between 1 and {d}.\n", .{max_selectable_num}) catch return error.WriteFailed;
            continue;
        }

        const parsed = std.fmt.parseInt(usize, trimmed, 10) catch {
            writer.print("Invalid choice '{s}'; enter a number between 1 and {d}.\n", .{ trimmed, max_selectable_num }) catch return error.WriteFailed;
            continue;
        };
        if (parsed == 0 or parsed > total_items) {
            writer.print("Choice {d} is out of range (1..{d}).\n", .{ parsed, max_selectable_num }) catch return error.WriteFailed;
            continue;
        }

        const sel = resolveFlatIndex(sections, parsed - 1) orelse return error.InvalidDefault;
        const item = sections[sel.section_index].items[sel.item_index];
        if (!item.selectable) {
            if (item.unavailable_reason) |r| {
                writer.print("Choice {d} ({s}) is unavailable: {s}\n", .{ parsed, item.label, r }) catch return error.WriteFailed;
            } else {
                writer.print("Choice {d} ({s}) is unavailable.\n", .{ parsed, item.label }) catch return error.WriteFailed;
            }
            continue;
        }
        return sel;
    }
}

/// Prompt for a choice from `sections` on a TTY, or auto-select `default_index` immediately
/// when `is_tty == false` without reading from `reader` or blocking.
pub fn readChoice(
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
    title: []const u8,
    sections: []const ChoiceSection,
    default_index: usize,
    is_tty: bool,
) ReadChoiceError!ChoiceSelection {
    return readChoiceOptional(reader, writer, title, sections, default_index, is_tty);
}

/// Format the single-line startup summary shared by `qsrv` and `qpk`.
/// - Canonical #826 S1d form (when `gpu_family`/`chip`/`origin` is populated):
///   `qpk: device apple10 "Apple M5 Max" (probed), backend metal (project overlay ./quickdevice.yaml removed metal4)`
/// - Compact chain form (when only `device`/`backend`/`chain` are populated):
///   `qsrv: device=apple-m5-ultra-512 backend=metal chain=default -> apple10 values=3; variants available: long-context (--variant long-context)`
pub fn formatStatusLine(writer: *std.Io.Writer, status: StatusLine) std.Io.Writer.Error!void {
    const use_canonical = status.gpu_family.len > 0 or status.chip.len > 0 or status.origin.len > 0;
    if (use_canonical) {
        const family = if (status.gpu_family.len > 0)
            status.gpu_family
        else if (status.device.len > 0)
            status.device
        else
            "unknown";
        try writer.print("{s}: device {s}", .{ status.tool, family });
        if (status.chip.len > 0) {
            try writer.print(" \"{s}\"", .{status.chip});
        }
        if (status.origin.len > 0) {
            try writer.print(" ({s})", .{status.origin});
        }
        try writer.print(", backend {s}", .{status.backend});
        if (status.overlay_note.len > 0) {
            try writer.print(" ({s})", .{status.overlay_note});
        }
        if (status.chain.len > 0) {
            try writer.writeAll("; chain=");
            for (status.chain, 0..) |name, i| {
                if (i > 0) try writer.writeAll(" -> ");
                try writer.writeAll(name);
            }
            if (status.values_set > 0) {
                try writer.print(" values={d}", .{status.values_set});
            }
        }
        if (status.detail.len > 0) {
            try writer.print("; {s}", .{status.detail});
        }
        if (status.available_variants.len > 0) {
            try writer.writeAll("; variants available: ");
            for (status.available_variants, 0..) |v, i| {
                if (i > 0) try writer.writeAll(", ");
                try writer.print("{s} (--variant {s})", .{ v, v });
            }
        }
        try writer.writeAll("\n");
        return;
    }

    try writer.print("{s}: device={s} backend={s} chain=", .{
        status.tool,
        status.device,
        status.backend,
    });
    if (status.chain.len == 0) {
        try writer.writeAll("none");
    } else {
        for (status.chain, 0..) |name, i| {
            if (i > 0) try writer.writeAll(" -> ");
            try writer.writeAll(name);
        }
    }
    try writer.print(" values={d}", .{status.values_set});
    if (status.overlay_note.len > 0) {
        try writer.print(" ({s})", .{status.overlay_note});
    }
    if (status.detail.len > 0) {
        try writer.print("; {s}", .{status.detail});
    }
    if (status.available_variants.len > 0) {
        try writer.writeAll("; variants available: ");
        for (status.available_variants, 0..) |v, i| {
            if (i > 0) try writer.writeAll(", ");
            try writer.print("{s} (--variant {s})", .{ v, v });
        }
    }
    try writer.writeAll("\n");
}
