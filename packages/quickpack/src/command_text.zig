// SPDX-License-Identifier: Apache-2.0
//! Single owner of the text of a `qpk` command in a message (#2090). The packages of the user need
//! `-g`: without it the command works on the project, or finds none. The name of a command, and
//! whether it takes `-g`, come from the table of the parser. The lint row QPK-CMD-2 refuses a command
//! that is written by hand.

const std = @import("std");
const cli_args = @import("cli_args.zig");
const home_env = @import("home_env.zig");

/// Which packages a message is about: those of the project, or the user's own.
pub const Scope = enum {
    project,
    user,

    /// `global` is `-g` on the command line. `applies` is the answer of `home_env.projectFolder`, or
    /// null for a command that stays in its folder.
    pub fn of(global: bool, applies: ?home_env.ProjectFolder) Scope {
        if (global) return .user;
        const folder = applies orelse return .project;
        return if (folder == .user) .user else .project;
    }
};

pub const Command = struct {
    id: cli_args.CommandId,
    /// The words after the command and its `-g`. An empty word is left out.
    args: []const []const u8 = &.{},
};

/// Prints with `{f}`: the commands between backticks.
pub const Text = struct {
    /// Null: the caller does not know it. Then the text says when to add `-g`.
    scope: ?Scope,
    commands: []const Command,
    quoted: bool = true,
    separator: []const u8 = " && ",

    /// Without the backticks, for a line that somebody copies into a shell.
    pub fn bare(self: Text) Text {
        var plain = self;
        plain.quoted = false;
        return plain;
    }

    pub fn format(self: Text, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var unsure = false;
        if (self.quoted) try w.writeByte('`');
        for (self.commands, 0..) |command, i| {
            if (i > 0) try w.writeAll(self.separator);
            try w.writeAll("qpk");
            const found = find(command.id);
            if (found.parent) |parent| try w.print(" {s}", .{parent.name});
            try w.print(" {s}", .{found.spec.name});
            if (takesGlobal(found.spec)) {
                if (self.scope == .user) try w.writeAll(" -g");
                if (self.scope == null) unsure = true;
            }
            for (command.args) |arg| if (arg.len > 0) try w.print(" {s}", .{arg});
        }
        if (self.quoted) try w.writeByte('`');
        if (unsure) try w.writeAll(" (add -g for packages installed for the user)");
    }
};

pub fn text(scope: ?Scope, commands: []const Command) Text {
    return .{ .scope = scope, .commands = commands };
}

const Found = struct { spec: *const cli_args.Spec, parent: ?*const cli_args.Spec = null };

fn find(id: cli_args.CommandId) Found {
    for (&cli_args.COMMANDS) |*spec| {
        if (spec.id == id) return .{ .spec = spec };
        for (spec.sub) |*sub| if (sub.id == id) return .{ .spec = sub, .parent = spec };
    }
    return .{ .spec = &cli_args.SHORTHAND_SPEC };
}

/// `qpk config set` and `qpk skill install` have a `--global` too. It is another one, without `-g`.
fn takesGlobal(spec: *const cli_args.Spec) bool {
    for (spec.flags) |flag| {
        const short = flag.short orelse continue;
        if (std.mem.eql(u8, flag.name, "--global") and std.mem.eql(u8, short, "-g")) return true;
    }
    return false;
}

/// The parser reads the text of the command back: the same command, positionals and flag, and `-g` if
/// the table has it.
fn expectReadBack(command: Command, positionals: usize, flag: ?[]const u8) !void {
    const gpa = std.testing.allocator;
    const found = find(command.id);
    for ([_]Scope{ .project, .user }) |scope| {
        const line = try std.fmt.allocPrint(gpa, "{f}", .{text(scope, &.{command}).bare()});
        defer gpa.free(line);
        errdefer std.debug.print("{s}\n", .{line});
        var tokens: std.ArrayList([]const u8) = .empty;
        defer tokens.deinit(gpa);
        var words = std.mem.tokenizeScalar(u8, line, ' ');
        while (words.next()) |word| try tokens.append(gpa, word);
        try std.testing.expectEqualStrings("qpk", tokens.items[0]);
        const top = cli_args.lookupCommand(tokens.items[1]) orelse return error.UnknownCommand;
        var parsed = try cli_args.parseDispatch(gpa, top, tokens.items[2..], null);
        defer parsed.deinit(gpa);
        try std.testing.expectEqual(command.id, parsed.spec.id);
        try std.testing.expectEqual(positionals, parsed.positionals.items.len);
        if (flag) |name| try std.testing.expect(parsed.has(name));
        // The parser refuses `-g` where the table has none, so this is what the table says.
        try std.testing.expectEqual(scope == .user and takesGlobal(found.spec), parsed.has("--global"));
    }
}

test "command_text: the parser reads each command back, with the scope of the message" {
    // Not commands that a message can tell somebody to run.
    const not_commands = [_]cli_args.CommandId{ .help, .version, .patch_group, .skill_group, .store_group, .config_group, .trust_group, .script_shorthand };
    var with_g: usize = 0;
    for (std.enums.values(cli_args.CommandId)) |id| {
        errdefer std.debug.print("command {t}\n", .{id});
        const found = find(id);
        if (std.mem.indexOfScalar(cli_args.CommandId, &not_commands, id) != null) continue;
        // An id that is in no table must be on the list above.
        try std.testing.expectEqual(id, found.spec.id);
        try std.testing.expectEqual(@as(usize, 0), found.spec.sub.len);

        const args: []const []const u8 = &.{ "a", "b" };
        const min = found.spec.positionals.min;
        try expectReadBack(.{ .id = id, .args = args[0..min] }, min, null);
        if (takesGlobal(found.spec)) with_g += 1;
    }
    try std.testing.expect(with_g > 15);
}

test "command_text: the parser reads back the commands with flags that messages print" {
    for ([_]struct { Command, usize, []const u8 }{
        .{ .{ .id = .approve, .args = &.{ "--update", "x" } }, 1, "--update" },
        .{ .{ .id = .update, .args = &.{ "--from-source", "x" } }, 1, "--from-source" },
        .{ .{ .id = .lock, .args = &.{"--from-source"} }, 0, "--from-source" },
        .{ .{ .id = .lock, .args = &.{ "--device", "<profile>" } }, 0, "--device" },
        .{ .{ .id = .install, .args = &.{"--frozen"} }, 0, "--frozen" },
        .{ .{ .id = .install, .args = &.{"--allow-builds"} }, 0, "--allow-builds" },
        .{ .{ .id = .install, .args = &.{ "--weight", "<name>" } }, 0, "--weight" },
        .{ .{ .id = .add, .args = &.{ "--no-install", "x" } }, 1, "--no-install" },
        .{ .{ .id = .add, .args = &.{ "hf://<org>/<repo>", "--name", "x" } }, 1, "--name" },
        .{ .{ .id = .path, .args = &.{ "x", "--from", "<parent>" } }, 1, "--from" },
        .{ .{ .id = .notices, .args = &.{"--write"} }, 0, "--write" },
        .{ .{ .id = .citations, .args = &.{"--write"} }, 0, "--write" },
        .{ .{ .id = .publish, .args = &.{"--apply"} }, 0, "--apply" },
        .{ .{ .id = .trust_remove, .args = &.{ "o", "--fingerprint", "<SHA256:...>" } }, 1, "--fingerprint" },
    }) |row| try expectReadBack(row[0], row[1], row[2]);
}

test "command_text: the words of a message" {
    for ([_]struct { Scope, []const Command, []const u8 }{
        .{ .project, &.{ .{ .id = .lock }, .{ .id = .install } }, "`qpk lock && qpk install`" },
        .{ .user, &.{ .{ .id = .lock }, .{ .id = .install } }, "`qpk lock -g && qpk install -g`" },
        .{ .user, &.{.{ .id = .install, .args = &.{ "--weight", "pack" } }}, "`qpk install -g --weight pack`" },
        .{ .user, &.{.{ .id = .recover }}, "`qpk recover -g`" },
        .{ .user, &.{.{ .id = .remove, .args = &.{""} }}, "`qpk remove -g`" },
        .{ .user, &.{ .{ .id = .gc }, .{ .id = .store_gc } }, "`qpk gc -g && qpk store gc`" },
        // These have no `-g`.
        .{ .user, &.{.{ .id = .config_set, .args = &.{ "publish.sign", "true" } }}, "`qpk config set publish.sign true`" },
        .{ .user, &.{.{ .id = .skill_install }}, "`qpk skill install`" },
        .{ .user, &.{.{ .id = .trust_add, .args = &.{ "owner", "<key>" } }}, "`qpk trust add owner <key>`" },
        .{ .user, &.{.{ .id = .publish, .args = &.{"--apply"} }}, "`qpk publish --apply`" },
    }) |row| {
        try std.testing.expectFmt(row[2], "{f}", .{text(row[0], row[1])});
        try std.testing.expectFmt(row[2][1 .. row[2].len - 1], "{f}", .{text(row[0], row[1]).bare()});
    }
    var either = text(.user, &.{ .{ .id = .uninstall, .args = &.{ "--weight", "pack" } }, .{ .id = .store_gc } });
    either.separator = "; ";
    try std.testing.expectFmt("qpk uninstall -g --weight pack; qpk store gc", "{f}", .{either.bare()});
}

test "command_text: -g, a project, and a folder without one" {
    try std.testing.expectEqual(Scope.user, Scope.of(true, .here));
    try std.testing.expectEqual(Scope.user, Scope.of(true, null));
    try std.testing.expectEqual(Scope.project, Scope.of(false, .here));
    try std.testing.expectEqual(Scope.user, Scope.of(false, .{ .user = null }));
    try std.testing.expectEqual(Scope.project, Scope.of(false, null));
}
