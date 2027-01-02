// SPDX-License-Identifier: Apache-2.0
//! Single owner of the text of a `qpk` command in a message (#2090). A printed command repeats the
//! invocation that printed it: the scope (`-g` for the packages of the user), and each option of the
//! running command that the table of the parser marks with `carry`, if the printed command takes it. A
//! site changes an option only through a named override of `Invocation`. The lint rows QPK-CMD-2 and
//! QPK-CMD-5 refuse a command, or a carried option, that is written by hand.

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

/// One option of the running command. `value` is null for a switch.
pub const Carried = struct {
    flag: []const u8,
    value: ?[]const u8 = null,
};

/// The switches that a site can set; set, they are printed once, whatever the running command had.
pub const Switches = struct {
    from_source: ?bool = null,
};

pub const Switch = std.meta.FieldEnum(Switches);

fn switchFlag(comptime s: Switch) []const u8 {
    return switch (s) {
        .from_source => "--from-source",
    };
}

/// What a printed command takes from the running one. Plain data: `main` copies it into memory that lives
/// as long as the process, because the last message comes after the command line is freed.
pub const Invocation = struct {
    /// Null: the caller does not know it. Then the text says when to add `-g`.
    scope: ?Scope,
    /// The options of the running command whose flag has `carry`, in the order of the command line.
    carried: []const Carried = &.{},
    /// The running command only reads the packages: licenses, notices, citations, scan, verify, publish.
    reads_only: bool = false,
    /// `reads_only`, for a target that is not this computer's. A printed
    /// install would replace the working store with that target, so the text only locks it.
    guard_store: bool = false,
    /// The folder of the package that `qpk publish` checks, when it is not the current folder.
    folder: ?[]const u8 = null,
    switches: Switches = .{},
    /// Set: the target is `--device` with this value, in place of the carried target.
    device: ?[]const u8 = null,
    /// False for another scope: the target and `--local` are those of the other packages.
    keeps_target: bool = true,

    pub fn with(self: Invocation, comptime s: Switch) Invocation {
        var out = self;
        @field(out.switches, @tagName(s)) = true;
        return out;
    }

    /// For a template that names another device.
    pub fn withDevice(self: Invocation, template: []const u8) Invocation {
        var out = self;
        out.device = template;
        return out;
    }

    /// A command for the other packages: the project's, or the user's own.
    pub fn forScope(self: Invocation, scope: Scope) Invocation {
        var out = self;
        out.scope = scope;
        out.keeps_target = false;
        out.guard_store = false;
        out.folder = null;
        return out;
    }

    /// For `qsrv`, which runs `qpk` for its own backend: that backend is the carried target. `memory` holds
    /// the option as long as the invocation is used.
    pub fn ofBackend(scope: Scope, endpoint: ?[]const u8, memory: *[1]Carried) Invocation {
        const ep = endpoint orelse return .{ .scope = scope };
        if (ep.len == 0) return .{ .scope = scope };
        memory.* = .{.{ .flag = "--endpoint", .value = ep }};
        return .{ .scope = scope, .carried = memory };
    }

    pub fn textOf(self: Invocation, commands: []const Command) Text {
        return .{ .invocation = self, .commands = commands };
    }
};

pub const Command = struct {
    id: cli_args.CommandId,
    /// The words after the command and its carried options. An empty word is left out.
    args: []const []const u8 = &.{},
};

/// Prints with `{f}`: the commands between backticks.
pub const Text = struct {
    invocation: Invocation,
    commands: []const Command,
    quoted: bool = true,
    separator: []const u8 = " && ",

    /// Without the backticks, for a line that somebody copies into a shell.
    pub fn bare(self: Text) Text {
        var plain_text = self;
        plain_text.quoted = false;
        return plain_text;
    }

    pub fn format(self: Text, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const inv = self.invocation;
        const lock_only: []const Command = &.{.{ .id = .lock }};
        const commands = if (inv.guard_store and touchesStore(self.commands)) lock_only else self.commands;
        var unsure = false;
        if (self.quoted) try w.writeByte('`');
        if (inv.folder) |folder| if (commands.len > 0 and flagOf(find(commands[0].id).spec, "--folder") == null) {
            try w.writeAll("cd ");
            try writeWord(w, &.{folder});
            try w.writeAll(" && ");
        };
        for (commands, 0..) |command, i| {
            if (i > 0) try w.writeAll(self.separator);
            try w.writeAll("qpk");
            const found = find(command.id);
            if (found.parent) |parent| try w.print(" {s}", .{parent.name});
            try w.print(" {s}", .{found.spec.name});
            if (found.spec.takesGlobal()) {
                if (inv.scope == .user) try w.writeAll(" -g");
                if (inv.scope == null) unsure = true;
            }
            try writeCarried(w, found.spec, command.args, inv);
            try writeArgs(w, found.spec, command.args);
        }
        if (self.quoted) try w.writeByte('`');
        if (unsure) try w.writeAll(" (add -g for packages installed for the user)");
    }
};

/// A text without carried options: for the name of the running command, and for a command that does not
/// repeat the running one.
pub fn text(scope: ?Scope, commands: []const Command) Text {
    return (Invocation{ .scope = scope }).textOf(commands);
}

fn touchesStore(commands: []const Command) bool {
    for (commands) |command| if (command.id == .install or command.id == .clean) return true;
    return false;
}

fn isTarget(flag: []const u8) bool {
    return std.mem.eql(u8, flag, "--endpoint") or std.mem.eql(u8, flag, "--device");
}

fn flagOf(spec: *const cli_args.Spec, name: []const u8) ?cli_args.Flag {
    for (spec.flags) |flag| if (std.mem.eql(u8, flag.name, name)) return flag;
    return null;
}

/// The site names this option itself, so its value wins.
fn named(args: []const []const u8, flag: []const u8) bool {
    for (args) |arg| {
        if (std.mem.eql(u8, arg, flag)) return true;
        if (arg.len > flag.len and std.mem.startsWith(u8, arg, flag) and arg[flag.len] == '=') return true;
    }
    return false;
}

fn carries(spec: *const cli_args.Spec, args: []const []const u8, flag: []const u8) bool {
    const found = flagOf(spec, flag) orelse return false;
    return found.carry and !named(args, flag);
}

fn writeCarried(w: *std.Io.Writer, spec: *const cli_args.Spec, args: []const []const u8, inv: Invocation) std.Io.Writer.Error!void {
    for (inv.carried) |option| {
        if (!carries(spec, args, option.flag)) continue;
        if (!inv.keeps_target and (isTarget(option.flag) or std.mem.eql(u8, option.flag, "--local"))) continue;
        if (inv.device != null and isTarget(option.flag)) continue;
        var switched = false;
        inline for (comptime std.enums.values(Switch)) |s| {
            if (@field(inv.switches, @tagName(s)) != null and std.mem.eql(u8, option.flag, switchFlag(s))) switched = true;
        }
        if (switched) continue;
        try writeOption(w, option.flag, option.value);
    }
    if (inv.device) |device| if (carries(spec, args, "--device")) try writeOption(w, "--device", device);
    inline for (comptime std.enums.values(Switch)) |s| {
        if (@field(inv.switches, @tagName(s))) |on| if (on and carries(spec, args, switchFlag(s))) try writeOption(w, switchFlag(s), null);
    }
}

fn writeOption(w: *std.Io.Writer, flag: []const u8, value: ?[]const u8) std.Io.Writer.Error!void {
    try w.writeByte(' ');
    const v = value orelse return w.writeAll(flag);
    // The parser takes a value that starts with `-` only in this form.
    if (v.len > 0 and v[0] == '-') return writeWord(w, &.{ flag, "=", v });
    try w.writeAll(flag);
    try w.writeByte(' ');
    try writeWord(w, &.{v});
}

fn writeArgs(w: *std.Io.Writer, spec: *const cli_args.Spec, args: []const []const u8) std.Io.Writer.Error!void {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (arg.len == 0) continue;
        const takes_value = if (flagOf(spec, arg)) |flag| flag.value == .required else false;
        if (takes_value and i + 1 < args.len) {
            try writeOption(w, arg, args[i + 1]);
            i += 1;
            continue;
        }
        try w.writeByte(' ');
        try writeWord(w, &.{arg});
    }
}

/// A word that the user fills in, such as `<name>` or `hf://<org>/<repo>`, stays as it is.
fn isPlaceholder(word: []const u8) bool {
    const open = std.mem.indexOfScalar(u8, word, '<') orelse return false;
    if (std.mem.indexOfScalarPos(u8, word, open, '>') == null) return false;
    for (word) |c| if (std.ascii.isWhitespace(c) or c == '\'' or c == '"' or c == '`' or c == '$') return false;
    return true;
}

fn plain(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "-_./:=@%+,", c) != null;
}

fn allPlain(parts: []const []const u8) bool {
    var len: usize = 0;
    for (parts) |part| {
        len += part.len;
        for (part) |c| if (!plain(c)) return false;
    }
    return len > 0;
}

/// The one quoting of a word for a POSIX shell: in single quotes when it has another character than the
/// `plain` ones. `parts` are written as one word.
fn writeWord(w: *std.Io.Writer, parts: []const []const u8) std.Io.Writer.Error!void {
    if (allPlain(parts) or (parts.len == 1 and isPlaceholder(parts[0]))) {
        for (parts) |part| try w.writeAll(part);
        return;
    }
    try w.writeByte('\'');
    for (parts) |part| for (part) |c| {
        if (c == '\'') try w.writeAll("'\\''") else try w.writeByte(c);
    };
    try w.writeByte('\'');
}

const Found = struct { spec: *const cli_args.Spec, parent: ?*const cli_args.Spec = null };

fn find(id: cli_args.CommandId) Found {
    for (&cli_args.COMMANDS) |*spec| {
        if (spec.id == id) return .{ .spec = spec };
        for (spec.sub) |*sub| if (sub.id == id) return .{ .spec = sub, .parent = spec };
    }
    return .{ .spec = &cli_args.SHORTHAND_SPEC };
}

/// The words of a line as a POSIX shell splits them, for the forms that `writeWord` writes. A character
/// that the shell would read as more than a letter, outside quotes, is an error.
fn shellWords(a: std.mem.Allocator, line: []const u8) ![]const []const u8 {
    var words: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (words.items) |done| a.free(done);
        words.deinit(a);
    }
    var word: std.ArrayList(u8) = .empty;
    defer word.deinit(a);
    var in_word = false;
    var i: usize = 0;
    while (i <= line.len) {
        if (i == line.len or line[i] == ' ') {
            if (in_word) {
                const done = try word.toOwnedSlice(a);
                words.append(a, done) catch |err| {
                    a.free(done);
                    return err;
                };
            }
            in_word = false;
            i += 1;
            continue;
        }
        const c = line[i];
        in_word = true;
        switch (c) {
            '\'' => {
                const end = std.mem.indexOfScalarPos(u8, line, i + 1, '\'') orelse return error.UnclosedQuote;
                try word.appendSlice(a, line[i + 1 .. end]);
                i = end + 1;
            },
            '\\' => {
                if (i + 1 >= line.len) return error.TrailingBackslash;
                try word.append(a, line[i + 1]);
                i += 2;
            },
            '"', '`', '$', '>', '<', '|', '&', ';', '(', ')', '*', '?', '~', '^', '#' => return error.UnquotedShellCharacter,
            else => {
                try word.append(a, c);
                i += 1;
            },
        }
    }
    return words.toOwnedSlice(a);
}

test "error-path: shellWords" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(gate: std.mem.Allocator) !void {
            const words = try shellWords(gate, "qpk 'a b'\\' c");
            defer {
                for (words) |one| gate.free(one);
                gate.free(words);
            }
            try std.testing.expectEqual(@as(usize, 3), words.len);
            try std.testing.expectEqualStrings("a b'", words[1]);
        }
    }.body, .{});
    try std.testing.expect(runs >= 3);
    try std.testing.expectError(error.UnquotedShellCharacter, shellWords(std.testing.allocator, "qpk a>b"));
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
        try std.testing.expectEqual(scope == .user and found.spec.takesGlobal(), parsed.has("--global"));
    }
}

/// Not commands that a message can tell somebody to run.
const not_commands = [_]cli_args.CommandId{ .help, .version, .patch_group, .skill_group, .store_group, .config_group, .trust_group, .key_group, .registry_group, .script_shorthand };

test "command_text: the parser reads each command back, with the scope of the message" {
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
        if (found.spec.takesGlobal()) with_g += 1;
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
        .{ .{ .id = .registry_add, .args = &.{ "--key", "k", "o/r" } }, 1, "--key" },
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

test "command_text: a printed command repeats the options of the running one" {
    const cuda: Invocation = .{ .scope = .project, .carried = &.{
        .{ .flag = "--endpoint", .value = "cuda" },
        .{ .flag = "--from-source" },
        .{ .flag = "--name", .value = "tool" },
        .{ .flag = "--build", .value = "echo it's > out" },
        .{ .flag = "--local" },
    } };
    const build = "--build 'echo it'\\''s > out'";
    for ([_]struct { Invocation, []const Command, []const u8 }{
        .{ cuda, &.{ .{ .id = .lock }, .{ .id = .install } }, "qpk lock --endpoint cuda --from-source --local && qpk install --endpoint cuda --from-source --local" },
        // The name and the build of `qpk add` go to its approval, in quotes for the shell.
        .{ cuda, &.{ .{ .id = .approve, .args = &.{"path:/p"} }, .{ .id = .add, .args = &.{"path:/p"} } }, "qpk approve --endpoint cuda --from-source --name tool " ++ build ++ " --local path:/p && " ++
            "qpk add --endpoint cuda --from-source --name tool " ++ build ++ " --local path:/p" },
        // The value of the site wins.
        .{ cuda, &.{.{ .id = .add, .args = &.{ "<spec>", "--name", "<other-name>" } }}, "qpk add --endpoint cuda --from-source " ++ build ++ " --local <spec> --name <other-name>" },
        .{ cuda.withDevice("<profile>"), &.{.{ .id = .lock }}, "qpk lock --from-source --local --device <profile>" },
        .{ cuda.forScope(.user), &.{.{ .id = .install, .args = &.{"x"} }}, "qpk install -g --from-source x" },
        // `--local` of `qpk config set` is another option.
        .{ cuda, &.{.{ .id = .config_set, .args = &.{ "publish.sign", "true" } }}, "qpk config set publish.sign true" },
        // A value that starts with `-`.
        .{ .{ .scope = .user, .carried = &.{.{ .flag = "--device", .value = "-box.yaml" }} }, &.{.{ .id = .verify }}, "qpk verify -g --device=-box.yaml" },
        // A command that only reads, for another computer, does not install over the store.
        .{ .{ .scope = .project, .guard_store = true, .carried = &.{.{ .flag = "--endpoint", .value = "cuda" }} }, &.{ .{ .id = .clean }, .{ .id = .install, .args = &.{"--frozen"} } }, "qpk lock --endpoint cuda" },
        .{ .{ .scope = .project, .folder = "/r/my pkg" }, &.{.{ .id = .notices, .args = &.{"--write"} }}, "cd '/r/my pkg' && qpk notices --write" },
        .{ .{ .scope = .project, .folder = "/r/my pkg", .carried = &.{.{ .flag = "--package", .value = "one" }} }, &.{.{ .id = .publish, .args = &.{"--apply"} }}, "qpk publish --package one --apply" },
    }) |row| try std.testing.expectFmt(row[2], "{f}", .{row[0].textOf(row[1]).bare()});
}

const round_trip_options = [_]Carried{
    .{ .flag = "--endpoint", .value = "cuda" },
    .{ .flag = "--device", .value = "-my box.yaml" },
    .{ .flag = "--from-source" },
    .{ .flag = "--trust-publisher", .value = "o'x=SHA256:abc" },
    .{ .flag = "--local" },
    .{ .flag = "--no-modify-path" },
    .{ .flag = "--name", .value = "tool" },
    .{ .flag = "--kind", .value = "lib" },
    .{ .flag = "--subdir", .value = "sub dir" },
    .{ .flag = "--version", .value = "^0.2.0" },
    .{ .flag = "--sha256", .value = "ab" },
    .{ .flag = "--build", .value = "make > out; echo \"$HOME\" `x` ~ #" },
    .{ .flag = "--tag-only" },
    .{ .flag = "--asset", .value = "a b.tar.gz" },
    .{ .flag = "--source-archive", .value = "s.tar.gz" },
    .{ .flag = "--sign-key", .value = "~/k" },
    .{ .flag = "--package", .value = "one" },
    .{ .flag = "--remote", .value = "up" },
};

/// What the parser must read back for `option`: null when the printed command leaves it out.
fn expectedValue(spec: *const cli_args.Spec, inv: Invocation, option: Carried) ?[]const u8 {
    const flag = flagOf(spec, option.flag) orelse return null;
    if (!flag.carry) return null;
    if (!inv.keeps_target and (isTarget(option.flag) or std.mem.eql(u8, option.flag, "--local"))) return null;
    if (inv.device) |device| {
        if (std.mem.eql(u8, option.flag, "--device")) return device;
        if (isTarget(option.flag)) return null;
    }
    if (std.mem.eql(u8, option.flag, "--from-source")) if (inv.switches.from_source) |on| return if (on) "" else null;
    return option.value orelse "";
}

test "command_text: each command with each carried option and override is read back by the parser" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var checked: usize = 0;
    for ([_]Scope{ .project, .user }) |scope| {
        // `--local` and `-g` are never on one command line.
        var kept: std.ArrayList(Carried) = .empty;
        for (round_trip_options) |option| {
            if (scope == .user and std.mem.eql(u8, option.flag, "--local")) continue;
            try kept.append(a, option);
        }
        const options = kept.items;
        const base: Invocation = .{ .scope = scope, .carried = options };
        for ([_]Invocation{
            base,
            base.with(.from_source),
            (Invocation{ .scope = scope, .carried = options }).with(.from_source).forScope(.project),
            base.withDevice("other.yaml"),
            base.forScope(.project),
            base.forScope(.user),
        }) |inv| {
            for (std.enums.values(cli_args.CommandId)) |id| {
                if (std.mem.indexOfScalar(cli_args.CommandId, &not_commands, id) != null) continue;
                const found = find(id);
                const args: []const []const u8 = &.{ "a", "b" };
                const command: Command = .{ .id = id, .args = args[0..found.spec.positionals.min] };
                const line = try std.fmt.allocPrint(a, "{f}", .{inv.textOf(&.{command}).bare()});
                errdefer std.debug.print("{s}\n", .{line});
                const words = try shellWords(a, line);
                try std.testing.expectEqualStrings("qpk", words[0]);
                const top = cli_args.lookupCommand(words[1]) orelse return error.UnknownCommand;
                // The parser refuses a flag that is there twice, one that the command does not take, and two that conflict.
                const parsed = try cli_args.parseDispatch(a, top, words[2..], null);
                try std.testing.expectEqual(id, parsed.spec.id);
                try std.testing.expectEqual(found.spec.positionals.min, parsed.positionals.items.len);
                try std.testing.expectEqual(inv.scope == .user and found.spec.takesGlobal(), parsed.has("--global"));
                for (options) |option| {
                    errdefer std.debug.print("{s}\n", .{option.flag});
                    const want = expectedValue(found.spec, inv, option) orelse {
                        try std.testing.expect(!parsed.has(option.flag));
                        continue;
                    };
                    try std.testing.expect(parsed.has(option.flag));
                    if (option.value != null) {
                        const values = try parsed.getAllAlloc(a, option.flag);
                        try std.testing.expectEqual(@as(usize, 1), values.len);
                        try std.testing.expectEqualStrings(want, values[0]);
                    }
                    checked += 1;
                }
                if (inv.switches.from_source orelse false) {
                    try std.testing.expectEqual(flagOf(found.spec, "--from-source") != null, parsed.has("--from-source"));
                }
            }
        }
    }
    try std.testing.expect(checked > 500);
}

test "command_text: -g, a project, and a folder without one" {
    try std.testing.expectEqual(Scope.user, Scope.of(true, .here));
    try std.testing.expectEqual(Scope.user, Scope.of(true, null));
    try std.testing.expectEqual(Scope.project, Scope.of(false, .here));
    try std.testing.expectEqual(Scope.user, Scope.of(false, .{ .user = null }));
    try std.testing.expectEqual(Scope.project, Scope.of(false, null));
}
