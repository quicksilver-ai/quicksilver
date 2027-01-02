// SPDX-License-Identifier: Apache-2.0
//! The invocation of this `qpk` (#2090): whose packages it works on, and the options that a printed
//! command repeats. One process runs one command line in one folder, so this is one fact of the process.
//! `main` says it once, where it changes the folder, before the command runs.
//!
//! `qsrv` links `lookup.zig` and never says it. So no file that `lookup.zig` imports may import this
//! one: it takes the invocation from its caller. The lint row QPK-CMD-3 checks that.

const std = @import("std");
const command_text = @import("command_text.zig");
const Scope = command_text.Scope;
const Invocation = command_text.Invocation;

var current: ?Invocation = null;

/// Only `main` calls this. The lint row QPK-CMD-4 checks that, by this name. The memory of the
/// invocation lives as long as the process.
pub fn setProcessScope(said: Invocation) error{ScopeAlreadySet}!void {
    if (current) |old| if (!std.meta.eql(old.scope, said.scope)) return error.ScopeAlreadySet;
    current = said;
}

pub fn get() ?Scope {
    const inv = current orelse return null;
    return inv.scope;
}

/// What a printed command repeats; before `main` says it, only that the scope is not known.
pub fn invocation() Invocation {
    return current orelse .{ .scope = null };
}

/// `target_context` found that the target of the command is not this computer's.
pub fn targetOfAnotherComputer() void {
    if (current) |*inv| {
        if (inv.reads_only) inv.guard_store = true;
    }
}

/// `qpk publish` checks the package in `folder`, which is not the current folder; null when it is done.
pub fn checksFolder(folder: ?[]const u8) void {
    if (current) |*inv| inv.folder = folder;
}

/// The text of a `qpk` command in a message of `qpk`.
pub fn here(commands: []const command_text.Command) command_text.Text {
    return invocation().textOf(commands);
}

test "process_scope: said once, and a message without it says so" {
    const before = current;
    defer current = before;
    current = null;
    const lock: []const command_text.Command = &.{.{ .id = .lock }};
    try std.testing.expectFmt("`qpk lock` (add -g for packages installed for the user)", "{f}", .{here(lock)});
    try std.testing.expectFmt("`qpk trust list`", "{f}", .{here(&.{.{ .id = .trust_list }})});
    try setProcessScope(.{ .scope = .user, .reads_only = true, .carried = &.{.{ .flag = "--endpoint", .value = "cuda" }} });
    try std.testing.expectFmt("`qpk lock -g --endpoint cuda`", "{f}", .{here(lock)});
    try std.testing.expectFmt("`qpk install -g --endpoint cuda`", "{f}", .{here(&.{.{ .id = .install }})});
    targetOfAnotherComputer();
    try std.testing.expectFmt("`qpk lock -g --endpoint cuda`", "{f}", .{here(&.{.{ .id = .install }})});
    try setProcessScope(.{ .scope = .user });
    try std.testing.expectError(error.ScopeAlreadySet, setProcessScope(.{ .scope = .project }));
    try std.testing.expectEqual(Scope.user, get().?);
}
