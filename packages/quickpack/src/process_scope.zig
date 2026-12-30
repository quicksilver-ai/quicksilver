// SPDX-License-Identifier: Apache-2.0
//! Whose packages this `qpk` works on (#2090). One process works in one folder, so this is one fact
//! of the process. `main` says it once, where it changes the folder, before the command runs.
//!
//! `qsrv` links `lookup.zig` and never says it. So no file that `lookup.zig` imports may import this
//! one: it takes the scope from its caller. The lint row QPK-CMD-3 checks that.

const std = @import("std");
const command_text = @import("command_text.zig");
const Scope = command_text.Scope;

var current: ?Scope = null;

/// Only `main` calls this. The lint row QPK-CMD-4 checks that, by this name.
pub fn setProcessScope(scope: Scope) error{ScopeAlreadySet}!void {
    if (current) |old| if (old != scope) return error.ScopeAlreadySet;
    current = scope;
}

pub fn get() ?Scope {
    return current;
}

/// The text of a `qpk` command in a message of `qpk`.
pub fn here(commands: []const command_text.Command) command_text.Text {
    return command_text.text(current, commands);
}

test "process_scope: said once, and a message without it says so" {
    const before = current;
    defer current = before;
    current = null;
    const lock: []const command_text.Command = &.{.{ .id = .lock }};
    try std.testing.expectFmt("`qpk lock` (add -g for packages installed for the user)", "{f}", .{here(lock)});
    try std.testing.expectFmt("`qpk trust list`", "{f}", .{here(&.{.{ .id = .trust_list }})});
    try setProcessScope(.user);
    try std.testing.expectFmt("`qpk lock -g`", "{f}", .{here(lock)});
    try setProcessScope(.user);
    try std.testing.expectError(error.ScopeAlreadySet, setProcessScope(.project));
    try std.testing.expectEqual(Scope.user, get().?);
}
