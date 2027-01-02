// SPDX-License-Identifier: Apache-2.0
//! Logins in addresses. An address that qpk reads must not hold one: `holdsLogin` is the only check.
//! Text that comes from another program or a server can hold one: `WithoutLogins` is the only way to show it.
const std = @import("std");

/// Whether an address in `text` holds a login. A user name alone is one too, because a token often stands
/// there, except for ssh and git, where it is the account on the server. Give the text as the user wrote
/// it: after a split at `//`, `@` or `#` a login can be in another part.
pub fn holdsLogin(text: []const u8) bool {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, text, from, "://")) |at| {
        from = at + 3;
        if (loginLen(text[0..at], text[from..]) != null) return true;
    }
    return false;
}

/// The length of the login at the start of `rest`, the text after `<before>://`, with its `@`.
fn loginLen(before: []const u8, rest: []const u8) ?usize {
    const len = userLen(rest) orelse return null;
    return if (isAccountScheme(before) and std.mem.indexOfScalar(u8, rest[0..len], ':') == null) null else len;
}

/// Whether `before` ends in `ssh` or `git`, as in `git+ssh`.
fn isAccountScheme(before: []const u8) bool {
    var start = before.len;
    while (start > 0 and std.ascii.isAlphanumeric(before[start - 1])) start -= 1;
    const scheme = before[start..];
    return std.ascii.eqlIgnoreCase(scheme, "ssh") or std.ascii.eqlIgnoreCase(scheme, "git");
}

/// The length of the user part at the start of `rest`, the text after `://`, with its `@`.
fn userLen(rest: []const u8) ?usize {
    const host_end = std.mem.indexOfAny(u8, rest, "/?#") orelse rest.len;
    if (std.mem.lastIndexOfScalar(u8, rest[0..host_end], '@')) |at| return at + 1;
    // A password can hold `/`, `?` or `#`. Then the part before it looks like a host with a port that is no number.
    if (rest.len > 0 and rest[0] == '[') return null;
    const colon = std.mem.indexOfScalar(u8, rest[0..host_end], ':') orelse return null;
    for (rest[colon + 1 .. host_end]) |c| {
        if (!std.ascii.isDigit(c)) break;
    } else return null;
    const at = std.mem.indexOfScalarPos(u8, rest, host_end, '@') orelse return null;
    return at + 1;
}

/// Prints `text` without the login of each address in it.
pub const WithoutLogins = struct {
    text: []const u8,
    /// Also leaves out every other user name, and the part after `?` or `#`, which can hold a token. The
    /// result is no longer an address that works. Build keys hold this form of the git settings.
    strict: bool = false,
    /// A proxy can have no `scheme://`: each word counts as an address.
    bare_host: bool = false,

    pub fn format(self: WithoutLogins, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var words = std.mem.splitAny(u8, self.text, " \t\r\n");
        while (words.next()) |word| {
            try self.formatWord(w, word);
            if (words.index) |next| try w.writeByte(self.text[next - 1]);
        }
    }

    fn formatWord(self: WithoutLogins, w: *std.Io.Writer, word: []const u8) std.Io.Writer.Error!void {
        const has_scheme = std.mem.indexOf(u8, word, "://") != null;
        if (!has_scheme and !self.bare_host) return w.writeAll(word);
        var rest = word;
        if (!has_scheme) rest = rest[userLen(rest) orelse 0 ..];
        while (std.mem.indexOf(u8, rest, "://")) |scheme| {
            const before = rest[0..scheme];
            if (self.cut(before)) |end| return w.writeAll(before[0..end]);
            try w.writeAll(rest[0 .. scheme + 3]);
            const after = rest[scheme + 3 ..];
            rest = after[(if (self.strict) userLen(after) else loginLen(before, after)) orelse 0 ..];
        }
        try w.writeAll(rest[0 .. self.cut(rest) orelse rest.len]);
    }

    fn cut(self: WithoutLogins, part: []const u8) ?usize {
        return if (self.strict) std.mem.indexOfAny(u8, part, "?#") else null;
    }
};

test "address: what counts as a login" {
    for ([_][]const u8{
        "https://me:key@host/a.git",
        "https://key@host/a.git",
        "HTTPS://key@host",
        "http://me:key@127.0.0.1:80/a",
        "git+https://key@host/a@v1",
        "github:https://key@github.com/o/r",
        "hf://key@org/model@main",
        "ssh://git:key@host/a.git",
        "git+ssh://git:key@host/a.git",
        "git://me:key@host/a.git",
        "--remote=https://key@host/a.git",
        "https://me:k/e?y@host/a.git",
        "https://me:k@e@host/a.git",
        "https://host/a?next=https://key@two/",
        "https://@host/a.git",
    }) |text| {
        errdefer std.debug.print("case: {s}\n", .{text});
        try std.testing.expect(holdsLogin(text));
    }
    for ([_][]const u8{
        "",
        "https://host/a.git",
        "https://host:8443/a@b/c.git@v1",
        "https://[::1]:8443/a@b",
        "https://host/a?x=b@c",
        "git+https://host/a.git@main",
        "git@host:o/a.git",
        "ssh://git@host/a.git",
        "git+ssh://git@host:22/a.git@v1",
        "github:o/r//packages/a@^0.1.0",
        "hf://org/model@main",
        "file:///tmp/a@b",
        "path:../a@b",
        "qsrv",
    }) |text| {
        errdefer std.debug.print("case: {s}\n", .{text});
        try std.testing.expect(!holdsLogin(text));
    }
}

test "address: text without logins" {
    for ([_]struct { WithoutLogins, []const u8 }{
        .{ .{ .text = "https://me:key@host/a@b.git" }, "https://host/a@b.git" },
        .{ .{ .text = "git@host:o/a.git" }, "git@host:o/a.git" },
        .{ .{ .text = "fatal: 'https://key@host/a?x=1': 404\n" }, "fatal: 'https://host/a?x=1': 404\n" },
        .{ .{ .text = "https://me:k/e?y@host/a https://key@two" }, "https://host/a https://two" },
        .{ .{ .text = "https://host/a?next=https://key@two/#b" }, "https://host/a?next=https://two/#b" },
        .{ .{ .text = "git+ssh://git@host/a.git" }, "git+ssh://git@host/a.git" },
        .{ .{ .text = "ssh://git:key@host/a.git" }, "ssh://host/a.git" },
        .{ .{ .text = "ssh://git@host/a.git", .strict = true }, "ssh://host/a.git" },
        .{ .{ .text = "https://key@host/a?token=key#b", .strict = true }, "https://host/a" },
        .{ .{ .text = "https://host/a?next=https://key@two/", .strict = true }, "https://host/a" },
        .{ .{ .text = "me:key@proxy:3128" }, "me:key@proxy:3128" },
        .{ .{ .text = "me:key@proxy:3128", .bare_host = true }, "proxy:3128" },
        .{ .{ .text = "proxy:3128", .bare_host = true }, "proxy:3128" },
    }) |case| {
        var buf: [128]u8 = undefined;
        try std.testing.expectEqualStrings(case[1], try std.fmt.bufPrint(&buf, "{f}", .{case[0]}));
    }
}
