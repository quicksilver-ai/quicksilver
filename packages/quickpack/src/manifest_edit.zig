// SPDX-License-Identifier: Apache-2.0
//! Changes a person's `quickpack.yaml` in place (#2054).
//!
//! `editAlloc` is the only way in which `qpk add`, `remove`, `patch` and `install <spec>` make the new
//! text. It finds the dependencies that differ between two manifests and changes only their lines.
//! Comments, the order, the quotes and the keys that qpk does not know stay as they are. It then reads
//! its own text back: the result must be the old manifest with these changes, in every field. It only
//! takes out lines that the command has read, so what somebody saves in between is never lost silently.

const std = @import("std");
const process_scope = @import("process_scope.zig");
const activation = @import("activation.zig");
const manifest = @import("manifest.zig");
const manifest_schema = @import("manifest_schema.zig");
const qsyaml = @import("qsyaml");

const Allocator = std.mem.Allocator;
const DEP_FIELDS = manifest.DEP_FIELDS;
const DepField = manifest.DepField;
const DepSpec = manifest.DepSpec;
const Generation = activation.Generation;
const Manifest = manifest.Manifest;

/// The text `current` with the changes that lead from the text `read` to the manifest `target`.
/// `current` is `read`, or a later text that somebody else saved in between.
pub fn editAlloc(a: Allocator, current: []const u8, read: []const u8, target: *const Manifest) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const s = arena.allocator();

    // Both go through the writer once, so that they differ only where the command changed something.
    const base = try Manifest.parseFromYaml(s, read);
    const before = try Manifest.parseFromYaml(s, try base.fileTextAlloc(s));
    const after_text = try target.fileTextAlloc(s);
    const after = try Manifest.parseFromYaml(s, after_text);
    // The writer cannot tell a commit that qpk filled in from one that the person asked for.
    for (before.deps.items) |*dep| {
        const now = target.findDepConst(dep.name) orelse continue;
        const pinned = base.findDepConst(dep.name).?.ref_from_default and !now.ref_from_default;
        if (pinned and same(dep.rev, now.rev)) dep.rev = null;
    }

    // First, because the parser refuses a file that has a new key under the old schema.
    const raised = if (after.neededSchema() > base.neededSchema()) try withSchemaAlloc(s, current, after.neededSchema()) else current;
    var made: Edits = .{ .s = s, .text = raised, .read = try .init(s, read), .after = try .init(s, after_text) };
    for (before.deps.items) |*dep| {
        if (after.findDepConst(dep.name) == null) made.text = try step(&made, dep, null);
    }
    for (after.deps.items) |*dep| {
        const old = before.findDepConst(dep.name);
        if (old) |o| if (same(o.*, dep.*)) continue;
        made.text = try step(&made, old, dep);
    }
    return a.dupe(u8, made.text);
}

/// `bytes` with at least the schema `schema`. A file without one gets it above its first key. `s` is an arena.
fn withSchemaAlloc(s: Allocator, bytes: []const u8, schema: i64) ![]const u8 {
    const file = try Text.init(s, bytes);
    // `step` says why a file on one line stays as it is.
    if (file.root.flow or file.root.count() == 0) return bytes;
    const line = try std.fmt.allocPrint(s, "schema: {d}", .{schema});
    const span = spanOf(file.root, "schema") orelse {
        const first = file.root.keySpanAt(0).line;
        return file.lines.splice(s, first, first, try std.mem.concat(s, u8, &.{ line, "\n" }));
    };
    if ((try file.root.getOptionalInt(i64, "schema", null) orelse 1) >= schema) return bytes;
    const old = bytes[file.lines.at(span.line)..file.lines.at(span.end_line + 1)];
    // What follows the number, such as a comment, stays.
    const value = std.mem.indexOfAny(u8, old, "0123456789") orelse return bytes;
    const rest = std.mem.trimEnd(u8, std.mem.trimStart(u8, old[value..], "0123456789"), "\r\n");
    return file.lines.splice(s, span.line, span.end_line + 1, try std.mem.concat(s, u8, &.{ line, rest, "\n" }));
}

test "error-path: withSchemaAlloc" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            try std.testing.expectEqualStrings("schema: 2 # one\na: b\n", try withSchemaAlloc(arena.allocator(), "schema: 1 # one\na: b\n", 2));
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

/// The new text for the manifest that `gen` has read, for the changes that made `m` of it.
pub fn proposeAlloc(a: Allocator, gen: *const Generation, m: *const Manifest) ![]u8 {
    const text = try textOf(gen);
    return editAlloc(a, text, text, m);
}

fn textOf(gen: *const Generation) ![]const u8 {
    return (try gen.manifest()) orelse error.ManifestNotFound;
}

/// Writes `proposed` from `proposeAlloc`. If somebody saved the file after `gen` read it, the same
/// change goes into that text.
pub fn write(a: Allocator, gen: *const Generation, proposed: []const u8, renamed: *bool) !void {
    const before = try textOf(gen);
    const now = try gen.currentManifestAlloc();
    defer if (now) |n| gen.allocator.free(n);
    const current = now orelse {
        std.debug.print("qpk: {s} was deleted while this command ran, so qpk did not write its change\n", .{manifest.MANIFEST_FILE});
        return error.ManifestChangedMeanwhile;
    };
    if (std.mem.eql(u8, current, before)) return gen.writeManifestTracked(proposed, renamed);
    var target = try Manifest.parseFromYaml(a, proposed);
    defer target.deinit();
    const both = editAlloc(a, current, before, &target) catch |err| {
        if (err != error.OutOfMemory) std.debug.print(
            "qpk: {s} changed while this command ran, and qpk cannot put its own change into the new file; the file stays as you saved it, so run the command again\n",
            .{manifest.MANIFEST_FILE},
        );
        return err;
    };
    defer a.free(both);
    try gen.writeManifestTracked(both, renamed);
    std.debug.print("qpk: {s} changed while this command ran; it has both changes now, run {f}\n", .{ manifest.MANIFEST_FILE, process_scope.here(&.{.{ .id = .install }}) });
}

/// Whether two entries name the same package, whatever version they ask for.
pub fn sameSource(x: *const DepSpec, y: *const DepSpec) bool {
    inline for (std.enums.values(DepField)) |f| {
        if (comptime DEP_FIELDS.get(f).group != .identity) continue;
        const a = fieldPtr(x, @tagName(f)).*;
        const b = fieldPtr(y, @tagName(f)).*;
        const equal = if (@TypeOf(a) == manifest.SourceKind) a == b else std.mem.eql(u8, a orelse "", b orelse "");
        if (!equal) return false;
    }
    return true;
}

/// The source of the other package that `m` declares under the name of `dep`, or null. `putDep` takes
/// that one out.
pub fn replacedAlloc(a: Allocator, m: *const Manifest, dep: *const DepSpec) !?[]u8 {
    const old = m.findDepConst(dep.name) orelse return null;
    if (sameSource(old, dep)) return null;
    return try old.formatSourceDisplayAlloc(a);
}

/// Says after the change that `replacedAlloc` gave the source `was`.
pub fn printReplaced(name: []const u8, was: []const u8) void {
    std.debug.print("qpk: replaced '{s}' (was {s}); to keep both, use {f}\n", .{
        name, was, process_scope.here(&.{.{ .id = .add, .args = &.{ "<spec>", "--name", "<other-name>" } }}),
    });
}

test "error-path: replacedAlloc" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            var m = try Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  tool:\n    source: path\n    path: ../tool\n");
            defer m.deinit();
            var unchanged = try m.findDepConst("tool").?.clone(a);
            defer unchanged.deinit(a);
            try std.testing.expect(try replacedAlloc(a, &m, &unchanged) == null);
            const other: DepSpec = .{ .name = @constCast("tool"), .source = .github, .repo = @constCast("acme/tool") };
            const was = (try replacedAlloc(a, &m, &other)).?;
            defer a.free(was);
            try std.testing.expectEqualStrings("path:../tool", was);
            const new: DepSpec = .{ .name = @constCast("new") };
            try std.testing.expect(try replacedAlloc(a, &m, &new) == null);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

/// Gives `dep` the kind that the project has for this package, which a package without a kind of its
/// own keeps. Returns whether the project declares it.
pub fn startFromDeclaredKind(m: *const Manifest, dep: *DepSpec) bool {
    const old = m.findDepConst(dep.name) orelse return false;
    if (!sameSource(old, dep)) return false;
    dep.kind = old.kind;
    return true;
}

/// Puts `dep` into `m`, which owns it from then on, unless this returns an error. For another version
/// of the same package, what the project set for it stays.
pub fn putDep(a: Allocator, m: *Manifest, dep: *DepSpec, own_build: bool) !void {
    if (m.findDepConst(dep.name)) |old| if (sameSource(old, dep)) try keepSettings(a, dep, old, own_build);
    _ = m.removeDep(dep.name);
    try m.addDep(a, dep.*);
}

/// Gives `dep` the settings of `old`, except its version and, with `own_build`, its build. The checksum
/// stays only with the version that it belongs to. A pinned file says also which files to download, so
/// for another version it is an error, unless the file comes from another repository.
fn keepSettings(a: Allocator, dep: *DepSpec, old: *const DepSpec, own_build: bool) !void {
    const same_version = same(dep.version, old.version) and same(dep.rev, old.rev);
    if (!same_version) for (old.pinned_files.items) |*file| {
        if (file.source_repo != null) continue;
        std.debug.print(
            "qpk: '{s}' has a checksum for '{s}' in `files:`, and it belongs to the version in {s}; change the version and the checksums there by hand\n",
            .{ old.name, file.dest, manifest.MANIFEST_FILE },
        );
        return error.PinnedFilesOfAnotherVersion;
    };
    var kept = try old.clone(a);
    defer kept.deinit(a);
    inline for (std.enums.values(DepField)) |f| {
        const own = fieldPtr(dep, @tagName(f));
        const theirs = fieldPtr(&kept, @tagName(f));
        const keep = switch (comptime DEP_FIELDS.get(f).group) {
            .setting => true,
            .build => !own_build,
            .checksum => same_version and own.* == null,
            .files => theirs.items.len > 0,
            .place, .identity, .version, .derived => false,
        };
        if (keep) std.mem.swap(@TypeOf(own.*), own, theirs);
    }
}

/// The text of `made` where one dependency, `old`, becomes `new`. Null means that there is none. It is
/// an error if the text has something else than `old` or `new` where the two differ: somebody else
/// changed the same thing. A change of another setting of the same dependency stays beside this one.
fn step(made: *const Edits, old: ?*const DepSpec, new: ?*const DepSpec) ![]const u8 {
    const s = made.s;
    const name = (new orelse old.?).name;
    const was = try Manifest.parseFromYaml(s, made.text);
    const dep = new orelse return checked(s, try made.remove(name), &was, name, null);
    const here = was.findDepConst(name) orelse {
        if (old != null) return error.ManifestChangedMeanwhile;
        return checked(s, try made.put(dep), &was, name, dep);
    };
    // `here` as qpk's own writer puts it, like `old` and `new`.
    const written = try Manifest.parseFromYaml(s, try was.fileTextAlloc(s));
    var theirs = written.findDepConst(name).?.*;
    // `editAlloc` leaves a filled-in commit out of `old` when the command asks for this commit.
    if (here.ref_from_default and old != null and old.?.rev == null) theirs.rev = null;
    if (same(theirs, dep.*)) return made.text;
    const o = old orelse return error.ManifestChangedMeanwhile;

    var want = here.*;
    var only_settings = true;
    inline for (std.enums.values(DepField)) |f| {
        const from = fieldPtr(o, @tagName(f)).*;
        const to = fieldPtr(dep, @tagName(f)).*;
        const now = fieldPtr(&theirs, @tagName(f)).*;
        if (!same(from, to)) {
            if (!same(now, to) and !same(now, from)) return error.ManifestChangedMeanwhile;
            fieldPtr(&want, @tagName(f)).* = to;
            only_settings = only_settings and changesAlone(DEP_FIELDS.get(f).group);
        }
    }
    if (!same(o.version, dep.version) or !same(o.rev, dep.rev)) want.ref_from_default = false;

    // First only the settings that differ. If the entry has a form where that does not work, all of it.
    if (only_settings) if (try made.settings(o, &theirs, dep)) |edited| {
        if (try firstDifference(s, edited, &was, name, &want) == null) return edited;
    };
    var whole = dep.*;
    whole.ref_from_default = only_settings and want.ref_from_default;
    return checked(s, try made.put(dep), &was, name, &whole);
}

/// `edited`, if it has no `firstDifference`.
fn checked(s: Allocator, edited: ?[]const u8, was: *const Manifest, name: []const u8, want: ?*const DepSpec) ![]const u8 {
    const difference = if (edited) |text| try firstDifference(s, text, was, name, want) orelse return text else "several entries on one line";
    std.debug.print(
        "qpk: {s} stays as it is: qpk cannot change '{s}' in it without a change to something else ({s}); write the entry and its section over several lines, or edit it by hand\n",
        .{ manifest.MANIFEST_FILE, name, difference },
    );
    return error.ManifestNotEditable;
}

/// Compares `text` with the manifest `was` that has `want` for the dependency `name`. Returns the first
/// field or the first other dependency that differs, or why qpk cannot read `text`.
fn firstDifference(s: Allocator, text: []const u8, was: *const Manifest, name: []const u8, want: ?*const DepSpec) !?[]const u8 {
    const got = Manifest.parseFromYaml(s, text) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return @errorName(err);
    };
    inline for (@typeInfo(Manifest).@"struct".field_names) |field| {
        if (comptime std.mem.eql(u8, field, "deps")) continue;
        if (!same(fieldPtr(was, field).*, fieldPtr(&got, field).*)) return field;
    }
    for (was.deps.items) |*dep| {
        if (std.mem.eql(u8, dep.name, name)) continue;
        if (!same(dep.*, (got.findDepConst(dep.name) orelse return dep.name).*)) return dep.name;
    }
    for (got.deps.items) |*dep| {
        if (!std.mem.eql(u8, dep.name, name) and was.findDepConst(dep.name) == null) return dep.name;
    }
    const found = got.findDepConst(name) orelse return if (want == null) null else name;
    const dep = want orelse return name;
    inline for (@typeInfo(DepSpec).@"struct".field_names) |field| {
        if (!same(fieldPtr(dep, field).*, fieldPtr(found, field).*)) return field;
    }
    return null;
}

/// The field `name` of the struct or union that `x` points to.
pub fn fieldPtr(x: anytype, comptime name: []const u8) @TypeOf(&@field(x, name)) {
    return &@field(x, name);
}

/// Equal in every field. A new field of any of these types takes part without a change here.
pub fn same(x: anytype, y: @TypeOf(x)) bool {
    if (@TypeOf(x) == Allocator) return true;
    switch (@typeInfo(@TypeOf(x))) {
        .void => return true,
        .optional => return if (x) |v| same(v, y orelse return false) else y == null,
        .pointer, .array => {
            if (x.len != y.len) return false;
            for (x, y) |v, w| if (!same(v, w)) return false;
            return true;
        },
        .@"union" => {
            if (std.meta.activeTag(x) != std.meta.activeTag(y)) return false;
            switch (x) {
                inline else => |v, tag| return same(v, fieldPtr(&y, @tagName(tag)).*),
            }
        },
        .@"struct" => |info| {
            if (@hasDecl(@TypeOf(x), "getPtr")) {
                if (x.count() != y.count()) return false;
                for (x.keys(), x.values()) |k, v| if (!same(v, y.get(k) orelse return false)) return false;
                return true;
            }
            // A list: its capacity does not count.
            if (@hasField(@TypeOf(x), "items")) return same(x.items, y.items);
            inline for (info.field_names) |field| if (!same(fieldPtr(&x, field).*, fieldPtr(&y, field).*)) return false;
            return true;
        },
        else => return x == y,
    }
}

/// A text and the start of each of its lines.
const Lines = struct {
    bytes: []const u8,
    starts: []const usize,

    fn init(s: Allocator, bytes: []const u8) Allocator.Error!Lines {
        var starts: std.ArrayListUnmanaged(usize) = .empty;
        // A byte order mark stays in front of the first line.
        try starts.append(s, if (std.mem.startsWith(u8, bytes, "\xEF\xBB\xBF")) 3 else 0);
        for (bytes, 0..) |c, i| if (c == '\n') try starts.append(s, i + 1);
        return .{ .bytes = bytes, .starts = starts.items };
    }

    /// The bytes before line `line`, which counts from 1. A line after the last one starts at the end.
    fn at(self: *const Lines, line: usize) usize {
        return if (line <= self.starts.len) self.starts[line - 1] else self.bytes.len;
    }

    /// Replaces the lines from `first` up to and without `end` by `lines`, with the line ends of this text.
    fn splice(self: *const Lines, s: Allocator, first: usize, end: usize, lines: []const u8) Allocator.Error![]const u8 {
        const head = self.bytes[0..self.at(first)];
        // The last line of a file can lack its line end.
        const whole = lines.len == 0 or head.len <= self.starts[0] or head[head.len - 1] == '\n';
        const added = try std.mem.concat(s, u8, &.{ if (whole) "" else "\n", lines });
        const crlf = std.mem.indexOf(u8, self.bytes, "\r\n") != null;
        const own = if (crlf) try std.mem.replaceOwned(u8, s, added, "\n", "\r\n") else added;
        return std.mem.concat(s, u8, &.{ head, own, self.bytes[self.at(end)..] });
    }
};

/// A manifest text with its tree.
const Text = struct {
    lines: Lines,
    root: *const qsyaml.Map,

    fn init(s: Allocator, bytes: []const u8) !Text {
        const doc = try s.create(qsyaml.Document);
        doc.* = try qsyaml.parse(s, bytes, .{ .max_bytes = manifest.manifest_max_bytes });
        return .{ .lines = try .init(s, bytes), .root = try doc.asMap(null) };
    }

    fn section(self: *const Text, name: []const u8) ?Section {
        for (manifest_schema.DEP_SECTION_KEYS) |key| {
            const node = self.root.get(key) orelse continue;
            if (node.* == .map and node.map.contains(name)) return .init(self.root, key);
        }
        return null;
    }

    /// The lines of the key `key` of `node` with its value, without the last line end. Empty if there is none.
    fn linesOf(self: *const Text, node: *const qsyaml.Node, key: []const u8) []const u8 {
        if (node.* != .map) return "";
        const span = spanOf(&node.map, key) orelse return "";
        return std.mem.trimEnd(u8, self.lines.bytes[self.lines.at(span.line)..self.lines.at(span.end_line + 1)], "\r\n");
    }
};

const Section = struct {
    key: []const u8,
    span: qsyaml.Span,
    map: *const qsyaml.Map,

    fn init(root: *const qsyaml.Map, key: []const u8) Section {
        return .{ .key = key, .span = root.keySpanAt(root.entries.getIndex(key).?), .map = &root.get(key).?.map };
    }
};

fn spanOf(map: *const qsyaml.Map, key: []const u8) ?qsyaml.Span {
    return map.keySpanAt(map.entries.getIndex(key) orelse return null);
}

/// Whether a field of this group can change while the other lines of its entry stay.
fn changesAlone(group: manifest.DepGroup) bool {
    return switch (group) {
        .version, .checksum, .build, .files, .setting => true,
        .place, .identity, .derived => false,
    };
}

/// Makes a new text from `text` by whole lines. `read` is the text that the command has read. `after` is
/// the text of qpk's own writer, where the lines of each new entry come from. A null result means that
/// this way does not work for the form of the file.
const Edits = struct {
    s: Allocator,
    text: []const u8,
    read: Text,
    after: Text,

    /// Before the lines of `name` in `file` go: an error if the command has read other lines there.
    fn entryAsRead(self: *const Edits, file: *const Text, name: []const u8) !void {
        const key = file.section(name).?.key;
        const then = self.read.section(name) orelse return error.ManifestChangedMeanwhile;
        if (!std.mem.eql(u8, key, then.key)) return error.ManifestChangedMeanwhile;
        const lines = file.linesOf(file.root.get(key).?, name);
        if (!std.mem.eql(u8, lines, self.read.linesOf(self.read.root.get(key).?, name))) return error.ManifestChangedMeanwhile;
    }

    /// The same for the lines of `keys` in the entry `name`.
    fn keysAsRead(self: *const Edits, file: *const Text, name: []const u8, keys: []const []const u8) !void {
        const now = file.section(name).?.map.get(name).?;
        const then = (self.read.section(name) orelse return error.ManifestChangedMeanwhile).map.get(name).?;
        for (keys) |key| {
            if (!std.mem.eql(u8, file.linesOf(now, key), self.read.linesOf(then, key))) return error.ManifestChangedMeanwhile;
        }
    }

    /// Lines `first` to `last` of qpk's own text, with `indent` in place of `from` spaces.
    fn taken(self: *const Edits, first: usize, last: usize, from: usize, indent: usize) ![]const u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        const spaces = try self.s.alloc(u8, indent);
        @memset(spaces, ' ');
        for (first..last + 1) |line| {
            try out.appendSlice(self.s, spaces);
            try out.appendSlice(self.s, self.after.lines.bytes[self.after.lines.at(line) + from .. self.after.lines.at(line + 1)]);
        }
        return out.items;
    }

    /// The new entry of `dep`: its name at column `outer`, its keys at column `inner`.
    fn entry(self: *const Edits, dep: *const DepSpec, outer: usize, inner: usize) ![]const u8 {
        const span = spanOf(self.after.section(dep.name).?.map, dep.name).?;
        return std.mem.concat(self.s, u8, &.{
            try self.taken(span.line, span.line, 2, outer),
            try self.taken(span.line + 1, span.end_line, 4, inner),
        });
    }

    /// The columns of the entries of `section`, and of the keys in them.
    fn columns(section: Section) [2]usize {
        const outer = section.map.keySpanAt(0).col - 1;
        for (section.map.entries.values()) |*node| {
            if (node.* == .map and !node.map.flow and node.map.count() > 0) return .{ outer, node.map.keySpanAt(0).col - 1 };
        }
        return .{ outer, outer + 2 };
    }

    /// Changes only the keys of the settings that differ between `old` and `new`, and that the text does
    /// not have like `new` already. `now` is the entry that the text has.
    fn settings(self: *const Edits, old: *const DepSpec, now: *const DepSpec, new: *const DepSpec) !?[]const u8 {
        const ours = self.after.section(new.name).?.map.get(new.name).?.map;
        // Two fields can stand under one key, which changes once.
        var changed: std.ArrayListUnmanaged([]const []const u8) = .empty;
        inline for (std.enums.values(DepField)) |f| {
            const field = DEP_FIELDS.get(f);
            const to = fieldPtr(new, @tagName(f)).*;
            // A new `version:` takes the place of the old `rev:`, and the other way round.
            const gone = field.group == .version and spanOf(&ours, field.keys[0]) == null;
            if (changesAlone(field.group) and !gone and !same(fieldPtr(old, @tagName(f)).*, to) and !same(fieldPtr(now, @tagName(f)).*, to)) {
                for (changed.items) |keys| {
                    if (std.mem.eql(u8, keys[0], field.keys[0])) break;
                } else try changed.append(self.s, field.keys);
            }
        }
        var text = self.text;
        for (changed.items) |keys| {
            const file = try Text.init(self.s, text);
            const section = file.section(new.name) orelse return null;
            if (section.map.flow) return null;
            const span = spanOf(section.map, new.name).?;
            const node = section.map.get(new.name).?;
            const cols = columns(section);
            const lines = spanOf(&ours, keys[0]);
            switch (node.*) {
                .map => |*map| {
                    if (map.flow) return null;
                    try self.keysAsRead(&file, new.name, keys);
                    text = try self.setKeys(&file, map, span, keys, lines);
                },
                // `name: <short form>` becomes a block that keeps the short form.
                .scalar => |scalar| {
                    const own = lines orelse return null;
                    try self.entryAsRead(&file, new.name);
                    var source: std.Io.Writer.Allocating = .init(self.s);
                    const w = &source.writer;
                    try w.splatByteAll(' ', cols[0]);
                    try qsyaml.writeScalar(w, new.name);
                    try w.writeAll(":\n");
                    try w.splatByteAll(' ', cols[1]);
                    try w.writeAll("source: ");
                    try qsyaml.writeQuotedString(w, scalar.text);
                    try w.writeAll("\n");
                    try w.writeAll(try self.taken(own.line, own.end_line, 4, cols[1]));
                    text = try file.lines.splice(self.s, span.line, span.end_line + 1, source.written());
                },
                else => return null,
            }
        }
        return text;
    }

    /// Takes `keys` out of the entry `map` and puts `lines` of qpk's own text at the place of the first one.
    fn setKeys(self: *const Edits, file: *const Text, map: *const qsyaml.Map, span: qsyaml.Span, keys: []const []const u8, lines: ?qsyaml.Span) ![]const u8 {
        var text = file.lines;
        var place = span.end_line + 1;
        var found: std.ArrayListUnmanaged(qsyaml.Span) = .empty;
        for (keys) |key| if (spanOf(map, key)) |at| try found.append(self.s, at);
        std.mem.sort(qsyaml.Span, found.items, {}, struct {
            fn later(_: void, x: qsyaml.Span, y: qsyaml.Span) bool {
                return x.line > y.line;
            }
        }.later);
        for (found.items) |at| {
            place = at.line;
            text = try .init(self.s, try text.splice(self.s, at.line, at.end_line + 1, ""));
        }
        const own = lines orelse return text.bytes;
        return text.splice(self.s, place, place, try self.taken(own.line, own.end_line, 4, map.keySpanAt(0).col - 1));
    }

    /// Adds the entry of `dep`, or puts it in the place of the old one.
    fn put(self: *const Edits, dep: *const DepSpec) !?[]const u8 {
        var file = try Text.init(self.s, self.text);
        if (file.root.flow) return null;
        const key = sectionFor(&file, dep);
        if (file.section(dep.name)) |section| {
            if (section.map.flow) return null;
            if (std.mem.eql(u8, section.key, key)) {
                try self.entryAsRead(&file, dep.name);
                const span = spanOf(section.map, dep.name).?;
                const cols = columns(section);
                return try file.lines.splice(self.s, span.line, span.end_line + 1, try self.entry(dep, cols[0], cols[1]));
            }
            // It has another kind now.
            file = try Text.init(self.s, (try self.remove(dep.name)) orelse return null);
        }
        const bytes = file.lines.bytes;
        if (file.root.get(key) == null) {
            const end = file.lines.starts.len + 1;
            const blank: []const u8 = if (std.mem.endsWith(u8, bytes, "\n\n") or std.mem.endsWith(u8, bytes, "\n\r\n")) "" else "\n";
            return try file.lines.splice(self.s, end, end, try std.mem.concat(self.s, u8, &.{ blank, key, ":\n", try self.entry(dep, 2, 4) }));
        }
        const section: Section = .init(file.root, key);
        if (section.map.count() == 0) {
            // `libs: {}   # a comment`: the braces go, the comment stays.
            const line = bytes[file.lines.at(section.span.line)..file.lines.at(section.span.line + 1)];
            const open = std.mem.indexOfScalar(u8, line, '{') orelse return null;
            const close = std.mem.indexOfScalarPos(u8, line, open, '}') orelse return null;
            return try file.lines.splice(self.s, section.span.line, section.span.end_line + 1, try std.mem.concat(self.s, u8, &.{
                std.mem.trimEnd(u8, line[0..open], " "), std.mem.trimEnd(u8, line[close + 1 ..], "\r\n"), "\n", try self.entry(dep, 2, 4),
            }));
        }
        if (section.map.flow) return null;
        const cols = columns(section);
        return try file.lines.splice(self.s, section.span.end_line + 1, section.span.end_line + 1, try self.entry(dep, cols[0], cols[1]));
    }

    /// `dependencies:` is an older name of `assets:`. An entry there stays there, and a file that has
    /// only this section keeps it.
    fn sectionFor(file: *const Text, dep: *const DepSpec) []const u8 {
        const own = dep.kind.sectionPrefix();
        const older = file.root.get("dependencies") orelse return own;
        const stays = older.* == .map and older.map.contains(dep.name);
        return if (dep.kind == .asset and (stays or file.root.get(own) == null)) "dependencies" else own;
    }

    fn remove(self: *const Edits, name: []const u8) !?[]const u8 {
        const file = try Text.init(self.s, self.text);
        const section = file.section(name) orelse return self.text;
        if (file.root.flow or section.map.flow) return null;
        try self.entryAsRead(&file, name);
        const span = spanOf(section.map, name).?;
        const text = try file.lines.splice(self.s, span.line, span.end_line + 1, "");
        if (section.map.count() > 1) return text;
        // The parser refuses a section without a value.
        const left = try Lines.init(self.s, text);
        const line = text[left.at(section.span.line)..left.at(section.span.line + 1)];
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return null;
        return try std.mem.concat(self.s, u8, &.{ text[0 .. left.at(section.span.line) + colon + 1], " {}", text[left.at(section.span.line) + colon + 1 ..] });
    }
};

const TEST_FILE =
    \\# My project
    \\package: {name: app}   # one line
    \\
    \\libs:
    \\    # the first one
    \\    one:
    \\        repo: 'acme/one'   # quoted
    \\        # which version
    \\        tag: v1.0.0
    \\        patches:
    \\        - a.patch
    \\    short: github:acme/short
    \\    # after the last one
    \\
    \\# only assets
    \\dependencies:
    \\  data: ../data
    \\entrypoints:
    \\  cpu: {library: l.so, target: apple-silicon}
    \\
;

const TEST_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f";

test "the key of a publisher raises the schema of the file, and nothing else changes" {
    const a = std.testing.allocator;
    const entry = "libs:\n  one:\n    source: github\n    repo: acme/one\n    version: ^1.0.0\n";
    const more = "    publisher_key:\n      - " ++ TEST_KEY ++ "\n";
    for ([_][2][]const u8{
        .{ "# mine\npackage:\n  name: app\n" ++ entry, "# mine\nschema: 2\npackage:\n  name: app\n" ++ entry ++ more },
        .{ "schema: 1   # the old one\npackage:\n  name: app\n" ++ entry, "schema: 2   # the old one\npackage:\n  name: app\n" ++ entry ++ more },
        .{ "schema: 2\npackage:\n  name: app\n" ++ entry, "schema: 2\npackage:\n  name: app\n" ++ entry ++ more },
    }) |row| {
        const got = try editedBy(a, row[0], struct {
            fn change(m: *Manifest) !void {
                const key = try m.allocator.dupe(u8, TEST_KEY);
                errdefer m.allocator.free(key);
                try m.deps.items[0].publisher_keys.append(m.allocator, key);
            }
        }.change);
        defer a.free(got);
        try std.testing.expectEqualStrings(row[1], got);
        // A later change of the same entry keeps both.
        const later = try editedBy(a, got, struct {
            fn change(m: *Manifest) !void {
                const text = try m.allocator.dupe(u8, "^2.0.0");
                m.allocator.free(m.deps.items[0].version.?);
                m.deps.items[0].version = text;
            }
        }.change);
        defer a.free(later);
        const want = try std.mem.replaceOwned(u8, a, row[1], "^1.0.0", "^2.0.0");
        defer a.free(want);
        try std.testing.expectEqualStrings(want, later);
    }
}

/// Runs `change` on the manifest of `text` and returns the new text.
fn editedBy(a: Allocator, text: []const u8, change: *const fn (*Manifest) anyerror!void) ![]u8 {
    var target = try Manifest.parseFromYaml(a, text);
    defer target.deinit();
    try change(&target);
    return editAlloc(a, text, text, &target);
}

const test_changes = struct {
    fn addTo(m: *Manifest, spec: []const u8, name: []const u8, kind: manifest.DepKind) !void {
        var dep = try manifest.parseShorthandSpec(m.allocator, spec, name, kind);
        errdefer dep.deinit(m.allocator);
        try m.addDep(m.allocator, dep);
    }
    fn addLib(m: *Manifest) !void {
        try addTo(m, "path:../two", "two", .lib);
    }
    fn addAsset(m: *Manifest) !void {
        try addTo(m, "path:../more", "more", .asset);
    }
    fn addWeight(m: *Manifest) !void {
        try addTo(m, "hf://org/w@main", "w", .weight);
    }
    fn removeOne(m: *Manifest) !void {
        _ = m.removeDep("one");
    }
    fn removeData(m: *Manifest) !void {
        _ = m.removeDep("data");
    }
    fn newVersion(m: *Manifest) !void {
        const dep = m.findDep("one").?;
        m.allocator.free(dep.rev.?);
        dep.rev = null;
        dep.version = try m.allocator.dupe(u8, "^2.0.0");
    }
    fn patchShort(m: *Manifest) !void {
        const path = try m.allocator.dupe(u8, "s.patch");
        errdefer m.allocator.free(path);
        try m.findDep("short").?.patches.append(m.allocator, .{ .path = path });
    }
    fn noPatch(m: *Manifest) !void {
        var old = m.findDep("one").?.patches.orderedRemove(0);
        old.deinit(m.allocator);
    }
    fn otherSource(m: *Manifest) !void {
        _ = m.removeDep("one");
        try addTo(m, "path:../one", "one", .lib);
    }
    fn otherKind(m: *Manifest) !void {
        m.findDep("one").?.kind = .kernel;
    }
    fn nothing(_: *Manifest) !void {}
};

test "a change of quickpack.yaml keeps every other line" {
    const a = std.testing.allocator;
    const c = test_changes;
    const one = "    one:\n        repo: 'acme/one'   # quoted\n        # which version\n        tag: v1.0.0\n        patches:\n        - a.patch\n";
    // `old` in the file becomes `new`, and nothing else changes.
    const cases = [_]struct { change: *const fn (*Manifest) anyerror!void, old: []const u8, new: []const u8 }{
        .{ .change = c.nothing, .old = "", .new = "" },
        .{ .change = c.addLib, .old = "short: github:acme/short\n", .new = "short: github:acme/short\n    two:\n        source: path\n        path: ../two\n" },
        .{ .change = c.addAsset, .old = "  data: ../data\n", .new = "  data: ../data\n  more:\n    source: path\n    path: ../more\n" },
        .{ .change = c.addWeight, .old = "target: apple-silicon}\n", .new = "target: apple-silicon}\n\nweights:\n  w:\n    source: hf\n    repo: org/w\n    rev: main\n" },
        .{ .change = c.removeOne, .old = one, .new = "" },
        .{ .change = c.removeData, .old = "dependencies:\n  data: ../data\n", .new = "dependencies: {}\n" },
        .{ .change = c.newVersion, .old = "        tag: v1.0.0\n", .new = "        version: ^2.0.0\n" },
        .{ .change = c.patchShort, .old = "    short: github:acme/short\n", .new = "    short:\n        source: \"github:acme/short\"\n        patches:\n          - s.patch\n" },
        .{ .change = c.noPatch, .old = "        patches:\n        - a.patch\n", .new = "" },
        .{ .change = c.otherSource, .old = one, .new = "    one:\n        source: path\n        path: ../one\n" },
    };
    for (cases, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        for ([_][]const u8{ "", "\xEF\xBB\xBF" }) |mark| for ([_]bool{ false, true }) |crlf| {
            var text = try std.mem.concat(a, u8, &.{ mark, TEST_FILE });
            defer a.free(text);
            var want = if (case.old.len == 0) try a.dupe(u8, text) else try std.mem.replaceOwned(u8, a, text, case.old, case.new);
            defer a.free(want);
            if (crlf) for ([_]*[]u8{ &text, &want }) |s| {
                const other = try std.mem.replaceOwned(u8, a, s.*, "\n", "\r\n");
                a.free(s.*);
                s.* = other;
            };
            const got = try editedBy(a, text, case.change);
            defer a.free(got);
            try std.testing.expectEqualStrings(want, got);
        };
    }
    // Another kind: the entry leaves its section, and the comment above it stays.
    const rest = try std.mem.replaceOwned(u8, a, TEST_FILE, one, "");
    defer a.free(rest);
    const want = try std.mem.concat(a, u8, &.{ rest, "\nkernels:\n  one:\n    source: github\n    repo: acme/one\n    rev: refs/tags/v1.0.0\n    patches:\n      - a.patch\n" });
    defer a.free(want);
    const moved = try editedBy(a, TEST_FILE, c.otherKind);
    defer a.free(moved);
    try std.testing.expectEqualStrings(want, moved);
}

test "forms of quickpack.yaml that need more than a new line" {
    const a = std.testing.allocator;
    const c = test_changes;
    const cases = [_]struct { []const u8, *const fn (*Manifest) anyerror!void, []const u8 }{
        // Without a line end after the last line, and an empty section.
        .{ "libs:\n  one: ../one", c.addLib, "libs:\n  one: ../one\n  two:\n    source: path\n    path: ../two\n" },
        .{ "libs:\n  one: ../one", c.removeOne, "libs: {}\n" },
        .{ "libs:\n  one:\n    repo: acme/one\n    rev: v1", c.newVersion, "libs:\n  one:\n    repo: acme/one\n    version: ^2.0.0\n" },
        .{ "libs:\n  short: github:acme/short", c.patchShort, "libs:\n  short:\n    source: \"github:acme/short\"\n    patches:\n      - s.patch\n" },
        .{ "libs: {}", c.addLib, "libs:\n  two:\n    source: path\n    path: ../two\n" },
        .{ "libs:   # mine\n  one: ../one\n", c.removeOne, "libs: {}   # mine\n" },
        .{ "libs: {}   # mine\n", c.addLib, "libs:   # mine\n  two:\n    source: path\n    path: ../two\n" },
        // An entry on one line gets a new form, but keeps what it means.
        .{ "libs:\n  one: {repo: acme/one, rev: v1, endpoints: [cpu]}\n", c.newVersion, "libs:\n  one:\n    source: github\n    repo: acme/one\n    version: ^2.0.0\n    endpoints:\n      - cpu\n" },
        .{ "libs:\n  one: {repo: acme/one, rev: v1, entrypoints: {cpu: {library: l.so, target: apple-silicon, arch: arm64}}}\n", c.newVersion, "libs:\n  one:\n    source: github\n    repo: acme/one\n    version: ^2.0.0\n    entrypoints:\n      cpu:\n        library: l.so\n        target: apple-silicon\n        arch: arm64\n" },
        .{ "libs:\n  one: {repo: acme/one, rev: v1, size: 1234567}\n", c.newVersion, "libs:\n  one:\n    source: github\n    repo: acme/one\n    version: ^2.0.0\n    size: 1234567\n" },
        .{ "libs:\n  one: github:acme/one@v1\n", c.newVersion, "libs:\n  one:\n    source: github\n    repo: acme/one\n    version: ^2.0.0\n" },
    };
    for (cases, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const got = try editedBy(a, case[0], case[1]);
        defer a.free(got);
        try std.testing.expectEqualStrings(case[2], got);
    }
    // More than one entry on one line: qpk does not guess.
    for ([_][]const u8{ "libs: {one: ../one, x: ../x}\n", "{libs: {one: ../one}}\n" }) |text| {
        try std.testing.expectError(error.ManifestNotEditable, editedBy(a, text, c.addLib));
        try std.testing.expectError(error.ManifestNotEditable, editedBy(a, text, c.removeOne));
    }
}

test "a file that changed in between keeps both changes" {
    const a = std.testing.allocator;
    const c = test_changes;
    const last = "    short: github:acme/short\n";
    const tag = "        tag: v1.0.0\n";
    const version = "        version: ^2.0.0\n";
    // Somebody saves `new` for `old`, and qpk then makes `to` of `from`.
    const cases = [_]struct { change: *const fn (*Manifest) anyerror!void, old: []const u8, new: []const u8, from: []const u8, to: []const u8 }{
        .{ .change = c.addLib, .old = "  data: ../data\n", .new = "  data: ../other   # moved\n", .from = last, .to = last ++ "    two:\n        source: path\n        path: ../two\n" },
        .{ .change = c.removeData, .old = "# only assets\n", .new = "# all assets\n", .from = "dependencies:\n  data: ../data\n", .to = "dependencies: {}\n" },
        // Another setting of the same entry.
        .{ .change = c.newVersion, .old = "        - a.patch\n", .new = "        - a.patch\n        endpoints: [cpu]\n", .from = tag, .to = version },
        // The same change: the lines stay as the person wrote them.
        .{ .change = c.newVersion, .old = tag, .new = "        version: ^2.0.0   # mine\n", .from = version, .to = version },
    };
    for (cases, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var target = try Manifest.parseFromYaml(a, TEST_FILE);
        defer target.deinit();
        try case.change(&target);
        const now = try std.mem.replaceOwned(u8, a, TEST_FILE, case.old, case.new);
        defer a.free(now);
        const got = try editAlloc(a, now, TEST_FILE, &target);
        defer a.free(got);
        const want = try std.mem.replaceOwned(u8, a, now, case.from, case.to);
        defer a.free(want);
        try std.testing.expectEqualStrings(want, got);
    }
}

test "a file that changed in between in the same place is an error" {
    const a = std.testing.allocator;
    const c = test_changes;
    const cases = [_]struct { change: *const fn (*Manifest) anyerror!void, old: []const u8, new: []const u8 }{
        // Another version, no entry any more, another entry with the name of the new one.
        .{ .change = c.newVersion, .old = "tag: v1.0.0", .new = "tag: v3.0.0" },
        .{ .change = c.patchShort, .old = "    short: github:acme/short\n", .new = "" },
        .{ .change = c.addLib, .old = "    short: ", .new = "    two: github:acme/two\n    short: " },
        // The whole entry is written again, and it has a new setting.
        .{ .change = c.otherSource, .old = "        tag: v1.0.0\n", .new = "        tag: v1.0.0\n        endpoints: [cpu]\n" },
        // The entry goes, and it has another version, source or section now.
        .{ .change = c.removeOne, .old = "tag: v1.0.0", .new = "tag: v3.0.0" },
        .{ .change = c.removeData, .old = "data: ../data", .new = "data: ../other" },
        .{ .change = c.removeData, .old = "dependencies:", .new = "assets:" },
        // Only a comment is new, in lines that would go.
        .{ .change = c.removeOne, .old = "tag: v1.0.0", .new = "tag: v1.0.0   # needed" },
        .{ .change = c.otherKind, .old = "tag: v1.0.0", .new = "tag: v1.0.0   # needed" },
        .{ .change = c.otherSource, .old = "tag: v1.0.0", .new = "tag: v1.0.0   # needed" },
        .{ .change = c.newVersion, .old = "tag: v1.0.0", .new = "tag: v1.0.0   # needed" },
        .{ .change = c.patchShort, .old = "github:acme/short", .new = "github:acme/short   # needed" },
    };
    for (cases, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var target = try Manifest.parseFromYaml(a, TEST_FILE);
        defer target.deinit();
        try case.change(&target);
        const now = try std.mem.replaceOwned(u8, a, TEST_FILE, case.old, case.new);
        defer a.free(now);
        try std.testing.expect(!std.mem.eql(u8, now, TEST_FILE));
        try std.testing.expectError(error.ManifestChangedMeanwhile, editAlloc(a, now, TEST_FILE, &target));
    }
    // The entry stood on one line with quoted keys, and has a line for each key now.
    const read = "libs:\n  one: {\"repo\": acme/one, \"rev\": v1}\n";
    var target = try Manifest.parseFromYaml(a, read);
    defer target.deinit();
    try c.newVersion(&target);
    try std.testing.expectError(error.ManifestChangedMeanwhile, editAlloc(a, "libs:\n  one:\n    repo: acme/one\n    rev: v1\n", read, &target));
}

test "a version that qpk filled in stays out of the file until the person asks for one" {
    const a = std.testing.allocator;
    const change = struct {
        fn patch(m: *Manifest) !void {
            const path = try m.allocator.dupe(u8, "m.patch");
            errdefer m.allocator.free(path);
            try m.findDep("m").?.patches.append(m.allocator, .{ .path = path });
        }
        fn pin(m: *Manifest) !void {
            m.findDep("m").?.ref_from_default = false;
        }
    };
    const text = "backends:\n  m: backend:metal\n";
    const patched = try editedBy(a, text, change.patch);
    defer a.free(patched);
    try std.testing.expectEqualStrings("backends:\n  m:\n    source: \"backend:metal\"\n    patches:\n      - m.patch\n", patched);
    // This form needs a whole new entry, which would name the version.
    try std.testing.expectError(error.ManifestNotEditable, editedBy(a, "backends:\n  m: {source: \"backend:metal\"}\n", change.patch));

    const pinned = try editedBy(a, text, change.pin);
    defer a.free(pinned);
    try std.testing.expect(std.mem.startsWith(u8, pinned, "backends:\n  m:\n    source: \"backend:metal\"\n    rev: "));
    var back = try Manifest.parseFromYaml(a, pinned);
    defer back.deinit();
    try std.testing.expect(!back.findDepConst("m").?.ref_from_default);
}

test "an entry of `dependencies:` stays there beside `assets:`" {
    const a = std.testing.allocator;
    const change = struct {
        fn version(m: *Manifest) !void {
            const dep = m.findDep("d").?;
            m.allocator.free(dep.rev.?);
            dep.rev = try m.allocator.dupe(u8, "v2");
        }
    }.version;
    const got = try editedBy(a, "dependencies:\n  d: github:acme/d@v1\nassets:\n  e: ../e\n", change);
    defer a.free(got);
    try std.testing.expectEqualStrings("dependencies:\n  d:\n    source: github\n    repo: acme/d\n    rev: v2\nassets:\n  e: ../e\n", got);
}

/// Another version of `one` in the manifest of `TEST_FILE`, with a checksum for the old one.
fn anotherVersion(a: Allocator, spec: []const u8) !Manifest {
    const text = try std.mem.replaceOwned(u8, a, TEST_FILE, "        tag: v1.0.0\n", "        rev: v1\n        sha256: abababababababababababababababababababababababababababababababab\n        citation: A paper\n        bibtex: \"@misc{one}\"\n");
    defer a.free(text);
    var m = try Manifest.parseFromYaml(a, text);
    errdefer m.deinit();
    var dep = try manifest.parseShorthandSpec(a, spec, "one", .asset);
    errdefer dep.deinit(a);
    try std.testing.expect(startFromDeclaredKind(&m, &dep));
    try putDep(a, &m, &dep, false);
    return m;
}

test "another version of a declared package keeps its settings, and its checksum only for the same version" {
    const a = std.testing.allocator;
    for ([_]struct { []const u8, bool }{ .{ "github:acme/one@v1", true }, .{ "github:acme/one@v2", false } }) |case| {
        var m = try anotherVersion(a, case[0]);
        defer m.deinit();
        const dep = m.findDepConst("one").?;
        try std.testing.expectEqual(manifest.DepKind.lib, dep.kind);
        try std.testing.expectEqual(@as(usize, 1), dep.patches.items.len);
        try std.testing.expectEqualStrings("A paper", dep.citation orelse "");
        try std.testing.expectEqualStrings("@misc{one}", dep.bibtex orelse "");
        try std.testing.expectEqual(case[1], dep.sha256 != null);
    }
}

test "another version of a declared package changes only the line of the version" {
    const a = std.testing.allocator;
    const text = "libs:\n  one:   # mine\n    repo: acme/one\n    rev: v1\n    citation: A paper   # why\n    bibtex: \"@misc{one}\"\n";
    var m = try Manifest.parseFromYaml(a, text);
    defer m.deinit();
    var dep = try manifest.parseShorthandSpec(a, "github:acme/one@v2", "one", .asset);
    try std.testing.expect(startFromDeclaredKind(&m, &dep));
    try putDep(a, &m, &dep, false);
    const got = try editAlloc(a, text, text, &m);
    defer a.free(got);
    try std.testing.expectEqualStrings("libs:\n  one:   # mine\n    repo: acme/one\n    rev: v2\n    citation: A paper   # why\n    bibtex: \"@misc{one}\"\n", got);
}

test "the checksums of pinned files stay only for the same version" {
    const a = std.testing.allocator;
    const sha = "abababababababababababababababababababababababababababababababab";
    const own = "a.json: " ++ sha;
    const other = "a.json: {source: \"hf://org/x@" ++ sha[0..40] ++ "\", sha256: " ++ sha ++ "}";
    for ([_]struct { file: []const u8, spec: []const u8, refused: bool }{
        .{ .file = own, .spec = "hf://org/w@v1", .refused = false },
        .{ .file = own, .spec = "hf://org/w@v2", .refused = true },
        .{ .file = other, .spec = "hf://org/w@v2", .refused = false },
    }) |case| {
        const text = try std.mem.concat(a, u8, &.{ "weights:\n  w:\n    source: hf\n    repo: org/w\n    rev: v1\n    files:\n      ", case.file, "\n" });
        defer a.free(text);
        var m = try Manifest.parseFromYaml(a, text);
        defer m.deinit();
        var dep = try manifest.parseShorthandSpec(a, case.spec, "w", .weight);
        if (case.refused) {
            defer dep.deinit(a);
            try std.testing.expectError(error.PinnedFilesOfAnotherVersion, putDep(a, &m, &dep, false));
            try std.testing.expectEqualStrings("v1", m.findDepConst("w").?.rev.?);
        } else {
            try putDep(a, &m, &dep, false);
            try std.testing.expectEqual(@as(usize, 1), m.findDepConst("w").?.pinned_files.items.len);
        }
    }
}

/// A value for every field of `Manifest` and `DepSpec` that a project's file can set.
const FULL_FILE =
    \\schema: 2
    \\package:
    \\  name: app
    \\  version: 0.1.0
    \\  kind: lib
    \\  header: include/app.h
    \\  language: zig
    \\  cli: app
    \\  tag_prefix: app
    \\  publish: false
    \\  standalone: false
    \\  description: "An app: with a colon"
    \\  license: MIT
    \\  citation: "Authors (2026): An app."
    \\  bibtex: "@software{app, title={App}}"
    \\  tags: [llm, text-gen]
    \\licenses:
    \\  check: false
    \\  allow: [MIT]
    \\  deny: [GPL-3.0-only]
    \\  allow_unknown: true
    \\  allow_copyleft: true
    \\  waive: [{package: one, path: LICENSE, sha256: abababababababababababababababababababababababababababababababab, reason: read}]
    \\security:
    \\  waive: [{path: bin/x, sha256: abababababababababababababababababababababababababababababababab, reason: read}]
    \\endpoints: [cpu, metal]
    \\entrypoints:
    \\  cpu: {library: l.so, symbol: l_init, shutdown_symbol: l_end, build: [cc, "a:b"], target: linux, arch: arm64}
    \\bin: {tool: bin/tool}
    \\scripts: {build: make, test: make test}
    \\libs:
    \\  one:
    \\    source: git
    \\    repo: acme/one
    \\    url: "https://example.org/one.git"
    \\    subdir: sub
    \\    version: ^1.2.0
    \\    sha256: abababababababababababababababababababababababababababababababab
    \\    build: {default: make, linux: [make, "x, y"], macos: make mac}
    \\    limits: {entries: 10, bytes: 20}
    \\    source_only: true
    \\    size: 24 GiB
    \\    citation: "Authors (2026): One."
    \\    bibtex: "@misc{one, title={One}}"
    \\    endpoints: [cpu, metal]
    \\    adapter:
    \\      kind: cmake
    \\      language: cpp
    \\      build: make
    \\      library: l.so
    \\      symbol: l_init
    \\      shutdown_symbol: l_end
    \\      include: include
    \\      header: l.h
    \\      shim: shim.c
    \\      env: {CFLAGS: -O2}
    \\      entrypoints: {cpu: {library: l.so}}
    \\      extra_deps:
    \\        near: {kind: kernel, source: github, repo: acme/near, subdir: sub, version: "^1.0.0", build: make}
    \\    patches: [b.patch, {path: a.txt, replace: src/a.txt}]
    \\    files: [a.txt, b.txt]
    \\    entrypoints: {cpu: {library: l.so, build: {linux: make}}}
    \\  two: {source: path, path: ../two, rev: v1, adapter: two.yaml}
    \\  three:
    \\    source: github
    \\    repo: acme/three
    \\    version: ^1.0.0
    \\    publisher_key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f
    \\weights:
    \\  w:
    \\    source: hf
    \\    repo: org/w
    \\    rev: main
    \\    optional: true
    \\    size: 1234567
    \\    files:
    \\      a.json: abababababababababababababababababababababababababababababababab
    \\      b.json: {source: "hf://org/x@abababababababababababababababababababab", sha256: abababababababababababababababababababababababababababababababab, path: c.json}
    \\
;

test "every field of a manifest survives qpk's own writer, and a copy of the dependency" {
    const a = std.testing.allocator;
    var m = try Manifest.parseFromYaml(a, FULL_FILE);
    defer m.deinit();
    const text = try m.fileTextAlloc(a);
    defer a.free(text);
    var back = try Manifest.parseFromYaml(a, text);
    defer back.deinit();

    // `editAlloc` compares two manifests after this way, so a field that gets lost here changes silently.
    const empty: Manifest = .{ .allocator = a, .name = &.{} };
    inline for (@typeInfo(Manifest).@"struct".field_names) |field| {
        errdefer std.debug.print("field {s}\n", .{field});
        const value = fieldPtr(&m, field).*;
        if (std.mem.eql(u8, field, "deps")) {
            try std.testing.expectEqual(m.deps.items.len, back.deps.items.len);
        } else if (!std.mem.eql(u8, field, "allocator")) {
            try std.testing.expect(!same(value, fieldPtr(&empty, field).*));
            try std.testing.expect(same(value, fieldPtr(&back, field).*));
        }
    }
    const none: DepSpec = .{ .name = &.{} };
    inline for (std.enums.values(DepField)) |f| {
        errdefer std.debug.print("dependency field {s}\n", .{@tagName(f)});
        var set = false;
        for (m.deps.items) |*dep| {
            const value = fieldPtr(dep, @tagName(f)).*;
            set = set or !same(value, fieldPtr(&none, @tagName(f)).*);
            try std.testing.expect(same(value, fieldPtr(back.findDepConst(dep.name).?, @tagName(f)).*));
            var copy = try dep.clone(a);
            defer copy.deinit(a);
            try std.testing.expect(same(value, fieldPtr(&copy, @tagName(f)).*));
        }
        // Without a value in `FULL_FILE`, a field that gets lost would not show.
        try std.testing.expectEqual(DEP_FIELDS.get(f).group != .derived, set);
    }
}

test "a manifest that qpk writes into a package lacks only target, arch and an exact size" {
    const a = std.testing.allocator;
    const no_notes = try std.mem.replaceOwned(u8, a, FULL_FILE, ", target: linux, arch: arm64", "");
    defer a.free(no_notes);
    const plain = try std.mem.replaceOwned(u8, a, no_notes, "size: 1234567", "size: 1.2 MiB");
    defer a.free(plain);
    var m = try Manifest.parseFromYaml(a, plain);
    defer m.deinit();
    const file = try m.fileTextAlloc(a);
    defer a.free(file);
    const generated = try m.serialize(a);
    defer a.free(generated);
    try std.testing.expectEqualStrings(file, generated);
}

test "error-path: anotherVersion" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var m = try anotherVersion(a, "github:acme/one@v2");
            m.deinit();
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

/// Adds a dependency to `TEST_FILE` in the project of `cfg`, while somebody else saves the file.
fn addWhileSaved(a: Allocator, io: std.Io, cfg: activation.JournalConfig) !void {
    var renamed = false;
    {
        var gen = try Generation.openWrite(a, io, cfg);
        defer gen.deinit();
        try gen.writeManifestTracked(TEST_FILE, &renamed);
    }
    var gen = try Generation.openWrite(a, io, cfg);
    defer gen.deinit();
    var m = try Manifest.parseFromYaml(a, (try gen.manifest()).?);
    defer m.deinit();
    try test_changes.addLib(&m);
    const proposed = try proposeAlloc(a, &gen, &m);
    defer a.free(proposed);
    try gen.writeManifestTracked(TEST_FILE ++ "# saved in between\n", &renamed);
    try write(a, &gen, proposed, &renamed);
}

test "error-path: addWhileSaved" {
    const fsopen = @import("fsopen");
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var dir = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    const cfg: activation.JournalConfig = .{
        .anchor_fd = dir.fd,
        .anchor_path = root,
        .live_rel = ".quickpack",
        .history_rel = ".qpk-history",
        .marker_name = ".marker",
        .external_target = manifest.LOCK_FILE,
        .manifest_target = manifest.MANIFEST_FILE,
        .verify_fn = struct {
            fn verify(_: Allocator, _: std.Io, _: []const u8, _: []const u8) !void {}
        }.verify,
    };

    try addWhileSaved(gpa, io, cfg);
    {
        var gen = try Generation.openRead(gpa, io, cfg);
        defer gen.deinit();
        const text = (try gen.manifest()).?;
        try std.testing.expect(std.mem.indexOf(u8, text, "    two:\n        source: path\n") != null);
        try std.testing.expect(std.mem.endsWith(u8, text, "# saved in between\n"));
    }

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, jcfg: activation.JournalConfig) !void {
            try addWhileSaved(a, io_h, jcfg);
        }
    }.body, .{ io, cfg });
    try std.testing.expect(runs >= 2);
}

test "error-path: editedBy" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            for ([_]*const fn (*Manifest) anyerror!void{ test_changes.patchShort, test_changes.newVersion, test_changes.otherKind }) |change| {
                const got = try editedBy(a, TEST_FILE, change);
                a.free(got);
            }
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}
