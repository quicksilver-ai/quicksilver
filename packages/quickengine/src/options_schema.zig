// SPDX-License-Identifier: Apache-2.0
//! Engine-declared open-time options (`qs_engine_options_schema_v1`, #1656).
//!
//! An engine keeps one `[]const OptionSpec` table. The table answers the optional exported symbol
//! `qs_engine_options_schema_v1` (`copyOutOptionsSchemaJson`) and checks `Open.options_json` in the
//! engine's `open` (`validateOptionsJsonSpecs`). A host reads the exported list with
//! `parseOptionsSchemaJson` and checks values with `validateOptionsJson`, which runs the same code.

const std = @import("std");
const qsyaml = @import("qsyaml");

const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Writer = std.Io.Writer;

/// Optional symbol an engine library exports beside `qs_engine_plugin_init_v2`.
pub const OPTIONS_SCHEMA_SYMBOL = "qs_engine_options_schema_v1";
pub const OPTIONS_SCHEMA_FORMAT: i64 = 1;
/// A host refuses a longer list.
pub const MAX_OPTIONS_SCHEMA_BYTES: usize = 64 * 1024;

/// Returns the byte length of the list. Copies it to `out_buf` only if `cap` is large enough.
/// Must not open a model or allocate GPU resources.
pub const EngineOptionsSchemaV1Fn = *const fn (out_buf: ?[*]u8, cap: usize) callconv(.c) usize;

pub const OptionKind = enum {
    integer,
    number,
    boolean,
    string,
    /// A string to the host. Only the engine knows what it is relative to and whether it must exist.
    path,
    choice,
    /// Set only by `parseOptionsSchemaJson`, for an option that uses a type or field newer than this
    /// code. Its value is left to the engine.
    unknown,
};

pub const OptionSpec = struct {
    name: []const u8,
    kind: OptionKind,
    /// JSON literal of the matching type, for example `"512"` or `"\"auto\""`.
    default_json: []const u8,
    /// One line of text.
    help: []const u8,
    /// Only for `.choice`.
    choices: []const []const u8 = &.{},
    /// Only for `.integer`.
    min_int: ?i64 = null,
    max_int: ?i64 = null,
    /// Only for `.number`.
    min_num: ?f64 = null,
    max_num: ?f64 = null,
    /// Text for the help. It never refuses a value.
    applies_to: []const []const u8 = &.{},
    /// The type as written in the list. Set only by `parseOptionsSchemaJson`, for `.unknown`.
    unknown_type: []const u8 = "",

    pub fn typeName(self: *const OptionSpec) []const u8 {
        return if (self.kind == .unknown) self.unknown_type else @tagName(self.kind);
    }

    fn accepts(self: *const OptionSpec, value: Value) bool {
        switch (self.kind) {
            .integer => {
                if (value != .integer) return false;
                if (self.min_int) |m| if (value.integer < m) return false;
                if (self.max_int) |m| if (value.integer > m) return false;
                return true;
            },
            .number => {
                const n = finiteNumber(value) orelse return false;
                if (self.min_num) |m| if (n < m) return false;
                if (self.max_num) |m| if (n > m) return false;
                return true;
            },
            .boolean => return value == .bool,
            .string, .path => return value == .string,
            .choice => return value == .string and contains(self.choices, value.string),
            .unknown => return true,
        }
    }
};

/// Message and option name of the last refusal.
pub const OptionsDiagnostic = struct {
    buf: [1024]u8 = undefined,
    len: usize = 0,
    key_buf: [128]u8 = undefined,
    /// Length of the whole name, which can be more than `key_buf` holds.
    key_len: usize = 0,

    pub fn message(self: *const OptionsDiagnostic) []const u8 {
        return self.buf[0..self.len];
    }

    /// Name of the refused option, cut to the size of `key_buf`. Empty if the refusal is not about
    /// one option.
    pub fn key(self: *const OptionsDiagnostic) []const u8 {
        return self.key_buf[0..@min(self.key_len, self.key_buf.len)];
    }

    /// True if the refusal is about the option `name`. Works for names of any length.
    pub fn isAbout(self: *const OptionsDiagnostic, name: []const u8) bool {
        return name.len > 0 and name.len == self.key_len and std.mem.startsWith(u8, name, self.key());
    }

    pub fn set(self: *OptionsDiagnostic, comptime fmt: []const u8, args: anytype) void {
        const ellipsis = "...";
        var w = Writer.fixed(self.buf[0 .. self.buf.len - ellipsis.len]);
        self.key_len = 0;
        if (w.print(fmt, args)) {
            self.len = w.end;
        } else |_| {
            @memcpy(self.buf[w.end..][0..ellipsis.len], ellipsis);
            self.len = w.end + ellipsis.len;
        }
    }

    fn setForKey(self: *OptionsDiagnostic, name: []const u8, comptime fmt: []const u8, args: anytype) void {
        self.set(fmt, args);
        self.key_len = name.len;
        const kept = @min(name.len, self.key_buf.len);
        @memcpy(self.key_buf[0..kept], name[0..kept]);
    }
};

/// A parsed option list. Owns its memory.
pub const OptionsSchema = struct {
    arena: std.heap.ArenaAllocator,
    /// The list has a newer format than this code. `options` is empty and nothing can be checked.
    newer_format: bool = false,
    options: []const OptionSpec = &.{},

    pub fn deinit(self: *OptionsSchema) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn find(self: *const OptionsSchema, name: []const u8) ?*const OptionSpec {
        return findSpec(self.options, name);
    }
};

fn findSpec(specs: []const OptionSpec, name: []const u8) ?*const OptionSpec {
    for (specs) |*spec| {
        if (std.mem.eql(u8, spec.name, name)) return spec;
    }
    return null;
}

fn contains(list: []const []const u8, item: []const u8) bool {
    for (list) |s| {
        if (std.mem.eql(u8, s, item)) return true;
    }
    return false;
}

fn finiteNumber(value: Value) ?f64 {
    const n: f64 = switch (value) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return null,
        else => return null,
    };
    return if (std.math.isFinite(n)) n else null;
}

// ── Engine side ──────────────────────────────────────────────────────────────

fn writeStringArray(list: []const []const u8, w: *Writer) Writer.Error!void {
    try w.writeByte('[');
    for (list, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        try std.json.Stringify.encodeJsonString(s, .{}, w);
    }
    try w.writeByte(']');
}

fn writeOptionsSchemaJson(specs: []const OptionSpec, w: *Writer) Writer.Error!void {
    try w.print("{{\"schema\":{d},\"options\":[", .{OPTIONS_SCHEMA_FORMAT});
    for (specs, 0..) |*spec, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"name\":");
        try std.json.Stringify.encodeJsonString(spec.name, .{}, w);
        try w.writeAll(",\"type\":");
        try std.json.Stringify.encodeJsonString(spec.typeName(), .{}, w);
        try w.print(",\"default\":{s}", .{spec.default_json});
        if (spec.min_int) |m| try w.print(",\"min\":{d}", .{m});
        if (spec.max_int) |m| try w.print(",\"max\":{d}", .{m});
        if (spec.min_num) |m| try w.print(",\"min\":{d}", .{m});
        if (spec.max_num) |m| try w.print(",\"max\":{d}", .{m});
        if (spec.choices.len > 0) {
            try w.writeAll(",\"choices\":");
            try writeStringArray(spec.choices, w);
        }
        if (spec.applies_to.len > 0) {
            try w.writeAll(",\"applies_to\":");
            try writeStringArray(spec.applies_to, w);
        }
        try w.writeAll(",\"help\":");
        try std.json.Stringify.encodeJsonString(spec.help, .{}, w);
        try w.writeByte('}');
    }
    try w.writeAll("]}");
}

pub fn formatOptionsSchemaJsonAlloc(allocator: Allocator, specs: []const OptionSpec) Allocator.Error![]u8 {
    var aw: Writer.Allocating = .init(allocator);
    defer aw.deinit();
    writeOptionsSchemaJson(specs, &aw.writer) catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

/// Body of an engine's `qs_engine_options_schema_v1`. Returns 0, which a host refuses, if the list
/// could not be written.
pub fn copyOutOptionsSchemaJson(specs: []const OptionSpec, out_buf: ?[*]u8, cap: usize) usize {
    var counter: Writer.Discarding = .init(&.{});
    writeOptionsSchemaJson(specs, &counter.writer) catch return 0;
    const needed: usize = @intCast(counter.fullCount());
    if (out_buf) |dst| {
        if (cap >= needed) {
            var w = Writer.fixed(dst[0..needed]);
            writeOptionsSchemaJson(specs, &w) catch return 0;
        }
    }
    return needed;
}

/// For an engine's own tests: refuses a table that a host would refuse.
pub fn checkOptionSpecs(
    allocator: Allocator,
    specs: []const OptionSpec,
    diag: *OptionsDiagnostic,
) SchemaError!void {
    // The list has one "min" and one "max", so a host would enforce a bound that `accepts` ignores.
    for (specs) |*spec| {
        const wrong_int = spec.kind != .integer and (spec.min_int != null or spec.max_int != null);
        const wrong_num = spec.kind != .number and (spec.min_num != null or spec.max_num != null);
        if (wrong_int or wrong_num) return malformed(diag, spec.name, "has a bound for another type");
    }
    const json = try formatOptionsSchemaJsonAlloc(allocator, specs);
    defer allocator.free(json);
    if (json.len > MAX_OPTIONS_SCHEMA_BYTES) {
        diag.set("the option list has {d} bytes; the limit is {d}", .{ json.len, MAX_OPTIONS_SCHEMA_BYTES });
        return error.InvalidOptionsSchema;
    }
    var schema = try parseOptionsSchemaJson(allocator, json, diag);
    defer schema.deinit();
    for (schema.options) |*spec| {
        if (spec.kind == .unknown) {
            diag.setForKey(spec.name, "option {f} has no known type", .{std.json.fmt(spec.name, .{})});
            return error.InvalidOptionsSchema;
        }
    }
}

// ── Host side ────────────────────────────────────────────────────────────────

pub const SchemaError = error{ InvalidOptionsSchema, OutOfMemory };

/// Parses an engine's option list. A malformed list is an error. A list or an option that uses
/// something newer than this code is not: see `OptionsSchema.newer_format` and `OptionKind.unknown`.
pub fn parseOptionsSchemaJson(
    allocator: Allocator,
    json: []const u8,
    diag: *OptionsDiagnostic,
) SchemaError!OptionsSchema {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();

    const root = qsyaml.json.parseFromSliceLeaky(Value, aa, json, .{ .allocate = .alloc_always }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NestingTooDeep => {
            diag.set("the option list exceeds maximum JSON nesting depth ({d})", .{qsyaml.json.MAX_NESTING_DEPTH});
            return error.InvalidOptionsSchema;
        },
        else => {
            diag.set("the option list is not valid JSON ({s})", .{@errorName(err)});
            return error.InvalidOptionsSchema;
        },
    };
    if (root != .object) {
        diag.set("the option list must be a JSON object", .{});
        return error.InvalidOptionsSchema;
    }
    const schema_version = root.object.get("schema") orelse .null;
    if (schema_version != .integer or schema_version.integer < 1) {
        diag.set("the option list has no valid \"schema\" version", .{});
        return error.InvalidOptionsSchema;
    }
    if (schema_version.integer > OPTIONS_SCHEMA_FORMAT) return .{ .arena = arena, .newer_format = true };
    for (root.object.keys()) |k| {
        if (!contains(&.{ "schema", "options" }, k)) return .{ .arena = arena, .newer_format = true };
    }

    const list = root.object.get("options") orelse .null;
    if (list != .array) {
        diag.set("the option list has no \"options\" array", .{});
        return error.InvalidOptionsSchema;
    }
    const options = try aa.alloc(OptionSpec, list.array.items.len);
    for (list.array.items, 0..) |item, i| {
        options[i] = try parseOption(aa, item, i, diag);
        if (findSpec(options[0..i], options[i].name) != null) {
            return malformed(diag, options[i].name, "is listed twice");
        }
    }
    return .{ .arena = arena, .options = options };
}

fn malformed(diag: *OptionsDiagnostic, name: []const u8, comptime what: []const u8) error{InvalidOptionsSchema} {
    diag.setForKey(name, "option {f} in the option list " ++ what, .{std.json.fmt(name, .{})});
    return error.InvalidOptionsSchema;
}

fn isOptionName(s: []const u8) bool {
    if (s.len == 0 or !std.ascii.isLower(s[0])) return false;
    for (s) |c| {
        if (!std.ascii.isLower(c) and !std.ascii.isDigit(c) and c != '_') return false;
    }
    return true;
}

/// True for a character that can control a terminal or start a new line there: C0, DEL, C1 and the
/// Unicode line and paragraph separators.
pub fn isTerminalControl(cp: u21) bool {
    return switch (cp) {
        0...0x1f, 0x7f...0x9f, 0x2028, 0x2029 => true,
        else => false,
    };
}

/// The host prints these texts on a terminal.
pub fn isOneLineText(s: []const u8) bool {
    if (s.len == 0) return false;
    const view = std.unicode.Utf8View.init(s) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (isTerminalControl(cp)) return false;
    }
    return true;
}

fn textArray(aa: Allocator, value: Value) error{ BadTextArray, OutOfMemory }![]const []const u8 {
    if (value != .array or value.array.items.len == 0) return error.BadTextArray;
    const out = try aa.alloc([]const u8, value.array.items.len);
    for (value.array.items, 0..) |item, i| {
        if (item != .string or !isOneLineText(item.string)) return error.BadTextArray;
        if (contains(out[0..i], item.string)) return error.BadTextArray;
        out[i] = item.string;
    }
    return out;
}

const OPTION_FIELDS = [_][]const u8{ "name", "type", "default", "min", "max", "choices", "applies_to", "help" };

fn parseOption(aa: Allocator, item: Value, index: usize, diag: *OptionsDiagnostic) SchemaError!OptionSpec {
    const obj = if (item == .object) item.object else {
        diag.set("entry {d} of the option list is not an object", .{index});
        return error.InvalidOptionsSchema;
    };
    const name_v = obj.get("name") orelse .null;
    if (name_v != .string or !isOptionName(name_v.string)) {
        diag.set("entry {d} of the option list has no valid \"name\"", .{index});
        return error.InvalidOptionsSchema;
    }
    const name = name_v.string;
    const type_v = obj.get("type") orelse .null;
    if (type_v != .string or !isOneLineText(type_v.string)) return malformed(diag, name, "has no valid \"type\"");

    var kind = std.meta.stringToEnum(OptionKind, type_v.string) orelse .unknown;
    for (obj.keys()) |k| {
        if (!contains(&OPTION_FIELDS, k)) kind = .unknown;
    }

    const default_v = obj.get("default") orelse {
        return malformed(diag, name, "has no \"default\"");
    };
    const help_v = obj.get("help") orelse .null;
    if (help_v != .string or !isOneLineText(help_v.string)) {
        return malformed(diag, name, "needs one line of \"help\"");
    }
    var spec: OptionSpec = .{
        .name = name,
        .kind = kind,
        .default_json = try std.json.Stringify.valueAlloc(aa, default_v, .{}),
        .help = help_v.string,
    };
    if (kind == .unknown) {
        spec.unknown_type = type_v.string;
        return spec;
    }

    if (obj.get("applies_to")) |v| {
        spec.applies_to = textArray(aa, v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.BadTextArray => return malformed(diag, name, "has an invalid \"applies_to\""),
        };
    }
    if ((kind == .choice) != obj.contains("choices")) {
        return malformed(diag, name, "must have \"choices\" if, and only if, its type is choice");
    }
    if (obj.get("choices")) |v| {
        spec.choices = textArray(aa, v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.BadTextArray => return malformed(diag, name, "has invalid \"choices\""),
        };
    }
    const min = obj.get("min");
    const max = obj.get("max");
    switch (kind) {
        .integer => {
            if (min) |v| spec.min_int = if (v == .integer) v.integer else return malformed(diag, name, "has an invalid \"min\"");
            if (max) |v| spec.max_int = if (v == .integer) v.integer else return malformed(diag, name, "has an invalid \"max\"");
        },
        .number => {
            if (min) |v| spec.min_num = finiteNumber(v) orelse return malformed(diag, name, "has an invalid \"min\"");
            if (max) |v| spec.max_num = finiteNumber(v) orelse return malformed(diag, name, "has an invalid \"max\"");
        },
        else => if (min != null or max != null) {
            return malformed(diag, name, "has a \"min\" or \"max\", which only numbers can have");
        },
    }
    if (!spec.accepts(default_v)) return malformed(diag, name, "has a \"default\" that it does not accept");
    return spec;
}

// ── Shared value check ───────────────────────────────────────────────────────

pub const OptionsError = error{ InvalidOptions, OutOfMemory };

/// Checks `options_json` against an engine's own table. Empty text means no options.
pub fn validateOptionsJsonSpecs(
    allocator: Allocator,
    specs: []const OptionSpec,
    options_json: []const u8,
    diag: *OptionsDiagnostic,
) OptionsError!void {
    if (options_json.len == 0) return;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const root = qsyaml.json.parseFromSliceLeaky(Value, arena.allocator(), options_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NestingTooDeep => {
            diag.set("the engine options exceed maximum JSON nesting depth ({d})", .{qsyaml.json.MAX_NESTING_DEPTH});
            return error.InvalidOptions;
        },
        else => {
            diag.set("the engine options are not valid JSON ({s})", .{@errorName(err)});
            return error.InvalidOptions;
        },
    };
    if (root != .object) {
        diag.set("the engine options must be a JSON object", .{});
        return error.InvalidOptions;
    }
    for (root.object.keys(), root.object.values()) |name, value| {
        const quoted_name = std.json.fmt(name, .{});
        const spec = findSpec(specs, name) orelse {
            diag.setForKey(name, "unknown engine option {f}; the engine accepts: {f}", .{ quoted_name, NameList{ .specs = specs } });
            return error.InvalidOptions;
        };
        if (!spec.accepts(value)) {
            diag.setForKey(name, "engine option {f} must be {f}, got {f}", .{ quoted_name, Expected{ .spec = spec }, std.json.fmt(value, .{}) });
            return error.InvalidOptions;
        }
    }
}

/// Checks `options_json` against a list read from an engine. A list in a newer format accepts all.
pub fn validateOptionsJson(
    allocator: Allocator,
    schema: *const OptionsSchema,
    options_json: []const u8,
    diag: *OptionsDiagnostic,
) OptionsError!void {
    if (schema.newer_format) return;
    return validateOptionsJsonSpecs(allocator, schema.options, options_json, diag);
}

const NameList = struct {
    specs: []const OptionSpec,

    pub fn format(self: NameList, w: *Writer) Writer.Error!void {
        if (self.specs.len == 0) return w.writeAll("no options");
        for (self.specs, 0..) |*spec, i| {
            if (i > 0) try w.writeAll(", ");
            try w.writeAll(spec.name);
        }
    }
};

const Expected = struct {
    spec: *const OptionSpec,

    pub fn format(self: Expected, w: *Writer) Writer.Error!void {
        const spec = self.spec;
        switch (spec.kind) {
            .integer => {
                try w.writeAll("an integer");
                try writeBounds(w, spec.min_int, spec.max_int);
            },
            .number => {
                try w.writeAll("a number");
                try writeBounds(w, spec.min_num, spec.max_num);
            },
            .boolean => try w.writeAll("true or false"),
            .string => try w.writeAll("a string"),
            .path => try w.writeAll("a path string"),
            .choice => {
                try w.writeAll("one of: ");
                for (spec.choices, 0..) |c, i| {
                    if (i > 0) try w.writeAll(", ");
                    try w.writeAll(c);
                }
            },
            .unknown => try w.print("a value of type {s}", .{spec.unknown_type}),
        }
    }

    fn writeBounds(w: *Writer, min: anytype, max: anytype) Writer.Error!void {
        if (min) |m| try w.print(", at least {d}", .{m});
        if (max) |m| try w.print(", at most {d}", .{m});
    }
};

// ── Tests ────────────────────────────────────────────────────────────────────

const TEST_SPECS = [_]OptionSpec{
    .{ .name = "prefill_chunk", .kind = .integer, .default_json = "512", .min_int = 1, .max_int = 65536, .help = "Prompt tokens per chunk." },
    .{ .name = "ratio", .kind = .number, .default_json = "0.5", .min_num = 0, .max_num = 1, .help = "A \"quoted\" ratio." },
    .{ .name = "warm", .kind = .boolean, .default_json = "true", .help = "Warm up." },
    .{ .name = "tag", .kind = .string, .default_json = "\"\"", .help = "Any text." },
    .{ .name = "draft_model", .kind = .path, .default_json = "\"\"", .help = "Draft model folder." },
    .{ .name = "route", .kind = .choice, .choices = &.{ "auto", "hint8" }, .default_json = "\"auto\"", .applies_to = &.{"hint8"}, .help = "Weight route." },
};

fn expectRefused(specs: []const OptionSpec, json: []const u8, key: []const u8, want: []const u8) !void {
    var diag: OptionsDiagnostic = .{};
    try std.testing.expectError(error.InvalidOptions, validateOptionsJsonSpecs(std.testing.allocator, specs, json, &diag));
    try std.testing.expectEqualStrings(key, diag.key());
    try std.testing.expectEqualStrings(want, diag.message());
}

test "#1656: an engine table survives the copy-out and parse unchanged" {
    var diag: OptionsDiagnostic = .{};
    try checkOptionSpecs(std.testing.allocator, &TEST_SPECS, &diag);

    const needed = copyOutOptionsSchemaJson(&TEST_SPECS, null, 0);
    const buf = try std.testing.allocator.alloc(u8, needed + 1);
    defer std.testing.allocator.free(buf);

    @memset(buf, 0xaa);
    try std.testing.expectEqual(needed, copyOutOptionsSchemaJson(&TEST_SPECS, buf.ptr, needed - 1));
    for (buf) |b| try std.testing.expectEqual(@as(u8, 0xaa), b);

    try std.testing.expectEqual(needed, copyOutOptionsSchemaJson(&TEST_SPECS, buf.ptr, needed));
    try std.testing.expectEqual(@as(u8, 0xaa), buf[needed]);

    var schema = try parseOptionsSchemaJson(std.testing.allocator, buf[0..needed], &diag);
    defer schema.deinit();
    try std.testing.expect(!schema.newer_format);
    try std.testing.expectEqualDeep(@as([]const OptionSpec, &TEST_SPECS), schema.options);
}

test "#1656: values are checked by name, type, range and choice" {
    var diag: OptionsDiagnostic = .{};
    for ([_][]const u8{
        "",
        "{}",
        "{\"prefill_chunk\":1,\"ratio\":1,\"warm\":false,\"tag\":\"x\",\"draft_model\":\"/no/such/folder\",\"route\":\"hint8\"}",
        "{\"prefill_chunk\":65536,\"ratio\":0.25}",
    }) |ok| try validateOptionsJsonSpecs(std.testing.allocator, &TEST_SPECS, ok, &diag);

    try expectRefused(&TEST_SPECS, "{\"prefil_chunk\":1}", "prefil_chunk", "unknown engine option \"prefil_chunk\"; the engine accepts: prefill_chunk, ratio, warm, tag, draft_model, route");
    try expectRefused(&.{}, "{\"x\":1}", "x", "unknown engine option \"x\"; the engine accepts: no options");
    try expectRefused(&TEST_SPECS, "{\"prefill_chunk\":0}", "prefill_chunk", "engine option \"prefill_chunk\" must be an integer, at least 1, at most 65536, got 0");
    try expectRefused(&TEST_SPECS, "{\"prefill_chunk\":65537}", "prefill_chunk", "engine option \"prefill_chunk\" must be an integer, at least 1, at most 65536, got 65537");
    try expectRefused(&TEST_SPECS, "{\"prefill_chunk\":\"512\"}", "prefill_chunk", "engine option \"prefill_chunk\" must be an integer, at least 1, at most 65536, got \"512\"");
    try expectRefused(&TEST_SPECS, "{\"prefill_chunk\":1.5}", "prefill_chunk", "engine option \"prefill_chunk\" must be an integer, at least 1, at most 65536, got 1.5");
    try expectRefused(&TEST_SPECS, "{\"ratio\":1.5}", "ratio", "engine option \"ratio\" must be a number, at least 0, at most 1, got 1.5");
    try expectRefused(&TEST_SPECS, "{\"ratio\":-1}", "ratio", "engine option \"ratio\" must be a number, at least 0, at most 1, got -1");
    try expectRefused(&TEST_SPECS, "{\"warm\":1}", "warm", "engine option \"warm\" must be true or false, got 1");
    try expectRefused(&TEST_SPECS, "{\"tag\":null}", "tag", "engine option \"tag\" must be a string, got null");
    try expectRefused(&TEST_SPECS, "{\"draft_model\":7}", "draft_model", "engine option \"draft_model\" must be a path string, got 7");
    try expectRefused(&TEST_SPECS, "{\"route\":\"hint9\"}", "route", "engine option \"route\" must be one of: auto, hint8, got \"hint9\"");
    try expectRefused(&TEST_SPECS, "[]", "", "the engine options must be a JSON object");
    try expectRefused(&TEST_SPECS, "{\"a\":1", "", "the engine options are not valid JSON (UnexpectedEndOfInput)");
}

test "#1656: a newer list or option type is left to the engine, the rest is still checked" {
    var diag: OptionsDiagnostic = .{};
    for ([_][]const u8{
        "{\"schema\":2,\"options\":\"anything\"}",
        "{\"schema\":1,\"options\":[],\"groups\":[]}",
    }) |json| {
        var schema = try parseOptionsSchemaJson(std.testing.allocator, json, &diag);
        defer schema.deinit();
        try std.testing.expect(schema.newer_format);
        try validateOptionsJson(std.testing.allocator, &schema, "{\"whatever\":1}", &diag);
    }

    var schema = try parseOptionsSchemaJson(std.testing.allocator,
        \\{"schema":1,"options":[
        \\ {"name":"sizes","type":"integer_list","default":[1,2],"help":"New type."},
        \\ {"name":"chunk","type":"integer","default":1,"step":8,"help":"New field."},
        \\ {"name":"warm","type":"boolean","default":true,"help":"Known."}]}
    , &diag);
    defer schema.deinit();
    try std.testing.expectEqualStrings("integer_list", schema.find("sizes").?.typeName());
    try std.testing.expectEqualStrings("[1,2]", schema.find("sizes").?.default_json);
    try std.testing.expectEqual(OptionKind.unknown, schema.find("chunk").?.kind);
    try validateOptionsJson(std.testing.allocator, &schema, "{\"sizes\":[8],\"chunk\":\"x\",\"warm\":false}", &diag);
    try std.testing.expectError(error.InvalidOptions, validateOptionsJson(std.testing.allocator, &schema, "{\"warm\":1}", &diag));
    try std.testing.expectError(error.InvalidOptions, validateOptionsJson(std.testing.allocator, &schema, "{\"size\":1}", &diag));
}

test "#1656: a malformed list is refused" {
    const cases = [_]struct { json: []const u8, want: []const u8 }{
        .{ .json = "", .want = "not valid JSON" },
        .{ .json = "[]", .want = "must be a JSON object" },
        .{ .json = "{\"options\":[]}", .want = "\"schema\"" },
        .{ .json = "{\"schema\":0,\"options\":[]}", .want = "\"schema\"" },
        .{ .json = "{\"schema\":1}", .want = "\"options\"" },
        .{ .json = "{\"schema\":1,\"options\":[1]}", .want = "entry 0" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"Bad\",\"type\":\"string\",\"default\":\"\",\"help\":\"h\"}]}", .want = "\"name\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"default\":1,\"help\":\"h\"}]}", .want = "\"type\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"integer\",\"help\":\"h\"}]}", .want = "\"default\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"integer\",\"default\":\"1\",\"help\":\"h\"}]}", .want = "\"default\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"integer\",\"default\":0,\"min\":1,\"help\":\"h\"}]}", .want = "\"default\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"integer\",\"default\":1,\"min\":0.5,\"help\":\"h\"}]}", .want = "\"min\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"string\",\"default\":\"\",\"max\":1,\"help\":\"h\"}]}", .want = "\"max\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"choice\",\"default\":\"x\",\"help\":\"h\"}]}", .want = "\"choices\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"choice\",\"choices\":[\"x\",\"x\"],\"default\":\"x\",\"help\":\"h\"}]}", .want = "\"choices\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"string\",\"choices\":[\"x\"],\"default\":\"x\",\"help\":\"h\"}]}", .want = "\"choices\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"string\",\"default\":\"\",\"applies_to\":[],\"help\":\"h\"}]}", .want = "\"applies_to\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"string\",\"default\":\"\",\"help\":\"two\\nlines\"}]}", .want = "\"help\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"aB\",\"type\":\"string\",\"default\":\"\",\"help\":\"h\"}]}", .want = "\"name\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"x\\u0085\",\"default\":1,\"help\":\"h\"}]}", .want = "\"type\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"string\",\"default\":\"\",\"help\":\"red \\u009b31m\"}]}", .want = "\"help\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"choice\",\"choices\":[\"x\",\"y\\u2028\"],\"default\":\"x\",\"help\":\"h\"}]}", .want = "\"choices\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"string\",\"default\":\"\",\"applies_to\":[\"\\u2029\"],\"help\":\"h\"}]}", .want = "\"applies_to\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"number\",\"default\":1e999,\"help\":\"h\"}]}", .want = "\"default\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"number\",\"default\":1,\"max\":1e999,\"help\":\"h\"}]}", .want = "\"max\"" },
        .{ .json = "{\"schema\":1,\"options\":[{\"name\":\"a\",\"type\":\"boolean\",\"default\":true,\"help\":\"h\"},{\"name\":\"a\",\"type\":\"boolean\",\"default\":true,\"help\":\"h\"}]}", .want = "twice" },
    };
    for (cases) |c| {
        var diag: OptionsDiagnostic = .{};
        try std.testing.expectError(error.InvalidOptionsSchema, parseOptionsSchemaJson(std.testing.allocator, c.json, &diag));
        errdefer std.debug.print("{s}\n  -> {s}\n", .{ c.json, diag.message() });
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), c.want) != null);
    }

    var diag: OptionsDiagnostic = .{};
    // The engine's own check ignores a bound of the other type, but the host would enforce it.
    for ([_]OptionSpec{
        .{ .name = "a", .kind = .integer, .default_json = "1", .min_int = 0, .min_num = 0, .help = "h" },
        .{ .name = "a", .kind = .integer, .default_json = "1", .max_num = 2, .help = "h" },
        .{ .name = "a", .kind = .number, .default_json = "1", .min_int = 0, .help = "h" },
        .{ .name = "a", .kind = .number, .default_json = "1", .max_int = 2, .help = "h" },
    }) |spec| {
        try std.testing.expectError(error.InvalidOptionsSchema, checkOptionSpecs(std.testing.allocator, &.{spec}, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "option \"a\"") != null);
    }
    const unknown = [_]OptionSpec{.{ .name = "a", .kind = .unknown, .unknown_type = "new", .default_json = "1", .help = "h" }};
    try std.testing.expectError(error.InvalidOptionsSchema, checkOptionSpecs(std.testing.allocator, &unknown, &diag));
}

test "#1709: a list of exactly the size limit is accepted, one byte more is not" {
    const allocator = std.testing.allocator;
    var diag: OptionsDiagnostic = .{};
    var specs = [_]OptionSpec{.{ .name = "a", .kind = .boolean, .default_json = "true", .help = "h" }};
    const without_help = copyOutOptionsSchemaJson(&specs, null, 0) - 1;
    const help = try allocator.alloc(u8, MAX_OPTIONS_SCHEMA_BYTES - without_help + 1);
    defer allocator.free(help);
    @memset(help, 'h');
    specs[0].help = help[0 .. help.len - 1];
    try checkOptionSpecs(allocator, &specs, &diag);
    specs[0].help = help;
    try std.testing.expectError(error.InvalidOptionsSchema, checkOptionSpecs(allocator, &specs, &diag));
}

test "#1656: parsing and checking free everything when memory runs out" {
    const run = struct {
        fn f(allocator: Allocator) !void {
            var diag: OptionsDiagnostic = .{};
            try checkOptionSpecs(allocator, &TEST_SPECS, &diag);
            try validateOptionsJsonSpecs(allocator, &TEST_SPECS, "{\"tag\":\"x\"}", &diag);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run, .{});
}

test "#1708: option list and engine options accept depth 128 and refuse depth 129 cleanly" {
    const a = std.testing.allocator;
    const max_depth = qsyaml.json.MAX_NESTING_DEPTH;

    const buildNested = struct {
        fn make(allocator: Allocator, prefix: []const u8, brackets: usize, suffix: []const u8) ![]u8 {
            var aw: std.Io.Writer.Allocating = .init(allocator);
            errdefer aw.deinit();
            try aw.writer.writeAll(prefix);
            for (0..brackets) |_| try aw.writer.writeByte('[');
            try aw.writer.writeByte('0');
            for (0..brackets) |_| try aw.writer.writeByte(']');
            try aw.writer.writeAll(suffix);
            return aw.toOwnedSlice();
        }
    }.make;

    // 1. parseOptionsSchemaJson: outer envelope is 3 levels deep ({, [, {).
    const schema_prefix = "{\"schema\":1,\"options\":[{\"name\":\"nested\",\"type\":\"custom\",\"default\":";
    const schema_suffix = ",\"help\":\"Nested default.\"}]}";
    const schema_128 = try buildNested(a, schema_prefix, max_depth - 3, schema_suffix);
    defer a.free(schema_128);
    const schema_129 = try buildNested(a, schema_prefix, max_depth - 2, schema_suffix);
    defer a.free(schema_129);

    var diag: OptionsDiagnostic = .{};
    var parsed_schema = try parseOptionsSchemaJson(a, schema_128, &diag);
    defer parsed_schema.deinit();
    try std.testing.expectEqual(OptionKind.unknown, parsed_schema.find("nested").?.kind);

    try std.testing.expectError(error.InvalidOptionsSchema, parseOptionsSchemaJson(a, schema_129, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "maximum JSON nesting depth (128)") != null);

    // 2. validateOptionsJson / validateOptionsJsonSpecs: outer object is 1 level deep ({).
    const opts_128 = try buildNested(a, "{\"nested\":", max_depth - 1, "}");
    defer a.free(opts_128);
    const opts_129 = try buildNested(a, "{\"nested\":", max_depth, "}");
    defer a.free(opts_129);

    try validateOptionsJson(a, &parsed_schema, opts_128, &diag);
    try std.testing.expectError(error.InvalidOptions, validateOptionsJson(a, &parsed_schema, opts_129, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "maximum JSON nesting depth (128)") != null);
}

test "#1656: a long refusal is cut, not lost" {
    var diag: OptionsDiagnostic = .{};
    const long_key: [2000]u8 = @splat('k');
    const json = "{\"" ++ long_key ++ "\":1}";
    try std.testing.expectError(error.InvalidOptions, validateOptionsJsonSpecs(std.testing.allocator, &TEST_SPECS, json, &diag));
    try std.testing.expect(std.mem.startsWith(u8, diag.message(), "unknown engine option"));
    try std.testing.expect(std.mem.endsWith(u8, diag.message(), "..."));
}
