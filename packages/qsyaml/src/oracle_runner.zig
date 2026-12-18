//! Single-process Ruby Psych event + ScalarScanner#tokenize oracle runner for `qsyaml`.
//!
//! Feeds:
//! 1. Hand-crafted fixtures covering Section 2/4 and block scalars (`|`, `>`, `-`, `+`).
//! 2. Every shipped YAML file in the repository + `quickpack.lock` (must accept with 0 refusals).
//! 3. >= 10,000 generated cases over a deterministic fixed seed list in default/CI runs
//!    combining a structure-aware YAML generator with mutations from every Section 2 refuse
//!    byte class. Pass `QSYAML_ORACLE_SEED=random` or `QSYAML_ORACLE_SEED=<hex>` locally to
//!    fuzz with an extra seed.
//!
//! Fails closed (never skips) if Ruby/Psych is missing, libyaml version is unpinned,
//! `qsyaml` accepts an input that `libyaml` refuses, or any parse event / scalar value diverges.

const std = @import("std");
const qsyaml = @import("qsyaml");

const Allocator = std.mem.Allocator;

fn readExact(io: std.Io, f: std.Io.File, buf: []u8) !void {
    var off: usize = 0;
    while (off < buf.len) {
        var iov = [_][]u8{buf[off..]};
        const n = try f.readStreaming(io, &iov);
        if (n == 0) return error.UnexpectedEof;
        off += n;
    }
}

fn queryOracle(a: Allocator, io: std.Io, in_file: std.Io.File, out_file: std.Io.File, yaml_bytes: []const u8) ![]u8 {
    var len_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_buf, @intCast(yaml_bytes.len), .little);
    try in_file.writeStreamingAll(io, &len_buf);
    if (yaml_bytes.len > 0) try in_file.writeStreamingAll(io, yaml_bytes);

    var rlen_buf: [4]u8 = undefined;
    try readExact(io, out_file, &rlen_buf);
    const rlen = std.mem.readInt(u32, &rlen_buf, .little);
    const resp = try a.alloc(u8, rlen);
    errdefer a.free(resp);
    if (rlen > 0) try readExact(io, out_file, resp);
    return resp;
}

fn styleName(st: qsyaml.ScalarStyle) []const u8 {
    return switch (st) {
        .plain => "plain",
        .single => "single",
        .double => "double",
        .literal => "literal",
        .folded => "folded",
    };
}

fn compareNode(node: *const qsyaml.Node, jval: std.json.Value) !void {
    if (jval != .object) return error.OracleFormatError;
    const obj = jval.object;
    const kind = (obj.get("kind") orelse return error.OracleFormatError).string;

    switch (node.*) {
        .null_ => {
            if (!std.mem.eql(u8, kind, "null")) return error.KindMismatch;
        },
        .scalar => |sc| {
            if (!std.mem.eql(u8, kind, "scalar")) return error.KindMismatch;
            const jstyle = (obj.get("style") orelse return error.OracleFormatError).string;
            const jtext = (obj.get("text") orelse return error.OracleFormatError).string;
            if (!std.mem.eql(u8, styleName(sc.style), jstyle)) return error.StyleMismatch;
            if (!std.mem.eql(u8, sc.text, jtext)) return error.TextMismatch;

            // Section 4 value comparison against Psych::ScalarScanner#tokenize for plain scalars.
            if (sc.style == .plain) {
                const tk = (obj.get("tok_kind") orelse return error.OracleFormatError).string;
                const tv = obj.get("tok_val") orelse return error.OracleFormatError;
                if (node.isNull()) {
                    if (!std.mem.eql(u8, tk, "null")) return error.TokenMismatch;
                } else if (std.mem.eql(u8, sc.text, "true") or std.mem.eql(u8, sc.text, "false")) {
                    if (!std.mem.eql(u8, tk, "bool")) return error.TokenMismatch;
                    const want = std.mem.eql(u8, sc.text, "true");
                    if (tv != .bool or tv.bool != want) return error.TokenMismatch;
                } else if (qsyaml.isStrictNonNegInt(sc.text)) {
                    if (!std.mem.eql(u8, tk, "int")) return error.TokenMismatch;
                    if (tv != .string or !std.mem.eql(u8, tv.string, sc.text)) return error.TokenMismatch;
                } else if (!qsyaml.isTypedPlainScalar(sc.text)) {
                    // Accepted by qsyaml string getter: Psych ScalarScanner MUST tokenize as String.
                    if (!std.mem.eql(u8, tk, "string")) return error.TokenMismatch;
                    if (tv != .string or !std.mem.eql(u8, tv.string, sc.text)) return error.TokenMismatch;
                }
            }
        },
        .list => |*l| {
            if (!std.mem.eql(u8, kind, "list")) return error.KindMismatch;
            const jitems = (obj.get("items") orelse return error.OracleFormatError).array.items;
            if (l.items.items.len != jitems.len) return error.LengthMismatch;
            for (l.items.items, jitems) |*item, ji| {
                try compareNode(item, ji);
            }
        },
        .map => |*m| {
            if (!std.mem.eql(u8, kind, "map")) return error.KindMismatch;
            const jentries = (obj.get("entries") orelse return error.OracleFormatError).array.items;
            const keys = m.entries.keys();
            const vals = m.entries.values();
            if (keys.len != jentries.len) return error.LengthMismatch;
            for (keys, vals, jentries) |k, *v, je| {
                if (je != .array or je.array.items.len != 2) return error.OracleFormatError;
                const jk = je.array.items[0];
                const jv = je.array.items[1];
                if (jk != .object) return error.OracleFormatError;
                const jk_kind = (jk.object.get("kind") orelse return error.OracleFormatError).string;
                if (!std.mem.eql(u8, jk_kind, "scalar")) return error.KeyMismatch;
                const jk_text = (jk.object.get("text") orelse return error.OracleFormatError).string;
                if (!std.mem.eql(u8, k, jk_text)) return error.KeyMismatch;
                // N2: if plain key, Psych ScalarScanner must also tokenize it as String.
                const jk_style = (jk.object.get("style") orelse return error.OracleFormatError).string;
                if (std.mem.eql(u8, jk_style, "plain")) {
                    const tk = (jk.object.get("tok_kind") orelse return error.OracleFormatError).string;
                    if (!std.mem.eql(u8, tk, "string")) return error.KeyTokenMismatch;
                }
                try compareNode(v, jv);
            }
        },
    }
}

const Stats = struct {
    total: usize = 0,
    accepted: usize = 0,
    refused: usize = 0,
};

fn checkCase(
    a: Allocator,
    io: std.Io,
    in_file: std.Io.File,
    out_file: std.Io.File,
    label: []const u8,
    bytes: []const u8,
    must_accept: bool,
    stats: *Stats,
) !void {
    stats.total += 1;
    var diag: qsyaml.Diagnostic = .{};
    var doc = qsyaml.parseWithDiag(a, bytes, .{}, &diag) catch |err| {
        if (must_accept) {
            std.debug.print("qsyaml-oracle: FAIL shipped/required file '{s}' refused: {s} at {d}:{d} ({s})\n", .{
                label, @errorName(err), diag.line, diag.col, diag.detail,
            });
            return err;
        }
        stats.refused += 1;
        return;
    };
    defer doc.deinit();
    stats.accepted += 1;

    const resp_bytes = try queryOracle(a, io, in_file, out_file, bytes);
    defer a.free(resp_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, resp_bytes, .{});
    defer parsed.deinit();

    const root_obj = parsed.value.object;
    const ok = (root_obj.get("ok") orelse return error.OracleFormatError).bool;
    if (!ok) {
        const emsg = if (root_obj.get("error")) |e| e.string else "unknown";
        std.debug.print(
            "qsyaml-oracle: DIVERGENCE ({s}) qsyaml ACCEPTED but Psych REFUSED: {s}\n--- INPUT ({d} bytes) ---\n{s}\n---\n",
            .{ label, emsg, bytes.len, bytes },
        );
        return error.OracleDivergence;
    }
    const jroot = root_obj.get("root") orelse return error.OracleFormatError;
    compareNode(&doc.root, jroot) catch |err| {
        std.debug.print(
            "qsyaml-oracle: DIVERGENCE ({s}) tree/value mismatch: {s}\n--- INPUT ({d} bytes) ---\n{s}\n--- PSYCH ---\n{s}\n",
            .{ label, @errorName(err), bytes.len, bytes, resp_bytes },
        );
        return err;
    };
}

// ── Structure-Aware Generator + Section 2 Refuse-Class Mutator ───────────────

const SAFE_KEYS = [_][]const u8{
    "alpha", "beta", "gamma", "name", "version", "vendor", "chip", "env", "settings", "target", "recipe", "items", "x1", "k_2",
};

const PLAIN_VALS = [_][]const u8{
    "hello",                                 "apple-metal",  "0.6.0", "1.2.3-rc1", "true",       "false", "null", "~",   "0",   "42",   "999",
    "https://example.com/a#sha256=deadbeef", "path:../demo", "-flag", "x_y-z.1",   "yes",        "no",    "on",   "off", "010", "0x10", "1_000",
    "1.5",                                   "1e3",          ".inf",  "1:30",      "2024-01-01", "y",     "n",
};

const QUOTED_VALS = [_][]const u8{
    "\"hello world\"", "\"\"",             "\"line1\\nline2\\t\\r\\\"\\\\\\/\\b\\f\\u0041\\u2713\"",
    "\"7900\"",        "\"true\"",         "\"on\"",
    "\"a: b\"",        "\"#not-comment\"", "'single'",
    "''",              "'it''s ok'",       "'tab\there'",
};

const MUTATIONS = [_][]const u8{
    "\xC2\x85", // NEL U+0085
    "\xE2\x80\xA8", // U+2028
    "\xE2\x80\xA9", // U+2029
    "\r", // lone CR
    "\t", // tab
    "\x00", // NUL
    "\\u0000",
    "\\uD83D\\uDE00",
    "\\x41",
    ": ",
    "...",
    "\n---\n",
    "&anc ",
    "*anc",
    "!tag ",
    ",]",
    ",,",
    "[a: 1]",
    "{a:1}",
    "\xEF\xBB\xBF", // mid-file BOM
    "\xFF\xFE", // invalid UTF-8
};

fn genScalar(rand: std.Random, w: anytype, in_flow: bool) !void {
    switch (rand.uintLessThan(u8, 4)) {
        0 => {
            const v = PLAIN_VALS[rand.uintLessThan(usize, PLAIN_VALS.len)];
            if (in_flow and std.mem.indexOfScalar(u8, v, ':') != null) {
                try qsyaml.writeQuotedString(w, v);
            } else {
                try w.writeAll(v);
            }
        },
        1 => try w.writeAll(QUOTED_VALS[rand.uintLessThan(usize, QUOTED_VALS.len)]),
        2 => {
            // Random safe plain string
            const n = 1 + rand.uintLessThan(usize, 8);
            const chars = "abcdefghijklmnopqrstuvwxyz0123456789-_./";
            try w.writeByte('a' + rand.uintLessThan(u8, 26));
            var i: usize = 0;
            while (i < n) : (i += 1) {
                try w.writeByte(chars[rand.uintLessThan(usize, chars.len)]);
            }
        },
        else => try w.print("{d}", .{rand.uintLessThan(u32, 10000)}),
    }
}

fn genFlow(rand: std.Random, w: anytype, depth: usize) !void {
    if (depth >= 3 or rand.uintLessThan(u8, 3) == 0) {
        try genScalar(rand, w, true);
        return;
    }
    if (rand.boolean()) {
        try w.writeByte('[');
        const n = rand.uintLessThan(usize, 4);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            if (i > 0) try w.writeAll(", ");
            try genFlow(rand, w, depth + 1);
        }
        try w.writeByte(']');
    } else {
        try w.writeByte('{');
        const n = rand.uintLessThan(usize, 3);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            if (i > 0) try w.writeAll(", ");
            if (rand.boolean()) {
                try w.print("k{d}: ", .{i});
            } else {
                try w.print("\"k{d}\": ", .{i});
            }
            try genFlow(rand, w, depth + 1);
        }
        try w.writeByte('}');
    }
}

fn genBlockScalar(rand: std.Random, w: anytype, indent: usize) !void {
    const hdrs = [_][]const u8{ "|", "|-", "|+", ">", ">-", ">+" };
    try w.writeAll(hdrs[rand.uintLessThan(usize, hdrs.len)]);
    if (rand.uintLessThan(u8, 4) == 0) try w.writeAll(" # blk");
    try w.writeByte('\n');
    const lines = rand.uintLessThan(usize, 5);
    var i: usize = 0;
    while (i < lines) : (i += 1) {
        if (rand.uintLessThan(u8, 4) == 0) {
            try w.writeByte('\n');
            continue;
        }
        var sp: usize = 0;
        const extra: usize = if (rand.uintLessThan(u8, 4) == 0) 2 else 0;
        while (sp < indent + 2 + extra) : (sp += 1) try w.writeByte(' ');
        const snippets = [_][]const u8{
            "hello world", "name: injected", "set -euo pipefail", "# not a comment", "echo ok", "123",
        };
        try w.writeAll(snippets[rand.uintLessThan(usize, snippets.len)]);
        try w.writeByte('\n');
    }
}

fn genCase(a: Allocator, rand: std.Random, mutate: bool) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    const w = &aw.writer;

    if (rand.uintLessThan(u8, 10) == 0) try w.writeAll("\xEF\xBB\xBF");
    if (rand.uintLessThan(u8, 4) == 0) try w.writeAll("# leading comment\n");
    if (rand.uintLessThan(u8, 5) == 0) try w.writeAll("---\n");

    const nkeys = 1 + rand.uintLessThan(usize, 5);
    var i: usize = 0;
    while (i < nkeys) : (i += 1) {
        const key_idx = (i * 3 + rand.uintLessThan(usize, 3)) % SAFE_KEYS.len;
        // Guarantee distinct keys in unmutated generator by suffixing index.
        if (rand.uintLessThan(u8, 5) == 0) {
            try w.print("\"{s}_{d}\":", .{ SAFE_KEYS[key_idx], i });
        } else {
            try w.print("{s}_{d}:", .{ SAFE_KEYS[key_idx], i });
        }
        switch (rand.uintLessThan(u8, 7)) {
            0 => {
                try w.writeByte(' ');
                try genScalar(rand, w, false);
                if (rand.uintLessThan(u8, 4) == 0) try w.writeAll(" # tail");
                try w.writeByte('\n');
            },
            1 => {
                try w.writeByte(' ');
                try genFlow(rand, w, 0);
                try w.writeByte('\n');
            },
            2 => {
                try w.writeByte(' ');
                try genBlockScalar(rand, w, 0);
            },
            3 => {
                // Empty value (null)
                try w.writeByte('\n');
            },
            4 => {
                // Nested block map
                try w.writeByte('\n');
                const sub = 1 + rand.uintLessThan(usize, 3);
                var j: usize = 0;
                while (j < sub) : (j += 1) {
                    try w.print("  sub_{d}: ", .{j});
                    try genScalar(rand, w, false);
                    try w.writeByte('\n');
                }
            },
            5 => {
                // Block list (indented or indentless)
                try w.writeByte('\n');
                const indentless = rand.boolean();
                const items = 1 + rand.uintLessThan(usize, 3);
                var j: usize = 0;
                while (j < items) : (j += 1) {
                    if (!indentless) try w.writeAll("  ");
                    if (rand.uintLessThan(u8, 3) == 0) {
                        try w.print("- k: v{d}\n", .{j});
                    } else {
                        try w.writeAll("- ");
                        try genScalar(rand, w, false);
                        try w.writeByte('\n');
                    }
                }
            },
            else => {
                // CRLF scalar line
                try w.writeByte(' ');
                try genScalar(rand, w, false);
                try w.writeAll("\r\n");
            },
        }
    }

    var raw = try aw.toOwnedSlice();
    if (!mutate or raw.len == 0) return raw;
    defer a.free(raw);

    // Inject one or two mutations from the refuse-class alphabet.
    var mw: std.Io.Writer.Allocating = .init(a);
    errdefer mw.deinit();
    const pos = rand.uintLessThan(usize, raw.len);
    const m = MUTATIONS[rand.uintLessThan(usize, MUTATIONS.len)];
    try mw.writer.writeAll(raw[0..pos]);
    try mw.writer.writeAll(m);
    try mw.writer.writeAll(raw[pos..]);
    return mw.toOwnedSlice();
}

const SHIPPED_FILES = [_][]const u8{
    "packages/backends/quickcuda/quickpack.yaml",
    "packages/backends/quickhip/quickpack.yaml",
    "packages/backends/quickmetal/quickpack.yaml",
    "packages/backends/quickrdna4/quickpack.yaml",
    "packages/groups/common/quickpack.yaml",
    "packages/quickbatch/quickpack.yaml",
    "packages/quickdevice/quickpack.yaml",
    "packages/quickdevice/recipes/apple-metal.yaml",
    "packages/quickdevice/recipes/apple-nax.yaml",
    "packages/quickdevice/src/fixtures/apple-m5-ultra-512.yaml",
    "packages/quickdevice/src/fixtures/apple10.yaml",
    "packages/quickdevice/src/fixtures/apple9.yaml",
    "packages/quickdevice/src/fixtures/gfx1201.yaml",
    "packages/quickdevice/src/fixtures/unknown.yaml",
    "packages/quickdraft/quickpack.yaml",
    "packages/quickengine/quickpack.yaml",
    "packages/quickformats/quickpack.yaml",
    "packages/quickpack/quickpack.yaml",
    "packages/quickproof/quickpack.lock",
    "packages/quickproof/quickpack.yaml",
    "packages/quickquant/quickpack.yaml",
    "packages/quickstream/quickpack.yaml",
    "quickpack.yaml",
    "recipes/adapters/mlx-serve-primitives.yaml",
    "recipes/adapters/pinned-example.yaml",
    "recipes/m5-ultra-512.yaml",
    "recipes/rdna4-gfx1200.yaml",
    "recipes/rdna4-gfx1201.yaml",
    "recipes/rtx-3090.yaml",
};

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: qsyaml-oracle <path/to/oracle.rb> [repo_root]\n", .{});
        std.process.exit(2);
    }
    const oracle_rb = args[1];
    const repo_root = if (args.len >= 3) args[2] else ".";

    // Spawn ONE Ruby Psych process for the entire run.
    var child = try std.process.spawn(io, .{
        .argv = &.{ "ruby", oracle_rb },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .inherit,
    });
    const in_file = child.stdin.?;
    const out_file = child.stdout.?;

    var stats: Stats = .{};

    // 1. All 29 shipped repository YAML files + quickpack.lock (MUST exist & accept with 0 refusals).
    var shipped_checked: usize = 0;
    for (SHIPPED_FILES) |rel| {
        const full = try std.fmt.allocPrint(a, "{s}/{s}", .{ repo_root, rel });
        defer a.free(full);
        const content = try std.Io.Dir.cwd().readFileAlloc(io, full, a, .limited(4 * 1024 * 1024));
        defer a.free(content);
        try checkCase(a, io, in_file, out_file, rel, content, true, &stats);
        shipped_checked += 1;
    }

    // 2. Hand fixtures (block scalars, escapes, flow, indentless lists, quoted keys,
    //    and Psych ScalarScanner regression cases including 0x86c539542b7fea05's `0,,x10`).
    const fixtures = [_][]const u8{
        "a: 1\nb: true\nc: null\nd: ~\ne:\n",
        "lit: |\n  line1\n  line2\nfold: >-\n  hello\n  world\n\n  p2\n",
        "keep: |+\n  x\n\n\nstrip: |-\n  y\n",
        "empty_lit: |\nnext: ok\n",
        "empty_keep: |+\n\nnext: ok\n",
        "seq:\n- a\n- b\n- k: v\n  k2: v2\n",
        "flow: [1, \"a: b\", 'c''d', {k: [true, false, null]}]\n",
        "\"on\": {push: [main]}\n",
        "sub_0: 0,,x10\n",
        "a: 0_x10\nb: 0,,b10\nc: -,123\nd: +,0x10\ne: 0,\nf: -2024-01-01T00:00:00Z\ng: 2024-01-01T00:00:00+0530\n",
    };
    for (fixtures, 0..) |fx, idx| {
        var lbuf: [32]u8 = undefined;
        const lbl = try std.fmt.bufPrint(&lbuf, "fixture-{d}", .{idx});
        try checkCase(a, io, in_file, out_file, lbl, fx, true, &stats);
    }

    // 3. >= 10,000 generated cases over a deterministic fixed seed list in default/CI runs.
    //    Pass QSYAML_ORACLE_SEED=random for local random-seed fuzzing, or QSYAML_ORACLE_SEED=<hex>
    //    to replay a specific extra seed deterministically.
    const SeedEntry = struct { name: []const u8, seed: u64, count: usize };
    const fixed_seeds = [_]SeedEntry{
        .{ .name = "fixed-0", .seed = 0x5153_5941_4D4C_0001, .count = 5000 },
        .{ .name = "fixed-1", .seed = 0x86c5_3954_2b7f_ea05, .count = 5000 },
    };

    const extra_seed: ?u64 = if (init.environ_map.get("QSYAML_ORACLE_SEED")) |raw| blk_seed: {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(trimmed, "random")) {
            const now_ns = std.Io.Timestamp.now(io, .real).nanoseconds;
            break :blk_seed @truncate(@as(u96, @bitCast(now_ns)) ^ 0x9E37_79B9_7F4A_7C15);
        }
        const hex = if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X"))
            trimmed[2..]
        else
            trimmed;
        break :blk_seed std.fmt.parseInt(u64, hex, 16) catch {
            std.debug.print("qsyaml-oracle: invalid QSYAML_ORACLE_SEED='{s}' (expected 'random' or hex u64)\n", .{raw});
            return error.InvalidSeed;
        };
    } else null;

    if (extra_seed) |es| {
        std.debug.print("qsyaml-oracle: seeds fixed=[0x{x:0>16}, 0x{x:0>16}] extra=0x{x:0>16}\n", .{
            fixed_seeds[0].seed, fixed_seeds[1].seed, es,
        });
    } else {
        std.debug.print("qsyaml-oracle: seeds fixed=[0x{x:0>16}, 0x{x:0>16}]\n", .{
            fixed_seeds[0].seed, fixed_seeds[1].seed,
        });
    }

    var all_seeds: [3]SeedEntry = undefined;
    var seed_count: usize = 0;
    for (fixed_seeds) |fs| {
        all_seeds[seed_count] = fs;
        seed_count += 1;
    }
    if (extra_seed) |es| {
        all_seeds[seed_count] = .{ .name = "extra", .seed = es, .count = 5000 };
        seed_count += 1;
    }

    for (all_seeds[0..seed_count]) |sc| {
        var prng = std.Random.DefaultPrng.init(sc.seed);
        const rand = prng.random();
        var i: usize = 0;
        while (i < sc.count) : (i += 1) {
            const mutate = (i % 2 == 1);
            const sample = try genCase(a, rand, mutate);
            defer a.free(sample);
            var lbuf: [48]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbuf, "{s}-{d}", .{ sc.name, i });
            checkCase(a, io, in_file, out_file, lbl, sample, false, &stats) catch |err| {
                std.debug.print("qsyaml-oracle: reproduce with QSYAML_ORACLE_SEED=0x{x:0>16} zig build qsyaml-oracle\n", .{sc.seed});
                return err;
            };
        }
    }

    // Close stdin to signal EOF and wait for Ruby oracle process to exit cleanly.
    child.stdin.?.close(io);
    child.stdin = null;
    const term = try child.wait(io);
    switch (term) {
        .exited => |code| if (code != 0) return error.OracleProcessFailed,
        else => return error.OracleProcessFailed,
    }

    if (extra_seed) |es| {
        std.debug.print(
            "qsyaml-oracle: PASS shipped={d} total={d} accepted={d} refused={d} fixed=[0x{x:0>16}, 0x{x:0>16}] extra=0x{x:0>16}\n",
            .{ shipped_checked, stats.total, stats.accepted, stats.refused, fixed_seeds[0].seed, fixed_seeds[1].seed, es },
        );
    } else {
        std.debug.print(
            "qsyaml-oracle: PASS shipped={d} total={d} accepted={d} refused={d} fixed=[0x{x:0>16}, 0x{x:0>16}]\n",
            .{ shipped_checked, stats.total, stats.accepted, stats.refused, fixed_seeds[0].seed, fixed_seeds[1].seed },
        );
    }
}
