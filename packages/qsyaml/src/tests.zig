const std = @import("std");
const qsyaml = @import("qsyaml");

const alloc = std.testing.allocator;

// ── Section 2 Normative Subset & review.md D1 Probe Table ────────────────────

test "qsyaml: review.md D1 probe table — promoted gaps closed" {
    // 1. JSON surrogate pair "\uD83D\uDE00" refused (libyaml refuses; old qpk accepted).
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"\\uD83D\\uDE00\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"\\uD800\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"\\uDC00\"\n", .{}));

    // 2. Plain scalar with `: ` inside refused (`de: mo`).
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "name: de: mo\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "name: trailing:\n", .{}));

    // 3. NEL (U+0085), U+2028, U+2029, lone CR refused (raw and escaped).
    try std.testing.expectError(qsyaml.Error.ForbiddenCharacter, qsyaml.parse(alloc, "name: demo\xC2\x85x: y\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"a\\u0085b\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.ForbiddenCharacter, qsyaml.parse(alloc, "name: demo\xE2\x80\xA8x\n", .{}));
    try std.testing.expectError(qsyaml.Error.ForbiddenCharacter, qsyaml.parse(alloc, "name: demo\xE2\x80\xA9x\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"a\\u2028b\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"a\\u2029b\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.ForbiddenCharacter, qsyaml.parse(alloc, "name: de\rmo\n", .{}));

    // 4. NUL raw and escaped (\u0000 and \0) refused.
    try std.testing.expectError(qsyaml.Error.ForbiddenCharacter, qsyaml.parse(alloc, "name: a\x00b\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"a\\u0000b\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"a\\0b\"\n", .{}));

    // 5. Flow implicit map / colon in flow plain scalar `[a:1]` and `[a: 1]` refused.
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "name: [a:1]\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "name: [a: 1]\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "name: {a:1}\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "name: {a: b:c}\n", .{}));

    // 6. Tab outside quotes refused (indentation, after `:`, before `#`, in plain scalar).
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "name: demo\t#c\n", .{}));
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "a:\n\tb: 1\n", .{}));
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "a:\t1\n", .{}));
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "a: x\ty\n", .{}));
    // Tabs inside quoted scalars stay accepted.
    var tab_doc = try qsyaml.parse(alloc, "a: \"x\ty\"\nb: 'p\tq'\n", .{});
    defer tab_doc.deinit();
    const tm = try tab_doc.asMap(null);
    try std.testing.expectEqualStrings("x\ty", try tm.getString("a", null));
    try std.testing.expectEqualStrings("p\tq", try tm.getString("b", null));

    // 7. Empty / blank-only / comment-only / `---`-only refused.
    try std.testing.expectError(qsyaml.Error.EmptyDocument, qsyaml.parse(alloc, "", .{}));
    try std.testing.expectError(qsyaml.Error.EmptyDocument, qsyaml.parse(alloc, "   \n\n  \n", .{}));
    try std.testing.expectError(qsyaml.Error.EmptyDocument, qsyaml.parse(alloc, "# only comment\n", .{}));
    try std.testing.expectError(qsyaml.Error.EmptyDocument, qsyaml.parse(alloc, "# lead\n---\n", .{}));
}

test "qsyaml: paths.tsv rows P01-P19, R07-R17, M01-M13 grammar & typing" {
    // P01/R09: escaped closing double quote refused.
    try std.testing.expectError(qsyaml.Error.UnterminatedString, qsyaml.parse(alloc, "name: \"abc\\\"\n", .{}));
    // P02: escaped closing single quote refused.
    try std.testing.expectError(qsyaml.Error.UnterminatedString, qsyaml.parse(alloc, "name: 'abc''\n", .{}));
    // P03/P17/R16/M06: duplicate keys refused (block & flow, after unquoting).
    try std.testing.expectError(qsyaml.Error.DuplicateKey, qsyaml.parse(alloc, "endpoints: [metal]\nendpoints: [cpu]\n", .{}));
    try std.testing.expectError(qsyaml.Error.DuplicateKey, qsyaml.parse(alloc, "\"a\": 1\na: 2\n", .{}));
    try std.testing.expectError(qsyaml.Error.DuplicateKey, qsyaml.parse(alloc, "{a: 1, \"a\": 2}\n", .{}));
    // P06/R10/M01: `...` document end marker refused.
    try std.testing.expectError(qsyaml.Error.MultipleDocuments, qsyaml.parse(alloc, "a: 1\n...\nb: 2\n", .{}));
    try std.testing.expectError(qsyaml.Error.MultipleDocuments, qsyaml.parse(alloc, "...\na: 1\n", .{}));
    // P11/R11: empty flow items & trailing commas refused.
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "features: [metal4,, nax]\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "features: [metal4,]\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "m: {a: 1,}\n", .{}));
    // P12/R15: non-subset escapes (\x41) refused.
    try std.testing.expectError(qsyaml.Error.InvalidEscape, qsyaml.parse(alloc, "name: \"a\\x41\"\n", .{}));
    // P13: trailing text after closing quote refused.
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "name: \"a\"b\"\n", .{}));
    // P18: anchors, aliases, tags refused.
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "chip: &a M5\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "chip: *a\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "chip: !str M5\n", .{}));
    // P19: second `---` document refused; single leading `---` after comments accepted; content after `---` refused.
    try std.testing.expectError(qsyaml.Error.MultipleDocuments, qsyaml.parse(alloc, "a: 1\n---\nb: 2\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "--- {a: 1}\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "%YAML 1.2\n---\na: 1\n", .{}));
    {
        var d = try qsyaml.parse(alloc, "# header comment\n---\na: ok\n", .{});
        defer d.deinit();
        try std.testing.expectEqualStrings("ok", try (try d.asMap(null)).getString("a", null));
    }

    // Multi-line flow refused.
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "a: [\n  1,\n  2\n]\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "{\n  \"a\": 1\n}\n", .{}));

    // BOM only at byte 0; mid-file BOM refused.
    {
        var d = try qsyaml.parse(alloc, "\xEF\xBB\xBFa: hello\r\nb: world\r\n", .{});
        defer d.deinit();
        const m = try d.asMap(null);
        try std.testing.expectEqualStrings("hello", try m.getString("a", null));
        try std.testing.expectEqualStrings("world", try m.getString("b", null));
    }
    try std.testing.expectError(qsyaml.Error.ForbiddenCharacter, qsyaml.parse(alloc, "a: \xEF\xBB\xBFhello\n", .{}));

    // P04/P05/P14/R12/R13/M05/M13: D2 scalar typing rules.
    {
        var d = try qsyaml.parse(alloc,
            \\bool_ok: true
            \\bool_no: false
            \\bool_yes: yes
            \\bool_cap: True
            \\int_ok: 42
            \\int_zero: 0
            \\int_oct: 010
            \\int_hex: 0x10
            \\int_us: 1_000
            \\int_neg: -1
            \\str_num_plain: 7900
            \\str_num_quoted: "7900"
            \\str_semver: 0.6.0
            \\str_float: 1.5
            \\str_ts: 2024-01-01
            \\str_sex: 1:30
            \\str_y: y
            \\str_n: n
            \\null_plain: null
            \\null_tilde: ~
            \\null_empty:
            \\
        , .{});
        defer d.deinit();
        const m = try d.asMap(null);

        try std.testing.expectEqual(true, try m.getBool("bool_ok", null));
        try std.testing.expectEqual(false, try m.getBool("bool_no", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getBool("bool_yes", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getBool("bool_cap", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("bool_yes", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("bool_cap", null));

        try std.testing.expectEqual(@as(u32, 42), try m.getInt(u32, "int_ok", null));
        try std.testing.expectEqual(@as(u32, 0), try m.getInt(u32, "int_zero", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getInt(u32, "int_oct", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getInt(u32, "int_hex", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getInt(u32, "int_us", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getInt(i64, "int_neg", null));

        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("str_num_plain", null));
        try std.testing.expectEqualStrings("7900", try m.getString("str_num_quoted", null));
        try std.testing.expectEqualStrings("0.6.0", try m.getString("str_semver", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("str_float", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("str_ts", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("str_sex", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("str_y", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("str_n", null));

        // N1 three-state getters: absent vs present null vs value
        try std.testing.expectError(qsyaml.Error.UnexpectedNull, m.getString("null_plain", null));
        try std.testing.expectError(qsyaml.Error.UnexpectedNull, m.getOptionalString("null_plain", null));
        try std.testing.expectEqual(@as(?[]const u8, null), try m.getNullableString("null_plain", null));
        try std.testing.expectEqual(@as(?[]const u8, null), try m.getNullableString("null_tilde", null));
        try std.testing.expectEqual(@as(?[]const u8, null), try m.getNullableString("null_empty", null));
        try std.testing.expectError(qsyaml.Error.MissingKey, m.getNullableString("absent_key", null));
        try std.testing.expectEqual(@as(?[]const u8, null), try m.getOptionalString("absent_key", null));
    }

    // Oracle-discovered regressions saved as permanent fixtures:
    // 1. Comma-separated integers/floats (`378,,1`, `1,000`) are typed by Psych::ScalarScanner.
    {
        var d_comma = try qsyaml.parse(alloc, "a: 378,,1\nb: 1,000\nc: \"1,000\"\n", .{});
        defer d_comma.deinit();
        const mc = try d_comma.asMap(null);
        try std.testing.expectError(qsyaml.Error.TypeMismatch, mc.getString("a", null));
        try std.testing.expectError(qsyaml.Error.TypeMismatch, mc.getString("b", null));
        try std.testing.expectEqualStrings("1,000", try mc.getString("c", null));
    }
    // 2. Quote character inside a plain scalar does not suppress trailing ` #` comment.
    {
        var d_quote = try qsyaml.parse(alloc, "k: b\" # tail\n", .{});
        defer d_quote.deinit();
        const mq = try d_quote.asMap(null);
        try std.testing.expectEqualStrings("b\"", try mq.getString("k", null));
    }

    // N2: typed plain keys refused, quoted forms accepted.
    for ([_][]const u8{ "on: 1\n", "yes: 1\n", "1: a\n", "null: a\n", "<<: a\n", "=: a\n", "2024-01-01: a\n" }) |bad_key| {
        try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, bad_key, .{}));
    }
    {
        var d = try qsyaml.parse(alloc, "\"on\":\n  push: true\n", .{});
        defer d.deinit();
        const m = try d.asMap(null);
        const on_map = try m.getMap("on", null);
        try std.testing.expectEqual(true, try on_map.getBool("push", null));
    }
}

test "qsyaml: rev 2.2 block scalars (| and > with -/+ chomping) and R07/M11 safety" {
    // R07 / M11: block scalar parses safely as a string value; `name: injected` is NOT a key.
    const r07 =
        \\recipe:
        \\  name: kid
        \\  description: |
        \\    name: injected
        \\    fallback: evil
        \\target:
        \\  vendor: apple
        \\
    ;
    var d = try qsyaml.parse(alloc, r07, .{});
    defer d.deinit();
    const root = try d.asMap(null);
    const rec = try root.getMap("recipe", null);
    try std.testing.expectEqualStrings("kid", try rec.getString("name", null));
    try std.testing.expectEqualStrings("name: injected\nfallback: evil\n", try rec.getString("description", null));
    try std.testing.expect(!rec.contains("fallback"));

    // Strip, clip, keep and folded `>` / `>-` / `>+`.
    const blk =
        \\lit_clip: |
        \\  line 1
        \\  line 2
        \\
        \\lit_strip: |-
        \\  a
        \\  b
        \\
        \\lit_keep: |+
        \\  x
        \\
        \\fold_strip: >-
        \\  hello
        \\  world
        \\
        \\  para 2
        \\fold_more: >
        \\  first
        \\    indented
        \\  last
        \\
    ;
    var d2 = try qsyaml.parse(alloc, blk, .{});
    defer d2.deinit();
    const m2 = try d2.asMap(null);
    try std.testing.expectEqualStrings("line 1\nline 2\n", try m2.getString("lit_clip", null));
    try std.testing.expectEqualStrings("a\nb", try m2.getString("lit_strip", null));
    try std.testing.expectEqualStrings("x\n\n", try m2.getString("lit_keep", null));
    try std.testing.expectEqualStrings("hello world\npara 2", try m2.getString("fold_strip", null));
    try std.testing.expectEqualStrings("first\n  indented\nlast\n", try m2.getString("fold_more", null));
    // Block scalars are string-only (refused as int/bool).
    var d3 = try qsyaml.parse(alloc, "num: |-\n  42\nflag: |-\n  true\n", .{});
    defer d3.deinit();
    const m3 = try d3.asMap(null);
    try std.testing.expectEqualStrings("42", try m3.getString("num", null));
    try std.testing.expectError(qsyaml.Error.TypeMismatch, m3.getInt(u32, "num", null));
    try std.testing.expectError(qsyaml.Error.TypeMismatch, m3.getBool("flag", null));
    // Explicit indentation indicator `|2` refused.
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "a: |2\n  hi\n", .{}));
}

test "qsyaml: Map.expectOnly, Diagnostic line/col/key, and size/depth limits" {
    var diag: qsyaml.Diagnostic = .{};
    var d = try qsyaml.parseWithDiag(alloc, "a: ok\nunknown_field: yes\n", .{}, &diag);
    defer d.deinit();
    const m = try d.asMap(&diag);
    try std.testing.expectError(qsyaml.Error.UnknownKey, m.expectOnly(&.{"a"}, &diag));
    try std.testing.expectEqual(@as(usize, 2), diag.line);
    try std.testing.expectEqual(@as(usize, 1), diag.col);
    try std.testing.expectEqualStrings("unknown_field", diag.keyName().?);

    // DuplicateKey in block and flow maps must keep an owned key copy after the parser
    // frees its temporary key allocation (regression test against Diagnostic.key UAF).
    var dup_block: qsyaml.Diagnostic = .{};
    try std.testing.expectError(
        qsyaml.Error.DuplicateKey,
        qsyaml.parseWithDiag(alloc, "alpha_key: 1\nalpha_key: 2\n", .{}, &dup_block),
    );
    try std.testing.expectEqual(@as(usize, 2), dup_block.line);
    try std.testing.expectEqualStrings("alpha_key", dup_block.keyName().?);

    var dup_flow: qsyaml.Diagnostic = .{};
    try std.testing.expectError(
        qsyaml.Error.DuplicateKey,
        qsyaml.parseWithDiag(alloc, "m: {beta_key: 1, beta_key: 2}\n", .{}, &dup_flow),
    );
    try std.testing.expectEqual(@as(usize, 1), dup_flow.line);
    try std.testing.expectEqualStrings("beta_key", dup_flow.keyName().?);

    // max_bytes enforced directly inside parse().
    try std.testing.expectError(qsyaml.Error.MaxBytesExceeded, qsyaml.parse(alloc, "a: 1234567890\n", .{ .max_bytes = 8 }));

    // Combined block + flow depth limit enforced (MAX_DEPTH = 32).
    var deep: std.ArrayListUnmanaged(u8) = .empty;
    defer deep.deinit(alloc);
    try deep.appendSlice(alloc, "k: ");
    var i: usize = 0;
    while (i < 33) : (i += 1) try deep.append(alloc, '[');
    try deep.append(alloc, '1');
    i = 0;
    while (i < 33) : (i += 1) try deep.append(alloc, ']');
    try deep.append(alloc, '\n');
    try std.testing.expectError(qsyaml.Error.MaxDepthExceeded, qsyaml.parse(alloc, deep.items, .{}));
}

test "qsyaml: writeScalar round-trip on every Section 4 typed scalar and special string" {
    const cases = [_][]const u8{
        "",
        "null",
        "Null",
        "NULL",
        "~",
        "true",
        "True",
        "false",
        "yes",
        "no",
        "on",
        "off",
        "y",
        "n",
        "<<",
        "=",
        "0",
        "010",
        "0x1F",
        "0,,x10",
        "0_x10",
        "0o77",
        "0,,o77",
        "0b101",
        "0,,b10",
        "1_000",
        ",123",
        "-,123",
        "+,0x10",
        "0,",
        ":foo",
        ":1",
        "-2024-01-01T00:00:00Z",
        "2024-01-01T00:00:00+0530",
        "-1",
        "+1",
        "7900",
        "1.5",
        ".5",
        "1e3",
        ".inf",
        "-.inf",
        ".nan",
        "1:30",
        "2024-01-01",
        "2024-01-01T00:00:00Z",
        "---",
        "...",
        " leading",
        "trailing ",
        "a: b",
        "trailing:",
        "a # b",
        "https://example.com/a#sha256=deadbeef",
        "*.safetensors",
        "-dash",
        "- space",
        "line1\nline2\t\"quoted\"\\end",
        "0.6.0",
        "apple-metal",
        "plain_key",
    };

    for (cases) |s| {
        var aw: std.Io.Writer.Allocating = .init(alloc);
        defer aw.deinit();
        const w = &aw.writer;
        try qsyaml.writeScalar(w, s);
        try w.writeAll(": ");
        try qsyaml.writeScalar(w, s);
        try w.writeByte('\n');
        const doc_bytes = try aw.toOwnedSlice();
        defer alloc.free(doc_bytes);

        var doc = try qsyaml.parse(alloc, doc_bytes, .{});
        defer doc.deinit();
        const m = try doc.asMap(null);
        const got = try m.getString(s, null);
        try std.testing.expectEqualStrings(s, got);
    }
}

test "qsyaml: fuzz arbitrary and adversarial bytes never crash, leak, or exceed limits" {
    var prng = std.Random.DefaultPrng.init(0x51535941_4D4C5F5A);
    const rand = prng.random();
    const alphabet = "abc012: -[]{}#\"'\\|\n\r\t\x00\x7f\x85\xc2\xe2\x80\xa8\xef\xbb\xbf&*!%?,~";

    var buf: [256]u8 = undefined;
    var iter: usize = 0;
    while (iter < 2000) : (iter += 1) {
        const len = rand.uintLessThan(usize, buf.len);
        for (buf[0..len]) |*b| {
            if (rand.uintLessThan(u8, 4) == 0) {
                b.* = rand.int(u8);
            } else {
                b.* = alphabet[rand.uintLessThan(usize, alphabet.len)];
            }
        }
        var doc = qsyaml.parse(alloc, buf[0..len], .{ .max_bytes = 200, .max_depth = 16 }) catch |err| {
            if (len > 200) try std.testing.expectEqual(qsyaml.Error.MaxBytesExceeded, err);
            continue;
        };
        defer doc.deinit();
        try std.testing.expect(len <= 200);
    }
}

test "qsyaml: Psych ScalarScanner separator-stripped ints, symbols, and timestamps are typed plain scalars" {
    // Minimized reproduction from oracle seed 0x86c539542b7fea05 (`sub_0: 0,,x10`) plus
    // sibling Psych ScalarScanner#tokenize non-string forms that pass plain-scalar grammar.
    const typed_cases = [_][]const u8{
        "0,,x10",
        "0_x10",
        "0,,b10",
        "0,,o77",
        "-,123",
        "+,0x10",
        "0,",
        "-2024-01-01T00:00:00Z",
        "2024-01-01T00:00:00+0530",
        "2024-01-01T00:00:00-530",
    };
    for (typed_cases) |tok| {
        try std.testing.expect(qsyaml.isTypedPlainScalar(tok));
        const val_doc = try std.fmt.allocPrint(alloc, "sub_0: {s}\n", .{tok});
        defer alloc.free(val_doc);
        var d = try qsyaml.parse(alloc, val_doc, .{});
        defer d.deinit();
        const m = try d.asMap(null);
        try std.testing.expectError(qsyaml.Error.TypeMismatch, m.getString("sub_0", null));

        const key_doc = try std.fmt.allocPrint(alloc, "{s}: ok\n", .{tok});
        defer alloc.free(key_doc);
        try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, key_doc, .{}));
    }

    // Leading `,` / `:` scalars are also classified typed (so writeScalar quotes them)
    // and refused in plain form by the subset grammar.
    for ([_][]const u8{ ",123", ":foo", ":1" }) |tok| {
        try std.testing.expect(qsyaml.isTypedPlainScalar(tok));
        const val_doc = try std.fmt.allocPrint(alloc, "sub_0: {s}\n", .{tok});
        defer alloc.free(val_doc);
        try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, val_doc, .{}));
    }

    // Positive controls that Psych tokenizes as String must remain untyped plain strings.
    const plain_strings = [_][]const u8{
        "_123",
        "w._105",
        "0.6.0",
        "sha256:deadbeef",
        "a:b",
        "0,,x",
        "0_a",
        "-2024-01-01",
    };
    for (plain_strings) |tok| {
        try std.testing.expect(!qsyaml.isTypedPlainScalar(tok));
        const doc_bytes = try std.fmt.allocPrint(alloc, "{s}: {s}\n", .{ tok, tok });
        defer alloc.free(doc_bytes);
        var d = try qsyaml.parse(alloc, doc_bytes, .{});
        defer d.deinit();
        const m = try d.asMap(null);
        try std.testing.expectEqualStrings(tok, try m.getString(tok, null));
    }
}

test "a key knows the last line of its value" {
    const text = "a: 1  # c\n" ++ // 1
        "b:\n- x\n- w: 1\n  z: 2\n\n# after b\n" ++ // 2 to 7
        "c:\n  # first\n  d: {k: [1, 2]}\n  e: |\n    # text\n\n    more\n\n  # after e\n" ++ // 8 to 16
        "f: |+\n  x\n\n" ++ // 17 to 19
        "g:\n  - |-\n    x\n\n  -\n    h: 1\n" ++ // 20 to 25
        "i:\n"; // 26
    var doc = try qsyaml.parse(alloc, text, .{});
    defer doc.deinit();
    const root = try doc.asMap(null);
    const want = [_][2]usize{ .{ 1, 1 }, .{ 2, 5 }, .{ 8, 14 }, .{ 17, 19 }, .{ 20, 25 }, .{ 26, 26 } };
    for (want, 0..) |lines, i| {
        errdefer std.debug.print("key '{s}'\n", .{root.entries.keys()[i]});
        try std.testing.expectEqual(lines[0], root.keySpanAt(i).line);
        try std.testing.expectEqual(lines[1], root.keySpanAt(i).end_line);
    }
    const c = try root.getMap("c", null);
    try std.testing.expectEqual(@as(usize, 10), c.keySpanAt(0).end_line);
    try std.testing.expectEqual(@as(usize, 14), c.keySpanAt(1).end_line);
    try std.testing.expect(!c.flow and (try c.getMap("d", null)).flow);

    var one_line = try qsyaml.parse(alloc, "# first\nm: {k: 1, \"l\": 2, 'm': 3}\n", .{});
    defer one_line.deinit();
    const m = try (try one_line.asMap(null)).getMap("m", null);
    for (0..3) |i| try std.testing.expectEqual(@as(usize, 2), m.keySpanAt(i).end_line);
}

fn checkWriteParseRoundTrip(s: []const u8) !bool {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    qsyaml.writeScalar(&aw.writer, s) catch |err| {
        try std.testing.expectEqual(qsyaml.Error.UnrepresentableScalar, err);
        // Must write zero bytes when refusing an unrepresentable scalar.
        try std.testing.expectEqual(@as(usize, 0), aw.written().len);
        return false;
    };
    const scalar_bytes = aw.written();

    // Also verify writeQuotedString accepts the same value and round-trips identically.
    var qw: std.Io.Writer.Allocating = .init(alloc);
    defer qw.deinit();
    try qsyaml.writeQuotedString(&qw.writer, s);

    // 1. As a mapping value: `k: <writeScalar(s)>\n`
    const val_doc = try std.fmt.allocPrint(alloc, "k: {s}\n", .{scalar_bytes});
    defer alloc.free(val_doc);
    var dv = try qsyaml.parse(alloc, val_doc, .{});
    defer dv.deinit();
    const mv = try dv.asMap(null);
    try std.testing.expectEqualStrings(s, try mv.getString("k", null));

    // 2. As a mapping key: `<writeScalar(s)>: ok\n`
    {
        const key_doc = try std.fmt.allocPrint(alloc, "{s}: ok\n", .{scalar_bytes});
        defer alloc.free(key_doc);
        var dk = try qsyaml.parse(alloc, key_doc, .{});
        defer dk.deinit();
        const mk = try dk.asMap(null);
        try std.testing.expectEqualStrings("ok", try mk.getString(s, null));
    }

    // 3. As a block sequence item: `- <writeScalar(s)>\n`
    {
        const seq_doc = try std.fmt.allocPrint(alloc, "- {s}\n", .{scalar_bytes});
        defer alloc.free(seq_doc);
        var ds = try qsyaml.parse(alloc, seq_doc, .{});
        defer ds.deinit();
        const ls = try ds.root.asList(null, null);
        try std.testing.expectEqual(@as(usize, 1), ls.len);
        try std.testing.expectEqualStrings(s, try ls[0].asString(null, null));
    }

    // 4. As a root scalar: `<writeScalar(s)>\n`
    {
        const root_doc = try std.fmt.allocPrint(alloc, "{s}\n", .{scalar_bytes});
        defer alloc.free(root_doc);
        var dr = try qsyaml.parse(alloc, root_doc, .{});
        defer dr.deinit();
        try std.testing.expectEqualStrings(s, try dr.root.asString(null, null));
    }

    // Inside a flow list, between two other items.
    {
        var fw: std.Io.Writer.Allocating = .init(alloc);
        defer fw.deinit();
        try fw.writer.writeAll("k: [a, ");
        try qsyaml.writeFlowScalar(&fw.writer, s);
        try fw.writer.writeAll(", b]\n");
        var df = try qsyaml.parse(alloc, fw.written(), .{});
        defer df.deinit();
        const lf = try (try df.asMap(null)).getList("k", null);
        try std.testing.expectEqual(@as(usize, 3), lf.len);
        try std.testing.expectEqualStrings(s, try lf[1].asString(null, null));
    }

    // 5. Explicit writeQuotedString as value: `k: <writeQuotedString(s)>\n`
    const q_doc = try std.fmt.allocPrint(alloc, "k: {s}\n", .{qw.written()});
    defer alloc.free(q_doc);
    var dq = try qsyaml.parse(alloc, q_doc, .{});
    defer dq.deinit();
    const mq = try dq.asMap(null);
    try std.testing.expectEqualStrings(s, try mq.getString("k", null));

    return true;
}

test "qsyaml (#530): writeScalar/writeQuotedString only emit what parse accepts and refuse unrepresentable bytes with zero output" {
    // 1. Exhaustive single-byte and embedded-byte property check (0x00..0xFF).
    for (0..256) |bv| {
        const b: u8 = @intCast(bv);
        const single = [_]u8{b};
        const embedded = [_]u8{ 'a', b, 'b' };
        const expect_ok = (b >= 0x20 and b <= 0x7E) or b == '\t' or b == '\n' or b == '\r' or b == 0x08 or b == 0x0C;

        const single_ok = try checkWriteParseRoundTrip(&single);
        try std.testing.expectEqual(expect_ok, single_ok);
        const emb_ok = try checkWriteParseRoundTrip(&embedded);
        try std.testing.expectEqual(expect_ok, emb_ok);
    }

    // 2. Every C1 control (U+0080..U+009F incl. NEL U+0085), LS (U+2028), PS (U+2029), BOM (U+FEFF).
    var cp: u21 = 0x80;
    while (cp <= 0x9F) : (cp += 1) {
        var utf8_buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(cp, &utf8_buf);
        const emb = try std.fmt.allocPrint(alloc, "x{s}y", .{utf8_buf[0..n]});
        defer alloc.free(emb);
        try std.testing.expect(!(try checkWriteParseRoundTrip(utf8_buf[0..n])));
        try std.testing.expect(!(try checkWriteParseRoundTrip(emb)));
    }
    for ([_]u21{ 0x2028, 0x2029, 0xFEFF }) |bad_cp| {
        var utf8_buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(bad_cp, &utf8_buf);
        const emb = try std.fmt.allocPrint(alloc, "x{s}y", .{utf8_buf[0..n]});
        defer alloc.free(emb);
        try std.testing.expect(!(try checkWriteParseRoundTrip(utf8_buf[0..n])));
        try std.testing.expect(!(try checkWriteParseRoundTrip(emb)));
    }

    // 3. Invalid UTF-8 sequences (overlong, truncated, encoded surrogate, >U+10FFFF).
    const bad_utf8 = [_][]const u8{
        "\xff",
        "ok\xff",
        "\xc0\x80",
        "\xe2\x80",
        "\xed\xa0\x80", // UTF-8 encoded U+D800 surrogate
        "\xf4\x90\x80\x80", // > U+10FFFF
    };
    for (bad_utf8) |bad| {
        try std.testing.expect(!(try checkWriteParseRoundTrip(bad)));
        var qw: std.Io.Writer.Allocating = .init(alloc);
        defer qw.deinit();
        try std.testing.expectError(qsyaml.Error.UnrepresentableScalar, qsyaml.writeQuotedString(&qw.writer, bad));
        try std.testing.expectEqual(@as(usize, 0), qw.written().len);
    }

    // 4. Valid non-ASCII UTF-8 and document-marker-prefix scalars round-trip identically.
    const valid_utf8 = [_][]const u8{
        "",
        "---",
        "--- a",
        "...",
        "... a",
        "caf\xc3\xa9",
        "\xc2\xa0nbsp",
        "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e",
        "\xf0\x9f\x9a\x80",
        "\xe2\x80\xa7ok\xe2\x80\xaa",
        "\xef\xbf\xbd",
    };
    for (valid_utf8) |ok| {
        try std.testing.expect(try checkWriteParseRoundTrip(ok));
    }

    // 5. Seeded property test over random strings (representable & unrepresentable).
    var prng = std.Random.DefaultPrng.init(0x530_5153_5941_4D4C);
    const rand = prng.random();
    const pool = "abc0123456789:-?#[]{},\"'\\\t\n\r\x08\x0c\x00\x01\x7f\xff ";
    var buf: [32]u8 = undefined;
    for (0..500) |_| {
        const len = rand.uintLessThan(usize, buf.len);
        for (buf[0..len]) |*slot| {
            slot.* = pool[rand.uintLessThan(usize, pool.len)];
        }
        _ = try checkWriteParseRoundTrip(buf[0..len]);
    }
}

test "qsyaml (#496 M9): oracle_runner uses the pinned fixed seed list only and never reads QSYAML_ORACLE_SEED or env" {
    const src = @embedFile("oracle_runner.zig");
    try std.testing.expect(std.mem.indexOf(u8, src, "QSYAML_ORACLE_SEED") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "getenv") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "environ") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "0x5153_5941_4D4C_0001") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "0x86c5_3954_2b7f_ea05") != null);
}

test "qsyaml (#701): inline ' #' comments terminate plain map keys and block colon search (Psych parity)" {
    // 1. Block map key with ` #` before colon: `#BAR: "1"` is a comment, so `overrides`
    //    receives plain scalar `"FOO"` (not a map with key `"FOO #BAR"`), matching Psych.
    {
        var d = try qsyaml.parse(alloc, "overrides:\n  FOO #BAR: \"1\"\n", .{});
        defer d.deinit();
        const root = try d.asMap(null);
        try std.testing.expectError(qsyaml.Error.TypeMismatch, root.getMap("overrides", null));
        try std.testing.expectEqualStrings("FOO", try root.getString("overrides", null));
    }
    // Sibling block map entries where one line has ` #` before `:` must be refused (matches Psych).
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "overrides:\n  A: \"0\"\n  FOO #BAR: \"1\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidIndentation, qsyaml.parse(alloc, "overrides:\n  FOO #BAR: \"1\"\n  A: \"0\"\n", .{}));
    // Compact sequence item with ` #` before `:` is a plain scalar `"FOO"`, not a map.
    {
        var d = try qsyaml.parse(alloc, "- FOO #BAR: \"1\"\n", .{});
        defer d.deinit();
        const items = try d.root.asList(null, null);
        try std.testing.expectEqual(@as(usize, 1), items.len);
        try std.testing.expectEqualStrings("FOO", try items[0].asString(null, null));
    }

    // 2. Flow map keys with ` #` before `:` are refused (comment eats the rest of the line,
    //    so `:` / `}` is unreachable, matching Psych SyntaxError).
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "overrides: {FOO #X: \"1\"}\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "x: {a #b: c}\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "k: {a: 1, b # c: 2}\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "k: {a: 1 # c}\n", .{}));
    try std.testing.expectError(qsyaml.Error.InvalidYaml, qsyaml.parse(alloc, "k: {a: 1 # c\n}\n", .{}));
    // Tabs inside the comment tail after a plain key or flow key remain TabForbidden.
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "FOO #BAR\t: \"1\"\n", .{}));
    try std.testing.expectError(qsyaml.Error.TabForbidden, qsyaml.parse(alloc, "overrides: {FOO #X\t: \"1\"}\n", .{}));

    // 3. Root plain scalar whose trailing comment contains `: ` parses as a root scalar,
    //    NOT a root mapping (matches Psych).
    {
        var d = try qsyaml.parse(alloc, "just a comment text # with: colon\n", .{});
        defer d.deinit();
        try std.testing.expectEqualStrings("just a comment text", try d.root.asString(null, null));
    }
    {
        var d = try qsyaml.parse(alloc, "a:b # comment: 1\n", .{});
        defer d.deinit();
        try std.testing.expectEqualStrings("a:b", try d.root.asString(null, null));
    }

    // 4. Positive controls: quoted keys with ` #`, plain keys with non-whitespace `#`,
    //    values with ` #` comments, quoted values with tabs, and flow maps with quoted keys
    //    or trailing comments after `}`.
    {
        const ok_yaml =
            \\overrides:
            \\  "FOO #BAR": "1"
            \\  'BAZ #QUX': "2"
            \\  FOO#BAR: "3"
            \\  https://a#b: "4"
            \\  a:#b: "5"
            \\  FOO: bar # baz
            \\  HASHVAL: b#c # tail
            \\flow_dq: {"FOO #X": "1"} # c
            \\flow_sq: {'FOO #X': "2"} # c
            \\flow_plain_hash: {FOO#X: "3"} # c
            \\flow_comment_after: {a: 1} # c
            \\
        ;
        var d = try qsyaml.parse(alloc, ok_yaml, .{});
        defer d.deinit();
        const root = try d.asMap(null);
        const ov = try root.getMap("overrides", null);
        try std.testing.expectEqualStrings("1", try ov.getString("FOO #BAR", null));
        try std.testing.expectEqualStrings("2", try ov.getString("BAZ #QUX", null));
        try std.testing.expectEqualStrings("3", try ov.getString("FOO#BAR", null));
        try std.testing.expectEqualStrings("4", try ov.getString("https://a#b", null));
        try std.testing.expectEqualStrings("5", try ov.getString("a:#b", null));
        try std.testing.expectEqualStrings("bar", try ov.getString("FOO", null));
        try std.testing.expectEqualStrings("b#c", try ov.getString("HASHVAL", null));

        const fdq = try root.getMap("flow_dq", null);
        try std.testing.expectEqualStrings("1", try fdq.getString("FOO #X", null));
        const fsq = try root.getMap("flow_sq", null);
        try std.testing.expectEqualStrings("2", try fsq.getString("FOO #X", null));
        const fph = try root.getMap("flow_plain_hash", null);
        try std.testing.expectEqualStrings("3", try fph.getString("FOO#X", null));
        const fca = try root.getMap("flow_comment_after", null);
        try std.testing.expectEqual(@as(u32, 1), try fca.getInt(u32, "a", null));
    }
    // Quoted value containing a literal tab after a plain key still parses cleanly.
    {
        var d = try qsyaml.parse(alloc, "TABVAL: \"x\ty\" # comment\n", .{});
        defer d.deinit();
        const root = try d.asMap(null);
        try std.testing.expectEqualStrings("x\ty", try root.getString("TABVAL", null));
    }
}

fn buildNestedJsonArrayAlloc(allocator: std.mem.Allocator, depth: usize) ![]u8 {
    var buf = try allocator.alloc(u8, depth * 2 + 1);
    @memset(buf[0..depth], '[');
    buf[depth] = '0';
    @memset(buf[depth + 1 ..], ']');
    return buf;
}

fn buildNestedJsonObjectAlloc(allocator: std.mem.Allocator, depth: usize) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    for (0..depth) |_| try aw.writer.writeAll("{\"a\":");
    try aw.writer.writeByte('1');
    for (0..depth) |_| try aw.writer.writeByte('}');
    return aw.toOwnedSlice();
}

test "qsyaml.json (#1708): nesting depth 128 accepted, 129 refused, string braces ignored" {
    // 1. Depth 128 arrays and objects parse cleanly and re-stringify without panic.
    const arr_128 = try buildNestedJsonArrayAlloc(alloc, qsyaml.json.MAX_NESTING_DEPTH);
    defer alloc.free(arr_128);
    try std.testing.expect(qsyaml.json.checkNestingDepth(arr_128, qsyaml.json.MAX_NESTING_DEPTH));
    {
        var parsed = try qsyaml.json.parseFromSlice(std.json.Value, alloc, arr_128, .{});
        defer parsed.deinit();
        const rendered = try std.json.Stringify.valueAlloc(alloc, parsed.value, .{});
        defer alloc.free(rendered);
        try std.testing.expectEqualStrings(arr_128, rendered);
    }

    const obj_128 = try buildNestedJsonObjectAlloc(alloc, qsyaml.json.MAX_NESTING_DEPTH);
    defer alloc.free(obj_128);
    {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const val = try qsyaml.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), obj_128, .{});
        try std.testing.expect(val == .object);
    }

    // 2. Depth 129 arrays and objects fail closed with error.NestingTooDeep.
    const arr_129 = try buildNestedJsonArrayAlloc(alloc, qsyaml.json.MAX_NESTING_DEPTH + 1);
    defer alloc.free(arr_129);
    try std.testing.expect(!qsyaml.json.checkNestingDepth(arr_129, qsyaml.json.MAX_NESTING_DEPTH));
    try std.testing.expectError(
        error.NestingTooDeep,
        qsyaml.json.parseFromSlice(std.json.Value, alloc, arr_129, .{}),
    );
    try std.testing.expectError(
        error.NestingTooDeep,
        qsyaml.json.parseFromSliceLeaky(std.json.Value, alloc, arr_129, .{}),
    );

    const obj_129 = try buildNestedJsonObjectAlloc(alloc, qsyaml.json.MAX_NESTING_DEPTH + 1);
    defer alloc.free(obj_129);
    try std.testing.expectError(
        error.NestingTooDeep,
        qsyaml.json.parseFromSlice(std.json.Value, alloc, obj_129, .{}),
    );
    try std.testing.expectError(
        error.NestingTooDeep,
        qsyaml.json.parseFromSliceMaxDepth(std.json.Value, alloc, obj_129, .{}, qsyaml.json.MAX_NESTING_DEPTH),
    );
    try std.testing.expectError(
        error.NestingTooDeep,
        qsyaml.json.parseFromSliceLeakyMaxDepth(std.json.Value, alloc, obj_129, .{}, qsyaml.json.MAX_NESTING_DEPTH),
    );

    // 3. String literals containing 300 braces/brackets and escaped quotes do not count as nesting.
    var str_aw: std.Io.Writer.Allocating = .init(alloc);
    defer str_aw.deinit();
    try str_aw.writer.writeAll("{\"s\":\"\\\"\\\\");
    for (0..300) |_| try str_aw.writer.writeAll("{[");
    try str_aw.writer.writeAll("\"}");
    try std.testing.expect(qsyaml.json.checkNestingDepth(str_aw.written(), 2));
    var parsed_str = try qsyaml.json.parseFromSliceMaxDepth(std.json.Value, alloc, str_aw.written(), .{}, 2);
    defer parsed_str.deinit();
    try std.testing.expect(parsed_str.value == .object);
}
