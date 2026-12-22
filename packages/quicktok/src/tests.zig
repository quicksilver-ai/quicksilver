// SPDX-License-Identifier: Apache-2.0

//! Pure-Zig unit and ThreadSanitizer concurrency tests for `packages/quicktok`.
//! Run via `zig build quicktok-test` and `zig build quicktok-tsan-test`.

const std = @import("std");
const qt = @import("quicktok");

const Allocator = std.mem.Allocator;

/// Synthetic BPE + ByteLevel + TemplateProcessing (BOS) + AddedToken(special=true)
/// that intentionally configures truncation (max_length=2) and Fixed padding (16) so tests
/// prove `Tokenizer.openJsonBytes` ignores truncation/padding at load.
const SYNTHETIC_BPE_SPECIAL_JSON =
    \\{
    \\  "version": "1.0",
    \\  "truncation": { "direction": "Right", "max_length": 2, "strategy": "LongestFirst", "stride": 0 },
    \\  "padding": { "strategy": { "Fixed": 16 }, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "<pad>" },
    \\  "added_tokens": [
    \\    { "id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 1, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 2, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
    \\  ],
    \\  "normalizer": null,
    \\  "pre_tokenizer": {
    \\    "type": "ByteLevel",
    \\    "add_prefix_space": false,
    \\    "trim_offsets": true,
    \\    "use_regex": true
    \\  },
    \\  "post_processor": {
    \\    "type": "TemplateProcessing",
    \\    "single": [
    \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } }
    \\    ],
    \\    "pair": [
    \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } },
    \\      { "Sequence": { "id": "B", "type_id": 1 } }
    \\    ],
    \\    "special_tokens": {
    \\      "<bos>": { "id": "<bos>", "ids": [1], "tokens": ["<bos>"] }
    \\    }
    \\  },
    \\  "decoder": {
    \\    "type": "ByteLevel",
    \\    "add_prefix_space": true,
    \\    "trim_offsets": true,
    \\    "use_regex": true
    \\  },
    \\  "model": {
    \\    "type": "BPE",
    \\    "dropout": null,
    \\    "unk_token": null,
    \\    "continuing_subword_prefix": null,
    \\    "end_of_word_suffix": null,
    \\    "fuse_unk": false,
    \\    "byte_fallback": false,
    \\    "vocab": {
    \\      "<pad>": 0,
    \\      "<bos>": 1,
    \\      "<|end|>": 2,
    \\      "H": 3, "e": 4, "l": 5, "o": 6, "Ġ": 7, "<": 8, "|": 9, "n": 10, "d": 11, ">": 12,
    \\      "w": 13, "r": 14, "a": 15, "b": 16, "c": 17,
    \\      "He": 18, "Hel": 19, "Hell": 20, "Hello": 21
    \\    },
    \\    "merges": [
    \\      "H e",
    \\      "He l",
    \\      "Hel l",
    \\      "Hell o"
    \\    ]
    \\  }
    \\}
;

/// Synthetic SentencePiece-style Metaspace + ByteFallback + Fuse + Strip tokenizer.json
/// proving stateful `DecodeStream` suppresses BOS, strips the leading Metaspace space (P6),
/// and buffers 4-byte UTF-8 ByteFallback emoji (`😀` = F0 9F 98 80) across 4 token steps.
const SYNTHETIC_METASPACE_BYTEFALLBACK_JSON =
    \\{
    \\  "version": "1.0",
    \\  "truncation": null,
    \\  "padding": null,
    \\  "added_tokens": [
    \\    { "id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
    \\  ],
    \\  "normalizer": {
    \\    "type": "Sequence",
    \\    "normalizers": [
    \\      { "type": "Prepend", "prepend": "▁" },
    \\      { "type": "Replace", "pattern": { "String": " " }, "content": "▁" }
    \\    ]
    \\  },
    \\  "pre_tokenizer": null,
    \\  "post_processor": {
    \\    "type": "TemplateProcessing",
    \\    "single": [
    \\      { "SpecialToken": { "id": "<s>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } }
    \\    ],
    \\    "pair": [
    \\      { "SpecialToken": { "id": "<s>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } },
    \\      { "Sequence": { "id": "B", "type_id": 1 } }
    \\    ],
    \\    "special_tokens": {
    \\      "<s>": { "id": "<s>", "ids": [1], "tokens": ["<s>"] }
    \\    }
    \\  },
    \\  "decoder": {
    \\    "type": "Sequence",
    \\    "decoders": [
    \\      { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
    \\      { "type": "ByteFallback" },
    \\      { "type": "Fuse" },
    \\      { "type": "Strip", "content": " ", "start": 1, "stop": 0 }
    \\    ]
    \\  },
    \\  "model": {
    \\    "type": "BPE",
    \\    "dropout": null,
    \\    "unk_token": "<unk>",
    \\    "continuing_subword_prefix": null,
    \\    "end_of_word_suffix": null,
    \\    "fuse_unk": false,
    \\    "byte_fallback": true,
    \\    "vocab": {
    \\      "<unk>": 0,
    \\      "<s>": 1,
    \\      "▁": 2,
    \\      "H": 3, "e": 4, "l": 5, "o": 6,
    \\      "w": 7, "r": 8, "d": 9, "!": 10,
    \\      "▁H": 11, "▁He": 12, "▁Hel": 13, "▁Hell": 14, "▁Hello": 15,
    \\      "▁w": 16, "▁wo": 17, "▁wor": 18, "▁worl": 19, "▁world": 20,
    \\      "<0xF0>": 21, "<0x9F>": 22, "<0x98>": 23, "<0x80>": 24
    \\    },
    \\    "merges": [
    \\      "▁ H", "▁H e", "▁He l", "▁Hel l", "▁Hell o",
    \\      "▁ w", "▁w o", "▁wo r", "▁wor l", "▁worl d"
    \\    ]
    \\  }
    \\}
;

/// Exact allowlisted chat template from HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0,
/// rev 12fd25f77366fa6b3b4b768ec3050bf629380bac, sha256 872be49dbb638044...).
const SMOLLM2_TEMPLATE =
    "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
const SMOLLM2_SHA256 = "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788";

/// Exact allowlisted chat template from TinyLlama/TinyLlama-1.1B-Chat-v1.0 (Apache-2.0,
/// rev fe8a4ea1ffedaf415f4da2f062534de366a451e6, sha256 66291cf0045c2425...).
const TINYLLAMA_TEMPLATE =
    "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}";
const TINYLLAMA_SHA256 = "66291cf0045c2425a3a667cf3cbb7af2b11f09e025c02f97245323ab79119362";

test "quicktok: utf8LossyAlloc maximal-subpart replacement matches WHATWG / Rust" {
    const gpa = std.testing.allocator;

    // Valid UTF-8 passes through unchanged.
    const ok = try qt.utf8LossyAlloc(gpa, "Hello 😀");
    defer gpa.free(ok);
    try std.testing.expectEqualStrings("Hello 😀", ok);

    // Truncated 4-byte emoji (3 bytes of F0 9F 98 80) -> single U+FFFD.
    const trunc3 = try qt.utf8LossyAlloc(gpa, &.{ 0xF0, 0x9F, 0x98 });
    defer gpa.free(trunc3);
    try std.testing.expectEqualStrings("\u{FFFD}", trunc3);

    // Invalid lead byte + ASCII -> U+FFFD + ASCII.
    const bad = try qt.utf8LossyAlloc(gpa, &.{ 0xFF, 'a', 0xC2, 'b' });
    defer gpa.free(bad);
    try std.testing.expectEqualStrings("\u{FFFD}a\u{FFFD}b", bad);
}

test "quicktok: encode modes (D5/D6), no_truncation/no_padding, UTF-8 check, fsopen, DecodeStream (P6), TSAN concurrency" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Empty & malformed tokenizer.json fail closed and update thread-local last_error.
    try std.testing.expectError(error.LoadFailed, qt.Tokenizer.openJsonBytes(io, gpa, "{not valid json"));
    const bad_diag = try qt.lastErrorAlloc(gpa);
    defer gpa.free(bad_diag);
    try std.testing.expect(bad_diag.len > 0);

    try std.testing.expectError(error.InvalidArg, qt.Tokenizer.openJsonBytes(io, gpa, ""));
    const empty_diag = try qt.lastErrorAlloc(gpa);
    defer gpa.free(empty_diag);
    try std.testing.expect(std.mem.indexOf(u8, empty_diag, "empty") != null);

    // Unsupported added_tokens modifier (single_word: true) fails closed.
    try std.testing.expectError(
        error.LoadFailed,
        qt.Tokenizer.openJsonBytes(
            io,
            gpa,
            \\{"added_tokens":[{"id":0,"content":"<x>","single_word":true,"special":true}],"model":{"type":"BPE","vocab":{"<x>":0},"merges":[]}}
            ,
        ),
    );

    // 2. BPE + special tokens + truncation/padding disabled at load + D5/D6 both modes.
    {
        var tok = try qt.Tokenizer.openJsonBytes(io, gpa, SYNTHETIC_BPE_SPECIAL_JSON);
        defer tok.deinit();
        try std.testing.expectEqual(@as(u32, 22), tok.vocabSize(true));
        try std.testing.expectEqual(@as(u32, 22), tok.vocabSize(false));

        // Long input (>2 tokens, <16 tokens) must NOT be truncated to 2 or padded to 16.
        const ids_plain = try tok.encodeAlloc(gpa, "abcabc", .{
            .add_special_tokens = false,
            .encode_special_tokens = true,
        });
        defer gpa.free(ids_plain);
        try std.testing.expectEqualSlices(u32, &.{ 15, 16, 17, 15, 16, 17 }, ids_plain);

        // D5/D6 mode matrix on input containing special-token text `<|end|>`:
        const input = "a<|end|>b";
        // (a) add_special=true, encode_special=false: BOS (1) + 'a' (15) + special <|end|> (2) + 'b' (16)
        const ids_tf = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = true,
            .encode_special_tokens = false,
        });
        defer gpa.free(ids_tf);
        try std.testing.expectEqualSlices(u32, &.{ 1, 15, 2, 16 }, ids_tf);

        // (b) add_special=false, encode_special=false (chat mode): 'a' (15) + special <|end|> (2) + 'b' (16)
        const ids_ff = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = false,
            .encode_special_tokens = false,
        });
        defer gpa.free(ids_ff);
        try std.testing.expectEqualSlices(u32, &.{ 15, 2, 16 }, ids_ff);

        // (c) add_special=true, encode_special=true (D5/D6 /v1/completions mode): BOS (1) + ordinary chars, NEVER ID 2!
        const ids_tt = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = true,
            .encode_special_tokens = true,
        });
        defer gpa.free(ids_tt);
        try std.testing.expectEqualSlices(u32, &.{ 1, 15, 8, 9, 4, 10, 11, 9, 12, 16 }, ids_tt);

        // (d) add_special=false, encode_special=true: NO BOS and NEVER ID 2!
        const ids_ft = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = false,
            .encode_special_tokens = true,
        });
        defer gpa.free(ids_ft);
        try std.testing.expectEqualSlices(u32, ids_tt[1..], ids_ft);

        try std.testing.expectError(error.InvalidUtf8, tok.encodeAlloc(gpa, &.{ 0xFF, 0xFE }, .{
            .add_special_tokens = false,
            .encode_special_tokens = true,
        }));
        const utf8_diag = try qt.lastErrorAlloc(gpa);
        defer gpa.free(utf8_diag);
        try std.testing.expect(utf8_diag.len > 0);

        const t2 = (try tok.idToTokenAlloc(gpa, 2)) orelse return error.TestUnexpectedResult;
        defer gpa.free(t2);
        try std.testing.expectEqualStrings("<|end|>", t2);
        try std.testing.expect((try tok.idToTokenAlloc(gpa, 999_999)) == null);
    }

    // 3. Stateful DecodeStream (Metaspace + ByteFallback + Fuse + Strip).
    {
        var tok = try qt.Tokenizer.openJsonBytes(io, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON);
        defer tok.deinit();

        const ids = try tok.encodeAlloc(gpa, "Hello world!😀", .{
            .add_special_tokens = true,
            .encode_special_tokens = false,
        });
        defer gpa.free(ids);
        try std.testing.expectEqualSlices(u32, &.{ 1, 15, 20, 10, 21, 22, 23, 24 }, ids);

        const batch_decoded = try tok.decodeAlloc(gpa, ids, true);
        defer gpa.free(batch_decoded);
        try std.testing.expectEqualStrings("Hello world!😀", batch_decoded);

        var stream = try tok.newDecodeStream(true);
        defer stream.deinit();

        var assembled: std.ArrayList(u8) = .empty;
        defer assembled.deinit(gpa);

        try std.testing.expect((try stream.step(1)) == null);
        const p_hello = (try stream.step(15)) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("Hello", p_hello);
        try assembled.appendSlice(gpa, p_hello);
        const p_world = (try stream.step(20)) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings(" world", p_world);
        try assembled.appendSlice(gpa, p_world);
        const p_bang = (try stream.step(10)) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("!", p_bang);
        try assembled.appendSlice(gpa, p_bang);
        try std.testing.expect((try stream.step(21)) == null);
        try std.testing.expect((try stream.step(22)) == null);
        try std.testing.expect((try stream.step(23)) == null);
        const p_emoji = (try stream.step(24)) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings("😀", p_emoji);
        try assembled.appendSlice(gpa, p_emoji);

        try std.testing.expectEqualStrings("Hello world!😀", assembled.items);
    }

    // 4. fsopen openModelDir for tokenizer.json.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer gpa.free(dir_path);

        try std.testing.expectError(error.NotFound, qt.Tokenizer.openModelDir(io, gpa, dir_path));

        try tmp.dir.writeFile(io, .{ .sub_path = "blob_tok.json", .data = SYNTHETIC_BPE_SPECIAL_JSON });
        try tmp.dir.symLink(io, "blob_tok.json", "tokenizer.json", .{});
        var sym_tok = try qt.Tokenizer.openModelDir(io, gpa, dir_path);
        sym_tok.deinit();
        try tmp.dir.deleteFile(io, "tokenizer.json");

        try tmp.dir.symLink(io, "missing_blob.json", "tokenizer.json", .{});
        try std.testing.expectError(error.NotFound, qt.Tokenizer.openModelDir(io, gpa, dir_path));
        try tmp.dir.deleteFile(io, "tokenizer.json");

        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = SYNTHETIC_METASPACE_BYTEFALLBACK_JSON });
        var reg_tok = try qt.Tokenizer.openModelDir(io, gpa, dir_path);
        defer reg_tok.deinit();
        try std.testing.expectEqual(@as(u32, 25), reg_tok.vocabSize(true));
    }

    // 5. Concurrent multi-thread open + encode (both modes) + independent DecodeStream under TSan.
    {
        var tok = try qt.Tokenizer.openJsonBytes(io, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON);
        defer tok.deinit();

        const WorkerCtx = struct {
            io: std.Io,
            tok: *const qt.Tokenizer,
            gpa: Allocator,
            failed: std.atomic.Value(bool) = .init(false),
        };
        var ctx: WorkerCtx = .{ .io = io, .tok = &tok, .gpa = gpa };

        const runWorker = struct {
            fn f(c: *WorkerCtx, idx: usize) void {
                // Also verify concurrent `openJsonBytes` is TSan-clean (`std.once` log silencing).
                var own = qt.Tokenizer.openJsonBytes(c.io, c.gpa, SYNTHETIC_BPE_SPECIAL_JSON) catch {
                    c.failed.store(true, .release);
                    return;
                };
                defer own.deinit();

                for (0..32) |_| {
                    const ids = c.tok.encodeAlloc(c.gpa, "Hello world!😀", .{
                        .add_special_tokens = (idx % 2 == 0),
                        .encode_special_tokens = (idx % 2 == 1),
                    }) catch {
                        c.failed.store(true, .release);
                        return;
                    };
                    defer c.gpa.free(ids);

                    var ds = c.tok.newDecodeStream(true) catch {
                        c.failed.store(true, .release);
                        return;
                    };
                    defer ds.deinit();

                    var buf: std.ArrayList(u8) = .empty;
                    defer buf.deinit(c.gpa);
                    for (ids) |tid| {
                        const piece = ds.step(tid) catch {
                            c.failed.store(true, .release);
                            return;
                        };
                        if (piece) |p| buf.appendSlice(c.gpa, p) catch {
                            c.failed.store(true, .release);
                            return;
                        };
                    }
                    if (!std.mem.eql(u8, buf.items, "Hello world!😀")) {
                        c.failed.store(true, .release);
                        return;
                    }
                }
            }
        }.f;

        var threads: [4]std.Thread = undefined;
        for (&threads, 0..) |*t, i| {
            t.* = try std.Thread.spawn(.{}, runWorker, .{ &ctx, i });
        }
        for (&threads) |*t| t.join();
        try std.testing.expect(!ctx.failed.load(.acquire));
    }
}

test "quicktok: D10 single-owner normalizer, D4 SHA-256 allowlist, {% generation %} refusal, fsopen discovery, and concurrent template render" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. D10 normalizer: preserves content:null, flattens text parts, parses tool_calls arguments
    // preserving key order, strips non-template OpenAI fields, refuses multimodal / unsupported features.
    {
        const raw_req =
            \\{
            \\  "model": "smol",
            \\  "temperature": 0.7,
            \\  "stream": true,
            \\  "messages": [
            \\    {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]},
            \\    {"role": "assistant", "content": null, "tool_calls": [
            \\      {"id": "call_1", "type": "function", "function": {"name": "calc", "arguments": "{\"z\": 1, \"a\": 2}"}}
            \\    ]}
            \\  ]
            \\}
        ;
        const norm = try qt.normalizeChatRequestAlloc(gpa, raw_req);
        defer gpa.free(norm);

        try std.testing.expect(std.mem.indexOf(u8, norm, "\"temperature\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, norm, "\"stream\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, norm, "\"content\":\"Hi there\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, norm, "\"content\":null") != null);
        const z_pos = std.mem.indexOf(u8, norm, "\"z\":1") orelse return error.TestUnexpectedResult;
        const a_pos = std.mem.indexOf(u8, norm, "\"a\":2") orelse return error.TestUnexpectedResult;
        try std.testing.expect(z_pos < a_pos);

        try std.testing.expectError(
            error.UnsupportedContentPart,
            qt.normalizeChatRequestAlloc(gpa,
                \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/x.png"}}]}]}
            ),
        );
        try std.testing.expectError(
            error.UnsupportedFeature,
            qt.normalizeChatRequestAlloc(gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"continue_final_message":true}
            ),
        );
        try std.testing.expectError(
            error.UnsupportedFeature,
            qt.normalizeChatRequestAlloc(gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"continue_final_message":true}}
            ),
        );
        try std.testing.expectError(
            error.UnsupportedFeature,
            qt.normalizeChatRequestAlloc(gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"documents":[{"title":"a"}]}
            ),
        );
        try std.testing.expectError(
            error.UnsupportedFeature,
            qt.normalizeChatRequestAlloc(gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"documents":[{"title":"a"}]}}
            ),
        );
        try std.testing.expectError(
            error.InvalidArg,
            qt.normalizeChatRequestAlloc(gpa,
                \\{"messages":[{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"f","arguments":"{bad"}}]}]}
            ),
        );
    }

    // 2. D4 allowlist enforcement & {% generation %} refusal.
    {
        var hex: [64]u8 = undefined;
        try std.testing.expect(!qt.isTemplateAllowlisted("{{ messages[0].content }}", &hex));
        try std.testing.expectError(error.TemplateNotAllowlisted, qt.Template.open(gpa, "{{ messages[0].content }}", null));
        try std.testing.expectError(
            error.TemplateUnsupported,
            qt.Template.open(gpa, "{% generation %}{{ messages[0].content }}{% endgeneration %}", null),
        );

        try std.testing.expect(qt.isTemplateAllowlisted(SMOLLM2_TEMPLATE, &hex));
        try std.testing.expectEqualStrings(SMOLLM2_SHA256, &hex);
        try std.testing.expect(qt.isTemplateAllowlisted(TINYLLAMA_TEMPLATE, &hex));
        try std.testing.expectEqualStrings(TINYLLAMA_SHA256, &hex);

        const compiled_shas = try qt.allowlistShasAlloc(gpa);
        defer gpa.free(compiled_shas);
        const expected_shas = [_][]const u8{
            "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
            "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
            SMOLLM2_SHA256,
            TINYLLAMA_SHA256,
        };
        try std.testing.expectEqual(expected_shas.len, compiled_shas.len);
        for (expected_shas) |want| {
            var found = false;
            for (compiled_shas) |entry| {
                if (std.mem.eql(u8, &entry, want)) found = true;
            }
            try std.testing.expect(found);
        }
    }

    // 3. Direct rendering of SmolLM2 and TinyLlama + mandatory D10 enforcement inside renderAlloc.
    {
        var smol = try qt.Template.open(gpa, SMOLLM2_TEMPLATE, null);
        defer smol.deinit();

        const norm = try qt.normalizeChatRequestAlloc(gpa,
            \\{"messages":[{"role":"user","content":"Hello!"}]}
        );
        defer gpa.free(norm);

        const rendered = try smol.renderAlloc(gpa, norm, 1700000000);
        defer gpa.free(rendered);
        try std.testing.expectEqualStrings(
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n",
            rendered,
        );

        try std.testing.expectError(
            error.UnsupportedFeature,
            smol.renderAlloc(
                gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"continue_final_message":true}}
            ,
                null,
            ),
        );
        try std.testing.expectError(
            error.UnsupportedContentPart,
            smol.renderAlloc(
                gpa,
                \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}
            ,
                null,
            ),
        );
        try std.testing.expectError(error.InvalidArg, smol.renderAlloc(gpa, "{not json", null));
    }

    {
        var tiny = try qt.Template.open(gpa, TINYLLAMA_TEMPLATE, "{\"eos_token\":{\"content\":\"</s>\"}}");
        defer tiny.deinit();

        const norm = try qt.normalizeChatRequestAlloc(gpa,
            \\{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]}
        );
        defer gpa.free(norm);

        const rendered = try tiny.renderAlloc(gpa, norm, null);
        defer gpa.free(rendered);
        try std.testing.expectEqualStrings(
            "<|system|>\nBe brief.</s>\n<|user|>\nHi</s>\n<|assistant|>\n",
            rendered,
        );

        // Null special token is omitted (Undefined, not None): `'...' + eos_token` raises
        // TemplateError just like Jinja2 (`UndefinedError`), rather than concatenating "None".
        var tiny_null = try qt.Template.open(gpa, TINYLLAMA_TEMPLATE, "{\"eos_token\":null}");
        defer tiny_null.deinit();
        try std.testing.expectError(error.TemplateError, tiny_null.renderAlloc(gpa, norm, null));
    }

    // 4. Template.openModelDir & Template.openFile via fsopen.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer gpa.free(dir_path);

        try std.testing.expectError(error.TemplateNotFound, qt.Template.openModelDir(gpa, dir_path, null));

        const cfg_json = try std.json.Stringify.valueAlloc(gpa, .{
            .eos_token = "</s>",
            .chat_template = &.{
                .{ .name = "default", .template = TINYLLAMA_TEMPLATE },
                .{ .name = "alt", .template = TINYLLAMA_TEMPLATE },
            },
        }, .{});
        defer gpa.free(cfg_json);
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = cfg_json });

        const norm = try qt.normalizeChatRequestAlloc(gpa,
            \\{"messages":[{"role":"user","content":"Ping"}]}
        );
        defer gpa.free(norm);

        try tmp.dir.writeFile(io, .{ .sub_path = "blob_tpl.jinja", .data = SMOLLM2_TEMPLATE });
        try tmp.dir.symLink(io, "blob_tpl.jinja", "chat_template.jinja", .{});

        for ([_]?[]const u8{ null, "default" }) |variant| {
            var t_def = try qt.Template.openModelDir(gpa, dir_path, variant);
            defer t_def.deinit();
            const out = try t_def.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, "SmolLM") != null);
        }

        {
            var t_alt = try qt.Template.openModelDir(gpa, dir_path, "alt");
            defer t_alt.deinit();
            const out = try t_alt.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        try std.testing.expectError(error.TemplateNotFound, qt.Template.openModelDir(gpa, dir_path, "nonexistent"));
        try std.testing.expectError(error.InvalidArg, qt.Template.openModelDir(gpa, dir_path, "../escape"));

        try tmp.dir.createDir(io, "additional_chat_templates", .default_dir);
        try tmp.dir.writeFile(io, .{ .sub_path = "additional_chat_templates/alt.jinja", .data = SMOLLM2_TEMPLATE });
        {
            var t_alt_override = try qt.Template.openModelDir(gpa, dir_path, "alt");
            defer t_alt_override.deinit();
            const out = try t_alt_override.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, "SmolLM") != null);
        }

        try tmp.dir.deleteFile(io, "additional_chat_templates/alt.jinja");
        {
            var t_alt_fallback = try qt.Template.openModelDir(gpa, dir_path, "alt");
            defer t_alt_fallback.deinit();
            const out = try t_alt_fallback.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        try tmp.dir.deleteFile(io, "chat_template.jinja");
        for ([_]?[]const u8{ null, "default" }) |variant| {
            var t_def_fallback = try qt.Template.openModelDir(gpa, dir_path, variant);
            defer t_def_fallback.deinit();
            const out = try t_def_fallback.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        try tmp.dir.writeFile(io, .{ .sub_path = "additional_chat_templates/custom.jinja", .data = TINYLLAMA_TEMPLATE });
        {
            var t_custom = try qt.Template.openModelDir(gpa, dir_path, "custom");
            defer t_custom.deinit();
            const out = try t_custom.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        const file_path = try std.fmt.allocPrint(gpa, "{s}/blob_tpl.jinja", .{dir_path});
        defer gpa.free(file_path);
        {
            var t_file = try qt.Template.openFile(gpa, file_path, null);
            defer t_file.deinit();
            const out = try t_file.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, "SmolLM") != null);
        }
    }

    // 5. 4-thread TSan concurrency calling normalizeChatRequestAlloc + Template.renderAlloc.
    {
        var tiny = try qt.Template.open(gpa, TINYLLAMA_TEMPLATE, "{\"eos_token\":\"</s>\"}");
        defer tiny.deinit();

        const Ctx = struct {
            tpl: *const qt.Template,
            gpa: Allocator,
            failed: std.atomic.Value(bool) = .init(false),
        };
        var ctx: Ctx = .{ .tpl = &tiny, .gpa = gpa };

        const worker = struct {
            fn f(c: *Ctx) void {
                for (0..32) |_| {
                    const norm = qt.normalizeChatRequestAlloc(c.gpa,
                        \\{"messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}]}
                    ) catch {
                        c.failed.store(true, .release);
                        return;
                    };
                    defer c.gpa.free(norm);

                    const out = c.tpl.renderAlloc(c.gpa, norm, 1700000000) catch {
                        c.failed.store(true, .release);
                        return;
                    };
                    defer c.gpa.free(out);

                    if (!std.mem.eql(u8, out, "<|user|>\nHi</s>\n<|assistant|>\n")) {
                        c.failed.store(true, .release);
                        return;
                    }
                }
            }
        }.f;

        var threads: [4]std.Thread = undefined;
        for (&threads) |*t| t.* = try std.Thread.spawn(.{}, worker, .{&ctx});
        for (&threads) |*t| t.join();
        try std.testing.expect(!ctx.failed.load(.acquire));
    }
}

fn expectUnsupportedTokenizer(io: std.Io, gpa: Allocator, json_bytes: []const u8) !void {
    if (qt.Tokenizer.openJsonBytes(io, gpa, json_bytes)) |tok_val| {
        var tok = tok_val;
        tok.deinit();
        return error.TestExpectedError;
    } else |err| {
        try std.testing.expectEqual(error.UnsupportedFeature, err);
    }
    const msg = try qt.lastErrorAlloc(gpa);
    defer gpa.free(msg);
    try std.testing.expect(msg.len > 0);
}

test "quicktok: loader refuses unsupported model, normalizer, pre_tokenizer, decoder, and post_processor" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Unsupported normalizer (Lowercase) must fail closed.
    {
        const bad = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"normalizer\": null,", "\"normalizer\": {\"type\": \"Lowercase\"},");
        defer gpa.free(bad);
        try expectUnsupportedTokenizer(io, gpa, bad);
    }

    // 2. Unsupported model types (Unigram, WordPiece) must fail closed.
    {
        const bad_u = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"type\": \"BPE\",", "\"type\": \"Unigram\",");
        defer gpa.free(bad_u);
        try expectUnsupportedTokenizer(io, gpa, bad_u);

        const bad_w = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"type\": \"BPE\",", "\"type\": \"WordPiece\",");
        defer gpa.free(bad_w);
        try expectUnsupportedTokenizer(io, gpa, bad_w);
    }

    // 3. Unsupported model modifiers (dropout, continuing_subword_prefix, end_of_word_suffix).
    {
        const bad_drop = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"dropout\": null,", "\"dropout\": 0.1,");
        defer gpa.free(bad_drop);
        try expectUnsupportedTokenizer(io, gpa, bad_drop);

        const bad_csp = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"continuing_subword_prefix\": null,", "\"continuing_subword_prefix\": \"##\",");
        defer gpa.free(bad_csp);
        try expectUnsupportedTokenizer(io, gpa, bad_csp);

        const bad_eow = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"end_of_word_suffix\": null,", "\"end_of_word_suffix\": \"</w>\",");
        defer gpa.free(bad_eow);
        try expectUnsupportedTokenizer(io, gpa, bad_eow);
    }

    // 4. Unsupported post_processor (RobertaProcessing) must fail closed.
    {
        const bad = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"type\": \"TemplateProcessing\",", "\"type\": \"RobertaProcessing\",");
        defer gpa.free(bad);
        try expectUnsupportedTokenizer(io, gpa, bad);
    }

    // 5. Unknown Split regex containing `\p{L}+` (defeats substring matching) + Split modifiers + 2 Splits.
    {
        const orig_pt =
            \\  "pre_tokenizer": {
            \\    "type": "ByteLevel",
            \\    "add_prefix_space": false,
            \\    "trim_offsets": true,
            \\    "use_regex": true
            \\  },
        ;
        const bad_regex_pt =
            \\  "pre_tokenizer": {
            \\    "type": "Sequence",
            \\    "pretokenizers": [
            \\      { "type": "Split", "pattern": { "Regex": "\\p{L}+" }, "behavior": "Isolated", "invert": false },
            \\      { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
            \\    ]
            \\  },
        ;
        const bad_rx = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, bad_regex_pt);
        defer gpa.free(bad_rx);
        try expectUnsupportedTokenizer(io, gpa, bad_rx);

        const qwen2_pt =
            \\  "pre_tokenizer": {
            \\    "type": "Sequence",
            \\    "pretokenizers": [
            \\      { "type": "Split", "pattern": { "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, "behavior": "Isolated", "invert": false },
            \\      { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
            \\    ]
            \\  },
        ;
        const bad_behavior_pt = try std.mem.replaceOwned(u8, gpa, qwen2_pt, "\"Isolated\"", "\"Removed\"");
        defer gpa.free(bad_behavior_pt);
        const bad_beh = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, bad_behavior_pt);
        defer gpa.free(bad_beh);
        try expectUnsupportedTokenizer(io, gpa, bad_beh);

        const bad_invert_pt = try std.mem.replaceOwned(u8, gpa, qwen2_pt, "\"invert\": false", "\"invert\": true");
        defer gpa.free(bad_invert_pt);
        const bad_inv = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, bad_invert_pt);
        defer gpa.free(bad_inv);
        try expectUnsupportedTokenizer(io, gpa, bad_inv);

        const bad_aps_pt = try std.mem.replaceOwned(u8, gpa, orig_pt, "\"add_prefix_space\": false", "\"add_prefix_space\": true");
        defer gpa.free(bad_aps_pt);
        const bad_aps = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, bad_aps_pt);
        defer gpa.free(bad_aps);
        try expectUnsupportedTokenizer(io, gpa, bad_aps);

        const two_splits_pt =
            \\  "pre_tokenizer": {
            \\    "type": "Sequence",
            \\    "pretokenizers": [
            \\      { "type": "Split", "pattern": { "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, "behavior": "Isolated", "invert": false },
            \\      { "type": "Split", "pattern": { "String": " " }, "behavior": "Isolated", "invert": false },
            \\      { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
            \\    ]
            \\  },
        ;
        const bad_two_splits = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, two_splits_pt);
        defer gpa.free(bad_two_splits);
        try expectUnsupportedTokenizer(io, gpa, bad_two_splits);

        // Positive controls: exact Qwen3-0.6B, Qwen3.5-0.8B, and SmolLM2-135M pre-tokenizer configs open cleanly.
        const qwen2_ok = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, qwen2_pt);
        defer gpa.free(qwen2_ok);
        {
            var tok = try qt.Tokenizer.openJsonBytes(io, gpa, qwen2_ok);
            defer tok.deinit();
        }

        const qwen35_pt =
            \\  "pre_tokenizer": {
            \\    "type": "Sequence",
            \\    "pretokenizers": [
            \\      { "type": "Split", "pattern": { "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" }, "behavior": "Isolated", "invert": false },
            \\      { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false }
            \\    ]
            \\  },
        ;
        const qwen35_ok = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, qwen35_pt);
        defer gpa.free(qwen35_ok);
        {
            var tok = try qt.Tokenizer.openJsonBytes(io, gpa, qwen35_ok);
            defer tok.deinit();
        }

        const smol_pt =
            \\  "pre_tokenizer": {
            \\    "type": "Sequence",
            \\    "pretokenizers": [
            \\      { "type": "Digits", "individual_digits": true },
            \\      { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true }
            \\    ]
            \\  },
        ;
        const smol_ok = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_pt, smol_pt);
        defer gpa.free(smol_ok);
        {
            var tok = try qt.Tokenizer.openJsonBytes(io, gpa, smol_ok);
            defer tok.deinit();
        }
    }

    // 6. Unsupported decoder (`Metaspace`, `null`, missing) & Strip bounds must fail closed.
    {
        const bad_dec = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"decoder\": {\n    \"type\": \"ByteLevel\",", "\"decoder\": {\n    \"type\": \"Metaspace\",");
        defer gpa.free(bad_dec);
        try expectUnsupportedTokenizer(io, gpa, bad_dec);

        const orig_dec =
            \\  "decoder": {
            \\    "type": "ByteLevel",
            \\    "add_prefix_space": true,
            \\    "trim_offsets": true,
            \\    "use_regex": true
            \\  },
        ;
        const null_dec = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_dec, "  \"decoder\": null,");
        defer gpa.free(null_dec);
        try expectUnsupportedTokenizer(io, gpa, null_dec);

        const missing_dec = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_dec, "");
        defer gpa.free(missing_dec);
        try expectUnsupportedTokenizer(io, gpa, missing_dec);

        const bad_strip = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON, "\"stop\": 0", "\"stop\": 1");
        defer gpa.free(bad_strip);
        try expectUnsupportedTokenizer(io, gpa, bad_strip);
    }

    // 7. Unsupported SentencePiece normalizer variants (non-metaspace Prepend, reversed order) & normalized added_token.
    {
        const bad_prep = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON, "\"prepend\": \"▁\"", "\"prepend\": \"!\"");
        defer gpa.free(bad_prep);
        try expectUnsupportedTokenizer(io, gpa, bad_prep);

        const bad_norm_at = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "\"normalized\": false, \"special\": true", "\"normalized\": true, \"special\": true");
        defer gpa.free(bad_norm_at);
        try expectUnsupportedTokenizer(io, gpa, bad_norm_at);
    }

    // 7b. Cross-stage family consistency pins & direct `validateDecoder` `decoder: null` pin.
    {
        const expectUnsupportedWithDiag = struct {
            fn check(io_arg: std.Io, alloc: Allocator, json_bytes: []const u8, expected_substr: []const u8) !void {
                if (qt.Tokenizer.openJsonBytes(io_arg, alloc, json_bytes)) |tok_val| {
                    var tok = tok_val;
                    tok.deinit();
                    return error.TestExpectedError;
                } else |err| {
                    try std.testing.expectEqual(error.UnsupportedFeature, err);
                }
                const msg = try qt.lastErrorAlloc(alloc);
                defer alloc.free(msg);
                try std.testing.expect(std.mem.indexOf(u8, msg, expected_substr) != null);
            }
        }.check;

        // ByteLevel decoder + valid TinyLlama metaspace normalizer -> refused by cross-stage check.
        const tinyllama_norm =
            \\  "normalizer": {
            \\    "type": "Sequence",
            \\    "normalizers": [
            \\      { "type": "Prepend", "prepend": "▁" },
            \\      { "type": "Replace", "pattern": { "String": " " }, "content": "▁" }
            \\    ]
            \\  },
        ;
        const bl_with_sp_norm = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, "  \"normalizer\": null,", tinyllama_norm);
        defer gpa.free(bl_with_sp_norm);
        try expectUnsupportedWithDiag(io, gpa, bl_with_sp_norm, "stage combination for ByteLevel");

        // ByteLevel decoder + no pre_tokenizer -> refused by cross-stage check.
        const orig_bl_pt =
            \\  "pre_tokenizer": {
            \\    "type": "ByteLevel",
            \\    "add_prefix_space": false,
            \\    "trim_offsets": true,
            \\    "use_regex": true
            \\  },
        ;
        const bl_no_pt = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_BPE_SPECIAL_JSON, orig_bl_pt, "  \"pre_tokenizer\": null,");
        defer gpa.free(bl_no_pt);
        try expectUnsupportedWithDiag(io, gpa, bl_no_pt, "stage combination for ByteLevel");

        // SentencePiece decoder + ByteLevel pre_tokenizer -> refused by cross-stage check.
        const sp_with_bl_pt = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON, "  \"pre_tokenizer\": null,", orig_bl_pt);
        defer gpa.free(sp_with_bl_pt);
        try expectUnsupportedWithDiag(io, gpa, sp_with_bl_pt, "stage combination for SentencePiece");

        // SentencePiece decoder + NFC normalizer (no metaspace) -> refused by cross-stage check.
        const sp_with_nfc = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON, tinyllama_norm, "  \"normalizer\": { \"type\": \"NFC\" },");
        defer gpa.free(sp_with_nfc);
        try expectUnsupportedWithDiag(io, gpa, sp_with_nfc, "stage combination for SentencePiece");

        // `decoder: null` with valid TinyLlama normalizer and `pre_tokenizer: null` -> refused directly by validateDecoder.
        const orig_sp_dec =
            \\  "decoder": {
            \\    "type": "Sequence",
            \\    "decoders": [
            \\      { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
            \\      { "type": "ByteFallback" },
            \\      { "type": "Fuse" },
            \\      { "type": "Strip", "content": " ", "start": 1, "stop": 0 }
            \\    ]
            \\  },
        ;
        const sp_null_dec = try std.mem.replaceOwned(u8, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON, orig_sp_dec, "  \"decoder\": null,");
        defer gpa.free(sp_null_dec);
        try expectUnsupportedWithDiag(io, gpa, sp_null_dec, "unsupported tokenizer decoder");
    }

    // 8. Positive unit pins: TemplateProcessing EOS append and >16-token DecodeStream window slide.
    {
        const eos_json = try std.mem.replaceOwned(
            u8,
            gpa,
            SYNTHETIC_BPE_SPECIAL_JSON,
            \\    "single": [
            \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
            \\      { "Sequence": { "id": "A", "type_id": 0 } }
            \\    ],
        ,
            \\    "single": [
            \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
            \\      { "Sequence": { "id": "A", "type_id": 0 } },
            \\      { "SpecialToken": { "id": "<|end|>", "type_id": 0 } }
            \\    ],
            ,
        );
        defer gpa.free(eos_json);
        const eos_json2 = try std.mem.replaceOwned(
            u8,
            gpa,
            eos_json,
            \\      "<bos>": { "id": "<bos>", "ids": [1], "tokens": ["<bos>"] }
        ,
            \\      "<bos>": { "id": "<bos>", "ids": [1], "tokens": ["<bos>"] },
            \\      "<|end|>": { "id": "<|end|>", "ids": [2], "tokens": ["<|end|>"] }
            ,
        );
        defer gpa.free(eos_json2);
        var tok = try qt.Tokenizer.openJsonBytes(io, gpa, eos_json2);
        defer tok.deinit();
        const ids = try tok.encodeAlloc(gpa, "Hello", .{
            .add_special_tokens = true,
            .encode_special_tokens = false,
        });
        defer gpa.free(ids);
        try std.testing.expectEqualSlices(u32, &.{ 1, 21, 2 }, ids);
    }
    {
        var tok = try qt.Tokenizer.openJsonBytes(io, gpa, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON);
        defer tok.deinit();
        var stream = try tok.newDecodeStream(true);
        defer stream.deinit();
        try std.testing.expect((try stream.step(1)) == null);
        try std.testing.expectEqualStrings("Hello", (try stream.step(15)) orelse return error.TestUnexpectedResult);
        for (0..22) |_| {
            try std.testing.expectEqualStrings(" world", (try stream.step(20)) orelse return error.TestUnexpectedResult);
        }
    }
}

test "quicktok: DecodeStream returns DecodeFailed on prefix mismatch (InvalidPrefix)" {
    const gpa = std.testing.allocator;

    const MismatchTok = struct {
        pub fn decodeAlloc(_: *const @This(), allocator: Allocator, ids: []const u32, _: bool) (qt.Error || Allocator.Error)![]u8 {
            if (ids.len == 0) return allocator.dupe(u8, "");
            if (ids.len == 1 and ids[0] == 1) return allocator.dupe(u8, "hello");
            if (ids.len == 2 and ids[0] == 1 and ids[1] == 2) return allocator.dupe(u8, "world!");
            return allocator.dupe(u8, "world!!");
        }
    };
    const tok: MismatchTok = .{};
    var stream = qt.DecodeStreamImpl(MismatchTok, qt.Error).init(gpa, &tok, true);
    defer stream.deinit();

    const first = (try stream.step(1)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("hello", first);
    try std.testing.expectError(error.DecodeFailed, stream.step(2));
    const msg = try qt.lastErrorAlloc(gpa);
    defer gpa.free(msg);
    try std.testing.expect(std.mem.indexOf(u8, msg, "InvalidPrefix") != null);

    // Positive control: incomplete UTF-8 ending in U+FFFD still buffers (`null`) until completed.
    const BufferingTok = struct {
        pub fn decodeAlloc(_: *const @This(), allocator: Allocator, ids: []const u32, _: bool) (qt.Error || Allocator.Error)![]u8 {
            if (ids.len == 0) return allocator.dupe(u8, "");
            if (ids.len == 1) return allocator.dupe(u8, "a");
            if (ids.len == 2) return allocator.dupe(u8, "a\u{FFFD}");
            return allocator.dupe(u8, "a😀");
        }
    };
    const btok: BufferingTok = .{};
    var bstream = qt.DecodeStreamImpl(BufferingTok, qt.Error).init(gpa, &btok, true);
    defer bstream.deinit();

    try std.testing.expectEqualStrings("a", (try bstream.step(1)) orelse return error.TestUnexpectedResult);
    try std.testing.expect((try bstream.step(2)) == null);
    try std.testing.expectEqualStrings("😀", (try bstream.step(3)) orelse return error.TestUnexpectedResult);
}
