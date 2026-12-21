// SPDX-License-Identifier: Apache-2.0

//! Real `libquicktok` C-ABI dylib integration tests (run via `quicktok-dylib-test` and
//! `quicktok-dylib-tsan-test`, which require `-Dquicktok-lib=<path>`).

const std = @import("std");
const qt = @import("quicktok");
const test_opts = @import("quicktok_dylib_opts");

const Allocator = std.mem.Allocator;

/// Synthetic BPE + ByteLevel + TemplateProcessing (BOS) + AddedToken(special=true)
/// that intentionally configures truncation (max_length=2) and Fixed padding (16) so tests
/// prove `qt_tok_open_json` calls `with_truncation(None)` and `with_padding(None)` at load.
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

test "quicktok dylib: real libquicktok encode modes (D5/D6), no_truncation/no_padding, UTF-8 check, fsopen, DecodeStream (P6), Zig-side TSAN concurrency" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var lib = try qt.Library.open(test_opts.quicktok_lib_path);
    defer lib.close();
    try std.testing.expectEqualStrings(qt.PINNED_TOKENIZERS_CRATE, lib.tokenizers_version);
    try std.testing.expectEqualStrings(qt.PINNED_MINIJINJA_CRATE, lib.minijinja_version);
    try std.testing.expectEqualStrings(qt.PINNED_REGEX_BACKEND, lib.regex_backend);

    // 1. Empty & malformed tokenizer.json fail closed and update thread-local last_error.
    try std.testing.expectError(error.LoadFailed, qt.Tokenizer.openJsonBytes(&lib, "{not valid json"));
    const bad_diag = try lib.lastErrorAlloc(gpa);
    defer gpa.free(bad_diag);
    try std.testing.expect(bad_diag.len > 0);

    try std.testing.expectError(error.InvalidArg, qt.Tokenizer.openJsonBytes(&lib, ""));
    const empty_diag = try lib.lastErrorAlloc(gpa);
    defer gpa.free(empty_diag);
    try std.testing.expect(std.mem.indexOf(u8, empty_diag, "empty") != null);

    // 2. BPE + special tokens + truncation/padding disabled at load + D5/D6 both modes.
    {
        var tok = try qt.Tokenizer.openJsonBytes(&lib, SYNTHETIC_BPE_SPECIAL_JSON);
        defer tok.deinit();
        try std.testing.expectEqual(@as(u32, 22), tok.vocabSize(true));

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
        const utf8_diag = try lib.lastErrorAlloc(gpa);
        defer gpa.free(utf8_diag);
        try std.testing.expect(utf8_diag.len > 0);

        const t2 = (try tok.idToTokenAlloc(gpa, 2)) orelse return error.TestUnexpectedResult;
        defer gpa.free(t2);
        try std.testing.expectEqualStrings("<|end|>", t2);
        try std.testing.expect((try tok.idToTokenAlloc(gpa, 999_999)) == null);
    }

    // 3. Stateful DecodeStream (Metaspace + ByteFallback + Fuse + Strip).
    {
        var tok = try qt.Tokenizer.openJsonBytes(&lib, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON);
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
        tok.deinit();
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

        try std.testing.expectError(error.NotFound, qt.Tokenizer.openModelDir(gpa, &lib, dir_path));

        try tmp.dir.writeFile(io, .{ .sub_path = "blob_tok.json", .data = SYNTHETIC_BPE_SPECIAL_JSON });
        try tmp.dir.symLink(io, "blob_tok.json", "tokenizer.json", .{});
        var sym_tok = try qt.Tokenizer.openModelDir(gpa, &lib, dir_path);
        sym_tok.deinit();
        try tmp.dir.deleteFile(io, "tokenizer.json");

        try tmp.dir.symLink(io, "missing_blob.json", "tokenizer.json", .{});
        try std.testing.expectError(error.NotFound, qt.Tokenizer.openModelDir(gpa, &lib, dir_path));
        try tmp.dir.deleteFile(io, "tokenizer.json");

        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = SYNTHETIC_METASPACE_BYTEFALLBACK_JSON });
        var reg_tok = try qt.Tokenizer.openModelDir(gpa, &lib, dir_path);
        defer reg_tok.deinit();
        try std.testing.expectEqual(@as(u32, 25), reg_tok.vocabSize(true));
    }

    // 5. Concurrent multi-thread encode (both modes) + independent DecodeStream instances.
    // Note: TSAN instruments the Zig wrapper side; Rust-side lock-free safety rests on the
    // compile-time `QtTokenizer: Send + Sync` assertion in `packages/quicktok/rust/src/lib.rs`.
    {
        var tok = try qt.Tokenizer.openJsonBytes(&lib, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON);
        defer tok.deinit();

        const WorkerCtx = struct {
            tok: *const qt.Tokenizer,
            gpa: Allocator,
            failed: std.atomic.Value(bool) = .init(false),
        };
        var ctx: WorkerCtx = .{ .tok = &tok, .gpa = gpa };

        const runWorker = struct {
            fn f(c: *WorkerCtx, idx: usize) void {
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

test "quicktok dylib: D10 single-owner normalizer, D4 SHA-256 allowlist, {% generation %} refusal, fsopen discovery, and concurrent template render" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var lib = try qt.Library.open(test_opts.quicktok_lib_path);
    defer lib.close();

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
        const norm = try lib.normalizeChatRequestAlloc(gpa, raw_req);
        defer gpa.free(norm);

        // Non-template fields stripped.
        try std.testing.expect(std.mem.indexOf(u8, norm, "\"temperature\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, norm, "\"stream\"") == null);
        // Text parts flattened.
        try std.testing.expect(std.mem.indexOf(u8, norm, "\"content\":\"Hi there\"") != null);
        // content:null preserved.
        try std.testing.expect(std.mem.indexOf(u8, norm, "\"content\":null") != null);
        // tool_calls[].function.arguments parsed into object preserving key order ("z" before "a").
        const z_pos = std.mem.indexOf(u8, norm, "\"z\":1") orelse return error.TestUnexpectedResult;
        const a_pos = std.mem.indexOf(u8, norm, "\"a\":2") orelse return error.TestUnexpectedResult;
        try std.testing.expect(z_pos < a_pos);

        // Multimodal content part rejected with UnsupportedContentPart.
        try std.testing.expectError(
            error.UnsupportedContentPart,
            lib.normalizeChatRequestAlloc(
                gpa,
                \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/x.png"}}]}]}
            ),
        );
        // continue_final_message: true rejected (both top-level and chat_template_kwargs).
        try std.testing.expectError(
            error.UnsupportedFeature,
            lib.normalizeChatRequestAlloc(
                gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"continue_final_message":true}
            ),
        );
        try std.testing.expectError(
            error.UnsupportedFeature,
            lib.normalizeChatRequestAlloc(
                gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"continue_final_message":true}}
            ),
        );
        // documents rejected.
        try std.testing.expectError(
            error.UnsupportedFeature,
            lib.normalizeChatRequestAlloc(
                gpa,
                \\{"messages":[{"role":"user","content":"hi"}],"documents":[{"title":"a"}]}
            ),
        );
        // Malformed tool_calls arguments JSON rejected.
        try std.testing.expectError(
            error.InvalidArg,
            lib.normalizeChatRequestAlloc(
                gpa,
                \\{"messages":[{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"f","arguments":"{bad"}}]}]}
            ),
        );
    }

    // 2. D4 allowlist enforcement & {% generation %} refusal.
    {
        var hex: [64]u8 = undefined;
        try std.testing.expect(!lib.isTemplateAllowlisted("{{ messages[0].content }}", &hex));
        try std.testing.expectError(error.TemplateNotAllowlisted, qt.Template.open(&lib, "{{ messages[0].content }}", null));
        try std.testing.expectError(
            error.TemplateUnsupported,
            qt.Template.open(&lib, "{% generation %}{{ messages[0].content }}{% endgeneration %}", null),
        );

        try std.testing.expect(lib.isTemplateAllowlisted(SMOLLM2_TEMPLATE, &hex));
        try std.testing.expectEqualStrings(SMOLLM2_SHA256, &hex);
        try std.testing.expect(lib.isTemplateAllowlisted(TINYLLAMA_TEMPLATE, &hex));
        try std.testing.expectEqualStrings(TINYLLAMA_SHA256, &hex);

        const compiled_shas = try lib.allowlistShasAlloc(gpa);
        defer gpa.free(compiled_shas);
        var saw_smol = false;
        var saw_tiny = false;
        for (compiled_shas) |entry| {
            if (std.mem.eql(u8, &entry, SMOLLM2_SHA256)) saw_smol = true;
            if (std.mem.eql(u8, &entry, TINYLLAMA_SHA256)) saw_tiny = true;
        }
        try std.testing.expect(saw_smol and saw_tiny);
    }

    // 3. Direct rendering of SmolLM2 and TinyLlama (with eos_token global) +
    //    mandatory D10 enforcement inside renderAlloc (cannot be bypassed by passing raw JSON) +
    //    null special token omitted (Undefined -> "", never "None").
    {
        var smol = try qt.Template.open(&lib, SMOLLM2_TEMPLATE, null);
        defer smol.deinit();

        const norm = try lib.normalizeChatRequestAlloc(
            gpa,
            \\{"messages":[{"role":"user","content":"Hello!"}]}
        );
        defer gpa.free(norm);

        const rendered = try smol.renderAlloc(gpa, norm, 1700000000);
        defer gpa.free(rendered);
        try std.testing.expectEqualStrings(
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n",
            rendered,
        );

        // Passing raw un-normalized JSON straight to renderAlloc still enforces D10 refusals & schema errors:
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
        var tiny = try qt.Template.open(&lib, TINYLLAMA_TEMPLATE, "{\"eos_token\":{\"content\":\"</s>\"}}");
        defer tiny.deinit();

        const norm = try lib.normalizeChatRequestAlloc(
            gpa,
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
        var tiny_null = try qt.Template.open(&lib, TINYLLAMA_TEMPLATE, "{\"eos_token\":null}");
        defer tiny_null.deinit();
        try std.testing.expectError(error.TemplateError, tiny_null.renderAlloc(gpa, norm, null));
    }

    // 4. Template.openModelDir & Template.openFile via fsopen:
    //    - chat_template.jinja differs from tokenizer_config.json "default" and wins for null/"default"
    //    - removing chat_template.jinja falls back to tokenizer_config.json "default"
    //    - chat_template.jinja NEVER hijacks named variants (e.g. "alt")
    //    - additional_chat_templates/<variant>.jinja differs from tokenizer_config.json "<variant>"
    //      and wins while present, falling back to tokenizer_config.json once removed
    //    - fail closed on missing or unsafe named variants
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer gpa.free(dir_path);

        try std.testing.expectError(error.TemplateNotFound, qt.Template.openModelDir(gpa, &lib, dir_path, null));

        // Write tokenizer_config.json where BOTH `default` and `alt` are TinyLlama,
        // intentionally distinct from the SmolLM2 `.jinja` override files below.
        const cfg_json = try std.json.Stringify.valueAlloc(gpa, .{
            .eos_token = "</s>",
            .chat_template = &.{
                .{ .name = "default", .template = TINYLLAMA_TEMPLATE },
                .{ .name = "alt", .template = TINYLLAMA_TEMPLATE },
            },
        }, .{});
        defer gpa.free(cfg_json);
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = cfg_json });

        const norm = try lib.normalizeChatRequestAlloc(
            gpa,
            \\{"messages":[{"role":"user","content":"Ping"}]}
        );
        defer gpa.free(norm);

        // chat_template.jinja symlink (SmolLM2) present alongside tokenizer_config.json (default=TinyLlama):
        try tmp.dir.writeFile(io, .{ .sub_path = "blob_tpl.jinja", .data = SMOLLM2_TEMPLATE });
        try tmp.dir.symLink(io, "blob_tpl.jinja", "chat_template.jinja", .{});

        // Default (null and explicit "default") MUST select chat_template.jinja (SmolLM2), NOT tokenizer_config.json (TinyLlama).
        for ([_]?[]const u8{ null, "default" }) |variant| {
            var t_def = try qt.Template.openModelDir(gpa, &lib, dir_path, variant);
            defer t_def.deinit();
            const out = try t_def.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, "SmolLM") != null);
        }

        // Named variant "alt" MUST select TinyLlama from tokenizer_config.json (NEVER chat_template.jinja!).
        {
            var t_alt = try qt.Template.openModelDir(gpa, &lib, dir_path, "alt");
            defer t_alt.deinit();
            const out = try t_alt.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        // Missing named variant MUST fail closed with TemplateNotFound (even when chat_template.jinja exists!).
        try std.testing.expectError(error.TemplateNotFound, qt.Template.openModelDir(gpa, &lib, dir_path, "nonexistent"));
        // Path-traversal variant name rejected.
        try std.testing.expectError(error.InvalidArg, qt.Template.openModelDir(gpa, &lib, dir_path, "../escape"));

        // additional_chat_templates/alt.jinja (SmolLM2) MUST override tokenizer_config.json's "alt" (TinyLlama).
        try tmp.dir.createDir(io, "additional_chat_templates", .default_dir);
        try tmp.dir.writeFile(io, .{ .sub_path = "additional_chat_templates/alt.jinja", .data = SMOLLM2_TEMPLATE });
        {
            var t_alt_override = try qt.Template.openModelDir(gpa, &lib, dir_path, "alt");
            defer t_alt_override.deinit();
            const out = try t_alt_override.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, "SmolLM") != null);
        }

        // Removing additional_chat_templates/alt.jinja falls back to tokenizer_config.json's "alt" (TinyLlama).
        try tmp.dir.deleteFile(io, "additional_chat_templates/alt.jinja");
        {
            var t_alt_fallback = try qt.Template.openModelDir(gpa, &lib, dir_path, "alt");
            defer t_alt_fallback.deinit();
            const out = try t_alt_fallback.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        // Removing chat_template.jinja falls back to tokenizer_config.json's "default" (TinyLlama).
        try tmp.dir.deleteFile(io, "chat_template.jinja");
        for ([_]?[]const u8{ null, "default" }) |variant| {
            var t_def_fallback = try qt.Template.openModelDir(gpa, &lib, dir_path, variant);
            defer t_def_fallback.deinit();
            const out = try t_def_fallback.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        // additional_chat_templates/<name>.jinja also works when not listed in tokenizer_config.json.
        try tmp.dir.writeFile(io, .{ .sub_path = "additional_chat_templates/custom.jinja", .data = TINYLLAMA_TEMPLATE });
        {
            var t_custom = try qt.Template.openModelDir(gpa, &lib, dir_path, "custom");
            defer t_custom.deinit();
            const out = try t_custom.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expectEqualStrings("<|user|>\nPing</s>\n<|assistant|>\n", out);
        }

        // Template.openFile (--chat-template path).
        const file_path = try std.fmt.allocPrint(gpa, "{s}/blob_tpl.jinja", .{dir_path});
        defer gpa.free(file_path);
        {
            var t_file = try qt.Template.openFile(gpa, &lib, file_path, null);
            defer t_file.deinit();
            const out = try t_file.renderAlloc(gpa, norm, null);
            defer gpa.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, "SmolLM") != null);
        }
    }

    // 5. 4-thread Zig-side TSAN concurrency calling normalizeChatRequestAlloc + Template.renderAlloc.
    {
        var tiny = try qt.Template.open(&lib, TINYLLAMA_TEMPLATE, "{\"eos_token\":\"</s>\"}");
        defer tiny.deinit();

        const Ctx = struct {
            lib: *const qt.Library,
            tpl: *const qt.Template,
            gpa: Allocator,
            failed: std.atomic.Value(bool) = .init(false),
        };
        var ctx: Ctx = .{ .lib = &lib, .tpl = &tiny, .gpa = gpa };

        const worker = struct {
            fn f(c: *Ctx) void {
                for (0..32) |_| {
                    const norm = c.lib.normalizeChatRequestAlloc(
                        c.gpa,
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
