// SPDX-License-Identifier: Apache-2.0

//! Real-model native Zig golden replay suite for pure-Zig `packages/quicktok`.
//!
//! Consumes `golden_manifest.json` produced by `scripts/quicktok/gen_golden.py --export-zig-dir`
//! and replays the 4 pinned Apache-2.0 HuggingFace CI golden models natively across:
//! - 4-mode `EncodeOptions` goldens
//! - Full 1,112,064 Unicode scalar sweep (543 chunk SHA-256 digests)
//! - Stateful `DecodeStream` step-by-step goldens
//! - D10 request-layer refusal goldens
//! - 22/22 chat template normalize -> render -> end-to-end encode goldens
//!
//! Run via `zig build quicktok-golden-test -Dquicktok-golden-manifest=<path>`.

const std = @import("std");
const fsopen = @import("fsopen");
const quickformats = @import("quickformats");
const qt = @import("quicktok");
const opts = @import("quicktok_golden_opts");

const UNICODE_CHUNK_SIZE: usize = 2048;

const EncodeCase = struct {
    text: []const u8,
    add_special_tokens: bool,
    encode_special_tokens: bool,
    ids: []const u32,
};

const DecodeStreamCase = struct {
    skip_special_tokens: bool,
    ids: []const u32,
    deltas: []const []const u8,
};

const ChatCase = struct {
    name: []const u8,
    raw_request: []const u8,
    expect_error: bool,
    rendered: ?[]const u8 = null,
    token_ids: ?[]const u32 = null,
};

const RefusalCase = struct {
    name: []const u8,
    raw_request: []const u8,
    expected_error: []const u8,
};

const ModelManifest = struct {
    name: []const u8,
    model_dir: []const u8,
    gguf_model_dir: ?[]const u8 = null,
    sha256: []const u8,
    now_unix: i64,
    encode_cases: []const EncodeCase,
    decode_stream_cases: []const DecodeStreamCase,
    chat_cases: []const ChatCase,
    unicode_chunk_sha256s: []const []const u8,
};

/// A pack with `tiktoken.model` and without a chat template (#2079).
const TiktokenManifest = struct {
    name: []const u8,
    model_dir: []const u8,
    encode_cases: []const EncodeCase,
    decode_stream_cases: []const DecodeStreamCase,
    unicode_chunk_sha256s: []const []const u8,
};

const GoldenManifest = struct {
    models: []const ModelManifest,
    tiktoken_model: TiktokenManifest,
    refusal_cases: []const RefusalCase,
};

fn buildUnicodeChunkText(allocator: std.mem.Allocator, chunk_idx: usize) !?[]u8 {
    // All Unicode scalar values: 0x0000..0xD7FF (55,296) + 0xE000..0x10FFFF (1,056,768) = 1,112,064.
    const low_count: usize = 0xD800;
    const total: usize = 0xD800 + (0x110000 - 0xE000);
    const start = chunk_idx * UNICODE_CHUNK_SIZE;
    if (start >= total) return null;
    const end = @min(start + UNICODE_CHUNK_SIZE, total);

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.ensureTotalCapacity(allocator, (end - start) * 4);
    var utf8: [4]u8 = undefined;
    for (start..end) |idx| {
        const cp: u21 = @intCast(if (idx < low_count) idx else idx + 0x800);
        const n = std.unicode.utf8Encode(cp, &utf8) catch unreachable;
        buf.appendSliceAssumeCapacity(utf8[0..n]);
    }
    return try buf.toOwnedSlice(allocator);
}

fn hashU32SliceLeHex(ids: []const u32) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var le: [4]u8 = undefined;
    for (ids) |id| {
        std.mem.writeInt(u32, &le, id, .little);
        hasher.update(&le);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn resolveModelDirAlloc(allocator: std.mem.Allocator, manifest_path: []const u8, model_dir: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(model_dir)) return allocator.dupe(u8, model_dir);
    const base = std.fs.path.dirname(manifest_path) orelse ".";
    return std.fs.path.join(allocator, &.{ base, model_dir });
}

fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

test "quicktok golden: full Unicode sweep, D10 refusals, and real HF model replay" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const raw_manifest = try fsopen.readAlloc(gpa, fsopen.CWD, opts.golden_manifest_path, .{
        .source = .typed,
        .max_bytes = 64 * 1024 * 1024,
    });
    defer gpa.free(raw_manifest);

    const parsed = try std.json.parseFromSlice(GoldenManifest, gpa, raw_manifest, .{
        .ignore_unknown_fields = false,
    });
    defer parsed.deinit();

    // Verify all 4 CI golden models are present in golden_manifest.json.
    try std.testing.expect(parsed.value.models.len >= 4);

    // 0. Replay D10 request-layer refusal cases.
    try std.testing.expect(parsed.value.refusal_cases.len > 0);
    for (parsed.value.refusal_cases) |rc| {
        if (qt.normalizeChatRequestAlloc(gpa, rc.raw_request)) |norm| {
            gpa.free(norm);
            return error.TestUnexpectedResult;
        } else |err| {
            try std.testing.expectEqualStrings(rc.expected_error, @errorName(err));
        }
    }

    var byte_level: usize = 0;
    for (parsed.value.models) |m| {
        try std.testing.expect(isHex64(m.sha256));
        try std.testing.expect(m.encode_cases.len > 0);
        try std.testing.expect(m.decode_stream_cases.len > 0);
        try std.testing.expect(m.chat_cases.len > 0);
        try std.testing.expectEqual(@as(usize, 543), m.unicode_chunk_sha256s.len);

        const resolved_dir = try resolveModelDirAlloc(gpa, opts.golden_manifest_path, m.model_dir);
        defer gpa.free(resolved_dir);
        try verifyModelDir(io, gpa, m, resolved_dir);
        {
            const path = try std.fs.path.join(gpa, &.{ resolved_dir, "tokenizer.json" });
            defer gpa.free(path);
            const text = try fsopen.readAlloc(gpa, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 64 * 1024 * 1024 });
            defer gpa.free(text);
            var tok = try qt.Tokenizer.openModelDir(io, gpa, resolved_dir);
            defer tok.deinit();
            byte_level += @intFromBool(try sameTokenTexts(gpa, &tok, text));
        }

        // Replay the matching `--vocab-only` GGUF-only directory natively across all targets (#1718).
        const gguf_rel = m.gguf_model_dir orelse return error.TestUnexpectedResult;
        const resolved_gguf_dir = try resolveModelDirAlloc(gpa, opts.golden_manifest_path, gguf_rel);
        defer gpa.free(resolved_gguf_dir);
        try verifyModelDir(io, gpa, m, resolved_gguf_dir);
    }

    const tm = parsed.value.tiktoken_model;
    errdefer std.debug.print("{s}\n", .{tm.name});
    try std.testing.expect(tm.encode_cases.len > 0 and tm.decode_stream_cases.len > 0);
    try std.testing.expectEqual(@as(usize, 543), tm.unicode_chunk_sha256s.len);
    const tiktoken_dir = try resolveModelDirAlloc(gpa, opts.golden_manifest_path, tm.model_dir);
    defer gpa.free(tiktoken_dir);
    var tiktoken_tok = try qt.Tokenizer.openModelDir(io, gpa, tiktoken_dir);
    defer tiktoken_tok.deinit();
    try verifyTokenizer(gpa, &tiktoken_tok, tm);

    const ranks_path = try std.fs.path.join(gpa, &.{ tiktoken_dir, "tiktoken.model" });
    defer gpa.free(ranks_path);
    const ranks = try fsopen.readAlloc(gpa, fsopen.CWD, ranks_path, .{ .source = .typed, .max_bytes = 64 * 1024 * 1024 });
    defer gpa.free(ranks);
    const config_path = try std.fs.path.join(gpa, &.{ tiktoken_dir, "tokenizer_config.json" });
    defer gpa.free(config_path);
    const config_text = try fsopen.readAlloc(gpa, fsopen.CWD, config_path, .{ .source = .typed, .max_bytes = 1024 * 1024 });
    defer gpa.free(config_text);
    const config = try std.json.parseFromSlice(std.json.Value, gpa, config_text, .{});
    defer config.deinit();
    var diag: quickformats.tiktoken.Diag = .{};
    const text = try quickformats.tiktoken.tokenizerJsonAlloc(gpa, ranks, config.value.object, &diag);
    defer gpa.free(text);
    try std.testing.expect(try sameTokenTexts(gpa, &tiktoken_tok, text));
    // Qwen3, Qwen3.5 and SmolLM2. TinyLlama is SentencePiece.
    try std.testing.expect(byte_level >= 3);
}

/// Model engines read the texts of the tokens with quickformats, because they cannot have quicktok (#2414). Both must give
/// the same bytes for every id. False: the tokenizer is not ByteLevel, and quickformats says so.
fn sameTokenTexts(gpa: std.mem.Allocator, tok: *const qt.Tokenizer, text: []const u8) !bool {
    const added = try tok.addedTokensAlloc(gpa);
    defer gpa.free(added);
    var rows: usize = tok.vocabSize(true) + 100;
    for (added) |t| rows = @max(rows, t.id + 1);

    const texts = quickformats.tokenizer_json.tokenTextsAlloc(gpa, text, rows) catch |err| {
        try std.testing.expectEqual(error.UnsupportedTokenizer, err);
        try std.testing.expect(tok.meta.decoder_kind != .byte_level);
        return false;
    };
    defer texts.deinit(gpa);
    var with_text: usize = 0;
    for (texts.by_id, 0..) |got, id| {
        errdefer std.debug.print("token {d}\n", .{id});
        const want = try tok.decodeTokenRawBytesAlloc(gpa, @intCast(id));
        defer if (want) |w| gpa.free(w);
        const is_added = for (added) |t| {
            if (t.id == id) break true;
        } else false;
        if (is_added or want == null) {
            try std.testing.expectEqual(@as(?[]const u8, null), got);
        } else {
            try std.testing.expectEqualStrings(want.?, got.?);
            with_text += 1;
        }
    }
    try std.testing.expect(with_text > 10_000);
    return true;
}

/// `m` is a `ModelManifest` or a `TiktokenManifest`.
fn verifyTokenizer(gpa: std.mem.Allocator, tok: *const qt.Tokenizer, m: anytype) !void {
    // 1. Replay all 4-mode encode goldens.
    for (m.encode_cases) |ec| {
        const got_ids = try tok.encodeAlloc(gpa, ec.text, .{
            .add_special_tokens = ec.add_special_tokens,
            .encode_special_tokens = ec.encode_special_tokens,
        });
        defer gpa.free(got_ids);
        try std.testing.expectEqualSlices(u32, ec.ids, got_ids);
    }

    // 2. Replay full 1,112,064 Unicode scalar sweep natively (543 chunks x 2048).
    for (m.unicode_chunk_sha256s, 0..) |expected_hex, chunk_idx| {
        const chunk = (try buildUnicodeChunkText(gpa, chunk_idx)) orelse return error.TestUnexpectedResult;
        defer gpa.free(chunk);
        const got_ids = try tok.encodeAlloc(gpa, chunk, .{
            .add_special_tokens = false,
            .encode_special_tokens = false,
        });
        defer gpa.free(got_ids);
        const got_hex = hashU32SliceLeHex(got_ids);
        try std.testing.expectEqualStrings(expected_hex, &got_hex);
    }

    // 3. Replay all DecodeStream step-by-step goldens.
    for (m.decode_stream_cases) |dc| {
        try std.testing.expectEqual(dc.ids.len, dc.deltas.len);
        var stream = try tok.newDecodeStream(dc.skip_special_tokens);
        defer stream.deinit();
        for (dc.ids, dc.deltas) |tid, expected_delta| {
            const got_opt = try stream.step(tid);
            const got = got_opt orelse "";
            try std.testing.expectEqualStrings(expected_delta, got);
        }
    }
}

fn verifyModelDir(io: std.Io, gpa: std.mem.Allocator, m: ModelManifest, resolved_dir: []const u8) !void {
    {
        var tok = try qt.Tokenizer.openModelDir(io, gpa, resolved_dir);
        defer tok.deinit();

        var tpl = try qt.Template.openModelDir(gpa, resolved_dir, null);
        defer tpl.deinit();

        try verifyTokenizer(gpa, &tok, m);

        // 4. Replay all chat template cases (D10 normalize -> renderSpansAlloc -> encodeSpansAlloc)
        //    proving token-for-token parity with HF goldens across every real golden model (#1617).
        for (m.chat_cases) |cc| {
            const norm = try qt.normalizeChatRequestAlloc(gpa, cc.raw_request);
            defer gpa.free(norm);

            if (cc.expect_error) {
                try std.testing.expectError(error.TemplateError, tpl.renderSpansAlloc(gpa, norm, m.now_unix));
            } else {
                var spans = try tpl.renderSpansAlloc(gpa, norm, m.now_unix);
                defer spans.deinit(gpa);
                const expected_rendered = cc.rendered orelse return error.TestUnexpectedResult;
                try std.testing.expectEqualStrings(expected_rendered, spans.bytes);

                const expected_ids = cc.token_ids orelse return error.TestUnexpectedResult;
                // Flat encodeAlloc matches HF tokenizer.encode bit-for-bit on every case.
                const flat_ids = try tok.encodeAlloc(gpa, spans.bytes, .{
                    .add_special_tokens = false,
                    .encode_special_tokens = false,
                });
                defer gpa.free(flat_ids);
                try std.testing.expectEqualSlices(u32, expected_ids, flat_ids);

                // Origin-aware encodeSpansAlloc matches HF bit-for-bit on every clean chat case.
                // Explicit expected-deviation table (no general tolerance; fails if any deviation
                // disappears or changes):
                const ExpectedDeviation = struct {
                    model_name: []const u8,
                    case_name: []const u8,
                    reason: []const u8,
                    expected_ids: []const u32,
                };
                const expected_deviations = [_]ExpectedDeviation{
                    .{
                        .model_name = "qwen3-0.6b",
                        .case_name = "user_tool_response_wrapped",
                        .reason = "user message carries literal <tool_response>\\nres\\n</tool_response>; .input origin blocks non-whitespace special:false added tokens 151665/151666 (#1617)",
                        .expected_ids = &.{
                            151644, 872, 198,    26172, 151645, 198,    151644, 77091,  198,   48853,
                            151645, 198, 151644, 872,   198,    27,     14172,  9655,   397,   416,
                            198,    522, 14172,  9655,  29,     151645, 198,    151644, 77091, 198,
                            151667, 271, 151668, 271,   19357,  151645, 198,
                        },
                    },
                    .{
                        .model_name = "qwen3.5-0.8b",
                        .case_name = "user_tool_response_wrapped",
                        .reason = "user message carries literal <tool_response>\\nres\\n</tool_response>; .input origin blocks non-whitespace special:false added tokens 248066/248067 (#1617)",
                        .expected_ids = &.{
                            248045, 846,    198,    25337, 248046, 198,    248045, 74455,  198,  248068,
                            271,    248069, 271,    47218, 248046, 198,    248045, 846,    198,  27,
                            13766,  9367,   29,     198,   408,    198,    510,    13766,  9367, 29,
                            248046, 198,    248045, 74455, 198,    248068, 271,    248069, 271,  18770,
                            248046, 198,
                        },
                    },
                };

                const e2e_ids = try tok.encodeSpansAlloc(gpa, &spans, .{
                    .add_special_tokens = false,
                    .encode_special_tokens = false,
                });
                defer gpa.free(e2e_ids);

                var matched_dev: ?ExpectedDeviation = null;
                for (expected_deviations) |dev| {
                    if (std.mem.eql(u8, dev.model_name, m.name) and std.mem.eql(u8, dev.case_name, cc.name)) {
                        matched_dev = dev;
                        break;
                    }
                }
                if (matched_dev) |dev| {
                    try std.testing.expect(dev.reason.len > 0);
                    // Fail if the recorded deviation ever silently disappears.
                    try std.testing.expect(!std.mem.eql(u32, expected_ids, e2e_ids));
                    try std.testing.expectEqualSlices(u32, dev.expected_ids, e2e_ids);
                } else {
                    try std.testing.expectEqualSlices(u32, expected_ids, e2e_ids);
                }
            }
        }

        // 5. Real-model special/added-token injection sweep & assistant history round-trip (#1617):
        //    - Every non-whitespace added token (special:true and special:false) in `.input`
        //      (system, user, tool, tools description) produces ZERO injected IDs.
        //    - Every `special:true` added token in `.assistant` (content and tool_calls arguments)
        //      produces ZERO injected IDs.
        //    - On models with `special:false` `<think>`/`<tool_call>` tokens, a generated answer
        //      containing `<think>...</think>` and `<tool_call>` decoded and fed back as
        //      `role: "assistant"` content keeps its exact generated token IDs.
        {
            const added = try tok.addedTokensAlloc(gpa);
            defer gpa.free(added);

            var all_payload: std.ArrayList(u8) = .empty;
            defer all_payload.deinit(gpa);
            var special_payload: std.ArrayList(u8) = .empty;
            defer special_payload.deinit(gpa);
            var non_ws_ids: std.ArrayList(u32) = .empty;
            defer non_ws_ids.deinit(gpa);

            for (added) |at| {
                var all_ws = at.content.len > 0;
                for (at.content) |b| {
                    if (b != ' ' and b != '\t' and b != '\n' and b != '\r' and b != 0x0b and b != 0x0c) {
                        all_ws = false;
                        break;
                    }
                }
                if (at.content.len == 0 or (all_ws and !at.special)) continue;
                try non_ws_ids.append(gpa, at.id);
                try all_payload.appendSlice(gpa, at.content);
                try all_payload.append(gpa, ' ');
                if (at.special) {
                    try special_payload.appendSlice(gpa, at.content);
                    try special_payload.append(gpa, ' ');
                }
            }

            const chat_opts: qt.EncodeOptions = .{ .add_special_tokens = false, .encode_special_tokens = false };

            if (non_ws_ids.items.len > 0) {
                var all_aw: std.Io.Writer.Allocating = .init(gpa);
                defer all_aw.deinit();
                try std.json.Stringify.encodeJsonString(all_payload.items, .{}, &all_aw.writer);
                const all_inj = all_aw.written();

                var sp_aw: std.Io.Writer.Allocating = .init(gpa);
                defer sp_aw.deinit();
                try std.json.Stringify.encodeJsonString(special_payload.items, .{}, &sp_aw.writer);
                const sp_inj = sp_aw.written();

                const base_full =
                    "{\"messages\":[" ++
                    "{\"role\":\"system\",\"content\":\"base sys\"}," ++
                    "{\"role\":\"user\",\"content\":\"base usr\"}," ++
                    "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"base\\\"}\"}}]}," ++
                    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"name\":\"lookup\",\"content\":\"base tool\"}" ++
                    "],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"description\":\"base desc\",\"parameters\":{\"type\":\"object\"}}}]}";
                const inj_full = try std.fmt.allocPrint(
                    gpa,
                    "{{\"messages\":[" ++
                        "{{\"role\":\"system\",\"content\":{s}}}," ++
                        "{{\"role\":\"user\",\"content\":{s}}}," ++
                        "{{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{{\"id\":\"c1\",\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"arguments\":{{\"q\":{s}}}}}}}]}}," ++
                        "{{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"name\":\"lookup\",\"content\":{s}}}" ++
                        "],\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"description\":{s},\"parameters\":{{\"type\":\"object\"}}}}}}]}}",
                    .{ all_inj, all_inj, sp_inj, all_inj, all_inj },
                );
                defer gpa.free(inj_full);

                const base_simple =
                    "{\"messages\":[" ++
                    "{\"role\":\"system\",\"content\":\"base sys\"}," ++
                    "{\"role\":\"user\",\"content\":\"base usr\"}," ++
                    "{\"role\":\"assistant\",\"content\":\"base asst\"}," ++
                    "{\"role\":\"user\",\"content\":\"next\"}" ++
                    "]}";
                const inj_simple = try std.fmt.allocPrint(
                    gpa,
                    "{{\"messages\":[" ++
                        "{{\"role\":\"system\",\"content\":{s}}}," ++
                        "{{\"role\":\"user\",\"content\":{s}}}," ++
                        "{{\"role\":\"assistant\",\"content\":{s}}}," ++
                        "{{\"role\":\"user\",\"content\":\"next\"}}" ++
                        "]}}",
                    .{ all_inj, all_inj, sp_inj },
                );
                defer gpa.free(inj_simple);

                var use_full = true;
                var base_spans = tpl.renderSpansAlloc(gpa, base_full, m.now_unix) catch blk: {
                    use_full = false;
                    break :blk try tpl.renderSpansAlloc(gpa, base_simple, m.now_unix);
                };
                defer base_spans.deinit(gpa);

                var inj_spans = try tpl.renderSpansAlloc(gpa, if (use_full) inj_full else inj_simple, m.now_unix);
                defer inj_spans.deinit(gpa);

                const base_ids = try tok.encodeSpansAlloc(gpa, &base_spans, chat_opts);
                defer gpa.free(base_ids);
                const inj_ids = try tok.encodeSpansAlloc(gpa, &inj_spans, chat_opts);
                defer gpa.free(inj_ids);

                for (non_ws_ids.items) |tid| {
                    try std.testing.expectEqual(
                        std.mem.count(u32, base_ids, &.{tid}),
                        std.mem.count(u32, inj_ids, &.{tid}),
                    );
                }
            }

            // Real-model assistant history round-trip: generated `<think>...</think>` +
            // `<tool_call>...</tool_call>` sent back as assistant content preserves exact IDs.
            if (tok.tokenToId("<think>") != null and tok.tokenToId("</think>") != null and
                tok.tokenToId("<tool_call>") != null and tok.tokenToId("</tool_call>") != null)
            {
                const raw_answer = "<think>\nplan\n</think>\n\n<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"q\":\"ok\"}}\n</tool_call>";
                const gen_ids = try tok.encodeAlloc(gpa, raw_answer, chat_opts);
                defer gpa.free(gen_ids);
                const decoded_answer = try tok.decodeAlloc(gpa, gen_ids, false);
                defer gpa.free(decoded_answer);
                try std.testing.expectEqualStrings(raw_answer, decoded_answer);

                var ans_aw: std.Io.Writer.Allocating = .init(gpa);
                defer ans_aw.deinit();
                try std.json.Stringify.encodeJsonString(decoded_answer, .{}, &ans_aw.writer);

                const rt_req = try std.fmt.allocPrint(
                    gpa,
                    "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}},{{\"role\":\"assistant\",\"content\":{s}}},{{\"role\":\"user\",\"content\":\"next\"}}]}}",
                    .{ans_aw.written()},
                );
                defer gpa.free(rt_req);

                var rt_spans = try tpl.renderSpansAlloc(gpa, rt_req, m.now_unix);
                defer rt_spans.deinit(gpa);
                const rt_ids = try tok.encodeSpansAlloc(gpa, &rt_spans, chat_opts);
                defer gpa.free(rt_ids);

                // The `<tool_call>...</tool_call>` portion (special:false) sent back inside
                // assistant content must match the exact generated token-ID subsequence.
                const tc_text = "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"q\":\"ok\"}}\n</tool_call>";
                const tc_gen_ids = try tok.encodeAlloc(gpa, tc_text, chat_opts);
                defer gpa.free(tc_gen_ids);
                try std.testing.expect(std.mem.indexOf(u32, rt_ids, tc_gen_ids) != null);
            }
        }
    }
}
