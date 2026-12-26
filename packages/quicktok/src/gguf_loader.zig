// SPDX-License-Identifier: Apache-2.0

//! Direct GGUF metadata loader for `quicktok` (#1661).
//!
//! Uses `quickformats.GgufFile` (the single GGUF v2/v3 reader in Quicksilver — no second parser)
//! to extract tokenizer tables (`tokenizer.ggml.*`) and Jinja2 chat templates
//! (`tokenizer.chat_template` / `tokenizer.chat_template.<variant>`) directly from GGUF
//! metadata and synthesize a canonical HF `tokenizer.json` document fed into
//! `Tokenizer.openJsonBytes`, guaranteeing exact parity with the `tokenizer.json` route.

const std = @import("std");
const fsopen = @import("fsopen");
const quickformats = @import("quickformats");
const diag = @import("diag.zig");

const Allocator = std.mem.Allocator;
const GgufFile = quickformats.GgufFile;

/// Hard bounds on GGUF metadata loading so a multi-gigabyte or malformed GGUF file cannot
/// exhaust memory before validation (`[size-cap]`).
pub const MAX_GGUF_METADATA_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_GGUF_KV_COUNT: u64 = 65_536;
pub const MAX_GGUF_VOCAB_SIZE: usize = 1_048_576;
pub const MAX_SYNTH_TOKENIZER_JSON_BYTES: usize = 64 * 1024 * 1024;

pub const GGUF_METADATA_PARSE_OPTS: quickformats.ParseOptions = .{
    .max_metadata_bytes = MAX_GGUF_METADATA_BYTES,
    .max_kv_count = MAX_GGUF_KV_COUNT,
};

pub const QWEN2_SPLIT_REGEX =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

pub const QWEN35_SPLIT_REGEX =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

const METASPACE_UTF8 = "\xe2\x96\x81";

// Standard llama.cpp `llama_token_type` values stored in `tokenizer.ggml.token_type`.
const TOKEN_TYPE_UNDEFINED: i32 = 0;
const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_UNKNOWN: i32 = 2;
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;
const TOKEN_TYPE_UNUSED: i32 = 5;
const TOKEN_TYPE_BYTE: i32 = 6;

const GgufModelFamily = enum {
    gpt2,
    llama,
};

const Gpt2PreKind = enum {
    qwen2,
    qwen35,
    smollm,
    classic,
};

pub const SynthError = error{
    InvalidArg,
    InvalidUtf8,
    LoadFailed,
    UnsupportedFeature,
    OutOfMemory,
};

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// The parts of `<stem>-<number>-of-<total>.gguf` (5 digits each, case-insensitive `.gguf`).
const GgufShard = struct {
    stem: []const u8,
    number: []const u8,
    total: []const u8,

    fn parse(name: []const u8) ?GgufShard {
        // Suffix format: "-00001-of-00004.gguf" -> 20 bytes
        if (name.len <= 20) return null;
        const suf = name[name.len - 20 ..];
        if (suf[0] != '-' or !std.mem.eql(u8, suf[6..10], "-of-")) return null;
        if (!std.ascii.eqlIgnoreCase(suf[15..20], ".gguf")) return null;
        for (suf[1..6]) |c| if (!std.ascii.isDigit(c)) return null;
        for (suf[10..15]) |c| if (!std.ascii.isDigit(c)) return null;
        return .{ .stem = name[0 .. name.len - 20], .number = suf[1..6], .total = suf[10..15] };
    }

    fn sameSplit(a: ?GgufShard, b: ?GgufShard) bool {
        const x = a orelse return false;
        const y = b orelse return false;
        return std.mem.eql(u8, x.stem, y.stem) and std.mem.eql(u8, x.total, y.total);
    }
};

/// Deterministically locate the GGUF entry in an anchored model directory.
/// - Skips directories, hidden dotfiles, and multimodal projector files containing `mmproj`
///   anywhere in the name (case-insensitive, e.g. `mmproj-f16.gguf` or `<model>-mmproj-f16.gguf`).
/// - Accepts `.file`, `.symlink`, and `.other` entries so HF Hub snapshot blob symlinks work.
/// - When multiple `.gguf` files exist: if they are shards of one split (`<stem>-NNNNN-of-MMMMM.gguf`),
///   picks shard `00001`, which holds the metadata; otherwise fails closed with `error.LoadFailed`
///   rather than silently guessing among unrelated `.gguf` files.
/// - A split without shard `00001` is `error.LoadFailed`, and the error names that file.
pub fn findGgufEntryAlloc(allocator: Allocator, dir_fd: fsopen.Fd) !?[]u8 {
    var it = try fsopen.iterate(allocator, dir_fd);
    defer it.deinit();

    var best: ?[]u8 = null;
    errdefer if (best) |b| allocator.free(b);

    while (try it.next()) |ent| {
        switch (ent.kind) {
            .file, .symlink, .other => {},
            .directory => continue,
        }
        const name = ent.name;
        if (name.len <= 5 or name[0] == '.') continue;
        if (!std.ascii.eqlIgnoreCase(name[name.len - 5 ..], ".gguf")) continue;
        if (containsIgnoreCase(name, "mmproj")) continue;

        if (best) |cur| {
            if (!GgufShard.sameSplit(.parse(cur), .parse(name))) {
                diag.setFmt("ambiguous model directory: multiple unrelated .gguf files found ('{s}' and '{s}')", .{ cur, name });
                return error.LoadFailed;
            }
            if (std.mem.order(u8, name, cur) == .lt) {
                const dup = try allocator.dupe(u8, name);
                allocator.free(cur);
                best = dup;
            }
        } else {
            best = try allocator.dupe(u8, name);
        }
    }
    if (GgufShard.parse(best orelse return null)) |shard| {
        if (!std.mem.eql(u8, shard.number, "00001")) {
            diag.setFmt("incomplete model: '{s}-00001-of-{s}.gguf' is missing", .{ shard.stem, shard.total });
            return error.LoadFailed;
        }
    }
    return best;
}

fn appendJsonString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (c < 0x20) {
                    var esc: [6]u8 = undefined;
                    _ = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{c}) catch unreachable;
                    try out.appendSlice(allocator, &esc);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn isByteFallbackToken(s: []const u8) bool {
    if (s.len != 6 or !std.mem.startsWith(u8, s, "<0x") or s[5] != '>') return false;
    _ = std.fmt.parseInt(u8, s[3..5], 16) catch return false;
    return true;
}

fn parseOptionalTokenId(gf: *const GgufFile, key: []const u8, vocab_len: usize) SynthError!?u32 {
    const val = gf.getMetadata(key) orelse return null;
    const id: u32 = switch (val) {
        .uint32 => |v| v,
        .int32 => |v| if (v >= 0) @intCast(v) else {
            diag.setFmt("GGUF metadata '{s}' has negative token ID", .{key});
            return error.LoadFailed;
        },
        else => {
            diag.setFmt("GGUF metadata '{s}' must be uint32 or int32", .{key});
            return error.LoadFailed;
        },
    };
    if (id >= vocab_len) {
        diag.setFmt("GGUF metadata '{s}' token ID {d} out of range (vocab size {d})", .{ key, id, vocab_len });
        return error.LoadFailed;
    }
    return id;
}

fn readStrictString(gf: *const GgufFile, key: []const u8) SynthError!?[]const u8 {
    var md: quickformats.MetadataDiag = .{};
    return gf.getMetadataStringStrict(key, &md) catch |err| switch (err) {
        error.InvalidMetadataType => {
            var buf: [384]u8 = undefined;
            diag.set(md.formatMessage(&buf));
            return error.LoadFailed;
        },
        else => return error.LoadFailed,
    };
}

fn readStrictBool(gf: *const GgufFile, key: []const u8) SynthError!?bool {
    var md: quickformats.MetadataDiag = .{};
    return gf.getMetadataBoolStrict(key, &md) catch |err| switch (err) {
        error.InvalidMetadataType => {
            var buf: [384]u8 = undefined;
            diag.set(md.formatMessage(&buf));
            return error.LoadFailed;
        },
        else => return error.LoadFailed,
    };
}

fn parseGpt2PreKind(gf: *const GgufFile) SynthError!Gpt2PreKind {
    const pre = (try readStrictString(gf, "tokenizer.ggml.pre")) orelse {
        diag.set("GGUF tokenizer.ggml.model='gpt2' missing required 'tokenizer.ggml.pre'");
        return error.UnsupportedFeature;
    };
    // Note: `"qwen2"` and `"qwen35"` assume NFC normalization (matching Qwen3 / Qwen3.5 HF `tokenizer.json`).
    if (std.mem.eql(u8, pre, "qwen2")) return .qwen2;
    if (std.mem.eql(u8, pre, "qwen35")) return .qwen35;
    if (std.mem.eql(u8, pre, "smollm")) return .smollm;
    if (std.mem.eql(u8, pre, "gpt-2")) return .classic;
    // Refuse `"default"` explicitly: in llama.cpp `"default"` means the converter did not
    // recognize the pre-tokenizer, so mapping it to GPT-2 would silently guess.
    diag.setFmt("unsupported GGUF tokenizer.ggml.pre '{s}'", .{pre});
    return error.UnsupportedFeature;
}

fn readTokensArray(allocator: Allocator, gf: *const GgufFile) SynthError![][]const u8 {
    const val = gf.getMetadata("tokenizer.ggml.tokens") orelse {
        diag.set("GGUF metadata missing required 'tokenizer.ggml.tokens'");
        return error.LoadFailed;
    };
    const arr = switch (val) {
        .array => |a| a,
        else => {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' must be a string array");
            return error.LoadFailed;
        },
    };
    if (arr.len == 0 or arr.len > MAX_GGUF_VOCAB_SIZE) {
        diag.setFmt("GGUF metadata 'tokenizer.ggml.tokens' length {d} is zero or exceeds limit ({d})", .{ arr.len, MAX_GGUF_VOCAB_SIZE });
        return error.LoadFailed;
    }
    var it = arr.stringIterator() catch {
        diag.set("GGUF metadata 'tokenizer.ggml.tokens' must have string element type");
        return error.LoadFailed;
    };
    const count: usize = @intCast(arr.len);
    const out = try allocator.alloc([]const u8, count);
    errdefer allocator.free(out);
    for (0..count) |i| {
        const s = (it.next() catch {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' truncated or malformed");
            return error.LoadFailed;
        }) orelse {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' ended early");
            return error.LoadFailed;
        };
        if (!std.unicode.utf8ValidateSlice(s)) {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' contains invalid UTF-8");
            return error.InvalidUtf8;
        }
        out[i] = s;
    }
    return out;
}

fn readOptionalTokenTypes(allocator: Allocator, gf: *const GgufFile, vocab_len: usize) SynthError!?[]i32 {
    const val = gf.getMetadata("tokenizer.ggml.token_type") orelse return null;
    const arr = switch (val) {
        .array => |a| a,
        else => {
            diag.set("GGUF metadata 'tokenizer.ggml.token_type' must be an int32 array");
            return error.LoadFailed;
        },
    };
    if (arr.len != vocab_len) {
        diag.set("GGUF metadata 'tokenizer.ggml.token_type' length does not match 'tokenizer.ggml.tokens'");
        return error.LoadFailed;
    }
    var it = arr.i32Iterator() catch {
        diag.set("GGUF metadata 'tokenizer.ggml.token_type' must have int32 element type");
        return error.LoadFailed;
    };
    const out = try allocator.alloc(i32, vocab_len);
    errdefer allocator.free(out);
    for (0..vocab_len) |i| {
        out[i] = (it.next() catch {
            diag.set("GGUF metadata 'tokenizer.ggml.token_type' truncated");
            return error.LoadFailed;
        }) orelse {
            diag.set("GGUF metadata 'tokenizer.ggml.token_type' ended early");
            return error.LoadFailed;
        };
    }
    return out;
}

fn readScoresArray(allocator: Allocator, gf: *const GgufFile, vocab_len: usize) SynthError![]f32 {
    const val = gf.getMetadata("tokenizer.ggml.scores") orelse {
        diag.set("GGUF SentencePiece tokenizer missing both 'tokenizer.ggml.merges' and 'tokenizer.ggml.scores'");
        return error.LoadFailed;
    };
    const arr = switch (val) {
        .array => |a| a,
        else => {
            diag.set("GGUF metadata 'tokenizer.ggml.scores' must be a float32 array");
            return error.LoadFailed;
        },
    };
    if (arr.len != vocab_len) {
        diag.set("GGUF metadata 'tokenizer.ggml.scores' length does not match 'tokenizer.ggml.tokens'");
        return error.LoadFailed;
    }
    var it = arr.f32Iterator() catch {
        diag.set("GGUF metadata 'tokenizer.ggml.scores' must have float32 element type");
        return error.LoadFailed;
    };
    const out = try allocator.alloc(f32, vocab_len);
    errdefer allocator.free(out);
    for (0..vocab_len) |i| {
        const sc = (it.next() catch {
            diag.set("GGUF metadata 'tokenizer.ggml.scores' truncated");
            return error.LoadFailed;
        }) orelse {
            diag.set("GGUF metadata 'tokenizer.ggml.scores' ended early");
            return error.LoadFailed;
        };
        if (std.math.isNan(sc)) {
            diag.set("GGUF metadata 'tokenizer.ggml.scores' contains NaN");
            return error.LoadFailed;
        }
        out[i] = sc;
    }
    return out;
}

fn appendPostProcessorJson(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    model: GgufModelFamily,
    pre_kind: ?Gpt2PreKind,
    tokens: []const []const u8,
    bos_id: ?u32,
    eos_id: ?u32,
    emit_bos: bool,
    emit_eos: bool,
) SynthError!void {
    if (!emit_bos and !emit_eos) {
        if (model == .gpt2) {
            if (pre_kind) |pk| {
                if (pk == .qwen2 or pk == .qwen35) {
                    try out.appendSlice(allocator, "{\"type\":\"ByteLevel\"}");
                    return;
                }
            }
        }
        try out.appendSlice(allocator, "null");
        return;
    }

    const bos_tok: ?[]const u8 = if (emit_bos) tokens[bos_id.?] else null;
    const eos_tok: ?[]const u8 = if (emit_eos) tokens[eos_id.?] else null;
    if ((bos_tok != null and bos_tok.?.len == 0) or (eos_tok != null and eos_tok.?.len == 0)) {
        diag.set("GGUF BOS/EOS token string is empty while add_bos_token/add_eos_token is enabled");
        return error.LoadFailed;
    }

    try out.appendSlice(allocator, "{\"type\":\"TemplateProcessing\",\"single\":[");
    var first_item = true;
    if (bos_tok) |bt| {
        try out.appendSlice(allocator, "{\"SpecialToken\":{\"id\":");
        try appendJsonString(allocator, out, bt);
        try out.appendSlice(allocator, ",\"type_id\":0}}");
        first_item = false;
    }
    if (!first_item) try out.append(allocator, ',');
    try out.appendSlice(allocator, "{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}");
    if (eos_tok) |et| {
        try out.appendSlice(allocator, ",{\"SpecialToken\":{\"id\":");
        try appendJsonString(allocator, out, et);
        try out.appendSlice(allocator, ",\"type_id\":0}}");
    }
    try out.appendSlice(allocator, "],\"special_tokens\":{");
    var first_sp = true;
    if (bos_tok) |bt| {
        try appendJsonString(allocator, out, bt);
        try out.appendSlice(allocator, ":{\"id\":");
        try appendJsonString(allocator, out, bt);
        try out.print(allocator, ",\"ids\":[{d}],\"tokens\":[", .{bos_id.?});
        try appendJsonString(allocator, out, bt);
        try out.appendSlice(allocator, "]}");
        first_sp = false;
    }
    if (eos_tok) |et| {
        const same_as_bos = bos_tok != null and std.mem.eql(u8, bos_tok.?, et);
        if (!same_as_bos) {
            if (!first_sp) try out.append(allocator, ',');
            try appendJsonString(allocator, out, et);
            try out.appendSlice(allocator, ":{\"id\":");
            try appendJsonString(allocator, out, et);
            try out.print(allocator, ",\"ids\":[{d}],\"tokens\":[", .{eos_id.?});
            try appendJsonString(allocator, out, et);
            try out.appendSlice(allocator, "]}");
        }
    }
    try out.appendSlice(allocator, "}}");
}

fn checkJsonCap(out: *const std.ArrayList(u8), max_json_bytes: usize) SynthError!void {
    if (out.items.len > max_json_bytes) {
        diag.set("synthesized tokenizer.json exceeds 64 MiB limit");
        return error.LoadFailed;
    }
}

/// Synthesize a canonical HF `tokenizer.json` byte buffer from a parsed `GgufFile`'s
/// `tokenizer.ggml.*` metadata so `Tokenizer.openJsonBytes` executes the same
/// golden-covered validation, pre-tokenization, BPE merge, special-token, and decoding
/// pipeline as the `tokenizer.json` route, bounded by `MAX_SYNTH_TOKENIZER_JSON_BYTES`.
pub fn synthesizeTokenizerJsonAlloc(allocator: Allocator, gf: *const GgufFile) SynthError![]u8 {
    return synthesizeTokenizerJsonAllocWithCap(allocator, gf, MAX_SYNTH_TOKENIZER_JSON_BYTES);
}

pub fn synthesizeTokenizerJsonAllocWithCap(
    allocator: Allocator,
    gf: *const GgufFile,
    max_json_bytes: usize,
) SynthError![]u8 {
    const model_str = (try readStrictString(gf, "tokenizer.ggml.model")) orelse {
        diag.set("GGUF metadata missing required 'tokenizer.ggml.model'");
        return error.LoadFailed;
    };
    const model: GgufModelFamily = if (std.mem.eql(u8, model_str, "gpt2"))
        .gpt2
    else if (std.mem.eql(u8, model_str, "llama"))
        .llama
    else {
        diag.setFmt("unsupported GGUF tokenizer.ggml.model '{s}' (only 'gpt2' and 'llama' are supported)", .{model_str});
        return error.UnsupportedFeature;
    };

    var pre_kind: ?Gpt2PreKind = null;
    if (model == .gpt2) {
        pre_kind = try parseGpt2PreKind(gf);
    } else {
        if (try readStrictBool(gf, "tokenizer.ggml.add_space_prefix")) |asp| {
            if (!asp) {
                diag.set("unsupported GGUF SentencePiece tokenizer with add_space_prefix=false");
                return error.UnsupportedFeature;
            }
        }
        if (try readStrictString(gf, "tokenizer.ggml.pre")) |pre| {
            if (!std.mem.eql(u8, pre, "default")) {
                diag.setFmt("unsupported GGUF SentencePiece tokenizer.ggml.pre '{s}'", .{pre});
                return error.UnsupportedFeature;
            }
        }
    }

    const tokens = try readTokensArray(allocator, gf);
    defer allocator.free(tokens);

    const token_types = try readOptionalTokenTypes(allocator, gf, tokens.len);
    defer if (token_types) |tt| allocator.free(tt);

    const bos_id = try parseOptionalTokenId(gf, "tokenizer.ggml.bos_token_id", tokens.len);
    const eos_id = try parseOptionalTokenId(gf, "tokenizer.ggml.eos_token_id", tokens.len);
    const unk_id = try parseOptionalTokenId(gf, "tokenizer.ggml.unknown_token_id", tokens.len);
    const pad_id = try parseOptionalTokenId(gf, "tokenizer.ggml.padding_token_id", tokens.len);
    const sep_id = (try parseOptionalTokenId(gf, "tokenizer.ggml.separator_token_id", tokens.len)) orelse
        (try parseOptionalTokenId(gf, "tokenizer.ggml.seperator_token_id", tokens.len));
    const cls_id = try parseOptionalTokenId(gf, "tokenizer.ggml.cls_token_id", tokens.len);
    const mask_id = try parseOptionalTokenId(gf, "tokenizer.ggml.mask_token_id", tokens.len);

    const add_bos_opt = try readStrictBool(gf, "tokenizer.ggml.add_bos_token");
    const add_eos_opt = try readStrictBool(gf, "tokenizer.ggml.add_eos_token");
    if (add_bos_opt != null and add_bos_opt.? and bos_id == null) {
        diag.set("GGUF tokenizer.ggml.add_bos_token=true without 'tokenizer.ggml.bos_token_id'");
        return error.LoadFailed;
    }
    if (add_eos_opt != null and add_eos_opt.? and eos_id == null) {
        diag.set("GGUF tokenizer.ggml.add_eos_token=true without 'tokenizer.ggml.eos_token_id'");
        return error.LoadFailed;
    }
    const emit_bos = if (add_bos_opt) |b| b else (model == .llama and bos_id != null);
    const emit_eos = if (add_eos_opt) |e| e else false;

    const merges_val_opt = gf.getMetadata("tokenizer.ggml.merges");
    if (model == .gpt2 and merges_val_opt == null) {
        diag.set("GGUF ByteLevel BPE tokenizer missing required 'tokenizer.ggml.merges'");
        return error.LoadFailed;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const est_cap = @min(tokens.len *| 20 +| 1024, max_json_bytes);
    try out.ensureTotalCapacity(allocator, est_cap);

    // 1. normalizer / pre_tokenizer / decoder / post_processor
    try out.appendSlice(allocator, "{\"normalizer\":");
    switch (model) {
        .gpt2 => {
            // Honor explicit `tokenizer.ggml.normalizer.nfc` when present (modern llama.cpp
            // emits it for Qwen3/Qwen3.5); otherwise assume NFC for `qwen2`/`qwen35` and none
            // for `smollm`/`gpt-2`.
            const use_nfc = (try readStrictBool(gf, "tokenizer.ggml.normalizer.nfc")) orelse switch (pre_kind.?) {
                .qwen2, .qwen35 => true,
                .smollm, .classic => false,
            };
            if (use_nfc) {
                try out.appendSlice(allocator, "{\"type\":\"NFC\"}");
            } else {
                try out.appendSlice(allocator, "null");
            }
        },
        .llama => {
            try out.appendSlice(allocator, "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Prepend\",\"prepend\":");
            try appendJsonString(allocator, &out, METASPACE_UTF8);
            try out.appendSlice(allocator, "},{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":");
            try appendJsonString(allocator, &out, METASPACE_UTF8);
            try out.appendSlice(allocator, "}]}");
        },
    }

    try out.appendSlice(allocator, ",\"pre_tokenizer\":");
    switch (model) {
        .gpt2 => switch (pre_kind.?) {
            .qwen2 => {
                try out.appendSlice(allocator, "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":");
                try appendJsonString(allocator, &out, QWEN2_SPLIT_REGEX);
                try out.appendSlice(allocator, "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}]}");
            },
            .qwen35 => {
                try out.appendSlice(allocator, "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":");
                try appendJsonString(allocator, &out, QWEN35_SPLIT_REGEX);
                try out.appendSlice(allocator, "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}]}");
            },
            .smollm => {
                try out.appendSlice(allocator, "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Digits\",\"individual_digits\":true},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true}]}");
            },
            .classic => {
                try out.appendSlice(allocator, "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":true}");
            },
        },
        .llama => try out.appendSlice(allocator, "null"),
    }

    try out.appendSlice(allocator, ",\"decoder\":");
    switch (model) {
        .gpt2 => try out.appendSlice(allocator, "{\"type\":\"ByteLevel\"}"),
        .llama => {
            try out.appendSlice(allocator, "{\"type\":\"Sequence\",\"decoders\":[{\"type\":\"Replace\",\"pattern\":{\"String\":");
            try appendJsonString(allocator, &out, METASPACE_UTF8);
            try out.appendSlice(allocator, "},\"content\":\" \"},{\"type\":\"ByteFallback\"},{\"type\":\"Fuse\"},{\"type\":\"Strip\",\"content\":\" \",\"start\":1,\"stop\":0}]}");
        },
    }

    try out.appendSlice(allocator, ",\"post_processor\":");
    try appendPostProcessorJson(allocator, &out, model, pre_kind, tokens, bos_id, eos_id, emit_bos, emit_eos);

    // 2. added_tokens (CONTROL -> special:true, USER_DEFINED -> special:false)
    try out.appendSlice(allocator, ",\"added_tokens\":[");
    var first_added = true;
    var emitted_added_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer emitted_added_ids.deinit(allocator);

    const emitAdded = struct {
        fn run(
            a: Allocator,
            buf: *std.ArrayList(u8),
            seen: *std.AutoHashMapUnmanaged(u32, void),
            first: *bool,
            id: u32,
            content: []const u8,
            special: bool,
        ) SynthError!void {
            if (seen.contains(id)) return;
            if (content.len == 0) {
                diag.set("GGUF added/special token has empty content");
                return error.LoadFailed;
            }
            try seen.put(a, id, {});
            if (!first.*) try buf.append(a, ',');
            first.* = false;
            try buf.print(a, "{{\"id\":{d},\"content\":", .{id});
            try appendJsonString(a, buf, content);
            try buf.print(a, ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":{}}}", .{special});
        }
    }.run;

    if (token_types) |tt| {
        for (tokens, 0..) |tok, idx| {
            const id: u32 = @intCast(idx);
            const t = tt[idx];
            if (t == TOKEN_TYPE_CONTROL) {
                try emitAdded(allocator, &out, &emitted_added_ids, &first_added, id, tok, true);
            } else if (t == TOKEN_TYPE_USER_DEFINED) {
                try emitAdded(allocator, &out, &emitted_added_ids, &first_added, id, tok, false);
            } else if (model == .llama and t == TOKEN_TYPE_UNKNOWN and unk_id != null and unk_id.? == id and tok.len > 0) {
                try emitAdded(allocator, &out, &emitted_added_ids, &first_added, id, tok, true);
            }
            try checkJsonCap(&out, max_json_bytes);
        }
    } else {
        // No `token_type` array: register declared special IDs as `special: true` added tokens.
        const special_ids = [_]?u32{ bos_id, eos_id, unk_id, pad_id, sep_id, cls_id, mask_id };
        for (special_ids) |opt_id| {
            if (opt_id) |id| {
                if (tokens[id].len > 0) {
                    try emitAdded(allocator, &out, &emitted_added_ids, &first_added, id, tokens[id], true);
                }
            }
        }
    }
    try out.append(allocator, ']');

    // 3. model { type, unk_token, byte_fallback, fuse_unk, ignore_merges, vocab, merges }
    try out.appendSlice(allocator, ",\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":");
    if (model == .llama and unk_id != null and tokens[unk_id.?].len > 0) {
        try appendJsonString(allocator, &out, tokens[unk_id.?]);
    } else {
        try out.appendSlice(allocator, "null");
    }
    try out.print(allocator, ",\"byte_fallback\":{},\"fuse_unk\":false,\"ignore_merges\":false,\"vocab\":{{", .{model == .llama});

    var seen_vocab: std.StringHashMapUnmanaged(u32) = .empty;
    defer seen_vocab.deinit(allocator);
    try seen_vocab.ensureTotalCapacity(allocator, @intCast(tokens.len));

    var first_vocab = true;
    for (tokens, 0..) |tok, idx| {
        const id: u32 = @intCast(idx);
        if (token_types) |tt| {
            const t = tt[idx];
            if (t == TOKEN_TYPE_UNUSED) continue;
            if (model == .gpt2 and (t == TOKEN_TYPE_CONTROL or t == TOKEN_TYPE_USER_DEFINED)) continue;
        }
        if (tok.len == 0) continue;
        if (seen_vocab.contains(tok)) continue;
        seen_vocab.putAssumeCapacity(tok, id);

        if (!first_vocab) try out.append(allocator, ',');
        first_vocab = false;
        try appendJsonString(allocator, &out, tok);
        try out.print(allocator, ":{d}", .{id});
        try checkJsonCap(&out, max_json_bytes);
    }

    // 4. merges: explicit `tokenizer.ggml.merges` when present, else score-ranked SentencePiece BPE merges.
    try out.appendSlice(allocator, "},\"merges\":[");
    var first_merge = true;
    if (merges_val_opt) |mv| {
        const arr = switch (mv) {
            .array => |a| a,
            else => {
                diag.set("GGUF metadata 'tokenizer.ggml.merges' must be a string array");
                return error.LoadFailed;
            },
        };
        var mit = arr.stringIterator() catch {
            diag.set("GGUF metadata 'tokenizer.ggml.merges' must have string element type");
            return error.LoadFailed;
        };
        while (mit.next() catch {
            diag.set("GGUF metadata 'tokenizer.ggml.merges' truncated");
            return error.LoadFailed;
        }) |m_str| {
            if (!std.unicode.utf8ValidateSlice(m_str)) {
                diag.set("GGUF metadata 'tokenizer.ggml.merges' contains invalid UTF-8");
                return error.InvalidUtf8;
            }
            if (!first_merge) try out.append(allocator, ',');
            first_merge = false;
            try appendJsonString(allocator, &out, m_str);
            try checkJsonCap(&out, max_json_bytes);
        }
    } else {
        // SentencePiece BPE (`model == .llama`) without explicit merges: derive exact score-ranked
        // merges from `tokenizer.ggml.scores`. Every valid UTF-8 codepoint split `(left, right)`
        // of a base-vocab token whose halves are both base-vocab tokens is emitted in descending
        // `score(merged)` order (tie-broken by ascending token ID, then split order).
        const scores = try readScoresArray(allocator, gf, tokens.len);
        defer allocator.free(scores);

        var merge_vocab: std.StringHashMapUnmanaged(u32) = .empty;
        defer merge_vocab.deinit(allocator);
        try merge_vocab.ensureTotalCapacity(allocator, @intCast(tokens.len));

        const Cand = struct {
            id: u32,
            score: f32,
        };
        var cands: std.ArrayList(Cand) = .empty;
        defer cands.deinit(allocator);
        try cands.ensureTotalCapacity(allocator, tokens.len);

        for (tokens, 0..) |tok, idx| {
            if (tok.len == 0) continue;
            if (isByteFallbackToken(tok)) continue;
            if (token_types) |tt| {
                const t = tt[idx];
                if (t != TOKEN_TYPE_NORMAL and t != TOKEN_TYPE_UNDEFINED) continue;
            } else if (emitted_added_ids.contains(@intCast(idx))) {
                continue;
            }
            const id: u32 = @intCast(idx);
            if (!merge_vocab.contains(tok)) {
                merge_vocab.putAssumeCapacity(tok, id);
                cands.appendAssumeCapacity(.{ .id = id, .score = scores[idx] });
            }
        }

        std.mem.sort(Cand, cands.items, {}, struct {
            fn lt(_: void, a: Cand, b: Cand) bool {
                if (a.score != b.score) return a.score > b.score;
                return a.id < b.id;
            }
        }.lt);

        for (cands.items) |cand| {
            const tok = tokens[cand.id];
            const first_len = std.unicode.utf8ByteSequenceLength(tok[0]) catch continue;
            if (first_len >= tok.len) continue; // single codepoint cannot split
            var pos: usize = first_len;
            while (pos < tok.len) {
                const left = tok[0..pos];
                const right = tok[pos..];
                if (merge_vocab.contains(left) and merge_vocab.contains(right)) {
                    if (!first_merge) try out.append(allocator, ',');
                    first_merge = false;
                    try out.append(allocator, '[');
                    try appendJsonString(allocator, &out, left);
                    try out.append(allocator, ',');
                    try appendJsonString(allocator, &out, right);
                    try out.append(allocator, ']');
                    try checkJsonCap(&out, max_json_bytes);
                }
                const cp_len = std.unicode.utf8ByteSequenceLength(tok[pos]) catch break;
                if (cp_len == 0 or pos + cp_len > tok.len) break;
                pos += cp_len;
            }
        }
    }

    try out.appendSlice(allocator, "]}}");
    try checkJsonCap(&out, max_json_bytes);
    return out.toOwnedSlice(allocator);
}

/// Populate missing special-token globals (`bos_token`, `eos_token`, `unk_token`, `sep_token`,
/// `pad_token`, `cls_token`, `mask_token`, `additional_special_tokens`) into `dst` from a
/// parsed `GgufFile`'s `tokenizer.ggml.*` metadata. Never overwrites keys already present in
/// `dst` so HF JSON files keep precedence when co-located with a GGUF file.
/// Fails closed if `tokenizer.ggml.tokens` is present but malformed or exceeds `MAX_GGUF_VOCAB_SIZE`.
pub fn fillSpecialTokensFromGguf(
    arena: Allocator,
    gf: *const GgufFile,
    dst: *std.json.ObjectMap,
) SynthError!void {
    const val = gf.getMetadata("tokenizer.ggml.tokens") orelse return;
    const arr = switch (val) {
        .array => |a| a,
        else => {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' must be a string array");
            return error.LoadFailed;
        },
    };
    if (arr.len == 0 or arr.len > MAX_GGUF_VOCAB_SIZE) {
        diag.setFmt("GGUF metadata 'tokenizer.ggml.tokens' length {d} is zero or exceeds limit ({d})", .{ arr.len, MAX_GGUF_VOCAB_SIZE });
        return error.LoadFailed;
    }
    var it = arr.stringIterator() catch {
        diag.set("GGUF metadata 'tokenizer.ggml.tokens' must have string element type");
        return error.LoadFailed;
    };
    const count: usize = @intCast(arr.len);
    const tokens = try arena.alloc([]const u8, count);
    for (0..count) |i| {
        const s = (it.next() catch {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' truncated or malformed");
            return error.LoadFailed;
        }) orelse {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' ended early");
            return error.LoadFailed;
        };
        if (!std.unicode.utf8ValidateSlice(s)) {
            diag.set("GGUF metadata 'tokenizer.ggml.tokens' contains invalid UTF-8");
            return error.InvalidUtf8;
        }
        tokens[i] = s;
    }

    const Slot = struct {
        json_key: []const u8,
        gguf_key: []const u8,
        alt_gguf_key: ?[]const u8 = null,
    };
    const slots = [_]Slot{
        .{ .json_key = "bos_token", .gguf_key = "tokenizer.ggml.bos_token_id" },
        .{ .json_key = "eos_token", .gguf_key = "tokenizer.ggml.eos_token_id" },
        .{ .json_key = "unk_token", .gguf_key = "tokenizer.ggml.unknown_token_id" },
        .{ .json_key = "sep_token", .gguf_key = "tokenizer.ggml.separator_token_id", .alt_gguf_key = "tokenizer.ggml.seperator_token_id" },
        .{ .json_key = "pad_token", .gguf_key = "tokenizer.ggml.padding_token_id" },
        .{ .json_key = "cls_token", .gguf_key = "tokenizer.ggml.cls_token_id" },
        .{ .json_key = "mask_token", .gguf_key = "tokenizer.ggml.mask_token_id" },
    };

    var primary_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
    for (slots) |slot| {
        const raw_id = (try parseOptionalTokenId(gf, slot.gguf_key, count)) orelse
            (if (slot.alt_gguf_key) |ak| try parseOptionalTokenId(gf, ak, count) else null);
        if (raw_id) |id| {
            try primary_ids.put(arena, id, {});
            if (!dst.contains(slot.json_key) and tokens[id].len > 0) {
                try dst.put(arena, slot.json_key, .{ .string = try arena.dupe(u8, tokens[id]) });
            }
        }
    }

    if (!dst.contains("additional_special_tokens")) {
        if (gf.getMetadata("tokenizer.ggml.token_type")) |tt_val| {
            if (tt_val != .array or tt_val.array.len != count) {
                diag.set("GGUF metadata 'tokenizer.ggml.token_type' is malformed or length mismatches 'tokenizer.ggml.tokens'");
                return error.LoadFailed;
            }
            var tt_it = tt_val.array.i32Iterator() catch {
                diag.set("GGUF metadata 'tokenizer.ggml.token_type' must have int32 element type");
                return error.LoadFailed;
            };
            var extras = std.json.Array.init(arena);
            for (0..count) |i| {
                const t = (tt_it.next() catch {
                    diag.set("GGUF metadata 'tokenizer.ggml.token_type' truncated");
                    return error.LoadFailed;
                }) orelse {
                    diag.set("GGUF metadata 'tokenizer.ggml.token_type' ended early");
                    return error.LoadFailed;
                };
                const id: u32 = @intCast(i);
                if (t == TOKEN_TYPE_CONTROL and !primary_ids.contains(id) and tokens[i].len > 0) {
                    try extras.append(.{ .string = try arena.dupe(u8, tokens[i]) });
                }
            }
            if (extras.items.len > 0) {
                try dst.put(arena, "additional_special_tokens", .{ .array = extras });
            }
        }
    }
}

/// Look up `tokenizer.chat_template` (default) or `tokenizer.chat_template.<variant_name>`
/// in a parsed `GgufFile`. Returns borrowed slice valid while `gf` is live.
pub fn extractChatTemplateFromGguf(
    allocator: Allocator,
    gf: *const GgufFile,
    variant_name: ?[]const u8,
) error{ TemplateNotFound, InvalidTokenizerConfig, OutOfMemory }![]const u8 {
    const is_default = variant_name == null or std.mem.eql(u8, variant_name.?, "default");
    if (is_default) {
        if (gf.getMetadata("tokenizer.chat_template")) |v| {
            return switch (v) {
                .string => |s| s,
                else => error.InvalidTokenizerConfig,
            };
        }
        if (gf.getMetadata("tokenizer.chat_template.default")) |v| {
            return switch (v) {
                .string => |s| s,
                else => error.InvalidTokenizerConfig,
            };
        }
        return error.TemplateNotFound;
    }

    const key = try std.fmt.allocPrint(allocator, "tokenizer.chat_template.{s}", .{variant_name.?});
    defer allocator.free(key);
    const v = gf.getMetadata(key) orelse return error.TemplateNotFound;
    return switch (v) {
        .string => |s| s,
        else => error.InvalidTokenizerConfig,
    };
}
