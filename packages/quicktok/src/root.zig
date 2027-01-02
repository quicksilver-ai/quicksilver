// SPDX-License-Identifier: Apache-2.0

//! Pure-Zig single-owner tokenizer, stateful `DecodeStream`, D10 OpenAI chat
//! request normalizer, and Jinja2 chat-template renderer for
//! Quicksilver (`packages/quicktok`).
//!
//! Backed by the pinned `mlx_serve_text` vendor adapter materialized via `qpk`
//! (`packages/quicktok/quickpack.yaml` + `packages/quicktok/quickpack.lock`):
//! - Every `encodeAlloc` call requires explicit `EncodeOptions`
//!   (`add_special_tokens` and `encode_special_tokens`) with no silent defaults (D5/D6).
//! - Model files (`tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json`,
//!   `special_tokens_map.json`) are read via `fsopen` (`.typed` dir anchor + `.entry`
//!   single-component reads, supporting HF Hub snapshot blob symlinks while bounding size).
//! - Thread-safe and TSan-clean: upstream logger level is silenced once via `std.once`,
//!   all runtime diagnostics use thread-local storage (`diag.zig`), and `Tokenizer` /
//!   `Template` instances are read-only across concurrent workers.

const std = @import("std");
const qsyaml = @import("qsyaml");
pub const json = qsyaml.json;
const fsopen = @import("fsopen");
const quickformats = @import("quickformats");
const mlx_serve_text = @import("mlx_serve_text");

pub const normalize = @import("normalize.zig");
pub const template_family = @import("template_family.zig");
pub const diag = @import("diag.zig");
pub const tools = @import("tools.zig");
const decode_stream = @import("decode_stream.zig");
const gguf_loader = @import("gguf_loader.zig");
const tiktoken_loader = @import("tiktoken_loader.zig");

const Allocator = std.mem.Allocator;
const UpstreamTok = mlx_serve_text.tokenizer.Tokenizer;
const UpstreamLoad = mlx_serve_text.load;
const UpstreamTemplate = mlx_serve_text.template;

pub const MAX_TOKENIZER_JSON_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_CONFIG_JSON_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_TEMPLATE_BYTES: usize = 1 * 1024 * 1024;
pub const MAX_GGUF_METADATA_BYTES = gguf_loader.MAX_GGUF_METADATA_BYTES;
pub const MAX_GGUF_KV_COUNT = gguf_loader.MAX_GGUF_KV_COUNT;
pub const MAX_GGUF_VOCAB_SIZE = gguf_loader.MAX_GGUF_VOCAB_SIZE;
pub const synthesizeTokenizerJsonFromGgufWithCapForTest = gguf_loader.synthesizeTokenizerJsonAllocWithCap;

const SPECIAL_TOKEN_KEYS = [_][]const u8{
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
};

const METASPACE_UTF8 = "\xe2\x96\x81";
pub const REPLACEMENT_UTF8 = "\xef\xbf\xbd";

pub const Error = error{
    InvalidArg,
    InvalidUtf8,
    LoadFailed,
    EncodeFailed,
    DecodeFailed,
    TemplateError,
    UnsupportedFeature,
    UnsupportedContentPart,
};

pub const TemplateLoadError = Error || Allocator.Error || error{
    TemplateNotFound,
    InvalidTokenizerConfig,
};

pub const lastErrorAlloc = diag.lastErrorAlloc;
pub const MAX_JSON_NESTING_DEPTH = normalize.MAX_JSON_NESTING_DEPTH;
pub const checkJsonNestingDepth = normalize.checkJsonNestingDepth;
pub const canonicalRole = normalize.canonicalRole;
pub const ToolChoice = normalize.ToolChoice;
pub const ToolDialect = tools.ToolDialect;
pub const ParsedToolCall = tools.ParsedToolCall;
pub const ReadStatus = tools.ReadStatus;
pub const CallSpan = tools.CallSpan;
pub const TextEnd = tools.TextEnd;
pub const ParsedToolResult = tools.ParsedToolResult;
pub const ForcedTool = tools.ForcedTool;
pub const ToolScan = tools.ToolScan;
pub const detectToolDialect = tools.detectToolDialect;
pub const dialectPassthroughMarkers = tools.dialectPassthroughMarkers;
pub const stripMarkersAlloc = tools.stripMarkersAlloc;
pub const cleanNonToolTextAlloc = tools.cleanNonToolTextAlloc;
pub const freeParsedToolCalls = tools.freeParsedToolCalls;
pub const parseToolCallsFromContentAlloc = tools.parseToolCallsFromContentAlloc;
pub const visibleToolPreamble = tools.visibleToolPreamble;
pub const unsentContent = tools.unsentContent;
pub const streamShouldBufferForTools = tools.streamShouldBufferForTools;
pub const toolCallFinishReason = tools.toolCallFinishReason;
pub const shouldParseToolCalls = tools.shouldParseToolCalls;
pub const forcedToolOpenerAlloc = tools.forcedToolOpenerAlloc;
pub const forcedToolOpenerSpansAlloc = tools.forcedToolOpenerSpansAlloc;

pub fn validateToolChoice(val: std.json.Value) Error!ToolChoice {
    diag.clear();
    return normalize.validateToolChoice(val) catch |err| switch (err) {
        error.InvalidArg => error.InvalidArg,
        error.InvalidUtf8 => error.InvalidUtf8,
        error.UnsupportedFeature => error.UnsupportedFeature,
        error.UnsupportedContentPart => error.UnsupportedContentPart,
        error.OutOfMemory => unreachable,
    };
}

pub fn resolveForcedTool(choice: ToolChoice, tools_val: ?std.json.Value) Error!?ForcedTool {
    diag.clear();
    return normalize.resolveForcedTool(choice, tools_val) catch |err| switch (err) {
        error.InvalidArg => error.InvalidArg,
        error.InvalidUtf8 => error.InvalidUtf8,
        error.UnsupportedFeature => error.UnsupportedFeature,
        error.UnsupportedContentPart => error.UnsupportedContentPart,
        error.OutOfMemory => unreachable,
    };
}

pub fn validateTemplateKwargs(val: std.json.Value) error{InvalidArg}!void {
    diag.clear();
    return normalize.validateTemplateKwargs(val);
}

pub fn validateTools(val: std.json.Value) error{InvalidArg}!void {
    diag.clear();
    return normalize.validateTools(val);
}

/// Explicit encoding flags (D5/D6): no defaults so every endpoint states its policy.
pub const EncodeOptions = struct {
    /// Whether to run the tokenizer's post-processor (e.g. BOS/EOS insertion).
    add_special_tokens: bool,
    /// When `false`, special tokens present in input text match as special IDs (e.g. chat prompts).
    /// When `true`, special-token text is encoded as ordinary text (e.g. raw `/v1/completions`).
    encode_special_tokens: bool,
};

var g_log_silenced_mu: std.Io.Mutex = .init;
var g_log_silenced: std.atomic.Value(bool) = .init(false);

fn ensureUpstreamLogSilenced(io: std.Io) void {
    if (g_log_silenced.load(.acquire)) return;
    g_log_silenced_mu.lockUncancelable(io);
    defer g_log_silenced_mu.unlock(io);
    if (!g_log_silenced.load(.monotonic)) {
        mlx_serve_text.log.setLevel(.err);
        g_log_silenced.store(true, .release);
    }
}

pub const NormalizeOptions = normalize.NormalizeOptions;
pub const NormalizedChatRequest = normalize.NormalizedChatRequest;
pub const ChatRawSlices = normalize.ChatRawSlices;

/// Normalize an OpenAI `/v1/chat/completions` JSON request body into canonical
/// template input JSON (D10 single-owner normalizer).
pub fn normalizeChatRequestAlloc(
    allocator: Allocator,
    raw_req_json: []const u8,
) (Error || Allocator.Error)![]u8 {
    const res = try normalizeChatRequestWithOptionsAlloc(allocator, raw_req_json, .{});
    return res.json;
}

/// Normalize an OpenAI `/v1/chat/completions` JSON request body with options (e.g. `allow_images`).
pub fn normalizeChatRequestWithOptionsAlloc(
    allocator: Allocator,
    raw_req_json: []const u8,
    options: NormalizeOptions,
) (Error || Allocator.Error)!NormalizedChatRequest {
    diag.clear();
    return normalize.normalizeChatRequestWithOptionsAlloc(allocator, raw_req_json, options) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidUtf8 => error.InvalidUtf8,
        error.InvalidArg => error.InvalidArg,
        error.UnsupportedFeature => error.UnsupportedFeature,
        error.UnsupportedContentPart => error.UnsupportedContentPart,
    };
}

const DecoderKind = enum {
    byte_level,
    sentencepiece,
};

/// Exact golden-covered Qwen2 / Qwen3-0.6B Split pre-tokenizer regex (`\p{L}+`, no `\p{M}`).
const QWEN2_SPLIT_REGEX =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// Exact golden-covered Qwen3.5-0.8B Split pre-tokenizer regex (`[\p{L}\p{M}]+`).
const QWEN35_SPLIT_REGEX =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

const TokenizerMeta = struct {
    base_vocab_size: u32 = 0,
    post_bos_ids: []u32 = &.{},
    post_eos_ids: []u32 = &.{},
    normalizer_nfc: bool = false,
    normalizer_prepend_always: bool = false,
    normalizer_replace_space: bool = false,
    pretok_digits_individual: bool = false,
    pretok_classic_byte_level: bool = false,
    pretok_add_prefix_space: bool = false,
    /// True when the Split regex is `QWEN2_SPLIT_REGEX` (Qwen2/Qwen3-0.6B),
    /// as distinct from `QWEN35_SPLIT_REGEX` (Qwen3.5).
    pretok_qwen_no_marks: bool = false,
    decoder_kind: DecoderKind = .sentencepiece,
    decoder_replace_metaspace: bool = false,
    decoder_byte_fallback: bool = false,
    decoder_strip_leading_space: bool = false,

    fn deinit(self: *TokenizerMeta, allocator: Allocator) void {
        if (self.post_bos_ids.len > 0) allocator.free(self.post_bos_ids);
        if (self.post_eos_ids.len > 0) allocator.free(self.post_eos_ids);
    }
};

fn expectOptionalBoolField(obj: std.json.ObjectMap, key: []const u8, default_val: bool) Error!bool {
    const val = obj.get(key) orelse return default_val;
    if (val != .bool) {
        diag.setFmt("tokenizer.json field '{s}' must be a boolean", .{key});
        return error.LoadFailed;
    }
    return val.bool;
}

fn expectStringPatternReplace(obj: std.json.ObjectMap, want_pattern: []const u8, want_content: []const u8, stage: []const u8) Error!void {
    const pat = obj.get("pattern") orelse {
        diag.setFmt("unsupported {s} Replace: missing 'pattern'", .{stage});
        return error.UnsupportedFeature;
    };
    const content = obj.get("content") orelse {
        diag.setFmt("unsupported {s} Replace: missing 'content'", .{stage});
        return error.UnsupportedFeature;
    };
    if (pat != .object or content != .string or !std.mem.eql(u8, content.string, want_content)) {
        diag.setFmt("unsupported {s} Replace content or pattern", .{stage});
        return error.UnsupportedFeature;
    }
    const pat_str = pat.object.get("String") orelse {
        diag.setFmt("unsupported {s} Replace pattern (only exact String is supported)", .{stage});
        return error.UnsupportedFeature;
    };
    if (pat_str != .string or !std.mem.eql(u8, pat_str.string, want_pattern)) {
        diag.setFmt("unsupported {s} Replace pattern string", .{stage});
        return error.UnsupportedFeature;
    }
}

/// The `type` of one element of a `Sequence` in `tokenizer.json`.
fn sequenceElementType(element: std.json.ObjectMap, comptime stage: []const u8) Error![]const u8 {
    if (element.get("type")) |t| {
        if (t == .string) return t.string;
    }
    diag.set("tokenizer.json Sequence " ++ stage ++ " element needs a string 'type'");
    return error.LoadFailed;
}

/// Fail-closed validation of `tokenizer.json`'s `normalizer` against the golden-covered table:
/// - `null` (SmolLM2 / synthetic ByteLevel BPE)
/// - `{"type": "NFC"}` (Qwen3-0.6B, Qwen3.5-0.8B)
/// - `{"type": "Sequence", "normalizers": [Prepend("▁"), Replace(String(" ") -> "▁")]}` (TinyLlama-1.1B)
fn validateNormalizer(n: std.json.Value, meta: *TokenizerMeta) Error!void {
    if (n == .null) return;
    if (n != .object) {
        diag.set("tokenizer.json 'normalizer' must be null or an object");
        return error.LoadFailed;
    }
    const t = n.object.get("type") orelse {
        diag.set("tokenizer.json 'normalizer' missing 'type'");
        return error.LoadFailed;
    };
    if (t != .string) {
        diag.set("tokenizer.json 'normalizer.type' must be a string");
        return error.LoadFailed;
    }
    if (std.mem.eql(u8, t.string, "NFC")) {
        meta.normalizer_nfc = true;
        return;
    }
    if (std.mem.eql(u8, t.string, "Sequence")) {
        const subs = n.object.get("normalizers") orelse {
            diag.set("tokenizer.json Sequence normalizer missing 'normalizers'");
            return error.LoadFailed;
        };
        if (subs != .array) {
            diag.set("tokenizer.json Sequence normalizer 'normalizers' must be an array");
            return error.LoadFailed;
        }
        if (subs.array.items.len != 2) {
            diag.set("unsupported tokenizer normalizer Sequence (only [Prepend('▁'), Replace(' ' -> '▁')] is supported)");
            return error.UnsupportedFeature;
        }
        const n0 = subs.array.items[0];
        const n1 = subs.array.items[1];
        if (n0 != .object or n1 != .object) {
            diag.set("tokenizer.json Sequence normalizer elements must be objects");
            return error.LoadFailed;
        }
        const t0 = try sequenceElementType(n0.object, "normalizer");
        const t1 = try sequenceElementType(n1.object, "normalizer");
        if (!std.mem.eql(u8, t0, "Prepend") or !std.mem.eql(u8, t1, "Replace")) {
            diag.set("unsupported tokenizer normalizer Sequence (only [Prepend('▁'), Replace(' ' -> '▁')] is supported)");
            return error.UnsupportedFeature;
        }
        const p = n0.object.get("prepend") orelse {
            diag.set("unsupported Prepend normalizer: missing 'prepend'");
            return error.UnsupportedFeature;
        };
        if (p != .string or !std.mem.eql(u8, p.string, METASPACE_UTF8)) {
            diag.set("unsupported Prepend normalizer (only prepend='▁' is supported)");
            return error.UnsupportedFeature;
        }
        try expectStringPatternReplace(n1.object, " ", METASPACE_UTF8, "normalizer");
        meta.normalizer_prepend_always = true;
        meta.normalizer_replace_space = true;
        return;
    }
    diag.setFmt("unsupported tokenizer normalizer type '{s}'", .{t.string});
    return error.UnsupportedFeature;
}

fn validateByteLevelPreTokenizer(obj: std.json.ObjectMap, want_use_regex: bool) Error!void {
    const add_prefix_space = try expectOptionalBoolField(obj, "add_prefix_space", false);
    if (add_prefix_space) {
        diag.set("unsupported ByteLevel pre_tokenizer with add_prefix_space=true");
        return error.UnsupportedFeature;
    }
    const use_regex = try expectOptionalBoolField(obj, "use_regex", true);
    if (use_regex != want_use_regex) {
        diag.setFmt("unsupported ByteLevel pre_tokenizer use_regex={} (expected {})", .{ use_regex, want_use_regex });
        return error.UnsupportedFeature;
    }
}

/// Fail-closed validation of `tokenizer.json`'s `pre_tokenizer` against the golden-covered table:
/// - `null` (TinyLlama-1.1B / SentencePiece)
/// - `ByteLevel(add_prefix_space=false, use_regex=true)` (GPT-2 classic ByteLevel)
/// - `Sequence([Split(QWEN2_SPLIT_REGEX | QWEN35_SPLIT_REGEX, Isolated, invert=false), ByteLevel(add_prefix_space=false, use_regex=false)])` (Qwen3-0.6B, Qwen3.5-0.8B)
/// - `Sequence([Digits(individual_digits=true), ByteLevel(add_prefix_space=false, use_regex=true)])` (SmolLM2-135M)
fn validatePreTokenizer(pt: std.json.Value, meta: *TokenizerMeta, has_pretokenizer: *bool) Error!void {
    if (pt == .null) return;
    if (pt != .object) {
        diag.set("tokenizer.json 'pre_tokenizer' must be null or an object");
        return error.LoadFailed;
    }
    const t = pt.object.get("type") orelse {
        diag.set("tokenizer.json 'pre_tokenizer' missing 'type'");
        return error.LoadFailed;
    };
    if (t != .string) {
        diag.set("tokenizer.json 'pre_tokenizer.type' must be a string");
        return error.LoadFailed;
    }
    has_pretokenizer.* = true;

    if (std.mem.eql(u8, t.string, "ByteLevel")) {
        try validateByteLevelPreTokenizer(pt.object, true);
        meta.pretok_classic_byte_level = true;
        return;
    }

    if (std.mem.eql(u8, t.string, "Sequence")) {
        const subs = pt.object.get("pretokenizers") orelse {
            diag.set("tokenizer.json Sequence pre_tokenizer missing 'pretokenizers'");
            return error.LoadFailed;
        };
        if (subs != .array) {
            diag.set("tokenizer.json Sequence pre_tokenizer 'pretokenizers' must be an array");
            return error.LoadFailed;
        }
        if (subs.array.items.len != 2) {
            diag.set("unsupported tokenizer pre_tokenizer Sequence length (only [Split, ByteLevel] and [Digits, ByteLevel] are supported)");
            return error.UnsupportedFeature;
        }
        const p0 = subs.array.items[0];
        const p1 = subs.array.items[1];
        if (p0 != .object or p1 != .object) {
            diag.set("tokenizer.json Sequence pre_tokenizer elements must be objects");
            return error.LoadFailed;
        }
        const t0 = try sequenceElementType(p0.object, "pre_tokenizer");
        const t1 = try sequenceElementType(p1.object, "pre_tokenizer");

        if (!std.mem.eql(u8, t1, "ByteLevel")) {
            diag.setFmt("unsupported tokenizer pre_tokenizer Sequence trailing type '{s}'", .{t1});
            return error.UnsupportedFeature;
        }

        if (std.mem.eql(u8, t0, "Split")) {
            const pat = p0.object.get("pattern") orelse {
                diag.set("unsupported Split pre_tokenizer: missing 'pattern'");
                return error.UnsupportedFeature;
            };
            if (pat != .object) {
                diag.set("unsupported Split pre_tokenizer: 'pattern' must be an object");
                return error.UnsupportedFeature;
            }
            const rx = pat.object.get("Regex") orelse {
                diag.set("unsupported Split pre_tokenizer: only exact Regex patterns are supported");
                return error.UnsupportedFeature;
            };
            if (rx != .string) {
                diag.set("unsupported Split pre_tokenizer: 'pattern.Regex' must be a string");
                return error.UnsupportedFeature;
            }
            const behavior = p0.object.get("behavior") orelse {
                diag.set("unsupported Split pre_tokenizer: missing 'behavior'");
                return error.UnsupportedFeature;
            };
            if (behavior != .string or !std.mem.eql(u8, behavior.string, "Isolated")) {
                diag.set("unsupported Split pre_tokenizer behavior (only 'Isolated' is supported)");
                return error.UnsupportedFeature;
            }
            const invert = try expectOptionalBoolField(p0.object, "invert", false);
            if (invert) {
                diag.set("unsupported Split pre_tokenizer with invert=true");
                return error.UnsupportedFeature;
            }
            if (std.mem.eql(u8, rx.string, QWEN2_SPLIT_REGEX)) {
                meta.pretok_qwen_no_marks = true;
            } else if (std.mem.eql(u8, rx.string, QWEN35_SPLIT_REGEX)) {
                meta.pretok_qwen_no_marks = false;
            } else {
                diag.set("unsupported Split pre_tokenizer regex (outside golden-covered Qwen2/Qwen3.5 table)");
                return error.UnsupportedFeature;
            }
            try validateByteLevelPreTokenizer(p1.object, false);
            return;
        }

        if (std.mem.eql(u8, t0, "Digits")) {
            const ind = try expectOptionalBoolField(p0.object, "individual_digits", false);
            if (!ind) {
                diag.set("unsupported Digits pre_tokenizer (only individual_digits=true is supported)");
                return error.UnsupportedFeature;
            }
            try validateByteLevelPreTokenizer(p1.object, true);
            meta.pretok_digits_individual = true;
            meta.pretok_classic_byte_level = true;
            return;
        }

        diag.setFmt("unsupported tokenizer pre_tokenizer Sequence leading type '{s}'", .{t0});
        return error.UnsupportedFeature;
    }

    diag.setFmt("unsupported tokenizer pre_tokenizer type '{s}'", .{t.string});
    return error.UnsupportedFeature;
}

/// Fail-closed validation of `tokenizer.json`'s `decoder` against the golden-covered table:
/// - `ByteLevel` (Qwen3-0.6B, Qwen3.5-0.8B, SmolLM2-135M)
/// - `Sequence([Replace(String("▁") -> " "), ByteFallback, Fuse, Strip(content=" ", start=1, stop=0)])` (TinyLlama-1.1B)
fn validateDecoder(dec: std.json.Value, meta: *TokenizerMeta) Error!void {
    if (dec != .object) {
        diag.set("unsupported tokenizer decoder (must be ByteLevel or golden-covered SentencePiece Sequence)");
        return error.UnsupportedFeature;
    }
    const t = dec.object.get("type") orelse {
        diag.set("tokenizer.json 'decoder' missing 'type'");
        return error.LoadFailed;
    };
    if (t != .string) {
        diag.set("tokenizer.json 'decoder.type' must be a string");
        return error.LoadFailed;
    }
    if (std.mem.eql(u8, t.string, "ByteLevel")) {
        meta.decoder_kind = .byte_level;
        return;
    }
    if (std.mem.eql(u8, t.string, "Sequence")) {
        const subs = dec.object.get("decoders") orelse {
            diag.set("tokenizer.json Sequence decoder missing 'decoders'");
            return error.LoadFailed;
        };
        if (subs != .array) {
            diag.set("tokenizer.json Sequence decoder 'decoders' must be an array");
            return error.LoadFailed;
        }
        if (subs.array.items.len != 4) {
            diag.set("unsupported tokenizer decoder Sequence (only [Replace('▁' -> ' '), ByteFallback, Fuse, Strip(' ', 1, 0)] is supported)");
            return error.UnsupportedFeature;
        }
        const d0 = subs.array.items[0];
        const d1 = subs.array.items[1];
        const d2 = subs.array.items[2];
        const d3 = subs.array.items[3];
        if (d0 != .object or d1 != .object or d2 != .object or d3 != .object) {
            diag.set("tokenizer.json Sequence decoder elements must be objects");
            return error.LoadFailed;
        }
        const t0 = try sequenceElementType(d0.object, "decoder");
        const t1 = try sequenceElementType(d1.object, "decoder");
        const t2 = try sequenceElementType(d2.object, "decoder");
        const t3 = try sequenceElementType(d3.object, "decoder");
        if (!std.mem.eql(u8, t0, "Replace") or
            !std.mem.eql(u8, t1, "ByteFallback") or
            !std.mem.eql(u8, t2, "Fuse") or
            !std.mem.eql(u8, t3, "Strip"))
        {
            diag.set("unsupported tokenizer decoder Sequence (only [Replace('▁' -> ' '), ByteFallback, Fuse, Strip(' ', 1, 0)] is supported)");
            return error.UnsupportedFeature;
        }
        try expectStringPatternReplace(d0.object, METASPACE_UTF8, " ", "decoder");
        const content = d3.object.get("content") orelse {
            diag.set("unsupported Strip decoder: missing 'content'");
            return error.UnsupportedFeature;
        };
        const start = d3.object.get("start") orelse {
            diag.set("unsupported Strip decoder: missing 'start'");
            return error.UnsupportedFeature;
        };
        const stop = d3.object.get("stop") orelse {
            diag.set("unsupported Strip decoder: missing 'stop'");
            return error.UnsupportedFeature;
        };
        if (content != .string or !std.mem.eql(u8, content.string, " ") or
            start != .integer or start.integer != 1 or
            stop != .integer or stop.integer != 0)
        {
            diag.set("unsupported Strip decoder (only content=' ', start=1, stop=0 is supported)");
            return error.UnsupportedFeature;
        }
        meta.decoder_kind = .sentencepiece;
        meta.decoder_replace_metaspace = true;
        meta.decoder_byte_fallback = true;
        meta.decoder_strip_leading_space = true;
        return;
    }
    diag.setFmt("unsupported tokenizer decoder type '{s}'", .{t.string});
    return error.UnsupportedFeature;
}

/// Fail-closed validation of `tokenizer.json`'s `post_processor` against the golden-covered table:
/// - `null` (SmolLM2-135M)
/// - `ByteLevel` (Qwen3-0.6B, Qwen3.5-0.8B)
/// - `TemplateProcessing` with a single `Sequence` (`A`) plus `SpecialToken` entries resolved in `special_tokens` (TinyLlama-1.1B)
fn validatePostProcessor(
    allocator: Allocator,
    pp: std.json.Value,
    bos_out: *std.ArrayList(u32),
    eos_out: *std.ArrayList(u32),
) (Error || Allocator.Error)!void {
    if (pp == .null) return;
    if (pp != .object) {
        diag.set("tokenizer.json 'post_processor' must be null or an object");
        return error.LoadFailed;
    }
    const t = pp.object.get("type") orelse {
        diag.set("tokenizer.json 'post_processor' missing 'type'");
        return error.LoadFailed;
    };
    if (t != .string) {
        diag.set("tokenizer.json 'post_processor.type' must be a string");
        return error.LoadFailed;
    }
    if (std.mem.eql(u8, t.string, "ByteLevel")) return;
    if (!std.mem.eql(u8, t.string, "TemplateProcessing")) {
        diag.setFmt("unsupported tokenizer post_processor type '{s}'", .{t.string});
        return error.UnsupportedFeature;
    }
    const single = pp.object.get("single") orelse {
        diag.set("tokenizer.json TemplateProcessing missing 'single'");
        return error.LoadFailed;
    };
    const specials = pp.object.get("special_tokens") orelse {
        diag.set("tokenizer.json TemplateProcessing missing 'special_tokens'");
        return error.LoadFailed;
    };
    if (single != .array or specials != .object) {
        diag.set("tokenizer.json TemplateProcessing has invalid 'single' or 'special_tokens'");
        return error.LoadFailed;
    }

    var seq_count: usize = 0;
    for (single.array.items) |item| {
        if (item != .object or item.object.count() != 1) {
            diag.set("unsupported TemplateProcessing 'single' item");
            return error.UnsupportedFeature;
        }
        if (item.object.get("Sequence")) |seq_v| {
            if (seq_v != .object) {
                diag.set("unsupported TemplateProcessing Sequence entry");
                return error.UnsupportedFeature;
            }
            if (seq_v.object.get("id")) |sid| {
                if (sid != .string or !std.mem.eql(u8, sid.string, "A")) {
                    diag.set("unsupported TemplateProcessing Sequence id (expected 'A')");
                    return error.UnsupportedFeature;
                }
            }
            seq_count += 1;
            continue;
        }
        if (item.object.get("SpecialToken")) |st| {
            if (st != .object) {
                diag.set("unsupported TemplateProcessing SpecialToken entry");
                return error.UnsupportedFeature;
            }
            const name_val = st.object.get("id") orelse {
                diag.set("TemplateProcessing SpecialToken missing 'id'");
                return error.LoadFailed;
            };
            if (name_val != .string) {
                diag.set("TemplateProcessing SpecialToken 'id' must be a string");
                return error.LoadFailed;
            }
            const spec_entry = specials.object.get(name_val.string) orelse {
                diag.setFmt("TemplateProcessing SpecialToken '{s}' missing from 'special_tokens'", .{name_val.string});
                return error.UnsupportedFeature;
            };
            if (spec_entry != .object) {
                diag.set("TemplateProcessing special_tokens entry must be an object");
                return error.LoadFailed;
            }
            const ids_val = spec_entry.object.get("ids") orelse {
                diag.set("TemplateProcessing special_tokens entry missing 'ids'");
                return error.LoadFailed;
            };
            if (ids_val != .array) {
                diag.set("TemplateProcessing special_tokens 'ids' must be an array");
                return error.LoadFailed;
            }
            const target = if (seq_count == 0) bos_out else eos_out;
            for (ids_val.array.items) |id_val| {
                if (id_val != .integer or id_val.integer < 0 or id_val.integer > std.math.maxInt(u32)) {
                    diag.set("TemplateProcessing special_tokens 'ids' contains non-u32 token ID");
                    return error.LoadFailed;
                }
                try target.append(allocator, @intCast(id_val.integer));
            }
            continue;
        }
        diag.set("unsupported TemplateProcessing 'single' item kind");
        return error.UnsupportedFeature;
    }
    if (seq_count != 1) {
        diag.set("unsupported TemplateProcessing 'single' template (must contain exactly one Sequence)");
        return error.UnsupportedFeature;
    }
}

fn parseAndValidateMeta(
    allocator: Allocator,
    json_bytes: []const u8,
) (Error || Allocator.Error)!TokenizerMeta {
    if (json_bytes.len == 0) {
        diag.set("tokenizer.json input is empty");
        return error.InvalidArg;
    }
    if (!std.unicode.utf8ValidateSlice(json_bytes)) {
        diag.set("tokenizer.json is not valid UTF-8");
        return error.InvalidUtf8;
    }

    var parsed = qsyaml.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NestingTooDeep => {
            diag.set("tokenizer.json exceeds maximum JSON nesting depth (128)");
            return error.LoadFailed;
        },
        else => {
            diag.set("tokenizer.json is not valid JSON");
            return error.LoadFailed;
        },
    };
    defer parsed.deinit();

    if (parsed.value != .object) {
        diag.set("tokenizer.json root must be a JSON object");
        return error.LoadFailed;
    }
    const root = parsed.value.object;
    const model_val = root.get("model") orelse {
        diag.set("tokenizer.json missing required 'model' object");
        return error.LoadFailed;
    };
    if (model_val != .object) {
        diag.set("tokenizer.json 'model' must be a JSON object");
        return error.LoadFailed;
    }
    const model_type_val = model_val.object.get("type") orelse {
        diag.set("tokenizer.json missing required 'model.type'");
        return error.LoadFailed;
    };
    if (model_type_val != .string) {
        diag.set("tokenizer.json 'model.type' must be a string");
        return error.LoadFailed;
    }
    if (!std.mem.eql(u8, model_type_val.string, "BPE")) {
        diag.setFmt("unsupported tokenizer model type '{s}' (only 'BPE' is supported)", .{model_type_val.string});
        return error.UnsupportedFeature;
    }
    if (model_val.object.get("dropout")) |dv| {
        if (dv != .null) {
            diag.set("unsupported tokenizer model.dropout (must be null)");
            return error.UnsupportedFeature;
        }
    }
    if (model_val.object.get("continuing_subword_prefix")) |csp| {
        if (csp != .null and !(csp == .string and csp.string.len == 0)) {
            diag.set("unsupported tokenizer model.continuing_subword_prefix");
            return error.UnsupportedFeature;
        }
    }
    if (model_val.object.get("end_of_word_suffix")) |eow| {
        if (eow != .null and !(eow == .string and eow.string.len == 0)) {
            diag.set("unsupported tokenizer model.end_of_word_suffix");
            return error.UnsupportedFeature;
        }
    }
    if (model_val.object.get("unk_token")) |ut| {
        if (ut != .null and ut != .string) {
            diag.set("tokenizer.json 'model.unk_token' must be null or a string");
            return error.LoadFailed;
        }
    }
    _ = try expectOptionalBoolField(model_val.object, "fuse_unk", false);
    _ = try expectOptionalBoolField(model_val.object, "byte_fallback", false);
    _ = try expectOptionalBoolField(model_val.object, "ignore_merges", false);

    const vocab_val = model_val.object.get("vocab") orelse {
        diag.set("tokenizer.json missing required 'model.vocab' object");
        return error.LoadFailed;
    };
    if (vocab_val != .object) {
        diag.set("tokenizer.json 'model.vocab' must be a JSON object");
        return error.LoadFailed;
    }

    // Validate vocab entries so upstream parser cannot trap on bad types.
    var vit = vocab_val.object.iterator();
    while (vit.next()) |e| {
        if (e.value_ptr.* != .integer or e.value_ptr.integer < 0 or e.value_ptr.integer > std.math.maxInt(u32)) {
            diag.set("tokenizer.json 'model.vocab' contains non-u32 token ID");
            return error.LoadFailed;
        }
    }

    // Validate merges array if present.
    if (model_val.object.get("merges")) |mv| {
        if (mv != .array) {
            diag.set("tokenizer.json 'model.merges' must be an array");
            return error.LoadFailed;
        }
    }

    // Validate added_tokens array and fail closed on unsupported matching modifiers.
    if (root.get("added_tokens")) |at_val| {
        if (at_val != .array) {
            diag.set("tokenizer.json 'added_tokens' must be an array");
            return error.LoadFailed;
        }
        for (at_val.array.items) |item| {
            if (item != .object) {
                diag.set("tokenizer.json 'added_tokens' entry must be an object");
                return error.LoadFailed;
            }
            const id_v = item.object.get("id") orelse {
                diag.set("tokenizer.json 'added_tokens' entry missing 'id'");
                return error.LoadFailed;
            };
            const content_v = item.object.get("content") orelse {
                diag.set("tokenizer.json 'added_tokens' entry missing 'content'");
                return error.LoadFailed;
            };
            if (id_v != .integer or id_v.integer < 0 or id_v.integer > std.math.maxInt(u32) or content_v != .string) {
                diag.set("tokenizer.json 'added_tokens' entry has invalid 'id' or 'content'");
                return error.LoadFailed;
            }
            if (content_v.string.len == 0) {
                diag.set("tokenizer.json 'added_tokens' entry has empty 'content'");
                return error.LoadFailed;
            }
            inline for (.{ "single_word", "lstrip", "rstrip" }) |flag| {
                if (item.object.get(flag)) |fv| {
                    if (fv == .bool and fv.bool) {
                        diag.set("tokenizer.json uses unsupported added_tokens flag: " ++ flag);
                        return error.LoadFailed;
                    }
                }
            }
            if (item.object.get("normalized")) |nv| {
                if (nv == .bool and nv.bool) {
                    diag.set("tokenizer.json uses unsupported added_tokens flag: normalized");
                    return error.UnsupportedFeature;
                }
            }
        }
    }

    var meta: TokenizerMeta = .{
        .base_vocab_size = @intCast(vocab_val.object.count()),
    };
    errdefer meta.deinit(allocator);

    if (root.get("normalizer")) |norm_val| {
        try validateNormalizer(norm_val, &meta);
    }

    var has_pretokenizer = false;
    if (root.get("pre_tokenizer")) |pt_val| {
        try validatePreTokenizer(pt_val, &meta, &has_pretokenizer);
    }

    const dec_val = root.get("decoder") orelse {
        diag.set("unsupported tokenizer without explicit decoder");
        return error.UnsupportedFeature;
    };
    try validateDecoder(dec_val, &meta);

    // Cross-stage family consistency check: only the two golden-covered pipelines are accepted.
    switch (meta.decoder_kind) {
        .byte_level => {
            if (!has_pretokenizer or meta.normalizer_prepend_always or meta.normalizer_replace_space) {
                diag.set("unsupported tokenizer stage combination for ByteLevel decoder");
                return error.UnsupportedFeature;
            }
        },
        .sentencepiece => {
            if (has_pretokenizer or !meta.normalizer_prepend_always or !meta.normalizer_replace_space or meta.normalizer_nfc) {
                diag.set("unsupported tokenizer stage combination for SentencePiece decoder");
                return error.UnsupportedFeature;
            }
        },
    }

    var bos_list: std.ArrayList(u32) = .empty;
    defer bos_list.deinit(allocator);
    var eos_list: std.ArrayList(u32) = .empty;
    defer eos_list.deinit(allocator);
    if (root.get("post_processor")) |pp_val| {
        try validatePostProcessor(allocator, pp_val, &bos_list, &eos_list);
    }
    if (bos_list.items.len > 0) meta.post_bos_ids = try bos_list.toOwnedSlice(allocator);
    if (eos_list.items.len > 0) meta.post_eos_ids = try eos_list.toOwnedSlice(allocator);

    return meta;
}

/// What the first bytes of a text are: a `complete` character, the start of one that more bytes can complete
/// (`open`), or bytes that no character starts with (`broken`, the maximal subpart of WHATWG / Rust).
pub const FirstUtf8 = struct { len: usize, state: enum { complete, open, broken } };

/// Reads the first character of `bytes`, which is not empty.
pub fn firstUtf8(bytes: []const u8) FirstUtf8 {
    const b0 = bytes[0];
    const len: usize = switch (b0) {
        0x00...0x7F => 1,
        0xC2...0xDF => 2,
        0xE0...0xEF => 3,
        0xF0...0xF4 => 4,
        else => return .{ .len = 1, .state = .broken },
    };
    for (1..len) |i| {
        if (i == bytes.len) return .{ .len = i, .state = .open };
        var low: u8 = 0x80;
        var high: u8 = 0xBF;
        // The second byte rules out long forms, surrogates and values after U+10FFFF.
        if (i == 1) switch (b0) {
            0xE0 => low = 0xA0,
            0xED => high = 0x9F,
            0xF0 => low = 0x90,
            0xF4 => high = 0x8F,
            else => {},
        };
        if (bytes[i] < low or bytes[i] > high) return .{ .len = i, .state = .broken };
    }
    return .{ .len = len, .state = .complete };
}

/// WHATWG / Rust `String::from_utf8_lossy` maximal-subpart U+FFFD replacement.
/// Preserves valid UTF-8 byte runs verbatim and replaces each maximal invalid
/// prefix with a single U+FFFD (matching HF `tokenizers-0.22.1`).
pub fn utf8LossyAlloc(allocator: Allocator, bytes: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try appendUtf8Lossy(allocator, &out, bytes);
    return out.toOwnedSlice(allocator);
}

/// `utf8LossyAlloc` at the end of `out`.
pub fn appendUtf8Lossy(allocator: Allocator, out: *std.ArrayList(u8), bytes: []const u8) Allocator.Error!void {
    try out.ensureUnusedCapacity(allocator, bytes.len);
    if (std.unicode.utf8ValidateSlice(bytes)) return out.appendSliceAssumeCapacity(bytes);
    var i: usize = 0;
    while (i < bytes.len) {
        const first = firstUtf8(bytes[i..]);
        try out.appendSlice(allocator, if (first.state == .complete) bytes[i..][0..first.len] else REPLACEMENT_UTF8);
        i += first.len;
    }
}

fn decodeCodepointAt(text: []const u8, pos: usize) struct { cp: u21, len: usize } {
    const b = text[pos];
    if (b < 0x80) return .{ .cp = b, .len = 1 };
    const n = std.unicode.utf8ByteSequenceLength(b) catch return .{ .cp = b, .len = 1 };
    if (pos + n > text.len) return .{ .cp = b, .len = 1 };
    const cp = std.unicode.utf8Decode(text[pos .. pos + n]) catch return .{ .cp = b, .len = 1 };
    return .{ .cp = cp, .len = n };
}

fn isGpt2Letter(cp: u21) bool {
    return mlx_serve_text.tokenizer.isLetter(cp);
}

fn isGpt2Digit(cp: u21) bool {
    return mlx_serve_text.tokenizer.isDigit(cp);
}

fn isGpt2Ws(cp: u21) bool {
    return mlx_serve_text.tokenizer.isWhitespaceCp(cp);
}

/// Classic GPT-2 `ByteLevel(use_regex=true)` pre-tokenizer:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn classicByteLevelPreTokenize(
    allocator: Allocator,
    text: []const u8,
    pieces: *std.ArrayList([]const u8),
) Allocator.Error!void {
    var i: usize = 0;
    while (i < text.len) {
        const start = i;

        // 1. Exact case-sensitive English contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (text[i] == '\'' and i + 1 < text.len) {
            const c1 = text[i + 1];
            if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
                i += 2;
                try pieces.append(allocator, text[start..i]);
                continue;
            }
            if (i + 2 < text.len) {
                const c2 = text[i + 2];
                if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                    i += 3;
                    try pieces.append(allocator, text[start..i]);
                    continue;
                }
            }
        }

        // 2. ` ?\p{L}+`
        {
            const p = if (text[i] == ' ') i + 1 else i;
            if (p < text.len and isGpt2Letter(decodeCodepointAt(text, p).cp)) {
                var j = p;
                while (j < text.len) {
                    const c = decodeCodepointAt(text, j);
                    if (!isGpt2Letter(c.cp)) break;
                    j += c.len;
                }
                i = j;
                try pieces.append(allocator, text[start..i]);
                continue;
            }
        }

        // 3. ` ?\p{N}+`
        {
            const p = if (text[i] == ' ') i + 1 else i;
            if (p < text.len and isGpt2Digit(decodeCodepointAt(text, p).cp)) {
                var j = p;
                while (j < text.len) {
                    const c = decodeCodepointAt(text, j);
                    if (!isGpt2Digit(c.cp)) break;
                    j += c.len;
                }
                i = j;
                try pieces.append(allocator, text[start..i]);
                continue;
            }
        }

        // 4. ` ?[^\s\p{L}\p{N}]+`
        {
            const p = if (text[i] == ' ') i + 1 else i;
            if (p < text.len) {
                const first = decodeCodepointAt(text, p);
                if (!isGpt2Ws(first.cp) and !isGpt2Letter(first.cp) and !isGpt2Digit(first.cp)) {
                    var j = p + first.len;
                    while (j < text.len) {
                        const c = decodeCodepointAt(text, j);
                        if (isGpt2Ws(c.cp) or isGpt2Letter(c.cp) or isGpt2Digit(c.cp)) break;
                        j += c.len;
                    }
                    i = j;
                    try pieces.append(allocator, text[start..i]);
                    continue;
                }
            }
        }

        // 5. `\s+(?!\S)` and 6. `\s+`
        if (isGpt2Ws(decodeCodepointAt(text, i).cp)) {
            var j = i;
            var last = i;
            while (j < text.len) {
                const c = decodeCodepointAt(text, j);
                if (!isGpt2Ws(c.cp)) break;
                last = j;
                j += c.len;
            }
            if (j < text.len and last > i) {
                i = last;
            } else {
                i = j;
            }
            try pieces.append(allocator, text[start..i]);
            continue;
        }

        // Fallback (unreachable for valid UTF-8).
        const c = decodeCodepointAt(text, i);
        i += c.len;
        try pieces.append(allocator, text[start..i]);
    }
}

/// Unicode 11.0-17.0 combining-mark and Gurung-Khema / Kirat-Rai ranges that
/// `mlx-serve`'s Unicode 17.0 `nfc_table.zig` assigns non-zero CCC or compositions to,
/// whereas HF `tokenizers-0.22.1` (`unicode-normalization 0.1.24`, Unicode 10.0)
/// leaves untouched as starter barriers.
const HF_NFC_BARRIER_RANGES = [_][2]u21{
    .{ 0x07FD, 0x07FD },   .{ 0x0897, 0x089F },   .{ 0x08CA, 0x08D3 },   .{ 0x09FE, 0x09FE },
    .{ 0x0C3C, 0x0C3C },   .{ 0x0D3B, 0x0D3C },   .{ 0x0EBA, 0x0EBA },   .{ 0x1715, 0x1715 },
    .{ 0x1ABF, 0x1ADD },   .{ 0x1AE0, 0x1AEB },   .{ 0x1DF6, 0x1DFA },   .{ 0xA82C, 0xA82C },
    .{ 0x10D24, 0x10D27 }, .{ 0x10D69, 0x10D6D }, .{ 0x10EAB, 0x10EAC }, .{ 0x10EFA, 0x10EFB },
    .{ 0x10EFD, 0x10EFF }, .{ 0x10F46, 0x10F50 }, .{ 0x10F82, 0x10F85 }, .{ 0x11070, 0x11070 },
    .{ 0x1133B, 0x1133B }, .{ 0x113CE, 0x113D0 }, .{ 0x1145E, 0x1145E }, .{ 0x11839, 0x1183A },
    .{ 0x1193D, 0x1193E }, .{ 0x11943, 0x11943 }, .{ 0x119E0, 0x119E0 }, .{ 0x11A34, 0x11A34 },
    .{ 0x11A47, 0x11A47 }, .{ 0x11A99, 0x11A99 }, .{ 0x11D42, 0x11D42 }, .{ 0x11D44, 0x11D45 },
    .{ 0x11D97, 0x11D97 }, .{ 0x11F41, 0x11F42 }, .{ 0x1611E, 0x16129 }, .{ 0x1612F, 0x1612F },
    .{ 0x16D63, 0x16D6A }, .{ 0x16FF0, 0x16FF1 }, .{ 0x1E08F, 0x1E08F }, .{ 0x1E130, 0x1E136 },
    .{ 0x1E2AE, 0x1E2AE }, .{ 0x1E2EC, 0x1E2EF }, .{ 0x1E4EC, 0x1E4EF }, .{ 0x1E5EE, 0x1E5EF },
    .{ 0x1E6E3, 0x1E6E3 }, .{ 0x1E6E6, 0x1E6E6 }, .{ 0x1E6EE, 0x1E6EF }, .{ 0x1E6F5, 0x1E6F5 },
};

fn isHfNfcBarrier(cp: u21) bool {
    if (cp < 0x07FD) return false;
    var lo: usize = 0;
    var hi: usize = HF_NFC_BARRIER_RANGES.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (cp < HF_NFC_BARRIER_RANGES[mid][0]) {
            hi = mid;
        } else if (cp > HF_NFC_BARRIER_RANGES[mid][1]) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

fn nfcNormalizeSlice(allocator: Allocator, s: []const u8) (Error || Allocator.Error)!?[]u8 {
    return mlx_serve_text.nfc.normalize(allocator, s) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => {
            diag.set("NFC normalization failed");
            return error.EncodeFailed;
        },
    };
}

/// NFC normalization matching HF `tokenizers-0.22.1` exactly, delegating to
/// `mlx_serve_text.nfc.normalize` around the Unicode 11-17 barrier codepoints.
/// Returns `null` when `text` is already normalized (zero allocations on ASCII).
fn nfcNormalizeHfCompat(allocator: Allocator, text: []const u8) (Error || Allocator.Error)!?[]u8 {
    // Fast scan: check if any non-ASCII byte exists, and whether any barrier exists.
    var has_non_ascii = false;
    var has_barrier = false;
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] < 0x80) {
            i += 1;
            continue;
        }
        has_non_ascii = true;
        const c = decodeCodepointAt(text, i);
        if (isHfNfcBarrier(c.cp)) {
            has_barrier = true;
            break;
        }
        i += c.len;
    }
    if (!has_non_ascii) return null;
    if (!has_barrier) return nfcNormalizeSlice(allocator, text);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, text.len);
    var seg_start: usize = 0;
    var pos: usize = 0;
    while (pos < text.len) {
        if (text[pos] < 0x80) {
            pos += 1;
            continue;
        }
        const c = decodeCodepointAt(text, pos);
        if (isHfNfcBarrier(c.cp)) {
            if (pos > seg_start) {
                const seg = text[seg_start..pos];
                const norm = try nfcNormalizeSlice(allocator, seg);
                defer if (norm) |n| allocator.free(n);
                try out.appendSlice(allocator, norm orelse seg);
            }
            try out.appendSlice(allocator, text[pos .. pos + c.len]);
            pos += c.len;
            seg_start = pos;
        } else {
            pos += c.len;
        }
    }
    if (seg_start < text.len) {
        const seg = text[seg_start..];
        const norm = try nfcNormalizeSlice(allocator, seg);
        defer if (norm) |n| allocator.free(n);
        try out.appendSlice(allocator, norm orelse seg);
    }
    return try out.toOwnedSlice(allocator);
}

/// Qwen2/Qwen3-0.6B Split pre-tokenizer (`\p{L}+` without `\p{M}`):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwenNoMarksPreTokenize(
    allocator: Allocator,
    text: []const u8,
    digit_group: u8,
    pieces: *std.ArrayList([]const u8),
) Allocator.Error!void {
    var i: usize = 0;
    while (i < text.len) {
        const start = i;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (text[i] == '\'' and i + 1 < text.len) {
            const c1 = std.ascii.toLower(text[i + 1]);
            if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
                i += 2;
                try pieces.append(allocator, text[start..i]);
                continue;
            }
            if (i + 2 < text.len) {
                const c2 = std.ascii.toLower(text[i + 2]);
                if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                    i += 3;
                    try pieces.append(allocator, text[start..i]);
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        {
            const c0 = decodeCodepointAt(text, i);
            var matched_end: ?usize = null;
            if (!isGpt2Letter(c0.cp) and !isGpt2Digit(c0.cp) and text[i] != '\r' and text[i] != '\n') {
                const after = i + c0.len;
                if (after < text.len and isGpt2Letter(decodeCodepointAt(text, after).cp)) {
                    var j = after;
                    while (j < text.len) {
                        const c = decodeCodepointAt(text, j);
                        if (!isGpt2Letter(c.cp)) break;
                        j += c.len;
                    }
                    matched_end = j;
                }
            }
            if (matched_end == null and isGpt2Letter(c0.cp)) {
                var j = i + c0.len;
                while (j < text.len) {
                    const c = decodeCodepointAt(text, j);
                    if (!isGpt2Letter(c.cp)) break;
                    j += c.len;
                }
                matched_end = j;
            }
            if (matched_end) |end| {
                i = end;
                try pieces.append(allocator, text[start..i]);
                continue;
            }
        }

        // 3. \p{N} (up to digit_group)
        if (isGpt2Digit(decodeCodepointAt(text, i).cp)) {
            i += decodeCodepointAt(text, i).len;
            var taken: u8 = 1;
            while (taken < digit_group and i < text.len) : (taken += 1) {
                const c = decodeCodepointAt(text, i);
                if (!isGpt2Digit(c.cp)) break;
                i += c.len;
            }
            try pieces.append(allocator, text[start..i]);
            continue;
        }

        // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        {
            const p = if (text[i] == ' ') i + 1 else i;
            if (p < text.len) {
                const first = decodeCodepointAt(text, p);
                if (!isGpt2Ws(first.cp) and !isGpt2Letter(first.cp) and !isGpt2Digit(first.cp)) {
                    var j = p + first.len;
                    while (j < text.len) {
                        const c = decodeCodepointAt(text, j);
                        if (isGpt2Ws(c.cp) or isGpt2Letter(c.cp) or isGpt2Digit(c.cp)) break;
                        j += c.len;
                    }
                    while (j < text.len and (text[j] == '\r' or text[j] == '\n')) j += 1;
                    i = j;
                    try pieces.append(allocator, text[start..i]);
                    continue;
                }
            }
        }

        // 5. `\s*[\r\n]+`
        {
            var j = i;
            var nl_end: ?usize = null;
            while (j < text.len) {
                const c = decodeCodepointAt(text, j);
                if (!isGpt2Ws(c.cp)) break;
                j += c.len;
                if (c.cp == '\r' or c.cp == '\n') nl_end = j;
            }
            if (nl_end) |end| {
                i = end;
                try pieces.append(allocator, text[start..i]);
                continue;
            }
        }

        // 6. `\s+(?!\S)` and 7. `\s+`
        if (isGpt2Ws(decodeCodepointAt(text, i).cp)) {
            var j = i;
            var last = i;
            while (j < text.len) {
                const c = decodeCodepointAt(text, j);
                if (!isGpt2Ws(c.cp)) break;
                last = j;
                j += c.len;
            }
            i = if (j < text.len and last > i) last else j;
            try pieces.append(allocator, text[start..i]);
            continue;
        }

        const c = decodeCodepointAt(text, i);
        i += c.len;
        try pieces.append(allocator, text[start..i]);
    }
}

/// Strict HF BPE merge for byte-level pieces: unlike `mlx-serve`'s `bpeMergeInto` fallback
/// (which re-encodes missing symbols' UTF-8 bytes), matches HF `tokenizers-0.22.1` when
/// `unk_token == null` and `byte_fallback == false` (omits unknown symbols, e.g. SmolLM2).
fn bpeMergeStrictInto(
    tok: *const UpstreamTok,
    allocator: Allocator,
    input: []const u8,
    out: *std.ArrayList(u32),
) Allocator.Error!void {
    if (input.len == 0) return;
    if (tok.ignore_merges) {
        if (tok.vocab.get(input)) |id| {
            try out.append(allocator, id);
            return;
        }
    }

    const Node = struct {
        sym: []const u8,
        prev: i32,
        next: i32,
        ver: u32,
        id: u32,
    };
    const no_id = std.math.maxInt(u32);
    const Cand = struct {
        rank: u32,
        left: u32,
        right: u32,
        lver: u32,
        rver: u32,
        merged: u32,
        fn less(a: @This(), b: @This()) bool {
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.left < b.left;
        }
    };
    const MinHeap = struct {
        items: std.ArrayList(Cand) = .empty,
        fn deinit(self: *@This(), a: Allocator) void {
            self.items.deinit(a);
        }
        fn push(self: *@This(), a: Allocator, c: Cand) Allocator.Error!void {
            try self.items.append(a, c);
            var k = self.items.items.len - 1;
            while (k > 0) {
                const p = (k - 1) / 2;
                if (!Cand.less(self.items.items[k], self.items.items[p])) break;
                std.mem.swap(Cand, &self.items.items[k], &self.items.items[p]);
                k = p;
            }
        }
        fn pop(self: *@This()) ?Cand {
            if (self.items.items.len == 0) return null;
            const top = self.items.items[0];
            const last = self.items.pop().?;
            if (self.items.items.len > 0) {
                self.items.items[0] = last;
                var k: usize = 0;
                const n = self.items.items.len;
                while (true) {
                    var best = k;
                    const l = 2 * k + 1;
                    const r = 2 * k + 2;
                    if (l < n and Cand.less(self.items.items[l], self.items.items[best])) best = l;
                    if (r < n and Cand.less(self.items.items[r], self.items.items[best])) best = r;
                    if (best == k) break;
                    std.mem.swap(Cand, &self.items.items[k], &self.items.items[best]);
                    k = best;
                }
            }
            return top;
        }
    };

    var nodes: std.ArrayList(Node) = .empty;
    defer nodes.deinit(allocator);

    // Build initial symbol list matching HF `BPE::merge_word`: drop unknown symbols
    // (or map to `unk_id` with `fuse_unk`) BEFORE running BPE merges so remaining
    // symbols become adjacent and merge identically to HF `tokenizers-0.22.1`.
    var idx: usize = 0;
    while (idx < input.len) {
        const char_len = std.unicode.utf8ByteSequenceLength(input[idx]) catch 1;
        const end = @min(idx + char_len, input.len);
        const sym = input[idx..end];
        idx = end;
        const tok_id: u32 = tok.vocab.get(sym) orelse blk: {
            if (tok.unk_id) |unk| {
                if (tok.fuse_unk and nodes.items.len > 0 and nodes.items[nodes.items.len - 1].id == unk) {
                    continue;
                }
                break :blk unk;
            }
            continue;
        };
        const i: i32 = @intCast(nodes.items.len);
        if (i > 0) nodes.items[@intCast(i - 1)].next = i;
        try nodes.append(allocator, .{
            .sym = tok.id_to_token.get(tok_id) orelse sym,
            .prev = i - 1,
            .next = -1,
            .ver = 0,
            .id = tok_id,
        });
    }

    var heap: MinHeap = .{};
    defer heap.deinit(allocator);

    const pushCand = struct {
        fn f(t: *const UpstreamTok, a: Allocator, h: *MinHeap, ns: []const Node, l: u32, r: u32) Allocator.Error!void {
            if (t.id_merges) |m| {
                const got = m.get(@as(u64, ns[l].id) << 32 | ns[r].id) orelse return;
                return h.push(a, .{ .rank = got.rank, .left = l, .right = r, .lver = ns[l].ver, .rver = ns[r].ver, .merged = got.id });
            }
            if (t.merge_ranks.get(.{ .left = ns[l].sym, .right = ns[r].sym })) |rank| {
                var cat_buf: [512]u8 = undefined;
                const merged_id: u32 = if (ns[l].sym.len + ns[r].sym.len <= cat_buf.len) blk: {
                    @memcpy(cat_buf[0..ns[l].sym.len], ns[l].sym);
                    @memcpy(cat_buf[ns[l].sym.len .. ns[l].sym.len + ns[r].sym.len], ns[r].sym);
                    break :blk t.vocab.get(cat_buf[0 .. ns[l].sym.len + ns[r].sym.len]) orelse no_id;
                } else no_id;
                if (merged_id != no_id) {
                    return h.push(a, .{ .rank = rank, .left = l, .right = r, .lver = ns[l].ver, .rver = ns[r].ver, .merged = merged_id });
                }
            }
        }
    }.f;

    if (nodes.items.len > 1) {
        for (0..nodes.items.len - 1) |j| {
            try pushCand(tok, allocator, &heap, nodes.items, @intCast(j), @intCast(j + 1));
        }
    }

    while (heap.pop()) |c| {
        const ns = nodes.items;
        if (ns[c.left].ver != c.lver or ns[c.right].ver != c.rver) continue;
        ns[c.left].id = c.merged;
        ns[c.left].sym = tok.id_to_token.get(c.merged) orelse ns[c.left].sym;
        ns[c.left].ver += 1;
        ns[c.right].ver += 1;
        ns[c.left].next = ns[c.right].next;
        if (ns[c.right].next >= 0) ns[@intCast(ns[c.right].next)].prev = @intCast(c.left);
        if (ns[c.left].prev >= 0) try pushCand(tok, allocator, &heap, ns, @intCast(ns[c.left].prev), c.left);
        if (ns[c.left].next >= 0) try pushCand(tok, allocator, &heap, ns, c.left, @intCast(ns[c.left].next));
    }

    var cur: i32 = if (nodes.items.len > 0) 0 else -1;
    while (cur >= 0) : (cur = nodes.items[@intCast(cur)].next) {
        try out.append(allocator, nodes.items[@intCast(cur)].id);
    }
}

fn encodeByteLevelPieceStrict(
    tok: *const UpstreamTok,
    allocator: Allocator,
    piece: []const u8,
    out: *std.ArrayList(u32),
) Allocator.Error!void {
    var mapped: std.ArrayList(u8) = .empty;
    defer mapped.deinit(allocator);
    try mapped.ensureTotalCapacity(allocator, piece.len * 2);

    var utf8_buf: [4]u8 = undefined;
    for (piece) |b| {
        const cp = tok.byte_to_unicode[b];
        const n = std.unicode.utf8Encode(cp, &utf8_buf) catch unreachable;
        mapped.appendSliceAssumeCapacity(utf8_buf[0..n]);
    }
    try bpeMergeStrictInto(tok, allocator, mapped.items, out);
}

fn encodeClassicByteLevelSegment(
    tok: *const UpstreamTok,
    allocator: Allocator,
    text: []const u8,
    digits_individual: bool,
    add_prefix_space: bool,
    out: *std.ArrayList(u32),
) Allocator.Error!void {
    if (text.len == 0) return;

    var prefixed: ?[]u8 = null;
    defer if (prefixed) |p| allocator.free(p);
    const work_text: []const u8 = if (add_prefix_space and text[0] != ' ') blk: {
        const buf = try allocator.alloc(u8, text.len + 1);
        buf[0] = ' ';
        @memcpy(buf[1..], text);
        prefixed = buf;
        break :blk buf;
    } else text;

    var pieces: std.ArrayList([]const u8) = .empty;
    defer pieces.deinit(allocator);

    if (digits_individual) {
        // HF `Digits(individual_digits=true)`: isolate each individual `\p{N}` codepoint
        // before running `ByteLevel(use_regex=true)` on each resulting split.
        var pos: usize = 0;
        var run_start: usize = 0;
        while (pos < work_text.len) {
            const c = decodeCodepointAt(work_text, pos);
            if (isGpt2Digit(c.cp)) {
                if (pos > run_start) {
                    try classicByteLevelPreTokenize(allocator, work_text[run_start..pos], &pieces);
                }
                try pieces.append(allocator, work_text[pos .. pos + c.len]);
                pos += c.len;
                run_start = pos;
            } else {
                pos += c.len;
            }
        }
        if (run_start < work_text.len) {
            try classicByteLevelPreTokenize(allocator, work_text[run_start..], &pieces);
        }
    } else {
        try classicByteLevelPreTokenize(allocator, work_text, &pieces);
    }

    for (pieces.items) |piece| {
        try encodeByteLevelPieceStrict(tok, allocator, piece, out);
    }
}

pub const Origin = UpstreamTemplate.Origin;
pub const SpanRun = UpstreamTemplate.Run;

/// Rendered chat prompt paired with per-byte `Origin` spans (`.template` vs `.input`/`.assistant`)
/// so `Tokenizer.encodeSpansAlloc` recognizes special/control tokens ONLY in template-emitted bytes.
pub const RenderedSpans = struct {
    bytes: []u8,
    origin: Origin = .template,
    runs: []SpanRun = &.{},
    /// Where the generation prompt starts in `bytes`. The part before it is what the next turn of
    /// the conversation repeats. 0 means unknown, see `RenderOptions.find_generation_prompt`.
    generation_prompt_at: usize = 0,
    /// Image URIs extracted from multimodal message content parts (in message order) when
    /// `RenderOptions.allow_images` is `true`. Empty for text-only requests.
    image_urls: [][]u8 = &.{},

    pub fn deinit(self: *RenderedSpans, allocator: Allocator) void {
        allocator.free(self.bytes);
        if (self.runs.len > 0) allocator.free(self.runs);
        for (self.image_urls) |u| allocator.free(u);
        if (self.image_urls.len > 0) allocator.free(self.image_urls);
        self.* = undefined;
    }

    pub fn asUpstreamStr(self: *const RenderedSpans) UpstreamTemplate.Str {
        return .{
            .bytes = self.bytes,
            .origin = self.origin,
            .runs = self.runs,
        };
    }
};

pub const RenderOptions = struct {
    /// Renders the template a second time, without the generation prompt, to fill in
    /// `RenderedSpans.generation_prompt_at`. It stays 0 if the two texts differ earlier.
    find_generation_prompt: bool = false,
    /// Accept `image_url` / `image` content parts during D10 normalization and populate
    /// `RenderedSpans.image_urls`.
    allow_images: bool = false,
    /// Rewrite message role `"developer"` to `"system"` during normalization.
    developer_as_system: bool = false,
};

fn isAllAsciiWhitespace(bytes: []const u8) bool {
    if (bytes.len == 0) return false;
    for (bytes) |b| {
        switch (b) {
            ' ', '\t', '\n', '\r', 0x0b, 0x0c => {},
            else => return false,
        }
    }
    return true;
}

pub const Tokenizer = struct {
    allocator: Allocator,
    inner: UpstreamTok,
    /// Shallow copy of `inner` whose `special_tokens` / `special_index` hold ONLY
    /// `special: false` added tokens (used when `encode_special_tokens == true`).
    /// Never double-frees `inner`'s shared maps or `string_slab`.
    non_special_view: UpstreamTok,
    /// Shallow copy of `inner` with EMPTY `special_tokens` / `special_index`, used by
    /// `encodeSpansAlloc` to encode plain text segments without re-matching any blocked
    /// special or template-control added token.
    plain_view: UpstreamTok,
    flagged_special_ids: std.AutoHashMapUnmanaged(u32, void),
    added_token_ids: std.AutoHashMapUnmanaged(u32, void),
    meta: TokenizerMeta,
    total_vocab_size: u32,

    pub fn openJsonBytes(io: std.Io, allocator: Allocator, json_bytes: []const u8) (Error || Allocator.Error)!Tokenizer {
        diag.clear();
        ensureUpstreamLogSilenced(io);

        var meta = try parseAndValidateMeta(allocator, json_bytes);
        errdefer meta.deinit(allocator);

        var inner = UpstreamLoad.parseTokenizerContent(io, allocator, json_bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.set("failed to parse tokenizer.json");
                return error.LoadFailed;
            },
        };
        errdefer inner.deinit();

        // Handle NFC in `quicktok` (`nfcNormalizeHfCompat`) so upstream does not apply
        // Unicode 17.0 CCC reordering ahead of our HF-compatible barrier segmentation.
        if (meta.normalizer_nfc) {
            inner.nfc = false;
        }

        // Cross-check upstream parsed model family against our validated golden-covered decoder kind.
        const expected_tok_type: @TypeOf(inner.tok_type) = switch (meta.decoder_kind) {
            .byte_level => .byte_level_bpe,
            .sentencepiece => .sentencepiece_bpe,
        };
        if (inner.tok_type != expected_tok_type) {
            diag.set("upstream tokenizer type disagrees with validated golden-covered pipeline");
            return error.UnsupportedFeature;
        }

        var flagged_special_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
        errdefer flagged_special_ids.deinit(allocator);
        try flagged_special_ids.ensureTotalCapacity(allocator, @intCast(inner.flagged_specials.len));
        for (inner.flagged_specials) |fs| {
            flagged_special_ids.putAssumeCapacity(fs.id, {});
        }

        var added_token_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
        errdefer added_token_ids.deinit(allocator);
        try added_token_ids.ensureTotalCapacity(allocator, @intCast(inner.special_tokens.count()));

        var non_special_tokens = std.StringHashMap(u32).init(allocator);
        errdefer non_special_tokens.deinit();
        var sit = inner.special_tokens.iterator();
        while (sit.next()) |e| {
            const id = e.value_ptr.*;
            added_token_ids.putAssumeCapacity(id, {});
            if (!flagged_special_ids.contains(id)) {
                try non_special_tokens.put(e.key_ptr.*, id);
            }
        }

        // Guarantee `inner.special_index` is always populated so `encodeSpansAlloc` never
        // dereferences a null index regardless of tokenizer pipeline.
        if (inner.special_index == null) {
            inner.special_index = try UpstreamTok.SpecialIndex.init(allocator, &inner.special_tokens);
        }

        var non_special_index = try UpstreamTok.SpecialIndex.init(allocator, &non_special_tokens);
        errdefer non_special_index.deinit(allocator);

        var non_special_view = inner;
        non_special_view.special_tokens = non_special_tokens;
        non_special_view.special_index = non_special_index;

        var plain_tokens = std.StringHashMap(u32).init(allocator);
        errdefer plain_tokens.deinit();
        var plain_index = try UpstreamTok.SpecialIndex.init(allocator, &plain_tokens);
        errdefer plain_index.deinit(allocator);

        var plain_view = inner;
        plain_view.special_tokens = plain_tokens;
        plain_view.special_index = plain_index;

        return .{
            .allocator = allocator,
            .total_vocab_size = @intCast(inner.id_to_token.count()),
            .inner = inner,
            .non_special_view = non_special_view,
            .plain_view = plain_view,
            .flagged_special_ids = flagged_special_ids,
            .added_token_ids = added_token_ids,
            .meta = meta,
        };
    }

    /// Open a tokenizer directly from an in-memory GGUF v2/v3 binary image using
    /// `quickformats.GgufFile` (metadata-only parse with bounded KV/byte caps, no second GGUF parser).
    pub fn openGgufBytes(io: std.Io, allocator: Allocator, gguf_bytes: []const u8) (Error || Allocator.Error)!Tokenizer {
        diag.clear();
        ensureUpstreamLogSilenced(io);
        var gf = quickformats.GgufFile.parseMetadataBufferWithOptions(allocator, gguf_bytes, gguf_loader.GGUF_METADATA_PARSE_OPTS) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.setFmt("failed to parse GGUF metadata ({s})", .{@errorName(err)});
                return error.LoadFailed;
            },
        };
        defer gf.deinit();
        return openFromParsedGguf(io, allocator, &gf);
    }

    /// Open a tokenizer directly from a `.gguf` file on disk using `quickformats.GgufFile.openMetadata`.
    pub fn openGgufFile(io: std.Io, allocator: Allocator, gguf_path: []const u8) !Tokenizer {
        diag.clear();
        ensureUpstreamLogSilenced(io);
        var gf = quickformats.GgufFile.openMetadata(allocator, gguf_path, gguf_loader.GGUF_METADATA_PARSE_OPTS) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.setFmt("failed to open GGUF metadata ({s})", .{@errorName(err)});
                return error.LoadFailed;
            },
        };
        defer gf.deinit();
        return openFromParsedGguf(io, allocator, &gf);
    }

    fn openFromParsedGguf(io: std.Io, allocator: Allocator, gf: *const quickformats.GgufFile) (Error || Allocator.Error)!Tokenizer {
        const json_bytes = try gguf_loader.synthesizeTokenizerJsonAlloc(allocator, gf);
        defer allocator.free(json_bytes);
        return openJsonBytes(io, allocator, json_bytes);
    }

    /// Open `<model_dir>/tokenizer.json` via `fsopen` (`.typed` dir anchor + `.entry` read,
    /// supporting HF Hub snapshot blob symlinks while enforcing `MAX_TOKENIZER_JSON_BYTES`).
    /// Without `tokenizer.json` it reads `tiktoken.model` with `tokenizer_config.json` (#2079), and without that the
    /// tokenizer metadata of the `.gguf` file in `<model_dir>` via `quickformats.GgufFile` (#1661).
    pub fn openModelDir(io: std.Io, allocator: Allocator, model_dir: []const u8) !Tokenizer {
        var md = try ModelDir.open(allocator, model_dir);
        defer md.deinit();
        if (try readOptionalEntry(allocator, md.dir.fd, "tokenizer.json", MAX_TOKENIZER_JSON_BYTES)) |raw| {
            defer allocator.free(raw);
            return openJsonBytes(io, allocator, raw);
        }
        if (try readOptionalEntry(allocator, md.dir.fd, "tiktoken.model", quickformats.tiktoken.MAX_BYTES)) |ranks| {
            defer allocator.free(ranks);
            try md.readJson();
            const json_bytes = try tiktoken_loader.tokenizerJsonAlloc(allocator, ranks, md.config);
            defer allocator.free(json_bytes);
            return openJsonBytes(io, allocator, json_bytes);
        }
        return openFromParsedGguf(io, allocator, (try md.openGguf()) orelse return error.NotFound);
    }

    pub fn deinit(self: *Tokenizer) void {
        if (self.plain_view.special_index) |*idx| idx.deinit(self.allocator);
        self.plain_view.special_tokens.deinit();
        if (self.non_special_view.special_index) |*idx| idx.deinit(self.allocator);
        self.non_special_view.special_tokens.deinit();
        self.flagged_special_ids.deinit(self.allocator);
        self.added_token_ids.deinit(self.allocator);
        self.meta.deinit(self.allocator);
        self.inner.deinit();
        self.* = undefined;
    }

    pub const AddedToken = struct {
        id: u32,
        content: []const u8,
        special: bool,
    };

    /// Return every added token registered in this tokenizer (borrowed `content` slices valid
    /// for the lifetime of `self`; caller owns the returned slice).
    pub fn addedTokensAlloc(self: *const Tokenizer, allocator: Allocator) Allocator.Error![]AddedToken {
        var out: std.ArrayList(AddedToken) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, self.inner.special_tokens.count());
        var it = self.inner.special_tokens.iterator();
        while (it.next()) |e| {
            const id = e.value_ptr.*;
            out.appendAssumeCapacity(.{
                .id = id,
                .content = e.key_ptr.*,
                .special = self.flagged_special_ids.contains(id),
            });
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn vocabSize(self: *const Tokenizer, with_added_tokens: bool) u32 {
        return if (with_added_tokens) self.total_vocab_size else self.meta.base_vocab_size;
    }

    fn encodePlainSegment(
        self: *const Tokenizer,
        tok: *const UpstreamTok,
        allocator: Allocator,
        segment_in: []const u8,
        at_start: bool,
        out: *std.ArrayList(u32),
    ) (Error || Allocator.Error)!void {
        if (segment_in.len == 0) return;

        const nfc_owned: ?[]u8 = if (self.meta.normalizer_nfc)
            try nfcNormalizeHfCompat(allocator, segment_in)
        else
            null;
        defer if (nfc_owned) |n| allocator.free(n);
        const segment = nfc_owned orelse segment_in;

        // 1. Classic GPT-2 ByteLevel(use_regex=true) (SmolLM2 / standalone ByteLevel).
        if (self.meta.pretok_classic_byte_level) {
            return encodeClassicByteLevelSegment(
                tok,
                allocator,
                segment,
                self.meta.pretok_digits_individual,
                self.meta.pretok_add_prefix_space,
                out,
            );
        }

        // 2. Qwen2/Qwen3-0.6B Split regex (`\p{L}+` without `\p{M}`).
        if (self.meta.pretok_qwen_no_marks and tok.tok_type == .byte_level_bpe) {
            var pieces: std.ArrayList([]const u8) = .empty;
            defer pieces.deinit(allocator);
            try qwenNoMarksPreTokenize(allocator, segment, tok.digit_group, &pieces);
            for (pieces.items) |piece| {
                try encodeByteLevelPieceStrict(tok, allocator, piece, out);
            }
            return;
        }

        // 3. SentencePiece normalizer `Sequence[Prepend("▁"), Replace(" " -> "▁")]` (TinyLlama).
        if (tok.tok_type == .sentencepiece_bpe and self.meta.normalizer_prepend_always) {
            var prep: std.ArrayList(u8) = .empty;
            defer prep.deinit(allocator);
            try prep.ensureTotalCapacity(allocator, METASPACE_UTF8.len + segment.len);
            prep.appendSliceAssumeCapacity(METASPACE_UTF8);
            prep.appendSliceAssumeCapacity(segment);
            const ids = try tok.encodeSentencePiece(allocator, prep.items, at_start);
            defer allocator.free(ids);
            try out.appendSlice(allocator, ids);
            return;
        }

        // 4. Default upstream path (Qwen3.5 Split + ByteLevel, Metaspace, WordPiece).
        const ids = switch (tok.tok_type) {
            .sentencepiece_bpe => try tok.encodeSentencePiece(allocator, segment, at_start),
            else => tok.encode(allocator, segment) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    diag.set("tokenizer encode failed");
                    return error.EncodeFailed;
                },
            },
        };
        defer allocator.free(ids);
        try out.appendSlice(allocator, ids);
    }

    pub fn encodeAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        text: []const u8,
        opts: EncodeOptions,
    ) (Error || Allocator.Error)![]u32 {
        diag.clear();
        if (!std.unicode.utf8ValidateSlice(text)) {
            diag.set("encode input is not valid UTF-8");
            return error.InvalidUtf8;
        }

        const view: *const UpstreamTok = if (opts.encode_special_tokens) &self.non_special_view else &self.inner;
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        if (opts.add_special_tokens and self.meta.post_bos_ids.len > 0) {
            try out.appendSlice(allocator, self.meta.post_bos_ids);
        }

        if (text.len > 0) {
            const needs_segment_hook = self.meta.normalizer_nfc or
                self.meta.pretok_classic_byte_level or
                self.meta.pretok_qwen_no_marks or
                self.meta.normalizer_prepend_always;
            if (!needs_segment_hook) {
                const body = view.encode(allocator, text) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {
                        diag.set("tokenizer encode failed");
                        return error.EncodeFailed;
                    },
                };
                defer allocator.free(body);
                try out.appendSlice(allocator, body);
            } else {
                // Split around active added tokens (`view.special_index`), then run
                // our exact segment encoder on each non-empty plain segment.
                const index = &view.special_index.?;
                var pos: usize = 0;
                var seg_start: usize = 0;
                while (pos < text.len) {
                    if (index.longestAt(text[pos..])) |m| {
                        if (pos > seg_start) {
                            try self.encodePlainSegment(view, allocator, text[seg_start..pos], seg_start == 0, &out);
                        }
                        try out.append(allocator, m.id);
                        pos += m.bytes.len;
                        seg_start = pos;
                    } else {
                        pos += 1;
                    }
                }
                if (seg_start < text.len) {
                    try self.encodePlainSegment(view, allocator, text[seg_start..], seg_start == 0, &out);
                }
            }
        }

        if (opts.add_special_tokens and self.meta.post_eos_ids.len > 0) {
            try out.appendSlice(allocator, self.meta.post_eos_ids);
        }

        return out.toOwnedSlice(allocator);
    }

    /// Origin-aware chat prompt encoder (#1617):
    /// - `.template`: all added tokens (`special: true` and `special: false`) are recognized.
    /// - `.assistant`: `special: true` tokens stay blocked; `special: false` added tokens
    ///   (e.g. `<think>`, `</think>`, `<tool_call>`) keep their token IDs for multi-turn /
    ///   prefix-cache parity.
    /// - `.input` or mixed-origin boundary spans: ALL `special: true` tokens and ALL
    ///   non-whitespace `special: false` added tokens are encoded as plain literal subwords;
    ///   only non-special all-ASCII-whitespace added tokens (e.g. `"\n\n"`) match.
    ///
    /// Requires `opts.encode_special_tokens == false` (fails closed with `error.InvalidArg`
    /// otherwise; use `encodeAlloc` for raw flat text).
    pub fn encodeSpansAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        spans: *const RenderedSpans,
        opts: EncodeOptions,
    ) (Error || Allocator.Error)![]u32 {
        diag.clear();
        const text = spans.bytes;
        if (!std.unicode.utf8ValidateSlice(text)) {
            diag.set("encode input is not valid UTF-8");
            return error.InvalidUtf8;
        }
        if (opts.encode_special_tokens) {
            diag.set("encodeSpansAlloc requires encode_special_tokens=false (use encodeAlloc for raw flat text)");
            return error.InvalidArg;
        }

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        if (opts.add_special_tokens and self.meta.post_bos_ids.len > 0) {
            try out.appendSlice(allocator, self.meta.post_bos_ids);
        }

        if (text.len > 0) {
            const index = &self.inner.special_index.?;
            const str = spans.asUpstreamStr();
            var cursor: usize = 0;
            var pos: usize = 0;
            var seg_start: usize = 0;
            while (pos < text.len) {
                var matched: ?UpstreamTok.SpecialIndex.Cand = null;
                // Narrow via `longestAt` (O(longest * log specials) even on large `<`-prefixed
                // placeholder buckets), walking strictly shorter prefixes only when a longer
                // match is rejected by origin policy.
                var max_len: usize = text.len - pos;
                while (max_len > 0) {
                    const cand = index.longestAt(text[pos .. pos + max_len]) orelse break;
                    const span_origin = str.originOfFrom(&cursor, pos, pos + cand.bytes.len);
                    const is_special = self.flagged_special_ids.contains(cand.id);
                    const is_ordinary_ws = !is_special and isAllAsciiWhitespace(cand.bytes);
                    const allow_token: bool = if (span_origin) |orig| switch (orig) {
                        .template => true,
                        .assistant => !is_special,
                        .input => is_ordinary_ws,
                    } else is_ordinary_ws;
                    if (allow_token) {
                        matched = cand;
                        break;
                    }
                    max_len = cand.bytes.len - 1;
                }
                if (matched) |m| {
                    if (pos > seg_start) {
                        try self.encodePlainSegment(&self.plain_view, allocator, text[seg_start..pos], seg_start == 0, &out);
                    }
                    try out.append(allocator, m.id);
                    pos += m.bytes.len;
                    seg_start = pos;
                } else {
                    pos += 1;
                }
            }
            if (seg_start < text.len) {
                try self.encodePlainSegment(&self.plain_view, allocator, text[seg_start..], seg_start == 0, &out);
            }
        }

        if (opts.add_special_tokens and self.meta.post_eos_ids.len > 0) {
            try out.appendSlice(allocator, self.meta.post_eos_ids);
        }

        return out.toOwnedSlice(allocator);
    }

    /// Number of `tokens` before the generation prompt of `spans`, where `tokens` is the result of
    /// `encodeSpansAlloc` for `spans`. Encodes only the generation prompt. Returns 0 if its start is
    /// unknown or not the start of a token.
    pub fn tokensBeforeGenerationPrompt(
        self: *const Tokenizer,
        allocator: Allocator,
        spans: *const RenderedSpans,
        tokens: []const u32,
    ) (Error || Allocator.Error)!usize {
        const at = spans.generation_prompt_at;
        if (at == 0 or at >= spans.bytes.len) return 0;
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();
        const tail = try spans.asUpstreamStr().slice(aa, at, spans.bytes.len);
        const tail_spans: RenderedSpans = .{
            .bytes = try aa.dupe(u8, tail.bytes),
            .origin = tail.origin,
            .runs = try aa.dupe(SpanRun, tail.runs),
        };
        const tail_tokens = try self.encodeSpansAlloc(aa, &tail_spans, .{ .add_special_tokens = false, .encode_special_tokens = false });
        if (tail_tokens.len == 0 or !std.mem.endsWith(u32, tokens, tail_tokens)) return 0;
        return tokens.len - tail_tokens.len;
    }

    fn appendByteLevelToken(self: *const Tokenizer, allocator: Allocator, out: *std.ArrayList(u8), raw: []const u8) Allocator.Error!void {
        var i: usize = 0;
        while (i < raw.len) {
            if (raw[i] < 0x80) {
                try out.append(allocator, self.inner.unicode_to_byte.get(raw[i]) orelse raw[i]);
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(raw[i]) catch 1;
            const end = @min(i + cp_len, raw.len);
            const cp = std.unicode.utf8Decode(raw[i..end]) catch {
                try out.append(allocator, raw[i]);
                i += 1;
                continue;
            };
            if (self.inner.unicode_to_byte.get(cp)) |byte| {
                try out.append(allocator, byte);
            } else {
                try out.appendSlice(allocator, raw[i..end]);
            }
            i = end;
        }
    }

    fn appendReplaceMetaspace(allocator: Allocator, out: *std.ArrayList(u8), raw: []const u8) Allocator.Error!void {
        var i: usize = 0;
        while (i < raw.len) {
            if (i + 2 < raw.len and raw[i] == 0xE2 and raw[i + 1] == 0x96 and raw[i + 2] == 0x81) {
                try out.append(allocator, ' ');
                i += 3;
            } else {
                try out.append(allocator, raw[i]);
                i += 1;
            }
        }
    }

    /// What `appendTokenText` appended.
    pub const TokenText = enum {
        /// Nothing: the token is unknown, or special and skipped. It does not end a row of byte tokens.
        none,
        /// The byte of a SentencePiece byte token such as `<0x0A>`.
        byte,
        /// The text of any other token. For ByteLevel it can end inside a character.
        text,
    };

    /// Appends what one token adds to a decoded text. The one place that turns a token into bytes.
    pub fn appendTokenText(
        self: *const Tokenizer,
        allocator: Allocator,
        out: *std.ArrayList(u8),
        id: u32,
        skip_special_tokens: bool,
    ) Allocator.Error!TokenText {
        if (skip_special_tokens and self.flagged_special_ids.contains(id)) return .none;
        const token = self.inner.id_to_token.get(id) orelse return .none;
        // An added token is literal text.
        if (self.added_token_ids.contains(id)) {
            try out.appendSlice(allocator, token);
            return .text;
        }
        switch (self.meta.decoder_kind) {
            .byte_level => try self.appendByteLevelToken(allocator, out, token),
            .sentencepiece => {
                if (self.meta.decoder_byte_fallback) {
                    if (UpstreamLoad.byteTokenValue(token)) |b| {
                        try out.append(allocator, b);
                        return .byte;
                    }
                }
                if (self.meta.decoder_replace_metaspace) {
                    try appendReplaceMetaspace(allocator, out, token);
                } else {
                    try out.appendSlice(allocator, token);
                }
            },
        }
        return .text;
    }

    pub fn decodeAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        ids: []const u32,
        skip_special_tokens: bool,
    ) (Error || Allocator.Error)![]u8 {
        diag.clear();
        if (ids.len == 0) return allocator.alloc(u8, 0);

        switch (self.meta.decoder_kind) {
            .byte_level => {
                // HF ByteLevel decoder: added tokens emit literal text; normal vocab
                // tokens reverse-map through `unicode_to_byte`, then the fused byte
                // stream is decoded with lossy UTF-8 (maximal-subpart U+FFFD).
                var raw_bytes: std.ArrayList(u8) = .empty;
                defer raw_bytes.deinit(allocator);
                for (ids) |id| _ = try self.appendTokenText(allocator, &raw_bytes, id, skip_special_tokens);
                return utf8LossyAlloc(allocator, raw_bytes.items);
            },
            .sentencepiece => {
                var fused: std.ArrayList(u8) = .empty;
                defer fused.deinit(allocator);
                var pending_bytes: std.ArrayList(u8) = .empty;
                defer pending_bytes.deinit(allocator);
                var token_text: std.ArrayList(u8) = .empty;
                defer token_text.deinit(allocator);

                for (ids) |id| {
                    token_text.clearRetainingCapacity();
                    switch (try self.appendTokenText(allocator, &token_text, id, skip_special_tokens)) {
                        .none => {},
                        .byte => try pending_bytes.appendSlice(allocator, token_text.items),
                        .text => {
                            // Every other token ends the run of bytes, an added token too.
                            try flushByteFallbackRun(allocator, &fused, &pending_bytes);
                            try fused.appendSlice(allocator, token_text.items);
                        },
                    }
                }
                try flushByteFallbackRun(allocator, &fused, &pending_bytes);

                const start: usize = if (self.meta.decoder_strip_leading_space and fused.items.len > 0 and fused.items[0] == ' ') 1 else 0;
                return utf8LossyAlloc(allocator, fused.items[start..]);
            },
        }
    }

    /// Decode a single vocabulary token ID into its exact raw byte sequence without
    /// lossy UTF-8 replacement (unlike `decodeAlloc`). Returns `null` if `id` is not
    /// in the tokenizer vocabulary.
    pub fn decodeTokenRawBytesAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        id: u32,
    ) Allocator.Error!?[]u8 {
        diag.clear();
        var raw: std.ArrayList(u8) = .empty;
        errdefer raw.deinit(allocator);
        if (try self.appendTokenText(allocator, &raw, id, false) == .none) return null;
        return try raw.toOwnedSlice(allocator);
    }

    pub fn idToTokenAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        id: u32,
    ) (Error || Allocator.Error)!?[]u8 {
        diag.clear();
        const tok = self.inner.id_to_token.get(id) orelse return null;
        return try allocator.dupe(u8, tok);
    }

    /// Look up the exact token ID for a special/added or base-vocabulary token string.
    /// Returns `null` when `text` is not a single token in this tokenizer.
    pub fn tokenToId(self: *const Tokenizer, text: []const u8) ?u32 {
        if (self.inner.special_tokens.get(text)) |id| return id;
        return self.inner.vocab.get(text);
    }

    /// Return `true` iff `id` is flagged `special: true` in `tokenizer.json`.
    pub fn isSpecialToken(self: *const Tokenizer, id: u32) bool {
        return self.flagged_special_ids.contains(id);
    }

    pub fn newDecodeStream(
        self: *const Tokenizer,
        skip_special_tokens: bool,
    ) Error!DecodeStream {
        diag.clear();
        return DecodeStream.init(self.allocator, self, skip_special_tokens);
    }
};

fn flushByteFallbackRun(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    pending: *std.ArrayList(u8),
) Allocator.Error!void {
    if (std.unicode.utf8ValidateSlice(pending.items)) {
        try out.appendSlice(allocator, pending.items);
    } else {
        // Match HF `ByteFallback` decoder: invalid UTF-8 run emits U+FFFD per byte.
        for (pending.items) |_| try out.appendSlice(allocator, REPLACEMENT_UTF8);
    }
    pending.clearRetainingCapacity();
}

pub const DecodeStream = decode_stream.DecodeStream;

/// Sets the last error for a tokenizer or template file that cannot be read: its name, the reason and the limit (#1880).
fn noteReadError(name: []const u8, max_bytes: usize, err: fsopen.Error) void {
    if (err == error.TooLarge) {
        diag.setFmt("{s} is larger than the limit of {d} MiB", .{ name, max_bytes / (1024 * 1024) });
    } else {
        diag.setFmt("cannot read {s} ({s})", .{ name, @errorName(err) });
    }
}

/// Reads a file of the model directory. Null if there is no such file.
fn readOptionalEntry(
    allocator: Allocator,
    dir_fd: std.posix.fd_t,
    name: []const u8,
    max_bytes: usize,
) !?[]u8 {
    return fsopen.readAlloc(allocator, dir_fd, name, .{
        .source = .entry,
        .max_bytes = max_bytes,
    }) catch |err| switch (err) {
        error.NotFound => null,
        else => {
            noteReadError(name, max_bytes, err);
            return err;
        },
    };
}

/// Reads a template file the user named, for example with `--chat-template`.
fn readTemplateFile(allocator: Allocator, path: []const u8) ![]u8 {
    return fsopen.readAlloc(allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = MAX_TEMPLATE_BYTES,
    }) catch |err| {
        noteReadError(path, MAX_TEMPLATE_BYTES, err);
        return err;
    };
}

fn openOptionalSubdir(
    allocator: Allocator,
    dir_fd: std.posix.fd_t,
    name: []const u8,
) !?fsopen.Dir {
    return fsopen.openDir(allocator, dir_fd, name, .{
        .source = .entry,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        error.NotFound, error.NotDir => null,
        else => {
            noteReadError(name, 0, err);
            return err;
        },
    };
}

fn isSafeVariantName(name: []const u8) bool {
    if (name.len == 0 or std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    for (name) |c| {
        if (c == '/' or c == '\\' or c == 0) return false;
    }
    return true;
}

fn isNonEmptySpecialToken(val: std.json.Value) bool {
    return switch (val) {
        .string => |s| s.len > 0,
        .object => |obj| blk: {
            const content = obj.get("content") orelse break :blk false;
            break :blk content == .string and content.string.len > 0;
        },
        .array => |arr| arr.items.len > 0,
        else => false,
    };
}

fn copySpecialTokensFromObject(
    allocator: Allocator,
    dst: *std.json.ObjectMap,
    src: std.json.ObjectMap,
) Allocator.Error!void {
    for (SPECIAL_TOKEN_KEYS) |key| {
        if (src.get(key)) |val| {
            if (isNonEmptySpecialToken(val)) {
                try dst.put(allocator, key, val);
            }
        }
    }
}

fn extractTemplateFromConfig(
    cfg_obj: std.json.ObjectMap,
    variant_name: ?[]const u8,
) error{ TemplateNotFound, InvalidTokenizerConfig }![]const u8 {
    const field = cfg_obj.get("chat_template") orelse return error.TemplateNotFound;
    const is_default = variant_name == null or std.mem.eql(u8, variant_name.?, "default");
    return switch (field) {
        .null => error.TemplateNotFound,
        .string => |s| if (is_default) s else error.TemplateNotFound,
        .array => |arr| {
            const want = variant_name orelse "default";
            for (arr.items) |item| {
                if (item != .object) return error.InvalidTokenizerConfig;
                const name_val = item.object.get("name") orelse continue;
                const tpl_val = item.object.get("template") orelse continue;
                if (name_val == .string and tpl_val == .string and std.mem.eql(u8, name_val.string, want)) {
                    return tpl_val.string;
                }
            }
            return error.TemplateNotFound;
        },
        else => error.InvalidTokenizerConfig,
    };
}

fn parseSpecialTokensJson(
    arena: Allocator,
    special_tokens_json: ?[]const u8,
) (Error || Allocator.Error)!std.json.ObjectMap {
    var out: std.json.ObjectMap = .empty;
    const raw = special_tokens_json orelse return out;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return out;
    if (!std.unicode.utf8ValidateSlice(raw)) {
        diag.set("special_tokens_json is not valid UTF-8");
        return error.InvalidUtf8;
    }
    const parsed = qsyaml.json.parseFromSliceLeaky(std.json.Value, arena, trimmed, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NestingTooDeep => {
            diag.set("special_tokens_json exceeds maximum JSON nesting depth (128)");
            return error.InvalidArg;
        },
        else => {
            diag.set("invalid special_tokens_json");
            return error.InvalidArg;
        },
    };
    if (parsed != .object) {
        diag.set("special_tokens_json must be a JSON object");
        return error.InvalidArg;
    }
    var it = parsed.object.iterator();
    while (it.next()) |e| {
        const k = try arena.dupe(u8, e.key_ptr.*);
        switch (e.value_ptr.*) {
            .string => |s| {
                if (s.len > 0) {
                    try out.put(arena, k, .{ .string = try arena.dupe(u8, s) });
                }
            },
            .object => |inner| {
                if (inner.get("content")) |cv| {
                    if (cv == .string and cv.string.len > 0) {
                        try out.put(arena, k, .{ .string = try arena.dupe(u8, cv.string) });
                    }
                }
            },
            .array => |arr| {
                if (arr.items.len > 0) {
                    try out.put(arena, k, .{ .array = arr });
                }
            },
            else => {},
        }
    }
    return out;
}

/// The one place that decides whether a fact about a model comes from its Hugging Face files or from its GGUF (#1799).
/// - Tokenizer: `tokenizer.json`, else `tiktoken.model`, else the GGUF.
/// - Chat templates: all from the Hugging Face files if they have any, else all from the GGUF.
/// - Special tokens: from the JSON files. The GGUF fills in what is missing if the template came from it, or if the
///   JSON files give none.
/// The GGUF is opened at most once, and only when one of these needs it.
const ModelDir = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    dir: fsopen.Dir,
    config: ?std.json.ObjectMap = null,
    specials: std.json.ObjectMap = .empty,
    gguf: ?quickformats.GgufFile = null,
    template_from_gguf: bool = false,
    notice: []const u8 = "",

    fn open(allocator: Allocator, model_dir: []const u8) !ModelDir {
        diag.clear();
        const dir = fsopen.openDir(allocator, fsopen.CWD, model_dir, .{ .source = .typed, .max_bytes = 0 }) catch |err| {
            noteReadError(model_dir, 0, err);
            return err;
        };
        return .{ .allocator = allocator, .arena = .init(allocator), .dir = dir };
    }

    fn deinit(self: *ModelDir) void {
        if (self.gguf) |*gf| gf.deinit();
        self.arena.deinit();
        self.dir.close();
    }

    fn readJson(self: *ModelDir) !void {
        const aa = self.arena.allocator();
        for ([_][]const u8{ "special_tokens_map.json", "tokenizer_config.json" }) |name| {
            const raw = (try readOptionalEntry(aa, self.dir.fd, name, MAX_CONFIG_JSON_BYTES)) orelse continue;
            const parsed = qsyaml.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{}) catch |err| {
                switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.NestingTooDeep => diag.setFmt("{s} exceeds maximum nesting depth ({d})", .{ name, MAX_JSON_NESTING_DEPTH }),
                    else => diag.setFmt("{s} is not valid JSON", .{name}),
                }
                return error.InvalidTokenizerConfig;
            };
            if (parsed != .object) {
                diag.setFmt("{s} must be a JSON object", .{name});
                return error.InvalidTokenizerConfig;
            }
            try copySpecialTokensFromObject(aa, &self.specials, parsed.object);
            // The last file is the config, which also overrides the tokens of the first.
            if (std.mem.eql(u8, name, "tokenizer_config.json")) self.config = parsed.object;
        }
    }

    fn openGguf(self: *ModelDir) !?*const quickformats.GgufFile {
        if (self.gguf == null) {
            const name = (try gguf_loader.findGgufEntryAlloc(self.allocator, self.dir.fd)) orelse return null;
            defer self.allocator.free(name);
            self.gguf = quickformats.GgufFile.openMetadataAt(self.allocator, self.dir.fd, name, gguf_loader.GGUF_METADATA_PARSE_OPTS) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    diag.setFmt("failed to open GGUF metadata '{s}' ({s})", .{ name, @errorName(err) });
                    return error.LoadFailed;
                },
            };
        }
        return &self.gguf.?;
    }

    fn hfTemplate(self: *ModelDir, name: []const u8) !?[]const u8 {
        const aa = self.arena.allocator();
        if (std.mem.eql(u8, name, "default")) {
            if (try readOptionalEntry(aa, self.dir.fd, "chat_template.jinja", MAX_TEMPLATE_BYTES)) |t| return t;
        } else if (try openOptionalSubdir(self.allocator, self.dir.fd, "additional_chat_templates")) |sub_const| {
            var sub = sub_const;
            defer sub.close();
            const file = try std.fmt.allocPrint(aa, "additional_chat_templates/{s}.jinja", .{name});
            const found = readOptionalEntry(aa, sub.fd, std.fs.path.basename(file), MAX_TEMPLATE_BYTES) catch |err| {
                noteReadError(file, MAX_TEMPLATE_BYTES, err);
                return err;
            };
            if (found) |t| return t;
        }
        return extractTemplateFromConfig(self.config orelse return null, name) catch |err| switch (err) {
            error.TemplateNotFound => null,
            error.InvalidTokenizerConfig => {
                diag.set("tokenizer_config.json: 'chat_template' must be a string or an array of objects with 'name' and 'template'");
                return err;
            },
        };
    }

    /// The names of all Hugging Face templates, for the error text.
    fn hfTemplateNames(self: *ModelDir) ![]const u8 {
        const aa = self.arena.allocator();
        var names: std.ArrayList(u8) = .empty;
        if (try self.hfTemplate("default") != null) try names.appendSlice(aa, "default");
        if (try openOptionalSubdir(self.allocator, self.dir.fd, "additional_chat_templates")) |sub_const| {
            var sub = sub_const;
            defer sub.close();
            var it = try fsopen.iterate(self.allocator, sub.fd);
            defer it.deinit();
            while (try it.next()) |ent| {
                if (ent.kind == .directory or !std.mem.endsWith(u8, ent.name, ".jinja")) continue;
                try names.print(aa, "{s}{s}", .{ if (names.items.len > 0) ", " else "", ent.name[0 .. ent.name.len - ".jinja".len] });
            }
        }
        const field = (self.config orelse return names.items).get("chat_template") orelse return names.items;
        if (field == .array) for (field.array.items) |item| {
            const n = if (item == .object) item.object.get("name") orelse continue else continue;
            if (n != .string or std.mem.eql(u8, n.string, "default")) continue;
            try names.print(aa, "{s}{s}", .{ if (names.items.len > 0) ", " else "", n.string });
        };
        return names.items;
    }

    /// Valid until `deinit`.
    fn template(self: *ModelDir, name: []const u8) ![]const u8 {
        if (try self.hfTemplate(name)) |t| return t;
        const names = try self.hfTemplateNames();
        if (names.len > 0) {
            diag.setFmt("no chat template '{s}'; the model directory has: {s}", .{ name, names });
            return error.TemplateNotFound;
        }
        const gf = (try self.openGguf()) orelse return error.TemplateNotFound;
        self.template_from_gguf = true;
        return gguf_loader.extractChatTemplateFromGguf(self.allocator, gf, name);
    }

    fn fillSpecialTokens(self: *ModelDir, tpl: []const u8) !void {
        if (!self.template_from_gguf and self.specials.count() > 0) return;
        self.fillFromGguf() catch |err| {
            if (err == error.OutOfMemory or self.template_from_gguf) return err;
            // Without `tokenizer.json` the GGUF is the model, so a bad one is an error.
            var f = fsopen.openFile(self.allocator, self.dir.fd, "tokenizer.json", .{ .source = .entry, .max_bytes = MAX_TOKENIZER_JSON_BYTES }) catch return err;
            f.close();
            const aa = self.arena.allocator();
            var missing: std.ArrayList(u8) = .empty;
            for ([_][]const u8{ "bos_token", "eos_token" }) |key| {
                // The GGUF can fail after it gave a token.
                if (self.specials.contains(key) or std.mem.indexOf(u8, tpl, key) == null) continue;
                try missing.print(aa, "{s}{s}", .{ if (missing.items.len > 0) ", " else "", key });
            }
            if (missing.items.len == 0) return;
            self.notice = try std.fmt.allocPrint(aa, "no {s}: chat requests with this template can fail ({s})", .{ missing.items, diag.slice() });
        };
    }

    fn fillFromGguf(self: *ModelDir) !void {
        const gf = (try self.openGguf()) orelse return;
        try gguf_loader.fillSpecialTokensFromGguf(self.arena.allocator(), gf, &self.specials);
    }
};

pub const Template = struct {
    allocator: Allocator,
    compiled: UpstreamTemplate.Template,
    specials_arena: std.heap.ArenaAllocator,
    special_tokens: std.json.ObjectMap,
    source_bytes: []const u8,
    /// What will not work with this template, for the user at the start. Empty if nothing.
    notice: []const u8 = "",

    /// Raw Jinja2 template source owned by `Template` (used by `forcedToolOpenerAlloc`).
    pub fn sourceBytes(self: *const Template) []const u8 {
        return self.source_bytes;
    }

    /// Compile a Jinja2 chat template with optional special-token JSON globals.
    /// Enforces non-empty input, the 1 MiB size cap (`MAX_TEMPLATE_BYTES`), valid UTF-8,
    /// and the underlying `mlx_serve_text` engine's own syntax/runtime limits (including
    /// native `{% generation %}` blocks).
    pub fn open(
        allocator: Allocator,
        template_bytes: []const u8,
        special_tokens_json: ?[]const u8,
    ) (Error || Allocator.Error)!Template {
        diag.clear();
        if (template_bytes.len == 0) {
            diag.set("template is empty");
            return error.InvalidArg;
        }
        if (template_bytes.len > MAX_TEMPLATE_BYTES) {
            diag.set("template exceeds 1 MiB limit");
            return error.InvalidArg;
        }
        if (!std.unicode.utf8ValidateSlice(template_bytes)) {
            diag.set("template is not valid UTF-8");
            return error.InvalidUtf8;
        }

        var specials_arena = std.heap.ArenaAllocator.init(allocator);
        errdefer specials_arena.deinit();
        const special_tokens = try parseSpecialTokensJson(specials_arena.allocator(), special_tokens_json);
        const source_bytes = try specials_arena.allocator().dupe(u8, template_bytes);

        var t_diag: UpstreamTemplate.Diagnostic = .{};
        const compiled = UpstreamTemplate.Template.compile(allocator, template_bytes, &t_diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.set(t_diag.message());
                return error.LoadFailed;
            },
        };

        return .{
            .allocator = allocator,
            .compiled = compiled,
            .specials_arena = specials_arena,
            .special_tokens = special_tokens,
            .source_bytes = source_bytes,
        };
    }

    /// Open a caller-supplied template file (e.g. `--chat-template <path>`) via `fsopen`.
    pub fn openFile(
        allocator: Allocator,
        template_path: []const u8,
        special_tokens_json: ?[]const u8,
    ) !Template {
        const raw = try readTemplateFile(allocator, template_path);
        defer allocator.free(raw);
        return open(allocator, raw, special_tokens_json);
    }

    /// Open a chat template directly from an in-memory GGUF v2/v3 binary image using
    /// `quickformats.GgufFile` (metadata-only parse with bounded KV/byte caps, no second GGUF parser).
    pub fn openGgufBytes(
        allocator: Allocator,
        gguf_bytes: []const u8,
        variant_name: ?[]const u8,
    ) TemplateLoadError!Template {
        diag.clear();
        if (variant_name) |v| {
            if (!isSafeVariantName(v)) return error.InvalidArg;
        }
        var gf = quickformats.GgufFile.parseMetadataBufferWithOptions(allocator, gguf_bytes, gguf_loader.GGUF_METADATA_PARSE_OPTS) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.setFmt("failed to parse GGUF metadata ({s})", .{@errorName(err)});
                return error.LoadFailed;
            },
        };
        defer gf.deinit();
        return openFromParsedGguf(allocator, &gf, variant_name);
    }

    /// Open a chat template directly from a `.gguf` file on disk using `quickformats.GgufFile.openMetadata`.
    pub fn openGgufFile(
        allocator: Allocator,
        gguf_path: []const u8,
        variant_name: ?[]const u8,
    ) TemplateLoadError!Template {
        diag.clear();
        if (variant_name) |v| {
            if (!isSafeVariantName(v)) return error.InvalidArg;
        }
        var gf = quickformats.GgufFile.openMetadata(allocator, gguf_path, gguf_loader.GGUF_METADATA_PARSE_OPTS) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.setFmt("failed to open GGUF metadata ({s})", .{@errorName(err)});
                return error.LoadFailed;
            },
        };
        defer gf.deinit();
        return openFromParsedGguf(allocator, &gf, variant_name);
    }

    fn openFromParsedGguf(
        allocator: Allocator,
        gf: *const quickformats.GgufFile,
        variant_name: ?[]const u8,
    ) TemplateLoadError!Template {
        const tpl_bytes = try gguf_loader.extractChatTemplateFromGguf(allocator, gf, variant_name);
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();
        var specials: std.json.ObjectMap = .empty;
        try gguf_loader.fillSpecialTokensFromGguf(aa, gf, &specials);
        const sp_json: ?[]u8 = if (specials.count() > 0)
            try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = specials }, .{})
        else
            null;
        defer if (sp_json) |j| allocator.free(j);
        return open(allocator, tpl_bytes, sp_json);
    }

    /// Open a caller-supplied template file (`--chat-template <path>`) with special-token
    /// globals loaded from `<model_dir>` (`special_tokens_map.json` overlaid by
    /// `tokenizer_config.json`, falling back to GGUF metadata when absent).
    pub fn openFileForModelDir(
        allocator: Allocator,
        template_path: []const u8,
        model_dir: []const u8,
    ) !Template {
        var md = try ModelDir.open(allocator, model_dir);
        defer md.deinit();
        try md.readJson();
        const tpl_bytes = try readTemplateFile(allocator, template_path);
        defer allocator.free(tpl_bytes);
        return openWithSpecialTokens(allocator, &md, tpl_bytes);
    }

    fn openWithSpecialTokens(allocator: Allocator, md: *ModelDir, tpl_bytes: []const u8) !Template {
        try md.fillSpecialTokens(tpl_bytes);
        const sp_json: ?[]u8 = if (md.specials.count() > 0)
            try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = md.specials }, .{})
        else
            null;
        defer if (sp_json) |j| allocator.free(j);
        var tpl = try open(allocator, tpl_bytes, sp_json);
        errdefer tpl.deinit();
        tpl.notice = try tpl.specials_arena.allocator().dupe(u8, md.notice);
        return tpl;
    }

    /// Discover and open a model directory's chat template. `ModelDir` decides where it comes from.
    pub fn openModelDir(
        allocator: Allocator,
        model_dir: []const u8,
        variant_name: ?[]const u8,
    ) !Template {
        const name = variant_name orelse "default";
        if (!isSafeVariantName(name)) return error.InvalidArg;
        var md = try ModelDir.open(allocator, model_dir);
        defer md.deinit();
        try md.readJson();
        return openWithSpecialTokens(allocator, &md, try md.template(name));
    }

    const OriginContext = struct {
        messages_json: []const u8,
        tools_json: ?[]const u8,
        trusted_extra_json: []const u8,
        kwargs_json: ?[]const u8,

        fn context(self: *const OriginContext) UpstreamTemplate.Context {
            return .{ .ptr = self, .build = build };
        }

        fn retagOrigin(val: *UpstreamTemplate.Value, origin: Origin) void {
            switch (val.*) {
                .string => |*s| {
                    s.origin = origin;
                    s.runs = &.{};
                },
                .list => |l| {
                    for (l.items.items) |*item| retagOrigin(item, origin);
                },
                .dict => |d| {
                    for (d.entries.items) |*entry| retagOrigin(&entry.value, origin);
                },
                else => {},
            }
        }

        fn build(
            ptr: *const anyopaque,
            arena: Allocator,
            _: *UpstreamTemplate.Diagnostic,
        ) UpstreamTemplate.Error!UpstreamTemplate.Vars {
            const self: *const OriginContext = @ptrCast(@alignCast(ptr));
            const messages = UpstreamTemplate.fromJson(arena, self.messages_json, .input) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.TemplateRuntime,
            };
            // Tag `role == "assistant"` history messages with `.assistant` origin so
            // `encodeSpansAlloc` preserves `special: false` model output tokens (`<think>`,
            // `<tool_call>`) while continuing to block all `special: true` tokens (#1617).
            if (messages == .list) {
                for (messages.list.items.items) |*msg| {
                    if (msg.* != .dict) continue;
                    var is_assistant = false;
                    for (msg.dict.entries.items) |entry| {
                        if (entry.key == .string and std.mem.eql(u8, entry.key.string.bytes, "role") and
                            entry.value == .string and std.mem.eql(u8, entry.value.string.bytes, "assistant"))
                        {
                            is_assistant = true;
                            break;
                        }
                    }
                    if (is_assistant) retagOrigin(msg, .assistant);
                }
            }
            const tools_val: ?UpstreamTemplate.Value = if (self.tools_json) |tj|
                UpstreamTemplate.fromJson(arena, tj, .input) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.TemplateRuntime,
                }
            else
                null;
            const extra = UpstreamTemplate.fromJson(arena, self.trusted_extra_json, .template) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.TemplateRuntime,
            };
            if (self.kwargs_json) |kj| {
                const kw_val = UpstreamTemplate.fromJson(arena, kj, .input) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.TemplateRuntime,
                };
                if (kw_val == .dict and extra == .dict) {
                    for (kw_val.dict.entries.items) |ke| {
                        const k_bytes = if (ke.key == .string) ke.key.string.bytes else continue;
                        var replaced = false;
                        for (extra.dict.entries.items) |*ee| {
                            if (ee.key == .string and std.mem.eql(u8, ee.key.string.bytes, k_bytes)) {
                                ee.value = ke.value;
                                replaced = true;
                                break;
                            }
                        }
                        if (!replaced) {
                            try extra.dict.entries.append(arena, ke);
                        }
                    }
                }
            }
            return .{ .messages = messages, .tools = tools_val, .extra = extra };
        }
    };

    /// Render a raw or normalized OpenAI chat request JSON payload (always enforces D10 normalization)
    /// and preserve per-byte `Origin` spans (`.template` for template literals and model special-token
    /// globals; `.input` for all request-supplied `messages`, `tools`, and `chat_template_kwargs`).
    pub fn renderSpansAlloc(
        self: *const Template,
        allocator: Allocator,
        raw_or_normalized_json: []const u8,
        now_unix_secs: ?i64,
    ) (Error || Allocator.Error)!RenderedSpans {
        return self.renderSpansOptionsAlloc(allocator, raw_or_normalized_json, now_unix_secs, .{});
    }

    /// Single-pass normalize + render from pre-sliced top-level chat fields.
    /// Temporary parse and Jinja buffers allocate from `work_alloc` (and are freed before
    /// returning); only the returned `RenderedSpans` allocates from `out_alloc`.
    pub fn renderSlicesOptionsAlloc(
        self: *const Template,
        work_alloc: Allocator,
        out_alloc: Allocator,
        slices: ChatRawSlices,
        now_unix_secs: ?i64,
        options: RenderOptions,
    ) (Error || Allocator.Error)!RenderedSpans {
        diag.clear();

        var arena = std.heap.ArenaAllocator.init(work_alloc);
        defer arena.deinit();
        const aa = arena.allocator();

        var image_urls_aa: std.ArrayList([]const u8) = .empty;
        var req_obj = try normalize.normalizeChatSlicesInto(
            aa,
            slices,
            .{
                .allow_images = options.allow_images,
                .developer_as_system = options.developer_as_system,
            },
            &image_urls_aa,
        );
        return self.renderNormalizedObjectAlloc(aa, out_alloc, &req_obj, image_urls_aa.items, now_unix_secs, options);
    }

    /// `renderSpansAlloc` with options.
    pub fn renderSpansOptionsAlloc(
        self: *const Template,
        allocator: Allocator,
        raw_or_normalized_json: []const u8,
        now_unix_secs: ?i64,
        options: RenderOptions,
    ) (Error || Allocator.Error)!RenderedSpans {
        diag.clear();

        if (!std.unicode.utf8ValidateSlice(raw_or_normalized_json)) {
            diag.set("request JSON is not valid UTF-8");
            return error.InvalidUtf8;
        }
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const parsed = qsyaml.json.parseFromSliceLeaky(std.json.Value, aa, raw_or_normalized_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NestingTooDeep => {
                diag.set("request JSON exceeds maximum nesting depth (128)");
                return error.InvalidArg;
            },
            else => {
                diag.set("malformed JSON request");
                return error.InvalidArg;
            },
        };
        if (parsed != .object) {
            diag.set("request body must be a JSON object");
            return error.InvalidArg;
        }

        var image_urls_aa: std.ArrayList([]const u8) = .empty;
        var req_obj = try normalize.normalizeChatObjectInto(
            aa,
            parsed.object,
            .{
                .allow_images = options.allow_images,
                .developer_as_system = options.developer_as_system,
            },
            &image_urls_aa,
        );
        return self.renderNormalizedObjectAlloc(aa, allocator, &req_obj, image_urls_aa.items, now_unix_secs, options);
    }

    fn renderNormalizedObjectAlloc(
        self: *const Template,
        aa: Allocator,
        out_alloc: Allocator,
        req_obj: *std.json.ObjectMap,
        image_urls_aa: []const []const u8,
        now_unix_secs: ?i64,
        options: RenderOptions,
    ) (Error || Allocator.Error)!RenderedSpans {
        try normalize.fitTemplate(aa, req_obj, self.source_bytes);

        const messages_val = req_obj.get("messages") orelse {
            diag.set("normalized request missing 'messages'");
            return error.InvalidArg;
        };
        const messages_json = try std.json.Stringify.valueAlloc(aa, messages_val, .{});

        const agp_val = req_obj.get("add_generation_prompt");
        const add_generation_prompt: bool = if (agp_val) |v| (v == .bool and v.bool) else true;

        const top_tools = req_obj.get("tools");
        const has_top_tools = top_tools != null and top_tools.? != .null;
        const tools_json: ?[]const u8 = if (has_top_tools)
            try std.json.Stringify.valueAlloc(aa, top_tools.?, .{})
        else
            null;

        // Trusted globals (`.template` origin): model special_tokens + default nulls.
        var trusted_extra: std.json.ObjectMap = .empty;
        var sp_it = self.special_tokens.iterator();
        while (sp_it.next()) |e| {
            try trusted_extra.put(aa, e.key_ptr.*, e.value_ptr.*);
        }
        try trusted_extra.put(aa, "documents", .null);
        if (!has_top_tools) {
            try trusted_extra.put(aa, "tools", .null);
        }
        const trusted_extra_json = try std.json.Stringify.valueAlloc(aa, std.json.Value{ .object = trusted_extra }, .{});

        // Untrusted globals (`.input` origin): request-supplied chat_template_kwargs
        // (skipping keys owned by top-level messages / add_generation_prompt / tools so
        // top-level fields always beat chat_template_kwargs).
        var kwargs_json: ?[]const u8 = null;
        if (req_obj.get("chat_template_kwargs")) |kw_val| {
            if (kw_val == .object) {
                var kw_obj: std.json.ObjectMap = .empty;
                var kw_it = kw_val.object.iterator();
                while (kw_it.next()) |e| {
                    const k = e.key_ptr.*;
                    if (std.mem.eql(u8, k, "messages") or
                        std.mem.eql(u8, k, "add_generation_prompt") or
                        std.mem.eql(u8, k, "tools"))
                    {
                        continue;
                    }
                    try kw_obj.put(aa, k, e.value_ptr.*);
                }
                if (kw_obj.count() > 0) {
                    kwargs_json = try std.json.Stringify.valueAlloc(aa, std.json.Value{ .object = kw_obj }, .{});
                }
            }
        }

        const origin_ctx: OriginContext = .{
            .messages_json = messages_json,
            .tools_json = tools_json,
            .trusted_extra_json = trusted_extra_json,
            .kwargs_json = kwargs_json,
        };
        var t_diag: UpstreamTemplate.Diagnostic = .{};
        const rendered = self.compiled.renderSpans(aa, .{
            .context = origin_ctx.context(),
            .add_generation_prompt = add_generation_prompt,
            .now_unix = now_unix_secs,
        }, &t_diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.set(t_diag.message());
                return error.TemplateError;
            },
        };

        var generation_prompt_at: usize = 0;
        if (options.find_generation_prompt and add_generation_prompt) {
            var second_diag: UpstreamTemplate.Diagnostic = .{};
            const without = self.compiled.renderSpans(aa, .{
                .context = origin_ctx.context(),
                .add_generation_prompt = false,
                .now_unix = now_unix_secs,
            }, &second_diag) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                // The template needs a generation prompt. The prompt itself is good.
                else => null,
            };
            if (without) |w| {
                if (std.mem.startsWith(u8, rendered.bytes, w.bytes)) generation_prompt_at = w.bytes.len;
            }
        }

        const out_bytes = try out_alloc.dupe(u8, rendered.bytes);
        errdefer out_alloc.free(out_bytes);
        const out_runs: []SpanRun = if (rendered.runs.len > 0)
            try out_alloc.dupe(SpanRun, rendered.runs)
        else
            &.{};
        errdefer if (out_runs.len > 0) out_alloc.free(out_runs);

        var out_urls: [][]u8 = &.{};
        if (image_urls_aa.len > 0) {
            out_urls = try out_alloc.alloc([]u8, image_urls_aa.len);
            var duped: usize = 0;
            errdefer {
                for (out_urls[0..duped]) |u| out_alloc.free(u);
                out_alloc.free(out_urls);
            }
            for (image_urls_aa, 0..) |u, idx| {
                out_urls[idx] = try out_alloc.dupe(u8, u);
                duped = idx + 1;
            }
        }

        return .{
            .bytes = out_bytes,
            .origin = rendered.origin,
            .runs = out_runs,
            .generation_prompt_at = generation_prompt_at,
            .image_urls = out_urls,
        };
    }

    /// Flat string render helper for tests and golden diagnostics (discards `Origin` spans).
    /// Serving callers MUST use `renderSpansAlloc` + `Tokenizer.encodeSpansAlloc` (#1617).
    pub fn renderAlloc(
        self: *const Template,
        allocator: Allocator,
        raw_or_normalized_json: []const u8,
        now_unix_secs: ?i64,
    ) (Error || Allocator.Error)![]u8 {
        const spans = try self.renderSpansAlloc(allocator, raw_or_normalized_json, now_unix_secs);
        if (spans.runs.len > 0) allocator.free(spans.runs);
        for (spans.image_urls) |u| allocator.free(u);
        if (spans.image_urls.len > 0) allocator.free(spans.image_urls);
        return spans.bytes;
    }

    pub fn deinit(self: *Template) void {
        self.compiled.deinit();
        self.specials_arena.deinit();
        self.* = undefined;
    }
};

test {
    _ = tools;
    _ = tiktoken_loader;
    _ = decode_stream;
    _ = normalize;
}

test "error-path: Tokenizer.appendTokenText, appendUtf8Lossy" {
    const qsgate = @import("qsgate");
    var tok = try Tokenizer.openJsonBytes(std.testing.io, std.testing.allocator,
        \\{"version":"1.0","normalizer":null,"post_processor":null,
        \\ "added_tokens":[{"id":3,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
        \\ "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        \\ "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        \\ "model":{"type":"BPE","unk_token":null,"merges":[],"vocab":{"aĊ":0,"ÿ":1,"<s>":3}}}
    );
    defer tok.deinit();
    _ = try qsgate.run(struct {
        fn go(a: Allocator, t: *const Tokenizer) !void {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try std.testing.expectEqual(.text, try t.appendTokenText(a, &out, 0, true));
            try std.testing.expectEqual(.text, try t.appendTokenText(a, &out, 1, true));
            try std.testing.expectEqual(.none, try t.appendTokenText(a, &out, 3, true));
            try std.testing.expectEqual(.text, try t.appendTokenText(a, &out, 3, false));
            try std.testing.expectEqual(.none, try t.appendTokenText(a, &out, 99, false));
            try std.testing.expectEqualStrings("a\n\xFF<s>", out.items);
            try appendUtf8Lossy(a, &out, "b\xE6\x97c\xF0");
            try std.testing.expectEqualStrings("a\n\xFF<s>b\u{FFFD}c\u{FFFD}", out.items);
        }
    }.go, .{&tok});
}

test "error-path: normalizeChatRequestWithOptionsAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var norm = try normalizeChatRequestWithOptionsAlloc(
                a,
                \\{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"hi"}]}]}
            ,
                .{ .allow_images = true },
            );
            defer norm.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), norm.image_urls.len);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: Template.renderSlicesOptionsAlloc, Template.renderNormalizedObjectAlloc" {
    const qsgate = @import("qsgate");
    const tpl_src = "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content %}[R:{{ m.reasoning_content }}]{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    var tpl = try Template.open(std.testing.allocator, tpl_src, null);
    defer tpl.deinit();

    const slices: ChatRawSlices = .{
        .messages = "[{\"role\":\"developer\",\"content\":\"sys\"},{\"role\":\"assistant\",\"content\":\"ok\",\"reasoning_content\":\"thought\",\"custom_nested\":\"keep\"},{\"role\":\"user\",\"content\":\"hi\"}]",
        .add_generation_prompt = "true",
    };

    // Verify rendered text and span parity with `renderSpansOptionsAlloc` when `developer_as_system` is set.
    var ref_sp = try tpl.renderSpansOptionsAlloc(
        std.testing.allocator,
        "{\"messages\":[{\"role\":\"system\",\"content\":\"sys\"},{\"role\":\"assistant\",\"content\":\"ok\",\"reasoning_content\":\"thought\",\"custom_nested\":\"keep\"},{\"role\":\"user\",\"content\":\"hi\"}],\"add_generation_prompt\":true}",
        1700000000,
        .{ .find_generation_prompt = true },
    );
    defer ref_sp.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn go(a: Allocator, t: *const Template, sl: ChatRawSlices, expected_bytes: []const u8, expected_gen_at: usize) !void {
            var sp = try t.renderSlicesOptionsAlloc(a, a, sl, 1700000000, .{ .find_generation_prompt = true, .developer_as_system = true });
            defer sp.deinit(a);
            try std.testing.expectEqualStrings(expected_bytes, sp.bytes);
            try std.testing.expectEqual(expected_gen_at, sp.generation_prompt_at);

            var sp_keep = try t.renderSlicesOptionsAlloc(a, a, sl, 1700000000, .{ .find_generation_prompt = true, .developer_as_system = false });
            defer sp_keep.deinit(a);
            try std.testing.expect(std.mem.indexOf(u8, sp_keep.bytes, "<|im_start|>developer\nsys") != null);

            var tmp = std.heap.ArenaAllocator.init(a);
            defer tmp.deinit();
            var imgs: std.ArrayList([]const u8) = .empty;
            var norm = try normalize.normalizeChatSlicesInto(tmp.allocator(), sl, .{ .developer_as_system = true }, &imgs);
            var sp2 = try t.renderNormalizedObjectAlloc(tmp.allocator(), a, &norm, imgs.items, 1700000000, .{ .find_generation_prompt = true });
            defer sp2.deinit(a);
            try std.testing.expectEqualStrings(expected_bytes, sp2.bytes);
        }
    }.go, .{ &tpl, slices, ref_sp.bytes, ref_sp.generation_prompt_at });
    try std.testing.expect(runs >= 2);
}
