//! Single-owner tokenizer bridge for `quickserve` (QS-2, #782).
//!
//! Resolution order (never two active tokenizers):
//! 1. If `host.ownsTokenizer()` (`info.caps.owns_tokenizer` + `tokenize` + `token_bytes`),
//!    delegate directly to `EngineHost` without opening or reading `tokenizer.json`.
//! 2. Otherwise, load `<model_dir>/tokenizer.json` via `fsopen` (HuggingFace BPE format)
//!    and pre-decode an O(1) `tokenBytes(id)` lookup table.
//! 3. Fail closed at startup if neither engine tokenizer nor a valid, explicitly supported
//!    `tokenizer.json` exists. Any unsupported normalizer, pre-tokenizer, decoder,
//!    post-processor, or BPE model option returns a typed error rather than silently
//!    producing mismatched token IDs.

const std = @import("std");
const fsopen = @import("fsopen");
const engine_host = @import("engine_host.zig");

const Allocator = std.mem.Allocator;

pub const MAX_TOKENIZER_JSON_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_VOCAB_SIZE: u32 = 2_000_000;
pub const MAX_BPE_PIECE_BYTES: usize = 16 * 1024;

/// Exact Llama 3 / cl100k-i Split regex pattern supported verbatim.
pub const LLAMA3_SPLIT_REGEX =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

pub const TokenizerError = error{
    TokenizerNotFound,
    TokenizerTooLarge,
    InvalidTokenizerJson,
    UnsupportedTokenizerModel,
    UnsupportedModelOption,
    UnsupportedNormalizer,
    UnsupportedPreTokenizer,
    UnsupportedDecoder,
    UnsupportedPostProcessor,
    PieceTooLong,
    UnknownToken,
    OutOfMemory,
};

// ── Comptime GPT-2 / HF ByteLevel Bijection ──────────────────────────────────

const ByteUtf8 = struct {
    len: u8,
    bytes: [2]u8,

    fn slice(self: *const ByteUtf8) []const u8 {
        return self.bytes[0..self.len];
    }
};

const byte_to_unicode_cp: [256]u21 = blk: {
    var table: [256]u21 = undefined;
    var next_cp: u21 = 256;
    for (0..256) |b| {
        const is_direct = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
        if (is_direct) {
            table[b] = @intCast(b);
        } else {
            table[b] = next_cp;
            next_cp += 1;
        }
    }
    break :blk table;
};

const byte_to_utf8: [256]ByteUtf8 = blk: {
    @setEvalBranchQuota(4000);
    var table: [256]ByteUtf8 = undefined;
    for (0..256) |b| {
        var buf: [4]u8 = @splat(0);
        const n = std.unicode.utf8Encode(byte_to_unicode_cp[b], &buf) catch unreachable;
        table[b] = .{ .len = @intCast(n), .bytes = .{ buf[0], buf[1] } };
    }
    break :blk table;
};

const unicode_cp_to_byte: [324]?u8 = blk: {
    var rev: [324]?u8 = @splat(null);
    for (0..256) |b| {
        rev[byte_to_unicode_cp[b]] = @intCast(b);
    }
    break :blk rev;
};

pub fn byteLevelEncode(allocator: Allocator, raw: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, raw.len * 2);
    for (raw) |b| {
        try out.appendSlice(allocator, byte_to_utf8[b].slice());
    }
    return out.toOwnedSlice(allocator);
}

pub fn byteLevelDecode(allocator: Allocator, encoded: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, encoded.len);

    var i: usize = 0;
    while (i < encoded.len) {
        const seq_len = std.unicode.utf8ByteSequenceLength(encoded[i]) catch {
            try out.append(allocator, encoded[i]);
            i += 1;
            continue;
        };
        if (i + seq_len > encoded.len) {
            try out.appendSlice(allocator, encoded[i..]);
            break;
        }
        const cp = std.unicode.utf8Decode(encoded[i .. i + seq_len]) catch {
            try out.append(allocator, encoded[i]);
            i += 1;
            continue;
        };
        if (cp < unicode_cp_to_byte.len) {
            if (unicode_cp_to_byte[cp]) |raw_b| {
                try out.append(allocator, raw_b);
                i += seq_len;
                continue;
            }
        }
        try out.appendSlice(allocator, encoded[i .. i + seq_len]);
        i += seq_len;
    }
    return out.toOwnedSlice(allocator);
}

// ── HuggingFace `tokenizer.json` BPE Implementation ──────────────────────────

const PrependScheme = enum { never, first, always };

const SplitPatternKind = enum {
    none,
    gpt2,
    llama3,
};

const NormalizerStep = union(enum) {
    prepend: []const u8,
    replace: struct { from: []const u8, to: []const u8 },
};

const PreTokenizerConfig = struct {
    byte_level: bool = false,
    byte_level_add_prefix_space: bool = false,
    byte_level_use_regex: bool = true,
    split_pattern: SplitPatternKind = .none,
    metaspace: bool = false,
    metaspace_replacement: []const u8 = "\xE2\x96\x81", // U+2581 '▁'
    metaspace_prepend: PrependScheme = .always,
    metaspace_split: bool = true,
};

const DecoderConfig = struct {
    byte_level: bool = false,
    metaspace: bool = false,
    metaspace_replacement: []const u8 = "\xE2\x96\x81",
    byte_fallback: bool = false,
    replace_from: ?[]const u8 = null,
    replace_to: []const u8 = " ",
};

const AddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool = false,
    lstrip: bool = false,
    rstrip: bool = false,
    normalized: bool = false,
};

const MergePair = struct {
    left: []const u8,
    right: []const u8,
};

const MergePairContext = struct {
    pub fn hash(_: @This(), k: MergePair) u64 {
        var h = std.hash.Wyhash.init(0x5153_4250_4500_0001);
        h.update(k.left);
        h.update(&.{0xFF});
        h.update(k.right);
        return h.final();
    }

    pub fn eql(_: @This(), a: MergePair, b: MergePair) bool {
        return std.mem.eql(u8, a.left, b.left) and std.mem.eql(u8, a.right, b.right);
    }
};

pub const HfTokenizer = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.HashMapUnmanaged(MergePair, u32, MergePairContext, std.hash_map.default_max_load_percentage) = .empty,
    added_tokens: []AddedToken = &.{},
    added_first_byte: [256]bool = @splat(false),
    id_to_bytes: []?[]const u8 = &.{},
    normalizers: []const NormalizerStep = &.{},
    pre: PreTokenizerConfig = .{},
    dec: DecoderConfig = .{},
    byte_fallback: bool = false,
    ignore_merges: bool = false,
    unk_id: ?u32 = null,

    pub fn loadFromDir(allocator: Allocator, model_dir: []const u8) TokenizerError!HfTokenizer {
        if (model_dir.len == 0) return error.TokenizerNotFound;
        var dir = fsopen.openDir(allocator, fsopen.CWD, model_dir, .{
            .source = .typed,
            .max_bytes = 0,
        }) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.TokenizerNotFound,
            };
        };
        defer dir.close();

        const raw_json = fsopen.readAlloc(allocator, dir.fd, "tokenizer.json", .{
            .source = .entry,
            .max_bytes = MAX_TOKENIZER_JSON_BYTES,
        }) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.TooLarge => error.TokenizerTooLarge,
                else => error.TokenizerNotFound,
            };
        };
        defer allocator.free(raw_json);

        return parseFromSlice(allocator, raw_json);
    }

    pub fn parseFromSlice(allocator: Allocator, raw_json: []const u8) TokenizerError!HfTokenizer {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var parse_arena = std.heap.ArenaAllocator.init(allocator);
        defer parse_arena.deinit();
        const pa = parse_arena.allocator();

        const parsed = std.json.parseFromSlice(std.json.Value, pa, raw_json, .{}) catch {
            return error.InvalidTokenizerJson;
        };
        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidTokenizerJson,
        };

        const model_val = root.get("model") orelse return error.InvalidTokenizerJson;
        const model_obj = switch (model_val) {
            .object => |obj| obj,
            else => return error.InvalidTokenizerJson,
        };

        // Require explicit model.type == "BPE" (never silently default missing type).
        const type_val = model_obj.get("type") orelse return error.InvalidTokenizerJson;
        switch (type_val) {
            .string => |s| {
                if (!std.mem.eql(u8, s, "BPE")) {
                    return error.UnsupportedTokenizerModel;
                }
            },
            else => return error.InvalidTokenizerJson,
        }

        // Check unsupported BPE model options fail-closed.
        if (model_obj.get("end_of_word_suffix")) |v| {
            switch (v) {
                .null => {},
                .string => |s| if (s.len > 0) return error.UnsupportedModelOption,
                else => return error.InvalidTokenizerJson,
            }
        }
        if (model_obj.get("continuing_subword_prefix")) |v| {
            switch (v) {
                .null => {},
                .string => |s| if (s.len > 0) return error.UnsupportedModelOption,
                else => return error.InvalidTokenizerJson,
            }
        }
        if (model_obj.get("dropout")) |v| {
            switch (v) {
                .null => {},
                .float => |f| if (f != 0.0) return error.UnsupportedModelOption,
                .integer => |n| if (n != 0) return error.UnsupportedModelOption,
                else => return error.InvalidTokenizerJson,
            }
        }

        var ignore_merges = false;
        if (model_obj.get("ignore_merges")) |v| {
            switch (v) {
                .bool => |b| ignore_merges = b,
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }

        const vocab_val = model_obj.get("vocab") orelse return error.InvalidTokenizerJson;
        const vocab_obj = switch (vocab_val) {
            .object => |obj| obj,
            else => return error.InvalidTokenizerJson,
        };
        if (vocab_obj.count() == 0) return error.InvalidTokenizerJson;

        // Parse normalizer (fail closed on any unsupported normalizer type).
        var norm_steps: std.ArrayList(NormalizerStep) = .empty;
        if (root.get("normalizer")) |norm_val| {
            if (norm_val != .null) {
                try parseNormalizer(aa, norm_val, &norm_steps);
            }
        }

        // Parse pre_tokenizer (fail closed on any unsupported type/pattern/option).
        var pre: PreTokenizerConfig = .{};
        if (root.get("pre_tokenizer")) |pt_val| {
            if (pt_val != .null) {
                try parsePreTokenizer(aa, pt_val, &pre);
            }
        }

        // Parse decoder (fail closed on any unknown decoder type or Regex Replace).
        var dec: DecoderConfig = .{};
        if (root.get("decoder")) |dec_val| {
            if (dec_val != .null) {
                try parseDecoder(aa, dec_val, &dec);
            }
        }

        // Validate post_processor (only null or ByteLevel no-op is supported; fail closed on TemplateProcessing etc.).
        if (root.get("post_processor")) |pp_val| {
            if (pp_val != .null) {
                try validatePostProcessor(pp_val);
            }
        }

        var byte_fallback = dec.byte_fallback;
        if (model_obj.get("byte_fallback")) |bf_val| {
            switch (bf_val) {
                .bool => |b| {
                    byte_fallback = b;
                    if (b) dec.byte_fallback = true;
                },
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }

        // First pass: find max token ID across vocab and added_tokens.
        var max_id: u32 = 0;
        {
            var vit = vocab_obj.iterator();
            while (vit.next()) |entry| {
                const id = parseJsonU32(entry.value_ptr.*) orelse return error.InvalidTokenizerJson;
                if (id >= MAX_VOCAB_SIZE) return error.InvalidTokenizerJson;
                if (id > max_id) max_id = id;
            }
        }

        var added_list: std.ArrayList(AddedToken) = .empty;
        if (root.get("added_tokens")) |at_val| {
            switch (at_val) {
                .null => {},
                .array => |arr| {
                    for (arr.items) |item| {
                        const obj = switch (item) {
                            .object => |o| o,
                            else => return error.InvalidTokenizerJson,
                        };
                        const id_v = obj.get("id") orelse return error.InvalidTokenizerJson;
                        const id = parseJsonU32(id_v) orelse return error.InvalidTokenizerJson;
                        if (id >= MAX_VOCAB_SIZE) return error.InvalidTokenizerJson;
                        if (id > max_id) max_id = id;

                        const content_v = obj.get("content") orelse return error.InvalidTokenizerJson;
                        const content_str = switch (content_v) {
                            .string => |s| s,
                            else => return error.InvalidTokenizerJson,
                        };
                        if (content_str.len == 0) continue;

                        const special = parseOptionalBool(obj.get("special")) orelse return error.InvalidTokenizerJson;
                        const lstrip = parseOptionalBool(obj.get("lstrip")) orelse return error.InvalidTokenizerJson;
                        const rstrip = parseOptionalBool(obj.get("rstrip")) orelse return error.InvalidTokenizerJson;
                        const single_word = parseOptionalBool(obj.get("single_word")) orelse return error.InvalidTokenizerJson;
                        if (single_word) return error.UnsupportedModelOption;

                        const normalized: bool = if (obj.get("normalized")) |nv| switch (nv) {
                            .bool => |b| b,
                            .null => !special,
                            else => return error.InvalidTokenizerJson,
                        } else !special;

                        try added_list.append(aa, .{
                            .id = id,
                            .content = try aa.dupe(u8, content_str),
                            .special = special,
                            .lstrip = lstrip,
                            .rstrip = rstrip,
                            .normalized = normalized,
                        });
                    }
                },
                else => return error.InvalidTokenizerJson,
            }
        }

        // Sort added tokens longest-first so longer special tokens match before prefixes.
        std.mem.sort(AddedToken, added_list.items, {}, struct {
            fn lessThan(_: void, a: AddedToken, b: AddedToken) bool {
                if (a.content.len != b.content.len) return a.content.len > b.content.len;
                return a.id < b.id;
            }
        }.lessThan);

        const id_to_bytes = try aa.alloc(?[]const u8, @as(usize, max_id) + 1);
        @memset(id_to_bytes, null);

        var vocab: std.StringHashMapUnmanaged(u32) = .empty;
        try vocab.ensureTotalCapacity(aa, @intCast(vocab_obj.count()));
        {
            var vit = vocab_obj.iterator();
            while (vit.next()) |entry| {
                const id = parseJsonU32(entry.value_ptr.*).?;
                const key = try aa.dupe(u8, entry.key_ptr.*);
                vocab.putAssumeCapacity(key, id);
                id_to_bytes[id] = try decodePiece(aa, key, &dec);
            }
        }

        // Overlay added_tokens verbatim into id_to_bytes so special tokens decode cleanly.
        for (added_list.items) |at| {
            id_to_bytes[at.id] = at.content;
        }

        var merges: std.HashMapUnmanaged(MergePair, u32, MergePairContext, std.hash_map.default_max_load_percentage) = .empty;
        if (model_obj.get("merges")) |merges_val| {
            switch (merges_val) {
                .null => {},
                .array => |arr| {
                    try merges.ensureTotalCapacity(aa, @intCast(arr.items.len));
                    for (arr.items, 0..) |item, idx| {
                        const rank: u32 = @intCast(idx);
                        switch (item) {
                            .string => |s| {
                                const sp = std.mem.indexOfScalar(u8, s, ' ') orelse return error.InvalidTokenizerJson;
                                if (sp == 0 or sp + 1 >= s.len) return error.InvalidTokenizerJson;
                                const left = try aa.dupe(u8, s[0..sp]);
                                const right = try aa.dupe(u8, s[sp + 1 ..]);
                                merges.putAssumeCapacity(.{ .left = left, .right = right }, rank);
                            },
                            .array => |pair_arr| {
                                if (pair_arr.items.len != 2) return error.InvalidTokenizerJson;
                                const l_str = switch (pair_arr.items[0]) {
                                    .string => |s| s,
                                    else => return error.InvalidTokenizerJson,
                                };
                                const r_str = switch (pair_arr.items[1]) {
                                    .string => |s| s,
                                    else => return error.InvalidTokenizerJson,
                                };
                                if (l_str.len == 0 or r_str.len == 0) return error.InvalidTokenizerJson;
                                const left = try aa.dupe(u8, l_str);
                                const right = try aa.dupe(u8, r_str);
                                merges.putAssumeCapacity(.{ .left = left, .right = right }, rank);
                            },
                            else => return error.InvalidTokenizerJson,
                        }
                    }
                },
                else => return error.InvalidTokenizerJson,
            }
        }

        var unk_id: ?u32 = null;
        if (model_obj.get("unk_token")) |unk_v| {
            switch (unk_v) {
                .null => {},
                .string => |s| {
                    if (s.len > 0) {
                        unk_id = vocab.get(s) orelse return error.InvalidTokenizerJson;
                    }
                },
                else => return error.InvalidTokenizerJson,
            }
        }

        var added_first_byte: [256]bool = @splat(false);
        for (added_list.items) |at| {
            added_first_byte[at.content[0]] = true;
        }

        return .{
            .allocator = allocator,
            .arena = arena,
            .vocab = vocab,
            .merges = merges,
            .added_tokens = added_list.items,
            .added_first_byte = added_first_byte,
            .id_to_bytes = id_to_bytes,
            .normalizers = norm_steps.items,
            .pre = pre,
            .dec = dec,
            .byte_fallback = byte_fallback,
            .ignore_merges = ignore_merges,
            .unk_id = unk_id,
        };
    }

    pub fn deinit(self: *HfTokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// O(1) zero-allocation lookup of pre-decoded bytes for `token_id`.
    pub fn tokenBytes(self: *const HfTokenizer, token_id: u32) ?[]const u8 {
        if (token_id >= self.id_to_bytes.len) return null;
        return self.id_to_bytes[token_id];
    }

    /// Encode UTF-8 `text` into token IDs.
    /// When `specials == true`, special added tokens are matched verbatim before normalization/BPE.
    /// Note: no `post_processor` BOS/EOS template is applied (only null / ByteLevel post-processors
    /// are accepted at load time), matching raw prompt tokenization (`specials = false`) and
    /// already-templated chat prompts (`specials = true`).
    pub fn encodeAlloc(self: *const HfTokenizer, allocator: Allocator, text: []const u8, specials: bool) TokenizerError![]u32 {
        if (text.len == 0) return allocator.alloc(u32, 0);

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        var scratch_arena = std.heap.ArenaAllocator.init(allocator);
        defer scratch_arena.deinit();
        const scratch = scratch_arena.allocator();

        var pos: usize = 0;
        var seg_start: usize = 0;
        var is_first_segment = true;

        while (pos < text.len) {
            if (self.matchAddedToken(text, pos, specials)) |matched| {
                var seg_end = pos;
                if (matched.lstrip) {
                    while (seg_end > seg_start and isAsciiSpace(text[seg_end - 1])) {
                        seg_end -= 1;
                    }
                }
                if (seg_end > seg_start) {
                    try self.encodePlainSegment(allocator, scratch, text[seg_start..seg_end], is_first_segment, &out);
                    is_first_segment = false;
                }
                try out.append(allocator, matched.id);
                is_first_segment = false;

                pos += matched.content.len;
                if (matched.rstrip) {
                    while (pos < text.len and isAsciiSpace(text[pos])) {
                        pos += 1;
                    }
                }
                seg_start = pos;
                continue;
            }
            pos += 1;
        }

        if (seg_start < text.len) {
            try self.encodePlainSegment(allocator, scratch, text[seg_start..], is_first_segment, &out);
        }

        return out.toOwnedSlice(allocator);
    }

    fn matchAddedToken(self: *const HfTokenizer, text: []const u8, pos: usize, specials: bool) ?AddedToken {
        if (!self.added_first_byte[text[pos]]) return null;
        for (self.added_tokens) |at| {
            if (at.special and !specials) continue;
            if (pos + at.content.len <= text.len and std.mem.eql(u8, text[pos .. pos + at.content.len], at.content)) {
                return at;
            }
        }
        return null;
    }

    fn applyNormalizers(self: *const HfTokenizer, scratch: Allocator, segment: []const u8) Allocator.Error![]const u8 {
        var cur = segment;
        for (self.normalizers) |step| {
            switch (step) {
                .prepend => |prefix| {
                    if (cur.len > 0 and prefix.len > 0) {
                        var buf = try scratch.alloc(u8, prefix.len + cur.len);
                        @memcpy(buf[0..prefix.len], prefix);
                        @memcpy(buf[prefix.len..], cur);
                        cur = buf;
                    }
                },
                .replace => |rep| {
                    cur = try replaceAllAlloc(scratch, cur, rep.from, rep.to);
                },
            }
        }
        return cur;
    }

    fn encodePlainSegment(
        self: *const HfTokenizer,
        out_alloc: Allocator,
        scratch: Allocator,
        raw_segment: []const u8,
        is_first_segment: bool,
        out: *std.ArrayList(u32),
    ) TokenizerError!void {
        if (raw_segment.len == 0) return;

        const segment = if (self.normalizers.len > 0)
            try self.applyNormalizers(scratch, raw_segment)
        else
            raw_segment;
        if (segment.len == 0) return;

        if (self.pre.byte_level) {
            var input = segment;
            if (self.pre.byte_level_add_prefix_space and segment[0] != ' ') {
                var prefixed = try scratch.alloc(u8, segment.len + 1);
                prefixed[0] = ' ';
                @memcpy(prefixed[1..], segment);
                input = prefixed;
            }
            const split_kind: SplitPatternKind = if (self.pre.split_pattern != .none)
                self.pre.split_pattern
            else if (self.pre.byte_level_use_regex)
                .gpt2
            else
                .none;

            if (split_kind != .none) {
                var cursor: usize = 0;
                while (cursor < input.len) {
                    const next = switch (split_kind) {
                        .gpt2 => nextGpt2Chunk(input, cursor),
                        .llama3 => nextLlama3Chunk(input, cursor),
                        .none => input.len,
                    };
                    const piece = input[cursor..next];
                    const mapped = try byteLevelEncode(scratch, piece);
                    try self.bpeEncodePiece(out_alloc, scratch, mapped, out);
                    cursor = next;
                }
            } else {
                const mapped = try byteLevelEncode(scratch, input);
                try self.bpeEncodePiece(out_alloc, scratch, mapped, out);
            }
            return;
        }

        if (self.pre.metaspace) {
            const rep = self.pre.metaspace_replacement;
            // HF Metaspace replaces ASCII spaces with `replacement` first, THEN checks
            // `starts_with(replacement)` before applying `prepend_scheme`.
            var replaced: std.ArrayList(u8) = .empty;
            for (segment) |b| {
                if (b == ' ') {
                    try replaced.appendSlice(scratch, rep);
                } else {
                    try replaced.append(scratch, b);
                }
            }

            const should_prepend = switch (self.pre.metaspace_prepend) {
                .always => true,
                .first => is_first_segment,
                .never => false,
            };

            var transformed: []const u8 = replaced.items;
            if (should_prepend and !std.mem.startsWith(u8, transformed, rep)) {
                var prefixed = try scratch.alloc(u8, rep.len + transformed.len);
                @memcpy(prefixed[0..rep.len], rep);
                @memcpy(prefixed[rep.len..], transformed);
                transformed = prefixed;
            }

            if (self.pre.metaspace_split and rep.len > 0) {
                // HF Metaspace split=true (MergedWithNext): split before each occurrence of `rep`
                // after index 0 so every piece starts with `rep` (except possibly piece 0).
                var start: usize = 0;
                var scan: usize = if (std.mem.startsWith(u8, transformed, rep)) rep.len else 0;
                while (scan < transformed.len) {
                    if (std.mem.indexOfPos(u8, transformed, scan, rep)) |idx| {
                        if (idx > start) {
                            try self.bpeEncodePiece(out_alloc, scratch, transformed[start..idx], out);
                        }
                        start = idx;
                        scan = idx + rep.len;
                    } else {
                        break;
                    }
                }
                if (start < transformed.len) {
                    try self.bpeEncodePiece(out_alloc, scratch, transformed[start..], out);
                }
            } else {
                try self.bpeEncodePiece(out_alloc, scratch, transformed, out);
            }
            return;
        }

        // Plain BPE without ByteLevel/Metaspace wrapper (e.g. normalizer-only SentencePiece BPE).
        try self.bpeEncodePiece(out_alloc, scratch, segment, out);
    }

    fn bpeEncodePiece(
        self: *const HfTokenizer,
        out_alloc: Allocator,
        scratch: Allocator,
        piece: []const u8,
        out: *std.ArrayList(u32),
    ) TokenizerError!void {
        if (piece.len == 0) return;
        if (piece.len > MAX_BPE_PIECE_BYTES) return error.PieceTooLong;

        // Whole-piece direct lookup is ONLY valid when `ignore_merges == true` (HF semantics).
        if (self.ignore_merges) {
            if (self.vocab.get(piece)) |direct_id| {
                try out.append(out_alloc, direct_id);
                return;
            }
        }

        // Split into initial UTF-8 codepoint symbols (or single bytes if invalid UTF-8).
        var syms: std.ArrayList([]const u8) = .empty;
        var i: usize = 0;
        while (i < piece.len) {
            const slen = std.unicode.utf8ByteSequenceLength(piece[i]) catch 1;
            const step: usize = if (i + slen <= piece.len) slen else 1;
            try syms.append(scratch, piece[i .. i + step]);
            i += step;
        }

        // Standard iterative lowest-rank BPE merge.
        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_left: []const u8 = "";
            var best_right: []const u8 = "";
            var found = false;

            var j: usize = 0;
            while (j + 1 < syms.items.len) : (j += 1) {
                if (self.merges.get(.{ .left = syms.items[j], .right = syms.items[j + 1] })) |rank| {
                    if (!found or rank < best_rank) {
                        best_rank = rank;
                        best_left = syms.items[j];
                        best_right = syms.items[j + 1];
                        found = true;
                    }
                }
            }
            if (!found) break;

            const merged = try std.mem.concat(scratch, u8, &.{ best_left, best_right });
            var write_idx: usize = 0;
            var read_idx: usize = 0;
            while (read_idx < syms.items.len) {
                if (read_idx + 1 < syms.items.len and
                    std.mem.eql(u8, syms.items[read_idx], best_left) and
                    std.mem.eql(u8, syms.items[read_idx + 1], best_right))
                {
                    syms.items[write_idx] = merged;
                    write_idx += 1;
                    read_idx += 2;
                } else {
                    syms.items[write_idx] = syms.items[read_idx];
                    write_idx += 1;
                    read_idx += 1;
                }
            }
            syms.items.len = write_idx;
        }

        for (syms.items) |sym| {
            if (self.vocab.get(sym)) |id| {
                try out.append(out_alloc, id);
                continue;
            }
            if (self.byte_fallback) {
                var all_ok = true;
                var tmp_ids: [4]u32 = undefined;
                if (sym.len <= tmp_ids.len) {
                    for (sym, 0..) |b, bi| {
                        var hex_tok: [6]u8 = undefined;
                        _ = std.fmt.bufPrint(&hex_tok, "<0x{X:0>2}>", .{b}) catch unreachable;
                        if (self.vocab.get(&hex_tok)) |bid| {
                            tmp_ids[bi] = bid;
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if (all_ok) {
                        try out.appendSlice(out_alloc, tmp_ids[0..sym.len]);
                        continue;
                    }
                }
            }
            if (self.unk_id) |uid| {
                try out.append(out_alloc, uid);
                continue;
            }
            return error.UnknownToken;
        }
    }
};

// ── Single-Owner Unified `Tokenizer` ─────────────────────────────────────────

pub const Tokenizer = union(enum) {
    engine: *const engine_host.EngineHost,
    hf: HfTokenizer,

    /// Resolve the single active tokenizer:
    /// - Delegates to `host` when `host.ownsTokenizer()` (never opens `tokenizer.json`).
    /// - Otherwise loads `<model_dir>/tokenizer.json` as `HfTokenizer` and checks that its
    ///   max token ID fits within `host.info.vocab_size` when reported.
    pub fn init(allocator: Allocator, host: *const engine_host.EngineHost, model_dir: []const u8) TokenizerError!Tokenizer {
        if (host.ownsTokenizer()) {
            return .{ .engine = host };
        }
        var hf = try HfTokenizer.loadFromDir(allocator, model_dir);
        errdefer hf.deinit();
        if (host.info.vocab_size > 0 and hf.id_to_bytes.len > host.info.vocab_size) {
            return error.InvalidTokenizerJson;
        }
        return .{ .hf = hf };
    }

    pub fn fromHf(hf: HfTokenizer) Tokenizer {
        return .{ .hf = hf };
    }

    pub fn deinit(self: *Tokenizer) void {
        switch (self.*) {
            .engine => {},
            .hf => |*h| h.deinit(),
        }
        self.* = undefined;
    }

    pub fn encodeAlloc(self: *const Tokenizer, allocator: Allocator, text: []const u8, specials: bool) ![]u32 {
        return switch (self.*) {
            .engine => |h| h.tokenizeAlloc(allocator, text, specials),
            .hf => |*h| h.encodeAlloc(allocator, text, specials),
        };
    }

    pub fn tokenBytes(self: *const Tokenizer, token_id: u32) ?[]const u8 {
        return switch (self.*) {
            .engine => |h| h.tokenBytes(token_id),
            .hf => |*h| h.tokenBytes(token_id),
        };
    }
};

// ── Helpers: JSON Config Parsing, Decoding & Pre-Tokenization ────────────────

fn parseJsonU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |v| if (v >= 0 and v <= std.math.maxInt(u32)) @intCast(v) else null,
        else => null,
    };
}

fn parseOptionalBool(opt: ?std.json.Value) ?bool {
    const v = opt orelse return false;
    return switch (v) {
        .bool => |b| b,
        .null => false,
        else => null,
    };
}

fn parseNormalizer(aa: Allocator, val: std.json.Value, steps: *std.ArrayList(NormalizerStep)) TokenizerError!void {
    const obj = switch (val) {
        .object => |o| o,
        else => return error.InvalidTokenizerJson,
    };
    const t_val = obj.get("type") orelse return error.InvalidTokenizerJson;
    const t_str = switch (t_val) {
        .string => |s| s,
        else => return error.InvalidTokenizerJson,
    };

    if (std.mem.eql(u8, t_str, "Sequence")) {
        const list_v = obj.get("normalizers") orelse return error.InvalidTokenizerJson;
        const arr = switch (list_v) {
            .array => |a| a,
            else => return error.InvalidTokenizerJson,
        };
        for (arr.items) |sub| {
            try parseNormalizer(aa, sub, steps);
        }
        return;
    }

    if (std.mem.eql(u8, t_str, "Prepend")) {
        const p_v = obj.get("prepend") orelse return error.InvalidTokenizerJson;
        const p_s = switch (p_v) {
            .string => |s| s,
            else => return error.InvalidTokenizerJson,
        };
        try steps.append(aa, .{ .prepend = try aa.dupe(u8, p_s) });
        return;
    }

    if (std.mem.eql(u8, t_str, "Replace")) {
        const pat_v = obj.get("pattern") orelse return error.InvalidTokenizerJson;
        const pat_obj = switch (pat_v) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };
        const from_v = pat_obj.get("String") orelse return error.UnsupportedNormalizer;
        const from_s = switch (from_v) {
            .string => |s| s,
            else => return error.InvalidTokenizerJson,
        };
        const content_v = obj.get("content") orelse return error.InvalidTokenizerJson;
        const content_s = switch (content_v) {
            .string => |s| s,
            else => return error.InvalidTokenizerJson,
        };
        try steps.append(aa, .{ .replace = .{
            .from = try aa.dupe(u8, from_s),
            .to = try aa.dupe(u8, content_s),
        } });
        return;
    }

    return error.UnsupportedNormalizer;
}

fn parsePreTokenizer(aa: Allocator, val: std.json.Value, cfg: *PreTokenizerConfig) TokenizerError!void {
    const obj = switch (val) {
        .object => |o| o,
        else => return error.InvalidTokenizerJson,
    };
    const t_val = obj.get("type") orelse return error.InvalidTokenizerJson;
    const t_str = switch (t_val) {
        .string => |s| s,
        else => return error.InvalidTokenizerJson,
    };

    if (std.mem.eql(u8, t_str, "Sequence")) {
        const list_v = obj.get("pretokenizers") orelse return error.InvalidTokenizerJson;
        const arr = switch (list_v) {
            .array => |a| a,
            else => return error.InvalidTokenizerJson,
        };
        for (arr.items) |sub| {
            try parsePreTokenizer(aa, sub, cfg);
        }
        return;
    }

    if (std.mem.eql(u8, t_str, "ByteLevel")) {
        cfg.byte_level = true;
        if (obj.get("add_prefix_space")) |v| {
            switch (v) {
                .bool => |b| cfg.byte_level_add_prefix_space = b,
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }
        if (obj.get("use_regex")) |v| {
            switch (v) {
                .bool => |b| cfg.byte_level_use_regex = b,
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }
        return;
    }

    if (std.mem.eql(u8, t_str, "Metaspace")) {
        cfg.metaspace = true;
        if (obj.get("replacement")) |v| {
            switch (v) {
                .string => |s| {
                    if (s.len == 0) return error.InvalidTokenizerJson;
                    cfg.metaspace_replacement = try aa.dupe(u8, s);
                },
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }
        if (obj.get("prepend_scheme")) |v| {
            switch (v) {
                .string => |s| {
                    if (std.mem.eql(u8, s, "always")) {
                        cfg.metaspace_prepend = .always;
                    } else if (std.mem.eql(u8, s, "first")) {
                        cfg.metaspace_prepend = .first;
                    } else if (std.mem.eql(u8, s, "never")) {
                        cfg.metaspace_prepend = .never;
                    } else {
                        return error.InvalidTokenizerJson;
                    }
                },
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        } else if (obj.get("add_prefix_space")) |v| {
            switch (v) {
                .bool => |b| cfg.metaspace_prepend = if (b) .always else .never,
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }
        if (obj.get("split")) |v| {
            switch (v) {
                .bool => |b| cfg.metaspace_split = b,
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }
        return;
    }

    if (std.mem.eql(u8, t_str, "Split")) {
        // Only accept exact known Split patterns with behavior="Isolated" and invert=false.
        const beh_v = obj.get("behavior") orelse return error.UnsupportedPreTokenizer;
        if (beh_v != .string or !std.mem.eql(u8, beh_v.string, "Isolated")) {
            return error.UnsupportedPreTokenizer;
        }
        if (obj.get("invert")) |inv_v| {
            switch (inv_v) {
                .bool => |b| if (b) return error.UnsupportedPreTokenizer,
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }
        const pat_v = obj.get("pattern") orelse return error.UnsupportedPreTokenizer;
        const pat_obj = switch (pat_v) {
            .object => |o| o,
            else => return error.UnsupportedPreTokenizer,
        };
        const rx_v = pat_obj.get("Regex") orelse return error.UnsupportedPreTokenizer;
        const rx_s = switch (rx_v) {
            .string => |s| s,
            else => return error.InvalidTokenizerJson,
        };
        if (std.mem.eql(u8, rx_s, LLAMA3_SPLIT_REGEX)) {
            cfg.split_pattern = .llama3;
            return;
        }
        return error.UnsupportedPreTokenizer;
    }

    return error.UnsupportedPreTokenizer;
}

fn parseDecoder(aa: Allocator, val: std.json.Value, cfg: *DecoderConfig) TokenizerError!void {
    const obj = switch (val) {
        .object => |o| o,
        else => return error.InvalidTokenizerJson,
    };
    const t_val = obj.get("type") orelse return error.InvalidTokenizerJson;
    const t_str = switch (t_val) {
        .string => |s| s,
        else => return error.InvalidTokenizerJson,
    };

    if (std.mem.eql(u8, t_str, "Sequence")) {
        const list_v = obj.get("decoders") orelse return error.InvalidTokenizerJson;
        const arr = switch (list_v) {
            .array => |a| a,
            else => return error.InvalidTokenizerJson,
        };
        for (arr.items) |sub| {
            try parseDecoder(aa, sub, cfg);
        }
        return;
    }

    if (std.mem.eql(u8, t_str, "ByteLevel")) {
        cfg.byte_level = true;
        return;
    }
    if (std.mem.eql(u8, t_str, "Metaspace")) {
        cfg.metaspace = true;
        if (obj.get("replacement")) |v| {
            switch (v) {
                .string => |s| {
                    if (s.len == 0) return error.InvalidTokenizerJson;
                    cfg.metaspace_replacement = try aa.dupe(u8, s);
                },
                .null => {},
                else => return error.InvalidTokenizerJson,
            }
        }
        return;
    }
    if (std.mem.eql(u8, t_str, "ByteFallback")) {
        cfg.byte_fallback = true;
        return;
    }
    if (std.mem.eql(u8, t_str, "Replace")) {
        const pat = obj.get("pattern") orelse return error.InvalidTokenizerJson;
        const pat_obj = switch (pat) {
            .object => |o| o,
            else => return error.InvalidTokenizerJson,
        };
        const s_val = pat_obj.get("String") orelse return error.UnsupportedDecoder;
        const s_str = switch (s_val) {
            .string => |s| s,
            else => return error.InvalidTokenizerJson,
        };
        if (s_str.len == 0) return error.InvalidTokenizerJson;
        cfg.replace_from = try aa.dupe(u8, s_str);

        const c_val = obj.get("content") orelse return error.InvalidTokenizerJson;
        const c_str = switch (c_val) {
            .string => |s| s,
            else => return error.InvalidTokenizerJson,
        };
        cfg.replace_to = try aa.dupe(u8, c_str);
        return;
    }
    // Streaming no-op decoders for per-token byte lookup.
    if (std.mem.eql(u8, t_str, "Fuse") or
        std.mem.eql(u8, t_str, "Strip") or
        std.mem.eql(u8, t_str, "BPEDecoder"))
    {
        return;
    }

    return error.UnsupportedDecoder;
}

fn validatePostProcessor(val: std.json.Value) TokenizerError!void {
    const obj = switch (val) {
        .object => |o| o,
        else => return error.InvalidTokenizerJson,
    };
    const t_val = obj.get("type") orelse return error.InvalidTokenizerJson;
    const t_str = switch (t_val) {
        .string => |s| s,
        else => return error.InvalidTokenizerJson,
    };

    if (std.mem.eql(u8, t_str, "ByteLevel")) {
        // ByteLevel post-processor only trims offsets; it never inserts BOS/EOS tokens.
        return;
    }
    if (std.mem.eql(u8, t_str, "Sequence")) {
        const list_v = obj.get("processors") orelse return error.InvalidTokenizerJson;
        const arr = switch (list_v) {
            .array => |a| a,
            else => return error.InvalidTokenizerJson,
        };
        for (arr.items) |sub| {
            try validatePostProcessor(sub);
        }
        return;
    }

    return error.UnsupportedPostProcessor;
}

fn parseByteFallbackToken(piece: []const u8) ?u8 {
    // Matches `<0xHH>` (exact 6 ASCII bytes).
    if (piece.len != 6) return null;
    if (!std.mem.startsWith(u8, piece, "<0x") or piece[5] != '>') return null;
    return std.fmt.parseInt(u8, piece[3..5], 16) catch null;
}

fn decodePiece(aa: Allocator, piece: []const u8, dec: *const DecoderConfig) Allocator.Error![]const u8 {
    if (dec.byte_fallback) {
        if (parseByteFallbackToken(piece)) |raw_b| {
            const single = try aa.alloc(u8, 1);
            single[0] = raw_b;
            return single;
        }
    }
    if (dec.byte_level) {
        return byteLevelDecode(aa, piece);
    }
    if (dec.metaspace) {
        return replaceAllAlloc(aa, piece, dec.metaspace_replacement, " ");
    }
    if (dec.replace_from) |from| {
        return replaceAllAlloc(aa, piece, from, dec.replace_to);
    }
    return piece;
}

fn replaceAllAlloc(aa: Allocator, input: []const u8, from: []const u8, to: []const u8) Allocator.Error![]const u8 {
    if (from.len == 0 or std.mem.indexOf(u8, input, from) == null) return input;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < input.len) {
        if (i + from.len <= input.len and std.mem.eql(u8, input[i .. i + from.len], from)) {
            try out.appendSlice(aa, to);
            i += from.len;
        } else {
            try out.append(aa, input[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(aa);
}

fn isAsciiSpace(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

const DecodedCp = struct { cp: u21, len: usize };

fn decodeCpAt(s: []const u8, pos: usize) DecodedCp {
    const slen = std.unicode.utf8ByteSequenceLength(s[pos]) catch return .{ .cp = s[pos], .len = 1 };
    if (pos + slen > s.len) return .{ .cp = s[pos], .len = 1 };
    const cp = std.unicode.utf8Decode(s[pos .. pos + slen]) catch return .{ .cp = s[pos], .len = 1 };
    return .{ .cp = cp, .len = slen };
}

fn isUnicodeWhitespace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or
        cp == 0x00A0 or cp == 0x1680 or (cp >= 0x2000 and cp <= 0x200A) or cp == 0x2028 or
        cp == 0x2029 or cp == 0x202F or cp == 0x205F or cp == 0x3000;
}

fn isUnicodeDigit(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

fn isUnicodeLetter(cp: u21) bool {
    if ((cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z')) return true;
    if (cp < 0x80) return false;
    // Latin Extended, Greek, Cyrillic, Arabic, Hebrew, Devanagari, Hangul, Hiragana, Katakana, CJK Ideographs.
    if ((cp >= 0x00C0 and cp <= 0x024F and cp != 0x00D7 and cp != 0x00F7) or
        (cp >= 0x0370 and cp <= 0x052F) or
        (cp >= 0x0590 and cp <= 0x06FF) or
        (cp >= 0x0900 and cp <= 0x097F) or
        (cp >= 0x3040 and cp <= 0x309F) or
        (cp >= 0x30A0 and cp <= 0x30FF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xAC00 and cp <= 0xD7AF))
    {
        return true;
    }
    return false;
}

fn matchContraction(s: []const u8, start: usize, case_insensitive: bool) ?usize {
    if (s[start] != '\'' or start + 1 >= s.len) return null;
    const c1 = if (case_insensitive) std.ascii.toLower(s[start + 1]) else s[start + 1];
    if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return start + 2;
    if (start + 2 < s.len) {
        const c2 = if (case_insensitive) std.ascii.toLower(s[start + 2]) else s[start + 2];
        if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
            return start + 3;
        }
    }
    return null;
}

/// Exact GPT-2 ByteLevel regex:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn nextGpt2Chunk(s: []const u8, start: usize) usize {
    const n = s.len;
    if (start >= n) return n;

    if (matchContraction(s, start, false)) |end| return end;

    const first = decodeCpAt(s, start);

    // Optional single space followed by letters, digits, or non-space/letter/digit punctuation.
    if (first.cp == ' ' and start + 1 < n) {
        const next_cp = decodeCpAt(s, start + 1);
        if (isUnicodeLetter(next_cp.cp)) {
            var i = start + 1;
            while (i < n) {
                const d = decodeCpAt(s, i);
                if (!isUnicodeLetter(d.cp)) break;
                i += d.len;
            }
            return i;
        }
        if (isUnicodeDigit(next_cp.cp)) {
            var i = start + 1;
            while (i < n) {
                const d = decodeCpAt(s, i);
                if (!isUnicodeDigit(d.cp)) break;
                i += d.len;
            }
            return i;
        }
        if (!isUnicodeWhitespace(next_cp.cp)) {
            var i = start + 1;
            while (i < n) {
                const d = decodeCpAt(s, i);
                if (isUnicodeWhitespace(d.cp) or isUnicodeLetter(d.cp) or isUnicodeDigit(d.cp)) break;
                i += d.len;
            }
            return i;
        }
    }

    if (isUnicodeLetter(first.cp)) {
        var i = start;
        while (i < n) {
            const d = decodeCpAt(s, i);
            if (!isUnicodeLetter(d.cp)) break;
            i += d.len;
        }
        return i;
    }

    if (isUnicodeDigit(first.cp)) {
        var i = start;
        while (i < n) {
            const d = decodeCpAt(s, i);
            if (!isUnicodeDigit(d.cp)) break;
            i += d.len;
        }
        return i;
    }

    if (!isUnicodeWhitespace(first.cp)) {
        var i = start;
        while (i < n) {
            const d = decodeCpAt(s, i);
            if (isUnicodeWhitespace(d.cp) or isUnicodeLetter(d.cp) or isUnicodeDigit(d.cp)) break;
            i += d.len;
        }
        return i;
    }

    // \s+(?!\S) | \s+
    var i = start;
    var last_start = start;
    while (i < n) {
        const d = decodeCpAt(s, i);
        if (!isUnicodeWhitespace(d.cp)) break;
        last_start = i;
        i += d.len;
    }
    if (i < n and last_start > start) return last_start;
    return i;
}

/// Exact Llama 3 Split regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn nextLlama3Chunk(s: []const u8, start: usize) usize {
    const n = s.len;
    if (start >= n) return n;

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (matchContraction(s, start, true)) |end| return end;

    const first = decodeCpAt(s, start);

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (isUnicodeLetter(first.cp)) {
        var i = start;
        while (i < n) {
            const d = decodeCpAt(s, i);
            if (!isUnicodeLetter(d.cp)) break;
            i += d.len;
        }
        return i;
    }
    if (first.cp != '\r' and first.cp != '\n' and !isUnicodeDigit(first.cp) and start + first.len < n) {
        const next_cp = decodeCpAt(s, start + first.len);
        if (isUnicodeLetter(next_cp.cp)) {
            var i = start + first.len;
            while (i < n) {
                const d = decodeCpAt(s, i);
                if (!isUnicodeLetter(d.cp)) break;
                i += d.len;
            }
            return i;
        }
    }

    // 3. \p{N}{1,3}
    if (isUnicodeDigit(first.cp)) {
        var i = start;
        var count: usize = 0;
        while (i < n and count < 3) : (count += 1) {
            const d = decodeCpAt(s, i);
            if (!isUnicodeDigit(d.cp)) break;
            i += d.len;
        }
        return i;
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    if (first.cp == ' ' and start + 1 < n) {
        const next_cp = decodeCpAt(s, start + 1);
        if (!isUnicodeWhitespace(next_cp.cp) and !isUnicodeLetter(next_cp.cp) and !isUnicodeDigit(next_cp.cp)) {
            var i = start + 1;
            while (i < n) {
                const d = decodeCpAt(s, i);
                if (isUnicodeWhitespace(d.cp) or isUnicodeLetter(d.cp) or isUnicodeDigit(d.cp)) break;
                i += d.len;
            }
            while (i < n and (s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
            return i;
        }
    }
    if (!isUnicodeWhitespace(first.cp)) {
        var i = start;
        while (i < n) {
            const d = decodeCpAt(s, i);
            if (isUnicodeWhitespace(d.cp) or isUnicodeLetter(d.cp) or isUnicodeDigit(d.cp)) break;
            i += d.len;
        }
        while (i < n and (s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
        return i;
    }

    // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
    var i = start;
    var last_nl_end: ?usize = null;
    var last_ws_start = start;
    while (i < n) {
        const d = decodeCpAt(s, i);
        if (!isUnicodeWhitespace(d.cp)) break;
        last_ws_start = i;
        i += d.len;
        if (d.cp == '\r' or d.cp == '\n') {
            last_nl_end = i;
        }
    }
    if (last_nl_end) |nl_end| return nl_end;
    if (i < n and last_ws_start > start) return last_ws_start;
    return i;
}
