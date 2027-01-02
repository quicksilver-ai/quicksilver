// SPDX-License-Identifier: Apache-2.0

//! Single-owner host tokenizer and chat-template bridge for `quickserve` (D4/D5/D6/D7/D10).
//!
//! Production serving (`qsrv`) always runs through `packages/quicktok`:
//! - Tokenization (`Tokenizer.initQuicktok`) enforces explicit `EncodeOptions`
//!   (`add_special_tokens`, `encode_special_tokens`) with no silent defaults (D5/D6).
//! - Output decoding (`DecodeStream`) uses `quicktok`'s stateful `DecodeStream` for both
//!   streaming and non-streaming responses (P6).
//! - Chat prompt rendering (`ChatTemplate.initQuicktok`) routes raw OpenAI request JSON
//!   through `quicktok`'s single-owner D10 normalizer and Jinja2 chat-template engine.
//!   renderer, selecting `tool_use` when non-empty `tools` are provided and a `tool_use`
//!   variant is present.
//! - Engine text hooks (`tokenize`, `token_bytes`, `render`) are never called (D7).
//!
//! Headless CPU unit tests may construct `.mock` adapters via `Tokenizer.initMock` /
//! `ChatTemplate.initMock` for isolated HTTP and scheduler testing.

const std = @import("std");
const fsopen = @import("fsopen");
const qt = @import("quicktok");

const Allocator = std.mem.Allocator;

pub const EncodeOptions = qt.EncodeOptions;

/// Private encoding policy for `encodeChatAlloc` (D5/D6, #1617):
/// - `add_special_tokens = false`: template already emitted exact BOS (prevents double-BOS).
/// - `encode_special_tokens = false`: recognize control tokens ONLY in `.template`-origin spans.
const CHAT_ENCODE_OPTS: EncodeOptions = .{
    .add_special_tokens = false,
    .encode_special_tokens = false,
};

pub const TokenizerError = error{
    TokenizerUnavailable,
    TokenizerOverflow,
    EncodeFailed,
    DecodeFailed,
    InvalidUtf8,
    InvalidArg,
    OutOfMemory,
};

/// Dedicated `<think>` / `</think>` token ID pair resolved once when a tokenizer loads.
pub const ThinkTokenPair = struct {
    open_id: u32,
    close_id: u32,
};

pub const MockTokenizer = struct {
    ctx: ?*anyopaque = null,
    encode_fn: *const fn (ctx: ?*anyopaque, allocator: Allocator, text: []const u8, opts: EncodeOptions) TokenizerError![]u32,
    token_bytes_fn: *const fn (ctx: ?*anyopaque, token_id: u32) ?[]const u8,
    decode_step_fn: ?*const fn (ctx: ?*anyopaque, token_id: u32) TokenizerError!?[]const u8 = null,
    decode_flush_fn: ?*const fn (ctx: ?*anyopaque) TokenizerError!?[]const u8 = null,
    decode_reset_fn: ?*const fn (ctx: ?*anyopaque) void = null,
    token_to_id_fn: ?*const fn (ctx: ?*anyopaque, text: []const u8) ?u32 = null,
    is_special_token_fn: ?*const fn (ctx: ?*anyopaque, token_id: u32) bool = null,
    new_decode_stream_err: ?TokenizerError = null,
    think_tokens: ?ThinkTokenPair = null,
};

pub const DecodeStream = union(enum) {
    quicktok: qt.DecodeStream,
    mock: MockTokenizer,

    /// Step the stateful decoder by one token ID.
    /// Returns `null` while buffering (e.g. incomplete multi-byte UTF-8 / ByteFallback or
    /// skipped special token), or a borrowed UTF-8 slice valid until the next `step()` / `deinit()`.
    pub fn step(self: *DecodeStream, id: u32) TokenizerError!?[]const u8 {
        return switch (self.*) {
            .quicktok => |*ds| try ds.step(id),
            .mock => |m| blk: {
                if (m.decode_step_fn) |step_fn| {
                    const s = (try step_fn(m.ctx, id)) orelse break :blk null;
                    break :blk if (s.len > 0) s else null;
                }
                const s = m.token_bytes_fn(m.ctx, id) orelse break :blk null;
                break :blk if (s.len > 0) s else null;
            },
        };
    }

    /// Flush any trailing buffered bytes (the start of a character that has no end)
    /// at EOS or before a channel reset (#1619).
    pub fn flush(self: *DecodeStream) TokenizerError!?[]const u8 {
        return switch (self.*) {
            .quicktok => |*ds| try ds.flush(),
            .mock => |m| blk: {
                if (m.decode_flush_fn) |flush_fn| {
                    const s = (try flush_fn(m.ctx)) orelse break :blk null;
                    break :blk if (s.len > 0) s else null;
                }
                break :blk null;
            },
        };
    }

    /// Whether tokens were fed whose text is not returned yet (an incomplete character).
    pub fn holdsText(self: *const DecodeStream) bool {
        return switch (self.*) {
            .quicktok => |*ds| ds.holds_text,
            .mock => false,
        };
    }

    /// Reset rolling decode state when crossing a `<think>` / `</think>` control-token boundary.
    pub fn reset(self: *DecodeStream) void {
        switch (self.*) {
            .quicktok => |*ds| ds.reset(),
            .mock => |m| if (m.decode_reset_fn) |reset_fn| reset_fn(m.ctx),
        }
    }

    pub fn deinit(self: *DecodeStream) void {
        switch (self.*) {
            .quicktok => |*ds| ds.deinit(),
            .mock => {},
        }
        self.* = undefined;
    }
};

fn mapQuicktokErr(err: qt.Error) TokenizerError {
    return switch (err) {
        error.InvalidUtf8 => error.InvalidUtf8,
        error.InvalidArg => error.InvalidArg,
        error.DecodeFailed => error.DecodeFailed,
        else => error.EncodeFailed,
    };
}

pub const QuicktokTokenizer = struct {
    tok: *const qt.Tokenizer,
    think_tokens: ?ThinkTokenPair = null,
};

pub const Tokenizer = union(enum) {
    quicktok: QuicktokTokenizer,
    mock: MockTokenizer,

    /// Production single-owner tokenizer backed by `packages/quicktok` (D7).
    /// Resolves the `<think>` / `</think>` token ID pair once at load time.
    pub fn initQuicktok(tok: *const qt.Tokenizer) Tokenizer {
        const open_id = tok.tokenToId("<think>");
        const close_id = tok.tokenToId("</think>");
        const pair: ?ThinkTokenPair = if (open_id != null and close_id != null and open_id.? != close_id.?)
            .{ .open_id = open_id.?, .close_id = close_id.? }
        else
            null;
        return .{ .quicktok = .{
            .tok = tok,
            .think_tokens = pair,
        } };
    }

    /// Headless unit-test adapter for isolated HTTP and scheduler tests.
    pub fn initMock(mock: MockTokenizer) Tokenizer {
        return .{ .mock = mock };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.* = undefined;
    }

    /// Return the `<think>` / `</think>` token ID pair if both exist as distinct tokens
    /// in this tokenizer; `null` otherwise.
    pub fn thinkTokens(self: *const Tokenizer) ?ThinkTokenPair {
        return switch (self.*) {
            .quicktok => |q| q.think_tokens,
            .mock => |m| m.think_tokens,
        };
    }

    /// Look up the exact token ID for a vocabulary or added/special token string.
    pub fn tokenToId(self: *const Tokenizer, text: []const u8) ?u32 {
        return switch (self.*) {
            .quicktok => |q| q.tok.tokenToId(text),
            .mock => |m| if (m.token_to_id_fn) |f| f(m.ctx, text) else null,
        };
    }

    /// Return `true` iff `token_id` is flagged `special: true` (skipped by `skip_special_tokens`).
    pub fn isSpecialToken(self: *const Tokenizer, token_id: u32) bool {
        return switch (self.*) {
            .quicktok => |q| q.tok.isSpecialToken(token_id),
            .mock => |m| if (m.is_special_token_fn) |f| f(m.ctx, token_id) else false,
        };
    }

    /// Encode raw untrusted request text as plain text (`encode_special_tokens = true`),
    /// never recognizing control tokens inside request bytes.
    pub fn encodePlainAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        text: []const u8,
        add_special_tokens: bool,
    ) TokenizerError![]u32 {
        const opts: EncodeOptions = .{
            .add_special_tokens = add_special_tokens,
            .encode_special_tokens = true,
        };
        return switch (self.*) {
            .quicktok => |q| q.tok.encodeAlloc(allocator, text, opts) catch |err| switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => |e| mapQuicktokErr(e),
            },
            .mock => |m| m.encode_fn(m.ctx, allocator, text, opts),
        };
    }

    /// Encode origin-tagged chat or tool-opener spans (`RenderedChat`) on the `quicktok` path so
    /// control tokens are recognized ONLY in `.template`-origin spans (#1617).
    pub fn encodeChatAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        rendered: *const RenderedChat,
    ) TokenizerError![]u32 {
        return switch (self.*) {
            .quicktok => |q| switch (rendered.*) {
                .spans => |*s| q.tok.encodeSpansAlloc(allocator, s, CHAT_ENCODE_OPTS) catch |err| switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    else => |e| mapQuicktokErr(e),
                },
                // Production `quicktok` chat encoding must always preserve byte-level `Origin`
                // spans; refuse flat `.text` fail-closed so no caller can silently bypass #1617.
                .text => error.InvalidArg,
            },
            .mock => |m| m.encode_fn(m.ctx, allocator, rendered.bytes(), CHAT_ENCODE_OPTS),
        };
    }

    /// Number of `prompt_tokens` that the next turn of the chat repeats: those before the generation
    /// prompt. 0 if that point is unknown. `prompt_tokens` is `encodeChatAlloc` of `rendered`.
    pub fn historyLen(
        self: *const Tokenizer,
        allocator: Allocator,
        rendered: *const RenderedChat,
        prompt_tokens: []const u32,
    ) Allocator.Error!u32 {
        if (self.* != .quicktok or rendered.* != .spans) return 0;
        const n = self.quicktok.tok.tokensBeforeGenerationPrompt(allocator, &rendered.spans, prompt_tokens) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return 0,
        };
        return std.math.cast(u32, n) orelse 0;
    }

    pub fn newDecodeStream(self: *const Tokenizer, skip_special_tokens: bool) TokenizerError!DecodeStream {
        return switch (self.*) {
            .quicktok => |q| .{
                .quicktok = q.tok.newDecodeStream(skip_special_tokens) catch |err| return mapQuicktokErr(err),
            },
            .mock => |m| blk: {
                if (m.new_decode_stream_err) |err| return err;
                break :blk .{ .mock = m };
            },
        };
    }

    /// Decode a single token ID into its exact raw bytes for OpenAI `logprobs` (`bytes` field)
    /// and prompt inspection (#1619). Preserves raw partial UTF-8 bytes without U+FFFD loss.
    /// Caller owns the returned slice (allocated from `allocator`).
    pub fn tokenBytesAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        token_id: u32,
    ) Allocator.Error![]u8 {
        return switch (self.*) {
            .quicktok => |q| blk: {
                if (try q.tok.decodeTokenRawBytesAlloc(allocator, token_id)) |raw| {
                    break :blk raw;
                }
                break :blk allocator.alloc(u8, 0);
            },
            .mock => |m| allocator.dupe(u8, m.token_bytes_fn(m.ctx, token_id) orelse ""),
        };
    }
};

pub const ToolChoice = qt.ToolChoice;
pub const ToolDialect = qt.ToolDialect;
pub const ParsedToolCall = qt.ParsedToolCall;
pub const ReadStatus = qt.ReadStatus;
pub const CallSpan = qt.CallSpan;
pub const TextEnd = qt.TextEnd;
pub const ParsedToolResult = qt.ParsedToolResult;
pub const ForcedTool = qt.ForcedTool;
pub const ToolScan = qt.ToolScan;
pub const detectToolDialect = qt.detectToolDialect;
pub const dialectPassthroughMarkers = qt.dialectPassthroughMarkers;
pub const stripMarkersAlloc = qt.stripMarkersAlloc;
pub const cleanNonToolTextAlloc = qt.cleanNonToolTextAlloc;
pub const freeParsedToolCalls = qt.freeParsedToolCalls;
pub const parseToolCallsFromContentAlloc = qt.parseToolCallsFromContentAlloc;
pub const visibleToolPreamble = qt.visibleToolPreamble;
pub const unsentContent = qt.unsentContent;
pub const streamShouldBufferForTools = qt.streamShouldBufferForTools;
pub const toolCallFinishReason = qt.toolCallFinishReason;
pub const shouldParseToolCalls = qt.shouldParseToolCalls;
pub const forcedToolOpenerSpansAlloc = qt.forcedToolOpenerSpansAlloc;

pub const validateTemplateKwargs = qt.validateTemplateKwargs;
pub const validateTools = qt.validateTools;

pub fn validateToolChoice(val: std.json.Value) TemplateRenderError!ToolChoice {
    return qt.validateToolChoice(val) catch |err| switch (err) {
        error.UnsupportedFeature => error.UnsupportedFeature,
        error.UnsupportedContentPart => error.UnsupportedContentPart,
        error.InvalidUtf8 => error.InvalidUtf8,
        else => error.InvalidArg,
    };
}

pub fn resolveForcedTool(choice: ToolChoice, tools_val: ?std.json.Value) TemplateRenderError!?ForcedTool {
    return qt.resolveForcedTool(choice, tools_val) catch |err| switch (err) {
        error.UnsupportedFeature => error.UnsupportedFeature,
        error.UnsupportedContentPart => error.UnsupportedContentPart,
        error.InvalidUtf8 => error.InvalidUtf8,
        else => error.InvalidArg,
    };
}

pub fn lastQuicktokErrorAlloc(allocator: Allocator) Allocator.Error!?[]u8 {
    const msg = try qt.lastErrorAlloc(allocator);
    if (msg.len == 0) {
        allocator.free(msg);
        return null;
    }
    return msg;
}

/// Format raw token bytes as a valid, injective UTF-8 string for OpenAI `logprobs`
/// (`token`, `tokens[]`, and `/v1/completions` `top_logprobs` JSON object keys) (#1619).
/// Valid UTF-8 is returned verbatim; non-UTF-8 byte sequences are formatted as
/// `"bytes:\\xHH..."` so distinct partial-UTF-8 tokens never collide on `"\uFFFD"`.
pub fn formatLogprobTokenAlloc(allocator: Allocator, raw: []const u8) Allocator.Error![]u8 {
    if (std.unicode.utf8ValidateSlice(raw)) {
        return allocator.dupe(u8, raw);
    }
    const prefix = "bytes:";
    const out = try allocator.alloc(u8, prefix.len + raw.len * 4);
    @memcpy(out[0..prefix.len], prefix);
    const hex = "0123456789abcdef";
    for (raw, 0..) |b, i| {
        const off = prefix.len + i * 4;
        out[off] = '\\';
        out[off + 1] = 'x';
        out[off + 2] = hex[b >> 4];
        out[off + 3] = hex[b & 0x0f];
    }
    return out;
}

pub const TemplateRenderError = error{
    InvalidArg,
    InvalidUtf8,
    TemplateError,
    UnsupportedFeature,
    UnsupportedContentPart,
    OutOfMemory,
};

pub const MockChatTemplate = struct {
    ctx: ?*anyopaque = null,
    /// Render normalized or raw chat request JSON into prompt text (encoded with `CHAT_ENCODE_OPTS`).
    render_fn: *const fn (ctx: ?*anyopaque, allocator: Allocator, raw_json: []const u8, has_tools: bool) TemplateRenderError![]u8,
    /// Optional raw Jinja2 source for `forcedToolOpenerAlloc` in mock HTTP tests.
    source_bytes: ?[]const u8 = null,
};

pub const QuicktokTemplateSet = struct {
    default_tpl: *const qt.Template,
    tool_use_tpl: ?*const qt.Template = null,
};

pub const RenderedChat = union(enum) {
    spans: qt.RenderedSpans,
    text: []u8,

    pub fn bytes(self: *const RenderedChat) []const u8 {
        return switch (self.*) {
            .spans => |*s| s.bytes,
            .text => |t| t,
        };
    }

    pub fn imageUrls(self: *const RenderedChat) []const []u8 {
        return switch (self.*) {
            .spans => |*s| s.image_urls,
            .text => &.{},
        };
    }

    pub fn deinit(self: *RenderedChat, allocator: Allocator) void {
        switch (self.*) {
            .spans => |*s| s.deinit(allocator),
            .text => |t| allocator.free(t),
        }
        self.* = undefined;
    }
};

/// Single owner for the `qsrv` policy mapping role `developer` to `system` when a template
/// does not reference `developer` (#1880).
pub fn shouldRewriteDeveloperRole(template_source: []const u8) bool {
    return std.mem.indexOf(u8, template_source, "'developer'") == null and
        std.mem.indexOf(u8, template_source, "\"developer\"") == null;
}

/// The request with the role `developer` as `system`, for a template that does not name `developer`: it would drop the
/// message or refuse the request (#1880). `arena` keeps the result. A request that is not valid stays as it is, and the
/// render step reports it.
fn requestForTemplateAlloc(arena: Allocator, raw_req_json: []const u8, template_source: []const u8) Allocator.Error![]const u8 {
    if (std.mem.indexOf(u8, raw_req_json, "developer") == null) return raw_req_json;
    if (!shouldRewriteDeveloperRole(template_source)) return raw_req_json;
    var root = qt.json.parseFromSliceLeaky(std.json.Value, arena, raw_req_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return raw_req_json,
    };
    if (root != .object) return raw_req_json;
    const messages = root.object.getPtr("messages") orelse return raw_req_json;
    if (messages.* != .array) return raw_req_json;
    for (messages.array.items) |*m| {
        if (m.* != .object) continue;
        const role = m.object.getPtr("role") orelse continue;
        if (role.* == .string) role.* = .{ .string = qt.canonicalRole(role.string) };
    }
    return std.json.Stringify.valueAlloc(arena, root, .{});
}

pub const ChatTemplate = union(enum) {
    quicktok: QuicktokTemplateSet,
    mock: MockChatTemplate,

    pub fn initQuicktok(default_tpl: *const qt.Template, tool_use_tpl: ?*const qt.Template) ChatTemplate {
        return .{ .quicktok = .{
            .default_tpl = default_tpl,
            .tool_use_tpl = tool_use_tpl,
        } };
    }

    pub fn initMock(mock: MockChatTemplate) ChatTemplate {
        return .{ .mock = mock };
    }

    /// Single-pass normalize + render from pre-sliced top-level chat fields.
    /// `work_alloc` (backing freeing allocator) holds transient parse/Jinja scratch and releases it
    /// before returning; `out_alloc` receives only the final rendered spans/text.
    pub fn renderSlicesAlloc(
        self: *const ChatTemplate,
        work_alloc: Allocator,
        out_alloc: Allocator,
        slices: qt.ChatRawSlices,
        raw_req_json: []const u8,
        now_unix_secs: ?i64,
        has_tools: bool,
        options: qt.RenderOptions,
    ) TemplateRenderError!RenderedChat {
        return switch (self.*) {
            .quicktok => |set| blk: {
                const tpl = if (has_tools and set.tool_use_tpl != null) set.tool_use_tpl.? else set.default_tpl;
                var eff_options = options;
                eff_options.developer_as_system = shouldRewriteDeveloperRole(tpl.sourceBytes());
                const sp = tpl.renderSlicesOptionsAlloc(work_alloc, out_alloc, slices, now_unix_secs, eff_options) catch |err| return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    error.InvalidArg => error.InvalidArg,
                    error.InvalidUtf8 => error.InvalidUtf8,
                    error.UnsupportedFeature => error.UnsupportedFeature,
                    error.UnsupportedContentPart => error.UnsupportedContentPart,
                    else => error.TemplateError,
                };
                break :blk .{ .spans = sp };
            },
            .mock => |m| .{ .text = try m.render_fn(m.ctx, out_alloc, raw_req_json, has_tools) },
        };
    }

    /// Normalize (D10) and render an OpenAI `/v1/chat/completions` JSON request body into
    /// origin-tagged prompt spans ready for `Tokenizer.encodeChatAlloc(..., CHAT_ENCODE_OPTS)`.
    pub fn renderSpansAlloc(
        self: *const ChatTemplate,
        allocator: Allocator,
        raw_req_json: []const u8,
        now_unix_secs: ?i64,
        has_tools: bool,
        options: qt.RenderOptions,
    ) TemplateRenderError!RenderedChat {
        return switch (self.*) {
            .quicktok => |set| blk: {
                const tpl = if (has_tools and set.tool_use_tpl != null) set.tool_use_tpl.? else set.default_tpl;
                var arena = std.heap.ArenaAllocator.init(allocator);
                defer arena.deinit();
                const req_json = try requestForTemplateAlloc(arena.allocator(), raw_req_json, tpl.sourceBytes());
                const sp = tpl.renderSpansOptionsAlloc(allocator, req_json, now_unix_secs, options) catch |err| return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    error.InvalidArg => error.InvalidArg,
                    error.InvalidUtf8 => error.InvalidUtf8,
                    error.UnsupportedFeature => error.UnsupportedFeature,
                    error.UnsupportedContentPart => error.UnsupportedContentPart,
                    else => error.TemplateError,
                };
                break :blk .{ .spans = sp };
            },
            .mock => |m| .{ .text = try m.render_fn(m.ctx, allocator, raw_req_json, has_tools) },
        };
    }

    /// Return the active template's raw Jinja2 source (used by `forcedToolOpenerAlloc`).
    pub fn sourceBytes(self: *const ChatTemplate, has_tools: bool) ?[]const u8 {
        return switch (self.*) {
            .quicktok => |set| blk: {
                const tpl = if (has_tools and set.tool_use_tpl != null) set.tool_use_tpl.? else set.default_tpl;
                break :blk tpl.sourceBytes();
            },
            .mock => |m| m.source_bytes,
        };
    }

    /// Detect the tool-call dialect of the active chat template (`.none` for unknown templates).
    /// Single owner shared by tool parsing, forced `tool_choice` openers, and startup diagnostics.
    pub fn toolDialect(self: *const ChatTemplate, has_tools: bool) ToolDialect {
        return detectToolDialect(self.sourceBytes(has_tools));
    }

    /// Return the last diagnostic message for the current thread (if backed by `quicktok`).
    pub fn lastErrorAlloc(self: *const ChatTemplate, allocator: Allocator) Allocator.Error!?[]u8 {
        return switch (self.*) {
            .quicktok => lastQuicktokErrorAlloc(allocator),
            .mock => null,
        };
    }
};

pub const TemplateStatus = union(enum) {
    available: *const ChatTemplate,
    unavailable,
};

/// The start line and the answer to a chat request when there is no template.
pub const NO_CHAT_TEMPLATE = "the model has no chat template (looked in the model folder for chat_template.jinja, 'chat_template' in tokenizer_config.json and the metadata of a GGUF, and in the engine package for chat_template.jinja); pass --chat-template <file>, or use /v1/completions";

/// The one place that decides which chat templates qsrv uses (#2079): the file or the variant that the user names, else
/// those of the model directory, else `ENGINE_FILE` of the engine package, else none. There is no built-in template.
pub const ChatTemplates = struct {
    /// Found by its name in the top folder of an engine package, like the folder `recipes`.
    pub const ENGINE_FILE = "chat_template.jinja";

    pub const Source = enum { none, option, model_dir, engine_package };

    pub const Places = struct {
        model_dir: []const u8,
        /// Null if the engine is not a package.
        engine_dir: ?[]const u8 = null,
        file: ?[]const u8 = null,
        variant: ?[]const u8 = null,
    };

    source: Source = .none,
    default: ?qt.Template = null,
    /// For requests with tools, if the model directory has one of its own for them.
    tool_use: ?qt.Template = null,

    pub const OpenResult = union(enum) {
        ok: ChatTemplates,
        failed: Failure,
    };

    /// What failed, for the user. A text that is too long is cut.
    pub const Failure = struct {
        buf: [2048]u8 = undefined,
        len: usize = 0,

        pub fn message(self: *const Failure) []const u8 {
            return self.buf[0..self.len];
        }
    };

    /// qsrv must not start with another template than the one that the user means, so every error is a failure. Only a
    /// place without a template makes it look in the next one.
    pub fn open(allocator: Allocator, places: Places) OpenResult {
        const model_dir = places.model_dir;
        if (places.file) |path| {
            const tpl = qt.Template.openFileForModelDir(allocator, path, model_dir) catch |err|
                return failure(err, "failed to open --chat-template '{s}'", .{path});
            return .{ .ok = .{ .source = .option, .default = tpl } };
        }
        if (places.variant) |name| {
            const tpl = qt.Template.openModelDir(allocator, model_dir, name) catch |err|
                return failure(err, "failed to open chat template variant '{s}' from '{s}'", .{ name, model_dir });
            return .{ .ok = .{ .source = .option, .default = tpl } };
        }
        var self: ChatTemplates = .{ .source = .model_dir };
        self.default = qt.Template.openModelDir(allocator, model_dir, null) catch |err| switch (err) {
            error.TemplateNotFound => {
                const engine_dir = places.engine_dir orelse return .{ .ok = .{} };
                const what = "failed to open the chat template '" ++ ENGINE_FILE ++ "' of the engine package '{s}'";
                const path = std.fs.path.join(allocator, &.{ engine_dir, ENGINE_FILE }) catch |join_err| return failure(join_err, what, .{engine_dir});
                defer allocator.free(path);
                const tpl = qt.Template.openFileForModelDir(allocator, path, model_dir) catch |engine_err| switch (engine_err) {
                    // The model directory was read just before, so this is the file of the package.
                    error.NotFound => return .{ .ok = .{} },
                    else => return failure(engine_err, what, .{engine_dir}),
                };
                return .{ .ok = .{ .source = .engine_package, .default = tpl } };
            },
            else => return failure(err, "failed to open chat template from '{s}'", .{model_dir}),
        };
        self.tool_use = qt.Template.openModelDir(allocator, model_dir, "tool_use") catch |err| switch (err) {
            error.TemplateNotFound => null,
            else => {
                defer self.deinit();
                return failure(err, "failed to load tool_use chat template from '{s}'", .{model_dir});
            },
        };
        return .{ .ok = self };
    }

    /// Which template chat requests get, or that there is none. A text that is longer than `buf` is cut.
    pub fn startLine(self: *const ChatTemplates, buf: []u8, places: Places) []const u8 {
        var w = std.Io.Writer.fixed(buf);
        // `buf` keeps what fits.
        switch (self.source) {
            .none => return NO_CHAT_TEMPLATE,
            .option => if (places.file) |path|
                w.print("chat template: '{s}' (--chat-template)", .{path}) catch {}
            else
                w.print("chat template: variant '{s}' of the model folder (--chat-template-variant)", .{places.variant.?}) catch {},
            .model_dir => return "chat template: from the model folder",
            .engine_package => w.print("chat template: " ++ ENGINE_FILE ++ " of the engine package '{s}', because the model folder has none", .{places.engine_dir.?}) catch {},
        }
        return w.buffered();
    }

    pub fn deinit(self: *ChatTemplates) void {
        if (self.default) |*t| t.deinit();
        if (self.tool_use) |*t| t.deinit();
        self.* = .{};
    }

    /// Points into `self`. Null if there is no template.
    pub fn chatTemplate(self: *const ChatTemplates) ?ChatTemplate {
        return .initQuicktok(if (self.default) |*t| t else return null, if (self.tool_use) |*t| t else null);
    }

    fn failure(err: anyerror, comptime what: []const u8, args: anytype) OpenResult {
        var out: Failure = .{};
        var w = std.Io.Writer.fixed(&out.buf);
        // The buffer keeps what fits.
        w.print(what ++ " ({s}): {s}", args ++ .{ @errorName(err), qt.diag.slice() }) catch {};
        out.len = w.end;
        return .{ .failed = out };
    }
};

fn dirHasRegularFile(allocator: Allocator, dir_path: []const u8, name: []const u8) bool {
    var dir = fsopen.openDir(allocator, fsopen.CWD, dir_path, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch return false;
    defer dir.close();
    const st_opt = fsopen.statOptional(allocator, dir.fd, name, .{
        .source = .entry,
        .max_bytes = 0,
    }, .file) catch return false;
    return st_opt != null;
}

fn dirIsMissing(allocator: Allocator, dir_path: []const u8) bool {
    var dir = fsopen.openDir(allocator, fsopen.CWD, dir_path, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| return err == error.NotFound;
    dir.close();
    return false;
}

/// Formats an early, actionable startup diagnostic when `qt.Tokenizer.openModelDir` fails
/// (runs before engine open so packs lacking `tokenizer.json` fail immediately without loading weights).
pub fn formatOpenModelDirErrorAlloc(
    allocator: Allocator,
    model_dir: []const u8,
    err: anyerror,
    detail: []const u8,
) Allocator.Error![]u8 {
    if (dirIsMissing(allocator, model_dir)) {
        return std.fmt.allocPrint(allocator, "qsrv: model directory '{s}' does not exist.", .{model_dir});
    }
    if ((err == error.NotFound or err == error.FileNotFound) and !dirHasRegularFile(allocator, model_dir, "tokenizer.json")) {
        const alt_name: ?[]const u8 = if (dirHasRegularFile(allocator, model_dir, "tokenizer.model"))
            "tokenizer.model"
        else
            null;
        if (alt_name) |alt| {
            return std.fmt.allocPrint(
                allocator,
                "qsrv: weight directory '{s}' is missing tokenizer.json (found {s}, which qsrv does not load directly). Pin a verified tokenizer.json alongside the weights in quickpack.yaml 'files:' or provide a model directory containing tokenizer.json.",
                .{ model_dir, alt },
            );
        }
        return std.fmt.allocPrint(
            allocator,
            "qsrv: weight directory '{s}' has no tokenizer: qsrv reads tokenizer.json, tiktoken.model or a .gguf file, and the folder has none of them. If the download of the model was interrupted, download the model again; a weight pack must include tokenizer.json or tiktoken.model (or pin a verified one in quickpack.yaml 'files:').",
            .{model_dir},
        );
    }
    return std.fmt.allocPrint(
        allocator,
        "qsrv: failed to open tokenizer from '{s}' ({s}): {s}",
        .{ model_dir, @errorName(err), detail },
    );
}

test "error-path: Tokenizer.encodePlainAlloc" {
    const qsgate = @import("qsgate");
    const Mock = struct {
        fn encode(_: ?*anyopaque, a: Allocator, text: []const u8, opts: EncodeOptions) TokenizerError![]u32 {
            if (!opts.encode_special_tokens) return error.InvalidArg;
            const out = try a.alloc(u32, text.len);
            for (text, 0..) |b, i| out[i] = b;
            return out;
        }
        fn tokenBytes(_: ?*anyopaque, _: u32) ?[]const u8 {
            return null;
        }
    };
    const tok: Tokenizer = .{ .mock = .{
        .encode_fn = Mock.encode,
        .token_bytes_fn = Mock.tokenBytes,
    } };
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, t: *const Tokenizer) !void {
            const ids = try t.encodePlainAlloc(a, "hi", true);
            defer a.free(ids);
            try std.testing.expectEqualSlices(u32, &.{ 'h', 'i' }, ids);
        }
    }.body, .{&tok});
    try std.testing.expect(runs >= 2);
}

test "error-path: ChatTemplate.renderSlicesAlloc" {
    const qsgate = @import("qsgate");
    const Mock = struct {
        fn render(_: ?*anyopaque, a: Allocator, raw: []const u8, _: bool) TemplateRenderError![]u8 {
            return try a.dupe(u8, raw);
        }
    };
    const tpl: ChatTemplate = .{ .mock = .{ .render_fn = Mock.render } };
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, t: *const ChatTemplate) !void {
            const rendered = try t.renderSlicesAlloc(a, a, .{ .messages = "[]" }, "{\"messages\":[]}", 0, false, .{});
            defer a.free(rendered.text);
            try std.testing.expectEqualStrings("{\"messages\":[]}", rendered.text);
        }
    }.body, .{&tpl});
    try std.testing.expect(runs >= 2);
}
