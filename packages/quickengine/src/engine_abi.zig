// SPDX-License-Identifier: Apache-2.0
//! Copy-out C ABI v2 for `quickengine` / `quickserve` (`qs_engine_plugin_init_v2`, #896).
//!
//! Invariant (#896): the host never follows a pointer stored inside data that a plugin supplied.
//! - Engine plugins export `qs_engine_plugin_init_v2(out_table, cap, out_written)` which writes
//!   a copy of `Engine` into host-owned memory. The host validates `acceptCode` on the init
//!   symbol and on every required and optional vtable function slot before calling any plugin code.
//! - Every plugin-to-host data struct (`Verdict`, `Info`, `Stats`, `Logprob`, `Event`, `LogMsg`)
//!   carries inline fixed arrays (NUL-terminated strings validated via `plugin_boundary.acceptStr`,
//!   bounded inline arrays with explicit length fields) and ZERO plugin-owned pointers.
//! - Variable-length plugin-to-host queries (`report_json`, `decide`, `token_bytes`, `chat_template`)
//!   write into host-owned buffers `(out_buf, cap)`.
//! - Legacy `qs_engine_v1` is removed and refused by presence-only check.

const std = @import("std");
const pb = @import("plugin_boundary");

pub const copyIn = pb.copyIn;
pub const copyInExact = pb.copyInExact;

pub const version: u32 = 2;
pub const no_token: u32 = 0xffff_ffff;
pub const kv_configured: u8 = 0xff;

/// Primary copy-out C init symbol exported by every Quicksilver ABI v2 engine plugin.
pub const init_symbol = "qs_engine_plugin_init_v2";
/// Legacy Quicksilver ABI v1 symbol (presence-only refusal in `EngineHost`).
pub const legacy_qs_symbol = "qs_engine_v1";
/// Legacy `mlx-serve` ABI v1 symbol (supported by `EngineHost`'s single-owner v1 copy-out reader).
pub const legacy_mlx_serve_symbol = "mlx_serve_engine_v1";

pub const MAX_VERDICT_WHY_BYTES: usize = 4096;
pub const MAX_INFO_NAME_BYTES: usize = 64;
pub const MAX_INFO_VERSION_BYTES: usize = 32;
pub const MAX_INFO_STARTUP_BYTES: usize = 256;
pub const MAX_INFO_EOS: usize = 32;
pub const MAX_LOG_MSG_BYTES: usize = 512;
pub const MAX_SPEC_MODE_BYTES: usize = 64;
pub const MAX_TELEMETRY_JSON_BYTES: usize = 512;
pub const MAX_TOP_LOGPROBS: usize = 20;
pub const MAX_EVENT_TOKENS: usize = 68;
pub const MAX_FINISH_DETAILS_BYTES: usize = 128;

/// Copy-out plugin init signature (`qs_engine_plugin_init_v2`).
pub const EnginePluginInitV2Fn = *const fn (
    out_table: ?*Engine,
    cap: u32,
    out_written: ?*u32,
) callconv(.c) c_int;

/// Encodes `src` into a NUL-terminated fixed array `[N]u8`, truncating with trailing `'~'`
/// if `src.len >= N` (always leaving a NUL terminator at `out[len]`).
pub fn encodeStrTrunc(comptime N: usize, src: []const u8) [N]u8 {
    comptime std.debug.assert(N >= 2);
    var out: [N]u8 = @splat(0);
    const max_payload = N - 1;
    if (src.len <= max_payload) {
        if (src.len > 0) @memcpy(out[0..src.len], src);
    } else {
        const prefix = max_payload - 1;
        if (prefix > 0) @memcpy(out[0..prefix], src[0..prefix]);
        out[prefix] = '~';
    }
    return out;
}

/// A host-to-plugin borrowed slice crossing the C ABI (`Open`, `Request`, etc.).
/// Used strictly for host-owned input arguments passed INTO plugins.
pub fn Span(comptime T: type) type {
    return extern struct {
        ptr: ?[*]const T = null,
        len: usize = 0,

        pub fn of(s: []const T) @This() {
            return .{ .ptr = if (s.len > 0) s.ptr else null, .len = s.len };
        }

        pub fn slice(self: @This()) []const T {
            return if (self.ptr) |p| p[0..self.len] else &.{};
        }
    };
}

/// Host-to-plugin UTF-8 text span (never used for plugin-to-host returns in ABI v2).
pub const Str = Span(u8);

/// Copy-by-value answer of every fallible call: status code + inline NUL-terminated reason.
/// Carries ZERO pointers so it is always self-contained in host memory.
pub const Verdict = extern struct {
    code: Code = .ok,
    _pad0: [3]u8 = @splat(0),
    why: [MAX_VERDICT_WHY_BYTES + 1]u8 = @splat(0),
    _pad1: [3]u8 = @splat(0),

    pub const Code = enum(u8) { ok, unsupported, too_large, busy, failed };

    pub const ok: Verdict = .{};

    pub fn refuse(code: Code, comptime why_text: []const u8) Verdict {
        return .{
            .code = code,
            .why = encodeStrTrunc(MAX_VERDICT_WHY_BYTES + 1, why_text),
        };
    }

    pub fn named(code: Code, why_text: []const u8) Verdict {
        return .{
            .code = code,
            .why = encodeStrTrunc(MAX_VERDICT_WHY_BYTES + 1, why_text),
        };
    }

    pub fn isOk(self: Verdict) bool {
        return self.code == .ok;
    }

    /// Validated NUL-terminated slice view of `self.why` (never reads outside the struct).
    pub fn whySlice(self: *const Verdict) []const u8 {
        return pb.acceptStr(&self.why) catch "invalid verdict reason (unterminated)";
    }

    pub fn validate(self: *const Verdict) bool {
        const raw_code = std.mem.asBytes(self)[@offsetOf(Verdict, "code")];
        _ = std.enums.fromInt(Code, raw_code) orelse return false;
        _ = pb.acceptStr(&self.why) catch return false;
        return true;
    }

    /// Single owner for accepting a plugin-supplied `Verdict` (returned by value or via
    /// out-parameter): validates raw enum/string bytes without UB and substitutes a safe
    /// host refusal on invalid data.
    pub fn accept(raw: Verdict) Verdict {
        var copy = raw;
        return if (copy.validate()) copy else refuse(.failed, "plugin returned invalid Verdict");
    }
};

/// What this opened model supports beyond the required core (sampling, seed, EOS, cancel).
pub const Caps = packed struct(u64) {
    penalties: bool = false,
    logit_bias: bool = false,
    logprobs: bool = false,
    grammar: bool = false,
    think_budget: bool = false,
    tool_gate: bool = false,
    images: bool = false,
    video: bool = false,
    audio: bool = false,
    embed: bool = false,
    decide: bool = false,
    /// Deprecated/reserved under D7: host (`quickserve`) owns tokenization via `packages/quicktok`.
    owns_tokenizer: bool = false,
    /// Deprecated/reserved under D7: host (`quickserve`) owns chat templates via `packages/quicktok`.
    owns_template: bool = false,
    batches: bool = false,
    drafts: bool = false,
    prefix_cache: bool = false,
    distributed: bool = false,
    prompt_logprobs: bool = false,
    _: u46 = 0,
};

pub const Threading = enum(u8) { own_thread, host_gpu_thread };

pub const Progress = enum(u8) {
    load_total,
    load_done,
    load_slow,
    prefill_todo,
    prefill_done,
};

/// Inline log message passed to `Host.log` (ZERO nested pointers).
pub const LogMsg = extern struct {
    size: u32 = @sizeOf(LogMsg),
    level: u8 = 0,
    _pad: [3]u8 = @splat(0),
    text: [MAX_LOG_MSG_BYTES]u8 = @splat(0),

    pub fn from(level: u8, text: []const u8) LogMsg {
        return .{
            .level = level,
            .text = encodeStrTrunc(MAX_LOG_MSG_BYTES, text),
        };
    }

    pub fn textSlice(self: *const LogMsg) []const u8 {
        if (self.size != @sizeOf(LogMsg)) return "";
        return pb.acceptStr(&self.text) catch "";
    }
};

pub const Host = extern struct {
    size: u32 = @sizeOf(Host),
    ctx: *anyopaque,
    log: *const fn (ctx: *anyopaque, msg: *const LogMsg) callconv(.c) void,
    wake: *const fn (ctx: *anyopaque) callconv(.c) void,
    progress: ?*const fn (ctx: *anyopaque, what: Progress, n: i64) callconv(.c) void = null,
};

/// Host-to-plugin open parameters.
pub const Open = extern struct {
    size: u32 = @sizeOf(Open),
    model_dir: Str,
    model_type: Str,
    config_json: Str,
    context: u32,
    max_concurrent: u32,
    /// Memory budget in bytes. An engine that needs more must refuse to open (#1028). 0 means "no budget"; turn it into
    /// `quickplan`'s optional budget with `quickplan.budgetFromOpen`, where 0 means "nothing left".
    memory_budget: u64,
    /// Reserved (must be empty).
    settings_json: Str,
    /// Canonical engine-owned open-time options JSON (fail closed on unknown keys).
    options_json: Str,
    host: *const Host,
};

/// Copy-out engine metadata populated by `Engine.open`. Contains ZERO pointers.
pub const Info = extern struct {
    size: u32 = @sizeOf(Info),
    vocab_size: u32 = 0,
    caps: Caps = .{},
    threading: Threading = .own_thread,
    _pad0: [3]u8 = @splat(0),
    context_window: u32 = 0,
    max_concurrent: u32 = 1,
    embedding_dims: u32 = 0,
    eos_len: u32 = 0,
    eos: [MAX_INFO_EOS]u32 = @splat(0),
    name: [MAX_INFO_NAME_BYTES]u8 = @splat(0),
    version: [MAX_INFO_VERSION_BYTES]u8 = @splat(0),
    startup: [MAX_INFO_STARTUP_BYTES]u8 = @splat(0),
    _pad1: [4]u8 = @splat(0),

    pub fn nameSlice(self: *const Info) []const u8 {
        return pb.acceptStr(&self.name) catch "";
    }

    pub fn versionSlice(self: *const Info) []const u8 {
        return pb.acceptStr(&self.version) catch "";
    }

    pub fn startupSlice(self: *const Info) []const u8 {
        return pb.acceptStr(&self.startup) catch "";
    }

    pub fn eosSlice(self: *const Info) []const u32 {
        const n = @min(@as(usize, self.eos_len), MAX_INFO_EOS);
        return self.eos[0..n];
    }

    pub fn setEos(self: *Info, tokens: []const u32) void {
        const n = @min(tokens.len, MAX_INFO_EOS);
        self.eos = @splat(0);
        if (n > 0) @memcpy(self.eos[0..n], tokens[0..n]);
        self.eos_len = @intCast(n);
    }

    pub fn validate(self: *const Info) bool {
        if (self.size != @sizeOf(Info)) return false;
        _ = std.enums.fromInt(Threading, @intFromEnum(self.threading)) orelse return false;
        if (self.eos_len > MAX_INFO_EOS) return false;
        _ = pb.acceptStr(&self.name) catch return false;
        _ = pb.acceptStr(&self.version) catch return false;
        _ = pb.acceptStr(&self.startup) catch return false;
        return true;
    }
};

pub const Bias = extern struct {
    token: u32,
    bias: f32,
};

pub const Sampling = extern struct {
    temperature: f32 = 1,
    top_p: f32 = 1,
    top_k: u32 = 0,
    min_p: f32 = 0,
    seed: u64 = 0,
    seeded: bool = false,
    repeat_penalty: f32 = 1,
    frequency_penalty: f32 = 0,
    presence_penalty: f32 = 0,
    logit_bias: Span(Bias) = .{},

    pub fn validate(self: Sampling) Verdict {
        return validateSampling(self);
    }
};

pub const GrammarKind = enum(u8) { json_object, json_schema, regex, choice, ebnf };
pub const MediaKind = enum(u8) { image, video_frame, audio };
pub const EventKind = enum(u8) { prefilled, tokens, finished, audio };
pub const Reason = enum(u8) {
    stop,
    length,
    cancelled,
    failed,

    pub fn toOpenAiString(self: Reason) []const u8 {
        return switch (self) {
            .stop => "stop",
            .length => "length",
            .cancelled => "cancelled",
            .failed => "error",
        };
    }
};
pub const Report = enum(u8) { props, metrics };

pub const Grammar = extern struct {
    size: u32 = @sizeOf(Grammar),
    kind: GrammarKind,
    text: Str,
    after: u32 = no_token,
};

pub const Think = extern struct {
    size: u32 = @sizeOf(Think),
    budget: u32,
    open: Span(u32),
    opened_in_prompt: bool,
    close: Span(u32),
    end: u32,
};

pub const ToolGate = extern struct {
    size: u32 = @sizeOf(ToolGate),
    opener: Span(u32),
    names: Span(Str),
    think_end: u32 = no_token,
};

pub const Media = extern struct {
    kind: MediaKind,
    at: u32,
    width: u32,
    height: u32,
    data: Span(u8),
    hash: u64,
};

pub const CacheHint = extern struct {
    history_len: u32 = 0,
    key: u64 = 0,
    keep: bool = true,
    cold: bool = false,
};

/// Valid only during `submit`: the engine deep-copies everything it retains.
pub const Request = extern struct {
    size: u32 = @sizeOf(Request),
    prompt: Span(u32),
    media: Span(Media) = .{},
    max_tokens: u32,
    sampling: Sampling = .{},
    eos: Span(u32) = .{},
    logprobs: u8 = 0,
    grammar: ?*const Grammar = null,
    think: ?*const Think = null,
    tool_gate: ?*const ToolGate = null,
    cache: CacheHint = .{},
    background: bool = false,
    options_json: Str = .{},
    no_drafts: bool = false,
    prompt_logprobs: bool = false,
};

/// Inline per-token logprob snapshot (ZERO pointers).
pub const Logprob = extern struct {
    token: u32 = 0,
    logprob: f32 = 0.0,
    top_len: u8 = 0,
    _pad: [3]u8 = @splat(0),
    top: [MAX_TOP_LOGPROBS]Bias = @splat(.{ .token = 0, .bias = 0.0 }),

    pub fn topSlice(self: *const Logprob) []const Bias {
        const n = @min(@as(usize, self.top_len), MAX_TOP_LOGPROBS);
        return self.top[0..n];
    }

    pub fn setTop(self: *Logprob, entries: []const Bias) void {
        const n = @min(entries.len, MAX_TOP_LOGPROBS);
        if (n > 0) @memcpy(self.top[0..n], entries[0..n]);
        self.top_len = @intCast(n);
    }
};

/// Inline request completion stats (ZERO pointers).
pub const Stats = extern struct {
    size: u32 = @sizeOf(Stats),
    _pad0: u32 = 0,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    spec_mode: [MAX_SPEC_MODE_BYTES]u8 = @splat(0),
    telemetry_json: [MAX_TELEMETRY_JSON_BYTES]u8 = @splat(0),

    pub fn specModeSlice(self: *const Stats) []const u8 {
        return pb.acceptStr(&self.spec_mode) catch "";
    }

    pub fn telemetryJsonSlice(self: *const Stats) []const u8 {
        return pb.acceptStr(&self.telemetry_json) catch "";
    }

    pub fn validate(self: *const Stats) bool {
        if (self.size != @sizeOf(Stats)) return false;
        _ = pb.acceptStr(&self.spec_mode) catch return false;
        _ = pb.acceptStr(&self.telemetry_json) catch return false;
        return true;
    }
};

/// Inline callback event delivered to `Sink.event` (ZERO nested pointers).
pub const Event = extern struct {
    size: u32 = @sizeOf(Event),
    kind: EventKind = .tokens,
    reason: Reason = .stop,
    /// Boolean wire flag (`0` or `1`; `u8` in the C ABI to avoid UB on arbitrary bytes).
    has_stats: u8 = 0,
    _pad0: u8 = 0,
    cached: u32 = 0,
    prompt_tokens: u32 = 0,
    tokens_len: u32 = 0,
    logprobs_len: u32 = 0,
    tokens: [MAX_EVENT_TOKENS]u32 = @splat(0),
    logprobs: [MAX_EVENT_TOKENS]Logprob = @splat(.{}),
    stats: Stats = .{},
    verdict: Verdict = .{},
    constraint_at: u32 = std.math.maxInt(u32),
    constraint_offset: u32 = 0,
    finish_details: [MAX_FINISH_DETAILS_BYTES]u8 = @splat(0),
    loop_trim_start: u64 = std.math.maxInt(u64),
    refused_needed: u64 = 0,
    refused_available: u64 = 0,
    sample_rate: u32 = 0,
    _pad1: u32 = 0,

    pub fn hasStats(self: *const Event) bool {
        return self.has_stats != 0;
    }

    pub fn tokensSlice(self: *const Event) []const u32 {
        const n = @min(@as(usize, self.tokens_len), MAX_EVENT_TOKENS);
        return self.tokens[0..n];
    }

    pub fn logprobsSlice(self: *const Event) []const Logprob {
        const n = @min(@as(usize, self.logprobs_len), MAX_EVENT_TOKENS);
        return self.logprobs[0..n];
    }

    pub fn setTokens(self: *Event, toks: []const u32) void {
        const n = @min(toks.len, MAX_EVENT_TOKENS);
        if (n > 0) @memcpy(self.tokens[0..n], toks[0..n]);
        self.tokens_len = @intCast(n);
    }

    pub fn setLogprobs(self: *Event, lps: []const Logprob) void {
        const n = @min(lps.len, MAX_EVENT_TOKENS);
        if (n > 0) @memcpy(self.logprobs[0..n], lps[0..n]);
        self.logprobs_len = @intCast(n);
    }

    pub fn finishDetailsSlice(self: *const Event) []const u8 {
        return pb.acceptStr(&self.finish_details) catch "";
    }

    pub fn validate(self: *const Event) bool {
        if (self.size != @sizeOf(Event)) return false;
        _ = std.enums.fromInt(EventKind, @intFromEnum(self.kind)) orelse return false;
        _ = std.enums.fromInt(Reason, @intFromEnum(self.reason)) orelse return false;
        if (self.has_stats > 1) return false;
        if (self.tokens_len > MAX_EVENT_TOKENS) return false;
        if (self.logprobs_len > MAX_EVENT_TOKENS) return false;
        for (self.logprobs[0..self.logprobs_len]) |lp| {
            if (lp.top_len > MAX_TOP_LOGPROBS) return false;
        }
        if (!self.verdict.validate()) return false;
        _ = pb.acceptStr(&self.finish_details) catch return false;
        if (self.has_stats == 1 and !self.stats.validate()) return false;
        return true;
    }
};

pub const Action = enum(u8) { go, stop };

pub const Sink = extern struct {
    ctx: *anyopaque,
    event: *const fn (ctx: *anyopaque, id: u64, ev: *const Event) callconv(.c) Action,
};

pub const Status = extern struct {
    size: u32 = @sizeOf(Status),
    running: u32 = 0,
    waiting: u32 = 0,
    decode_tps: f64 = 0,
    prefill_tps: f64 = 0,
};

/// What a model reserves, in bytes. `quickplan.MemoryPlan.stats` gives these numbers.
pub const Memory = extern struct {
    size: u32 = @sizeOf(Memory),
    /// Reserved until close.
    active: u64 = 0,
    /// Can be freed by `trim`, as long as it is allocated.
    cache: u64 = 0,
    /// The most the model reserves. `active + cache` is below it after a `trim`.
    peak: u64 = 0,
};

pub const Bill = extern struct {
    size: u32 = @sizeOf(Bill),
    needed: u64 = 0,
    available: u64 = 0,
    evictable: u64 = 0,
    reclaimable: u64 = 0,
    chunk: u64 = 0,

    pub fn fits(self: Bill) bool {
        return self.needed <= self.available;
    }

    pub fn evictionCredit(self: Bill) u64 {
        return self.reclaimable;
    }

    pub fn fitsAfterEviction(self: Bill) bool {
        return self.needed <= self.available +| self.evictionCredit();
    }
};

/// Copy-out Engine v2 dispatch table filled by `qs_engine_plugin_init_v2`.
/// Every function slot is nullable so the host can validate all required and optional slots
/// with `plugin_boundary.acceptCode` before invoking any plugin code. Contains ZERO data pointers.
pub const Engine = extern struct {
    size: u32 = @sizeOf(Engine),
    version: u32 = version,

    // required lifecycle
    probe: ?*const fn (model_dir: Str, config_json: Str, out: *Verdict) callconv(.c) bool = null,
    load_bytes: ?*const fn (o: *const Open, bytes: *u64) callconv(.c) Verdict = null,
    open: ?*const fn (o: *const Open, info: *Info, out: *Verdict) callconv(.c) ?*anyopaque = null,
    close: ?*const fn (e: *anyopaque) callconv(.c) void = null,

    // required generation
    submit: ?*const fn (e: *anyopaque, id: u64, r: *const Request, sink: Sink) callconv(.c) Verdict = null,
    cancel: ?*const fn (e: *anyopaque, id: u64) callconv(.c) void = null,
    step: ?*const fn (e: *anyopaque, until_ns: u64) callconv(.c) bool = null,

    // host-observable state & pressure trim
    status: ?*const fn (e: *anyopaque, out: *Status) callconv(.c) void = null,
    memory: ?*const fn (e: *anyopaque, out: *Memory) callconv(.c) void = null,
    report_json: ?*const fn (e: *anyopaque, what: Report, out_buf: ?[*]u8, cap: usize) callconv(.c) usize = null,
    trim: ?*const fn (e: *anyopaque, want_bytes: u64) callconv(.c) u64 = null,

    // optional capability-gated entry points (all plugin-to-host returns are copy-out)
    media_rows: ?*const fn (e: *anyopaque, m: *const Media) callconv(.c) u32 = null,
    embed: ?*const fn (e: *anyopaque, inputs: Span(Span(u32)), out: [*]f32) callconv(.c) Verdict = null,
    decide: ?*const fn (e: *anyopaque, request_json: Str, out_buf: ?[*]u8, cap: usize, out_len: *usize) callconv(.c) Verdict = null,
    tokenize: ?*const fn (e: *anyopaque, text: Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize = null,
    token_bytes: ?*const fn (e: *anyopaque, token: u32, out_buf: ?[*]u8, cap: usize) callconv(.c) usize = null,
    chat_template: ?*const fn (e: *anyopaque, out_buf: ?[*]u8, cap: usize) callconv(.c) usize = null,
    render: ?*const fn (e: *anyopaque, chat_json: Str, out: [*]u32, cap: usize) callconv(.c) usize = null,
    context_for: ?*const fn (o: *const Open, out: *u32) callconv(.c) Verdict = null,

    pub const required_slots = [_][]const u8{
        "probe",
        "load_bytes",
        "open",
        "close",
        "submit",
        "cancel",
        "status",
        "memory",
    };

    pub const optional_slots = [_][]const u8{
        "step",
        "report_json",
        "trim",
        "media_rows",
        "embed",
        "decide",
        "tokenize",
        "token_bytes",
        "chat_template",
        "render",
        "context_for",
    };

    /// Validates struct header, required slots, and every non-null code pointer against `image`
    /// (for dynamic plugins) or `acceptCodeInResolvedImage` (when `image == null`, in-process).
    pub fn validate(self: *const Engine, image_opt: ?pb.Image) bool {
        pb.acceptStruct(Engine, self.size, self.version, version) catch return false;
        const req = [_]?*const anyopaque{
            if (self.probe) |f| @ptrCast(f) else null,
            if (self.load_bytes) |f| @ptrCast(f) else null,
            if (self.open) |f| @ptrCast(f) else null,
            if (self.close) |f| @ptrCast(f) else null,
            if (self.submit) |f| @ptrCast(f) else null,
            if (self.cancel) |f| @ptrCast(f) else null,
            if (self.status) |f| @ptrCast(f) else null,
            if (self.memory) |f| @ptrCast(f) else null,
        };
        for (req) |slot_opt| {
            const slot = slot_opt orelse return false;
            const fp = @intFromPtr(slot);
            if (image_opt) |img| {
                if (!pb.acceptCode(img, fp)) return false;
            } else {
                _ = pb.acceptCodeInResolvedImage(fp) catch return false;
            }
        }
        const opt = [_]?*const anyopaque{
            if (self.step) |f| @ptrCast(f) else null,
            if (self.report_json) |f| @ptrCast(f) else null,
            if (self.trim) |f| @ptrCast(f) else null,
            if (self.media_rows) |f| @ptrCast(f) else null,
            if (self.embed) |f| @ptrCast(f) else null,
            if (self.decide) |f| @ptrCast(f) else null,
            if (self.tokenize) |f| @ptrCast(f) else null,
            if (self.token_bytes) |f| @ptrCast(f) else null,
            if (self.chat_template) |f| @ptrCast(f) else null,
            if (self.render) |f| @ptrCast(f) else null,
            if (self.context_for) |f| @ptrCast(f) else null,
        };
        for (opt) |slot_opt| {
            if (slot_opt) |slot| {
                const fp = @intFromPtr(slot);
                if (image_opt) |img| {
                    if (!pb.acceptCode(img, fp)) return false;
                } else {
                    _ = pb.acceptCodeInResolvedImage(fp) catch return false;
                }
            }
        }
        return true;
    }

    pub fn contextFor(t: *const Engine) ?*const fn (o: *const Open, out: *u32) callconv(.c) Verdict {
        if (t.size < @sizeOf(Engine)) return null;
        return t.context_for;
    }
};

// ── Zig-side helpers ─────────────────────────────────────────────────────────

pub fn span(comptime T: type, s: []const T) Span(T) {
    return .{ .ptr = if (s.len > 0) s.ptr else null, .len = s.len };
}

pub fn items(comptime T: type, s: Span(T)) []const T {
    return if (s.ptr) |p| p[0..s.len] else &.{};
}

/// Copy-out string helper for `(out_buf: ?[*]u8, cap: usize) -> usize` C hooks.
/// Returns the required length (`src.len`). When `required > cap`, only `cap` bytes were written
/// and the host MUST treat the output as truncated.
pub fn copyOutBytes(src: []const u8, out_buf: ?[*]u8, cap: usize) usize {
    if (out_buf) |dst| {
        const n = @min(src.len, cap);
        if (n > 0) @memcpy(dst[0..n], src[0..n]);
    }
    return src.len;
}

/// Host-side view helper for buffer-filling plugin hooks returning a required length:
/// returns `buf[0..required]` when `required <= buf.len`, or `null` when truncated (`required > buf.len`).
pub fn checkedCopyOutSlice(comptime T: type, buf: []const T, required: usize) ?[]const T {
    if (required > buf.len) return null;
    return buf[0..required];
}

pub fn needs(r: *const Request) Caps {
    var c: Caps = .{
        .penalties = r.sampling.repeat_penalty != 1 or r.sampling.frequency_penalty != 0 or r.sampling.presence_penalty != 0,
        .logit_bias = r.sampling.logit_bias.len > 0,
        .logprobs = r.logprobs > 0,
        .grammar = r.grammar != null,
        .think_budget = r.think != null,
        .tool_gate = r.tool_gate != null,
        .prompt_logprobs = r.prompt_logprobs,
    };
    for (items(Media, r.media)) |m| switch (m.kind) {
        .image => c.images = true,
        .video_frame => c.video = true,
        .audio => c.audio = true,
    };
    return c;
}

pub fn missing(have: Caps, need: Caps) ?[]const u8 {
    const info = @typeInfo(Caps).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        if (T == bool and @field(need, name) and !@field(have, name)) return name;
    }
    return null;
}

pub fn refusal(have: Caps, need: Caps) ?Verdict {
    const info = @typeInfo(Caps).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        if (T == bool and @field(need, name) and !@field(have, name)) {
            const why = "Caps." ++ name ++ " is not declared by this engine for this model";
            return Verdict.refuse(.unsupported, why);
        }
    }
    return null;
}

pub fn validateSampling(s: Sampling) Verdict {
    if (!std.math.isFinite(s.temperature) or s.temperature < 0.0) {
        return Verdict.refuse(.unsupported, "sampling.temperature must be finite and >= 0");
    }
    if (!std.math.isFinite(s.top_p) or s.top_p <= 0.0 or s.top_p > 1.0) {
        return Verdict.refuse(.unsupported, "sampling.top_p must be finite and in (0, 1]");
    }
    if (!std.math.isFinite(s.min_p) or s.min_p < 0.0 or s.min_p > 1.0) {
        return Verdict.refuse(.unsupported, "sampling.min_p must be finite and in [0, 1]");
    }
    if (!std.math.isFinite(s.repeat_penalty) or s.repeat_penalty <= 0.0) {
        return Verdict.refuse(.unsupported, "sampling.repeat_penalty must be finite and > 0");
    }
    if (!std.math.isFinite(s.frequency_penalty)) {
        return Verdict.refuse(.unsupported, "sampling.frequency_penalty must be finite");
    }
    if (!std.math.isFinite(s.presence_penalty)) {
        return Verdict.refuse(.unsupported, "sampling.presence_penalty must be finite");
    }
    if (s.logit_bias.len > 0 and s.logit_bias.ptr == null) {
        return Verdict.refuse(.unsupported, "sampling.logit_bias has non-zero len with null ptr");
    }
    for (items(Bias, s.logit_bias)) |b| {
        if (!std.math.isFinite(b.bias)) {
            return Verdict.refuse(.unsupported, "sampling.logit_bias entries must have finite bias");
        }
    }
    return Verdict.ok;
}

// ── Compile-time ABI v2 layout & offset verification (64-bit) ────────────────

comptime {
    if (@sizeOf(usize) == 8) {
        if (@sizeOf(Str) != 16) @compileError("Str size mismatch");
        if (@sizeOf(Verdict) != 4104) @compileError("Verdict size mismatch");
        if (@offsetOf(Verdict, "code") != 0) @compileError("Verdict.code offset mismatch");
        if (@offsetOf(Verdict, "why") != 4) @compileError("Verdict.why offset mismatch");

        if (@sizeOf(LogMsg) != 520) @compileError("LogMsg size mismatch");
        if (@offsetOf(LogMsg, "size") != 0) @compileError("LogMsg.size offset mismatch");
        if (@offsetOf(LogMsg, "level") != 4) @compileError("LogMsg.level offset mismatch");
        if (@offsetOf(LogMsg, "text") != 8) @compileError("LogMsg.text offset mismatch");

        if (@sizeOf(Host) != 40) @compileError("Host size mismatch");
        if (@sizeOf(Open) != 112) @compileError("Open size mismatch");

        if (@sizeOf(Info) != 520) @compileError("Info size mismatch");
        if (@offsetOf(Info, "size") != 0) @compileError("Info.size offset mismatch");
        if (@offsetOf(Info, "vocab_size") != 4) @compileError("Info.vocab_size offset mismatch");
        if (@offsetOf(Info, "caps") != 8) @compileError("Info.caps offset mismatch");
        if (@offsetOf(Info, "threading") != 16) @compileError("Info.threading offset mismatch");
        if (@offsetOf(Info, "context_window") != 20) @compileError("Info.context_window offset mismatch");
        if (@offsetOf(Info, "max_concurrent") != 24) @compileError("Info.max_concurrent offset mismatch");
        if (@offsetOf(Info, "embedding_dims") != 28) @compileError("Info.embedding_dims offset mismatch");
        if (@offsetOf(Info, "eos_len") != 32) @compileError("Info.eos_len offset mismatch");
        if (@offsetOf(Info, "eos") != 36) @compileError("Info.eos offset mismatch");
        if (@offsetOf(Info, "name") != 164) @compileError("Info.name offset mismatch");
        if (@offsetOf(Info, "version") != 228) @compileError("Info.version offset mismatch");
        if (@offsetOf(Info, "startup") != 260) @compileError("Info.startup offset mismatch");

        if (@sizeOf(Sampling) != 56) @compileError("Sampling size mismatch");
        if (@sizeOf(Bias) != 8) @compileError("Bias size mismatch");

        if (@sizeOf(Logprob) != 172) @compileError("Logprob size mismatch");
        if (@offsetOf(Logprob, "token") != 0) @compileError("Logprob.token offset mismatch");
        if (@offsetOf(Logprob, "logprob") != 4) @compileError("Logprob.logprob offset mismatch");
        if (@offsetOf(Logprob, "top_len") != 8) @compileError("Logprob.top_len offset mismatch");
        if (@offsetOf(Logprob, "top") != 12) @compileError("Logprob.top offset mismatch");

        if (@sizeOf(Stats) != 624) @compileError("Stats size mismatch");
        if (@offsetOf(Stats, "size") != 0) @compileError("Stats.size offset mismatch");
        if (@offsetOf(Stats, "rounds") != 8) @compileError("Stats.rounds offset mismatch");
        if (@offsetOf(Stats, "drafted") != 16) @compileError("Stats.drafted offset mismatch");
        if (@offsetOf(Stats, "accepted") != 24) @compileError("Stats.accepted offset mismatch");
        if (@offsetOf(Stats, "prefill_ns") != 32) @compileError("Stats.prefill_ns offset mismatch");
        if (@offsetOf(Stats, "decode_ns") != 40) @compileError("Stats.decode_ns offset mismatch");
        if (@offsetOf(Stats, "spec_mode") != 48) @compileError("Stats.spec_mode offset mismatch");
        if (@offsetOf(Stats, "telemetry_json") != 112) @compileError("Stats.telemetry_json offset mismatch");

        if (@sizeOf(Event) != 16888) @compileError("Event size mismatch");
        if (@offsetOf(Event, "size") != 0) @compileError("Event.size offset mismatch");
        if (@offsetOf(Event, "kind") != 4) @compileError("Event.kind offset mismatch");
        if (@offsetOf(Event, "reason") != 5) @compileError("Event.reason offset mismatch");
        if (@offsetOf(Event, "has_stats") != 6) @compileError("Event.has_stats offset mismatch");
        if (@offsetOf(Event, "cached") != 8) @compileError("Event.cached offset mismatch");
        if (@offsetOf(Event, "prompt_tokens") != 12) @compileError("Event.prompt_tokens offset mismatch");
        if (@offsetOf(Event, "tokens_len") != 16) @compileError("Event.tokens_len offset mismatch");
        if (@offsetOf(Event, "logprobs_len") != 20) @compileError("Event.logprobs_len offset mismatch");
        if (@offsetOf(Event, "tokens") != 24) @compileError("Event.tokens offset mismatch");
        if (@offsetOf(Event, "logprobs") != 296) @compileError("Event.logprobs offset mismatch");
        if (@offsetOf(Event, "stats") != 11992) @compileError("Event.stats offset mismatch");
        if (@offsetOf(Event, "verdict") != 12616) @compileError("Event.verdict offset mismatch");
        if (@offsetOf(Event, "constraint_at") != 16720) @compileError("Event.constraint_at offset mismatch");
        if (@offsetOf(Event, "constraint_offset") != 16724) @compileError("Event.constraint_offset offset mismatch");
        if (@offsetOf(Event, "finish_details") != 16728) @compileError("Event.finish_details offset mismatch");
        if (@offsetOf(Event, "loop_trim_start") != 16856) @compileError("Event.loop_trim_start offset mismatch");
        if (@offsetOf(Event, "refused_needed") != 16864) @compileError("Event.refused_needed offset mismatch");
        if (@offsetOf(Event, "refused_available") != 16872) @compileError("Event.refused_available offset mismatch");
        if (@offsetOf(Event, "sample_rate") != 16880) @compileError("Event.sample_rate offset mismatch");

        if (@sizeOf(Sink) != 16) @compileError("Sink size mismatch");
        if (@sizeOf(Status) != 32) @compileError("Status size mismatch");
        if (@sizeOf(Memory) != 32) @compileError("Memory size mismatch");
        if (@sizeOf(Bill) != 48) @compileError("Bill size mismatch");

        if (@sizeOf(Engine) != 160) @compileError("Engine v2 size mismatch");
        if (@offsetOf(Engine, "size") != 0) @compileError("Engine.size offset mismatch");
        if (@offsetOf(Engine, "version") != 4) @compileError("Engine.version offset mismatch");
        if (@offsetOf(Engine, "probe") != 8) @compileError("Engine.probe offset mismatch");
        if (@offsetOf(Engine, "load_bytes") != 16) @compileError("Engine.load_bytes offset mismatch");
        if (@offsetOf(Engine, "open") != 24) @compileError("Engine.open offset mismatch");
        if (@offsetOf(Engine, "close") != 32) @compileError("Engine.close offset mismatch");
        if (@offsetOf(Engine, "submit") != 40) @compileError("Engine.submit offset mismatch");
        if (@offsetOf(Engine, "cancel") != 48) @compileError("Engine.cancel offset mismatch");
        if (@offsetOf(Engine, "step") != 56) @compileError("Engine.step offset mismatch");
        if (@offsetOf(Engine, "status") != 64) @compileError("Engine.status offset mismatch");
        if (@offsetOf(Engine, "memory") != 72) @compileError("Engine.memory offset mismatch");
        if (@offsetOf(Engine, "report_json") != 80) @compileError("Engine.report_json offset mismatch");
        if (@offsetOf(Engine, "trim") != 88) @compileError("Engine.trim offset mismatch");
        if (@offsetOf(Engine, "media_rows") != 96) @compileError("Engine.media_rows offset mismatch");
        if (@offsetOf(Engine, "embed") != 104) @compileError("Engine.embed offset mismatch");
        if (@offsetOf(Engine, "decide") != 112) @compileError("Engine.decide offset mismatch");
        if (@offsetOf(Engine, "tokenize") != 120) @compileError("Engine.tokenize offset mismatch");
        if (@offsetOf(Engine, "token_bytes") != 128) @compileError("Engine.token_bytes offset mismatch");
        if (@offsetOf(Engine, "chat_template") != 136) @compileError("Engine.chat_template offset mismatch");
        if (@offsetOf(Engine, "render") != 144) @compileError("Engine.render offset mismatch");
        if (@offsetOf(Engine, "context_for") != 152) @compileError("Engine.context_for offset mismatch");
    }
}

test "engine_abi v2: every sized struct has size at offset 0 defaulting to @sizeOf(T)" {
    inline for (.{ LogMsg, Host, Open, Info, Grammar, Think, ToolGate, Request, Stats, Event, Status, Memory, Engine, Bill }) |T| {
        try std.testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
        try std.testing.expectEqual(u32, @FieldType(T, "size"));
        const d = @typeInfo(T).@"struct".field_attrs[0].defaultValue(u32) orelse return error.NoSizeDefault;
        try std.testing.expectEqual(@as(u32, @sizeOf(T)), d);
    }
}

test "engine_abi v2: Verdict, Info, LogMsg, Caps, and validateSampling" {
    const v = Verdict.refuse(.unsupported, "bad arg");
    try std.testing.expect(v.validate());
    try std.testing.expectEqualStrings("bad arg", v.whySlice());

    var nonul_v: Verdict = .{ .code = .failed, .why = @splat('x') };
    try std.testing.expect(!nonul_v.validate());

    var info: Info = .{
        .name = encodeStrTrunc(MAX_INFO_NAME_BYTES, "demo"),
        .version = encodeStrTrunc(MAX_INFO_VERSION_BYTES, "1.0"),
        .startup = encodeStrTrunc(MAX_INFO_STARTUP_BYTES, "ready"),
    };
    info.setEos(&.{ 1, 2 });
    try std.testing.expect(info.validate());
    try std.testing.expectEqualStrings("demo", info.nameSlice());
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, info.eosSlice());

    const msg = LogMsg.from(2, "hello");
    try std.testing.expectEqualStrings("hello", msg.textSlice());

    const default_s: Sampling = .{};
    try std.testing.expect(default_s.validate().isOk());
    const bad_t = (Sampling{ .temperature = std.math.nan(f32) }).validate();
    try std.testing.expectEqual(Verdict.Code.unsupported, bad_t.code);
    try std.testing.expect(std.mem.indexOf(u8, bad_t.whySlice(), "temperature") != null);
}
