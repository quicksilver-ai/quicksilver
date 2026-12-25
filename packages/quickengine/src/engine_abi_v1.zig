// SPDX-License-Identifier: Apache-2.0
//! Exact pinned C-ABI mirror of legacy `mlx_serve_engine_v1` (#896 compatibility reader).
//!
//! Used exclusively by `packages/quickserve/src/engine_host.zig`'s single-owner copy-out
//! reader so `qsrv` can still load external comparison plugins that only export
//! `mlx_serve_engine_v1`. Every byte read from a v1 plugin is copied immediately into
//! host-owned v2 structs at the boundary; no plugin pointer is ever retained or followed
//! after the boundary call returns.

const std = @import("std");

pub const version: u32 = 1;
pub const no_token: u32 = 0xffff_ffff;
pub const kv_configured: u8 = 0xff;
pub const entry_symbol = "mlx_serve_engine_v1";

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

pub const Str = Span(u8);

pub const Verdict = extern struct {
    code: Code = .ok,
    why: Str = .{},

    pub const Code = enum(u8) { ok, unsupported, too_large, busy, failed };
    pub const ok: Verdict = .{};
};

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
    owns_tokenizer: bool = false,
    owns_template: bool = false,
    batches: bool = false,
    drafts: bool = false,
    prefix_cache: bool = false,
    distributed: bool = false,
    prompt_logprobs: bool = false,
    _: u46 = 0,
};

pub const Threading = enum(u8) { own_thread, host_gpu_thread };
pub const Progress = enum(u8) { load_total, load_done, load_slow, prefill_todo, prefill_done };
pub const GrammarKind = enum(u8) { json_object, json_schema, regex, choice, ebnf };
pub const MediaKind = enum(u8) { image, video_frame, audio };
pub const EventKind = enum(u8) { prefilled, tokens, finished, audio };
pub const Reason = enum(u8) { stop, length, cancelled, failed };
pub const Report = enum(u8) { props, metrics };
pub const Action = enum(u8) { go, stop };

pub const Host = extern struct {
    size: u32 = @sizeOf(Host),
    ctx: *anyopaque,
    log: *const fn (ctx: *anyopaque, level: u8, msg: Str) callconv(.c) void,
    wake: *const fn (ctx: *anyopaque) callconv(.c) void,
    progress: ?*const fn (ctx: *anyopaque, what: Progress, n: i64) callconv(.c) void = null,
};

pub const Open = extern struct {
    size: u32 = @sizeOf(Open),
    model_dir: Str,
    model_type: Str,
    config_json: Str,
    context: u32,
    max_concurrent: u32,
    memory_budget: u64,
    settings_json: Str,
    options_json: Str,
    host: *const Host,
};

pub const Info = extern struct {
    size: u32 = @sizeOf(Info),
    name: Str = .{},
    version: Str = .{},
    caps: Caps = .{},
    threading: Threading = .own_thread,
    context_window: u32 = 0,
    max_concurrent: u32 = 0,
    embedding_dims: u32 = 0,
    eos: Span(u32) = .{},
    startup: Str = .{},
    vocab_size: u32 = 0,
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
};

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

pub const Logprob = extern struct {
    token: u32,
    logprob: f32,
    top: Span(Bias),
};

pub const Stats = extern struct {
    size: u32 = @sizeOf(Stats),
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    spec_mode: Str = .{},
    telemetry_json: Str = .{},
};

pub const Event = extern struct {
    size: u32 = @sizeOf(Event),
    kind: EventKind,
    cached: u32 = 0,
    tokens: Span(u32) = .{},
    logprobs: Span(Logprob) = .{},
    reason: Reason = .stop,
    stats: ?*const Stats = null,
    verdict: Verdict = .{},
    prompt_tokens: u32 = 0,
    prompt_logprobs: Span(Logprob) = .{},
    constraint_at: u32 = std.math.maxInt(u32),
    constraint_offset: u32 = 0,
    finish_details: Str = .{},
    loop_trim_start: u64 = std.math.maxInt(u64),
    refused_needed: u64 = 0,
    refused_available: u64 = 0,
    codes: Span(u32) = .{},
    samples: Span(f32) = .{},
    sample_rate: u32 = 0,

    pub const min_size: u32 = @offsetOf(Event, "prompt_tokens");
};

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

pub const Memory = extern struct {
    size: u32 = @sizeOf(Memory),
    active: u64 = 0,
    cache: u64 = 0,
    peak: u64 = 0,
};

pub const Bill = extern struct {
    size: u32 = @sizeOf(Bill),
    needed: u64 = 0,
    available: u64 = 0,
    evictable: u64 = 0,
    reclaimable: u64 = 0,
    chunk: u64 = 0,
};

pub const Admission = extern struct {
    size: u32 = @sizeOf(Admission),
    context: ?*const fn (model: *const anyopaque) callconv(.c) u32 = null,
    pin_context: ?*const fn (model: *anyopaque, announce: bool) callconv(.c) u32 = null,
    max_safe_context: ?*const fn (model: *const anyopaque) callconv(.c) u32 = null,
    cache_budget: ?*const fn () callconv(.c) u64 = null,
    admit: ?*const fn (model: *const anyopaque, keep: Str, prompt: Span(u32), max_tokens: u32, kv_bits: u8, mtp: bool, media_bytes: u64, out: *Bill) callconv(.c) bool = null,
};

/// Pinned `mlx_serve_engine_v1` dispatch table. All function slots are nullable so the host
/// validates every required and optional slot before dereferencing or calling.
pub const Engine = extern struct {
    size: u32 = @sizeOf(Engine),
    version: u32 = version,

    probe: ?*const fn (model_dir: Str, config_json: Str, out: *Verdict) callconv(.c) bool = null,
    load_bytes: ?*const fn (o: *const Open, bytes: *u64) callconv(.c) Verdict = null,
    open: ?*const fn (o: *const Open, info: *Info, out: *Verdict) callconv(.c) ?*anyopaque = null,
    close: ?*const fn (e: *anyopaque) callconv(.c) void = null,

    submit: ?*const fn (e: *anyopaque, id: u64, r: *const Request, sink: Sink) callconv(.c) Verdict = null,
    cancel: ?*const fn (e: *anyopaque, id: u64) callconv(.c) void = null,
    step: ?*const fn (e: *anyopaque, until_ns: u64) callconv(.c) bool = null,

    status: ?*const fn (e: *anyopaque, out: *Status) callconv(.c) void = null,
    memory: ?*const fn (e: *anyopaque, out: *Memory) callconv(.c) void = null,
    report_json: ?*const fn (e: *anyopaque, what: Report, out: *Str) callconv(.c) void = null,
    trim: ?*const fn (e: *anyopaque, want_bytes: u64) callconv(.c) u64 = null,

    media_rows: ?*const fn (e: *anyopaque, m: *const Media) callconv(.c) u32 = null,
    embed: ?*const fn (e: *anyopaque, inputs: Span(Span(u32)), out: [*]f32) callconv(.c) Verdict = null,
    decide: ?*const fn (e: *anyopaque, request_json: Str, out_json: *Str) callconv(.c) Verdict = null,
    tokenize: ?*const fn (e: *anyopaque, text: Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize = null,
    token_bytes: ?*const fn (e: *anyopaque, token: u32) callconv(.c) Str = null,
    chat_template: ?*const fn (e: *anyopaque) callconv(.c) Str = null,
    render: ?*const fn (e: *anyopaque, chat_json: Str, out: [*]u32, cap: usize) callconv(.c) usize = null,

    admission: ?*const Admission = null,
    context_for: ?*const fn (o: *const Open, out: *u32) callconv(.c) Verdict = null,

    pub const min_size: u32 = @offsetOf(Engine, "context_for");
};

comptime {
    if (@sizeOf(usize) == 8) {
        if (@sizeOf(Verdict) != 24) @compileError("v1 Verdict size mismatch");
        if (@sizeOf(Host) != 40) @compileError("v1 Host size mismatch");
        if (@sizeOf(Open) != 112) @compileError("v1 Open size mismatch");
        if (@sizeOf(Info) != 104) @compileError("v1 Info size mismatch");
        if (@offsetOf(Info, "name") != 8) @compileError("v1 Info.name offset mismatch");
        if (@offsetOf(Info, "version") != 24) @compileError("v1 Info.version offset mismatch");
        if (@offsetOf(Info, "caps") != 40) @compileError("v1 Info.caps offset mismatch");
        if (@offsetOf(Info, "threading") != 48) @compileError("v1 Info.threading offset mismatch");
        if (@offsetOf(Info, "eos") != 64) @compileError("v1 Info.eos offset mismatch");
        if (@offsetOf(Info, "startup") != 80) @compileError("v1 Info.startup offset mismatch");
        if (@offsetOf(Info, "vocab_size") != 96) @compileError("v1 Info.vocab_size offset mismatch");
        if (@sizeOf(Request) != 208) @compileError("v1 Request size mismatch");
        if (@sizeOf(Stats) != 80) @compileError("v1 Stats size mismatch");
        if (@offsetOf(Stats, "rounds") != 8) @compileError("v1 Stats.rounds offset mismatch");
        if (@offsetOf(Stats, "spec_mode") != 48) @compileError("v1 Stats.spec_mode offset mismatch");
        if (@offsetOf(Stats, "telemetry_json") != 64) @compileError("v1 Stats.telemetry_json offset mismatch");
        if (@sizeOf(Event) != 200) @compileError("v1 Event size mismatch");
        if (Event.min_size != 88) @compileError("v1 Event.min_size mismatch");
        if (@offsetOf(Event, "kind") != 4) @compileError("v1 Event.kind offset mismatch");
        if (@offsetOf(Event, "cached") != 8) @compileError("v1 Event.cached offset mismatch");
        if (@offsetOf(Event, "tokens") != 16) @compileError("v1 Event.tokens offset mismatch");
        if (@offsetOf(Event, "logprobs") != 32) @compileError("v1 Event.logprobs offset mismatch");
        if (@offsetOf(Event, "reason") != 48) @compileError("v1 Event.reason offset mismatch");
        if (@offsetOf(Event, "stats") != 56) @compileError("v1 Event.stats offset mismatch");
        if (@offsetOf(Event, "verdict") != 64) @compileError("v1 Event.verdict offset mismatch");
        if (@offsetOf(Event, "prompt_tokens") != 88) @compileError("v1 Event.prompt_tokens offset mismatch");
        if (@offsetOf(Event, "constraint_at") != 112) @compileError("v1 Event.constraint_at offset mismatch");
        if (@offsetOf(Event, "constraint_offset") != 116) @compileError("v1 Event.constraint_offset offset mismatch");
        if (@offsetOf(Event, "finish_details") != 120) @compileError("v1 Event.finish_details offset mismatch");
        if (@offsetOf(Event, "loop_trim_start") != 136) @compileError("v1 Event.loop_trim_start offset mismatch");
        if (@offsetOf(Event, "refused_needed") != 144) @compileError("v1 Event.refused_needed offset mismatch");
        if (@offsetOf(Event, "refused_available") != 152) @compileError("v1 Event.refused_available offset mismatch");
        if (@offsetOf(Event, "sample_rate") != 192) @compileError("v1 Event.sample_rate offset mismatch");
        if (@sizeOf(Engine) != 168) @compileError("v1 Engine size mismatch");
        if (Engine.min_size != 160) @compileError("v1 Engine.min_size mismatch");
    }
}
