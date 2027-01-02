//! `quickserve` — Minimalistic OpenAI-Compatible HTTP Serving Package for Quicksilver.
//!
//! Sits directly on `quickengine.Engine` (`qs_engine_plugin_init_v2`, plus single-owner
//! `mlx_serve_engine_v1` copy-out compatibility reader) and reuses
//! `quickstream` (`SpscTokenRing`, `Utf8StreamBuffer`, `StopSequenceMatcher`) with zero
//! duplicated schedulers. Owns serving recipes (`recipes.zig`, Recipes S4 #824).

pub const engine_host = @import("engine_host.zig");
pub const stream_bridge = @import("stream_bridge.zig");
pub const diag = @import("diag.zig");
pub const request_memory = @import("request_memory.zig");
pub const media = @import("media.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const reasoning = @import("reasoning.zig");
pub const openai = @import("openai.zig");
pub const chat_completions = @import("chat_completions.zig");
pub const kl_eval = @import("kl_eval.zig");
pub const bench = @import("bench.zig");
pub const bench_stream = @import("bench_stream.zig");
pub const bench_run = @import("bench_run.zig");
pub const bench_cool = @import("bench_cool.zig");
pub const bench_box = @import("bench_box.zig");
pub const bench_regex = @import("bench_regex.zig");
pub const connection = @import("connection.zig");
pub const browser_guard = @import("browser_guard.zig");
pub const http_server = @import("http_server.zig");
pub const recipes = @import("recipes.zig");
pub const check_abi = @import("check_abi.zig");
pub const api_key = @import("api_key.zig");
pub const cli = @import("cli.zig");

pub const EngineHost = engine_host.EngineHost;
pub const EngineLibrary = engine_host.EngineLibrary;
pub const OpenConfig = engine_host.OpenConfig;
pub const RequestBridge = stream_bridge.RequestBridge;
pub const Tokenizer = tokenizer.Tokenizer;
pub const TokenizerError = tokenizer.TokenizerError;
pub const EncodeOptions = tokenizer.EncodeOptions;
pub const DecodeStream = tokenizer.DecodeStream;
pub const ChatTemplate = tokenizer.ChatTemplate;
pub const TemplateStatus = tokenizer.TemplateStatus;
pub const HttpServer = http_server.HttpServer;
pub const ServerConfig = http_server.ServerConfig;
pub const CliArgs = cli.CliArgs;

test {
    _ = api_key;
    _ = bench;
    _ = bench_run;
    _ = browser_guard;
    _ = chat_completions;
    _ = check_abi;
    _ = cli;
    _ = engine_host;
    _ = http_server;
    _ = kl_eval;
    _ = media;
    _ = openai;
    _ = recipes;
    _ = request_memory;
    _ = tokenizer;
}
