//! Strict CLI argument parser for `quickserve`.

const std = @import("std");
const http_server = @import("http_server.zig");

pub const USAGE =
    \\qsrv — Minimalistic OpenAI-Compatible HTTP Server for Quicksilver (quickserve)
    \\
    \\Usage:
    \\  qsrv --model <dir> [options]
    \\
    \\Options:
    \\  --model <dir>               Model directory (required)
    \\  --engine <builtin|path>     Engine source: 'builtin' (default) or path to .dylib/.so
    \\  --host <addr>               Bind address (default: 127.0.0.1)
    \\  --port <u16>                Bind port (default: 8080)
    \\  --served-model-name <name>  Override model ID advertised by /v1/models
    \\  --context <u32>             Context window override (0 = engine default)
    \\  --max-concurrent <u32>      Max concurrent sequences (0 = engine default)
    \\  --max-connections <u32>     Max concurrent HTTP connections (default: 32)
    \\  --max-body-bytes <usize>    Max HTTP request body bytes (default: 4194304)
    \\  --chat-template <path>      Optional allowlisted Jinja chat template file override
    \\  --chat-template-variant <n> Optional named chat template variant (e.g. tool_use)
    \\  --quicktok-lib <path>       Path to libquicktok.{dylib,so} (default: sibling of qsrv)
    \\  --use-generation-config     Load default sampling params from <model>/generation_config.json
    \\  --api-key <secret>          Optional Bearer API key required on /v1/* routes
    \\  -h, --help                  Show this help and exit 0
    \\
;

pub const CliArgs = struct {
    model_dir: []const u8 = "",
    engine: []const u8 = "builtin",
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    served_model_name: ?[]const u8 = null,
    context: u32 = 0,
    max_concurrent: u32 = 0,
    max_connections: u32 = http_server.DEFAULT_MAX_CONNECTIONS,
    max_body_bytes: usize = http_server.DEFAULT_MAX_BODY_BYTES,
    chat_template_path: ?[]const u8 = null,
    chat_template_variant: ?[]const u8 = null,
    quicktok_lib_path: ?[]const u8 = null,
    use_generation_config: bool = false,
    api_key: ?[]const u8 = null,
    help: bool = false,
};

pub const ParseError = error{
    UnknownFlag,
    MissingValue,
    InvalidValue,
    MissingModel,
    UnexpectedPositional,
    DuplicateFlag,
    ConflictingFlags,
};

pub fn parseArgs(args: []const []const u8) ParseError!CliArgs {
    var out: CliArgs = .{};
    var seen_model = false;
    var seen_engine = false;
    var seen_host = false;
    var seen_port = false;
    var seen_name = false;
    var seen_context = false;
    var seen_max_conc = false;
    var seen_max_conn = false;
    var seen_max_body = false;
    var seen_template = false;
    var seen_template_variant = false;
    var seen_quicktok_lib = false;
    var seen_gen_config = false;
    var seen_api_key = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            out.help = true;
            return out;
        }
        if (std.mem.eql(u8, arg, "--use-generation-config")) {
            if (seen_gen_config) return error.DuplicateFlag;
            seen_gen_config = true;
            out.use_generation_config = true;
            continue;
        }
        if (!std.mem.startsWith(u8, arg, "--")) {
            return error.UnexpectedPositional;
        }

        const next_val = blk: {
            if (i + 1 >= args.len) return error.MissingValue;
            i += 1;
            break :blk args[i];
        };

        if (std.mem.eql(u8, arg, "--model")) {
            if (seen_model) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_model = true;
            out.model_dir = next_val;
        } else if (std.mem.eql(u8, arg, "--engine")) {
            if (seen_engine) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_engine = true;
            out.engine = next_val;
        } else if (std.mem.eql(u8, arg, "--host")) {
            if (seen_host) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_host = true;
            out.host = next_val;
        } else if (std.mem.eql(u8, arg, "--port")) {
            if (seen_port) return error.DuplicateFlag;
            seen_port = true;
            out.port = std.fmt.parseInt(u16, next_val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--served-model-name")) {
            if (seen_name) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_name = true;
            out.served_model_name = next_val;
        } else if (std.mem.eql(u8, arg, "--context")) {
            if (seen_context) return error.DuplicateFlag;
            seen_context = true;
            out.context = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--max-concurrent")) {
            if (seen_max_conc) return error.DuplicateFlag;
            seen_max_conc = true;
            out.max_concurrent = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--max-connections")) {
            if (seen_max_conn) return error.DuplicateFlag;
            seen_max_conn = true;
            const n = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.InvalidValue;
            out.max_connections = n;
        } else if (std.mem.eql(u8, arg, "--max-body-bytes")) {
            if (seen_max_body) return error.DuplicateFlag;
            seen_max_body = true;
            const n = std.fmt.parseInt(usize, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.InvalidValue;
            out.max_body_bytes = n;
        } else if (std.mem.eql(u8, arg, "--chat-template")) {
            if (seen_template) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_template = true;
            out.chat_template_path = next_val;
        } else if (std.mem.eql(u8, arg, "--chat-template-variant")) {
            if (seen_template_variant) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_template_variant = true;
            out.chat_template_variant = next_val;
        } else if (std.mem.eql(u8, arg, "--quicktok-lib")) {
            if (seen_quicktok_lib) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_quicktok_lib = true;
            out.quicktok_lib_path = next_val;
        } else if (std.mem.eql(u8, arg, "--api-key")) {
            if (seen_api_key) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_api_key = true;
            out.api_key = next_val;
        } else {
            return error.UnknownFlag;
        }
    }

    if (!seen_model) return error.MissingModel;
    if (seen_template and seen_template_variant) return error.ConflictingFlags;
    return out;
}
