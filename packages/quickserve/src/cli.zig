//! Strict CLI argument parser for `quickserve` (`qsrv`).

const std = @import("std");
const http_server = @import("http_server.zig");

pub const USAGE =
    \\qsrv — Minimalistic OpenAI-Compatible HTTP Server for Quicksilver (quickserve)
    \\
    \\Usage:
    \\  qsrv --model <dir> [options]
    \\  qsrv bench --model <dir> --workloads <dir> [options]
    \\  qsrv recipe show [--json] [--recipe <name>] [--variant <name>] [--engine <builtin|pkg|path>]
    \\
    \\Options:
    \\  --model <dir>               Model directory (required for serving and bench)
    \\  --workloads <dir>           Workload directory (order.txt, SHA256SUMS, bodies; required for bench)
    \\  --engine <builtin|pkg|path> Engine source: 'builtin' (default), package name, or .dylib/.so path
    \\  --host <addr>               Bind address (default: 127.0.0.1)
    \\  --port <u16>                Bind port (default: 8080)
    \\  --served-model-name <name>  Override model ID advertised by /v1/models
    \\  --context <u32>             Context window override (beats recipe value)
    \\  --max-concurrent <u32>      Max concurrent sequences (beats recipe value)
    \\  --memory-budget-mb <u64>    Memory budget in MiB (beats recipe value)
    \\  --engine-options <json>     Engine options JSON object passed via Open.options_json (beats recipe)
    \\  --defaults <json>           Sampling defaults JSON object (beats recipe)
    \\  --recipe <name>             Force a named serving recipe (or set QSRV_RECIPE)
    \\  --variant <name>            Select a @<variant> serving recipe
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

pub const RecipeShowArgs = struct {
    json: bool = false,
    model_dir: []const u8 = "",
    use_generation_config: bool = false,
    engine: []const u8 = "builtin",
    recipe: ?[]const u8 = null,
    variant: ?[]const u8 = null,
    context: ?u32 = null,
    max_concurrent: ?u32 = null,
    memory_budget_mb: ?u64 = null,
    engine_options: ?[]const u8 = null,
    defaults: ?[]const u8 = null,
    help: bool = false,
};

pub const CliArgs = struct {
    model_dir: []const u8 = "",
    engine: []const u8 = "builtin",
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    served_model_name: ?[]const u8 = null,
    context: u32 = 0,
    context_set: bool = false,
    max_concurrent: u32 = 0,
    max_concurrent_set: bool = false,
    memory_budget_mb: ?u64 = null,
    engine_options: ?[]const u8 = null,
    defaults: ?[]const u8 = null,
    recipe: ?[]const u8 = null,
    variant: ?[]const u8 = null,
    max_connections: u32 = http_server.DEFAULT_MAX_CONNECTIONS,
    max_body_bytes: usize = http_server.DEFAULT_MAX_BODY_BYTES,
    chat_template_path: ?[]const u8 = null,
    chat_template_variant: ?[]const u8 = null,
    quicktok_lib_path: ?[]const u8 = null,
    use_generation_config: bool = false,
    api_key: ?[]const u8 = null,
    help: bool = false,
};

pub const BenchArgs = struct {
    serve: CliArgs = .{},
    workloads_dir: []const u8 = "",
    help: bool = false,
};

pub const Command = union(enum) {
    serve: CliArgs,
    bench: BenchArgs,
    recipe_show: RecipeShowArgs,
};

pub const ParseError = error{
    UnknownFlag,
    MissingValue,
    InvalidValue,
    MissingModel,
    MissingWorkloads,
    UnexpectedPositional,
    DuplicateFlag,
    ConflictingFlags,
    UnknownSubcommand,
};

/// Dispatch `qsrv recipe show` and `qsrv bench` BEFORE regular serve flag parsing (#824).
pub fn parseCommand(args: []const []const u8) ParseError!Command {
    if (args.len >= 1 and std.mem.eql(u8, args[0], "recipe")) {
        if (args.len < 2) return error.UnknownSubcommand;
        if (std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help")) {
            return .{ .recipe_show = .{ .help = true } };
        }
        if (!std.mem.eql(u8, args[1], "show")) return error.UnknownSubcommand;
        return .{ .recipe_show = try parseRecipeShowArgs(args[2..]) };
    }
    if (args.len >= 1 and std.mem.eql(u8, args[0], "bench")) {
        return .{ .bench = try parseBenchArgs(args[1..]) };
    }
    return .{ .serve = try parseArgs(args) };
}

pub fn parseBenchArgs(args: []const []const u8) ParseError!BenchArgs {
    var out: BenchArgs = .{};
    var seen_model = false;
    var seen_workloads = false;
    var seen_engine = false;
    var seen_name = false;
    var seen_context = false;
    var seen_max_conc = false;
    var seen_mem_mb = false;
    var seen_engine_opts = false;
    var seen_defaults = false;
    var seen_recipe = false;
    var seen_variant = false;
    var seen_max_body = false;
    var seen_template = false;
    var seen_template_variant = false;
    var seen_quicktok_lib = false;
    var seen_gen_config = false;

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
            out.serve.use_generation_config = true;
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
            out.serve.model_dir = next_val;
        } else if (std.mem.eql(u8, arg, "--workloads")) {
            if (seen_workloads) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_workloads = true;
            out.workloads_dir = next_val;
        } else if (std.mem.eql(u8, arg, "--engine")) {
            if (seen_engine) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_engine = true;
            out.serve.engine = next_val;
        } else if (std.mem.eql(u8, arg, "--served-model-name")) {
            if (seen_name) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_name = true;
            out.serve.served_model_name = next_val;
        } else if (std.mem.eql(u8, arg, "--context")) {
            if (seen_context) return error.DuplicateFlag;
            seen_context = true;
            out.serve.context = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
            out.serve.context_set = true;
        } else if (std.mem.eql(u8, arg, "--max-concurrent")) {
            if (seen_max_conc) return error.DuplicateFlag;
            seen_max_conc = true;
            out.serve.max_concurrent = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
            out.serve.max_concurrent_set = true;
        } else if (std.mem.eql(u8, arg, "--memory-budget-mb")) {
            if (seen_mem_mb) return error.DuplicateFlag;
            seen_mem_mb = true;
            out.serve.memory_budget_mb = std.fmt.parseInt(u64, next_val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--engine-options")) {
            if (seen_engine_opts) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_engine_opts = true;
            out.serve.engine_options = next_val;
        } else if (std.mem.eql(u8, arg, "--defaults")) {
            if (seen_defaults) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_defaults = true;
            out.serve.defaults = next_val;
        } else if (std.mem.eql(u8, arg, "--recipe")) {
            if (seen_recipe) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_recipe = true;
            out.serve.recipe = next_val;
        } else if (std.mem.eql(u8, arg, "--variant")) {
            if (seen_variant) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_variant = true;
            out.serve.variant = next_val;
        } else if (std.mem.eql(u8, arg, "--max-body-bytes")) {
            if (seen_max_body) return error.DuplicateFlag;
            seen_max_body = true;
            const n = std.fmt.parseInt(usize, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.InvalidValue;
            out.serve.max_body_bytes = n;
        } else if (std.mem.eql(u8, arg, "--chat-template")) {
            if (seen_template) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_template = true;
            out.serve.chat_template_path = next_val;
        } else if (std.mem.eql(u8, arg, "--chat-template-variant")) {
            if (seen_template_variant) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_template_variant = true;
            out.serve.chat_template_variant = next_val;
        } else if (std.mem.eql(u8, arg, "--quicktok-lib")) {
            if (seen_quicktok_lib) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_quicktok_lib = true;
            out.serve.quicktok_lib_path = next_val;
        } else {
            return error.UnknownFlag;
        }
    }

    if (!seen_model) return error.MissingModel;
    if (!seen_workloads) return error.MissingWorkloads;
    if (seen_template and seen_template_variant) return error.ConflictingFlags;
    return out;
}

pub fn parseRecipeShowArgs(args: []const []const u8) ParseError!RecipeShowArgs {
    var out: RecipeShowArgs = .{};
    var seen_json = false;
    var seen_model = false;
    var seen_gen_config = false;
    var seen_engine = false;
    var seen_recipe = false;
    var seen_variant = false;
    var seen_context = false;
    var seen_mc = false;
    var seen_mb = false;
    var seen_eo = false;
    var seen_def = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            out.help = true;
            return out;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            if (seen_json) return error.DuplicateFlag;
            seen_json = true;
            out.json = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--use-generation-config")) {
            if (seen_gen_config) return error.DuplicateFlag;
            seen_gen_config = true;
            out.use_generation_config = true;
            continue;
        }
        if (!std.mem.startsWith(u8, arg, "--")) return error.UnexpectedPositional;
        if (i + 1 >= args.len) return error.MissingValue;
        i += 1;
        const val = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            if (seen_model) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_model = true;
            out.model_dir = val;
        } else if (std.mem.eql(u8, arg, "--engine")) {
            if (seen_engine) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_engine = true;
            out.engine = val;
        } else if (std.mem.eql(u8, arg, "--recipe")) {
            if (seen_recipe) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_recipe = true;
            out.recipe = val;
        } else if (std.mem.eql(u8, arg, "--variant")) {
            if (seen_variant) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_variant = true;
            out.variant = val;
        } else if (std.mem.eql(u8, arg, "--context")) {
            if (seen_context) return error.DuplicateFlag;
            seen_context = true;
            out.context = std.fmt.parseInt(u32, val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--max-concurrent")) {
            if (seen_mc) return error.DuplicateFlag;
            seen_mc = true;
            out.max_concurrent = std.fmt.parseInt(u32, val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--memory-budget-mb")) {
            if (seen_mb) return error.DuplicateFlag;
            seen_mb = true;
            out.memory_budget_mb = std.fmt.parseInt(u64, val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--engine-options")) {
            if (seen_eo) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_eo = true;
            out.engine_options = val;
        } else if (std.mem.eql(u8, arg, "--defaults")) {
            if (seen_def) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_def = true;
            out.defaults = val;
        } else {
            return error.UnknownFlag;
        }
    }
    if (out.use_generation_config and out.model_dir.len == 0) {
        return error.MissingModel;
    }
    return out;
}

pub fn parseArgs(args: []const []const u8) ParseError!CliArgs {
    var out: CliArgs = .{};
    var seen_model = false;
    var seen_engine = false;
    var seen_host = false;
    var seen_port = false;
    var seen_name = false;
    var seen_context = false;
    var seen_max_conc = false;
    var seen_mem_mb = false;
    var seen_engine_opts = false;
    var seen_defaults = false;
    var seen_recipe = false;
    var seen_variant = false;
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
            out.context_set = true;
        } else if (std.mem.eql(u8, arg, "--max-concurrent")) {
            if (seen_max_conc) return error.DuplicateFlag;
            seen_max_conc = true;
            out.max_concurrent = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
            out.max_concurrent_set = true;
        } else if (std.mem.eql(u8, arg, "--memory-budget-mb")) {
            if (seen_mem_mb) return error.DuplicateFlag;
            seen_mem_mb = true;
            out.memory_budget_mb = std.fmt.parseInt(u64, next_val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--engine-options")) {
            if (seen_engine_opts) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_engine_opts = true;
            out.engine_options = next_val;
        } else if (std.mem.eql(u8, arg, "--defaults")) {
            if (seen_defaults) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_defaults = true;
            out.defaults = next_val;
        } else if (std.mem.eql(u8, arg, "--recipe")) {
            if (seen_recipe) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_recipe = true;
            out.recipe = next_val;
        } else if (std.mem.eql(u8, arg, "--variant")) {
            if (seen_variant) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_variant = true;
            out.variant = next_val;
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
