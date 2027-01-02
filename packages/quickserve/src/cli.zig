//! Strict CLI argument parser for `quickserve` (`qsrv`).

const std = @import("std");
const qpl = @import("quickpack_lookup");
const bench_run = @import("bench_run.zig");
const browser_guard = @import("browser_guard.zig");
const http_server = @import("http_server.zig");
const request_memory = @import("request_memory.zig");
const check_abi = @import("check_abi.zig");
const kl_eval = @import("kl_eval.zig");
const recipes = @import("recipes.zig");

pub const DEFAULT_ENGINE: []const u8 = "builtin";

/// An option of `qsrv` itself, and which other commands take it too.
pub const Option = struct {
    flag: []const u8,
    /// What stands for the value in the help. Null: the option takes none.
    value: ?[]const u8 = null,
    text: []const u8,
    bench: bool = true,
    /// `recipe show` and `recipe help`.
    recipe: bool = false,
};

/// The help and the parsers read this one list: a flag that is not here is refused.
pub const OPTIONS = [_]Option{
    .{ .flag = "--model", .value = "<dir|pkg>", .recipe = true, .text = "Model directory or installed qpk weight pack (auto-resolved from .quickpack/weights/ if omitted)" },
    .{ .flag = "--engine", .value = "<" ++ DEFAULT_ENGINE ++ "|pkg|path>", .recipe = true, .text = "Engine source: package name, .dylib/.so path, or '" ++ DEFAULT_ENGINE ++ "' (default) when no qpk model is installed" },
    .{ .flag = "--host", .value = "<addr>", .bench = false, .text = "Bind address (default: " ++ http_server.DEFAULT_HOST ++ ")" },
    .{ .flag = "--port", .value = "<u16>", .bench = false, .text = std.fmt.comptimePrint("Bind port (default: {d})", .{http_server.DEFAULT_PORT}) },
    .{ .flag = "--served-model-name", .value = "<name>", .bench = false, .text = "Override model ID advertised by /v1/models" },
    .{ .flag = "--context", .value = "<u32>", .recipe = true, .text = "Context window override (beats recipe value)" },
    .{ .flag = "--max-concurrent", .value = "<u32>", .recipe = true, .text = "Max concurrent sequences (beats recipe value; 0 = auto, as many as memory allows; engine may lower to fit memory)" },
    .{ .flag = "--memory-budget-mb", .value = "<u64>", .recipe = true, .text = "Memory budget in MiB (or QSRV_MEMORY_BUDGET_MB; beats recipe, clamped <= device ceiling). Set it for each server if several run on one machine" },
    .{ .flag = "--engine-options", .value = "<json>", .recipe = true, .text = "Engine options JSON object passed via Open.options_json (beats recipe)" },
    .{ .flag = "--defaults", .value = "<json>", .recipe = true, .text = "Sampling defaults JSON object (beats recipe)" },
    .{ .flag = "--recipe", .value = "<name>", .recipe = true, .text = "Force a named serving recipe (or set QSRV_RECIPE)" },
    .{ .flag = "--variant", .value = "<name>", .recipe = true, .text = "Select a @<variant> serving recipe" },
    .{ .flag = "--max-connections", .value = "<u32>", .bench = false, .text = std.fmt.comptimePrint("Max concurrent HTTP connections (default: at least {d}, or max_concurrent + {d}, clamped to RLIMIT_NOFILE)", .{ http_server.DEFAULT_MAX_CONNECTIONS, http_server.DEFAULT_CONNECTION_HEADROOM }) },
    .{ .flag = "--max-body-bytes", .value = "<usize>", .text = std.fmt.comptimePrint("Max HTTP request body bytes (default: {d})", .{http_server.DEFAULT_MAX_BODY_BYTES}) },
    .{ .flag = "--request-memory-mb", .value = "<u64>", .bench = false, .text = std.fmt.comptimePrint("Max host memory in MiB for one incoming request (default: {d})", .{request_memory.DEFAULT_PER_REQUEST_LIMIT_MB}) },
    .{ .flag = "--request-memory-total-mb", .value = "<u64>", .bench = false, .text = std.fmt.comptimePrint("Max total host memory in MiB for waiting requests (default: {d})", .{request_memory.DEFAULT_TOTAL_LIMIT_MB}) },
    .{ .flag = "--chat-template", .value = "<path>", .text = "Optional Jinja chat template file override" },
    .{ .flag = "--chat-template-variant", .value = "<n>", .text = "Optional named chat template variant (e.g. tool_use)" },
    .{ .flag = "--use-generation-config", .recipe = true, .text = "Load default sampling params from <model>/generation_config.json" },
    .{ .flag = "--api-key", .value = "<secret>", .bench = false, .text = "Optional Bearer API key; every route except /health then needs it" },
    .{ .flag = "--api-key-file", .value = "<path>", .bench = false, .text = "Read the optional Bearer API key from the first line of a private regular file (recommended)" },
    .{ .flag = "--allow-origin", .value = "<origin|host>", .bench = false, .text = "Stop the keyless 403 refusal for an Origin (scheme://host[:port]), Host name, 'null', or '*' (repeatable or comma-separated). Sends no CORS headers, so a web UI from another origin needs a same-origin proxy. 'null' allows every page without a real origin" },
    .{ .flag = "--prompt-logits-dump", .value = "<path>", .bench = false, .text = "diagnostic: writes the logits of every echoed prompt (non-streaming echo+logprobs) to disk; forces max_concurrent=1; engines without Caps.prompt_logprobs are refused at startup and last-row-only engines on first request (default: off)" },
};

const OptionUser = enum { serve, bench, recipe };

fn takesOption(user: OptionUser, flag: []const u8) bool {
    for (OPTIONS) |o| {
        if (!std.mem.eql(u8, o.flag, flag)) continue;
        return switch (user) {
            .serve => true,
            .bench => o.bench,
            .recipe => o.recipe,
        };
    }
    return false;
}

/// The lines of the help for `OPTIONS`.
const OPTION_LINES = blk: {
    @setEvalBranchQuota(20_000);
    var lines: []const u8 = "";
    for (OPTIONS) |o| {
        const head = o.flag ++ if (o.value) |v| " " ++ v else "";
        const pad: [HELP_COLUMN]u8 = @splat(' ');
        const gap = if (head.len < HELP_COLUMN) pad[head.len..] else " ";
        lines = lines ++ "  " ++ head ++ gap ++ o.text ++ "\n";
    }
    break :blk lines;
};
const HELP_COLUMN = 28;

/// The options of `OPTIONS` that `user` takes, or those that it does not take.
fn optionNames(comptime user: OptionUser, comptime taken: bool) []const u8 {
    @setEvalBranchQuota(20_000);
    var names: []const u8 = "";
    for (OPTIONS) |o| {
        if (takesOption(user, o.flag) != taken) continue;
        names = names ++ (if (names.len > 0) ", " else "") ++ o.flag;
    }
    return names;
}

pub const USAGE = std.fmt.comptimePrint(
    \\qsrv — Minimalistic OpenAI-Compatible HTTP Server for Quicksilver (quickserve)
    \\
    \\Usage:
    \\  qsrv [<engine>] [--model <dir|pkg>] [options]   (<engine> is the name of an installed engine, as for --engine)
    \\  qsrv bench [--model <dir|pkg>] [--prompts <dir>] [--json <file>] [--runs <dir>] [--sampling <json>] [--settings <json>] [server options]
    \\  qsrv kl-eval --model <dir|pkg> --ref-model <dir|pkg> [kl-eval options]
    \\  qsrv recipe show [--json] [recipe options]   (prints each setting and where it comes from)
    \\  qsrv recipe help [--json] [recipe options]   (lists the engine's own options)
    \\  qsrv check-abi [--engine <pkg|path>] [--json] [--timeout-s <n>]
    \\
    \\The recipe options are these of the options below:
    \\  {s}
    \\
    \\qsrv check-abi checks that qsrv can use an engine library: its functions, option list, recipes and how it refuses
    \\a model folder without a model. It needs no weights and starts no server. Without --engine it checks the model
    \\package of this folder. It ends with 0 if no check failed, 1 if one failed, 2 for wrong usage.
    \\  --json                      Print the report as one JSON object
    \\  --timeout-s <n>             Limit for each check in seconds (default: 60)
    \\
    \\qsrv bench runs the standard benchmark cell (macOS): a fresh server per run, one unmeasured pre-warm per prompt,
    \\then each prompt twice, measured, after the machine cools to 40 C. It prints the six columns per run, per prompt
    \\and their average, and the verdict (ran or incomplete) with its reasons.
    \\  --prompts <dir>             Prompt folder (order.txt, SHA256SUMS, one JSON body each; default: the built-in three)
    \\  --json <file>               File for every run's record (default: bench.json)
    \\  --runs <dir>                New folder for the run folders: each is its server's HOME and keeps its serve.log and memory.tsv (default: bench-runs)
    \\  --sampling <json>           Sampling merged into each request (default: {{"temperature":0}}, greedy)
    \\  --settings <json>           Template settings, e.g. {{"enable_thinking":true}} (into chat_template_kwargs)
    \\  --guard-gib <n>             Stop a server once the box uses more than n GiB (vm_stat; default: off)
    \\  --valid-require <regexes>   Lines the server log must have, one regular expression a line (a run without them is not valid)
    \\  --valid-forbid <regexes>    Lines the server log must not have, one regular expression a line
    \\  --drafter <name>            The drafter the server must use: none (default), mtp, dflash2, or speculative for a model
    \\                              that drafts on the builtin engine. With none a run that drafted is not valid; with a
    \\                              drafter, a run that drafted no token is not valid
    \\  bench takes every option below but these: {s}.
    \\  Each run's server listens on 127.0.0.1 and serves the model as "qsrv", the name each request gives.
    \\
    \\qsrv kl-eval runs a reference and then a candidate on one short prompt and prints how far the candidate's next-token
    \\distributions are from the reference's. It is {s}.
    \\  --model, --ref-model <dir|pkg>  The candidate's and the reference's weights
    \\  --engine <e>                Engine of the candidate, as below
    \\  --ref-engine <e>            Engine of the reference (default: the one of --engine)
    \\  --variant, --ref-variant <name>  A @<variant> serving recipe for one side
    \\  --engine-options, --ref-engine-options <json>  Engine options for one side
    \\  --top-k <n>                 Tokens of the reference that are compared one by one (default: {d})
    \\  --tokens <n>                Prompt tokens, {d} to {d}; n tokens give n - 1 rows (default: {d})
    \\  --prompt-file <path>        UTF-8 text to use the start of (default: the first built-in bench prompt)
    \\  --json                      Print JSON
    \\  --out <path>                Write the JSON to a new file
    \\
    \\Options:
    \\{s}  -V, --version               Show qsrv version and git commit and exit 0
    \\  -h, --help                  Show this help and exit 0
    \\
, .{
    optionNames(.recipe, true),
    optionNames(.bench, false),
    kl_eval.NOTE,
    kl_eval.DEFAULT_TOP_K,
    kl_eval.MIN_TOKENS,
    kl_eval.MAX_TOKENS,
    kl_eval.DEFAULT_TOKENS,
    OPTION_LINES,
});

pub const RecipeShowArgs = struct {
    json: bool = false,
    model_dir: []const u8 = "",
    model_set: bool = false,
    use_generation_config: bool = false,
    engine: []const u8 = DEFAULT_ENGINE,
    engine_set: bool = false,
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
    model_set: bool = false,
    engine: []const u8 = DEFAULT_ENGINE,
    engine_set: bool = false,
    host: []const u8 = http_server.DEFAULT_HOST,
    port: u16 = http_server.DEFAULT_PORT,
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
    max_connections_set: bool = false,
    max_body_bytes: usize = http_server.DEFAULT_MAX_BODY_BYTES,
    request_memory_mb: ?u64 = null,
    request_memory_total_mb: ?u64 = null,
    chat_template_path: ?[]const u8 = null,
    chat_template_variant: ?[]const u8 = null,
    use_generation_config: bool = false,
    api_key: ?[]const u8 = null,
    api_key_file: ?[]const u8 = null,
    allow_origins_buf: [browser_guard.MAX_ALLOW_ORIGIN_ARGS][]const u8 = @splat(""),
    allow_origins_len: usize = 0,
    prompt_logits_dump: ?[]const u8 = null,
    help: bool = false,

    pub fn allowOrigins(self: *const CliArgs) []const []const u8 {
        return self.allow_origins_buf[0..self.allow_origins_len];
    }
};

pub const BenchArgs = struct {
    serve: CliArgs = .{},
    /// `--prompts <dir>`; null = the built-in prompts.
    prompts_dir: ?[]const u8 = null,
    /// `--json <file>`; null = `bench.json` in the current folder.
    json_path: ?[]const u8 = null,
    /// `--sampling <json>`; null = greedy (`{"temperature":0}`).
    sampling: ?[]const u8 = null,
    /// `--settings <json>`: the harness's SETTINGS (e.g. `{"enable_thinking":true}`).
    settings: ?[]const u8 = null,
    /// `--runs <dir>`: a new folder for the run folders; null = `bench-runs`.
    runs_dir: ?[]const u8 = null,
    /// `--guard-gib <n>`: the harness's GUARD_GIB memory guard; null = off, as in the harness.
    guard_gib: ?u64 = null,
    /// `--valid-require <regexes>` / `--valid-forbid <regexes>`: the harness's VALID_REQUIRE / VALID_FORBID, one
    /// regular expression a line.
    valid_require: ?[]const u8 = null,
    valid_forbid: ?[]const u8 = null,
    /// `--drafter <name>`: what the arm declares (the harness's Q4_DRAFTER); null = none.
    drafter: ?bench_run.Drafter = null,
    help: bool = false,
};

/// The bench-only flags; every other flag goes to each run's `qsrv` server child unchanged.
pub const BENCH_ONLY_FLAGS = [_][]const u8{ "--prompts", "--json", "--sampling", "--settings", "--runs", "--guard-gib", "--valid-require", "--valid-forbid", "--drafter" };

/// The server flags for `qsrv bench`'s children: `args` (after `bench`) less the bench-only flags and their values.
pub fn benchServerFlags(gpa: std.mem.Allocator, args: []const []const u8) std.mem.Allocator.Error![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        var bench_only = false;
        for (BENCH_ONLY_FLAGS) |f| bench_only = bench_only or std.mem.eql(u8, args[i], f);
        if (bench_only) {
            i += 1;
            continue;
        }
        try out.append(gpa, args[i]);
    }
    return out.toOwnedSlice(gpa);
}

pub const CheckAbiArgs = struct {
    engine: ?[]const u8 = null,
    json: bool = false,
    timeout_s: u32 = 60,
    help: bool = false,
};

/// What `qsrv kl-eval` passes to one side's server.
pub const KlSide = struct {
    model: ?[]const u8 = null,
    engine: ?[]const u8 = null,
    variant: ?[]const u8 = null,
    engine_options: ?[]const u8 = null,

    pub fn serverArgv(self: KlSide, gpa: std.mem.Allocator, exe: []const u8) std.mem.Allocator.Error![]const []const u8 {
        var out: std.ArrayList([]const u8) = .empty;
        errdefer out.deinit(gpa);
        try out.append(gpa, exe);
        inline for (.{ "--model", "--engine", "--variant", "--engine-options" }, .{ self.model, self.engine, self.variant, self.engine_options }) |flag, value| {
            if (value) |v| try out.appendSlice(gpa, &.{ flag, v });
        }
        return out.toOwnedSlice(gpa);
    }
};

test "error-path: KlSide.serverArgv" {
    _ = try @import("qsgate").run(struct {
        fn go(a: std.mem.Allocator) !void {
            const side: KlSide = .{ .model = "m", .engine = "e", .variant = "v", .engine_options = "{}" };
            a.free(try side.serverArgv(a, "qsrv"));
        }
    }.go, .{});
}

pub const KlEvalArgs = struct {
    cand: KlSide = .{},
    ref: KlSide = .{},
    top_k: ?u32 = null,
    tokens: ?u32 = null,
    prompt_file: ?[]const u8 = null,
    out_path: ?[]const u8 = null,
    json: bool = false,
    help: bool = false,
};

pub fn parseKlEvalArgs(args: []const []const u8) ParseError!KlEvalArgs {
    var out: KlEvalArgs = .{};
    const texts = [_]struct { flag: []const u8, slot: *?[]const u8 }{
        .{ .flag = "--model", .slot = &out.cand.model },
        .{ .flag = "--engine", .slot = &out.cand.engine },
        .{ .flag = "--variant", .slot = &out.cand.variant },
        .{ .flag = "--engine-options", .slot = &out.cand.engine_options },
        .{ .flag = "--ref-model", .slot = &out.ref.model },
        .{ .flag = "--ref-engine", .slot = &out.ref.engine },
        .{ .flag = "--ref-variant", .slot = &out.ref.variant },
        .{ .flag = "--ref-engine-options", .slot = &out.ref.engine_options },
        .{ .flag = "--prompt-file", .slot = &out.prompt_file },
        .{ .flag = "--out", .slot = &out.out_path },
    };
    const numbers = [_]struct { flag: []const u8, slot: *?u32, min: u32, max: u32 }{
        .{ .flag = "--top-k", .slot = &out.top_k, .min = 1, .max = std.math.maxInt(u32) },
        .{ .flag = "--tokens", .slot = &out.tokens, .min = kl_eval.MIN_TOKENS, .max = kl_eval.MAX_TOKENS },
    };
    var i: usize = 0;
    next: while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) return .{ .help = true };
        if (std.mem.eql(u8, arg, "--json")) {
            if (out.json) return error.DuplicateFlag;
            out.json = true;
            continue;
        }
        if (!std.mem.startsWith(u8, arg, "--")) return error.UnexpectedPositional;
        for (texts) |t| {
            if (!std.mem.eql(u8, arg, t.flag)) continue;
            if (t.slot.* != null) return error.DuplicateFlag;
            i += 1;
            if (i >= args.len) return error.MissingValue;
            if (args[i].len == 0) return error.InvalidValue;
            t.slot.* = args[i];
            continue :next;
        }
        for (numbers) |n| {
            if (!std.mem.eql(u8, arg, n.flag)) continue;
            if (n.slot.* != null) return error.DuplicateFlag;
            i += 1;
            if (i >= args.len) return error.MissingValue;
            const v = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidValue;
            if (v < n.min or v > n.max) return error.InvalidValue;
            n.slot.* = v;
            continue :next;
        }
        return error.UnknownFlag;
    }
    if (out.cand.model == null or out.ref.model == null) return error.MissingModel;
    if (out.ref.engine == null) out.ref.engine = out.cand.engine;
    return out;
}

pub const Command = union(enum) {
    serve: CliArgs,
    bench: BenchArgs,
    kl_eval: KlEvalArgs,
    check_abi: CheckAbiArgs,
    /// Started only by `qsrv check-abi` itself.
    check_abi_worker: check_abi.WorkerArgs,
    recipe_show: RecipeShowArgs,
    recipe_help: RecipeShowArgs,
    version,
};

pub const ParseError = error{
    UnknownFlag,
    MissingValue,
    InvalidValue,
    ZeroContext,
    ZeroMemoryBudget,
    MissingModel,
    UnexpectedPositional,
    DuplicateFlag,
    ConflictingFlags,
    ApiKeyAndApiKeyFile,
    UnknownSubcommand,
};

pub fn formatParseError(err: ParseError) []const u8 {
    return switch (err) {
        error.ApiKeyAndApiKeyFile => "--api-key and --api-key-file cannot be used together",
        error.ZeroContext => "--context must be at least 1 (0 is not allowed)",
        error.ZeroMemoryBudget => "--memory-budget-mb must be at least 1 (0 is not allowed)",
        else => @errorName(err),
    };
}

/// Formats the `qsrv --version` output line (single owner shared by `main.zig` and unit tests).
pub fn formatVersionLine(buf: []u8, version: []const u8, git_commit: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "qsrv {s} ({s})\n", .{ version, git_commit });
}

/// Dispatch `qsrv --version`, `qsrv recipe show`, `qsrv recipe help`, `qsrv bench`, `qsrv check-abi` and `qsrv kl-eval` BEFORE regular serve flag parsing (#824).
pub fn parseCommand(args: []const []const u8) ParseError!Command {
    if (args.len >= 1 and (std.mem.eql(u8, args[0], "--version") or std.mem.eql(u8, args[0], "-V") or std.mem.eql(u8, args[0], "version"))) {
        if (args.len != 1) return error.UnexpectedPositional;
        return .version;
    }
    if (args.len >= 1 and std.mem.eql(u8, args[0], "recipe")) {
        if (args.len < 2) return error.UnknownSubcommand;
        if (std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help")) {
            return .{ .recipe_show = .{ .help = true } };
        }
        if (std.mem.eql(u8, args[1], "show")) return .{ .recipe_show = try parseRecipeShowArgs(args[2..]) };
        if (std.mem.eql(u8, args[1], "help")) return .{ .recipe_help = try parseRecipeShowArgs(args[2..]) };
        return error.UnknownSubcommand;
    }
    if (args.len >= 1 and std.mem.eql(u8, args[0], "bench")) {
        return .{ .bench = try parseBenchArgs(args[1..]) };
    }
    if (args.len >= 1 and std.mem.eql(u8, args[0], "check-abi")) {
        return .{ .check_abi = try parseCheckAbiArgs(args[1..]) };
    }
    if (args.len == 5 and std.mem.eql(u8, args[0], check_abi.WORKER_COMMAND)) {
        return .{ .check_abi_worker = .{
            .library = args[1],
            .package_dir = args[2],
            .backend = args[3],
            .empty_dir = args[4],
        } };
    }
    if (args.len >= 1 and std.mem.eql(u8, args[0], "kl-eval")) {
        return .{ .kl_eval = try parseKlEvalArgs(args[1..]) };
    }
    return .{ .serve = try parseArgs(args) };
}

pub fn parseBenchArgs(args: []const []const u8) ParseError!BenchArgs {
    return parseServeOrBench(args, .bench);
}

/// Seconds for each check. 0 is refused.
fn parseTimeout(text: []const u8) ParseError!u32 {
    const n = std.fmt.parseInt(u32, text, 10) catch return error.InvalidValue;
    return if (n == 0) error.InvalidValue else n;
}

fn parseCheckAbiArgs(args: []const []const u8) ParseError!CheckAbiArgs {
    var out: CheckAbiArgs = .{};
    var seen_timeout = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) return .{ .help = true };
        if (std.mem.eql(u8, arg, "--json")) {
            if (out.json) return error.DuplicateFlag;
            out.json = true;
            continue;
        }
        if (!std.mem.startsWith(u8, arg, "--")) return error.UnexpectedPositional;
        const is_engine = std.mem.eql(u8, arg, "--engine");
        if (!is_engine and !std.mem.eql(u8, arg, "--timeout-s")) return error.UnknownFlag;
        i += 1;
        if (i >= args.len) return error.MissingValue;
        if (is_engine) {
            if (out.engine != null) return error.DuplicateFlag;
            // The built-in engine is not a library.
            if (args[i].len == 0 or std.mem.eql(u8, args[i], DEFAULT_ENGINE)) return error.InvalidValue;
            out.engine = args[i];
        } else {
            if (seen_timeout) return error.DuplicateFlag;
            seen_timeout = true;
            out.timeout_s = try parseTimeout(args[i]);
        }
    }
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
        if (!std.mem.startsWith(u8, arg, "--")) return error.UnexpectedPositional;
        if (!takesOption(.recipe, arg)) return error.UnknownFlag;
        if (std.mem.eql(u8, arg, "--use-generation-config")) {
            if (seen_gen_config) return error.DuplicateFlag;
            seen_gen_config = true;
            out.use_generation_config = true;
            continue;
        }
        if (i + 1 >= args.len) return error.MissingValue;
        i += 1;
        const val = args[i];
        if (std.mem.eql(u8, arg, "--model")) {
            if (seen_model) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_model = true;
            out.model_dir = val;
            out.model_set = true;
        } else if (std.mem.eql(u8, arg, "--engine")) {
            if (seen_engine) return error.DuplicateFlag;
            if (val.len == 0) return error.InvalidValue;
            seen_engine = true;
            out.engine = val;
            out.engine_set = true;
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
            const n = std.fmt.parseInt(u32, val, 10) catch return error.InvalidValue;
            if (n == 0) return error.ZeroContext;
            out.context = n;
        } else if (std.mem.eql(u8, arg, "--max-concurrent")) {
            if (seen_mc) return error.DuplicateFlag;
            seen_mc = true;
            out.max_concurrent = std.fmt.parseInt(u32, val, 10) catch return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--memory-budget-mb")) {
            if (seen_mb) return error.DuplicateFlag;
            seen_mb = true;
            const n = std.fmt.parseInt(u64, val, 10) catch return error.InvalidValue;
            if (n == 0) return error.ZeroMemoryBudget;
            out.memory_budget_mb = n;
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
    return out;
}

pub fn parseArgs(args: []const []const u8) ParseError!CliArgs {
    const parsed = try parseServeOrBench(args, .serve);
    return parsed.serve;
}

const ServeParseMode = enum { serve, bench };

/// Single-owner flag parser shared by `qsrv` (serve) and `qsrv bench`. `OPTIONS` says which flags of
/// `qsrv` the bench takes; it also takes `BENCH_ONLY_FLAGS`, and requires none of them.
fn parseServeOrBench(args: []const []const u8, mode: ServeParseMode) ParseError!BenchArgs {
    var out: BenchArgs = .{};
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
    var seen_req_mem_mb = false;
    var seen_req_mem_total_mb = false;
    var seen_template = false;
    var seen_template_variant = false;
    var seen_gen_config = false;
    var seen_api_key = false;
    var seen_api_key_file = false;
    var seen_prompt_logits_dump = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            out.serve.help = true;
            out.help = true;
            return out;
        }
        if (!std.mem.startsWith(u8, arg, "--")) {
            // One word names an installed engine. A library file needs `--engine`.
            if (mode != .serve or seen_engine or !qpl.isSafeName(arg) or recipes.isDirectLibraryPath(arg)) return error.UnexpectedPositional;
            seen_engine = true;
            out.serve.engine = arg;
            out.serve.engine_set = true;
            continue;
        }
        const takes_flag = switch (mode) {
            .serve => takesOption(.serve, arg),
            .bench => takesOption(.bench, arg) or for (BENCH_ONLY_FLAGS) |f| {
                if (std.mem.eql(u8, arg, f)) break true;
            } else false,
        };
        if (!takes_flag) return error.UnknownFlag;
        if (std.mem.eql(u8, arg, "--use-generation-config")) {
            if (seen_gen_config) return error.DuplicateFlag;
            seen_gen_config = true;
            out.serve.use_generation_config = true;
            continue;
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
            out.serve.model_set = true;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--prompts")) {
            if (out.prompts_dir != null) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            out.prompts_dir = next_val;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--json")) {
            if (out.json_path != null) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            out.json_path = next_val;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--sampling")) {
            if (out.sampling != null) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            out.sampling = next_val;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--settings")) {
            if (out.settings != null) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            out.settings = next_val;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--runs")) {
            if (out.runs_dir != null) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            out.runs_dir = next_val;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--guard-gib")) {
            if (out.guard_gib != null) return error.DuplicateFlag;
            const g = std.fmt.parseInt(u64, next_val, 10) catch return error.InvalidValue;
            if (g == 0) return error.InvalidValue;
            out.guard_gib = g;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--valid-require")) {
            if (out.valid_require != null) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            out.valid_require = next_val;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--valid-forbid")) {
            if (out.valid_forbid != null) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            out.valid_forbid = next_val;
        } else if (mode == .bench and std.mem.eql(u8, arg, "--drafter")) {
            if (out.drafter != null) return error.DuplicateFlag;
            out.drafter = std.meta.stringToEnum(bench_run.Drafter, next_val) orelse return error.InvalidValue;
        } else if (std.mem.eql(u8, arg, "--engine")) {
            if (seen_engine) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_engine = true;
            out.serve.engine = next_val;
            out.serve.engine_set = true;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--host")) {
            if (seen_host) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_host = true;
            out.serve.host = next_val;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--port")) {
            if (seen_port) return error.DuplicateFlag;
            seen_port = true;
            out.serve.port = std.fmt.parseInt(u16, next_val, 10) catch return error.InvalidValue;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--served-model-name")) {
            // `qsrv bench` serves under bench_stream.SERVED_MODEL, as the harness does; it takes no name of its own.
            if (seen_name) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_name = true;
            out.serve.served_model_name = next_val;
        } else if (std.mem.eql(u8, arg, "--context")) {
            if (seen_context) return error.DuplicateFlag;
            seen_context = true;
            const n = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.ZeroContext;
            out.serve.context = n;
            out.serve.context_set = true;
        } else if (std.mem.eql(u8, arg, "--max-concurrent")) {
            if (seen_max_conc) return error.DuplicateFlag;
            seen_max_conc = true;
            out.serve.max_concurrent = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
            out.serve.max_concurrent_set = true;
        } else if (std.mem.eql(u8, arg, "--memory-budget-mb")) {
            if (seen_mem_mb) return error.DuplicateFlag;
            seen_mem_mb = true;
            const n = std.fmt.parseInt(u64, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.ZeroMemoryBudget;
            out.serve.memory_budget_mb = n;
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
        } else if (mode == .serve and std.mem.eql(u8, arg, "--max-connections")) {
            if (seen_max_conn) return error.DuplicateFlag;
            seen_max_conn = true;
            const n = std.fmt.parseInt(u32, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.InvalidValue;
            out.serve.max_connections = n;
            out.serve.max_connections_set = true;
        } else if (std.mem.eql(u8, arg, "--max-body-bytes")) {
            if (seen_max_body) return error.DuplicateFlag;
            seen_max_body = true;
            const n = std.fmt.parseInt(usize, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.InvalidValue;
            out.serve.max_body_bytes = n;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--request-memory-mb")) {
            if (seen_req_mem_mb) return error.DuplicateFlag;
            seen_req_mem_mb = true;
            const n = std.fmt.parseInt(u64, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.InvalidValue;
            out.serve.request_memory_mb = n;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--request-memory-total-mb")) {
            if (seen_req_mem_total_mb) return error.DuplicateFlag;
            seen_req_mem_total_mb = true;
            const n = std.fmt.parseInt(u64, next_val, 10) catch return error.InvalidValue;
            if (n == 0) return error.InvalidValue;
            out.serve.request_memory_total_mb = n;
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
        } else if (mode == .serve and std.mem.eql(u8, arg, "--api-key")) {
            if (seen_api_key) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_api_key = true;
            out.serve.api_key = next_val;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--api-key-file")) {
            if (seen_api_key_file) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_api_key_file = true;
            out.serve.api_key_file = next_val;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--allow-origin")) {
            try browser_guard.validateFlagValue(next_val);
            if (out.serve.allow_origins_len >= out.serve.allow_origins_buf.len) return error.InvalidValue;
            out.serve.allow_origins_buf[out.serve.allow_origins_len] = next_val;
            out.serve.allow_origins_len += 1;
        } else if (mode == .serve and std.mem.eql(u8, arg, "--prompt-logits-dump")) {
            if (seen_prompt_logits_dump) return error.DuplicateFlag;
            if (next_val.len == 0) return error.InvalidValue;
            seen_prompt_logits_dump = true;
            out.serve.prompt_logits_dump = next_val;
        } else {
            return error.UnknownFlag;
        }
    }

    if (seen_template and seen_template_variant) return error.ConflictingFlags;
    if (seen_api_key and seen_api_key_file) return error.ApiKeyAndApiKeyFile;
    if (out.serve.request_memory_mb) |per| {
        if (out.serve.request_memory_total_mb) |tot| {
            if (tot < per) return error.InvalidValue;
        }
    }
    return out;
}
