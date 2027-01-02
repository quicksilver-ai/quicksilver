// SPDX-License-Identifier: Apache-2.0
//! Single-owner runtime environment reader and comptime lookup table (`qsenv`).
//!
//! Pure std + libc; zero dependencies on other Quicksilver packages.
//! Architecture (#494):
//! - ONE reader (`Config.initFromEnv` / `initForImageFromEnv` / `initForImageFromMap`),
//!   called once per OS image into an immutable `Config`.
//! - ONE comptime lookup table (`TABLE`) keyed by `VarId`: name, image ownership, kind/grammar,
//!   default, consumer, and doc line. Defaults live ONLY in `TABLE`, never at call sites.
//! - Empty value (`""`) is treated as unset (`${X:-}` shell convention).
//! - Fail-closed parsing: unrecognized non-empty values return `Error.InvalidEnvValue`
//!   and populate `ParseDiagnostic` with the offending variable name, raw value, and expected grammar.
//! - Zero heap allocations and zero mutable globals; tests construct overrides via `Config.withOverride`.

const std = @import("std");

pub const Error = error{
    InvalidEnvValue,
};

/// Shipped OS image / binary that owns reading a subset of `TABLE`.
pub const Image = enum {
    libquicksilver,
    quickdevice,
    qpk,
    qsrv,
    python_binding,
};

pub const ImageMask = struct {
    libquicksilver: bool = false,
    quickdevice: bool = false,
    qpk: bool = false,
    qsrv: bool = false,
    python_binding: bool = false,

    pub fn contains(self: ImageMask, img: Image) bool {
        return switch (img) {
            .libquicksilver => self.libquicksilver,
            .quickdevice => self.quickdevice,
            .qpk => self.qpk,
            .qsrv => self.qsrv,
            .python_binding => self.python_binding,
        };
    }
};

/// Single-owner reduction-order enum for `QUICKSILVER_MATH_ORDER`.
pub const MathOrder = enum(u8) {
    fast_lossless = 0,
    mlx = 1,

    pub fn name(self: MathOrder) []const u8 {
        return switch (self) {
            .fast_lossless => "fast_lossless",
            .mlx => "mlx",
        };
    }
};

pub const VarKind = enum {
    /// Strict boolean toggle: unset or "" -> default, "0" -> false, "1" -> true.
    bool_01,
    /// Decimal unsigned integer strictly inside `[min_uint, max_uint]` (no trim, no clamp).
    uint,
    /// Exact lowercase enum value (`MathOrder`: `"fast_lossless"` | `"mlx"`).
    math_order,
    /// Any non-empty string (paths, path lists, tokens, or formulas). Empty `""` -> default.
    path,
};

/// Ownership direction of an environment variable in `TABLE`.
pub const Direction = enum {
    read,
    @"export",
    read_export,

    pub fn isReadable(self: Direction) bool {
        return self == .read or self == .read_export;
    }

    pub fn isExported(self: Direction) bool {
        return self == .@"export" or self == .read_export;
    }

    pub fn label(self: Direction) []const u8 {
        return switch (self) {
            .read => "read",
            .@"export" => "export",
            .read_export => "read+export",
        };
    }
};

pub const VarId = enum(usize) {
    // ── libquicksilver ───────────────────────────────────────────────────────
    math_order = 0,
    warm_pool_mb = 1,
    backend_path = 2,
    cuda_rms_threads = 3,
    trace_cuda = 4,
    strict_cow = 5,

    // ── libquickdevice / quickdevice CLI / qpk CLI ───────────────────────────
    home = 6,
    quickdevice_file = 7,
    qpk_device = 8,
    endpoint = 9,
    quickpack_home = 10,
    hf_token = 11,
    path = 12,

    // ── Host Python binding (documented in TABLE; read by host binding only) ─
    quicksilver_lib = 13,

    // ── Export-only child process outputs (qpk run) ──────────────────────────
    qpk_device_id = 14,
    qpk_endpoint = 15,
    quickpack_root = 16,
    qpk_runtime_lib = 17,
    qpk_output_keys = 18,

    // ── qsrv CLI ─────────────────────────────────────────────────────────────
    qsrv_recipe = 19,

    // ── Ephemeral child-env target OS/arch carry-through (qpk run) ───────────
    qpk_target_os = 20,
    qpk_target_arch = 21,

    // ── qsrv CLI memory budget (#1028) ───────────────────────────────────────
    qsrv_memory_budget_mb = 22,

    // ── libquicksilver MLX compatibility toggles (#1369) ─────────────────────
    mlx_enable_tf32 = 23,
    mlx_disable_compile = 24,

    // ── libquicksilver Metal background pre-warm opt-out (#1477) ─────────────
    no_prewarm = 25,

    // ── libquicksilver KV cache buffers (#1514) ──────────────────────────────
    kv_trace = 26,
    kv_exact = 27,

    // ── libquicksilver capacity wait spin (#1452) ────────────────────────────
    capacity_spin_us = 28,

    // ── libquicksilver opt-in int8 quantized_matmul (#1501) ──────────────────
    mlx_enable_int8_qmm = 29,

    // ── qpk user command bin directory & PATH setup (#1550) ──────────────────
    qpk_install_dir = 30,
    qpk_no_modify_path = 31,
    shell = 32,
    zdotdir = 33,
    xdg_config_home = 34,

    // ── qpk GitHub Releases API base URL & tokens (#1549) ────────────────────
    qpk_github_api_url = 35,
    gh_token = 36,
    github_token = 37,

    // ── libquicksilver AMD RDNA direct KFD PM4 vs ROCr HSA AQL transport ────
    rdna_backend = 38,
    rocr_visible_devices = 39,

    // ── qpk package registry (#1997) ─────────────────────────────────────────
    qpk_registry_url = 40,

    // ── Vendor GPU visibility selection (#2439) ──────────────────────────────
    hip_visible_devices = 41,
    cuda_visible_devices = 42,
    cuda_device_order = 43,
};

pub const VarSpec = struct {
    id: VarId,
    name: [:0]const u8,
    kind: VarKind,
    direction: Direction = .read,
    os_standard: bool = false,
    /// When `true` (only valid for `.path` rows), a set-but-empty value (`""`) is preserved
    /// as `""` instead of collapsing to the unset default (`null`). Used for vendor GPU
    /// visibility variables whose runtimes treat `""` as "no GPUs" rather than "unset".
    preserve_empty: bool = false,
    images: ImageMask,
    default_bool: bool = false,
    default_uint: u64 = 0,
    min_uint: u64 = 0,
    max_uint: u64 = std.math.maxInt(u64),
    step_uint: u64 = 1,
    default_math_order: MathOrder = .fast_lossless,
    default_path: ?[]const u8 = null,
    grammar_hint: []const u8 = "",
    consumer: []const u8,
    doc: []const u8,
};

/// Diagnostic populated when `Config.init*` fails closed.
pub const ParseDiagnostic = struct {
    var_name: []const u8 = "",
    raw_value: []const u8 = "",
    expected: []const u8 = "",
};

/// Maximum valid MiB value for `QUICKSILVER_WARM_POOL_MB` (`u32` MiB; `max_uint * 1 MiB` fits in `u64`/`usize` on 64-bit).
pub const MAX_WARM_POOL_MB: u64 = std.math.maxInt(u32);

/// Single source of truth for all `qsenv`-owned environment variables (read and exported).
pub const TABLE = [_]VarSpec{
    .{
        .id = .math_order,
        .name = "QUICKSILVER_MATH_ORDER",
        .kind = .math_order,
        .images = .{ .libquicksilver = true },
        .default_math_order = .fast_lossless,
        .grammar_hint = "`fast_lossless` \\| `mlx`",
        .consumer = "packages/quicksilver-core/types.zig (defaultOrder)",
        .doc = "Default floating-point reduction order of the native API (`qs_*`, `llm.Step`). The `mlx_*` ABI ignores it and always runs the `mlx` math order.",
    },
    .{
        .id = .warm_pool_mb,
        .name = "QUICKSILVER_WARM_POOL_MB",
        .kind = .uint,
        .images = .{ .libquicksilver = true },
        .default_uint = 64,
        .min_uint = 0,
        .max_uint = MAX_WARM_POOL_MB,
        .consumer = "packages/quickmlx/src/mlx.zig (Runtime.initInPlace, warmBufferPool)",
        .doc = "Warmbuffer pool pre-allocation budget in MiB at MLX runtime startup; `0` disables it.",
    },
    .{
        .id = .backend_path,
        .name = "QUICKSILVER_BACKEND_PATH",
        .kind = .path,
        .direction = .read_export,
        .images = .{ .libquicksilver = true, .qpk = true },
        .default_path = null,
        .grammar_hint = "colon-separated path list",
        .consumer = "packages/quicksilver-core/backend/registry.zig (backendSearchPath) + qpk run",
        .doc = "Additional colon-separated directories scanned before `.quickpack/backends` for backend plugins (unset adds none).",
    },
    .{
        .id = .cuda_rms_threads,
        .name = "QPK_SETTING_CUDA_RMS_THREADS",
        .kind = .path,
        .images = .{ .libquicksilver = true },
        .min_uint = 32,
        .max_uint = 256,
        .step_uint = 32,
        .default_path = "max:256",
        .grammar_hint = "<limit>:<threads>,...,max:<threads>",
        .consumer = "packages/quicksilver-core/config.zig + packages/quickgroup-ops-host/src/ops.zig (rmsNorm)",
        .doc = "RTX 3090 CUDA RMSNorm thread-count formula (1 to 32 rules; other GPUs use 256), validated once on the first library configuration load.",
    },
    .{
        .id = .trace_cuda,
        .name = "QS_TRACE_CUDA",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = false,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quickgroup-ops-host/src/ops.zig (rmsNorm CUDA trace)",
        .doc = "Log CUDA RMSNorm kernel width and thread selection once enabled.",
    },
    .{
        .id = .strict_cow,
        .name = "QUICKSILVER_STRICT_COW",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = false,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quicksilver-core/config.zig (quickmlx custom-kernel write guards)",
        .doc = "Fail closed with SharedBufferAlias when an explicit write_in_mask custom-kernel input is aliased by another live CPU owner.",
    },
    .{
        .id = .home,
        .name = "HOME",
        .kind = .path,
        .os_standard = true,
        .images = .{ .libquicksilver = true, .quickdevice = true, .qpk = true, .qsrv = true, .python_binding = true },
        .default_path = null,
        .grammar_hint = "non-empty path",
        .consumer = "packages/quicksilver-core/device_facts.zig + quickdevice (c_abi/CLI) + qpk/qsrv CLIs + bindings/python",
        .doc = "User home directory for `~/.quickdevice/device.yaml`, `~/.quickpack`, and `~/.agents/skills/quickpack`. The Python binding (`bindings/python`) also reads `HOME` directly for `~/.quickpack/current`.",
    },
    .{
        .id = .quickdevice_file,
        .name = "QUICKDEVICE_FILE",
        .kind = .path,
        .images = .{ .libquicksilver = true, .quickdevice = true, .qsrv = true },
        .default_path = null,
        .grammar_hint = "non-empty path",
        .consumer = "packages/quicksilver-core/device_facts.zig + quickdevice (c_abi + CLI) + qsrv CLI",
        .doc = "Optional declared YAML device overlay file loaded by `quickdevice`, `qsrv`, and `libquicksilver` after `./quickdevice.yaml`.",
    },
    .{
        .id = .qpk_device,
        .name = "QPK_DEVICE",
        .kind = .path,
        .direction = .read_export,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "device id or YAML path (ends in `.yaml`/`.yml` or contains `/`)",
        .consumer = "packages/quickpack/src/main.zig + declaration.zig",
        .doc = "Default target device identifier or device profile YAML path for `qpk`.",
    },
    .{
        .id = .endpoint,
        .name = "QUICKSILVER_ENDPOINT",
        .kind = .path,
        .direction = .read_export,
        .images = .{ .libquicksilver = true, .quickdevice = true, .qpk = true, .qsrv = true },
        .default_path = null,
        .grammar_hint = "endpoint name",
        .consumer = "packages/quicksilver-core/backend/backend.zig, packages/quickdevice/src/main.zig, packages/quickpack/src/declaration.zig, packages/quickserve/src/main.zig",
        .doc = "Default backend endpoint for `libquicksilver`, `quickdevice`, `qpk`, and `qsrv`. Accepted values: `metal`, `cuda`, `rdna4`, `hip`, `cpu`. Device profile endpoint names such as `metal4` are not accepted. `qpk` trims and lowercases the name; an unsafe name fails with `InvalidEndpoint`.",
    },
    .{
        .id = .quickpack_home,
        .name = "QUICKPACK_HOME",
        .kind = .path,
        .direction = .read_export,
        .images = .{ .qpk = true, .qsrv = true, .python_binding = true },
        .default_path = null,
        .grammar_hint = "non-empty path",
        .consumer = "packages/quickpack/src/home_env.zig + declaration.zig + packages/quickserve/src/main.zig + bindings/python",
        .doc = "Override the `qpk` home directory (shared store, global installs, and build permits); unset or empty resolves to `$HOME/.quickpack`. Read by `qpk`, `qsrv` (user-global fallback outside a local project), and the Python binding (`bindings/python`).",
    },
    .{
        .id = .hf_token,
        .name = "HF_TOKEN",
        .kind = .path,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "non-empty token",
        .consumer = "packages/quickpack/src/main.zig (HF curl stdin)",
        .doc = "Hugging Face bearer token passed to curl strictly via `-K -` stdin (never argv or child env).",
    },
    .{
        .id = .path,
        .name = "PATH",
        .kind = .path,
        .os_standard = true,
        .images = .{ .qpk = true },
        .default_path = "/usr/bin:/bin",
        .grammar_hint = "colon-separated path list",
        .consumer = "packages/quickpack/src/tools.zig + approval.zig",
        .doc = "Host executable search path for `qpk` child tools and build-permit digesting.",
    },
    .{
        .id = .quicksilver_lib,
        .name = "QUICKSILVER_LIB",
        .kind = .path,
        .images = .{ .python_binding = true, .qpk = true },
        .default_path = null,
        .grammar_hint = "non-empty path",
        .consumer = "packages/quickpack/src/declaration.zig + bindings/python",
        .doc = "Explicit path to `libquicksilver.{dylib,so}` or `quicksilver.dll` (explicit user override for the Python/Swift bindings; below `QPK_RUNTIME_LIB` there).",
    },
    .{
        .id = .qpk_device_id,
        .name = "QPK_DEVICE_ID",
        .kind = .path,
        .direction = .@"export",
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "resolved device id",
        .consumer = "child processes of qpk run",
        .doc = "Resolved canonical target device identifier exported to child processes by `qpk run`.",
    },
    .{
        .id = .qpk_endpoint,
        .name = "QPK_ENDPOINT",
        .kind = .path,
        .direction = .@"export",
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "resolved endpoint name",
        .consumer = "child processes of qpk run",
        .doc = "Active backend endpoint exported to child processes by `qpk run`.",
    },
    .{
        .id = .quickpack_root,
        .name = "QUICKPACK_ROOT",
        .kind = .path,
        .direction = .@"export",
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "project `.quickpack` directory path",
        .consumer = "child processes of qpk run",
        .doc = "Project `.quickpack` store directory exported to child processes by `qpk run`.",
    },
    .{
        .id = .qpk_runtime_lib,
        .name = "QPK_RUNTIME_LIB",
        .kind = .path,
        .direction = .@"export",
        .images = .{ .qpk = true, .python_binding = true },
        .default_path = null,
        .grammar_hint = "resolved libquicksilver path",
        .consumer = "packages/quickpack/src/runner.zig (stripped/reserved) + bindings/python",
        .doc = "Explicit `libquicksilver.{dylib,so}` or `quicksilver.dll` path override (highest priority in `bindings/python`; reserved and stripped by `qpk run` so package adapters cannot override it).",
    },
    .{
        .id = .qpk_output_keys,
        .name = "QPK_OUTPUT_KEYS",
        .kind = .path,
        .direction = .@"export",
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "colon-separated env key list",
        .consumer = "child processes of qpk run",
        .doc = "Colon-separated list of non-target runner output keys scrubbed on nested `qpk run` invocations. Commas are also accepted on read.",
    },
    .{
        .id = .qsrv_recipe,
        .name = "QSRV_RECIPE",
        .kind = .path,
        .images = .{ .qsrv = true },
        .default_path = null,
        .grammar_hint = "recipe name",
        .consumer = "packages/quickserve/src/main.zig",
        .doc = "Forced recipe name for `qsrv` (same semantics as `--recipe`; CLI flag takes precedence).",
    },
    .{
        .id = .qpk_target_os,
        .name = "QPK_TARGET_OS",
        .kind = .path,
        .direction = .read_export,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "target OS (`linux`, `macos`, `windows`)",
        .consumer = "packages/quickpack/src/target_context.zig + declaration.zig",
        .doc = "Target OS carried in the child environment by `qpk run` for a declared device so nested `qpk` calls keep the same target without re-prompting.",
    },
    .{
        .id = .qpk_target_arch,
        .name = "QPK_TARGET_ARCH",
        .kind = .path,
        .direction = .read_export,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "target CPU architecture (`x86_64`, `arm64`)",
        .consumer = "packages/quickpack/src/target_context.zig + declaration.zig",
        .doc = "Target CPU architecture carried in the child environment by `qpk run` for a declared device so nested `qpk` calls keep the same target without re-prompting.",
    },
    .{
        .id = .qsrv_memory_budget_mb,
        .name = "QSRV_MEMORY_BUDGET_MB",
        .kind = .uint,
        .images = .{ .qsrv = true },
        .default_uint = 0,
        .min_uint = 0,
        .max_uint = MAX_WARM_POOL_MB,
        .grammar_hint = "u32 MiB (`0`..=`4294967295`)",
        .consumer = "packages/quickserve/src/main.zig",
        .doc = "Memory budget in MiB for `qsrv` (precedence: `--memory-budget-mb` > `QSRV_MEMORY_BUDGET_MB` > `serve.memory_budget_mb` > device `alloc_ceiling`; `0` = unset; narrow-only against device `alloc_ceiling`).",
    },
    .{
        .id = .mlx_enable_tf32,
        .name = "MLX_ENABLE_TF32",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = true,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quickmlx/src/mlx.zig (effectiveEnableTf32)",
        .doc = "Allow TF32 (NAX) execution for float32 ops in the `mlx_*` ABI (`1` = enabled, `0` = full IEEE-754 float32). Runtime `qs_mlx_set_enable_tf32` overrides take precedence.",
    },
    .{
        .id = .mlx_disable_compile,
        .name = "MLX_DISABLE_COMPILE",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = false,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quickmlx/src/mlx.zig (mlxCompileEnabled)",
        .doc = "Disable `mlx_compile` graph capture and fusion in the `mlx_*` ABI (`1` = disabled, `0` = enabled). Runtime `mlx_enable_compile` / `mlx_disable_compile` calls take precedence.",
    },
    .{
        .id = .no_prewarm,
        .name = "QS_NO_PREWARM",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = false,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quickmlx/src/prewarm.zig (background Metal library and hot-PSO pre-warm)",
        .doc = "Disable background pre-warming of precompiled Metal libraries and hot LLM pipelines on first MLX GPU runtime init (`1` = disabled, `0` = enabled).",
    },
    .{
        .id = .kv_trace,
        .name = "QUICKSILVER_KV_TRACE",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = false,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quickmlx/src/kv_alloc.zig (note, traceReader)",
        .doc = "Write one line to stderr for each buffer the mlx_* layer takes for a KV cache (the rule that found it, its shape, the bytes the pool would have taken), and for each large pool buffer made from a KV cache.",
    },
    .{
        .id = .kv_exact,
        .name = "QUICKSILVER_KV_EXACT",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = true,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quickmlx/src/mlx.zig (acquireKvOutput)",
        .doc = "Give the KV caches that the mlx_* layer detects page-exact buffers (`1`), or keep them in the buffer pool (`0`).",
    },
    .{
        .id = .capacity_spin_us,
        .name = "QUICKSILVER_CAPACITY_SPIN_US",
        .kind = .uint,
        .images = .{ .libquicksilver = true },
        .default_uint = 2000,
        .min_uint = 0,
        .max_uint = 10_000,
        .grammar_hint = "microseconds (`0`..=`10000`)",
        .consumer = "packages/quickmlx/src/mlx.zig (Runtime.initInPlace -> HoldContext.setCapacitySpinNs)",
        .doc = "For `mlx_*` contexts only: how long `HoldContext.waitForCapacity` spins on macOS before it sleeps (`0` = no spin; release builds then wait on the condition variable). Other contexts never spin. Added for #1452, to keep the Apple GPU clock and power controller (CLPC) from lowering the GPU clock between decode command buffers.",
    },
    .{
        .id = .mlx_enable_int8_qmm,
        .name = "MLX_ENABLE_INT8_QMM",
        .kind = .bool_01,
        .images = .{ .libquicksilver = true },
        .default_bool = false,
        .grammar_hint = "`0` \\| `1`",
        .consumer = "packages/quickmlx/src/mlx.zig (effectiveEnableInt8Qmm)",
        .doc = "Enable opt-in int8-activation NAX affine `quantized_matmul` (`qmm_int_nax`, matching Stock MLX `MLX_ENABLE_INT8_QMM`; `1` = enabled, `0` = disabled, default `0`). Runtime `qs_mlx_set_enable_int8_qmm` overrides take precedence (#1501).",
    },
    .{
        .id = .qpk_install_dir,
        .name = "QPK_INSTALL_DIR",
        .kind = .path,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "non-empty path",
        .consumer = "packages/quickpack/src/home_env.zig + bin_links.zig",
        .doc = "Override the user command bin directory where `qpk` links package `bin:` commands and checks for dual installs; unset or empty resolves to `$HOME/.local/bin` (shared with `scripts/install-qpk.sh`).",
    },
    .{
        .id = .qpk_no_modify_path,
        .name = "QPK_NO_MODIFY_PATH",
        .kind = .path,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "non-empty flag (any value other than `0`, `false`, `no` disables shell profile edits)",
        .consumer = "packages/quickpack/src/bin_links.zig + scripts/install-qpk.sh",
        .doc = "Opt out of automatic shell profile PATH updates when `qpk` or `install-qpk.sh` installs commands into `~/.local/bin` (#1550).",
    },
    .{
        .id = .shell,
        .name = "SHELL",
        .kind = .path,
        .os_standard = true,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "non-empty path",
        .consumer = "packages/quickpack/src/bin_links.zig",
        .doc = "User login shell path used by `qpk` when selecting which shell start file to update for `~/.local/bin` (#1550).",
    },
    .{
        .id = .zdotdir,
        .name = "ZDOTDIR",
        .kind = .path,
        .os_standard = true,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "absolute path (if relative, qpk skips the start-file edit and prints a note)",
        .consumer = "packages/quickpack/src/bin_links.zig",
        .doc = "Optional zsh startup directory (`$ZDOTDIR/.zshenv`) honored by `qpk` when adding `~/.local/bin` to PATH.",
    },
    .{
        .id = .xdg_config_home,
        .name = "XDG_CONFIG_HOME",
        .kind = .path,
        .os_standard = true,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "absolute path (if relative: config/trust dir falls back to `$HOME/.config/qpk`; fish start-file edit is skipped with a note)",
        .consumer = "packages/quickpack/src/bin_links.zig + home_env.zig",
        .doc = "Optional XDG config directory honored by `qpk` for `$XDG_CONFIG_HOME/qpk/{config.yaml,allowed_signers,logins}` (falls back to `$HOME/.config/qpk` when unset or relative) and `$XDG_CONFIG_HOME/fish/conf.d/qpk.fish` (skipped with a note when relative).",
    },
    .{
        .id = .qpk_github_api_url,
        .name = "QPK_GITHUB_API_URL",
        .kind = .path,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "https:// or loopback http:// URL, or `off`",
        .consumer = "packages/quickpack/src/fetcher.zig + publish_release.zig",
        .doc = "Override the GitHub Releases API base URL for `qpk` release resolution and stand-in testing; `off` disables release pins and the release-first tag filter (plain git tags for unknown publishers; a known publisher then needs a full commit); unset defaults to `https://api.github.com` (#1549).",
    },
    .{
        .id = .gh_token,
        .name = "GH_TOKEN",
        .kind = .path,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "non-empty token",
        .consumer = "packages/quickpack/src/main.zig + tools.zig (GitHub curl stdin & gh child)",
        .doc = "GitHub bearer token passed to curl strictly via `-K -` stdin (never argv or child env) for requests to the configured GitHub API base (`QPK_GITHUB_API_URL`, default `https://api.github.com`) and `github.com` release downloads, and forwarded to `gh` during `qpk publish --apply`; takes precedence over `GITHUB_TOKEN` (empty value falls back to `GITHUB_TOKEN`) (#1549).",
    },
    .{
        .id = .github_token,
        .name = "GITHUB_TOKEN",
        .kind = .path,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "non-empty token",
        .consumer = "packages/quickpack/src/main.zig + tools.zig (GitHub curl stdin & gh child)",
        .doc = "Fallback GitHub bearer token used when `GH_TOKEN` is unset or empty; passed to curl strictly via `-K -` stdin (never argv or child env) for requests to the configured GitHub API base (`QPK_GITHUB_API_URL`, default `https://api.github.com`) and `github.com` release downloads, and forwarded to `gh` during `qpk publish --apply` (#1549).",
    },
    .{
        .id = .rdna_backend,
        .name = "QUICKSILVER_RDNA_BACKEND",
        .kind = .path,
        .images = .{ .libquicksilver = true },
        .default_path = null,
        .grammar_hint = "`auto` \\| `pm4` \\| `aql`",
        .consumer = "packages/quicksilver-core/device.zig (backendConfigForKind -> BackendConfig.flags)",
        .doc = "Select AMD RDNA submission transport on Linux: `auto` (default: direct `/dev/kfd` PM4 on `gfx1151` and `gfx1201`, falling back to ROCr HSA AQL on pre-`ACQUIRE_VM` rejection such as unsupported GPU, missing Large-BAR, non-numeric `ROCR_VISIBLE_DEVICES`, or inaccessible `/dev/kfd`; post-`ACQUIRE_VM` init failures fail closed and require `QUICKSILVER_RDNA_BACKEND=aql`), `pm4` (require direct `/dev/kfd` PM4, fail closed if unavailable), or `aql` (force ROCr HSA AQL).",
    },
    .{
        .id = .rocr_visible_devices,
        .name = "ROCR_VISIBLE_DEVICES",
        .kind = .path,
        .preserve_empty = true,
        .images = .{ .libquicksilver = true, .quickdevice = true, .qsrv = true },
        .default_path = null,
        .grammar_hint = "comma-separated non-negative GPU ordinal list (e.g. 0 or 1)",
        .consumer = "packages/quickdevice/src/probe.zig + packages/quicksilver-core/device.zig (visible-device filter & BackendConfig.flags)",
        .doc = "Select visible AMD ROCm GPU ordinal(s) in ascending KFD node order for `quickdevice`, `qsrv`, and direct `/dev/kfd` PM4 (mirrors ROCr HSA `ROCR_VISIBLE_DEVICES`, #2439).",
    },
    .{
        .id = .qpk_registry_url,
        .name = "QPK_REGISTRY_URL",
        .kind = .path,
        .images = .{ .qpk = true },
        .default_path = null,
        .grammar_hint = "https:// or http://127.0.0.1 URL with only a host and a port",
        .consumer = "packages/quickpack/src/registry.zig",
        .doc = "Address of the package registry that `qpk` asks; unset defaults to `https://qsrv.ai` (#1997).",
    },
    .{
        .id = .hip_visible_devices,
        .name = "HIP_VISIBLE_DEVICES",
        .kind = .path,
        .preserve_empty = true,
        .images = .{ .libquicksilver = true, .quickdevice = true, .qsrv = true },
        .default_path = null,
        .grammar_hint = "comma-separated non-negative GPU ordinal list (e.g. 0 or 1)",
        .consumer = "packages/quickdevice/src/probe.zig + packages/quicksilver-core/device.zig (visible-device filter & BackendConfig.flags)",
        .doc = "Select visible AMD HIP GPU ordinal(s) within the `ROCR_VISIBLE_DEVICES`-filtered AMD GPU list for `quickdevice`, `qsrv`, and RDNA4 PM4/AQL (#2439).",
    },
    .{
        .id = .cuda_visible_devices,
        .name = "CUDA_VISIBLE_DEVICES",
        .kind = .path,
        .preserve_empty = true,
        .images = .{ .libquicksilver = true, .quickdevice = true, .qsrv = true },
        .default_path = null,
        .grammar_hint = "comma-separated non-negative GPU ordinal list (e.g. 0 or 1)",
        .consumer = "packages/quickdevice/src/probe.zig (visible-device filter)",
        .doc = "Select visible NVIDIA CUDA GPU ordinal(s) for `quickdevice`, `qsrv`, and `device_facts`; on hosts with different NVIDIA GPUs, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` as well (#2439).",
    },
    .{
        .id = .cuda_device_order,
        .name = "CUDA_DEVICE_ORDER",
        .kind = .path,
        .images = .{ .libquicksilver = true, .quickdevice = true, .qsrv = true },
        .default_path = null,
        .grammar_hint = "`PCI_BUS_ID` \\| `FASTEST_FIRST`",
        .consumer = "packages/quickdevice/src/probe.zig (visible-device filter)",
        .doc = "NVIDIA CUDA GPU ordering policy; required to be `PCI_BUS_ID` when using `CUDA_VISIBLE_DEVICES` on a host with different NVIDIA GPU models so `quickdevice`/`qsrv` and `libcuda` agree on numeric indices (#2439).",
    },
};

comptime {
    @setEvalBranchQuota(10_000);
    const field_count = @typeInfo(VarId).@"enum".field_names.len;
    if (TABLE.len != field_count) {
        @compileError("qsenv.TABLE length must match VarId enum field count");
    }
    @setEvalBranchQuota(4000);
    for (TABLE, 0..) |row, i| {
        if (@backingInt(row.id) != i) {
            @compileError("qsenv.TABLE rows must be ordered by @intFromEnum(VarId)");
        }
        if (row.consumer.len == 0) {
            @compileError("qsenv.TABLE rows must declare a non-empty consumer");
        }
        if (row.preserve_empty and row.kind != .path) {
            @compileError("qsenv.TABLE preserve_empty is only valid for .path rows");
        }
        if (row.doc.len == 0) {
            @compileError("qsenv.TABLE rows must declare a non-empty doc description");
        }
        if (!row.images.libquicksilver and !row.images.quickdevice and !row.images.qpk and !row.images.qsrv and !row.images.python_binding) {
            @compileError("qsenv.TABLE rows must name at least one owning image");
        }
        if (row.step_uint == 0) {
            @compileError("qsenv.TABLE step_uint must be >= 1");
        }
        if (row.min_uint > row.max_uint) {
            @compileError("qsenv.TABLE min_uint must be <= max_uint");
        }
        if (row.step_uint > 1 and (row.min_uint % row.step_uint != 0 or row.max_uint % row.step_uint != 0)) {
            @compileError("qsenv.TABLE min_uint and max_uint must be multiples of step_uint");
        }
        if (row.kind == .uint and (row.default_uint < row.min_uint or row.default_uint > row.max_uint)) {
            @compileError("qsenv.TABLE uint default must lie within [min_uint, max_uint]");
        }
        for (TABLE[0..i]) |prev| {
            if (std.mem.eql(u8, row.name, prev.name)) {
                @compileError("duplicate variable name in qsenv.TABLE");
            }
        }
    }
}

pub fn specFor(comptime id: VarId) VarSpec {
    return TABLE[@backingInt(id)];
}

/// Parsed value of `QPK_SETTING_CUDA_RMS_THREADS`. The environment parser checks it on every
/// chip/OS, so malformed formulas fail closed with
/// `Error.InvalidEnvValue` rather than silently succeeding on non-3090 GPUs.
pub const RmsFormula = struct {
    rules: [MAX_RULES]Rule = undefined,
    len: usize = 0,

    pub const MAX_RULES: usize = 32;
    const RMS_THREADS_SPEC = specFor(.cuda_rms_threads);

    pub const Rule = struct {
        limit: u32,
        threads: u32,
    };

    pub const default: RmsFormula = .{};

    /// Pure chip-independent parser for `<limit>:<threads>,...,max:<threads>`.
    /// Null or empty input yields `.default` (256 threads).
    pub fn parse(formula: ?[]const u8) error{InvalidShape}!RmsFormula {
        const raw = formula orelse return default;
        if (raw.len == 0) return default;
        var out: RmsFormula = .{};
        var parts = std.mem.splitScalar(u8, raw, ',');
        var previous: u32 = 0;
        var complete = false;
        while (parts.next()) |part| {
            if (complete) return error.InvalidShape;
            if (out.len >= MAX_RULES) return error.InvalidShape;
            const colon = std.mem.indexOfScalar(u8, part, ':') orelse return error.InvalidShape;
            complete = std.mem.eql(u8, part[0..colon], "max");
            const limit = if (complete) std.math.maxInt(u32) else std.fmt.parseInt(u32, part[0..colon], 10) catch return error.InvalidShape;
            if (limit <= previous) return error.InvalidShape;
            previous = limit;
            const count = std.fmt.parseInt(u32, part[colon + 1 ..], 10) catch return error.InvalidShape;
            if (count < RMS_THREADS_SPEC.min_uint or count > RMS_THREADS_SPEC.max_uint or count % RMS_THREADS_SPEC.step_uint != 0) return error.InvalidShape;
            out.rules[out.len] = .{ .limit = limit, .threads = count };
            out.len += 1;
        }
        if (!complete or out.len == 0) return error.InvalidShape;
        return out;
    }
};

/// Single-owner accessor for any `TABLE` environment variable name.
pub fn name(comptime id: VarId) [:0]const u8 {
    return TABLE[@backingInt(id)].name;
}

/// Comptime-generated plain expected-grammar string for diagnostics (derived from row bounds).
pub fn grammarExpected(comptime id: VarId) []const u8 {
    const row = comptime specFor(id);
    if (comptime row.step_uint > 1) {
        return std.fmt.comptimePrint("{s} (threads in {d}..={d}, multiple of {d})", .{
            row.grammar_hint,
            row.min_uint,
            row.max_uint,
            row.step_uint,
        });
    }
    return switch (row.kind) {
        .bool_01 => "\"0\" or \"1\"",
        .math_order => "\"fast_lossless\" or \"mlx\"",
        .uint => std.fmt.comptimePrint("decimal integer in {d}..={d}", .{ row.min_uint, row.max_uint }),
        .path => if (row.grammar_hint.len > 0) row.grammar_hint else "non-empty string",
    };
}

/// Comptime-generated Markdown grammar cell for `docs/ENVIRONMENT.md` (derived from row bounds).
pub fn grammarDoc(comptime id: VarId) []const u8 {
    const row = comptime specFor(id);
    if (comptime row.step_uint > 1) {
        return std.fmt.comptimePrint("`{s}` (limits increase; threads `{d}`..=`{d}`, multiple of `{d}`)", .{
            row.grammar_hint,
            row.min_uint,
            row.max_uint,
            row.step_uint,
        });
    }
    if (row.grammar_hint.len > 0) return row.grammar_hint;
    if (comptime row.kind == .uint) {
        return std.fmt.comptimePrint("u32 MiB (`{d}`..=`{d}`)", .{ row.min_uint, row.max_uint });
    }
    return switch (row.kind) {
        .bool_01 => "`0` \\| `1`",
        .uint => unreachable,
        .math_order => "`fast_lossless` \\| `mlx`",
        .path => "non-empty string",
    };
}

/// Single-owner invalid-environment diagnostic formatter shared by `Memo.fail` (C ABI:
/// `max_value_len = 96`) and CLI entry points (`max_value_len = null`, full value).
pub fn formatEnvError(writer: anytype, diag: ParseDiagnostic, max_value_len: ?usize) !void {
    const limit = max_value_len orelse diag.raw_value.len;
    const truncated = diag.raw_value.len > limit;
    const shown = diag.raw_value[0..@min(diag.raw_value.len, limit)];
    const suffix = if (truncated) "..." else "";
    const exp = if (diag.expected.len > 0) diag.expected else "valid value";
    try writer.print(
        "invalid environment variable {s}=\"{s}{s}\" (expected {s})",
        .{ diag.var_name, shown, suffix, exp },
    );
}

pub fn ValueType(comptime id: VarId) type {
    const row = comptime specFor(id);
    return switch (row.kind) {
        .bool_01 => bool,
        .uint => u64,
        .math_order => MathOrder,
        .path => if (row.default_path != null) []const u8 else ?[]const u8,
    };
}

pub fn defaultValue(comptime id: VarId) ValueType(id) {
    const row = comptime specFor(id);
    return switch (row.kind) {
        .bool_01 => row.default_bool,
        .uint => row.default_uint,
        .math_order => row.default_math_order,
        .path => if (row.default_path) |dp| dp else null,
    };
}

/// Strict fail-closed `"0"` / `"1"` parser for non-empty `.bool_01` values.
/// Rejects whitespace-padded values, `"true"`, `"ture"`, `"false"`, `"2"`, `"01"`, etc.
pub fn parseBool01(raw: []const u8) Error!bool {
    if (std.mem.eql(u8, raw, "0")) return false;
    if (std.mem.eql(u8, raw, "1")) return true;
    return Error.InvalidEnvValue;
}

/// Strict fail-closed decimal unsigned integer parser inside `[min, max]`.
/// Accepts ASCII digits `'0'..'9'` only (no whitespace, no signs, no underscores, no suffixes, no clamp).
pub fn parseUintRange(raw: []const u8, min: u64, max: u64) Error!u64 {
    if (raw.len == 0) return Error.InvalidEnvValue;
    for (raw) |c| {
        if (c < '0' or c > '9') return Error.InvalidEnvValue;
    }
    const val = std.fmt.parseInt(u64, raw, 10) catch return Error.InvalidEnvValue;
    if (val < min or val > max) return Error.InvalidEnvValue;
    return val;
}

/// Strict fail-closed lowercase parser for `QUICKSILVER_MATH_ORDER`.
/// Accepts exact `"fast_lossless"` or `"mlx"` only (no `"fast"` alias, no case folding, no trim).
pub fn parseMathOrder(raw: []const u8) Error!MathOrder {
    if (std.mem.eql(u8, raw, "fast_lossless")) return .fast_lossless;
    if (std.mem.eql(u8, raw, "mlx")) return .mlx;
    return Error.InvalidEnvValue;
}

/// Immutable runtime configuration resolved once per image from `TABLE`.
pub const Config = struct {
    loaded_image: ?Image = null,
    math_order: MathOrder = defaultValue(.math_order),
    warm_pool_mb: u64 = defaultValue(.warm_pool_mb),
    backend_path: ?[]const u8 = defaultValue(.backend_path),
    cuda_rms_threads: []const u8 = defaultValue(.cuda_rms_threads),
    trace_cuda: bool = defaultValue(.trace_cuda),
    strict_cow: bool = defaultValue(.strict_cow),
    home: ?[]const u8 = defaultValue(.home),
    quickdevice_file: ?[]const u8 = defaultValue(.quickdevice_file),
    qpk_device: ?[]const u8 = defaultValue(.qpk_device),
    endpoint: ?[]const u8 = defaultValue(.endpoint),
    quickpack_home: ?[]const u8 = defaultValue(.quickpack_home),
    hf_token: ?[]const u8 = defaultValue(.hf_token),
    path: []const u8 = defaultValue(.path),
    quicksilver_lib: ?[]const u8 = defaultValue(.quicksilver_lib),
    qsrv_recipe: ?[]const u8 = defaultValue(.qsrv_recipe),
    qpk_target_os: ?[]const u8 = defaultValue(.qpk_target_os),
    qpk_target_arch: ?[]const u8 = defaultValue(.qpk_target_arch),
    qsrv_memory_budget_mb: u64 = defaultValue(.qsrv_memory_budget_mb),
    mlx_enable_tf32: bool = defaultValue(.mlx_enable_tf32),
    mlx_disable_compile: bool = defaultValue(.mlx_disable_compile),
    no_prewarm: bool = defaultValue(.no_prewarm),
    kv_trace: bool = defaultValue(.kv_trace),
    kv_exact: bool = defaultValue(.kv_exact),
    capacity_spin_us: u64 = defaultValue(.capacity_spin_us),
    mlx_enable_int8_qmm: bool = defaultValue(.mlx_enable_int8_qmm),
    qpk_install_dir: ?[]const u8 = defaultValue(.qpk_install_dir),
    qpk_no_modify_path: ?[]const u8 = defaultValue(.qpk_no_modify_path),
    shell: ?[]const u8 = defaultValue(.shell),
    zdotdir: ?[]const u8 = defaultValue(.zdotdir),
    xdg_config_home: ?[]const u8 = defaultValue(.xdg_config_home),
    qpk_github_api_url: ?[]const u8 = defaultValue(.qpk_github_api_url),
    gh_token: ?[]const u8 = defaultValue(.gh_token),
    github_token: ?[]const u8 = defaultValue(.github_token),
    rdna_backend: ?[]const u8 = defaultValue(.rdna_backend),
    rocr_visible_devices: ?[]const u8 = defaultValue(.rocr_visible_devices),
    qpk_registry_url: ?[]const u8 = defaultValue(.qpk_registry_url),
    hip_visible_devices: ?[]const u8 = defaultValue(.hip_visible_devices),
    cuda_visible_devices: ?[]const u8 = defaultValue(.cuda_visible_devices),
    cuda_device_order: ?[]const u8 = defaultValue(.cuda_device_order),

    /// Compile-time default config (equivalent to every variable unset or empty).
    pub const defaults: Config = .{};

    /// Parse all `libquicksilver` rows in `TABLE` once from the current process environment.
    /// Empty values (`""`) are treated as unset (`${X:-}` convention).
    /// Fails closed with `Error.InvalidEnvValue` and fills `diag` on any malformed value.
    pub fn initFromEnv(diag: ?*ParseDiagnostic) Error!Config {
        return initForImageFromEnv(.libquicksilver, diag);
    }

    /// Process-environment lookup callback backed by libc `getenv` (single owner inside `qsenv`).
    pub fn lookupProcessEnv(_: void, var_name: [:0]const u8) ?[]const u8 {
        const ptr = std.c.getenv(var_name.ptr) orelse return null;
        return std.mem.span(ptr);
    }

    /// Parse only the rows owned by `img` once from the current process environment.
    pub fn initForImageFromEnv(comptime img: Image, diag: ?*ParseDiagnostic) Error!Config {
        return initForImageFromLookup(img, {}, lookupProcessEnv, diag);
    }

    /// Parse only the rows owned by `img` once from a `std.process.Environ.Map` (CLI entry points).
    pub fn initForImageFromMap(
        comptime img: Image,
        env_map: *const std.process.Environ.Map,
        diag: ?*ParseDiagnostic,
    ) Error!Config {
        const MapEnv = struct {
            m: *const std.process.Environ.Map,
            fn lookup(self: @This(), var_name: [:0]const u8) ?[]const u8 {
                return self.m.get(var_name);
            }
        };
        return initForImageFromLookup(img, MapEnv{ .m = env_map }, MapEnv.lookup, diag);
    }

    /// Pure deterministic parser over a caller-provided lookup function (reads `libquicksilver` rows).
    pub fn initFromLookup(
        ctx: anytype,
        comptime lookupFn: fn (@TypeOf(ctx), [:0]const u8) ?[]const u8,
        diag: ?*ParseDiagnostic,
    ) Error!Config {
        return initForImageFromLookup(.libquicksilver, ctx, lookupFn, diag);
    }

    /// Pure deterministic parser over a caller-provided lookup function scoped to `img`.
    /// Looks up ONLY readable rows (`read` or `read_export`) owned by `img`, each at most once.
    pub fn initForImageFromLookup(
        comptime img: Image,
        ctx: anytype,
        comptime lookupFn: fn (@TypeOf(ctx), [:0]const u8) ?[]const u8,
        diag: ?*ParseDiagnostic,
    ) Error!Config {
        if (diag) |d| d.* = .{};
        var cfg: Config = defaults;
        cfg.loaded_image = img;
        inline for (TABLE) |row| {
            if (comptime (row.direction.isReadable() and row.images.contains(img))) {
                if (lookupFn(ctx, row.name)) |raw| {
                    // Empty string is equivalent to unset (`${X:-}` convention), except for
                    // variables whose runtime treats `""` distinctly from unset.
                    if (raw.len != 0 or comptime row.preserve_empty) {
                        try parseRowInto(&cfg, row, raw, diag);
                    }
                }
            }
        }
        return cfg;
    }

    fn parseRowInto(cfg: *Config, comptime row: VarSpec, raw: []const u8, diag: ?*ParseDiagnostic) Error!void {
        const parsed = switch (row.kind) {
            .bool_01 => parseBool01(raw) catch |err| {
                if (diag) |d| d.* = .{ .var_name = row.name, .raw_value = raw, .expected = grammarExpected(row.id) };
                return err;
            },
            .uint => parseUintRange(raw, row.min_uint, row.max_uint) catch |err| {
                if (diag) |d| d.* = .{ .var_name = row.name, .raw_value = raw, .expected = grammarExpected(row.id) };
                return err;
            },
            .math_order => parseMathOrder(raw) catch |err| {
                if (diag) |d| d.* = .{ .var_name = row.name, .raw_value = raw, .expected = grammarExpected(row.id) };
                return err;
            },
            .path => raw,
        };
        switch (row.id) {
            .math_order => cfg.math_order = parsed,
            .warm_pool_mb => cfg.warm_pool_mb = parsed,
            .backend_path => cfg.backend_path = parsed,
            .cuda_rms_threads => {
                _ = RmsFormula.parse(parsed) catch {
                    if (diag) |d| d.* = .{ .var_name = row.name, .raw_value = raw, .expected = grammarExpected(row.id) };
                    return Error.InvalidEnvValue;
                };
                cfg.cuda_rms_threads = parsed;
            },
            .trace_cuda => cfg.trace_cuda = parsed,
            .strict_cow => cfg.strict_cow = parsed,
            .home => cfg.home = parsed,
            .quickdevice_file => cfg.quickdevice_file = parsed,
            .qpk_device => cfg.qpk_device = parsed,
            .endpoint => cfg.endpoint = parsed,
            .quickpack_home => cfg.quickpack_home = parsed,
            .hf_token => cfg.hf_token = parsed,
            .path => cfg.path = parsed,
            .quicksilver_lib => cfg.quicksilver_lib = parsed,
            .qpk_device_id, .qpk_endpoint, .quickpack_root, .qpk_runtime_lib, .qpk_output_keys => comptime unreachable,
            .qsrv_recipe => cfg.qsrv_recipe = parsed,
            .qpk_target_os => cfg.qpk_target_os = parsed,
            .qpk_target_arch => cfg.qpk_target_arch = parsed,
            .qsrv_memory_budget_mb => cfg.qsrv_memory_budget_mb = parsed,
            .mlx_enable_tf32 => cfg.mlx_enable_tf32 = parsed,
            .mlx_disable_compile => cfg.mlx_disable_compile = parsed,
            .no_prewarm => cfg.no_prewarm = parsed,
            .kv_trace => cfg.kv_trace = parsed,
            .kv_exact => cfg.kv_exact = parsed,
            .capacity_spin_us => cfg.capacity_spin_us = parsed,
            .mlx_enable_int8_qmm => cfg.mlx_enable_int8_qmm = parsed,
            .qpk_install_dir => cfg.qpk_install_dir = parsed,
            .qpk_no_modify_path => cfg.qpk_no_modify_path = parsed,
            .shell => cfg.shell = parsed,
            .zdotdir => cfg.zdotdir = parsed,
            .xdg_config_home => cfg.xdg_config_home = parsed,
            .qpk_github_api_url => cfg.qpk_github_api_url = parsed,
            .gh_token => cfg.gh_token = parsed,
            .github_token => cfg.github_token = parsed,
            .qpk_registry_url => cfg.qpk_registry_url = parsed,
            .rdna_backend => {
                if (!std.mem.eql(u8, parsed, "auto") and !std.mem.eql(u8, parsed, "pm4") and !std.mem.eql(u8, parsed, "aql")) {
                    if (diag) |d| d.* = .{ .var_name = row.name, .raw_value = raw, .expected = grammarExpected(row.id) };
                    return Error.InvalidEnvValue;
                }
                cfg.rdna_backend = parsed;
            },
            .rocr_visible_devices => cfg.rocr_visible_devices = parsed,
            .hip_visible_devices => cfg.hip_visible_devices = parsed,
            .cuda_visible_devices => cfg.cuda_visible_devices = parsed,
            .cuda_device_order => cfg.cuda_device_order = parsed,
        }
    }

    /// Returns true if `id` is owned by the image this `Config` was loaded for (or for `Config.defaults`).
    pub fn isOwnedByLoadedImage(self: Config, comptime id: VarId) bool {
        const img = self.loaded_image orelse return true;
        return specFor(id).images.contains(img);
    }

    /// Type-safe table getter for readable rows. Callers never pass variable names or fallback defaults.
    /// Fails loudly if called on an image-scoped `Config` for a variable not owned by that image (#1821).
    pub fn get(self: Config, comptime id: VarId) ValueType(id) {
        comptime {
            if (!specFor(id).direction.isReadable()) {
                @compileError("qsenv.Config.get called on export-only VarId");
            }
        }
        if (self.loaded_image) |img| {
            if (!specFor(id).images.contains(img)) {
                std.debug.panic("qsenv.Config.get(.{s}) called on .{s} config which does not load {s}", .{
                    @tagName(id),
                    @tagName(img),
                    specFor(id).name,
                });
            }
        }
        return switch (id) {
            .math_order => self.math_order,
            .warm_pool_mb => self.warm_pool_mb,
            .backend_path => self.backend_path,
            .cuda_rms_threads => self.cuda_rms_threads,
            .trace_cuda => self.trace_cuda,
            .strict_cow => self.strict_cow,
            .home => self.home,
            .quickdevice_file => self.quickdevice_file,
            .qpk_device => self.qpk_device,
            .endpoint => self.endpoint,
            .quickpack_home => self.quickpack_home,
            .hf_token => self.hf_token,
            .path => self.path,
            .quicksilver_lib => self.quicksilver_lib,
            .qpk_device_id, .qpk_endpoint, .quickpack_root, .qpk_runtime_lib, .qpk_output_keys => comptime unreachable,
            .qsrv_recipe => self.qsrv_recipe,
            .qpk_target_os => self.qpk_target_os,
            .qpk_target_arch => self.qpk_target_arch,
            .qsrv_memory_budget_mb => self.qsrv_memory_budget_mb,
            .mlx_enable_tf32 => self.mlx_enable_tf32,
            .mlx_disable_compile => self.mlx_disable_compile,
            .no_prewarm => self.no_prewarm,
            .kv_trace => self.kv_trace,
            .kv_exact => self.kv_exact,
            .capacity_spin_us => self.capacity_spin_us,
            .mlx_enable_int8_qmm => self.mlx_enable_int8_qmm,
            .qpk_install_dir => self.qpk_install_dir,
            .qpk_no_modify_path => self.qpk_no_modify_path,
            .shell => self.shell,
            .zdotdir => self.zdotdir,
            .xdg_config_home => self.xdg_config_home,
            .qpk_github_api_url => self.qpk_github_api_url,
            .gh_token => self.gh_token,
            .github_token => self.github_token,
            .rdna_backend => self.rdna_backend,
            .rocr_visible_devices => self.rocr_visible_devices,
            .qpk_registry_url => self.qpk_registry_url,
            .hip_visible_devices => self.hip_visible_devices,
            .cuda_visible_devices => self.cuda_visible_devices,
            .cuda_device_order => self.cuda_device_order,
        };
    }

    /// Returns a new immutable `Config` with one readable variable overridden (for tests and scoped harnesses).
    pub fn withOverride(self: Config, comptime id: VarId, val: ValueType(id)) Config {
        comptime {
            if (!specFor(id).direction.isReadable()) {
                @compileError("qsenv.Config.withOverride called on export-only VarId");
            }
        }
        var next = self;
        switch (id) {
            .math_order => next.math_order = val,
            .warm_pool_mb => next.warm_pool_mb = val,
            .backend_path => next.backend_path = val,
            .cuda_rms_threads => next.cuda_rms_threads = val,
            .trace_cuda => next.trace_cuda = val,
            .strict_cow => next.strict_cow = val,
            .home => next.home = val,
            .quickdevice_file => next.quickdevice_file = val,
            .qpk_device => next.qpk_device = val,
            .endpoint => next.endpoint = val,
            .quickpack_home => next.quickpack_home = val,
            .hf_token => next.hf_token = val,
            .path => next.path = val,
            .quicksilver_lib => next.quicksilver_lib = val,
            .qpk_device_id, .qpk_endpoint, .quickpack_root, .qpk_runtime_lib, .qpk_output_keys => comptime unreachable,
            .qsrv_recipe => next.qsrv_recipe = val,
            .qpk_target_os => next.qpk_target_os = val,
            .qpk_target_arch => next.qpk_target_arch = val,
            .qsrv_memory_budget_mb => next.qsrv_memory_budget_mb = val,
            .mlx_enable_tf32 => next.mlx_enable_tf32 = val,
            .mlx_disable_compile => next.mlx_disable_compile = val,
            .no_prewarm => next.no_prewarm = val,
            .kv_trace => next.kv_trace = val,
            .kv_exact => next.kv_exact = val,
            .capacity_spin_us => next.capacity_spin_us = val,
            .mlx_enable_int8_qmm => next.mlx_enable_int8_qmm = val,
            .qpk_install_dir => next.qpk_install_dir = val,
            .qpk_no_modify_path => next.qpk_no_modify_path = val,
            .shell => next.shell = val,
            .zdotdir => next.zdotdir = val,
            .xdg_config_home => next.xdg_config_home = val,
            .qpk_github_api_url => next.qpk_github_api_url = val,
            .gh_token => next.gh_token = val,
            .github_token => next.github_token = val,
            .rdna_backend => next.rdna_backend = val,
            .rocr_visible_devices => next.rocr_visible_devices = val,
            .qpk_registry_url => next.qpk_registry_url = val,
            .hip_visible_devices => next.hip_visible_devices = val,
            .cuda_visible_devices => next.cuda_visible_devices = val,
            .cuda_device_order => next.cuda_device_order = val,
        }
        return next;
    }
};

fn formatImageMask(comptime mask: ImageMask) []const u8 {
    comptime {
        var out: []const u8 = "";
        if (mask.libquicksilver) out = if (out.len == 0) "`libquicksilver`" else out ++ ", `libquicksilver`";
        if (mask.quickdevice) out = if (out.len == 0) "`quickdevice`" else out ++ ", `quickdevice`";
        if (mask.qpk) out = if (out.len == 0) "`qpk`" else out ++ ", `qpk`";
        if (mask.qsrv) out = if (out.len == 0) "`qsrv`" else out ++ ", `qsrv`";
        if (mask.python_binding) out = if (out.len == 0) "Python binding (`bindings/python`)" else out ++ ", Python binding (`bindings/python`)";
        return out;
    }
}

/// Render every `TABLE` variable name (one per line) for the cross-language name check (D4).
pub fn formatNames(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    inline for (TABLE) |row| {
        try out.appendSlice(allocator, row.name);
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

/// Render the full `docs/ENVIRONMENT.md` reference document deterministically from `TABLE`.
pub fn formatDocs(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator,
        \\<!-- reference page; AUTO-GENERATED from packages/qsenv/src/qsenv.zig (`zig build update-env-docs`). Do not edit by hand. -->
        \\
        \\# Quicksilver Environment Variables (qsenv-owned)
        \\
        \\Reference page. This page lists each environment variable that `qsenv` owns, with its grammar, default and reader. `zig build update-env-docs` generates it from the table in `packages/qsenv/src/qsenv.zig`; do not edit it by hand.
        \\
        \\An image is a shipped binary that reads its own subset of this table: `libquicksilver`, `qpk`, `qsrv`, `quickdevice`, or the Python binding (`bindings/python`).
        \\
        \\Single-owner environment table (`packages/qsenv/src/qsenv.zig`). Each shipped image reads the readable variables it owns at most once into an immutable `qsenv.Config`. `libquicksilver` reads them on first configuration use, `qpk`, `qsrv`, and `quickdevice` at process start, and the `quickdevice` C ABI on first probe. The Python binding (`bindings/python`) and the Swift binding (`bindings/swift`) read `QPK_RUNTIME_LIB`, `QUICKSILVER_LIB`, `QUICKPACK_HOME`, and `HOME` from the process environment directly. They do not check `QUICKPACK_HOME`, so they accept a path with `..`, which `qpk` refuses. `qpk run` writes the rows with direction `export` to child processes when they have a value. These rows are outputs, not settings.
        \\
        \\## Grammar
        \\
        \\- An unset variable or an empty string (`""`) gives the table default (`${X:-}` shell convention), except `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, and `CUDA_VISIBLE_DEVICES`, which preserve an explicit empty value so callers refuse it instead of seeing all GPUs.
        \\- **Boolean (`0` | `1`)**: exact `"0"` or `"1"` only (no whitespace trimming, no `"true"` / `"false"` / `"on"` / `"off"`).
        \\- **Unsigned integer**: ASCII decimal digits only, within `[min, max]` (no trimming, no clamping, no overflow). The Grammar column of each unsigned integer row gives its unit and range.
        \\- **Enum**: exact lowercase token from the documented set.
        \\- **Path / string / formula**: any non-empty string. `libquicksilver` also validates `QPK_SETTING_CUDA_RMS_THREADS` as a chip-independent RMS thread formula on the first configuration load.
        \\- Malformed non-empty values fail closed. `libquicksilver` returns `Error.InvalidEnvValue` with a diagnostic naming the variable; `qpk`, `qsrv`, and `quickdevice` print the variable name and expected grammar, then exit with status 2. Path values that pass `qsenv` parsing can still fail at use (for example `ProjectOverlayNotCompleteProfile` or `InvalidEndpoint`).
        \\
        \\## Runtime Variables
        \\
        \\| Variable | Direction | Image(s) | Grammar | Default | Consumer | Description |
        \\|---|---|---|---|---|---|---|
        \\
    );
    inline for (TABLE) |row| {
        const dir_str = comptime row.direction.label();
        const imgs = comptime formatImageMask(row.images);
        const grammar_str = comptime grammarDoc(row.id);
        if (comptime !row.direction.isReadable()) {
            try out.print(
                allocator,
                "| `{s}` | {s} | {s} | {s} | not set | `{s}` | {s} |\n",
                .{ row.name, dir_str, imgs, grammar_str, row.consumer, row.doc },
            );
        } else switch (row.kind) {
            .bool_01 => {
                const def_str = if (row.default_bool) "`1`" else "`0`";
                try out.print(
                    allocator,
                    "| `{s}` | {s} | {s} | {s} | {s} | `{s}` | {s} |\n",
                    .{ row.name, dir_str, imgs, grammar_str, def_str, row.consumer, row.doc },
                );
            },
            .uint => {
                try out.print(
                    allocator,
                    "| `{s}` | {s} | {s} | {s} | `{d}` | `{s}` | {s} |\n",
                    .{ row.name, dir_str, imgs, grammar_str, row.default_uint, row.consumer, row.doc },
                );
            },
            .math_order => {
                try out.print(
                    allocator,
                    "| `{s}` | {s} | {s} | {s} | `{s}` | `{s}` | {s} |\n",
                    .{ row.name, dir_str, imgs, grammar_str, row.default_math_order.name(), row.consumer, row.doc },
                );
            },
            .path => {
                if (row.default_path) |dp| {
                    try out.print(
                        allocator,
                        "| `{s}` | {s} | {s} | {s} | `{s}` | `{s}` | {s} |\n",
                        .{ row.name, dir_str, imgs, grammar_str, dp, row.consumer, row.doc },
                    );
                } else {
                    try out.print(
                        allocator,
                        "| `{s}` | {s} | {s} | {s} | unset | `{s}` | {s} |\n",
                        .{ row.name, dir_str, imgs, grammar_str, row.consumer, row.doc },
                    );
                }
            },
        }
    }
    return out.toOwnedSlice(allocator);
}

/// Single-owner load-once environment state machine shared across OS images
/// (`libquicksilver` and `libquickdevice`).
///
/// Any thread may load it. It transitions once from `.uninit` to `.ok` (immutable `Config`) or
/// sticky `.err` (diagnostic naming the offending variable and expected grammar). `state` is
/// written last, so a thread that sees `.ok` or `.err` sees all that belongs to it.
pub fn Memo(comptime img: Image) type {
    return struct {
        const Self = @This();

        pub const State = enum(u8) {
            uninit = 0,
            ok = 1,
            err = 2,
        };

        /// Held while loading.
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        state: std.atomic.Value(State) = .init(.uninit),
        cfg: Config = Config.defaults,
        err_buf: [256]u8 = @splat(0),
        err_len: usize = 0,

        pub fn loadFromLookup(
            self: *Self,
            ctx: anytype,
            comptime lookupFn: fn (@TypeOf(ctx), [:0]const u8) ?[]const u8,
        ) Error!Config {
            if (self.state.load(.acquire) == .uninit) {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                if (self.state.load(.monotonic) == .uninit) {
                    var diag: ParseDiagnostic = .{};
                    if (Config.initForImageFromLookup(img, ctx, lookupFn, &diag)) |cfg| {
                        self.cfg = cfg;
                        self.state.store(.ok, .release);
                    } else |_| {
                        self.fail(diag);
                    }
                }
            }
            return self.loaded();
        }

        pub fn loadFromEnv(self: *Self) Error!Config {
            return self.loadFromLookup({}, Config.lookupProcessEnv);
        }

        pub fn loaded(self: *const Self) Error!Config {
            return switch (self.state.load(.acquire)) {
                .ok => self.cfg,
                .err, .uninit => Error.InvalidEnvValue,
            };
        }

        /// Caller holds `mu`.
        fn fail(self: *Self, diag: ParseDiagnostic) void {
            var fw = std.Io.Writer.fixed(&self.err_buf);
            if (formatEnvError(&fw, diag, 96)) |_| {
                self.err_len = fw.end;
            } else |_| {
                const fallback = "invalid environment variable (InvalidEnvValue)";
                @memcpy(self.err_buf[0..fallback.len], fallback);
                self.err_len = fallback.len;
            }
            self.state.store(.err, .release);
        }

        pub fn lastError(self: *const Self) []const u8 {
            if (self.state.load(.acquire) != .err) return "";
            return self.err_buf[0..self.err_len];
        }

        pub fn setForTest(self: *Self, cfg: Config) void {
            if (comptime !@import("builtin").is_test) @compileError("qsenv.Memo.setForTest is test-only");
            self.cfg = cfg;
            self.err_len = 0;
            self.state.store(.ok, .release);
        }

        pub fn resetForTest(self: *Self) void {
            if (comptime !@import("builtin").is_test) @compileError("qsenv.Memo.resetForTest is test-only");
            self.cfg = Config.defaults;
            self.err_len = 0;
            self.state.store(.uninit, .release);
        }
    };
}
