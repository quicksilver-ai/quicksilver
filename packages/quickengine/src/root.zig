//! `quickengine` — Standalone Zero-MLX-Serve `mlx_serve_engine_v1` C-ABI Engine Package.
//!
//! Zero dependency on `mlx-serve-kit`, `libmlx`, or `libmlxc`.
//! Implements the exact pinned C ABI of `mlx_serve_engine_v1` (`Threading.own_thread`) plus
//! `qs_engine_v1` alias and pluggable `QsModelVtable` so any host (`mlx-serve`, standalone
//! `quickstream`, or C/C++/Rust/Python/Swift/Go via FFI) can drive Quicksilver native models.

const std = @import("std");

pub const engine_abi = @import("engine_abi.zig");
pub const model_vtable = @import("model_vtable.zig");
pub const sampler = @import("sampler.zig");
pub const runtime = @import("runtime.zig");

// Core ABI re-exports
pub const version = engine_abi.version;
pub const no_token = engine_abi.no_token;
pub const kv_configured = engine_abi.kv_configured;
pub const entry_symbol = engine_abi.entry_symbol;
pub const qs_entry_symbol = engine_abi.qs_entry_symbol;
pub const Span = engine_abi.Span;
pub const Str = engine_abi.Str;
pub const Verdict = engine_abi.Verdict;
pub const Caps = engine_abi.Caps;
pub const Threading = engine_abi.Threading;
pub const Progress = engine_abi.Progress;
pub const Host = engine_abi.Host;
pub const Open = engine_abi.Open;
pub const Info = engine_abi.Info;
pub const Bias = engine_abi.Bias;
pub const Sampling = engine_abi.Sampling;
pub const GrammarKind = engine_abi.GrammarKind;
pub const MediaKind = engine_abi.MediaKind;
pub const EventKind = engine_abi.EventKind;
pub const Reason = engine_abi.Reason;
pub const Report = engine_abi.Report;
pub const Grammar = engine_abi.Grammar;
pub const Think = engine_abi.Think;
pub const ToolGate = engine_abi.ToolGate;
pub const Media = engine_abi.Media;
pub const CacheHint = engine_abi.CacheHint;
pub const Request = engine_abi.Request;
pub const Logprob = engine_abi.Logprob;
pub const Stats = engine_abi.Stats;
pub const Event = engine_abi.Event;
pub const Action = engine_abi.Action;
pub const Sink = engine_abi.Sink;
pub const Status = engine_abi.Status;
pub const Memory = engine_abi.Memory;
pub const Bill = engine_abi.Bill;
pub const Admission = engine_abi.Admission;
pub const Engine = engine_abi.Engine;
pub const span = engine_abi.span;
pub const items = engine_abi.items;
pub const needs = engine_abi.needs;
pub const missing = engine_abi.missing;
pub const refusal = engine_abi.refusal;
pub const validateSampling = engine_abi.validateSampling;

// Pluggable Model Vtable & Registry re-exports
pub const model_abi_version = model_vtable.model_abi_version;
pub const LogitsDtype = model_vtable.LogitsDtype;
pub const QsLogitsView = model_vtable.QsLogitsView;
pub const QsModelInfo = model_vtable.QsModelInfo;
pub const QsModelVtable = model_vtable.QsModelVtable;
pub const ModelRegistry = model_vtable.ModelRegistry;
pub const global_registry = &model_vtable.global_registry;

// Sampler re-exports
pub const Philox4x32 = sampler.Philox4x32;
pub const TokenHistory = sampler.TokenHistory;
pub const LoopDetectorConfig = sampler.LoopDetectorConfig;
pub const LoopMatch = sampler.LoopMatch;
pub const RepetitionLoopDetector = sampler.RepetitionLoopDetector;
pub const SamplerScratch = sampler.SamplerScratch;
pub const SpecVerifyOutcome = sampler.SpecVerifyOutcome;

// Runtime re-exports
pub const EngineRuntime = runtime.EngineRuntime;
pub const makeEngineTable = runtime.makeEngineTable;

// ── Exported C-ABI Engine Symbols ────────────────────────────────────────────

/// Pinned `mlx_serve_engine_v1` C-ABI dispatch table symbol.
pub export const mlx_serve_engine_v1: Engine = runtime.makeEngineTable();

/// Quicksilver alias to the exact same `Engine` dispatch table.
pub export const qs_engine_v1: Engine = runtime.makeEngineTable();

/// Function accessor returning `&qs_engine_v1` for FFI runtimes that prefer function symbols.
pub export fn qs_engine_get_v1() callconv(.c) *const Engine {
    return &qs_engine_v1;
}

/// Return codes for `qs_engine_register_model`; the single source of truth mirrored in
/// `include/quickengine.h` and checked against it by the header-code test.
pub const QS_ENGINE_OK: c_int = 0;
pub const QS_ENGINE_ERR_INVALID_ARG: c_int = -1;
pub const QS_ENGINE_ERR_ALREADY_REGISTERED: c_int = -2;
pub const QS_ENGINE_ERR_REGISTRY_FULL: c_int = -3;

/// Registers a `QsModelVtable` backend into the process-wide `quickengine` registry.
///
/// The registry copies the vtable and its `name` / `model_version` bytes into its own
/// append-only slots, so the caller may free its copy after this call returns. The code the
/// function pointers point to must stay resident for the life of the process: never `dlclose`
/// a library that registered a model.
///
/// Returns `QS_ENGINE_OK` (0) on success, `QS_ENGINE_ERR_INVALID_ARG` (-1) if the vtable is
/// null, fails `validate()`, or carries a string longer than the slot buffer,
/// `QS_ENGINE_ERR_ALREADY_REGISTERED` (-2) for a duplicate name, or
/// `QS_ENGINE_ERR_REGISTRY_FULL` (-3) when the registry is full.
pub export fn qs_engine_register_model(vtable: ?*const QsModelVtable) callconv(.c) c_int {
    const vt = vtable orelse return QS_ENGINE_ERR_INVALID_ARG;
    model_vtable.global_registry.register(vt) catch |err| return switch (err) {
        error.InvalidVtable => QS_ENGINE_ERR_INVALID_ARG,
        error.AlreadyRegistered => QS_ENGINE_ERR_ALREADY_REGISTERED,
        error.RegistryFull => QS_ENGINE_ERR_REGISTRY_FULL,
    };
    return QS_ENGINE_OK;
}

/// Returns the number of currently registered `QsModelVtable` backends.
pub export fn qs_engine_registered_model_count() callconv(.c) usize {
    return model_vtable.global_registry.count();
}

test {
    _ = engine_abi;
    _ = model_vtable;
    _ = sampler;
    _ = runtime;
}
