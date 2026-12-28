// SPDX-License-Identifier: Apache-2.0
//! `quickengine` — Standalone Copy-Out C-ABI v2 Engine Runtime Package (#896).
//!
//! Exports `qs_engine_plugin_init_v2` (copy-out vtable initialization), `qs_engine_register_model`
//! (ABI v3 `QsModelVtable`), and `qs_engine_registered_model_count`.
//! Also exposes `v1` (`engine_abi_v1`) strictly for `quickserve`'s single-owner `mlx_serve_engine_v1`
//! copy-out compatibility reader.

const std = @import("std");

pub const engine_abi = @import("engine_abi.zig");
pub const v1 = @import("engine_abi_v1.zig");
pub const model_vtable = @import("model_vtable.zig");
pub const sampler = @import("sampler.zig");
pub const logits_dump = @import("logits_dump.zig");
pub const runtime = @import("runtime.zig");
pub const options_schema = @import("options_schema.zig");
pub const ModelSlot = @import("model_slot.zig").ModelSlot;
pub const EngineHandles = @import("engine_handles.zig").EngineHandles;
/// The memory plan of a model: `load_bytes`, `memory_stats`, the budget check and the context length.
pub const quickplan = @import("quickplan");

// Core ABI v2 re-exports
pub const version = engine_abi.version;
pub const no_token = engine_abi.no_token;
pub const kv_configured = engine_abi.kv_configured;
pub const init_symbol = engine_abi.init_symbol;
pub const legacy_qs_symbol = engine_abi.legacy_qs_symbol;
pub const legacy_mlx_serve_symbol = engine_abi.legacy_mlx_serve_symbol;
pub const EnginePluginInitV2Fn = engine_abi.EnginePluginInitV2Fn;
pub const MAX_VERDICT_WHY_BYTES = engine_abi.MAX_VERDICT_WHY_BYTES;
pub const MAX_INFO_NAME_BYTES = engine_abi.MAX_INFO_NAME_BYTES;
pub const MAX_INFO_VERSION_BYTES = engine_abi.MAX_INFO_VERSION_BYTES;
pub const MAX_INFO_STARTUP_BYTES = engine_abi.MAX_INFO_STARTUP_BYTES;
pub const MAX_INFO_EOS = engine_abi.MAX_INFO_EOS;
pub const MAX_LOG_MSG_BYTES = engine_abi.MAX_LOG_MSG_BYTES;
pub const MAX_SPEC_MODE_BYTES = engine_abi.MAX_SPEC_MODE_BYTES;
pub const MAX_TELEMETRY_JSON_BYTES = engine_abi.MAX_TELEMETRY_JSON_BYTES;
pub const MAX_TOP_LOGPROBS = engine_abi.MAX_TOP_LOGPROBS;
pub const MAX_EVENT_TOKENS = engine_abi.MAX_EVENT_TOKENS;
pub const MAX_FINISH_DETAILS_BYTES = engine_abi.MAX_FINISH_DETAILS_BYTES;
pub const encodeStrTrunc = engine_abi.encodeStrTrunc;
pub const copyOutBytes = engine_abi.copyOutBytes;
pub const checkedCopyOutSlice = engine_abi.checkedCopyOutSlice;
pub const Span = engine_abi.Span;
pub const Str = engine_abi.Str;
pub const Verdict = engine_abi.Verdict;
pub const Caps = engine_abi.Caps;
pub const Threading = engine_abi.Threading;
pub const Progress = engine_abi.Progress;
pub const LogMsg = engine_abi.LogMsg;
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
pub const Engine = engine_abi.Engine;
pub const span = engine_abi.span;
pub const items = engine_abi.items;
pub const needs = engine_abi.needs;
pub const missing = engine_abi.missing;
pub const refusal = engine_abi.refusal;
pub const validateSampling = engine_abi.validateSampling;

// Pluggable Model Vtable (ABI v3) & Registry re-exports
pub const model_abi_version = model_vtable.model_abi_version;
pub const MAX_MODEL_NAME_BYTES = model_vtable.MAX_MODEL_NAME_BYTES;
pub const MAX_MODEL_VERSION_BYTES = model_vtable.MAX_MODEL_VERSION_BYTES;
pub const MAX_MODEL_STARTUP_BYTES = model_vtable.MAX_MODEL_STARTUP_BYTES;
pub const MAX_MODEL_EOS = model_vtable.MAX_MODEL_EOS;
pub const QsModelInfo = model_vtable.QsModelInfo;
pub const QsModelVtable = model_vtable.QsModelVtable;
pub const ModelRegistry = model_vtable.ModelRegistry;
pub const lastRegisterError = model_vtable.lastRegisterError;
pub const global_registry = &model_vtable.global_registry;

// Sampler re-exports
pub const Philox4x32 = sampler.Philox4x32;
pub const TokenHistory = sampler.TokenHistory;
pub const LoopDetectorConfig = sampler.LoopDetectorConfig;
pub const LoopMatch = sampler.LoopMatch;
pub const RepetitionLoopDetector = sampler.RepetitionLoopDetector;
pub const SamplerScratch = sampler.SamplerScratch;
pub const SpecVerifyOutcome = sampler.SpecVerifyOutcome;

// Engine option list re-exports (#1656)
pub const OPTIONS_SCHEMA_SYMBOL = options_schema.OPTIONS_SCHEMA_SYMBOL;
pub const MAX_OPTIONS_SCHEMA_BYTES = options_schema.MAX_OPTIONS_SCHEMA_BYTES;
pub const EngineOptionsSchemaV1Fn = options_schema.EngineOptionsSchemaV1Fn;
pub const OptionKind = options_schema.OptionKind;
pub const OptionSpec = options_schema.OptionSpec;
pub const OptionsSchema = options_schema.OptionsSchema;
pub const OptionsDiagnostic = options_schema.OptionsDiagnostic;
pub const SchemaError = options_schema.SchemaError;
pub const isTerminalControl = options_schema.isTerminalControl;
pub const isOneLineText = options_schema.isOneLineText;
pub const formatOptionsSchemaJsonAlloc = options_schema.formatOptionsSchemaJsonAlloc;
pub const copyOutOptionsSchemaJson = options_schema.copyOutOptionsSchemaJson;
pub const checkOptionSpecs = options_schema.checkOptionSpecs;
pub const parseOptionsSchemaJson = options_schema.parseOptionsSchemaJson;
pub const validateOptionsJson = options_schema.validateOptionsJson;
pub const validateOptionsJsonSpecs = options_schema.validateOptionsJsonSpecs;

// Runtime re-exports
pub const EngineRuntime = runtime.EngineRuntime;
pub const makeEngineTable = runtime.makeEngineTable;

/// Built-in statically linked Engine v2 dispatch table for in-process hosts (`qsrv`).
pub const builtin_engine: Engine = runtime.makeEngineTable();

// ── Exported C-ABI Engine Symbols ────────────────────────────────────────────

/// Return codes for `qs_engine_plugin_init_v2` and `qs_engine_register_model`.
pub const QS_ENGINE_OK: c_int = 0;
pub const QS_ENGINE_ERR_INVALID_ARG: c_int = -1;
pub const QS_ENGINE_ERR_ALREADY_REGISTERED: c_int = -2;
pub const QS_ENGINE_ERR_REGISTRY_FULL: c_int = -3;

/// Copy-out Engine ABI v2 initializer (`#896`): writes `quickengine`'s `Engine` v2 dispatch
/// table into the host-owned `out_table` buffer and sets `out_written.* = @sizeOf(Engine)`.
pub export fn qs_engine_plugin_init_v2(
    out_table: ?*Engine,
    cap: u32,
    out_written: ?*u32,
) callconv(.c) c_int {
    const written = out_written orelse return QS_ENGINE_ERR_INVALID_ARG;
    written.* = @sizeOf(Engine);
    const dst = out_table orelse return QS_ENGINE_ERR_INVALID_ARG;
    if (cap < @sizeOf(Engine)) return QS_ENGINE_ERR_INVALID_ARG;
    dst.* = runtime.makeEngineTable();
    return QS_ENGINE_OK;
}

/// Registers an ABI v3 `QsModelVtable` backend into the process-wide `quickengine` registry.
/// On refusal, records a descriptive thread-local message readable via `lastRegisterError()`.
pub export fn qs_engine_register_model(vtable: ?*const QsModelVtable) callconv(.c) c_int {
    model_vtable.global_registry.register(vtable) catch |err| return switch (err) {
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
    _ = v1;
    _ = model_vtable;
    _ = sampler;
    _ = logits_dump;
    _ = runtime;
    _ = options_schema;
}
