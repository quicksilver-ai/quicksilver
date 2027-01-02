---
name: quickengine-authoring
description: >-
  Author standalone model engines for `qsrv` using `packages/quickengine`:
  `qs_engine_plugin_init_v2`, `QsModelVtable` v3, `qs_engine_options_schema_v1`
  single-owner option schemas, schema-2 serving recipes, multi-endpoint
  `quickpack.yaml`, `qpk inspect`, `qsrv recipe help`, and `qsrv kl-eval`.
---

# Quickengine Model Engine Authoring Guide

Use this skill when building or maintaining a standalone model engine shared library (`lib<model>.dylib` / `lib<model>.so`) loaded by `qsrv` (Quickserve).

---

## 1. Two Routes to an Engine

1. **Native Zig / C engine (`quickengine` + `quickllm` or direct backend)**:
   - Start with `qpk init --template model-zig <name>` in an empty folder. It makes a small engine that builds and that `qsrv` serves. Replace the functions in `src/model.zig`. For a model in C or C++, use `--template model-c` or `--template model-cpp`; the model is then in `src/model.c` or `src/model.cpp`.
   - Implement `QsModelVtable` (`packages/quickengine/include/quickengine.h`) and register it when the shared library loads (`__DATA,__mod_init_func` on macOS, `.init_array` on Linux) or via `qs_engine_plugin_init_v2`.
   - `qsrv` handles HTTP, tokenization (`quicktok`), chat templates, tool-call parsing, batch scheduling, sampling, and stop conditions; your engine focuses on weight loading, KV/slot lifecycle, `prefill`, and `decode_step`.
2. **Existing MLX-C engine (`quickmlx` / `libquicksilver`)**:
   - Relink against `libquicksilver`'s partial `mlx_*` C ABI (`packages/quickmlx/src/exports.zig`) while verifying every imported op against the target backend.

---

## 2. Mandatory Engine VTable Contracts (`QsModelVtable`)

Every engine must implement and fail closed on:
- `probe(dir, config_json, verdict)`: return `true` only when the weight directory matches this engine's architecture and format.
- `load_bytes(open_cfg, out_bytes)`: return accurate memory footprint estimate before allocation (`quickplan` budget checks).
- `open(open_cfg, out_info, verdict)` / `close(model)`: validate `Open.options_json`, populate `QsModelInfo` (`vocab_size`, `context_window`, EOS token IDs), and release every GPU/host resource cleanly on `close`.
- `alloc_slot` / `free_slot` / `rewind_slot`: use generation-tagged slot handles (`(generation << 32) | slot_idx`), reject stale handles, and reset ALL persistent recurrent/KV/speculative state cleanly between requests.
- `prefill` / `decode_step`:
  - Support chunked prefill cleanly; write logits when `last == true` (and write per-position logits when `prompt_logits_dump` / `qsrv kl-eval` requests full-prompt logits).
  - Never leave stale partial-chunk or speculative draft state behind when `prefill` or `decode_step` returns an error.
- `memory_stats`: report accurate active/peak GPU and host memory bytes.
- `submit` lifetime (`QsRequest` / `QsMedia`): every slice passed into `submit` (including prompt tokens and decoded image bytes in `QsMedia.data`) is valid only during the `submit` call; copy anything the engine retains after `submit` returns.

---

## 3. Single-Owner Engine Options (`qs_engine_options_schema_v1`)

Never duplicate option parsing logic between recipes, `qsrv`, and `open()`:

1. Declare all open-time options once as `pub const ENGINE_OPTIONS = [_]qe.OptionSpec{ ... };`.
   - Supported kinds: `.integer`, `.number`, `.boolean`, `.string`, `.path`, `.choice` (with optional numeric bounds and `applies_to` tags).
   - Prefer canonical cross-engine names (`prefill_chunk`, `draft_model`, `route`, `kv_cache`, `kv_quant`).
2. Export the copy-out schema symbol alongside `qs_engine_plugin_init_v2`:
   ```zig
   pub export fn qs_engine_options_schema_v1(out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
       return qe.copyOutOptionsSchemaJson(&ENGINE_OPTIONS, out_buf, cap);
   }
   ```
   *(Must NOT open a model, touch weights, or allocate GPU memory.)*
3. Validate `Open.options_json` inside `open()`, and check the table in a unit test. Both calls take a diagnostic, `var diag: qe.OptionsDiagnostic = .{};`:
   - `try qe.validateOptionsJsonSpecs(allocator, &ENGINE_OPTIONS, options_json, &diag);` in `open()`;
   - `try qe.checkOptionSpecs(std.testing.allocator, &ENGINE_OPTIONS, &diag);` in a test.
4. Note relative paths in recipes: any string option starting with `./` or `../` in a recipe is resolved by `qsrv` relative to the recipe file and refused if missing (`error.RelativePathMissing`).

---

## 4. Recipes & `quickpack.yaml` Packaging

- Follow the **3-layer recipe & kernel ownership contract** (see `packages/quickserve/RECIPES.md` for full rules):
  1. **Kernel groups** own legality (compiled forms per weight format, regime, and row range) and within-family tile/plan selectors. Never copy group caps or internal tile splits into recipes.
  2. **Backend family base recipes** (`recipes/<backend>/<family>.yaml`, `recipe.schema: 2`) own cross-family kernel choices and audited speed-crossover borders, written **once** in the lowest file every chain needing the key passes through. Every key in a shared parent must apply to every route pinnable below it (`ENGINE_OPTIONS.applies_to`); route variants with disjoint options should branch from `default` instead of inheriting another route's options.
  3. **Machine and variant leaf recipes** stay thin: portable `serve:` policy keys (`context`, `max_concurrent`, `memory_budget_mb`, `weight`, `tokenizer`, `defaults`) plus only machine-measured overrides or route pins. All files in the same `@<variant>` namespace for overlapping devices must sit on one `extends` chain so `quickdevice` `seal` passes (`AmbiguousOffChain`).
- The folder sets the backend; `target:` has no `backend` key and uses exact predicates only (no ranges or wildcards). For example, `recipes/cuda/linux-x86_64.yaml`:
  ```yaml
  recipe:
    schema: 2
  target:
    os: linux
    arch: x86_64
  serve:
    weight: MyModel-Q4
    engine_options:
      prefill_chunk: 512
  ```
- Refuse inapplicable options on route-pinned chains naming `engine_options.<key>`, log unused options on `route: auto` chains at startup, and emit a clear warning with the documented default (advising users to extend the base recipe in a new file, not copy it) when a standalone custom recipe omits an option. Verify shipped recipes in CI using real `quickdevice.selectChain` resolution across supported device profiles and variants.
- In `quickpack.yaml`, declare `package.kind: model`, per-backend `entrypoints:` (`metal`, `cuda`, `default`) with `library: zig-out/lib/lib<name>{ext}` and `symbol: qs_engine_plugin_init_v2`, optional pinned `weights:`, and optional root `chat_template.jinja` fallback.

---

## 5. Verification Checklist

```sh
# 1. Verify exported ABI symbols (qs_engine_plugin_init_v2 + qs_engine_options_schema_v1)
qpk inspect zig-out/lib/libmy_engine.so

# 2. Verify recipe matching and option schema without loading weights
qsrv recipe show --json
qsrv recipe help --engine ./zig-out/lib/libmy_engine.so

# 3. Compare candidate vs reference logits across a prompt
qsrv kl-eval --engine ./zig-out/lib/libmy_engine.so --model ./weights \
  --ref-engine ./ref/libref_engine.so --ref-model ./weights

# 4. Run repeat-determinism & multi-request state-reset checks
#    (two consecutive identical greedy prompts must produce identical output)
```

Related: `quickserve`, `quickpack-authoring`, `quickllm-and-quant`, `cuda-backend-porting`, `perf-lens-determinism-parity`.
