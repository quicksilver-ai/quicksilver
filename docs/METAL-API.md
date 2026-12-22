# Metal API scope after the Qwen4 port

**Status:** scope page for quicksilver-ai/quicksilver main, checked against 300a6b5e on 2026-12-21.

**Release decision:** protect the Qwen4 path and keep the current native API stable. Add new inference operations when a model or application needs them. Inference needs no additional package or runtime dependency. The [Metal backend policy](QWEN4-PORT.md#metal-backend-policy) owns the fallback rule.

[Coverage table](MLX-COVERAGE.tsv) · [Scope scan](METAL-API.tsv) · [Qwen4 architecture](QWEN4-PORT.md) · [Metal epic](METAL-EPIC.md)

## Symbol tables

[exports.zig](../src/mlx_compat/exports.zig), which `scripts/abi/generate.py` writes, owns the list of names that Quicksilver exports. [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) owns the scope, signatures, tests and parity kind of each upstream name. The other two tables are inputs or snapshots:

| Table | What it holds | CI check |
|---|---|---|
| [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) (owner) | Scope, signatures, tests and parity kind for each upstream name, plus a copy of the export status | [check-mlx-abi.sh](../scripts/check-mlx-abi.sh) fails when its export column differs from the exports. |
| [METAL-TESTS.tsv](METAL-TESTS.tsv) | The test sources and parity cases for each export | `parity.py --check` fails on a stale test map or an export with no test call. |
| [METAL-API.tsv](METAL-API.tsv) | A dated planning snapshot (2026-12-15) of the scope scan from the Qwen4 plugin and TurboNAX. It has no export column and is not kept current. | None. |

CI runs both checks in the macOS CI job ([METAL-EPIC.md](METAL-EPIC.md#outcome-and-evidence-status) says when it runs).

## Scope actions

METAL-API.tsv has one row for each name in the pinned MLX-C header manifest ([mlx-c.tsv](../scripts/abi/mlx-c.tsv)). The Action column uses the `action()` values of [scope.py](../scripts/abi/scope.py). To count the rows for each action, run `tail -n +2 docs/METAL-API.tsv | cut -f2 | sort | uniq -c`.

TurboNAX is the external library of Metal kernels that the Qwen4 plugin uses. Its commit comes from the plugin manifest.

| Action | What to do |
|---|---|
| protect-qwen | The Qwen4 plugin calls the name, Quicksilver exports it natively and the SDK wrapper delegates it to Quicksilver. Require wrapper coverage and regression evidence. |
| review-qwen | The Qwen4 plugin calls the name, but Quicksilver does not export it or the SDK wrapper does not delegate it. Review it before the model ships. |
| retain-native | Keep the existing exports. The `turbonax_files` and `sdk_direct` columns show which rows have TurboNAX references, SDK references or neither. Check external C callers before you consider a removal. |
| inference-extension | Native entry points with targeted Metal tests. |
| next-model | An inference name that a later model may need. Quicksilver does not export it yet. |
| mlx-non-llm | Leave FFT, general linear algebra, signal windows and training transforms with upstream MLX for non-LLM callers. This is a candidate list, not automatic dispatch. |
| defer | No demonstrated Qwen4 need. Leave unimplemented for now. Includes container helpers, additional indexing, model I/O, distributed execution and the other convolutions. Revisit by workload. |
| outside-metal | CUDA-specific APIs stay outside the Metal plan. |

Quicksilver also exports local extensions outside the upstream manifest. [check-mlx-abi.sh](../scripts/check-mlx-abi.sh#L39-L40) lists them: `mlx_slice_update_inplace` and `mlx_empty`. Protect them as you protect the `protect-qwen` rows.

## Qualifying a model

Build the model. Then run the checker on its compiled objects, archives, libraries or executables.

```sh
python3 scripts/abi/check-model.py --exports-lib zig-out/lib/libquicksilver.dylib path/to/model.o
```

[check-model.py](../scripts/abi/check-model.py) prints `missing native <name>` for each link-time `mlx_*` reference that the library does not export. The checker fails closed on missing tools, source files as input, binaries with no `mlx_*` symbols and dynamic-loader symbols. It does not see runtime name lookups inside other libraries. You must review aliases, wrapper branches, inline tests and indirect dispatch separately. Run the native checks below before you approve a new use. Keep the Qwen4 plugin and its existing optimized paths independent of these additions.

The plugin SDK wrapper (`sdk_mlx_wrap.zig` in the Qwen4 plugin) returns an explicit error for some names in zero-MLX mode. The `sdk_rejects_zero_mode` column marks these names. None of them is in the direct Qwen4 call inventory. At the snapshot, Quicksilver exported some of them, for example layer norm and both FP8 conversions, but the SDK still rejected them. Keep explicit failures visible. A rejected `mlx_load_safetensors` call agrees with the port's native weight source.

## Fallback rules for this API

The [Metal backend policy](QWEN4-PORT.md#metal-backend-policy) owns the fallback rule. This page adds four rules for callers of the `mlx_*` API:

- An unsupported name alone never authorizes fallback.
- For a non-LLM operation such as a standalone FFT, the existing MLX host owns the inputs, call, stream and outputs.
- If a future LLM needs a name from the `mlx-non-llm` candidate list, promote that use to native review.
- Do not send Quicksilver-owned handles into upstream functions, and do not switch providers inside a captured graph.

Inside Quicksilver, the `mlx_*` exports and the native operations call the same backend vtable. [ARCHITECTURE.md](ARCHITECTURE.md#one-image-one-set-of-c-globals) explains why a handle stays with the backend that created it.

## Evidence and limits

METAL-API.tsv comes from the pinned MLX-C header manifest, a Qwen4 plugin checkout and the TurboNAX commit from the plugin manifest (`aa0091957f28c48d1923234ad29e6eeda053dca2`). The plugin checkout is external. This repository does not record which plugin revision produced the current METAL-API.tsv. To regenerate METAL-API.tsv, run this command from Quicksilver.

```sh
python3 scripts/abi/scope.py <plugins-checkout>/plugins/qwen4_hint8 <turbonax-checkout> > docs/METAL-API.tsv
```

The scan counts direct Zig calls through `mlx.` and `qs_mlx.` in the plugin sources. It also finds wrapper delegation, explicit refusals and TurboNAX references. For the plugin column, the scan skips test files, the SDK wrapper, host Metal launch and bridge internals. Inline tests and inactive paths can still appear. Indirect dispatch, aliases and runtime frequencies need tracing. The TurboNAX column covers the whole library, including code outside Qwen4. A `-` in a file column or a `0` in a flag column means that the scan found no matching pattern.

## Native verification

Use the [per-symbol test map](METAL-TESTS.tsv) to find the test sources for each export. The end-to-end record in this repository is an unattested local run log: [2026-12-15 unattested local run log](QWEN4-PORT.md#2026-12-15-unattested-local-run-log). Earlier local logs from the Qwen4 port, not in this repository, showed one build that diverged with the precompiled graph and matched with it disabled. Record the build and flags with each parity claim. Equal text hashes do not show logit equivalence. A change to the model or the dispatch settings needs a new comparison run.
