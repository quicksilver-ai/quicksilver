# Metal API scope after the Qwen4 port

**Status:** scope page for quicksilver-ai/quicksilver main, checked against 0014d114 on 2026-12-21 (the ABI check link checked against b1cdfb51). We checked the symbol tables, the CI job sentence and the first-use links against cbcb65dc on 2026-12-22. We checked the native verification paragraph against the same commit, except its sentence on earlier local logs. We checked the CI job sentence again against 45e44b56 on 2026-12-24.

**Release decision:** protect the Qwen4 path and keep the current native API stable. Add new inference operations when a model or application needs them. Inference needs no additional package or runtime dependency. The [Metal backend policy](QWEN4-PORT.md#metal-backend-policy) owns the fallback rule.

[Coverage table](MLX-COVERAGE.tsv) · [Qwen4 architecture](QWEN4-PORT.md) · [Metal epic](METAL-EPIC.md)

## Symbol tables

[exports.zig](../packages/quickmlx/src/exports.zig) owns the list of names that Quicksilver exports. `zig build cabi-audit` runs a test in [c_abi.zig](../packages/quickmlx/src/c_abi.zig) that compares the names and the function types with the pinned MLX-C header manifest. [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) owns the scope, signatures, tests and parity kind of each upstream name. CI checks MLX-COVERAGE.tsv and the computed per-symbol test map:

| Table | What it holds | CI check |
|---|---|---|
| [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) (owner) | Scope, signatures, tests and parity kind for each upstream name, plus a copy of the export status | [check-mlx-abi.sh](../scripts/check-mlx-abi.sh) fails when its export column differs from the exports, and [check-coverage-tsv.py](../scripts/abi/check-coverage-tsv.py) checks `parity_kind` against `parity.py`'s in-memory inventory. |
| On-demand per-symbol test map (`python3 scripts/abi/parity.py --print`) | The test sources and parity cases for each export, computed from `exports.zig`, `scripts/abi/cases/*.tsv`, and the C test sources (not committed) | `parity.py --check` checks the map in memory and fails on any export with no test call or coverage drop. |

These checks are steps of the `macos-ci` job ([METAL-EPIC.md](METAL-EPIC.md#outcome-and-evidence-status) says who runs it and when).

## Scope actions

[scope.py](../scripts/abi/scope.py) classifies each name in the pinned MLX-C header manifest ([mlx-c.tsv](../scripts/abi/mlx-c.tsv)) using the `action()` values below. No static snapshot TSV is checked into the repository because the plugin and TurboNAX inputs live in external checkouts.

TurboNAX is the external library of Metal kernels that the Qwen4 plugin uses. Its commit comes from the plugin manifest.

| Action | What to do |
|---|---|
| protect-qwen | The Qwen4 plugin calls the name, Quicksilver exports it natively and the [SDK wrapper](QWEN4-PORT.md#summary) (`sdk_mlx_wrap.zig` in the Qwen4 plugin) delegates it to Quicksilver. Require wrapper coverage and regression evidence. |
| review-qwen | The Qwen4 plugin calls the name, but Quicksilver does not export it or the SDK wrapper does not delegate it. Review it before the model ships. |
| retain-native | Keep the existing exports. In `scope.py` output, the `turbonax_files` and `sdk_direct` columns show which rows have TurboNAX references, SDK references or neither. Check external C callers before you consider a removal. |
| inference-extension | Native entry points with targeted Metal tests. |
| next-model | An inference name that a later model may need. Quicksilver does not export it yet. |
| mlx-non-llm | Leave FFT, general linear algebra, signal windows and training transforms with upstream MLX for non-LLM callers. This is a candidate list, not automatic dispatch. |
| defer | No demonstrated Qwen4 need. Leave unimplemented for now. Includes container helpers, additional indexing, model I/O, distributed execution and the other convolutions. Revisit by workload. |
| outside-metal | CUDA-specific APIs stay outside the Metal plan. |

Quicksilver also exports local extensions outside the upstream manifest. [check-mlx-abi.sh](../scripts/check-mlx-abi.sh#L55-L56) lists them: `mlx_slice_update_inplace` and `mlx_empty`. Protect them as you protect the `protect-qwen` rows.

## Qualifying a model

Build the model. Then run the checker on its compiled objects, archives, libraries or executables.

```sh
python3 scripts/abi/check-model.py --exports-lib zig-out/lib/libquicksilver.dylib path/to/model.o
```

[check-model.py](../scripts/abi/check-model.py) prints `missing native <name>` for each link-time `mlx_*` reference that the library does not export. The checker fails closed on missing tools, source files as input, binaries with no `mlx_*` symbols and dynamic-loader symbols. It does not see runtime name lookups inside other libraries. You must review aliases, wrapper branches, inline tests and indirect dispatch separately. Run the native checks below before you approve a new use. Keep the Qwen4 plugin and its existing optimized paths independent of these additions.

The SDK wrapper returns an explicit error for some names in [zero-MLX mode](QWEN4-PORT.md#where-the-switch-lives). An on-demand `scope.py` scan reports those names in its `sdk_rejects_zero_mode` column; this repository does not check in or assert a scan result. Keep explicit failures visible. A rejected `mlx_load_safetensors` call agrees with the port's native weight source.

## Fallback rules for this API

The [Metal backend policy](QWEN4-PORT.md#metal-backend-policy) owns the fallback rule. This page adds four rules for callers of the `mlx_*` API:

- An unsupported name alone never authorizes fallback.
- For a non-LLM operation such as a standalone FFT, the existing MLX host owns the inputs, call, stream and outputs.
- If a future LLM needs a name from the `mlx-non-llm` candidate list, promote that use to native review.
- Do not send Quicksilver-owned handles into upstream functions, and do not switch providers inside a captured graph.

Inside Quicksilver, the `mlx_*` exports and the native operations call the same [backend vtable](ARCHITECTURE.md#layer-1-multi-backend-hardware-abstraction-layer-packagesquicksilver-corebackend). [ARCHITECTURE.md](ARCHITECTURE.md#one-image-one-set-of-c-globals) explains why a handle stays with the backend that created it.

## Evidence and limits

`scripts/abi/scope.py` prints an on-demand TSV to standard output with one row for each pinned MLX-C header manifest name and the columns `symbol`, `action`, `sdk_direct`, `sdk_rejects_zero_mode`, `qwen_files`, and `turbonax_files`. Run it against external Qwen4 plugin and TurboNAX checkouts with the command below.

```sh
python3 scripts/abi/scope.py <plugins-checkout>/plugins/qwen4_hint8 <turbonax-checkout>
```

The scan counts direct Zig calls through `mlx.` and `qs_mlx.` in the plugin sources. It also finds wrapper delegation (`sdk_direct`), explicit refusals (`sdk_rejects_zero_mode`) and TurboNAX references (`turbonax_files`). For the `qwen_files` column, the scan skips test files, the SDK wrapper, host Metal launch and bridge internals. Inline tests and inactive paths can still appear. Indirect dispatch, aliases and runtime frequencies need tracing. The `turbonax_files` column covers the whole library, including code outside Qwen4. A `-` in `qwen_files` or `turbonax_files`, or a `0` in `sdk_direct` or `sdk_rejects_zero_mode`, means that the scan found no matching pattern.

## Native verification

Run `python3 scripts/abi/parity.py --print` to print the per-symbol test map and find the test sources and parity cases for each export. No end-to-end Qwen4 receipt is in this repository. The logs of the [2026-12-15 local run](QWEN4-PORT.md#2026-12-15-local-run) are not in this repository. Earlier local logs from the Qwen4 port showed one build that diverged with the precompiled graph and matched with it disabled. Record the build and flags with each parity claim. Equal text hashes do not show logit equivalence. A change to the model or the dispatch settings needs a new comparison run.
