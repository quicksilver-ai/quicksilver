# Two ways to bring an LLM engine to Quicksilver

**Status:** design overview for quicksilver-ai/quicksilver main, checked against d69de523 on 2026-12-21 (delivery tracks against b1cdfb51). "We" is the Quicksilver maintainers. We checked the routes sentence, the tokenization sentence, and the kernel choice and engine options paragraph against da63d42b on 2026-12-22, and the NAX condition against a2c35ba3 (`naxEligible` in `packages/quickdevice/src/capability.zig`).

Quicksilver accepts an LLM engine by two routes. An existing MLX-C engine can relink against the partial `mlx_*` C ABI of `libquicksilver`. A new engine can build on the native LLM interface, `quickllm.llm` (`packages/quickllm/src/llm.zig`). The native route calls the operations in `packages/quickgroup-ops-host/src/ops.zig` and the fused operations in `packages/quickgroup-llm-host/src/llm.zig`. The `mlx_*` route runs MLX's own kernels (`packages/quickmlx/src/stock_*.zig`) and calls `ops.zig` only for a few helpers, such as argmax along an axis. Both call the backend through `backend.VTable`. [ARCHITECTURE.md](ARCHITECTURE.md#backend-status) gives the status of each backend.

1. Relink an existing MLX-C engine. Compare its imports with the pinned `mlx-c` headers, and check that the chosen backend implements its operations. Keep the engine source unchanged where the partial ABI covers its calls. `packages/quickmlx/src/exports.zig` lists the `mlx-c` names that `libquicksilver` exports. `packages/quickmlx/src/c_abi.zig` also exports `mlx_slice_update_inplace`, `mlx_empty` and the `qs_mlx_*` extensions. [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) records its coverage, and [METAL-EPIC.md](METAL-EPIC.md#mlx-c-compatibility-gate) records the gap.
2. Build a new engine on `quickllm.llm`. The engine owns model loading and token sampling. It uses the same projection, normalization and attention operations as the MLX-C route. When `qsrv` serves the engine, `qsrv` tokenizes the prompt and passes token IDs (`Request.prompt` in [engine_abi.zig](../packages/quickengine/src/engine_abi.zig)).

```text
MLX-C engine ------> mlx_* C ABI -------+
                                        +--> operations --> backend VTable --> device
Native LLM engine -> quickllm.llm -----+

Device profile --> serving recipe (qsrv) --> engine options (Open.options_json)
```

The operations choose each kernel from the backend kind, the device's capabilities, the math order and the tensor shapes and dtypes. One capability is support for the NAX (Neural Accelerator) matrix units, which need an Apple M5 or later GPU and macOS 26.2 or later (`DeviceInfo.supportsNax` in `packages/quicksilver-core/backend/backend.zig`). A [serving recipe](#terms) does not choose kernels. It describes how `qsrv` runs a model on one device. Its [engine options](#terms) (`serve.engine_options`) reach the engine as `Open.options_json`. A string option that starts with `./` or `../` names a path relative to the recipe file. `qsrv` resolves it to a canonical absolute path. If that path does not exist, `qsrv` refuses the recipe (`error.RelativePathMissing` in [recipes.zig](../packages/quickserve/src/recipes.zig)). Other strings stay as written. For example, `draft: ./draft.bin` becomes an absolute path, and `draft: draft.bin` stays `"draft.bin"`. The `quickengine` package exports the copy-out engine initializer `qs_engine_plugin_init_v2`; its `QsModelVtable` wrapper accepts only the key `prompt_logits_dump` in `Open.options_json` and refuses every other key (`validateOpenJsonFields` in [runtime.zig](../packages/quickengine/src/runtime.zig)). Model engines that accept open-time options declare them once in a `quickengine.OptionSpec` table and export the optional copy-out symbol `qs_engine_options_schema_v1` ([quickengine.h](../packages/quickengine/include/quickengine.h), [packages/quickengine/README.md](../packages/quickengine/README.md#engine-options), [QUICKPACK-AUTHORING.md](QUICKPACK-AUTHORING.md#engine-options-schema-contract-qs_engine_options_schema_v1)). `qpk inspect` surfaces `qs_engine_options_schema_v1`, `qsrv recipe help` prints the declared options with recipe/flag provenance without loading weights, and `qsrv` (the server) and `qsrv bench` validate merged `serve.engine_options` + `--engine-options` before loading the tokenizer or model weights. Keep device tuning out of the engine's hard-coded defaults.

For example, [`recipes/cuda/sm86-rtx-3090.yaml`](../packages/quickserve/recipes/cuda/sm86-rtx-3090.yaml) matches the RTX 3090. `qsrv` refuses `cuda_rms_threads` as an engine option until an engine owns it.

## Acceptance

1. Run both routes on the same inputs. Check outputs, synchronization and readback.
2. Repeat with the [base configuration (no recipe)](EPIC.md#shared-boundary) and a tuned recipe.
3. Record the effective engine options and the selected kernel.
4. Check offline lock resolution, and reject unknown or malformed options.
5. For a full engine, compare prompt tokens, generated token IDs and logits with a pinned reference, such as stock MLX.
6. Publish support per operation, dtype and device.

The [shared boundary rules](EPIC.md#shared-boundary) say what evidence each claim needs.

## Delivery tracks

- [CUDA execution backend](CUDA-BACKEND-EPIC.md) · [Issue #110](https://github.com/quicksilver-ai/quicksilver/issues/110)
- [Native LLM interface](LLM-INTERFACE-EPIC.md) · [Issue #111](https://github.com/quicksilver-ai/quicksilver/issues/111)
- [MLX-C ABI compatibility](MLX-COMPAT-EPIC.md) · [Issue #112](https://github.com/quicksilver-ai/quicksilver/issues/112)
- [CUDA client compatibility](CUDA-COMPAT-EPIC.md) · [Issue #113](https://github.com/quicksilver-ai/quicksilver/issues/113)
- [HIP client compatibility](HIP-COMPAT-EPIC.md) · [Issue #114](https://github.com/quicksilver-ai/quicksilver/issues/114)
- [ROCm library compatibility](ROCM-COMPAT-EPIC.md) · [Issue #116](https://github.com/quicksilver-ai/quicksilver/issues/116)
- [RDNA device and kernel compatibility](RDNA-COMPAT-EPIC.md) · [Issue #118](https://github.com/quicksilver-ai/quicksilver/issues/118)

The [project scope](EPIC.md#scope) says which tracks are active and which are deferred. RDNA is a hardware target. `qpk` refuses the AMD backends in this release (`qpk_shorthand_supported` in `packages/quickdevice/src/backend_catalog.zig`). Their operations return `UnsupportedOperation` until hardware qualification.

## Terms

| Term | Meaning |
| --- | --- |
| MLX-C engine | An engine written against the `mlx-c` C API. |
| Serving recipe | A YAML file under `recipes/<backend>/` that `quickdevice` selects for a device profile and `qsrv` applies. |
| Device profile | The hardware facts that `quickdevice` probes (`DeviceProfile` in `packages/quickdevice/src/profile.zig`). |
| Engine options | A JSON object that `qsrv` passes to the engine when it opens a model. |
| Base configuration | A run with no recipe, so the runtime uses its defaults. |
