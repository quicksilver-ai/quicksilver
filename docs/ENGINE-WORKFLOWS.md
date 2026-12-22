# Two ways to bring an LLM engine to Quicksilver

**Status:** design overview for quicksilver-ai/quicksilver main, checked against d69de523 on 2026-12-21.

Quicksilver accepts an LLM engine by two routes. An existing MLX-C engine can relink against the partial `mlx_*` C ABI of `libquicksilver`. A new engine can build on the native LLM interface, `quicksilver.llm` (`src/llm.zig`). Both routes call the same operations (`src/ops.zig`, `src/ext/llm.zig`), and the operations call the backend through `backend.VTable`. [ARCHITECTURE.md](ARCHITECTURE.md#backend-status) gives the status of each backend.

1. Relink an existing MLX-C engine. Compare its imports with the pinned `mlx-c` headers, and check that the chosen backend implements its operations. Keep the engine source unchanged where the partial ABI covers its calls. `src/mlx_compat/exports.zig` owns the exported set, [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) records its coverage, and [METAL-EPIC.md](METAL-EPIC.md#mlx-c-compatibility-gate) records the gap.
2. Build a new engine on `quicksilver.llm`. The engine owns model loading, tokenization and token sampling. It uses the same projection, normalization, attention and KV operations as the MLX-C route.

```text
MLX-C engine ------> mlx_* C ABI -------+
                                        +--> operations --> backend VTable --> device
Native LLM engine -> quicksilver.llm --+

Device profile --> serving recipe (qsrv) --> engine options (Open.options_json)
```

The operations choose each kernel from the backend kind, the math order and the tensor shapes and dtypes. A serving recipe does not choose kernels. It describes how `qsrv` runs a model on one device. Its engine options (`serve.engine_options`) reach the engine as `Open.options_json`. String values starting with `./` or `../` resolve against the recipe file's directory to canonical absolute paths, while bare values stay plain strings (for example, `draft: ./draft.bin` resolves to a file path, whereas `draft: draft.bin` stays `"draft.bin"`). Keep device tuning out of the engine's hard-coded defaults.

For example, [`recipes/cuda/sm86-rtx-3090.yaml`](../recipes/cuda/sm86-rtx-3090.yaml) matches the RTX 3090. `qsrv` refuses `cuda_rms_threads` as an engine option until an engine owns it ([QuickCUDA README](../packages/backends/quickcuda/README.md#linux-and-wsl-integration)).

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
- [Vulkan compute compatibility](VULKAN-COMPAT-EPIC.md) · [Issue #117](https://github.com/quicksilver-ai/quicksilver/issues/117)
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
