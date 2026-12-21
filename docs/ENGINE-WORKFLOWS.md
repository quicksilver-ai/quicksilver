# Two ways to bring an LLM engine to Quicksilver

1. Relink an existing MLX-C engine. Compare its imports with the pinned ABI and check that the chosen backend implements its operations. Keep the engine source unchanged where the compatibility matrix permits.
2. Build a new engine on Quicksilver's high-level LLM operations. The engine owns model loading, tokenization and generation policy. It can use the same projections, normalization, attention and KV operations as the MLX-C path.

```text
MLX-C engine -> ABI entrypoint --+
                                 +-> shared operations -> backend vtable -> device
Native LLM engine --------------+          ^                    ^
                                           |                    |
Device profile -> serving recipe -> engine options and kernel selection
```

A serving recipe describes how to run a model on a specific device, including engine options (`serve.engine_options`) once an engine owns them. Keep device tuning out of the engine's hardcoded defaults. For example, [`recipes/cuda/sm86-rtx-3090.yaml`](../recipes/cuda/sm86-rtx-3090.yaml) matches the RTX 3090 target; `cuda_rms_threads` is refused as an engine option until an engine owner lands (see [QuickCUDA README](../packages/backends/quickcuda/README.md#linux-and-wsl-integration)). A nonmatching card retains the generic `max:256` launch formula. These thresholds need performance measurements before becoming a default.

## Acceptance

Run both entrypoints on identical inputs and verify outputs, synchronization and readback. Repeat with the generic recipe and a device-specific recipe. Record the effective engine options and selected kernel, verify offline lock resolution and reject unknown or malformed options. For a full engine, compare prompt tokens, generated IDs and logits with a pinned reference. Publish support per operation, dtype and device. An installed plugin alone cannot establish model support.

## Delivery tracks

- [CUDA execution backend](CUDA-BACKEND-EPIC.md) · [Issue #110](https://github.com/quicksilver-ai/quicksilver/issues/110)
- [Native LLM interface](LLM-INTERFACE-EPIC.md) · [Issue #111](https://github.com/quicksilver-ai/quicksilver/issues/111)
- [MLX-C ABI compatibility](MLX-COMPAT-EPIC.md) · [Issue #112](https://github.com/quicksilver-ai/quicksilver/issues/112)
- [CUDA client compatibility](CUDA-COMPAT-EPIC.md) · [Issue #113](https://github.com/quicksilver-ai/quicksilver/issues/113)
- [HIP client compatibility](HIP-COMPAT-EPIC.md) · [Issue #114](https://github.com/quicksilver-ai/quicksilver/issues/114)
- [ROCm library compatibility](ROCM-COMPAT-EPIC.md) · [Issue #116](https://github.com/quicksilver-ai/quicksilver/issues/116)
- [Vulkan compute compatibility](VULKAN-COMPAT-EPIC.md) · [Issue #117](https://github.com/quicksilver-ai/quicksilver/issues/117)
- [RDNA device and kernel compatibility](RDNA-COMPAT-EPIC.md) · [Issue #118](https://github.com/quicksilver-ai/quicksilver/issues/118)

The CUDA execution backend comes first. CUDA, HIP, ROCm and Vulkan client compatibility are future work. RDNA is a hardware target. AMD changes stay isolated until hardware qualification.
