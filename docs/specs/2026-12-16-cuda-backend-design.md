# CUDA through Quicksilver's existing GPU backend

**Status:** deferred by the 2026-12-21 [scope](../EPIC.md#scope). This design is kept as a record, and no new work starts.

GPU clients use the existing high-level API or MLX-C entrypoints. Device.initBackend(.cuda) selects the registered backend or the built-in CUDA vtable. The QuickCUDA package registers that same vtable. Keep the backend ABI unchanged. The current MLX default-device setter tracks CPU versus GPU only. Resolve the concrete backend when creating the GPU context.

## First milestone

Implement device lifetime, streams, buffer transfers and CUDA C kernel compilation and launch behind src/backend/cuda.zig. Load the CUDA driver and NVRTC on demand on Linux under WSL. Preserve macOS defaults. Use the existing kernel source selection and command encoder. Keep launch parameters alive through submission and surface encoding failures on commit. Reject invalid bounds, missing libraries, unsupported memory domains and unsupported operations explicitly. Synchronize before releasing resources in flight.

Exercise FP32 RMSNorm from the existing high-level API on a CUDA test host. Route supported mlx_fast_rms_norm inputs through the same dispatch once GPU context creation works. Keep the existing Metal path. A standalone kernel launch cannot qualify either path.

## Verification and later scope

Compare aligned and tail widths, multiple rows and zero inputs with a CPU oracle. Exercise bad shapes, missing drivers, repeated creation and teardown, and failure propagation. Check that output came from the selected GPU. Run Metal regressions before merge. A Python or CLI reference may supply expected values only.

Bonsai Q2_0 projections, attention, recurrent state and token parity require subsequent work. Record a fixed GGUF digest and tokenizer, compare prompt tokens, logits and greedy decode to the pinned llama.cpp reference. Defer a custom runner until the shared operations cover a decode step. A future runner owns model loading, tokenization and sampling and uses the existing API for compute.

## RTX 3090 recipe

Keep a generic CUDA implementation for each supported operation. [`recipes/cuda/sm86-rtx-3090.yaml`](../../recipes/cuda/sm86-rtx-3090.yaml) matches the RTX 3090 target; `cuda_rms_threads` is refused in `serve.engine_options` and `Open.options_json` until an engine-options owner lands (see [QuickCUDA README](../../packages/backends/quickcuda/README.md#linux-and-wsl-integration)). Match vendor NVIDIA, endpoint cuda, chip NVIDIA GeForce RTX 3090 and GPU family sm86 using the observed device profile. Compute capability alone also matches other cards. A missing or different profile keeps the generic `max:256` formula. Explicitly test a 3080, a 3090 Ti and an unknown device as negative controls.

The high-level op and MLX-C callers both reach ops.rmsNorm. Resolve the implementation through KernelBundle and apply geometry when encoding the launch. Keep launch arguments and numerical semantics identical. For future external replacements bind the pipeline cache to the resolved content digest and device. Report selected provenance and reject unknown or malformed engine options before dispatch. Check generic and specialized outputs on the same inputs, exercise offline replay and rollback, and demonstrate the actual selected kernel in the trace. Tune only after correctness gates pass.
