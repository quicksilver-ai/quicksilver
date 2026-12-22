# QuickCUDA RMSNorm

**Status:** backend package README for quicksilver-ai/quicksilver main, checked against ded921f7 (the `QS_TRACE_CUDA` sentence against cc360cf3) on 2026-12-21. CUDA is deferred ([scope](../../../docs/EPIC.md#scope)). We checked the overview link against 994d1177 on 2026-12-22.

The [backend plugin overview](../README.md) lists every in-tree backend package and shows the install, load and run flow in a [diagram](../../../docs/diagrams/backend-plugins.svg).

From this directory on a 64-bit Windows or Linux host with Python 3.9+, a
CUDA Toolkit with NVRTC and a compatible NVIDIA driver, run

```sh
python smoke.py --require-3090
```

Select the card as CUDA ordinal zero. On Windows the runner looks under
`CUDA_PATH/bin`. Use `--nvrtc <absolute-library-path>` to override discovery.
No Python packages or Zig build are needed for this source-tree check.

The default input is the shared `src/cuda/rmsnorm.cu`. To exercise the Zig plugin export,
pass `--plugin <absolute-library-path>` pointing to a rebuilt QuickCUDA library.
`qs_quickcuda_rmsnorm_f32_source()` returns a borrowed NUL-terminated source
string valid until unload. The Linux backend uses the same kernel through ops.rmsNorm.

NVRTC compiles for compute_86. The driver launches `qs_rms_norm_f32` with one
256-thread block per row, contiguous float32 input and output matrices, a
shared float32 weight vector, and a by-value block of four 32-bit fields (rows, width,
float32 epsilon, weighted flag). The BF16 entrypoint uses the same slots with BF16
storage and FP32 arithmetic. Without weights, slot 1 aliases the input and the
weighted flag is zero. The Python FP32 check compares all five rows for each of five widths
against a CPU reference with tolerance `2e-6 + 2e-5 * abs(expected)`.
Any CUDA error, nonfinite result or failed comparison exits nonzero.

Hosted CI runs `--compile-only`, which checks PTX generation and the entry
symbol without loading a driver. GPU validation requires the numerical run above.

## Linux and WSL integration

From the repository root, expose the CUDA driver and NVRTC on the library search path. Use Zig 0.17.1 and Quickpack 0.6.0.

```sh
zig build quickcuda
zig test src/cuda_driver_test.zig -lc --test-filter "CUDA driver:"
```

`ops.rmsNorm` runs this CUDA source in the `fast_lossless` math order. `mlx_fast_rms_norm` always runs MLX's order, which this milestone does not support, so it refuses on CUDA. The optional serving recipe [`recipes/cuda/sm86-rtx-3090.yaml`](../../../recipes/cuda/sm86-rtx-3090.yaml) matches the RTX 3090 target. Until an engine-options owner lands, `serve.engine_options` and `Open.options_json` refuse `cuda_rms_threads`. `libquicksilver` still accepts `QPK_SETTING_CUDA_RMS_THREADS`. The generic launch uses 256 threads (`max:256`). To log the CUDA device name, the RMSNorm kernel name, the row width and the thread count when the runtime encodes RMSNorm, set `QS_TRACE_CUDA=1`. [ENVIRONMENT.md](../../../docs/ENVIRONMENT.md) gives the values of both variables.

CUDA command buffers cannot commit yet, so these kernels do not run through the runtime ([backend status](../../../docs/ARCHITECTURE.md#backend-status)). This milestone selects a CUDA kernel for two operations. The first is row-contiguous FP32 and BF16 RMSNorm (`ops.rmsNorm`, default math order only). The second is the BF16 fused gate and up activation (`fusedGateUp` in `src/ext/llm.zig`, SwiGLU or GeGLU). Every other operation returns `UnsupportedOperation` on CUDA. MLX reduction order for RMSNorm, cross-stream waits, pinned buffers, graph replay and a full Bonsai decode are outside this milestone. CUDA support in this package is an execution backend. No CUDA client API is required by the engine.
