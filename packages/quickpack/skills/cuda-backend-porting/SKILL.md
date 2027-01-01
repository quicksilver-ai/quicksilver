---
name: cuda-backend-porting
description: >-
  Work on the NVIDIA CUDA backend of Quicksilver (`packages/quicksilver-core/backend/cuda.zig`,
  `packages/backends/quickcuda`): run-time `dlopen` of `libcuda.so.1` and
  NVRTC, error reporting through `lastError`, kernel compilation and math
  modes, determinism and CPU-reference checks, and the build, driver-test and
  smoke commands.
---

# CUDA Backend Guide

Use this skill when you change the CUDA backend (`packages/quicksilver-core/backend/cuda.zig`, `packages/quicksilver-core/backend/cuda_api.zig`), the plugin `packages/backends/quickcuda`, or a CUDA kernel of an operation.

The backend runs on 64-bit Linux. Only two operations have a CUDA kernel: `rmsNorm` (`packages/quickgroup-ops-host/src/rmsnorm.cu`) and `fusedGateUp` (`packages/quickgroup-llm-host/src/fused_gate_up.cu`). All other operations return `UnsupportedOperation`. The backend cannot run a model yet. See `packages/backends/quickcuda/README.md`.

---

## 1. Driver and NVRTC Loading

1. **No link-time dependency on `libcuda` or `libnvrtc`.**
   - `cuda_api.open` loads the library with `dlopen`, and `cuda_api.bind` resolves every field of a function table with `dlsym`.
   - The driver library is `libcuda.so.1`. NVRTC is `libnvrtc.so.12`, `libnvrtc.so.13` or `libnvrtc.so`, in that order.
   - The bound driver functions are the fields of `cuda_api.Driver`. The NVRTC functions are the fields of `cuda_api.Compiler` and `cuda_api.CubinCompiler`.
   - If the library lacks one field, `bind` fails with `UnsupportedOperation` ("Missing CUDA symbol"). A new field therefore makes the whole table fail on a driver without that function.
2. **Check every `CUresult`.**
   - Wrap each driver and NVRTC call in `check(status, "<name>", err)`. It returns `err` and stores `<name> failed (<status>)` in a thread-local message.
   - `cuda_api.lastError` returns that message. Callers read it with `quicksilver.device.lastErrorFor(device.vt)` (`packages/quicksilver-core/device.zig`).
   - A failed command buffer also reports the name from `cuGetErrorName`.
   - An NVRTC compile error returns `PipelineCompileFailed` with the NVRTC log in the message.

---

## 2. Compiling Kernels

1. **Languages.** `dev.compileKernel(lang, source, name, mode)` accepts:
   - `.cuda_c`: NVRTC compiles the source to PTX for `compute_<major><minor>` of the device, then the driver loads it.
   - `.ptx` and `.cubin`: prebuilt images. A cubin must be a 64-bit CUDA ELF file (`checkCubin`). Loaded cubins are shared by SHA-256 digest.
   - Any other language returns `UnsupportedOperation`.
2. **Math modes** (`packages/quicksilver-core/backend/math_mode.zig`, target `.nvrtc`):
   - `.precise`: `--fmad=false --prec-div=true --prec-sqrt=true --ftz=false -DQS_REQUIRE_PRECISE=1`.
   - `.fast`: `--use_fast_math -DQS_FAST_MATH=1`.
   - `.mlx_safe` and `.mlx_stock` are Metal-only. CUDA refuses them with `UnsupportedOperation`.
   - Prebuilt PTX and cubins load only in `.fast` (`MathMode.forbidsPrebuilt`). In any other mode they fail with `PipelineCompileFailed`.
3. **Kernel arguments.** On load, the backend reads each parameter size with `cuFuncGetParamInfo`. It refuses missing or undersized bindings before a launch.

---

## 3. Numerics and Checks

1. **Numerics** (`kernel-port-numerics`):
   - Only `.precise` passes `--fmad=false`. In `.fast`, expect FMA contraction.
   - Watch `__bfloat16` rounding points, warp-shuffle reduction order and NaN handling in `fmaxf` / `fminf`.
2. **Determinism.** A served kernel uses no nondeterministic float atomics (`AGENTS.md`, section 3, item 6). Use fixed-order reductions or direct stores (`perf-lens-determinism-parity`).
3. **CPU reference.** Compare each CUDA kernel with a CPU result, as `smoke.py` and `zig build cuda-driver-test` do.
4. **Speed.** Before you swap or delete a served kernel, time every served range: decode (`M=1`), speculative verify (`M=2..8`), prompt tails (`M=9..16`) and prefill (`M=64..4096+`) (`AGENTS.md`, section 3, item 6). Check the GPU clocks first (`perf-lens-platform-state`).

---

## 4. Build and Smoke Commands

```sh
# Build the quickcuda plugin into zig-out/lib (no GPU needed)
zig build quickcuda -Doptimize=ReleaseFast -Dprecompile-metal=false

# Live driver test: memory, copies, compilation and kernel runs (Linux, NVIDIA GPU, CUDA Toolkit)
zig build cuda-driver-test -Dprecompile-metal=false

# Compile rmsnorm.cu with NVRTC and compare it with the CPU (GPU with compute capability 8.6 or newer)
python3 packages/backends/quickcuda/smoke.py
# Compile only, no GPU: --compile-only. Name the NVRTC library: --nvrtc <file>
```

Related: `quickbackend-authoring`, `kernel-port-numerics`, `kernel-port-speed`, `perf-lens-platform-state`, `perf-lens-determinism-parity`.
