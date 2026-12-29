---
name: cuda-backend-porting
description: >-
  Port, wire, and optimize NVIDIA CUDA kernels and CUDA Graphs in Quicksilver
  and downstream engines: zero-link-dep `dlopen("libcuda.so.1")` / NVRTC
  loading, CUDA Graph capture and steady-state decode replay, stream/event
  discipline, `ptxas`/`nvdisasm`/`ncu` forensics, and cross-backend bit-exact
  parity across Metal, CUDA, and CPU.
---

# CUDA Backend, Kernel & Graph Porting Guide

Use this skill when implementing or optimizing CUDA kernels, executors, or KGDAG CUDA lowering in `quicksilver` (`src/backend/cuda.zig`, `packages/backends/quickcuda`) or downstream model engines on Linux NVIDIA GPUs (`sm_86` through `sm_120+`).

---

## 1. Driver, NVRTC & Probing Discipline

1. **Zero compile-time link dependency on `libcuda` / `libnvrtc`**:
   - Dynamically resolve `libcuda.so.1` (driver API: `cuInit`, `cuDeviceGet`, `cuDeviceGetAttribute`, `cuDeviceTotalMem_v2`, `cuCtxCreate`, `cuModuleLoadDataEx`, `cuLaunchKernel`, `cuStreamBeginCapture`, `cuGraphInstantiate`, `cuGraphLaunch`) and `libnvrtc.so` (runtime compile) at runtime via `dlopen` + `dlsym`.
   - Always check `CUresult != CUDA_SUCCESS` and surface `cuGetErrorName` / `cuGetErrorString` through `lastError` — never ignore driver return codes.
2. **Prebuilt PTX / CUBIN vs NVRTC**:
   - Compile kernels for the active device's `sm_<major><minor>` (or ship PTX + CUBIN with matching `-arch=sm_XX`) and cache compiled `CUmodule` / `CUfunction` handles at model open time (`rt_jit == 0` during serving).
   - Never trigger NVRTC compilation on the first decode token or inside a captured CUDA Graph.
3. **VRAM & pinned-memory budgeting**:
   - Allocate persistent activation/KV/scratch arenas once at load time (using a phase-overlay `BufferPlan` so non-overlapping layers reuse the same VRAM addresses).
   - Never read host-pinned/GTT memory repeatedly across workgroups in a GEMM/GEMV; stage once into device VRAM (`perf-lens-memory-hierarchy`).

---

## 2. CUDA Graph Capture & Replay Rules

CUDA Graphs eliminate per-kernel host launch overhead in latency-sensitive decode (`M=1`) and speculative verify (`M=2..8`):

1. **Capture boundary**:
   - Capture the full steady-state step (every layer + norm + attention + MoE + LM head + argmax) on a dedicated non-default `CUstream` (`cuStreamBeginCapture(..., CU_STREAM_CAPTURE_MODE_RELAXED)` -> `cuStreamEndCapture` -> `cuGraphInstantiate`).
   - **Zero host syncs, zero dynamic `cuMemAlloc`/`cuMemFree`, and zero host-dependent branching** inside the captured region.
2. **Dynamic step parameters without re-capture**:
   - Pass mutable per-step scalars (`token_id`, `kv_pos`, `seq_len`, `kv_len`) through a small device-resident parameter struct updated via a single `cuMemcpyHtoDAsync` into fixed device memory BEFORE `cuGraphLaunch`, so the graph topology and kernel argument pointers stay constant across every token!
   - When sequence length crosses a bucket boundary or grid geometry must change (e.g., split-KV partitions), cache one graph per bucket/regime rather than re-capturing per token.
3. **Multi-token & speculative verify alignment**:
   - Capture separate graphs per regime (`M=1` decode, `M=K` speculative verify, draft step) and verify that KV positions, recurrent state pointers, and catch-up tokens stay strictly aligned when switching between chunked prefill, verify, and decode.
   - Always test `cuGraphDestroy` / `cuGraphExecDestroy` cleanly on engine `close()` and slot reset.

---

## 3. Numerics, Parity & Forensics

1. **Numerics (`kernel-port-numerics`)**:
   - Watch `--use_fast_math` vs default IEEE FMA (`__fmaf_rn`), `expf`/`rsqrtf` precision, `__bfloat16` rounding points, warp shuffle reduction order (`__shfl_xor_sync(0xffffffff, ...)`), and NaN propagation in `fmaxf`/`fminf`.
   - Never use nondeterministic float `atomicAdd` in served inference paths; use deterministic reductions or sorted/direct stores (`perf-lens-determinism-parity`).
2. **Compiler & hardware forensics**:
   - Compile with `-Xptxas=-v` (or NVRTC `--ptxas-options=-v` / `cuModuleLoadDataEx` JIT info log) to verify **0 bytes spill stores/loads**, register count per thread, and shared memory usage (`perf-lens-occupancy`).
   - Disassemble hot loops with `nvdisasm` / `cuobjdump -sass` to verify vectorized `LDG.E.128` / `STG.E.128`, tensor-core `HMMA`/`IMMA`/`MMA` density, and zero unexpected local-memory (`LDL`/`STL`) traffic.
   - Profile end-to-end timelines with `nsys` (launch bubbles, host syncs, graph replay gaps) and kernel rooflines with `ncu` (SOL SM %, SOL DRAM %, L2 hit rate, warp stall reasons).
3. **Full-range verification**:
   - Check bit-exact / tolerance-pinned parity against the reference engine on single-token, multi-chunk prefill, speculative verify, and multi-request repeat runs (`qsrv kl-eval` + repeated greedy SHA).
   - Measure all regimes (`M=1`, `M=2..8`, `M=9..16`, `M=64..16384+`) under verified full GPU clocks (`perf-lens-platform-state`).

---

## 4. Quicksilver CUDA Build & Smoke Commands

```sh
# Cross-platform compile of quickcuda plugin (does not require GPU to build)
zig build quickcuda -Doptimize=ReleaseFast -Dprecompile-metal=false

# Live CUDA driver + NVRTC + kernel execution suite (Linux + NVIDIA GPU + CUDA Toolkit)
zig build cuda-driver-test -Dprecompile-metal=false

# Standalone NVRTC kernel smoke test
python3 packages/backends/quickcuda/smoke.py
```

Related: `quickbackend-authoring`, `kgdag-architecture`, `kernel-port-numerics`, `kernel-port-speed`, `perf-lens-platform-state`, `perf-lens-occupancy`.
