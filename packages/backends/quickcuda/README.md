# quickcuda

quickcuda is the backend for NVIDIA GPUs, on 64-bit Linux. It can open the GPU, use its memory and compile kernels, but it cannot run them yet. So it cannot run a model.

## When to use it

Use it only to work on the backend itself. The project does not plan new work on CUDA at the moment ([scope](../../../docs/EPIC.md#scope)).

## Install with `qpk`

### 1. Install `qpk`

Install [`qpk`](../../quickpack/README.md#install) with Homebrew or the signed installer script:

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script (verifies SHA256SUMS.sig against the pinned key)
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

### 2. Add `backend:cuda` to a `qpk` project

On a 64-bit Linux host with an NVIDIA GPU:

```sh
qpk add backend:cuda
qpk install
```

Without a version pin, `qpk` tracks `main`. On a machine without an NVIDIA GPU, `qpk add backend:cuda` stops with `NoUsableBackend`.

## Check one kernel on your GPU

The script [smoke.py](smoke.py) compiles one kernel and runs it with CUDA directly, without Quicksilver. It compares the result with the CPU. You need Python 3, the NVIDIA driver, the CUDA Toolkit and a GPU with compute capability 8.6 or newer, such as an RTX 3090. On an older GPU, the script stops with `Unexpected device on ordinal 0`.

The library `libnvrtc.so` must be on the library path. The script also works on Windows, if `CUDA_PATH` is set.

```sh
cd packages/backends/quickcuda
python3 smoke.py
```

For each of five sizes it prints a line that starts with `PASS`. With `--compile-only` it needs the CUDA Toolkit but no GPU. With `--nvrtc <file>` you name the NVRTC library yourself.

## Build it

Run this in the repository root:

```sh
zig build quickcuda -Doptimize=ReleaseFast -Dprecompile-metal=false
```

This writes the plugin `libquickcuda` to `zig-out/lib`. The [backend overview](../README.md#example) has a program that loads it. On a computer without an NVIDIA GPU it prints:

```text
cuda (plugin): UnsupportedOperation
```

## What works

| Part | State |
| --- | --- |
| Open the GPU, read its name and memory | Works |
| Reserve GPU memory, copy data to and from it | Works |
| Compile CUDA source with NVRTC | Works |
| Run a kernel through the runtime | Fails when you submit it: `UnsupportedOperation` with the built-in backend, `CommandBufferCommitFailed` with the plugin |

Two operations already have a CUDA kernel: `rmsNorm` in [packages/groups/ops/src/ops.zig](../../groups/ops/src/ops.zig), and `fusedGateUp` in [packages/groups/llm/src/llm.zig](../../groups/llm/src/llm.zig). They fail when you submit them. All other operations return `UnsupportedOperation` at once.

## Main files

| File | What it holds |
| --- | --- |
| [src/backend/cuda.zig](../../../src/backend/cuda.zig) | The backend. |
| [rmsnorm.cu](../../groups/ops/src/rmsnorm.cu), [fused_gate_up.cu](../../groups/llm/src/fused_gate_up.cu) | The two kernels. |
| [src/plugin.zig](src/plugin.zig) | Exports the backend as a plugin. |

## Errors

| Error | What to do |
| --- | --- |
| `UnsupportedOperation` when you open the GPU | The program did not find the driver `libcuda.so.1` or a GPU. Install the driver. |
| `UnsupportedOperation` later | The backend does not have this operation, or the built-in backend did not find `libnvrtc.so`. Install the CUDA Toolkit, or use Metal. |
| `PipelineCompileFailed` | The source of a kernel has an error. With the plugin, it can also mean that the program did not find `libnvrtc.so`. `quicksilver.device.lastErrorFor(device.vt)` returns the message of the compiler. |

## Test and dependents

`zig build cuda-driver-test` checks memory, copies and compilation. It needs an NVIDIA GPU and the CUDA Toolkit on Linux. CI builds and loads the plugin and compiles kernels, but it has no NVIDIA GPU.

It needs the Quicksilver runtime. The recipe [sm86-rtx-3090.yaml](../../../recipes/cuda/sm86-rtx-3090.yaml) matches the RTX 3090.
