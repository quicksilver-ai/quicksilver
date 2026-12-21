# Quicksilver Architecture and ABI Guide

Quicksilver is a standalone GPU compute runtime and large language model (LLM) serving ecosystem written in Zig. It replaces MLX with direct native GPU backends and eliminates lazy graph-tracking overhead.

This document covers five areas:
1. Runtime layers, high-level LLM abstractions, and backend plugins.
2. MLX-compatible Application Binary Interface (ABI) in `quicksilver.mlx` and `libquicksilver`.
3. Math parity and determinism rules.
4. The `quick*` package ecosystem (`quickpack`, `quickdevice`, `quickengine`, and companions).
5. How another Zig package depends on Quicksilver.

---

See [Qwen4 execution and Metal fallback scope](QWEN4-PORT.md) for the plugin integration.

## 1. Runtime Layers and Abstractions

Quicksilver separates portable LLM code from hardware APIs using four layers.

```mermaid
flowchart TD
    APP["Model Engine or Plugin\n(Zig, C, Swift, Python, or quickengine)"]
    ABI["Compatibility and Extension APIs\nquicksilver.mlx | quicksilver.ext | libquicksilver C ABI"]
    OPS["High-Level Compute Ops\nsrc/ops.zig (36 ops) | src/ext/llm.zig (8 fused LLM ops)"]
    RT["Zero-Overhead Execution Runtime\nContext | SlabPool | Arena | Encoder | ReplayGraph | WrapCache"]
    HAL["Backend HAL (src/backend/backend.zig)\nQsBackendVTable (QS_BACKEND_ABI_VERSION = 3)"]
    B1["quickmetal (live, built in or libquickmetal.dylib)\nApple Metal 3.2 / 4.x NAX"]
    B2["quickcuda (VTable stub)\nNVIDIA CUDA / NVRTC"]
    B3["quickrdna4 (VTable stub)\nAMD GFX12 HSA-AQL"]
    B4["quickhip (VTable stub)\nAMD ROCm / HIP"]

    APP --> ABI
    ABI --> OPS
    OPS --> RT
    RT --> HAL
    HAL --> B1
    HAL --> B2
    HAL --> B3
    HAL --> B4
```

### Layer 1: Multi-Backend Hardware Abstraction Layer (`src/backend/`)

`src/backend/backend.zig` defines a single `VTable` contract for GPU backends. The contract covers device setup, stream creation, buffer allocation, residency, zero-copy host wrapping, kernel compilation, events, command encoding, and batch replay.

Four backend kinds exist (`BackendKind`):
- `metal` (`quickmetal`): Live production backend for Apple Metal 3.2 and Metal 4.x, including Apple10 Neural Accelerator (NAX) Metal Performance Primitives (MPP). It is built into `libquicksilver`, and it also builds as the plugin `libquickmetal.dylib` ([packages/backends/quickmetal](../packages/backends/quickmetal/README.md)).
- `cuda` (`quickcuda`): Portable VTable contract stub for NVIDIA CUDA and NVIDIA Runtime Compilation (NVRTC). Currently returns `Error.UnsupportedOperation`.
- `rdna4_hsa` (`quickrdna4`): Portable VTable contract stub for direct AMD RDNA 4 (`gfx1200`/`gfx1201`) `/dev/kfd` HSA-AQL queues and HSACO binaries. Currently returns `Error.UnsupportedOperation`.
- `hip` (`quickhip`): Portable VTable contract stub for AMD ROCm/HIP and hipRTC. Currently returns `Error.UnsupportedOperation`.

#### Backend plugins

A backend plugin is a shared library (`libquickmetal.dylib`, `libquickcuda.so`, `libquickrdna4.so`, `libquickhip.so`) that exports `qs_backend_plugin_init_v3`. The function copies a `QsBackendVTable` into a host-owned buffer and writes the byte count and ABI version that the plugin was built for. [`include/quicksilver_backend.h`](../include/quicksilver_backend.h) is the contract. It defines every slot, which slots are mandatory, the return codes, and the call rules, such as the exactly-once completion handler.

**ABI version rule.** `QS_BACKEND_ABI_VERSION` is `3`. Any change to the invocation contract in `include/quicksilver_backend.h` must bump `QS_BACKEND_ABI_VERSION` in the same PR. The invocation contract includes the call rules, such as who frees what and how often a callback runs, not only the struct layout. The `abi-facts-test` build step checks only that the Zig and C layouts and constants agree. Reviewers enforce the bump for call-rule changes.

**Discovery.** The runtime looks for plugins once per process, the first time it resolves a backend. It scans each directory in `QUICKSILVER_BACKEND_PATH` (colon-separated) and then `.quickpack/backends/` in the working directory. It loads only the known file names for each kind, in name order. For Metal these are `libquickmetal`, `quickmetal`, and `libquicksilver_backend_metal`, with `.dylib`. The other kinds use the same three patterns. The first plugin that loads for a kind wins. A later plugin for the same kind is skipped with `AlreadyLoaded`.

**Load checks.** If `dlopen` fails or the library exports neither `qs_backend_plugin_init_v3` nor the legacy `qs_backend_plugin_init`, the load fails with `PluginLoadFailed`. The loader refuses a plugin with `PluginAbiMismatch` when any of these is true (among other checks):
- Only the legacy unversioned `qs_backend_plugin_init` symbol is present (refused without calling it).
- `qs_backend_plugin_init_v3` fails `acceptCode`, returns non-zero, or writes `out_written != sizeof(QsBackendVTable)`.
- The reported ABI version is not `QS_BACKEND_ABI_VERSION`.
- `struct_size` is not the host's `sizeof(QsBackendVTable)`, or inline `name`/`version` is empty or lacks a NUL terminator.
- The kind is unknown or disagrees with the expected kind, a mandatory slot is null, or any non-null slot fails `acceptCode`. A Metal plugin must fill every slot. For every kind, the three residency slots are all-or-none.

The loader never calls `dlclose` on a plugin after `qs_backend_plugin_init_v3` has run, even when it refuses the plugin.

**Selection.** For each kind, the runtime uses the loaded plugin if there is one. Otherwise it uses the built-in vtable for that kind. If a plugin for a kind failed to load and no other plugin of that kind loaded, the kind is poisoned. `getVTable` and `defaultVTable` then return the recorded error. The runtime never falls back to the built-in backend in that case. To recover, rebuild the plugin or remove it. `qs_backend_load`, `qs_backend_discover`, `qs_backend_is_loaded`, and `qs_backend_name` expose the same loader to C callers.

**Device configuration.** `Device.initWithVTable` (`src/device.zig`) passes a `BackendConfig` to the backend's `deviceInitDefault`. A plugin receives it as the C `QsBackendConfig` in `device_init_default`. The only flag is `QS_BACKEND_CONFIG_FLAG_EAGER_V2`, which comes from `QS_EAGER_V2`. The backend refuses unknown flags. It records the flag for the process only after the device exists, so a failed device creation leaves no setting behind. `QsBackendConfig` also carries `metal_language_version`: the host fills it for Metal from its own host observation (`0` lets the backend compute it, and a host-vs-plugin version mismatch fails with `PluginAbiMismatch`), while non-Metal backends receive `0`.

#### One image, one set of C globals

An image is one loaded binary, such as the host program that links `libquicksilver`, or `libquickmetal.dylib`. Each image keeps its own copy of the Metal backend's C globals. Code in one image does not know the handles that another image created. So each image must run its backend C code only on handles that it created. Every operation on a backend handle must go through the vtable of the backend that created it. A native object, such as an external `MTLSharedEvent`, may cross images only when a caller passes it explicitly.

The native API and the MLX-compatible API both follow this rule. Each runtime object that wraps a backend handle (`Device`, `Stream`, `Event`, `Pipeline`, `Buffer`, `Encoder`) stores the vtable (`vt`) that created it, and calls only that vtable:
- In the native API, `Context` and `SlabPool` make buffers resident, evict them, and commit residency through `Stream` methods. `Buffer` purges through its own `vt`. `Encoder` and `ReplayGraph` encode and replay batches through the encoder's `vt`.
- In the MLX-compatible API, `src/mlx_compat/mlx.zig` calls the same `Stream` residency methods on the queue of its `Context`. The `mlx_*` C exports use this API.

`zigcheck` is the repository's source rule checker. Two of its rows in `src/zigcheck/table.zig` keep this rule in place. Run them with `zig build zigcheck`:

| Row | Why | Rule | Owners |
| --- | --- | --- | --- |
| `PLG-DLOPEN` | Only the loaders open libraries, so no plugin skips the load checks. | Only the owners may name `dlopen`, `dlsym`, `dlvsym`, `dlclose`, `dladdr`, `dlinfo`, `dl_iterate_phdr`, `_dyld_*`, or `DynLib`. The check covers all non-test Zig sources in the repository. `src/registry_lifecycle_tests.zig` has listed exceptions. | `src/plugin_boundary.zig`, `src/backend/cuda_api.zig` |
| `PLG-METAL-C` | Only three files reach the Metal C code directly, so all other code goes through a vtable. | Only the owners may name `qs_metal_c` or a path that ends in `metal.zig`. The check covers non-test Zig sources in `src/` and `packages/`. The row has no exceptions. | `src/backend/backend.zig`, `src/backend/metal.zig`, `packages/backends/quickmetal/src/plugin.zig` |

Extension op plugins get opaque handles. `include/quicksilver_ext.h` states that `encoder_raw`, `arena_raw`, and `replay_graph_raw` are private to the host image. Another image must not cast or dereference them.

#### Metal kernels are build outputs

On macOS, the build precompiles the Metal kernels that ship with Quicksilver ahead of time (AOT). `-Dprecompile-metal` defaults to `true` on macOS and `false` on other targets. `src/metal_units.zig` is the one list of kernel units, Metal language versions, and math modes. Both the precompiler and the runtime read it.

The precompiler `qs-aot` (`scripts/qs_aot.zig`) runs in three build steps:
1. It verifies the pinned Metal toolchain from `scripts/ci/pins.tsv` through `scripts/ci/fetch-pinned.sh`, on every build, and writes an identity record.
2. It probes the compiler flags.
3. It compiles each unit and math mode that the list marks as precompiled to a `.metallib`.

The build fails if the pinned toolchain is absent. The pinned toolchain is an Xcode install under `/Applications` whose Metal compiler version matches the `metal-toolchain` row of `scripts/ci/pins.tsv`. Check it with `scripts/ci/fetch-pinned.sh --verify metal-toolchain`. `zig build precompile-metallibs` runs the three steps alone.

The build embeds the `.metallib` files in the binary. The Metal backend registers them before it compiles its first kernel. When it compiles a kernel, it loads the precompiled library whose source hash, language version, and math mode match. If no library matches, or the library lacks the requested function, it compiles the Metal source at run time. With `-Dprecompile-metal=false` every kernel compiles from source at first use.

### Layer 2: Core Execution Primitives (`src/*.zig`)

The core runtime avoids per-step heap allocation and lazy graph construction:

| Type or Module | Source File | Purpose |
| :--- | :--- | :--- |
| `Context` | `src/root.zig` | Owns `Device`, `Stream`, `PipelineCache`, and `WrapCache`. |
| `Tensor` | `src/types.zig` | Lightweight view (`<= 8` dims, byte offset, strides, `DType`, host pointer). |
| `Buffer` and `WrapCache` | `src/buffer.zig` | Allocates GPU buffers and wraps 16 KB page-aligned host buffers with zero copies. |
| `SlabPool` | `src/pool.zig` | Recycles GPU buffers using completion epochs to avoid per-step driver allocation. |
| `Arena` | `src/arena.zig` | Provides a 256-byte-aligned bump allocator (`mark`, `restore`, `reset`) for scratch tensors. |
| `Encoder` and `CommandBuffer` | `src/encoder.zig` | Encodes kernel dispatches, constants, threadgroup memory, and memory barriers. |
| `ReplayGraph` | `src/replay.zig` | Records dispatches once and replays them with patched input and output pointers. |
| `custom_kernel` (`KernelDesc`, `GeneratedKernel`) | `src/custom_kernel.zig` | Compiles and caches custom Metal Shading Language (MSL) kernels with MLX template arguments. |
| `KernelBundle` | `src/backend/backend.zig` | Holds multi-target kernel sources (MSL, CUDA C, HIP C, or HSACO) for one operation. |
| `SafetensorsFile` and `ShardedSafetensors` | `src/weights.zig` | Maps single-file and sharded `.safetensors` checkpoints via zero-copy `mmap`. |

### Layer 3: High-Level Compute and Fused LLM Primitives

Quicksilver separates general tensor operations from fused LLM operations. Today, both modules ship MSL shader sources for the live Metal backend.

1. **General Tensor Ops (`src/ops.zig`, 36 functions):**
   - Matrix multiply (GEMM): `matmul`, `matmulBf16NN`, `matmulBf16NT`, `bf16GemmNn`, `bf16GemmNt`, `q4G64Gemm`, `q2G64Gemm`.
   - Attention and KV cache: `sdpa`, `denseSdpaBf16`, `denseSdpaSplitKBf16`, `flashSdpaPrefillBf16`, `kvAppendBf16`, `kvAppendPairBf16`.
   - Normalization and Rotary Position Embedding (RoPE): `rmsNorm`, `rope`, `ropeDynamic`, `softmaxAxis`.
   - Indexing, fills, and elementwise ops: `embedTake`, `embedTakeTile`, `takeAxisVec16Bf16`, `sliceUpdate`, `sliceUpdateInplace`, `stridedSliceCopyBf16`, `concatAxis`, `concatAxis2`, `copyStrided`, `tileBf16`, `cast`, `fillAny`, `fillBf16`, `fillU32`, `fillF32`, `sigmoid`, `elemwiseBf16`, `elemwiseBroadcast`, `reduceAxis`.

2. **Fused LLM Primitives (`src/ext/llm.zig`, 8 operations):**
   - `rmsNormResidual`: computes `x += residual` and `normed = rms_norm(x, weight, eps)` in one pass.
   - `fusedGateUp`: computes split Gate+Up SwiGLU or GeGLU activation.
   - `ropePagedKvAppend`: fuses QK-RMSNorm, RoPE, and in-place paged KV cache append.
   - `pagedGqaAttention`: runs deterministic paged Grouped-Query Attention (GQA) with causal, sliding-window, and softcap support.
   - `moeRouteTopK`: runs deterministic Softmax or Sigmoid+Bias Mixture-of-Experts (MoE) Top-K routing.
   - `greedyArgmax`: runs deterministic parallel argmax with lowest-index tie breaking.
   - `gdnStep`: updates Gated DeltaNet recurrent state in place.
   - `quantLinear`: dispatches quantized linear layers.

3. **Serving Extensions (`src/ext/`):**
   - `KvPool` (`src/ext/kv_pool.zig`): manages paged KV cache blocks.
   - `DoubleBufferedScheduler` (`src/ext/scheduler.zig`): overlaps CPU and GPU decode steps.
   - `Registry` / `PluginRegistry` (`src/ext/plugin_registry.zig`): phase-disciplined custom-op registry (`build -> freeze -> shutdown` + `deinit`, `qs_ext_*`). Dynamic `qs_plugin_init` plugin loading is removed.

---

## 2. MLX-Compatible ABI

**Partial coverage.** See the [measured header and export inventory](METAL-EPIC.md#mlx-c-compatibility-gate). Symbol availability alone does not establish ABI or behavioral compatibility.

Quicksilver provides MLX compatibility at two levels: a Zig drop-in module (`quicksilver.mlx`) and an exportable C ABI shared library (`libquicksilver`).

### Build Command

```sh
zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true
```

This command builds `zig-out/lib/libquicksilver.dylib` on macOS or `zig-out/lib/libquicksilver.so` on Linux.

### Exported Symbols

1. **Always-Exported Quicksilver C ABI (`include/quicksilver.h`, owned by `exported_symbols` and `mlx_helper_symbols` in `src/mlx_compat/c_abi.zig`, audited by `ext-cabi-audit` and `src/ext_cabi_tests.zig`):**
   - Version metadata: `qs_abi_version`, `qs_version_string` (`QUICKSILVER_ABI_VERSION = 2`; this is the host/MLX C ABI version, separate from `QS_BACKEND_ABI_VERSION`).
   - Backend loader (`include/quicksilver_backend.h`): `qs_backend_load`, `qs_backend_discover`, `qs_backend_is_loaded`, `qs_backend_name`.
   - Runtime and extensions (`include/quicksilver_ext.h`): `qs_ext_init_backend`, `qs_ext_shutdown` (closes the global registry first and shuts down the active backend only on success; returns 0, or -1 while readers are live leaving the runtime untouched, or if already closed), `qs_ext_last_error`, `qs_ext_set_math_order`, `qs_ext_get_math_order`, `qs_ext_arena_*`, `qs_ext_graph_*`, `qs_ext_register_op`, `qs_ext_freeze`, `qs_ext_has_op`, `qs_ext_invoke_op`, `qs_ext_list_ops` (returns 0/-1 and copies names into a caller buffer), `qs_ext_op_count`. Ops cannot be unregistered, overridden, or unloaded; dynamic `qs_plugin_init` plugin loading is removed; only `Registry.shutdown` / `qs_ext_shutdown` tears down registry contents (leaving both heap and global registries permanently `Closed`) and infallible `Registry.deinit` frees a heap registry struct after threads join.
   - `DType` note: `QS_DTYPE_BFLOAT16` equals `11` in `include/quicksilver_ext.h`, while `mlx_dtype` assigns `12` to `bfloat16`. The compatibility layer maps between them automatically.

2. **Partial `mlx-c` C ABI (`-Dexport-mlx-abi=true`):**
   - The flag defaults to `false` so plugins loaded into a `libmlxc` host avoid duplicate symbol collisions.
   - When `true`, `src/mlx_compat/c_abi.zig` exports the `mlx_*` C ABI set owned by `src/mlx_compat/exports.zig` plus the local extensions (`mlx_slice_update_inplace`, `mlx_empty`), enforced by `scripts/check-mlx-abi.sh`:
     - Streams and sync: `mlx_default_gpu_stream_new`, `mlx_stream_free`, `mlx_synchronize`, `mlx_eval`, `mlx_array_eval`.
     - Arrays and metadata: `mlx_array_new`, `mlx_array_free`, `mlx_array_set`, `mlx_array_new_data`, `mlx_array_new_float`, `mlx_array_new_data_managed_payload`, `mlx_array_dtype`, `mlx_array_ndim`, `mlx_array_size`, `mlx_array_itemsize`, `mlx_array_nbytes`, `mlx_array_shape`, `mlx_array_strides`, `mlx_array_data_*`.
     - Vectors: `mlx_vector_array_*`, `mlx_vector_string_*`.
     - Core ops: `mlx_reshape`, `mlx_slice_update_inplace`, `mlx_take_axis`, `mlx_fast_rms_norm`, `mlx_matmul`, `mlx_quantized_matmul`, `mlx_add`, `mlx_multiply`, `mlx_zeros`, `mlx_astype`, `mlx_sigmoid`.
     - Custom Metal kernels: the `mlx_fast_metal_kernel_*` configuration and apply functions.

3. **Zig Source-Level Drop-In (`quicksilver.mlx`, `src/mlx_compat/mlx.zig`):**
   - Provides MLX-style operations for Zig consumers. The SDK and C signature variants are distinct.
   - Covers `mlx_fast_rope`, `mlx_fast_scaled_dot_product_attention`, indexing, reductions, sorting, math ops, and safetensors I/O.
   - Zig consumers import `quicksilver.mlx` directly with zero `libmlxc` linkage.
   - Run `python3 scripts/abi/generate.py --write` after changing native functions and review the generated exports against the pinned header manifest.

4. **Language Bindings (`bindings/`):**
   - `bindings/swift/`: Swift Package Manager wrapper over `include/quicksilver.h`.
   - `bindings/python/`: Python `ctypes` wrapper over `libquicksilver`.

---

## 3. Math Parity and Determinism Contract

Quicksilver treats numerical accuracy and repeatability as hard gates before speed tuning.

### Precision Rules

- **Strict math mode**: Metal kernels compile with `MathMode.precise` (`MTLMathModeSafe` on macOS 15+) for norms, reductions, RoPE, attention, and quantized GEMMs. This disables fast-math reassociation where it changes rounding.
- **FP32 accumulation**: `bfloat16` inputs promote to `float32` inside `rmsNorm`, `softmaxAxis`, `sdpa`, `sigmoid`, `q4G64Gemm`, `q2G64Gemm`, `bf16GemmNn`, and `bf16GemmNt`. Kernels cast back to `bfloat16` on output.
- **MLX MSL prelude (`src/metal/qs_prelude.h`)**: Defines `bfloat16_t` math overloads (`abs`, `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `fma`, `min`, `max`). These match MLX `bf16_math.h` promotion semantics so custom Metal kernels (such as TurboNAX) compile unmodified.

### Determinism Rules

- **Zero float atomics**: Production kernels forbid floating-point atomics and thread-order-dependent reductions.
- **Fixed reduction order**: Every GEMM, quantized GEMM, norm, softmax, and attention kernel uses a fixed reduction order.
- **Mode invariance**: `ReplayGraph`, direct sessions, concurrent encoders, and serial encoders must produce identical bit patterns (0 units in the last place, or 0 ULP). Greedy decode hashes (`text_sha256`) must repeat identically across runs.

### Math Order Selection

`MathOrder` (`quicksilver.MathOrder`, `QsMathOrder`) selects between two deterministic reduction orders. The default mode, `fast_lossless` (`0`), uses Quicksilver's native fixed-order reductions for maximum speed and 0-ULP repeatability. The compatibility mode, `mlx` (`1`), matches MLX reduction order for cross-engine parity verification. Set `QUICKSILVER_MATH_ORDER=mlx` or `QUICKSILVER_MATH_ORDER=fast_lossless` in the environment to choose the default. Call `setMathOrder` (`qs_ext_set_math_order`) at runtime to override the environment value, or pass `-1` (`null`) to restore it.

### Verification Suites

- **Headless CPU tests**: `zig build test` runs unit tests for the core runtime and all 7 companion packages without touching GPU APIs.
- **Live GPU tests**: `zig build gpu-test` runs `src/gpu_tests.zig` on Apple Silicon Metal / NAX hardware to verify ops, quantized GEMMs, `ReplayGraph`, and determinism. The root imports one file per area from `src/gpu_tests/`; new tests go in the matching `src/gpu_tests/<area>.zig` file.

---

## 4. The `quick*` Package Ecosystem

Quicksilver organizes companion packages under `packages/`. Monorepo packages resolve by subpath and canonical SemVer git tag `<pkg>@X.Y.Z` (the parser also accepts `<pkg>/vX.Y.Z`).

| Package | Path | Role |
| :--- | :--- | :--- |
| **`quickpack` (`qpk`)** | `packages/quickpack/` | YAML package manager (`quickpack.yaml`, `quickpack.lock` v4) with monorepo `subdir:` support, SemVer tag resolution, per-endpoint `entrypoints:`, script runner, scanner (`qpk scan`), agent skill (`qpk skill install`), and GPU backend installer (`qpk add backend:metal`, see the [QuickMetal README](../packages/backends/quickmetal/README.md)). |
| **`quickserve` (`qsrv`)** | `packages/quickserve/` | OpenAI-compatible HTTP server. Selects serving recipes under `recipes/`, verifies `quickpack.lock` v4 pins, and provides `qsrv recipe show`. |
| **`quickdevice`** | `packages/quickdevice/` | Probes hardware (macOS Metal + `sysctl`, Linux DRM/KFD and NVIDIA PCI), writes `~/.quickdevice/device.yaml`, matches recipes (see [Quickdevice README](../packages/quickdevice/README.md)), and exposes a C11 ABI (`packages/quickdevice/include/quickdevice.h`). |
| **`quickengine`** | `packages/quickengine/` | Standalone `mlx_serve_engine_v1` and `qs_engine_v1` C-ABI engine (`Threading.own_thread`, zero `libmlx` or `mlx-serve-kit` dependency) with `QsModelVtable` and deterministic sampling. |
| **`quickdraft`** | `packages/quickdraft/` | Speculative and tree drafting (`SpecTree`, up to 512 nodes via `[8]u64` ancestor bitsets, RoPE and attention masks, greedy and speculative verify). |
| **`quickbatch`** | `packages/quickbatch/` | Continuous `BatchScheduler` (chunked prefill and batched decode) and pinned Least Recently Used (LRU) `RadixPrefixCache`. |
| **`quickquant` (`qquant`)** | `packages/quickquant/` | Quantization toolkit across 27 formats (FP8, MXFP, NVFP4, HINT8/4L/4M, MLX Q8–Q2, GGUF K-quants, AWQ/GPTQ, NF4, BitNet), GGUF v3 and Safetensors I/O, calibration, Kullback-Leibler Divergence (KLD) / Perplexity (PPL) eval, and bit-budget allocation. |
| **`quickstream`** | `packages/quickstream/` | Multi-shard zero-copy weight streaming (`ShardIndex`, `WindowStreamer`, `HotSlabCache`), Direct Memory Access (DMA) `TransferRing`, lock-free `SpscTokenRing`, UTF-8 buffering, and OpenAI Server-Sent Events (SSE) formatting. |

### `quickpack` v2 Features

`packages/quickpack` provides four features for managing real deployments:

1. **Package Adapter Layer (`packages/quickpack/src/adapter.zig` and `adapters/*.yaml`)**: Fetches non-Quicksilver repositories (such as `ddalcu/mlx-serve` or `davidtai/turbonax`) from `quickpack.yaml`. Supported `adapter.kind` values are `native_quickpack` (`native`), `overlay` (`custom`), `cargo` (`rust`), `cmake` (`cpp`), `zig_pkg` (`zig`), `make`, `hf_model` (`hf`), and `raw_asset` (`raw`).
2. **License Policy and Attribution (`packages/quickpack/src/license.zig`)**: Applies a root `licenses:` policy (`check`, `allow`, `deny`) across direct and adapted dependencies. Setting `check: false` disables policy blocking while keeping attribution active. Run `qpk notices --write` to generate `THIRD_PARTY_NOTICES.md`, and `qpk publish --check | --apply` (or `scripts/tag-qpk-packages.sh --check | --apply`) to ODB-validate and locally tag publishable packages at worktree `HEAD` (`qpk publish` invokes `git` from the caller's `PATH`, which is trusted).
3. **Per-Target Lock v4 and Serving Recipes (`packages/quickpack/src/manifest.zig`, `packages/quickserve/`, [`recipes/`](../recipes/))**: `quickpack.lock` v4 stores per-target sections and fingerprints verified by `qpk` and `qsrv`. Serving recipes live in [`recipes/`](../recipes/). They are selected by `quickdevice` and `qsrv` rather than `qpk`; see [Quickdevice README](../packages/quickdevice/README.md#decisions) for path identity and inheritance rules.
4. **Dependency Patcher (`packages/quickpack/src/patcher.zig`)**: Applies fail-closed unified diff `.patch` files and file replacements to fetched dependencies before compilation. `quickpack.lock` records SHA-256 digests for verification.

---

## 5. Use Quicksilver from Another Zig Package

A Zig package, such as a model plugin, depends on Quicksilver through its `build.zig.zon`. It uses the modules that the Quicksilver build exports. It must not copy the Quicksilver module graph, the shader list, or the precompile step into its own `build.zig`. `quicksilverModules` in the root `build.zig` is the one owner of that graph.

Add the dependency as a lazy package pinned to a commit archive. `zig fetch --save=quicksilver <archive-url>` writes the URL and hash. Then add `.lazy = true` by hand.

```zig
.quicksilver = .{
    .url = "https://github.com/quicksilver-ai/quicksilver/archive/<commit>.tar.gz",
    .hash = "<hash from zig fetch>",
    .lazy = true,
},
```

Then import the module in `build.zig`:

```zig
const qs_dep = b.lazyDependency("quicksilver", .{
    .target = target,
    .optimize = optimize,
}) orelse return;
mod.addImport("quicksilver", qs_dep.module("quicksilver"));
```

These rules apply to a dependent package:
- The package receives only the paths listed in `.paths` of the root `build.zig.zon`.
- Besides `quicksilver`, `quicksilverModules` exports `op_contract`, `lifecycle_handle`, `qsenv`, `quickformats`, `quickgroup_elem`, `quickgroup_llm`, `quickgroup_ops`, `quickgroup_nax`, and `metal_units`.
- Forward `-Dprecompile-metal` only when the user sets it, so that the Quicksilver default stays in force. `tests/consumer/build.zig` shows the pattern. On macOS the default precompiles the Metal kernels, which needs the pinned Metal toolchain. A CI runner without that toolchain must pass `-Dprecompile-metal=false`.
- To build against a local checkout without a network fetch, use Zig's `--fork=<path>` option. Zig resolves the path from the current directory and matches the package by the fingerprint and hash in `build.zig.zon`.

The `qwen4_hint8` plugin uses this pattern, behind its `-Dquicksilver=true` option. `tests/consumer/` is a small dependent package. `scripts/test-consumer-fixture.sh` builds it from a local path and from a `.paths`-filtered archive, and CI runs that script.

---

## 6. Build Targets Reference

Run all build and GPU test commands on the target GPU host:

```sh
zig build test                                   # Headless CPU tests for core + all 7 quick* packages
zig build gpu-test -Doptimize=ReleaseFast        # Live Apple Silicon Metal + NAX GPU suite
zig build lib -Doptimize=ReleaseFast \
    -Dexport-mlx-abi=true                        # Build libquicksilver (C ABI symbols: see section 2)
zig build backends -Doptimize=ReleaseFast        # Build quickmetal, quickcuda, quickrdna4, quickhip
zig build quickmetal -Doptimize=ReleaseFast      # Build libquickmetal.dylib only
zig build metal-plugin-gpu-test                  # Live GPU test through a loaded libquickmetal.dylib
zig build zigcheck                               # Source owner rules, including PLG-DLOPEN and PLG-METAL-C
zig build qpk -Doptimize=ReleaseFast             # Build Quickpack CLI
zig build qsrv -Doptimize=ReleaseFast            # Build Quickserve CLI
zig build qquant -Doptimize=ReleaseFast          # Build Quickquant CLI
zig build quickdevice -Doptimize=ReleaseFast     # Build Quickdevice CLI
zig build quickdevice-lib -Doptimize=ReleaseFast # Build libquickdevice + zig-out/include/quickdevice.h
```

For design background and benchmark targets, see [DESIGN.md](DESIGN.md).
