# Quicksilver Architecture and ABI Guide

**Status:** architecture reference page for quicksilver-ai/quicksilver main, checked against c0412d31 on 2026-12-22 (the qpk recipe sentence against cc360cf3, the Determinism Rules against fd33ab65). It describes the code on main, not plans. "We" is the Quicksilver maintainers. We checked the device configuration paragraph and the section 4 license and lock links against b272be84, and the backend status paragraph against 84df38f4, on 2026-12-22. We checked the `Tensor` row and the HSA term against da63d42b on 2026-12-22. We checked the Layer 3 operation paragraphs against 8b0c2aa6 on 2026-12-22. We checked the backend plugins diagram link and the load checks against 994d1177 on 2026-12-22. We checked the discovery file-check sentences against d19347a2 on 2026-12-22. We checked the backend plugins diagram against cbcb65dc on 2026-12-22, and the runtime object list against 74cfb143 on 2026-12-22. We checked the quickcache paragraph against aab72e36 on 2026-12-22. We checked the CUDA math modes against f721f4ed on 2026-12-22. We checked Precision Rules, Math Order Selection and the `mlx_*` kernel subsection against e7a0b8ca on 2026-12-23. The maintainers set the `mlx_*` kernel rule on 2026-12-22. We checked the paged KV sentence, the C ABI symbol lists and the `qsrv` lock sentence against c5073288 on 2026-12-23. We checked the `.unit` sidecar sentences and the `fast` exception reasons against d32baa2e on 2026-12-23. We checked the prewarm sentences, the `quicksilver_ext.h` summary and the run-time `mlx_compile` kernels against merge batch 5 (fc2ebcc05) on 2026-12-24.

## Summary

Quicksilver is a GPU compute runtime for large language model (LLM) inference, written in Zig. It encodes GPU dispatches directly instead of building a lazy operation graph, as MLX does. Engines reach it through Zig modules (`quicksilver.ext`, `quickmlx.mlx` of `packages/quickmlx`, and `quickllm.llm` of `packages/quickllm`) and through the C ABI of `libquicksilver`, which includes a partial `mlx-c` compatible API. All of them call the same operations, which call a backend through one vtable. Apple Metal is the live backend. CUDA is partial. The direct AMD HSA backend opens a device but runs no operation, and the HIP backend is a stub ([backend status](#backend-status)). The `quick*` packages add a package manager, a device prober and a serving stack around the runtime. The main gaps are the missing non-Metal operations, the partial MLX C ABI and the AMD backends.

## 1. Runtime Layers and Abstractions

Quicksilver separates portable LLM code from hardware APIs with three layers under its public APIs. Each layer calls only the layer below it.

```mermaid
flowchart TD
    APP["Model engine or plugin<br/>(Zig, C, Swift, Python, quickengine)"]
    API["Public APIs<br/>quickmlx.mlx | quickllm.llm | quicksilver.ext | libquicksilver C ABI"]
    OPS["Layer 3: compute operations<br/>packages/quickgroup-ops-host/src/ops.zig | packages/quickgroup-llm-host/src/llm.zig"]
    RT["Layer 2: core execution runtime<br/>Context, Device, Stream, Buffer, MemPool, Arena, Encoder, ReplayGraph"]
    HAL["Layer 1: backend HAL<br/>VTable (packages/quicksilver-core/backend/backend.zig)"]
    BK["Backend implementations<br/>built in or loaded as plugins"]
    APP --> API --> OPS --> RT --> HAL --> BK
```

The diagram names selected types only. The tables below give each layer's parts.

### Layer 1: Multi-Backend Hardware Abstraction Layer (`packages/quicksilver-core/backend/`)

`packages/quicksilver-core/backend/backend.zig` defines the `VTable` contract for GPU backends. It covers device setup, streams, buffers, residency, zero-copy host wrapping, kernel compilation, events, command encoding and batch replay. `QsBackendVTable` (`packages/quicksilver-core/backend/registry.zig`) is its C mirror for plugins.

#### Backend status

This table owns the "Status on main" column. The [project scope](EPIC.md#scope) says which backends are active. `BackendKind` names the kinds. `packages/quickdevice/src/backend_catalog.zig` owns the package names, the `backend:<name>` shorthands and whether qpk accepts each one. The last column mirrors the catalog's `qpk_shorthand_supported` flag. qpk refuses a shorthand marked "No" with `InvalidSpec`, in `qpk add` and in `quickpack.yaml` alike. It refuses the generic `backend:rdna` with `UnsupportedBackendRdna` (`parseShorthandSpec` in `packages/quickpack/src/manifest.zig`).

| Kind | Package | Status on main | qpk shorthand |
| --- | --- | --- | --- |
| `metal` | `quickmetal` | Live. Apple Metal 3.2 and Metal 4.x, including the Neural Accelerator (NAX) matrix units. Built into `libquicksilver`, and also builds as the plugin `libquickmetal.dylib` ([QuickMetal README](../packages/backends/quickmetal/README.md)). | `backend:metal`: Yes |
| `cuda` | `quickcuda` | Partial, on 64-bit Linux and WSL (`packages/quicksilver-core/backend/cuda.zig`). Device setup, streams, device and managed buffers, host and device copies, NVRTC compile and event creation work. Host-pinned buffers, zero-copy host wrap, function-constant compiles and the Metal-only math modes (`mlx_safe`, `mlx_stock`; see [Precision Rules](#precision-rules)) return `UnsupportedOperation`. Command buffers commit without waiting for the GPU. One thread per stream waits for each command buffer and runs its completion handler. Tests with a fake driver cover this path, and the hardware test `packages/quicksilver-core/cuda_driver_test.zig` passes on an RTX 5090. The [QuickCUDA README](../packages/backends/quickcuda/README.md) lists the operations that select a CUDA kernel. | `backend:cuda`: Yes |
| `rdna4_hsa` | `quickrdna4` | Device layer only, on 64-bit Linux (`packages/quicksilver-core/backend/rdna4_hsa.zig`). It opens the ROCr library `libhsa-runtime64.so` with `dlopen` from fixed paths (`packages/quicksilver-core/backend/hsa_api.zig`). It uses the first GPU agent that is `gfx1151` (RDNA 3.5) or `gfx12*` (RDNA 4). It implements streams, buffers, host wrap, copies, events, command encoding and HSACO code objects. Capture, residency, function-constant compiles and the runtime compile entry are not implemented. `kernelCompile` refuses every math mode except `fast`, and every RDNA group kernel declares `precise`. One thread per stream ends the command buffers in queue order and runs their completion handlers; a thread that waits may do it first. If the GPU does not finish in time, the device is lost: it refuses all further work and keeps its memory until the process ends, so a server must restart. No operation selects this backend: the operation routes return `UnsupportedOperation` (`packages/quickgroup-ops-host/src/ops.zig`, `packages/quickgroup-llm-host/src/llm.zig`). Only unit tests with a mock ROCr cover it. This repository has no receipt of a run on hardware. | `backend:rdna4`: No |
| `hip` | `quickhip` | Stub for AMD ROCm/HIP (`packages/quicksilver-core/backend/hip.zig`). Device creation returns `UnsupportedOperation`. | `backend:hip`: No |

#### Backend plugins

A backend plugin is a shared library that exports `qs_backend_plugin_init_v3`. The function copies a `QsBackendVTable` into a host-owned buffer. It also writes the byte count and the ABI version that the plugin was built for. [`packages/quicksilver-core/include/quicksilver_backend.h`](../packages/quicksilver-core/include/quicksilver_backend.h) is the contract. It defines every slot, the mandatory slots, the return codes and the call rules.

The diagram shows how qpk installs a plugin, how the loader checks it and how the runtime calls it ([backend plugin packages](../packages/backends/README.md)).

![Backend plugins: install with qpk, load checks, and the runtime calls through one vtable](diagrams/backend-plugins.svg)

The runtime looks for plugins once per process, the first time it resolves a backend. It scans each directory in `QUICKSILVER_BACKEND_PATH`, then `.quickpack/backends/` in the working directory. [ENVIRONMENT.md](ENVIRONMENT.md) gives the variable's grammar. The loader tries only the known file names for each kind, in name order. The first plugin that loads for a kind is used. The loader skips a later plugin for the same kind before it opens the file, so that plugin's init never runs. It logs `backend discovery skipped '<path>': AlreadyLoaded`. On macOS, the loader also reads the minimum macOS version of a plugin before it loads it with `dlopen`, and refuses a plugin built for a newer macOS than the one that runs. The error names both versions. dyld itself would load such a library.

For each kind, the runtime uses the loaded plugin if there is one, and otherwise the built-in vtable. If a plugin for a kind failed to load and no other plugin of that kind loaded, the kind is poisoned. `getVTable` and `defaultVTable` then return the recorded error, and the runtime does not fall back to the built-in backend. To recover, rebuild or remove the plugin. `qs_backend_load`, `qs_backend_discover`, `qs_backend_is_loaded` and `qs_backend_name` give C callers the same loader.

<details>
<summary>ABI version, load checks and device configuration</summary>

`QS_BACKEND_ABI_VERSION` (`packages/quicksilver-core/include/quicksilver_backend.h`) is the plugin ABI version. Any change to the invocation contract must bump it in the same PR. The contract includes call rules, such as who frees what, not only the struct layout. For the plugin ABI, the `abi-facts-test` build step checks only that the Zig and C layouts and constants agree. Reviewers enforce the bump for call-rule changes.

During discovery, the loader checks each candidate file before `dlopen` and records a file that fails as `PluginLoadFailed`. `scanBackendDir` in `packages/quicksilver-core/backend/registry.zig` runs this check with `fsopen.checkLoadableInDir` (`packages/fsopen/src/fsopen.zig`). A direct load (`qs_backend_load`) skips that check. On both paths, `plugin_boundary.open` (`packages/fsopen/src/plugin_boundary.zig`) also checks the file before `dlopen`. The load also fails with `PluginLoadFailed` if `dlopen` fails, or if the library exports neither `qs_backend_plugin_init_v3` nor the legacy `qs_backend_plugin_init`. The loader refuses a plugin with `PluginAbiMismatch` in these cases, among other checks:

- Only the legacy `qs_backend_plugin_init` symbol is present. The loader refuses it without calling it.
- `qs_backend_plugin_init_v3` is not executable code inside the opened plugin image. The loader checks this before it calls the function (`acceptCode` in `packages/fsopen/src/plugin_boundary.zig`).
- A non-null slot of the copied vtable is not executable code inside the opened plugin image (`acceptCode`).
- `qs_backend_plugin_init_v3` returns non-zero or writes `out_written != sizeof(QsBackendVTable)`.
- The reported ABI version is not `QS_BACKEND_ABI_VERSION`.
- `struct_size` is not the host's `sizeof(QsBackendVTable)`, or the inline `name` or `version` is empty or has no NUL terminator.
- The kind is unknown or disagrees with the expected kind, or a mandatory slot is null. A Metal plugin must fill every slot. For every kind, the residency slots (`residency_add`, `residency_remove`, `residency_commit`) are all or none.

The loader never calls `dlclose` on a plugin after `qs_backend_plugin_init_v3` has run, even when it refuses the plugin.

`Device.initWithVTable` (`packages/quicksilver-core/device.zig`) passes a `BackendConfig` to the backend's `deviceInitDefault`. A plugin receives it as the C `QsBackendConfig`. Its `flags` field is currently reserved (`0`), and the backend refuses any non-zero bit. `QsBackendConfig` also carries `metal_language_version`, and `Device.initWithVTable` always passes `0`. An observation is a `QdObservation` (`packages/quickdevice/src/observe.zig`): the raw Metal device and OS facts. `capability.metalLanguageVersion` (`packages/quickdevice/src/capability.zig`) derives a Metal language version from an observation. `DeviceInfo.fromMetalObservation` (`packages/quicksilver-core/backend/backend.zig`) stores that version in `DeviceInfo.api_version`. For a Metal plugin, the runtime replaces `0` with the version that it derives from its own host observation. If the host observation fails, the plugin receives `0` and no comparison runs. Otherwise, the runtime also derives a version from the observation fields that the plugin reports in `QsBackendDeviceInfo`. If the two versions differ, device creation fails with `PluginAbiMismatch` (`callDeviceInitDefault` in `packages/quicksilver-core/backend/registry.zig`). A direct caller of the vtable's `deviceInitDefault` can pass a non-zero `metal_language_version`. The plugin then receives it unchanged, and no comparison runs. The built-in Metal backend uses a non-zero value as given. Otherwise it uses the version that it derives from its own observation (`deviceInitDefault` in `packages/quicksilver-core/backend/metal.zig`). Non-Metal plugins receive `0` from `Device.initWithVTable`.

</details>

#### One image, one set of C globals

An image is one loaded binary, such as a host program that links `libquicksilver`, or `libquickmetal.dylib`. Each image keeps its own copy of the Metal backend's C globals. Code in one image does not know the handles that another image created. So every operation on a backend handle must go through the vtable of the backend that created it. A native object, such as an external `MTLSharedEvent`, may cross images only when a caller passes it explicitly.

Each runtime object that wraps a backend handle stores the vtable that created it, and calls only that vtable. These objects include `Device`, `Stream`, `Event`, `Pipeline`, `Buffer`, `CommandBuffer` and `Encoder`. `GpuHold` and `WrapCache` in `packages/quicksilver-core/buffer.zig` also store the vtable. This holds for the native API and for `packages/quickmlx/src/mlx.zig`, which the `mlx_*` C exports use.

<details>
<summary>How zigcheck keeps this rule</summary>

`zigcheck` (`zig build zigcheck`) is the repository's source rule checker. Rows in `tools/zigcheck/rows/` (joined in `tools/zigcheck/table.zig`), including `PLG-DLOPEN` and `PLG-METAL-C`, keep this rule in place. `PLG-DLOPEN` lets only its owner files name the dynamic loader calls, so no plugin skips the load checks. `PLG-METAL-C` lets only its owner files name the Metal C shim entry points, so all other code goes through a vtable. Each row lists its owners, the names it covers and its exceptions.

</details>

Extension op plugins get opaque handles. `include/quicksilver_ext.h` states that `encoder_raw`, `arena_raw` and `replay_graph_raw` are private to the host image. Another image must not cast or dereference them.

#### Metal kernels are build outputs

The core in `packages/quicksilver-core/` is a package of its own, and it does not depend on the kernels. The build plugs the kernel catalog, `packages/quickgroup-catalog/`, into the core (`setKernelCatalog` in `packages/quicksilver-core/build.zig`).

On macOS, the build precompiles the Metal kernels ahead of time (AOT). `-Dprecompile-metal` defaults to `true` on macOS and `false` on other targets. Each standalone kernel file in a group's `kernels/` has a `.unit` sidecar file next to it. The sidecar declares the unit's id, backends, math modes and Metal language version. The build generates the static units from the sidecars (`packages/quickgroup-common/metal_flatten.zig`) and fails if a kernel file has no sidecar. `packages/quickgroup-catalog/src/metal_units.zig` joins the static units and the generated fusion units into one list ([KERNEL-GROUPS.md](KERNEL-GROUPS.md#the-build-flow)). The precompiler and the runtime both read it. The build embeds the `.metallib` files in the binary, and the Metal backend prefers them to run-time compiles. A sidecar can also list `prewarm` modes. After the first Metal command buffer commits, one background thread builds the pipelines for those modes, so the first request does not wait for them (`packages/quickmlx/src/prewarm.zig`). `QS_NO_PREWARM=1` turns this off, and builds with `-Dprecompile-metal=false` never prewarm ([ENVIRONMENT.md](ENVIRONMENT.md)).

<details>
<summary>The precompiler and the run-time lookup</summary>

The precompiler `qs-aot` (`packages/quickgroup-catalog/src/qs_aot.zig`) runs in three build steps:

1. It checks the Metal toolchain with `packages/quickgroup-common/metal_toolchain.sh`, and writes an identity record. The versions that a build may use are in `metal_toolchain.tsv` beside the script.
2. It probes the compiler flags.
3. It compiles each unit and math mode that the list marks as precompiled to a `.metallib`.

The build fails if the pinned toolchain is absent. Check it with `scripts/ci/fetch-pinned.sh --verify metal-toolchain`. `zig build precompile-metallibs` runs the three steps alone and installs the output to `zig-out/precompiled_metallibs`.

The Metal backend registers the embedded `.metallib` files before it compiles its first kernel. It then loads the precompiled library whose source hash, language version and math mode match. If none matches, it compiles the Metal source at run time. A miss on a unit that the list marks as precompiled panics in Debug builds. Release builds log the miss once and continue (`checkPrecompiledHitOrMiss` in `packages/quickgroup-catalog/src/precompiled_catalog.zig`). With `-Dprecompile-metal=false`, every kernel compiles from source at first use.

</details>

### Layer 2: Core Execution Primitives (`packages/quicksilver-core/*.zig`)

The core runtime avoids per-step heap allocation and lazy graph construction.

| Type | Source file | Purpose |
| :--- | :--- | :--- |
| `Context` | `packages/quicksilver-core/root.zig` | Owns a `Device`, a `Stream`, a `PipelineCache`, a `WrapCache` and a `HoldContext`. |
| `Device`, `Stream`, `PipelineCache` | `packages/quicksilver-core/device.zig` | Wrap the backend device and queue, and cache compiled pipelines. |
| `Tensor` | `packages/quicksilver-core/types.zig` | A non-owning view: a tagged location (`TensorLoc`), an optional `Hold` on the owning GPU resource (which the encoder takes at bind time), `DType`, shape and strides. The location is empty, a GPU buffer with a byte offset and an optional host pointer, inline bytes, or host memory that GPU encoders refuse. A replay patch slot can stand alone or tag a buffer or inline bytes. |
| `Buffer`, `WrapCache` | `packages/quicksilver-core/buffer.zig` | Allocate GPU buffers, and wrap page-aligned host memory with no copy. |
| `MemPool` | `packages/quicksilver-core/pool.zig` | Recycles GPU buffers. Hold tracking (`isBufReusable`) decides when a pooled buffer may be reused. |
| `Arena` | `packages/quicksilver-core/arena.zig` | A 256-byte-aligned bump allocator (`mark`, `restore`, `reset`) for scratch tensors. |
| `Encoder`, `CommandBuffer` | `packages/quicksilver-core/encoder.zig` | Encode dispatches, constants, threadgroup memory and barriers. |
| `ReplayGraph` | `packages/quicksilver-core/replay.zig` | Records dispatches once and replays them with patched input and output pointers. |
| `quickmlx.custom_kernel` | `packages/quickmlx/src/custom_kernel.zig` | Compiles and caches custom Metal Shading Language (MSL) kernels with MLX template arguments. |
| `verify_readonly` | `packages/quicksilver-core/verify_readonly.zig` | With `-Dverify-readonly-inputs`, checks that a custom kernel did not change its read-only inputs. |
| `KernelBundle` | `packages/quicksilver-core/backend/backend.zig` | Holds the sources for one operation in several kernel languages. |
| `SafetensorsFile`, `ShardedSafetensors` | `packages/quickweights/src/weights.zig` | Map single-file and sharded `.safetensors` checkpoints with `mmap`. |

### Layer 3: High-Level Compute and Fused LLM Operations

`packages/quickgroup-ops-host/src/ops.zig` holds the general tensor operations, such as GEMM, attention, normalization, rotary position embedding (RoPE), indexing, fills and elementwise operations. `packages/quickgroup-llm-host/src/llm.zig` holds fused LLM operations, such as RMSNorm with residual add, fused gate and up activation, dense grouped-query attention and mixture-of-experts (MoE) routing. Paged KV append and paged attention are not in that file. They run through `quickllm.kv_pool.KvPool` and `quickllm.llm.Step` (`pagedAppend`, `ropePagedAppend` and `pagedAttention` in `packages/quickllm/src/llm.zig`, with kernels in `packages/quickgroup-llm-host/src/kv.zig`). Read the `pub fn` declarations in each file for the current set. Most operations ship MSL sources only. The [QuickCUDA README](../packages/backends/quickcuda/README.md) lists the operations that also ship CUDA C sources.

`quickllm.llm` (`packages/quickllm/src/llm.zig`) is the native LLM interface. A `Step` records several operations into one command buffer. The [README](../README.md#native-llm-operations) shows its use, the comment at the top of `packages/quickllm/src/llm.zig` gives its contract, and [LLM-INTERFACE-EPIC.md](LLM-INTERFACE-EPIC.md) gives its status.

`packages/quicksilver-core/ext/` also holds the serving extensions. `DoubleBufferedScheduler` (`packages/quicksilver-core/ext/scheduler.zig`) overlaps CPU and GPU decode steps. `Registry` (`packages/quicksilver-core/ext/plugin_registry.zig`) is the custom-op registry. It accepts registrations while it builds, then freezes, and its `shutdown` and `deinit` methods end it. The registry has no unregister, override or unload call.

`packages/quickcache` owns the validity of the KV cache and the recurrent state through a ledger with no GPU dependency (`quickcache.Ledger`). The KV data itself stays in GPU buffers. The [KV ownership spec](specs/kv-ownership.md) gives the rules.

---

## 2. MLX-Compatible ABI

Quicksilver gives MLX compatibility at two levels: the Zig namespace `quickmlx.mlx` and the C ABI of `libquicksilver`. Coverage is partial. [METAL-EPIC.md](METAL-EPIC.md#mlx-c-compatibility-gate) owns the measured header and export inventory. An exported symbol does not prove ABI or behavior compatibility.

```sh
zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true
```

This command builds `zig-out/lib/libquicksilver.dylib` on macOS or `zig-out/lib/libquicksilver.so` on Linux.

### Which kernels the `mlx_*` layer runs

The `mlx_*` layer must run MLX 0.33.0's own Metal kernels, from the vendored source in `packages/mlx_stock_metal`, chosen by MLX's own selection rules. Since #1454, every operation does, with one exception: the order window of the eager stream can send one fused kernel in place of a 4-bit `gate` and `up` matmul and their SwiGLU, or of `gelu_approx(a) * b`. That kernel gives the same bits as the separate MLX kernels (`packages/quickmlx/src/fusion_match.zig`). The routes in `packages/quickmlx/src/stock_*.zig` follow MLX's C++ code function by function. [Issue #1369](https://github.com/quicksilver-ai/quicksilver/issues/1369) tracks the known differences that remain.

- A Quicksilver kernel may stay on this path only when it is measured faster and bit-identical, with a speed table and bit proof for each kernel.
- A PR that routes an operation to the stock kernel must also delete the Quicksilver kernel it replaces from the `mlx_*` path.
- Native Quicksilver callers, such as the Qwen4 plugin with its TurboNAX kernel library, keep their own kernels.

### Exported Symbols

The library always exports the Quicksilver C ABI. `packages/quicksilver-core/c_abi.zig` owns the core part (`qs_abi_version`, `qs_version_string`, `qs_backend_*`, `qs_ext_*`) and its symbol lists. `packages/quickmlx/src/c_abi.zig` is the library root. It owns the `qs_mlx_*` exports, adds them to the lists, and gives the core part its process runtime through `ProcessRuntime`. The headers are `include/quicksilver.h` (version), `packages/quicksilver-core/include/quicksilver_backend.h` (backend loader) and `include/quicksilver_ext.h` (runtime, registry, math order, pool and the `qs_mlx_*` settings of the `mlx_*` layer). Each header gives its call rules. `QUICKSILVER_ABI_VERSION` in `include/quicksilver.h` is the host C ABI version, separate from `QS_BACKEND_ABI_VERSION`.

`zig build cabi-audit` checks these exports. It audits the symbol table of the built library, and checks every `qs_*` prototype in `include/quicksilver_ext.h` against the Zig signature. `zig build test` runs the same audit.

With `-Dexport-mlx-abi=true`, the library also exports a partial `mlx_*` C ABI. The flag defaults to `false`, so a plugin loaded into a `libmlxc` host has no duplicate symbols. `packages/quickmlx/src/exports.zig` owns the `mlx_*` set. `packages/quickmlx/src/c_abi.zig` adds local extensions, such as `mlx_slice_update_inplace` and `mlx_empty`. `scripts/check-mlx-abi.sh` checks the set. When you add a native function that `mlx-c` has, add its name to `exports.zig`. `zig build cabi-audit` runs a test in `c_abi.zig` that compares the names and the function types with the pinned header manifest (`scripts/abi/mlx-c.tsv`).

`QS_DTYPE_BFLOAT16` is `11` in `include/quicksilver_ext.h`, but `mlx_dtype` gives `bfloat16` the value `12`. The compatibility layer maps between them.

### Zig and language bindings

Zig consumers import the `quickmlx` module and use `quickmlx.mlx` (`packages/quickmlx/src/api.zig`, which opens the error frame of each function in `mlx.zig`), with no `libmlxc` link. `packages/quickmlx/src/c_abi.zig` exports most of these functions under their own names. A few C exports use C adapters whose signatures differ from the Zig functions. [METAL-EPIC.md](METAL-EPIC.md#mlx-c-compatibility-gate) names them. Safetensors loading is in `packages/quickweights/src/weights.zig`.

- `bindings/swift/` is a Swift Package Manager wrapper over `include/quicksilver.h`.
- `bindings/python/` is a Python `ctypes` wrapper over `libquicksilver`.
- `bindings/mlx/` builds the `mlx` Python package over the `mlx-c` ABI, against stock `libmlxc` or `libquicksilver` (`bindings/mlx/build.sh`).

---

## 3. Math Parity and Determinism Contract

Quicksilver checks numerical accuracy and repeatability before speed tuning.

### Precision Rules

- `packages/quicksilver-core/backend/math_mode.zig` owns `MathMode` (`fast`, `precise`, `mlx_safe`, `mlx_stock`) and its per-target compiler flag tables (`spec`, `metalCompileOptions`). Each unit's `.unit` sidecar declares its math modes, and `packages/quickgroup-catalog/src/metal_units.zig` holds the resulting table.
- For each unit in `static_units`, the first mode in its `modes` list is its safe mode. That mode is `precise` (`MTLMathModeSafe` with precise FP32 functions and contraction off) or `mlx_safe` (`MTLMathModeSafe` with fast FP32 functions and contraction on). Many stock MLX units list only `mlx_stock`, which is then their first mode. Code reads it through `metal_units.primaryMode` (and `metal_units.elemUnitFor` in `packages/quickmlx/src/mlx.zig`).
- The `get*Pso` functions in `packages/quickgroup-ops-host/src/ops.zig`, `packages/quickgroup-ops-host/src/mlx_nax_gemm.zig`, `packages/quickgroup-ops-host/src/mlx_nax_qmm.zig` and `packages/quickmlx/src/mlx_mxfp.zig` read the unit's declared mode from `packages/quickgroup-catalog/src/metal_units.zig`. For native callers, most pipelines compile in that mode in both orders (`math_mode.resolvePrimaryMode`). The next item names the exceptions.
- Among `static_units`, the NAX SDPA unit and the microscaling floating-point (MXFP) unit still declare `fast` as recorded speed exceptions. For native callers, their pipelines compile with `fast` under the default `fast_lossless` order and with the safe mode under `MathOrder.mlx`. The doc comments in `packages/quickgroup-ops-host/src/mlx_nax_sdpa.zig` and `packages/quickmlx/src/mlx_mxfp.zig` give the measured reason.
- A unit that the `mlx_*` ABI reaches can declare `mlx_stock` as its last or only mode. `mlx_stock` is `MTLMathModeSafe` with precise FP32 functions and contraction on. It matches stock MLX's `-fno-fast-math` metallib build. `math_mode.resolveMode` picks the mode: `mlx_stock` for the `MathCaller.mlx_abi` caller in every order, and the unit's native modes otherwise.
- Some operations promote `bfloat16` inputs to `float32` inside the kernel. They include `rmsNorm`, `softmaxAxis` (its default precise path), `sdpa` and `sigmoid`. They also include `q4G64Gemm`, `q2G64Gemm`, `bf16GemmNn` and `bf16GemmNt`. These kernels cast back to `bfloat16` on output.
- `packages/mlx_stock_metal/jit/utils_preamble.metal` provides verbatim Stock MLX 0.33.0 `metal::utils()` (`bfloat16_t` math overloads, `precise`/`fast` helpers, `complex64_t`) for custom Metal kernels.

### Determinism Rules

- Production kernels must not use floating-point atomics or reductions whose result depends on thread order.
- Every GEMM, quantized GEMM, norm, softmax and attention kernel must use a fixed reduction order.
- `ReplayGraph`, direct sessions, concurrent encoders and serial encoders must produce identical bits (0 ULP, units in the last place). Greedy decoding must produce the same tokens on every run.

### Math Order Selection

`MathOrder` (`quicksilver.MathOrder`, `QsMathOrder`) selects one of two fixed reduction orders. The default, `fast_lossless` (`0`), uses Quicksilver's own order. The `mlx` order (`1`) matches stock MLX.

Every op takes the order as a parameter (`order: MathOrder`); no op reads a process setting.

- The `mlx_*` ABI always passes `.mlx` (`abi_order` in `packages/quickmlx/src/mlx.zig`). Calls through the `mlx_abi` entry points pass `MathCaller.mlx_abi` and so compile in `mlx_stock`. `quickmlx` imports `packages/quickgroup-ops-host/src/mlx_abi.zig`, which has these entry points and no native operation. Some stock MLX units declare only `mlx_safe`, and their `mlx_*` paths compile in that mode. Examples are the matmul and gather kernels that `packages/quickmlx/src/stock_route.zig` routes, and the fused `mlx_compile` kernels. When `mlx_compile` fuses a group of operations that has no precompiled kernel, it builds one at run time from MLX 0.33.0's kernel text, also in `mlx_safe` (`packages/quickmlx/src/compile_kernel.zig`). If the group's data types have no such kernel, it runs the operations one by one (`runOnePath` in `packages/quickmlx/src/compile_trace.zig`). The first call waits for that kernel, as in MLX, so every call gives the same bits. `mlx_fast_metal_kernel_apply` also compiles in `mlx_safe`. So the `mlx_*` ABI gives stock MLX 0.33.0's bits whatever the process default is (#562, #919).
- The native API has a process default: `fast_lossless` unless `QUICKSILVER_MATH_ORDER=mlx` is set ([ENVIRONMENT.md](ENVIRONMENT.md)). `setMathOrder` (`qs_ext_set_math_order`) overrides it at run time, and `null` (`-1` in C) restores it. `llm.Step` reads the default once in `Step.begin` and passes it to every op of the step.
- `zigcheck` rows MO-1 and MO-2 hold this: only the owners read the default, and `mlx.zig` cannot name `fast_lossless` or the `fast` compile mode.

---

## 4. The `quick*` Package Ecosystem

Most directories under `packages/` are one package. A package that has a `quickpack.yaml` states its role in `description`. This table covers the packages that the serving path uses.

| Package | Role |
| :--- | :--- |
| `quickpack` (`qpk`) | YAML package manager (`quickpack.yaml`, `quickpack.lock`). It installs dependencies, backend plugins and vendored packages from external repositories, applies patches and checks licenses. |
| `quickdevice` | Probes the hardware, applies what the user declares in `~/.quickdevice/device.yaml`, loads and selects serving recipes, and exposes a C ABI (`packages/quickdevice/include/quickdevice.h`). |
| `quickserve` (`qsrv`) | OpenAI-compatible HTTP server. It uses the serving recipe that `quickdevice` selects, and `qsrv recipe show` prints it. |
| `quickengine` | A C ABI engine (`qs_engine_plugin_init_v2`) with no `libmlx` dependency. Model backends implement `QsModelVtable` (`packages/quickengine/src/model_vtable.zig`). The Qwen4 model vtable is bound outside this repository, in the `qwen4_hint8` plugin ([CommunityServe/plugins](https://github.com/CommunityServe/plugins)) and in the standalone [`quicksilver-ai/qwen4`](https://github.com/quicksilver-ai/qwen4) repository. |

Serving recipes live under `recipes/<backend>/*.yaml` of an engine package. The ones built into `qsrv` are in `packages/quickserve/recipes/`. [RECIPES.md](../packages/quickserve/RECIPES.md) gives their identity and inheritance rules. `qpk` does not apply recipes. [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#plan-before-changing-files) says when it reads them.

[QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md) owns the manifest and lock design. [QUICKPACK-ADAPTERS.md](QUICKPACK-ADAPTERS.md) explains adapters for repositories that have no `quickpack.yaml`. `qpk notices --write` writes `THIRD_PARTY_NOTICES.md` and `qpk citations --write` writes `CITATIONS.md` (`generateNotices` / `generateCitations` in `packages/quickpack/src/license.zig`), and `qpk publish --apply` refreshes both automatically when missing or stale before tagging/releasing. [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#fetch-scan-and-build) owns which packages they list and which commands apply the license policy (the root `licenses:` block). `packages/quickpack/src/patcher.zig` applies `.patch` files and file replacements before a build, and `quickpack.lock` records their SHA-256 digests.

<details>
<summary>Package tags, publishing and the qsrv lock check</summary>

A package in a repository subdirectory resolves by its path and a SemVer Git tag. `qpk publish --check` validates each publishable package at `HEAD`. `qpk publish --apply` publishes each one as a GitHub release with a signed tag: `<tag_prefix>-vX.Y.Z` when the package sets `tag_prefix`, `<pkg>-vX.Y.Z` for a package in a repository that holds several packages, and `vX.Y.Z` for the package of a single-package repository. With `--tag-only`, it only makes the local tags. `scripts/tag-qpk-packages.sh --check` runs `qpk publish --check`, and `--apply` runs `qpk publish --apply --tag-only`. The tag parser accepts `<pkg>@`, `<pkg>-` or `<pkg>/`, followed by `X.Y.Z` or `vX.Y.Z` (`packages/quickpack/src/semver.zig`).

In a qpk project, `qsrv` checks the machine's [section](QUICKPACK-DESIGN.md#terms) of `quickpack.lock` and its fingerprint when it resolves the backend (`resolveProjectBackend` in `packages/quickserve/src/recipes.zig`).

</details>

---

## 5. Use Quicksilver from Another Zig Package

A Zig package, such as a model plugin, depends on Quicksilver through its `build.zig.zon` and uses the modules that the Quicksilver build exports. It must not copy the Quicksilver module graph, the shader list or the precompile step into its own `build.zig`. `quicksilverModules` in the root `build.zig` is the one owner of that graph.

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

`scripts/test-consumer-fixture.sh` builds `tests/consumer/` from a local path and from a `.paths`-filtered archive, and CI runs it.

<details>
<summary>Rules for a dependent package</summary>

- The package receives only the paths listed in `.paths` of the root `build.zig.zon`.
- `quicksilverModules` also exports helper modules. `tests/consumer/build.zig` shows how to import them.
- Forward `-Dprecompile-metal` only when the user sets it, so that the Quicksilver default stays in force. `tests/consumer/build.zig` shows the pattern. A CI runner without the pinned Metal toolchain must pass `-Dprecompile-metal=false`.
- To build against a local checkout, use a `.path` dependency, as `tests/consumer/build.zig.zon` does.

</details>

---

## 6. Build Targets Reference

This section owns the build commands. CPU commands (`test`, `zigcheck`, `cabi-audit`) run on any host. GPU commands need an Apple Silicon Metal host. [METAL-EPIC.md](METAL-EPIC.md#outcome-and-evidence-status) says which CI jobs run the GPU tests.

```sh
zig build test                                   # Headless CPU tests for the core and the packages
zig build gpu-test -Doptimize=ReleaseFast        # Live Apple Silicon Metal and NAX GPU suite
zig build lib -Doptimize=ReleaseFast \
    -Dexport-mlx-abi=true                        # libquicksilver with the partial mlx_* C ABI
zig build cabi-audit                             # Audit the exported C symbols and qs_* prototypes
zig build backends -Doptimize=ReleaseFast        # Build every backend plugin
zig build quickmetal -Doptimize=ReleaseFast      # Build libquickmetal.dylib only
zig build metal-plugin-gpu-test                  # Live GPU test through a loaded libquickmetal.dylib
zig build objc-pool-gpu-test                     # Check that the objc_pool hot calls autorelease nothing (gpu-test runs it)
zig build precompile-metallibs                   # Run the Metal AOT precompiler alone
zig build zigcheck                               # Source owner rules
zig build qpk -Doptimize=ReleaseFast             # Build the Quickpack CLI
zig build qsrv -Doptimize=ReleaseFast            # Build the Quickserve CLI
zig build qquant -Doptimize=ReleaseFast          # Build the Quickquant CLI
zig build quickdevice -Doptimize=ReleaseFast     # Build the Quickdevice CLI
zig build quickdevice-lib -Doptimize=ReleaseFast # Build libquickdevice and zig-out/include/quickdevice.h
```

---

## Terms

| Term | Meaning |
| --- | --- |
| ABI | Application binary interface: the symbols, layouts and call rules that compiled code relies on. |
| AOT | Ahead of time: compiled at build time instead of at run time. |
| HAL | Hardware abstraction layer: the `VTable` that hides each GPU API. |
| HSA, HSACO | HSA (Heterogeneous System Architecture) is the HSA Foundation's standard GPU queue interface, which the ROCm runtime library (ROCr) implements for AMD GPUs. HSACO is AMD's GPU code object format. |
| Image | One loaded binary, such as a host program or a plugin library. |
| KV cache | The cached attention keys and values of earlier tokens. |
| MoE | Mixture of experts. |
| MSL | Metal Shading Language. |
| MXFP | Microscaling floating point: block formats in which each group of values shares one scale. |
| NAX | The Neural Accelerator matrix units of Apple M5 GPUs, used through Metal 4. |
| NVRTC | NVIDIA's runtime compiler for CUDA C. |
| RoPE | Rotary position embedding. |
| SDPA | Scaled dot-product attention. |
| ULP | Unit in the last place. 0 ULP means identical bits. |

## Related pages

- [EPIC.md](EPIC.md) is the roadmap. [ENGINE-WORKFLOWS.md](ENGINE-WORKFLOWS.md) explains the two ways to bring an engine.
- [QWEN4-PORT.md](QWEN4-PORT.md) covers the Qwen4 plugin and its Metal fallback scope.
- [KERNEL-GROUPS.md](KERNEL-GROUPS.md) covers the kernel groups, fusion graphs and KGDAG, their implementation.
- [RECIPES.md](../packages/quickserve/RECIPES.md) is the guide to serving recipes.
- [ENVIRONMENT.md](ENVIRONMENT.md) is the environment variable table.
- [DESIGN.md](DESIGN.md) is the original design of 2026-12-14 and its reasons. It does not describe main today.
