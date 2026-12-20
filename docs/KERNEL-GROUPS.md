# Kernel Groups and DAG Fusion (KGDAG)

Status: living design page. It describes `quicksilver-ai/quicksilver` main. Last checked against commit `c72e5434` on 2026-12-20. "We" means the Quicksilver maintainers. The plan lives in epic [#221](https://github.com/quicksilver-ai/quicksilver/issues/221) (kernel groups) and issue [#223](https://github.com/quicksilver-ai/quicksilver/issues/223) (fusion). This page records what the code does now, and names each gap.

## Summary

A kernel group is a package that holds the GPU kernels for one family of operations, such as matmul, attention or format decode. Each group lives under `packages/groups/<name>/`. Every group except `qwen4` has its own `quickpack.yaml` manifest, and each manifest names a test command.

DAG fusion builds fused kernels from parts of those groups. Nobody writes a fused kernel by hand. A Zig description of the fusion graph is the one source. A generator, `qs-fusion-gen`, turns the graphs in its build matrices into C++14 headers and Metal source at build time.

The design rests on one claim: an empty hook costs nothing. A build check compiles a kernel with empty hooks and the same kernel without hooks, and requires the compiled IR to be identical. A deliberate change (`+ 1.0f`) to the kernel must make the IR differ, which shows that the check can fail.

Two matmul groups share one fusion design. `nax_bf16` is the Standard BF16 path and `nax_int8` is the Fast 8-bit path. Each has a matmul core and weight loaders that plug into the core's `weight` slot.

What main does not have yet: the fused kernels run only from tests and the Qwen4 candidate harness. The kernel registry does not select them, and the Metal precompiler does not compile them to `.metallib`. The [Gaps](#gaps) section lists these items.

## How this fits the rest of Quicksilver

[`ARCHITECTURE.md`](ARCHITECTURE.md) describes the runtime layers. Kernel groups supply the kernels that those layers dispatch. Two facts that this page uses have their owner there:

- [Metal kernels are build outputs](ARCHITECTURE.md#metal-kernels-are-build-outputs) owns the precompile step (`qs-aot`, `-Dprecompile-metal`, `src/metal_units.zig`).
- [Math Parity and Determinism Contract](ARCHITECTURE.md#3-math-parity-and-determinism-contract) owns math orders and math modes.

Package manifests are owned by [`QUICKPACK-DESIGN.md`](QUICKPACK-DESIGN.md). Recipes are owned by epic [#791](https://github.com/quicksilver-ai/quicksilver/issues/791).

### Why generate fused kernels

A model needs many fused combinations: a matmul with each weight format, followed by each epilogue (bias, residual add, SiLU, quantize). Hand-written fused kernels grow with the product of those choices, and each copy can drift. With generation, a weight loader or epilogue is written once, as a hook. The generator composes the hooks into one specialized kernel for each graph. The zero-overhead check then shows that the composition adds no instructions.

## The groups

Each directory under `packages/groups/` is one group. The manifest's `description` field is the owner of each group's one-line purpose; the table gives the boundary in plain words.

| Group | Package name | What it owns | Backends in its manifest |
|---|---|---|---|
| `common` | `quickgroup-common` | The portable C++14 kernel header `include/qs_kernel.h`, smoke kernels, source assembly (`assemblePortableMsl`), and kernel validators. The `formats` and `llm` kernels and every generated fused kernel build on this header. The `ops`, `nax`, `elem` and `attn` kernels use the Metal headers directly. | metal, cuda, rdna4, hip |
| `fusion` | `quickgroup-fusion` | The fusion graph model (`src/tree.zig`, `src/contract.zig`), the host `Params` builder (`src/params.zig`), the code generator (`src/codegen.zig`, `src/gen_main.zig`), every fusion graph (`src/graphs.zig`), and the shared cores and hooks in `kernels/*.qkh.hpp`. | metal, cuda, rdna4, hip |
| `nax_bf16` | `quickgroup-nax-bf16` | Standard BF16: the Metal 4.0 NAX BF16 matmul core, dense and MLX-affine weight loaders, and BF16 epilogues. | metal |
| `nax_int8` | `quickgroup-nax-int8` | Fast 8-bit: the Metal 4.0 NAX INT8 matmul core, activation and weight tile loaders, K-block scale folds, and epilogues. | metal |
| `attn` | `quickgroup-attn` | Attention kernels in three parts: `shared`, `bf16` and `int8`. `kernels/` has only `shared` and `bf16`. The `int8` part has contract types only (`src/int8.zig`); its kernels are not on main. | metal |
| `formats` | `quickgroup-formats` | Decode kernels from quantized formats to BF16. | metal, cuda, rdna4, hip |
| `llm` | `quickgroup-llm` | The portable `qs.llm` kernels and their ABI. | metal, cuda, rdna4, hip |
| `ops` | `quickgroup-ops` | Foundation compute kernels, moved without change from `src/metal/qs_ops.metal`. | metal |
| `nax` | `quickgroup-nax` | Metal 4.0 NAX kernels moved without change from `src/metal/`: GEMM variants, SDPA and QMM. These are not fusion cores. | metal |
| `elem` | `quickgroup-elem` | Metal elementwise kernels. | metal |
| `qwen4` | (no manifest) | Parity and benchmark harnesses that dispatch the Qwen4 fusion candidates (`src/candidates_*.zig`). It consumes graphs; it does not define them. | not applicable |

<details>
<summary>Per-group backend tables</summary>

`attn`, `elem`, `llm`, `nax`, `nax_bf16`, `nax_int8` and `ops` also have a `backends.tsv`. It lists each kernel file with its backends and math mode. `common`, `formats` and `fusion` have none. In `elem`, `llm` and `ops` the file says that a `.qk.hpp` file without a row compiles on all backends in `precise` mode.

</details>

The diagram shows which group depends on which. The edges come from the `dependencies:` of each `quickpack.yaml` and the module imports in `build.zig`. An arrow points from a group to a group it uses.

```mermaid
flowchart BT
  common["common<br/>qs_kernel.h, assembly, validators"]
  formats_pkg["packages/quickformats<br/>(format manifest)"]
  fusion["fusion<br/>graph model, generator, all graphs"]
  bf16["nax_bf16<br/>Standard BF16"]
  int8["nax_int8<br/>Fast 8-bit"]
  attn["attn"]
  llm["llm"]
  formats["formats"]
  qwen4["qwen4<br/>candidate harness"]
  fusion --> common
  fusion --> formats_pkg
  formats --> common
  formats --> formats_pkg
  bf16 --> common
  bf16 --> fusion
  int8 --> common
  int8 --> fusion
  attn --> common
  llm --> common
  qwen4 --> fusion
```

`ops`, `nax` and `elem` have no group dependencies. The `formats` manifest declares none, but its `build.zig` module imports `quickgroup_common` and `quickformats`.

### Graphs are owned by `fusion`

All fusion graphs are declared in `packages/groups/fusion/src/graphs.zig`, including the BF16 and INT8 graphs. `nax_bf16/src/root.zig` re-exports its graphs from there, and `nax_int8/src/root.zig` re-exports its graphs and nodes. The `.qkh.hpp` hook and core sources for BF16 and INT8 live in each group's `kernels/` folder.

PR [#835](https://github.com/quicksilver-ai/quicksilver/pull/835), still open, moves more per-group files into each group: `air_proofs.zig` (the group's zero-overhead proofs), `units.zig` (the group's kernel files for the generator), `kernels/all_units.h`, and the group's expected graph counts. It does not move the graphs. This page will be updated when it merges.

## The fusion graph model

A fusion graph is a Zig value that the compiler checks at `comptime`. It has three layers.

1. A **core** is the main loop of a kernel. The kinds are `GemvCore`, `MapCore`, `RopeCore` and `MatmulCore` (`tree.Root` in `fusion/src/tree.zig`).
2. A core has named **slots**. A GEMV or matmul core has `act_prepass`, `act`, `weight`, `k_fold` and `store` (`tree.GemvSlots`). `weight` and `store` are required; the others are optional.
3. A **node** (`tree.KernelNode`) fills a slot. A node can have a `prologue` and an `epilogue` node, so a slot holds a chain. A node whose role is `source_loader` reads input, for example a weight loader that decodes Q4 blocks. A node whose role is `hook_epilogue` changes values before the store, for example a residual add.

A graph (`tree.Graph`) is one root core (`single`), or one of two composites. `two_stage` runs two ordered dispatches that share a scratch buffer. `horizontal` runs several sibling roots in one launch, each in its own threadgroup range.

Every node and contract struct has no default field values. If an author leaves out a field, the Zig compile fails. A test in `fusion/src/root.zig` walks the public types to keep this true.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_q4_g64_residual_bf16"]
    core["MatmulCore<br/>(NAX BF16)"]
    act["act slot<br/>dense BF16 activations"]
    w["weight slot<br/>MLX affine Q4 G64 loader"]
    st["store slot<br/>residual-add store"]
    act --> core
    w --> core
    core --> st
  end
```

This example comes from `makeNaxBf16ComposedGraph` in `fusion/src/graphs.zig`. That function takes a weight loader and a store hook. The same core with a different loader in the `weight` slot gives the dense, Q8 and Q2 graphs (`makeNaxBf16QuantGraph` builds the Q8 and Q2 graphs with the plain store).

### The six edge rules

`tree.assertValidGraph` checks the graph at `comptime`: the root core, every edge between a slot and its node, and graph-wide limits such as the total buffer count. A rule failure stops the build with a message that names the parent, child, slot, rule and reason. It also checks that every node has an implementation for the requested backend; that failure names the missing node. The rules are `tree.RuleId`:

| Rule | What it checks |
|---|---|
| 1 `role_and_arity` | The node's role and input count are allowed in that slot. |
| 2 `granularity_and_tile` | The node works at a granularity and tile shape the slot offers. |
| 3 `type_pair_width_transform` | Input and output value types, widths and format transforms match. |
| 4 `context_availability` | The node uses only the coordinates the slot gives it. |
| 5 `operands_and_bindings` | Extra operands and buffer bindings are valid and fit the backend limit. |
| 6 `schedule_and_math_order` | The slot supports the node's load schedule. The math order is not `mlx`: every `mlx` request fails, until unfused output types and parity evidence exist. |

Cross-lane and tail-safety rules are not in this list. The `tree.zig` header says they return when a reader of compiled AIR can compute those facts.

### The build matrix

A graph does not compile by itself. An entry in a build matrix names a graph, a math order, a backend and a group (`AotMatrixEntry` in `graphs.zig`). There are two matrices:

- `PHASE1_AOT_MATRIX` drives the C++14 host ABI headers.
- `DEVICE_SMOKE_GRAPHS` drives the Metal device sources. It lists the graphs whose cores and hooks have complete device implementations.

The group in a matrix entry is a `contract.KernelGroup` tag (`smoke`, `qwen4`, `nax_bf16` or `nax_int8`), not a package name. It sets the compile math mode through `contract.pipelineMathMode`. Entries tagged `qwen4` always compile in `mlx_safe` mode. For the other tags, the entry's math order sets the mode: `fast_lossless` gives `fast` and `mlx` gives `precise`. Every entry on main uses `fast_lossless`. That function is the one owner of this mapping.

## The build flow

Every fused kernel source is a build output. The generator writes it into the Zig build cache, and no generated file is committed. The flow runs inside `zig build`. `zig build quickgroup-fusion-test` runs steps 1 to 5 below, and `zig build zigcheck` runs step 6.

```mermaid
flowchart TD
  graphs["fusion/src/graphs.zig<br/>graphs + build matrices"]
  hooks["kernels/*.qkh.hpp<br/>cores and hooks in fusion, nax_bf16, nax_int8"]
  header["common/include/qs_kernel.h"]
  gen["qs-fusion-gen<br/>(comptime: validate graphs, derive Params)"]
  all["--all<br/>C++14 ABI headers for every matrix row"]
  dev["--device-msl<br/>.metal sources for every device graph<br/>+ fusion_kernels.zig, manifest.tsv"]
  verify["gen_verify.cpp, negative checks<br/>(C++14 host compile, -Werror)"]
  zo["zero-overhead check<br/>NVPTX IR + Metal AIR, mutants"]
  users["GPU tests, qwen4 harness"]
  zc["zigcheck<br/>Zig source owner rules"]
  graphs --> gen
  hooks --> dev
  header --> dev
  gen --> all --> verify
  gen --> dev
  dev --> zo
  dev --> users
  graphs -.-> zc
```

The steps, in order:

1. **Validate.** `qs-fusion-gen` (`fusion/src/gen_main.zig`) imports `graphs.zig`. The Zig compiler runs the six rules on every matrix graph while it builds the generator. An invalid graph means no generator binary.
2. **Derive the parameter layout.** `params.deriveRootAbiLayout` builds the host `Params` struct from the graph. The C++ side never declares its own copy. The build refuses a `Params` larger than the inline-parameter limit (`MAX_INLINE_BYTES`).
3. **Emit host headers.** `qs-fusion-gen --all` writes a C++14 header for each `PHASE1_AOT_MATRIX` row. Each header declares `struct Params` with layout assertions that match the Zig layout. `fusion/test/gen_verify.cpp` compiles all of them with `-Werror`. Negative tests show that a wrong hook signature fails to compile.
4. **Emit device sources.** `qs-fusion-gen --device-msl` writes a `.metal` file for each `DEVICE_SMOKE_GRAPHS` row. It also writes `fusion_kernels.zig`, a module that embeds those sources. Zig code imports it as `qs_fusion_generated`.
5. **Prove zero overhead.** `fusion/test/zero_overhead_check.zig` compiles generated kernels and hand-written direct kernels, and compares them. The next section explains it.
6. **Check Zig source rules.** `zig build zigcheck` parses the repository's Zig sources with `std.zig.Ast` and applies the rules in `src/zigcheck/table.zig`. That table has rows for the fusion sources.

<details>
<summary>Generator output details</summary>

- `--all` writes `<graph_id>_<backend>.hpp` for each core in each row. A two-stage or horizontal graph gets one per core, and a horizontal graph also gets one for the composite. It also writes `all_matrix_headers.hpp`.
- Each host header holds `struct Params` with `sizeof`, `alignof` and offset assertions, the buffer bindings, a narrowed context struct for each hook, and the inline `eval_<slot>` calls.
- `--device-msl` writes one `.metal` file per row, or one per stage for a two-stage graph. Each file is `qs_kernel.h`, the generated header body, the core and hook `.qkh.hpp` files that the graph uses, and a `qs_fus__<id>` kernel entry point.
- `--device-msl` also writes `manifest.tsv`, which the cross-backend CI check reads.
- The `build.zig` list of `.qkh.hpp` inputs to `--device-msl` names the core and hook files that the generator can read. Each device source includes only the files that its graph's nodes name in `cpp_header`. If one of those files is not in the list, the generator fails. After #835, each group's `units.zig` owns its part of that list.

</details>

### The zero-overhead proof

The check compares two compiled forms of the same kernel. One is the generated kernel with empty hook slots, or with the hooks of the graph under test. The other is a short hand-written kernel that calls the same core directly (`::qs_cores::<Core>::run`). The check extracts the function body and its attribute groups from the LLVM IR. It renames only the function symbol (and function-local symbols that carry that name) and the attribute-group numbers. Then it requires the two texts to be equal.

The check then compiles a mutant: the generated source with `+ 1.0f` added at a fixed place. The mutant's IR must differ from the generated IR. If it does not, the comparison is too weak, and the check fails.

| Proof set | Compiler | Where it runs |
|---|---|---|
| Map core with empty hook chains; rope core with an empty optional slot | `zig c++` to NVPTX LLVM IR | Every platform |
| Same two kernels | Pinned Apple `metal`, to AIR | macOS |
| NAX matmul cores (BF16 and INT8 loader and epilogue variants) | Pinned Apple `metal`, to Metal 4.0 AIR | macOS |

On macOS the check finds the pinned compiler with `scripts/ci/fetch-pinned.sh --verify metal-toolchain`. Under `CI` a missing compiler fails the check. Outside `CI` the check prints `SKIP` for the Metal proofs. On other platforms it always prints `SKIP` for the Metal proofs. The build step is never cached, so it re-runs on every build, also after a toolchain or `CI` change.

This shows that composition adds no instructions. It does not show speed. The speed requirement in #223, a paired A/B on shared hardware, is still open.

## Standard BF16 and Fast 8-bit

`nax_bf16` and `nax_int8` are two separate groups. Each has its own matmul core, loaders and epilogues, and both use the fusion graph model. Standard BF16 does the matmul in BF16 on the NAX units. Its loaders read dense BF16 weights or MLX affine quantized weights. Fast 8-bit does the matmul in INT8 on the NAX units. Its loaders read INT8 tiles and 8-bit or 4-bit packed formats, and its `k_fold` hooks apply the per-block scales.

<details>
<summary>Files and graph names for each group</summary>

| | Standard BF16 (`nax_bf16`) | Fast 8-bit (`nax_int8`) |
|---|---|---|
| Matmul math | BF16 on Metal 4.0 NAX | INT8 on Metal 4.0 NAX |
| Core | `nax_bf16_matmul_core.qkh.hpp` | `nax_int8_matmul_core.qkh.hpp` |
| Weight loaders (the `weight` slot) | Dense BF16 (`nax_bf16_matmul_core.qkh.hpp`); MLX affine Q2, Q4 and Q8 with group size 64 (`nax_bf16_mlx_affine_loaders.qkh.hpp`) | INT8 tiles, W8A16, paired gate and up (`nax_int8_k_fold_hooks.qkh.hpp`); HINT4L G16, packed HINT8 (`nax_int8_hint_loaders.qkh.hpp`); GGUF Q8_0 (`nax_int8_q80_loader.qkh.hpp`) |
| K-block scale folds (`k_fold` slot) | None | `nax_int8_k_fold_hooks.qkh.hpp`; the HINT8 fold is in `nax_int8_hint_loaders.qkh.hpp` |
| Epilogues (the `store` slot) | Plain store (`nax_bf16_matmul_core.qkh.hpp`); bias, residual add, SiLU (`nax_bf16_epilogues.qkh.hpp`) | `nax_int8_epilogues.qkh.hpp` |
| Graph names | `nax_bf16_gemm_*` | `nax_gemm_i8_*`, `nax_w8a16_*`, `nax_int8_gemm_*` |

In the build matrices, the `nax_gemm_i8_*` and `nax_w8a16_*` graphs carry the group tag `qwen4`, so they compile in `mlx_safe` mode. Only the `nax_int8_gemm_*` graphs carry the tag `nax_int8`.

</details>

The `weight` slot makes the decoder swappable. A new weight format needs a new loader node and a new graph that puts it in the slot. The core does not change. Rule 3 checks that the loader's output type matches what the core reads. `MatmulCore.weight_value_type` allows a mixed pair such as INT8 weights with BF16 activations.

### How a model gets one or the other

The choice is static. It is made when the graphs and packages are chosen, not by a flag that a running kernel reads. On main, nothing makes this choice yet, because no runtime path selects a fused kernel (see [Gaps](#gaps)).

Epic [#791](https://github.com/quicksilver-ai/quicksilver/issues/791) owns the mechanisms. It plans a `target:` filter on package dependencies, such as `required_features: [nax_int8]`, so that a package depends on a group only on devices that report the feature. That filter is not on main; slice #822 adds it. The kernel registry on main can already pin one registered entry for an operation (`RecipePin`). #791 also rules that a recipe holds serving settings only and that registry "recipe pins" become "kernel pins". This page does not restate that design.

## The kernel registry

`src/kernel_groups/registry.zig` holds the data types for kernel registration and load-time selection. `quicksilver.ext.Registry` owns the lifecycle: build, freeze, resolve and shut down.

```mermaid
sequenceDiagram
  participant G as Group or plugin
  participant R as ext.Registry
  participant T as DispatchTable
  G->>R: registerKernel(KernelDescriptor) while building
  Note over R: freeze() seals each (op, contract major, backend) set
  R->>T: resolveDispatchTable(device, requirements, pins)
  Note over T: one entry per required op
  T-->>G: get(OpHandle) on the hot path, no locks
```

A `KernelDescriptor` names the operation, the contract version, the backend, the group, a device-match entry, the kernel source or binary, its kind (`dispatchable` or `capability_only`) and its capabilities. Selection checks only these things:

1. The kind. Only `dispatchable` entries resolve.
2. The device match, through `devmatch` in `packages/quickdevice`.
3. Contract compatibility: the same major version and an equal or higher minor version.
4. An explicit pin, if the request has one. An unknown or non-matching pin fails.
5. The bundle's own preflight for the backend.

Outside tests, the only code on main that registers entries is `registerBuiltinKernels` in `src/llm_preflight.zig`. It registers `capability_only` records for the built-in `qs.llm` operations, in the groups `builtin.llm.metal` and `builtin.llm.cuda`, for `llm.preflight` to query. These records carry no kernel and never resolve into a `DispatchTable`. No code registers the fusion, `nax_bf16` or `nax_int8` kernels.

## Precompile

On macOS the build precompiles static Metal kernel units to `.metallib` files and embeds them in the binary. [`ARCHITECTURE.md`](ARCHITECTURE.md#metal-kernels-are-build-outputs) owns the details: the `qs-aot` steps, the pinned toolchain, and the `-Dprecompile-metal` option.

For kernel groups, two facts matter:

- `src/metal_units.zig` is the one list of static Metal kernel units. It takes sources from `llm`, `ops`, `nax`, `formats`, `attn` and the `common` smoke kernel. Units that the list marks as precompiled ship as `.metallib`. The list does not include the `qs-fusion-gen` device sources.
- In `zig build`, the fused kernels compile to AIR only inside the zero-overhead check. The `kernel-groups-aot.yml` workflow also compiles them to `.metallib` as a check. Neither ships its output. At run time the GPU tests and the `qwen4` harness pass the generated MSL source to the Metal backend, which compiles it.

## Checks and where they run

| Check | Command | What it shows |
|---|---|---|
| Graph rules, generator, host ABI, zero overhead | `zig build quickgroup-fusion-test` | Steps 1 to 5 in [The build flow](#the-build-flow), plus comptime refusal tests in `fusion/test/` |
| BF16 group | `zig build quickgroup-nax-bf16-test` | The group's own tests |
| INT8 group | `zig build quickgroup-nax-int8-test` | The group's own tests |
| Zig source rules | `zig build zigcheck` | Owner rules in `src/zigcheck/table.zig` |
| GPU execution | `zig build gpu-test` | Fused kernels run on a Metal device against references (`src/gpu_tests/fusion.zig`) |
| Qwen4 candidate parity | `zig build qwen4-fus-parity` | Qwen4 candidate rows that have a Metal control kernel run on a Metal device and must match it bit for bit. Rows that need an MLX oracle are not checked yet. |
| Cross-backend compile | `.github/workflows/kernel-groups-aot.yml` | On pull requests that change `packages/groups/**`: group and generated fused sources compile for the CUDA and AMD targets on Linux, and to `.metallib` on a macOS runner |

Each group's `quickpack.yaml` names its own test command under `scripts.test`. Counts of graphs, proofs and tests come from these commands; this page does not repeat them.

## Gaps

| Gap | What closes it |
|---|---|
| The fused kernels are not registered with the kernel registry, so no model run selects them. | Register fused kernels as `KernelDescriptor` entries and resolve them at load (#221 "Registration"). |
| The fused device sources are not in `src/metal_units.zig`, so they compile from MSL at run time. | Add the generated sources to the precompile list ([#723](https://github.com/quicksilver-ai/quicksilver/issues/723), #223). |
| Zero overhead is shown for IR, not for speed. | The paired A/B in #223. |
| Cross-lane and tail-safety edge rules are not checked. | Compute those facts from compiled AIR, as `fusion/src/tree.zig` describes. |
| All graphs live in one file, `fusion/src/graphs.zig`. | Move each group's graphs into the group, as #835 does for proofs and unit lists. |
| The `attn` INT8 path has types but no kernels. | The INT8 attention kernels under `attn/kernels/int8/`. |

## Terms

| Term | Meaning |
|---|---|
| Kernel group | A package under `packages/groups/` that holds the kernels for one family of operations. |
| Core | The main loop of a fused kernel: map, rope, GEMV or matmul. |
| Slot | A named place in a core where a node plugs in, such as `weight` or `store`. |
| Node | One hook, loader or store in a slot. The code type is `KernelNode`. |
| Hook | A node that changes values in registers before or after the core uses them. |
| Graph | A core with its slots filled, or a two-stage or horizontal composite of cores. |
| Build matrix | The list of (graph, math order, backend, group) entries the generator compiles. |
| NAX | The matrix units of Apple GPUs that Metal 4.0 exposes. |
| AIR | Apple's LLVM-based intermediate form of a compiled Metal kernel. |
| Mutant | A deliberately changed copy of a kernel, used to show that a check can fail. |
