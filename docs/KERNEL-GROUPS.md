# Kernel Groups and DAG Fusion (KGDAG)

Status: living design page for `quicksilver-ai/quicksilver` main, last checked against commit `89768959` on 2026-12-20. "We" means the Quicksilver maintainers. The plan lives in epic [#221](https://github.com/quicksilver-ai/quicksilver/issues/221) (kernel groups) and issue [#223](https://github.com/quicksilver-ai/quicksilver/issues/223) (fusion). This page records what the code does now and names each gap.

## Summary

A kernel group is a package that holds the GPU kernels for one family of operations, such as matmul, attention or format decode. Each group lives under `packages/groups/<name>/`.

DAG fusion builds fused kernels from parts that the groups provide. Authors write each part once by hand: a core (the main loop) or a hook (a step that plugs into the core). A Zig value, the fusion graph, says which parts make one fused kernel. At build time the generator `qs-fusion-gen` writes each fused kernel's entry point, parameter struct and Metal source from that graph.

The zero-overhead check tests the design's main claim. It compiles a generated kernel and a hand-written kernel that calls the same core directly. For each kernel that the check covers, the compiled code must be identical. A deliberate `+ 1.0f` change must make it differ, which shows that the check can fail.

Two matmul groups use this design. `nax_bf16` is the Standard BF16 group and `nax_int8` is the Fast 8-bit group. In both, weight decoders are hooks in the core's `weight` slot, so one core serves many weight formats.

What main does not have yet: fused kernels run only from GPU tests and the Qwen4 parity suite. No runtime path selects them, and the Metal precompiler does not compile them to `.metallib`. The [Gaps](#gaps) section lists these items with what closes each one.

## Terms

| Term | Meaning |
|---|---|
| Kernel group | A package under `packages/groups/` that holds the kernels for one family of operations. |
| Core | The main loop of a fused kernel: map, rope, GEMV or matmul. A C++ struct in a `.qkh.hpp` file. |
| Slot | A named place in a core where a node plugs in, such as `weight` or `store`. |
| Node | One entry in a slot: a loader, a store or another step. The Zig type is `KernelNode`. Each node names the C++ hook struct that implements it. |
| Hook | The C++ struct, in a `.qkh.hpp` file, that implements a node. The generator inlines it into the core. |
| Graph | A core with its slots filled, or a two-stage or horizontal composite of cores. |
| Build matrix | A list of entries (graph, math order, backend, math-mode tag) that the generator compiles. |
| Math order, math mode | The math order (`fast_lossless` or `mlx`) is the numeric rule a graph must follow. The math mode (`fast`, `precise` or `mlx_safe`) is the Metal compiler setting. `contract.pipelineMathMode` in `fusion/src/contract.zig` maps one to the other. |
| Math-mode tag | The `contract.KernelGroup` value on a build-matrix entry (`smoke`, `qwen4`, `nax_bf16`, `nax_int8`). It is not a package name. |
| NAX | The matrix units of Apple GPUs that Metal 4.0 exposes. |
| LLVM IR, AIR | LLVM IR is the compiler's intermediate form. AIR is Apple's LLVM IR form of a compiled Metal kernel. |
| Mutant | A deliberately changed copy of a kernel, used to show that a check can fail. |
| Candidate, control | In the Qwen4 parity suite, a candidate is a generated fused kernel. The control is the existing Qwen4 kernel that the candidate must match. |

## How this fits the rest of Quicksilver

[`ARCHITECTURE.md`](ARCHITECTURE.md) describes the runtime layers that dispatch kernels. It also describes the precompile step, in [Metal kernels are build outputs](ARCHITECTURE.md#metal-kernels-are-build-outputs). [`QUICKPACK-DESIGN.md`](QUICKPACK-DESIGN.md) defines the `quickpack.yaml` manifests. Epic [#791](https://github.com/quicksilver-ai/quicksilver/issues/791) defines recipes and device matching.

### Why generate fused kernels

A model needs many fused combinations: a matmul with each weight format, followed by each epilogue (bias, residual add, SiLU, quantize). The number of hand-written fused kernels grows with the product of those choices, and each copy can drift from the others. With generation, each loader or epilogue hook exists once. The generator composes hooks into one specialized kernel per graph.

## The groups

Each directory under `packages/groups/` is one group. Each group's `quickpack.yaml` has a `description` field with its one-line purpose. The table gives the boundary in plain words. The last column says what reaches the runtime today.

| Group | Package name | What it holds | Backends | Used at run time today |
|---|---|---|---|---|
| `common` | `quickgroup-common` | The portable C++14 kernel header `include/qs_kernel.h`, smoke kernels, source assembly, and kernel validators. | metal, cuda, rdna4, hip | Yes: header and smoke kernel |
| `fusion` | `quickgroup-fusion` | The fusion graph model, the generator, every fusion graph, and the shared cores and hooks in `kernels/*.qkh.hpp`. | metal, cuda, rdna4, hip | No: tests and parity suite only |
| `nax_bf16` | `quickgroup-nax-bf16` | Standard BF16: the NAX BF16 matmul core, its weight loaders and epilogues, and its zero-overhead proofs. | metal | No: tests only |
| `nax_int8` | `quickgroup-nax-int8` | Fast 8-bit: the NAX INT8 and W8A16 matmul cores, loaders, scale folds, epilogues, and its zero-overhead proofs. | metal | No: tests only |
| `attn` | `quickgroup-attn` | Attention kernels in `shared` and `bf16` folders. The `int8` part has contract types only (`src/int8.zig`). | metal | Yes: through `src/metal_units.zig` |
| `formats` | `quickgroup-formats` | Decode kernels from quantized formats to BF16. | metal, cuda, rdna4, hip | Yes: through `src/metal_units.zig` |
| `llm` | `quickgroup-llm` | The portable `qs.llm` kernels and their ABI. | metal, cuda, rdna4, hip | Yes |
| `ops` | `quickgroup-ops` | Foundation compute kernels, moved without change from `src/metal/qs_ops.metal`. | metal | Yes |
| `nax` | `quickgroup-nax` | Metal 4.0 NAX GEMM, SDPA and QMM kernels, moved without change from `src/metal/`. They are not fusion cores. | metal | Yes |
| `elem` | `quickgroup-elem` | Metal elementwise kernels. | metal | Yes |
| `qwen4` | (no manifest) | The Qwen4 parity and benchmark suites, which dispatch the Qwen4 candidates (`src/candidates_*.zig`). It uses graphs from `fusion`; it does not define any. | not applicable | No: parity suite only |

"Yes" means that the `quicksilver` module imports the group (`build.zig`, the `quicksilver` module imports), or that `src/metal_units.zig` lists its sources for precompile.

In the diagram, an arrow points from a module to a module that it imports. The edges come from each `quickpack.yaml` `dependencies:` list and from the module imports in `build.zig`.

```mermaid
flowchart BT
  core["quicksilver runtime"]
  mu["src/metal_units.zig<br/>(precompile list)"]
  common["common"]
  qf["packages/quickformats"]
  fusion["fusion<br/>graph model, generator, graphs"]
  bf16["nax_bf16<br/>Standard BF16"]
  int8["nax_int8<br/>Fast 8-bit"]
  attn["attn"]
  llm["llm"]
  formats["formats"]
  ops["ops"]
  nax["nax"]
  elem["elem"]
  qwen4["qwen4<br/>parity suite"]
  core --> elem
  core --> llm
  core --> ops
  core --> nax
  core --> mu
  mu --> llm
  mu --> ops
  mu --> nax
  mu --> formats
  mu --> attn
  mu --> common
  fusion --> core
  fusion --> common
  fusion --> qf
  formats --> common
  formats --> qf
  bf16 --> common
  bf16 --> fusion
  int8 --> common
  int8 --> fusion
  attn --> common
  llm --> common
  qwen4 --> fusion
  qwen4 --> core
```

`fusion` imports the runtime only for shared types such as `MathOrder` and `DType`. No runtime module imports `fusion`, `nax_bf16` or `nax_int8`.

### What each group owns in the fusion flow

`fusion/src/graphs.zig` declares every fusion graph and both build matrices, including the BF16 and INT8 graphs. `nax_bf16/src/root.zig` and `nax_int8/src/root.zig` re-export their graphs from it.

Each NAX group owns these files:

- `kernels/*.qkh.hpp`: the group's cores and hooks.
- `units.zig`: the list of the group's `.qkh.hpp` files. `build.zig` passes this list to the generator.
- `kernels/all_units.h`: one header that includes all the group's units, for the host C++ checks.
- `air_proofs.zig`: the group's zero-overhead proofs.
- `src/root.zig`: the group's expected graph counts, checked by its tests.

The GPU tests for each group are in `src/gpu_tests/fusion_nax_bf16.zig` and `src/gpu_tests/fusion_nax_int8.zig`. Moving each group's graphs out of `fusion/src/graphs.zig` is a planned follow-up (see [Gaps](#gaps)).

## The fusion graph model

A fusion graph is a Zig value that the compiler checks at `comptime`. It has three layers.

1. A **core** is the main loop. The kinds are `GemvCore`, `MapCore`, `RopeCore` and `MatmulCore` (`tree.Root` in `fusion/src/tree.zig`).
2. A core has named **slots**. GEMV and matmul cores have `act_prepass`, `act`, `weight`, `k_fold` and `store`. Of these, `weight` and `store` are required. A map core has `in` and `store`. A rope core has one optional `epilogue` slot.
3. A **node** fills a slot. A node can have its own `prologue` and `epilogue` nodes, so a slot can hold a chain. A weight loader node reads and decodes weights. The node in the `store` slot applies the epilogue math, such as a residual add, and writes the output.

A graph (`tree.Graph`) is one root core (`single`), or one of two composites. A `two_stage` graph runs two dispatches in order, with a shared scratch buffer. A `horizontal` graph runs several sibling cores in one launch, and each gets its own range of threadgroups.

No node or contract struct has default field values. If an author leaves out a field, the Zig compile fails. A test in `fusion/src/root.zig` walks the public types to keep this true.

The example below is the BF16 matmul with Q4 weights and a residual-add store. `makeNaxBf16ComposedGraph` in `fusion/src/graphs.zig` builds it from a weight loader and a store node. A different loader in the `weight` slot gives another weight format with the same core.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_q4_g64_residual_bf16"]
    act["act slot<br/>dense BF16 activations"]
    pre["act_prepass slot<br/>(empty)"]
    w["weight slot<br/>MLX affine Q4 G64 loader"]
    kf["k_fold slot<br/>(empty)"]
    core["MatmulCore<br/>NAX BF16"]
    st["store slot<br/>residual-add store"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
```

### The six rules

`tree.assertValidGraph` runs at `comptime`. It checks the root core, each edge between a slot and its node, and graph-wide limits such as the total buffer count. A rule failure stops the build. The message names the parent, child, slot, rule and reason. The function also checks that every node has an implementation for the requested backend.

| Rule (`tree.RuleId`) | What it checks | What failure it stops |
|---|---|---|
| 1 `role_and_arity` | The node's role and its input and output counts are allowed in the slot, and its names are valid C++ identifiers. | A node in a slot that does not accept its role, or a generated name that collides with a C++ keyword. |
| 2 `granularity_and_tile` | The node works at the slot's granularity and declares tile shapes that the slot supports. | A hook written for a different granularity than the slot hands over, or a node with no usable tile shape. |
| 3 `type_pair_width_transform` | Value types, widths and format transforms match across the edge. | A loader whose output type differs from what the core reads. The build finds it before any C++ is written. |
| 4 `context_availability` | The node declares the coordinates it needs, and the slot provides them. | A mask hook that needs row and column indices but does not declare them. |
| 5 `operands_and_bindings` | Extra operands and buffer bindings are valid and within the backend limit. | Duplicate bindings, or more buffers than the backend can bind. |
| 6 `schedule_and_math_order` | The slot supports the node's load schedule, and the math order is not `mlx`. | A graph that claims MLX parity before unfused output types and parity evidence exist. Every `mlx` request fails today. |

The rules do not yet check cross-lane work (one thread reading another thread's registers) or tail safety (correct results when a shape is not a multiple of the tile). The `tree.zig` header says that these rules return when an analysis of compiled AIR can compute those facts.

### Build matrices and math mode

A graph compiles only through an entry in a build matrix (`AotMatrixEntry` in `graphs.zig`). An entry names a graph, a math order, a backend and a math-mode tag. There are two matrices:

- `PHASE1_AOT_MATRIX` drives the C++14 host headers.
- `DEVICE_SMOKE_GRAPHS` drives the Metal device sources. Despite its name, it holds every graph with complete device code, including the Qwen4 and NAX graphs.

`contract.pipelineMathMode` sets each entry's math mode:

- An entry tagged `qwen4` compiles in `mlx_safe` mode.
- Other entries follow their math order. `fast_lossless` gives `fast`. `mlx` would give `precise`, but rule 6 refuses `mlx` today, so every entry on main uses `fast_lossless`.

The tag follows the graph's use, not the package that holds its hooks. The `nax_gemm_i8_*` and `nax_w8a16_*` graphs use `nax_int8` hooks but carry the tag `qwen4`, so they compile in `mlx_safe` mode. Only the `nax_int8_gemm_*` graphs carry the tag `nax_int8`.

## The build flow

Each fused kernel's device source is a build output. The generator writes it into the Zig build cache, and no one commits generated files. `zig build quickgroup-fusion-test` runs steps 1 to 5 below. `zig build zigcheck` runs step 6.

```mermaid
flowchart TD
  graphs["fusion/src/graphs.zig<br/>graphs and build matrices"]
  hooks["*.qkh.hpp cores and hooks<br/>fusion, nax_bf16, nax_int8"]
  header["common/include/qs_kernel.h"]
  gen["qs-fusion-gen<br/>comptime: run the rules, derive Params"]
  all["--all<br/>C++14 host headers"]
  dev["--device-msl<br/>device sources + fusion_kernels.zig"]
  verify["gen_verify.cpp and negative tests<br/>host C++14 compile, -Werror"]
  direct["air_proofs.zig and smoke proofs<br/>hand-written direct kernels"]
  zo["zero-overhead check<br/>LLVM IR and AIR, mutants"]
  users["GPU tests, Qwen4 parity suite"]
  zc["zigcheck<br/>Zig source rules"]
  graphs --> gen
  gen --> all --> verify
  header --> verify
  hooks --> verify
  gen --> dev
  hooks --> dev
  header --> dev
  dev --> zo
  direct --> zo
  dev --> users
  graphs -.-> zc
```

1. **Run the rules.** `qs-fusion-gen` (`fusion/src/gen_main.zig`) imports `graphs.zig`. The Zig compiler runs the six rules on every matrix graph while it builds the generator. An invalid graph means no generator binary.
2. **Derive the parameter layout.** `params.deriveRootAbiLayout` builds the host `Params` struct from the graph. The C++ side never declares its own copy. The build refuses a `Params` larger than the inline-parameter limit (`MAX_INLINE_BYTES`).
3. **Write host headers.** `qs-fusion-gen --all` writes a C++14 header for each `PHASE1_AOT_MATRIX` row. Each header declares `struct Params` with layout assertions that match the Zig layout. `fusion/test/gen_verify.cpp` compiles all headers with `-Werror`. Negative tests show that a wrong hook signature does not compile.
4. **Write device sources.** `qs-fusion-gen --device-msl` writes a device source for each `DEVICE_SMOKE_GRAPHS` row. It also writes `fusion_kernels.zig`, which embeds those sources. Zig code imports it as `qs_fusion_generated`.
5. **Run the zero-overhead check.** `fusion/test/zero_overhead_check.zig` compares generated and hand-written kernels. The next section explains it.
6. **Check Zig source rules.** `zig build zigcheck` parses the repository's Zig files with `std.zig.Ast` and applies the rules in `src/zigcheck/table.zig`, which include rows for the fusion sources.

<details>
<summary>Generator output details</summary>

- `--all` writes `<graph_id>_<backend>.hpp` for each core in each row. A two-stage or horizontal graph gets one per core, and a horizontal graph also gets one for the composite. It also writes `all_matrix_headers.hpp`, which includes `qs_kernel.h`.
- Each host header holds `struct Params` with `sizeof`, `alignof` and offset assertions, the buffer bindings, a narrowed context struct for each hook, and the inline `eval_<slot>` calls.
- `--device-msl` writes one `.metal` file per row, or one per stage for a two-stage graph. Each file is `qs_kernel.h`, the generated header body, the `.qkh.hpp` files that the graph uses, and a `qs_fus__<id>` kernel entry point.
- `--device-msl` also writes `manifest.tsv`, which the cross-backend CI check reads.
- `build.zig` passes the generator the `.qkh.hpp` files it may read: the `fusion` files listed in `build.zig`, and the files in each NAX group's `units.zig`. Each device source includes only the files that its graph's nodes name in `cpp_header`. If a named file is missing from the inputs, the generator fails.

</details>

### The zero-overhead check

The check compares two compiled forms of one kernel. The first is the generated kernel. The second is a short hand-written kernel that calls the same core directly (`::qs_cores::<Core>::run`). The check takes the function body and its attribute groups from the LLVM IR. It renames only the function symbol, local symbols that carry that name, and attribute-group numbers. Then it requires the two texts to be equal. Next it compiles a mutant: the generated source with `+ 1.0f` added at a fixed place. The mutant's IR must differ from the generated IR, or the check fails.

The check covers a fixed set of kernels, not every graph:

| Kernels | What the direct kernel is | What equality shows |
|---|---|---|
| Smoke map core with empty hook chains; smoke rope core with an empty optional slot | The core with no hooks | Empty slots and empty chains add no instructions. |
| The NAX matmul graphs listed in `nax_bf16/air_proofs.zig` and `nax_int8/air_proofs.zig` | The core with the same hook structs, bound by hand | The generated entry point and binding code add no instructions. |

The smoke kernels compile to NVPTX LLVM IR with `zig c++` on every platform, and to AIR on macOS. The NAX kernels compile to Metal 4.0 AIR on macOS only. On macOS the check finds the pinned Metal compiler with `scripts/ci/fetch-pinned.sh --verify metal-toolchain`. Under `CI` a missing compiler fails the check. Outside `CI`, and on other platforms, the check prints `SKIP` for the Metal proofs. The build step is never cached, so it runs on every build.

What the check does not show:

- It does not compare a hooked kernel with a hand-written fused kernel. Hook code is compared only with the same hook code.
- It does not cover the other device graphs.
- It does not measure speed. The paired speed A/B in #223 is still open.

## Standard BF16 and Fast 8-bit

`nax_bf16` and `nax_int8` are two separate groups. Each has its own cores, loaders and epilogues, and both use the fusion graph model.

- **Standard BF16** does the matmul in BF16 on the NAX units. Its loaders read dense BF16 weights or decode quantized weights to BF16.
- **Fast 8-bit** has two cores. The INT8 core multiplies INT8 activations by INT8 weights, and the `k_fold` hooks apply the per-block float scales. The W8A16 core multiplies BF16 activations by INT8 weights. Its loaders read INT8 tiles and packed 4-bit and 8-bit formats.

INT8 inputs carry less precision than BF16 inputs, so the two groups do not give identical results. No measurement on main compares their speed or accuracy. As [Build matrices and math mode](#build-matrices-and-math-mode) says, most Fast 8-bit graphs carry the `qwen4` tag and compile in `mlx_safe` mode.

The `weight` slot makes the weight decoder swappable. A new weight format needs a new loader node and a new graph that puts it in the slot. The core does not change. Rule 3 checks that the loader's output type matches what the core reads. `MatmulCore.weight_value_type` declares a mixed pair, such as INT8 weights with BF16 activations.

<details>
<summary>Files and graph names for each group</summary>

Each group's `units.zig` lists its `.qkh.hpp` files. The weight formats that a group supports are the loader nodes that `fusion/src/graphs.zig` declares for it, so read that file for the current list. The table names where each kind of part lives.

| | Standard BF16 (`nax_bf16`) | Fast 8-bit (`nax_int8`) |
|---|---|---|
| Cores | `NaxBf16MatmulCore` in `nax_bf16_matmul_core.qkh.hpp` | `NaxMatmulCore` and `NaxW8a16Core` in `nax_int8_matmul_core.qkh.hpp` |
| Weight loaders (`weight` slot) | The dense loader is in the core file. Quantized loaders are in the other `kernels/*.qkh.hpp` files. | INT8 tile, W8A16 and paired gate and up loaders are in `nax_int8_k_fold_hooks.qkh.hpp`. Packed-format loaders are in `nax_int8_hint_loaders.qkh.hpp` and `nax_int8_q80_loader.qkh.hpp`. |
| Scale folds (`k_fold` slot) | None | `nax_int8_k_fold_hooks.qkh.hpp`, and the HINT8 fold in `nax_int8_hint_loaders.qkh.hpp` |
| Epilogues (`store` slot) | The plain store is in the core file; the others are in `nax_bf16_epilogues.qkh.hpp`. | `nax_int8_epilogues.qkh.hpp` |
| Graph names | `nax_bf16_gemm_*` | `nax_gemm_i8_*`, `nax_w8a16_*`, `nax_int8_gemm_*` |

</details>

### How a model will get one or the other

On main, nothing chooses between the two groups, because no runtime path selects a fused kernel. The choice will be static: a package or pin decides it, not a flag that a running kernel reads.

Epic #791 owns the mechanisms, and this page does not restate them:

- Device features. A device profile already reports features such as `nax_int8` and `nax_bf16` (`required_features` in `packages/quickdevice`). An Apple10 NAX device reports both. A feature filter therefore only decides whether a group is available; it does not choose between the two.
- Package filters. #791 plans a `target:` filter on package dependencies, so that a package depends on a group only on matching devices. That filter is not on main; #822 adds it.
- Kernel pins. The kernel registry can already pin one registered entry for an operation (`RecipePin`). #791 renames these pins to "kernel pins". It also rules that a recipe holds serving settings only.

## The kernel registry

`src/kernel_groups/registry.zig` defines the data types for kernel registration and load-time selection. `quicksilver.ext.Registry` (`src/ext/plugin_registry.zig`) runs the lifecycle: build, freeze, resolve and shut down. The diagram shows the designed flow. On main, only tests run the resolve and dispatch steps.

```mermaid
sequenceDiagram
  participant G as Group or plugin
  participant R as ext.Registry
  participant L as Loader
  participant T as DispatchTable
  G->>R: registerKernel(KernelDescriptor), while building
  Note over R: freeze() seals each (op, contract major, backend) set
  L->>R: resolveDispatchTable(device, endpoint, requirements, pins)
  R-->>L: DispatchTable
  L->>T: get(OpHandle), on the thread that resolved it, no locks
```

A `KernelDescriptor` names the operation, contract version, backend, registry group name, device-match entry, kernel source or binary, kind and capabilities. The registry group name is a free string, such as `builtin.llm.metal`. It is not a package name or a math-mode tag.

<details>
<summary>What selection checks</summary>

1. The kind. Only `dispatchable` entries resolve; `capability_only` entries never do.
2. The device match, through `devmatch` in `packages/quickdevice`.
3. Contract compatibility: the same major version and an equal or higher minor version.
4. An explicit pin, if the request has one. An unknown or non-matching pin fails.
5. The bundle's own preflight for the backend.

</details>

What main registers and resolves today:

- Outside tests, only `registerBuiltinKernels` in `src/llm_preflight.zig` registers entries. They are `capability_only` records for the built-in `qs.llm` operations, with no kernel attached.
- `llm.preflight` reads those records with `probeKernel`. Outside tests, no code calls `resolveDispatchTable`.
- No code registers the fusion, `nax_bf16` or `nax_int8` kernels.

## Precompile

On macOS the build precompiles the static Metal kernel units listed in `src/metal_units.zig` to `.metallib` files and embeds them in the binary. `ARCHITECTURE.md` describes the [details](ARCHITECTURE.md#metal-kernels-are-build-outputs). The list does not include the generated fused kernels. The zero-overhead check and the `kernel-groups-aot.yml` workflow compile them during checks, but neither ships the output. At run time the GPU tests and the Qwen4 parity suite pass the generated Metal source to the Metal backend, which compiles it.

## Checks

Each group's `quickpack.yaml` names its test command under `scripts.test`. Counts of graphs, proofs and tests come from these commands; this page does not repeat them.

<details>
<summary>Check commands</summary>

| Check | Command | What it shows |
|---|---|---|
| Rules, generator, host headers, zero overhead | `zig build quickgroup-fusion-test` | Steps 1 to 5 of [The build flow](#the-build-flow), plus comptime refusal tests in `fusion/test/` |
| BF16 group | `zig build quickgroup-nax-bf16-test` | The group's tests, including its graph counts |
| INT8 group | `zig build quickgroup-nax-int8-test` | The group's tests, including its graph counts |
| Zig source rules | `zig build zigcheck` | Rules in `src/zigcheck/table.zig` |
| GPU execution | `zig build gpu-test` | Fused kernels run on a Metal device against references (`src/gpu_tests/fusion*.zig`) |
| Qwen4 candidate parity | `zig build qwen4-fus-parity` | Candidates with a Metal control must match it bit for bit. Rows that need an MLX reference are not checked yet. |
| Cross-backend compile | `.github/workflows/kernel-groups-aot.yml` | On pull requests that change `packages/groups/**`: group sources and generated sources compile for CUDA and AMD targets on Linux, and to `.metallib` on macOS |

</details>

## Gaps

| Gap | What closes it |
|---|---|
| No runtime path selects a fused kernel. Fused kernels are not registered, and no load path resolves a `DispatchTable`. | Registration and load-time selection in #221 ("Registration"). |
| Nothing chooses between Standard BF16 and Fast 8-bit. | The package filter (#822) and kernel pins under #791. |
| Fused kernels are not in `src/metal_units.zig`, so they compile from Metal source at run time. | Precompile for generated units ([#723](https://github.com/quicksilver-ai/quicksilver/issues/723), #223). |
| The zero-overhead check covers a fixed set of kernels, and compares hook code only with itself. | Proofs for more graphs; the IR proof tooling in #221 ("Proofs", [#215](https://github.com/quicksilver-ai/quicksilver/issues/215)). |
| The speed of a fused kernel is not measured. | The paired A/B in #223. |
| Rule 6 refuses every `mlx` graph. | Unfused output types and parity evidence, as the rule's message says (#223). |
| The rules do not check cross-lane work or tail safety. | Analysis of compiled AIR, as `fusion/src/tree.zig` describes (#221 "Proofs"). |
| Qwen4 rows that need an MLX reference are not checked by `qwen4-fus-parity`. | Wire the MLX reference from #525 into that suite. |
| Most Fast 8-bit graphs compile in `mlx_safe` mode because they carry the `qwen4` tag. | A decision on the math mode of `nax_int8` graphs, under #223. |
| All graphs live in `fusion/src/graphs.zig`. | Move each group's graphs into the group, as a follow-up to #835 under #221. |
| The `attn` INT8 part has types but no kernels. | INT8 attention kernels in `packages/groups/attn` (#221). |
