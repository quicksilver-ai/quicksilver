# Kernel Groups and Fusion Graphs (KGDAG)

Status: living design page for `quicksilver-ai/quicksilver` main, last checked against commit `849042c3` on 2026-12-21. "We" is the Quicksilver maintainers. We checked the `rdna_sampling` rows against `a071a8cf`. We checked the `formats` row against `cc360cf3`. We checked the `common` row and the `ops --> common` diagram edge against `fd33ab65`. We checked the AMD HSA parity row against `c0412d31` on 2026-12-22. We checked its kernel names, script flags and source path, and the AOT, HSACO and ROCr terms, against `b272be84` on 2026-12-22. We checked the `fusion` row, the GPU execution row and the Cross-backend compile row against `84df38f4` on 2026-12-22. We checked the HSA and `qs-kg-validate` terms against `275fca6e` on 2026-12-22. We checked the AMD HSA parity row's flags and modes, and the diagram edges to `common`, against `da63d42b` on 2026-12-22. We checked the math-mode rows, build-matrix tags, `fusion` imports, R5, `rdna_attn` row, CI jobs, selection order, granularity, Terms and Qwen4 parity rows against `d19347a2` on 2026-12-22. We checked the selection fallback, the SDPA and QMM terms and the `rdna_sampling` test step against `d9417d41` on 2026-12-22. We checked the Math mode term against `562671dd` on 2026-12-22, and the `ops`, `gather` and `elem` rows, the dependency diagram and the lock-section sentence against `d2bb728a` on 2026-12-23. We checked the `ops` and `elem` rows and the diagram edges to `msm` against `e7a0b8ca` on 2026-12-23. We checked Check commands and the zigcheck step against #1516 (`139d0e54`), and their docs-only skips against merge batch 5 (`fc2ebcc05`), on 2026-12-24. We checked the `.unit` sidecar sentences in the `fusion` row, the loader-hook step and the Kernel-group invariants row against `d32baa2e` on 2026-12-23. On 2026-12-25 we checked these parts against `470447c4`: the summary, the math-mode tags and the group table. We also checked the dependency diagram, the launch parameter structs, the build matrices and build flow, registration, the GPU execution row and the first gap. The plan lives in epic [#221](https://github.com/quicksilver-ai/quicksilver/issues/221) (kernel groups) and issue [#223](https://github.com/quicksilver-ai/quicksilver/issues/223) (fusion). This page records what the code does now. The [Gaps](#gaps) section is the one list of what is not done.

Editing rule: this page names the file that owns each set the code grows (cores, loaders, store hooks, graphs, weight formats, counts) and never copies its members. It may list closed enums, such as core kinds, slot names, rule tags and math-mode tags.

## Summary

A kernel group is a package that holds the GPU kernels for one family of operations, such as matmul, attention or format decode. Each group lives under `packages/quickgroup-<name>/`.

A *fusion graph* describes one fused kernel as a graph of parts. *KGDAG* is the implementation of fusion graphs in Quicksilver: the graph types, the generator and the checks. The name is short for kernel groups and DAG fusion. Authors write each part once in C++: a core (the main loop) or a hook (a step that plugs into a core). Each part also has a Zig description. The fusion graph is a Zig value that says which parts make one fused kernel. At build time the generator `qs-fusion-gen` writes each fused kernel's entry point, parameter struct and Metal source from its graph.

The zero-overhead check tests that the generated glue code adds no instructions. The generated kernel must compile to the same code as a hand-written kernel that calls the same core.

Two precision tiers use this design for matmul. The Standard BF16 tier uses the `nax_bf16` group, and the Fast 8-bit tier uses the `nax_int8` group. In both, weight loaders plug into the core's `weight` slot, so one core serves many weight formats.

Four paths in the `quicksilver` runtime select generated (KGDAG) kernels, each from a static table:

- `quickllm.llm.Step.linear` picks one of 13 linear kernels of the two NAX groups (`packages/quickllm/src/llm_linear.zig`). In this repository, only tests call it with those kernels.
- The `mlx_*` layer runs the generated compiled elementwise and GDN fusions (`packages/quickmlx/src/kgdag_compiled.zig`).
- The GEMM routes in `packages/quickgroup-ops-host/src/ops.zig` run the generated `ops` and `nax` matmul kernels.
- `packages/quickgroup-ops-host/src/mlx_nax_qmm.zig` runs two generated `nax` QMV kernels.

The other generated kernels run only in GPU tests. [Gaps](#gaps) lists what is missing.

### Why generate fused kernels

The number of hand-written fused kernels grows with the product of weight formats and output steps (bias, residual add, SiLU, quantize). Each copy can drift from the others. With generation, each loader and output step exists once, and the generator composes them into one specialized kernel per graph.

## Terms

| Term | Meaning |
|---|---|
| Kernel group | A package in `packages/quickgroup-<name>/` that holds the kernels for one family of operations. |
| DAG | Directed acyclic graph: nodes joined by one-way edges, with no cycles. A fusion graph is a DAG of parts. |
| GEMV, GEMM | General matrix-vector multiply, and general matrix-matrix multiply. |
| SDPA | Scaled dot-product attention. |
| QMM | Quantized matrix multiply: a GEMM whose weights are stored in a quantized format. |
| BF16 | Brain floating point: a 16-bit float with the same 8-bit exponent as FP32. |
| INT8 | An 8-bit integer type. |
| Core | The main loop of a fused kernel. A core has a kind (map, rope, GEMV or matmul), which fixes its slots, and an implementation, which is a C++ struct in a `.qkh.hpp` file. |
| Slot | A named place in a core where a node plugs in, such as `weight` or `store`. |
| Node | The Zig description of one part in a slot: its contract, its CPU reference and the C++ hook that implements it. The Zig type is `KernelNode`. |
| Hook | The C++ struct, in a `.qkh.hpp` file, that implements a node. The generator inlines it into the core. |
| Weight loader | A node in the `weight` slot. It reads weights and decodes them to the type the core uses. |
| Store hook | The node in the `store` slot, and its C++ hook. It applies the output step, such as a residual add, and writes the result. |
| W8A16 | 8-bit (INT8) weights with 16-bit (BF16) activations. |
| Precision tier | The set of kernel groups that a model would use for one compute precision of matmul: Standard BF16 or Fast 8-bit. |
| Proof | One pair of kernels that the zero-overhead check compares. |
| KGDAG | The implementation of fusion graphs in Quicksilver. Write "fusion graph" for the concept and "KGDAG" for this code. |
| Fusion graph, graph | A description of one fused kernel: one root core with its slots filled, or a horizontal composite of cores. In code it is a tree (`fusion/src/tree.zig`). |
| Build matrix | A list of entries (graph, math order, backend, math-mode tag) that the generator turns into source at build time. |
| Math order | The reduction order a graph must follow. `fast_lossless` is Quicksilver's own fixed order. `mlx` matches stock MLX ([math order selection](ARCHITECTURE.md#math-order-selection)). |
| Math mode | The Metal compiler setting (`packages/quicksilver-core/backend/math_mode.zig`, re-exported by `packages/quicksilver-core/types.zig`). `fast` allows fast math. `precise` uses `MTLMathModeSafe` with precise FP32 functions and without floating-point contraction. `mlx_safe` uses `MTLMathModeSafe` with fast FP32 functions and contraction enabled, as stock MLX's run-time kernels do. `mlx_stock` uses `MTLMathModeSafe` with precise FP32 functions and contraction enabled, as stock MLX's `-fno-fast-math` metallib build does. Only `mlx_*` ABI calls use `mlx_stock`. `qs-fusion-gen` precompiles `mlx_stock` only for the `ops` and `nax` matmul graphs in its allowlist (`MLX_STOCK_ALLOWLIST` in `fusion_gen_main.zig`), and refuses it for every other graph. |
| Math-mode tag | The `math_mode.KernelGroup` value (re-exported by `contract.zig`) on a build-matrix entry: `smoke`, `qwen4`, `nax_bf16`, `nax_int8`, `attn`, `attn_precise`, `native_precise` or `mlx_abi`. No graph uses `attn` or `attn_precise` since the `attn` group was removed. It is not a package name. |
| Smoke kernel | A minimal kernel that tests the generator and the toolchain. It is not a model operation. The `smoke` math-mode tag also covers two more sets in `fusion/src/graphs.zig`. The fusion extension graphs run on Metal in GPU tests (`packages/quickgroup-fusion/test/gpu/fusion_x.zig`). The example graphs exist only as host headers. They are the `smoke` graphs whose `meta_` entry sets `emit_device = false`, so they are in `PHASE1_AOT_MATRIX` but not in `DEVICE_SMOKE_GRAPHS`. |
| NAX | The matrix units of Apple GPUs that Metal 4.0 exposes. |
| LLVM IR, AIR | LLVM IR is the compiler's intermediate form. AIR is Apple's LLVM IR form of a compiled Metal kernel. |
| AOT | Ahead of time: compiled at build time instead of at run time. |
| HSACO | An AMD GPU code object file (`.hsaco`) that LLVM builds for an RDNA or CDNA chip. |
| HSA | Heterogeneous System Architecture: the HSA Foundation's standard GPU queue interface, which ROCr implements for AMD GPUs. |
| ROCr | The ROCm runtime library, `libhsa-runtime64.so`. The parity harness loads code objects through it with `hsa_loader.zig`. The `rdna4_hsa` runtime backend has its own loader, `packages/quicksilver-core/backend/hsa_api.zig`. |
| `qs-kg-validate` | The kernel-group AOT artifact validator ([`validate_cli.zig`](../packages/quickgroup-common/src/validate_cli.zig)). `zig build qs-kg-validate` builds it. |
| Mutant | A deliberately changed copy of a kernel, used to show that a check can fail. |

## How this fits the rest of Quicksilver

[`ARCHITECTURE.md`](ARCHITECTURE.md) describes the runtime layers that dispatch kernels, and the precompile step in [Metal kernels are build outputs](ARCHITECTURE.md#metal-kernels-are-build-outputs). [`QUICKPACK-DESIGN.md`](QUICKPACK-DESIGN.md) defines the `quickpack.yaml` manifests. Epic [#791](https://github.com/quicksilver-ai/quicksilver/issues/791) defines recipes, device matching and package filters.

## The groups

Each group has the folder `packages/quickgroup-<name>/`. A group name with `_` has `-` in its folder name: the group `nax_bf16` is in `packages/quickgroup-nax-bf16/`. `packages/quickgroup-catalog` and the `packages/quickgroup-*-host` packages are not groups. Paths on this page such as `fusion/src/tree.zig` start at the folder of the group. Each group's `quickpack.yaml` states its purpose in `description` and its backends in `endpoints`. The last column says how far each group reaches today.

"Imported by the runtime" means the `quicksilver` module's `imports` list in `build.zig` names the group. "Precompiled" means `packages/quickgroup-catalog/src/metal_units.zig` lists its sources. "Dispatch API" means the group's host package (`packages/quickgroup-nax-bf16-host`, `packages/quickgroup-nax-int8-host`) selects and dispatches its generated kernels, and `build.zig` exports both as public modules. Only the GPU tests call the dispatch APIs. `quickllm.llm.Step.linear` does not use them: it binds its 13 linear kernels through `packages/quickgroup-catalog/src/metal_units.zig`.

| Group | Package name | What it holds | `endpoints` | Status on main |
|---|---|---|---|---|
| `common` | `quickgroup-common` | The portable C++14 kernel header `include/qs_kernel.h`, shared math headers in `include/` that other groups' kernels include (such as `qs_rope_math.h`), smoke kernels, source assembly and kernel validators. | metal, cuda, rdna4, hip | Imported by the runtime; smoke kernel precompiled |
| `fusion` | `quickgroup-fusion` | The graph model (`src/tree.zig`) and the generator library (`src/params.zig`, `src/codegen.zig`). The smoke, extension and `mlx_*` compiled elementwise fusion nodes, graphs, MLX references, and build matrices (`src/graphs.zig`, `src/mlx_references.zig`, `src/mlx_compiled_graphs.zig`), and their cores and hooks in `kernels/` (listed in `units.zig`). Standalone portable kernels in `kernels/*.qk.hpp`, each declared in its `.unit` sidecar, with Metal sources in `msl.zig` and CPU references in `src/rdna_*_ref.zig`. | metal, cuda, rdna4, hip | Precompiled; the `mlx_*` compiled fusions are dispatched at run time (`packages/quickmlx/src/kgdag_compiled.zig`); the other graphs in GPU tests only |
| `nax_bf16` | `quickgroup-nax-bf16` | The Standard BF16 cores, loaders and store hooks, their 6 `Step.linear` graphs, and zero-overhead proofs. | metal | Dispatch API; GPU tests; `Step.linear` runs all 6 of its kernels |
| `nax_int8` | `quickgroup-nax-int8` | The Fast 8-bit cores, loaders, scale folds and store hooks, their 7 `Step.linear` graphs, and zero-overhead proofs. | metal | Dispatch API; GPU tests; `Step.linear` runs all 7 of its kernels |
| `formats` | `quickgroup-formats` | A quantize kernel that writes F32 activations as Q8_1 F32 blocks (`kernels/qs_formats_quant.qk.hpp`). HINT2 to HINT6 unpack kernels, the HINT rotation and HC kernels (`kernels/qs_formats_hint_rot.qk.hpp`), the HINT format table (`hint_v2.zig`) and the HINT decode headers that the `rdna_matmul` and `rdna_moe` HINT kernels include. | metal, cuda, rdna4, hip | Precompiled; GPU tests; `qs-rdna-hint-verify` runs the HINT kernels ([Checks](#checks)) |
| `llm` | `quickgroup-llm` | The portable `quickllm.llm` kernels and their ABI. | metal, cuda, rdna4, hip | Imported by the runtime; precompiled |
| `ops` | `quickgroup-ops` | Foundation compute kernels, originally moved without change from `src/metal/qs_ops.metal`. Also stock MLX 0.33.0 kernels (`kernels/qs_mlx_*.metal`). Most are instantiation wrappers: files that instantiate the stock MLX templates in `packages/mlx_stock_metal`. A few, such as the split-K NAX GEMM files, adapt a stock kernel. Each file's header says which kind it is. The BF16, Q4 and Q2 matmul kernels are generated from the core `kernels/ops_matmul_core.qkh.hpp` and the graphs in `src/graphs.zig`. | metal | Imported by the runtime; precompiled; the `mlx_*` ABI dispatches the MLX kernels (`packages/quickmlx/src/stock_*.zig`); `packages/quickgroup-ops-host/src/ops.zig` dispatches the generated matmul kernels |
| `gather` | `quickgroup-gather` | Stock MLX 0.33.0 quantized gather matmul kernels in `kernels/*.metal`, wrapping headers in `packages/mlx_stock_metal`. | metal | Precompiled; the `mlx_*` ABI dispatches them through `packages/quickmlx/src/stock_route.zig` |
| `nax` | `quickgroup-nax` | Metal 4.0 NAX GEMM, SDPA and QMM kernels, originally moved without change from `src/metal/`. Six GEMM and QMV kernels are generated from the core `kernels/nax_ops_core.qkh.hpp` and the graphs in `src/graphs.zig`, whose entries carry the `nax_bf16` tag. | metal | Imported by the runtime; precompiled; `packages/quickgroup-ops-host/src/ops.zig` and `packages/quickgroup-ops-host/src/mlx_nax_qmm.zig` dispatch the generated kernels |
| `elem` | `quickgroup-elem` | Metal elementwise kernels. Since #1454, the stock MLX kernels that this group held are in `ops`. | metal | Imported by the runtime; precompiled |
| `rdna_sampling` | `quickgroup-rdna-sampling` | AMD RDNA assembly (`.s`) sampling kernels, with a CPU reference. The gfx1151 file is copied from [ROCm/plasm](https://github.com/ROCm/plasm). The gfx1201 file is a local translation of it. `PROVENANCE.tsv` pins each file's SHA-256 and its upstream commit, which for the gfx1201 file is the commit of the file it was translated from. | hip, rdna4 (package-matching labels, not a runtime choice) | Kernel Groups AOT assembles and validates each `.s` file ([Checks](#checks)); `zig build test` runs the provenance, ABI and CPU-reference tests (`quickgroup-rdna-sampling-test`). No runtime backend runs them |
| `rdna_attn` | `quickgroup-rdna-attn` | AMD RDNA assembly (`.s`) attention kernels ported from [ROCm/plasm](https://github.com/ROCm/plasm) for gfx1151 and gfx1201, with CPU references: attention selection, decode attention (`qsa_attn`, `qsa_combine`) and prefill attention (`qsa_attn_pf`) over an F32 KV cache, and four `63fd4bb` kernels over an F16 KV cache (`qsa_qk_rope_kv16` and `qsa_attn_kv16` for both chips, `pf_qsa_fattn_kv16` for gfx1151 only, `qsa_attn_pf_kv16` for gfx1201 only). `PROVENANCE.tsv` pins each file's upstream commit and local SHA-256. | hip, rdna4 (package-matching labels, not a runtime choice) | Kernel Groups AOT assembles and validates each `.s` file ([Checks](#checks)); `zig build test` runs the provenance, ABI and CPU-reference tests (`quickgroup-rdna-attn-test`) and the mock-HSA parity harness tests (`rdna-hsa-parity-test`). The Wave 1B parity script runs the three gfx1151 F16 KV cache kernels. No runtime backend runs them |
| `rdna_recurrent` | `quickgroup-rdna-recurrent` | AMD RDNA assembly kernels ported from ROCm/plasm for gfx1151 and gfx1201, with CPU references: the Gated DeltaNet prefill scans `pf_gdn_scan` and `pf_gdn_scan_h` (gfx1151 only, up to 2048 tokens), three `k_delta128_*` decode kernels, and seven `63fd4bb` prefill helpers (conv `pf_conv_c`, HC `pf_hc_cn` and `pf_hc_silu` for gfx1151 only, PLE `pf_misc_ple_gate` and `pf_misc_ple_conv`, `pf_misc_rowdot`, `pf_misc_rowcopy`), and `_hf` forms of four GDN kernels for the Hugging Face head order of SafeTensors HINT packs. | hip, rdna4 (package-matching labels) | Same checks as `rdna_attn` (`quickgroup-rdna-recurrent-test`). The parity harness runs `pf_gdn_scan`, the Wave 1B parity script runs the eight gfx1151 `63fd4bb` kernels, and `qs-rdna-hint-verify` runs the `_hf` kernels. No runtime backend runs them |
| `rdna_matmul` | `quickgroup-rdna-matmul` | AMD RDNA assembly Qwen4 matmul kernels ported from ROCm/plasm for gfx1151 and gfx1201, with CPU references that add in f64: prefill GEMM (`pf_gemm_*_c512`, up to 512 tokens per chunk, and 21 gfx1151-only `pf_gemm_*_c2048` kernels, up to 2048 tokens per chunk) and decode GEMV (`k_gemv_*`, `k_lmhead_*` and others). Kernels for HINT weights written in this repository: C++ `kernels/qs_rdna_hint_*.qk.hpp` for both chips, and 12 gfx1151 `.s` files from `scripts/gen-rdna-hint-gfx1151-asm.py`. | hip, rdna4 (package-matching labels) | Same AOT and unit checks (`quickgroup-rdna-matmul-test`). The Wave 1A parity script runs 16 `c2048` kernels, and `qs-rdna-hint-verify` runs the HINT kernels and `pf_gemm_bf16_ba_c2048` ([Checks](#checks)). No runtime backend runs them |
| `rdna_moe` | `quickgroup-rdna-moe` | AMD RDNA assembly Qwen4 MoE kernels ported from ROCm/plasm for gfx1151 and gfx1201, with CPU references: grouped prefill (`pf_gemm_moe_*`; the six gfx1151-only FP16 WMMA kernels take up to 8192 tokens), gfx1151-only routing (`pf_moe_topk`, `pf_moe_group`, up to 16384 tokens), and decode (`k_moe_*`). Kernels for HINT weights written in this repository: C++ `kernels/qs_rdna_hint_moe_*.qk.hpp` for both chips, and 12 gfx1151 `.s` files from `scripts/gen-rdna-hint-gfx1151-asm.py`. | hip, rdna4 (package-matching labels) | Same AOT and unit checks (`quickgroup-rdna-moe-test`). The Wave 1A + 1.5 parity script runs the eight `63fd4bb` prefill kernels, and `qs-rdna-hint-verify` runs the HINT kernels ([Checks](#checks)). No runtime backend runs them |
| `rdna_drafter` | `quickgroup-rdna-drafter` | AMD RDNA assembly Qwen4 DFlash-2 speculative drafter kernels (`k_df_*`) ported from ROCm/plasm for gfx1151 and gfx1201, with CPU references. | hip, rdna4 (package-matching labels) | Same AOT and unit checks (`quickgroup-rdna-drafter-test`). No runtime backend runs them |

In the diagram, an arrow points from a module to a module that it imports. The edges come from each manifest's `dependencies:` list and from the module imports in `build.zig`.

```mermaid
flowchart BT
  core["quicksilver runtime"]
  mu["packages/quickgroup-catalog/src/metal_units.zig<br/>(precompile list)"]
  common["common"]
  qf["packages/quickformats"]
  fusion["fusion<br/>graph model, generator library"]
  bf16["nax_bf16<br/>Standard BF16"]
  int8["nax_int8<br/>Fast 8-bit"]
  llm["llm"]
  formats["formats"]
  ops["ops"]
  nax["nax"]
  elem["elem"]
  gather["gather"]
  msm["packages/mlx_stock_metal<br/>stock MLX Metal headers"]
  rdna["rdna_sampling<br/>AMD assembly"]
  rdna_attn["rdna_attn<br/>AMD assembly"]
  rdna_amd["rdna_recurrent, rdna_matmul,<br/>rdna_moe, rdna_drafter<br/>AMD assembly"]
  core --> common
  core --> qf
  core --> elem
  core --> llm
  core --> ops
  core --> nax
  core --> mu
  core --> msm
  mu --> elem
  mu --> llm
  mu --> ops
  mu --> nax
  mu --> formats
  mu --> common
  mu --> fusion
  mu --> gather
  gather --> msm
  ops --> msm
  fusion --> core
  fusion --> common
  fusion --> qf
  formats --> common
  formats --> qf
  bf16 --> common
  bf16 --> fusion
  int8 --> fusion
  ops --> fusion
  nax --> fusion
  elem --> common
  llm --> common
  nax --> common
  ops --> common
  rdna --> common
  rdna_attn --> common
  rdna_amd --> common
  rdna_amd -->|"all but rdna_recurrent"| qf
  rdna_amd -->|"rdna_moe"| fusion
```

`fusion` imports the runtime for shared types such as `MathOrder` and `DType`. The code that dispatches the kernels of `ops`, `nax`, `llm`, `nax_bf16` and `nax_int8` is in the `packages/quickgroup-*-host` packages. They import the runtime and the catalog, and the catalog imports the kernels, so this code cannot be in the groups. No runtime module imports `fusion`, `nax_bf16` or `nax_int8`.

The generator (`packages/quickgroup-catalog/src/fusion_gen_main.zig`) and its check programs (`tools/fusion_*`) sit outside every group. `fusion_gen_main.zig` and `fusion_zero_overhead_check.zig` import the graphs of `fusion`, both NAX groups, `nax`, `ops`, `elem` and `llm`. The other groups import `fusion`, so these imports inside `fusion` would make a dependency cycle. The positive program, `fusion_gen_verify.cpp`, includes the generated matrix headers and the generated `<group>_all_units.h` umbrella headers. The negative program, `fusion_neg_matrix_hook_mismatch.cpp`, includes the generated matrix headers and also some group `.qkh.hpp` files directly.

<details>
<summary>Files that each NAX group owns</summary>

- `kernels/*.qkh.hpp`: the group's cores and hooks.
- `units.zig`: the single list of the group's `.qkh.hpp` files (`KERNEL_UNITS`). `build.zig` passes it to the generator and generates the `<group>_all_units.h` umbrella header from it for host C++ checks.
- `air_proofs.zig`: the group's zero-overhead proofs.
- `src/dispatch.zig` in the group's host package (`packages/quickgroup-nax-bf16-host` or `packages/quickgroup-nax-int8-host`): the group's typed dispatch API. It maps a composition (core, weight format, output step) to a generated kernel, and refuses a composition it does not support. Before it encodes a dispatch, it checks the Metal pipeline's thread limit, SIMD width and static threadgroup memory (the occupancy-floor gate).
- `src/graphs.zig`: the group's nodes, graphs and host `Params` types. Its `DEVICE_SMOKE_GRAPHS` and `PHASE1_AOT_MATRIX` are built from its `graph_*` declarations (see [Build matrices and math mode](#build-matrices-and-math-mode)).
- `src/root.zig`: re-exports of the group's graphs (and, for `nax_int8`, nodes) from `src/graphs.zig`, and the expected numbers of entries in its two matrices that carry the group's math-mode tag.
- GPU tests in `packages/quickgroup-nax-bf16/test/gpu/` and `packages/quickgroup-nax-int8/test/gpu/`.

</details>

### Launch parameter structs

Zig owns the launch parameters of the Metal and portable group kernels: the parameter structs, `enum(u32)` constants and threadgroup widths. `common` (`qs_smoke_abi.zig`), `elem`, `formats`, `fusion`, `llm` and `ops` each declare them in a `qs_<name>_abi.zig` file, for example `ops/qs_ops_abi.zig`. `fusion` has three such files (`qs_routing_abi.zig`, `qs_rdna_decode_ops_abi.zig`, `qs_rdna_qwen4_aux_abi.zig`), and `nax` has three. The `rdna_*` groups declare their kernel argument layouts as `extern struct` types in `root.zig`. `common/kernel_abi.zig` writes the Metal and portable C++14 text from these declarations. It allows only naturally aligned scalar fields, exhaustive `enum(u32)` types and fixed arrays of those. An unsupported field type or implicit padding is a compile error, so Zig and the kernels always use the same layout.

`Encoder.setValue` refuses hand-written parameter structs at compile time (`packages/quicksilver-core/encoder.zig`, `isAllowedSetValueType` in `packages/op_contract/root.zig`). It accepts a struct only if the struct is an `extern struct` that declares `pub const qs_kernel_abi: op_contract.ParamsTag`, or a generated KGDAG `Params` type (`params.HostParamsType` or `params.HorizontalHostParamsType`). Any other struct is a compile error. The check reads only the tag and the type, not the fields. Values that are not structs are accepted.

`common` (smoke kernel), `elem`, `formats`, `fusion`, `llm` and `ops` also commit the generated text as a `qs_<name>_abi.h` file. A test in each group compares that file byte for byte with the Zig output. Do not edit a `qs_*_abi.h` file by hand. Change the Zig file, then put its new output in the header. No build step writes the header: the group's test fails and prints the expected text (the `PORTABLE_HEADER` constant of the Zig file). The `nax` group adds its generated structs to its Metal sources and has no header file.

## The fusion graph model

A fusion graph is a Zig value that the compiler checks at `comptime`. It has three layers.

1. A core is the main loop. Its kind is one of `GemvCore`, `MapCore`, `RopeCore` and `MatmulCore` (`tree.Root` in `fusion/src/tree.zig`). Many C++ implementations share one kind.
2. A core has named slots. GEMV and matmul cores have `act_prepass`, `act`, `weight`, `k_fold` and `store`, and of these `weight` and `store` are required. They also have the optional index slots `lhs_index` and `rhs_index`. A map core has `in` and `store`, and the optional index slots `src_index` and `dst_index`. An index slot holds a node that turns coordinates into an index or offset (`GemvIndexSlots` and `MapIndexSlots` in `fusion/src/tree.zig`). A rope core has one optional `epilogue` slot.
3. A node fills a slot. A node can have its own `prologue` and `epilogue` nodes, so a slot can hold a chain.

A graph (`tree.Graph`) is one root core (`single`), or a `horizontal` composite. A `horizontal` graph runs several sibling cores in one launch, and each gets its own range of threadgroups.

No node or contract struct has default field values. If an author leaves out a field, the Zig compile fails. A test in `fusion/src/root.zig` walks the public types to keep this true.

The example below is the BF16 matmul with Q4 weights and a residual-add store hook. `makeNaxBf16ComposedGraph` in `nax_bf16/src/graphs.zig` builds it from a weight loader and a store hook. A different loader in the `weight` slot gives another weight format with the same core.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_q4_g64_residual_bf16"]
    act["act slot<br/>dense BF16 activations"]
    pre["act_prepass slot<br/>(empty)"]
    w["weight slot<br/>MLX affine Q4 G64 loader"]
    kf["k_fold slot<br/>(empty)"]
    core["MatmulCore<br/>NAX BF16"]
    st["store slot<br/>residual-add store hook"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
```

### The six rules

`tree.assertValidGraph` runs at `comptime`. It checks each edge between a slot and its node against six rules (`tree.RuleId`): role, granularity, value types, coordinates, operands, and load schedule with math order. It also checks graph-wide limits and that every node has an implementation for the requested backend. A failure stops the build.

<details>
<summary>The six rules in detail</summary>

A rule failure names the parent, child, slot, rule and reason. A missing backend implementation names the graph, the node and the backend.

| Rule (`tree.RuleId`) | What it checks | What failure it stops |
|---|---|---|
| `rule1_role_and_arity` | The node's role and its input and output counts are allowed in the slot. Its names are valid C++ identifiers. | A node in a slot that does not accept its role, or a generated name that collides with a C++ keyword. |
| `rule2_granularity_and_tile` | The node works at the slot's granularity (element, row segment, 2-D tile or 1-D block) and declares tile shapes that the slot supports. | A hook written for a different granularity than the slot hands over, or a node with no usable tile shape. |
| `rule3_type_pair_width_transform` | Value types, widths and format transforms match across the edge. | A loader whose output type differs from what the core reads. The build finds it before any C++ is written. |
| `rule4_context_availability` | The slot provides every coordinate that the node declares. Some roles must declare certain coordinates. | A hook that requests a coordinate, such as a row index, that the slot does not provide. A mask hook that does not declare row and column indices. A hook that uses an undeclared coordinate in C++ fails to compile instead, because its generated context struct has only the declared fields. |
| `rule5_operands_and_bindings` | Extra operands and buffer bindings are valid and within the backend limit. | Duplicate bindings, or more buffers than the backend can bind. |
| `rule6_schedule_and_math_order` | The slot supports the node's load schedule (the order in which it reads input). `MathOrder.mlx` is admitted only for graphs registered in `fusion/src/mlx_references.zig`. | A node whose load schedule the slot does not allow. Any graph not listed in `fusion/src/mlx_references.zig` that requests the `mlx` math order. |

</details>

### Build matrices and math mode

A graph compiles only through an entry in a build matrix (`AotMatrixEntry` in `fusion/src/graphs.zig`). There are two kinds of matrix, `PHASE1_AOT_MATRIX` and `DEVICE_SMOKE_GRAPHS`. The `src/graphs.zig` of `fusion`, `nax_bf16`, `nax_int8`, `nax`, `ops`, `elem` and `llm` each have one of each kind. Nobody writes these lists by hand. `gen_table.collectAotMatrix` and `gen_table.collectDeviceGraphs` (`fusion/src/gen_table.zig`) collect every `pub const graph_<name>: tree.Graph` of the file, in declaration order:

- The file's `GROUP_DEFAULTS` gives each graph its tag, math order, backends and math modes.
- A graph that needs other values declares `pub const meta_<name>: gen_table.GraphMeta` beside it. Each field that `meta_<name>` sets replaces the default.
- A public `tree.Graph` whose name does not start with `graph_`, a `meta_` without its graph, and a graph listed twice for one backend are compile errors.
- The `fusion` matrices also take the `mlx_*` entries (`mlx_compiled.MATRIX` and `mlx.MATRIX`).

The generator joins the matrices of each kind into one list:

- `PHASE1_AOT_MATRIX` drives the C++14 host headers. Its rows for CUDA, HIP and RDNA 4 all carry the `smoke` tag. No fused kernel runs on those backends.
- `DEVICE_SMOKE_GRAPHS` drives the Metal device sources. Despite its name, the joined list holds graphs of every tag. The `fusion` list holds `smoke`, `qwen4` and `mlx_abi` entries. A graph with `emit_device = false` is only in `PHASE1_AOT_MATRIX`. In each file, `validateMatrices` requires each entry to also be in that file's `PHASE1_AOT_MATRIX`, with the same backend and tag.

An entry that lists math modes is precompiled in each of them. The `ops` matmul graphs list `precise` and `mlx_stock`. The `nax` and `elem` graphs and the other `ops` graphs list `mlx_safe` and `mlx_stock`. For every other entry, `math_mode.pipelineMathMode` (in `packages/quicksilver-core/backend/math_mode.zig`, re-exported by `contract.zig`) sets the one math mode. It uses `math_mode.groupMathMode(group)` when the tag has an override, and `math_mode.fromOrder(order)` otherwise:

- Entries tagged `qwen4`, `nax_int8` or `mlx_abi` compile in `mlx_safe` mode (`MTLMathModeSafe` with FP contraction ON).
- Entries tagged `native_precise` compile in `precise` mode. The `ops` matmul graphs carry it.
- Entries tagged `smoke` or `nax_bf16` follow `math_mode.fromOrder(order)`. `fast_lossless` gives `fast`, and `mlx` gives `precise`. The `mlx_abi` entries use the `mlx` order. All other entries use `fast_lossless`.

Every prebuilt multi-op fusion in the `mlx_*` layer (`packages/quickmlx/src/compile_fuse.zig` and `packages/quickmlx/src/fusion_match.zig`) is generated by KGDAG (`fusion/src/mlx_compiled_graphs.zig`) and registered in `fusion/src/mlx_references.zig`, with build-flattened stock MLX 0.33.0 operator preludes prepended by `qs-fusion-gen`.

One exception is run-time `mx.compile` chains. A user closure passed to `mx.compile` is not a fusion graph in two cases: its elementwise chain matches no prebuilt entry in `compile_fuse.zig`, or its tensors need offsets wider than 32 bits (`packages/quickmlx/src/kgdag_compiled.zig`). Such a closure runs through `packages/quickmlx/src/compile_kernel.zig`. That file writes MLX 0.33.0-compatible Metal source at run time and compiles it in `mlx_safe` mode on first use. A build-time generator cannot list every user closure ahead of time. `compile_kernel.zig` is the only fusion path in the `mlx_*` layer that is not a KGDAG graph.

Every entry in the two matrices of `packages/quickgroup-nax-int8/src/graphs.zig` carries the `nax_int8` tag. The counts are `EXPECTED_DEV_GRAPH_COUNT` and `EXPECTED_AOT_GRAPH_COUNT` in `packages/quickgroup-nax-int8/src/root.zig`. Every graph built over the `nax_int8/` headers shares one tag and compiles in `mlx_safe` mode.

## The build flow

The generator writes each fused kernel's source into the Zig build cache. Its output is not committed. `zig build quickgroup-fusion-test` runs steps 1 to 5 below, and `zig build zigcheck` runs step 6. `zig build test` runs both. [Checks](#checks) says which CI events run it.

```mermaid
flowchart TD
  graphs["src/graphs.zig of fusion, nax_bf16, nax_int8,<br/>nax, ops, elem, llm<br/>nodes, graphs, build matrices"]
  hooks["*.qkh.hpp cores and hooks<br/>listed in each composable group's units.zig"]
  header["common/include/qs_kernel.h"]
  gen["qs-fusion-gen<br/>comptime: run the rules, derive Params"]
  all["--all<br/>C++14 host headers"]
  dev["--device-msl<br/>Metal sources, fusion_metal_units.zig,<br/>fusion_kernels.zig"]
  verify["fusion_gen_verify.cpp and negative tests<br/>host C++14 compile, -Werror"]
  direct["air_proofs.zig and smoke proofs<br/>hand-written direct kernels"]
  zo["zero-overhead check<br/>LLVM IR and AIR, mutants"]
  users["runtime: Step.linear, mlx_* layer, ops.zig GEMM routes<br/>GPU tests"]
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

1. Run the rules. `qs-fusion-gen` (`packages/quickgroup-catalog/src/fusion_gen_main.zig`) imports the seven `graphs.zig` files (`fusion`, `nax_int8`, `nax_bf16`, `nax`, `ops`, `elem`, `llm`) and joins their matrices. The Zig compiler runs the six rules on every matrix graph while it builds the generator. An invalid graph means no generator binary.
2. Derive the parameters. `params.HostParamsType` builds the host `Params` struct from the graph, and `params.deriveRootAbiLayout` computes its layout and buffer bindings. The C++ side never declares its own copy.
3. Write host headers. `qs-fusion-gen --all` writes a C++14 header for each `PHASE1_AOT_MATRIX` row. `tools/fusion_gen_verify.cpp` compiles all headers with `-Werror`. Negative tests, such as `fusion_neg_matrix_hook_mismatch.cpp`, show that a wrong hook signature does not compile.
4. Write Metal sources and precompile them. `qs-fusion-gen --device-msl` writes a Metal source for each `DEVICE_SMOKE_GRAPHS` row, plus `fusion_metal_units.zig` and `fusion_kernels.zig`. `packages/quickgroup-catalog/src/metal_units.zig` adds the units in `fusion_metal_units.zig` to the same `units` table as the static units. For each unit, `fusion_metal_units.zig` also holds the named buffer slots, the index of the parameter buffer and a generated `Params` struct. `Step.linear` reads them with `metal_units.bufferSlot` and `metal_units.FusionParams`, so it types no slot number or parameter struct by hand. The group dispatchers take the same slots and `Params` types from the graph. `qs-aot` precompiles each generated unit for its declared math modes into the embedded `.metallib` table.

   The library does not get every generated unit. Each runtime module that dispatches generated kernels lists them in a manifest that imports nothing: `packages/quickgroup-ops/ops_kernels.zig`, `packages/quickgroup-ops/mlx_nax_qmm_kernels.zig`, `packages/quickgroup-llm/llm_kernels.zig`, `packages/quickgroup-llm/kv_kernels.zig`, `packages/quickgroup-catalog/src/llm_linear_kernels.zig` and, only with `-Dexport-mlx-abi=true`, `packages/quickgroup-catalog/src/compiled_kernels.zig`. `build.zig` passes the joined `USED_KERNELS` lists to `qs-fusion-gen --device-msl --only-file`, which refuses a name that matches no graph. The library and the other shipped artifacts get only these units. Test builds get every unit. In the library, the dispatchers look up units only through their manifest. `metal_units.getDeclared` refuses a kernel that is not in the manifest at compile time. `metal_units.findDeclared` returns null for it at run time, and the dispatcher returns `FunctionNotFound`.
5. Run the zero-overhead check. `tools/fusion_zero_overhead_check.zig` compares generated and hand-written kernels. The next section explains it.
6. Check Zig source rules. `zig build zigcheck` parses the Zig files that git knows (tracked files, and new files that no ignore rule matches) with `std.zig.Ast` and applies the rules in `tools/zigcheck/rows/` (joined in `tools/zigcheck/table.zig`), which include rows for the fusion sources.

At run time, the Metal backend loads each generated fusion unit from the precompiled `.metallib`. A unit can lack a precompiled entry. Then the catalog records a miss and logs it once, and Release builds compile the Metal source at run time. Debug builds panic instead (`checkPrecompiledHitOrMiss` in `packages/quickgroup-catalog/src/precompiled_catalog.zig`). `kernel-groups-check` (R2b) and the `metal_units` tests fail if a generated unit is missing from `packages/quickgroup-catalog/src/metal_units.zig` or from the precompiled output.

<details>
<summary>Generator output details</summary>

- `fusion_gen_main.zig` joins the matrices of each kind in a fixed order: `fusion`, `nax_int8`, `nax_bf16`, `nax`, `ops`, `elem`, `llm`. The zero-overhead check joins the seven `DEVICE_SMOKE_GRAPHS` lists in the same order to find each graph's math mode.
- The build refuses a `Params` larger than the inline-parameter limit (`MAX_INLINE_BYTES`).
- `--all` writes `<core_id>_<backend>.hpp` for each core in each row. A horizontal graph gets one per core, and one for the composite. It also writes `all_matrix_headers.hpp`, which includes `qs_kernel.h`.
- Each host header holds `struct Params` with `sizeof`, `alignof` and offset assertions that match the Zig layout. It also holds the buffer bindings, a narrowed context struct for each hook, and the inline `eval_<slot>` calls.
- `--device-msl` writes one `.metal` file per row. Each file is `qs_kernel.h`, the generated header body, the `.qkh.hpp` files that the graph uses, and a `qs_fus__<id>` kernel entry point. The public function `codegen.emitKernelSource` (`packages/quickgroup-fusion/src/codegen.zig`) writes this source for one graph that is not horizontal. A `// QS_REQUIRES: <header>` line in a kernel file names a header that must come before it: `qs_rope_math.h`, `qs_nonfinite.h` (part of `qs_kernel.h`) or a header in `extra_headers`. Any other name fails with `MissingRequiredHeader`.
- `--device-msl` also writes `manifest.tsv`, which the cross-backend CI script reads. Zig code imports the generated `fusion_kernels.zig` as `qs_fusion_generated`.
- The NAX split-K and fused GEMM units in `packages/quickgroup-catalog/src/metal_units.zig` are static `nax` kernels, not generated ones. The six `qs_fus__nax_*` units are generated.
- `build.zig` passes the generator the `.qkh.hpp` files it may read from `KERNEL_GROUPS`, which names each composable group's `units.zig`. Each Metal source includes only the files that its graph's core and nodes name in `cpp_header`. If a named file is missing from the inputs, the generator fails.

</details>

### The zero-overhead check

The check compares the LLVM IR of the generated kernel with that of a short hand-written kernel that calls the same core directly (`::qs_cores::<Core>::run`). The two must be equal after renaming the function symbol and attribute-group numbers. A mutant, the generated source with `+ 1.0f` added at a fixed place, must differ, or the check fails.

The check covers a fixed set of kernels:

| Kernels | The direct kernel | What equality shows |
|---|---|---|
| Smoke map core with empty hook chains; smoke rope core with an empty optional slot | The core with no hooks | Empty slots and empty chains add no instructions. |
| The NAX matmul graphs listed in `nax_bf16/air_proofs.zig` and `nax_int8/air_proofs.zig` | The core with the same hook structs, bound by hand | The generated entry point and binding code add no instructions. |

<details>
<summary>Platforms, toolchain and the contraction probe</summary>

The check takes the function body and its attribute groups from the LLVM IR. It renames only the function symbol, local symbols that carry that name, and attribute-group numbers. Then it requires the two texts to be equal.

The smoke kernels compile to NVPTX LLVM IR with `zig c++` on every platform, and to AIR on macOS. The NAX kernels compile to Metal 4.0 AIR on macOS only. On macOS the check finds the pinned Metal compiler with `scripts/ci/fetch-pinned.sh --verify metal-toolchain`. Under `CI` a missing compiler fails the check. Outside `CI`, and on other platforms, the check prints `SKIP` for the Metal proofs. Zig never caches this step, so each run of `quickgroup-fusion-test` or `zig build test` repeats it.

The same program also compiles the Metal sources of the smoke map and rope graphs. On macOS it compiles one probe kernel in `mlx_safe` and `precise` modes. The `mlx_safe` form must contain fused multiply-adds, and the `precise` form must not.

</details>

Both sides of a NAX proof use the same hook structs and the generated `Params` and `Bindings` types. The check does not show that a composed kernel matches a hand-fused kernel. It does not cover other graphs or measure speed.

## Standard BF16 and Fast 8-bit

Each precision tier has its own matmul group:

| | Standard BF16 | Fast 8-bit |
|---|---|---|
| Matmul | `nax_bf16`: cores that multiply in BF16. Its loaders read dense BF16 weights or decode quantized weights to BF16. | `nax_int8`: cores whose weights are INT8 or packed low-bit formats with scales. Some cores take INT8 activations; others take BF16 activations, for example the W8A16 core. Its `k_fold` hooks apply the scales. |

No measurement on main compares the tiers' speed or accuracy.

<details>
<summary>How the tiers' results differ</summary>

A `nax_int8` core that takes INT8 activations reads activations that an earlier kernel quantized. Quantized activations change the result, so such a core's outputs differ from a `nax_bf16` core's. A `nax_bf16` graph with an 8-bit weight loader also differs from a W8A16 graph. The `nax_bf16` loader decodes weights to BF16 before the NAX multiply. The W8A16 core multiplies INT8 weights directly. The node contracts in each group's `src/graphs.zig` say which activation type each graph reads. Math modes also differ by tag; see [Build matrices and math mode](#build-matrices-and-math-mode).

</details>

Because the `weight` slot is swappable, a new weight format needs no core change, only these changes:

1. A C++ loader hook in the group's `kernels/`. If it is a new file, list it in `units.zig`. A `.qkh.hpp` file never gets a `.unit` sidecar. Instead `qs-fusion-gen` writes each unit's backends and math modes to `manifest.tsv` from the graphs. `kernel-groups-check` checks the unit list and the endpoints (see [Checks](#checks)).
2. A Zig `KernelNode` for it in the group's `src/graphs.zig`.
3. A graph in the same file that puts the node in the `weight` slot, declared as `pub const graph_<name>: tree.Graph`. The file's two matrices collect it. Add `pub const meta_<name>: gen_table.GraphMeta` only if the graph needs other values than the file's `GROUP_DEFAULTS`.
4. If the graph carries the group's tag, both expected counts raised in the group's `src/root.zig`.
5. If the library dispatches the new kernel, its entry symbol, `qs_fus__<graph id>`, added to the manifest of the module that dispatches it, for example `packages/quickgroup-catalog/src/llm_linear_kernels.zig` for `Step.linear`. Without it, only test builds contain the kernel.

Rule 3 checks that the loader's output type matches what the core reads. `MatmulCore.weight_value_type` declares a mixed pair, such as INT8 weights with BF16 activations.

<details>
<summary>Where to find the parts of a NAX group</summary>

This page does not list a group's cores, loaders, store hooks or graphs, because each group adds them often. These files hold the current lists:

| To find | Read |
|---|---|
| The group's C++ files (cores, loaders, folds, store hooks) | The group's `units.zig` |
| Which C++ struct implements a core or node, and in which file | The `cpp_symbol` and `cpp_header` fields of that core or node in the group's `src/graphs.zig` |
| The weight formats the group supports | The weight-loader nodes in the group's `src/graphs.zig` |
| The group's graphs | The `graph_*` declarations in the group's `src/graphs.zig` |
| Which graphs carry the group's math-mode tag | The `.group` field of the entries in the two matrices of the group's `src/graphs.zig` |
| The kernels with a zero-overhead proof | The group's `air_proofs.zig` |

</details>

## The kernel registry

`packages/quicksilver-core/kernel_groups/registry.zig` defines the data types for kernel registration and load-time selection. `quicksilver.ext.Registry` (`packages/quicksilver-core/ext/plugin_registry.zig`) runs the registry lifecycle. It accepts registrations while it builds, and then it freezes, resolves dispatch tables and shuts down. The diagram shows the designed flow.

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

<details>
<summary>Descriptor fields and what selection checks</summary>

A `KernelDescriptor` names the operation, contract version, backend, registry group name, device-match entry, kernel source or binary, kind and capabilities. The registry group name is a free string, such as `builtin.llm.metal`. It is not a package name or a math-mode tag.

Selection (`KernelState.resolve` in `packages/quicksilver-core/ext/plugin_registry.zig`) first finds the set for the operation, contract major version and backend. Then it picks an entry in this order:

1. An explicit pin, if the request has one for the operation. An unknown pin fails. A pinned entry that does not match the device fails.
2. Without a pin, the device match picks the deepest matching entry (`devmatch.selectFiltered` in `packages/quickdevice`).
3. The entry must pass three checks in this order. Only `dispatchable` entries resolve; `capability_only` entries never do. The contract must have the same major version and an equal or higher minor version. The bundle's own preflight for the backend must pass.

A pinned entry that fails a check in step 3 fails selection. Without a pin, selection skips an entry that fails a check and moves up the parent chain of the device match. Each parent gets the same checks, until one passes or the chain ends.

</details>

On main, only tests run the resolve and dispatch steps. Outside tests, only `registerBuiltinKernels` in `packages/quickllm/src/llm_preflight.zig` registers entries. They are `capability_only` records for the built-in `quickllm.llm` operations, with no kernel attached, and `llm.preflight` reads them with `probeKernel`. They include one record for each of the 13 fused linear kernels of `Step.linear`, named `llm.linear.kgdag.<id>`. Each record needs the device feature `nax_bf16` or `nax_int8`, which a device profile reports (not the kernel group of the same name). `Step.linear` picks its kernel from a static table in `packages/quickllm/src/llm_linear.zig`, not through the registry.

### How a model will get one tier or the other

The maintainers plan a static choice: a serving recipe or a kernel pin decides it, not a flag that a running kernel reads. #791 owns these mechanisms. No ruling yet says which of them picks the tier for a model, and on main nothing picks it (see [Gaps](#gaps)).

<details>
<summary>The mechanisms in short</summary>

- A device profile reports features such as `nax_int8` and `nax_bf16` in its `features` list (`packages/quickdevice`). An Apple10 NAX device reports both. A feature match therefore says only that a tier is available.
- `qpk` installs every dependency for the active backend (one lock section per `(backend, os, arch)` triple; dependency `target:` filters were removed in #953). Device-specific choices belong in serving recipes (`recipes/<backend>/<device>.yaml`) and runtime capability checks via `quickdevice`.
- The registry can pin one registered entry for an operation (`KernelPin`, `kernel_pins` in `packages/quicksilver-core/kernel_groups/registry.zig`).

</details>

## Checks

Each group's `quickpack.yaml` names its test command under `scripts.test`. Counts of graphs, proofs and tests come from these commands; this page does not repeat them. [METAL-EPIC.md](METAL-EPIC.md#outcome-and-evidence-status) says when each CI job runs, including the GPU lanes. The Check commands block gives the CI events of each check.

<details>
<summary>Check commands</summary>

"Through `zig build test`" means the check is part of `zig build test-macos`, which is a step of the `macos-ci` job in `ci.yml`. The maintainers' own Macs run these steps for every merge batch ([METAL-EPIC.md](METAL-EPIC.md#outcome-and-evidence-status)). `zig build test` runs `test-macos`, `test-portable` and `zigcheck`.

| Check | Command | What it shows | In CI |
|---|---|---|---|
| Rules, generator, host headers, zero overhead | `zig build quickgroup-fusion-test` | Steps 1 to 5 of [The build flow](#the-build-flow), plus comptime refusal tests in `fusion/test/` and `build.zig` | Yes, through `zig build test` |
| NAX groups | `zig build quickgroup-nax-bf16-test`, `zig build quickgroup-nax-int8-test` | Each group's tests, including its expected matrix-entry count | Yes, through `zig build test` |
| Zig source rules | `zig build zigcheck` | Rules in `tools/zigcheck/rows/`, joined in `tools/zigcheck/table.zig` | Yes, on Linux: in the `pr-fast-gate` job on pull requests and in the `static-checks-linux` job. Both skip it on a pull request that changes only documentation that no other file reads. |
| Kernel-group invariants | `zig build kernel-groups-check` | Rules R1, R2, R2b, R3, R4, R5, R6 and R7 in `tools/kernel_groups_check.zig`. R1 to R4 cover each group's unit list, the backends table that the build generates from the `.unit` sidecars (a checked-in `backends.tsv` fails), math modes in `packages/quickgroup-catalog/src/metal_units.zig`, `endpoints`, and `dependencies:` coverage and acyclicity. R5 refuses direct hardware `sin`, `cos`, `sincos`, `sinpi`, `cospi` and `exp2` calls in Quicksilver-owned group kernels, which must use `qs_rope_math.h`. Its allowlist pins an exact call count for each listed exception. R6 refuses raw non-finite-unsafe calls (`max`, `min`, `clamp`, `isnan`, `simd_max` and others) in kernel sources outside its shrinking allowlist; `packages/qs_nonfinite/qs_nonfinite.h` owns the safe forms. R7 refuses any read or copy of the raw `packages/quickgroup-common/include/qs_kernel.h` outside its splice sites; consumers use the flattened `qs_kernel_h` artifact. R2b also requires `packages/quickgroup-catalog/src/metal_units.zig` to list every generated unit in `manifest.tsv`. R4 has no tracked exceptions, and a test keeps `TRACKED_EXCEPTIONS` empty. | Yes, through `zig build test`, and on pull requests in the `pr-fast-gate` job (`zig build package-deps-check`, which runs the same rules). `pr-fast-gate` skips it on a pull request that changes only documentation that no other file reads. |
| GPU execution | `zig build gpu-test` | Fused kernels run on a Metal device against references (`packages/quickgroup-<group>/test/gpu/*.zig`; the `Step.linear` kernels in `packages/quickgroup-llm/test/gpu/llm_native.zig`), including the NAX dispatch APIs | Yes, in both GPU CI lanes ([METAL-EPIC.md](METAL-EPIC.md#outcome-and-evidence-status) owns when each runs). The `macos-ci` steps in `ci.yml` build the test binary with `gpu-test-build` and run it twice: as it is, and with NAX hidden (`QS_TEST_HIDE_NAX=1`, test builds only). NAX sections skip on a device without NAX. |
| Cross-backend compile | `.github/workflows/kernel-groups-aot.yml` | On Linux, group and generated sources compile for CUDA (Clang and NVRTC), AMD RDNA 3.5 (`gfx1151`), RDNA 4 (`gfx1201`), CDNA3 (`gfx942`), and to LLVM IR. It also assembles and links each group's `.s` files, and validates each HSACO with `qs-kg-validate` for the chip that its `kernels/<chip>/` folder names. No job in this workflow compiles Metal. | On pushes to `main` and pull requests that change a listed path, and on manual runs. Both triggers list the same paths in the workflow's [`on:` block](../.github/workflows/kernel-groups-aot.yml). CI checks that the two lists match (`scripts/check-workflow-pipefail.rb`). |
| AMD HSA parity | `zig build qs-rdna-hsa-parity`, then [`scripts/run-rdna-hsa-parity.sh`](../scripts/run-rdna-hsa-parity.sh) with the HSACO SHA-256 values that CI printed. `check-kernel-groups-aot.sh` prints them. For `k_qsa_samp_topk`, pass the `standalone_sha256` on its `chip=gfx1151 entry=k_qsa_samp_topk` line as `--expected-samp-topk-sha256`. The script also accepts the alias `--expected-topk-sha256`. For `k_qsa_topk`, pass the `standalone_sha256` on its `chip=gfx1151 entry=k_qsa_topk` line as `--expected-attn-topk-sha256`. For `qs_fmt_quant_q8_1_f32`, pass the `sha256` on the `kernel=k<N>_qs_formats_quant` line that has `arch=gfx1151_w32` and `math_mode=precise` as `--expected-q8-sha256`. Its source file is `packages/quickgroup-formats/kernels/qs_formats_quant.qk.hpp`. The script requires every `--expected-*-sha256` value unless you pass `--preflight-only`. By default it builds and runs the kernels on the `gfx1151` host. `--build-bundle <dir>` builds them on a machine with no GPU and packs them with the parity binary and the script. `--prebuilt-dir <dir>` runs that bundle on the host with no compiler or Zig. | Outside `--prebuilt-dir` mode, the script first verifies the pinned LLVM AOT toolchain (`scripts/ci/fetch-pinned.sh --verify llvm-aot-toolchain`). It then builds the kernels for `gfx1151` with that toolchain and the CI AOT flags, plus one planted wrong copy of each. In `--prebuilt-dir` mode, it checks every bundle file against `bundle.sha256` instead. `qs-rdna-hsa-parity` checks each HSACO's SHA-256 before it loads it. It loads the code objects through ROCr `libhsa-runtime64.so`, with no HIP ([`hsa_loader.zig`](../packages/quickgroup-common/src/hsa_loader.zig)). Results must match a Zig CPU reference bit for bit, and each planted wrong copy must fail. The log records the command and the SHA-256 of each HSACO, the inputs, the expected outputs and the script. `KernelChoice` in [`rdna_hsa_parity_main.zig`](../tools/rdna_hsa_parity_main.zig) names the eight kernels that the binary accepts. The script runs only the three above. To run `k_qsa_score`, `k_qsa_attn`, `k_qsa_combine`, `k_qsa_attn_pf` or `pf_gdn_scan`, call `qs-rdna-hsa-parity` directly. For the kernels that use transcendental functions (`k_qsa_attn`, `k_qsa_combine`, `k_qsa_attn_pf`, `pf_gdn_scan`), the CPU reference matches the hardware bit for bit only with captured QST1 tables (`--qst1-{exp,rcp,rsq,log}-fd` with `--expected-qst1-*-sha256`). Without them it uses IEEE f64 results (`UnaryOracle.IEEE_FALLBACK` in `common/src/transcendental_table.zig`). Without the ROCr library it exits with code 3, never a pass. | No. Run the default and `--prebuilt-dir` modes by hand on a `gfx1151` host. `zig build test` runs only its mock-HSA unit tests (`zig build rdna-hsa-parity-test`). |
| AMD Wave 1A + 1.5 parity | [`scripts/run-rdna-plasm63-hsa-parity.sh`](../scripts/run-rdna-plasm63-hsa-parity.sh) on a `gfx1151` host with ROCm. It runs the 24 gfx1151 kernels from ROCm/plasm `63fd4bb`: 16 `c2048` kernels in `rdna_matmul`, six FP16 WMMA kernels in `rdna_moe`, and two MoE routing kernels (`pf_moe_group`, `pf_moe_topk`) in `rdna_moe`. [`scripts/gen-rdna-plasm63-pf-wmma.py`](../scripts/gen-rdna-plasm63-pf-wmma.py) and [`scripts/gen-rdna-plasm63-pf-moe-route.py`](../scripts/gen-rdna-plasm63-pf-moe-route.py) (`--plasm-dir <dir> --check`) regenerate the 22 WMMA `.s` files and 2 routing `.s` files from a plasm checkout and compare the bytes. | The script assembles and links the kernels with the ROCm LLVM in `$LLVM` (default `/opt/rocm/llvm/bin`), not the pinned AOT toolchain, and refuses a bad decode. [`rdna-plasm63-hsa-parity.c`](../scripts/rdna-plasm63-hsa-parity.c) refuses a kernel with private spill memory and compares outputs with float64 CPU references: the matmul kernels at `C=2048` and `C=2011` (16 spread rows), `pf_moe_topk` and `pf_moe_group` across `C=1..16384` (exact halving-tree top-8 IDs + weights within `2e-6`, bit-exact grouping), all six FP16 WMMA MoE kernels at `C=19` (`iq4xs+q5k`, `q4k+q6k`, `q5k+q5k`) and all three quant pairs at `C=8192` (`iq4xs+q5k`, `q4k+q5k`, `q5k+q6k`) fed directly by GPU `pf_moe_group` (16 spread tokens each). The 22 WMMA kernels pass on a relative RMS error and a per-value error limit, not on equal bits. Guard bytes after each output buffer catch out-of-bounds writes. Five planted errors must fail: a Q4_0 kernel on Q8_0 weights, one changed value in dense row 2010, one in MoE token 8191, a boosted logit in `pf_moe_topk` at `C=16384`, and an expert swap in `pf_moe_group` at `C=16384`. Without an AMD GPU agent it exits with code 3. | No. Run it by hand on a `gfx1151` host. |
| AMD Wave 1B parity | [`scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh`](../scripts/run-rdna-plasm63-pf-aux-hsa-parity.sh) on a `gfx1151` host with ROCm. It runs the 11 gfx1151 kernels from ROCm/plasm `63fd4bb`: eight in `rdna_recurrent` and three in `rdna_attn`. [`scripts/gen-rdna-plasm63-pf-aux.py`](../scripts/gen-rdna-plasm63-pf-aux.py) `--plasm-dir <dir> --check` regenerates the 20 Wave 1B `.s` files of both chips from a plasm checkout and compares the bytes. | Same toolchain as Wave 1A (`$LLVM_BIN`, default `/opt/rocm/llvm/bin`), and it refuses a bad decode. [`rdna-plasm63-pf-aux-hsa-parity.c`](../scripts/rdna-plasm63-pf-aux-hsa-parity.c) uses the shared [`rdna-hsa-parity-common.h`](../scripts/rdna-hsa-parity-common.h), refuses a kernel with private spill memory and compares about 16 spread rows of each output, and carried states in full, with float64 CPU references. Sizes: 2048 and 2011 tokens for `pf_gdn_scan_h`, `pf_conv_c`, `pf_misc_ple_conv`, the two HC kernels, `pf_misc_ple_gate`, `pf_misc_rowdot` and `pf_misc_rowcopy`; short chunks (1 and 2 tokens for `pf_gdn_scan_h` and `pf_conv_c`, 1 and 8 for `pf_misc_ple_conv`); and for attention a 2048-row chunk at position 1024, a 64-row chunk at position 16384, and 2011 `qsa_qk_rope_kv16` rows at position 16384. It passes on a relative RMS error and a per-value error limit. `pf_misc_rowcopy` and a one-step against a two-step `pf_qsa_fattn_kv16` run must have equal bits, and the gate and V cache outputs of `qsa_qk_rope_kv16` must have zero error. Guard bytes after the output buffers, except the split K and V buffers that `pf_qsa_fattn_kv16` writes for itself, catch out-of-bounds writes. Four planted errors must fail: one late row each in `pf_gdn_scan_h`, `pf_hc_cn` and `pf_qsa_fattn_kv16`, and a selected block left out of the `pf_qsa_fattn_kv16` reference. Without an AMD GPU agent it exits with code 3. | No. Run it by hand on a `gfx1151` host. |
| AMD HINT parity | `zig build qs-rdna-hint-verify`, then `zig-out/bin/qs-rdna-hint-verify <hsaco> [--bench] [--max-m N]` on a `gfx1151` or `gfx1201` host with ROCm. The HSACO must hold the kernels that `HINT_ALL_KERNELS` in the tool lists for that chip: the HINT kernels of `formats`, `rdna_matmul` and `rdna_moe`, `pf_gemm_bf16_ba_c2048`, `pf_conv_c` and the `_hf` kernels of `rdna_recurrent`. [`scripts/gen-rdna-hint-gfx1151-asm.py`](../scripts/gen-rdna-hint-gfx1151-asm.py) `--check` regenerates its 26 `.s` files and compares the bytes. | [`rdna_hint_verify_main.zig`](../tools/rdna_hint_verify_main.zig) loads the kernels through `rdna4_hsa`, with no HIP. It refuses a kernel descriptor with private spill memory or without IEEE denormal modes. It runs each kernel in `HINT_ALL_KERNELS`, with guard bytes after the outputs. The unpack, matrix-vector, WMMA matrix-multiply and MoE kernels must match bit for bit. Others, such as the HC, GDN and BF16 kernels, pass within an error limit that the tool states. Most kernels are compared with CPU references; some are compared with another GPU kernel that was checked before. At the end it fails if a kernel in the list did not run on that chip. The `.s` kernels, `pf_gdn_scan_h_hf_f32` and `pf_conv_c` are in the list only on `gfx1151`. `--bench` adds a speed gate. | The generator check runs in `pr-fast-gate` and `static-checks-linux`. The hardware check does not run in CI. Run it by hand on each chip. |
| Metal compile | `scripts/check-kernel-groups-aot.sh --metal` | On macOS, group sources and the `qs-fusion-gen --device-msl` sources compile to metallibs with the pinned Metal toolchain. The script deletes the metallibs when it exits. | Yes, in the `macos-ci` job in `ci.yml` |

</details>

## Gaps

| Gap | What closes it |
|---|---|
| The runtime selects generated (KGDAG) kernels only from static tables: `Step.linear` for its 13 linear kernels, and the `mlx_*` layer and the `ops.zig` GEMM routes, which bind generated units by name through `metal_units`. In this repository, only tests call `Step.linear` with its kernels. Both NAX groups have a dispatch API, but only GPU tests call it. The registry holds only `capability_only` records for the linear kernels, and no load path resolves a `DispatchTable`. | Registration and load-time selection in #221 ("Registration"), and a runtime caller of the dispatch APIs. |
| Nothing picks the tier for a model. No package or dependency chooses a tier, and no ruling says which mechanism will. | A ruling under #791, then a serving recipe or a kernel pin to choose the tier. |

<details>
<summary>Smaller gaps</summary>

| Gap | What closes it |
|---|---|
| The zero-overhead check covers a fixed set of kernels and compares each hook only with itself. | Proofs for more graphs, and the IR proof tooling in #221 ("Proofs"). Its first tooling issue, [#215](https://github.com/quicksilver-ai/quicksilver/issues/215), is closed as not planned. |
| Nothing times the generated fused kernels, including the graphs tagged `nax_bf16` or `nax_int8`. | The paired A/B in #223 for the NAX graphs. |
| Rule 6 admits `mlx` only for graphs registered in `fusion/src/mlx_references.zig`; general Quicksilver-owned graphs still require `fast_lossless`. | Unfused output types in the operation contracts, and parity evidence (#223). |
| The rules do not check cross-lane register reads or tail safety (correct results when a shape is not a multiple of the tile). | The maintainers plan to add these rules when an analysis of compiled AIR can compute those facts, as `fusion/src/tree.zig` says (#221 "Proofs"). |
| The default `fast_lossless` to `fast` mapping lives in `packages/quicksilver-core/backend/math_mode.zig` (`fromOrder`). | Remaining order-to-mode call sites and D5 mode flips in [#520](https://github.com/quicksilver-ai/quicksilver/issues/520) (MM-2). |

</details>
