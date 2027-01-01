# `quickgroup-catalog`

This package holds the list of the Metal kernels that the build precompiles, and the code that gives the precompiled kernels to the Metal backend at run time. The operations of the kernel groups, the Metal backend plugin, the precompiler `qs-aot` and the GPU tests read the same list. Zig code imports the package as the module `quickgroup_catalog`. It has no C interface. [KERNEL-GROUPS.md](../../docs/KERNEL-GROUPS.md#the-build-flow) shows where it is in the build.

| File | What it holds |
| --- | --- |
| `src/metal_units.zig` | The table of Metal units: the kernel files of the [groups](../quickgroup-common/GROUPS.md), and the units that `qs-fusion-gen` generates. For each unit, the table gives the backends, the math modes and the Metal language version. |
| `src/indexing_jit_preamble.metal`, `src/compiled_jit_preamble.metal` | The MLX headers in front of the kernels that the `mlx_*` functions compile at run time. The build expands them, and `metal_units.zig` holds the text. |
| `src/precompiled_catalog.zig` | Gives the `.metallib` files that the build embeds to the Metal device, once for each device registration function and Metal version, and compiles the pipelines of the table. A unit without a precompiled entry is a miss. A Debug build then stops with a panic. A Release build counts the miss (`missCount`), logs the first one and compiles the unit at run time. |
| `src/aot_hook.zig` | The registration state that the runtime and this package share. It imports only `std` and the list of embedded `.metallib` files, so both can use one copy of it. |
| `src/llm_linear_kernels.zig` | The generated kernels of `Step.linear` that the library contains. |
| `src/compiled_kernels.zig` | The generated kernels of the `mlx_*` functions. Only builds with `-Dexport-mlx-abi=true` contain them. |

Run the tests in the repository root:

```sh
zig build quickgroup-catalog-test
```
