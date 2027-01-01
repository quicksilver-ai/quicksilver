# quickmlx

quickmlx runs programs that are written for MLX, the machine learning framework from Apple, on the Quicksilver runtime. It gives the functions of `mlx-c`, the C interface of MLX, and runs the Metal kernels of MLX 0.33.0. It does not link MLX.

## When to use it

Use it when you have a model that calls the `mlx_*` functions. A C program links `libquicksilver`, built with `zig build lib -Dexport-mlx-abi=true`. A Zig program imports the module `quickmlx`. You need a Mac with Apple silicon.

quickmlx has most of the functions of `mlx-c`, but not all. [MLX-COVERAGE.tsv](../../docs/MLX-COVERAGE.tsv) lists them.

To write a new model in Zig, use [quickllm](../quickllm/README.md). See the [two routes for an engine](../../docs/ENGINE-WORKFLOWS.md).

## Install with qpk

Add `quickmlx` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Use it from Zig

The package has two modules: `quickmlx`, and `quicksilver` for the types of the runtime. Take both from this package. A `quicksilver` from elsewhere can be a second copy of the runtime, and then the types do not fit.

With the option `precompile-metal` set to true, the build compiles the Metal kernels. With false, your program compiles them when it runs.

## Main parts

| Name | What it does |
| --- | --- |
| `mlx` | The `mlx_*` functions and the settings of their runtime. |
| `custom_kernel` | Compiles and runs your own Metal kernel, written as for `mx.fast.metal_kernel` of MLX. |
| `mlx_mxfp` | Converts weights to and from the number formats MXFP8, MXFP4 and NVFP4. |

[src/c_abi.zig](src/c_abi.zig) is the root of `libquicksilver`. It adds the C exports of this package to those of the runtime. [The architecture guide](../../docs/ARCHITECTURE.md#2-mlx-compatible-abi) describes the C interface.

## Test and dependents

Run `zig build quickmlx-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build test` in this folder runs only the tests in `src`. `zig build gpu-test -Dqs-filter="mlx_compat"` runs the functions on a Mac with Apple silicon.

quickmlx needs the Quicksilver runtime in `packages/quicksilver-core`, [quickgroup-catalog](../quickgroup-catalog/README.md), [quickgroup-ops-host](../quickgroup-ops-host/README.md), [quickgroup-elem](../quickgroup-elem/README.md), [mlx_stock_metal](../mlx_stock_metal/README.md), [op_contract](../op_contract/README.md), [quickformats](../quickformats/README.md), [quickdevice](../quickdevice/README.md) and [fsopen](../fsopen/README.md). `libquicksilver` contains it. No other package needs it.

Some files adapt code of MLX and PocketFFT. [NOTICE](NOTICE) has their licenses.
