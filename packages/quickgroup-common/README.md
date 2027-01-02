# quickgroup-common

This package holds the header `qs_kernel.h`. With it, one kernel source compiles for Apple, NVIDIA and AMD GPUs.

It also has math functions that several groups share, and tools that check compiled kernels.

## When to use it

Use it when you write a kernel for more than one type of GPU. For a kernel that runs only on Apple GPUs, you can write plain Metal instead.

## Install with qpk

Add `quickgroup-common` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The example below uses a copy of this repository instead.

## Example

A portable kernel uses names from the header in place of the keywords of one GPU language. This kernel doubles each number. Save it as `double_all.qk.hpp`, next to a copy of this repository:

```cpp
#include "qs_kernel.h"

QS_KERNEL double_all(
    QS_BUF_IN(float, x, 0),
    QS_BUF_OUT(float, y, 1)
    QS_METAL_ATTRS
) {
    qs_u32 i = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_FLAT();
    y[i] = 2.0f * x[i];
}
```

There is no comma before `QS_METAL_ATTRS`, because the macro adds it. The GPU starts threads in blocks. The line with `i` calculates the number of this thread across all blocks.

First write the header as one file. `qs_kernel.h` includes `packages/qs_nonfinite/qs_nonfinite.h`, and this step joins the two into `zig-out/include/qs_kernel.h`:

```sh
(cd quicksilver && zig build qs-kernel-h)
```

Zig can compile the kernel for an NVIDIA GPU, on any computer. Ignore the warnings about unused arguments:

```sh
zig c++ -x c++ -std=c++14 -target nvptx64-cuda -mcpu=sm_86 -O2 -S \
    -I quicksilver/zig-out/include double_all.qk.hpp -o double_all.ptx
```

On a Mac with Apple's Metal compiler, the same file compiles for an Apple GPU:

```sh
xcrun metal -x metal -std=metal3.2 -I quicksilver/zig-out/include -c double_all.qk.hpp -o double_all.air
```

Without the build step, put both source folders on the include path instead: `-I quicksilver/packages/quickgroup-common/include -I quicksilver/packages/qs_nonfinite`.

These commands only compile the kernel. CUDA can load the `.ptx` file. For Metal, first make a library: `xcrun metallib double_all.air -o double_all.metallib`.

[include/qs_smoke_kernel.qk.hpp](include/qs_smoke_kernel.qk.hpp) is a larger example. It scales the numbers of each row and adds them.

## Main parts

| Part | What it does |
| --- | --- |
| [include/qs_kernel.h](include/qs_kernel.h) | Number types, buffers, thread numbers, barriers, sums over threads, and exact conversions between number formats. It also has the threadgroup reductions `qs_tg_reduce_{sum,max,argmax}_f32` and the writer of one `q8_1_f32` block (`qs_tg_store_q8_1_f32_block`) that the formats kernel and the AMD fusion kernels share. |
| [include/qs_rope_math.h](include/qs_rope_math.h) | `sin`, `cos` and `exp2`, built only from operations that round the same way on every GPU. |
| [header.zig](header.zig) | Joins a kernel and its headers into one source. |
| [kernel_abi.zig](kernel_abi.zig) | Writes the parameter structs of a kernel in Metal and C++, from their declaration in Zig. |
| `qs-kg-validate` ([src/validate_cli.zig](src/validate_cli.zig)) | A command that checks compiled Metal and AMD kernels. `zig build qs-kg-validate` builds it. |
| [metal_toolchain.sh](metal_toolchain.sh) | Checks that the Metal compiler of this Mac is one that [metal_toolchain.tsv](metal_toolchain.tsv) lists: `metal_toolchain.sh --verify-only metal-toolchain`. To allow a new compiler, add its version and its probe rejects to the table. |

## Limits

- Kernels must be C++14, without exceptions, virtual functions or function pointers.
- On Apple GPUs, arithmetic treats extremely small numbers, below 2⁻¹²⁶, as 0. NVIDIA and AMD keep them. The exact conversion functions, such as `qs_f32_to_bf16_rne`, keep them on every GPU. The functions that use the native BF16 of the GPU do not always keep them.

## Test and dependents

Run `zig build quickgroup-common-test -Dprecompile-metal=false` in the repository root.

It needs [op_contract](../op_contract/README.md), [qs_nonfinite](../qs_nonfinite/README.md) and [qsyaml](../qsyaml/README.md). Its `build.zig` also uses [quickdevice](../quickdevice/README.md). Most kernel groups use it.
