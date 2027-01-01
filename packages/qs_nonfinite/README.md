# qs_nonfinite

qs_nonfinite keeps NaN and infinity visible in GPU kernels. Functions such as `max` and `clamp` can turn a NaN into a normal number, and then nobody sees that a calculation failed.

It has two parts: a header with safe functions, and a scanner that finds unsafe calls in kernel source.

## When to use it

Use the header in a kernel that takes a minimum, a maximum or a clamp, or that tests for NaN. Use the scanner in a check of your kernel sources.

If your kernel includes `qs_kernel.h` from [quickgroup-common](../quickgroup-common/README.md), it has these functions already.

## Install with qpk

qs_nonfinite has no release yet. Use a copy of this repository. The [package overview](../README.md#use-a-package-from-your-project) shows both build files in full.

## Example

The header also compiles for the CPU:

```cpp
#include <stdio.h>
#include "qs_nonfinite.h"

int main() {
    const float nan = qs_qnan_f32();
    printf("%d\n", qs_isnan_f32(qs_max_nan_f32(nan, 1.0f)));
}
```

```sh
zig c++ -std=c++14 -I quicksilver/packages/qs_nonfinite main.cpp -o main && ./main
```

It prints `1`: the maximum of NaN and 1 is still NaN.

## Main parts

| Part | What it does |
| --- | --- |
| [qs_nonfinite.h](qs_nonfinite.h) | `qs_isnan_f32`, `qs_isfinite`, `qs_max_nan_f32`, `qs_min_nan_f32`, `qs_clamp_nan_f32`, `qs_relu_nan_f32`, and on Apple GPUs `qs_simd_max_nan_f32` and `qs_simd_min_nan_f32`. They work on the bits, so fast math cannot remove them. |
| [nonfinite_lint.zig](nonfinite_lint.zig) | The Zig module `qs_nonfinite_lint`. `scanSource` counts the unsafe calls in one source text. `checkFile` compares the count with a list of known exceptions. |

## Test and dependents

Run `zig build test` in this folder. It tests the scanner, and it tests the header on the CPU with strict and with fast floating-point flags.

qs_nonfinite needs no other package. [quickgroup-common](../quickgroup-common/README.md) and the Quicksilver runtime use it.
