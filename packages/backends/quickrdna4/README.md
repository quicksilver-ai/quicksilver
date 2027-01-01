# quickrdna4

quickrdna4 is a backend for some AMD GPUs. It uses HSA, a low-level interface of AMD's ROCm software, and does not need HIP. It can open a GPU, manage its memory and start compiled kernels, but no operation of Quicksilver uses it yet.

## When to use it

Do not use it to run a model. It is useful to a contributor who connects AMD kernels to the runtime.

## Install with qpk

`qpk` does not accept `backend:rdna4`. [Build it](#build-and-load-it) from the repository.

## Build and load it

Run this in the repository root:

```sh
zig build quickrdna4 -Doptimize=ReleaseFast -Dprecompile-metal=false
```

This writes the library `libquickrdna4` to `zig-out/lib`. The [backend overview](../README.md#example) has a program that loads it. On a computer without a supported GPU, for example a Mac, the program prints:

```text
rdna4_hsa (plugin): UnsupportedOperation
```

## What it needs

- 64-bit Linux.
- The library `libhsa-runtime64.so.1` of ROCm. The backend searches `/opt/rocm/lib` and some library folders of the system. [hsa_api.zig](../../quicksilver-core/backend/hsa_api.zig) lists them.
- A GPU with the chip name `gfx1151` (Strix Halo) or a name that starts with `gfx12` (RDNA 4). The backend takes the first one that it finds.

## What is there

| File | What it holds |
| --- | --- |
| [packages/quicksilver-core/backend/rdna4_hsa.zig](../../quicksilver-core/backend/rdna4_hsa.zig) | The backend. `isSupportedRdnaHsaIsa` tells whether it accepts a chip name. |
| [packages/quicksilver-core/backend/hsa_api.zig](../../quicksilver-core/backend/hsa_api.zig) | Loads the HSA library. |
| [src/plugin.zig](src/plugin.zig) | Exports the backend as a plugin. |
| [quickpack.yaml](quickpack.yaml) | Describes the package for `qpk`. |

## Limits

- No run on an AMD GPU is recorded in this repository.
- The backend cannot compile source code. It loads only kernels that are already compiled for the GPU, as HSACO files.
- It accepts only kernels with the math mode `fast`. The assembly kernels for AMD in the [kernel groups](../../quickgroup-common/GROUPS.md) use `precise`, so it cannot load them yet.
- With this backend, the operations of the runtime return `UnsupportedOperation`.

## Test and dependents

CI builds the library. `zig build test -Dprecompile-metal=false` tests the backend with a simulated HSA library. There is no test on a GPU. The Quicksilver runtime contains the same code. Work on AMD is deferred at the moment ([scope](../../../docs/EPIC.md#scope)). [RDNA-COMPAT-EPIC.md](../../../docs/RDNA-COMPAT-EPIC.md) has the plans.
