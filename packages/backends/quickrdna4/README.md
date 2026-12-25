# quickrdna4

quickrdna4 is a placeholder for a backend that talks to AMD RDNA 4 GPUs directly, without HIP. It cannot open a GPU yet.

## When to use it

Do not use it to run a model. It is only useful to a contributor who wants to write this backend. It builds, loads as a plugin and returns an error when a program opens the GPU.

`qpk` does not accept `backend:rdna4`.

## Build and load it

Run this in the repository root:

```sh
zig build quickrdna4 -Doptimize=ReleaseFast -Dprecompile-metal=false
```

This writes the library `libquickrdna4` to `zig-out/lib`. The [backend overview](../README.md#example) has a program that loads it. The program prints:

```text
rdna4_hsa (plugin): UnsupportedOperation
```

## What is there

| File | What it holds |
| --- | --- |
| [src/backend/rdna4_hsa.zig](../../../src/backend/rdna4_hsa.zig) | The backend. Its first comment describes the plan. `isSupportedRdna4Isa` tells whether a chip name is an RDNA 4 chip. |
| [src/plugin.zig](src/plugin.zig) | Exports the backend as a plugin. |
| [quickpack.yaml](quickpack.yaml) | Describes the package for `qpk`. |

## Limits

- Opening a device, a buffer, a kernel or a queue returns `UnsupportedOperation`.
- The plan covers only RDNA 4 chips, such as `gfx1201`. It does not cover older chips, such as `gfx1151` (Strix Halo).

## Test and dependents

CI builds the library. `zig build test` checks `isSupportedRdna4Isa`. There is no test on a GPU. The Quicksilver runtime contains the same code. Work on AMD is deferred at the moment ([scope](../../../docs/EPIC.md#scope)). [RDNA-COMPAT-EPIC.md](../../../docs/RDNA-COMPAT-EPIC.md) has the plans.
