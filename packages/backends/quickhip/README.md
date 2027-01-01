# quickhip

quickhip is a placeholder for an AMD backend that uses HIP, the GPU interface of ROCm. It cannot open a GPU yet.

## When to use it

Do not use it to run a model. It is only useful to a contributor who wants to write this backend. It builds, loads as a plugin and returns an error when a program opens the GPU.

## Install with qpk

`qpk` does not accept `backend:hip`. [Build it](#build-and-load-it) from the repository.

## Build and load it

Run this in the repository root:

```sh
zig build quickhip -Doptimize=ReleaseFast -Dprecompile-metal=false
```

This writes the library `libquickhip` to `zig-out/lib`. The [backend overview](../README.md#example) has a program that loads it. The program prints:

```text
hip (plugin): UnsupportedOperation
```

## What is there

| File | What it holds |
| --- | --- |
| [packages/quicksilver-core/backend/hip.zig](../../quicksilver-core/backend/hip.zig) | The backend. Its first comment maps each function to the HIP call that it needs. |
| [src/plugin.zig](src/plugin.zig) | Exports the backend as a plugin. |
| [quickpack.yaml](quickpack.yaml) | Describes the package for `qpk`. |

## Limits

- Opening a device, a buffer, a kernel or a queue returns `UnsupportedOperation`.
- Kernels for this backend must be compiled in advance. Some [kernel groups](../../quickgroup-common/GROUPS.md) already compile for AMD.

## Test and dependents

CI builds the library. There is no test on a GPU. The Quicksilver runtime contains the same code. Work on AMD is deferred at the moment ([scope](../../../docs/EPIC.md#scope)).
