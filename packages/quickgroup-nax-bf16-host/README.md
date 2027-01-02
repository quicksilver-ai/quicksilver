# quickgroup-nax-bf16-host

This package holds the Zig code that picks and runs a kernel of the group [nax_bf16](../quickgroup-nax-bf16/README.md). That page has an example, the list of functions and the errors.

The code is apart from the kernels because it needs the [catalog](../quickgroup-catalog/README.md), and the catalog needs the kernels.

Import the module `quickgroup_nax_bf16_host`. All of it is in [src/dispatch.zig](src/dispatch.zig). Only tests use it today.

## Install with qpk

`qpk` does not install this package on its own: it is an internal part of this repository. Use a copy of the repository.

## Test

Run `zig build quickgroup-nax-bf16-host-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test` runs the kernels if the GPU has NAX.
