# quickgroup-rdna-sampling

This group holds one kernel for AMD GPUs, written in assembly. It picks the 512 most likely tokens from the output of a model (exact top-512, ties broken by ascending token ID).

## When to use it

Use it to study or to test the kernel on an AMD GPU. The runtime of Quicksilver cannot run it. No run on AMD hardware is recorded for it yet.

The group has no public Zig module. Only the tests and the test program in this repository import it.

## Install with qpk

Add `quickgroup-rdna-sampling` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## The kernel

`k_qsa_samp_topk` has two chip targets:

- [kernels/gfx1151/](kernels/gfx1151/) for `gfx1151` (Strix Halo): an unchanged copy from the project ROCm/plasm.
- [kernels/gfx1201/](kernels/gfx1201/) for `gfx1201` (RDNA 4): a local translation derived from the `gfx1151` assembly (not an upstream file).

[PROVENANCE.tsv](PROVENANCE.tsv) records the exact upstream version and local checksums, and marks `gfx1201` as not verified on hardware.

For each row of scores it writes 512 token numbers and their scores, in the order of the token numbers.

[root.zig](root.zig) has a CPU version, and `validateDispatch`, which checks the sizes before a launch.

## Run it on AMD

The hardware parity flow currently covers `gfx1151` only. You need a computer with a `gfx1151` GPU, the ROCm runtime, and the LLVM version that the repository names. `scripts/run-rdna-hsa-parity.sh` compares the kernel with its CPU version. The script needs hashes that CI prints. Open "Check commands" in [KERNEL-GROUPS.md](../../docs/KERNEL-GROUPS.md#checks), row "AMD HSA parity", to see how to get them.

## Limits

- A model can have at most 1,048,560 tokens.
- Pad the scores of the last row to a multiple of 4 numbers. Otherwise `validateDispatch` returns `UnpaddedLogitsBuffer`.
- If the model has fewer than 512 tokens, the kernel leaves the rest of the output unchanged. `validateDispatch` returns the number of valid entries.
- A score that is not a number counts as the lowest score.
- An *endpoint* is the name of a backend that `qpk` installs for. The endpoints `hip` and `rdna4` in [quickpack.yaml](quickpack.yaml) are only labels. They do not mean that these [backends](../backends/README.md) can run the kernel.

## Test and dependents

Run `zig build quickgroup-rdna-sampling-test -Dprecompile-metal=false` in the repository root. It checks the files and the CPU version, and needs no GPU.

It needs [common](../quickgroup-common/README.md). Only the [catalog](../quickgroup-catalog/README.md) depends on it. [NOTICE](NOTICE) has the license of the original file.
