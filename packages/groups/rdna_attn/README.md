# quickgroup-rdna-attn

This group holds two attention kernels for AMD GPUs, written in assembly. One gives each block of earlier tokens a score. The other picks the best 512 blocks.

## When to use it

Use it to study or to test the kernels on an AMD GPU. The runtime of Quicksilver cannot run them. Nobody has verified them on an AMD GPU yet ([PROVENANCE.tsv](PROVENANCE.tsv)).

The group has no public Zig module. Only the tests and the test program in this repository import it.

## Kernels

| Kernel | What it does |
| --- | --- |
| `k_qsa_score` | Computes a score for each block, from the current token and a summary of the block. |
| `k_qsa_topk` | Picks the 512 blocks with the best scores and lists their numbers in ascending order. If a row has 512 blocks or fewer, it writes only their count. |

[kernels/](kernels/) has a folder for each chip: `gfx1151` (Strix Halo) and `gfx1201` (RDNA 4). The files come from the project ROCm/plasm. The files for `gfx1151` are unchanged, and those for `gfx1201` are translated to the newer instructions.

[root.zig](root.zig) has a CPU version of each kernel, and functions that check the sizes before a launch.

## Run it on AMD

You need a computer with a `gfx1151` GPU, the ROCm runtime, and the LLVM version that the repository names. `scripts/run-rdna-hsa-parity.sh` compares `k_qsa_topk` with its CPU version. It does not run `k_qsa_score`. The script needs hashes that CI prints. Open "Check commands" in [KERNEL-GROUPS.md](../../../docs/KERNEL-GROUPS.md#checks), row "AMD HSA parity", to see how to get them.

## Limits

A block holds 4 tokens. A block is *visible* to a token if it is complete when the model reaches that token.

- For `k_qsa_topk`, a row can have at most 1,048,560 visible blocks. For `k_qsa_score` the limit is 16,777,215.
- `validateDispatch` checks a launch of `k_qsa_topk`, and `validateScoreDispatch` one of `k_qsa_score`. Their errors name the problem.
- Each row of scores needs room for its number of visible blocks, rounded up to a multiple of 4. Otherwise `validateDispatch` returns `StrideTooSmall`.
- An *endpoint* is the name of a backend that `qpk` installs for. The endpoints `hip` and `rdna4` in [quickpack.yaml](quickpack.yaml) are only labels. They do not mean that these [backends](../../backends/README.md) can run the kernels.

## Test and dependents

Run `zig build quickgroup-rdna-attn-test -Dprecompile-metal=false` in the repository root. It checks the files and the CPU version, and needs no GPU.

It needs [common](../common/README.md). Nothing else depends on it. [NOTICE](NOTICE) has the license of the original files.
