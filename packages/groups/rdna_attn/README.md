# quickgroup-rdna-attn

This group holds five Query-Sparse Attention (QSA) kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), lifted from `ROCm/plasm` (`03a86340`).

## Status

These kernels are not wired into the Quicksilver runtime yet, and none of them have been verified on AMD hardware yet ([PROVENANCE.tsv](PROVENANCE.tsv)). The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

`qpk` cannot install this package yet: its `quickpack.yaml` asks for versions of other packages, and none are published ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | What it does |
| --- | --- | --- | --- | --- | --- |
| `k_qsa_score` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Scores each 4-token block from the query and mean-pooled block keys. |
| `k_qsa_topk` | `gfx1151`, `gfx1201` | 17,920 B | 32 B | 32 | Picks the top 512 blocks in ascending block-index order. |
| `k_qsa_attn` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Split-KV attention that writes per-split partial `(O, m, l)` (used by upstream plasm on `gfx1151` prefill and decode). |
| `k_qsa_combine` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Merges split-KV partials with online softmax and applies the sigmoid output gate. |
| `k_qsa_attn_pf` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Single-pass prefill attention with fused sigmoid gate (used by upstream plasm on `gfx1201` prefill). |

[kernels/](kernels/) has one folder per chip (`gfx1151` and `gfx1201`). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv).

[root.zig](root.zig) holds the CPU references (following each kernel's exact order) and launch validators (`validateScoreDispatch`, `validateDispatch`, `validateAttnDispatch`, `validateCombineDispatch`, `validateAttnPfDispatch`).

## Limits

A block holds 4 tokens and is visible once complete before the query position:

- `k_qsa_topk` accepts up to 1,048,560 visible blocks per row; `k_qsa_score` up to 16,777,215.
- Score rows must be padded to a multiple of 4 floats (`StrideTooSmall` otherwise).

## Verification

- `zig build quickgroup-rdna-attn-test -Dprecompile-metal=false` checks all 10 dual-chip `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and CPU references without a GPU.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.
- `scripts/run-rdna-hsa-parity.sh` runs Direct-ROCr HSA parity on `gfx1151` hardware.

Depends on [common](../common/README.md). See [NOTICE](NOTICE) for upstream license notices.
