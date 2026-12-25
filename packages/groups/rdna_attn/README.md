# quickgroup-rdna-attn

Native AMD RDNA 3.5 (`gfx1151`, Strix Halo) and RDNA 4 (`gfx1201`, R9700) AMDGPU assembly kernels for Qwen4 Query-Sparse Attention (QSA) lifted from `ROCm/plasm` (`03a86340`), compiled AOT into COv6 HSACO for Direct-ROCr HSA dispatch (`#207`, `#310`).

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | Summary |
| --- | --- | --- | --- | --- | --- |
| `k_qsa_score` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Indexer block-score GEMV (`iQ` x 4-key mean-pooled FP16 `iK`). |
| `k_qsa_topk` | `gfx1151`, `gfx1201` | 17,920 B | 32 B | 32 | Exact top-512 block selector (4-pass 8-bit packed-u16x2 radix select). |
| `k_qsa_attn` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Split-KV QSA attention emitting per-split partial `(O, m, l)` (used on `gfx1151` prefill and decode). |
| `k_qsa_combine` | `gfx1151`, `gfx1201` | 0 B | 40 B | 32 | Online-softmax split-KV merge + sigmoid output gate. |
| `k_qsa_attn_pf` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Single-pass prefill QSA attention (used on `gfx1201` prefill). |

[kernels/](kernels/) has one directory per chip (`gfx1151` and `gfx1201`). Exact source hashes and derivations are recorded in [PROVENANCE.tsv](PROVENANCE.tsv).

[root.zig](root.zig) holds the CPU reference implementations and dispatch contract validators (`validateScoreDispatch`, `validateDispatch`, `validateAttnDispatch`, `validateCombineDispatch`, `validateAttnPfDispatch`).

## Limits

A block holds 4 tokens and is visible once complete before the query position:

- `k_qsa_topk` accepts up to 1,048,560 visible blocks per row; `k_qsa_score` up to 16,777,215.
- Score rows must be padded to a multiple of 4 floats (`StrideTooSmall` otherwise).

## Verification

- `zig build quickgroup-rdna-attn-test -Dprecompile-metal=false` verifies all 10 dual-chip `asm_contracts.tsv` entries, `PROVENANCE.tsv` SHA-256 digests + mutant checks, and exact CPU references without a GPU.
- `qs-kg-validate hsaco` checks assembled + linked HSACO code objects under pinned LLVM 19.1.1.
- `scripts/run-rdna-hsa-parity.sh` runs Direct-ROCr HSA parity on `gfx1151` hardware.

Depends on [common](../common/README.md). See [NOTICE](NOTICE) for upstream license notices.
