# quickgroup-rdna-drafter

This group holds six DFlash-2 speculative-drafter kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), lifted from `ROCm/plasm` (`03a86340`).

## Status

These kernels are not wired into the Quicksilver runtime yet, and none of them have been verified on AMD hardware yet ([PROVENANCE.tsv](PROVENANCE.tsv)). The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

Add `quickgroup-rdna-drafter` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | What it does |
| --- | --- | --- | --- | --- | --- |
| `k_df_causal_gqa` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | Causal grouped-query attention over a ring KV cache. |
| `k_df_dyn_conv` | `gfx1151`, `gfx1201` | 0 B | 56 B | 32 | 2-tap grouped causal conv (128 groups of 16 channels, base plus dynamic taps for `t` and `t-1`), optional residual add, and optional inline `Q8_1`. |
| `k_df_gemv_q4_0_b8` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | Batch-8 `Q4_0` x `Q8_1` matrix-vector multiply. |
| `k_df_gemv_q8_b8` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | Batch-8 `Q8_0` x `Q8_1` matrix-vector multiply. |
| `k_df_lmhead_q4_0_b7_topk16_r128` | `gfx1151`, `gfx1201` | 8,448 B | 48 B | 32 | 128-row chunked batch-7 draft LM head writing per-chunk top-16 `(val, idx)`. |
| `k_df_topk16_s2_r128` | `gfx1151`, `gfx1201` | 64 B | 48 B | 32 | Stage-2 merge across chunked top-16 partials. |

## Verification

- `zig build quickgroup-rdna-drafter-test -Dprecompile-metal=false` checks all 12 dual-chip `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and tolerance-bounded math models in [root.zig](root.zig) without a GPU.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../quickgroup-common/README.md) and [quickformats](../quickformats/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
