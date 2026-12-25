# `quickgroup-rdna-drafter`

Native AMD RDNA 3.5 (`gfx1151`, Strix Halo) and RDNA 4 (`gfx1201`, R9700) AMDGPU assembly kernels for the Qwen4 DFlash-2 speculative drafter lifted from `ROCm/plasm` (`03a86340`), compiled AOT into COv6 HSACO for Direct-ROCr HSA dispatch (`#207`, `#310`).

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | Summary |
|---|---|---|---|---|---|
| `k_df_causal_gqa` | `gfx1151`, `gfx1201` | 0 B | 64 B | 32 | DFlash-2 causal grouped-query attention over ring KV cache. |
| `k_df_dyn_conv` | `gfx1151`, `gfx1201` | 0 B | 56 B | 32 | DFlash-2 dynamic 5-tap depthwise causal conv1d + SiLU. |
| `k_df_gemv_q4_0_b8` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | DFlash-2 B=8 Q4_0 x Q8_1 GEMV. |
| `k_df_gemv_q8_b8` | `gfx1151`, `gfx1201` | 0 B | 48 B | 32 | DFlash-2 B=8 Q8_0 x Q8_1 GEMV. |
| `k_df_lmhead_q4_0_b7_topk16_r128` | `gfx1151`, `gfx1201` | 8,448 B | 48 B | 32 | 128-row chunked B=7 draft LM head emitting per-chunk top-16 `(val, idx)`. |
| `k_df_topk16_s2_r128` | `gfx1151`, `gfx1201` | 64 B | 48 B | 32 | Stage-2 merge across chunked top-16 partials. |

## Verification

- `zig build quickgroup-rdna-drafter-test` verifies all 12 dual-chip `asm_contracts.tsv` contracts, `PROVENANCE.tsv` SHA-256 digests + mutant checks, and exact CPU references.
- `qs-kg-validate hsaco` checks assembled + linked HSACO code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
