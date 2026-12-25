# `quickgroup-rdna-moe`

Native AMD RDNA 3.5 (`gfx1151`, Strix Halo) and RDNA 4 (`gfx1201`, R9700) AMDGPU assembly Mixture-of-Experts (MoE, 256 experts, top-8 routing) kernels for Qwen4 lifted from `ROCm/plasm` (`03a86340`), compiled AOT into COv6 HSACO for Direct-ROCr HSA dispatch (`#207`, `#310`).

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | Summary |
|---|---|---|---|---|---|
| `pf_gemm_moe_group_c512` | `gfx1151`, `gfx1201` | 18,432 B | 56 B | 32 | Prefill CSR expert grouping + dynamic `BM=16`/`BM=32` M-tile worklists. |
| `pf_gemm_moe_gu_{iq4xs,q4k,q5k}_c512` | `gfx1151`, `gfx1201` | 28,160–29,184 B | 56 B | 32 | Grouped MoE gate+up GEMM + fused SwiGLU + inline Q8_1 epilogue over lossless `IQ4_XS`/`Q4_K`/`Q5_K`. |
| `pf_gemm_moe_dn_{q5k,q6k}_c512` | `gfx1151`, `gfx1201` | 16,896–37,376 B | 48 B | 32 | Grouped weighted MoE down GEMM over lossless `Q5_K`/`Q6_K`. |
| `pf_gemm_moe_combine` | `gfx1151`, `gfx1201` | 0 B | 24 B | 32 | Weighted 8-expert scatter-reduce combine (`y[t]`). |

## Verification

- `zig build quickgroup-rdna-moe-test` verifies all 14 dual-chip `asm_contracts.tsv` contracts, `PROVENANCE.tsv` SHA-256 digests + mutant checks, and exact CPU references (`pfMoeGroupRef`, `pfMoeGuSwigluQ8Ref`, `pfMoeDnWeightedRef`, `pfMoeCombineRef`) with routing-weight mutant checks.
- `qs-kg-validate hsaco` checks assembled + linked HSACO code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
