# quickgroup-rdna-moe

This group holds Mixture-of-Experts (256 experts, top-8 routing) kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), lifted from `ROCm/plasm` (`03a86340`).

## Status

These kernels are not wired into the Quicksilver runtime yet, and none of them have been verified on AMD hardware yet ([PROVENANCE.tsv](PROVENANCE.tsv)). The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | What it does |
| --- | --- | --- | --- | --- | --- |
| `pf_gemm_moe_group_c512` | `gfx1151`, `gfx1201` | 18,432 B | 56 B | 32 | Groups tokens by expert into CSR tables and dynamic `BM=16`/`BM=32` tile worklists. |
| `pf_gemm_moe_gu_{iq4xs,q4k,q5k}_c512` | `gfx1151`, `gfx1201` | 28,160–29,184 B | 56 B | 32 | Grouped MoE gate+up GEMM with fused SwiGLU and inline `Q8_1` output over `IQ4_XS`/`Q4_K`/`Q5_K`. |
| `pf_gemm_moe_dn_{q5k,q6k}_c512` | `gfx1151`, `gfx1201` | 16,896–37,376 B | 48 B | 32 | Grouped weighted MoE down GEMM over `Q5_K`/`Q6_K`. |
| `pf_gemm_moe_combine` | `gfx1151`, `gfx1201` | 0 B | 24 B | 32 | Sums the 8 weighted expert outputs per token. |

## Verification

- `zig build quickgroup-rdna-moe-test -Dprecompile-metal=false` checks all 14 dual-chip `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, bit-exact references (`pfMoeGroupRef`, `pfMoeCombineRef`), and `f64` math models for tolerance-bounded parity (`pfMoeGuSwigluQ8Ref`, `pfMoeDnWeightedRef`) without a GPU.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
