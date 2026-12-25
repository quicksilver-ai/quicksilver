# `quickgroup-rdna-matmul`

Native AMD RDNA 3.5 (`gfx1151`, Strix Halo) and RDNA 4 (`gfx1201`, R9700) AMDGPU assembly dense GEMM / GEMV kernels for Qwen4 lifted from `ROCm/plasm` (`03a86340`), compiled AOT into COv6 HSACO for Direct-ROCr HSA dispatch (`#207`, `#310`).

## Kernels

Covers 18 dual-chip chunked prefill GEMMs (`C <= 512`) over lossless native GGUF weights (`Q4_0`, `Q8_0`, `Q5_K`, `BF16`):
- Attention & GDN projections: `pf_gemm_gdn_in_c512`, `pf_gemm_gdn_ba_c512`, `pf_gemm_qsa_in_c512`, `pf_gemm_out_c512`
- Hyper-Connections & Shared Expert: `pf_gemm_hc_dn_c512`, `pf_gemm_hc_up_c512`, `pf_gemm_shexp_gu_c512`, `pf_gemm_shexp_dn_c512`
- BF16 projections: `pf_gemm_bf16_router_c512`, `pf_gemm_bf16_ple_c512`, `pf_gemm_bf16_indexer_c512`
- MTP (NextN) projections: `pf_gemm_mtp_{eh,hc_dn,hc_up,qsa_in,out,shexp_gu,shexp_dn}_c512`

## Verification

- `zig build quickgroup-rdna-matmul-test` verifies all 36 dual-chip `asm_contracts.tsv` contracts, `PROVENANCE.tsv` SHA-256 digests + mutant checks, and exact CPU references (`pfGemmQ8Ref`, `pfGemmBf16Ref`, `pfGemmSwigluQ8Ref`).
- `qs-kg-validate hsaco` checks assembled + linked HSACO code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
