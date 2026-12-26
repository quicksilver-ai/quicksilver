# quickgroup-rdna-matmul

This group holds dense matrix-multiply kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), lifted from `ROCm/plasm` (`03a86340`).

## Status

These kernels are not wired into the Quicksilver runtime yet, and none of them have been verified on AMD hardware yet ([PROVENANCE.tsv](PROVENANCE.tsv)). The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

`qpk` cannot install this package yet: its `quickpack.yaml` asks for versions of other packages, and none are published ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

Covers 23 dual-chip chunked prefill GEMMs (`C <= 512`) and 13 decode GEMVs over native GGUF weights (`Q4_0`, `Q8_0`, `Q5_K`, `BF16`):

- Attention and GDN projections (`Q4_0` and native lossless `Q8_0`): `pf_gemm_gdn_in{,_q8}_c512`, `pf_gemm_gdn_ba_c512`, `pf_gemm_qsa_in{,_q8}_c512`, `pf_gemm_out{,_q8}_c512`
- Hyper-Connections and shared expert (`Q4_0` and native lossless `Q8_0`): `pf_gemm_hc_dn_c512`, `pf_gemm_hc_up_c512`, `pf_gemm_shexp_gu{,_q8}_c512`, `pf_gemm_shexp_dn{,_q8}_c512`
- BF16 projections: `pf_gemm_bf16_router_c512`, `pf_gemm_bf16_ple_c512`, `pf_gemm_bf16_indexer_c512`
- MTP (NextN) projections: `pf_gemm_mtp_{eh,hc_dn,hc_up,qsa_in,out,shexp_gu,shexp_dn}_c512`

## Verification

- `zig build quickgroup-rdna-matmul-test -Dprecompile-metal=false` checks all 36 dual-chip `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and `f64`-accumulated math models for tolerance-bounded parity (`pfGemmQ8Ref`, `pfGemmBf16Ref`, `pfGemmSwigluQ8Ref`) without a GPU.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
