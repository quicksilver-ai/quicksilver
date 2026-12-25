# `quickgroup-rdna-recurrent`

Native AMD RDNA 3.5 (`gfx1151`, Strix Halo) and RDNA 4 (`gfx1201`, R9700) AMDGPU assembly kernels for Qwen4 Gated DeltaNet (GDN, `head_dim = 128`, 32 V-heads grouped 2:1 onto 16 Q/K heads) lifted from `ROCm/plasm` (`03a86340`), compiled AOT into COv6 HSACO for Direct-ROCr HSA dispatch (`#207`, `#310`).

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | Summary |
|---|---|---|---|---|---|
| `pf_gdn_scan` | `gfx1151`, `gfx1201` | 20,736 B | 72 B | 32 | Chunked prefill GDN recurrence scan (`C <= 512`). |
| `k_delta128_b8_fast` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | B=8 speculative-verify GDN step with per-token state checkpoints. |
| `k_delta128_b8_sparse` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | B=8 sparse-checkpoint GDN step for speculative rollback. |
| `k_delta128_cb` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | Continuous-batching multi-slot GDN decode step. |

## Verification

- `zig build quickgroup-rdna-recurrent-test` verifies all 8 dual-chip `asm_contracts.tsv` contracts, `PROVENANCE.tsv` SHA-256 digests + mutant checks, and exact CPU references (`pfGdnScanRef` and `gdnDecodeStepOneToken`, including IEEE-754 ULP separating tests between prefill and decode reduction orders).
- `qs-kg-validate hsaco` checks assembled + linked HSACO code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
