# quickgroup-rdna-recurrent

This group holds Gated DeltaNet (GDN, `head_dim = 128`, 32 V-heads grouped 2:1 onto 16 Q/K heads) recurrent kernels for AMD GPUs (`gfx1151` Strix Halo and `gfx1201` RDNA 4), lifted from `ROCm/plasm` (`03a86340`).

## Status

These kernels are not wired into the Quicksilver runtime yet, and none of them have been verified on AMD hardware yet ([PROVENANCE.tsv](PROVENANCE.tsv)). The `hip` and `rdna4` endpoints in [quickpack.yaml](quickpack.yaml) are labels only.

## Install with qpk

`qpk` cannot install this package yet: its `quickpack.yaml` asks for versions of other packages, and none are published ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

| Entry | Chips | LDS (`gfx1151`) | Kernarg | Wave | What it does |
| --- | --- | --- | --- | --- | --- |
| `pf_gdn_scan` | `gfx1151`, `gfx1201` | 20,736 B | 72 B | 32 | Chunked prefill GDN recurrence scan (`C <= 512`). |
| `k_delta128_b8_fast` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | Batch-8 speculative-verify GDN step with per-token state checkpoints. |
| `k_delta128_b8_sparse` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | Batch-8 sparse-checkpoint GDN step with rollback replay. |
| `k_delta128_cb` | `gfx1151`, `gfx1201` | 0 B | 128 B | 32 | Continuous-batching multi-slot GDN decode step. |

## Verification

- `zig build quickgroup-rdna-recurrent-test -Dprecompile-metal=false` checks all 8 dual-chip `asm_contracts.tsv` rows, `PROVENANCE.tsv` SHA-256 digests and mutant checks, and kernel-order CPU references (`pfGdnScanRef` and `gdnDecodeStepOneToken`, including ULP tests separating prefill and decode reduction orders) without a GPU.
- `qs-kg-validate hsaco` checks assembled and linked code objects under pinned LLVM 19.1.1.

Depends on [common](../common/README.md). Exact source hashes are recorded in [PROVENANCE.tsv](PROVENANCE.tsv); see [NOTICE](NOTICE) for upstream license notices.
