# RDNA device and kernel compatibility

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against fd33ab65 on 2026-12-21 (the HSA harness sentence against 740b80d5). Epic: [issue #118](https://github.com/quicksilver-ai/quicksilver/issues/118). Deferred ([scope](EPIC.md#scope)).

This track would qualify AMD RDNA 3.5 and RDNA 4 GPUs as hardware targets behind the backend interface (`backend.VTable`). On main, both AMD backends are stubs: [`hip`](HIP-COMPAT-EPIC.md) and `rdna4_hsa` (`src/backend/rdna4_hsa.zig`). The `rdna4_hsa` backend would drive RDNA 4 (gfx12) GPUs through HSA queues, AMD's low-level dispatch interface. Quickdevice's built-in catalog (`packages/quickdevice/src/probe.zig`) has entries for RDNA 4 cards and the CDNA 3 MI300X, but none for RDNA 3.5. The RDNA 4 serving recipes in `recipes/rdna4/` match those GPUs. [Issue #56](https://github.com/quicksilver-ai/quicksilver/issues/56) tracks pinning and validating external AMD kernels such as `ROCm/plasm`. The [scope](EPIC.md#scope) owns the plasm porting plan.

This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary). The runtime epic for CUDA and RDNA ([issue #295](https://github.com/quicksilver-ai/quicksilver/issues/295)) sets Strix Halo (gfx1151, RDNA 3.5) as the first RDNA target, with discrete GPUs later.

## Acceptance criteria

None of the four criteria is met on main. Where part of a criterion is in place, the criterion says so.

- [ ] Map the measured gfx identifiers, wave size, memory topology and capabilities of each GPU to an exact device profile. Reject ambiguous matches. Today the probe reads the gfx target from KFD, the Linux AMD GPU kernel driver interface. It matches a catalog entry by PCI device ID first and by gfx family second.
- [ ] Pin each external kernel source, such as ROCm/plasm, to a commit and to the selected files. Audit the inputs of its [Quickpack adapter](QUICKPACK-ADAPTERS.md). The adapter is how qpk installs a repository that has no `quickpack.yaml`. Give each supported target its own serving recipe. Today the `rdna_sampling` group pins its ported ROCm/plasm files by commit and SHA-256 in `PROVENANCE.tsv` ([kernel groups](KERNEL-GROUPS.md)). No `quickpack.yaml` pins `ROCm/plasm` as a dependency.
- [ ] Verify code object compatibility, launch geometry, memory operations, queue fences and failure behavior on each physical target.
- [ ] Run two kinds of kernel against numerical fixtures, then replay an offline install. Portable kernels, such as the `llm` group, list both AMD endpoints (`hip` and `rdna4`). Target-specific kernels, such as the `rdna_sampling` group, are written for one gfx target ([kernel groups](KERNEL-GROUPS.md#the-groups)). Record separate evidence for each chip before distribution is enabled. Today a harness that runs only by hand dispatches `gfx1151` kernels through ROCr HSA and compares them with Zig CPU references ([kernel groups](KERNEL-GROUPS.md#checks)). This repository holds no receipt of a run.
