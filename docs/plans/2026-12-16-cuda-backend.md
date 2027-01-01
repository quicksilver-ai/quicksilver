# CUDA backend implementation plan

**Status:** deferred by the 2026-12-21 [scope](../EPIC.md#scope). This plan is kept as a record, and no new work starts.

Use the existing backend ABI, Zig 0.17.1 and CUDA Driver API on a CUDA test host. Follow docs/specs/2026-12-16-cuda-backend-design.md. Keep the model runner independent of tuning decisions.

- [ ] In packages/quicksilver-core/backend/cuda.zig exercise device and stream creation, a buffer round trip and invalid bounds. Runtime loading of the driver and NVRTC is in place; add command argument storage and submission. Verify with a real GPU and a missing-driver host.
- [ ] Write selection tests for an exact 3090, a 3090 Ti, a 3080 and varying row widths. `packages/quickserve/recipes/cuda/sm86-rtx-3090.yaml` exists for RTX 3090 selection (with `cuda_rms_threads` returning as an engine option once an engine owner lands). Prove selection in `qsrv` against matching and nonmatching profiles.
- [ ] Route FP32 ops.rmsNorm through a CUDA kernel with the same parameter struct. Verify optional weights, tail widths and unsupported math modes. Test generic and tuned calls on the 3090. Exercise mlx_fast_rms_norm through its existing call into ops.rmsNorm when its context is available.
- [ ] Check native Metal regression tests remotely and review the dispatch trace before merging. Leave Q2_0 decoding and any model runner for later work.
