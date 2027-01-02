# HIP client compatibility

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against b1cdfb51 on 2026-12-21. We checked the Linux probe sentence against d19347a2 on 2026-12-22. We checked the ROCm track link against cbcb65dc on 2026-12-22. Epic: [issue #114](https://github.com/quicksilver-ai/quicksilver/issues/114). Deferred ([scope](EPIC.md#scope)).

This track plans a HIP client frontend. HIP is AMD's C++ GPU runtime API, and a HIP host program is a program compiled against that API. Quicksilver would run an explicit subset of HIP host programs on its shared operations and [`backend.VTable`](EPIC.md#shared-boundary). Nothing of the frontend exists on main, and no HIP headers are pinned. The `hip` backend (`packages/quicksilver-core/backend/hip.zig`, package `packages/backends/quickhip`) is a stub. No call in it does GPU work. Each one fails with `UnsupportedOperation`, returns a fixed value, or does nothing. For example, `lastError` always returns a message that says the backend is not enabled.

This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary). Library calls beyond HIP, such as rocBLAS, belong to the [ROCm library compatibility](ROCM-COMPAT-EPIC.md) track.

## Acceptance criteria

None of the four criteria is met on main.

- [ ] Pin a HIP header release. Inspect a real engine for the runtime symbols, handles and calling conventions it uses.
- [ ] Specify allocation lifetime, copies, stream defaults (for example the null stream against a non-blocking stream), event visibility, launch metadata and errors. Keep kernels that a host program launches directly (`hipModuleLaunchKernel`) apart from calls into shared Quicksilver operations.
- [ ] Test source builds and binary linking as two separate checks. The frontend must reject incompatible code objects (HSACO, AMD's GPU binary format) and unsupported device features.
- [ ] Compare output and synchronization against native HIP on a qualified host. A qualified host would be a Linux host with a native HIP runtime installed. Today, on Linux, `quickdevice probe` adds the `hip` endpoint for every AMD GPU that it finds, without a check for the HIP runtime (`packages/quickdevice/src/probe.zig`). It does so with or without a KFD node (the Linux AMD GPU kernel driver interface). Record the architecture, the runtime version and the selected recipe.
