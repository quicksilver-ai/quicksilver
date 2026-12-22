# CUDA client compatibility

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against 275fca6e on 2026-12-22. "We" is the Quicksilver maintainers. Epic: [issue #113](https://github.com/quicksilver-ai/quicksilver/issues/113). Deferred: the 2026-12-21 [scope](EPIC.md#scope) defers CUDA.

This track scopes a future compatibility frontend. The frontend would be a library that exports the CUDA API symbols that existing CUDA programs import. Those programs could then run on Quicksilver without source changes. An engine that calls the CUDA API directly can use neither of today's routes for engines ([engine workflows](ENGINE-WORKFLOWS.md)). Nothing of this frontend exists on main. No source file exports a symbol of the CUDA runtime API (`libcudart`) or of cuBLAS, NVIDIA's linear algebra library. Quicksilver's own [CUDA execution backend](CUDA-BACKEND-EPIC.md) calls only the CUDA driver API (`libcuda`) and NVRTC, NVIDIA's runtime compiler, and this track does not block it.

This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary).

## Acceptance criteria

None of the criteria below is met on main.

- [ ] Capture a call trace from a representative engine and pin the CUDA header versions. List the runtime API and driver API symbols that the engine needs as separate sets, including versioned exports (for example `cuMemAlloc_v2`).
- [ ] Map device, allocation, transfer, stream and event semantics onto the shared [`backend.VTable`](EPIC.md#shared-boundary). Specify who owns the CUDA context and how errors propagate.
- [ ] List kernel launches and library calls separately. Load only code objects (CUDA modules) that are on an explicit allow-list. Do not promise translation of PTX, NVIDIA's virtual instruction set. Do not promise cuBLAS coverage.
- [ ] Compile and link a client fixture. Compare its execution order and results against NVIDIA's own driver and runtime on the same host. Reject code objects that are not on the allow-list before the driver loads them.
