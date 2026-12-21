# ROCm library compatibility

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against 300a6b5e on 2026-12-21. Epic: [issue #116](https://github.com/quicksilver-ai/quicksilver/issues/116). Deferred: the 2026-12-21 [scope](EPIC.md#scope) defers AMD work. Future AMD support will be based on ROCm/plasm.

This track would cover the ROCm library calls that engines make beyond HIP. ROCm is AMD's GPU software stack. Its libraries include rocBLAS (basic linear algebra), hipBLASLt (matrix multiply) and MIOpen (neural network primitives). HIP runtime calls belong to the [HIP client compatibility](HIP-COMPAT-EPIC.md) track. Nothing of this track exists on main: no source file imports or exports a ROCm library symbol, and the [`hip` backend is a stub](HIP-COMPAT-EPIC.md). Each library and version would be scoped one at a time.

This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary).

## Acceptance criteria

None of the four criteria is met on main.

- [ ] Survey engines for rocBLAS, hipBLASLt, MIOpen and other ROCm library imports. Publish the required symbols and datatypes for each selected library.
- [ ] Map GEMM (general matrix multiply) calls onto the shared projection operations where a projection operation supports the call's dtypes, layout and scaling. Validate descriptor lifetime, strides, transpose, scaling, workspace and stream ownership.
- [ ] Keep calls forwarded to the native library apart from portable Quicksilver implementations. Report unavailable algorithms and numeric modes explicitly.
- [ ] Compare batched and quantized fixtures with the pinned libraries on hardware. Test missing libraries and incompatible versions.
