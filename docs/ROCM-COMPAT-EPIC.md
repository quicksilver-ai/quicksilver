# ROCm library compatibility

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against b1cdfb51 on 2026-12-21. Epic: [issue #116](https://github.com/quicksilver-ai/quicksilver/issues/116). Deferred ([scope](EPIC.md#scope)).

This track would cover the ROCm library calls that engines make beyond HIP. An engine is the program that loads a model and generates tokens ([engine workflows](ENGINE-WORKFLOWS.md)). ROCm is AMD's GPU software stack. Its libraries include rocBLAS (basic linear algebra), hipBLASLt (lightweight general matrix multiply, GEMM) and MIOpen (neural network primitives). HIP runtime calls belong to the [HIP client compatibility](HIP-COMPAT-EPIC.md) track. Nothing of this track exists on main. No source file imports or exports a ROCm library symbol, and the [`hip` backend](../src/backend/hip.zig) is a stub ([backend status](ARCHITECTURE.md#backend-status)). Each library and version would be scoped one at a time.

This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary).

## Acceptance criteria

None of the four criteria is met on main.

- [ ] Survey engines for rocBLAS, hipBLASLt, MIOpen and other ROCm library imports. Publish the required symbols and datatypes for each selected library.
- [ ] Map GEMM (general matrix multiply) calls onto the [shared projection operations](LLM-INTERFACE-EPIC.md#acceptance-criteria) where a projection operation supports the call's dtypes, layout and scaling. Validate descriptor lifetime, strides, transpose, scaling, workspace and stream ownership.
- [ ] Keep calls forwarded to the native library apart from portable Quicksilver implementations. Report unavailable algorithms and numeric modes explicitly.
- [ ] Compare batched and quantized fixtures with the pinned libraries on hardware. Test missing libraries and incompatible versions.
