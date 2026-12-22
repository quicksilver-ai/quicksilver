# Vulkan compute compatibility

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against b1cdfb51 on 2026-12-21. Epic: [issue #117](https://github.com/quicksilver-ai/quicksilver/issues/117), closed as not planned.

This track would define the Vulkan compute entrypoints that inference applications can use with Quicksilver. Vulkan is a cross-vendor GPU API, and its compute shaders use the SPIR-V binary format. Graphics and translation of arbitrary shaders are out of scope. Nothing of this track exists on main. The backend kinds (`BackendKind` in `src/backend/backend.zig`) are `metal`, `cuda`, `hip` and `rdna4_hsa`, and none of them is Vulkan.

This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary).

## Acceptance criteria

None of the four criteria is met on main.

- [ ] Inventory the loader, device, extension and SPIR-V requirements of a real compute client. Define the supported feature levels.
- [ ] Map storage buffers, memory visibility, descriptor bindings, dispatch dimensions and queue ordering. Specify the limits on synchronization and command reuse.
- [ ] Build validation-layer tests for misaligned offsets, missing features, barrier hazards and shader rejection.
- [ ] Compare an unmodified compute fixture against a reference implementation. Record the output, the validation diagnostics and the device limits for each supported driver.
