# QuickHIP

**Status:** backend package README for quicksilver-ai/quicksilver main, checked against 994d1177 on 2026-12-22. We checked the plugin entry file path against d19347a2 on 2026-12-22. "We" is the Quicksilver maintainers. AMD work is deferred ([scope](../../../docs/EPIC.md#scope)).

QuickHIP is the package of the AMD ROCm/HIP backend plugin. HIP is AMD's C++ GPU runtime API. The backend kind is `hip`, and its code is in `src/backend/hip.zig`. `packages/backends/quickhip/src/plugin.zig` exports `qs_backend_plugin_init_v3`, which copies the `hip` vtable into the host-owned buffer. [Backend plugins](../../../docs/ARCHITECTURE.md#backend-plugins) owns the plugin contract.

The [backend plugin overview](../README.md) lists every in-tree backend package and shows the install, load and run flow in a [diagram](../../../docs/diagrams/backend-plugins.svg).

## Build

Run this from the repository root:

```sh
zig build quickhip -Doptimize=ReleaseFast
```

The build writes `zig-out/lib/libquickhip` with the shared library suffix of the target. The backend catalog (`packages/quickdevice/src/backend_catalog.zig`) lists Linux on x86-64 as the platform of this backend.

## What quickpack.yaml declares

- The package `quickhip`, of kind `backend`, under the Apache-2.0 license.
- The entrypoints `default` and `hip`. Both name the library `zig-out/lib/libquickhip{ext}` and the symbol `qs_backend_plugin_init_v3`. qpk replaces `{ext}` with the shared library suffix of the target.
- `target: amd-hip` on the `hip` entrypoint. qpk parses this key and then ignores it ([QUICKPACK-DESIGN.md](../../../docs/QUICKPACK-DESIGN.md#plan-before-changing-files)).
- The build script `zig build quickhip -Doptimize=ReleaseFast`.

qpk does not accept the `backend:hip` shorthand today. The [backend status](../../../docs/ARCHITECTURE.md#backend-status) table owns that fact.

## Status on main

The [backend status](../../../docs/ARCHITECTURE.md#backend-status) table gives the status of the `hip` backend. Device creation returns `UnsupportedOperation`, so the runtime cannot open a HIP device. The stream, buffer, copy, event and command buffer calls also return `UnsupportedOperation`. Kernel compiles fail in `preflightCompile`, because the backend has no run-time HIP compiler. The encoder calls, such as set kernel, set buffer, barrier and launch, do nothing. `lastError` always returns a message that says the backend is not enabled in this build.

## Related pages

- [Backend status](../../../docs/ARCHITECTURE.md#backend-status) gives the status of every backend kind.
- [HIP client compatibility](../../../docs/HIP-COMPAT-EPIC.md) is the HIP track page. It plans a HIP client frontend, which would run HIP host programs on Quicksilver.
