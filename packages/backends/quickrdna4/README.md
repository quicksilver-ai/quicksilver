# QuickRDNA4

**Status:** backend package README for quicksilver-ai/quicksilver main, checked against 994d1177 on 2026-12-22. We checked the plugin entry file path against d19347a2 on 2026-12-22. "We" is the Quicksilver maintainers. AMD work is deferred ([scope](../../../docs/EPIC.md#scope)).

QuickRDNA4 is the package of the direct AMD RDNA 4 backend plugin. The backend kind is `rdna4_hsa`, and its code is in `src/backend/rdna4_hsa.zig`. The comments in that file describe the planned design. The backend would dispatch AMD code objects (HSACO) through HSA queues, without the HIP runtime. The [Terms](../../../docs/ARCHITECTURE.md#terms) table defines HSA and HSACO. `packages/backends/quickrdna4/src/plugin.zig` exports `qs_backend_plugin_init_v3`, which copies the `rdna4_hsa` vtable into the host-owned buffer. [Backend plugins](../../../docs/ARCHITECTURE.md#backend-plugins) owns the plugin contract.

The [backend plugin overview](../README.md) lists every in-tree backend package and shows the install, load and run flow in a [diagram](../../../docs/diagrams/backend-plugins.svg).

## Build

Run this from the repository root:

```sh
zig build quickrdna4 -Doptimize=ReleaseFast
```

The build writes `zig-out/lib/libquickrdna4` with the shared library suffix of the target. The backend catalog (`packages/quickdevice/src/backend_catalog.zig`) lists Linux on x86-64 as the platform of this backend.

## Target chips

The code names the RDNA 4 chips `gfx1200` and `gfx1201`. `DEFAULT_MCPU`, the default compiler target, is `gfx1201`. `isSupportedRdna4Isa` accepts gfx12 target names, such as `gfx1200`, `gfx1201` and `gfx1202`. It rejects older RDNA names (`gfx10xx`, `gfx11xx`) and CDNA names (`gfx9xx`). Only tests call it today. It rejects `gfx1151`, the RDNA 3.5 chip that the [RDNA track page](../../../docs/RDNA-COMPAT-EPIC.md) names as the first RDNA target.

## What quickpack.yaml declares

- The package `quickrdna4`, of kind `backend`, under the Apache-2.0 license.
- The entrypoints `default` and `rdna4`. Both name the library `zig-out/lib/libquickrdna4{ext}` and the symbol `qs_backend_plugin_init_v3`. qpk replaces `{ext}` with the shared library suffix of the target.
- `target: amdgcn-amdhsa` and `arch: gfx1201` on the `rdna4` entrypoint. qpk parses these keys and then ignores them ([QUICKPACK-DESIGN.md](../../../docs/QUICKPACK-DESIGN.md#plan-before-changing-files)).
- The build script `zig build quickrdna4 -Doptimize=ReleaseFast`.

qpk does not accept the `backend:rdna4` shorthand today. The [backend status](../../../docs/ARCHITECTURE.md#backend-status) table owns that fact.

## Status on main

The [backend status](../../../docs/ARCHITECTURE.md#backend-status) table gives the status of the `rdna4_hsa` backend. Device creation returns `UnsupportedOperation`, so the runtime cannot open an RDNA 4 device. The stream, buffer, copy, kernel compile, event and command buffer calls also return `UnsupportedOperation`. The encoder calls, such as set kernel, set buffer, barrier and launch, do nothing. `lastError` always returns a message that says the backend is not enabled in this build.

## Related pages

- [Backend status](../../../docs/ARCHITECTURE.md#backend-status) gives the status of every backend kind.
- [RDNA device and kernel compatibility](../../../docs/RDNA-COMPAT-EPIC.md) is the RDNA track page. It plans how RDNA GPUs would qualify as hardware targets.
