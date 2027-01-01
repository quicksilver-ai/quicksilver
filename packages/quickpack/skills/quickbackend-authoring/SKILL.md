---
name: quickbackend-authoring
description: >-
  Author, wire, and test modular GPU backend plugins in Quicksilver
  (`packages/backends/{quickmetal,quickcuda,quickhip,quickrdna4}`):
  `qs_backend_plugin_init_v3`, `QS_BACKEND_ABI_VERSION`, `backend_catalog.zig`,
  `quickdevice` zero-link-dep hardware probing, `QUICKSILVER_BACKEND_PATH`,
  and cross-platform fail-closed `UnsupportedOperation` contracts.
---

# Quicksilver GPU Backend Plugin Authoring Guide

Use this skill when working on `packages/backends/*`, `packages/quicksilver-core/backend/*`, or `packages/quickdevice` to implement, maintain, or qualify a GPU backend (`metal`, `cuda`, `hip`, `rdna4_hsa`).

---

## 1. Architecture & Single Owners

| Component | Single Owner | Role |
| --- | --- | --- |
| Backend catalog | `packages/quickdevice/src/backend_catalog.zig` | Authoritative list of backends, `qpk` shorthand acceptance (`qpk_shorthand_supported`), and plugin names read by build, runtime, and `qpk` |
| Backend C ABI | `packages/quicksilver-core/include/quicksilver_backend.h` | Versioned plugin ABI (`qs_backend_plugin_init_v3`, `QS_BACKEND_ABI_VERSION`), discovery (`qs_backend_discover`, `qs_backend_load`) |
| Device probing | `packages/quickdevice/src/probe.zig` | Detects GPU backend, VRAM, compute capability / family, and capabilities without hard link dependencies on vendor SDKs |
| Core backend impl | `packages/quicksilver-core/backend/{metal,cuda,hip,rdna4_hsa}.zig` | Implements `backend.VTable` (device init, memory allocation, command submission, pipeline compilation) |
| Plugin wrapper | `packages/backends/<name>/src/plugin.zig` | Exports `qs_backend_plugin_init_v3` as a standalone shared library (`libquick<name>{ext}`) |

---

## 2. Core Contracts & Fail-Closed Rules

1. **Zero hard link dependency on vendor GPU drivers in cross-platform tools**:
   - Tools like `quickdevice`, `qpk`, and `qsrv` must compile and run cleanly on machines without NVIDIA/AMD/Metal drivers installed.
   - Probe drivers dynamically via lazy `dlopen` (e.g., `libcuda.so.1` for NVIDIA CUDA, `libnvrtc.so` for NVRTC) and return cleanly with no GPU detected / `error.UnsupportedOperation` when the driver library or hardware is absent.
2. **Fail-closed plugin loading (no silent fallback to built-in)**:
   - When `QUICKSILVER_BACKEND_PATH` or `.quickpack/backends/` provides a plugin for a backend, the runtime verifies its ABI (`QS_BACKEND_ABI_VERSION`) and loads it once.
   - If the plugin is incompatible or corrupt, fail with `PluginAbiMismatch` or `PluginLoadFailed` — NEVER silently fall back to a built-in backend.
3. **Fail-closed unsupported ops**:
   - Any operation or dtype not implemented and verified on the backend MUST return `error.UnsupportedOperation` immediately rather than producing wrong results or falling back silently to CPU.
4. **C ABI last-error contract**:
   - Every fallible `qs_*` export clears thread-local error state on entry, sets a non-empty diagnostic message on failure (e.g., NVRTC/Metal shader compiler error log), and `*_last_error()` never clears the stored message.
5. **Cross-platform builds**:
   - Keep `zig build backends -Dprecompile-metal=false` green on both macOS and Linux.
   - Gate OS-specific frameworks (`Metal`, `Foundation`, Objective-C) strictly behind `target.result.os.tag == .macos`.

---

## 3. Packaging & Verification

In `packages/backends/<name>/quickpack.yaml`:
- Set `package.kind: backend`. Do not set `package.header`: it is a path inside the package, and the backend header is `packages/quicksilver-core/include/quicksilver_backend.h` at the repository root. Pass it to `qpk inspect` with `--header`.
- Declare `entrypoints:` using `{ext}` and `symbol: qs_backend_plugin_init_v3`.
- Update `packages/quickpack/qpk-paths.tsv` via `zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast` whenever adding files to a backend's build closure.

```sh
# Cross-platform compile & ABI checks
zig build backends -Doptimize=ReleaseFast -Dprecompile-metal=false
zig build quickdevice-test cabi-audit -Dprecompile-metal=false
qpk inspect zig-out/lib/libquickcuda.so --header packages/quicksilver-core/include/quicksilver_backend.h

# Backend-specific live hardware checks (on target host)
zig build cuda-driver-test -Dprecompile-metal=false   # Linux + NVIDIA GPU + CUDA Toolkit
zig build metal-plugin-abi-guard quickmetal && zig-out/bin/metal-plugin-abi-guard zig-out/lib/libquickmetal.dylib
zig build gpu-test                                   # Metal host
```

Related: `cuda-backend-porting`, `quicksilver-dev`, `quickpack-authoring`, `kgdag-op-contract-dispatch`.
