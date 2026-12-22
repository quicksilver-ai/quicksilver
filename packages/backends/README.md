# Backend plugin packages

**Status:** package overview for quicksilver-ai/quicksilver main, checked against 994d1177 on 2026-12-22. "We" is the Quicksilver maintainers.

A backend is the code that drives one GPU API, such as Apple Metal or NVIDIA CUDA. A backend plugin is a shared library that gives the runtime one backend at run time. The runtime loads it, checks it and then calls it through one table of functions, the vtable. Each package in this directory holds the entry file and the `quickpack.yaml` manifest of one in-tree backend plugin. The backend code itself is in `src/backend/`.

[Backend plugins](../../docs/ARCHITECTURE.md#backend-plugins) in ARCHITECTURE.md owns the plugin contract. It covers the application binary interface (ABI) version (`QS_BACKEND_ABI_VERSION`, 4 today), the entry symbol `qs_backend_plugin_init_v3`, the load checks and the refusal rules. This page does not repeat them.

![Backend plugins: install with qpk, load checks, and the runtime calls through one vtable](../../docs/diagrams/backend-plugins.svg)

## Packages

The [backend status](../../docs/ARCHITECTURE.md#backend-status) table owns the status column. The [project scope](../../docs/EPIC.md#scope) says which backends are active.

| Package | Backend kind | qpk endpoint | Build command | Status on main | README |
| --- | --- | --- | --- | --- | --- |
| `quickmetal` | `metal` | `metal` | `zig build quickmetal -Doptimize=ReleaseFast` | Live | [QuickMetal](quickmetal/README.md) |
| `quickcuda` | `cuda` | `cuda` | `zig build quickcuda -Doptimize=ReleaseFast` | Partial | [QuickCUDA](quickcuda/README.md) |
| `quickrdna4` | `rdna4_hsa` | `rdna4` | `zig build quickrdna4 -Doptimize=ReleaseFast` | Stub | [QuickRDNA4](quickrdna4/README.md) |
| `quickhip` | `hip` | `hip` | `zig build quickhip -Doptimize=ReleaseFast` | Stub | [QuickHIP](quickhip/README.md) |

Run each command from the repository root. Each one writes `zig-out/lib/libquick<name>` with the shared library suffix of the target, `.dylib` on macOS and `.so` on Linux. `zig build backends` builds every backend plugin. [Build Targets Reference](../../docs/ARCHITECTURE.md#6-build-targets-reference) owns the build commands.

`packages/quickdevice/src/backend_catalog.zig` is the one list of backend packages. The root build, the runtime loader and qpk all read it.

## How the runtime finds plugins

The runtime scans each directory in `QUICKSILVER_BACKEND_PATH` first. It then scans `.quickpack/backends/` in the working directory. [ENVIRONMENT.md](../../docs/ENVIRONMENT.md) gives the variable's grammar. [Backend plugins](../../docs/ARCHITECTURE.md#backend-plugins) says which file names the loader tries and which plugin wins.

For example, to use plugins from a checkout build:

```sh
QUICKSILVER_BACKEND_PATH="$PWD/zig-out/lib" <your program>
```

## Install with qpk

qpk is the Quicksilver package manager. A backend shorthand, `backend:<name>`, makes qpk fetch the backend package from this repository and build it. The [backend status](../../docs/ARCHITECTURE.md#backend-status) table says which shorthands qpk accepts. [Resolve the graph](../../docs/QUICKPACK-DESIGN.md#resolve-the-graph) owns the shorthand rules.

qpk runs no build until you approve it. The QuickMetal README gives the [tested install flow](quickmetal/README.md#install-with-qpk): `init`, `add`, `resolve`, `approve`, `install`, `verify`, and an offline `install`. It also says [which revision qpk installs](quickmetal/README.md#which-revision-qpk-installs).

qpk copies the built library to `.quickpack/backends/`, where the runtime finds it. `qpk run` adds that directory to `QUICKSILVER_BACKEND_PATH` for its child process. [Upgrade and recover](../../docs/QUICKPACK-SUPPORT.md#upgrade-and-recover) owns the approval rules.

## Not done yet

- Issue [#896](https://github.com/quicksilver-ai/quicksilver/issues/896) moves every plugin boundary to one rule: the host reads no plugin memory that it did not copy. Phase 1 did this for the backend plugin ABI. Phase 2, for the custom-op, model and engine plugin ABIs, is not done.
- The HIP and RDNA 4 backends are stubs. No test has run either one on AMD hardware.
- The CUDA backend cannot submit command buffers, so no kernel runs through it yet ([backend status](../../docs/ARCHITECTURE.md#backend-status)).
