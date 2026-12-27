# Backends

A backend is the driver for one GPU interface, for example Metal or CUDA. All backends offer the same functions, so the rest of Quicksilver does not need to know which GPU it runs on.

Quicksilver has four backends. Only Metal can run a model today:

| Package | GPU interface | State | `qpk add` |
| --- | --- | --- | --- |
| [quickmetal](quickmetal/README.md) | Metal, for Apple GPUs | Works. | `backend:metal` |
| [quickcuda](quickcuda/README.md) | CUDA, for NVIDIA GPUs | Opens the GPU and compiles kernels, but cannot run them. | `backend:cuda` |
| [quickhip](quickhip/README.md) | HIP, for AMD GPUs | Not implemented. | Not accepted |
| [quickrdna4](quickrdna4/README.md) | HSA, for some AMD GPUs | Opens the GPU and loads compiled kernels, but no operation uses it yet. | Not accepted |

CUDA is NVIDIA's interface for running programs on its GPUs. HIP is AMD's similar interface. HSA is a lower-level interface to AMD GPUs. In the output of a program, quickrdna4 is called `rdna4_hsa`.

## When to use a backend package

You usually need no backend package. The runtime already contains all four backends.

A backend package is the same code as a separate shared library, called a *plugin*. Use a plugin to give a program a newer or changed backend without building the program again. `qpk` projects use plugins, so that each project can choose its version.

## Install with `qpk`

### 1. Install `qpk`

Install [`qpk`](../quickpack/README.md#install) with Homebrew or the signed installer script:

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script (verifies SHA256SUMS.sig against the pinned key)
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

### 2. Add a backend to your `qpk` project

In a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add backend:metal
qpk install
```

See the [quickmetal README](quickmetal/README.md#install-with-qpk) for macOS and Metal toolchain prerequisites. `qpk` also accepts `backend:cuda` on Linux NVIDIA hosts, but not HIP or HSA.

## Example

This program loads the plugins that it finds and then tries to open the GPU with each backend. Make `build.zig.zon` and `build.zig` as the [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows. Write `quicksilver` in place of `quickformats`, in both places. Keep `precompile-metal = false`: a program then compiles its kernels when it first uses them.

```zig
const std = @import("std");
const quicksilver = @import("quicksilver");

pub fn main() !void {
    // Load the plugins in the folders of QUICKSILVER_BACKEND_PATH.
    const count = quicksilver.discoverBackendsChecked() catch |err| {
        std.debug.print("{s}: {s}\n", .{ @errorName(err), quicksilver.lastDiscoveryError() });
        return err;
    };
    std.debug.print("{d} plugins loaded\n", .{count});

    // Try to open the GPU with each backend.
    for (std.enums.values(quicksilver.BackendKind)) |kind| {
        const origin = if (quicksilver.BackendRegistry.isDynamicallyLoaded(kind)) "plugin" else "built in";
        var device = quicksilver.Device.initBackend(kind) catch |err| {
            std.debug.print("{s} ({s}): {s}\n", .{ @tagName(kind), origin, @errorName(err) });
            continue;
        };
        defer device.deinit();
        std.debug.print("{s} ({s}): {s}\n", .{ @tagName(kind), origin, device.info.name() });
    }
}
```

Run both commands in the folder of your program. The first one builds the four plugins in the Quicksilver repository.

```sh
$ (cd ../quicksilver && zig build backends -Doptimize=ReleaseFast -Dprecompile-metal=false)
$ QUICKSILVER_BACKEND_PATH=../quicksilver/zig-out/lib zig build run
4 plugins loaded
metal (plugin): Apple M5 Max
cuda (plugin): UnsupportedOperation
hip (plugin): UnsupportedOperation
rdna4_hsa (plugin): UnsupportedOperation
```

This is the output on a Mac. `UnsupportedOperation` means that the backend cannot open a GPU on this computer.

From C, use `qs_backend_load`, `qs_backend_discover`, `qs_backend_is_loaded` and `qs_backend_name` in [include/quicksilver_backend.h](../../include/quicksilver_backend.h).

## How a plugin is found

```mermaid
flowchart LR
    path[Folders in QUICKSILVER_BACKEND_PATH] --> check[Check the file and its version]
    project[.quickpack/backends/ in the current folder] --> check
    check -->|fits| use[Use the plugin]
    check -->|does not fit| stop[Error, this backend is off]
    none[No plugin found] --> builtin[Use the built-in backend]
```

The runtime searches once, when it first needs a backend. It takes the first plugin that loads for each backend. If the only plugin for a backend is broken, the runtime does not fall back to the built-in one.

[ARCHITECTURE.md](../../docs/ARCHITECTURE.md#backend-plugins) describes what a plugin must export and all checks.

## Errors

| Error | What to do |
| --- | --- |
| `PluginLoadFailed` | The file is not a library that this computer can load. Build it again on this computer, or remove it. |
| `PluginAbiMismatch` | The plugin was built from another version of Quicksilver. Build the plugin and the program from the same version. |
| `UnsupportedOperation` | The backend cannot open a GPU here, or it does not have this operation. |

## Build and test

`zig build backends` builds all plugins, and `zig build quickmetal` builds one. The libraries are then in `zig-out/lib`. The README of each package names its tests.

[backend_catalog.zig](../quickdevice/src/backend_catalog.zig) is the list of backends that the build, the runtime and `qpk` read.
