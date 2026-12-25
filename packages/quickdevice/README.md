# quickdevice

quickdevice finds out which GPU a computer has and what the GPU can do. It also picks, from a set of settings files, the one that fits this computer.

You can use it as the command `quickdevice`, as a Zig package, or as a C library.

## When to use it

Use it when a program must behave differently on different GPUs, for example on an Apple M5 and an NVIDIA RTX 3090.

`qpk` and `qsrv` already call it. You need the command only to see what they see, or to describe a computer that it does not detect correctly. quickdevice only reports and picks. It does not run anything on the GPU.

## Commands

Run `zig build quickdevice -Doptimize=ReleaseSafe -Dprecompile-metal=false` in the repository root to build the command. It is then in `zig-out/bin`.

| Command | What it does |
| --- | --- |
| `quickdevice probe` | Detects this computer and prints the result. `--no-overlay` ignores your own device files. |
| `quickdevice show` | Prints the device that `qpk` and `qsrv` use, or the one in `--file <path>`. |
| `quickdevice check --recipe <file>` | Tells whether a recipe fits this computer, or the one in `--file <path>`. Repeat `--recipe` for each file. |
| `quickdevice init` | Detects this computer and writes the result to `~/.quickdevice/device.yaml`. |
| `quickdevice declare` | Changes values in that file, or in the one in `--file <path>`. |

This is the output of `quickdevice probe --no-overlay` on an Apple M5 Max, shortened:

```yaml
schema_version: 1
name: apple-m5-max
chip: Apple M5 Max
vendor: apple
os: macos
gpu_family: apple10
gpu_cores: 40
vram_gb: 128
endpoints:
  - metal
  - metal4
  - cpu
features:
  - metal4
  - nax_int8
  - nax_bf16
```

`endpoints` lists the backends that the computer can use. `features` lists what the GPU supports.

## Use it from Zig

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md#use-a-package-from-your-project) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.quickdevice = .{ .path = "../quicksilver/packages/quickdevice" },

// build.zig
const quickdevice = b.dependency("quickdevice", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("quickdevice", quickdevice.module("quickdevice"));
```

```zig
const std = @import("std");
const quickdevice = @import("quickdevice");

pub fn main(init: std.process.Init) !void {
    // Read the hardware only. Ignore the user's and the project's device files.
    var device = try quickdevice.probeHost(init.gpa, .{ .load_overlays = false });
    defer device.deinit(init.gpa);

    std.debug.print("{s}, {s}, {d} GB\n", .{ device.chip, device.gpu_family, device.vram_gb });
    std.debug.print("backends:", .{});
    for (device.endpoints) |endpoint| std.debug.print(" {s}", .{endpoint});
    std.debug.print("\n", .{});
}
```

On the same computer it prints:

```text
Apple M5 Max, apple10, 128 GB
backends: metal metal4 cpu
```

## Use it from C

Build the library in `packages/quickdevice`:

```sh
zig build --prefix ~/quickdevice
```

```c
// main.c
#include <stdio.h>
#include "quickdevice.h"

int main(void) {
    QsDeviceHandle *device = qs_device_probe(QS_DEVICE_PROBE_NO_OVERLAY);
    if (!device) { fprintf(stderr, "%s\n", qs_device_last_error()); return 1; }

    QsDeviceSummary summary = {.size = sizeof summary};
    if (qs_device_get_summary(device, &summary) != QS_DEVICE_OK) { fprintf(stderr, "%s\n", qs_device_last_error()); return 1; }
    printf("GPU cores: %u, memory: %u GB, Metal: %d\n", summary.gpu_cores, summary.vram_gb,
           qs_device_has_endpoint(device, "metal", 5));
    qs_device_free(device);
    return 0;
}
```

```sh
$ zig cc main.c -I ~/quickdevice/include -L ~/quickdevice/lib -lquickdevice -Wl,-rpath,$HOME/quickdevice/lib -o demo && ./demo
GPU cores: 40, memory: 128 GB, Metal: 1
```

[include/quickdevice.h](include/quickdevice.h) describes every C function.

## Main types and functions

| Name | What it does |
| --- | --- |
| [`probeHost`](src/probe.zig) | Detects this computer. Returns a `DeviceProfile`. |
| [`DeviceProfile`](src/profile.zig) | Chip, memory, GPU cores, backends and features, with the origin of each value. |
| [`resolveDevice`](src/resolve.zig) | Picks one GPU and one backend when there are several. |
| [`loadRecipes`, `selectChain`](src/recipes.zig) | Read recipe files and pick the ones that fit. |
| [`parseCompleteProfile`, `serializeYaml`](src/yaml.zig) | Read and write a device file. |

## How a recipe is picked

A recipe is a YAML file with settings for one kind of device. Its `target` section lists the values that the device must have. Every listed value must be equal, and every listed feature must be present. There are no ranges and no wildcards.

A recipe can extend a more general one with `extends`. The most specific recipe that fits wins, and the settings of its parents apply first:

```sh
$ quickdevice check --file packages/quickdevice/src/fixtures/apple10.yaml \
    --recipe recipes/metal/default.yaml --recipe recipes/metal/apple10.yaml
MATCH device=apple-m5 recipe=recipes/metal/default.yaml name=metal/default
SELECTED MATCH device=apple-m5 recipe=recipes/metal/apple10.yaml name=metal/apple10
```

`check` exits with 0 even when no recipe fits. In a script, read the field `selected` from `--json`.

## Change what is detected

quickdevice starts with the detected values and then applies these files, if they exist. A later file wins.

1. `~/.quickdevice/device.yaml`, for this user.
2. `./quickdevice.yaml`, for this project. This file may only take something away, for example a feature.
3. The file in the environment variable `QUICKDEVICE_FILE`. If you set this variable, the file must exist.

No file can raise the memory limits that were detected.

## Errors

| Error | What to do |
| --- | --- |
| `UntrustedOverlayElevation` | The project's `quickdevice.yaml` adds something that was not detected. Remove it, or put it in the user file. |
| `OverlayCapacityElevation` | A device file raises a memory limit. Remove that line. |
| `MissingFallback` | You passed a recipe without the recipe that it extends. Pass both to `check`. |
| `AmbiguousOffChain` | Two recipes could fit the same device, and neither extends the other. Make one more specific. |
| `BackendChoiceNeeded` | Several backends or GPUs fit. Set `QUICKSILVER_ENDPOINT`, or pass `--endpoint`. |

## Test and dependents

Run `zig build quickdevice-test -Dprecompile-metal=false` in the repository root. The tests need no GPU.

quickdevice needs [fsopen](../fsopen/README.md), [qsyaml](../qsyaml/README.md), [qsenv](../qsenv/README.md) and [qsgate](../qsgate/README.md). [quickpack](../quickpack/README.md), [quickserve](../quickserve/README.md) and the Quicksilver runtime use it. [quickbatch](../quickbatch/README.md) and [quickdraft](../quickdraft/README.md) use only its error handling for C interfaces.
