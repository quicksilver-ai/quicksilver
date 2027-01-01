# quickdevice

quickdevice finds out which GPU a computer has and what the GPU can do. It also picks, from a set of settings files, the one that fits this computer.

You can use it as the command `quickdevice`, as a Zig package, or as a C library.

## When to use it

Use it when a program must behave differently on different GPUs, for example on an Apple M5 and an NVIDIA RTX 3090.

`qpk` and `qsrv` already call it. You need the command only to see what they see, or to describe a computer that it does not detect correctly. quickdevice only reports and picks. It does not run anything on the GPU.

## Install with qpk

First [install `qpk`](../quickpack/README.md#install).

This package needs [fsopen](../fsopen/README.md), [qsenv](../qsenv/README.md), [qsgate](../qsgate/README.md) and [qsyaml](../qsyaml/README.md). Add them first. Run this in a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/fsopen
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsenv
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsgate
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsyaml
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickdevice
```

Then use the installed folder in your `build.zig.zon`:

```zig
.quickdevice = .{ .path = ".quickpack/libs/quickdevice" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

This gives you the Zig package and the C library. The [released `qpk`](../quickpack/README.md#install) brings the command `quickdevice` with it. You can also build the command as [Commands](#commands) shows. `qpk install quickdevice` installs only the Zig package and the C library, not the command. It needs qpk 0.7.0 or newer.

## Commands

You need Zig 0.17.1. Run this in the repository root:

```sh
zig build quickdevice -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

| Command | What it does |
| --- | --- |
| `quickdevice probe` | Detects this computer and prints the result. `--no-overlay` ignores your own device files. |
| `quickdevice show` | Prints the first GPU after your device files are applied, or the device in `--file <path>`. |
| `quickdevice check --recipe <file>` | Tells whether a recipe fits this computer, or the one in `--file <path>`. Repeat `--recipe` for each file, or pass a folder such as `recipes`, which has one subfolder per backend. |
| `quickdevice init` | Writes the file `~/.quickdevice/device.yaml` for you to edit. It changes nothing yet. `--force` replaces an existing file. |
| `quickdevice declare` | Writes a value to that file, for example with `--tag <name>`. With `--file <path>` it changes a complete profile, which can describe another computer. |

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

`endpoints` lists the interfaces to the GPU and the CPU that this computer has. `metal` and `cuda` are also the names of Quicksilver backends. `metal4` is not: it only says that the system has Metal 4. `features` lists what the GPU supports.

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
    var device = try quickdevice.probeHost(init.gpa, .{ .overlays = null });
    defer device.deinit(init.gpa);

    std.debug.print("{s}, {s}, {d} GB\n", .{ device.chip, device.gpu_family, device.vram_gb });
    std.debug.print("endpoints:", .{});
    for (device.endpoints) |endpoint| std.debug.print(" {s}", .{endpoint});
    std.debug.print("\n", .{});
}
```

On the same computer it prints:

```text
Apple M5 Max, apple10, 128 GB
endpoints: metal metal4 cpu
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

The `5` is the length of the text `metal`.

```sh
$ zig cc main.c -I ~/quickdevice/include -L ~/quickdevice/lib -lquickdevice -Wl,-rpath,$HOME/quickdevice/lib -o demo && ./demo
GPU cores: 40, memory: 128 GB, Metal: 1
```

[include/quickdevice.h](include/quickdevice.h) describes every C function.

## Main types and functions

| Name | What it does |
| --- | --- |
| [`probeHost`](src/probe.zig) | Detects this computer. Returns a `DeviceProfile`. |
| [`DeviceProfile`](src/profile.zig) | Chip, memory, GPU cores, endpoints and features, with the origin of each value. |
| [`resolveDevice`](src/resolve.zig) | Picks one GPU and one backend when there are several. |
| [`loadRecipes`, `selectChain`](src/recipes.zig) | Read recipe files and pick the ones that fit. |
| [`parseCompleteProfile`, `serializeYaml`](src/yaml.zig) | Read and write a device file. |

## How a recipe is picked

A recipe is a YAML file with settings for one kind of device. Its `target` section lists the values that the device must have. The most specific recipe that fits wins. [RECIPES.md](../quickserve/RECIPES.md) explains the file and its rules.

`quickdevice check` shows which recipe wins. Run this example in the repository root:

```sh
$ quickdevice check --file packages/quickdevice/src/fixtures/apple10.yaml \
    --recipe packages/quickserve/recipes/metal/default.yaml --recipe packages/quickserve/recipes/metal/apple10.yaml
MATCH device=apple-m5 recipe=packages/quickserve/recipes/metal/default.yaml name=metal/default
SELECTED MATCH device=apple-m5 recipe=packages/quickserve/recipes/metal/apple10.yaml name=metal/apple10
```

You get this output on a Mac that itself reports `metal4`, `nax_int8` and `nax_bf16`, such as one with an M5 Max. On other computers, `default.yaml` is selected, because a file cannot supply these three features.

`check` exits with 0 even when no recipe fits. In a script, read the field `selected` from `--json`.

## Change what is detected

quickdevice starts with the detected values and then applies these files, if they exist. A later file wins, but no file can raise a memory limit above the detected value or above a lower value that an earlier file set (see below).

1. `~/.quickdevice/device.yaml`, for this user.
2. `./quickdevice.yaml`, for this project. This file may only take something away, change `name` or set `overrides`.
3. The file in the environment variable `QUICKDEVICE_FILE`. If you set this variable, the file must exist, and its name must not be `quickdevice.yaml`.

`qpk` does not read `QUICKDEVICE_FILE`. For `qpk`, pass `--device <file>` or set `QPK_DEVICE`.

The user's file holds only what you declare. quickdevice detects everything else at every start, so the file stays right after an update of the system. One file is used for all GPUs of the computer. `quickdevice declare` therefore checks the new text on each of them, and changes nothing if one refuses it. On a computer with different GPUs it refuses a name, a chip or a `device_id`.

To save everything that was detected, for example to use it on another computer with `--file` or `--device`, run `quickdevice probe --no-overlay > my-computer.yaml`.

For example, this project file turns off a feature, so that recipes that need it no longer fit:

```yaml
# quickdevice.yaml
remove_features:
  - metal4
```

quickdevice uses every key in a device file, or refuses the file and names the key. The names under `overrides:` are free: quickdevice passes them on in its JSON output and does not check them. It reads one of them itself, `QUICKSILVER_ENDPOINT`, and only from a file that you pass with `--file` or `--device`.

No file can raise the memory that was detected. A file may only lower `max_buffer_bytes` and `recommended_working_set_bytes`. The Quicksilver runtime reads the same three files when it opens a GPU, and does not open it if one of them is refused. No file can add the features `metal4`, `nax_int8` and `nax_bf16` either: the computer itself must report them.

## Errors

| Error | What to do |
| --- | --- |
| `unknown key` | A key in the named device file is misspelled or does not exist. Correct its name or remove the line. |
| `retired alias` | The named device file uses an old key. Use the key that the message gives. |
| `UntrustedOverlayElevation` | The project's `quickdevice.yaml` adds or changes something. Remove that line, or put it in the user file. |
| `OverlayCapacityElevation` | A device file raises a memory limit, or its memory size differs from the detected one. Remove that line. If an older `quickdevice init` wrote the file, replace it: `quickdevice init --force`. |
| `MissingFallback` | You passed a recipe without the recipe that it extends. Pass both to `check`. |
| `ChildViolatesParent` | A recipe leaves out or changes a `target` value of the recipe that it extends. Repeat that value. |
| `AmbiguousOffChain` | Two recipes could fit the same device, and neither extends the other. Add `extends` to one, or give both the same field with different values, for example `gpu_family`. |
| `BackendChoiceNeeded` | The computer has two or more usable GPUs. Set `QUICKSILVER_ENDPOINT`, or pass `--endpoint`. This takes the first GPU with that backend. |

## Test and dependents

Run `zig build quickdevice-test -Dprecompile-metal=false` in the repository root. The tests need no GPU.

quickdevice needs [fsopen](../fsopen/README.md), [qsyaml](../qsyaml/README.md), [qsenv](../qsenv/README.md) and [qsgate](../qsgate/README.md). [quickpack](../quickpack/README.md), [quickserve](../quickserve/README.md) and the Quicksilver runtime use it. [quickbatch](../quickbatch/README.md) and [quickdraft](../quickdraft/README.md) use only its error handling for C interfaces.
