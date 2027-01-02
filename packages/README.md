# Packages

Quicksilver runs large language models on GPUs. It is written in Zig. This folder holds its packages: command-line tools, and libraries that you can use in your own program. Each package has a README with a complete example.

These words appear on many pages. A *kernel* is a function that runs on the GPU. A *backend* is the driver for one GPU interface, for example Metal. An *engine* is a shared library that runs a model. The *runtime* is the core library of Quicksilver, in `packages/quicksilver-core/`.

## Which package do I need?

- To serve an existing model, start with [quickserve](quickserve/README.md).
- To serve a model that you wrote, start with [quickengine](quickengine/README.md).
- To use one library in your own program, pick it from the table.

| Package | What it does | Use it from |
| --- | --- | --- |
| [quickpack](quickpack/README.md) | `qpk`, the package manager. It installs GPU backends, kernels, engines and model weights into a project. | Command line |
| [quickserve](quickserve/README.md) | `qsrv`, the server. It serves one model over an HTTP interface that follows OpenAI's. | Command line |
| [quickdevice](quickdevice/README.md) | Detects the GPU and picks the matching recipe, a YAML file with settings for one kind of device. | Command line, Zig, C |
| [quickengine](quickengine/README.md) | Turns a model you write into an engine that `qsrv` can run. | Zig, C |
| [quickbatch](quickbatch/README.md) | Decides which requests run in the next model step. | Zig, C |
| [quickcache](quickcache/README.md) | Tracks which cache pages each sequence owns and which can be shared. | Zig |
| [quickllm](quickllm/README.md) | Records the operations of a model step for the GPU, and owns the GPU memory of the key and value cache. | Zig |
| [quickmlx](quickmlx/README.md) | Runs the functions of the C interface of MLX on Quicksilver, with the same results as MLX. | Zig, C |
| [quickdraft](quickdraft/README.md) | Guesses several tokens ahead and checks the guesses against the model. | Zig, C |
| [quicktok](quicktok/README.md) | Turns text into tokens and back, and renders chat templates. | Zig |
| [quickgrammar](quickgrammar/README.md) | Keeps the answer of a model inside a JSON Schema. | Zig |
| [quickstream](quickstream/README.md) | Cleans up streamed text, and plans which weights to load next. | Zig |
| [quickformats](quickformats/README.md) | Reads GGUF and Safetensors files and converts number formats on the CPU. | Zig |
| [quickquant](quickquant/README.md) | Makes model weights smaller, and measures the error. | Command line, Zig |
| [quickweights](quickweights/README.md) | Opens Safetensors files and checks the axis order of weight tensors when you compile. | Zig |
| [backends](backends/README.md) | Drivers for one GPU interface each: Metal, CUDA, HIP and HSA. `qpk` installs only Metal and CUDA. | `qpk` |
| [groups](quickgroup-common/GROUPS.md) | GPU kernels, grouped by what they compute. | Zig |
| [mlx_stock_metal](mlx_stock_metal/README.md) | Unchanged source files from MLX, mostly Metal kernels. | Zig |
| [quickgroup-catalog](quickgroup-catalog/README.md) | Lists the Metal kernels that the build precompiles, and gives them to the Metal backend. | Zig |
| [quickgroup-ops-host](quickgroup-ops-host/README.md), [quickgroup-llm-host](quickgroup-llm-host/README.md), [quickgroup-nax-bf16-host](quickgroup-nax-bf16-host/README.md), [quickgroup-nax-int8-host](quickgroup-nax-int8-host/README.md) | Run the kernels of the group with the same name. | Zig |

These small packages support the others:

| Package | What it does |
| --- | --- |
| [fsopen](fsopen/README.md) | Opens and replaces files with strict rules for paths, links and size. A second module loads shared libraries. |
| [qsyaml](qsyaml/README.md) | Reads a small, strict part of YAML. |
| [qsenv](qsenv/README.md) | Reads the environment variables of Quicksilver. |
| [qslifecycle](qslifecycle/README.md) | Gives out handles that become invalid when the object is gone. |
| [quickplan](quickplan/README.md) | Adds up the memory of a model before it loads, and checks it against the budget. |
| [quickterm](quickterm/README.md) | Asks the user to pick an item from a list. |
| [qsgate](qsgate/README.md) | Finds memory bugs on error paths, in tests. |
| [op_contract](op_contract/README.md) | Checks the tensors of a GPU operation before it runs. |
| [qs_nonfinite](qs_nonfinite/README.md) | Keeps NaN and infinity in GPU kernels, and finds kernel code that loses them. |

## Install a package with qpk

First [install `qpk`](quickpack/README.md#install) 0.7.5 or newer, and Zig 0.17.1.

`qpk` downloads the signed release of a package into your project and records the exact version, so you need no copy of this repository. Run this in a new, empty folder for your program. It installs qsyaml, and qsgate, which qsyaml needs:

```sh
qpk init
qpk add --no-install --kind lib 'github:quicksilver-ai/quicksilver//packages/qsyaml@^0.1.0'
qpk lock
qpk install
```

If you already have a `quickpack.yaml`, leave out `qpk init`. For more packages, run `qpk add` once for each, and then the last two commands. The [releases page](https://github.com/quicksilver-ai/quicksilver/releases) lists the versions.

The packages are now in `.quickpack/libs/`. Keep `--kind lib`: it puts all of them in this folder, where they find each other.

`qpk` does not change your build files. Use the two files from [the next section](#use-a-package-from-your-project), but with the installed folder as the path:

```zig
.qsyaml = .{ .path = ".quickpack/libs/qsyaml" },
```

If you use several packages, pass the same `.target` and `.optimize` to every `b.dependency`, as the example does. Otherwise Zig builds a shared package twice and stops with `file exists in modules`.

`zig build` compiles the packages as part of your program. Some of them, such as quickdevice, also have a build of their own. `qpk install` asks before it runs one; in a script, run `qpk approve` first.

To take a commit in place of a release, write the full commit after the `@`, as in `…//packages/qsyaml@<commit>`. Without an `@`, `qpk` takes the commit that it was built from (`qpk --version` prints it).

| Package | With `qpk` today |
| --- | --- |
| fsopen, qsenv, qsgate, qslifecycle, qsyaml, quickcache, quickdevice, quickengine, quickformats, quickplan, quickstream, quickterm, quicktok | Works, with the commands above. |
| mlx_stock_metal, op_contract, qs_nonfinite, quickbatch, quickdraft, quickgrammar, quickllm, quickmlx, quickquant, quickweights, quicksilver-core, quickgroup-catalog, quickgroup-llm-host, quickgroup-ops-host, the kernel groups | Works. [Name the package in `quickpack.yaml`](#name-a-package-in-quickpackyaml). |
| quickmetal | Run `qpk add backend:metal`, then `qpk install` to build it. |
| quickcuda | Run `qpk add backend:cuda` on a computer with an NVIDIA GPU, then `qpk install`. We have not tested this. |
| qsrv, from quickserve | `qpk install qsrv` installs the signed release; it needs qpk 0.7.0 or newer. With qpk 0.7.8 or newer, you can also [build the source of one commit in your project](quickserve/README.md#install-with-qpk). To build from [a copy of the repository](quickserve/README.md#build-from-source), you need no project. |
| quickgroup-nax-bf16-host, quickgroup-nax-int8-host | Refused, because they do not build outside this repository yet. |
| quickhip, quickrdna4 | Not accepted as a backend. |

For the packages that fail or are refused, clone the repository. To get `qsrv`, [build it](quickserve/README.md#build-from-source). To use a library, continue with [Use a package from your project](#use-a-package-from-your-project).

### Name a package in quickpack.yaml

Many packages need others. If you name only the package that you want in your `quickpack.yaml`, `qpk` finds the others. This example takes `quickgroup-ops`:

```yaml
libs:
  quickgroup-ops:
    source: github
    repo: quicksilver-ai/quicksilver
    subdir: packages/quickgroup-ops
    version: "^0.1.0"
```

Write the version that you want: the [releases page](https://github.com/quicksilver-ai/quicksilver/releases) lists them. Then run these commands in the same folder:

```sh
qpk lock --endpoint cpu
qpk approve --endpoint cpu
qpk install --endpoint cpu
```

All packages are now in `.quickpack/libs/`, and each one finds its neighbours there. Use `.quickpack/libs/quickgroup-ops` as the path in your `build.zig.zon`.

## Use a package from your project

You need Zig 0.17.1. You also need a copy of this repository, unless you installed the package with `qpk`. The example assumes that the copy is in `../quicksilver`.

A package with its own `build.zig.zon` can be a dependency on its own. This is the case for qsyaml:

```zig
// build.zig.zon
.{
    .name = .demo,
    .version = "0.1.0",
    .fingerprint = 0xd642dfa0234e2987,
    .minimum_zig_version = "0.17.1",
    .paths = .{""},
    .dependencies = .{
        .qsyaml = .{ .path = "../quicksilver/packages/qsyaml" },
    },
}
```

```zig
// build.zig
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const qsyaml = b.dependency("qsyaml", .{ .target = target, .optimize = optimize });

    const exe = b.addExecutable(.{
        .name = "demo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "qsyaml", .module = qsyaml.module("qsyaml") }},
        }),
    });
    b.installArtifact(exe);
    b.step("run", "Run the demo").dependOn(&b.addRunArtifact(exe).step);
}
```

Copy `main.zig` from the [qsyaml README](qsyaml/README.md#example) into the same folder and run `zig build run`. For another package, replace `qsyaml` in both files.

If you change `.name`, the build stops and prints a new fingerprint. Copy it into `.fingerprint`.

### Use a package that has no build.zig.zon

quickgroup-nax-bf16-host and quickgroup-nax-int8-host have no `build.zig.zon`. Depend on the whole repository instead and take the module from it. This works for every other package too. For quicktok, the repository finds the tokenizer code. Start from the two files above.

In `build.zig.zon`, replace the `.qsyaml` line with this one:

```zig
.quicksilver = .{ .path = "../quicksilver" },
```

Use this `build.zig`. For another package, replace `quickweights` in both places.

```zig
// build.zig
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const quicksilver = b.dependency("quicksilver", .{ .target = target, .optimize = optimize, .@"precompile-metal" = false });

    const exe = b.addExecutable(.{
        .name = "demo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "quickweights", .module = quicksilver.module("quickweights") }},
        }),
    });
    b.installArtifact(exe);
    b.step("run", "Run the demo").dependOn(&b.addRunArtifact(exe).step);
}
```

`precompile-metal = false` skips the GPU kernels, which these packages do not need. For quicktok, first download the tokenizer code, as the [quicktok README](quicktok/README.md) describes.

## How the packages depend on each other

An arrow points to a package that is needed. The arrows come from the `build.zig.zon` files.

```mermaid
flowchart LR
    quickserve --> quickpack
    quickserve --> quickdevice
    quickserve --> fsopen
    quickserve --> qsyaml
    quickserve --> qsenv
    quickserve --> qsgate
    quickserve --> quickterm
    quickserve --> quicktok
    quickserve --> quickgrammar
    quickserve --> quickengine
    quickserve --> quickstream
    quickpack --> quickdevice
    quickpack --> fsopen
    quickpack --> qsyaml
    quickpack --> qsenv
    quickpack --> qsgate
    quickpack --> quickterm
    quickdevice --> fsopen
    quickdevice --> qsyaml
    quickdevice --> qsenv
    quickdevice --> qsgate
    quickengine --> qslifecycle
    quickengine --> fsopen
    quickengine --> quickplan
    quickengine --> qsyaml
    quickengine --> quickcache
    quickbatch --> quickcache
    quickbatch --> quickplan
    quickbatch --> quickdevice
    quickbatch --> qslifecycle
    quickcache --> qslifecycle
    quickdraft --> quickdevice
    quickdraft --> qslifecycle
    quickgrammar --> qsyaml
    quickstream --> fsopen
    quicktok --> fsopen
    quicktok --> qsyaml
    quicktok --> qsgate
    quicktok --> quickformats
    quickformats --> fsopen
    quickformats --> qsyaml
    quickformats --> qsgate
    qsyaml --> qsgate
```

## Test

Each README names the command that tests its own package.

`zig build test -Dprecompile-metal=false` in the repository root runs the CPU tests of all packages, except `quickserve-quicktok-test`. It needs Ruby, Python 3 and the tokenizer code. The [quickserve README](quickserve/README.md#build-from-source) shows how to download that code.
