# quickmetal

quickmetal is the backend for Apple GPUs. It is the only backend that can run a model today.

The runtime of Quicksilver already contains it. This package builds the same code as a plugin, `libquickmetal.dylib`.

## When to use it

Use the plugin in a project that you manage with [`qpk`](../../quickpack/README.md), or to give a program another version of the backend without building it again.

If you build your own program with Quicksilver on a Mac, you do not need this package.

## Install with qpk

You need a Mac with Apple silicon, macOS 27.0 or newer, and Zig 0.17.1. The pinned Metal compiler builds the kernels for macOS 27.0 and newer. The build also needs the exact Metal compiler that the repository names. Check it in the Quicksilver repository:

```sh
scripts/ci/fetch-pinned.sh --verify metal-toolchain
```

If the check fails, it prints what it expected. Install that version with Xcode. Or skip `qpk` and [build the plugin yourself](#build-it-yourself) with `-Dprecompile-metal=false`.

Then [install `qpk`](../../quickpack/README.md#install), or build it as the [quickpack README](../../quickpack/README.md#build-from-source) shows. Leave the repository and make a project:

```sh
mkdir my-app && cd my-app
qpk init my-app
qpk add backend:metal
qpk install
```

`qpk add` downloads the source. `qpk install` shows the build command and asks for your approval, then builds. In a script, run `qpk approve quickmetal` first.

The plugin is then in `.quickpack/backends/`. A program that runs in the project folder finds it there. `qpk run` also sets the variable `QUICKSILVER_BACKEND_PATH` for programs in other folders.

### Which revision qpk installs

`backend:metal` uses the version of Quicksilver that your `qpk` was built from. If `qpk` was built outside a Git checkout, it uses the branch `main`, and stops with `UnsignedPublisherSource`: from `quicksilver-ai` it takes only a signed release or a full commit. The message gives the `rev:` line to write. The installer and the releases name the commit, so only a `qpk` that you built by hand meets this. To choose another one, write `backend:metal@<commit>` with the full commit. `qpk` refuses a shortened one. `qpk` writes the choice into `quickpack.yaml`.

## Build it yourself

Run this in the repository root:

```sh
zig build quickmetal -Doptimize=ReleaseFast
QUICKSILVER_BACKEND_PATH="$PWD/zig-out/lib" <your program>
```

By default, the build compiles the kernels in advance, so the first request does not have to wait for them. A few `mlx_*` kernels are still compiled when they are first used. Without the Metal compiler, add `-Dprecompile-metal=false`. The kernels are then compiled when they are first used.

The [backend overview](../README.md#example) has a program that shows whether the plugin is in use.

## Main files

| File | What it holds |
| --- | --- |
| [packages/quicksilver-core/backend/metal.zig](../../quicksilver-core/backend/metal.zig) | The backend. |
| [src/plugin.zig](src/plugin.zig) | Exports it as a plugin. |
| [quickpack.yaml](quickpack.yaml) | Describes the package for `qpk`. |

## Errors

| Error | What to do |
| --- | --- |
| `BuildApprovalRequired` | Run `qpk approve quickmetal`, then `qpk install`. |
| `PluginLoadFailed` | The library is damaged or was built for another computer. Build it again. |
| `PluginAbiMismatch` | The plugin and the program come from different versions of Quicksilver. Build both from one version. |

Do not add `github:quicksilver-ai/quicksilver//packages/backends/quickmetal`. This folder alone does not contain the files that the build needs.

## Test and dependents

| Command | GPU | What it checks |
| --- | --- | --- |
| `zig build metal-plugin-gpu-test -Dprecompile-metal=false` | Yes | Builds the plugin, loads it and runs work on the GPU through it. |
| `zig build metal-plugin-abi-guard -Dprecompile-metal=false` | No | Builds a tool. `zig-out/bin/metal-plugin-abi-guard <library>` tells whether a plugin fits this version of Quicksilver. |
| `scripts/ci/run-test scripts/test-qpk-metal.sh` | No | Installs the backend with `qpk`. Run `zig build qpk` first. Without the named Metal compiler, it skips the build. |

[quickserve](../../quickserve/README.md) projects use this plugin. It needs the Quicksilver runtime.
