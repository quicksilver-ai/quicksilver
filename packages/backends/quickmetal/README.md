# quickmetal

quickmetal is the backend for Apple GPUs. It is the only backend that can run a model today.

The runtime of Quicksilver already contains it. This package builds the same code as a plugin, `libquickmetal.dylib`.

## When to use it

Use the plugin in a project that you manage with [`qpk`](../../quickpack/README.md), or to give a program another version of the backend without building it again.

If you build your own program with Quicksilver on a Mac, you do not need this package.

## Install with qpk

### Prerequisites

- Apple Silicon Mac running **macOS 27.2 or newer**
- **Zig 0.17.1**
- The pinned Metal compiler (check it from the Quicksilver repository root):

```sh
scripts/ci/fetch-pinned.sh --verify metal-toolchain
```

If the check fails, it prints the expected Metal toolchain version to install via Xcode. Without the pinned Metal compiler, skip `qpk` and [build the plugin yourself](#build-it-yourself) with `-Dprecompile-metal=false`.

### 1. Install `qpk`

Install [`qpk`](../../quickpack/README.md#install) with Homebrew or the signed installer script (or [build it from source](../../quickpack/README.md#build-from-source)):

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script (verifies SHA256SUMS.sig against the pinned key)
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

### 2. Add and build `backend:metal` in a project

Leave the repository root and create a project folder:

```sh
mkdir my-app && cd my-app
qpk init my-app
qpk add backend:metal
qpk install
```

`qpk add` downloads the source. `qpk install` displays the build command, asks for approval once on an interactive terminal, and builds `libquickmetal.dylib` into `.quickpack/backends/`. In headless CI, run `qpk approve quickmetal --endpoint metal` before `qpk install --allow-builds`.

A program started inside the project folder discovers `.quickpack/backends/` automatically. `qpk run` also exports `QUICKSILVER_BACKEND_PATH` for programs run from other folders.

### Which revision qpk installs

`backend:metal` uses the version of Quicksilver that your `qpk` was built from. If `qpk` was built outside a Git checkout, it uses the branch `main`. To choose another one, write `backend:metal@<commit>` with the full commit. `qpk` refuses a shortened one. `qpk` writes the choice into `quickpack.yaml`.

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
| [src/backend/metal.zig](../../../src/backend/metal.zig) | The backend. |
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
