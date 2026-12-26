# mlx_stock_metal

mlx_stock_metal holds unchanged source files from MLX 0.33.0, the machine learning framework from Apple. Most of them are GPU kernels in the Metal language.

## When to use it

You normally do not use this package yourself. The Quicksilver runtime has functions that are compatible with MLX. It compiles these kernels for them, so Quicksilver and MLX run the same GPU code.

Do not put your own kernels here, and do not edit a file. A check compares every file with its stored hash.

## Install with qpk

`qpk` cannot install this package yet. It stops with `InvalidAdapter` ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository, as the [example](#example) shows.

## Example

The Zig module gives you one thing: the text that MLX puts in front of a custom Metal kernel. The package has no `build.zig.zon`, so depend on the whole repository. The [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows how. The module name is `mlx_stock_metal`.

```zig
const std = @import("std");
const mlx_stock_metal = @import("mlx_stock_metal");

pub fn main() void {
    const source = mlx_stock_metal.UTILS_PREAMBLE_MSL;
    std.debug.print("{d} bytes, starts with: {s}\n", .{ source.len, std.mem.sliceTo(std.mem.trimStart(u8, source, "\n"), '\n') });
}
```

It prints:

```text
55112 bytes, starts with: // Copyright © 2025 Apple Inc.
```

## What is in it

| Folder | Content |
| --- | --- |
| [mlx/backend/metal/kernels](mlx/backend/metal/kernels) | The Metal kernels and their headers. |
| [jit](jit) | The text in front of a custom kernel. |
| [mlx/compile](mlx/compile) | C++ code that decides which operations MLX combines, and in which order a graph runs. Only a test uses it. |

Each of these source files has a neighbor with the ending `.sha256`, which holds its hash.

## Move to another MLX version

Run this in the repository root, with the full number of an MLX commit. It needs [`qpk`](../quickpack/README.md) and a network connection.

```sh
python3 scripts/update-mlx-kernels.py <commit>
```

The script replaces the kernels, `quickpack.yaml` and `quickpack.lock`. It also tells you what changed in the MLX code that chooses between the kernels. Read those parts of `packages/quickmlx/src/` again.

The script does not update `jit` and `mlx/compile`. Update those files and their hashes by hand.

## Test and dependents

Run `scripts/check-mlx-stock-metal.py` in the repository root. It reports a changed file, a file without a hash, and a hash without a file.

[quickmlx](../quickmlx/README.md), the build of the Quicksilver runtime and some [kernel groups](../groups) use this package. The MLX files have the MIT license. [NOTICE](NOTICE) has the full text.
