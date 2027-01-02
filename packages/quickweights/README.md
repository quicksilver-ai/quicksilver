# quickweights

quickweights gives the axes of a weight tensor names, so that the Zig compiler finds a tensor with the wrong axis order. It also describes in one place how each weight changes between the file and the GPU, and it opens Safetensors files.

## When to use it

Use it when you write a model for the Quicksilver runtime. Two tensors can have the same shape but a different meaning, for example `[in, out]` and `[out, in]` with 128 by 128 numbers. Without names, a mistake there gives wrong text and no error.

It is only for models that use Quicksilver tensors. It has no C interface.

`SafetensorsFile` opens one Safetensors file, and `ShardedSafetensors` opens a model directory with several. Both map the files into memory, so the GPU reads the weights without a copy. `AlignedWeightArena` holds copies of weights that do not start at a multiple of 128 bytes in the file.

A Safetensors file whose tensor byte ranges overlap, have gaps, start after byte 0, or leave trailing bytes still loads, matching stock MLX. Every tensor byte range is still bounds-checked against the file length.

## Install with qpk

Add `quickweights` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Example: convert a weight

The package has two modules: `quickweights`, and `quicksilver` for the types of the runtime. Take both from this package. A `quicksilver` from elsewhere can be a second copy of the runtime, and then the types do not fit.

On a Mac, the build also compiles all Metal kernels, because it takes the runtime together with them. Set the option `precompile-metal` to false if you do not want that: your program then compiles a kernel when it first uses it.

```zig
const std = @import("std");
const quickweights = @import("quickweights");

// The file stores [out, in]. The kernel needs [in, out]. Say so once.
const projection: quickweights.WeightSpec = .{
    .key_suffix = "proj.weight",
    .disk_axes = &.{ .out, .in },
    .target = .{ .axes = &.{ .in, .out }, .dtype = .float32 },
};

pub fn main() !void {
    const on_disk = [_]f32{ 1, 2, 3, 4, 5, 6 }; // 2 rows of 3
    var in_memory: [6]f32 = undefined;
    const shape = try quickweights.materializeHostF32(projection, .{ 2, 3 }, &on_disk, &in_memory);
    std.debug.print("shape {any}, values {any}\n", .{ shape, in_memory });
}
```

It prints:

```text
shape { 3, 2 }, values { 1, 4, 2, 5, 3, 6 }
```

`materializeHostF32` reads and writes `f32` and ignores `.dtype`. To write another number type, use `materializeFromSafetensorsBytes`.

## Example: catch a wrong axis order

This program does not compile, because `project` needs `[in, out]` and gets `[out, in]`:

```zig
const quickweights = @import("quickweights");

const InOut = quickweights.TypedTensor(.{ .axes = &.{ .in, .out }, .dtype = .bfloat16 });
const OutIn = quickweights.TypedTensor(.{ .axes = &.{ .out, .in }, .dtype = .bfloat16 });

fn project(weight: InOut) void {
    _ = weight;
}

fn run(weight: OutIn) void {
    project(weight);
}

pub fn main() void {
    _ = &run;
}
```

The compiler reports the line, here with shortened type names:

```text
main.zig:11:13: error: expected type 'root.TypedTensor(…)', found 'root.TypedTensor(…)'
    project(weight);
            ^~~~~~
```

The two type names can look the same, because the compiler leaves out the axes. Compare the two definitions.

`TypedTensor(…).wrap` makes such a tensor from a plain one. It checks the number type, the number of axes and, if you pass them, the dimensions. It cannot know whether the names that you gave are right.

## Main types and functions

All of them are in [src/root.zig](src/root.zig).

| Name | What it does |
| --- | --- |
| `Axis` | The names of the axes, for example `.in`, `.out` or `.vocab`. |
| `TypedTensor(layout)` | A Quicksilver tensor with named axes. Each layout is its own type. It is as large as the plain tensor. |
| `WeightSpec` | Describes one weight: the axes in the file, and the axes and number type in memory. It can also add 1 and then multiply by a factor. |
| `validateSafetensorsHeader` | Checks the shape and type of a tensor in the file before you read it. |
| `materializeFromSafetensorsBytes` | Reads the bytes from the file and writes them in the described form. |
| `materializeHostF32` | The same for numbers that are `f32` before and after. |
| `BufferPlan(max)` | One list of GPU buffers for both the size and the allocation. `exactBytes` gives the memory that they use in an arena. |

## Errors and limits

| Error | Cause | What to do |
| --- | --- | --- |
| Compile error `unsupported axis permutation` | The spec needs a change that is not supported. | Swap only the two axes of a matrix, or the last two of three axes. |
| `RankMismatch` | The tensor has another number of axes. | Correct `disk_axes` in the `WeightSpec`, or `.axes` in the `TypedTensor`. |
| `ShapeMismatch` | The dimensions differ from the ones you expected, or the input or output has the wrong length. | Check the configuration of the model and the two buffers. |
| `InvalidShape` | A dimension is 0 or negative, or the size is too large. | Check the dimensions that you pass and the file. |
| `DTypeMismatch` | The number type differs from the layout. | Correct `.dtype`. |
| `UnsupportedWeightDType` | The number type cannot be converted. | Use F32, F16 or BF16. Only these convert into each other. |
| `ByteLengthMismatch` | The number of bytes does not fit the shape and the type. | Check the file and the size of the output buffer. |
| `BufferPlanOverflow` | The plan has more buffers than `max`, or the list for `allocAll` is too short. | Raise `max`, or pass a longer list. |

`validateSafetensorsHeader` compares the dimensions only if you pass the expected ones. If you pass `null`, it accepts any positive size.

## Test and dependents

Run `zig build quickweights-test -Dprecompile-metal=false` in the repository root. It also checks that wrong layouts do not compile. `zig build test -Dprecompile-metal=false` in this folder runs only the tests in `src`.

quickweights needs the Quicksilver runtime in `packages/quicksilver-core`, [quickgroup-catalog](../quickgroup-catalog/README.md), [quickformats](../quickformats/README.md), [fsopen](../fsopen/README.md) and [qsyaml](../qsyaml/README.md). [quickquant](../quickquant/README.md) uses it.
