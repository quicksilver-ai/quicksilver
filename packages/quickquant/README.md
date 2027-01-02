# quickquant

quickquant makes the weights of a language model smaller by storing each number with fewer bits. This is called quantizing. It also measures how much precision that costs. You can use it as the command `qquant` or as a Zig library.

## When to use it

Use it to compare formats, to estimate the size of a converted model, or to write weights in a chosen format.

Read the limits first if you want a file that another program loads:

- A GGUF file from `qquant` contains the weights but no tokenizer and no model settings.
- In a Safetensors file from `qquant`, a quantized matrix is stored as raw bytes. Only a program that knows the format can read it. With `--plan`, the file names the plan, but not the format of each matrix.

## Install with qpk

Add `quickquant` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Use it from Zig

The module name is `quickquant`. Set the option `precompile-metal` to false: quickquant runs on the CPU and does not need the Metal kernels.

```zig
const std = @import("std");
const quickquant = @import("quickquant");

pub fn main(init: std.process.Init) !void {
    var row: [256]f32 = undefined;
    for (&row, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)));

    // How much does each format lose on this row?
    for ([_]quickquant.QuantFormat{ .gguf_q8_0, .gguf_q4_k, .gguf_q2_k }) |format| {
        var encoded: [1024]u8 = undefined;
        var decoded: [256]f32 = undefined;
        const size = try quickquant.quantizeRow(format, &row, &encoded);
        try quickquant.dequantizeRow(format, encoded[0..size], &decoded);
        const loss = quickquant.computeErrorMetrics(&row, &decoded);
        std.debug.print("{s}: {d} bytes, signal to noise {d:.1} dB\n", .{ format.name(), size, loss.snr_db });
    }

    // Write a tiny model file for the command line examples.
    const matrix = try init.gpa.alloc(f32, 256 * 256);
    defer init.gpa.free(matrix);
    for (matrix, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)));
    var writer = quickquant.SafetensorsWriter.init(init.gpa);
    defer writer.deinit();
    try writer.addTensor("layer.weight", "F32", &.{ 256, 256 }, std.mem.sliceAsBytes(matrix));
    try writer.writeToFile(init.gpa, init.io, "tiny.safetensors");
}
```

It prints:

```text
gguf_q8_0: 272 bytes, signal to noise 49.9 dB
gguf_q4_k: 144 bytes, signal to noise 26.1 dB
gguf_q2_k: 84 bytes, signal to noise 12.3 dB
```

A higher signal-to-noise ratio (SNR) means a smaller error. The row had 1,024 bytes before.

## Use the command

Build it in the repository root:

```sh
zig build qquant -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

Then go to the folder where the Zig example wrote `tiny.safetensors`:

```sh
$ qquant convert tiny.safetensors tiny-q4.gguf --format gguf_q4_k
qquant convert (GGUF gguf_q4_k): 1 quantized, 0 copied, 262144 -> 36864 bytes, avg SNR=26.07 dB
```

| Command | What it does |
| --- | --- |
| `qquant formats` | Lists all formats with their size in bits per number. |
| `qquant plans` | Lists the built-in plans. A plan gives different formats to different parts of a model. |
| `qquant inspect <file>` | Shows the number of tensors and the size of a Safetensors file, and estimates its size in common formats. For a GGUF file, it shows the counts only. |
| `qquant plan <file> [--plan <name>]` | Prints the planned format of each tensor as JSON. Without `--plan`, it uses `hint4l-rp`. The text goes to standard error, so save it with `2> plan.json`. |
| `qquant convert <in> <out>` | Converts a Safetensors file. See the options below. |
| `qquant eval-kld [--method yaqa\|llamacpp] --ctx <N> --ids <ids.u32> [--text <file>] <ref.dump> <arm.dump>` | Scores two `MSLGT001` prompt-logits dumps against window token IDs (`yaqa` default, or `llamacpp` uint16 16-nat floor) and prints the standard KLD/PPL statistics block to stdout. |

Options of `convert`. Use `--format` or `--plan`, not both:

| Output | `--format` | `--plan` | Without an option |
| --- | --- | --- | --- |
| `.gguf` | `fp32`, `fp16`, `bf16` or a `gguf_…` format | Not possible | `gguf_q4_k` |
| `.safetensors` | Any format except HINT | Any plan without HINT formats | `bf16` |

`convert` does not write the HINT formats `hint8_h256`, `hint4l_g16_h256` and `hint4m_g32_h256` yet. It also refuses the plans `hint4l-rp` and `hint8-uniform`, which use them.

## Main functions

| Name | What it does |
| --- | --- |
| [`computeErrorMetrics`](src/metrics.zig) | Compares two weight rows (RMSE, max abs, SNR, cosine). |
| [`evalKldFiles`](src/kld.zig) / [`evalKldSlices`](src/kld.zig) | Scores two `MSLGT001` prompt-logits dumps (`yaqa` and `llamacpp`). |
| [`quantizeMatrixGptq`](src/gptq.zig) | Quantizes one matrix with GPTQ, a method that uses sample inputs to lower the error. |
| [`searchAwqScales`](src/awq.zig) | Finds scales for AWQ, another method that uses sample inputs. |
| [`ActivationStats`](src/calibrate.zig) / [`HessianAccumulator`](src/calibrate.zig) | Collect the statistics that GPTQ and AWQ need. |
| [`allocateBitBudget`](src/bit_alloc.zig) | Divides a size limit over the layers of a model. |
| [`SafetensorsWriter`](src/safetensors_writer.zig) | Writes a Safetensors file. |

The formats themselves come from [quickformats](../quickformats/README.md).

## Errors and limits

- `convert` does not run GPTQ or AWQ, even if the plan names them. Those methods are available only from Zig.
- Most formats encode a block of numbers at a time, for example 256. `convert` quantizes only matrices whose row length is a multiple of the block size. It leaves other tensors as they are, or stores them as BF16 if you use a plan.
- `UnsupportedDType`: a tensor has a number type that `convert` cannot use. For GGUF output, every tensor must be F32, F16 or BF16.
- `InvalidDType`: GGUF does not know the format. Choose one from the table above.
- `convert` reads one file, not a model that is split over several files. It builds the result in memory before it writes the file.
- For block formats, the reported SNR comes from the first row of each matrix. Use it to compare formats, not as a quality test of the model.

## Test and dependents

Run `zig build quickquant-test -Dprecompile-metal=false` in the repository root. `zig build test` in this folder runs the tests in `src`, without the test of the command.

quickquant needs the Quicksilver runtime in `packages/quicksilver-core`, [quickgroup-catalog](../quickgroup-catalog/README.md), [quickformats](../quickformats/README.md), [quickweights](../quickweights/README.md) and [fsopen](../fsopen/README.md). No other package needs it.
