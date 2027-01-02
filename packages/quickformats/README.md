# quickformats

quickformats is a Zig library for the files and number formats of language model weights. It reads GGUF files and the header of Safetensors files. It finds out how each tensor is stored. It converts rows of numbers between formats on the CPU.

These words appear below. A *tensor* is an array of numbers. *Quantizing* stores each number with fewer bits. A *block* is the smallest group of numbers that a format encodes together. *GGUF* and *Safetensors* are two file types for weights. *BF16* is a 16-bit number type. *GPTQ*, *AWQ*, *bitsandbytes* and *HINT* are ways to quantize a model.

## When to use it

Use it when your program must look inside a weight file, or must decode or encode weights without a GPU.

If you want to convert a whole model, use [quickquant](../quickquant/README.md). quickformats does not download files and does not write Safetensors files. It has no C interface.

## Install with qpk

Add `quickformats` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Example

Add quickformats to your build as the [package overview](../README.md#use-a-package-from-your-project) shows. The module name is `quickformats`.

```zig
const std = @import("std");
const quickformats = @import("quickformats");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;

    // Encode one row of 256 numbers in the GGUF format Q4_K.
    var row: [256]f32 = undefined;
    for (&row, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)));
    var encoded: [1024]u8 = undefined;
    const size = try quickformats.quantizeRow(.gguf_q4_k, &row, &encoded);
    std.debug.print("{d} bytes became {d}\n", .{ @sizeOf(@TypeOf(row)), size });

    // Put it into a GGUF file, then read the file back.
    var writer = quickformats.GgufWriter.init(gpa);
    defer writer.deinit();
    try writer.addMetadataString("general.name", "tiny");
    try writer.addTensor(.{ .name = "weight", .dims = &.{ 256, 1 }, .ggml_type = .q4_k, .data = encoded[0..size] });
    const bytes = try writer.toBytes(gpa);
    defer gpa.free(bytes);

    var file = try quickformats.GgufFile.parseBuffer(gpa, bytes);
    defer file.deinit();
    var decoded: [256]f32 = undefined;
    try quickformats.dequantizeRow(.gguf_q4_k, file.tensorBytes("weight").?, &decoded);
    std.debug.print("{s}: {d:.3} is now {d:.3}\n", .{ file.getMetadataString("general.name").?, row[1], decoded[1] });
}
```

It prints:

```text
1024 bytes became 144
tiny: 0.841 is now 0.866
```

To read a file from disk, use `GgufFile.open(gpa, path)`. It maps the file into memory and does not copy the weights.

## Main types and functions

| Name | What it does |
| --- | --- |
| [`QuantFormat`](src/registry.zig) | The list of formats, with block size and bits per number. `fromString` finds one by name. |
| [`quantizeRow`, `dequantizeRow`](src/codecs/row_codec.zig) | Encode and decode one row in any format of the list. |
| [`serializedBytes`](src/codecs/row_codec.zig) | Tells how many bytes a row needs. |
| [`GgufFile`, `GgufWriter`](src/containers/gguf.zig) | Read GGUF version 2 and 3, and write version 3. |
| [`parseHeader`](src/containers/safetensors_meta.zig) | Reads the names, types, shapes and positions of the tensors in a Safetensors file. |
| [`config_json`](src/containers/config_json.zig) | Reads how a model was quantized from its `config.json`. |
| [`tiktoken`](src/containers/tiktoken.zig) | Turns a `tiktoken.model` and its `tokenizer_config.json` into the text of a `tokenizer.json`. |
| [`tokenizer_json`](src/containers/tokenizer_json.zig) | Gives the text of each token of a `tokenizer.json` with the decoder ByteLevel. It does not encode text; [quicktok](../quicktok/README.md) does. |
| [`detectGguf`, `detectSafetensors`](src/detect.zig) | Find the format of every tensor in a model. |
| [`WeightPlan`](src/decode_cpu.zig) | Decodes the rows of one weight matrix to BF16 or INT8. |
| [`fwht256`](src/transforms/hadamard.zig) | The Hadamard transform, which the HINT formats need. |

## Errors and limits

- `quantizeRow` and `dequantizeRow` return `InvalidShape` if the row length is not a multiple of the block size. They return `BufferTooSmall` if the output does not fit. Call `serializedBytes` first.
- `detectSafetensors` needs the parsed `config.json` of the model. With it, the function refuses models that were quantized with GPTQ, AWQ, bitsandbytes or HINT.
- The detect functions return their refusals as `diagnostics` with a reason. Check `isOk()` before you use the result.
- The list has AWQ and HINT formats, but their row functions use the layout of this library. They do not read the files of an AWQ model.
- All conversion runs on the CPU. The kernels in [quickgroup-formats](../quickgroup-formats) decode some formats on the GPU.

## Test and dependents

Run `zig build quickformats-test quickformats-containers-test -Dprecompile-metal=false` in the repository root.

quickformats needs [fsopen](../fsopen/README.md), [qsyaml](../qsyaml/README.md) and, for its tests, [qsgate](../qsgate/README.md). [quickquant](../quickquant/README.md), [quickweights](../quickweights/README.md), [quicktok](../quicktok/README.md), the kernel groups `fusion` and `formats`, and the Quicksilver runtime use it.
