# quickstream

quickstream helps a program send generated text to a user piece by piece. It also helps to load model weights in time when they do not all fit in memory.

## When to use it

Use the text part when you stream model output. A model can split one character, or a stop word, across two tokens. quickstream holds such a piece back until it is complete.

Use the weight part when you map a weight file into memory and want to tell the system which layers come next. It only plans and gives hints. It does not open files, and it does not move data to the GPU.

It has no C interface.

## Install with qpk

First install [`qpk`](../quickpack/README.md#install) with Homebrew or the signed installer script:

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

This package needs [fsopen](../fsopen/README.md). Add it first. Run this in a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/fsopen
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickstream
```

Then use the installed folder in your `build.zig.zon`:

```zig
.quickstream = .{ .path = ".quickpack/libs/quickstream" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md#use-a-package-from-your-project) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.quickstream = .{ .path = "../quicksilver/packages/quickstream" },

// build.zig
const quickstream = b.dependency("quickstream", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("quickstream", quickstream.module("quickstream"));
```

```zig
const std = @import("std");
const quickstream = @import("quickstream");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var utf8 = quickstream.Utf8StreamBuffer.init(gpa);
    defer utf8.deinit();
    var stop = try quickstream.StopSequenceMatcher.init(gpa, &.{"<|end|>"});
    defer stop.deinit();

    // The model splits one character and the stop sequence across tokens.
    const pieces = [_][]const u8{ "caf\xC3", "\xA9 is", " open<|e", "nd|> never shown" };
    for (pieces) |piece| {
        const text = try utf8.push(piece);
        defer gpa.free(text);
        var result = try stop.checkAndHold(text);
        defer result.deinit();
        std.debug.print("send \"{s}\"\n", .{result.emit});
        if (result.matched_stop) |sequence| {
            std.debug.print("stopped at {s}\n", .{sequence});
            break;
        }
    }
}
```

It prints:

```text
send "caf"
send "é is"
send " open"
send ""
stopped at <|end|>
```

When the model ends without a stop sequence, some text may still be held back. Call `utf8.flushRemainder()`, pass its text to `stop.checkAndHold`, and then call `stop.flush()`. An incomplete character becomes `�`.

## Main types

| Name | What it does |
| --- | --- |
| [`Utf8StreamBuffer`](src/token_stream.zig) | Holds back an incomplete character. |
| [`StopSequenceMatcher`](src/token_stream.zig) | Holds back text that may become a stop sequence, and reports the match. |
| [`SpscTokenRing(capacity)`](src/token_stream.zig) | Passes tokens from one thread to one other thread without a lock. |
| [`formatSseDelta`](src/token_stream.zig) | Writes one piece of text as an OpenAI streaming event. |
| [`LayerPrefetchPlan`](src/weight_stream.zig) | Knows where each layer is in a mapped file, and tells the system to load or drop it. |
| [`WindowStreamer`](src/weight_stream.zig) | Decides which layers to load and drop as the model moves through them. |
| [`HotSlabCache`](src/weight_stream.zig) | Tracks which blocks to keep inside a byte limit. The blocks used most recently stay. |
| [`TransferRing`](src/transfer_ring.zig) | A fixed set of buffers for copies to the GPU, with the state of each one. |

## Limits

- `SpscTokenRing` works with exactly one writer and one reader. `tryPush` returns false when it is full. The capacity must be a power of two, or the program does not compile.
- After a stop sequence matched, `StopSequenceMatcher` returns no more text until you call `reset`.
- `TransferRing` does not copy anything. You start the copy and report when it is complete.

## Test and dependents

Run `zig build test` in `packages/quickstream`. The build in the repository root has no command for this package alone.

quickstream needs [fsopen](../fsopen/README.md). [quickserve](../quickserve/README.md) uses the text part. Nothing in this repository uses the weight part or `TransferRing` yet.
