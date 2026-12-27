# quickterm

quickterm prints numbered menus in a terminal and reads the user's choice. It also formats the one-line startup message of the Quicksilver command-line tools.

## When to use it

Use it when a command must ask the user to pick one item, and must still work in a script that has no terminal.

It is not a full terminal library. It has no colors, no cursor control and no progress bars.

## Install with qpk

First install [`qpk`](../quickpack/README.md#install) with Homebrew or the signed installer script:

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

Run this in a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickterm
```

Then use the installed folder in your `build.zig.zon`:

```zig
.quickterm = .{ .path = ".quickpack/libs/quickterm" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.quickterm = .{ .path = "../quicksilver/packages/quickterm" },

// build.zig
const quickterm = b.dependency("quickterm", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("quickterm", quickterm.module("quickterm"));
```

```zig
const std = @import("std");
const quickterm = @import("quickterm");

pub fn main(init: std.process.Init) !void {
    var in_buf: [256]u8 = undefined;
    var out_buf: [1024]u8 = undefined;
    var in = std.Io.File.stdin().reader(init.io, &in_buf);
    var out = std.Io.File.stderr().writerStreaming(init.io, &out_buf);

    const sections = [_]quickterm.ChoiceSection{.{
        .heading = "Sizes",
        .items = &.{
            .{ .label = "small", .detail = "4 GB" },
            .{ .label = "large", .selectable = false, .unavailable_reason = "needs 64 GB" },
        },
    }};
    try quickterm.renderChoices(&out.interface, "Pick a model", &sections, 0);

    // Without a terminal, this returns the default and reads nothing.
    const picked = try quickterm.readChoice(&in.interface, &out.interface, "Pick a model", &sections, 0, false);
    try out.interface.print("picked {s}\n", .{sections[picked.section_index].items[picked.item_index].label});
    try out.interface.flush();
}
```

It prints:

```text
Pick a model
  Sizes:
    [1] small (default) - 4 GB
    [-] large [unavailable: needs 64 GB]
picked small
```

In a real program, pass `quickterm.stdinIsTty()` as the last argument and remove the `renderChoices` call. On a terminal, `readChoice` prints the menu itself, asks, and asks again after a wrong answer.

## Main functions

All of them are in [src/root.zig](src/root.zig).

| Name | What it does |
| --- | --- |
| `readChoice` | Asks for one item. Enter picks the default. |
| `readChoiceOptional` | The same, but the default may be absent. The user must then type a number. |
| `renderChoices`, `renderChoicesOptional` | Print the menu only. |
| `stdinIsTty`, `isTty` | Tell whether a terminal is attached. |
| `formatStatusLine` | Writes the startup line of `qpk` and `qsrv`: device, backend and recipes. |

## Errors

| Error | Cause |
| --- | --- |
| `NoSelectableChoices` | Every item is marked as not selectable, or the list is empty. |
| `InvalidDefault` | The default does not exist or cannot be selected. Without a terminal, it also means that no default was given. |
| `EndOfStream` | The input ended before the user answered. |

On Windows, `isTty` always returns false.

## Test and dependents

Run `zig build quickterm-test -Dprecompile-metal=false` in the repository root.

quickterm needs no other package. [quickpack](../quickpack/README.md) and [quickserve](../quickserve/README.md) use it.
