# fsopen

fsopen is a Zig library that opens, reads and replaces files with strict rules about paths, symbolic links and size. Each call that takes a path must say where the path came from and how many bytes it may read.

## When to use it

Use it when your program reads paths that someone else controls, such as a path inside a downloaded package. It stops a path from leaving its folder, and it refuses a file that is larger than you allow.

It works on macOS and Linux. For a program that only reads its own files, the Zig standard library is enough.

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
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/fsopen
```

Then use the installed folder in your `build.zig.zon`:

```zig
.fsopen = .{ .path = ".quickpack/libs/fsopen" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.fsopen = .{ .path = "../quicksilver/packages/fsopen" },

// build.zig
const fsopen = b.dependency("fsopen", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("fsopen", fsopen.module("fsopen"));
```

```zig
const std = @import("std");
const fsopen = @import("fsopen");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;

    // `.project` allows only relative paths without `..`, and refuses every symlink.
    const policy: fsopen.Policy = .{ .source = .project, .max_bytes = 16 };

    try fsopen.replaceFile(gpa, fsopen.CWD, "zig-out/fsopen-demo.txt", "hello\n", policy);
    const text = try fsopen.readAlloc(gpa, fsopen.CWD, "zig-out/fsopen-demo.txt", policy);
    defer gpa.free(text);
    std.debug.print("read: {s}", .{text});

    if (fsopen.readAlloc(gpa, fsopen.CWD, "../secret.txt", policy)) |bytes| {
        gpa.free(bytes);
    } else |err| std.debug.print("../secret.txt: {s}\n", .{@errorName(err)});

    if (fsopen.readAlloc(gpa, fsopen.CWD, "build.zig", policy)) |bytes| {
        gpa.free(bytes);
    } else |err| std.debug.print("build.zig: {s}\n", .{@errorName(err)});
}
```

It prints:

```text
read: hello
../secret.txt: PathEscape
build.zig: TooLarge
```

## Path sources

`Policy.source` has no default. Choose the value that says where the path came from.

| Source | Path came from | Rule |
| --- | --- | --- |
| `.typed`, `.home_config` | The user typed it, or it is the user's own configuration. | Any path. Symbolic links are followed. `replaceFile` refuses a link that points to another link. |
| `.project`, `.field`, `.walk` | A project file, a value inside a file, or a folder listing. | Relative, no `..`. Any symbolic link on the path is refused. |
| `.entry` | One name inside a folder that the user chose. | No `/`, no `\` and no `..` anywhere in the name. The file itself may be a symbolic link. |
| `.output` | The user named an output file. | Any folder, but the file itself may not be a symbolic link. |

## Main functions

[src/fsopen.zig](src/fsopen.zig) has the full list.

| Name | What it does |
| --- | --- |
| `readAlloc`, `readOptional` | Read a whole file. The second returns null when the file does not exist. |
| `openFile`, `openDir`, `iterate` | Open a file or a folder, or list a folder. |
| `replaceFile` | Writes a temporary file, saves it to disk, and renames it over the target. A reader sees the old file or the new one, never half of it. |
| `mapReadOnly` | Maps a file into memory for reading. |
| `sha256Stream`, `sha256Bytes` | Hash a file or bytes. |
| `cloneOrCopyTreeAt`, `removeTreeAt` | Copy or delete a folder tree. |
| `openAndLockAt` | Opens a lock file and locks it. |

## Load a shared library

The package has a second module, `plugin_boundary` ([src/plugin_boundary.zig](src/plugin_boundary.zig)). It loads a shared library and checks what the library hands over. For example, `acceptCode` checks that a pointer leads to code inside that library. `copyIn` copies a struct only after it has checked the size.

This finds mistakes, such as a library built for another version. It does not stop harmful code: a library can run code as soon as it is loaded.

## Errors

| Error | Cause |
| --- | --- |
| `PathEscape` | The path is empty, or it breaks the rule of its source, for example with `..` or a leading `/`. |
| `IsSymlink` | The path contains a symbolic link that the source does not allow. |
| `NotRegular`, `NotDir` | The path is not a normal file, or not a folder. Pipes and devices are refused. `mapReadOnly` also refuses an empty file with `NotRegular`. |
| `TooLarge` | The file has more than `max_bytes` bytes. It is never cut short. |
| `Changed` | Another process replaced the file while it was being opened. |

## Test and dependents

Run `zig build fsopen-test -Dprecompile-metal=false` in the repository root.

fsopen needs no other package. [quickpack](../quickpack/README.md), [quickserve](../quickserve/README.md), [quickdevice](../quickdevice/README.md), [quickformats](../quickformats/README.md), [quickquant](../quickquant/README.md), [quickengine](../quickengine/README.md), [quickstream](../quickstream/README.md), [quicktok](../quicktok/README.md) and the Quicksilver runtime use it.
