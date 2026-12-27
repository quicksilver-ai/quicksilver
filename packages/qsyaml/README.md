# qsyaml

qsyaml is a YAML parser for Zig that accepts a small, strict part of YAML and refuses the rest. When it refuses something, it reports the line, the column, the reason and, if known, the key.

## When to use it

Use it for configuration files that people edit by hand. It never guesses a type. If a file says `debug: yes`, you get an error when you read `debug`, both as a boolean and as a string.

Do not use it for arbitrary YAML files. It refuses anchors, aliases, tags, merge keys and files with more than one document. It has no C interface. Programs in other languages can use the [`qsyaml-to-json`](#convert-yaml-to-json) command.

## Install with qpk

First install [`qpk`](../quickpack/README.md#install) with Homebrew or the signed installer script:

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

This package needs [qsgate](../qsgate/README.md). Add it first. Run this in a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsgate
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsyaml
```

Then use the installed folder in your `build.zig.zon`:

```zig
.qsyaml = .{ .path = ".quickpack/libs/qsyaml" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.qsyaml = .{ .path = "../quicksilver/packages/qsyaml" },

// build.zig
const qsyaml = b.dependency("qsyaml", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("qsyaml", qsyaml.module("qsyaml"));
```

```zig
// main.zig
const std = @import("std");
const qsyaml = @import("qsyaml");

const config =
    \\name: demo
    \\port: 8080
    \\debug: yes
    \\
;

pub fn main(init: std.process.Init) !void {
    var diag: qsyaml.Diagnostic = .{};
    var doc = qsyaml.parseWithDiag(init.gpa, config, .{}, &diag) catch |err| {
        std.debug.print("line {d}, column {d}: {s} ({s})\n", .{ diag.line, diag.col, diag.detail, @errorName(err) });
        return;
    };
    defer doc.deinit();

    const root = try doc.asMap(&diag);
    try root.expectOnly(&.{ "name", "port", "debug" }, &diag);
    std.debug.print("name={s} port={d}\n", .{
        try root.getString("name", &diag),
        try root.getInt(u16, "port", &diag),
    });

    // `yes` is not a boolean here. The diagnostic says where and why.
    const debug = root.getBool("debug", &diag) catch |err| {
        std.debug.print("line {d}, column {d}, key {s}: {s} ({s})\n", .{
            diag.line, diag.col, diag.keyName() orelse "-", diag.detail, @errorName(err),
        });
        return;
    };
    std.debug.print("debug={}\n", .{debug});
}
```

It prints:

```text
name=demo port=8080
line 3, column 8, key debug: expected plain boolean true or false (TypeMismatch)
```

## Main types and functions

All of them are in [src/qsyaml.zig](src/qsyaml.zig).

| Name | What it does |
| --- | --- |
| `parse`, `parseWithDiag` | Parse bytes into a `Document`. The second form also fills a `Diagnostic`. |
| `Document` | Owns the parsed tree. Strings you read from it are valid until `deinit`. |
| `Map` | Holds the keys of one mapping. `expectOnly` refuses any key that is not in your list. |
| `getString`, `getInt`, `getBool`, `getMap`, `getList` | Read a key that must exist and must not be null. |
| `getOptional…`, `getNullable…` | The same, for a key that may be absent, or that may be null. |
| `Diagnostic` | Line, column, key and reason of the last refusal. |
| `writeScalar`, `writeQuotedString` | Write one string so that `parse` reads the same string back. They refuse most control characters and invalid UTF-8 with `UnrepresentableScalar`. |

The package reads bytes, not files. Your program opens the file.

## Errors and limits

| Error | Cause | What to do |
| --- | --- | --- |
| `TypeMismatch` on a string | An unquoted value that YAML reads as another type, such as `1.5`, `yes` or `2026-01-01`. | Put the value in quotes. |
| `TypeMismatch` on an integer | A sign, a leading zero, an underscore or quotes. `getInt` reads only plain digits. | Write `8080`, not `+8080` or `"8080"`. |
| `TypeMismatch` on a boolean | Any value other than plain `true` or `false`. | Write `true` or `false` without quotes. |
| `IntegerOverflow` | The number does not fit the type. | Use a larger type or a smaller number. |
| `MissingKey` | A required key is absent. | Add the key, or read it with `getOptional…`. |
| `UnexpectedNull` | The key has no value. | Add a value, or read it with `getNullable…`. |
| `TabForbidden` | A tab outside a quoted string. | Indent with spaces. |
| `DuplicateKey`, `UnknownKey` | A key appears twice, or `expectOnly` does not know it. | Remove or rename the key. |
| `MaxBytesExceeded`, `MaxDepthExceeded` | More than 4 MiB of input, or more than 32 nested levels. | Pass higher limits as the third argument, for example `.{ .max_bytes = 8 * 1024 * 1024 }`. |

[docs/YAML-SUBSET.md](../../docs/YAML-SUBSET.md) lists every construct that the parser accepts and refuses.

## Convert YAML to JSON

`zig build qsyaml-to-json` in the repository root builds a command. It reads one YAML document from standard input and writes JSON with the same type rules.

```sh
$ printf 'name: demo\nport: 8080\n' | zig-out/bin/qsyaml-to-json
{"name":"demo","port":8080}
```

## Test and dependents

Run `zig build qsyaml-test -Dprecompile-metal=false` in the repository root. `zig build qsyaml-oracle` also compares the parser with Ruby's YAML library on generated input, and needs Ruby.

[quickpack](../quickpack/README.md), [quickdevice](../quickdevice/README.md) and [quickserve](../quickserve/README.md) read their configuration files with it. It needs one other package, [qsgate](../qsgate/README.md).
