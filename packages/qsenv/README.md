# qsenv

qsenv reads the environment variables of the Quicksilver programs. It holds a table with the name, the allowed values and the default of each variable. When a value is wrong, it returns an error that names the variable, the value and what it expected.

## When to use it

Use it when you change a Quicksilver program and need a variable. Also use it when your own Zig program must read the same variables.

Do not use it for the variables of your own program. The table is fixed when qsenv is compiled, and a caller cannot add a row. To look up what a variable does, read [docs/ENVIRONMENT.md](../../docs/ENVIRONMENT.md), which is generated from the table.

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
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsenv
```

Then use the installed folder in your `build.zig.zon`:

```zig
.qsenv = .{ .path = ".quickpack/libs/qsenv" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.qsenv = .{ .path = "../quicksilver/packages/qsenv" },

// build.zig
const qsenv = b.dependency("qsenv", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("qsenv", qsenv.module("qsenv"));
```

```zig
const std = @import("std");
const qsenv = @import("qsenv");

pub fn main() void {
    var diag: qsenv.ParseDiagnostic = .{};
    const env = qsenv.Config.initForImageFromEnv(.qsrv, &diag) catch {
        std.debug.print("{s}='{s}' is not valid, expected {s}\n", .{ diag.var_name, diag.raw_value, diag.expected });
        return;
    };
    std.debug.print("memory budget: {d} MiB\n", .{env.get(.qsrv_memory_budget_mb)});
}
```

With `QSRV_MEMORY_BUDGET_MB=lots` it prints:

```text
QSRV_MEMORY_BUDGET_MB='lots' is not valid, expected decimal integer in 0..=4294967295
```

## Main types

All of them are in [src/qsenv.zig](src/qsenv.zig).

| Name | What it does |
| --- | --- |
| `TABLE` | One row per variable: name, kind, limits, default, and the programs that read it. |
| `Config` | The variables of one program, read once. `get(.name)` returns the value with its own type. For a variable of another program, it returns the default, even if the variable is set. |
| `Config.initForImageFromEnv` | Reads only the variables of one program, such as `.qpk` or `.qsrv`. |
| `Config.withOverride` | Returns a copy with one value changed, for tests. |
| `ParseDiagnostic` | The variable, its value and the expected form after a refusal. |

## Rules for values

- An empty value counts as not set.
- A switch accepts only `0` or `1`.
- A number accepts only digits, and must be inside the limits of its row.
- A path or a text accepts any value.
- A wrong switch, number or math order gives `InvalidEnvValue`. qsenv does not fall back to the default.

## Add a variable

1. Add an entry to `VarId` and a row to `TABLE`.
2. Add the field to `Config`, `parseRowInto`, `get` and `withOverride`. The compiler reports a switch that you missed.
3. Run `zig build update-env-docs` to write the variable to `docs/ENVIRONMENT.md`.

## Test and dependents

Run `zig build qsenv-test -Dprecompile-metal=false` in the repository root.

qsenv needs no other package. [quickpack](../quickpack/README.md), [quickserve](../quickserve/README.md), [quickdevice](../quickdevice/README.md) and the Quicksilver runtime use it.
