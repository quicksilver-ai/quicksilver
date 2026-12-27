# qsgate

qsgate is a Zig test helper that finds memory bugs on error paths. It runs your function once for each allocation it makes, lets that one allocation fail, and checks that nothing leaks.

## When to use it

Use it in the tests of any function that allocates memory and can fail. Normal tests rarely run the code after a failed allocation, so leaks and double frees stay hidden there.

Do not use it outside tests: it needs `std.testing.allocator`. It does not simulate failures of files or networks.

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
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsgate
```

Then use the installed folder in your `build.zig.zon`:

```zig
.qsgate = .{ .path = ".quickpack/libs/qsgate" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.qsgate = .{ .path = "../quicksilver/packages/qsgate" },

// build.zig
const qsgate = b.dependency("qsgate", .{ .target = target, .optimize = optimize });
tests.root_module.addImport("qsgate", qsgate.module("qsgate"));
```

```zig
const std = @import("std");
const qsgate = @import("qsgate");

const Pair = struct { a: []u8, b: []u8 };

fn makePair(gpa: std.mem.Allocator) !Pair {
    const a = try gpa.alloc(u8, 8);
    // Bug: if the next line fails, nothing frees `a`.
    const b = try gpa.alloc(u8, 8);
    return .{ .a = a, .b = b };
}

fn useMakePair(gpa: std.mem.Allocator) !void {
    const pair = try makePair(gpa);
    gpa.free(pair.a);
    gpa.free(pair.b);
}

test "makePair frees everything when an allocation fails" {
    _ = try qsgate.run(useMakePair, .{});
}
```

The test fails and names the line whose allocation failed:

```text
qsgate: memory leak in run 1: allocated_bytes=8 freed_bytes=0
qsgate.zig:9:28: in makePair (test)
    const b = try gpa.alloc(u8, 8);
```

With `errdefer gpa.free(a);` after the first allocation, the test passes.

## Main functions

Both are in [src/root.zig](src/root.zig).

| Name | What it does |
| --- | --- |
| `run(function, args)` | Calls `function(allocator, args...)` until a run finishes with no failed allocation. Returns the number of runs. |
| `FailOnce` | The allocator that `run` uses. It fails one chosen allocation, and every request to resize memory in place. |

## Errors and limits

| Result | Cause | What to do |
| --- | --- | --- |
| `MemoryLeakDetected` | A run did not free all of its memory. | Add the missing `errdefer` or `defer`. If an allocation failed in that run, the output names its line. |
| `GateNoAllocation` | The function never used the allocator it was given. | Pass that allocator to the code under test. |
| An abort with `double free` | An error path frees memory that has another owner. | Remove one of the two frees. |
| A panic after 100,000 allocations | One run made more allocations than that. | Look for an endless loop, or test with less data. |
| `TestExpectedError` | Your function checks for one error, but got `OutOfMemory` in a run with a failed allocation. | Return `error.OutOfMemory` before you check for the other error. |

## Test and dependents

Run `zig build qsgate-test -Dprecompile-metal=false` in the repository root. The tests plant leaks on purpose, so the run prints leak reports even when it passes. The exit code tells you the result.

qsgate needs no other package. The tests of [quickpack](../quickpack/README.md), [quickformats](../quickformats/README.md) and `zigcheck`, the source checker of this repository, use it.
