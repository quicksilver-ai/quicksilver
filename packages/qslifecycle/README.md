# qslifecycle

qslifecycle is a small Zig library for objects that other code refers to by number instead of by pointer. It detects a number whose object is already gone. It also lets you close an object safely while other threads use it.

## When to use it

Use it when you give out handles, for example through a C interface, and a caller may use a handle after the object was freed. A handle here is a 64-bit value with a slot and a generation. The generation changes each time the slot is reused, so an old handle is refused.

Do not use it when one owner holds a plain pointer for the whole life of the object. A pointer is simpler.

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
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qslifecycle
```

Then use the installed folder in your `build.zig.zon`:

```zig
.qslifecycle = .{ .path = ".quickpack/libs/qslifecycle" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.qslifecycle = .{ .path = "../quicksilver/packages/qslifecycle" },

// build.zig
const qslifecycle = b.dependency("qslifecycle", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("qslifecycle", qslifecycle.module("qslifecycle"));
```

```zig
const std = @import("std");
const qslifecycle = @import("qslifecycle");

const Session = struct { user: u32 };

pub fn main(init: std.process.Init) !void {
    var sessions: qslifecycle.SlotTable(Session) = .{};
    defer sessions.deinit(init.gpa);

    const first = try sessions.acquire(init.gpa, .{ .user = 7 });
    std.debug.print("user {d}\n", .{sessions.resolve(first).?.user});

    _ = sessions.retire(first);
    const second = try sessions.acquire(init.gpa, .{ .user = 8 });

    // Both handles name slot 0, but the old one no longer resolves.
    std.debug.print("slots {d} and {d}\n", .{ first.slot, second.slot });
    std.debug.print("old handle: {s}\n", .{@tagName(sessions.lookupState(first))});
    std.debug.print("new handle: user {d}\n", .{sessions.resolve(second).?.user});
}
```

It prints:

```text
user 7
slots 0 and 0
old handle: stale
new handle: user 8
```

## Main types

| Name | What it does |
| --- | --- |
| [`Handle`](src/handle.zig) | The 64-bit slot and generation. Generation 0 is never valid. `toU64` and `fromU64` convert it for a C interface. |
| [`SlotTable(T)`](src/handle.zig) | Stores values of type `T` and gives out handles: `acquire`, `resolve`, `retire`. |
| [`KillableRef`](src/killable_ref.zig) | Counts the threads that use an object. `beginClose` refuses new users, and `waitDrained` waits for the current ones. |
| [`Issuer(T)`](src/issued.zig) | Gives out increasing numbers, starting at 1, and never repeats one. It has no lock, so use it from one thread or under your own lock. |

## Threads

`resolve` takes no lock and checks the handle at that moment only. If another thread can retire the same handle, do not keep the pointer. Use `withLocked`, `retireTake` or `retireIf` instead. They work on the value while they hold the lock of the table.

To close a shared object, let each user call `tryAcquire` first and `release` at the end. If `tryAcquire` returns false, the object is closing and must not be used.

The closing thread calls `beginClose`. If it returns true, call `waitDrained` and then free the object. If it returns false, another thread is already closing it.

Keep the `KillableRef` itself in memory that outlives the object. The last `release` can still use it for a moment after `waitDrained` has returned.

## Errors and limits

- `resolve` returns null for an old, invalid or unknown handle. `lookupState` says which.
- `acquire` returns `OutOfMemory` when the allocator fails, or when the table has used all of its 262,144 slots.
- `Issuer.next` returns `Exhausted` after the largest value of its type. It does not start again.
- Call `deinit` only when no other thread can still use the table.

## Test and dependents

Run `zig build qslifecycle-test -Dprecompile-metal=false` in the repository root.

qslifecycle needs no other package. [quickcache](../quickcache/README.md), [quickbatch](../quickbatch/README.md), [quickdraft](../quickdraft/README.md), [quickengine](../quickengine/README.md) and the Quicksilver runtime use it.
