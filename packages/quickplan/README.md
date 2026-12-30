# quickplan

quickplan adds up the memory of a language model before it loads. The answer to "does it fit?", the numbers that the engine reports later, and the check after loading all come from this one plan, so they cannot disagree.

## When to use it

Use it when you write an engine for [quickengine](../quickengine/README.md). You declare the parts of your model, such as the weights and the scratch memory, and the size of each allocation. quickplan does the sums.

quickplan allocates nothing, and it does not look at the device. It does not decide which cache pages a request gets: that is the job of [quickcache](../quickcache/README.md) and [quickbatch](../quickbatch/README.md). It has no C interface.

## Install with qpk

First [install `qpk`](../quickpack/README.md#install).

Run this in a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickplan
```

Then use the installed folder in your `build.zig.zon`:

```zig
.quickplan = .{ .path = ".quickpack/libs/quickplan" },
```

An engine that uses quickengine or the Quicksilver runtime needs no extra package: use `quickengine.quickplan` or `quicksilver.quickplan`.

## Example

Add the package as the [package overview](../README.md#use-a-package-from-your-project) shows.

```zig
const std = @import("std");
const quickplan = @import("quickplan");

pub fn main() !void {
    const page = 16384; // the page size of the device
    var plan = try quickplan.MemoryPlan.init(page, true); // true: the GPU uses the memory of the host
    const weights = try plan.addPart("weights", .gpu);
    const scratch = try plan.addPart("scratch", .gpu);
    const turn = try plan.addPart("kept turn", .gpu_cache);
    try plan.add(weights, 1_000_000);
    try plan.add(scratch, 20_000);
    try plan.add(turn, 50_000);
    std.debug.print("load_bytes: {d}\n", .{plan.loadBytes()});

    var message: quickplan.MessageBuffer = undefined;
    if (plan.overBudgetBeforeOpen(1_000_000, &message)) |why| std.debug.print("{s}\n", .{why});

    // Load the model. Count what you reserve, then compare it with the plan.
    var reserved = plan.count();
    try reserved.add(weights, 1_015_808);
    try reserved.add(scratch, 49_152);
    try reserved.add(turn, 65_536);
    if (plan.verify(&reserved)) |difference| std.debug.print("{s}\n", .{difference.message(&message)});

    const stats = plan.stats(false); // false: trim has freed the kept turn
    std.debug.print("active {d}, cache {d}, peak {d}\n", .{ stats.active, stats.cache, stats.peak });
}
```

It prints:

```text
load_bytes: 1114112
model load_bytes (1114112 bytes) exceeds memory_budget (1000000 bytes)
scratch: reserved 49152 bytes, but the memory plan has 32768 bytes
active 1048576, cache 0, peak 1114112
```

## Kinds of parts

| Kind | What it is | Counts against the budget |
| --- | --- | --- |
| `gpu` | GPU memory that stays until close. | Yes |
| `gpu_cache` | GPU memory that `trim` can free. | Yes |
| `host_budget` | Host memory that competes with the model, such as a cache of table rows. | Only if the GPU uses the memory of the host |
| `host` | Other host memory that stays until close. | No. `hostBytes` reports it. |

## The rules

- **Rounding.** Call `add` once for each arena, buffer or mapping. Each one is rounded to whole pages, and has at least one. The arena of Quicksilver uses the same function, `arenaBytes`. For the slots inside an arena, use `Layout`.
- **Budget.** `null` means that there is no budget, and 0 means that nothing is left. Only the field `Open.memory_budget` of the engine interface uses 0 for "no budget". `budgetFromOpen` translates it. `effectiveBudget` combines an optional user cap, `quickdevice`'s allocation ceiling, and optional live free memory (`0` = empty, `null` = unknown). `fitSlabs` sizes an elastic fixed-slab GPU pool on top of the fixed parts using `arenaBytes`, refusing with `BelowMinSlabs` rather than shrinking below the minimum floor. If your engine can load in more than one way, ask `fits` for each plan and take the first one that fits.
- **`memory_stats`.** `peak` is the total of the plan and never changes. `cache` is what `trim` can free, as long as it is allocated. `active` is the rest. So `active + cache` equals `peak`, except after a `trim`, when it is smaller.
- **After loading.** `verify` compares the GPU parts with what you really reserved, and names the first part that differs. Refuse to open in that case. It does not compare host memory.
- **Not in the plan.** The buffers of quickengine's worker thread are not in it: they belong to the runtime and not to the model.
- **Context length.** `contextLength` takes the requested length, or 32768 if there is none, and never returns more than the maximum of the model. Use its result everywhere: in `probe`, `load_bytes`, `context_for` and `open`, and for every size that depends on it, such as the prefill chunk.

## Errors

| Error | Cause |
| --- | --- |
| `InvalidPageSize` | The page size is not a power of two. |
| `InvalidPartName` | The name is empty, longer than 64 bytes, or used twice. |
| `TooManyParts` | A plan has at most 16 parts. |
| `UnknownPart` | The part does not belong to this plan. |
| `SizeOverflow` | The sum does not fit in 64 bits. |

## Test and dependents

Run `zig build quickplan-test -Dprecompile-metal=false` in the repository root.

quickplan needs no other package. [quickengine](../quickengine/README.md), [quickserve](../quickserve/README.md), [quickbatch](../quickbatch/README.md), [quickweights](../quickweights/README.md) and the Quicksilver runtime use it.
