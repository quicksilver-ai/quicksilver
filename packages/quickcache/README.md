# quickcache

quickcache keeps the books for the memory that a language model reuses between tokens, its KV cache. It records which cache pages each text sequence owns, how many tokens are valid, and which pages two sequences can share.

## When to use it

Use it when you write your own scheduler or model engine and several requests share one pool of cache pages. If you want a finished scheduler, use [quickbatch](../quickbatch/README.md), which is built on this package.

The ledger and the prefix cache never touch the cache data. They work with page numbers, token numbers and lengths. Your program owns the buffers and copies the data. quickcache has no C interface.

## Install with qpk

First [install `qpk`](../quickpack/README.md#install).

This package needs [qslifecycle](../qslifecycle/README.md). Add it first. Run this in a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qslifecycle
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickcache
```

Then use the installed folder in your `build.zig.zon`:

```zig
.quickcache = .{ .path = ".quickpack/libs/quickcache" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md#use-a-package-from-your-project) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.quickcache = .{ .path = "../quicksilver/packages/quickcache" },

// build.zig
const quickcache = b.dependency("quickcache", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("quickcache", quickcache.module("quickcache"));
```

Two sequences with the same prompt share the same pages:

```zig
const std = @import("std");
const quickcache = @import("quickcache");

pub fn main(init: std.process.Init) !void {
    var ledger = try quickcache.Ledger.init(init.gpa, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4, // tokens per page
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // Sequence A appends 8 tokens. The lease says where in the cache each token goes.
    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const a = try ledger.open();
    const lease = try ledger.bind(1, &.{.{ .seq = a, .append = 8, .tokens = &prompt }}, .{});
    std.debug.print("A writes positions {any}\n", .{ledger.leaseView(lease.id).?.slot_mapping});
    // Run the model here. Then report the outcome.
    try ledger.complete(lease, .ok);

    // A ends and gives its pages away. B starts with them and skips 8 tokens of work.
    var pages: [2]u32 = undefined;
    _ = try ledger.end(a, 8, &pages);
    const b = try ledger.open();
    const reused = try ledger.attachPrefix(b, &pages, &prompt);
    std.debug.print("B reuses {d} tokens, length {d}\n", .{ reused, try ledger.seqLen(b) });

    // The old handle is refused, although its slot may be in use again.
    if (ledger.seqLen(a)) |_| unreachable else |err| std.debug.print("A: {s}\n", .{@errorName(err)});

    _ = try ledger.end(b, 0, null);
    for (pages) |page| try ledger.releaseRadixPage(page);
    try ledger.close();
}
```

It prints:

```text
A writes positions { 0, 1, 2, 3, 4, 5, 6, 7 }
B reuses 8 tokens, length 8
A: StaleHandle
```

## Main types

| Name | What it does |
| --- | --- |
| [`Ledger`](src/ledger.zig) | Owns the sequences, their lengths and the page counts. |
| [`SeqHandle`](src/ledger.zig) | Names one sequence. A handle of an ended sequence is refused. |
| [`LeaseToken`](src/ledger.zig), [`LeaseView`](src/ledger.zig) | One planned model step: where to write (`slot_mapping`), which pages it uses (`pinned_pages`) and what to copy first (`cow_copies`). |
| [`RadixPrefixCache`](src/radix_cache.zig) | Finds the longest stored prefix of a prompt. When you ask for space, it removes the entries that were not used for the longest time. |
| [`RecurrentStateSlot`](src/recurrent_slot.zig) | Keeps a safe copy and a trial copy of recurrent state, for speculative decoding. |
| [`TurnSnapshot`](src/turn_snapshot.zig) | Remembers the last conversation of an engine with recurrent state, so that the next turn skips the tokens it repeats. |
| [`restorePoint`](src/restore_point.zig) | Says to which token a sequence can go back. |

## How it works

A sequence opens once and ends once. In between, each model step is one `bind` and one `complete`:

```mermaid
sequenceDiagram
    participant You
    participant Ledger
    You->>Ledger: open
    You->>Ledger: bind (tokens to append)
    Ledger-->>You: lease with positions to write and pages to copy
    Note over You: run the model
    You->>Ledger: complete (ok, failed or cancelled)
    You->>Ledger: end (keep or free the pages)
```

If a sequence must write into a page that another sequence also uses, the ledger gives it a new page. The lease then lists the copy that you must make first (`cow_copies`).

You must say which state your model has. `.attention_only` means a KV cache only, and such a sequence can go back to any token. `.hybrid` means that the model also has recurrent state, and the sequence can go back only to a recorded checkpoint.

A checkpoint holds a number that you give to your copy of the recurrent state. Sequences and the prefix cache keep these numbers. Free a copy only after `takeReleasedStates` returns its number and no GPU command can read it any more. A prefix cache takes such numbers only if its `state_handles` points to the table of the ledger.

## Errors and limits

| Error | Cause |
| --- | --- |
| `StaleHandle` | The sequence has ended. |
| `OutOfPages` | Not enough free pages. End a sequence. Or remove entries from the prefix cache with `trimCollect`, and call `releaseRadixPage` for each page it returns. |
| `PoolExhausted` | All `max_slots` sequences are open. |
| `ActiveLease` | A step of this sequence is not complete yet. |
| `DuplicateStateHandle` | The ledger still knows this number for a copy of the state. Use a new number. |
| `StateHandleUnsupported` | The prefix cache has no `state_handles`. |
| `WrongThread` | Another thread made the call. One thread owns a ledger, unless you set `enforce_owner_thread` to false. |

`attachPrefix` compares the tokens page by page and stops at the first difference. It then returns a smaller number, possibly 0, and no error. `attachWholePrefix` attaches all tokens, or changes nothing and returns `TokenMismatch`.

The [KV ownership rules](../../docs/specs/kv-ownership.md) describe the contract in full.

## Test and dependents

Run `zig build quickcache-test -Dprecompile-metal=false` in the repository root.

quickcache needs [qslifecycle](../qslifecycle/README.md). [quickbatch](../quickbatch/README.md), [quickllm](../quickllm/README.md) and the kernel group [llm](../quickgroup-llm/README.md) use it.
