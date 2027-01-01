# quickbatch

quickbatch decides which requests a language model works on in its next step. It lets many requests share the model, splits long prompts into parts, and keeps the cache memory inside a limit.

## When to use it

Use it when you write your own serving loop. You ask for a plan, run the plan on your model, and report the result.

Do not use it if you want a finished server. [quickserve](../quickserve/README.md) has one, and its engine [quickengine](../quickengine/README.md) does its own batching without this package. quickbatch runs no model and does not use the GPU.

## Install with qpk

Add `quickbatch` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The example below uses a copy of this repository instead.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md#use-a-package-from-your-project) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.quickbatch = .{ .path = "../quicksilver/packages/quickbatch" },

// build.zig
const quickbatch = b.dependency("quickbatch", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("quickbatch", quickbatch.module("quickbatch"));
```

```zig
const std = @import("std");
const quickbatch = @import("quickbatch");

pub fn main(init: std.process.Init) !void {
    var scheduler = try quickbatch.Scheduler.init(init.gpa, .{
        .total_kv_pages = 64,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer scheduler.deinit();

    const long: [40]i32 = @splat(7);
    try scheduler.submit(.{ .request_id = 1, .prompt_tokens = &long, .max_new_tokens = 3 });
    try scheduler.submit(.{ .request_id = 2, .prompt_tokens = &.{ 1, 2, 3 }, .max_new_tokens = 2 });

    var produced = [_]u32{ 0, 0, 0 }; // by request id
    const wanted = [_]u32{ 0, 3, 2 };
    while (true) {
        const plan = try scheduler.planNextStep();
        switch (plan.stepKind()) {
            .idle => break,
            .prefill_chunk => for (plan.slice()) |item| {
                std.debug.print("step {d}: prefill request {d}, {d} tokens\n", .{ plan.step_id, item.request_id, item.token_count });
                // Run the model on these prompt tokens here.
                try scheduler.commitPrefill(item.slot_handle, item.token_count, 0);
            },
            .decode_batch => for (plan.slice()) |item| {
                const token: i32 = 42; // Sample the next token here.
                produced[item.request_id] += 1;
                const done = produced[item.request_id] == wanted[item.request_id];
                std.debug.print("step {d}: decode request {d}{s}\n", .{ plan.step_id, item.request_id, if (done) ", done" else "" });
                _ = try scheduler.commitDecode(item.slot_handle, &.{token}, done, 0);
            },
        }
    }
}
```

It prints:

```text
step 1: prefill request 1, 40 tokens
step 1: prefill request 2, 3 tokens
step 2: decode request 1
step 2: decode request 2
step 3: decode request 1
step 3: decode request 2, done
step 4: decode request 1, done
```

### From C

Build the library in `packages/quickbatch`. The command writes the header and the library to the folder after `--prefix`.

```sh
zig build --prefix ~/quickbatch
```

```c
// main.c
#include <stdio.h>
#include "quickbatch.h"

int main(void) {
    QbSchedulerConfig config;
    qb_scheduler_config_default(&config);
    config.bytes_per_page = 1024;
    config.state_kinds = QB_STATE_ATTENTION_ONLY;
    QbScheduler *scheduler = qb_scheduler_create(&config);
    if (!scheduler) { fprintf(stderr, "%s\n", qb_last_error()); return 1; }

    int32_t prompt[] = {1, 2, 3};
    QbSubmitRequest request = {.request_id = 1, .prompt_tokens = prompt, .prompt_len = 3,
                               .max_new_tokens = 2, .priority = QB_PRIORITY_NORMAL};
    if (qb_scheduler_submit(scheduler, &request) != QB_OK) { fprintf(stderr, "%s\n", qb_last_error()); return 1; }

    QbStepPlan plan;
    if (qb_scheduler_plan_step(scheduler, &plan) != QB_OK) { fprintf(stderr, "%s\n", qb_last_error()); return 1; }
    printf("prefill step: %d, requests: %u, tokens: %u\n",
           plan.kind == QB_STEP_PREFILL_CHUNK, plan.item_count, plan.items[0].token_count);

    qb_scheduler_destroy(scheduler);
    return 0;
}
```

```sh
$ zig cc main.c -I ~/quickbatch/include ~/quickbatch/lib/libquickbatch.a -o demo && ./demo
prefill step: 1, requests: 1, tokens: 3
```

[include/quickbatch.h](include/quickbatch.h) declares every C function. After a failed call, `qb_last_error()` returns the reason.

## Main types

| Name | What it does |
| --- | --- |
| [`Scheduler`](src/scheduler.zig) | Takes requests (`submit`), makes plans (`planNextStep`) and records results (`commitPrefill`, `commitDecode`). `cancel` removes a request. |
| [`SchedulerConfig`](src/scheduler.zig) | Batch size, number and size of cache pages, and length of a prompt part. |
| [`StepPlan`, `StepItem`](src/scheduler.zig) | One step: idle, prompt parts, or one decode step for all requests that decode. Its items are valid until the plan after the next one. |
| [`Bill`](src/scheduler.zig) | The memory that a request needs, compared with what is free. |
| [`SlotPool`](src/slot_pool.zig) | The slots and cache pages behind the scheduler. |

## How it works

- A request waits until a slot and enough cache pages are free. Requests with a higher priority usually go first. While another prompt is being processed, a short prompt can go before them. The oldest request that can run goes before both if it has not gone first for 32 steps.
- As many requests run at once as fit into the memory, at most `max_batch_size`. If that is more than one GPU step takes, run the items of a decode plan in several groups.
- Does your engine give each request one fixed block of memory for its whole context? Then make that block the page: `page_size` is the context, `bytes_per_page` is the whole block, and `total_kv_pages` and `max_batch_size` are the budget divided by `bytes_per_page`.
- Prompts are processed in parts, in the same order. So a long prompt goes on, also while short prompts or prompts with a higher priority keep arriving. Between two parts, the scheduler gives running requests decode steps, so they do not stall.
- The parts are large while many prompts and few running requests have a slot, and small the other way round. `interleave_min_pause_ms` and `interleave_max_pause_ms` set how long a part should stop the running requests. For this, report the time of each step with `recordStepDuration`. No part is planned smaller than `interleave_prefill_chunk_tokens`, so on a slow model one part can take longer than `interleave_max_pause_ms`. If you need a firm limit, set a smaller `interleave_prefill_chunk_tokens`. The short rest of a prompt goes into the part before it. Set both pauses to 0 if the parts must not depend on measured times, for example to run the same requests again in the same way. A prompt that is cut in other places can give slightly different numbers in some models. A prompt that runs alone always gets the largest parts.
- When a request ends, its full cache pages stay available until the memory is needed. A later request with the same start reuses them and has less prompt work. A model with recurrent state can reuse them only where you recorded a checkpoint. Free your copy of that state only after `takeReleasedStates` returned its handle and no GPU command can read it any more.

The page rules come from [quickcache](../quickcache/README.md).

## Errors and limits

| Error | Cause |
| --- | --- |
| `InvalidConfig` | `bytes_per_page` or `state_kinds` is missing, a size is 0, the bytes of all pages together do not fit into 64 bits, all pages together hold more than 2147483647 tokens, the batch size is above 65534, or `decode_share_bps` is above 9000. |
| `RefusedMemory` | The request does not fit, even in an empty pool. Shorten it, add pages, or raise `memory_budget_bytes` if you set it. A budget of 0 means that the weights left no memory, so every request is refused. |
| `DuplicateRequestId` | A request with this number is waiting or running. |
| `StaleHandle` | The plan is old: the request ended or was cancelled. |
| `WrongThread` | One thread owns a scheduler. Make every call from that thread. |

## Test and dependents

Run `zig build quickbatch-test -Dprecompile-metal=false` in the repository root.

quickbatch needs [quickcache](../quickcache/README.md), [qslifecycle](../qslifecycle/README.md), [quickplan](../quickplan/README.md) and [quickdevice](../quickdevice/README.md), from which it takes only the error handling of the C interface. No other package in this repository uses it yet.
