# quickengine

quickengine turns a language model that you write into an engine: a shared library that a server can load. You write how the model computes the next token. quickengine queues the requests, runs several of them together, picks the tokens and stops at the end.

These words appear below. A *token* is a small piece of text with a number. *Prefill* reads the prompt. *Decoding* produces one new token at a time. For each new token, your model returns one *score* (logit) per token of the vocabulary, and *sampling* picks a token from the scores.

## When to use it

Use it when you have your own model code, in Zig or C, and want [`qsrv`](../quickserve/README.md) to serve it.

Do not use it to run an existing model: it contains no model. It also handles text tokens only. It refuses requests with images, audio, a grammar or a thinking limit.

A process runs one model at a time. While one is open, the next open is refused. To run a second model, start another process. The two processes share the memory of the machine and do not know of each other, so give each `qsrv` its part with `--memory-budget-mb`.

## Install with qpk

First [install `qpk`](../quickpack/README.md#install).

This package needs [fsopen](../fsopen/README.md), [qslifecycle](../qslifecycle/README.md), [qsgate](../qsgate/README.md), [qsyaml](../qsyaml/README.md), [quickplan](../quickplan/README.md) and [quickcache](../quickcache/README.md). Add them first. Run this in a [`qpk` project](../quickpack/README.md#example):

```sh
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/fsopen
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qslifecycle
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsgate
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsyaml
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickplan
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickcache
qpk add --kind lib github:quicksilver-ai/quicksilver//packages/quickengine
```

Then use the installed folder in your `build.zig.zon`:

```zig
.quickengine = .{ .path = ".quickpack/libs/quickengine" },
```

The [package overview](../README.md#install-a-package-with-qpk) shows how to choose a version, and how to install on another computer.

## Example

This engine repeats the prompt. It needs no GPU and no weights, but it has every function that a real model needs.

You need Zig 0.17.1 and a copy of the Quicksilver repository in `../quicksilver`. Create a folder with these files:

- `build.zig.zon`: copy it from the [package overview](../README.md#use-a-package-from-your-project) and replace the `.qsyaml` line with this one:

  ```zig
  .quickengine = .{ .path = "../quicksilver/packages/quickengine" },
  ```

- `build.zig`, `echo.zig`, `model/tokenizer.json` and `model/chat_template.jinja`: copy them from here.

```zig
// build.zig
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const quickengine = b.dependency("quickengine", .{ .target = target, .optimize = optimize });

    const lib = b.addLibrary(.{
        .name = "echo",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = b.path("echo.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "quickengine", .module = quickengine.module("quickengine") }},
        }),
    });
    b.installArtifact(lib);
}
```

<details>
<summary><code>echo.zig</code>, the complete model</summary>

```zig
//! A model that repeats the prompt. It has one slot and no weights.
const std = @import("std");
const builtin = @import("builtin");
const qe = @import("quickengine");

const Echo = struct {
    prompt: std.ArrayList(u32) = .empty,
    next: usize = 0, // index of the prompt token to predict next
    busy: bool = false,
    generation: u32 = 1,
};

const gpa = std.heap.smp_allocator;
const vocab_size = 22; // must match the tokenizer
const eos_token = 2;

fn self(model: *anyopaque) *Echo {
    return @ptrCast(@alignCast(model));
}

/// Writes one score per token. It makes one token certain: the next prompt token, or the end token after the last one.
fn predict(m: *Echo, scores: []f32, written: *usize) qe.Verdict {
    if (scores.len < vocab_size) return .refuse(.failed, "the score buffer is too small");
    @memset(scores[0..vocab_size], -100);
    scores[if (m.next < m.prompt.items.len) m.prompt.items[m.next] else eos_token] = 100;
    m.next += 1;
    written.* = vocab_size;
    return .ok;
}

fn probe(_: qe.Str, _: qe.Str, _: *qe.Verdict) callconv(.c) bool {
    return true; // a real model checks the folder and config.json here
}

fn loadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
    bytes.* = 0;
    return .ok;
}

fn open(_: *const qe.Open, info: *qe.QsModelInfo, why: *qe.Verdict) callconv(.c) ?*anyopaque {
    const m = gpa.create(Echo) catch {
        why.* = .refuse(.failed, "out of memory");
        return null;
    };
    m.* = .{};
    info.* = .{ .vocab_size = vocab_size, .context_window = 256 };
    info.setEos(&.{eos_token});
    return m;
}

fn close(model: *anyopaque) callconv(.c) void {
    const m = self(model);
    m.prompt.deinit(gpa);
    gpa.destroy(m);
}

fn allocSlot(model: *anyopaque, _: u64, prompt: qe.Span(u32), _: *const qe.CacheHint, slot: *u64, cached: *u32) callconv(.c) qe.Verdict {
    const m = self(model);
    if (m.busy or m.generation == std.math.maxInt(u32)) return .refuse(.busy, "the echo model has one slot");
    m.prompt.clearRetainingCapacity();
    m.prompt.appendSlice(gpa, qe.items(u32, prompt)) catch return .refuse(.failed, "out of memory");
    m.next = 0;
    m.busy = true;
    slot.* = @as(u64, m.generation) << 32; // slot 0 and its generation
    cached.* = 0;
    return .ok;
}

fn freeSlot(model: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {
    self(model).busy = false;
    self(model).generation += 1;
}

fn rewindSlot(_: *anyopaque, _: u64, _: u32) callconv(.c) qe.Verdict {
    return .ok;
}

fn prefill(model: *anyopaque, _: u64, _: qe.Span(u32), _: u32, last: bool, scores: ?[*]f32, cap: usize, written: *usize) callconv(.c) qe.Verdict {
    if (!last) return .ok; // only the last part of the prompt needs scores
    const buffer = scores orelse return .refuse(.failed, "no score buffer");
    return predict(self(model), buffer[0..cap], written);
}

fn decodeStep(model: *anyopaque, _: qe.Span(u64), _: qe.Span(u32), scores: [*]f32, cap: usize, written: *usize) callconv(.c) qe.Verdict {
    return predict(self(model), scores[0..cap], written);
}

fn memoryStats(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
    out.* = .{};
}

const vtable: qe.QsModelVtable = .{
    .name = qe.QsModelVtable.encodeName("echo"),
    .model_version = qe.QsModelVtable.encodeVersion("0.1.0"),
    .probe = probe,
    .load_bytes = loadBytes,
    .open = open,
    .close = close,
    .alloc_slot = allocSlot,
    .free_slot = freeSlot,
    .rewind_slot = rewindSlot,
    .prefill = prefill,
    .decode_step = decodeStep,
    .memory_stats = memoryStats,
};

fn register() callconv(.c) void {
    if (qe.qs_engine_register_model(&vtable) != qe.QS_ENGINE_OK)
        std.debug.print("echo: {s}\n", .{qe.lastRegisterError()});
}

const init_section = if (builtin.os.tag == .macos) "__DATA,__mod_init_func" else ".init_array";

/// The system runs `register` when a host loads this library.
export const echo_init: *const fn () callconv(.c) void linksection(init_section) = &register;
```

</details>

<details>
<summary><code>model/tokenizer.json</code>, a tokenizer with 22 tokens</summary>

```json
{
  "version": "1.0",
  "added_tokens": [
    { "id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    { "id": 1, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    { "id": 2, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
  ],
  "normalizer": null,
  "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
  "post_processor": null,
  "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
  "model": {
    "type": "BPE",
    "vocab": {
      "<pad>": 0, "<bos>": 1, "<|end|>": 2,
      "H": 3, "e": 4, "l": 5, "o": 6, "Ġ": 7, "<": 8, "|": 9, "n": 10, "d": 11, ">": 12,
      "w": 13, "r": 14, "a": 15, "b": 16, "c": 17,
      "He": 18, "Hel": 19, "Hell": 20, "Hello": 21
    },
    "merges": ["H e", "He l", "Hel l", "Hell o"]
  }
}
```

</details>

`model/chat_template.jinja` has one line:

```jinja
{% for message in messages %}{{ message.content }}{% endfor %}
```

First [build `qsrv`](../quickserve/README.md#build-from-source). Then run these commands in the folder that contains `build.zig`:

```sh
zig build
qsrv --engine ./zig-out/lib/libecho.dylib --model ./model --api-key secret
```

On Linux the library is `libecho.so`. The [quickserve README](../quickserve/README.md#example) shows how to send a request and what comes back. The tokenizer knows only a few letters, so send only the text `Hello world`.

## Main types

| Name | What it does |
| --- | --- |
| [`QsModelVtable`](src/model_vtable.zig) | The functions that you write. The next table lists them. |
| [`qs_engine_register_model`](src/root.zig) | Adds your model to the engine. Call it before the server opens the engine. |
| [`QsModelInfo`](src/model_vtable.zig) | What your model reports when it opens: vocabulary size, context length, number of slots, end tokens. |
| [`lastRegisterError`](src/model_vtable.zig) | Says why `qs_engine_register_model` refused your model. |
| [`Engine`](src/engine_abi.zig) | The table of functions that a server calls. The library exports [`qs_engine_plugin_init_v2`](src/root.zig), which copies this table to the server. |
| [`OptionSpec`](src/options_schema.zig) | One option of an engine that has its own `open` function: name, type, default, limits, help. See [Engine options](#engine-options). |
| [`Verdict`](src/engine_abi.zig) | Success, or a refusal with a reason. The server shows the reason when it starts or in its error reply. A streamed reply that has started does not show it. |

| Function you write | When it runs |
| --- | --- |
| `probe` | To ask whether your code can run the model in a folder. |
| `load_bytes` | To ask how much memory the model needs. |
| `open`, `close` | Once each, to load and free the model. |
| `alloc_slot`, `free_slot` | At the start and the end of each request. |
| `prefill` | For each part of the prompt. For the last part, it writes scores. |
| `decode_step` | For each new token, for all running requests together. It writes scores for each request, in the order of the slots. |
| `rewind_slot` | To drop the last tokens of a request. |
| `memory_stats` | To report the memory in use. |
| `draft_step`, `verify_step` | Optional. To guess several tokens per step, write both and set `QsModelInfo.max_draft_tokens` above 0. They run only while one request is decoding, and not if it asked for logprobs. |

`QsModelVtable` has a few more optional functions, for example `trim`, which frees cached memory.

quickengine gives your functions the buffer for the scores. For each request, write one row: one `f32` per token of the vocabulary. `verify_step` writes a row for the last token and one for each guess. Store how many numbers you wrote in the last argument. Before the last part of the prompt, `prefill` gets no buffer and writes nothing.

A slot holds the state of one running request. `alloc_slot` returns a 64-bit handle for it. The low 32 bits are the slot number. The high 32 bits are the generation, which starts at 1. Increase the generation each time you free the slot, so an old handle no longer fits. Do not use a slot again after its generation has reached the largest value. Set `QsModelInfo.max_concurrent` to the number of slots. The default is 1.

[include/quickengine.h](include/quickengine.h) has the same types for C. This page shows only the Zig way.

## How it works

```mermaid
flowchart LR
    server[Server] -->|submit| queue[Queue]
    queue --> worker[Worker thread]
    worker -->|prefill, decode_step| model[Your model]
    model -->|scores| worker
    worker -->|sample, stop| server
```

One worker thread calls `open`, `close` and every function that computes. Your model needs no locks for them. `probe` and `load_bytes` can run on other threads.

When `qsrv` loads your library, the system runs `register` from the example, so the model is known. Then `qsrv` calls `qs_engine_plugin_init_v2` and checks the table that it gets. Last, it opens the model.

## Engine options

An engine that fills the `Engine` table itself can have options. Declare them once, in one table:

```zig
const OPTIONS = [_]qe.OptionSpec{
    .{ .name = "prefill_chunk", .kind = .integer, .default_json = "512", .min_int = 1, .help = "Prompt tokens per chunk." },
};

pub export fn qs_engine_options_schema_v1(out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    return qe.copyOutOptionsSchemaJson(&OPTIONS, out_buf, cap);
}
```

The export is optional. `qsrv recipe help` prints the list, and `qsrv` checks the options with it before it loads anything. In your `open`, call `validateOptionsJsonSpecs` with the same table and `Open.options_json`, because other servers may not check. In a test, call `checkOptionSpecs`. It refuses a table that `qsrv` would refuse.

The kinds are `integer`, `number`, `boolean`, `string`, `path` and `choice`. For a `path`, `qsrv` checks only that the value is a string. `applies_to` is text for the help and never refuses a value.

If your engine uses a kind that an older `qsrv` does not know, that `qsrv` prints a note and leaves the option to your `open`.

## Errors and limits

| Message or code | Cause | What to do |
| --- | --- | --- |
| `no quickengine model backend registered` | No model was registered before `open`. | Call `qs_engine_register_model` when the library loads. |
| `no registered model backend claimed this model` | Every `probe` returned false without a reason. | Check the model folder, or correct `probe`. |
| `model reported vocab_size == 0` | `open` did not fill `QsModelInfo.vocab_size`. | Set it in `open`. |
| `the model needs … GiB of memory, but the limit is … GiB` | The model needs more memory than the server allows. | Use a smaller model or a smaller `--context`. If you set `--memory-budget-mb`, you can also raise it. |
| `the loaded model holds … GiB of memory, but the limit is … GiB` | `memory_stats` reports more memory than the budget (`active` and `cache` together), although `load_bytes` was below it. | Correct `load_bytes`. [quickplan](../quickplan/README.md) gives both numbers from one plan. |
| `the engine's queue is full` | Too many requests wait: four per slot, but at least 16. | Send the request again later. |
| `invalid prefill logits`, `invalid decode logits` | The function returned `ok` but did not report the expected number of scores. | Write one score per token for each request, and store the count. |
| `legacy qs_engine_v1 ABI is removed; …` | The library was built with an older version of quickengine. | Change your functions to the present `QsModelVtable`, and build again. |
| `QS_ENGINE_ERR_INVALID_ARG` | The `QsModelVtable` has no name, lacks a required function, or was built for another version of quickengine. | Print `lastRegisterError()`, which says more. |
| `QS_ENGINE_ERR_ALREADY_REGISTERED` | A model with this name exists. | Choose another name. |

- A process can register 64 models, and cannot remove one. Do not unload a library that registered a model.
- `encodeName` keeps a name of up to 63 bytes. It cuts a longer name to its first 62 bytes and adds `~`. So two long names with the same first 62 bytes become equal, and the second model fails with `QS_ENGINE_ERR_ALREADY_REGISTERED`.
- `encodeVersion` keeps a version of up to 31 bytes, and cuts a longer one to 30 bytes and `~`. `setEos` keeps the first 32 end tokens.
- If `open` leaves `QsModelInfo.context_window` at 0, the context length is the one that the server asked for, or 32768 if it asked for none.
- The buffers of the worker thread, a few rows of scores, are not part of `load_bytes` or `memory_stats`.
- An engine built from a `QsModelVtable` has no options. It refuses `--engine-options`.

## Test and dependents

Run `zig build quickengine-test -Dprecompile-metal=false` in the repository root.

quickengine needs [qslifecycle](../qslifecycle/README.md), [fsopen](../fsopen/README.md), [qsyaml](../qsyaml/README.md), [quickplan](../quickplan/README.md) and [quickcache](../quickcache/README.md). [quickserve](../quickserve/README.md) uses it.
