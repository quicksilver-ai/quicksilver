# quickengine

quickengine turns a language model that you write into an engine: a shared library that a server can load. You write how the model computes the next token. quickengine queues the requests, runs several of them together, picks the tokens and stops at the end.

These words appear below. A *token* is a small piece of text with a number. *Prefill* reads the prompt. *Decoding* produces one new token at a time. For each new token, your model returns one *score* (logit) per token of the vocabulary, and *sampling* picks a token from the scores.

## When to use it

Use it when you have your own model code, in Zig or C, and want [`qsrv`](../quickserve/README.md) to serve it.

Do not use it to run an existing model: it contains no model. It also handles text tokens only. It refuses requests with images, audio, a grammar or a thinking limit.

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
    eos: [1]u32 = .{2},
    prompt: std.ArrayList(u32) = .empty,
    next: usize = 0, // index of the prompt token to predict next
    busy: bool = false,
    generation: u32 = 1,
    logits: []f32 = &.{},
};

const gpa = std.heap.smp_allocator;
const vocab_size = 22; // must match the tokenizer
const eos_token = 2;

fn self(model: *anyopaque) *Echo {
    return @ptrCast(@alignCast(model));
}

/// Makes one token certain: the next prompt token, or the end token after the last one.
fn predict(m: *Echo) qe.QsLogitsView {
    @memset(m.logits, -100);
    m.logits[if (m.next < m.prompt.items.len) m.prompt.items[m.next] else eos_token] = 100;
    m.next += 1;
    return .fromF32(m.logits);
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
    m.logits = gpa.alloc(f32, vocab_size) catch {
        gpa.destroy(m);
        why.* = .refuse(.failed, "out of memory");
        return null;
    };
    info.* = .{
        .name = .of("echo"),
        .version = .of("0.1.0"),
        .vocab_size = vocab_size,
        .context_window = 256,
        .eos = qe.span(u32, &m.eos),
    };
    return m;
}

fn close(model: *anyopaque) callconv(.c) void {
    const m = self(model);
    m.prompt.deinit(gpa);
    gpa.free(m.logits);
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

fn prefill(model: *anyopaque, _: u64, _: qe.Span(u32), _: u32, last: bool, out: *qe.QsLogitsView) callconv(.c) qe.Verdict {
    if (last) out.* = predict(self(model));
    return .ok;
}

fn decodeStep(model: *anyopaque, _: qe.Span(u64), _: qe.Span(u32), out: [*]qe.QsLogitsView) callconv(.c) qe.Verdict {
    out[0] = predict(self(model));
    return .ok;
}

fn memoryStats(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
    out.* = .{};
}

const vtable: qe.QsModelVtable = .{
    .name = .of("echo"),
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
    std.debug.assert(qe.qs_engine_register_model(&vtable) == qe.QS_ENGINE_OK);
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

First [install `qsrv`](../quickserve/README.md#install-it). Then run these commands in the folder that contains `build.zig`:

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
| [`QsLogitsView`](src/model_vtable.zig) | Points to your scores for the next token, as `f32` or `f16`. |
| [`Engine`](src/engine_abi.zig) | The table that a server calls. The library exports it as `qs_engine_v1`. |
| [`Verdict`](src/engine_abi.zig) | Success, or a refusal with a reason. The server shows the reason when it starts or in its error reply. A streamed reply that has started does not show it. |

| Function you write | When it runs |
| --- | --- |
| `probe` | To ask whether your code can run the model in a folder. |
| `load_bytes` | To ask how much memory the model needs. |
| `open`, `close` | Once each, to load and free the model. |
| `alloc_slot`, `free_slot` | At the start and the end of each request. |
| `prefill` | For each part of the prompt. The last part returns scores. |
| `decode_step` | For each new token, for all running requests together. |
| `rewind_slot` | To drop the last tokens of a request. |
| `memory_stats` | To report the memory in use. |
| `draft_step`, `verify_step` | Optional. To guess several tokens per step, write both and set `QsModelInfo.max_draft_tokens` above 0. They run only while one request is decoding, and not if it asked for logprobs. |

`QsModelVtable` has a few more optional functions, for example `trim`, which frees cached memory.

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

`qsrv` looks up `qs_engine_v1` when it loads your library. In the example, the system runs `register` at that moment, so the model is known before `qsrv` opens it.

## Errors and limits

| Message or code | Cause | What to do |
| --- | --- | --- |
| `no quickengine model backend registered` | No model was registered before `open`. | Call `qs_engine_register_model` when the library loads. |
| `no registered model backend claimed this model` | Every `probe` returned false without a reason. | Check the model folder, or correct `probe`. |
| `model reported vocab_size == 0` | `open` did not fill `QsModelInfo.vocab_size`. | Set it in `open`. |
| `model load_bytes (…) exceeds memory_budget (…)` | The model needs more memory than the server allows. | Raise `--memory-budget-mb`, or use a smaller model. |
| `the engine's queue is full` | Too many requests wait: four per slot, but at least 16. | Send the request again later. |
| `QS_ENGINE_ERR_INVALID_ARG` | The `QsModelVtable` has no name, has a name longer than 256 bytes, or was built for another version of quickengine. | Correct `.name`, and build again with this version. |
| `QS_ENGINE_ERR_ALREADY_REGISTERED` | A model with this name exists. | Choose another name. |

- A process can register 64 models, and cannot remove one. Do not unload a library that registered a model.
- The engine has no options of its own. It refuses `--engine-options`.

## Test and dependents

Run `zig build quickengine-test -Dprecompile-metal=false` in the repository root.

quickengine needs [qslifecycle](../qslifecycle/README.md). [quickserve](../quickserve/README.md) uses it.
