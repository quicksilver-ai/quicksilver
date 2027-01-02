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

You need Zig 0.17.1, [`qsrv`](../quickserve/README.md#build-from-source) and [`qpk`](../quickpack/README.md#install) 0.7.1 or newer. Run this in an empty folder:

```sh
qpk init --template model-zig echo
zig build
qsrv --engine ./zig-out/lib/libecho.dylib --model ./model --api-key secret
```

The first `zig build` downloads Quicksilver, about 10 MB. These files matter most:

| File | What it has |
| --- | --- |
| `src/model.zig` | The model. Replace its functions with your own. |
| `src/engine.zig` | The function `register`, which makes the model known when a server loads the library. |
| `model/` | A tokenizer with 22 tokens, a chat template and `config.json`. |

The templates `model-c` and `model-cpp` make the same engine with the model in `src/model.c` or `src/model.cpp`.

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

Everything passed in `Request` to `submit` (including `prompt` and `media` bytes) is valid only during the `submit` call; copy any data your engine keeps after `submit` returns.

An engine with its own runtime takes the module `quickengine_abi` ([src/abi.zig](src/abi.zig)) in place of `quickengine`. It has the types of the interface, the option list and the sampler, but not the runtime. Do not use both in one program: they share their files, and Zig refuses that.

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
