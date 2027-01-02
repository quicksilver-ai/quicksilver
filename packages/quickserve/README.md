# quickserve

quickserve is a server for language models, and `qsrv` is its command. It loads one model and answers HTTP requests in the format of the OpenAI API. An existing OpenAI client works with it if the client uses only chat, text completion and the model list.

## When to use it

Use it to serve a model on your own machine. You need two things:

- An **engine**: the shared library that runs the model on your GPU.
- A **weight pack**: a folder with the weights of the model, its `tokenizer.json` and usually a chat template. Instead of `tokenizer.json` it can have `tiktoken.model`, if `tokenizer_config.json` beside it has `pretokenize_regex` and `added_tokens_decoder`.

Do not use it in these cases:

- You have a weight pack but no engine for it. `qsrv` contains no model code of its own.
- You need several models in one process, or audio.
- You need images, and your engine does not support them. The start line of `qsrv` then has no `images` in `caps=`.

`qsrv` has no TLS (encrypted connections). If clients connect over a network, put a proxy with TLS in front of it and set `--api-key`.

## Install with qpk

First [install `qpk`](../quickpack/README.md#install) 0.7.0 or newer. Then install the ready-built, signed `qsrv`:

```sh
qpk install qsrv
. "$HOME/.local/bin/qpk-env"
qsrv --help
```

The release runs on macOS (Apple silicon) and Linux (x86-64 and arm64), and you do not need Zig for it. `qpk` checks the signature and the archive before it unpacks anything. Outside a project, it links the commands `qsrv` and `qslv` into `~/.local/bin`. They are two names for the same program. The second command puts `~/.local/bin` on `PATH` in this terminal, if it is not there yet; new terminals have it already. In fish, run `source "$HOME/.local/bin/qpk-env.fish"` instead.

You can also build `qsrv` from source in your own project. For this you need `qpk` 0.7.8 or newer, Zig 0.17.1 and a project that `qpk init` made. `qpk` downloads the source of one commit and the tokenizer code. It does not run the build for you. Replace `<commit>` with a full commit, for example `2163a84879a62eb871c5ed23903233cae371684e`, the commit of `qsrv` 0.1.8. We tested these steps with that commit on a Mac, not on Linux.

```sh
qpk add github:quicksilver-ai/quicksilver//packages/quickserve@<commit>
cd .quickpack/libs/quickserve
zig build -Doptimize=ReleaseFast
```

The program is `zig-out/bin/qsrv` in that folder. The next `qpk install` can replace the folder, so copy the program to another place.

To install an engine and weights for `qsrv` with `qpk`, see [With a real model](#with-a-real-model).

## Build from source

You need Zig 0.17.1. Run these commands in the repository root, in this order. The second one downloads the tokenizer code from GitHub. The last one lets your shell find `qsrv`.

```sh
zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
./scripts/quicktok/fetch-adapter.sh
zig build qsrv -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

## Example

You can try the server without a GPU. First follow the [quickengine example](../quickengine/README.md#example). It creates a project folder with an engine named `echo`, which repeats the prompt, and a weight pack named `model`. Run this command in that project folder. On Linux, use `libecho.so`.

```sh
qsrv --engine ./zig-out/lib/libecho.dylib --model ./model --api-key secret
```

`qsrv` prints several lines. These two matter:

```text
qsrv: start model=./model context=256 max_concurrent=1 max_connections=1024 caps=penalties,logit_bias,logprobs,tool_gate
qsrv: start listening=127.0.0.1:8080
```

Send a chat request from another terminal:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Authorization: Bearer secret' -H 'Content-Type: application/json' \
  -d '{"model":"echo","messages":[{"role":"user","content":"Hello world"}],"temperature":0}'
```

The reply is one line. It is wrapped here, and `created` will differ:

```json
{"id":"chatcmpl-1","object":"chat.completion","created":1798167318,"model":"echo",
 "choices":[{"index":0,"message":{"role":"assistant","content":"Hello world"},"logprobs":null,"finish_reason":"stop"}],
 "usage":{"prompt_tokens":7,"completion_tokens":7,"total_tokens":14}}
```

With `"stream": true`, the reply arrives as server-sent events and ends with `data: [DONE]`. Press Ctrl-C to stop the server.

An API key is optional. Prefer `--api-key-file <path>`, which reads the key from the first line of a regular file readable and writable only by its owner (`chmod 600`); `--api-key <secret>` also remains available (the two options cannot be used together). With a key set, each request except `/health` must send `Authorization: Bearer <key>`. Without a key, `qsrv` refuses (`403`) a request from a browser page whose origin is not listed with `--allow-origin`, and a request whose `Host` is a name other than `localhost` or an IP address. Requests without an `Origin` header (`curl`, SDKs) to an IP address or `localhost` work as before. `--allow-origin <origin|host>` only stops the `403` refusal (for example for a host name such as `host.docker.internal` or a webview); `qsrv` sends no CORS headers, so a page from another origin still cannot read the answer and a web UI needs a proxy with the same origin. `--allow-origin null` allows every page without a real origin. Setting a key (`--api-key-file` or `--api-key`) or passing `--allow-origin '*'` turns both checks off.

### With a real model

Install an engine for your user with [`qpk`](../quickpack/README.md), then start it by its name. For example, the Qwen4 engine runs on a Mac with an M5-family chip and macOS 27.2 or newer:

```sh
qpk install -g qsrv
. "$HOME/.local/bin/qpk-env"
qpk install -g qwen4
qsrv qwen4
```

This needs `qpk` 0.7.3, `qsrv` 0.1.3 and `qwen4` 0.2.0 or newer. `qwen4` 0.2.0 does not start with an older `qsrv`, so install `qsrv` first, as shown. If you already have an older `qsrv`, run `qpk update -g qsrv` first. If you have `qwen4` 0.1.x, `qpk update` stays below 0.2.0, so run `qpk add -g github:quicksilver-ai/qwen4@^0.2.0` once. The second command puts `~/.local/bin`, where `qpk` links `qsrv`, on `PATH` in this terminal. `qpk install -g qwen4` installs the signed, ready-built engine. `qsrv qwen4` starts it with the recipe for your computer. The start line names the recipe. To use another one, pass `--recipe <name>`, as [RECIPES.md](RECIPES.md) describes.

The engine names its weight packs, from the largest to the smallest. If none of them is installed, `qsrv` offers the first one that fits the memory of your computer, with its size. If you answer `y`, it runs `qpk install -g --weight <pack>` and then starts. Without a terminal, it prints that command and stops. If no pack fits, it stops and says how much memory the smallest pack needs. The next start finds the pack and does not ask for it again. To use another pack, pass `--model <pack>`. The [qwen4 README](https://github.com/quicksilver-ai/qwen4#get-a-model-pack) describes the packs.

The word after `qsrv` is the name of an installed engine. It chooses the engine if you installed several. If no engine has that name, `qsrv` lists the installed engines and the `qpk install` command for the name. The word is the same as `--engine <name>`, and you cannot pass both.

In a project folder, install the engine without `-g`, and run `qsrv` in that folder. It finds the engine and the pack by itself.

## Commands

| Command | What it does |
| --- | --- |
| `qsrv` | Starts the server, by default on `127.0.0.1:8080`. |
| `qsrv <engine>` | Starts the server with the installed engine of that name, for example `qsrv qwen4`. It is a short form of `qsrv --engine <engine>` and takes the same options. If several engines are installed, the name chooses one. |
| `qsrv recipe show` | Prints the detected device and every setting with its source. It loads no model. `--json` prints JSON. On a machine with several GPUs of the chosen maker, it exits with status 1 and the multi-GPU message below. |
| `qsrv recipe help` | Lists the engine's own options, with the value that each one has now. It loads the engine library, but no model. `--json` prints JSON. |
| `qsrv check-abi [--engine <pkg\|path>] [--json]` | For authors of model engines. Checks that `qsrv` can use the engine library: its functions, option list and recipes, and that it refuses a model folder without a model and bad options with a reason. It needs no weights and starts no server. A plugin that crashes or hangs is a failed check. The exit code is 0 if no check failed, 1 if one failed and 2 for wrong usage. It generates no tokens, so it does not test requests. It does not show whether the engine used the GPU before it refused, or that bad options were the reason for a refusal. With a library path it skips the recipes, because it does not know the package. |
| `qsrv bench [--prompts <dir>] [--json <file>]` | Runs the shared test harness's standard cell on the model, by the harness's method: a fresh server for each run, one unmeasured run per prompt, then each prompt twice after the machine cools to 40 °C. It prints prefill, decode, TTFT, wall time, hit rate and peak memory for each prompt and their average, and writes every run to `bench.json`. The built-in prompts are the harness's three standard prompts (`src/bench_prompts/`). A folder of your own needs `order.txt`, `SHA256SUMS` and one JSON chat request per file. macOS only for now. Compare `qsrv bench` numbers only with each other: on the same build its first token came about 22 ms later than under the shared harness, so prefill reads about 2.4 % lower for a prompt of about 17.7K tokens (#1763); speed decisions use the harness. |
| `qsrv kl-eval --model <dir> --ref-model <dir>` | Shows how far a changed engine or weight pack moves the next-token probabilities. See [Compare two models](#compare-two-models). |
| `qsrv --help` | Lists every option. |

| Route | What it does |
| --- | --- |
| `POST /v1/chat/completions` | Answers a chat. It needs a [chat template](#how-it-works). |
| `POST /v1/completions` | Continues a text. |
| `GET /v1/models` | Names the loaded model. |
| `GET /v1/models/{id}` | Describes the loaded model, if `{id}` is its name. Another name gets status 404. |
| `POST /tokenize` | Returns the token ids of the text in `content` as `{"tokens":[…]}`. `add_special` (default `true`) adds the special tokens of the tokenizer. |
| `GET /health` | Returns `{"status":"ok"}`, or status 503 while the server stops. It never asks for the API key. |

A `/v1/completions` request with `"echo": true` and `"logprobs"` of 1 or more lists the prompt tokens first in `logprobs`. If the `caps=` of the start line names `prompt_logprobs`, `qsrv` 0.1.5 and newer give them their `token_logprobs` and `top_logprobs`, except the first prompt token. Otherwise, and for the first token, these values are `null`.

A chat request can name how much the model thinks: `"reasoning_effort"` (for example `"low"`, `"high"` or `"none"`) and `"enable_thinking"` (`true` or `false`). `qsrv` gives them to the chat template in the words that it knows. They win over the same names in `chat_template_kwargs`, which go to the template as they are. Without any of them, the template decides. A request that names no effort gets the template's default, also with `"enable_thinking": true`. For Qwen3.8 and Muse 1.5 this is their highest effort, and `"reasoning_effort"` shortens it.

### JSON output

A chat request can ask for JSON with `response_format`, as in the OpenAI API. This needs an engine with the capability `grammar`: the start line of `qsrv` then has `grammar` in `caps=`. Another engine gives status 400.

- `{"type":"json_object"}`: the answer is any JSON object.
- `{"type":"json_schema","json_schema":{"name":"…","schema":{…}}}`: the answer follows the schema. `qsrv` always enforces it, also with `"strict": false`.

Describe the format in your prompt too. `qsrv` does not show the schema to the model, it only stops the model from leaving it.

`qsrv` never ignores a part of the schema that it cannot enforce. It answers with status 400 and names the part. Today these are, for example, `pattern`, `format`, `minimum`, `maximum`, `allOf`, and a union of two objects. A value that can also be `null` works. The [quickgrammar README](../quickgrammar/README.md#which-schemas-work) has the whole list.

The thinking of the model is free text, and the JSON starts after it. If the answer reaches `max_tokens`, the JSON is cut off and `finish_reason` is `length`. One of your `stop` strings can cut it off too. `tools` together with JSON output is refused.

### Compare two models

`qsrv kl-eval` is a quick check for authors of engines, kernels and weight packs. It runs a reference and then a candidate on the same short prompt and compares their next-token probabilities at every position.

```sh
qsrv kl-eval --engine ./libnew.dylib --model ./model --ref-engine ./libold.dylib --ref-model ./model
```

**The result is not the KLD that is published for weight packs. Do not quote it next to that number.** The published number covers a whole test text and the full vocabulary. `kl-eval` reads 256 tokens (`--tokens`, at most 1024) and compares the reference's 64 most probable tokens (`--top-k`) one by one and all others as one group. Its KL divergence is therefore a lower bound: the full one can be higher, never lower.

- Without `--ref-engine`, the reference uses the engine of `--engine`. `--variant` and `--engine-options` apply to the candidate, `--ref-variant` and `--ref-engine-options` to the reference.
- The two servers run one after the other, so only one model is in memory at a time.
- The prompt is the start of the first built-in `qsrv bench` prompt, or of your `--prompt-file`.
- `--json` prints JSON. `--out <file>` writes it to a new file.
- Exit code 0 means that the comparison ran, not that the candidate is good. There is no pass limit. If the two sides cannot be compared, for example because of a NaN or different token ids, `kl-eval` prints the reason and no numbers, and ends with exit code 1.
- The engine must return the logits of every prompt position. One that returns only the last position is refused.
- The logits are written to a private folder in `/tmp`, up to about 1 GB for each side with 1024 tokens and a vocabulary of 262,144. The folder is removed at the end, also after an error or Ctrl-C.

## How it works

```mermaid
flowchart LR
    client[Client] -->|HTTP| server[qsrv]
    server -->|text| tok[quicktok]
    tok -->|tokens| engine[Engine]
    engine -->|new tokens| server
    recipe[Recipe for this device] -->|settings| server
```

**Engine.** `qsrv` uses the library or package in `--engine`. A value that contains `/` or ends in `.dylib` or `.so` is a library file. `qsrv` refuses a file name without `/` with `EngineLoadFailed` and never searches the system's library folders, so write a file in the current folder as `./libengine.dylib`. Any other value is the name of a package in `.quickpack/models/`. Without this option, it uses the engine that the project itself builds, and then the one in `.quickpack/models/`. The library must export `qs_engine_plugin_init_v2`, as every library built with quickengine does. `qsrv` also accepts a library that exports only `mlx_serve_engine_v1`.

**Weight pack.** `qsrv` uses the folder or package in `--model`. Without this option, it uses the one that the recipe names, and then the one in `.quickpack/weights/`.

If several of them fit, `qsrv` asks you on a terminal. In a script it stops and lists them. A weight that an installed weight pack names as its dependency, such as a table that several packs share, does not count.

**Packages of your user.** In a folder without a `quickpack.yaml`, `qsrv` uses the packages that `qpk install <package>` installed for your user, and prints their folder. The folders above do not count. In a project, only its own packages count. `--engine builtin` does not use the packages of your user.

**Chat template.** It turns the messages of a chat into the text that the model reads. `qsrv` uses the file in `--chat-template`. Without this option, it uses the template of the weight pack, and if the pack has none, the file `chat_template.jinja` of the engine package. The start line `chat template: …` says which one it uses. `qsrv` has no template of its own.

**Recipe.** A recipe is a YAML file with settings for one kind of device, for example the context length. `qsrv` picks the recipe that fits the computer. Recipes come from the engine package and from the folder `recipes/` of your project. A command option replaces the value from a recipe. [RECIPES.md](RECIPES.md) shows how to write one and lists every setting.

`qsrv recipe show` prints each value and where it comes from.

`context` is a request to the engine. An engine that reports its own context length keeps that one. `qsrv` prints the length in use when it starts.

**Engine options.** Set them in a recipe under `serve.engine_options`, or with `--engine-options '{"name":value}'`. `qsrv recipe help` lists them if the engine declares them. `qsrv` then checks names and values before it loads the tokenizer or the model. An engine that declares no list checks them itself when it opens the model. The start line `settings:` lists the engine options, the context and the number of requests that do not have their default, each with the recipe or option that set it. If the engine refuses one of them, the message names that place too.

## Errors and limits

When the server does not start:

| Message | What to do |
| --- | --- |
| `failed to open builtin engine … no quickengine model backend registered` | `qsrv` found no engine. Install one, or pass `--engine`. |
| `engine '…' is not installed (installed here for backend '…': …); run …` | The name after `qsrv` or `--engine` is not an installed engine. Correct it, or run the command in the message. |
| `failed to open engine '…' … no quickengine model backend registered` | The library registered no model when it was loaded. See the [quickengine README](../quickengine/README.md#errors-and-limits). |
| `failed to open engine '…' (InvalidEngineAbi): legacy qs_engine_v1 ABI is removed; …` | The engine was built with an older version of Quicksilver. Install or build a newer one. |
| `failed to open engine '…' (EngineSymbolNotFound)` | The file is a library, but not an engine. Check the path. |
| `engine '…' needs macOS … or newer (this machine runs macOS …)` | The engine library was built for a newer macOS. `qsrv` checks this before it loads the library. Update macOS, or use an engine built for this version. |
| `failed to open engine '…' (…)` followed by `qsrv: dlopen: …` | The system could not load the library. The second line gives the reason. |
| `port 8080 is already in use …` | Stop the other server, or pass `--port <port>`. If you have just stopped a `qsrv`, try again after about 30 seconds. |
| `no --model specified and no '.quickpack/' store found` | Pass `--model <dir>`, start `qsrv` in a `qpk` project, or install a model for your user with `qpk install`. |
| `cannot find your own packages: QUICKPACK_HOME (or HOME) must be a full path without '..'` | Set the variable to a path that begins with `/`. |
| `weight directory '…' is missing tokenizer.json` | Add the file `tokenizer.json` of the model to the weight pack. |
| `weight directory '…' has no tokenizer: …` | The folder has none of `tokenizer.json`, `tiktoken.model` and a `.gguf` file. If its download was interrupted, download the model again. Otherwise add the tokenizer file of the model to the weight pack. |
| `tiktoken.model needs …` | `tokenizer_config.json` does not say how to use `tiktoken.model`. Add the `tokenizer.json` of the model to the weight pack. |
| `the model has no chat template …` | `qsrv` runs, but chat requests get the status 501. Start it with `--chat-template <file>`, or use `/v1/completions`. |
| `failed to open the chat template 'chat_template.jinja' of the engine package '…'` | The file is there, but `qsrv` cannot use it. Report it to the author of the engine. Until then, pass `--chat-template <file>`. |
| `unknown engine option "…"; the engine accepts: …`, `engine option "…" must be …` | Correct the option. The end of the message says which recipe or option set it. |
| `engine '…' has an invalid option list …` | The engine library is faulty. Report it to its author. |
| `qs_engine_v2: unsupported Open.options_json key` | The engine has no option of that name. Remove it from `--engine-options`, or from `engine_options` in the recipe. |
| `found N <maker> GPUs for backend '…' (…); qsrv cannot yet choose between multiple <maker> GPUs …` | Pick one GPU with the vendor's visibility variable: `ROCR_VISIBLE_DEVICES=0` (or `HIP_VISIBLE_DEVICES=0`) on AMD, or `CUDA_VISIBLE_DEVICES=0` on NVIDIA (also set `CUDA_DEVICE_ORDER=PCI_BUS_ID` if the NVIDIA cards differ). Or choose another backend (for example `QUICKSILVER_ENDPOINT=cpu`). |

When a request fails, the body contains an `error` object with a message:

| Status | Cause |
| --- | --- |
| 400 | The `model` field is missing, a parameter is wrong, `n` is not 1, the engine or `qsrv` cannot do the `response_format` of a chat (see [JSON output](#json-output)), or the request has more tokens than the context holds. Also a malformed request line, header or chunked body, or a body that ends before its `Content-Length`. For these HTTP faults, `qsrv` closes the connection. |
| 401 | The API key is missing or wrong. |
| 403 | Without a key (`--api-key-file` or `--api-key`): the request's `Origin` or `Host` is not allowed. See `--allow-origin`. |
| 404 | The `model` field does not name the loaded model, or the route does not exist. |
| 405 | The route does not accept this HTTP method. |
| 408 | The request line and headers were not complete 30 seconds after their first byte arrived, the body stopped for more than 60 seconds, or the whole body took more than 10 minutes. `qsrv` closes the connection. A new connection that sends nothing for 30 seconds, or a kept-alive connection that sends no next request for 60 seconds, is closed without a response. |
| 413 | The body is larger than `--max-body-bytes` (default 4 MiB), or the request exceeds the per-request memory limit (`--request-memory-mb`, default 512 MiB). |
| 417 | The `Expect` header has a value other than `100-continue`. |
| 429 | The queue of the engine is full, or waiting requests have reached the total request memory limit (`--request-memory-total-mb`, default 1024 MiB; half of that is reserved for requests still sending their body). Each engine sets its own queue limit. The response includes `Retry-After: 1`; send the request again later. There is no server-side time limit for waiting in the queue. |
| 431 | The request line and headers do not fit in 16 KiB. `qsrv` closes the connection. |
| 500 | The engine failed, the server ran out of memory, or a forced `tool_choice` was not fulfilled (`tool_choice_unfulfilled`). |
| 501 | Neither the weight pack nor the engine package has a chat template. Pass `--chat-template <file>` or use `/v1/completions`. |
| 503 | The server is stopping, or more than `--max-connections` clients are connected. Without `--max-connections`, the limit is at least 1024 (or `max_concurrent + 256` if higher), clamped to the process's open-file limit (`RLIMIT_NOFILE`), and is printed on the `qsrv: start model=…` line. `qsrv` requests the largest `listen()` queue the OS allows; on macOS the kernel caps it with `kern.ipc.somaxconn` (128 by default — `qsrv` does not change system settings). |

If `qsrv` cannot read the whole body of a request, it sends the error and closes the connection.

If a client takes none of the bytes that wait for it for 60 seconds, `qsrv` cancels the request and closes the connection. This limit does not run while the model works, and a slow client that still takes bytes is not cut. The exception is a client that reads less than about 10 KB per second of an answer that is larger than the socket buffers: the system reports its progress too rarely. After the last answer on a connection, `qsrv` reads and discards what the client still sends, until the client closes or sends nothing for 2 seconds, but for at most 10 seconds and 64 MiB. A client that sends a large body can therefore still read the error.

A stream that has nothing to send for 15 seconds, for example during a long tool call, gets the comment line `: keep-alive`, so that a proxy does not close it. Clients of server-sent events ignore comment lines. If a streamed request fails after it has started, the last event has the `finish_reason` `error` and no message, and the connection is closed. If the engine cancels a request, the reply has the `finish_reason` `cancelled`, with and without streaming. A tool call that the model had finished is still sent, and other text stays in `content`. A graceful stop of the server cancels running requests the same way, so their streams also end with `cancelled`.

`qsrv` cancels an in-flight request if the client closes or half-closes (`shutdown(SHUT_WR)`) its TCP connection while waiting for generation (matching nginx). `GET` and `HEAD` requests with a non-empty body or `Transfer-Encoding: chunked` are refused and close the connection. Pressing Ctrl-C once starts a graceful drain: idle connections close at once, and running requests are cancelled and have 10 seconds to write the end of their answer. If something still hangs 15 seconds after the signal, for example the engine, `qsrv` ends with exit code 1. A second `SIGINT` or `SIGTERM` exits immediately (`130` / `143`).

`qsrv` passes `tools` to the chat template, parses tool calls from recognized template dialects into OpenAI `tool_calls` (streaming and non-streaming, including `parallel_tool_calls`; Muse/Inkling channel-framed replies buffer until end-of-stream when `tools` are active), leaves unknown templates as plain text (reported in `qsrv: start tool_calls=off (unknown template)`), and supports `tool_choice: "auto" | "none" | "required"` and named functions (enforcing decode-time `tool_gate` and failing closed with `400 unsupported_capability` when the template dialect has no known tool-call opener or the engine lacks `Caps.tool_gate`). With a named function, calls to other functions are left out of the reply.

## Test and dependents

[Build from source](#build-from-source) first. The tests need the downloaded tokenizer code, but no GPU.

```sh
zig build quickserve-test -Dprecompile-metal=false
zig build quickserve-quicktok-test -Dprecompile-metal=false
```

The second command runs the HTTP tests with the real tokenizer.

One more test needs a GPU, a real engine and two different packs of one model. It runs `qsrv kl-eval` on them and checks the report, not the size of the difference:

```sh
KL_TEST_ENGINE=<library> KL_TEST_REF_PACK=<folder> KL_TEST_PACK=<folder> \
  zig build qsrv-kl-eval-packs-test -Dprecompile-metal=false
```

quickserve needs [quickengine](../quickengine/README.md), [quicktok](../quicktok/README.md), [quickstream](../quickstream/README.md), [quickdevice](../quickdevice/README.md), [quickpack](../quickpack/README.md) and the small packages in the [package overview](../README.md). No other package needs it.

[docs/ENVIRONMENT.md](../../docs/ENVIRONMENT.md) lists the environment variables.
