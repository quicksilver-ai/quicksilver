---
name: quickserve
description: >-
  Serve language models and diagnose serving issues with `qsrv` (Quickserve):
  auto-discovery of engines/weights/recipes (project-local and user-global
  fallback), OpenAI-compatible HTTP routes, `qsrv recipe show/help`,
  `qsrv kl-eval`, `qsrv bench`, engine options, reasoning/tool-calling flags,
  and startup/HTTP error troubleshooting across macOS and Linux.
---

# Quickserve (`qsrv`) Operating & Troubleshooting Guide

`qsrv` (also linked as `qslv`) is Quicksilver's standalone OpenAI-compatible HTTP server. It pairs a compiled **engine** shared library (exporting `qs_engine_plugin_init_v2`) with a **weight pack** directory (`tokenizer.json` or `tiktoken.model` + weights + chat template).

---

## 1. Core Commands

| Command | What it does |
| --- | --- |
| `qsrv` | Start the OpenAI server on `127.0.0.1:8080` using auto-discovered engine, weights, and recipe |
| `qsrv <engine>` | Start the installed engine of that name (short for `--engine <engine>`), for example `qsrv qwen4` |
| `qsrv --model <dir\|name> [--engine <name\|path>] [--host <ip>] [--port <n>]` | Start with explicit model/engine/bind settings (add `--api-key-file <path>` if exposed behind TLS) |
| `qsrv recipe show [--json]` | Print detected device profile and every resolved serving setting with its source (loads no model) |
| `qsrv recipe help [--json]` | Load the engine library (no weights) and list all engine-declared options with current values |
| `qsrv kl-eval --model <dir> --ref-model <dir> [--engine <path>] [--ref-engine <path>]` | Compare next-token probabilities between candidate and reference engines/weights on a prompt |
| `qsrv bench [--prompts <dir>] [--json <file>]` | Run the standard benchmark cell on macOS and print prefill, decode, TTFT, wall time, hit rate and memory |
| `qsrv --help` | Print all CLI flags and defaults |

---

## 2. Auto-Discovery & User-Global Fallback

When flags are omitted, `qsrv` resolves components in deterministic order:

1. **Store selection**:
   - A folder with a `quickpack.yaml` is a project: `qsrv` uses only its `.quickpack/`. A `.quickpack/` folder or a lock alone does not make a project.
   - In a folder without a `quickpack.yaml`, `qsrv` uses the packages of your user in `$QUICKPACK_HOME/global` (default `~/.quickpack/global`), if that folder has a `quickpack.yaml`. The folders above do not count.
   - `--engine builtin` does not use the packages of your user. Explicit `--engine` and `--model` paths work anywhere without any `qpk` store.
2. **Engine (`--engine`)**:
   - A value containing `/` or ending in `.dylib` or `.so` is loaded as a shared library path (`./libengine.dylib` on macOS, `./libengine.so` on Linux).
   - Any other value selects an installed model package from `.quickpack/models/<name>`.
   - Omitted: picks the project's own engine, else the single installed engine in `.quickpack/models/`.
3. **Weight pack (`--model`)**:
   - Uses explicit directory or installed weight name; otherwise uses the weight named by the active recipe, else the single pack in `.quickpack/weights/`.
4. **Chat template (`--chat-template`)**:
   - Uses explicit file, else the weight pack's template, else `chat_template.jinja` in the engine package.
5. **Recipes**:
   - Selected by matching the detected device profile (`quickdevice`) against recipes in `./recipes/` and the engine package. CLI flags always override recipe values.
   - To customize settings in a project without breaking on engine updates, extend the engine's base recipe in a **new** file name (do not copy/shadow the same filename); see `packages/quickserve/RECIPES.md`.
   - Inspect effective settings before loading weights with `qsrv recipe show`.

---

## 3. HTTP Endpoints & Request Controls

`qsrv` exposes a minimal, deterministic OpenAI-compatible HTTP surface (no built-in TLS — place a TLS reverse proxy in front and set an API key for non-loopback access):

| Route | Behavior |
| --- | --- |
| `POST /v1/chat/completions` | Chat completion (streaming SSE with `"stream": true`, or single JSON response); requires a chat template |
| `POST /v1/completions` | Raw text completion (works even without a chat template) |
| `GET /v1/models` | Lists the currently loaded model |
| `GET /v1/models/{id}` | Describes `{id}` if it matches the loaded model, else `404` |
| `POST /tokenize` | Returns `{"tokens": [...]}` for `{"content": "...", "add_special": true}` |
| `GET /health` | Returns `{"status": "ok"}` (or `503` while draining); never requires the API key |

- **API key**: prefer `--api-key-file <path>`, which reads the key from the first line of a regular file that only its owner can read or write (`chmod 600`). `--api-key <key>` also works, but not together with `--api-key-file`. With a key set, every route except `/health` needs `Authorization: Bearer <key>`.
- **Without a key**: `qsrv` answers `403` to a request from a browser page whose origin is not allowed, and to a request whose `Host` is a name other than `localhost` or an IP address. Requests without an `Origin` header (`curl`, SDKs) to `localhost` or an IP address work. `--allow-origin <origin|host>` stops the `403` for that origin or host name, `--allow-origin null` for pages without a real origin, and `--allow-origin '*'` turns the check off. `qsrv` sends no CORS headers, so a web UI from another origin needs a proxy with the same origin.
- **Reasoning controls**: pass `"reasoning_effort"` (`"low"`, `"medium"`, `"high"`, `"none"`) or `"enable_thinking"` (`true`/`false`); these take precedence over matching keys in `chat_template_kwargs`.
- **Tool calling**: pass `tools` and `tool_choice` (`"auto"`, `"none"`, `"required"`, or a named function). `qsrv` enforces decode-time `tool_gate` and fails closed with `400 unsupported_capability` if the template dialect or engine does not support it.
- **Engine options**: configure in recipe `serve.engine_options` or `--engine-options '{"key": value}'`. Engines exporting `qs_engine_options_schema_v1` are validated pre-load before loading weights.
- **Cancellation & graceful shutdown**: client disconnect / `SHUT_WR` cancels the active request; `SIGINT`/`SIGTERM` once drains active requests (returning `finish_reason: "cancelled"`), twice exits immediately.

---

## 4. Quality Check (`qsrv kl-eval`)

Use `qsrv kl-eval` for fast numerical sanity checks when changing kernels, engines, or quant packs:

```sh
qsrv kl-eval --engine ./libcandidate.so --model ./weights \
  --ref-engine ./libreference.so --ref-model ./weights
```

- Runs reference and candidate sequentially so only one model occupies GPU memory at a time.
- Compares top-k (`--top-k`, default `64`) probabilities plus tail mass over `--tokens` (default `256`, max `1024`) — this is a **lower bound** on full-vocabulary KL divergence, not a substitute for full-vocab KLD evaluation.
- Exit `0` means the comparison completed cleanly (check the reported KL/max-diff values); exit `1` means invalid/incomparable output (e.g., `NaN` or token-ID mismatch).

---

## 5. Fast Troubleshooting Matrix

| Symptom / Status | Likely Cause & Fix |
| --- | --- |
| `no quickengine model backend registered` | No engine found in project/global store — install one (`qpk i github:<owner>/<repo>@<full commit hash>`, see `qpk-simple`) or pass `--engine <path>` |
| `EngineSymbolNotFound` / `InvalidEngineAbi` | Shared library does not export `qs_engine_plugin_init_v2` or was built for a retired ABI — rebuild or inspect with `qpk inspect <lib>` |
| `port 8080 is already in use` | Stop the existing server or pass `--port <n>` |
| `unknown engine option "..."` | Run `qsrv recipe help` to see accepted option names and types |
| `found N … GPUs for backend '…' (…); qsrv cannot yet choose between multiple … GPUs` | Set `ROCR_VISIBLE_DEVICES=0` (or `HIP_VISIBLE_DEVICES=0`) on AMD, or `CUDA_VISIBLE_DEVICES=0` on NVIDIA (add `CUDA_DEVICE_ORDER=PCI_BUS_ID` if the NVIDIA cards differ), or choose another backend (`QUICKSILVER_ENDPOINT=cpu`) |
| `400` on chat request | Missing `model`, invalid parameter, prompt exceeds context length, or unsupported `tool_choice` |
| `401` | Missing or mismatched `Authorization: Bearer <key>` when an API key is set (`--api-key-file` or `--api-key`) |
| `403` | No API key is set, and the request's `Origin` or `Host` is not allowed — set a key or pass `--allow-origin <origin\|host>` |
| `429` / `503` | Engine queue full (`429`) or max connections / server draining (`503`) |
| `501` on `/v1/chat/completions` | No chat template found — pass `--chat-template <file>` or use `/v1/completions` |

Related: `qpk-simple`, `quickpack`, `quicksilver-dev`.
