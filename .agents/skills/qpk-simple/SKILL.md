---
name: qpk-simple
description: >-
  Concise cheatsheet and command-selection rules for simple `qpk` and `qsrv`
  usage (installing, updating, removing, inspecting, and serving packages with
  minimal flags and zero unnecessary `qpk init`). Load when showing or running
  everyday `qpk` / `qsrv` commands instead of verbose multi-step ceremonies.
---

# Simple `qpk` Commands

Default to the **shortest working command**. Do not add `qpk init`, `--kind`, `--no-install`, `--engine`, `--host`, or `--port` unless specifically needed.

## Core Rules

1. **No `qpk init` for everyday use.** Outside a project (no `./quickpack.yaml`), `qpk i`, `qpk approve`, `qpk add`, and `qpk rm` automatically target the user-global store (`~/.quickpack/global`, or `$QUICKPACK_HOME/global`). Outside a local project, `qsrv` also falls back to the user-global store to find installed engines and weights automatically.
2. **Use `qpk init` only for a pinned project** (when a repo needs its own `quickpack.yaml` + `quickpack.lock` isolated from global installs).
3. **Omit flags that are auto-detected:**
   - Omit `--kind` — `qpk` reads `package.kind` from the package's `quickpack.yaml` (only needed with `--no-install`).
   - Omit `--endpoint` — `quickdevice` auto-probes the host GPU (`metal`, `cuda`, `rocm`, `cpu`).
   - Omit `--engine <name>` in `qsrv` — auto-selected when one model engine is installed; pass `--engine <name>` only when >1 engine is installed, or `--engine builtin` to force builtin.
   - Omit `--model` in `qsrv` — auto-selected when a single weight pack is installed or bound via `serve.weight`; pass `--model <dir|name>` otherwise.

## Minimal Workflows

### Install & run a published prebuilt engine (2 commands)
```sh
qpk i github:quicksilver-ai/qwen4
qsrv --model /path/to/model
```
*(If weights are installed via `qpk` or bound in the recipe, just `qsrv`.)*

### Install & run from source / commit (3 commands)
Source builds require one-time build approval for non-TTY/scripted runs:
```sh
qpk approve github:quicksilver-ai/qwen4@<commit-or-tag>
qpk i github:quicksilver-ai/qwen4@<commit-or-tag> --allow-builds
qsrv --model /path/to/model
```
*(On an interactive TTY, `qpk i github:...` prompts `[y/N]` directly, so `qpk approve` can be skipped.)*

### Install first-party tools (`qsrv`, `quickdevice`)
```sh
qpk i qsrv
qpk i quickdevice
```

### Install / remove optional weights
```sh
qpk i --weight <name>
qpk rm --weight <name>
```

### Install bundled agent skills
```sh
qpk skill list
qpk skill install --dev            # install dev, kernel, and perf skills globally
qpk skill install --all --local    # install all skills into ./.agents/skills/
```

## Quick Reference

| Task | Shortest command |
| --- | --- |
| Install package (prebuilt or interactive TTY) | `qpk i <spec>` |
| Install from source (non-interactive / CI) | `qpk approve <spec> && qpk i <spec> --allow-builds` |
| Install from local folder | `qpk i path:../pkg` |
| Install backend plugin | `qpk i backend:metal` / `qpk i backend:cuda` |
| Update installed packages | `qpk update [name]` |
| Remove package | `qpk rm <name>` |
| List installed packages | `qpk ls` |
| Verify hashes bit-for-bit | `qpk verify` |
| Show resolved entrypoint / ABI | `qpk resolve <name>` / `qpk inspect <name>` |
| List / install bundled agent skills | `qpk skill list` / `qpk skill install --dev` |
| Inspect active device & recipe | `qsrv recipe show` |
| Start OpenAI server | `qsrv [--model <dir\|name>]` |
| Create an isolated local project | `qpk init [name]` |
| Clean unused cached store entries | `qpk store gc` |

## Common Traps to Avoid

- **Do not pass `--no-install` + `--kind`** unless explicitly separating manifest editing from installation.
- **Do not run `qpk init` just to run `qsrv`** — install globally and let `qsrv` resolve from `~/.quickpack/global`.
- **Clean source trees for `path:` installs**: `qpk` scans everything inside a `path:` directory, so exclude `.zig-cache/`, `zig-pkg/`, and `zig-out/` or `qpk scan` will flag test fixtures in dependencies.
- **For deep supply-chain audits, adapters, patching, or publishing**, use the full `quickpack` skill (`qpk skill print`).
