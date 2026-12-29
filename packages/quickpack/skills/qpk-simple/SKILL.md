---
name: qpk-simple
description: >-
  Short commands for everyday `qpk` and `qsrv` use: install, update, remove
  and inspect packages, and serve a model, with as few flags as possible and
  no `qpk init` when it is not needed. Load when you show or run everyday
  `qpk` or `qsrv` commands.
---

# Simple `qpk` Commands

Use the shortest command that works. Add `qpk init`, `--kind`, `--no-install`, `--engine`, `--host` or `--port` only when the task needs them.

## Rules

1. **No `qpk init` for everyday use.** In a folder without a `quickpack.yaml`, `qpk i <spec>`, `qpk add`, `qpk approve <spec>` and `qpk rm <name>` use the packages of your user, in `$QUICKPACK_HOME/global` (default `~/.quickpack/global`). In such a folder, `qsrv` also uses the packages of your user. The folders above do not count.
2. **`--weight`, `--frozen` and `--offline` do not switch to your user's packages by themselves.** Outside a project, add `-g`: `qpk i -g --weight <name>`.
3. **Use `qpk init` only for a project** that needs its own `quickpack.yaml` and `quickpack.lock`.
4. **Omit flags that `qsrv` can work out:**
   - `--engine`: `qsrv` takes the single installed engine. Pass `--engine <name>` when more than one is installed.
   - `--model`: `qsrv` takes the weight that the recipe names, or the single installed weight pack. Otherwise pass `--model <folder>`.

## Before the first releases

qpk 0.7.0 and `qsrv` 0.1.0 are not published yet. Until they are, build `qpk` and `qsrv` from a Quicksilver checkout, as the [quickserve README](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickserve/README.md#build-from-source) shows. `qpk i qsrv` does not work before the `qsrv` release.

A package from `quicksilver-ai` without a signed release needs a full commit hash.

## Workflows

### Install an engine and serve a model

```sh
qpk i github:quicksilver-ai/qwen4@<full commit hash>
qsrv --model <model folder>
```

On a terminal, `qpk i` asks once whether it may build the engine. In a script, approve first:

```sh
qpk approve github:quicksilver-ai/qwen4@<full commit hash>
qpk i github:quicksilver-ai/qwen4@<full commit hash> --allow-builds
```

### Install or remove an optional weight pack

```sh
qpk i -g --weight <name>
qpk uninstall -g --weight <name>
```

In a project, leave out `-g`.

## Quick reference

| Task | Command |
| --- | --- |
| Install a package | `qpk i <spec>` |
| Install with a build, in a script | `qpk approve <spec>`, then `qpk i <spec> --allow-builds` |
| Install from a local folder | `qpk i path:../pkg` |
| Install a backend plugin | `qpk i backend:metal` |
| Install `quickdevice` | `qpk i quickdevice` |
| Update packages | `qpk update [name]` |
| Remove a package | `qpk rm <name>` |
| List packages | `qpk ls` |
| Check installed files against the lock | `qpk verify` |
| Show a package's entry point or exports | `qpk resolve <name>`, `qpk inspect <name>` |
| Show the device and each serving setting | `qsrv recipe show` |
| Start the server | `qsrv [--model <folder>]` |
| Create a project | `qpk init [name]` |
| Remove unused store entries | `qpk store gc` |
| List or install the bundled skills | `qpk skill list`, `qpk skill install <name>` |

For supply-chain checks, adapters, patches and publishing, load the `quickpack` skill (`qpk skill print`).
