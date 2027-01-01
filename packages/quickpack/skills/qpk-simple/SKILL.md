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

## Install `qpk` and `qsrv`

Install `qpk` 0.7.0 or newer as the [quickpack README](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickpack/README.md#install) shows. Then `qpk i qsrv` installs the ready-built, signed `qsrv`.

A package from `quicksilver-ai` without a signed release needs a full commit hash.

## Workflows

### Install an engine and serve a model

```sh
qpk i qwen4
qsrv qwen4
```

This needs qpk 0.7.3, qsrv 0.1.3 and qwen4 0.2.0, or newer. `qpk i qwen4` installs the newest signed, ready-built release, so nothing is built, and writes a version range such as `^0.2.0` into `quickpack.yaml`. `qpk update` keeps qwen4 0.1.x below 0.2.0. To change to 0.2.0, run `qpk update qsrv`, then `qpk add github:quicksilver-ai/qwen4@^0.2.0`.

If no model pack is installed, `qsrv qwen4` offers the largest one that fits the memory: answer `y` to download it. Before that question, qsrv 0.1.3 shows a list of recipes: press Enter for the default. qsrv 0.1.4 and newer take the recipe that fits and do not ask. Without a terminal, it prints the install command and stops. To use a pack that you already have, add `--model <model folder>`. The [qwen4 README](https://github.com/quicksilver-ai/qwen4/blob/v0.2.0/README.md#get-a-model-pack) names the model packs.

A package without a signed release is built from source. On a terminal, `qpk i` asks once whether it may build it. In a script, approve first:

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
| Install a package that qsrv.ai lists by name | `qpk i <name>` (qpk 0.7.1 or newer; 0.7.2 or newer for a publisher that must sign, such as `qwen4`) |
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
