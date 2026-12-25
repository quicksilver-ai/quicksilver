# quickpack

quickpack is the package manager of Quicksilver, and `qpk` is its command. It installs the parts that a project needs, such as a GPU backend, an engine or the weights of a model. A lock file makes sure that every copy of the project gets the same files.

If you know `npm` or `cargo`: `quickpack.yaml` is the list of what you want, `quickpack.lock` holds the exact versions, and `.quickpack/` holds the files.

## When to use it

Use it to set up a project for [`qsrv`](../quickserve/README.md), or to publish an engine, a kernel or weights that others install.

It is not a general package manager for Zig or C libraries. It installs files and runs their build commands, but it does not change your `build.zig`.

## Build it

You need Zig 0.17.1. Run this in the repository root:

```sh
zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

[QUICKPACK-SUPPORT.md](../../docs/QUICKPACK-SUPPORT.md) describes how to install and check a released version.

## Example

This example needs no network. Run it in an empty folder outside the repository.

First make a small package. A package is a folder with a `quickpack.yaml`. Run `mkdir hello` and save this file:

```yaml
# hello/quickpack.yaml
package:
  name: hello
  version: 0.1.0
  kind: lib
  license: MIT
```

Then make a project next to it and add the package. `qpk init` writes into the current folder.

```sh
$ mkdir my-app && cd my-app
$ qpk init my-app
qpk: initialized 'quickpack.yaml' and '.quickpack/'

$ qpk add path:../hello
qpk: device apple10 "Apple M5 Max" (probed), backend metal; target metal/macos/arm64
qpk: installing [libs] hello (path, endpoint=metal)...
qpk: installed hello -> .quickpack/libs/hello (sha256=4263d90229d4e0c1)
qpk: done (1 package(s) installed, wrote quickpack.lock)
qpk: added 'hello' to quickpack.yaml

$ qpk tree
my-app -> hello@0.1.0  .quickpack/libs/hello [local snapshot]

$ qpk verify
qpk verify: OK   hello (4263d90229d4e0c1)
qpk verify: all 1 package(s) verified bit-for-bit.
```

The line about the device names your own computer. Later outputs on this page leave it out. `endpoint` is the name of the backend that `qpk` installs for.

## What you can add

| You write | You get |
| --- | --- |
| `backend:metal`, `backend:cuda` | A Quicksilver [GPU backend](../backends/README.md). |
| `hf://org/model` | The weights of a model from Hugging Face. |
| `github:owner/repo` | A package from GitHub. |
| `git:https://host/repo.git` | A package from another Git server. |
| `https://host/file.tar.gz#sha256=…` | A file or an archive. The SHA-256 is required, and `http://` is refused. |
| `path:../folder` | A package on your computer. `qpk` copies it. |

Add `//folder` for a package inside a larger repository. Add `@version` for one version or a range of versions, except with `https:` and `path:`. `qpk --help` shows every form.

`qpk add` only downloads. If a package has a build command, run `qpk install` afterwards to build it. Every `backend:` package has one.

## Commands

| Command | What it does |
| --- | --- |
| `qpk init <name>` | Makes a project in the current folder. |
| `qpk add <what>`, `qpk remove <name>` | Changes the list in `quickpack.yaml`. |
| `qpk lock` | Writes a new lock. Run it after you edit `quickpack.yaml` by hand. |
| `qpk install` | Installs and builds what the lock names, without optional weights. |
| `qpk install --weight <name>` | Installs weights that the project marks as optional. `qpk uninstall --weight <name>` removes them again. |
| `qpk update` | Moves to the newest versions that the list allows. Run `qpk install` afterwards to build them. |
| `qpk verify` | Compares the installed files with the lock, for this kind of computer. |
| `qpk approve <name>` | Allows the build command of one package. |
| `qpk run <script>` | Runs a command from the `scripts` part of `quickpack.yaml`. |
| `qpk build` | Builds the project itself. |
| `qpk tree`, `qpk why <name>` | Show what is installed, and which package asked for it. |
| `qpk scan`, `qpk licenses` | Look for suspicious code, and check the licenses. |
| `qpk inspect <library>` | Lists the functions of a shared library, with their documentation. |
| `qpk rollback` | Goes back to the previous install, without a network. |

Zig programs can read an installed project with the module `quickpack_lookup` ([src/lookup.zig](src/lookup.zig)). It only reads. `qsrv` uses it.

## How it works

```mermaid
flowchart LR
    yaml[quickpack.yaml] -->|find versions| lock[quickpack.lock]
    lock -->|download| check[Scan and compare hashes]
    check -->|you approve| build[Build]
    check -->|no build needed| store[.quickpack/]
    build --> store
```

### Builds need your approval

A package can contain a build command, and that command can do anything that you can do on your computer. So `qpk` runs it only after you approved it. On a terminal, `qpk install` shows the command and asks. In a script it stops. This is the output for a package `my-kernel` that has a build command:

```sh
$ qpk install
qpk: unapproved build for my-kernel. Run interactively on a TTY or run `qpk approve my-kernel` with the same target.
error: BuildApprovalRequired

$ qpk approve my-kernel
qpk: my-kernel build zig cc -shared -o libmy-kernel.dylib my-kernel.c (b6466cf39d9bcd1567fffde02d5c2590d31e5068d836491aabc571eeb8a5d0ec)
qpk: approved my-kernel. No builds executed or packages activated.

$ qpk install
qpk: done (2 package(s) installed, wrote quickpack.lock)
```

`qpk approve` shows the command but does not ask. Read the `build:` line in the package's `quickpack.yaml` first.

An approval covers these files, this command, the patches, the kind of computer and the variable `PATH`. If one of them changes, `qpk` needs a new approval. An approval is valid for all your projects on this computer.

### Share a project

Commit `quickpack.yaml` and `quickpack.lock`. Do not commit `.quickpack/` and `.qpk-history/`.

On another computer, run `qpk install --frozen`. It installs exactly what the lock names, and fails if the lock would have to change. Three things must be ready there:

- A package from `path:` is at the same relative place, with the same content.
- Each build is approved on that computer.
- The lock covers that kind of computer. One lock can hold several. If it does not, the error is `NoSectionForBackend`. Add the missing one with `qpk lock --endpoint <backend> --device <device>`, and commit the lock.

### Go back

`qpk rollback` restores `.quickpack/` and `quickpack.lock` from before the last change. It does not restore `quickpack.yaml`. If you had also changed that file, restore it yourself, for example from Git. Otherwise the next command stops with `ResolutionDrift`.

### Shared store

`qpk` keeps files in `~/.quickpack/store`, so that several projects need the disk space only once. Set `QUICKPACK_HOME` to use another folder in place of `~/.quickpack`. `qpk install --offline` uses only this store and no network.

## Errors and limits

| Error | What to do |
| --- | --- |
| `BuildApprovalRequired` | Read the build command, then run `qpk approve <name>`. Use the same `--endpoint`, `--device` and `PATH` as for the install. |
| `HashMismatch` | An installed file or a patch file was changed. Run `qpk clean`, then `qpk install --frozen`. |
| `ResolutionDrift` | `quickpack.yaml` and the lock do not agree. Run `qpk lock`, then `qpk install`. |
| `NoSectionForBackend` | The lock does not cover this kind of computer. See [Share a project](#share-a-project). |
| `SecurityScanFailed` | The scan found suspicious code. Read the finding before you trust the package. |
| `RecoveryRequired` | An earlier command was interrupted. Run `qpk recover`. |
| `LegacyLockfile` | An older version of `qpk` wrote the lock. Run `qpk lock`, then `qpk install`. |
| `InvalidSpec` | `qpk` does not know this form, for example `backend:hip`. See [What you can add](#what-you-can-add). |
| `spdx=MISSING` from `qpk licenses` | A package has no license. For your own project, add `license:` under `package:`. |

- If two `qpk` commands run in one project, the second one waits for the first.
- `qpk scan` searches for known patterns. A clean result does not prove that a package is safe.

## Learn more

- [QUICKPACK-AUTHORING.md](../../docs/QUICKPACK-AUTHORING.md): make your own package.
- [QUICKPACK-SUPPORT.md](../../docs/QUICKPACK-SUPPORT.md): platforms, upgrades and recovery.
- [QUICKPACK-ADAPTERS.md](../../docs/QUICKPACK-ADAPTERS.md): use a repository that has no `quickpack.yaml`.
- [QUICKPACK-PATCHES.md](../../docs/QUICKPACK-PATCHES.md): change a package that you installed.
- [QUICKPACK-DESIGN.md](../../docs/QUICKPACK-DESIGN.md): how locks, scans and builds work inside.

## Test and dependents

Run `zig build quickpack-test -Dprecompile-metal=false` in the repository root. `bash scripts/test-qpk-projects.sh` tests the built command on example projects.

quickpack needs [quickdevice](../quickdevice/README.md), [fsopen](../fsopen/README.md), [qsyaml](../qsyaml/README.md), [qsenv](../qsenv/README.md), [quickterm](../quickterm/README.md) and, for its tests, [qsgate](../qsgate/README.md). [quickserve](../quickserve/README.md) uses its lookup module.
