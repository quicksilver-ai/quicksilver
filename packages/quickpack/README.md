# quickpack

quickpack is the package manager of Quicksilver, and `qpk` is its command. It installs the parts that a project needs, such as a GPU backend, an engine or the weights of a model. A lock file makes sure that every copy of the project gets the same files.

If you know `npm` or `cargo`: `quickpack.yaml` is the list of what you want, `quickpack.lock` holds the exact versions, and `.quickpack/` holds the files.

## When to use it

Use it to set up a project for [`qsrv`](../quickserve/README.md), or to publish an engine, a kernel or weights that others install.

It is not a general package manager for Zig or C libraries. It installs files and runs their build commands, but it does not change your `build.zig`.

## Install with qpk

`qpk` does not install itself. Build it from the repository, as the next section shows, or [install a released version](../../docs/QUICKPACK-SUPPORT.md).

## Build it

You need Zig 0.17.1. Run this in the repository root:

```sh
zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

[QUICKPACK-SUPPORT.md](../../docs/QUICKPACK-SUPPORT.md) describes how to install and check a released version.

## Example

This example needs no network. Run it in an empty folder outside the repository.

First make a small package. A package is a folder with a `quickpack.yaml`. Run `mkdir hello` and save this as `hello/quickpack.yaml`:

```yaml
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
qpk: installed hello -> .quickpack/libs/hello (sha256=1579af196f39d4f4)
qpk: done (1 package(s) installed, wrote quickpack.lock)
qpk: added 'hello' to quickpack.yaml

$ qpk tree
my-app -> hello@0.1.0  .quickpack/libs/hello [local snapshot]

$ qpk verify
qpk verify: OK   hello (1579af196f39d4f4)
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

Add `//folder` for a package inside a larger repository. Add `@version` for one version or a range of versions. `hf://` accepts only one revision. `https:` and `path:` accept neither. `qpk --help` shows every form.

`qpk add` only downloads. If a package has a build command, run `qpk install` afterwards to build it. Every `backend:` package has one.

## Commands

| Command | What it does |
| --- | --- |
| `qpk init <name>` | Makes a project in the current folder. |
| `qpk add <what>`, `qpk remove <name>` | Changes the list in `quickpack.yaml`. In a folder without this file, it changes [the packages of your user](#install-for-your-user). |
| `qpk lock` | Writes a new lock and downloads the packages. Run it after you edit `quickpack.yaml` by hand. Run `qpk install` afterwards to build them. |
| `qpk install` | Installs and builds what the lock names, without optional weights. |
| `qpk install --weight <name>` | Installs weights that the project marks as optional. `qpk uninstall --weight <name>` removes them again. |
| `qpk update` | Moves to the newest versions that the list allows. Run `qpk install` afterwards to build them. |
| `qpk verify` | Compares the installed files with the lock, for this kind of computer. |
| `qpk approve <name>` | Allows the build command of one package. |
| `qpk --version` | Prints the version, and the commit that `qpk` was built from. |
| `qpk run <script>` | Runs a command from the `scripts` part of `quickpack.yaml`. |
| `qpk build` | Builds the project itself. |
| `qpk tree`, `qpk why <name>` | Show what is installed, and which package asked for it. |
| `qpk scan`, `qpk licenses` | Look for suspicious code, and check the licenses. |
| `qpk inspect <library>` | Lists the functions of a shared library, with their documentation. |
| `qpk publish --check`, `qpk publish --apply` | Checks your own package, or publishes it as a [GitHub release](#packages-with-a-github-release). |
| `qpk config get\|set\|unset\|list` | Sets the SSH key that signs your releases (`publish.signing_key`) and whether to sign by default (`publish.sign`). [Signing](../../docs/QUICKPACK-AUTHORING.md#signing-third-party-releases-git-style-ssh-signing) has the steps. |
| `qpk trust add\|list\|remove` | Manages the SSH keys of other publishers that you trust. Compare a key's `SHA256:` fingerprint with one from another source before you add it. |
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

A package can contain a build command, and that command can do anything that you can do on your computer. So `qpk` runs it only after you approved it. On a terminal, `qpk install` shows the command and asks. In a script it stops. This is the output for a package `my-kernel` that has a build command. [QUICKPACK-AUTHORING.md](../../docs/QUICKPACK-AUTHORING.md) shows how to write one:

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

`qpk approve` shows the command but does not ask. Read the `build:` line first. It is in the package's `quickpack.yaml`. For a `backend:` package, it is in your own `quickpack.yaml`.

An approval covers these files, this command, the patches, the kind of computer and the variable `PATH`. If one of them changes, `qpk` needs a new approval. An approval is valid for all projects that use the same `~/.quickpack` folder, or the same `QUICKPACK_HOME`.

### Share a project

Run `qpk install`, then commit `quickpack.yaml` and `quickpack.lock`. Do not commit `.quickpack/` and `.qpk-history/`.

The lock also records whether to build. After a plain `qpk lock` or `qpk update` it says "no builds", and `qpk install --frozen` then builds nothing. `qpk install` sets it back.

On another computer, run `qpk install --frozen`. It installs exactly what the lock names, and fails if the lock would have to change. Three things must be ready there:

- A package from `path:` is at the same relative place, with the same content.
- Each build is approved on that computer.
- The lock covers that kind of computer. If it does not, the error is `NoSectionForBackend`. On that computer, run `qpk lock`, then `qpk install`, and commit the new lock. The entries for other computers stay in it.

### Packages with a GitHub release

The author of a `github:` package can publish a version as a GitHub release, with `qpk publish --apply`. When you add such a package by its version, `qpk` uses the release:

- It downloads the archive of the release instead of a clone, and checks its SHA-256. A dependency with a `files:` list still uses a clone.
- If the release has a ready-built archive for your kind of computer, `qpk` does not build the package. To take the source archive instead, add `--from-source` to `qpk lock` or `qpk update`. The lock records the chosen archive, so a later `qpk install` or `qpk install --frozen` replays it without repeating `--from-source`. Passing `--from-source` against a lock that chose a ready-built archive fails closed and prints the relock command.
- The lock records the tag, archive name and kind (`source` or `prebuilt`), and SHA-256 of the archive. `qpk install --frozen` stops with `RefMoved` if the tag moved or is gone, and with `HashMismatch` if the archive changed.

`qpk publish --apply` needs the command `gh` and a clean working tree (`git status` shows nothing). Check out the default branch, and push your commit to it first. In a script, add `--yes`. The command makes a signed tag and pushes it. A published version cannot change, so raise the version to correct a mistake.

### Install for your user

Some packages bring a command that you want in every folder. Run `qpk install` with the package in a folder that has no `quickpack.yaml`. In a project, add `-g`. `qpk` then installs the package for your user, in `~/.quickpack/global/`.

This example uses a folder `hello-tool` with an executable file `bin/hello.sh` and this `quickpack.yaml`:

```yaml
package:
  name: hello-tool
  version: 0.1.0
  kind: lib
  license: MIT

bin:
  hello-tool: bin/hello.sh
```

Run these commands in another folder next to it. In the output, `~` stands for your home folder:

```sh
$ qpk install path:../hello-tool
qpk: installing [libs] hello-tool (path, endpoint=metal)...
qpk: installed hello-tool -> .quickpack/libs/hello-tool (sha256=d8176f1c671673a1)
qpk: linked command 'hello-tool' -> ~/.local/bin/hello-tool
qpk: updated shell profile: ~/.zshenv
To use installed commands in this shell, run:
  . "$HOME/.local/bin/env"
qpk: no project here: installed for your user
qpk: done (1 package(s) installed, wrote quickpack.lock)

$ qpk uninstall hello-tool
qpk: unlinked 1 command(s) for 'hello-tool'
qpk: no project here: removed for your user
qpk: removed 'hello-tool' from user packages
```

If `~/.local/bin` is not on your `PATH`, `qpk` adds a line to the start file of your shell, as above. The option `--no-modify-path` stops that. `qpk uninstall` removes the link, but not the line.

`qpk` looks for `quickpack.yaml` only in the current folder, not in the folders above it. So run `qpk add` in the main folder of your project. With `--local`, `qpk add` and `qpk install` never install for your user.

Some packages of Quicksilver have a short name, for example `qsrv` in `qpk install qsrv`. The short names are `qsrv`, `quickserve` and `quickdevice`. All three fail today ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Build these commands from the repository instead: [qsrv](../quickserve/README.md#build-it), [quickdevice](../quickdevice/README.md#commands). [QUICKPACK-DESIGN.md](../../docs/QUICKPACK-DESIGN.md#user-installs-and-commands) has all rules.

### Go back

`qpk rollback` restores `.quickpack/` and `quickpack.lock` from before the last change. It does not restore `quickpack.yaml`. If you had also changed that file, restore it yourself, for example from Git. Otherwise `qpk verify`, `qpk run` and `qpk install --frozen` stop with `ResolutionDrift`, and a plain `qpk install` can undo the rollback.

### Shared store

`qpk` keeps files in `~/.quickpack/store`, so that several projects can reuse them. If the file system can clone files, as APFS on macOS does, they also share the disk space. Set `QUICKPACK_HOME` to use another folder in place of `~/.quickpack`.

`qpk install --offline` uses only `.quickpack/` and this store. It does not build, and stops with `StoreMiss` if something is missing.

## Errors and limits

| Error | What to do |
| --- | --- |
| `BuildApprovalRequired` | Read the build command, then run `qpk approve <name>`. Use the same `--endpoint`, `--device` and `PATH` as for the install. |
| `HashMismatch` | A file is not the expected one. The message names it. For an installed package, run `qpk clean`, then `qpk install --frozen`. For a patch file, restore that file. For a download, correct its SHA-256. |
| `ResolutionDrift` | `quickpack.yaml` and the lock do not agree. Run `qpk lock`, then `qpk install`. |
| `NoSectionForBackend` | The lock does not cover this kind of computer. See [Share a project](#share-a-project). |
| `SecurityScanFailed` | The scan found suspicious code, or a build did not produce the library that the package declares. The line above the error says which. |
| `UnboundEdge` | `quickpack.yaml` names a package that is not in the lock. Run `qpk lock`, then `qpk install`. |
| `RecoveryRequired` | An earlier command was interrupted. Run `qpk recover`. |
| `LegacyLockfile` | An older version of `qpk` wrote the lock. Run `qpk lock`, then `qpk install`. |
| `ZigToolchainMissing`, `ZigVersionMismatch` | The package needs Zig 0.17.1 to build. Install exactly this version, as the message shows. |
| `ForeignCommandExists` | `~/.local/bin` already has a command with this name that belongs to something else. The message names it. Remove or rename it. |
| `GitHub API rate limit reached` | GitHub accepts no more requests from you for now. Set `GH_TOKEN` to a GitHub token, or try again later. |
| `ManifestNotFound` | The current folder has no `quickpack.yaml`. Go to the main folder of your project, or run `qpk init`. |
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
