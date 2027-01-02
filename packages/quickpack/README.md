# quickpack

quickpack is the package manager of Quicksilver, and `qpk` is its command. It installs the parts that a project needs, such as a GPU backend, an engine or the weights of a model. A lock file makes sure that every copy of the project gets the same files.

If you know `npm` or `cargo`: `quickpack.yaml` is the list of what you want, `quickpack.lock` holds the exact versions, and `.quickpack/` holds the files.

## When to use it

Use it to set up a project for [`qsrv`](../quickserve/README.md), or to publish an engine, a kernel or weights that others install.

It is not a general package manager for Zig or C libraries. It installs files and runs their build commands, but it does not change your `build.zig`.

## Install

This section installs the released commands `qpk` and [`quickdevice`](../quickdevice/README.md). The [releases page](https://github.com/quicksilver-ai/quicksilver/releases) lists the versions. It works on macOS (`darwin-arm64`) and Linux (`linux-x86_64`, `linux-arm64`). Use one of the two ways below.

With Homebrew:

```sh
brew install quicksilver-ai/tap/qpk
```

With the full name, Homebrew trusts only this formula, and it can ask you to confirm. If Homebrew later refuses to load the formula because the tap is not trusted, run `brew trust --formula quicksilver-ai/tap/qpk` and try again.

With the signed installer script. Download the script, run it, and then put `~/.local/bin` on `PATH` in this terminal:

```sh
curl -fsSLO https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh
sh install-qpk.sh
. "$HOME/.local/bin/qpk-env"
```

The script installs the latest signed release of `qpk` and `quickdevice` into `~/.local/bin`. It also adds `~/.local/bin` to `PATH` in your shell start file, so new terminals find `qpk`; the last command does this for the terminal that you are in. In fish, run `source "$HOME/.local/bin/qpk-env.fish"` instead. The script checks the release signature before it unpacks anything. It needs Python 3 and `ssh-keygen` from OpenSSH 8.2 or later. To check the publisher key yourself before you run the script, see [Publisher key verification](../../docs/QUICKPACK-SUPPORT.md#publisher-key-verification). That section also lists the options of the script. For upgrades and rollback, see [Upgrade and recover](../../docs/QUICKPACK-SUPPORT.md#upgrade-and-recover).

Check the install:

```sh
qpk --version
quickdevice probe    # shows what is detected on this computer
```

Then `qpk install qsrv` installs the ready-built, signed [`qsrv`](../quickserve/README.md). It needs qpk 0.7.0 or newer.

## Build from source

You need Zig 0.17.1. Run this in the repository root:

```sh
zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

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

Then make a project next to it and add the package. `qpk init` sets up the current folder with a starter `quickpack.yaml`, `.gitignore` (ignoring `.quickpack/`, `.qpk-history/`, `.quickpack-adapted.yaml`, and common Zig/OS/editor files; existing `.gitignore` entries, line endings, and file mode are preserved), and `.quickpack/`. Omit `[name]` to default to the current folder name. Pass `--force` to overwrite an existing `quickpack.yaml` and ensure `.gitignore` has the Quickpack entries.

```sh
$ mkdir my-app && cd my-app
$ qpk init
qpk: initialized 'quickpack.yaml', '.quickpack/' and '.gitignore'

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
| `qwen4` | A package that the registry at `qsrv.ai` knows by a plain name. `qpk` prints the address that it stands for. From a publisher that must sign, it takes the newest release. |
| `owner/repo` or `github:owner/repo` | A package from GitHub. |
| `git:https://host/repo.git` | A package from another Git server. |
| `https://host/file.tar.gz#sha256=…` | A file or an archive. The SHA-256 is required, and `http://` is refused. |
| `path:../folder` | A package on your computer. `qpk` copies it. |

Add `//folder` for a package inside a larger repository. Add `@version` for one version or a range of versions. `hf://` accepts only one revision. `https:` and `path:` accept `//folder` but no `@version`. Plain names accept neither. `qpk --help` shows every form. Plain names and `owner/repo` need qpk 0.7.1 or newer. A plain name of a publisher that must sign, such as `qwen4`, needs qpk 0.7.2 or newer.

Do not write a user name, a password or a token into an address. For a server that needs a login, see [Packages from a private server](../../docs/QUICKPACK-SUPPORT.md#packages-from-a-private-server).

In a project, `qpk add` only downloads. If a package has a build command, run `qpk install` afterwards to build it. Every `backend:` package has one. For [your user](#install-for-your-user), `qpk add` also builds, and asks for the approval as `qpk install` does.

## Commands

| Command | What it does |
| --- | --- |
| `qpk init [name]` | Sets up a project in the current folder (`quickpack.yaml`, `.gitignore`, `.quickpack/`); defaults `name` to the folder name. If something is in the way, it writes nothing. If a write fails later, it prints the command that finishes the project. |
| `qpk init --template model-zig [name]` | Also creates a small model engine that `qsrv` can serve (`model-c` and `model-cpp` do the same in C and C++), and prints the two commands that build and start it. `qpk init --list-templates` lists the templates. |
| `qpk init --template kernel-kgdag [name]` | Also creates a package with [one Metal kernel](../../docs/QUICKPACK-AUTHORING.md#metal-kernel-package-kind-kernel) and its tests. |
| `qpk add <what>`, `qpk remove <name>` | Changes the list in `quickpack.yaml`. In a folder without this file, it changes [the packages of your user](#install-for-your-user). |
| `qpk lock` | Writes a new lock and downloads the packages. Run it after you edit `quickpack.yaml` by hand. Run `qpk install` afterwards to build them. |
| `qpk install` | Installs and builds what the lock names, without optional weights. A Git branch, tag or range that the lock does not name stops it with `UnboundEdge`. Run `qpk lock` first. |
| `qpk install <package>` | Adds a package to the list, locks it, installs it and builds it. |
| `qpk install --weight <name>` | Installs weights that the project marks as optional. `qpk uninstall --weight <name>` removes them again. |
| `qpk update` | Moves to the newest versions that the list allows. It keeps the builds of unchanged packages and names the others. Run `qpk install` afterwards to build them. |
| `qpk verify` | Compares the installed files with the lock, for this kind of computer. For a package that qpk built, it compares them with the record that qpk wrote into `.quickpack/` after the build. |
| `qpk approve`, `qpk approve <name>` | Allows the build commands of the whole project, or of one package. |
| `qpk --version` | Prints the version, and the commit that `qpk` was built from. |
| `qpk run <script>` | Runs a command from the `scripts` part of `quickpack.yaml`. |
| `qpk build` | Builds the project itself. |
| `qpk tree`, `qpk why <name>` | Show what is installed, and which package asked for it. |
| `qpk scan`, `qpk licenses` | Look for suspicious code, and check the licenses. |
| `qpk inspect <library>` | Lists the functions of a shared library, with their documentation. |
| `qpk publish --check`, `qpk publish --apply` | Checks your own package, or publishes it as a [GitHub release](#packages-with-a-github-release). `--register` also lists it on qsrv.ai. |
| `qpk config get\|set\|unset\|list` | Sets the SSH key that signs your releases (`publish.signing_key`) and whether to sign by default (`publish.sign`). [Signing](../../docs/QUICKPACK-AUTHORING.md#sign-your-releases) has the steps. |
| `qpk key generate\|select\|list\|show\|export` | Makes a key for signed releases, selects the one that signs, and prints fingerprints and public keys. It never replaces a key. |
| `qpk trust add\|list\|remove\|revoke` | Manages the SSH keys of other publishers that you trust, and the keys that you refuse for good. Compare a key's `SHA256:` fingerprint with one from another source before you add it. |
| `qpk registry orgs`, `qpk registry show <org>`, `qpk registry history <org>` | Shows the organizations on [qsrv.ai](https://qsrv.ai), their repositories and members, and the last changes. `--json` prints JSON. A listing does not make a package trusted. |
| `qpk registry register <org>`, `qpk registry add\|remove <org>/<repo>` | Registers your organization on qsrv.ai, and lists your repositories there. More commands manage its members and keys, or delete it. [List your packages on qsrv.ai](../../docs/QUICKPACK-AUTHORING.md#list-your-packages-on-qsrvai) has the steps. |
| `qpk rollback` | Goes back to the previous install, without a network. |

Zig programs can read an installed project with the module `quickpack_lookup` ([src/lookup.zig](src/lookup.zig)). It only reads. `qsrv` uses it. The module `quickpack_scanner` ([src/scanner.zig](src/scanner.zig)) has the checks of `qpk scan`. One program can use only one of the two modules, because they share files.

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

A package can contain a build command, and that command can do anything that you can do on your computer. So `qpk` runs it only after you approved it. On a terminal, `qpk install` shows the commands of all packages and asks once, before the first build. A package without a build command is not in the question. In a script `qpk install` stops and prints the same list. This is the output for a package `my-kernel` that has a build command, with the checksums shortened to `...`. [QUICKPACK-AUTHORING.md](../../docs/QUICKPACK-AUTHORING.md) shows how to write one:

```sh
$ qpk install
qpk: first-time build for 'my-kernel' (target metal/macos/arm64)
  source:  ...
  command: zig cc -shared -o libmy-kernel.dylib my-kernel.c
  permit:  ...
qpk: unapproved build for my-kernel
qpk: run interactively on a TTY, or run `qpk approve` with the same target
qpk install: a package wants to run a build command that you have not approved
  If no line above says what to do: run `qpk approve`; but read the commands first
error: BuildApprovalRequired

$ qpk approve
qpk: my-kernel build zig cc -shared -o libmy-kernel.dylib my-kernel.c (...)
qpk: approved the builds above. No builds executed or packages activated.

$ qpk install
qpk: done (2 package(s) installed, wrote quickpack.lock)
```

`qpk approve` shows the command but does not ask. Read the `build:` line first. It is in the package's `quickpack.yaml`. For a `backend:` package, it is in your own `quickpack.yaml`. If an [adapter](../../docs/QUICKPACK-ADAPTERS.md) sets variables for the build, the question of `qpk install` and the output of `qpk approve` also show each variable, on its own `env:` line.

An approval covers the name of the package, its source and commit, these files, this command, the patches, the variables of the adapter, the backend, the kind of computer and the variable `PATH`. If one of them changes, `qpk` needs a new approval. An approval is valid for all projects that use the same `~/.quickpack` folder, or the same `QUICKPACK_HOME`.

### Share a project

Run `qpk install`, then commit `quickpack.yaml` and `quickpack.lock`. Do not commit `.quickpack/` and `.qpk-history/`.

The lock also records whether to build. A new lock from `qpk lock` or `qpk update` says "no builds", and `qpk install --frozen` then builds nothing. `qpk install` changes it to "builds". After that, `qpk lock` and `qpk update` keep "builds".

On another computer, run `qpk install --frozen`. It installs exactly what the lock names, and fails if the lock would have to change. These things must be ready there:

- A package from `path:` is at the same relative place, with the same content.
- Each build is approved on that computer.
- For a ready-built package of a third-party publisher, that computer trusts the publisher key. If it does not, `qpk` builds the package from source. See [Signed releases](#signed-releases).
- The lock covers that kind of computer. If it does not, the error is `NoSectionForBackend`. On that computer, run `qpk lock`, then `qpk install`, and commit the new lock. The entries for other computers stay in it.

### Packages with a GitHub release

The author of a `github:` package can publish a version as a GitHub release, with `qpk publish --apply`. When you add such a package by its version, `qpk` uses the release:

- It downloads the archive of the release instead of a clone, and checks its SHA-256. A dependency with a `files:` list still uses a clone, unless the list holds the folder of the package. Then `qpk` uses the release, and names each path of the list that the release does not hold. If a ready-built archive is used, only a command that writes the lock names them, such as `qpk lock`.
- If the release has a ready-built archive for your kind of computer, `qpk` installs it and does not build. A `build:` that you set for this dependency does not run then, and `qpk` says so. For a publisher other than `quicksilver-ai`, a key that you trust must also [sign](#signed-releases) the release.
- In the lock, the kind `prebuilt` means "use a ready-built archive if one fits". Each computer picks its own archive, or builds from source if none fits. A release without any ready-built archive gets the kind `source`.
- To always build from the source archive, add `--from-source` to `qpk lock` or `qpk update`. The lock then says `source`, and later installs use the source archive without the flag. `qpk install --from-source` with a `prebuilt` lock stops with `LockFlagConflict`. The message names the command that writes a new lock.
- The lock records the tag, the kind and the SHA-256 of the source archive. Only a `source` lock also records the archive name. `qpk install --frozen` stops with `RefMoved` if the tag moved or is gone, and with `HashMismatch` if the archive changed.

To publish your own package, read [What you need](../../docs/QUICKPACK-AUTHORING.md#what-you-need) in QUICKPACK-AUTHORING.md. To help users find it in the search on `qsrv.ai`, add `tags:` under `package:`, for example `tags: [inference, metal]`. [QUICKPACK-AUTHORING.md](../../docs/QUICKPACK-AUTHORING.md#native-c-abi-library-kind-lib) gives the rules for tags.

### Signed releases

The publisher is the GitHub account or organization in `github:<publisher>/<repo>`. A third-party publisher is any publisher other than `quicksilver-ai`. A publisher signs each release with its release key. The public half of that key is the publisher key, attached to the release as `release.pub`. A fingerprint is a short text form of a key, such as `SHA256:<base64>`.

A ready-built archive runs no build, so it needs no build approval. The signature check takes the place of that approval. `qpk` checks releases of `quicksilver-ai/*` in the same way, but only with a key built into `qpk`. Your trusted keys cannot add another one. An unknown publisher is a third-party publisher with no key in your trusted keys file, `allowed_signers`. The first time `qpk` would install its ready-built archive, it asks:

```text
qpk: unknown third-party publisher '<publisher>' (<publisher>/<repo>)
  key: <keytype> SHA256:<base64>
  note: a key shipped with the release does not prove who the publisher is;
        compare this fingerprint against an independent source.
Trust publisher '<publisher>' (key SHA256:<base64>)? y installs the ready-built package; N builds from source, nothing is lost [y/N]
```

Compare the fingerprint with the one on the publisher's own channel, for example its website. If they are equal, answer `y`. `qpk` then saves the key and installs the ready-built archive. If they differ, answer `N` and tell the publisher, because somebody else may have published the release. If you cannot find the fingerprint outside GitHub, also answer `N`. `qpk` then builds from source, which needs a build approval and tools such as Zig 0.17.1. It asks again at the next install.

Without a terminal, for example in CI, `qpk` does not ask and builds from source. It prints the fingerprint and two commands that trust it. See [Trust a publisher without the prompt](#trust-a-publisher-without-the-prompt).

#### Trust a publisher without the prompt

In CI, pass the fingerprint from the publisher's own channel on every `qpk` command that downloads. Never copy the fingerprint from the output of `qpk`, because that one comes from the release itself. For example:

```sh
qpk install --frozen --trust-publisher <publisher>=SHA256:<base64>
```

`qpk add`, `lock`, `update`, `install`, `approve`, `remove` and `uninstall` accept this flag. `qpk` does not save it. You can give the flag more than once for one publisher, for example while it changes its key. `qpk` then accepts a release signed with any of these keys. `qpk` ignores the flag for a publisher that is already in your trusted keys file. With the flag, `qpk` stops if the release has no signature or another key, or if `ssh-keygen` is missing.

The other way is to save the key once on each computer. A CI job that starts with an empty home folder must do this at the start of each job. Get the key line from the publisher's own channel:

```sh
qpk trust add <publisher> "ssh-ed25519 AAAA..."
```

You can also use `release.pub` from the release. `<tag>` is the tag on the Releases page of the repository, for example `v1.2.0` or `<package>-v1.2.0`:

```sh
curl -LO https://github.com/<publisher>/<repo>/releases/download/<tag>/release.pub
```

First run `ssh-keygen -lf release.pub`. Continue only if its second field is equal to the fingerprint on the publisher's channel. Then run `qpk trust add <publisher> release.pub`. It prints `trusted <publisher> <keytype> SHA256:<base64>`, or `already trusted ...` for a key that is already in the file, with the publisher in lowercase. Check that line too.

The trusted keys file is `~/.config/qpk/allowed_signers`, or `$XDG_CONFIG_HOME/qpk/allowed_signers` if that variable is an absolute path. `qpk trust list` shows each publisher, key type and fingerprint. `qpk trust remove <publisher> --fingerprint SHA256:<base64>` removes one key and prints `removed 1 key(s) for <publisher>`. If the publisher has no key with that fingerprint, it stops with `qpk trust: no trusted key with fingerprint '<fingerprint>' found for publisher '<publisher>'`. A malformed one stops with `qpk trust: invalid --fingerprint`. Without `--fingerprint`, it removes all keys of that publisher.

`qpk` refuses a trusted keys file with a bad line. Each command that reads the file stops and names the line, for example `qpk trust: refusing allowed_signers line 3: undecodable SSH public key for '<publisher>'`. Fix or delete that line in a text editor. Each key line must be exactly `<publisher> <keytype> <base64>`. Empty lines and lines that start with `#` are allowed.

`qpk trust revoke SHA256:<base64>` refuses a key for good, for example a stolen one. No release signed with it is accepted any more, whoever trusts or names the key. The file is `revoked_keys` beside `allowed_signers`, with one fingerprint on each line. To take a key back in, delete its line.

#### Keys that a package names

A `quickpack.yaml` can name the key that must sign a dependency, with `publisher_key:` ([how to write it](../../docs/QUICKPACK-AUTHORING.md#name-the-keys-of-your-dependencies)). `qpk` then takes that dependency only from a release with a signature of this key, and stops for any other. If you trust a publisher, its packages can also name the keys of the packages that they need. `qpk` then does not ask you about those, unless you have another key for the same publisher.

The checks need `ssh-keygen` from OpenSSH 8.2 or later. `qpk` builds from source without an error in these cases:

- You answer `N`, or there is no terminal.
- The release of an unknown publisher has no signature, or a signature that does not match `release.pub`.
- `ssh-keygen` is missing, and the publisher is unknown.

For a trusted publisher, `qpk` checks the signature when it downloads a release, before it uses any archive. This includes the source archive, also with `--from-source`. From a trusted publisher, and from `quicksilver-ai`, `qpk` takes files only from a signed release or from a full commit hash that you, a manifest or the lock names. It refuses a branch, a tag without a signed release, and `files:` without a commit, and it prints the `rev:` line that pins the commit. Existing locks keep installing. For a package of `quicksilver-ai/quicksilver` without a ref, `qpk` uses the commit that it was built from. `qpk install --frozen` downloads and checks every locked release again. A plain `qpk install` does not check packages that are already on your computer, and `--offline` checks nothing.

#### When a signature check fails

If a check fails, `qpk` stops with `InvalidReleaseSignature`. A line above the error names the cause:

- `missing SHA256SUMS.sig`, `SHA256SUMS.sig is not an SSH signature`, `SHA256SUMS.sig verification failed for trusted publisher`, or `signed release.pub digest mismatch`: ask the publisher through its own channel. Do not change your trusted keys, unless the publisher announced on its own channel that it stopped signing. Then run `qpk trust remove <publisher>`.
- `signed with unrecognized key`: see [When a publisher's key changes](#when-a-publishers-key-changes).
- `invalid release.pub`, `release.pub digest mismatch`, or `SHA256SUMS.sig does not match release.pub`: ask the publisher through its own channel.
- `does not match --trust-publisher`: get the fingerprint again from the publisher's channel.
- `--trust-publisher specified for '<publisher>' but release has no SHA256SUMS.sig` (or `no release.pub`): the release is not signed. Ask the publisher through its own channel.
- `it is signed with the key ..., which is not allowed here`: the lines below name each package that allows other keys. Ask the publisher of the dependency through its own channel. If it changed its key, change `publisher_key:` in your file, or move to a newer version of the package that names the key.
- `which you revoked`: the key is in your `revoked_keys`. Move to a version that is signed with another key.
- `ssh-keygen` is missing: install OpenSSH 8.2 or later.
- A lock from an older `qpk` names a ready-built archive, and this computer trusts no key: run `qpk trust add`, pass `--trust-publisher`, or run `qpk lock --from-source`.

[QUICKPACK-DESIGN.md](../../docs/QUICKPACK-DESIGN.md#ready-built-packages-1641) gives the details.

#### When a publisher's key changes

A trusted publisher's release signed with another key stops with this message:

```text
qpk: refusing release for '<publisher>/<repo>': publisher '<publisher>' signed with unrecognized key SHA256:<new> (trusted: SHA256:<old>). After verifying a key rotation out-of-band, run `qpk trust add <publisher> <key>` (keeps earlier keys for older releases; revoke a compromised key with `qpk trust remove <publisher> --fingerprint <SHA256:...>`)
```

Ask the publisher through its own channel whether it changed its key. Then do one of these:

- The publisher did not change its key: change nothing, keep your lock, and tell the publisher. Somebody else may have signed the release.
- The publisher changed its key: get the new key line from the publisher's channel. Or use `release.pub` of the new release, and check it with `ssh-keygen -lf` as in [Trust a publisher without the prompt](#trust-a-publisher-without-the-prompt). Add the new key with `qpk trust add`. Keep the old key. `qpk` accepts any trusted key of a publisher, so your older locked versions still install. In CI, pass `--trust-publisher` once for the old and once for the new fingerprint during the change. Remove the old one in the commit that moves the lock to a version signed with the new key.
- The old key was stolen: do these steps now, on every computer and in every CI job:
  1. Run `qpk trust revoke SHA256:<old>`, and then `qpk trust remove <publisher> --fingerprint SHA256:<old>`. Check that it prints `removed 1 key(s) for <publisher>`, and that `qpk trust list` no longer shows the old fingerprint.
  2. Change every `--trust-publisher <publisher>=SHA256:<old>` to the new fingerprint. Delete every CI `qpk trust add` line for the old key. Never add both keys.
  3. Add the new key with `qpk trust add`.
  4. Run `qpk install --frozen`. It checks every locked release again. A release signed with the old key now stops. `qpk lock --from-source` stops on it too.
  5. Move to a version that the publisher signed with the new key: run `qpk update <name>` or change the version in `quickpack.yaml`. Then run `qpk install` and commit the new lock.

Without `--fingerprint`, `qpk trust remove <publisher>` removes every key of the publisher, so older locked versions stop installing.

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
  . "$HOME/.local/bin/qpk-env"
qpk: no project here: installed for your user
qpk: done (1 package(s) installed, wrote quickpack.lock)

$ qpk uninstall hello-tool
qpk: no project here: removed for your user
qpk: removed 'hello-tool' from user packages
```

If `~/.local/bin` is not on your `PATH`, `qpk` adds a line to the start file of your shell, as above. The option `--no-modify-path` stops that. `qpk uninstall` removes the link, but not the line.

`qpk` looks for `quickpack.yaml` only in the current folder, not in the folders above it. So run `qpk add` in the main folder of your project. With `--local`, `qpk add` and `qpk install` never install for your user.

Some packages of Quicksilver have a short name, for example `qsrv` in `qpk install qsrv`. The short names are `qsrv`, `qslv`, `quickserve` and `quickdevice`. `qslv` is a second name of `qsrv`. The short names need qpk 0.7.0 or newer. The command `quickdevice` comes with the [released `qpk`](#install), or you can [build it](../quickdevice/README.md#commands). [QUICKPACK-DESIGN.md](../../docs/QUICKPACK-DESIGN.md#user-installs-and-commands) has all rules.

### Go back

`qpk rollback` restores `.quickpack/` and `quickpack.lock` from before the last change. It passes over a version that is damaged or too old; the install that replaced it names it. It does not restore `quickpack.yaml`. If you had also changed that file, restore it yourself before the rollback, for example from Git. Otherwise the lock does not fit it: `qpk verify`, `qpk run` and `qpk install --frozen` stop with `IncompleteResolution` until the next `qpk install`, and that install can undo the rollback. If you restore the file after the rollback, run `qpk install` once.

### Shared store

`qpk` keeps files in `~/.quickpack/store`, so that several projects can reuse them. If the file system can clone files, as APFS on macOS does, they also share the disk space. `du` counts each clone in full, so it shows more than the disk really uses. On a file system without clones, such as ext4, each copy takes its full size. Set `QUICKPACK_HOME` to use another folder in place of `~/.quickpack`.

`qpk` reuses a build until the source or the build command of the package changes. From 0.7.1 on, `qpk` also builds again after a change of Zig or Xcode. It does not see a change of another compiler, such as gcc, nvcc or ROCm. After such a change, run `qpk install --rebuild`. It builds every package of the project again. To build only one package and the packages it needs again, run `qpk install <name> --rebuild`.

`qpk install --offline` uses only `.quickpack/` and this store. It does not build, and stops with `StoreMiss` if something is missing.

## Errors and limits

When a command stops with an error, the last line is `error: <Name>`. The lines above it say what failed and what helps. These cases print no `error:` line and give only an exit code:

- `qpk scan` exits with 2 if it finds a HIGH finding, and with 1 if it cannot scan a path. `qpk licenses` exits with 2 if a check fails. The lines above list the findings or the failed check.
- `qpk resolve` exits with 1 if the dependency name is not valid or no entrypoint matches the endpoint. The line above says which.
- `qpk run` and `qpk build` exit with the code of the command that they started.
- `qpk config get` prints nothing and exits with 1 if the key has no value.
- `qpk` exits with 2 if an environment variable has a value that it does not accept. The message names the variable.

| Error | What to do |
| --- | --- |
| `BuildApprovalRequired` | Read the build commands, then run `qpk approve`. Use the same `--endpoint`, `--device` and `PATH` as for the install. |
| `HashMismatch` | A file is not the expected one. The message names it. For an installed package, run `qpk clean`, then `qpk install --frozen`. For a patch file, restore that file. For a download, correct its SHA-256. |
| `ResolutionDrift` | `quickpack.yaml` and the lock do not agree. Run `qpk lock`, then `qpk install`. |
| `IncompleteResolution` | The lock is not complete, or has entries that `qpk` cannot confirm. Run `qpk install`. |
| `LockedCommitMismatch` | The lock names a commit that does not fit the tag or the files of the package. Somebody changed the lock by hand, or a merge mixed two locks. Restore `quickpack.lock`, for example from Git, or run `qpk update <name>`. |
| `NoSectionForBackend` | The lock does not cover this kind of computer. See [Share a project](#share-a-project). |
| `SecurityScanFailed` | The package has a file that it may not have, such as a pickle file or a native program that it does not declare, or a build did not produce the library that the package declares. The line above the error says which. |
| `UnboundEdge` | `quickpack.yaml` names a package that is not in the lock. Run `qpk lock`, then `qpk install`. |
| `RecoveryRequired` | An earlier command was interrupted. Run `qpk recover`, or `qpk recover -g` for packages that you installed for yourself. |
| `LegacyLockfile` | An older version of `qpk` wrote the lock. Run `qpk lock`, then `qpk install`. |
| `ZigToolchainMissing`, `ZigVersionMismatch` | The package needs Zig 0.17.1 to build. Install exactly this version, as the message shows. |
| `XcodeMissing` | A package must be built, but the Xcode that built the installed packages is gone. Install Xcode or the Command Line Tools, or let `DEVELOPER_DIR` name its folder. |
| `ForeignCommandExists` | `~/.local/bin` already has a command with this name that belongs to something else. The message names it. Remove or rename it. |
| `GitHub API rate limit reached` | GitHub accepts no more requests from you for now. Set `GH_TOKEN` to a GitHub token, or try again later. |
| `InvalidReleaseSignature` | A signature check failed. A line above the error names the cause. See [When a signature check fails](#when-a-signature-check-fails). |
| `ManifestNotFound` | The current folder has no `quickpack.yaml`. Go to the main folder of your project, or run `qpk init`. |
| `InvalidSpec` | `qpk` does not know this form, for example `backend:hip`. See [What you can add](#what-you-can-add). |
| `spdx=MISSING` from `qpk licenses` | A package has no license. For your own project, add `license:` under `package:`. |

- If two `qpk` commands run in one project, the second one waits for the first.
- An install refuses files that a package may not have, such as pickle files and native programs that it does not declare. Suspicious words, such as a download piped to a shell, are only warnings. `qpk scan` lists them. A clean result does not prove that a package is safe.

## Learn more

- [QUICKPACK-AUTHORING.md](../../docs/QUICKPACK-AUTHORING.md): make your own package.
- [QUICKPACK-SUPPORT.md](../../docs/QUICKPACK-SUPPORT.md): platforms, upgrades and recovery.
- [QUICKPACK-ADAPTERS.md](../../docs/QUICKPACK-ADAPTERS.md): use a repository that has no `quickpack.yaml`.
- [QUICKPACK-PATCHES.md](../../docs/QUICKPACK-PATCHES.md): change a package that you installed.
- [QUICKPACK-DESIGN.md](../../docs/QUICKPACK-DESIGN.md): how locks, scans and builds work inside.

## Test and dependents

Run `zig build quickpack-test -Dprecompile-metal=false` in the repository root. `bash scripts/test-qpk-projects.sh` tests the built command on example projects.

quickpack needs [quickdevice](../quickdevice/README.md), [fsopen](../fsopen/README.md), [qsyaml](../qsyaml/README.md), [qsenv](../qsenv/README.md), [quickterm](../quickterm/README.md) and, for its tests, [qsgate](../qsgate/README.md). [quickserve](../quickserve/README.md) uses its lookup module.
