# Canonical Quickpack (`qpk`) Package Authoring & ABI Inspection Guide

This guide documents how to canonically author, build, inspect, and publish Quicksilver packages (`lib`, `backend`, `kernel`, `model`, `weight`, `asset`) using `qpk` and `qsrv`.

For package manager internals and lockfile design, see [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md). For vendoring non-Quicksilver repositories, see [QUICKPACK-ADAPTERS.md](QUICKPACK-ADAPTERS.md). For dependency patches, see [QUICKPACK-PATCHES.md](QUICKPACK-PATCHES.md).

First [install `qpk`](../packages/quickpack/README.md#install).

---

## 1. Canonical Package Layout

```text
my-package/
├── quickpack.yaml          # Package manifest (name, kind, header, entrypoints, deps, weights)
├── build.zig               # Build system (Zig, Cargo, CMake, or Make)
├── include/
│   └── my_package.h        # Public C11 ABI header (when exporting native symbols)
├── src/                    # Implementation
├── recipes/                # Optional schema-2 qsrv serving recipes (for model packages)
│   └── metal/
│       └── apple10.yaml
├── chat_template.jinja     # Optional chat template for packs that have none (for model packages)
└── LICENSE                 # SPDX-recognizable license file
```

## 2. Canonical `quickpack.yaml` Templates

### Native C-ABI Library (`kind: lib`)

```yaml
package:
  name: my-lib
  version: 0.1.0
  kind: lib
  license: Apache-2.0
  header: include/my_lib.h
  description: "Short summary of the library"
  tags: [inference, metal]

entrypoints:
  default:
    library: zig-out/lib/libmy_lib{ext}
    symbol: my_lib_init
    shutdown_symbol: my_lib_shutdown
    build: zig build -Doptimize=ReleaseFast
  metal:
    library: zig-out/lib/libmy_lib{ext}
    symbol: my_lib_init
    shutdown_symbol: my_lib_shutdown
    build: zig build -Doptimize=ReleaseFast
```

Key conventions:
- Name the `kind:` of your package. `qpk` puts a package from GitHub or Git without one under `kernels:`. A project that also needs it under `libs:` then gets it twice. `qpk publish` warns about such a package.
- Always use `{ext}` in `library:` so `qpk` resolves `.dylib` on macOS and `.so` on Linux.
- Declare `package.header` pointing to your umbrella C header (local `#include "..."` files are followed automatically by `qpk inspect`).
- Document every exported C function or `extern const` symbol with an immediately preceding `//` or `/* ... */` comment (no blank line between the comment and the declaration).
- `package.tags` is optional. It is a list of words that help users find the package in the search on [qsrv.ai](https://qsrv.ai). Give at most 10 tags. Each tag has 1 to 24 characters: lowercase letters `a-z`, digits `0-9` and `-`. It starts with a letter or a digit. Do not give a tag two times. `qpk` refuses a manifest that breaks these rules, and names the bad tag. Tags have no effect on how `qpk` resolves, locks, installs or publishes the package. `qpk publish --check` checks them as it checks all fields of the manifest.
- Set `package.standalone: false` in a package that only works inside its own repository. `qpk` then refuses to install it and says so. A project can still take its source with `source_only: true` on the dependency.
- Use `source_only: true` for a dependency that your build compiles itself. `qpk` gives your build the files as they are, and does not run a build of that package, unless your dependency has its own `build:` or another dependency needs the package built.
- A package in a repository with several packages can use another one from there. Name it in `quickpack.yaml` with its `repo:`, its `subdir:` and a version range, and write `.path = "../<name>"` in `build.zig.zon`, for example `../qsyaml`. In a user's project all packages of one kind lie side by side, each in a folder with its name in `quickpack.yaml`. So put packages that use each other side by side in your repository too, in folders with these names, and give them the same `kind:`. `qpk publish` refuses every other path with `..` in `build.zig.zon`, and in `build.zig`. Only a dependency from another repository may be named in both files, also as `../<name>`.
- A package at the top of its repository has its dependencies in two places: below it, in `.quickpack/libs/<name>`, when you or `qpk` build it, and beside it, in `../<name>`, when a project uses its source. To allow both, name the dependency twice in `build.zig.zon`, for example `.dep = .{ .path = "../dep" }` and `.own_dep = .{ .path = ".quickpack/libs/dep" }`, and let `build.zig` take the one that is there. Zig does not complain about a path that `build.zig` does not use.
- In a project, `files:` on a Git dependency lists the paths of the repository to install. For `backend:metal` and `backend:cuda` of Quicksilver, the list in the installed commit (`packages/quickpack/qpk-paths.tsv`) replaces it. `qpk` does not install other paths that you add there, and prints a note for each one.
- `qpk publish` checks such a neighbour (`../<folder>`) in the commit that you publish, so `quickpack.lock` need not name it. Its version there must fit your range, and it must not have `publish: false`. Only a dependency with `source_only: true` may have it, and only if you publish with a ready-built archive (`--asset`): users of that archive do not need the dependency. The test build takes its files from that commit. What the dependency itself takes from another repository comes from its own lock, so run `qpk install --frozen` in its folder before you publish. `qpk publish --apply` also stops if the dependency has no release tag yet, or if its folder changed since that tag. So publish it first. Then you can publish all packages of a repository from one commit. `release.json` names the version, tag and commit of each one. This does not apply with `files:`, `patches:`, an adapter or `rev:`, nor with `--source-archive`. If your lock names one of them, the lock counts as for every other dependency.
- A dependency with `source: path` works in your own project, and in a package that is itself a local folder. There the path starts at the folder of that package. `qpk` refuses it in every other package.
- Patches, adapter files and shims that your package names for a dependency are files of your package. Commit them, and put them into each ready-built archive, unless the dependency has `source_only: true`. `qpk` never looks for them in the project of the user.
- The adapter that your package gives a dependency may set variables for its build, and the user sees them before the approval. It may not set variables that decide which programs, libraries or caches the build uses, for example `PATH`, `HOME`, `DEVELOPER_DIR`, `GIT_*` or `ZIG_*`.
- After each change of `quickpack.yaml`, the version included, run `qpk lock` and commit `quickpack.lock`. `qpk publish` makes the same check as `qpk install --frozen` on the files of the commit, and stops if the manifest or a patch does not match the lock.

### Model Engine Package with Optional Weights & Recipes (`kind: model`)

To start a new one, use qpk 0.7.1 or newer and run this in an empty folder:

```sh
qpk init --template model-zig my-model
zig build
qsrv --engine ./zig-out/lib/libmy_model.dylib --model ./model
```

On Linux the library ends in `.so`. The first `zig build` downloads Quicksilver, about 10 MB. The new model repeats the prompt, and its small tokenizer knows only the text `Hello` and a few letters. Replace the functions in `src/model.zig` with your model. To write it in C or C++, use `model-c` or `model-cpp`; the file is then `src/model.c` or `src/model.cpp`. `qsrv check-abi --engine <library>` checks the library without weights.

A complete manifest has more parts:

```yaml
package:
  name: my-model
  version: 0.1.0
  kind: model
  license: Apache-2.0
  language: zig
  description: "Standalone qs_engine_plugin_init_v2 runner"

entrypoints:
  default:
    library: zig-out/lib/libmy_model{ext}
    symbol: qs_engine_plugin_init_v2
    build: zig build -Doptimize=ReleaseFast
  metal:
    library: zig-out/lib/libmy_model{ext}
    symbol: qs_engine_plugin_init_v2
    build: zig build -Doptimize=ReleaseFast

weights:
  MyModel-Q4:
    source: hf://org/MyModel-Q4@<40-char-commit-sha>
    optional: true
    size: 21474836480
    endpoints: [metal]
    files:
      config.json: "<64-hex-sha256>"
      model.safetensors: "<64-hex-sha256>"
      tokenizer.json: "<64-hex-sha256>"
```

- **Optional weights**: `optional: true` keeps `qpk install` fast by skipping multi-gigabyte downloads until requested via `qpk install --weight <name>` or interactively prompted by `qsrv`. Remove an optional weight pack without touching `quickpack.yaml` via `qpk uninstall --weight <name>`.
- **Per-file SHA-256 `files:` maps**: pin every weight/config/tokenizer file so `qpk install --weight` and `qpk verify` validate exact digests and resume safely across interrupted downloads.
- **A file set that several weight packs share**, such as a large table: publish it as a weight repository of its own. Put a `quickpack.yaml` into each pack that names it under `weights:`, without `optional: true`, with the same name, commit and `files:` map in all packs. `qpk` installs it with the first pack, beside it in `.quickpack/weights/`, and removes it with the last one. If the entries differ, `qpk` installs a second copy under a name with a suffix. So give changed files a new name.
- **Endpoint filtering**: set `endpoints: [metal]` or `endpoints: [cuda]` on backend-specific weight packs so incompatible packs are skipped by `qpk` and `qsrv`.
- **Chat template** (`chat_template.jinja` in the top folder of the package): add it if the model comes in weight packs without a chat template. `qsrv` finds it by its name, so `quickpack.yaml` has no field for it. It uses the file only if the weight pack has no template and the user names none. Put it into each ready-built archive too.
- **Serving recipes** (`recipes/<backend>/<device>.yaml`): bind variants to weight packs with `serve.weight`. [RECIPES.md](../packages/quickserve/RECIPES.md) is the full guide:

```yaml
recipe:
  schema: 2
target:
  os: macos
  arch: arm64
  gpu_family: apple10
serve:
  weight: MyModel-Q4
  engine_options:
    quant: q4
```

#### Engine Options Schema Contract (`qs_engine_options_schema_v1`)

Model engines that accept open-time options (`Open.options_json`, set via `serve.engine_options` in recipes or `--engine-options` on the CLI) should declare them once in code as a single `comptime []const qe.OptionSpec` table (`packages/quickengine/src/options_schema.zig`) and export the optional copy-out C ABI symbol `qs_engine_options_schema_v1` alongside `qs_engine_plugin_init_v2` ([packages/quickengine/include/quickengine.h](../packages/quickengine/include/quickengine.h)):

```c
// Symbol name: "qs_engine_options_schema_v1" (QS_MAX_OPTIONS_SCHEMA_BYTES = 65536)
// Returns the exact UTF-8 JSON byte length. Copies into out_buf without NUL iff
// out_buf != NULL && cap >= needed; otherwise writes nothing. Must not open a
// model, touch weights, or allocate GPU resources.
size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap);
```

In Zig, use the single-owner helpers from `quickengine` so help output, `qsrv` pre-load validation, and engine `open()` cannot drift:

```zig
const qe = @import("quickengine");

pub const ENGINE_OPTIONS = [_]qe.OptionSpec{
    .{
        .name = "prefill_chunk",
        .kind = .integer,
        .default_json = "512",
        .min_int = 1,
        .help = "Prompt tokens processed per chunk.",
    },
    .{
        .name = "route",
        .kind = .choice,
        .choices = &.{ "auto", "hint8", "oq4e" },
        .default_json = "\"auto\"",
        .help = "Weight/kernel route. 'auto' detects from model files.",
    },
};

pub export fn qs_engine_options_schema_v1(out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    return qe.copyOutOptionsSchemaJson(&ENGINE_OPTIONS, out_buf, cap);
}
```

Contract rules:
- **Supported option kinds:** `integer`, `number`, `boolean`, `string`, `path`, and `choice` (with optional `min`/`max` bounds on numeric kinds and optional `applies_to` route tags shown in help text). Reuse canonical cross-engine names (`prefill_chunk`, `draft_model`, `route`, `kv_cache` / `kv_quant`) where applicable.
- **Zero-drift validation:** call `qe.validateOptionsJsonSpecs` against the same `ENGINE_OPTIONS` table inside `open()`, and call `qe.checkOptionSpecs` in your engine's unit tests.
- **Host behavior:** `qsrv recipe help` queries `qs_engine_options_schema_v1` without loading weights and prints each option's effective value, provenance (`from <recipe|flag>` vs `default`), choices, bounds, `applies_to`, and help text. `qsrv` (the server) and `qsrv bench` validate merged `serve.engine_options` + `--engine-options` pre-load on the same loaded library handle before loading the tokenizer or weights (unknown schema versions or unknown option kinds skip the early check with a note and defer to `open()`).
- **Discovery:** `qpk inspect` recognizes `qs_engine_options_schema_v1` as a built-in Quicksilver contract without requiring a custom header and surfaces it in `entrypoint.options_schema_symbol`. See [packages/quickengine/README.md](../packages/quickengine/README.md#engine-options) and [packages/quickserve/README.md](../packages/quickserve/README.md#commands) for usage examples.

#### Check the engine

After `qpk build`, run `qsrv check-abi` in the package folder. It loads the engine the way the server does, without weights, and names each check that fails. The exit code is 0 if no check failed, so CI can use it. `--json` prints the report as JSON (`qsrv.check_abi.v1`). See [what it does not test](../packages/quickserve/README.md#commands).

### Metal Kernel Package (`kind: kernel`)

To start a new one, use qpk 0.7.1 or newer and run this in an empty folder:

```sh
qpk init --template kernel-kgdag my-kernel
zig build test
```

The kernel multiplies BF16 values by a number. `zig build` writes its Metal source to `zig-out/kernels/scale.metal`. To make it your own, change the C++ code in `kernels/scale.qkh.hpp` and the same calculation in Zig in `src/graph.zig`. That file also describes the operands. The loop, and the code that reads and writes the values, come from Quicksilver.

- `zig build test` tests the calculation in Zig, and stops if the parts of the kernel do not fit together. On a Mac it also compiles the Metal source with Xcode, and finds a function that is not inlined or a local array that is not in registers. On Linux it says that this check did not run.
- `zig build gpu-test` runs the kernel on the GPU of a Mac and compares each bit with the calculation in Zig. `zig build test` does not run the kernel, so use both.

### GPU Backend Plugin (`kind: backend`)

```yaml
package:
  name: my-backend
  version: 0.1.0
  kind: backend
  license: Apache-2.0
  header: include/quicksilver_backend.h

entrypoints:
  default:
    library: zig-out/lib/libmy_backend{ext}
    symbol: qs_backend_plugin_init_v3
    build: zig build -Doptimize=ReleaseFast
```

Backend plugins must export `qs_backend_plugin_init_v3` matching `QS_BACKEND_ABI_VERSION` in `packages/quicksilver-core/include/quicksilver_backend.h`.

### Commands (`bin:`)

A package that ships a command-line program declares it in the root `bin:` map. Each key is a command name, and each value is a path relative to the package folder:

```yaml
bin:
  mytool: zig-out/bin/mytool
```

- A command name has 1 to 128 characters from `A-Z`, `a-z`, `0-9`, `.`, `_` and `-`. It must not be `.`, start with `-`, contain `..`, or be a Git metadata name such as `.git` or `git~1` (`isSafeName` in `packages/quickpack/src/manifest.zig`).
- A path must not be empty, start with `/` or `-`, or contain `\`, control characters, or empty, `.` or `..` parts (`isSafeRelPath`).
- qpk refuses a bad name or path, or a repeated name, with `InvalidManifest` when it reads the manifest.
- qpk reserves `qpk-env`, `qpk-env.fish`, `env`, and `env.fish` and refuses them as `bin:` command names (`InvalidManifest` / `InvalidBinEntry`).
- A user who installs your package by name for themselves (`qpk install -g <name>`) gets its commands. If the package has no `entrypoints:`, an install from source builds it with its `scripts.build`, after the approval of the user. It runs no other script.
- In a project, and as a dependency of another package, your package gives only its files: qpk builds no program and asks nothing. So a library can also have a program. A dependency that needs the program there says so with its own `build:`.
- The target must exist after the build of your package, be a regular file and be executable. In a project, a `build:` of the dependency replaces your build, and qpk does not ask for the target then. Otherwise the install stops with `BinTargetNotFound`, `BinTargetNotRegular` or `BinTargetNotExecutable` (`packages/quickpack/src/bin_links.zig`). qpk checks this before it replaces the live install, so a failed check changes nothing. A `qpk add` in a project does not check, so the next `qpk install` reports the problem.

qpk reconciles commands only for a [user install](QUICKPACK-DESIGN.md#when-qpk-installs-for-your-user), across every mutating command (`qpk install`, `qpk add -g`, `qpk update -g`, `qpk rollback -g`, `qpk remove`, `qpk uninstall`, `qpk clean -g`). It links only direct dependencies of the user-global manifest, never transitive dependencies. A project install, project `qpk add`, `qpk add --no-install`, `qpk lock`, `qpk approve`, `--no-build`, and `--weight` do not add new command links. qpk ignores the `bin:` map of the root project. For the example above, the user gets the symlink `~/.local/bin/mytool`, which points to `zig-out/bin/mytool` in the installed copy of the package under `$QUICKPACK_HOME/global/.quickpack/`. Across installs, the first package that links a name keeps it. Within one install, a repeated name stops the install. [Package commands](QUICKPACK-DESIGN.md#package-commands-bin) describes the name clashes that qpk refuses, and [PATH and shell start files](QUICKPACK-DESIGN.md#path-and-shell-start-files) the start files that it can edit.

---

## 3. Inspecting Dylib Binding Points (`qpk inspect`)

`qpk inspect` extracts exported symbols from Mach-O 64-bit (including Universal/Fat) and ELF 64-bit shared libraries directly in pure Zig — without `dlopen` or external `nm` — and joins them with signatures and doc comments parsed from C headers (plus built-in Quicksilver contract summaries for `qs_engine_plugin_init_v2`, `qs_engine_options_schema_v1`, `qs_engine_register_model`, `mlx_serve_engine_v1`, `qs_backend_plugin_init_v3`, `qs_ext_init_backend`, and `qs_ext_shutdown`).

### Usage & Piping

Stdout contains **only** the serialized output (all diagnostics go to stderr), making `qpk inspect` safe to pipe into files, `jq`, FFI generators, or agent contexts:

```sh
# 1. Inspect the current project (uses quickpack.yaml entrypoint + package.header):
qpk inspect > bindings.json

# 2. Inspect an installed dependency in .quickpack/:
qpk inspect quickengine > quickengine-bindings.json

# 3. Inspect any dylib/so directly (works cross-platform, e.g. inspecting Linux .so on macOS):
qpk inspect zig-out/lib/libquickdevice.dylib --header packages/quickdevice/include/quickdevice.h > quickdevice.json

# 4. Generate Markdown documentation:
qpk inspect --format md > BINDINGS.md

# 5. Query with jq:
qpk inspect zig-out/lib/libquicksilver.dylib | jq '.symbols[] | select(.role == "entrypoint" or .role == "shutdown")'
qpk inspect zig-out/lib/libquicksilver.dylib | jq '.symbols[] | select(.documented == false) | .name'
```

Header-only mode: if a project or installed package declares `package.header` (or `--header` is supplied) before the shared library has been built, `qpk inspect` still succeeds with `"binary.present": false` and lists all header-declared symbols and docs.

### JSON Schema (`quickpack.inspect.v1`)

```json
{
  "schema": "quickpack.inspect.v1",
  "target": "quicksilver",
  "endpoint": "metal",
  "package": {
    "name": "quicksilver",
    "version": "0.1.0",
    "kind": "lib",
    "header": "include/quicksilver.h"
  },
  "binary": {
    "path": "zig-out/lib/libquicksilver.dylib",
    "present": true,
    "format": "macho64",
    "arch": "arm64"
  },
  "entrypoint": {
    "symbol": "qs_ext_init_backend",
    "shutdown_symbol": "qs_ext_shutdown",
    "options_schema_symbol": null
  },
  "headers": ["include/quicksilver.h", "packages/quicksilver-core/include/quicksilver_backend.h", "include/quicksilver_ext.h"],
  "summary": {
    "symbol_count": 42,
    "documented_count": 42,
    "undocumented_count": 0,
    "header_only_count": 0
  },
  "symbols": [
    {
      "name": "qs_ext_init_backend",
      "kind": "function",
      "role": "entrypoint",
      "in_binary": true,
      "documented": true,
      "doc_source": "header",
      "signature": "int qs_ext_init_backend(int backend_kind)",
      "return_type": "int",
      "params": "int backend_kind",
      "header": "include/quicksilver_ext.h",
      "line": 65,
      "doc": "Select active backend before first op..."
    }
  ],
  "header_only": []
}
```

Field meanings:
- `entrypoint.options_schema_symbol`: `"qs_engine_options_schema_v1"` when the binary exports (or header declares) the optional engine option schema contract, else `null`.
- `symbols[].kind`: `"function"`, `"data"` (e.g. `extern const MlxServeEngine mlx_serve_engine_v1`), or `"other"`.
- `symbols[].role`: `"entrypoint"`, `"shutdown"`, `"exported"`, or `"header_only"`.
- `symbols[].doc_source`: `"header"` (matched in parsed C headers), `"builtin_contract"` (well-known Quicksilver ABI symbol), or `"none"` (undocumented export).
- `header_only`: declarations present in parsed C headers that are not exported by the built binary (useful for spotting stale headers or missing exports).

---

## 4. End-to-End Build, Verify, and Publish Checklist

```sh
# 1. Build the package for the active target
qpk build

# 2. Verify ABI exports & documentation parity
qpk inspect > bindings.json
qpk resolve

# 3. Run security, lockfile, and license gates
qpk scan .quickpack
qpk verify
qpk licenses

# 4. Check that each package in the last commit (HEAD) can be published:
#    manifest, version, pinned dependencies, lock, security scan, --asset archives,
#    and whether Git can make the version tags. Reads the committed files, and
#    the installed packages in .quickpack/ for the license check.
#    A package with a build.zig is built in a temporary copy.
#    Git stores the tag objects (git mktag), but no tag name points to them.
#    Uploads nothing and does not sign. With signing on, it checks the format of the release key.
#    It stops if publish.sign is true and publish.signing_key is not set.
#    It checks only the --asset archives that you pass, so pass the same ones as for --apply.
qpk publish --check

# 5. Publish. First check the signing settings (see "Sign your releases").
qpk config list
qpk publish --apply
```

`qpk publish --apply --tag-only` does the same checks, then makes only the local version tags. It makes no GitHub release and prints the `git push` command for the new tags. `--remote <name>` names the Git remote of the GitHub repository. The default is `origin`.

### Sign your releases

A signature is a short file that only the holder of a private key can make. Anyone with the matching public key can check it. A fingerprint is a short text form of a public key, such as `SHA256:<base64>`. Your publisher name is the GitHub account or organization that owns the repository, the `<publisher>` in `github:<publisher>/<repo>`.

This page uses two keys:

- The release key signs the release. Every release has the file `SHA256SUMS`, which lists the SHA-256 of each archive. A signed release also has `SHA256SUMS.sig`, the signature of that list, and `release.pub`. `release.pub` is the public half of the release key, the publisher key.
- The Git signing key signs the Git tag that `qpk publish --apply` makes. This tag signature is separate from the release signature.

#### Why sign

Users install your ready-built archives only from a signed release, and only after they trust your publisher key. A ready-built archive runs no build on the user's computer, so it needs no build approval there. The signature check takes the place of that approval. Without a signature, `qpk` uses only your source archive and builds it on the user's computer. That source archive must contain no ready-built binaries.

#### What you need

- The command `gh`, logged in (`gh auth status`) to an account that can write to the repository. `qpk` uses it to make the release and upload the files.
- A clean working tree (`git status` shows nothing).
- Your commit on the default branch of the GitHub repository, pushed.
- A Git signing key. `qpk publish --apply` runs `git tag -s`, and stops if GitHub does not mark the tag as verified. For an SSH key, run `git config gpg.format ssh` and `git config user.signingkey <key>`. `<key>` is the path of the key file, or of its `.pub` file when `ssh-agent` holds the key. It can be the release key or another key.
- GitHub's rules for a verified tag: add the `.pub` file of the Git signing key to your GitHub account as a Signing Key (Settings, SSH and GPG keys). Set `user.email` to a verified email address of that account.
- A release key: an OpenSSH key of type `ssh-ed25519`, `ssh-rsa`, `ecdsa-sha2-nistp256`, `ecdsa-sha2-nistp384`, `ecdsa-sha2-nistp521`, `sk-ssh-ed25519@openssh.com` or `sk-ecdsa-sha2-nistp256@openssh.com`.
- `ssh-keygen` from OpenSSH 8.2 or later.

#### Make a release key

Use a key only for releases, not your SSH login key. You can also use it as your Git signing key.

The short way makes a key without a passphrase, selects it, and turns signing on:

```sh
qpk key generate release
qpk key select release
qpk config set publish.sign true
```

The key is the file `~/.config/qpk/keys/release`, or `$XDG_CONFIG_HOME/qpk/keys/release` if that variable is an absolute path. Keep a backup of it in a safe place. `qpk key generate` never replaces a key. `qpk key list` shows your keys and which one is selected. `qpk key show` prints the fingerprint of the selected key, and `qpk key export` its public key as one line. `select`, `show` and `export` also take the name of a key, or a path with a `/`. After this short way, continue at [Give users your fingerprint](#give-users-your-fingerprint).

For a key with a passphrase, use the standard OpenSSH command. This is not a `qpk` command:

```sh
ssh-keygen -t ed25519 -C "<publisher> qpk release" -f ~/.ssh/qpk_release_ed25519
```

`ssh-keygen` asks for a passphrase. If you set one, use Case B in [Configure once](#configure-once). It writes the private key to `~/.ssh/qpk_release_ed25519` and the public key to `~/.ssh/qpk_release_ed25519.pub`. Keep the private key secret. Keep a backup of it in a safe place. If you lose it, you must change your key, and every user must trust the new key.

#### Configure once

Look at the first line of the private key file:

```sh
head -1 ~/.ssh/qpk_release_ed25519
```

Then set the release key for your case.

Case A: the first line is `-----BEGIN OPENSSH PRIVATE KEY-----`, and the key has no passphrase. Set the path of the private key:

```sh
qpk config set publish.signing_key ~/.ssh/qpk_release_ed25519
```

Case B: the key has a passphrase, or the first line is different, for example `-----BEGIN RSA PRIVATE KEY-----`. Load the key into `ssh-agent`, then set the path of the `.pub` file. If the `.pub` file is missing, make it first with `ssh-keygen -y -f ~/.ssh/qpk_release_ed25519 > ~/.ssh/qpk_release_ed25519.pub`.

```sh
ssh-add ~/.ssh/qpk_release_ed25519
qpk config set publish.signing_key ~/.ssh/qpk_release_ed25519.pub
```

Never set a private key file whose first line is not `-----BEGIN OPENSSH PRIVATE KEY-----`. `qpk publish --check` and `qpk publish --apply` refuse such a key. They also refuse a private key file that other users of the computer can read: run `chmod 600` on it.

In both cases, turn signing on:

```sh
qpk config set publish.sign true
```

`qpk` signs only when `publish.sign` is `true`. A release key alone does not sign.

These commands write your global config, `~/.config/qpk/config.yaml`. If `XDG_CONFIG_HOME` is an absolute path, the file is `$XDG_CONFIG_HOME/qpk/config.yaml`. To set a value for one Git repository only, add `--local`. `qpk` then writes `qpk-config.yaml` inside the `.git` folder of the repository, so Git never commits it. All worktrees of one clone share this file. A local value replaces the global value. `qpk config list` shows each value and its source, for example `publish.sign=true (local)` or `(global)`.

#### Give users your fingerprint

Do this before your first signed release. Print the fingerprint with OpenSSH:

```sh
ssh-keygen -lf ~/.ssh/qpk_release_ed25519.pub
```

The output is `<bits> SHA256:<base64> <comment> (<TYPE>)`. The second field is your fingerprint. For a key from `qpk key generate`, use `qpk key show` and `qpk key export` instead. `qpk` shows users the same `SHA256:<base64>` text when it asks them to trust you. Put the fingerprint and the full line of the `.pub` file on a channel outside the repository and its releases, for example your website.

> **Trust warning:** A public key in the same repository or release only shows that one account uploaded the key and the archives. It does not prove who the publisher is. Users must compare the fingerprint with one from another source before they trust it.

The section [Signed releases](../packages/quickpack/README.md#signed-releases) of the quickpack README shows how users trust your key.

#### Name the keys of your dependencies

If your package needs a package of another publisher, and names it by a version, also name the key that must sign its releases:

```yaml
schema: 2
package:
  name: my-pkg
  version: 0.1.0
libs:
  fastmath:
    source: github
    repo: acme/fastmath
    version: ^2.0.0
    publisher_key: ssh-ed25519 AAAA...
```

`qpk` then takes `fastmath` only from a release with a signature of this key, and stops for a missing or other signature. This holds for the source archive too, and also without a terminal.

- **Where the key comes from:** get the key line, or its fingerprint, from the publisher's own channel. If you trust the publisher already (`qpk trust add`), `qpk add acme/fastmath@^2.0.0` writes the line for you.
- **Who must do this:** `qpk publish` refuses a release that names a package of another publisher by a version and has no `publisher_key:` for it. Packages of `quicksilver-ai` do not need it, because `qpk` has that key from the start. A dependency with a full commit needs no key: the commit says already which files it means.
- **`schema: 2`:** the key needs this line at the top of the file. An older `qpk` then says that it needs an update.
- **When the publisher changes its key:** write a list with the old and the new key, and make a new release of your package. Take the old key out when no version in your range needs it.

```yaml
    publisher_key:
      - ssh-ed25519 AAAA...old
      - ssh-ed25519 AAAA...new
```

**What your users see.** A user who accepted your key accepts the keys that you name too: `qpk` installs the ready-built archive of `fastmath` without a question. This counts only for a publisher whose key the user does not have. If the user trusts another key for it, both must fit, and `qpk` stops and shows them. If two packages name keys for one dependency, its release must satisfy both.

#### Publish

```sh
qpk publish --apply
```

In a repository with several packages, this publishes the package in the top folder and every package under `packages/`. `--package <name>` takes only one of them. To publish a package in another folder, name the folder: `qpk publish --apply --folder src`. Write the path from the top folder of the repository.

Without `--asset`, the release has only your source archive. `qpk` still signs it, but users build it from source. In a script, add `--yes`. A published version cannot change, so raise the version to correct a mistake.

If your package is in a subfolder of the repository, its release does not get the `CITATIONS.md` of the top folder. If you want one in the release, put a `CITATIONS.md` in the package's own folder.

To add ready-built archives, pass each one with `--asset`:

```sh
qpk publish --apply --asset ./my-pkg-0.1.0-darwin-arm64.tar.gz
```

Each ready-built archive needs a description file beside it, `<archive>.meta.json`, or `--asset <archive>=<meta.json>`. [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#ready-built-packages-1641) lists its fields.

When it signs, `qpk publish --apply` does these steps:

1. It writes your public key to `release.pub` and lists that file in `SHA256SUMS`.
2. It signs `SHA256SUMS` with `ssh-keygen -Y sign` in the namespace `qpk-release`. The result is `SHA256SUMS.sig`.
3. It checks the new signature against `release.pub`.
4. It uploads `release.pub`, `SHA256SUMS` and `SHA256SUMS.sig` with the release.

`qpk` writes `release.pub` itself when it signs, and refuses a `release.pub` that you pass with `--asset`. To change the signing for one publish:

```sh
qpk publish --apply --sign-key ~/.ssh/other_ed25519   # signs with this key, also when publish.sign is false
qpk publish --apply --no-sign                         # does not sign
```

If `publish.sign` is `true` but `publish.signing_key` is not set, `qpk publish` stops and tells you what to set. If `publish.signing_key` is set but `publish.sign` is not `true`, `qpk publish --apply` stops before it makes the tag, and `--check` warns. The same applies to a `quicksilver-ai` repository without a key. To publish without a signature, pass `--no-sign`.

#### Test as a user

After the release, install it as a new user would. Use an empty folder outside the repository and an empty config folder, so that no trusted key applies. A test folder inside the repository makes the working tree dirty, and the next publish stops. On a terminal, first run `qpk add` without the flag:

```sh
mkdir /tmp/sign-test && cd /tmp/sign-test
qpk init sign-test
XDG_CONFIG_HOME="$PWD/config" qpk add github:<publisher>/<repo>@<version>
```

If one of your ready-built archives matches this computer, `qpk` asks whether to trust you. Check that the fingerprint in the question is equal to the one that you published. Then answer `N`. `qpk` then takes the source archive. In a project, `qpk add` does not build, so it asks nothing more. Next, in another empty folder, test the way that CI uses:

```sh
mkdir /tmp/sign-test-ci && cd /tmp/sign-test-ci
qpk init sign-test-ci
XDG_CONFIG_HOME="$PWD/config" qpk add github:<publisher>/<repo>@<version> \
  --trust-publisher <publisher>=SHA256:<base64>
```

For a package in a folder of the repository, write `github:<publisher>/<repo>//<folder>@<version>`. On a computer that matches one of your ready-built archives, `qpk` prints `qpk: <package>: ready-built for ...`. If the signature is missing, wrong, or made with another key, `qpk` stops with `InvalidReleaseSignature`.

#### Change your key

This part is for a release key that was not stolen. For a stolen key, see [If your release key was stolen](#if-your-release-key-was-stolen).

When you sign with a new key, users who trust only your old key cannot install the new release. `qpk` stops for them, also for the source archive. A user can trust more than one key for the same publisher. `qpk trust add` adds a key and keeps the others. So change the key in this order:

1. Make the new key, and keep a backup of its private key.
2. Publish the new fingerprint and the full `.pub` line on your other channel.
3. Ask users to add the new key with `qpk trust add` and to keep the old key. With the old key, they can still install your older releases.
4. Tell CI users to pass `--trust-publisher` twice during the change, once with the old and once with the new fingerprint. Or they use `qpk trust add` for both keys.
5. Wait until your users have added the new key.
6. Set `publish.signing_key` to the new key. In Case B, run `ssh-add` for the new key first.
7. If the release key is also your Git signing key, change `user.signingkey`. Add the new `.pub` file on GitHub as a Signing Key.
8. Publish the next release.

#### If your release key was stolen

Do these steps yourself at once. Do not wait for users:

1. Make a new key, as in [Make a release key](#make-a-release-key).
2. On your own channel, publish the new fingerprint and the full `.pub` line. Say that the old fingerprint is revoked.
3. Set `publish.signing_key` to the new key. In Case B, run `ssh-add` for the new key first.
4. If the old key was also your Git signing key, delete it on GitHub (Settings, SSH and GPG keys). Set `user.signingkey` to the new key, and add the new `.pub` file on GitHub as a Signing Key.
5. Publish each version that users still need again, as a new version signed with the new key.

Then tell users to do these steps at once, on every computer and in every CI job:

1. Refuse the old key for good with `qpk trust revoke SHA256:<old>`. This also holds if another package names the old key for yours. Then remove it with `qpk trust remove <publisher> --fingerprint SHA256:<old>`. Check that this prints `removed 1 key(s) for <publisher>`. Without `--fingerprint`, `qpk trust remove` also removes the new key if the user already added it.
2. Change every `--trust-publisher <publisher>=SHA256:<old>` to the new fingerprint. Delete every CI `qpk trust add` line for the old key. Never trust both keys.
3. Add the new key with `qpk trust add <publisher> "<new .pub line>"`.

After that, every release signed with the old key stops for them at its next download, also locked versions. `qpk install --frozen` checks every locked release at once. Tell users to move to the versions that you published again with the new key.

#### Stop signing

If you stop signing, users who trust your key cannot install your new releases. Announce it on your own channel. Users who confirm it there run `qpk trust remove <publisher>`.

[QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#ready-built-packages-1641) gives the rules that `qpk` uses to check signatures.

### List your packages on qsrv.ai

[qsrv.ai](https://qsrv.ai) lists GitHub organizations and personal GitHub accounts with their repositories. `<org>` is the name of either. You need no account on qsrv.ai: your SSH key signs each change. It must be an `ssh-ed25519` key, for example your release key. A listing helps users to find a package. It does not make the package trusted, and it does not replace a signed release.

1. Print your public key with `qpk key export`. Commit this line as the file `qsrv.pub` at the root of the public GitHub repository `<org>/.github`.
2. Register the organization, then add each repository:

```sh
qpk registry register <org>
qpk registry add <org>/<repo>
```

3. Look at the result with `qpk registry show <org>`.

To help users find your package in the search, add [`tags:`](#native-c-abi-library-kind-lib) under `package:` in `quickpack.yaml`.

Instead of `qpk registry add`, you can run `qpk publish --apply --register`. It signs the release and the listing with the same key. Before it changes anything on GitHub, `qpk` checks that the organization is registered and that your key is a member. It lists the repository only after every release is public. If only the listing fails, the release stays public: run `qpk registry add <org>/<repo>`. `qpk publish --check --register` checks the same and changes nothing.

`qpk` signs with the selected key. To use another one, add `--key <name|path>`. Before it signs, `qpk` checks that the text from the registry is for exactly your change. If a command stops after it signed, the change can still be made: look at `qpk registry history <org>` before you try again.

`qpk registry remove <org>/<repo>` takes a repository off the list. The repository and its releases stay on GitHub.

#### In CI

Store the private key as a secret of your CI, here `RELEASE_KEY`, and write it to a file that only this job can read. Then no command asks a question:

```sh
umask 077
printf '%s\n' "$RELEASE_KEY" > "$RUNNER_TEMP/release-key"
qpk publish --apply --yes --register --sign-key "$RUNNER_TEMP/release-key"
```

This key signs the release too, so your users must trust it. Do not store the owner's key in CI. Invite the CI key as a member: a member can add repositories, but not remove them or change other members. The job also needs a [Git signing key](#what-you-need) for the tag.

#### Members

The key that registered the organization is the owner. Other people can get their own access. A role on qsrv.ai gives no access on GitHub, and users do not trust a member's key because of it.

| Command | Who can use it | What it does |
| --- | --- | --- |
| `qpk registry invite <org> <key>` | owner, admin | Makes a key a member. A member can add repositories. |
| `qpk registry promote\|demote <org> <member>` | owner | Makes a member an admin, or an admin a member. |
| `qpk registry revoke <org> <member>` | owner; admin for members | Removes a member. |
| `qpk registry transfer <org> <member>` | owner | Makes another member the owner. The old owner becomes an admin. |
| `qpk registry alias <org> <alias>` | everyone, for their own key | Sets a public name. `''` removes it. |
| `qpk registry describe <org> <text>` | owner, admin | Sets the public description of the organization. `''` removes it. |
| `qpk registry delete <org>` | owner | Removes the organization forever. Nobody can register the name again. `qpk` asks for the name first; a script needs `--yes`. |

`<key>` is the name of one of your keys, or a path with a `/` to a `.pub` file, for example `./ann.pub`. `<member>` is a fingerprint or an alias. `qpk` prints the fingerprint before it signs. An alias proves nothing: compare the fingerprint before you give somebody a role.

`qpk registry revoke` works on qsrv.ai only. The person keeps their access on GitHub, and users who trust their key still trust it. If a key was stolen, also do the steps in [If your release key was stolen](#if-your-release-key-was-stolen).

To replace your own key, make a new one and run `qpk registry rotate <org> <new-key>`, still with the old key selected. If you are the owner, first replace `qsrv.pub` on GitHub with the new public key. Then select the new key. Your users must also trust it before you sign releases with it: see [Change your key](#change-your-key).

### Add a package to an app

For consumer apps adding a local or remote package (`qpk init` creates a starter `quickpack.yaml`, `.gitignore` with Quickpack and Zig/OS/editor ignores, and `.quickpack/`, defaulting `package.name` to the current folder name if omitted; `--force` overwrites `quickpack.yaml` and ensures `.gitignore` has the Quickpack entries while preserving existing rules, line endings, and file mode):

```sh
qpk init my-app
qpk add path:../my-model --no-install
qpk approve my-model --endpoint metal
qpk install --allow-builds
qpk inspect my-model
qsrv recipe show
qsrv recipe help
```
