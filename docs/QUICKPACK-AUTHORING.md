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
- Always use `{ext}` in `library:` so `qpk` resolves `.dylib` on macOS and `.so` on Linux.
- Declare `package.header` pointing to your umbrella C header (local `#include "..."` files are followed automatically by `qpk inspect`).
- Document every exported C function or `extern const` symbol with an immediately preceding `//` or `/* ... */` comment (no blank line between the comment and the declaration).
- Set `package.standalone: false` in a package that only works inside its own repository. `qpk` then refuses to install it and says so. A project can still take its source with `source_only: true` on the dependency.
- In a project, `files:` on a Git dependency lists the paths of the repository to install. For Quicksilver's own packages, the list in the installed commit (`scripts/qpk-paths.tsv`) replaces it. `qpk` does not install other paths that you add there, and prints a note for each one.

### Model Engine Package with Optional Weights & Recipes (`kind: model`)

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
- **Endpoint filtering**: set `endpoints: [metal]` or `endpoints: [cuda]` on backend-specific weight packs so incompatible packs are skipped by `qpk` and `qsrv`.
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
- **Host behavior:** `qsrv recipe help` queries `qs_engine_options_schema_v1` without loading weights and prints each option's effective value, provenance (`from <recipe|flag>` vs `default`), choices, bounds, `applies_to`, and help text. `qsrv serve` and `qsrv bench` validate merged `serve.engine_options` + `--engine-options` pre-load on the same loaded library handle before loading the tokenizer or weights (unknown schema versions or unknown option kinds skip the early check with a note and defer to `open()`).
- **Discovery:** `qpk inspect` recognizes `qs_engine_options_schema_v1` as a built-in Quicksilver contract without requiring a custom header and surfaces it in `entrypoint.options_schema_symbol`. See [packages/quickengine/README.md](../packages/quickengine/README.md#engine-options) and [packages/quickserve/README.md](../packages/quickserve/README.md#commands) for usage examples.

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

Backend plugins must export `qs_backend_plugin_init_v3` matching `QS_BACKEND_ABI_VERSION` in `include/quicksilver_backend.h`.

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
- The target must exist after the build, be a regular file and be executable. Otherwise the install stops with `BinTargetNotFound`, `BinTargetNotRegular` or `BinTargetNotExecutable` (`packages/quickpack/src/bin_links.zig`). qpk checks this before it replaces the live install, so a failed check changes nothing. `qpk add` does not check, so the next `qpk install` reports the problem.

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
  "headers": ["include/quicksilver.h", "include/quicksilver_backend.h", "include/quicksilver_ext.h"],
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
#    Makes no tag, uploads nothing, does not sign and does not test the release key.
#    It stops if publish.sign is true and publish.signing_key is not set.
#    It checks only the --asset archives that you pass, so pass the same ones as for --apply.
qpk publish --check

# 5. Publish. First check the signing settings (see "Sign your releases").
qpk config list
qpk publish --apply
```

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

Use a key only for releases, not your SSH login key. You can also use it as your Git signing key. Make it with the standard OpenSSH command. This is not a `qpk` command:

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

Never set a private key file whose first line is not `-----BEGIN OPENSSH PRIVATE KEY-----`. `qpk` then signs with OpenSSL instead of OpenSSH. It gives no error, but users cannot check that signature.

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

The output is `<bits> SHA256:<base64> <comment> (<TYPE>)`. The second field is your fingerprint. `qpk` shows users the same `SHA256:<base64>` text when it asks them to trust you. Put the fingerprint and the full line of the `.pub` file on a channel outside the repository and its releases, for example your website.

> **Trust warning:** A public key in the same repository or release only shows that one account uploaded the key and the archives. It does not prove who the publisher is. Users must compare the fingerprint with one from another source before they trust it.

The section [Signed releases](../packages/quickpack/README.md#signed-releases) of the quickpack README shows how users trust your key.

#### Publish

```sh
qpk publish --apply
```

Without `--asset`, the release has only your source archive. `qpk` still signs it, but users build it from source. In a script, add `--yes`. A published version cannot change, so raise the version to correct a mistake.

After GitHub publishes an SSH-signed release, qpk anonymously checks that GitHub identifies the exact repository as public. It skips notification for private, internal or unknown visibility, custom GitHub API or registry settings, non-GitHub hosts, unsigned or PEM releases, `--check` and `--tag-only`. Use **`qpk publish --apply --no-notify`** to skip both the automatic check and notification. Explicit `--register` still checks public visibility on the canonical registry.

For a confirmed public repository, qpk sends only the signed release's `tag` and `commit` as JSON in a POST to `https://qsrv.ai/api/releases/{org}/{repo}`. Neither request uses GitHub credentials or follows redirects. Each has a three-second process deadline. HTTP 202 queues independent verification of `SHA256SUMS` in the `qpk-release` namespace using the registered SSH key. HTTP 404 means the repository is unlisted. Notification failures never change publication success.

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

When `qpk` signs with an OpenSSH key, it writes `release.pub` itself and refuses a `release.pub` that you pass with `--asset`. To change the signing for one publish:

```sh
qpk publish --apply --sign-key ~/.ssh/other_ed25519   # signs with this key, also when publish.sign is false
qpk publish --apply --no-sign                         # does not sign
```

If `publish.sign` is `true` but `publish.signing_key` is not set, `qpk publish` stops and tells you what to set.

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

1. Remove the old key with `qpk trust remove <publisher> --fingerprint SHA256:<old>`. Check that it prints `removed 1 key(s) for <publisher>`. Without `--fingerprint`, `qpk trust remove` also removes the new key if the user already added it.
2. Change every `--trust-publisher <publisher>=SHA256:<old>` to the new fingerprint. Delete every CI `qpk trust add` line for the old key. Never trust both keys.
3. Add the new key with `qpk trust add <publisher> "<new .pub line>"`.

After that, every release signed with the old key stops for them at its next download, also locked versions. `qpk install --frozen` checks every locked release at once. Tell users to move to the versions that you published again with the new key.

#### Stop signing

If you stop signing, users who trust your key cannot install your new releases. Announce it on your own channel. Users who confirm it there run `qpk trust remove <publisher>`.

[QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#ready-built-packages-1641) gives the rules that `qpk` uses to check signatures.

### Manage publisher keys and `qsrv.ai` registry listings (`#1997`)

`qpk key` manages local Ed25519 signing keys (without overwriting existing keys), and `qpk registry` manages accountless organization listings, roles, aliases, and key rotations on [qsrv.ai](https://qsrv.ai) (`QSRV-REGISTRY-OPENAPI.yaml`).

> **Security boundary:** GitHub remains the release host. Registry membership controls repository listings on `qsrv.ai` only — it never grants GitHub write access, and `qpk registry` never writes to consumer `allowed_signers` (`qpk trust`). Consumers still pin publisher keys explicitly via `qpk trust add` or `--trust-publisher`.

#### 1. Local & CI publisher key management (`qpk key`)

```sh
# Generate an Ed25519 publisher keypair under ~/.config/qpk/keys/default (0600 private, comment-free .pub)
qpk key generate --name release --select --enable-sign

# Noninteractive CI selection of an existing key (writes publish.signing_key; never logs private bytes)
qpk key select ~/.ssh/ci_release_ed25519 --local --enable-sign

# Inspect fingerprint and canonical public key
qpk key inspect
qpk key list

# Export a comment-free OpenSSH public key line for `<org>/.github`'s `qsrv.pub`
qpk key export release --out qsrv.pub
```

#### 2. Register an organization and delegate roles (`qpk registry`)

1. Commit the exported comment-free public key to `<org>/.github` at `qsrv.pub`.
2. Register the organization (uses `https://qsrv.ai` directly; `https://qslv.ai` normalizes locally to `https://qsrv.ai` and signed requests never follow redirects):

```sh
qpk registry register my-org --key release
qpk registry show my-org
```

3. Manage roles (`owner`, `admin`, `member`), aliases, and audit history:

```sh
# Owner or admin invites a new principal (starts as member)
qpk registry invite my-org ./alice.pub --key release

# Each principal sets or clears its own public alias
qpk registry alias my-org alice-ci --key alice
# qpk registry alias my-org --clear --key alice

# Owner promotes/demotes admins and transfers ownership (prints resolved fingerprint before signing)
qpk registry promote my-org alice-ci --key release
# qpk registry demote my-org alice-ci --key release
# qpk registry transfer my-org alice-ci --key release

# Admin or owner updates org description, lists/delists repos, or revokes lower roles
qpk registry describe my-org "My Org Quicksilver Packages" --key alice
qpk registry add-repo my-org my-org/my-pkg --key alice
qpk registry remove-repo my-org my-org/my-pkg --key alice   # Leaves GitHub untouched
qpk registry revoke my-org bob --key alice

# Inspect recent audit history
qpk registry history my-org
```

Every mutation uses `POST /api/challenge` → local verification of origin, org, action, signer fingerprint, target/repo/key/alias, expiry, and nonce → local OpenSSH SSHSIG signing under namespace `qsrv.ai-registry-v1` (strictly separate from release signatures under `qpk-release`) → `POST /api/confirm`.

#### 3. Opt-in registry integration in `qpk publish`

Public SSH releases request a registry refresh by default. Pass `--no-notify` to skip that request. Use `--register` for a signed change to the repository listing.

```sh
# Preview repo, release & registry fingerprints, role, and intended listing change (zero mutations)
qpk publish --check --register

# Publish signed GitHub release, then list once on qsrv.ai (idempotent if already listed)
qpk publish --apply --register --yes

# Use a separate enrolled registry signer key alongside a dedicated release signing key
qpk publish --apply --register --yes --sign-key ./release_ed25519 --registry-key ./org_member_ed25519
```

**Recovery after partial publish:** If the GitHub release succeeds but `qsrv.ai` is unreachable, `qpk publish` reports partial success, prints the exact GitHub release URL, and gives a safe listing-only retry command that verifies the existing public GitHub release without ever overwriting, duplicating, or deleting it:

```sh
qpk publish --apply --register --registry-only --sign-key ./release_ed25519
```

#### 4. Key rotation, revocation, and consumer trust

- **Rotate a local key** without overwriting the old key: `qpk key rotate --name release-v2`.
- **Non-owner registry rotation** (preserves alias): `qpk registry rotate my-org --key old-key --new-key new-key`.
- **Owner registry rotation** (preserves alias): export the new key to `<org>/.github`'s `qsrv.pub`, commit/push it, then run `qpk registry rotate my-org --key old-owner --owner --new-key new-owner`.
- **Revocation warning:** Running `qpk registry revoke` removes the principal from `qsrv.ai` only. It **does not** revoke the principal's GitHub repository write access, and it **does not** remove an existing consumer trust pin in `~/.config/qpk/allowed_signers`. Remove GitHub access separately and instruct consumers to run `qpk trust remove <publisher> --fingerprint SHA256:<old>`.

---

### Add a package to an app

For consumer apps adding a local or remote package:

```sh
qpk init my-app
qpk add path:../my-model --no-install
qpk approve my-model --endpoint metal
qpk install --allow-builds
qpk inspect my-model
qsrv recipe show
qsrv recipe help
```
