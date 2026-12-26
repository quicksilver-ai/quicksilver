# Canonical Quickpack (`qpk`) Package Authoring & ABI Inspection Guide

This guide documents how to canonically author, build, inspect, and publish Quicksilver packages (`lib`, `backend`, `kernel`, `model`, `weight`, `asset`) using `qpk` and `qsrv`.

For package manager internals and lockfile design, see [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md). For vendoring non-Quicksilver repositories, see [QUICKPACK-ADAPTERS.md](QUICKPACK-ADAPTERS.md). For dependency patches, see [QUICKPACK-PATCHES.md](QUICKPACK-PATCHES.md).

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
- **Serving recipes** (`recipes/<backend>/<device>.yaml`): bind variants to weight packs with `serve.weight`:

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
- Do not name a command `env` or `env.fish`. qpk accepts these names in the manifest, but it writes its own `PATH` files with these names into the same folder.
- The target must exist after the build, be a regular file and be executable. Otherwise the install stops with `BinTargetNotFound`, `BinTargetNotRegular` or `BinTargetNotExecutable` (`packages/quickpack/src/bin_links.zig`). qpk checks this before it replaces the live install, so a failed check changes nothing. `qpk add` does not check, so the next `qpk install` reports the problem.

qpk reconciles commands only for a [user install](QUICKPACK-DESIGN.md#when-qpk-installs-for-your-user), across every mutating command (`qpk install`, `qpk add -g`, `qpk update -g`, `qpk rollback -g`, `qpk remove`, `qpk uninstall`, `qpk clean -g`). It links only direct dependencies of the user-global manifest, never transitive dependencies. A project install, project `qpk add`, `qpk add --no-install`, `qpk lock`, `qpk approve`, `--no-build`, and `--weight` do not add new command links. qpk ignores the `bin:` map of the root project. For the example above, the user gets the symlink `~/.local/bin/mytool`, which points to `zig-out/bin/mytool` in the installed copy of the package under `$QUICKPACK_HOME/global/.quickpack/`. Across installs, the first package that links a name keeps it. Within one install, a repeated name stops the install. [Package commands](QUICKPACK-DESIGN.md#package-commands-bin) describes the name clashes that qpk refuses, and [PATH and shell start files](QUICKPACK-DESIGN.md#path-and-shell-start-files) the start files that it can edit.

---

## 3. Inspecting Dylib Binding Points (`qpk inspect`)

`qpk inspect` extracts exported symbols from Mach-O 64-bit (including Universal/Fat) and ELF 64-bit shared libraries directly in pure Zig — without `dlopen` or external `nm` — and joins them with signatures and doc comments parsed from C headers (plus built-in Quicksilver contract summaries for `qs_engine_plugin_init_v2`, `qs_engine_register_model`, `mlx_serve_engine_v1`, `qs_backend_plugin_init_v3`, `qs_ext_init_backend`, and `qs_ext_shutdown`).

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
    "shutdown_symbol": "qs_ext_shutdown"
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

# 4. Dry-run ODB publish validation (never pushes)
qpk publish --check
```

For consumer apps adding a local or remote package:

```sh
qpk init my-app
qpk add path:../my-model --no-install
qpk approve my-model --endpoint metal
qpk install --allow-builds
qpk inspect my-model
qsrv recipe show
```
