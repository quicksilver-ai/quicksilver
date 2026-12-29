# Working on Quicksilver (`quicksilver-ai/quicksilver`)

This guide covers repository layout, build/test gates, canonical Quickpack (`qpk`) package authoring, C ABI / dylib binding inspection, and core engineering invariants for contributors and coding agents.

## 1. Repository Layout

| Path | Role |
| --- | --- |
| `src/` | Core Quicksilver runtime (`quicksilver` module, core C ABI `src/c_abi.zig`) |
| `packages/quickmlx/` | MLX-compatible layer (`quickmlx` module) and the root of `libquicksilver` (`src/c_abi.zig`) |
| `include/` | Public versioned C ABI headers (`quicksilver.h`, `quicksilver_backend.h`, `quicksilver_ext.h`) |
| `packages/backends/` | Modular GPU backend plugins (`quickmetal`, `quickcuda`, `quickhip`, `quickrdna4`), each with its own `quickpack.yaml` |
| `packages/quickpack/` | `qpk` package manager (`src/`), embedded agent skill (`skills/quickpack/SKILL.md`) |
| `packages/quickserve/` | `qsrv` OpenAI-compatible serving CLI, recipe selector, and interactive optional-weight installer |
| `packages/quickdevice/` | `quickdevice` hardware probe, device profiles, and schema-2 recipe matcher (`include/quickdevice.h`) |
| `packages/quickengine/` | Standalone copy-out `qs_engine_plugin_init_v2` / `QsModelVtable` v3 C ABI (`include/quickengine.h`) |
| `packages/quickbatch/`, `quickdraft/`, `quickquant/`, `quickstream/`, `quicktok/` | Companion inference packages (headers under `packages/<name>/include/` where C ABI is exported) |
| `packages/fsopen/`, `qsgate/`, `qsyaml/`, `qsenv/`, `quickterm/` | Internal infrastructure packages (safe file I/O, OOM fault injection, strict YAML, env allowlist, TTY helpers) |
| `packages/groups/` | Composable GPU kernel groups (`quickgroup-*`) and the operations that dispatch them (`ops/src/ops.zig`, `llm/src/llm.zig`) |
| `recipes/` | Schema-2 serving recipes (`recipes/<backend>/<device>.yaml`) |
| `adapters/` | External upstream repository adapter overlays (`qpk adapt`) |
| `docs/` | Architecture, Quickpack design/authoring/support, backend epics, and environment reference |

## 2. Build & Test Commands

Quicksilver uses Zig 0.17.1 (pinned in `build.zig.zon`).

- **Static checks (`zigcheck`)**:
  ```sh
  zig build zigcheck -Dprecompile-metal=false
  ```
- **Headless CPU suite (macOS / Linux)**:
  ```sh
  zig build zigcheck test-macos -Dprecompile-metal=false
  ```
- **Native `quicktok` adapter materialization** (required once per checkout before `qsrv`, `quickserve-test` or `quickserve-quicktok-test`; without it these steps stop with a message that names the script):
  ```sh
  zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
  ./scripts/quicktok/fetch-adapter.sh zig-out/bin/qpk
  ```
- **Targeted package tests & CLIs**:
  ```sh
  zig build quickpack-test quickserve-test qpk qsrv -Doptimize=ReleaseSafe -Dprecompile-metal=false
  zig build cabi-audit -Dprecompile-metal=false
  ```
- **GPU tests** (Metal host required):
  ```sh
  zig build gpu-test
  ```
- **Backend plugin ABI guard** (verifies a built `libquickmetal.dylib` against the host ABI without GPU calls):
  ```sh
  zig build metal-plugin-abi-guard && zig-out/bin/metal-plugin-abi-guard <path/to/libquickmetal.dylib>
  ```

## 3. Canonical Quickpack (`qpk`) Authoring

See [docs/QUICKPACK-AUTHORING.md](docs/QUICKPACK-AUTHORING.md) for full manifests and walkthroughs, and install the bundled agent skill via `qpk skill install --local` (or print it with `qpk skill print`).

Minimum rules for every Quicksilver package:

1. **Declare `package:` metadata** in `quickpack.yaml`: `name`, `version`, `kind` (`lib`, `backend`, `kernel`, `model`, `weight`, or `asset`), `license` (valid SPDX), and `header` (relative path to the public C header, e.g. `include/quickdevice.h`, whenever the package exports a C ABI).
2. **Declare `entrypoints:` per endpoint** (`default`, `metal`, `cuda`, etc.) using `{ext}` for cross-platform library extensions (`.dylib` on macOS, `.so` on Linux), explicit `symbol` (and `shutdown_symbol` when applicable), and `build`.
   - Model engines export `symbol: qs_engine_plugin_init_v2` (see `packages/quickengine/include/quickengine.h`).
   - GPU backend plugins export `symbol: qs_backend_plugin_init_v3` (see `include/quicksilver_backend.h`, `QS_BACKEND_ABI_VERSION == 8`).
3. **Optional model weights** (`weights:` section): mark large packs `optional: true`, include `size:` (bytes or human string) and per-file SHA-256 `files:` pins, and set `endpoints:` if a pack is backend-specific. Users install/uninstall on demand via `qpk install --weight <name>` / `qpk uninstall --weight <name>`, or accept the interactive `qsrv` prompt.
4. **Commands** (`bin:` map, optional): give each command name a path relative to the package, to an executable regular file. A user install (`qpk install` or `qpk add` outside a project, or with `-g`) links these commands into `~/.local/bin` (or `$QPK_INSTALL_DIR`). A `qpk add` in a project does not. Do not name a command `qpk-env`, `qpk-env.fish`, `env` or `env.fish`; qpk refuses these names ([Commands (`bin:`)](docs/QUICKPACK-AUTHORING.md#commands-bin)).
5. **Serving recipes** (`recipes/<backend>/<device>.yaml`): use `recipe.schema: 2`, keep device/weight selection in recipes (`serve.weight`, `serve.engine_options`) rather than hard-coding device defaults in the engine. Verify with `qsrv recipe show --json`.
6. **Pre-release validation**:
   ```sh
   qpk scan .quickpack
   qpk verify
   qpk licenses
   qpk publish --check
   ```

## 4. Inspecting Dylib Binding Points & Function Docs

Use `qpk inspect` to inspect any project, installed dependency, or standalone `.dylib`/`.so` without `dlopen` or external `nm`:

```sh
# Machine-usable JSON (default, schema quickpack.inspect.v1) — stdout is pure data, safe to pipe:
qpk inspect > bindings.json
qpk inspect zig-out/lib/libquicksilver.dylib > quicksilver-abi.json
qpk inspect quickengine --header packages/quickengine/include/quickengine.h > quickengine-abi.json

# Markdown API reference for humans or LLM context:
qpk inspect --format md > BINDINGS.md
qpk inspect zig-out/lib/libquickdevice.dylib --header packages/quickdevice/include/quickdevice.h --format md > QUICKDEVICE_ABI.md
```

- `qpk inspect` parses Mach-O 64-bit (including Universal/Fat) and ELF 64-bit symbol tables directly in pure Zig, pairs every exported symbol with its signature and doc comment from `package.header` / `--header` (recursively following local `#include "..."`), recognizes standard Quicksilver entrypoints (`qs_engine_plugin_init_v2`, `qs_engine_options_schema_v1`, `qs_engine_register_model`, `mlx_serve_engine_v1`, `qs_backend_plugin_init_v3`, `qs_ext_init_backend`, `qs_ext_shutdown`), and reports undocumented exports and header-only declarations.
- For packages with strict last-error contracts, also run their audit: `zig build cabi-audit` for `libquicksilver` and `libquickengine`, `zig build quickdevice-test` for `libquickdevice`.

## 5. Core Engineering Invariants

- **Safe file I/O (`fsopen`)**: Inside `packages/quickpack/`, `packages/quickserve/`, and `packages/quickdevice/`, route filesystem access through `fsopen` with explicit literal `.source` policies (`.project`, `.typed`, `.entry`, `.home_config`, `.output`) instead of raw `std.fs`/`std.Io.Dir`.
- **Fail-closed error paths & OOM safety**: Never swallow errors (`zigcheck` `QP-OR-2`); every new error-returning helper in `packages/quickpack/` must have an `error-path:` test exercised under `qsgate.run` (`EP-1-quickpack`).
- **Environment allowlist (`qsenv`)**: Read environment variables through `qsenv` and keep [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) in sync.
- **C ABI last-error contract**: Every fallible `qs_*` export clears its thread-local error on entry and populates a non-empty message on failure; `*_last_error()` never clears it.
- **Deterministic GPU inference**: No nondeterministic float atomics or unordered reductions in promoted inference kernels; respect explicit `MathMode` policies.
