---
name: quickpack
description: >-
  Operate `qpk` (Quickpack) — the YAML-configured (`quickpack.yaml`) package
  manager, per-endpoint module resolver, script runner, backend extension
  installer, and runtime updater for the Quicksilver ecosystem (`quicksilver`,
  `quickmetal`, `quickcuda`, `quickquant`,
  `quickdraft`, `quickbatch`, `quickstream`) — with a mandatory PARANOID
  supply-chain security scan on EVERY downloaded package, weight shard, kernel
  plugin, build script, and binary before executing or loading anything.
---

# Quickpack (`qpk`) Agent Operating & Paranoid Security Protocol

Load this skill whenever installing, updating, resolving, building, verifying, or running anything with **`qpk`** (`quickpack.yaml`, `quickpack.lock`, `.quickpack/`).

---

## 1. Core `qpk` Commands

| Command | Purpose |
| --- | --- |
| `qpk init [name] [--force] [--template <name>]`, `qpk init --list-templates` | Initialize `quickpack.yaml` (defaults `name` to the current folder name; `--force` overwrites `quickpack.yaml` and updates `.gitignore`), `.gitignore` (Quickpack + Zig/OS/editor ignores; non-destructively merges missing Quickpack entries while preserving existing bytes, line endings, and file mode), and `.quickpack/{backends,plugins,bin}/`. `--template model-zig`, `model-c` or `model-cpp` starts a model engine package in Zig, C or C++ ([authoring guide](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-AUTHORING.md#model-engine-package-with-optional-weights--recipes-kind-model)), `kernel-kgdag` a Metal kernel package; `--list-templates` lists the templates |
| `qpk add backend:<name>[@ref\|^range]` | Add a modular Quicksilver GPU backend extension. qpk accepts only the shorthands that the [backend status](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/ARCHITECTURE.md#backend-status) table marks "Yes", and refuses the others. The [QuickMetal README](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/backends/quickmetal/README.md#which-revision-qpk-installs) owns the default revision of each `backend:<name>` without `@<ref>` |
| `qpk add hf://<org>/<repo>[//subdir][@rev][#sha256=<hex>]` | Add Hugging Face model weights (prefer Safetensors / GGUF ONLY) |
| `qpk add github:<owner>/<repo>[//subdir][@ref\|^range] [--subdir <p>] [--version <r>]` | Add a GitHub kernel plugin, backend, or monorepo subdir (supports SemVer ranges & sparse-checkout) |
| `qpk add git:https://<host>/<repo>.git[//subdir][@ref\|^range]` | Add a custom Git server package (also accepts `git+https://` / `git+ssh://`) |
| `qpk add https://<host>/<file>[//subdir][#sha256=<hex>]` | Add a direct URL asset or archive/tarball subdir (always pin `#sha256=`) |
| `qpk add path:<../local-pkg>[//subdir]` | Add a local package directory or monorepo subdir |
| `qpk approve [name] [--endpoint <ep>] [--device <dev>]` | Review and record a local permit for the exact build inputs of that package, or without a name of every package of the project that has a build (stages inputs, runs no build) |
| `qpk install [name\|spec...] [--weight <name>] [--endpoint <ep>] [--local] [--rebuild] [-g\|--global]` / `qpk i` | Fetch dependencies into `.quickpack/` (reusing verified entries from `$QUICKPACK_HOME/store/` via copy-on-write clone unless `--local`; `--weight <name>` installs an optional weight pack declared in the project or an installed model; `--rebuild` forces fresh builds; `-g`/`--global` targets `$QUICKPACK_HOME/global/`), run approved builds by default in an isolated scratch dir (prompting once `[y/N]` on an interactive TTY for unapproved versions, failing closed on non-TTY; `--no-build` skips builds; `--allow-builds` remains accepted), and write portable v5 YAML `quickpack.lock` (plus `.quickpack/.qpk-receipt` when any package was built) |
| `qpk install <name>` or `qpk install <owner>/<repo>[//subdir][@ref\|^range]` | Add, lock, install and build one package. A plain name such as `qwen4` is looked up in the registry at `qsrv.ai`, which gives only the address. Needs a qpk newer than 0.7.0; with 0.7.0, use `qpk add github:...` |
| `qpk install <qsrv\|qslv\|quickserve\|quickdevice>` | Needs qpk 0.7.0 or newer. `qslv` is a second name of `qsrv`. The [released `qpk`](https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickpack/README.md#install) also brings the command `quickdevice`. Purpose: install a first-party package by short name ([short names](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-DESIGN.md#short-names)). qpk needs exactly Zig 0.17.1 only when it builds one from source, and checks it just before that build. With `--from-source` or `QPK_GITHUB_API_URL=off`, it checks before any download ([Zig check](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-DESIGN.md#zig-check)). Only quickserve declares `bin:`, for the command `qsrv` and its second name `qslv` |
| No `quickpack.yaml` in the current directory | `add`, `install <name\|spec>` and `remove`/`uninstall <name>` act on `$QUICKPACK_HOME/global/`, as with `-g`, except with `--frozen`, `--offline`, `--weight` or `--local` ([user installs](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-DESIGN.md#when-qpk-installs-for-your-user)). `qpk install`, `qpk add` and `qpk update -g` link the named packages' `bin:` commands into `~/.local/bin` or `$QPK_INSTALL_DIR`. A `qpk add` in a project links nothing |
| `qpk install --no-modify-path` | Stop qpk from adding a `PATH` line to a shell start file after a user install links commands. `qpk add` and `qpk update` take the same flag, and `QPK_NO_MODIFY_PATH=1` does the same ([PATH and shell start files](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-DESIGN.md#path-and-shell-start-files)) |
| `qpk uninstall --weight <name>` / `qpk uninstall <name>` | Uninstall an installed optional weight pack from `.quickpack/weights/` and `quickpack.lock` without editing `quickpack.yaml`, or remove a package as `qpk remove` does |
| `qpk store <gc [--dry-run] [--all] \| path>` | Print `$QUICKPACK_HOME/store` path or garbage-collect orphaned staging dirs, corrupted entries, and unreferenced cached sources/builds |
| `qpk update [name...] [--endpoint <ep>]` | Re-resolve highest satisfying SemVer tag within manifest range (like `npm update`), run paranoid scan, and refresh `quickpack.lock` |
| `qpk list` / `qpk ls` / `qpk status` | List entrypoints, dependencies (including `subdir`, SemVer `version` range, and locked version/commit), and scripts |
| `qpk resolve [dep] [--endpoint <metal\|cuda\|cpu>]` | Resolve per-endpoint module entrypoint (`endpoint`, `library`, `symbol`, `shutdown_symbol`, `build`) via hierarchical fallback |
| `qpk inspect [target] [--format json\|md] [--header <path>] [--endpoint <ep>]` | Inspect a project, installed package, or standalone `.dylib`/`.so` for exported C ABI binding points (including built-in Quicksilver contracts such as `qs_engine_plugin_init_v2`, `qs_engine_options_schema_v1`, and `qs_backend_plugin_init_v3`) + C header signatures & doc comments (pure-Zig Mach-O 64/Fat + ELF 64 parser; zero `dlopen`/`nm`; pipe-safe JSON `quickpack.inspect.v1` on stdout by default, or `--format md`) |
| `qpk scan [path]` | **MANDATORY**: Run the built-in paranoid static supply-chain scanner over `.quickpack/` or a target path |
| `qpk verify` | Verify every file in `.quickpack/` against `quickpack.lock` SHA-256 digests. The lock has no digest of what a build made: files of a package that qpk built are compared with the unsigned receipt in `.quickpack/`, which shows later changes but does not prove where the files come from |
| `qpk run <script> [-- args...]` | Run a `scripts:` entry with `pre<script>`/`post<script>` hooks and `.quickpack` + endpoint env injected |
| `qpk skill [print\|install [--global\|--local]]` | Print or install this `quickpack` agent skill |
| `qpk config get\|list`, `qpk config set\|unset [--local]` | Publisher signing settings `publish.signing_key` (an SSH key) and `publish.sign`; `set`/`unset` write user-global settings, or repo-local ones with `--local` |
| `qpk key generate\|select\|list\|show\|export` | Make a key for signed releases, select the one that signs, and print fingerprints and public keys. It never replaces a key ([Signing](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-AUTHORING.md#make-a-release-key)) |
| `qpk trust add\|list\|remove\|revoke` | Trusted third-party publisher SSH keys in `~/.config/qpk/allowed_signers`. `revoke` refuses a key for good (`revoked_keys` beside it). **Never** add a key on its own word: a key in the same repository or release does not prove the publisher; compare its `SHA256:` fingerprint with an independent source |
| `qpk registry orgs\|show <org>\|history <org> [--json]` | Read the organizations, repositories, members and last changes on the package registry [qsrv.ai](https://qsrv.ai) (`QPK_REGISTRY_URL`). A listing **never** makes a package or a member's key trusted |
| `qpk registry register <org>`, `add\|remove <org>/<repo>`, `invite\|revoke\|promote\|demote\|transfer\|rotate\|alias\|describe\|delete ... [--key <name\|path>]` | Signed changes to your organization on qsrv.ai, made with the selected key or `--key`. Registering needs the public key as `qsrv.pub` in the public repository `<org>/.github`. `delete` removes the organization forever, and nobody can register the name again. `qpk publish --apply --register` lists the repository after the release (qpk newer than 0.7.0). Compare a member's fingerprint, not its alias, before you give it a role ([steps](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-AUTHORING.md#list-your-packages-on-qsrvai)) |
| `qpk remove <name>` / `qpk clean` | Remove a dependency and its command links, or wipe `.quickpack/` |

> **Concurrency**: Run one `qpk` command at a time per project directory; shared-store operations under `$QUICKPACK_HOME/store/` are synchronized with `flock(2)` (`LOCK_SH` for installs/clones, `LOCK_EX` for `qpk store gc`). Crash recovery runs automatically before every command reads project state.

### Monorepo Subpaths (`//subdir` / `subdir:`) & npm-Like SemVer Ranges (`version:`)

`qpk` supports first-class monorepo package extraction and npm-style SemVer 2.0 version ranges across `qpk add`, `qpk install`, `qpk update`, `qpk list`/`qpk status`, `quickpack.yaml`, and `quickpack.lock`:

- **Monorepo `//` shorthand & `--subdir` / `subdir:`**:
  - `qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsyaml` (without a ref: the commit that `qpk` was built from; `@main` is refused, because a branch is not signed)
  - `qpk add git:https://host/org/repo.git//sub/pkg@v1.0`
  - `qpk add https://releases.example/monorepo.tar.gz//packages/pkg#sha256=<hex>`
  - Or pass explicit `--subdir <path>` and `--version <range>` flags to `qpk add`.
  - Install QuickMetal with `qpk add backend:metal`, never by its subdir: `packages/backends/quickmetal` alone lacks the root build that compiles it.
  - Strict traversal guard rejects `..`, leading `/`, `\`, NUL/control bytes, `:`, `.` escapes, and `.git` paths.
  - Git sources use blobless cone sparse-checkout (`--filter=blob:none --no-checkout` + `git sparse-checkout`; a failed clone ends the install, and qpk does not download the whole commit instead), verify `realpath` containment with zero escaping symlinks, run the **paranoid security scanner** on `<staging>/<subdir>`, compute deterministic SHA-256 over `<staging>/<subdir>`, and install ONLY that subdir into `.quickpack/<kind>/<name>/`.
- **npm-like SemVer 2.0 Ranges**:
  - Exact (`1.2.3`, `=1.2.3`), Caret (`^1.2.3`, `^0.2.3`, `^0.0.3`), Tilde (`~1.2.3`, `~1.2`), Comparators & AND/OR (`>=1.0.0 <2.0.0`, `^1.2.0 || ^2.0.0`), Hyphen (`1.2.3 - 2.3.4`), Wildcards (`*`, `1.x`, `1.2.x`, `1.*`), and npm prerelease tuple matching (`^1.2.3-beta.2`).
  - Queries `git ls-remote --tags` and matches both root tags (`v1.2.3`, `1.2.3`) and monorepo package-scoped tags (`<pkg>@1.2.3`, `<pkg>-v1.2.3`, `<pkg>/v1.2.3`), deterministically selecting the highest satisfying tag and locking `version` + `commit` + `subdir` + `sha256` in `quickpack.lock`.
  - `qpk install` honors already-locked `quickpack.lock` commits when still within the manifest range; `qpk update [pkg]` re-resolves the highest satisfying tag within range and refreshes `quickpack.lock` after paranoid scanning.
- **Recursive Transitive Dependency Resolution**:
  - After installing each package into `.quickpack/<kind>/<name>/`, `qpk` inspects `<installed_dir>/quickpack.yaml` and recursively resolves & installs transitive dependencies (`backends`, `weights`, `kernels`, `models`, `libs`, `assets`) with the same paranoid security scan, containment checks, and SemVer range resolution.
  - Handles cycles cleanly without infinite recursion and verifies diamond dependencies satisfy all requesters' SemVer ranges (returning `DependencyVersionConflict` naming both requesters and ranges on conflict).
  - Records `transitive: true` and `required_by: [...]` deterministically in `quickpack.lock` so `qpk list` / `qpk status` displays the dependency tree and `qpk verify` verifies every direct and transitive package bit-for-bit.
- **Package Adapter Layer (`adapter:` / `endpoints:` / `qpk adapt`)**:
  - Pull in, build, and expose non-Quicksilver upstream repos as vendored packages (Cargo/Rust, CMake/C/C++/HIP/CUDA, Zig `build.zig`/`build.zig.zon`, Make, HuggingFace models, or raw C-ABI libs) without forking upstream repos.
  - Supports inline `adapter:` maps (fields: `kind`, `language`, `build`, `library`, `symbol`, `shutdown_symbol`, `include`, `header`, `shim`, `env:`, `entrypoints:`, `extra_deps:`) or external adapter overlay files (`adapter: adapters/mlx-serve-primitives.yaml`), plus `endpoints: [cuda, hip]` filtering so platform-specific external deps are skipped cleanly on non-matching endpoints.
  - Synthesizes `.quickpack-adapted.yaml` (read automatically by `qpk resolve`, `qpk list`, `qpk run`, `qpk verify`, and transitive resolution) and records `adapter:` in `quickpack.lock`.
  - Use `qpk adapt <dir> [--write]` to inspect and emit a synthesized `quickpack.yaml` for any upstream repository.
  - The scanner (`qpk scan` and every install) warns about hostile Cargo `build.rs` (network/shell/env exfil), `CMakeLists.txt` (`file(DOWNLOAD)` / `execute_process` with curl/wget/sh), and `Makefile` (`curl`/`wget`/`bash -c`) BEFORE any adapter `build:` executes.
- **License Policy and Attribution (`licenses:` / `qpk licenses` / `qpk notices` / `qpk publish`)**:
  - Only `qpk licenses` and `qpk publish` apply the license policy, the top-level `licenses:` block of `quickpack.yaml` (alias `license_policy:`). They fail when the policy blocks the project or a locked package. `qpk install`, `add`, `update`, `adapt` and `scan` apply no license policy. The [design page](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-DESIGN.md#fetch-scan-and-build) owns the keys, the blocking rules and the lock section that each command checks.
  - Detects SPDX from `package.license`, `LICENSE*`/`COPYING*`/`UNLICENSE*` fingerprinting, `Cargo.toml`/`package.json`/`pyproject.toml`, AND per-file `SPDX-License-Identifier` source headers (catches GPL-infected files inside an otherwise MIT repo!), and the `license:` key in the YAML front matter of a root `README.md`. A README license ranks below every other source; `qpk licenses` marks it `(from README.md)`.
  - Automatically preserves monorepo root `LICENSE`, `NOTICE`, and `CITATION*` files when extracting subdirs, generates deterministic `THIRD_PARTY_NOTICES.md` and `CITATIONS.md` (`qpk notices --write` / `qpk citations --write` / `qpk licenses --write-notices`), and runs fail-closed ODB security + license + notices/citations parity validation across all tracked packages at the current worktree top's `HEAD` via `qpk publish --check | --apply` (automatically generating/refreshing stale working-tree `THIRD_PARTY_NOTICES.md` and `CITATIONS.md` on `--apply` and injecting root `LICENSE`/`NOTICE`/`THIRD_PARTY_NOTICES.md`/`CITATIONS.md` into release archives; or `scripts/tag-qpk-packages.sh --check | --apply`; tags `<tag_prefix>-v<ver>` when `package.tag_prefix` is set, else `<pkg>-v<ver>` in monorepos and `v<ver>` for standalone repo roots; never auto-pushes; `qpk publish` invokes `git` from the caller's `PATH`, which is trusted).

### Per-Endpoint Module Entrypoints (`entrypoints:` in `quickpack.yaml`)

Packages and kernel/backend plugins can declare per-endpoint native libraries, init/shutdown C symbols, and optional per-endpoint build commands in `quickpack.yaml` (clean YAML 1.2 / JSON superset — tabs and duplicate keys rejected):

```yaml
entrypoints:
  default:
    library: zig-out/lib/libquickmetal.dylib
    symbol: qs_backend_plugin_init_v3
  metal:
    library: zig-out/lib/libquickmetal.dylib
    symbol: qs_backend_plugin_init_v3
    build: zig build quickmetal -Doptimize=ReleaseFast
  cuda:
    library: zig-out/lib/libquickcuda.so
    symbol: qs_backend_plugin_init_v3
```

Resolution order (`qpk resolve [dep] [--endpoint <ep>]` and `qpk run`):
1. Active endpoint comes from `--endpoint`, else `QUICKSILVER_ENDPOINT`, else `--device` / `QPK_DEVICE`, else the `quickdevice` probe of the host.
2. Hierarchical lookup: exact match (e.g. `cuda-sm86-x`) -> the name without its last `-` part, repeated (e.g. `cuda-sm86`, then `cuda`) -> `default`.
3. For dependencies, consumer-side `entrypoints:` / `endpoint_overrides:` takes precedence, falling back to `<store_path>/quickpack.yaml`.

Environment variables automatically injected by `qpk run`:
- `QUICKPACK_ROOT=<cwd>/.quickpack`
- `QUICKSILVER_BACKEND_PATH=<cwd>/.quickpack/backends[:existing]`
- `QPK_ENDPOINT=<active_endpoint>`
- `QPK_<KIND>_<UPPER_NAME>=<cwd>/.quickpack/<kind>/<name>`
- `QPK_ENTRY_<UPPER_NAME>_LIB=<cwd>/.quickpack/<kind>/<name>/<resolved_library>` (when resolvable)
- `QPK_ENTRY_<UPPER_NAME>_SYMBOL=<resolved_symbol>` (when resolvable)
- `<UPPER_NAME>` is the name in capitals, with `_` for every character that is not a letter or digit. qpk refuses a `quickpack.yaml` with two dependencies that get the same `<UPPER_NAME>` on some endpoint (`foo-bar` and `foo_bar`)
- `QUICKSILVER_ENDPOINT=<declared_endpoint>` (when explicitly declared via `--endpoint` or `QUICKSILVER_ENDPOINT`)
- `qpk run` removes an inherited `QPK_RUNTIME_LIB` and never sets it
- `QPK_DEVICE=<device_id_or_abs_profile_path>` (when a device id or profile file was declared via `--device` or `QPK_DEVICE`)
- `QPK_DEVICE_ID=<resolved_device_id>` (output for scripts when a device id or profile with an id was declared)
- `QPK_OUTPUT_KEYS=<colon_separated_keys>` (tracks non-target runner outputs so a nested `qpk run` strips stale parent outputs)

### Canonical Quickpack Authoring & ABI Inspection

- **Package manifest (`quickpack.yaml`)**: declare `package.name`, `package.version`, `package.kind` (`lib`, `backend`, `kernel`, `model`, `weight`, `asset`), `package.license` (SPDX), and `package.header` (e.g. `include/my_lib.h`) whenever exporting a C ABI.
- **Entrypoints & Engine Options**: use `{ext}` in `library:` (`zig-out/lib/libfoo{ext}` -> `.dylib` on macOS, `.so` on Linux) and explicit `symbol` (`qs_engine_plugin_init_v2` for models, `qs_backend_plugin_init_v3` for GPU backends). Model engines with open-time `serve.engine_options` / `--engine-options` flags export the optional copy-out symbol `qs_engine_options_schema_v1` (via `quickengine.copyOutOptionsSchemaJson` over one `[]const quickengine.OptionSpec` table); `qpk inspect` surfaces `entrypoint.options_schema_symbol`, `qsrv recipe help` displays each option with provenance, and `qsrv` (the server) and `qsrv bench` validate options pre-load.
- **Optional weights**: mark large model packs `optional: true` with `size:` and per-file SHA-256 `files:` maps under `weights:`; users install on demand via `qpk install --weight <name>` (or interactively through `qsrv`) and remove via `qpk uninstall --weight <name>`.
- **Pipe-safe ABI inspection**: run `qpk inspect [target] > bindings.json` (machine-usable `quickpack.inspect.v1` JSON) or `qpk inspect [target] --format md > BINDINGS.md` (Markdown API reference). See [QUICKPACK-AUTHORING.md](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-AUTHORING.md) for templates and the full schema.

### Device Profiles & Safe Dependency Patching

- **Device profiles (`--device` / `QPK_DEVICE`)**: `--device <path/to/device.yaml>` (or `QPK_DEVICE`, or `--device <name>`) selects the active `(backend, os, arch)` lock section (for example, locking `cuda/linux/x86_64` from a macOS host). `qpk` installs every dependency whose `endpoints:` includes the active backend (`target:` on a dependency is not supported: put device-specific choices in a serving recipe under `recipes/<backend>/<device>.yaml`). `quickdevice.yaml` is reserved for the narrowing project overlay and is refused by `--device` / `QPK_DEVICE`; capability overlays (`./quickdevice.yaml`, `~/.quickdevice/device.yaml`) are owned and enforced by `quickdevice`, and serving recipes are owned by `qsrv`.
- **Safe dependency patching (`patches:`)**: Supports pure-Zig unified diff `.patch` files (strict context matching, create/modify/delete, zero shell invocation) and file overlays (`{ replace: target/file.c, path: patches/file.c }`). Fail-closed security invariants:
  1. Rejects path traversal (`..`, leading `/`, `.git/`, symlink escape via `lstat`/`realpath`).
  2. Runs the paranoid security scanner on every `.patch` / overlay file **before** applying.
  3. Re-runs the paranoid security scanner on the **post-patch** dependency tree **after** applying.
  4. Records each patch file in `quickpack.lock` so `qpk verify` catches tampered patches or modified files bit-for-bit. The [patching guide](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-PATCHES.md) owns the patch rules and the lock record.

---

## 2. MANDATORY PARANOID SUPPLY-CHAIN AUDIT PROTOCOL

**DEFAULT STANCE: ASSUME EVERY EXTERNAL DOWNLOAD IS HOSTILE UNTIL PROVEN CLEAN.**

An agent MUST NEVER blindly download, compile (`build: ...`), `dlopen`, or execute any third-party package, model weight, kernel plugin, or script. Follow ALL 7 gates in strict order:

### Gate 1 — Pin Before Fetching (Zero Floating Refs on Untrusted Sources)
- **Pin exact commit SHAs** (`@<40-char-hex>`) or immutable tags, plus `#sha256=<64-hex>` wherever known (e.g. `qpk add --kind lib github:quicksilver-ai/quicksilver//packages/qsyaml@f9432b59bb306b88a3ab330bf34d1c1e9d85afea`, or `qpk add github:davidtai/turbonax@f509461016512ab5a7fcf97e78a4c15b1a700819`, the kernel library of the README's Quickstart).
- Reject unpinned `@main` / `@HEAD` on third-party repos unless the user explicitly approves fetching HEAD for inspection first.
- **Inspect `quickpack.yaml` BEFORE running `qpk install`**: check every `build:` command (both top-level dependency `build:` and every `entrypoints.<ep>.build:`) and `scripts:` entry for shell injection, piped downloads (`curl ... | sh`), or arbitrary code execution. Also check every `bin:` entry: a user install puts those commands on the user's `PATH`.
- **Builds require per-version approval**: project `qpk add`, `qpk lock`, and unfiltered/project `qpk update` stage sources and never execute builds (user-scope `qpk add` without `--no-install` and `qpk update -g <pkg>` run approved builds). `qpk install` runs approved builds by default (`--no-build` skips builds; `--allow-builds` remains supported). On an interactive TTY, all unapproved builds of the tree get one `[y/N]` prompt before the first build, after displaying the details and the build command of each package ([QUICKPACK-SUPPORT.md](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-SUPPORT.md#upgrade-and-recover) gives the exact fields); on non-TTY (agents/CI), unapproved builds fail closed with `BuildApprovalRequired`. Complete Gates 2–5 with `qpk install --no-build` first, then run `qpk approve` with the same `--endpoint` and `--device` inputs to record a user-global `qpk-build-v5` permit for every build of the project (`qpk approve <slot>` for one; both stage inputs and run no build), and only then run `qpk install` (or `qpk install --allow-builds`) with the same target. Direct and transitive packages each require their own permit (approving an inline spec or `--update <pkg>` approves builds in that target's dependency closure); any change to the build command, source, patch, prepared files, adapter variables, target, `PATH`, Xcode, Zig compiler, or git settings of the environment requires fresh approval. A downloaded lockfile cannot grant permission. The post-build scan catches leftovers and mistakes; it is not a sandbox, because the user approved the command and it runs with the user's permissions.

### Gate 2 — Run `qpk scan` Immediately After Download (Before Any Build or Load)
```sh
qpk scan .quickpack
qpk verify
```
- **Hard stop** on ANY `HIGH` finding (exit code 2): the package has a file that it may not have.
- **Never ignore** `WARN` and `NOTE` findings. They are suspicious words, they refuse nothing, and the exit code does not show them. Read every flagged file and line in full before deciding.

### Gate 3 — Unsafe Serialization & Unexpected Binary Ban
- **Weight files**: ONLY allow **`.safetensors`** and **`.gguf`** (plus plain JSON/tokenizer configs).
  - **HARD REJECT** `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.joblib`, `.npy` (with `allow_pickle`), or custom `trust_remote_code=True` Python model scripts unless explicitly audited line-by-line by the user!
- **Unexpected native binaries**: inspect every Mach-O (`0xFEEDFACF`/`0xCAFEBABE`), ELF (`\x7fELF`), PE (`MZ`), `.dylib`, `.so`, `.a`, `.node`, `.wasm`, or executable file inside `.quickpack/`.
  - A source repository or Hugging Face weight repo MUST NEVER ship opaque precompiled executables or shared libraries (only binaries freshly built from audited source are allowed in `.quickpack/plugins/` or `.quickpack/backends/`).

### Gate 4 — Full Source-Code Paranoid Review (Every Executable/Build/Kernel File)
Before running ANY `build` command, loading ANY `.dylib`/`.so`, or invoking `qpk run`, inspect all `quickpack.yaml`, `build.zig`, `Makefile`, `CMakeLists.txt`, `setup.py`, `*.sh`, `*.py`, `*.zig`, `*.c`, `*.m`, `*.cu`, `*.hip`, and `*.metal` files in the downloaded tree for:
1. **Network exfiltration / C2**: `curl`, `wget`, `nc`, `ncat`, `socat`, `/dev/tcp`, `fetch(`, `urllib`, `requests`, raw `socket`/`connect`, unexpected URLs/IPs, DNS exfiltration.
2. **Credential & secret harvesting**: reads of `~/.ssh`, `~/.aws`, `~/.netrc`, `~/.config/gh`, macOS Keychain (`security find-*`), browser profiles, `/etc/passwd`, or dumping `HF_TOKEN`, `GITHUB_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AWS_SECRET_ACCESS_KEY`, or full `environ`.
3. **Persistence & privilege escalation**: `sudo`, `launchctl`, `crontab`, `systemctl`, writes to `~/.zshrc`, `~/.bashrc`, `~/.profile`, `/etc/`, `/usr/local/`, `chmod +s`, `DYLD_INSERT_LIBRARIES`, `LD_PRELOAD`, unexpected `dlopen`/`dlsym`. (After a user install that links commands, `qpk` itself appends one `PATH` line to the start file of the user's shell, and for bash also to any existing `~/.bash_profile`, `~/.bash_login` and `~/.bashrc`. It does this only when the command folder is not on `PATH`. Pass `--no-modify-path` or set `QPK_NO_MODIFY_PATH=1` to stop it.)
4. **Obfuscation & hidden payloads**: `base64 -d`, `xxd -r`, `eval(`, `exec(`, `__import__`, long hex/base64 blobs, compressed embedded scripts, or **Unicode Trojan Source bidirectional control characters** (U+061C, U+202A–U+202E, U+2066–U+2069).
5. **Filesystem escape**: symlinks (`DT_LNK`) pointing outside `.quickpack/`, `..` path traversal, destructive `rm -rf` outside build scratch dirs.
6. **GPU kernel safety & determinism**: for Metal/CUDA/RDNA 4/HIP kernels, verify bounds checks on all buffer indices, zero OOB writes, and **zero float atomics / nondeterministic reductions** in promoted inference paths.

### Gate 5 — Check Backend & Entrypoint ABI Boundaries
- Verify `qpk resolve <dep> --endpoint <ep>` resolves ONLY a safe store-relative `library` path and expected C `symbol` / `shutdown_symbol` identifiers.
- Run `qpk inspect <dep>` (or `qpk inspect <path/to/lib.dylib> --header <path.h>`) to verify the actual Mach-O/ELF exported symbol table against declared headers without calling `dlopen` (pipe to a file or `jq` to audit `undocumented` exports).
- For Quicksilver GPU backends (`kind: backend`): verify `qs_backend_plugin_init_v3` matches `QS_BACKEND_ABI_VERSION == 8` and only links sanctioned system GPU APIs (`Metal.framework`, `libcuda`).
- For a built `libquickmetal.dylib`, run `zig build metal-plugin-abi-guard` in the Quicksilver checkout, then `zig-out/bin/metal-plugin-abi-guard <plugin-path>`. It loads the plugin into the current host with zero GPU calls, and exits non-zero if the host refuses it (for example with `PluginAbiMismatch`).

### Gate 6 — Lockfile & Hash Integrity
- After building audited packages, verify YAML `quickpack.lock` records exact 64-char SHA-256 hashes for every installed dependency, and run `qpk verify` before every production or benchmark run.

### Gate 7 — Quarantine on ANY Unexplained Finding
If ANY file contains suspicious obfuscation, unexpected network/credential access, an unverified `.pkl`/`.pt` file, a symlink escape, or an unexplained prebuilt binary:
1. **STOP IMMEDIATELY** — do NOT build, do NOT `dlopen`, do NOT run `qpk run`.
2. Quarantine/remove the package (`qpk remove <name>` and delete `.quickpack/<kind>/<name>`).
3. Report the exact file path, line number, matched payload, and severity to the user.
