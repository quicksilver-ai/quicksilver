# Working on Quicksilver (`quicksilver-ai/quicksilver`)

This document is the authoritative development guide for contributors and coding agents working in the Quicksilver monorepo across macOS (Metal) and Linux (CUDA, ROCm/HSA, CPU). It is intentionally machine- and platform-agnostic and contains no secrets, hostnames, or local paths.

---

## 1. Repository Layout

| Path | Role |
| --- | --- |
| `src/` | Core Quicksilver runtime (`quicksilver` module, backend implementations `src/backend/`, `MemPool`, core C ABI `src/c_abi.zig`) |
| `include/` | Public versioned C ABI headers (`quicksilver.h`, `quicksilver_backend.h`, `quicksilver_ext.h`) |
| `packages/quickmlx/` | Partial `mlx-c` compatible layer (`quickmlx` module) and `libquicksilver` C ABI exports |
| `packages/backends/` | Modular GPU backend plugins (`quickmetal`, `quickcuda`, `quickhip`, `quickrdna4`), each with its own `quickpack.yaml` |
| `packages/quickpack/` | `qpk` package manager (`src/`), paranoid supply-chain scanner, and canonical bundled agent skills (`skills/<name>/SKILL.md`) |
| `packages/quickserve/` | `qsrv` OpenAI-compatible serving CLI, recipe selector, `kl-eval`, and interactive optional-weight installer |
| `packages/quickdevice/` | `quickdevice` hardware prober, backend catalog (`src/backend_catalog.zig`), device profiles, and schema-2 recipe matcher |
| `packages/quickengine/` | Standalone copy-out `qs_engine_plugin_init_v2` / `QsModelVtable` v3 / `qs_engine_options_schema_v1` C ABI (`include/quickengine.h`) |
| `packages/quickllm/`, `quickquant/`, `quickformats/`, `quickweights/` | Native fused LLM `Step` API, `KvPool`, weight decoders, `qquant` CLI, and `eval-kld` |
| `packages/quickbatch/`, `quickcache/`, `quickdraft/`, `quickstream/`, `quicktok/` | Companion inference packages (scheduler, KV page ledger, speculative drafting, streaming, tokenizer bridge) |
| `packages/fsopen/`, `qsgate/`, `qsyaml/`, `qsenv/`, `qslifecycle/`, `quickplan/`, `quickterm/` | Shared infrastructure (path-safe `O_NOFOLLOW` I/O, OOM fault injection, strict YAML 1.2, env allowlist, handles, memory planning, TTY helpers) |
| `packages/groups/` | Composable GPU kernel groups (`quickgroup-*`) and dispatchers (`ops/src/ops.zig`, `llm/src/llm.zig`) |
| `recipes/` | Schema-2 serving recipes (`recipes/<backend>/<device>.yaml`) |
| `adapters/` | External upstream repository adapter overlays (`qpk adapt`) |
| `.agents/skills/` | Repo-local byte-exact mirrors of Quicksilver's bundled development skills for automatic agent discovery |
| `docs/` | Architecture, Quickpack design/authoring/support, backend epics, and environment reference |

---

## 2. Build, Test & Static Verification Gates

Quicksilver pins **Zig 0.17.1** (in `build.zig.zon`). Pass `-Dprecompile-metal=false` on non-macOS hosts or when running headless CPU checks.

- **Static checks & C ABI audit (macOS / Linux)**:
  ```sh
  zig build zigcheck cabi-audit -Dprecompile-metal=false
  ```
- **Build CLIs & materialize `quicktok` adapter** (required once per checkout before `qsrv`, `quickserve-test` or `quickserve-quicktok-test`; without it these steps stop with a message that names the script):
  ```sh
  zig build qpk quickdevice -Doptimize=ReleaseSafe -Dprecompile-metal=false
  ./scripts/quicktok/fetch-adapter.sh zig-out/bin/qpk
  zig build qsrv -Doptimize=ReleaseSafe -Dprecompile-metal=false
  ```
- **Headless CPU suites**:
  ```sh
  zig build quickpack-test quickserve-test quickdevice-test qsenv-test -Dprecompile-metal=false
  zig build test -Dprecompile-metal=false              # full CPU suite across packages
  zig build zigcheck test-macos -Dprecompile-metal=false
  ```
- **Build-graph, supply-chain & skill hygiene checks**:
  ```sh
  zig build qpk-paths-check -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast
  zig build qpk-short-names-scan -Dprecompile-metal=false
  python3 scripts/check-skill-docs.py
  ./zig-out/bin/qpk scan src/
  ./zig-out/bin/qpk scan .agents/skills
  ```
- **GPU & plugin hardware tests (run on matching target hardware)**:
  ```sh
  zig build gpu-test                                                  # Apple Silicon Metal host
  zig build metal-plugin-abi-guard quickmetal && zig-out/bin/metal-plugin-abi-guard zig-out/lib/libquickmetal.dylib
  zig build cuda-driver-test -Dprecompile-metal=false                 # Linux + NVIDIA GPU + CUDA Toolkit
  ```

---

## 3. Core Engineering Invariants

1. **Single owner for every policy and manifest**:
   - **Build-graph paths (`scripts/qpk-paths.tsv`)**: never edit by hand; regenerate via `zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast` whenever build-graph inputs change.
   - **Environment variables (`packages/qsenv`)**: declare every environment variable once in `packages/qsenv/src/qsenv.zig`, keep [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) in sync, and pass `zig build qsenv-test -Dprecompile-metal=false`.
   - **Serving dispatch, prewarm, and scratch sizing**: drive runtime dispatch, load-time function-constant/pipeline prewarm (`rt_jit == 0`), and scratch sizing from one shared policy owner with unit tests pinning every regime boundary. Fail closed on missing preconditions — never silently fall back to a retired or wrong-regime kernel.
2. **Safe file I/O (`fsopen`)**:
   - Inside `packages/quickpack/`, `packages/quickserve/`, and `packages/quickdevice/`, route filesystem access through `fsopen` with explicit literal `.source` policies (`.project`, `.typed`, `.entry`, `.home_config`, `.output`) instead of raw `std.fs`/`std.Io.Dir`.
   - Never commit symlinks inside `packages/` or `.agents/skills/` (`qpk scan` strictly refuses symlinks).
3. **Fail-closed error paths & OOM safety (`qsgate`)**:
   - Never swallow errors (`zigcheck` `QP-OR-2`).
   - Every new error-returning helper in `packages/quickpack/` must include an `error-path:` test exercised under `qsgate.run` (`EP-1-quickpack`).
4. **C ABI contracts & zero-`dlopen` inspection**:
   - Model engines export `qs_engine_plugin_init_v2` (and optional `qs_engine_options_schema_v1` via `quickengine.copyOutOptionsSchemaJson` over one `[]const quickengine.OptionSpec` table).
   - GPU backend plugins export `qs_backend_plugin_init_v3` (`QS_BACKEND_ABI_VERSION` in `include/quicksilver_backend.h`) and must not require hard link-time dependencies on vendor GPU drivers in cross-platform CLIs.
   - Every fallible `qs_*` export clears its thread-local error on entry and sets a non-empty message on failure; `*_last_error()` never clears it.
   - Verify exported symbols and header docs without `dlopen` using `qpk inspect [target] [--format json|md] [--header <path>]`. JSON on stdout is pure data (schema `quickpack.inspect.v1`), for example `qpk inspect zig-out/lib/libquicksilver.dylib > quicksilver-abi.json` or `qpk inspect quickengine --header packages/quickengine/include/quickengine.h --format md`.
   - Packages with a strict last-error contract also have an audit: `zig build cabi-audit` for `libquicksilver` and `libquickengine`, `zig build quickdevice-test` for `libquickdevice`.
5. **Canonical Quickpack (`qpk`) authoring**:
   - Declare `package.{name,version,kind,license}` (and `header` for C-ABI packages), per-endpoint `entrypoints:` using `{ext}`, and schema-2 serving recipes in `recipes/<backend>/<device>.yaml` (keep device tuning in recipes, not hard-coded engine defaults; check them with `qsrv recipe show --json`).
   - Optional weights (`weights:`): mark large packs `optional: true`, give `size:` and per-file SHA-256 `files:` pins, and set `endpoints:` if a pack is backend-specific. Users install and remove them with `qpk install --weight <name>` and `qpk uninstall --weight <name>`, or accept the `qsrv` prompt.
   - Commands (`bin:`, optional): give each command name a path relative to the package, to an executable regular file. A user install (`qpk install` or `qpk add` outside a project, or with `-g`) links these commands into `~/.local/bin` (or `$QPK_INSTALL_DIR`); a `qpk add` in a project does not. qpk refuses the names `qpk-env`, `qpk-env.fish`, `env` and `env.fish` ([Commands (`bin:`)](docs/QUICKPACK-AUTHORING.md#commands-bin)).
   - Run `qpk lock` after any `quickpack.yaml` edit, and run `qpk scan`, `qpk verify`, `qpk licenses`, and `qpk publish --check` before publishing. See [docs/QUICKPACK-AUTHORING.md](docs/QUICKPACK-AUTHORING.md).
6. **Kernel porting, determinism, and performance discipline**:
   - Lift the fastest proven implementation verbatim and parameterize only genuine variations (weight loader, epilogue, quant format) — do not rewrite tuned cores from scratch.
   - Never swap or delete a served kernel without proving **both** bit-exact parity (`0-ULP` for lossless paths, zero nondeterministic float atomics, explicit `MathMode`) and full-range hardware timing across decode (`M=1`), speculative verify (`M=2..8`), prompt tails (`M=9..16`), and prefill (`M=64..4096+`).
7. **Benchmarking & reporting discipline (`benchmark-standard`)**:
   - Report **both** greedy (`temperature: 0`) and explicit model-card sampling (`temperature`, `top_p`, `top_k`) with speculative decoding enabled as served in both modes; never report greedy-only sweeps as complete.
   - Sweep context by doubling from `1K` to native `max_position_embeddings` (documenting any physical memory ceiling explicitly) and concurrency `B = 1, 2, 4, 8, 16` with cross-slot greedy parity and a post-max-batch solo `B = 1` speculative recovery check.
   - Every benchmark table must report all six mandatory columns (`Prefill tok/s`, `Decode tok/s`, `TTFT (s)`, `Wall time (s)`, `Spec-decode hit rate (%)`, `Peak memory (GiB)`) across every measured row, with no composite score and always `tok/s` (never `s/tok`). Charts follow the light-theme `3840x2160` 2-panel spec in `benchmark-standard`.
8. **Hygiene & zero-secret discipline**:
   - Never commit API keys, tokens, private hostnames, personal filesystem paths, or internal codenames in source, docs, recipes, tests, or skills.
   - Do not add new `security.waive:` entries in `packages/quickpack/quickpack.yaml` for docs or skills; write scanner-clean text instead.

---

## 4. Bundled Development Skills

Canonical skill definitions live in `packages/quickpack/skills/<name>/SKILL.md` (embedded into `qpk` via `packages/quickpack/src/skills.zig`), and all development skills are mirrored byte-for-byte into `.agents/skills/<name>/SKILL.md` (verified by `scripts/check-skill-docs.py`).

To install them into another repository or globally for any agent harness:

```sh
qpk skill list                      # list every bundled skill
qpk skill install --dev             # install all development/kernel/perf skills globally
qpk skill install --all --local     # install every bundled skill (including `quickpack`) into ./.agents/skills/
qpk skill print <name>              # print a specific skill to stdout
```

| Area | Skills |
| --- | --- |
| **CLI, Packaging & Serving** | `qpk-simple`, `quickpack`, `quickpack-authoring`, `quickserve`, `quicksilver-dev` |
| **Engines, Backends & LLM Stack** | `quickengine-authoring`, `quickbackend-authoring`, `quickllm-and-quant`, `cuda-backend-porting` |
| **KGDAG & Kernel Porting** | `kgdag-architecture`, `kgdag-hook-design`, `kgdag-op-contract-dispatch`, `kgdag-row-fold-and-tile-reuse`, `kgdag-air-zero-overhead`, `kgdag-verification-parity`, `kernel-port-numerics`, `kernel-port-speed` |
| **Benchmarking & Reporting** | `benchmark-standard` |
| **GPU Performance Diagnostic Lenses** | `perf-lens-platform-state`, `perf-lens-algorithmic-work`, `perf-lens-determinism-parity`, `perf-lens-bubbles`, `perf-lens-drains`, `perf-lens-stalls`, `perf-lens-starvation`, `perf-lens-threadgroup-scheduling`, `perf-lens-occupancy`, `perf-lens-memory-hierarchy`, `perf-lens-slc-residency`, `perf-lens-compute-unit` |
