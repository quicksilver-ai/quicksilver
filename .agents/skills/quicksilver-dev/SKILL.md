---
name: quicksilver-dev
description: >-
  Machine- and platform-agnostic development guide for the Quicksilver monorepo
  (`quicksilver`, `qpk`, `qsrv`, `quickdevice`, `quickengine`, `quickllm`,
  `quickquant`, modular GPU backends for Metal/CUDA/ROCm/CPU). Load when
  building, testing, extending packages, or running Quicksilver repo gates.
---

# Quicksilver Monorepo Development Guide

Use this guide when developing inside the `quicksilver` monorepo (`quicksilver-ai/quicksilver`). For repository-wide policies, also follow root `AGENTS.md`.

---

## 1. Repository & Package Map

| Path | Responsibility |
| --- | --- |
| `packages/quicksilver-core/` & `include/` | Core `quicksilver` Zig runtime (`libquicksilver`), `MemPool`, `Device`, versioned C ABI headers |
| `packages/quickmlx/` | Partial `mlx-c` compatible C ABI layer (`libquicksilver` C exports) |
| `packages/backends/` | Modular GPU backend plugins (`quickmetal`, `quickcuda`, `quickhip`, `quickrdna4`) |
| `packages/quickgroup-*/` | Composable GPU kernel groups (`ops`, `llm`, `nax_int8`, ...), their dispatchers (`quickgroup-*-host`) and the list of all Metal units (`quickgroup-catalog`) |
| `packages/quickpack/` | `qpk` package manager, resolver, paranoid scanner, lockfile, and bundled skills |
| `packages/quickdevice/` | `quickdevice` hardware prober (`metal`, `cuda`, `rocm`, `cpu`), profiles, recipe matcher |
| `packages/quickserve/` | `qsrv` OpenAI-compatible HTTP server, recipe loader, `kl-eval`, benchmark harness |
| `packages/quickengine/` | Model engine C ABI (`qs_engine_plugin_init_v2`, `QsModelVtable` v3, `qs_engine_options_schema_v1`) |
| `packages/quickllm/`, `quickquant/`, `quickformats/`, `quickweights/` | Native fused LLM `Step` API, KV pool, weight decoders, `qquant` CLI, KLD evaluator |
| `packages/quickbatch/`, `quickcache/`, `quickdraft/`, `quickgrammar/`, `quickstream/`, `quicktok/` | Batch scheduling, KV page ledger, speculative drafting, JSON Schema output, streaming, tokenizer bridge |
| `packages/fsopen/`, `qsenv/`, `qsyaml/`, `qsgate/`, `qslifecycle/`, `quickplan/`, `quickterm/` | Shared infrastructure (path-safe `O_NOFOLLOW` I/O, env allowlist, strict YAML 1.2, OOM fault gates, handles, memory planning) |
| `packages/quickserve/recipes/` & `adapters/` | Schema-2 serving recipes (`recipes/<backend>/<device>.yaml`) and upstream `qpk adapt` overlays |

---

## 2. Standard Build & Verification Commands (Zig 0.17.1)

Run from the repository root on your target build host:

```sh
# 1. Static checks & C ABI audit (fast, cross-platform)
zig build zigcheck cabi-audit -Dprecompile-metal=false

# 2. Build CLIs (skip Metal precompile on non-macOS hosts)
zig build qpk quickdevice -Doptimize=ReleaseSafe -Dprecompile-metal=false
./scripts/quicktok/fetch-adapter.sh zig-out/bin/qpk
zig build qsrv -Doptimize=ReleaseSafe -Dprecompile-metal=false

# 3. Headless unit tests (macOS and Linux, no GPU required)
zig build quickpack-test quickserve-test quickdevice-test -Dprecompile-metal=false
zig build qsenv-test -Dprecompile-metal=false

# 4. Build-graph, short-name security scan, and skill hygiene gates
zig build qpk-paths-check -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast
zig build qpk-short-names-scan -Dprecompile-metal=false
python3 scripts/check-skill-docs.py
./zig-out/bin/qpk scan packages/quicksilver-core/
./zig-out/bin/qpk scan .agents/skills
```

- **Full headless CPU suite**: `zig build test -Dprecompile-metal=false` (requires the tokenizer adapter fetched above, and a system `ruby` with Psych for the `qsyaml-oracle` step).
- **GPU tests**: `zig build gpu-test` (Metal host) or `zig build cuda-driver-test -Dprecompile-metal=false` (Linux + NVIDIA GPU + CUDA Toolkit).
- **Regenerating `packages/quickpack/qpk-paths.tsv`**: never hand-edit; run `zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast` whenever changing files in any package's build closure.

---

## 3. Core Engineering Invariants

1. **Path-safe file I/O (`fsopen`)**: inside `packages/quickpack/`, `packages/quickserve/`, and `packages/quickdevice/`, perform filesystem operations through `fsopen` with explicit `.source` policies (`.project`, `.typed`, `.entry`, `.home_config`, `.output`) instead of raw `std.fs`/`std.Io.Dir`.
2. **Fail-closed error paths & OOM gates (`qsgate`)**: never swallow errors (`zigcheck` `QP-OR-2`); add `error-path:` tests under `qsgate.run` for new error-returning helpers in `packages/quickpack/` (`EP-1-quickpack`).
3. **Environment allowlist (`qsenv`)**: register every environment variable once in `packages/qsenv/src/qsenv.zig`, keep `docs/ENVIRONMENT.md` in sync, and verify with `zig build qsenv-test -Dprecompile-metal=false`.
4. **Single-owner contracts**: drive runtime dispatch, load-time pipeline/FC prewarm (`rt_jit == 0`), and scratch sizing from one shared policy owner; fail closed on missing preconditions.
5. **C ABI last-error contract**: clear thread-local error state on entry to every fallible `qs_*` export, populate a non-empty message on failure, and keep `*_last_error()` read-only. Verify exports with `qpk inspect` and `zig build cabi-audit`.
6. **Zero-secret, platform-agnostic artifacts**: never commit credentials, private hostnames, local filesystem paths, internal codenames, or symlinks inside `packages/` or `.agents/skills/`.

---

## 4. Sibling Skill Index

Install the development skill pack anywhere with `qpk skill install --dev` (or `--all` for everything including paranoid `quickpack`):

- **CLI & Packaging**: `qpk-simple`, `quickpack`, `quickpack-authoring`, `quickserve`, `quicksilver-dev`
- **Engines, Backends & LLM Stack**: `quickengine-authoring`, `quickbackend-authoring`, `quickllm-and-quant`, `cuda-backend-porting`
- **KGDAG & Kernel Porting**: `kgdag-architecture`, `kgdag-hook-design`, `kgdag-op-contract-dispatch`, `kgdag-row-fold-and-tile-reuse`, `kgdag-air-zero-overhead`, `kgdag-verification-parity`, `kernel-port-numerics`, `kernel-port-speed`
- **GPU Performance Diagnostic Lenses**: `perf-lens-platform-state`, `perf-lens-algorithmic-work`, `perf-lens-determinism-parity`, `perf-lens-bubbles`, `perf-lens-drains`, `perf-lens-stalls`, `perf-lens-starvation`, `perf-lens-threadgroup-scheduling`, `perf-lens-occupancy`, `perf-lens-memory-hierarchy`, `perf-lens-slc-residency`, `perf-lens-compute-unit`
