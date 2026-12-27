<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/quicksilver-on-dark.png">
    <img src="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/quicksilver-on-light.png" width="240" alt="Quicksilver">
  </picture>
</p>

# Quicksilver (`quicksilver-ai/quicksilver`)

Quicksilver is a multi-backend GPU compute runtime for large language model (LLM) inference, written in Zig, with a set of `quick*` packages for serving. It encodes GPU dispatches directly instead of building a lazy graph as MLX does. It also offers an optional, partial `mlx-c` compatible C ABI.

Start with the [roadmap](docs/EPIC.md). [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the code on main: the runtime layers, the [backend status](docs/ARCHITECTURE.md#backend-status), the C ABI, the packages and the build commands. [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) lists the environment variables. [docs/DESIGN.md](docs/DESIGN.md) records the original design of 2026-12-14 and its reasons; it does not describe main today. The [Qwen4 port](docs/QWEN4-PORT.md) covers the Qwen4 plugin and its Metal-only fallback policy.

## Quickstart (`qpk`, `quickdevice`, and `qsrv`)

### 1. Install `qpk` and `quickdevice`

Both methods install `qpk` (package manager) and `quickdevice` (GPU probe and recipe selector) together on macOS (`darwin-arm64`) and Linux (`linux-x86_64`, `linux-arm64`):

```sh
# Option A: Homebrew (macOS arm64 and Linux)
brew install quicksilver-ai/tap/qpk

# Option B: Signed installer script (verifies SHA256SUMS.sig against the pinned key)
curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
```

Verify the install and probe your hardware:

```sh
qpk --version
quickdevice init   # Writes ~/.quickdevice/device.yaml (re-run with --force after OS/driver upgrades)
quickdevice probe
```

See [QUICKPACK-SUPPORT.md](docs/QUICKPACK-SUPPORT.md#publisher-key-verification) to verify the publisher key manually before running the installer.

### 2. Install `qsrv`

`qsrv` (Quicksilver's OpenAI-compatible HTTP server) is installed via `qpk`:

```sh
qpk install qsrv
```

<details>
<summary>Building <code>qpk</code>, <code>quickdevice</code>, and <code>qsrv</code> from source (Zig 0.17.1)</summary>

While source installs of `qsrv` are finishing ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)), or if you are developing in this repository, build all three from the repository root (the second command downloads the tokenizer adapter from GitHub):

```sh
zig build qpk quickdevice -Doptimize=ReleaseSafe -Dprecompile-metal=false
./scripts/quicktok/fetch-adapter.sh
zig build qsrv -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

</details>

### 3. Serve a model or create a `qpk` project

- **Serve Qwen4 immediately:** Follow the [quicksilver-ai/qwen4 Quickstart](https://github.com/quicksilver-ai/qwen4#quickstart) to run a full Qwen4 engine with `qsrv`.
- **Serve an existing oMLX workflow on Quicksilver (0MLX):** Install `0mlx` via `brew install quicksilver-ai/tap/0mlx` or follow [quicksilver-ai/omlx (0MLX)](https://github.com/quicksilver-ai/omlx#run-0mlx-on-quicksilver) to run 0MLX over Quicksilver's MLX-compatible Python binding (`libquicksilver`).
- **Start a new `qpk` project** (in a folder outside this repository, since the repository root has its own `quickpack.yaml`):

```sh
mkdir ../my-llm-app && cd ../my-llm-app
qpk init my-llm-app
qpk add backend:metal          # Adds quickmetal (requires macOS 27.2+ and pinned Metal toolchain)
qpk install                    # Prompts once per version on a TTY, saves a user-global permit, and builds
# Headless CI (non-TTY): qpk approve quickmetal --endpoint metal && qpk install --allow-builds
qsrv recipe show               # Inspect the active device recipe and settings
```

Check the pinned Metal compiler before building `backend:metal` with `scripts/ci/fetch-pinned.sh --verify metal-toolchain` in the repository root (see the [QuickMetal README](packages/backends/quickmetal/README.md#install-with-qpk)). To add a model engine and weights to a project, see the [quickserve README](packages/quickserve/README.md#install).

> `backend:metal` tracks the commit of the Git checkout `qpk` was built from (so that commit must exist on GitHub), or `main` when `qpk` was installed from a release archive.

## Companion Packages (`packages/`)

[packages/README.md](packages/README.md) lists every package with install instructions and examples. [ARCHITECTURE.md](docs/ARCHITECTURE.md#4-the-quick-package-ecosystem) describes the serving stack: `quickpack` (`qpk`), `quickdevice`, `quickserve` (`qsrv`), and `quickengine`.

## Core Runtime and MLX-Compatible ABI

The `quicksilver` module (`src/root.zig`) and the `libquicksilver` library hold the runtime. [ARCHITECTURE.md](docs/ARCHITECTURE.md#1-runtime-layers-and-abstractions) describes its layers. The general operations are in `packages/groups/ops/src/ops.zig`, and the fused LLM operations are in `packages/groups/llm/src/llm.zig`; the `pub fn` declarations in each file give the current set. The module [`quickmlx`](packages/quickmlx/README.md) and the `mlx_*` C exports give partial MLX compatibility ([MLX-compatible ABI](docs/ARCHITECTURE.md#2-mlx-compatible-abi)).

## MemPool Warmbuffer

Quicksilver's `MemPool` includes a generic, budgeted **Warmbuffer** pre-allocator. It pre-allocates size-class slabs and touches every host VM page of each slab. The stride is `Device.pageSize()`, 16 KiB on Apple Silicon, and `WARM_PAGE_STRIDE` is the fallback when the page size is unavailable. It then commits Metal `MTLResidencySet` entries in a single batch. This moves the `newBufferWithLength` calls, residency ioctls and macOS VM zero-fill page faults out of the first request. It works for any model or caller, without per-plugin `mlx_zeros` workarounds.

- **Environment Variable**:
  - `QUICKSILVER_WARM_POOL_MB` sets the startup budget. [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) gives its grammar and default.
- **Zig API**:
  - `qs.MemPool.warmBufferPool(budget_bytes)` / `qs.MemPool.warmSpecs(specs, budget_bytes)` using `qs.MemPool.WarmSpec` (`{ .bytes, .count }`).
  - `quickmlx.mlx.prewarmPool(budget_bytes)` / `quickmlx.mlx.prewarmPoolSpecs(specs, budget_bytes)`.
- **C ABI** (`include/quicksilver_ext.h`):
  - `size_t qs_mlx_prewarm_pool(size_t budget_bytes);` initializes the runtime if needed and returns the total bytes warmed (`0` on error or when `budget_bytes == 0`).
- **Tuning Guidance**:
  - Keep the default budget for a low idle memory footprint and fast cold-start decode.
  - Set `QUICKSILVER_WARM_POOL_MB=128`–`512` (or call `qs_mlx_prewarm_pool` / `prewarmPoolSpecs`) for long-context prefill servers to pre-warm `32 MiB` / `64 MiB` slabs.
  - Set `QUICKSILVER_WARM_POOL_MB=0` for short-lived CLI tools or memory-constrained tests where startup allocation should be skipped.

## Modular GPU Backend Extensions (`packages/backends/`)

Quickpack 0.6.0 accepts the `backend:<name>` shorthands that the [backend status](docs/ARCHITECTURE.md#backend-status) table marks Yes. `qpk install` runs declared builds by default after prompting once per version on an interactive TTY (and saves a user-global permit; `--no-build` skips builds), caching verified sources and built outputs in the per-user read-only store (`~/.quickpack/store/`, materialized via copy-on-write clone; `--local` opts out, `--rebuild` forces a fresh build, and `qpk store gc|path` manages the cache). Pass `-g`/`--global` on project commands (`add`, `install`, `list`, `verify`, `path`, `remove`) to operate on the user-global project at `~/.quickpack/global/`. In headless CI, pre-approve each package with `qpk approve` and run `qpk install --allow-builds`, as in the [Quickstart](#quickstart-qpk-quickdevice-and-qsrv). [QUICKPACK-SUPPORT.md](docs/QUICKPACK-SUPPORT.md#upgrade-and-recover) gives the approval rules. The [QuickMetal](packages/backends/quickmetal/README.md) and [QuickCUDA](packages/backends/quickcuda/README.md) READMEs explain how to build and test those plugins.

## Build and Test

[ARCHITECTURE.md](docs/ARCHITECTURE.md#6-build-targets-reference) lists the build and test commands. `zig build test` runs the headless CPU tests. GPU tests need an Apple Silicon Metal host.

### Native LLM operations

With the module [`quickllm`](packages/quickllm/README.md), a model can compose operations inside a single command buffer. This BF16 feed-forward block accepts dense or packed affine Q4 group-64 projections. The weight descriptor specifies the physical layout.

```zig
fn feedForward(step: *quickllm.llm.Step, x: qs.Tensor, norm: qs.Tensor,
    up: quickllm.llm.Weight, down: quickllm.llm.Weight) !qs.Tensor {
    const h = try step.rmsNorm(x, norm, 1e-5);
    const pair = try step.linear(h, up, .{});
    const hidden = try step.gated(pair, .silu);
    return step.add(x, try step.linear(hidden, down, .{}));
}
```

Use `quickllm.llm.firstUnsupported` for operation and dtype preflight and `quickllm.llm.outputWidth` for projection metadata. Start a step with `var step = try quickllm.llm.Step.begin(&ctx, &scratch);` (or `Step.beginFused(&ctx, &scratch)` to enable bit-exact step-recording peephole fusion of `add` + `rmsNorm` into one prebuilt `rmsNormResidual` launch; inspect counts with `step.fusionStats()`, and call `step.flushPending()` before any direct encoder use) and immediately register `defer step.deinit();`. Borrow an exclusive arena from the same context. Keep inputs and weights alive until completion. Call `try step.submit();` once, then `_ = try step.wait();` before host access. Results are scratch views valid until step teardown. Copy retained outputs to persistent storage before that point. Deinitializing an unsubmitted step discards it. Discard the step on any error. Explicit single-pass fusion entry points `step.rmsNormResidual(x, residual, weight, eps)` and `step.map(x, chain)` fail closed on unmatched contracts with zero runtime fallback.

`step.linear(x, w, .{})` runs the plain projection for dense BF16 and Q4 group-64 weights. The options `.prologue = .{ .int8_scales = s }` and `.epilogue` (`.residual_add`, `.bias_add` or `.silu`) select a fused kernel from `quickgroup-nax-bf16` or `quickgroup-nax-int8`. The `int8_b256f` and `hint4l_g16_h256` weight formats always use those kernels. A fused kernel needs a Metal device with [NAX](docs/KERNEL-GROUPS.md#terms) matrix units and the `fast_lossless` [math order](docs/ARCHITECTURE.md#math-order-selection). Any other combination fails with `error.UnsupportedOperation`. For most of these refusals, `step.fusionStats()` records the reason. The kernel table is in `packages/quickllm/src/llm_linear.zig`.

Pass positive tensors. A step records on one command buffer. It does not synchronize external producers. For attention, keep separate persistent BF16 key and value buffers shaped `[batch, kv_heads, capacity, head_dim]`, append new tokens with `ops.kvAppendPairBf16`, and pass views of the filled prefix whose third dimension is `kv_len` to `step.attention(q, k, v, config)`. The view's third dimension sets the visible length and its strides keep the capacity layout. Recurrent updates write in place, so discard that state if execution fails.

### Loading weights

`quickquant.WeightPlan.fromGguf(file, name)` reads the GGML type and innermost dimension. `fromSafetensors` accepts floating point F32, F16 and BF16 tensors. Raw integer arrays need an explicit layout. Pass the exact serialized QuickQuant row stream and logical width to `WeightPlan.init` when the layout is known. Keep the source bytes alive while decoding.

For each row, supply a scratch slice of at least `plan.width` floats. Call `try plan.bf16(row, bits, scratch)` or `try plan.int8(row, codes, group_size, scales, scratch)`. Both destinations contain one element per column. INT8 uses one positive scale per group, including a partial final group. Decode a value as `code * scale`. Conversion runs on the CPU during loading. Native Metal linear dispatch accepts dense BF16 or packed affine Q4 group 64 weights directly.

Run `zig build quickquant-test -Dqs-filter="native decoder"` for conversion checks.

Run `zig build qs-test -Dqs-filter="native llm"` for contract tests and `zig build gpu-test -Dqs-filter="native llm"` on a supported Metal host for live comparisons. The comment at the top of `packages/quickllm/src/llm.zig` gives the full contract: strides, ownership, dtype conversion, streams, cache lifetime, cancellation and errors. [LLM-INTERFACE-EPIC.md](docs/LLM-INTERFACE-EPIC.md) gives the status of the interface.
