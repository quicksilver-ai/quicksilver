<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/quicksilver-on-dark.png">
    <img src="https://raw.githubusercontent.com/quicksilver-ai/style-guide/main/marks/quicksilver-on-light.png" width="240" alt="Quicksilver">
  </picture>
</p>

# Quicksilver (`quicksilver-ai/quicksilver`)

Quicksilver is a multi-backend GPU compute runtime for large language model (LLM) inference, written in Zig, with a set of `quick*` packages for serving. It encodes GPU dispatches directly instead of building a lazy graph as MLX does. It also offers an optional, partial `mlx-c` compatible C ABI.

Start with the [roadmap](docs/EPIC.md). [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the code on main: the runtime layers, the [backend status](docs/ARCHITECTURE.md#backend-status), the C ABI, the packages and the build commands. [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) lists the environment variables. [docs/DESIGN.md](docs/DESIGN.md) records the original design of 2026-12-14 and its reasons; it does not describe main today. The [Qwen4 port](docs/QWEN4-PORT.md) covers the Qwen4 plugin and its Metal-only fallback policy.

## Serve Qwen4

On a Mac with an M5-family chip and macOS 27.2 or newer, these commands install `qpk`, the server `qsrv` and the Qwen4 engine for your user, and start the server:

```sh
curl -fsSLO https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh
sh install-qpk.sh
. "$HOME/.local/bin/qpk-env"
qpk install -g qsrv
qpk install -g qwen4
qsrv qwen4
```

`qsrv` 0.1.3 first lists the serving recipes: press Enter to take the one for your Mac. At the first start, it then offers the largest Qwen4 weight pack that fits the memory of your Mac: answer `y`, and it downloads the pack from Hugging Face. The third command puts `~/.local/bin` on `PATH` in this terminal; new terminals have it already. The [quickpack README](packages/quickpack/README.md#install) explains the first three commands, and the [quickserve README](packages/quickserve/README.md#with-a-real-model) the last three.

## Quickstart (`qpk`, `quickdevice`, and `qsrv`)

To install the released `qpk` and `quickdevice`, see [Install](packages/quickpack/README.md#install) in the quickpack README. Then `qpk install qsrv` installs the ready-built, signed `qsrv`. It needs qpk 0.7.0 or newer.

This quickstart needs a `qpk` built from this checkout, because `backend:metal` uses the commit that `qpk` was built from. So build the three commands from this repository with Zig 0.17.1. Run these commands in the repository root. The second one downloads the tokenizer code from GitHub.

```sh
zig build qpk quickdevice -Doptimize=ReleaseSafe -Dprecompile-metal=false
./scripts/quicktok/fetch-adapter.sh
zig build qsrv -Doptimize=ReleaseSafe -Dprecompile-metal=false
export PATH="$PWD/zig-out/bin:$PATH"
```

Then set up a project in a new folder outside the repository, because the repository root has its own `quickpack.yaml`. The example adds the Metal backend and the kernel library [TurboNAX](https://github.com/davidtai/turbonax), pinned to one commit. The Metal backend needs macOS 27.2 or newer, and its build needs the exact Metal compiler that the repository names. Check it with `scripts/ci/fetch-pinned.sh --verify metal-toolchain` in the repository root, as the [QuickMetal README](packages/backends/quickmetal/README.md#install-with-qpk) shows.

`backend:metal` uses the commit of the Git clone that you built `qpk` in, so that commit must be on GitHub. If you built `qpk` from a download without Git, it uses the branch `main`.

```sh
quickdevice init                           # Probe this machine -> ~/.quickdevice/device.yaml (re-run with --force after OS/driver upgrades)
mkdir ../my-llm-app && cd ../my-llm-app
qpk init my-llm-app
qpk add backend:metal                      # Stage quickmetal (no build yet)
qpk add github:davidtai/turbonax@f509461016512ab5a7fcf97e78a4c15b1a700819
qpk install                                # Prompts once per version on a TTY, saves a user-global permit, and runs builds (--no-build skips)
# In headless CI (non-TTY), pre-approve each package first:
# qpk approve quickmetal --endpoint metal && qpk approve turbonax --endpoint metal && qpk install --allow-builds
qpk run info
qsrv recipe show                           # Show each serving setting and where it comes from
```

TurboNAX at this commit installs no engine library, so `qsrv` has no model to serve in this project. To serve a model, add an engine package and a weight pack, as the [quickserve README](packages/quickserve/README.md) shows. The Qwen4 engine is in the repository [quicksilver-ai/qwen4](https://github.com/quicksilver-ai/qwen4). To run oMLX on Quicksilver's `mlx` package, see the fork [quicksilver-ai/omlx](https://github.com/quicksilver-ai/omlx). On an Apple Silicon Mac with macOS 27.2 or newer, `brew install quicksilver-ai/tap/zeromlx` installs it as the command `0mlx`, on Quicksilver's `mlx` and with the `/admin` web page.

## Companion Packages (`packages/`)

[packages/README.md](packages/README.md) lists every package. [ARCHITECTURE.md](docs/ARCHITECTURE.md#4-the-quick-package-ecosystem) describes the packages on the serving path: `quickpack` (`qpk`), `quickdevice`, `quickserve` (`qsrv`) and `quickengine`.

## Core Runtime and MLX-Compatible ABI

The `quicksilver` module (`src/root.zig`) and the `libquicksilver` library hold the runtime. [ARCHITECTURE.md](docs/ARCHITECTURE.md#1-runtime-layers-and-abstractions) describes its layers. The general operations are in `packages/quickgroup-ops-host/src/ops.zig`, and the fused LLM operations are in `packages/quickgroup-llm-host/src/llm.zig`; the `pub fn` declarations in each file give the current set. The module [`quickmlx`](packages/quickmlx/README.md) and the `mlx_*` C exports give partial MLX compatibility ([MLX-compatible ABI](docs/ARCHITECTURE.md#2-mlx-compatible-abi)).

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

qpk 0.7.0 accepts the `backend:<name>` shorthands that the [backend status](docs/ARCHITECTURE.md#backend-status) table marks Yes. `qpk install` runs declared builds by default after prompting once per version on an interactive TTY (and saves a user-global permit; `--no-build` skips builds), caching verified sources and built outputs in the per-user read-only store (`~/.quickpack/store/`, materialized via copy-on-write clone; `--local` opts out, `--rebuild` forces a fresh build, and `qpk store gc|path` manages the cache). Pass `-g`/`--global` on project commands (`add`, `install`, `list`, `verify`, `path`, `remove`) to operate on the user-global project at `~/.quickpack/global/`. In headless CI, pre-approve each package with `qpk approve` and run `qpk install --allow-builds`, as in the [Quickstart](#quickstart-qpk-quickdevice-and-qsrv). [QUICKPACK-SUPPORT.md](docs/QUICKPACK-SUPPORT.md#upgrade-and-recover) gives the approval rules. The [QuickMetal](packages/backends/quickmetal/README.md) and [QuickCUDA](packages/backends/quickcuda/README.md) READMEs explain how to build and test those plugins.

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

Run `zig build quickquant-test -Dprecompile-metal=false` for conversion checks.

Run `zig build qs-test -Dqs-filter="native llm"` for contract tests and `zig build gpu-test -Dqs-filter="native llm"` on a supported Metal host for live comparisons. The comment at the top of `packages/quickllm/src/llm.zig` gives the full contract: strides, ownership, dtype conversion, streams, cache lifetime, cancellation and errors. [LLM-INTERFACE-EPIC.md](docs/LLM-INTERFACE-EPIC.md) gives the status of the interface.
