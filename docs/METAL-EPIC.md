# Quicksilver Metal epic

**Status:** epic page (outcome, gates and status) for quicksilver-ai/quicksilver main. "We" is the Quicksilver maintainers. We checked the whole page against 562671dd on 2026-12-22, and the MLX-C gate section and the inference extensions check against f721f4ed on 2026-12-22. We checked reporting rule 7 against issue #1389 on 2026-12-23, and the SDPA window sentence against c5073288 on 2026-12-23. We checked the parity job name against 45e44b56, and the CI lane paragraph against #1516 (139d0e54), on 2026-12-24. We checked the `pr-fast-gate` and required-check sentences against merge batch 5 (fc2ebcc05) on 2026-12-24. Active ([scope](EPIC.md#scope)).

[Roadmap](EPIC.md) · [Execution design proposal](METAL-DESIGN.md) · [Design history](DESIGN.md) · [Migration history](METAL-MIGRATION-HISTORY.md)

## Outcome and evidence status

The outcome is to run the Qwen4 model ([Qwen4 port](QWEN4-PORT.md)) on stock, unpatched [mlx-serve](https://github.com/ddalcu/mlx-serve) with direct Metal execution, bounded memory and repeatable outputs. mlx-serve is the external MLX serving application that loads the Qwen4 plugin. The Metal backend owns execution safety, also when the caller does not use [Quickpack](QUICKPACK-DESIGN.md), the Quicksilver package manager. The correctness gate is GPU bit-exact parity against stock MLX in the `mlx` math order ([QWEN4-PORT.md](QWEN4-PORT.md#rechecking-the-native-path)). The default math order is not held to that gate.

[Issue 239](https://github.com/quicksilver-ai/quicksilver/issues/239) lists the GPU tests behind the earlier device claims of this epic (rows C32, C33, C35 and C45). Those tests can pass when the code is wrong. Commits [51b08a47](https://github.com/quicksilver-ai/quicksilver/commit/51b08a47), [17c0b9e9](https://github.com/quicksilver-ai/quicksilver/commit/17c0b9e9) and [71d85b26](https://github.com/quicksilver-ai/quicksilver/commit/71d85b26) (2026-12-17) withdrew those claims as gate evidence. Every gate on this page is a qualification target. A gate passes only when a CI run or a receipt in this repository shows it.

Today, GPU tests run in two CI lanes:

- The `macos-ci` job in [ci.yml](../.github/workflows/ci.yml) runs them. The same job also runs the macOS half of `zig build test` (`zig build test-macos`), the MLX parity checks, the macOS Quickpack checks and the package-graph checks. GitHub does not start this job. The maintainers' own Macs run its steps for every merge batch, and also the steps of [air-equiv.yml](../.github/workflows/air-equiv.yml) and the Mac row of [quicktok.yml](../.github/workflows/quicktok.yml). A merge batch is one pull request. The test runner reads the steps from the commit under test. While the repository variable `MAC_CI` is `on`, GitHub also starts these jobs on pushes and on the daily schedule, never on a pull request.
  - A pull request runs only Linux jobs. `pr-fast-gate` runs on every pull request that is not a draft, but its build steps (`zigcheck`, `package-deps-check`, `fsopen-test`) skip a pull request that changes only documentation that no other file reads. `portable-tests-linux` (`zig build test-portable`) and the other Linux build jobs run when the `ci-plan` job finds a changed path that needs builds. `portable-tests-linux` also waits for `pr-fast-gate` to pass.
  - A merge batch (a pull request from `batch/**` into `main`) runs the whole Linux set. Any other pull request runs less until somebody asks for its merge with the label `full-linux`. A draft runs no tests. A pull request in review runs the Quickpack and `fsopen` jobs only if the changed paths need them. It leaves out the TSan tests, the Quickpack project suites, the Quickpack release dry run, the MG-1 self-tests and the quicktok jobs. With the label, a pull request into `main` runs the whole set. Without it, GitHub refuses the merge into `main`: the check `fsopen Linux tests`, which branch protection requires, then has another name.
  - With the label, a pull request into a batch branch (`batch/**`) runs the TSan tests, the project suites and the MG-1 self-tests as far as the changed paths need them. There, a change to `packages/quickpack` or to a `qpk` or release script also runs the Quickpack release dry run; for other changes it waits for the batch. The check `Full Linux set` fails if a labelled pull request did not pass its set. Without the label, its name is `Full Linux set not run yet`.
  - A scheduled run on a commit that an earlier scheduled run passed skips the builds (`scripts/ci/ci-path-router.py`). A push to `main` runs all Linux jobs, unless the merged pull request already passed the whole set on the same tree. The planner compares the tree hashes and reads the jobs of that run; if anything is unclear, everything runs.
  - The commit status `quicksilver/mac-tests` reports the Mac tests. A maintainer's tool sets it to success on the tested commit, and only if every Mac step and every gate script passed on exactly that commit. A new commit on the pull request has no status until its own tests pass. The status proves only that somebody with write access to this repository set it.
  - Some steps have their own `if:` line, which says when they run.
- On pull requests, [gpu-nax-trigger.yml](../.github/workflows/gpu-nax-trigger.yml) queues the `quicksilver/gpu-nax` status check, which runs them on NAX hardware (the Neural Accelerator matrix units of Apple M5 GPUs). The trigger does not queue the NAX run when every changed path matches the exclude list in [gpu-nax-paths.txt](../scripts/ci/gpu-nax-paths.txt). It then marks the check as passed ("skipped: no GPU-relevant paths"). A pull request from a fork fails this check. Every push to `main` queues the `quicksilver/gpu-nax-main` check, with no path filter ([gpu-nax-trigger.py](../scripts/ci/gpu-nax-trigger.py)).

## Promotion gates

This page owns the promotion gates. The [migration history](METAL-MIGRATION-HISTORY.md) records the original plan that they come from. The plan's throughput targets are local receipts that are not in this repository, so they are not gates here.

| Promotion | Scope | Gates (all not met) |
|---|---|---|
| Draft | [Phase 2](METAL-MIGRATION-HISTORY.md#phase-2-direct-metal-dflash2-drafter): the DFlash2 drafter on direct Metal. DFlash2 is the speculative drafter model that proposes candidate tokens for Qwen4. | Candidate tokens match the MLX reference at B=1 and B=64. B is the number of concurrent client requests. M2 exit targets. |
| Trunk | [Phase 3](METAL-MIGRATION-HISTORY.md#phase-3-direct-metal-40-layer-trunk-decode): the 40-layer decode pass on direct Metal | Logits match and repeat bit for bit on the 257-token and 8,192-token prompt dumps. The greedy text SHA-256 matches the reference. M3 exit targets. |
| Prefill | [Phase 4](METAL-MIGRATION-HISTORY.md#phase-4-direct-metal-prefill-and-native-tensor-ownership): chunked prefill and native tensor ownership | A prefill sweep from 1K to 1M context matches logits and repeats bit for bit. Peak memory is not higher than the reference. M4 exit targets. |

## Qwen4 port and fallback scope

The [Metal backend policy](QWEN4-PORT.md#metal-backend-policy) owns the fallback rule. [METAL-API.md](METAL-API.md) owns the per-symbol scope. Read both before you add native coverage.

## MLX-C compatibility gate

MLX-C is the C API of MLX ([ml-explore/mlx-c](https://github.com/ml-explore/mlx-c)). The [macOS check](../scripts/check-mlx-abi.sh) builds a [C consumer](../scripts/mlx-abi-smoke.c) against [pinned upstream headers](https://github.com/ml-explore/mlx-c/tree/3a6834635226a4c3d72135ade8a5cbc8fd2cfd76/mlx/c). It prints the header, export, shared and missing name counts. These counts cover the whole API, not one model. The check fails when the exported `mlx_*` set differs from [exports.zig](../packages/quickmlx/src/exports.zig) plus the [local extensions](METAL-API.md#scope-actions). It also fails when [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) disagrees with the exports. Qualify Qwen4 separately against the plugin SDK wrapper (the plugin's `sdk_mlx_wrap.zig`).

The C consumer runs the checks in [values.h](../scripts/abi/values.h): managed array creation, shape, size, retention, data access and exactly-once destruction. The Metal kernel destructors have void C adapters, and the Zig plugin keeps the integer status. The SDPA (scaled dot-product attention) export `mlx_fast_scaled_dot_product_attention_window` accepts `window_size` ([mlx.zig](../packages/quickmlx/src/mlx.zig)). `mlx_fast_scaled_dot_product_attention` calls it with no window.

Every merge batch runs this check and [parity.py](../scripts/abi/parity.py) with the steps of the `macos-ci` job. `parity.py` compares the bytes of each `mlx_*` case with stock MLX, which [oracle.sh](../scripts/abi/oracle.sh) stages. The `mlx_*` ABI always runs the `mlx` math order ([math order selection](ARCHITECTURE.md#math-order-selection)). Its `mlx_abi` entry points compile in `mlx_stock` mode, which is `MTLMathModeSafe` with precise FP32 functions and contraction on ([precision rules](ARCHITECTURE.md#precision-rules)). So `parity.py` runs every case under each way it can set the process default order. It runs each case with the precompiled Metal kernels on and off, and every run must match stock MLX. [`scripts/abi/known-red/`](../scripts/abi/known-red/) ([PR 897](https://github.com/quicksilver-ai/quicksilver/pull/897)) is the known-red ledger. A ledger row may differ from stock MLX only with its recorded bytes. [`scripts/abi/parity-host-dependent.tsv`](../scripts/abi/parity-host-dependent.tsv) owns the host-dependent allowances for GPU tests. It has no `parity` rows since [#919](https://github.com/quicksilver-ai/quicksilver/issues/919), and `parity.py` refuses them. Its `gpu_test` rows hold bit-exact constants of one GPU family. On other GPUs these tests skip. In a merge batch, [`run-gpu-tests.py`](../scripts/ci/run-gpu-tests.py) allows skips only in the run with NAX hidden.

**Open:** verify complete argument and callback signatures, layouts, the BF16 (brain floating point, 16-bit) representation, stream semantics, failed GPU waits and end-to-end plugin parity. The window path also needs BF16 and long-context coverage. General-purpose MLX completeness is outside the native inference release gate.

## M1: Submission safety before asynchronous replay

**Status:** partly met. `DoubleBufferedScheduler` in [scheduler.zig](../packages/quicksilver-core/ext/scheduler.zig) enforces one unsubmitted recording per ordered timeline. The file header lists its invariants. A host test covers single recording, abort, overlap, poison and reset (`ext.scheduler` test in [tests.zig](../packages/quickllm/src/tests.zig)).

**Exit target (not met):** tests exercise simultaneous acquisition, reversed submission, abort and a stale ticket. They also exercise a double commit through a copied handle, GPU failure, timeout and unload while busy. Invalid transitions fail before Metal sees them. Waits are bounded. Resources stay retained until terminal status. Check the design against Apple's [commit contract](https://developer.apple.com/documentation/Metal/MTLCommandBuffer/commit%28%29), [events](https://developer.apple.com/documentation/metal/about-synchronization-events) and [unretained references](https://developer.apple.com/documentation/metal/mtlcommandqueue/makecommandbufferwithunretainedreferences%28%29).

## M2: Replay, kernels and ABI before draft promotion

**Status:** not met. CI compares the `mlx_*` exports with stock MLX. Replay validation and capture again after a mismatch are proposals in [METAL-DESIGN.md](METAL-DESIGN.md#replay-validity-and-ordering). No recapture path exists in [replay.zig](../packages/quicksilver-core/replay.zig).

Compare eager execution and replay across changing shapes, alias patterns, offsets, strides, pool generations and math orders. Test the Metal 3.2 and Metal 4.x feature paths separately. Include missing features, compilation failure and unsupported dtypes. Publish a pinned MLX coverage matrix for Zig and C callers with handle ownership and error semantics.

**Exit target (not met):** invalid patches are rejected before dispatch, or encoded eagerly and captured again. Repeated execution is bitwise stable. In the `mlx` math order, logits match the pinned reference. Compare logits separately from greedy token hashes. Native numerical tolerances need per-operation budgets and model KLD (Kullback-Leibler divergence) evidence. They cannot waive the promotion gates above.

## M3: State and serving before trunk promotion

**Status:** not met. No receipt in this repository covers these targets.

Run mixed prefill and decode with speculative acceptance from zero to full length, cancellation, prefix sharing, slow consumers and slot reassignment. Compare each request that survives with the same request run alone. Bound the queue depth. Document the scheduling policy and the maximum prefill delay under sustained decode.

**Exit target (not met):** no stale KV, recurrent state or tokens cross requests. Rejected draft branches restore the committed state. A saturated consumer cannot block unrelated clients. A soak with repeated model reloads stays within the configured byte and slot limits. Record live and peak allocations by owner, graph hits, recaptures, queue stalls and completion errors.

## M4: Native loading and long context before prefill promotion

**Status:** not met. No receipt in this repository covers these targets.

The native loader must validate shard boundaries, tensor extents, quantization metadata and precision maps before it publishes a model. Tests must verify BF16 preservation and packed expert identity. Tests must inject truncated files, memory exhaustion and pool growth during active work.

**Exit target (not met):** a failed load leaves the previously loaded model usable. The prefill promotion gate above passes. Record peak residency, cold start and warm throughput separately.

## Evidence for every performance decision

This section is the one list of reporting rules for Metal performance work. Other pages link here.

1. Run the targeted tests first. Require a green full suite immediately before timing.
2. Run timing on a dedicated Apple Silicon GPU host, not on a shared development laptop.
3. Pin and record the host, OS, toolchain and runtime commit.
4. Pin and record the model and tokenizer digests, quantization, precision and recipe.
5. Take speed numbers only from the maintainers' shared test harness: its standard cell for a decision, its sweep for other context lengths, its microbenchmark for single kernels. The harness sets the prompts, run order, warm-up, cooling, repetitions and reported numbers. Do not write another method or timing loop here. [`qsrv bench`](../packages/quickserve/README.md#commands) is the port of the standard cell for one model.
6. Label pending results as pending.
7. Know the GPU power-state and cache effects when you add a kernel to the microbenchmark or read its results. On M5 Ultra ([issue #1389](https://github.com/quicksilver-ai/quicksilver/issues/1389)):
    - A pause of 60 ms or longer drops the GPU to an idle state. In that state, an ALU probe (a compute-only probe with no memory traffic) ran 2.56× slower.
    - Never interleave synthetic ALU probes inside a timed bandwidth loop, as they can raise the GPU clock. Light memory streams over a wide grid, such as a BF16 GEMV (matrix-vector multiply), can stay at about 340 GB/s while heavier kernels reach about 1,030 GB/s.
    - Stay outside the system-level cache (SLC) cliff. The cliff starts between 64 and 96 MiB for a single read stream; issue #1389 also gives the curve for three buffers. Keep the bytes a test reads and writes at 64 MiB or less for an SLC test, and above 256 MiB for a main-memory (DRAM) test.
    - Before claiming a win in a synthetic loop, verify that the baseline reproduces the real model's measured speed and kernel shapes.

## Metal safety rules in the code today

These rules come from the [risk register](METAL-MIGRATION-HISTORY.md#4-risk-register) of the original plan. Each row gives what the code does now.

| Risk | What the code does |
|---|---|
| Small host buffers that are not page-aligned fail `newBufferWithBytesNoCopy` | A tensor binds inline through `setBytes` when it has no Metal buffer and holds inline bytes (`Tensor.inlineBytes`, [encoder.zig](../packages/quicksilver-core/encoder.zig)). `wrapReadOnlyInline` ([buffer.zig](../packages/quicksilver-core/buffer.zig)) and `Tensor.initInline` ([types.zig](../packages/quicksilver-core/types.zig)) store inline bytes for a read-only input of 1 to 4,096 bytes (`MAX_INLINE_BYTES`). `WrapCache` wraps every other host pointer, of any size, on the device's page boundaries (`Device.pageSize`, [device.zig](../packages/quicksilver-core/device.zig)). It refuses a span larger than the device's `maxBufferBytes` ([buffer.zig](../packages/quicksilver-core/buffer.zig)). |
| Metal has a limit of 31 buffer arguments | The encoder returns `Error.BufferSlotOverflow` when the slot index is 31 or more ([encoder.zig](../packages/quicksilver-core/encoder.zig)). |
| Autorelease objects pile up on long-running server threads | Every Zig call into the C shim goes through `objc_pool.Caller` ([objc_pool.zig](../packages/quickdevice/src/objc_pool.zig)). Its `.call` pushes and pops an autorelease pool. Its `.hot` skips the pool. It accepts only the names in the `hot_names` argument of `objc_pool.Caller(Raw, hot_names)`. For the Metal backend's caller `C`, that list is `HOT` in [metal.zig](../packages/quicksilver-core/backend/metal.zig). `zig build objc-pool-gpu-test` checks that those calls autorelease nothing, and `zig build gpu-test` depends on it ([build.zig](../build.zig)). The zigcheck rows `OBJC-POOL-*` keep raw C declarations in private containers, so that callers reach them only through `objc_pool.Caller`. They also block direct C calls through the translate-c modules `qs_metal_c` and `qd_observe_c`, which the build generates from C headers ([rows/objc_pool.zig](../tools/zigcheck/rows/objc_pool.zig)). Blocks that run on Metal or Grand Central Dispatch (GCD) threads drain their own `@autoreleasepool` ([qs_metal.m](../packages/quicksilver-core/c/qs_metal.m)). Hot shim functions skip inner `@autoreleasepool` blocks where verified zero-autorelease by `objc-pool-gpu-test`. |
| An unretained command buffer outlives its buffers | Command buffers are always retained for normal MLX `ActiveStream` submissions. A low-level caller opts in to unretained references only when it passes `unretained=1` to `qs_cmdbuf_begin` ([qs_metal.h](../packages/quicksilver-core/c/qs_metal.h)). When `ActiveStream` aborts an epoch (one numbered command-buffer submission), it commits a command buffer with no work. That buffer only signals the aborted epoch, after the previous epoch completes. This signal-only abort buffer is unretained (`commitSignalOnlyAbortLocked` in [mlx.zig](../packages/quickmlx/src/mlx.zig)). Hold tracking ([hold.zig](../packages/quicksilver-core/lifecycle/hold.zig)) then keeps the buffers alive. |
| Headless CI fails if Metal starts at load time | The shim calls `MTLCreateSystemDefaultDevice` only on first use ([qs_metal.m](../packages/quicksilver-core/c/qs_metal.m)). |
| A KV pool resize leaves cached buffer wraps stale | `WrapCache` keys entries by `(page_base, page_len)`. `invalidateRange` and `invalidatePtr` evict overlapping entries ([buffer.zig](../packages/quicksilver-core/buffer.zig)). |

## NAX kernel rules on Apple10

These rules apply to Metal 4 kernels that call `mpp::tensor_ops::matmul2d` on Apple10 GPUs, such as M5 Ultra. We took them from the A/B runs in [issue #488](https://github.com/quicksilver-ai/quicksilver/issues/488) on 2026-12-23.

- Do not pass one `device` tensor and one `threadgroup` tensor to `matmul2d::run()`. The compiler gives no warning. In a 17.6K-token DeepSeek-V4.1 prefill, the mixed form ran at 6,016 tok/s against 6,869 tok/s for the control. Both kernels used the same tile sizes and threadgroup memory, and their output was identical.
- When both operands can stay in device memory, pass two `device` tensors. Otherwise, load one operand into a register `cooperative_tensor`, prefetch it explicitly, and keep the other operand in threadgroup memory.
- Pad the row stride of a threadgroup tensor so that it is not a power of two: 16 extra bytes for int8 (80, not 64) and 8 extra elements for bf16 (72, not 64). A stride of 64 or 128 causes bank conflicts.
- Keep static threadgroup memory at or below about 16 KiB. Above that size, Apple10 runs only one threadgroup on each GPU core.

## Inference extensions

Every `inference-extension` row in [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) is a native export; `check-mlx-abi.sh` checks that column against the exports ([METAL-API.md](METAL-API.md#symbol-tables) explains the tables). Before you use an extension in a model, check the plugin SDK's routing for it. Check its memory budget, shapes, dtypes and output against the model's reference run.

### Verification gate

[METAL-API.md](METAL-API.md#symbol-tables) names the per-symbol tables and the CI check for each. When a check fails, report the failure to the owner of the affected operation. Keep the stock input and the compiler options with the report. Keep optimization work behind these checks.
