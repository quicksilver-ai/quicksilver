# MLX-C ABI compatibility

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against fe8e1422 on 2026-12-22. Epic: [issue #112](https://github.com/quicksilver-ai/quicksilver/issues/112).

This track lets an existing engine relink against Quicksilver without changes to its model code. The engine links through the pinned MLX-C application binary interface (ABI), the C interface of Apple's MLX library. The declared shared set is the `mlx_*` symbols that Quicksilver exports. `libquicksilver` exports this set only when you build it with `-Dexport-mlx-abi=true`. [Exported Symbols](ARCHITECTURE.md#exported-symbols) owns the flag's default and the files that list the set. `docs/MLX-COVERAGE.tsv` records the export status and tests of each upstream symbol. The macOS check `scripts/check-mlx-abi.sh` and the stock MLX comparison `scripts/abi/parity.py` run in CI, and the [MLX-C compatibility gate](METAL-EPIC.md#mlx-c-compatibility-gate) owns their details. The planned work adds CUDA as a second target, a per-platform inventory and device recipes.

On Metal, only operations that are not LLM operations may fall back to upstream MLX, and no automatic fallback is implemented ([fallback scope](METAL-EPIC.md#qwen4-port-and-fallback-scope)). Other backends have no fallback to MLX. This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary).

## Acceptance criteria

None of the four criteria is met on main. Parts of each are in place.

- [ ] Inventory a client's imports against the pinned headers. Track exports, layouts and the calls that actually execute as separate lists for each platform. Report missing symbols before launch. Today `scripts/abi/check-model.py` reports the `mlx_*` imports of a binary that the library does not export. Exports and executed calls are tracked for Metal only, and no check compares struct layouts.
- [ ] Verify ownership, lazy evaluation, streams, device selection, error codes and readback against stock MLX. Route shared operations through the native interface. Today `scripts/abi/parity.c` runs on stock MLX and on Quicksilver on Metal.
  - It compares streams, device selection and readback between the two.
  - On each, it asserts ownership and exercises lazy evaluation. No check asserts that evaluation was deferred.
  - It compares return codes only for a few cases, such as microscaling floating-point (MXFP) refusals and safetensors saves. [Issue #562](https://github.com/quicksilver-ai/quicksilver/issues/562) tracks the general error-code rows as its checklist item for the closed [issue #546](https://github.com/quicksilver-ai/quicksilver/issues/546).
- [ ] Run one unchanged MLX-C client through Metal and CUDA. Check root-mean-square normalization (RMSNorm), a projection and a complete decode with the same fixtures, and report unsupported paths. Today an RMSNorm client exists for CUDA (`scripts/abi/cuda-rms.c`, `src/cuda_mlx_test.zig`), but no build step or workflow runs it, and no projection or decode client exists. The CUDA backend cannot submit commands yet ([CUDA execution backend](CUDA-BACKEND-EPIC.md)).
- [ ] Keep at least 95% stock-comparison coverage of the declared shared set. Keep full coverage of the calls that a required engine makes. Today that engine is the Qwen4 plugin: the rows of `docs/MLX-COVERAGE.tsv` whose `used_by_qwen4_hint8` column names a caller (not `-`). These are the `protect-qwen` rows and two `extension` rows. Never report coverage of the shared set as coverage of the upstream ABI. Today `scripts/abi/parity.py` enforces the 95% floor for the shared set on macOS. It also requires every export to run on both providers, except the names in its `UNCALLABLE` list.
