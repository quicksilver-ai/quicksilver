<!-- reference page; AUTO-GENERATED from packages/qsenv/src/qsenv.zig (`zig build update-env-docs`). Do not edit by hand. -->

# Quicksilver Environment Variables (qsenv-owned)

Reference page. This page lists each environment variable that `qsenv` owns, with its grammar, default and reader. `zig build update-env-docs` generates it from the table in `packages/qsenv/src/qsenv.zig`; do not edit it by hand.

An image is a shipped binary that reads its own subset of this table: `libquicksilver`, `qpk`, `qsrv`, `quickdevice`, or the Python binding (`bindings/python`).

Single-owner environment table (`packages/qsenv/src/qsenv.zig`). Each shipped image reads the readable variables it owns at most once into an immutable `qsenv.Config`. `libquicksilver` reads them on first configuration use, `qpk`, `qsrv`, and `quickdevice` at process start, and the `quickdevice` C ABI on first probe. The Python binding (`bindings/python`) and the Swift binding (`bindings/swift`) read `QPK_RUNTIME_LIB`, `QUICKSILVER_LIB`, `QUICKPACK_HOME`, and `HOME` from the process environment directly. `qpk run` writes the rows with direction `export` to child processes when they have a value. These rows are outputs, not settings.

## Grammar

- An unset variable or an empty string (`""`) gives the table default (`${X:-}` shell convention).
- **Boolean (`0` | `1`)**: exact `"0"` or `"1"` only (no whitespace trimming, no `"true"` / `"false"` / `"on"` / `"off"`).
- **Unsigned integer**: ASCII decimal digits only, within `[min, max]` (no trimming, no clamping, no overflow). Used by `QUICKSILVER_WARM_POOL_MB` and `QSRV_MEMORY_BUDGET_MB` (MiB, `0`..`4294967295`).
- **Enum**: exact lowercase token from the documented set.
- **Path / string / formula**: any non-empty string. `libquicksilver` also validates `QPK_SETTING_CUDA_RMS_THREADS` as a chip-independent RMS thread formula on the first configuration load.
- Malformed non-empty values fail closed. `libquicksilver` returns `Error.InvalidEnvValue` with a diagnostic naming the variable; `qpk`, `qsrv`, and `quickdevice` print the variable name and expected grammar, then exit with status 2. Path values that pass `qsenv` parsing can still fail at use (for example `ProjectOverlayNotCompleteProfile` or `InvalidEndpoint`).

## Runtime Variables

| Variable | Direction | Image(s) | Grammar | Default | Consumer | Description |
|---|---|---|---|---|---|---|
| `QUICKSILVER_MATH_ORDER` | read | `libquicksilver` | `fast_lossless` \| `mlx` | `fast_lossless` | `src/types.zig (defaultOrder)` | Default floating-point reduction order of the native API (`qs_*`, `llm.Step`). The `mlx_*` ABI ignores it and always runs the `mlx` math order. |
| `QUICKSILVER_WARM_POOL_MB` | read | `libquicksilver` | u32 MiB (`0`..=`4294967295`) | `64` | `src/mlx_compat/mlx.zig (Runtime.initInPlace, warmBufferPool)` | Warmbuffer pool pre-allocation budget in MiB at MLX runtime startup; `0` disables it. |
| `QUICKSILVER_BACKEND_PATH` | read+export | `libquicksilver`, `qpk` | colon-separated path list | unset | `src/backend/registry.zig (backendSearchPath) + qpk run` | Additional colon-separated directories scanned before `.quickpack/backends` for backend plugins (unset adds none). |
| `QPK_SETTING_CUDA_RMS_THREADS` | read | `libquicksilver` | `<limit>:<threads>,...,max:<threads>` (limits increase; threads `32`..=`256`, multiple of `32`) | `max:256` | `src/cuda/tuning.zig + src/ops.zig (rmsNorm)` | RTX 3090 CUDA RMSNorm thread-count formula (1 to 32 rules; other GPUs use 256), validated once on the first library configuration load. |
| `QS_TRACE_CUDA` | read | `libquicksilver` | `0` \| `1` | `0` | `src/ops.zig (rmsNorm CUDA trace)` | Log CUDA RMSNorm kernel width and thread selection once enabled. |
| `QUICKSILVER_UNRETAINED_CB` | read | `libquicksilver` | `0` \| `1` | `0` | `src/mlx_compat/mlx.zig (ActiveStream CBs)` | Use unretained Metal command buffers for Hold-tracked streams (temporary toggle tracked for removal in #464 P2). |
| `QUICKSILVER_STRICT_COW` | read | `libquicksilver` | `0` \| `1` | `0` | `src/config.zig (mlx_compat custom-kernel write guards)` | Fail closed with SharedBufferAlias when an explicit write_in_mask custom-kernel input is aliased by another live CPU owner. |
| `HOME` | read | `quickdevice`, `qpk`, `qsrv`, Python binding (`bindings/python`) | non-empty path | unset | `quickdevice (c_abi/CLI) + qpk/qsrv CLIs + bindings/python` | User home directory for `~/.quickdevice/device.yaml`, `~/.quickpack`, and `~/.agents/skills/quickpack`. The Python binding (`bindings/python`) also reads `HOME` directly for `~/.quickpack/current`. |
| `QUICKDEVICE_FILE` | read | `quickdevice`, `qsrv` | non-empty path | unset | `quickdevice (c_abi + CLI) + qsrv CLI` | Optional declared YAML device overlay file loaded by `quickdevice` after `./quickdevice.yaml`. |
| `QPK_DEVICE` | read+export | `qpk` | device id or YAML path (ends in `.yaml`/`.yml` or contains `/`) | unset | `packages/quickpack/src/main.zig + declaration.zig` | Default target device identifier or device profile YAML path for `qpk`. |
| `QUICKSILVER_ENDPOINT` | read+export | `libquicksilver`, `quickdevice`, `qpk`, `qsrv` | endpoint name | unset | `src/backend/backend.zig, packages/quickdevice/src/main.zig, packages/quickpack/src/declaration.zig, packages/quickserve/src/main.zig` | Default backend endpoint for `libquicksilver`, `quickdevice`, `qpk`, and `qsrv`. Accepted values: `metal`, `cuda`, `rdna4`, `hip`, `cpu`. Device profile endpoint names such as `metal4` are not accepted. `qpk` trims and lowercases the name; an unsafe name fails with `InvalidEndpoint`. |
| `QUICKPACK_HOME` | read+export | `qpk`, Python binding (`bindings/python`) | non-empty path | unset | `packages/quickpack/src/main.zig (runtime store) + declaration.zig + bindings/python` | Override the `qpk` home directory (toolchains, active runtime, and build permits); unset or empty resolves to `$HOME/.quickpack`. Read by both `qpk` and the Python binding (`bindings/python`). |
| `HF_TOKEN` | read | `qpk` | non-empty token | unset | `packages/quickpack/src/main.zig (HF curl stdin)` | Hugging Face bearer token passed to curl strictly via `-K -` stdin (never argv or child env). |
| `PATH` | read | `qpk` | colon-separated path list | `/usr/bin:/bin` | `packages/quickpack/src/tools.zig + approval.zig` | Host executable search path for `qpk` child tools and build-permit digesting. |
| `QUICKSILVER_LIB` | read | `qpk`, Python binding (`bindings/python`) | non-empty path | unset | `packages/quickpack/src/runtime.zig + bindings/python` | Explicit path to `libquicksilver.{dylib,so}` or `quicksilver.dll` (explicit user override for `qpk runtime.resolve` and the Python binding; below `QPK_RUNTIME_LIB` there). |
| `QPK_DEVICE_ID` | export | `qpk` | resolved device id | not set | `child processes of qpk run` | Resolved canonical target device identifier exported to child processes by `qpk run`. |
| `QPK_ENDPOINT` | export | `qpk` | resolved endpoint name | not set | `child processes of qpk run` | Active backend endpoint exported to child processes by `qpk run`. |
| `QUICKPACK_ROOT` | export | `qpk` | project `.quickpack` directory path | not set | `child processes of qpk run` | Project `.quickpack` store directory exported to child processes by `qpk run`. |
| `QPK_RUNTIME_LIB` | export | `qpk`, Python binding (`bindings/python`) | resolved libquicksilver path | not set | `child processes of qpk run + bindings/python` | Resolved `libquicksilver.{dylib,so}` or `quicksilver.dll` path exported to child processes by `qpk run` (highest priority in `bindings/python`; reserved: no env or adapter override). |
| `QPK_OUTPUT_KEYS` | export | `qpk` | colon-separated env key list | not set | `child processes of qpk run` | Colon-separated list of non-target runner output keys scrubbed on nested `qpk run` invocations. Commas are also accepted on read. |
| `QSRV_RECIPE` | read | `qsrv` | recipe name | unset | `packages/quickserve/src/main.zig` | Forced recipe name for `qsrv` (same semantics as `--recipe`; CLI flag takes precedence). |
| `QPK_TARGET_OS` | read+export | `qpk` | target OS (`linux`, `macos`, `windows`) | unset | `packages/quickpack/src/target_context.zig + declaration.zig` | Target OS carried in the child environment by `qpk run` for a declared device so nested `qpk` calls keep the same target without re-prompting. |
| `QPK_TARGET_ARCH` | read+export | `qpk` | target CPU architecture (`x86_64`, `arm64`) | unset | `packages/quickpack/src/target_context.zig + declaration.zig` | Target CPU architecture carried in the child environment by `qpk run` for a declared device so nested `qpk` calls keep the same target without re-prompting. |
| `QSRV_MEMORY_BUDGET_MB` | read | `qsrv` | u32 MiB (`0`..=`4294967295`) | `0` | `packages/quickserve/src/main.zig` | Memory budget in MiB for `qsrv` (precedence: `--memory-budget-mb` > `QSRV_MEMORY_BUDGET_MB` > `serve.memory_budget_mb` > device `alloc_ceiling`; `0` = unset; narrow-only against device `alloc_ceiling`). |
| `MLX_ENABLE_TF32` | read | `libquicksilver` | `0` \| `1` | `1` | `src/mlx_compat/mlx.zig (effectiveEnableTf32)` | Allow TF32 (NAX) execution for float32 ops in the `mlx_*` ABI (`1` = enabled, `0` = full IEEE-754 float32). Runtime `qs_mlx_set_enable_tf32` overrides take precedence. |
| `MLX_DISABLE_COMPILE` | read | `libquicksilver` | `0` \| `1` | `0` | `src/mlx_compat/mlx.zig (mlxCompileEnabled)` | Disable `mlx_compile` graph capture and fusion in the `mlx_*` ABI (`1` = disabled, `0` = enabled). Runtime `mlx_enable_compile` / `mlx_disable_compile` calls take precedence. |
| `QS_NO_PREWARM` | read | `libquicksilver` | `0` \| `1` | `0` | `src/mlx_compat/prewarm.zig (background Metal library and hot-PSO pre-warm)` | Disable background pre-warming of precompiled Metal libraries and hot LLM pipelines on first MLX GPU runtime init (`1` = disabled, `0` = enabled). |
| `QUICKSILVER_COMPILE_WAIT` | read | `libquicksilver` | `0` \| `1` | `0` | `src/mlx_compat/compile_kernel.zig (whenMissing)` | What the first call of an `mlx_compile` function does while a kernel for its fused operations is not built: `0` = run them one by one and build it in the background, `1` = wait for it, as MLX does. |
