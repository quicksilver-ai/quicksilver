<!-- AUTO-GENERATED from packages/qsenv/src/qsenv.zig (`zig build update-env-docs`). Do not edit by hand. -->

# Quicksilver Environment Variables

Single-owner environment table (`packages/qsenv/src/qsenv.zig`). Every readable variable below is read once per OS image into an immutable `qsenv.Config`; exported variables are written to child processes by `qpk run`.

## Grammar

- **Unset or empty (`""`)**: uses the table default (`${X:-}` shell convention).
- **Boolean (`0` | `1`)**: exact `"0"` or `"1"` only (no whitespace trimming, no `"true"` / `"false"` / `"on"` / `"off"`).
- **Unsigned integer (`u32` MiB)**: ASCII decimal digits only within the documented `[min, max]` bounds (no trimming, no clamping, no overflow).
- **Enum**: exact lowercase token from the documented set.
- **Path / string / formula**: any non-empty string (`QPK_SETTING_CUDA_RMS_THREADS` is additionally validated as a chip-independent RMS thread formula at library init).
- **Malformed non-empty values**: fail closed with `Error.InvalidEnvValue` naming the offending variable (never silently fall back to defaults).

## Runtime Variables

| Variable | Direction | Image(s) | Grammar | Default | Consumer | Description |
|---|---|---|---|---|---|---|
| `QUICKSILVER_MATH_ORDER` | read | `libquicksilver` | `fast_lossless` \| `mlx` | `fast_lossless` | `src/config.zig (types.getMathOrder)` | Default floating-point reduction order policy for deterministic kernels. |
| `QUICKSILVER_WARM_POOL_MB` | read | `libquicksilver` | u32 MiB (`0`..=`4294967295`) | `64` | `src/config.zig (Device.env.warm_pool_bytes)` | Startup warmbuffer pool pre-allocation budget in MiB (`0` disables prewarm). |
| `QUICKSILVER_BACKEND_PATH` | read+export | `libquicksilver`, `qpk` | colon-separated path list | unset | `src/config.zig (backend.registry discovery) + qpk run` | Additional colon-separated directories scanned before `.quickpack/backends` for backend plugins (unset adds none). |
| `QPK_SETTING_CUDA_RMS_THREADS` | read | `libquicksilver` | `<limit>:<threads>,...,max:<threads>` (`32`..=`256`, multiple of `32`) | `max:256` | `src/config.zig (cuda/tuning.zig + ops.rmsNorm)` | RTX 3090 CUDA RMSNorm thread-count formula validated once at library init. |
| `QS_TRACE_CUDA` | read | `libquicksilver` | `0` \| `1` | `0` | `src/config.zig (ops.rmsNorm CUDA trace)` | Log CUDA RMSNorm kernel width and thread selection once enabled. |
| `QS_EAGER_V2` | read | `libquicksilver` | `0` \| `1` | `0` | `src/config.zig (Encoder + Metal hot path)` | Enable eager runtime v2 hot-path optimizations (temporary rollout toggle tracked for removal in #464). |
| `QUICKSILVER_UNRETAINED_CB` | read | `libquicksilver` | `0` \| `1` | `1` | `src/config.zig (mlx_compat ActiveStream CBs)` | Use unretained Metal command buffers for Hold-tracked streams (temporary toggle tracked for removal in #464 P2). |
| `HOME` | read | `quickdevice`, `qpk` | non-empty path | unset | `quickdevice (c_abi/CLI) + qpk CLI` | User home directory for `~/.quickdevice/device.yaml`, `~/.quickpack`, and `~/.agents/skills/quickpack`. |
| `QUICKDEVICE_FILE` | read | `quickdevice` | non-empty path | unset | `quickdevice (c_abi + CLI)` | Optional declared YAML device overlay file loaded by `quickdevice` after `./quickdevice.yaml`. |
| `QPK_DEVICE` | read+export | `qpk` | device id or YAML path | unset | `packages/quickpack/src/main.zig + declaration.zig` | Default target device identifier or device profile YAML path for `qpk`. |
| `QPK_DEVICE_FILE` | read+export | `qpk` | non-empty path | unset | `packages/quickpack/src/main.zig + declaration.zig` | Explicit device profile YAML file path for `qpk` target resolution. |
| `QPK_RECIPES` | read+export | `qpk` | colon/comma-separated paths | unset | `packages/quickpack/src/main.zig + declaration.zig` | Default recipe YAML file paths applied by `qpk`. |
| `QUICKSILVER_ENDPOINT` | read+export | `libquicksilver`, `quickdevice`, `qpk` | endpoint name | unset | `src/backend/backend.zig, packages/quickdevice/src/main.zig, packages/quickpack/src/declaration.zig` | Default backend endpoint (`metal`, `cuda`, `rdna4`, `hip`, `cpu`) for the runtime, `quickdevice`, and `qpk`. |
| `QUICKPACK_HOME` | read+export | `qpk` | non-empty path | unset | `packages/quickpack/src/main.zig (runtime store) + declaration.zig` | Override root directory for managed Quicksilver runtimes (unset resolves to `$HOME/.quickpack`). |
| `HF_TOKEN` | read | `qpk` | non-empty token | unset | `packages/quickpack/src/main.zig (HF curl stdin)` | Hugging Face bearer token passed to curl strictly via `-K -` stdin (never argv or child env). |
| `PATH` | read | `qpk` | colon-separated path list | `/usr/bin:/bin` | `packages/quickpack/src/main.zig (tools + approval)` | Host executable search path for `qpk` child tools and build-permit digesting. |
| `QUICKSILVER_LIB` | read | `bindings/python` | non-empty path | unset | `bindings/python (host binding loader)` | Explicit path to `libquicksilver.{dylib,so}` loaded by the Python ctypes binding. |
| `QPK_DEVICE_ID` | export | `qpk` | resolved device id | — | `child processes of qpk run` | Resolved canonical target device identifier exported to child processes by `qpk run`. |
| `QPK_ENDPOINT` | export | `qpk` | resolved endpoint name | — | `child processes of qpk run` | Active backend endpoint exported to child processes by `qpk run`. |
| `QUICKPACK_ROOT` | export | `qpk` | project `.quickpack` directory path | — | `child processes of qpk run` | Project `.quickpack` store directory exported to child processes by `qpk run`. |
| `QUICKSILVER_HOME` | export | `qpk` | managed toolchain directory path | — | `child processes of qpk run` | Active managed Quicksilver toolchain directory exported to child processes by `qpk run`. |
| `QPK_OUTPUT_KEYS` | export | `qpk` | comma-separated env key list | — | `child processes of qpk run` | Comma-separated list of non-target runner output keys scrubbed on nested `qpk run` invocations. |
