# QuickMetal

QuickMetal is the Apple Metal backend of Quicksilver. The same Metal code ships in two forms:

- `libquicksilver` contains it as the built-in Metal backend.
- `libquickmetal.dylib` contains it as a backend plugin. `packages/backends/quickmetal/src/plugin.zig` exports `qs_backend_plugin_init_v3`, which copies the built-in Metal vtable into the host-owned `QsBackendVTable` buffer.

When the runtime finds `libquickmetal.dylib` in a directory that it scans, it uses the plugin instead of the built-in backend. [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md#backend-plugins) describes the C ABI, how the runtime finds and checks plugins, and when the runtime uses a plugin instead of the built-in backend.

The [backend plugin overview](../README.md) lists every in-tree backend package and shows the install, load and run flow in a [diagram](../../../docs/diagrams/backend-plugins.svg).

## Build from a checkout

Run this from the repository root on macOS:

```sh
zig build quickmetal -Doptimize=ReleaseFast
```

The build writes `zig-out/lib/libquickmetal.dylib`. On macOS the build precompiles the Metal kernels and embeds them in the library. This step needs the pinned Metal toolchain, which ARCHITECTURE.md describes. Pass `-Dprecompile-metal=false` to skip it. [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md#metal-kernels-are-build-outputs) describes the precompile step.

To use the plugin, put it in a directory that the runtime scans. The runtime scans `QUICKSILVER_BACKEND_PATH` first, then `.quickpack/backends/` in the working directory. For example:

```sh
QUICKSILVER_BACKEND_PATH="$PWD/zig-out/lib" <your program>
```

## Install with qpk

`qpk add backend:metal` adds this package from `quicksilver-ai/quicksilver` without running its build. Use Apple Silicon, Zig 0.17.1, and the pinned Metal toolchain. Start in an empty directory with `qpk` on `PATH`. On an interactive terminal, `qpk install` prompts once `[y/N]` per version, saves a user-global permit, and runs the build directly (pass `--no-build` to skip builds; in headless CI, pre-approve with `qpk approve quickmetal --endpoint metal`):

```sh
qpk init consumer
qpk add backend:metal
qpk resolve quickmetal --endpoint metal
# Interactive terminal: prompts once [y/N], saves a user-global permit, and builds.
# Headless CI (non-TTY): run `qpk approve quickmetal --endpoint metal` first.
qpk install --endpoint metal
qpk verify
qpk install --endpoint metal --offline
```

### Which revision qpk installs

Without `@<rev>`, `backend:metal` uses the revision of the checkout that `qpk` itself was built from. Nobody maintains this revision by hand. The `qpk` build sets it as follows:

1. If you pass `-Dhost-rev=<rev>` to the `qpk` build, it uses that revision. The root `build.zig` forwards this option to `packages/quickpack`.
2. Otherwise it runs `git rev-parse HEAD` in `packages/quickpack`. It uses the result only when the checkout is this repository, which it checks by the `packages/quickpack/` prefix and the presence of `packages/backends/quickmetal/quickpack.yaml`. The result must be a full 40- or 64-character hexadecimal commit hash.
3. In all other cases, for example a build from a source archive without git metadata, it uses `main`.

`qpk add` writes the selected revision into `quickpack.yaml` and the commit into `quickpack.lock`. `backend:metal@<rev>` selects another revision. That revision must have the same file layout and license files.

`backend:cuda` is different. Without `@<rev>` it uses `main`.

### What qpk stages and builds

qpk does not fetch the whole repository. It stages only the files that the build needs. The single owner for that list is `scripts/qpk-paths.tsv` (`metal_files` rows), generated from the configured build graph and `build.zig.zon` closures by `zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast` (`scripts/build_graph_audit.zig`) and embedded into `packages/quickpack/src/manifest.zig` as `metal_backend_files`.

The build command is `zig build quickmetal -Doptimize=ReleaseFast` with the compiler cache in `$TMPDIR`. It uses the default precompile setting, so on macOS it precompiles the Metal kernels and needs the pinned Metal toolchain.

qpk builds the library at `.quickpack/backends/quickmetal/zig-out/lib/libquickmetal.dylib` and copies it to `.quickpack/backends/libquickmetal.dylib`, where the runtime finds it. `qpk verify`, offline replay and rollback check that copy against the locked package. `qpk remove quickmetal` deletes it. Run your program from the directory where you ran `qpk install`, or point `QUICKSILVER_BACKEND_PATH` at `.quickpack/backends`. `qpk run` sets that variable for you.

Do not install `github:quicksilver-ai/quicksilver//packages/backends/quickmetal`. That subdirectory alone does not contain the root build that compiles the plugin.

## Tests

| Command | GPU | What it checks |
| --- | --- | --- |
| `zig build metal-plugin-gpu-test` | Yes | Builds `libquickmetal.dylib`, loads it through `QUICKSILVER_BACKEND_PATH`, and runs residency, `SlabPool`, concurrent encoders, batch replay and error reporting through the plugin vtable. |
| `zig build metal-plugin-abi-guard` | No | Builds `zig-out/bin/metal-plugin-abi-guard`. Run it as `metal-plugin-abi-guard <plugin-path>`. The tool loads a built plugin into the current host with no GPU calls. `--expect-abi-mismatch` passes only when the host refuses the plugin with `PluginAbiMismatch`. |
| `scripts/ci/run-test scripts/test-qpk-metal.sh` | No | Needs a built `qpk`. Checks that `backend:metal` resolves to the checkout `HEAD`, installs and builds the plugin offline, loads it with the ABI guard, checks that a legacy ABI-2 plugin is refused without calling its init symbol, and removes it. Without the pinned Metal toolchain it skips the build, except in the macOS CI job. |
