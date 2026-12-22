# Vendoring external source trees

**Status:** adapter guide for quicksilver-ai/quicksilver main, checked against d69de523 on 2026-12-21. "We" is the Quicksilver maintainers. We changed the title and the first paragraph to the vendored package term on 2026-12-22.

An adapter lets `qpk` install a repository that has no `quickpack.yaml`. The installed package is a [vendored package](QUICKPACK-DESIGN.md#terms). [Q4 acceptance](QUICKPACK-EPIC.md#q4--prove-adapters-on-external-projects) covers source installation and the separate hardware qualification.

## Choose an overlay

An overlay is a small YAML file that tells `qpk` how to treat such a repository: its adapter kind, language and include path. Put the overlay under the consumer's `adapters/` directory. Set the dependency's `adapter` field to the overlay's relative path. Run previews from the consumer directory without `--write`, so the upstream tree stays unchanged.

```sh
qpk adapt upstream --name mlx_serve_primitives --overlay adapters/mlx-serve-primitives.yaml > preview.yaml
```

Without an explicit kind, `qpk` infers one from marker files in the repository, such as `Cargo.toml`, `CMakeLists.txt`, `build.zig.zon` or a `Makefile`. This is marker inference (`packages/quickpack/src/adapter.zig`).

- The [Metal primitives overlay](../adapters/mlx-serve-primitives.yaml) keeps the repository root for attribution and exposes `src` as source metadata. Use this pattern for header trees, loose Zig files or other projects without a package manifest.
- Its kind, `raw_asset`, installs the files as source only. An explicit `raw_asset` turns off marker inference, so `qpk` infers no commands or libraries, even when a developer `Makefile` exists. Explicit entrypoints or consumer build overrides can still request execution.
- A generic overlay, or an overlay with no kind, keeps marker inference.
- A serving recipe (`recipes/<backend>/*.yaml`) belongs to the `quickdevice` and `qsrv` selection flow. `qpk` rejects a recipe passed as an adapter with `InvalidAdapter`.

## Reproduce the source checks

Use Bash, `shasum` and a prebuilt `qpk` on `PATH`, or set `QPK` to its absolute path. The default harness generates MIT fixtures, including a project with no build manifest. It runs two installs in each of two clean workspaces. It compares previews, installed manifests, lockfiles, notices and file hashes across them. It also checks replacement patch hashes, changed patch rejection and unchanged sources.

```sh
QPK_KEEP_EVIDENCE=1 scripts/ci/run-test scripts/test-adapters.sh
```

## Verified commit metadata

The [pinned consumer manifest](../adapters/pinned-example.yaml) uses these GitHub commit and tree records.

| Target | Commit | Source directory |
|---|---|---|
| Metal | [ddalcu/mlx-serve f988e354617dee7682d27f78a4eb4d4155428f89](https://github.com/ddalcu/mlx-serve/commit/f988e354617dee7682d27f78a4eb4d4155428f89) | [src](https://github.com/ddalcu/mlx-serve/tree/f988e354617dee7682d27f78a4eb4d4155428f89/src) |

Checkout mode works on an approved local repository that contains this commit. It exports the committed files with `git archive`, without working tree edits or submodule contents. It uses local path dependencies and records `revision.txt` apart from the path lock. Synthetic patches apply only to synthetic fixtures.

```sh
export QPK_KEEP_EVIDENCE=1
scripts/ci/run-test scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"
scripts/ci/run-test scripts/test-adapters.sh --pin > external-example.yaml
```

Pass one full lowercase mlx-serve commit SHA to `--pin` to override the example. The harness checks its syntax only.

[docs/evidence/README.md](evidence/README.md) says what CI checks with this harness. The adapter installs in the two clean workspaces request `--no-build`. Keep the printed evidence directories. Record the hardware, toolchain, compiled library hashes, exported symbols and execution results separately before you claim runtime support.

## Source selection and replay

For Git, GitHub and local path sources, `files` is a list of literal paths relative to the repository root. Directories keep their internal layout. Do not combine this list with `subdir`. `qpk` rejects missing paths, overlaps, traversal and symlinked roots. It keeps the root license and notice files and scans the whole installed selection. The adapter's include path only describes the consumer include root.

A historical manual run on an Apple M5 Ultra host installed the Metal revision in two clean workspaces with two installs each. Each replay compared the synthesized manifest, lock, notices and complete inventory. A direct GitHub installation also passed verification and offline replay. This run is not CI gate evidence, and no receipt of it is committed. To reproduce the inventory, run `--checkout metal` with `QPK_KEEP_EVIDENCE=1`. It writes `inventory.txt`, one line per installed file with its SHA-256, into each snapshot directory.

These inventory checks cover source packages. Hardware checks run separately.

## Execute an installed Metal primitive

This manual check runs the pinned SwiGLU body on a Metal GPU. It needs an Apple Silicon host with the macOS 15 SDK or newer, and a local Git repository that contains the pinned mlx-serve revision. [docs/evidence/README.md](evidence/README.md#separate-manual-metal-gpu-run) gives the command. CI does not run it.

The harness verifies the reinstalled package. It checks the SHA-256 of the installed SwiGLU body, then compiles the body into a minimal Metal kernel (`scripts/qpk-metal-probe.m`). The CPU reference uses the same half-precision sigmoid table and rounds after each multiplication. The probe checks every output and the 13 guard elements past the end of the grid. It writes `metal two/metal-result.txt` in the evidence directory, next to the manifest, lock, notices and inventories.

A historical manual run at the pinned revision, on an Apple M5 Ultra host, matched all 2,035 results bit for bit. The probe prints an `order-sensitive` count: the number of reference results that change when the two multiplications are reassociated. This run is not CI gate evidence, and no receipt of it is committed. It checks one primitive and its operation order. It does not validate the whole model or the upstream runtime.

## Pin a kernel from another repository

Declare the alternate repository in `quickpack.yaml` under `kernels:` with one selector:

- `tag` for an exact Git tag.
- `rev` for any Git revision string. `qpk lock` records the full 40- or 64-character commit SHA that it resolves to.
- `version` for a SemVer range.

```yaml
kernels:
  attention:
    source: github
    repo: example/alternative-kernels
    tag: v1.0.0
    files: [src/attention]
```

Run `qpk install --endpoint metal`, then inspect the recorded commit and SHA-256 in `quickpack.lock`. If the dependency declares entrypoints, run `qpk resolve attention --endpoint metal`. For `--offline` or `--frozen` replay, repeat the same `--endpoint`. If you installed with `--device`, repeat it too, because the device profile selects the lock section. Serving recipes under `recipes/<backend>/*.yaml` belong to `qsrv` and never override package dependencies.

## QuickMetal installation

`qpk add backend:metal` installs the Metal backend plugin `libquickmetal.dylib`. The [QuickMetal README](../packages/backends/quickmetal/README.md) gives the commands, how `qpk` selects the revision, which files it stages, and the tests.

## Terms

| Term | Meaning |
| --- | --- |
| Adapter | The `qpk` layer that installs a repository without a `quickpack.yaml` (`packages/quickpack/src/adapter.zig`). |
| Overlay | A YAML file under `adapters/` that sets an adapter's kind, language and include path. |
| `raw_asset` | An adapter kind that installs files as source only, with no inferred commands or libraries. |
| Marker inference | Choosing an adapter kind from marker files such as `Cargo.toml` or `CMakeLists.txt`. |
| Serving recipe | A YAML file under `recipes/<backend>/` that `quickdevice` selects and `qsrv` applies. |
