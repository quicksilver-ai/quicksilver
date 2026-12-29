# Vendoring external source trees

**Status:** adapter guide for quicksilver-ai/quicksilver main, checked against bd13b663 on 2026-12-22. "We" is the Quicksilver maintainers. We checked the serving-recipe sentence and the pin-a-kernel steps against deab2552 on 2026-12-23. We checked the overlay kind sentence against bfe67641 on 2026-12-23, and the Hugging Face `files` map against merge batch 5 (fc2ebcc05) on 2026-12-24.

An adapter lets `qpk` install a repository that has no `quickpack.yaml`. The installed package is a [vendored package](QUICKPACK-DESIGN.md#terms). [Q4 acceptance](QUICKPACK-EPIC.md#q4--prove-adapters-on-external-projects) covers source installation and the separate hardware qualification.

## Choose an overlay

An overlay is a small YAML file that tells `qpk` how to treat such a repository: its adapter kind, language and include path. By convention, put the overlay under the consumer's `adapters/` directory. Set the dependency's `adapter` field to the overlay's relative path. Run previews from the consumer directory without `--write`, so the upstream tree stays unchanged. With `--write`, `qpk` creates `quickpack.yaml` there, but never replaces one.

```sh
qpk adapt upstream --name mlx_serve_primitives --overlay adapters/mlx-serve-primitives.yaml > preview.yaml
```

Without an explicit kind, `qpk` infers one from marker files in the repository, such as `Cargo.toml`, `CMakeLists.txt`, `build.zig.zon` or a `Makefile`. This is marker inference (`packages/quickpack/src/adapter.zig`).

- The [Metal primitives overlay](../adapters/mlx-serve-primitives.yaml) keeps the root license and notice files and exposes `src` as source metadata. Use this pattern for header trees, loose Zig files or other projects without a package manifest.
- Its kind, `raw_asset`, installs the files as source only. An explicit `raw_asset` turns off marker inference, so `qpk` infers no commands or libraries, even when a developer `Makefile` exists. Explicit entrypoints or consumer build overrides can still request execution.
- A generic overlay, or an overlay with no kind, keeps marker inference for the language, build command and library path. An overlay with no kind records the adapter kind `overlay` in the lock, not the inferred kind (`adapter.zig`).
- A [serving recipe](#terms) is not an overlay. `qpk` rejects a recipe passed as an adapter with `InvalidAdapter`.

## Reproduce the source checks

Use Bash, `shasum`, `python3`, `git` and a prebuilt `qpk` on `PATH`, or set `QPK` to its absolute path. The default harness generates MIT fixtures, including a project with no build manifest. It runs two installs in each of two clean workspaces. It compares previews, installed manifests, lockfiles, notices and file hashes across them. It also checks replacement patch hashes, changed patch rejection and unchanged sources.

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

For Git, GitHub and local path sources, `files` is a list of literal paths relative to the repository root. Directories keep their internal layout. Do not combine this list with `subdir`. `qpk` rejects missing paths, overlaps, traversal and symlinked roots. It keeps the root license and notice files and scans the whole installed selection. `qpk` records the adapter's `include` path as metadata. It does not use it to select files or to set an include path for consumers.

For a Hugging Face source, `files` can also be a map from each destination path to its SHA-256. A map value can instead give `source` (`hf://org/repo@<40-hex commit>`), `sha256` and `path`, to take that file from another pinned repository. `qpk` downloads only the listed files and checks each digest. Before it downloads anything, each listed file from the main repository must exist at the pinned commit. When the file is stored in Git LFS, its LFS object id must equal its pin. Paths must not overlap or contain wildcards (`PinnedFile` in [manifest.zig](../packages/quickpack/src/manifest.zig), [fetcher.zig](../packages/quickpack/src/fetcher.zig)).

A historical manual run on an Apple M5 Ultra host installed the Metal revision in two clean workspaces with two installs each. Each replay compared the synthesized manifest, lock, notices and complete inventory. A direct GitHub installation also passed verification and offline replay. This run is not CI gate evidence, and no receipt of it is committed.

To reproduce the inventory, run `--checkout metal` with `QPK_KEEP_EVIDENCE=1`. It writes `inventory.txt` into each snapshot directory: one line per installed file with its SHA-256, or its link target for a symlink.

These inventory checks cover source packages. Hardware checks run separately.

## Execute an installed Metal primitive

This manual check runs the pinned SwiGLU body (a gated activation function) on a Metal GPU. It needs an Apple Silicon host with the macOS 15 software development kit (SDK) or newer, and a local Git repository that contains the pinned mlx-serve revision. [docs/evidence/README.md](evidence/README.md#separate-manual-metal-gpu-run) gives the command. CI does not run it.

The harness verifies the reinstalled package. It checks the SHA-256 of the installed SwiGLU body, then compiles the probe (`scripts/qpk-metal-probe.m`). The probe compiles the body into a minimal Metal kernel at run time. The CPU reference uses the same half-precision sigmoid table and rounds after each multiplication. The probe checks every output and the 13 guard elements past the end of the grid. It writes `metal two/metal-result.txt` in the evidence directory, one level above the `first/` and `repeat/` snapshot directories.

A historical manual run at the pinned revision, on an Apple M5 Ultra host, matched all 2,035 results bit for bit. The probe prints an `order-sensitive` count: the number of reference results that change when the two multiplications are reassociated. As with the inventory run above, this run is not CI gate evidence, and no receipt of it is committed. It checks one primitive and its operation order. It does not validate the whole model or the upstream runtime.

## Pin a kernel from another repository

Declare the alternate repository in `quickpack.yaml` under `kernels:` with one selector:

- `tag` for an exact Git tag.
- `rev` for a branch, a tag, `HEAD` or a full commit SHA. `qpk` refuses a short commit SHA and a ref outside `refs/heads/*` and `refs/tags/*`. `qpk lock` records the full 40- or 64-character commit SHA that it resolves to.
- `version` for a Semantic Versioning (SemVer) range.

```yaml
kernels:
  attention:
    source: github
    repo: example/alternative-kernels
    tag: v1.0.0
    files: [src/attention]
```

1. Run `qpk lock --endpoint metal` to resolve the selector. Inspect the recorded commit and SHA-256 in `quickpack.lock`.
2. Run `qpk install --endpoint metal` to install from the lock. `qpk install` alone fails with `UnboundEdge` for a tag, branch or range that has no lock entry ([dependency graph](QUICKPACK-GRAPH.md)).
3. If the dependency declares entrypoints, run `qpk resolve attention --endpoint metal`.

For `--offline` or `--frozen` replay, repeat the same `--endpoint`. If you installed with `--device`, repeat it too, because the device profile selects the lock section.

## QuickMetal installation

`qpk add backend:metal` adds the Metal backend package. Unless you pass `--no-install`, it first checks for Zig 0.17.1, which the build needs. `qpk install --endpoint metal` builds and installs the plugin `libquickmetal.dylib`. The [QuickMetal README](../packages/backends/quickmetal/README.md) gives the commands, how `qpk` selects the revision, which files it stages, and the tests.

## Terms

| Term | Meaning |
| --- | --- |
| Adapter | The `qpk` layer that installs a repository without a `quickpack.yaml` (`packages/quickpack/src/adapter.zig`). |
| Overlay | A YAML file, by convention under `adapters/`, that sets an adapter's kind, language and include path. |
| `raw_asset` | An adapter kind that installs files as source only, with no inferred commands or libraries. |
| Marker inference | Choosing an adapter kind from marker files such as `Cargo.toml` or `CMakeLists.txt`. |
| Serving recipe | A YAML file under `recipes/<backend>/` that `quickdevice` selects and `qsrv` applies. It never overrides package dependencies. |
