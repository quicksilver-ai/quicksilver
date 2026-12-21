# Adapting external source trees

[Q4 acceptance](QUICKPACK-EPIC.md#q4--prove-adapters-on-external-projects) covers source installation and separate hardware qualification.

## Choose an overlay

Put the overlay under the consumer's `adapters/` directory. Set the dependency's `adapter` to its relative file path. Run previews from the consumer directory without `--write` to leave the upstream tree unchanged.

```sh
qpk adapt upstream --name mlx_serve_primitives --overlay adapters/mlx-serve-primitives.yaml > preview.yaml
```

- [Metal primitives](../adapters/mlx-serve-primitives.yaml) keeps the repository root for attribution and exposes src as source metadata. Use this pattern for header trees, loose Zig files or other projects without a package manifest. Explicit raw_asset suppresses inferred commands and libraries even when a developer Makefile exists. Explicit entrypoints or consumer build overrides can still request execution.
- Generic overlay or omitted kind retains marker inference. A serving recipe (`recipes/<backend>/*.yaml`) belongs in the `quickdevice` / `qsrv` selection flow. Passing one as an adapter is rejected.

## Reproduce the source checks

Use Bash, shasum and a prebuilt qpk on PATH or set QPK to its absolute path. The default harness generates MIT fixtures, including a project with no build manifest. It compares previews, installed manifests, lockfiles, notices and file hashes across two installs in each of two clean workspaces. It also checks replacement patch hashes, changed patch rejection and unchanged sources.

```sh
QPK_KEEP_EVIDENCE=1 scripts/ci/run-test scripts/test-adapters.sh
```

## Verified commit metadata

The [pinned consumer manifest](../adapters/pinned-example.yaml) uses these GitHub commit and tree records.

| Target | Commit | Source directory |
|---|---|---|
| Metal | [ddalcu/mlx-serve f988e354617dee7682d27f78a4eb4d4155428f89](https://github.com/ddalcu/mlx-serve/commit/f988e354617dee7682d27f78a4eb4d4155428f89) | [src](https://github.com/ddalcu/mlx-serve/tree/f988e354617dee7682d27f78a4eb4d4155428f89/src) |

For approved local repositories containing these commits, checkout mode exports committed files with git archive, excluding working tree edits and submodule contents. It uses local path dependencies and records revision.txt separately from the path lock. Synthetic patches only apply to synthetic fixtures.

```sh
export QPK_KEEP_EVIDENCE=1
scripts/ci/run-test scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"
scripts/ci/run-test scripts/test-adapters.sh --pin > external-example.yaml
```

Pass one full lowercase mlx-serve commit SHA to `--pin` to override the example. Quickpack checks its syntax only.

For CI, run `scripts/ci/run-test scripts/test-adapters.sh` after building qpk. The default path compares --pin output against the checked-in example and uses synthetic sources without GitHub credentials. All harness installs request --no-build. Preserve the printed evidence directories. Record actual hardware, toolchain, compiled library hashes, exported symbols and execution results separately before claiming runtime support.

## Source selection and measured replay

For Git, GitHub and local path sources, `files` is a list of literal root-relative paths. Directories retain their internal layout. Do not combine this list with `subdir`. Missing paths, overlaps, traversal and symlinked roots are rejected. Quickpack preserves root license and notice files and scans the entire installed selection. The adapter's include path only describes the consumer include root.

On an Apple M5 Ultra host, a historical manual run recorded the Metal revision passing two clean workspaces with two installs each; this is not CI gate evidence (`device: unverified, no GPU runner`). Each replay compared the synthesized manifest, lock, notices and complete inventory. A direct GitHub installation also passed verification and offline replay.

| Target | Selection | Inventory entries | Installed SHA-256 |
| --- | --- | ---: | --- |
| Metal | src/mlx, src/kernels | 246 | `2b8522b3119537482cc4644afc6e22448f931c8208e0163f0db78d33affa8dd8` |

The inventory checks above operate on source packages. Hardware checks run separately.

## Execute an installed Metal primitive

On a Metal-capable Apple Silicon verification host with the macOS 15 SDK or newer, use a local Git repository containing the pinned mlx-serve revision. Build qpk first and run the following from the repository root.

```sh
RUN_METAL_GPU=1 QPK_KEEP_EVIDENCE=1 scripts/ci/run-test scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"
```

This verifies the reinstalled package and checks the SHA-256 of the installed SwiGLU body before compiling it into a minimal Metal kernel. The CPU reference uses the same half-precision sigmoid table and rounds after each multiplication. The probe checks every output and the unused end of the buffer. The evidence directory contains `metal two/metal-result.txt` alongside the manifest, lock, notices and inventories.

At the pinned revision on an Apple M5 Ultra host, a historical manual run recorded that all 2,035 results matched bit-for-bit; reassociating the two multiplications changed 592 reference results. This is a historical manual host observation, not CI gate evidence (`device: unverified, no GPU runner`). All 13 guard elements were unchanged and package verification passed after dispatch. This checks one primitive and its operation order. It does not validate the entire model or the upstream runtime.

## Pin a kernel from another repository

Declare the alternate repository directly in `quickpack.yaml` under `kernels:` with one selector: `tag` for an exact Git tag, `rev` for a 40- or 64-character Git commit SHA (or a ref pinned by `qpk lock`), or `version` for a SemVer range:

```yaml
kernels:
  attention:
    source: github
    repo: example/alternative-kernels
    tag: v1.0.0
    files: [src/attention]
```

Run `qpk install --endpoint metal` and inspect the recorded commit and SHA-256 in `quickpack.lock` (then run `qpk resolve attention --endpoint metal` if the dependency declares entrypoints). Repeat the same `--endpoint` (and `--device`, if target filters are declared) for `--offline` or `--frozen` replay. Serving recipes under `recipes/<backend>/*.yaml` are owned by `qsrv` and never override package dependencies.

## QuickMetal installation

`qpk add backend:metal` installs the Metal backend plugin `libquickmetal.dylib`. The [QuickMetal README](../packages/backends/quickmetal/README.md) gives the commands, how qpk selects the revision, which files it stages, and the tests.
