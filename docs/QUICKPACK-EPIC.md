# Quickpack and Quickdevice epic

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against ad28b44c on 2026-12-21. "We" is the Quicksilver maintainers. We checked the lock and store sentences against e1df9175 on 2026-12-22, and the whole page against 2e9340b4 on 2026-12-23. We checked the CI job sentence against 45e44b56, and the release host sentence against #1516 (139d0e54), on 2026-12-24.

[Support and layout](QUICKPACK-SUPPORT.md) · [Roadmap](EPIC.md) · [Installation design](QUICKPACK-DESIGN.md) · [CLI source](../packages/quickpack/src/) · [Probe source](../packages/quickdevice/src/)

**Outcome** A developer can bootstrap qpk, resolve a project for a named target, inspect the selection, reproduce the install offline and undo a failed upgrade. This track ships independently of Qwen4 throughput and Metal kernel development.

## Implementation and verification

[Parent issue #22](https://github.com/quicksilver-ai/quicksilver/issues/22) tracks the epics below and their implementation issues. Each epic heading links to its tracking issue. Q2 also lists its acceptance tests.

The [Verification](QUICKPACK-DESIGN.md#verification) section of the design page names the test suites and what they cover. `test_project_lifecycle` in `scripts/test-qpk-sources.py` compares a series of incremental installs against the set of installed names and against periodic full reinstalls. The graph fixture `scripts/test-qpk-graph.sh` covers two major versions of one package, a long cycle and an offline missing-object diagnostic from the project root.

The [native qualification run](https://github.com/quicksilver-ai/quicksilver/actions/runs/49725827029) passed all three hosts and matched each downloaded archive to its receipt. The [support matrix](QUICKPACK-SUPPORT.md) records the rehearsal identifiers. The published [qpk-v0.6.0 release](https://github.com/quicksilver-ai/quicksilver/releases/tag/qpk-v0.6.0) is recorded under [Q5](#q5--bootstrap-and-release).

The [external adapter guide](QUICKPACK-ADAPTERS.md) distinguishes installation evidence from GPU execution.

## [Q1](https://github.com/quicksilver-ai/quicksilver/issues/40) · Define reproducibility

Version the manifest, lock and installation record. Write locks with one section per `(backend, os, arch)` triple. [The lock](QUICKPACK-DESIGN.md#the-lock) owns the current version. Specify migrations, backend-specific dependency graphs, transitive conflicts and explicit update semantics. Freeze immutable source revisions, subdirectories, digests, adapters, patches and build inputs. Mark mutable local paths as development inputs unless snapshotted.

**Exit** Two clean workspaces resolve the same pinned inputs to byte-identical canonical locks. Frozen mode refuses drift without rewriting files. Offline installation with a warm store makes zero network requests. A missing object reports its digest and dependency chain. A previous-version project has an explicit migration fixture.

## [Q2](https://github.com/quicksilver-ai/quicksilver/issues/41) · Explain device selection

Give Quickdevice a versioned profile and fixture corpus. Record the provenance of each observation. Define deterministic handling for missing probes, ties and overrides. Show rejected candidates and the predicate responsible. Test cross-target planning separately from execution on the host.

**Exit** Keep Apple NAX (the Neural Accelerator matrix units of Apple M5 GPUs), Apple non-NAX, M5 Ultra and RDNA4 recipe fixtures. Replay profiles for both Apple paths, gfx1201 and unknown hardware. Give identical selection output for every recipe order and for any filesystem enumeration order. Reject an incompatible driver or application binary interface (ABI). Run Quickdevice tests explicitly in CI.

**Acceptance tests** [Quickdevice unit tests](../packages/quickdevice/src/tests.zig) (`zig build quickdevice-test`) and [test-selection.py](../packages/quickdevice/test-selection.py). The script replays the [profile fixtures](../packages/quickdevice/src/fixtures/) against the recipe fixtures in `src/fixtures/recipes/`, in every order.

[test-qpk-device-profile.sh](../scripts/test-qpk-device-profile.sh) tests `quickdevice check`, profile selection with `qpk --device`, and the profile handling in `qpk`. It also checks that `qpk` refuses a narrowing project overlay named by `--device` or `QPK_DEVICE`.

The `macos-ci` job in [ci.yml](../.github/workflows/ci.yml) runs all three ([METAL-EPIC.md](METAL-EPIC.md#outcome-and-evidence-status) says when that job runs). [release-qpk.yml](../.github/workflows/release-qpk.yml) runs the native host matrix on tags, on manual dispatch, and on pushes to main that change Quickpack paths. On a push to main whose tree a green merge batch tested, it builds only the two Linux hosts and skips the Mac host and the `qualify` job.

## [Q3](https://github.com/quicksilver-ai/quicksilver/issues/42) · Install and recover

Separate fetch, verification, extraction, policy checks, optional authorized build, staging and atomic activation. Restrict archive contents to staging. Keep dependency scripts disabled without explicit permission. Record the detected licenses and notices for native and vendored inputs. Run one `qpk` command at a time per project. Synchronize access to the shared per-user store across projects. Recover interrupted [generations](QUICKPACK-DESIGN.md#terms) before the next command reads project state. Protect active rollback chains during garbage collection.

**Exit** Inject interruption at every transition, disk exhaustion and simultaneous writers. Readers see one complete generation. Tampered content, denied licenses and unauthorized scripts never activate. Rollback works offline. Reclamation preserves pinned and in-use history [slots](QUICKPACK-DESIGN.md#terms).

## [Q4](https://github.com/quicksilver-ai/quicksilver/issues/43) · Prove adapters on external projects

Install external repositories as [vendored packages](QUICKPACK-DESIGN.md#terms) through adapters (such as `ddalcu/mlx-serve` primitives through [`adapters/mlx-serve-primitives.yaml`](../adapters/mlx-serve-primitives.yaml)) while keeping the upstream checkouts unchanged. Record the resulting manifest, lock, attribution, applied patch digests and artifact inventory.

**Exit** Exercise `qpk adapt`, install, verify and repeat installation on clean workspaces. Compare outputs and notices. Record actual execution separately on supported hosts. An unsupported endpoint yields an actionable failure.

## [Q5](https://github.com/quicksilver-ai/quicksilver/issues/44) · Bootstrap and release

Deliver `scripts/install-qpk.sh` and `.github/workflows/release-qpk.yml` for `qpk-v*`. Produce `qpk-<ver>-<os>-<arch>.tar.gz` for darwin-arm64, linux-x86_64 and linux-arm64, plus SHA256SUMS and authenticated provenance. Define the trusted publisher identity independently of the downloaded archive. Include a compatible Quickdevice binary or a pinned companion artifact.

**Exit** Rehearse in staging. Verify before extraction, install to `~/.local/bin` or `QPK_INSTALL_DIR`, and exercise explicit `--from-source` with pinned source and toolchain. Test bad signatures, wrong architecture, partial downloads and paths with spaces. Preserve the old binary on failure. Run version and profile checks on each target. Cross-compilation alone cannot qualify a release.

**Published** [qpk-v0.6.0](https://github.com/quicksilver-ai/quicksilver/releases/tag/qpk-v0.6.0) is tagged at commit `7fa25cb6f7bc9142160ed0fed20674da326f439c`. Release run [49803233957](https://github.com/quicksilver-ai/quicksilver/actions/runs/49803233957) passed route, all three native stage hosts, qualify and publish. The signed [SHA256SUMS](https://github.com/quicksilver-ai/quicksilver/releases/download/qpk-v0.6.0/SHA256SUMS) (detached signature `SHA256SUMS.sig`) lists these digests:

| Asset | SHA-256 |
| --- | --- |
| `qpk-0.6.0-darwin-arm64.tar.gz` | `a262307cee4ad86228e56248065f8d142d2e123f7dcb611696350e4ad7dc4cca` |
| `qpk-0.6.0-linux-x86_64.tar.gz` | `8518956d2c976319dafaadc42afb09bd8fdf33f3756b46ffe02ad073d6024452` |
| `qpk-0.6.0-linux-arm64.tar.gz` | `69f14ad2a8aaad4a7942143536e0b9acf25b89e8fa2e805e8e5ceb555dc09d2e` |
| `qpk-0.6.0-source.tar.gz` | `2756ee7b493daf59ed93c64dc6d45b0a7d03e200702b9550e27c81602ac7a077` |
| `provenance.json` | `ffefdb4a1e053a77738b2fd563cd5c250d256e8a1d0cc107c3341ae4015c68c3` |

The `SHA256SUMS` asset has SHA-256 `83cc7f764ef0266210cc04062de828ffe6d3e06dc2df5e344490a86738c0d544`. The signing key and each new public tag remain separate publication steps.

## [Q6](https://github.com/quicksilver-ai/quicksilver/issues/45) · Publish the support contract

Ship a compatibility matrix, upgrade and rollback guide, adapter author guide and a transcript from a clean host through the [shared fixtures](EPIC.md#shared-boundary). Record CLI versions, target, artifact IDs, trust decisions and CI evidence. Keep repository extraction optional. Publication and pushing to main require separate authorization.

## Layout and reproduction

The [graph guide](QUICKPACK-GRAPH.md) describes the flat installation layout and cycle handling. [Upgrade and recover](QUICKPACK-SUPPORT.md#upgrade-and-recover) covers lock migration and offline installs. Keep the manifest, adapter files and patch sources under version control to reproduce an older generation.
