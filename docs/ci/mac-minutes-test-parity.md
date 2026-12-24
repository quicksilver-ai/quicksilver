# Machine-Verified CI Test Parity Proof (#1427 Commit 1: Single-Mac Consolidation)

Base ref: `0df21b7e4` -> Head: `feat/1427-mac-minutes` (Commit 1: standalone single-Mac consolidation).

## Summary Counts (Machine-Asserted Zero Missing Tests)

| Category | Before (`0df21b7e4`) | After (`macos-ci`) | Missing | Diff |
|---|---:|---:|---:|---|
| `scripts/gate-runners.tsv` gate scripts | 72 | 72 | **0** | 4 Mac job IDs consolidated into `ci:ci.yml:macos-ci:{cpu,gpu,parity,package-graph}` |
| Zig `test "..."` declarations across repo | 1959 | 1959 | **0** | 0 removed (16x single-filter compiles -> 2 single-binary fresh-process runners) |
| Non-receipt Mac CI checks (`ci.yml`) | 24 | 24 | **0** | Consolidated into `macos-ci`; `verify-readonly-inputs` headless scoped to the 5-file core |
| Package-graph E1 packages / E2 fetchable | 16 / 6 | 16 / 6 | **0** | All E1-E4 run in `macos-ci` Phase 4 |

## 1. Gate Scripts (`scripts/gate-runners.tsv`)

| Script | Before Runner(s) | After Runner(s) | When | Status |
|---|---|---|---|---|
| `scripts/abi/check-coverage-tsv.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/abi/check-model.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/abi/test-callscan.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/abi/test-check-model.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/abi/test-mlx-abi-gates.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/abi/test-opdiff.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/abi/test-sweep.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/check-bf16-fptrunc-air.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/check-env-names.py` | `ci:ci.yml:macos-cpu` | `ci:ci.yml:macos-ci:cpu` | `always` | consolidated -> macos-ci |
| `scripts/check-gate-runners.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/check-kernel-groups-aot.sh` | `ci:ci.yml:macos-gpu,ci:kernel-groups-aot.yml:aot-cuda-rdna4-cdna-ir` | `ci:ci.yml:macos-ci:gpu,ci:kernel-groups-aot.yml:aot-cuda-rdna4-cdna-ir` | `always` | consolidated -> macos-ci |
| `scripts/check-kernel-owners.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/check-license.sh` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/check-llm-air-equiv.py` | `ci:air-equiv.yml:air-equiv` | `ci:air-equiv.yml:air-equiv` | `pull_request` | unchanged |
| `scripts/check-math-order.sh` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/check-metal-backend-files.sh` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:quickpack-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:quickpack-linux` | `always` | unchanged |
| `scripts/check-mlx-abi.sh` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/check-mlx-stock-metal.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/check-package-graph.sh` | `ci:ci.yml:package-graph` | `ci:ci.yml:macos-ci:package-graph` | `always` | consolidated -> macos-ci |
| `scripts/check-qpk-recovery.sh` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/check-workflow-pipefail.rb` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/ci/check-package-graph-trigger.py` | `ci:ci.yml:pr-fast-gate` | `ci:ci.yml:pr-fast-gate` | `pull_request` | unchanged |
| `scripts/ci/test-ci-path-router.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/ci/test-fetch-pinned.sh` | `ci:ci.yml:macos-gpu` | `ci:ci.yml:macos-ci:gpu` | `always` | consolidated -> macos-ci |
| `scripts/ci/test-gpu-nax-trigger.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/ci/test-package-graph-trigger.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/ci/test-run-gpu-tests.py` | `ci:ci.yml:macos-gpu` | `ci:ci.yml:macos-ci:gpu` | `always` | consolidated -> macos-ci |
| `scripts/ci/test-run-test.sh` | `ci:ci.yml:macos-gpu,ci:ci.yml:fsopen-core-linux` | `ci:ci.yml:macos-ci:gpu,ci:ci.yml:fsopen-core-linux` | `always` | consolidated -> macos-ci |
| `scripts/quicktok/test-local-template.py` | `manual` | `manual` | `-` | unchanged |
| `scripts/sync-mlx-stock-metal.py` | `ci:ci.yml:macos-parity` | `ci:ci.yml:macos-ci:parity` | `always` | consolidated -> macos-ci |
| `scripts/test-adapters.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-check-gate-runners.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/test-check-kernel-owners.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/test-check-llm-air-equiv.py` | `ci:air-equiv.yml:air-equiv` | `ci:air-equiv.yml:air-equiv` | `pull_request` | unchanged |
| `scripts/test-check-mlx-stock-metal.py` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `ci:ci.yml:pr-fast-gate,ci:ci.yml:static-checks-linux` | `always` | unchanged |
| `scripts/test-consumer-fixture.sh` | `ci:ci.yml:package-graph` | `ci:ci.yml:macos-ci:package-graph` | `always` | consolidated -> macos-ci |
| `scripts/test-cuda-recipe.sh` | `manual` | `manual` | `-` | unchanged |
| `scripts/test-mg1-core-graph.sh` | `ci:ci.yml:mg1-selftests` | `ci:ci.yml:mg1-selftests` | `always` | unchanged |
| `scripts/test-mg1-resolved-graph.sh` | `ci:ci.yml:mg1-selftests` | `ci:ci.yml:mg1-selftests` | `always` | unchanged |
| `scripts/test-package-qpk.sh` | `ci:ci.yml:macos-cpu,ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:macos-ci:cpu,ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | consolidated -> macos-ci |
| `scripts/test-qpk-acceptance.sh` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-argv.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-boundary.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-build-mode.py` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-build-prompt.py` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-device-profile.sh` | `ci:ci.yml:macos-cpu,ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:macos-ci:cpu,ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | consolidated -> macos-ci |
| `scripts/test-qpk-global-store.py` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-graph.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-installer.sh` | `ci:release-qpk.yml:stage` | `ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-license-gate.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-licenses.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-metal.sh` | `ci:ci.yml:macos-cpu,ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:macos-ci:cpu,ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | consolidated -> macos-ci |
| `scripts/test-qpk-migration.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-notices-symlink.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-optional-read-class.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-patch-differential.py` | `ci:ci.yml:quickpack-linux` | `ci:ci.yml:quickpack-linux` | `always` | unchanged |
| `scripts/test-qpk-patches.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-projects.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-receipts.py` | `ci:release-qpk.yml:stage` | `ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-recovery.sh` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-runtime.sh` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-s3-no-recipes.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-selection.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-sources.py` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-target-lock-v4.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-unknown-device-prompt.py` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qpk-zig-build-cache.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-qsrv-stdio.sh` | `ci:ci.yml:macos-cpu` | `ci:ci.yml:macos-ci:cpu` | `always` | consolidated -> macos-ci |
| `scripts/test-tag-qpk-packages.sh` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `ci:ci.yml:quickpack-projects-linux,ci:release-qpk.yml:stage` | `always` | unchanged |
| `scripts/test-toolchain-identity.sh` | `ci:ci.yml:macos-gpu` | `ci:ci.yml:macos-ci:gpu` | `always` | consolidated -> macos-ci |
| `scripts/test-vl-d-c-gates.sh` | `ci:ci.yml:macos-gpu` | `ci:ci.yml:macos-ci:gpu` | `always` | consolidated -> macos-ci |
| `scripts/test-vl-d-c04.sh` | `ci:ci.yml:static-checks-linux` | `ci:ci.yml:static-checks-linux` | `always` | unchanged |

## 2. Non-Receipt macOS CI Checks (`ci.yml`)

| Check | Before Runner | After Runner |
|---|---|---|
| `zig build test -Dprecompile-metal=false` | `macos-cpu` | `macos-ci (Phase 3)` |
| `QS_EAGER_V2=1 zig build qsenv-test qs-test registry-test eager-v2-toggle-test -Dprecompile-metal=false` | `macos-cpu` | `macos-ci (Phase 3)` |
| `verify-readonly-inputs=true (headless core: 5 files)` | `macos-cpu (zig build test zigcheck -Dverify-readonly-inputs=true)` | `macos-ci (zig build verify-readonly-headless-test -Dverify-readonly-inputs=true)` |
| `scripts/test-mg1-core-graph.sh --macos-only` | `macos-cpu` | `macos-ci (Phase 3)` |
| `packages/quickdevice zig build test cli && python3 test-selection.py` | `macos-cpu` | `macos-ci (Phase 3)` |
| `packages/quickpack/src/transaction_test.sh` | `macos-cpu` | `macos-ci (Phase 3)` |
| `packages/quickpack/src/store_policy_test.sh` | `macos-cpu` | `macos-ci (Phase 3)` |
| `qpk skill print / scan / resolve` | `macos-cpu` | `macos-ci (Phase 3)` |
| `scripts/test-qpk-zig-build-cache.sh (Darwin .dylib)` | `macos-cpu` | `macos-ci (Phase 3)` |
| `scripts/check-qpk-recovery.sh (Darwin .dylib)` | `macos-cpu` | `macos-ci (Phase 3)` |
| `zig build lib -Doptimize=ReleaseFast (ext-only C ABI)` | `macos-gpu` | `macos-ci (Phase 1)` |
| `quicksilver.h + bindings/python + bindings/swift` | `macos-gpu` | `macos-ci (Phase 1)` |
| `zig build backends -Doptimize=ReleaseFast (4 plugins + nm)` | `macos-gpu` | `macos-ci (Phase 1)` |
| `zig build qquant -Doptimize=ReleaseFast + CLI smoke` | `macos-gpu` | `macos-ci (Phase 1)` |
| `zig build gpu-test-build + run-gpu-tests.py (Lane A)` | `macos-gpu` | `macos-ci (Phase 1)` |
| `gpu-test-build -Dverify-readonly-inputs=true (9 required GPU tests)` | `macos-gpu` | `macos-ci (Phase 1)` |
| `zig build metal-plugin-gpu-test-build + metal-plugin-e2e-test` | `macos-gpu` | `macos-ci (Phase 1)` |
| `zig build lib precompile-metallibs -Dexport-mlx-abi=true` | `macos-parity` | `macos-ci (Phase 1)` |
| `Background JIT libquicksilver (-Dprecompile-metal=false) + parity.py` | `macos-parity` | `macos-ci (Phase 2)` |
| `bindings/mlx/tools/gen_api.py --check` | `macos-parity` | `macos-ci (Phase 2)` |
| `bindings/mlx/tools/unexported.py --check` | `macos-parity` | `macos-ci (Phase 2)` |
| `bindings/mlx/tests/error_type_test.cpp` | `macos-parity` | `macos-ci (Phase 2)` |
| `scripts/abi/dtype-rules.py` | `macos-parity` | `macos-ci (Phase 2)` |
| `scripts/check-package-graph.sh --e-only (E1-E4)` | `package-graph` | `macos-ci (Phase 4)` |

## 3. Package-Graph E1-E4 Checks

| Package | E1 Before -> After | E2 Fetched Before -> After |
|---|---|---|
| `packages/fsopen` | `package-graph` -> `macos-ci` (Phase 4) | `package-graph` -> `macos-ci` (Phase 4) |
| `packages/groups/common` | `package-graph` -> `macos-ci` (Phase 4) | `package-graph` -> `macos-ci` (Phase 4) |
| `packages/qsenv` | `package-graph` -> `macos-ci` (Phase 4) | `package-graph` -> `macos-ci` (Phase 4) |
| `packages/qsgate` | `package-graph` -> `macos-ci` (Phase 4) | `package-graph` -> `macos-ci` (Phase 4) |
| `packages/qslifecycle` | `package-graph` -> `macos-ci` (Phase 4) | `package-graph` -> `macos-ci` (Phase 4) |
| `packages/qsyaml` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickbatch` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickcache` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickdevice` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickdraft` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickengine` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickpack` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickserve` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickstream` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |
| `packages/quickterm` | `package-graph` -> `macos-ci` (Phase 4) | `package-graph` -> `macos-ci` (Phase 4) |
| `packages/quicktok` | `package-graph` -> `macos-ci` (Phase 4) | n/a (../ dep) |

## 4. Zig `test "..."` Inventory (1959 tests, 0 missing)

<details>
<summary>Full machine-extracted list of all 1959 Zig tests (before == after)</summary>

| File | Test Name | Before | After |
|---|---|---|---|
| `packages/fsopen/src/tests.zig` | `error-path: replaceFileTracked reports rename status across refusal and commit (#1402)` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen (#909): failure, symlink, read-only-parent, absolute chdir, and OOM paths` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen (#909): sync, rename, exchange, makeTempDir, symlink, unlink, chmod, changeDirFd, isExecutableFile` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen (#962): removeStaleTemps checkAllAllocationFailures has no leak` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: canonicalPath resolves symlinks and relative paths and refuses invalid inputs` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: checkLoadable refuses bare names, @-prefixed names, and FIFOs` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: computeMadviseRange and inward MADV_DONTNEED / outward MADV_WILLNEED` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: exact max_bytes succeeds, max_bytes+1 gives TooLarge, O_NONBLOCK cleared, mapReadOnly refuses size 0` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: flock shared/exclusive/try_exclusive, renameExclusiveAtZ, read-only chmod, syncTree, cloneOrCopyTreeAt` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: isSafePathComponent rejects traversal, separators, NUL, and empty` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: iterate does not consume dir_fd and reports no-follow kinds` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: link policy per source, symlink loops, dangling links, parent links, and traversal` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: makeTempDirAt, createUniqueSymlinkAt, and chmodDirNoFollowAtZ` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: readOptional and statOptional return null only on NotFound and refuse symlinks, wrong kinds, ENOTDIR, and unreadable` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: refuses FIFO, /dev/null, /dev/zero, directory, and UNIX socket without blocking` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: replaceFile and removeStaleTemps handle 255-byte leaf names` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: replaceFile preserves mode, refuses project symlinks/FIFOs/dirs, follows typed link once, and cleans stale temps` | present | present |
| `packages/fsopen/src/tests.zig` | `fsopen: replaceFileChunks writes multiple chunks, skips empty chunks, and atomically replaces` | present | present |
| `packages/fsopen/src/tests.zig` | `preadExact reads exact offsets, zero-length, and rejects short EOF (#1422)` | present | present |
| `packages/groups/attn/test/conformance_tests.zig` | `quickgroup-attn (#922 PR 1a): attn getPso forwards each unit's declared math mode` | present | present |
| `packages/groups/attn/test/conformance_tests.zig` | `quickgroup-attn (#962): auditMslUnit checkAllAllocationFailures has no leak` | present | present |
| `packages/groups/attn/test/conformance_tests.zig` | `quickgroup-attn (#962): malformed later macro does not leak earlier parsed macros` | present | present |
| `packages/groups/attn/test/conformance_tests.zig` | `quickgroup-attn: MSL-parsed static threadgroup SRAM <= 16 KiB and buffer slots < 31` | present | present |
| `packages/groups/attn/test/conformance_tests.zig` | `quickgroup-attn: host shape, dtype, stride, and scratch validation (dense, lane, qkv_packed)` | present | present |
| `packages/groups/attn/test/conformance_tests.zig` | `quickgroup-attn: launch geometry and multi-pass edge partitioning` | present | present |
| `packages/groups/attn/test/conformance_tests.zig` | `quickgroup-attn: manifests, NOTICE attributions, and exact entry bijection` | present | present |
| `packages/groups/common/backends_tsv.zig` | `backends_tsv: parses valid rows, comments, and fails closed on malformed/duplicate/invalid input` | present | present |
| `packages/groups/common/header.zig` | `assembleStaticUnit: single-owner source and headers pick up a third shared header` | present | present |
| `packages/groups/common/src/hsa_loader.zig` | `hsa_loader: SHA-256 mismatch refuses BEFORE loading into ROCr` | present | present |
| `packages/groups/common/src/hsa_loader.zig` | `hsa_loader: agent ISA mismatch, missing regions, private_segment, AQL packet fields, and timeout` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: F1 overflow cap, contract parser (10 cols), and PROVENANCE.tsv checks` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: claim-table completeness and positive controls on real LLVM 19.1.1 fixtures` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: closed-set injections and missing top-level sections fail closed` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: exact-error coverage for missing symbols, consistent RWX PT_LOAD, metadata .args/top-level keys, and GNU hash shift >= 32` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: exhaustive 32-bit e_flags flip fails closed on every bit` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: exhaustive 512-bit KD flip across standalone and all 4 combined KDs` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: exhaustive JSON leaf-mutation rejects every non-FREE leaf on standalone, combined, and C++ ET_REL fixtures` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: gfx1201 (RDNA 4) claim-table admission, standalone + combined fixtures, and cross-chip rejection` | present | present |
| `packages/groups/common/src/hsaco_validator_tests.zig` | `hsaco_validator: gfx942 (CDNA 3) claim-table admission, standalone + combined fixtures, wave32 refusal, and cross-chip rejection` | present | present |
| `packages/groups/common/src/metal_verify_record.zig` | `metal_verify_record: conformance_cases and formatNamedFields` | present | present |
| `packages/groups/common/src/root.zig` | `quickgroup-common: assemblePortableMsl and AOT sm_86 PTX emission` | present | present |
| `packages/groups/common/src/root.zig` | `quickgroup-common: assemblePortableUnits concatenates with #line and fails closed` | present | present |
| `packages/groups/common/src/transcendental_table.zig` | `transcendental_table: exp small-delta 2-bit encoding handles -1/0/+1/escape exact bits` | present | present |
| `packages/groups/common/src/transcendental_table.zig` | `transcendental_table: finishVerified selfVerify failure frees cleanly without double-free` | present | present |
| `packages/groups/common/src/transcendental_table.zig` | `transcendental_table: full-domain LUT predict/lookup across exponent bands and exp small-delta codes 0/1/2/3` | present | present |
| `packages/groups/common/src/transcendental_table.zig` | `transcendental_table: max_patches caps runs as well as single patches` | present | present |
| `packages/groups/common/src/transcendental_table.zig` | `transcendental_table: roundtrip serialize/deserialize, selfVerify, run coalescing, and tamper fail-closed` | present | present |
| `packages/groups/common/src/validate_cli.zig` | `validate_cli: CLI exit codes 0, 1, 2, 3 and stdout/stderr separation` | present | present |
| `packages/groups/common/src/validate_cli.zig` | `validate_cli: parse-verify conforms to metal_verify_record single-owner rules` | present | present |
| `packages/groups/common/src/validate_cli.zig` | `validate_cli: parseEntriesCsv rejects empty items and overflow` | present | present |
| `packages/groups/common/src/validate_cli.zig` | `validate_cli: relobj and hsaco stdin modes accept recorded 19.1.1 fixtures and fail closed on ET_DYN / mutants` | present | present |
| `packages/groups/common/src/validators.zig` | `validators: Apple Metal toolchain reads real compiled metallib, refuses truncation/trailing bytes, extracts distinct AIR per function` | present | present |
| `packages/groups/common/src/validators.zig` | `validators: parseUniqueDefinedSymbols and verifyReadobjHeader reject duplicates, prefixes, and size mismatches` | present | present |
| `packages/groups/common/src/validators.zig` | `validators: parseVerifyOutput conforms to metal_verify_record single-owner rules` | present | present |
| `packages/groups/common/src/validators.zig` | `validators: verifier error codes, signals, empty/overflow output, and post-verify tool failures never return ToolMissing` | present | present |
| `packages/groups/elem/test/conformance_tests.zig` | `quickgroup-elem: manifests, unit-file set bijection, uniqueness, and sourceFor routing` | present | present |
| `packages/groups/formats/src/root.zig` | `quickgroup-formats: support matrix, exact Metal attrs, and launch geometry invariants` | present | present |
| `packages/groups/fusion/src/codegen.zig` | `emitRootHeader uses portable QS_OFFSETOF rather than __builtin_offsetof` | present | present |
| `packages/groups/fusion/src/codegen.zig` | `zero-scalar Params elision follows RootAbiLayout.hasParamsBinding` | present | present |
| `packages/groups/fusion/src/contract.zig` | `contract: C++ identifier validator refuses keywords, qs_kernel.h prefixes, __ separators, and malformed names` | present | present |
| `packages/groups/fusion/src/contract.zig` | `contract: NAX block-256 host guards refuse zero and non-multiples of 256` | present | present |
| `packages/groups/fusion/src/contract.zig` | `contract: unknown enum integers fail closed` | present | present |
| `packages/groups/fusion/src/rdna_routing_ref.zig` | `quickgroup-fusion standalone units: static MSL, backends.tsv, entries, and zero metal::` | present | present |
| `packages/groups/fusion/src/rdna_routing_ref.zig` | `quickgroup-fusion: headPickTop4x64 total order (ties, -0/+0, NaN, +/-inf), draft-only approximation proof, mutant, errors` | present | present |
| `packages/groups/fusion/src/rdna_routing_ref.zig` | `quickgroup-fusion: headPickTopH total order (ties, -0/+0, NaN, +/-inf, subnormals), TG64 parity, mutants, errors` | present | present |
| `packages/groups/fusion/src/rdna_routing_ref.zig` | `quickgroup-fusion: moeDedup ascending batch invariance, 0xffffffff id, nibble slots, planted mutant, and errors` | present | present |
| `packages/groups/fusion/src/rdna_routing_ref.zig` | `quickgroup-fusion: pfGemmMoeGroup bitmap order, raw weight bits, M-tiles, planted mutant, and errors` | present | present |
| `packages/groups/fusion/src/root.zig` | `D4/D5 single-owner pipelineMathMode: derived from KernelGroup table across BOTH matrices (no name heuristic)` | present | present |
| `packages/groups/fusion/src/root.zig` | `MapCore smem_bytes and smem_decls enforce alignment, uniqueness, naming, mutual exclusion, and 32KiB cap` | present | present |
| `packages/groups/fusion/src/root.zig` | `composable NAX DAG contracts: K-quantum guard` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion #1335: granularity-gated CheckSig emits strict apply on .element and optional-checked apply on non-.element (Metal + CUDA)` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion Class-B extensions X1-X5: fail-closed contract refusals and Horizontal validation` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion Class-B extensions X8, X9, X11-X16: fail-closed contract refusals` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion Wave 2A: CPU reference oracle self-checks (involution, roundtrips, exact quant/norm)` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion Wave 2A: all 27 KGDAG model-op graphs validate on Metal and emit clean C++14` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion Wave 2B: CPU reference oracle self-checks (MLA pack/unpack roundtrip, RoPE norm preservation, CSR invariants)` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion Wave 2B: all 23 remaining KGDAG model-op graphs validate on Metal (50 Wave 2 graphs)` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: GemvCore refuses mismatched weight loader even when slot contract permits it` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: MatmulTileConfig.isValid refuses invalid tile configurations` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: PHASE1_AOT_MATRIX has no .mlx entries and covers all four backends` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: codegen refuses threadgroup and writable-constant buffers even on unvalidated layouts` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: composition-order trace visits prologue -> node -> core -> epilogue` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: core-to-slot TypePair compatibility checked independently for every slot kind` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: emitRootHeaderBody, collectUniqueHeaders, and emitDeviceKernelBody are unit-ready` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: recursive zero-default check across all pub structs, nested types, and unions` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: runtime 31-binding limit across backends and fail-closed availability + depth overflow` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: single-check refusal tests for every rule, root role/arity, identifiers, and buffer dtypes` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: single-owner op_contract.OperandRole identity and exhaustive buffer_wo handling` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: single-owner type identity for MathOrder, BackendKind, DType, TransformKind, QuantFormat` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: single-source Zig HostParams layout matches C++ ABI expectations` | present | present |
| `packages/groups/fusion/src/root.zig` | `fusion: slotKindForField pins every (core, field) mapping` | present | present |
| `packages/groups/fusion/src/tree.zig` | `tree: RuleId unknown integer fails closed` | present | present |
| `packages/groups/fusion/src/wave2_ops.zig` | `wave2_ops: fail-closed InvalidShape validation across Families 1-3 (MapCore, StridedLayoutCore, RowNormQuantCore)` | present | present |
| `packages/groups/fusion/src/wave2b_ops.zig` | `wave2b_ops: fail-closed InvalidShape validation across Families 4-7 (PROBE-A, PROBE-B, all kernel limits)` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main (#962): appendMetalUnitsOutput failing allocator has no double-free or leak` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main (#962): emitDeviceHorizontalMsl failing allocator has no double-free or leak` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main (#962): emitDeviceMslBundle createDirPath failure has no double-free or leak` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main (#962): emitDeviceRootMsl failing allocator has no double-free or leak` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main: aggregate AOT and device matrices preserve exact per-group counts` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main: emitDeviceMslBundle leaves no output dir on missing kernel, duplicate basename, or missing header` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main: emitFusionKernelsModule preserves per-row MathOrder (.mlx and .fast_lossless)` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main: emitManifestTsv derives backends, metal_std, and runtime math_modes from declared graph contracts` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main: two-stage split-K stage 2 unit row and nax_int8_epilogues header row list metal only` | present | present |
| `packages/groups/fusion_gen_main.zig` | `gen_main: unitIncludeName resolves multi-package kernel group prefixes cleanly` | present | present |
| `packages/groups/fusion_zero_overhead_check.zig` | `zero-overhead (#962): verifyPinnedMetalToolchain malformed stdout with non-empty stderr has no double free` | present | present |
| `packages/groups/fusion_zero_overhead_check.zig` | `zero-overhead: mutant detector catches identical IR and passes on differing IR` | present | present |
| `packages/groups/fusion_zero_overhead_check.zig` | `zero-overhead: verifyPinnedMetalToolchain conforms to metal_verify_record single-owner rules` | present | present |
| `packages/groups/kernel_groups_check.zig` | `kernel-groups-check (#1424): generated backends_dir passes and checked-in backends.tsv fails closed` | present | present |
| `packages/groups/kernel_groups_check.zig` | `kernel-groups-check: R1 rejects unlisted header, missing listed header, subfolder header, duplicate basename, and untabled group` | present | present |
| `packages/groups/kernel_groups_check.zig` | `kernel-groups-check: R2 rejects .qkh.hpp in backends.tsv, missing standalone row, and extra row` | present | present |
| `packages/groups/kernel_groups_check.zig` | `kernel-groups-check: R2b rejects metal_units math mode drift and R3 rejects quickpack.yaml endpoint drift` | present | present |
| `packages/groups/kernel_groups_check.zig` | `kernel-groups-check: R4 enforces KERNEL_UNITS header ownership, qs_fusion_generated ownership, tightened fmt skipping, cycles, waivers, and stale allowlists` | present | present |
| `packages/groups/kernel_groups_check.zig` | `kernel-groups-check: R5 rejects direct hardware sin/cos/exp2 in Quicksilver-owned kernels` | present | present |
| `packages/groups/kernel_groups_check.zig` | `kernel-groups-check: baseline synthetic tree passes all rules (R1, R2, R2b, R3, R4)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: greedyArgmaxPartials total order (ties, -0/+0, NaN, +/-inf, subnormals, 0xffffffff id)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference combine accumulates in route order` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference gated (SwiGLU & GeGLU)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference gdnStep updates [B, H, DV, DK] state and output` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference greedyArgmax (bf16 & f32, tie-breaking, negatives, multi-batch)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference moeRouteTopK (softmax, sigmoid+bias, bf16 weights)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference pagedGqaAttention sanity (seq_len=0 zeroing and value range)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference rmsNormResidual (weighted, unweighted, in-place)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: host CPU reference ropePagedKvAppend (partial RoPE, QK-norm, negative slot skip)` | present | present |
| `packages/groups/llm/test/conformance_tests.zig` | `quickgroup-llm: static MSL units match assemblePortableMsl, export all portable entries, and match quickpack.yaml endpoints` | present | present |
| `packages/groups/nax/test/conformance_tests.zig` | `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` | present | present |
| `packages/groups/nax_bf16/src/dispatch.zig` | `nax_bf16 dispatch: C-plugin compile with unreported static TG memory fails closed at occupancy gate` | present | present |
| `packages/groups/nax_bf16/src/dispatch.zig` | `nax_bf16 dispatch: op_contract validates dense, narrow, FP8-B128, and MoE contracts headlessly` | present | present |
| `packages/groups/nax_bf16/src/dispatch.zig` | `nax_bf16 dispatch: planDispatch and planMoeDispatch grid math edge cases and refusals` | present | present |
| `packages/groups/nax_bf16/src/dispatch.zig` | `nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts` | present | present |
| `packages/groups/nax_bf16/src/dispatch.zig` | `nax_bf16 dispatch: unsupported (CoreKind, WeightFormat, EpilogueKind) triples fail closed` | present | present |
| `packages/groups/nax_bf16/src/dispatch.zig` | `nax_bf16 dispatch: validatePsoOccupancy positive and negative boundary cases` | present | present |
| `packages/groups/nax_bf16/src/dispatch.zig` | `nax_bf16 dispatch: zero defaults on all public descriptor and contract structs` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: ABI layout, codegen Binding::Tile traits, and identity k_fold` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: FP8-Block128, narrow BM=16 decode, and MoE grouped-GEMM graphs validate Metal-only with exact ABI` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: NT and NN graphs validate on Metal, refuse non-Metal, and follow global MathOrder` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: cross-axis weight and epilogue graphs validate, derive exact ABI, and emit composed symbols` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: launchGeometry and embedded kernel hygiene` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: swappable MLX affine Q4/Q8/Q2 weight loaders validate, share ABI, and emit Tile FG=32` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: swappable format loader graphs validate Metal-only and derive exact ABI layouts` | present | present |
| `packages/groups/nax_bf16/src/root.zig` | `quickgroup-nax-bf16: zero defaults on exported contract and ABI structs` | present | present |
| `packages/groups/nax_int8/src/dispatch.zig` | `nax_int8 dispatch: PD5 MXFP4 weight admission refuses e8m0 == 254 and admits all other codes` | present | present |
| `packages/groups/nax_int8/src/dispatch.zig` | `nax_int8 dispatch: op_contract validates dense, MoE, and GEMV shapes, dtypes, aliasing, and ticket scope` | present | present |
| `packages/groups/nax_int8/src/dispatch.zig` | `nax_int8 dispatch: planDispatch, planMoeDispatch, and planGemvDispatch grid math and refusals` | present | present |
| `packages/groups/nax_int8/src/dispatch.zig` | `nax_int8 dispatch: selection tables cover all 29 graphs with exact symbols, tiles, and bundles` | present | present |
| `packages/groups/nax_int8/src/dispatch.zig` | `nax_int8 dispatch: unsupported compositions fail closed across all 3 cores` | present | present |
| `packages/groups/nax_int8/src/dispatch.zig` | `nax_int8 dispatch: validatePsoOccupancy positive and negative boundary cases` | present | present |
| `packages/groups/nax_int8/src/dispatch.zig` | `nax_int8 dispatch: zero defaults on all public descriptor and contract structs` | present | present |
| `packages/groups/nax_int8/src/root.zig` | `quickgroup-nax-int8: .tile_2d .act source_loader and MatmulCore weight_value_type` | present | present |
| `packages/groups/nax_int8/src/root.zig` | `quickgroup-nax-int8: MatmulCore tile_config validation, X7 TwoStage validation, and NAX HostParams layout` | present | present |
| `packages/groups/nax_int8/src/root.zig` | `quickgroup-nax-int8: all NAX INT8 graphs bind .act source_loader, use nax_int8/ headers, and preserve ABI slots` | present | present |
| `packages/groups/nax_int8/src/root.zig` | `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` | present | present |
| `packages/groups/ops/test/conformance_tests.zig` | `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` | present | present |
| `packages/groups/package_deps_check.zig` | `package-deps-check: A1 missing, unused, no-manifest, range, zon-unused (cases 3b, 7a, 7b, 8, 9)` | present | present |
| `packages/groups/package_deps_check.zig` | `package-deps-check: A1 root rule, unknown name, conflict, files exemption, test-only import (cases 13, 14, 15, 15b, 16)` | present | present |
| `packages/groups/package_deps_check.zig` | `package-deps-check: A2 store/scripts lookup and stale allowlists (cases 10a, 10b, 11b, 11c)` | present | present |
| `packages/groups/package_deps_check.zig` | `package-deps-check: baseline fixture passes (case 17)` | present | present |
| `packages/groups/package_deps_check.zig` | `package-deps-check: qpk schema sections, https repo normalization, and multi-owner generated import without aux row` | present | present |
| `packages/groups/qwen4/reference/turbonax/sign_lut.zig` | `sign_lut matches splitmixSignBit at boundary indices` | present | present |
| `packages/groups/qwen4/src/candidates_pr1b.zig` | `qwen4_fus_unit: FUS2_PR1B_OWNERSHIP partitions 28 shapes into 19 fused_dag + 9 bespoke` | present | present |
| `packages/groups/qwen4/src/candidates_pr1b.zig` | `qwen4_fus_unit: PR 1b launch shape guards fail closed` | present | present |
| `packages/groups/qwen4/src/candidates_pr2.zig` | `qwen4_fus_unit: FUS2_PR2_OWNERSHIP partitions all 20 shapes cleanly` | present | present |
| `packages/groups/qwen4/src/candidates_pr3a.zig` | `qwen4_fus_unit: FUS2_PR3A_OWNERSHIP partitions all 34 shapes cleanly` | present | present |
| `packages/groups/qwen4/src/candidates_pr3b.zig` | `qwen4_fus_unit: FUS2_PR3B_OWNERSHIP partitions all 10 served shapes cleanly` | present | present |
| `packages/groups/qwen4/src/controls.zig` | `qwen4_fus_unit: (#858 N16 D3) all 10 NAX launches refuse non-NAX DeviceInfo with UnsupportedOperation and zero compiles` | present | present |
| `packages/groups/qwen4/src/controls.zig` | `qwen4_fus_unit: clearDispatchCache forces lookup miss after prior cached entry` | present | present |
| `packages/groups/qwen4/src/controls.zig` | `qwen4_fus_unit: dispatchCached key distinguishes constant (<8) vs device (>=8) input variants` | present | present |
| `packages/groups/qwen4/src/controls.zig` | `qwen4_fus_unit: validateDagKernel authorizes only its kernel and rejects RO/WO alias (#566)` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus: PROVENANCE.tsv verifier catches tampered blob, missing/unlisted/duplicate/malformed rows` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus_unit: CTRL_FIDELITY.tsv golden table validates 276 keys and per-family check` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus_unit: ParityRunner.runPair and verifyBitExactOrFail reject differing candidate` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus_unit: ProvenanceGate fails closed on tampered blob without caching failure` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus_unit: RanIdTracker refuses duplicate and unknown row ids` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus_unit: Rng and fillBf16/fillF32 match pinned #16 golden values` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus_unit: RowKeyTracker enforces exact per-row normal+wide key sets` | present | present |
| `packages/groups/qwen4/src/harness.zig` | `qwen4_fus_unit: RowKeyTracker slice tracking fails closed on missing, unexpected, or unstarted keys` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: ATT-02 qsaPrepIdxQ` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: ATT-04 qsaQuantPooledK` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: ATT-17 qsaTailCommitBatch` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: DRF-04 q4dflash2Swiglu` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: DRF-05 q4dflash2QkvNormRope` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: DRF-06 q4dflash2KvNormRopeRing` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: DRF-07 q4dflash2RingWriteBatch` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: EPI-01 attnGateMulRot` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: HEAD-04 h8ToQ2Q4G64` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: KIT-02 cacheOpsAppend` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: LIN-01 rotateH8X+gemvH8PreRotated` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: LIN-01-gemv gemvH8PreRotated` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: LIN-01-rot rotateH8X` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: LIN-02 gemmI8NarrowB256F` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: LIN-03 gemvW8a16B256PreRotated` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: LIN-04 gemmI8Block (B256F, B/R, Split-K=2)` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: MOE-02 moeRouterTopK` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: MOE-06 moeGemvStage1B256` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: MOE-11 gemmI8SwigluFwhtQuant` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: MOE-15 moeGroupedGemvHint4lB256` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: MOE-19 unpackHint4lMoeToI8` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: PROVENANCE.tsv SHA-256 matches every copied reference blob` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: QS-01 qsExtLlmFused` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: QS-02 qsBridgeOps` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: SMP-05 sampleTopkShard` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: SMP-06 sampleTopkMerge` | present | present |
| `packages/groups/qwen4/src/tests_bench.zig` | `qwen4_fus: SMP-07 sampleMass` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: ATT-02 qsaPrepIdxQ` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: ATT-04 qsaQuantPooledK` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: ATT-17 qsaTailCommitBatch` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: DRF-04 q4dflash2Swiglu` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: DRF-05 q4dflash2QkvNormRope` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: DRF-06 q4dflash2KvNormRopeRing` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: DRF-07 q4dflash2RingWriteBatch` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: EPI-01 attnGateMulRot` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: HEAD-04 h8ToQ2Q4G64` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: KIT-02 cacheOpsAppend` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: LIN-01 rotateH8X+gemvH8PreRotated` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: LIN-02 gemmI8NarrowB256F` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: LIN-03 gemvW8a16B256PreRotated` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: LIN-04 gemmI8Block (B256F, B/R, Split-K=2)` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: MOE-02 moeRouterTopK` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: MOE-06 moeGemvStage1B256` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: MOE-11 gemmI8SwigluFwhtQuant` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: MOE-15 moeGroupedGemvHint4lB256` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: MOE-19 unpackHint4lMoeToI8` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: PROVENANCE.tsv SHA-256 matches every copied reference blob` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: QS-01 qsExtLlmFused` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: QS-02 qsBridgeOps` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: SMP-05 sampleTopkShard` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: SMP-06 sampleTopkMerge` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: SMP-07 sampleMass` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus: makeBf16 and makeF32 buffers match golden Rng values` | present | present |
| `packages/groups/qwen4/src/tests_parity.zig` | `qwen4_fus_unit: NAX host dispatch wrappers refuse K == 0 and K % 256 != 0` | present | present |
| `packages/groups/rdna_attn/root.zig` | `quickgroup-rdna-attn: manifests, dual-chip contracts (gfx1151 + gfx1201), and provenance verify + tampered mutants` | present | present |
| `packages/groups/rdna_attn/root.zig` | `quickgroup-rdna-attn: qsaScoreRef exact edges, masking, untouched tail, +0 sign, and f64 oracle cross-check` | present | present |
| `packages/groups/rdna_attn/root.zig` | `quickgroup-rdna-attn: qsaTopkRef mode 0 (dense), mode 1 (bitonic), mode 2 (radix) with ties, -0/+0, NaN, +/-inf, mutants` | present | present |
| `packages/groups/rdna_attn/root.zig` | `quickgroup-rdna-attn: validateDispatch rejects invalid shapes, overflow, and short buffers` | present | present |
| `packages/groups/rdna_attn/root.zig` | `quickgroup-rdna-attn: validateScoreDispatch rejects invalid shapes, overflow, and short buffers` | present | present |
| `packages/groups/rdna_hsa_parity_main.zig` | `rdna_hsa_parity: every q8_1_f32 case (full and compact) stays finite and inside agreed single-owner amax range` | present | present |
| `packages/groups/rdna_hsa_parity_main.zig` | `rdna_hsa_parity: k_qsa_samp_topk green path, 4-hash audit log, 1-bit mismatch failures, and planted wrong-kernel enforcement` | present | present |
| `packages/groups/rdna_hsa_parity_main.zig` | `rdna_hsa_parity: k_qsa_score green path, 5-hash audit log, 1-bit red paths, and planted wrong-kernel enforcement` | present | present |
| `packages/groups/rdna_hsa_parity_main.zig` | `rdna_hsa_parity: k_qsa_topk green path (modes 0/1/2 + ties + signed zero), 5-hash audit log, 1-bit red paths, and planted wrong-kernel enforcement` | present | present |
| `packages/groups/rdna_hsa_parity_main.zig` | `rdna_hsa_parity: qs_fmt_quant_q8_1_f32 green path, 1-byte mismatch failure, planted wrong kernel, and missing ROCr fails closed` | present | present |
| `packages/groups/rdna_sampling/root.zig` | `rdna_sampling: manifest, backends.tsv, asm_contracts.tsv, and PROVENANCE.tsv conformance` | present | present |
| `packages/groups/rdna_sampling/root.zig` | `rdna_sampling: qsaSampTopkRef matches naive sort oracle across ties, +/-0, NaN, +/-inf, subnormals, and short rows` | present | present |
| `packages/groups/rdna_sampling/root.zig` | `rdna_sampling: validateDispatch refuses unpadded V%4!=0 buffers, 32-bit row-offset overflow, and bad shapes` | present | present |
| `packages/groups/rdna_transcendental_sweep_main.zig` | `rdna_transcendental_sweep: Pass-1 captureBaseLut dispatches exact e=127 (rcp) and e=126/e=127 (rsq) ranges` | present | present |
| `packages/groups/rdna_transcendental_sweep_main.zig` | `rdna_transcendental_sweep: capture + selfVerify + serialize + second-box verify + 1-bit divergence fail-closed` | present | present |
| `packages/groups/rdna_transcendental_sweep_main.zig` | `rdna_transcendental_sweep: verify mode rejects ref_table with mismatched op/chip/hsaco/full_sha256` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv V1+V2+V3: initFromLookup treats unset and empty as default and fails closed with variable name` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv V2: uint and enum parsers refuse whitespace, suffixes, aliases, bounds overflow, and huge ints` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv image scoping: each image looks up only its owned rows, once per row` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.Config QUICKSILVER_ENDPOINT is owned across libquicksilver, quickdevice, and qpk (#826)` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.Config.initForImageFromLookup(.qpk) looks up every readable row and zero export-only rows` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.Config.initFromEnv resolves current process environment once` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.Config.withOverride returns an immutable copy without global mutable state` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.formatDocs renders every TABLE entry deterministically with direction and bounds` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.formatEnvError (item 36): CLI full value and C ABI 96-char cut share one formatter` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.formatNames emits every TABLE row name one per line` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv.parseBool01 accepts strictly 0 and 1 and refuses all malformed spellings` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv: QSRV_MEMORY_BUDGET_MB owned by qsrv image parses uint MiB and fails closed on invalid` | present | present |
| `packages/qsenv/src/tests.zig` | `qsenv: QSRV_RECIPE owned by qsrv image treats empty as unset and passes non-empty through` | present | present |
| `packages/qsgate/src/panic_alloc_cap.zig` | `qsgate panic check: unbounded allocation loop hits cap panic` | present | present |
| `packages/qsgate/src/panic_double_free.zig` | `qsgate panic check: double free on error path aborts` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: ArrayList growth routes through alloc and gets indexed failure points` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: N allocations with no failure path returns N + 1` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: failing assertion in clean run fails (#1169)` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: failing assertion only after induced allocation failure fails (#1169)` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: ignoring gate allocator with std.testing.allocator returns GateNoAllocation` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: leaks on 3rd allocation returns error.MemoryLeakDetected` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: maps OOM to another error passes` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: method on object built outside run with std.testing.allocator returns GateNoAllocation` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: retries on OOM until allocation succeeds terminates and returns 2` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: std.testing.expectError failure on induced-OOM path fails (#1169)` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: swallows OOM and returns success passes` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: swallows one OOM then allocates again and detects recovery-path leak` | present | present |
| `packages/qsgate/src/root.zig` | `qsgate: unexpected error in clean run fails (#1169)` | present | present |
| `packages/qslifecycle/src/handle.zig` | `Handle: packed u64 layout matches kv.SeqHandle` | present | present |
| `packages/qslifecycle/src/handle.zig` | `SlotTable: acquire, resolve, retire, liveIterator, deinit, and stale handle refusal after reuse` | present | present |
| `packages/qslifecycle/src/handle.zig` | `SlotTable: concurrent retireTake race has exactly one winner` | present | present |
| `packages/qslifecycle/src/handle.zig` | `SlotTable: growth across slab boundaries preserves pointers` | present | present |
| `packages/qslifecycle/src/handle.zig` | `SlotTable: maxInt(u32) is a live generation and retires permanently without wrap` | present | present |
| `packages/qslifecycle/src/issued.zig` | `Issuer: monotonic non-zero values, maxInt is live, then Exhausted forever` | present | present |
| `packages/qsyaml/src/doc_parity_test.zig` | `qsyaml (A9): Normative Subset Table in qsyaml.zig and docs/YAML-SUBSET.md are identical` | present | present |
| `packages/qsyaml/src/doc_parity_test.zig` | `qsyaml (A9): parser matches reconciled Normative Subset Table behaviors` | present | present |
| `packages/qsyaml/src/json_cli.zig` | `qsyaml-to-json refuses typed plain keys, duplicate keys, anchors, tags, merge keys, multi-doc, and empty input` | present | present |
| `packages/qsyaml/src/json_cli.zig` | `qsyaml-to-json serializes maps, lists, bools, ints, nulls, and quoted/block strings` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml (#496 M9): oracle_runner uses the pinned fixed seed list only and never reads QSYAML_ORACLE_SEED or env` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml (#530): writeScalar/writeQuotedString only emit what parse accepts and refuse unrepresentable bytes with zero output` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml (#701): inline ' #' comments terminate plain map keys and block colon search (Psych parity)` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml: Map.expectOnly, Diagnostic line/col/key, and size/depth limits` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml: Psych ScalarScanner separator-stripped ints, symbols, and timestamps are typed plain scalars` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml: fuzz arbitrary and adversarial bytes never crash, leak, or exceed limits` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml: paths.tsv rows P01-P19, R07-R17, M01-M13 grammar & typing` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml: rev 2.2 block scalars (\| and > with -/+ chomping) and R07/M11 safety` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml: review.md D1 probe table — promoted gaps closed` | present | present |
| `packages/qsyaml/src/tests.zig` | `qsyaml: writeScalar round-trip on every Section 4 typed scalar and special string` | present | present |
| `packages/quickbatch/src/tests.zig` | `#1028: SchedulerConfig.withPostWeightBudget narrows KV budget by weights + scratch` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#1023): attention_only refuses non-zero SSM ids on all 4 entry points; hybrid attachPrefixPages refuses ssm=0` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#1023): hybrid mid-edge prefix hit truncates KV to SSM checkpoint and matches cold greedy output` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#1023): hybrid rollback clamps KV length and pages to surviving SSM checkpoint` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#1023): pure restorePoint policy, zero-checkpoint hybrid miss, unpinned suffix, and C ABI v3 parity` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#306 P60, M37): real bytes_per_page binds bills and effective budget never exceeds pool size` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#409 Step 2B): no compatibility re-exports of radix_cache or restore_point remain` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#409 Step 3): Slot and SlotPool carry zero duplicate KV/page-allocator fields` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#409 Step 3): borrowed unbound ledger refuses host commit and never claims queue 1` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#409 Step 3, B08/B09): owner-thread refusal and ledger.end failure leaves slot intact` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch (#409 Step 3, B10/B11): shared Ledger across Scheduler, SlotPool, RadixPrefixCache, and external leases` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.c_abi (#225 Lane C): shared QbLedger, *_create_with_ledger, and ABI v4 qb_radix_trim` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.c_abi: cabi_error auditExports, auditNonExportModule, and auditHeaderDeclarations` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.c_abi: end-to-end version, radix, slot pool, scheduler, stale handles, and qb_last_error` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.c_abi: pinned extern struct sizes and offsets match include/quickbatch.h` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.scheduler (#406): stale slot handle rejected even after cancel and request_id reuse` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.scheduler: B=64 saturated batch packing, deterministic order, cancellation, and zero page leaks` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.scheduler: Bill.fitsAfterEviction credits ONLY reclaimable and restore-before-evict protects own prefix` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.scheduler: chunked prefill + decode interleaving (count & wall-time decode share)` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.scheduler: priority, anti-starvation aging, and exclusive non-HOL admission` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.slot_pool (#406): stale handle refused across reuse and maxInt(u32) retirement grows table` | present | present |
| `packages/quickbatch/src/tests.zig` | `quickbatch.slot_pool: strict lifecycle, speculative rollback, SSM restore, and O(1) compaction` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache (#1023): unrelated SSM entry in cache must never alter another prefix's restore position` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.ledger: ending a hybrid sequence clears checkpoints before slot reuse` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.ledger: hybrid attachPrefixWithCheckpoint clamps KV pages to recurrent checkpoint and refuses misaligned` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.ledger: hybrid rewind clamps KV length, pages, and checkpoints to surviving checkpoint` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.ledger: out-of-order recordRecurrentCheckpoint maintains sorted order for rewind` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.ledger: recordRecurrentCheckpoint refuses token_pos > seq.len` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.ledger: state_kinds has no default (.unset refused) and attention_only refuses checkpoints` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.radix_cache (#388): double unpinChain refuses stale pin handle and preserves sibling ancestor pin` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.radix_cache (#389): stale evicted node handle cannot pin or corrupt reused live node` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.radix_cache: compressed insert, mid-edge split, handle stability, and SSM checkpoints` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.radix_cache: deterministic LRU order, partial leaf tail-trim, and reclaimableFor` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.radix_cache: mid-edge pinMatch splits so unmatched suffix stays reclaimable` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.recurrent_slot: standalone double-buffered round accept and reject` | present | present |
| `packages/quickcache/src/tests.zig` | `quickcache.restore_point: attention_only vs hybrid clamping and zero-handle skip` | present | present |
| `packages/quickdevice/src/cabi_error.zig` | `cabi_error: Slot set, clear, empty fallback, embedded NUL strip, and prefix truncation` | present | present |
| `packages/quickdevice/src/cabi_error.zig` | `cabi_error: auditExports accepts compliant files and rejects every bypass class` | present | present |
| `packages/quickdevice/src/cabi_error.zig` | `cabi_error: auditNonExportModule, auditHeaderDeclarations, and auditNmPortableOutput` | present | present |
| `packages/quickdevice/src/cabi_error.zig` | `cabi_error: callValue, callPtr, callStatus, and callOrDefault enforce clear-on-entry and set-on-error` | present | present |
| `packages/quickdevice/src/cabi_error.zig` | `cabi_error: distinct Slot tags are isolated on the same thread` | present | present |
| `packages/quickdevice/src/cabi_error.zig` | `cabi_error: thread-local isolation across concurrent threads` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.appleChipFamily: classifies M1..M5 strictly from observed arch name` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.appleFamily and capability.bf16: hardware flags with name fallback` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.archGen and capability.archSuffix: parse valid arch names and return 0 on malformed` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.metalLanguageVersion and capability.metal4: OS major version ladder` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.naxEligible: MLX table (macOS 26.2+ and arch gen >= 17, >= 18 for p)` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.resourceLimit: 0 falls back to 499000, non-zero passes through` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.simdgroupMatrix: Apple7+ (M1+) only (#301 G6)` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability.skuTier: classifies Base, Pro, Max, Ultra` | present | present |
| `packages/quickdevice/src/capability.zig` | `capability: naxEligible and metalLanguageVersion key on @available flags, not sysctl os_major/os_minor` | present | present |
| `packages/quickdevice/src/devmatch.zig` | `devmatch rev 3 pure-zig smoke` | present | present |
| `packages/quickdevice/src/objc_pool.zig` | `objc_pool: Caller dispatches call and hot functions with exact return values` | present | present |
| `packages/quickdevice/src/observe.zig` | `qd_observe: C OS version triple parser handles dotted triples and malformed strings` | present | present |
| `packages/quickdevice/src/tests.zig` | `#306 slice A (P55/M32): discrete Metal vram_gb derives from total memory, never working set` | present | present |
| `packages/quickdevice/src/tests.zig` | `#306 slice A: macOS + Linux (KFD APU vs discrete DRM) single-source page & memory facts` | present | present |
| `packages/quickdevice/src/tests.zig` | `#306 slice A: overlay rules (page_size never overridden, narrow-only capacities keep probe origin + narrowed_by, standalone flag)` | present | present |
| `packages/quickdevice/src/tests.zig` | `#306 slice A: probeLinux reads /proc/meminfo for KFD APU and mem_info_vram_total for discrete DRM` | present | present |
| `packages/quickdevice/src/tests.zig` | `#415 (Guard Test 6): applyDeclareFlags stamps .declared provenance and refuses unset flag values (D5)` | present | present |
| `packages/quickdevice/src/tests.zig` | `#415 (Guard Test 7): checkPresence and serializeYaml refuse inconsistent literals in both directions` | present | present |
| `packages/quickdevice/src/tests.zig` | `#415 (Guard Test 9): probeHost without metal or overlays satisfies checkPresence cleanly` | present | present |
| `packages/quickdevice/src/tests.zig` | `#415 (Test 1): round-trip presence over every field in Provenance` | present | present |
| `packages/quickdevice/src/tests.zig` | `#415 (Test 2): old-format file with unset fields as .user overlay preserves probed base` | present | present |
| `packages/quickdevice/src/tests.zig` | `#415 (Test 3): applyMetalProbe stamps vendor provenance as .metal` | present | present |
| `packages/quickdevice/src/tests.zig` | `#415 (Test 4): serializeYaml omits missing os_version/driver_version/runtime_abi so provenance stays missing` | present | present |
| `packages/quickdevice/src/tests.zig` | `#826 S1 F6/F7/F8: forced refusal diagnostic, --device file overlay + catalog id, mismatch origin` | present | present |
| `packages/quickdevice/src/tests.zig` | `#826 S1 R11: @variant recipe filenames, sealing, and variant selection` | present | present |
| `packages/quickdevice/src/tests.zig` | `#826 S1: attested features on NAX vs non-NAX hardware and schema-2 loadRecipes/selectChain` | present | present |
| `packages/quickdevice/src/tests.zig` | `#826 S1: multi-device probe, simpledrm exclusion, RTX 3090 catalog, and 2-GPU refusal` | present | present |
| `packages/quickdevice/src/tests.zig` | `#826 S1: step-1 refusal, 0-GPU cpu choice, provided validation, and saved choice lifecycle` | present | present |
| `packages/quickdevice/src/tests.zig` | `#826 S1c: macOS probe gpu_cores matches shipped m5-ultra-512 target, C ABI selectChain, and refusal wording` | present | present |
| `packages/quickdevice/src/tests.zig` | `#866: qs_device_load_yaml and qs_device_load_file refuse overlay keys and retired aliases with matching diagnostics` | present | present |
| `packages/quickdevice/src/tests.zig` | `#866: toJson emits every ScalarField key and matches Provenance names` | present | present |
| `packages/quickdevice/src/tests.zig` | `M13-M21 selection-rule parity: target-less recipe, naming rule, and capabilities refusal` | present | present |
| `packages/quickdevice/src/tests.zig` | `M13/M18: schema-2 recipe chain selects m5-ultra-512 on M5 Ultra 512 and apple-nax on apple10` | present | present |
| `packages/quickdevice/src/tests.zig` | `M14/M15/M16: globs refused, exact endpoint misses sibling endpoint, seal refuses agreeing off-chain` | present | present |
| `packages/quickdevice/src/tests.zig` | `M19/M08: shared exact-match language and vendor alias normalization` | present | present |
| `packages/quickdevice/src/tests.zig` | `Q2 DRM preference is independent of directory enumeration` | present | present |
| `packages/quickdevice/src/tests.zig` | `Q2 exact ABI, rejection details and deterministic selection` | present | present |
| `packages/quickdevice/src/tests.zig` | `Q2 overlays keep individual origins and reject conflicting duplicate keys` | present | present |
| `packages/quickdevice/src/tests.zig` | `Q2 replay standalone targets without host probes or catalog fallback` | present | present |
| `packages/quickdevice/src/tests.zig` | `Q2 schema and missing observations fail closed` | present | present |
| `packages/quickdevice/src/tests.zig` | `T3.8a KFD node picker is independent of enumeration order` | present | present |
| `packages/quickdevice/src/tests.zig` | `T3.8a all Origin variants are recorded on profiles and emitted in JSON` | present | present |
| `packages/quickdevice/src/tests.zig` | `T3.8a duplicate scalar keys are rejected` | present | present |
| `packages/quickdevice/src/tests.zig` | `T3.8a exact driver_version predicate` | present | present |
| `packages/quickdevice/src/tests.zig` | `T3.8a non-unknown vendor, arch and OS mismatches are rejected with the wanted value` | present | present |
| `packages/quickdevice/src/tests.zig` | `T3.8a probeHost marks values from an explicit overlay with the explicit origin` | present | present |
| `packages/quickdevice/src/tests.zig` | `VL-E1 R21: project overlay cannot add unprobed hardware features` | present | present |
| `packages/quickdevice/src/tests.zig` | `YAML PR 2 (#377, #424): quickdevice rejects escaped-trailing unterminated quotes, inner quotes, raw controls, and nested overrides blocks via qsyaml` | present | present |
| `packages/quickdevice/src/tests.zig` | `YAML PR 2 (#530): serializeYaml refuses unrepresentable scalars across every field` | present | present |
| `packages/quickdevice/src/tests.zig` | `YAML PR 2 (#532): decoded scalar starting with quote and containing backslash is never double-unquoted` | present | present |
| `packages/quickdevice/src/tests.zig` | `YAML PR 2 (#532): quickdevice and devmatch decode \\b, \\f, and \\uXXXX via qsyaml and stay byte-stable across re-declare` | present | present |
| `packages/quickdevice/src/tests.zig` | `YAML PR 2 (#617 F1): refuse device: wrapper with siblings and unread map/list sections` | present | present |
| `packages/quickdevice/src/tests.zig` | `applyMetalProbe (#301 G6): uncataloged Apple7+ GPU derives simdgroup_matrix and matches apple-metal` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_abi_version clears stale error on entry` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_free clears stale error on null and valid handles` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_free_string clears stale error on null and valid strings` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_get_summary clears on success and sets error on invalid args` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_has_endpoint clears on 0/1 and sets error on invalid args` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_has_feature clears on 0/1 and sets error on invalid args` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_has_tag clears on 0/1 and sets error on invalid args` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_last_error reads without clearing and isolates threads` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_load_file clears on success and sets error on every failure` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_load_yaml clears on success and sets error on every failure` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_match_yaml clears on match/mismatch and sets error on failures` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_probe clears on success and qs_device_load_file + probeHost report missing overlay without setenv` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_select_yaml clears on success and sets error on failures` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_to_json clears on success and sets error on null handle` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi last_error: qs_device_to_yaml clears on success and sets error on null handle` | present | present |
| `packages/quickdevice/src/tests.zig` | `c_abi: auditExports enforces cabi_error wrapper and infallible allowlist on every quickdevice export` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 parse refuses wildcards, ranges, disjunctions, empty values, and bad counts` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 property: rule 2 exactness across all 16 fields (10000 pairs)` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 property: rule 3 exactness across all 14 scalar fields (10000 pairs)` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 property: sealed forest root-path uniqueness & permutation invariance (10000 cases)` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 recipe chain, four device results, M16 endpoint rule, M08 ati alias, and selectFiltered` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 seal Rules 2 and 3 enforce every single field` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 seal enforces rules 1, 2, 3 and names both entries on failure` | present | present |
| `packages/quickdevice/src/tests.zig` | `devmatch rev 3 unknown field fails closed for every matchable field` | present | present |
| `packages/quickdevice/src/tests.zig` | `fsopen (#368, #425, D01-D03): qs_device_load_file and loadOverlayFileIfExists refuse FIFO and cap+1 oversize` | present | present |
| `packages/quickdevice/src/tests.zig` | `fsopen (Linux sysfs): probe.readSysfsAttr reads /sys/class/net/lo/address despite PAGE_SIZE st_size` | present | present |
| `packages/quickdevice/src/tests.zig` | `golden (pre-fsopen): qs_device_load_file and loadOverlayFileIfExists round-trip regular and symlinked typed paths` | present | present |
| `packages/quickdevice/src/tests.zig` | `mergeDeclaredProfile: neither same-platform nor cross-vendor branch copies host os or arch` | present | present |
| `packages/quickdevice/src/tests.zig` | `probeLinux (#962): failing allocator across fake sysfs DRM card has no slot_allocs leak` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice #340 / #858: applyMetalProbe derives NAX/metal4/bf16 via capability.zig (.derived) and observeHostNax uses capability.naxEligible` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice (#962): devmatch resolveBackend checkAllAllocationFailures has no leak` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice (#962): probe builders checkAllAllocationFailures have no leaks` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice (#962): recipes loadRecipes and selectChain checkAllAllocationFailures` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice.c_abi: pinned struct layout and full C ABI lifecycle` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice.matcher: exact match, feature/endpoint mismatches and fallback chain selection` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice.probe: Linux /proc + AMD KFD RDNA4 parsers, catalog lookup, and headless host probe` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice.yaml: device wrapper, tab rejection, and declared-over-probed merge` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice.yaml: parse, clone, predicates, JSON, and byte-identical YAML round-trip` | present | present |
| `packages/quickdevice/src/tests.zig` | `quickdevice: slc_exclusive_bytes optional u64 parsing, 0-omission, round-trip, and negative refusals (#483)` | present | present |
| `packages/quickdevice/src/yaml.zig` | `#620 (Test 1): serializeYaml -> parseCompleteProfile round-trip preserves every field` | present | present |
| `packages/quickdevice/src/yaml.zig` | `#620 (Test 3 & Test 4): overlay remove_tags works and complete mode refuses overlays, aliases, and invalid shapes with diagnostics` | present | present |
| `packages/quickdevice/src/yaml.zig` | `serializeYaml: quotes typed scalars, indicator starts, and control bytes via qsyaml (#503)` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.c_abi: QdPlannerConfig defaults match SpecPlanner.init(.{})` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.c_abi: cabi_error auditExports, auditNonExportModule, and auditHeaderDeclarations` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.c_abi: extern struct size/offset pins, end-to-end qd_* FFI v2, stale round/handle & qd_last_error` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters (#384/#385/D03/D05/D07/D08/D13): full state-event table, atomicity, abort, reset, and table growth` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: B=64 BatchDraftPool ragged & padded pack, batch verify, unpack & KV rewind` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: DFlash2 mask block, lattice tree, sliding-window eviction, and MTP tree pruning` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: O(1) rolling-hash NgramDrafter longest suffix, latest tie-break, and self-query exclusion` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: expandBestFirstTree 0-ULP parity vs naive reference across >64 nodes (multi-word bitset)` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: expandBestFirstTree end-to-end roundtrip with BatchDraftPool and verifyGreedyWithOptions` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: expandBestFirstTree exact EV cutoff, min_nodes floor, and step_cost_ms == 0 disable` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: expandBestFirstTree fail-closed negative tests leave out_tree untouched` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.drafters: expandBestFirstTree topology, max_children, dedup, stop cutoff, calibration, and tie-breaking` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.planner (Change 7): reused slot index with new Handle starts fresh per-slot EMA` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.planner: IRLS calibration, StepCosts, compute-knee protection, and Splash-Tree allocation` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.pool: packTrees refuses kv_pos + depth i32 overflow without mutating slots (Zig & C ABI)` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.tree: 512-node bitset capacity, masks, ancestor paths, and path extraction` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.tree: buildCausalMaskBitset and buildAncestorPaths reject overflowing row size` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.tree: non-topological parent flattening, cycle rejection, preorder, and longest path` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.verify: Philox4x32 bit-exact determinism and residual NaN/zero-mass safety` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.verify: branching greedy verify, EOS guard, token budget cap, and KV compaction flag` | present | present |
| `packages/quickdraft/src/tests.zig` | `quickdraft.verify: exact distribution invariance (linear Leviathan & branching SpecInfer)` | present | present |
| `packages/quickengine/src/engine_abi.zig` | `engine_abi (#471): validateSampling enforces finite ranges and span integrity` | present | present |
| `packages/quickengine/src/engine_abi.zig` | `engine_abi: Caps bit positions and enum tags are pinned` | present | present |
| `packages/quickengine/src/engine_abi.zig` | `engine_abi: every sized struct has size at offset 0 defaulting to @sizeOf(T)` | present | present |
| `packages/quickengine/src/engine_abi.zig` | `engine_abi: extern layouts match mlx-serve pinned 64-bit ABI bit-for-bit` | present | present |
| `packages/quickengine/src/engine_abi.zig` | `engine_abi: needs, missing, refusal, Bill, and Engine.contextFor` | present | present |
| `packages/quickengine/src/model_vtable.zig` | `model_vtable: QsLogitsView converts f32 and f16 cleanly` | present | present |
| `packages/quickengine/src/model_vtable.zig` | `model_vtable: registry copies empty model_version and refuses overlong strings` | present | present |
| `packages/quickengine/src/model_vtable.zig` | `model_vtable: registry register, copy-on-register, probe, and duplicate rejection` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler (#465): sample-and-compare speculative verify matches exact target p and rejects empty rows` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler (#471): direct sample, sampleShaped, and verifySpeculative refuse invalid Sampling` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler (#471): tiny positive temperatures converge to argmax across fast, filtered, and speculative paths` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler: Philox-4x32-10 is bit-for-bit deterministic and well-distributed` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler: computeLogprob matches log-softmax and orders top-k deterministically` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler: greedy argmax breaks ties by lowest token_id and ignores NaNs` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler: penalties and logit_bias match mlx-serve semantics` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler: repetition loop detector catches periodic cycles and ignores non-loops` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler: speculative verification (greedy exact accept/reject, bonus, shaping once, intra-round history)` | present | present |
| `packages/quickengine/src/sampler.zig` | `sampler: top_k, top_p, min_p, and seeded sampling are deterministic` | present | present |
| `packages/quickengine/src/tests.zig` | `#1028: EngineRuntime.open refuses over-budget models BEFORE calling vtable.open` | present | present |
| `packages/quickengine/src/tests.zig` | `E04 (#409): submit refuses duplicate active (running or waiting) request IDs; reuse after finished succeeds` | present | present |
| `packages/quickengine/src/tests.zig` | `E07: repetition-loop stop donates only keep_len up to loop_trim_start` | present | present |
| `packages/quickengine/src/tests.zig` | `E07: speculative EOS mid-accept and max_tokens truncation donate only committed keep_len` | present | present |
| `packages/quickengine/src/tests.zig` | `T01: trim from another thread runs on the worker thread and updates atomic snapshots` | present | present |
| `packages/quickengine/src/tests.zig` | `T01: trim mid-prefill waits for step boundary and callback-originated trim defers to loop top` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine R12: open, load_bytes, and context_for fail closed on non-empty Open.settings_json and Open.options_json` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e (#465): runtime stochastic speculative verify ignores scalar out_draft_probs and matches target p` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e (#465): worker-path speculative with penalties, bias, and EOS matches plain greedy bit-for-bit` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e (#471): submit refuses invalid Sampling at request boundary with zero events` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e: EOS, Action.stop, cancellation, close guarantees, and cap refusals` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e: chunked prefill -> tokens* -> finished ordering, progress balance, and logprobs` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e: concurrent multi-request batching + status/memory safe during callbacks` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e: exported symbols, probe, load_bytes, context_for, and Caps contract` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e: greedy & seeded stochastic determinism + speculative draft/verify exactness` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine e2e: repetition-loop detector terminates cycling generation cleanly` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine header: quickengine.h compiles cleanly and QS_ENGINE_* codes match Zig constants` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine registry R02: engine uses the registry copy after the caller frees its vtable and strings` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine registry R04/R05: probes and engines race register until the registry is full` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine registry: register_model slot string bounds, invalid args, and exact 256-byte limit` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine: open OOM during worker workspace allocation fails cleanly without UAF or leaks` | present | present |
| `packages/quickengine/src/tests.zig` | `quickengine: qs_engine_register_model rejects model_abi_version 1 vtable` | present | present |
| `packages/quickformats/src/codec_edge_red_tests.zig` | `#922 PR 1a D01/D02 CPU: decodeFp8E4M3 0x7F and 0xFF return positive canonical qNaN matching MLX 0.33.0` | present | present |
| `packages/quickformats/src/codec_edge_red_tests.zig` | `#922 PR 1a D03 CPU: encodeFp8E4M3 subnormal tie RNE (0.5/512, 2.5/512, 4.5/512) and -NaN sign` | present | present |
| `packages/quickformats/src/codec_edge_red_tests.zig` | `#922 PR 1a D14/D17 CPU: chooseE8M0 round-up above 2^10, zero -> 0, inf/NaN -> 0xFF` | present | present |
| `packages/quickformats/src/codec_edge_red_tests.zig` | `#922 PR 1a D16 CPU: encodeE2M1 tie-to-even (2.5), -0.0 sign, and +-NaN -> 0x7` | present | present |
| `packages/quickformats/src/codec_edge_red_tests.zig` | `#922 PR R P1 CPU control: ocp_mx.dequantizeMxfp4 preserves exact format value (needs ftzF32 twin for Metal parity)` | present | present |
| `packages/quickformats/src/containers/safetensors_meta.zig` | `error-path: parseHeaderMax` | present | present |
| `packages/quickformats/src/containers_test.zig` | `config_json: FP8 128x128 F32 and 32x32 ue8m0 block configs` | present | present |
| `packages/quickformats/src/containers_test.zig` | `config_json: GPTQ, AWQ, compressed-tensors and bitsandbytes blocks` | present | present |
| `packages/quickformats/src/containers_test.zig` | `config_json: HINT pack blocks parse from top level or text_config and ignore provenance keys` | present | present |
| `packages/quickformats/src/containers_test.zig` | `config_json: MLX quantization wins over quantization_config and parses per-layer overrides` | present | present |
| `packages/quickformats/src/containers_test.zig` | `manifest: per-tensor override manifests validate fields and reject unknown keys` | present | present |
| `packages/quickformats/src/containers_test.zig` | `manifest: ple_ngram_table.json descriptor parses and validates digests` | present | present |
| `packages/quickformats/src/containers_test.zig` | `safetensors_meta (#395): single-owner constants and exhaustive DTypeTag literal table` | present | present |
| `packages/quickformats/src/containers_test.zig` | `safetensors_meta: F8_E8M0 is a 1-byte non-FP8 tag and parseHeaderMax bounds the header length` | present | present |
| `packages/quickformats/src/containers_test.zig` | `safetensors_meta: header metadata, shapes, FP8 dtypes and bounds` | present | present |
| `packages/quickformats/src/containers_test.zig` | `safetensors_meta: parseHeaderMax enforces custom header bound and rejects malformed headers` | present | present |
| `packages/quickformats/src/tests.zig` | `fsopen (#369, Q01): GgufFile.open refuses FIFO without blocking and refuses 0-byte file before mmap` | present | present |
| `packages/quickformats/src/tests.zig` | `golden (pre-fsopen): GgufFile.open loads regular and symlinked GGUF files identically` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F01 interleaved hint8_h256 transform=none (codec fwht_256)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F02 interleaved mxfp4 transform=fwht_256 (codec none)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F03 interleaved mxfp4 pack_order=gemv (codec default)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F04 interleaved mxfp4 orientation=col_major_nn (codec rows)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F05 interleaved mxfp4 rate_x8=99 (codec 34) refused` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F06 split mxfp4 transform=fwht_256 (codec none)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F07 split fp8_e4m3 transform=g_idx_perm (codec none)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F08 split mxfp4 pack_order=interleaved8 (codec default)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F09 split mxfp4 orientation=col_major_nn` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F10 int8_sym transform=fwht_256 (int8_sym is unrotated)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F11 int8_sym pack_order=gemm` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F12 int8_sym orientation=col_major_nn` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F13 int8_sym scale_dtype=u8_lut_sel (not a float scale)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F14 dense bf16 orientation=col_major_nn` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F15 split mxfp4 rate_x8=99 (codec 34) refused` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm F16 split mlx_q4_g64 transform=fwht_256 (codec none)` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm W01 interleaved explicit group_size 0 refused under D10` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm W02 int8_sym with no group_size loads as per-row` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm W03 top-level format ignored as non-layout metadata under D9` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm W04 per-tensor version and source_version ignored as non-layout metadata under D9` | present | present |
| `packages/quickformats/src/tests.zig` | `qflm W05 int8_sym group_size 48 and 32 both match a K=64 two-column scale (divCeil)` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs (#1149): IEEE f32ToF16Bits owner, unified finite-only block-scale owner, and fp32 bitwise identity` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs (#401): RNE ties-to-even for FP8 E4M3/E5M2 subnormals, E2M1, and FP6 E3M2` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs: ALL 27 formats match pre-move main golden SHA-256 bytes` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs: ALL 27 formats quantizeRow/dequantizeRow round-trip quality` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs: canonical BF16 RNE ties-to-even, signed zeros, Inf, and NaN` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs: decoded block zero-point behaviour matches codec-exported interleavedSpec across all families` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs: edge cases (AWQ constant/single-sign, subnormal scales, zero blocks)` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.codecs: exhaustive exact OCP FP8 E4M3, FP8 E5M2, FP6 E3M2, and E2M1 tables` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.collections: standalone 3D claim, stacked num_experts=0, duplicate names, and out-of-range expert_idx` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.collections: uniformity checks every Encoding field, duplicates/gaps name tensor, shared/3D rules` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.decode_cpu: detect GGUF Q4_0 and raw dtype tags` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.decode_cpu: every format layout to BF16 and grouped INT8` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.decode_cpu: ties to even, zero scale, tails and malformed rows` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.descriptor: canDecodeCpu and toCpuWeightPlan refuse every non-canonical layout field` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: FP8 E5M2 path, U8/F16 scale companions, and invalid scale_fmt refusal` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: FP8 block grids, missing block_size shape checks, ambiguous scales, orphans, and shard duplicates` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: GGUF reverses dims, preserves GgmlType, and refuses unsupported Q4_1` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: MLX cross-shard companions, biases mismatch, U32 width mismatch, and layer overrides` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: double-claimed companion, dense/interleaved/MXFP manifest guards, MLX mode, FP8 scale_fmt mismatch` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: manifest FP8/MLX/MXFP split paths and compressed-tensors FP8 refusals` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: manifest exact format names, int8_sym checks, mxfp4 byte checks, and conflicts` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: manifest missing defaults, wrong interleaved scale_dtype, and disallowed companions refused` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: mlx-lm matching dual quantization blocks pass; disagreeing pairs are diagnosed` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: mlx_q4_g32, manifest block_size guards, split zero_point/scale_dtype, int8_sym required fields, MLX dtype/aux` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: raw U8, I8, and U32 tensors without metadata are refused` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: unknown quant_method, conflicting configs, and unsupported families refused` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.detect: zero-K and zero block/group dimensions fail closed via public detect` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.gguf: GGUF v3 writer/reader round-trip` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.gguf: invalid inputs and tensor sizing are rejected fail-closed` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.hadamard: fwht preserves energy on power-of-two lengths` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.hadamard: fwht256 is exact orthonormal involution` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.layout: Phase 2 config.json arms emit exact expected Encoding across all strategies` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.layout: admit enforces observed allowed set, declared_confirmed min, and derived non-declarability` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.layout: block_size translates to block_m (D7)` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.layout: comptime CPU pair rules and canDecodeCpu parity` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.layout: manifest JSON property test across all reachable rules and TENSOR_KEYS` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.q8_1_f32: 40-byte f32 block layout (vs 36-byte GGUF f16 Q8_1), RNE ties, grid parity, and edges` | present | present |
| `packages/quickformats/src/tests.zig` | `quickformats.registry: all 29 formats round-trip names, parse aliases, and report block geometry` | present | present |
| `packages/quickpack/src/activation.zig` | `activation: durability barrier ordering for private moveDurable and exchangeDurable` | present | present |
| `packages/quickpack/src/activation.zig` | `error-path: Generation.writeManifestTracked` | present | present |
| `packages/quickpack/src/activation.zig` | `error-path: checkSymlinkSlot, trashSlot, sweepTrash, Generation.clearProject` | present | present |
| `packages/quickpack/src/adapter.zig` | `explicit source overlays suppress unrelated build markers` | present | present |
| `packages/quickpack/src/adapter.zig` | `external adapter rejects device recipes and malformed wrappers` | present | present |
| `packages/quickpack/src/adapter.zig` | `loadTypedOverlayFile allows /abs, ../, and symlinks while enforcing .field on overlay contents` | present | present |
| `packages/quickpack/src/approval.zig` | `approval: parseYesNoAnswer and promptBuildApproval fail closed on non-TTY or decline` | present | present |
| `packages/quickpack/src/approval.zig` | `approval: qpk-build-v4 digest is stable across projects and revokes on any input change` | present | present |
| `packages/quickpack/src/approval.zig` | `error-path: check` | present | present |
| `packages/quickpack/src/approval.zig` | `error-path: ensureApproved` | present | present |
| `packages/quickpack/src/cli_args.zig` | `cli_args: D2 pass-through rule on run and script shorthand` | present | present |
| `packages/quickpack/src/cli_args.zig` | `cli_args: generated global usage contains every command and --flag=-value note` | present | present |
| `packages/quickpack/src/cli_args.zig` | `cli_args: scan -- allows paths starting with dash` | present | present |
| `packages/quickpack/src/cli_args.zig` | `cli_args: table-driven guard over every spec in COMMANDS (including nested)` | present | present |
| `packages/quickpack/src/declaration.zig` | `declaration (D1 name parity): TARGET_VARS, RESERVED_KEYS, and output keys match exported qsenv.TABLE rows` | present | present |
| `packages/quickpack/src/declaration.zig` | `declaration: D2 dual env device refusal, lexical join without '..' folding, and OutputKeys strip` | present | present |
| `packages/quickpack/src/declaration.zig` | `declaration: round-trip property across endpoint x device x recipes with stale env` | present | present |
| `packages/quickpack/src/dep_manifest.zig` | `error-path: loadDepManifestAt, effectiveManifestAt, loadDepEntrypointAt` | present | present |
| `packages/quickpack/src/fetcher.zig` | `#953 R1/R2: recovery (openGeneration) and rollback enforce section-exact store verification and refuse earlier-v4 slots` | present | present |
| `packages/quickpack/src/fetcher.zig` | `#953 R2: verifyPackagePayload verifies single-section and multi-section v4 locks and refuses corrupt or zero-entry stores` | present | present |
| `packages/quickpack/src/fetcher.zig` | `#962: fetcher GraphResolver.execute restart_commits, tier_a swap, and seen_vectors are OOM-safe` | present | present |
| `packages/quickpack/src/fetcher.zig` | `#962: fetcher installManifestDeps working_lock seed loops are OOM-safe` | present | present |
| `packages/quickpack/src/fetcher.zig` | `#962: fetcher installTransactional working_lock seed loops are OOM-safe` | present | present |
| `packages/quickpack/src/fetcher.zig` | `#962: fetcher visitDep lock_ent.name replacement is OOM-safe (uncached and cached)` | present | present |
| `packages/quickpack/src/fetcher.zig` | `Q3 archive default limits admit large repositories and cap bombs` | present | present |
| `packages/quickpack/src/fetcher.zig` | `Q3 archive rejects traversal, link descendants, duplicate paths and oversized listings` | present | present |
| `packages/quickpack/src/fetcher.zig` | `Q3 archive tar size parse anchors before member name and resists date-like owner/group` | present | present |
| `packages/quickpack/src/fetcher.zig` | `Q3 lock records per-dependency limits and rejects malformed ones` | present | present |
| `packages/quickpack/src/fetcher.zig` | `Q3 manifest limits override parse, serialize, and reject invalid values` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: GraphResolver.appendUniqueCommitList` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: GraphResolver.recordConflict` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: GraphResolver.retainOthers` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: collectKindWiringMap, runtimeLibrariesEntries` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: commitStagedInstall` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: hashTreeFdRestoreOwnerWrite` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: insertTrustedPath` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: purgeWeightHistoryClones, detachWeight, pruneWeight, cloneStoreToStage, collectInstalledModelSlotNames, findRequiredWeightOwnerInModels, resolveDeclaredWeightForInstall` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: replaceDirFromStaging` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: validateBackendEntrypoint, validateBackendLibraries` | present | present |
| `packages/quickpack/src/fetcher.zig` | `error-path: verifyBuiltSharedLibrary, selectExpectedBuiltLibraryAlloc` | present | present |
| `packages/quickpack/src/fetcher.zig` | `quickpack.fetcher: hashTreeFdMode parallel parity and worker read-error propagation` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `adapter shim install reads project dir through patchsrc .field and ignores colliding pkg path` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #10: old generation slot containing .git is refused by verifyGeneration` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #11: project-root scan scans .GIT/hooks/x and .git/modules/m/hooks/x as text; package mode skips nothing` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #12: license scan skips vendor/.GIT/x.c via predicate (control still blocks real GPL)` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #13: path selection dep.files and admitTree symlink/readonly handling maintain slot invariant` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #1: archive with nested .GIT/hooks and .git/objects dylib strips metadata before scan and wiring` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #2: HF listing with .git/config strips metadata before scan and hash` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #3: HF bare-repo shape with git-running build_cmd does not trigger fsmonitor` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #4: path dep with nested submodule .git file installs with metadata stripped` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #5: path dependency targeting .git segment or realpath basename is refused` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #6: dependency named .GIT refused at manifest parse with GitMetadataPath` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #7: URL ending in /.git is saved as asset.bin` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #8: adapter shim through cfg -> .git symlink is refused` | present | present |
| `packages/quickpack/src/git_meta_tests.zig` | `git-meta #9: build_cmd writing x/.git/objects/lib.dylib is stripped before wiring` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.hasValidSrc` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.open` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.publishBuilt` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.publishSrc` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.tryCloneBuilt` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.tryCloneSrc` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.tryRefreshBuiltOnRebuild` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: GlobalStore.trySweepStaging` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: ensureGlobalProjectDir` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: gcStore` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: globalProjectPath` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: storeRootPath` | present | present |
| `packages/quickpack/src/global_store.zig` | `error-path: tryReclaimSrcIfUnreferenced` | present | present |
| `packages/quickpack/src/global_store.zig` | `global_store: publish, CoW clone, tamper detection, EEXIST winner, and gc` | present | present |
| `packages/quickpack/src/global_store.zig` | `quickpack.global_store: moved built/src entries fail StoreCorrupted on marker key mismatch` | present | present |
| `packages/quickpack/src/golden_tests.zig` | `golden: THIRD_PARTY_NOTICES.md output is byte-identical` | present | present |
| `packages/quickpack/src/golden_tests.zig` | `golden: sha256-tree-v2 digest is byte-identical` | present | present |
| `packages/quickpack/src/license.zig` | `cleanSpdxRest terminates string-literal SPDX headers while failing closed on unknown/nc/multi-license lines` | present | present |
| `packages/quickpack/src/license.zig` | `error-path: checkPackageTree, declaredLicenseAt` | present | present |
| `packages/quickpack/src/lock_reader.zig` | `lock_reader: parseBytes respects legacy_v1 policy and silent command` | present | present |
| `packages/quickpack/src/lookup.zig` | `error-path: listOptionalWeights, findDeclaredWeight` | present | present |
| `packages/quickpack/src/lookup.zig` | `error-path: normalizedProjectDir, listPackages, listEntrypointPackages, resolveRootEntrypoint` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: backendSearchDir normalizes project_dir and delegates to store.kindPath` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: checkLock and lockProvidedBackends refuse earlier-v4 per-device locks with LockFromEarlierQpk` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: errorHint maps install vs lock+install vs earlier-v4 errors` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: listOptionalWeights and findDeclaredWeight (#1456)` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: listPackages handles missing store, 0/1/>1 sorted entries, non-dir files, and symlink escape (#1455)` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: lockProvidedBackends and checkLock multi-section v4, drift, legacy, earlier-v4, and CWD isolation` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: resolveEntrypoint #466 P20 honors lock adapter overlay for package absent from root manifest` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: resolveEntrypoint #839 precedence, missing library, directory, and symlink escape` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: resolvePackage missing store, missing package, happy path, and symlink escape` | present | present |
| `packages/quickpack/src/lookup.zig` | `quickpack_lookup: resolveRootEntrypoint, resolveEntrypoint on root model, and listEntrypointPackages (#1455)` | present | present |
| `packages/quickpack/src/manifest.zig` | `DepKind.SECTION_KEYS drives manifest sections and fromString` | present | present |
| `packages/quickpack/src/manifest.zig` | `Q1 distinguishes v4 locks from legacy v1, v2, and v3` | present | present |
| `packages/quickpack/src/manifest.zig` | `Q1 optional source and prepared digests round trip and reject malformed values` | present | present |
| `packages/quickpack/src/manifest.zig` | `Q1 rejects unsupported schemas and incomplete locks` | present | present |
| `packages/quickpack/src/manifest.zig` | `Q1 v4 lock binds section_key, target predicates, and build mode with canonical round trip` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: BuildCommand.parseFromNode, BuildCommand.clone, BuildSpec.parseFromNode, BuildSpec.clone, BuildSpec.fromShellAlloc` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: LockEntry.clone` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: LockSection.clone` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: Lockfile.clone` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: Manifest.providedBackendsAlloc` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: appendUniqueOwnedStr` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: formatHumanSizeAlloc, DepSpec.formatSourceDisplayAlloc` | present | present |
| `packages/quickpack/src/manifest.zig` | `error-path: validatePackageName` | present | present |
| `packages/quickpack/src/manifest.zig` | `hashField frames u64 little-endian length then bytes` | present | present |
| `packages/quickpack/src/patcher.zig` | `patcher.applyPatchRef: reads patch source exactly once (scans bytes in memory, no second open)` | present | present |
| `packages/quickpack/src/patcher_table_test.zig` | `#962: patcher_table_test collectTree is OOM-safe` | present | present |
| `packages/quickpack/src/patcher_table_test.zig` | `patcher #697: hunk header starts/counts above i64 max fail closed without panic or wrap` | present | present |
| `packages/quickpack/src/patcher_table_test.zig` | `patcher (fsopen): refuses FIFO/symlink targets and sources, preserves mode on modify, resets mode on delete+create` | present | present |
| `packages/quickpack/src/patcher_table_test.zig` | `patcher (round 2): trailing header space (B1), out-of-order/overlap hunks (R2), missing modify old_count=0 (R8), direct R5` | present | present |
| `packages/quickpack/src/patcher_table_test.zig` | `quickpack.patcher: 63 probe cases match static git-apply expectations` | present | present |
| `packages/quickpack/src/patcher_table_test.zig` | `quickpack.patcher: deletion hunks verify file content and reject partial deletes (#341 cases)` | present | present |
| `packages/quickpack/src/patcher_table_test.zig` | `quickpack.patcher: unified diff preserves added or removed final newline (#338 cases)` | present | present |
| `packages/quickpack/src/patchsrc.zig` | `patchsrc: lexical L3 refuses absolute and traversal paths with zero filesystem calls` | present | present |
| `packages/quickpack/src/patchsrc.zig` | `patchsrc: refuses FIFO, oversize > 16 MiB, and symlinks at leaf or subdir` | present | present |
| `packages/quickpack/src/patchsrc.zig` | `scanner.scanBytes: runs per-file rules in memory without touching disk` | present | present |
| `packages/quickpack/src/publish_gate.zig` | `error-path: publishLicenseGate` | present | present |
| `packages/quickpack/src/publish_gate.zig` | `error-path: validateStandalonePackage` | present | present |
| `packages/quickpack/src/receipt.zig` | `error-path: Entry.clone` | present | present |
| `packages/quickpack/src/receipt.zig` | `error-path: Receipt.parse` | present | present |
| `packages/quickpack/src/receipt.zig` | `error-path: Receipt.readOptionalFromStoreFd` | present | present |
| `packages/quickpack/src/receipt.zig` | `error-path: Receipt.serialize` | present | present |
| `packages/quickpack/src/receipt.zig` | `error-path: Receipt.upsert` | present | present |
| `packages/quickpack/src/receipt.zig` | `receipt: round-trip serialize/parse and fail-closed validation` | present | present |
| `packages/quickpack/src/recipe.zig` | `#415 (Test 5): presence agreement across quickdevice, devmatch.MatchProfile, and qpk OwnedHostProbe` | present | present |
| `packages/quickpack/src/runner.zig` | `error-path: runBuildCommand, runBuildWithDeclaration` | present | present |
| `packages/quickpack/src/runtime.zig` | `error-path: preflightUseDestinations` | present | present |
| `packages/quickpack/src/runtime.zig` | `runtime: state record emits LIB_SUBDIR from single layout owner (#502)` | present | present |
| `packages/quickpack/src/scanner.zig` | `#362: detectNativeBinaryMagic and scanPath flag Unix ar static archives (.a) and WebAssembly (.wasm)` | present | present |
| `packages/quickpack/src/scanner.zig` | `quickpack.scanner (#1315): isValidSharedLibraryBytes enforces MH_DYLIB and non-PIE ET_DYN` | present | present |
| `packages/quickpack/src/scanner.zig` | `quickpack.scanner (#692 h): isGitHookOrConfig uses realpath for hook reached via non-.git parent alias` | present | present |
| `packages/quickpack/src/scanner.zig` | `quickpack.scanner: Zig eval/exec methods are not dynamic-eval findings, other languages still flagged` | present | present |
| `packages/quickpack/src/scanner.zig` | `quickpack.scanner: extended rules (pipe variants, base64 -D, exec, subprocess, build/Child, spaced trust_remote_code)` | present | present |
| `packages/quickpack/src/scanner.zig` | `quickpack.scanner: nonexistent target, symlinks, FIFO, spoofed weights, NUL in text, >2 MiB padding, and .git/hooks` | present | present |
| `packages/quickpack/src/scanner.zig` | `quickpack.scanner: verified NativeTrust, 64-bit Fat Mach-O, and U+061C bidi` | present | present |
| `packages/quickpack/src/scanner.zig` | `scanner: tokenizer vocab data exempts trojan-bidi-unicode only, keeps shell/code rules active (#1456)` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store (#1086): Opened outcomes and verifyLockedDigest classify missing, wrong_type, unreadable, mismatch` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store (#586): runtimeLibraries write and verify modes preserve exact flat library names across entries` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store (#589): verifyGenerationKinds filters by kind and verifyRuntimeLibrariesTrusted records exact real paths` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: Store.open closes intermediate project fd (no fd leak)` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: dep_manifest refuses oversize quickpack.yaml and .quickpack-adapted.yaml at cap+1` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: generateNotices refuses oversize LICENSE and NOTICE at cap+1` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: in-package symlink stays legal, escaping symlink refused by verifyGeneration` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: missing package folder policy` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: openBeneath refuses dot, dotdot, empty, and empty-segment rel paths` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: parser refuses every non-canonical install_path` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: preserveMonorepoAttribution refuses oversize LICENSE at cap+1 without copying` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: readFdAlloc and readRegular refuse oversize at cap+1 without truncation` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: runtimeLibraries and verifyGeneration handle empty lock with absent store and fail closed otherwise` | present | present |
| `packages/quickpack/src/store_tests.zig` | `store: symlinked store components give PathEscape and no outside text` | present | present |
| `packages/quickpack/src/tests.zig` | `#1315: cross-OS install, wiring, runtimeLibraries, verify, and qpk run use target OS never host` | present | present |
| `packages/quickpack/src/tests.zig` | `#1315: transactional install wires Linux kernel and backend .so using target OS while standalone never writes flat dirs (kills N2)` | present | present |
| `packages/quickpack/src/tests.zig` | `#1315: unrelated overlay or consumer endpoint does not turn heuristic adapter library into required output` | present | present |
| `packages/quickpack/src/tests.zig` | `#1398: preflight mixed-section guard and installDepWithOptions offline guard fail closed with StoreMiss` | present | present |
| `packages/quickpack/src/tests.zig` | `#306 slice A: qpk local overlay enforces narrow-only capacities while --device preserves profile_path planning` | present | present |
| `packages/quickpack/src/tests.zig` | `#390: subdir SemVer resolution accepts only package-scoped tags and ignores root tags` | present | present |
| `packages/quickpack/src/tests.zig` | `#412/#413: resolution.checkFingerprint validates section fingerprint and detects drift` | present | present |
| `packages/quickpack/src/tests.zig` | `#419: generateNotices summary table shows 16 hex digits after sha256-tree-v2 prefix` | present | present |
| `packages/quickpack/src/tests.zig` | `#437 + #273: license SPDX scan fails closed when directory nesting exceeds depth 64` | present | present |
| `packages/quickpack/src/tests.zig` | `#466 (P13): gc pin marker is <slot>/.pin outside hashed store and survives rollback` | present | present |
| `packages/quickpack/src/tests.zig` | `#466 F-P21: backend library names share one rule; unloadable refused, helpers still wired` | present | present |
| `packages/quickpack/src/tests.zig` | `#466 F-P26: missing Manifest.version is null and consumer SemVer range against versionless path dep is refused` | present | present |
| `packages/quickpack/src/tests.zig` | `#466 P19: root license_policy change invalidates retained roots on filtered install and remove` | present | present |
| `packages/quickpack/src/tests.zig` | `#466 P20: LockEntry.displayVersionAlloc routes through effectiveManifestNoIo and does not fall back on symlinked adapted manifest` | present | present |
| `packages/quickpack/src/tests.zig` | `#496 (M11): recipe.detectHostProbeWithIoAlloc reads QPK_DEVICE from typed target env` | present | present |
| `packages/quickpack/src/tests.zig` | `#496: adapter.zig Cargo staticlib flag and parseZigZon .name safety and non-struct root` | present | present |
| `packages/quickpack/src/tests.zig` | `#496: license.zig Cargo license-file/workspace inheritance, Cargo.toml finding path, and non-string package.json license` | present | present |
| `packages/quickpack/src/tests.zig` | `#496: patcher.zig R9 rule id on TooLarge and CR before tab in parseHeaderPath` | present | present |
| `packages/quickpack/src/tests.zig` | `#496: toml.zig exact depth boundary (32/33) and UTF-8 validation` | present | present |
| `packages/quickpack/src/tests.zig` | `#53: failed standalone reinstall preserves prior install tree on mid-way and commit failure` | present | present |
| `packages/quickpack/src/tests.zig` | `#53: multi-lib kernel flat wiring is transactional-only with zero mixed files on failure` | present | present |
| `packages/quickpack/src/tests.zig` | `#620 (Test 2): parseDeviceProfileYamlAt matches parseCompleteProfile field-by-field` | present | present |
| `packages/quickpack/src/tests.zig` | `#741: qpk run fails closed with LegacyLockfile on empty v1/v2 quickpack.lock` | present | present |
| `packages/quickpack/src/tests.zig` | `#749: files: shape fetches 64-hex rev and symbolic ref from SHA-256 git repo` | present | present |
| `packages/quickpack/src/tests.zig` | `#775: backend:* shorthands refuse non-backend kinds and allow YAML files/entrypoints overrides` | present | present |
| `packages/quickpack/src/tests.zig` | `#787 PR 2b: backend:cuda shorthand populates files and entrypoints and root quickpack.yaml has no subdir backends` | present | present |
| `packages/quickpack/src/tests.zig` | `#787: manifest {ext} library path resolves to host dynamicLibSuffix for cpu and fallback endpoints` | present | present |
| `packages/quickpack/src/tests.zig` | `#822: declared profile without endpoints: settles to cpu when provided and refuses before staging otherwise` | present | present |
| `packages/quickpack/src/tests.zig` | `#826 S1: manifestProvidedBackendsAlloc unions named entrypoints, top-level endpoints, and backends deps without widening` | present | present |
| `packages/quickpack/src/tests.zig` | `#953 R5: profileOsName and profileArchName refuse .unknown without host fallback` | present | present |
| `packages/quickpack/src/tests.zig` | `#953 §1: DependencyTargetUnsupported fires directly after expectOnly even with invalid kind` | present | present |
| `packages/quickpack/src/tests.zig` | `#953 §7.4 & §7.10: sectionFor selects triple without .quickpack/, and rollback works on multi-section metal+cpu locks` | present | present |
| `packages/quickpack/src/tests.zig` | `#953: dep target: refused, triple-only Lock v4 sections, earlier-v4 policy, drift, permits, and F4/D2(a) guards` | present | present |
| `packages/quickpack/src/tests.zig` | `#966: clearProject refuses symlinked .quickpack before touching journal, and removes real store cleanly` | present | present |
| `packages/quickpack/src/tests.zig` | `#976: mode-000 live dir refuses Generation.open (IoFailed), allows openScanView, and triggers RecoveryRequired on pending discard` | present | present |
| `packages/quickpack/src/tests.zig` | `PG-0Q (#587): no shipped consumer quickpack.yaml declares quickmetal backend dependency` | present | present |
| `packages/quickpack/src/tests.zig` | `VL-E1 R21 + #366/#826 S1c/S1d: elevating ./quickdevice.yaml refused, narrowing overlay applies with note, --device quickdevice.yaml refused, and quickterm picker` | present | present |
| `packages/quickpack/src/tests.zig` | `adapter (#453 + M18): exact crate-type parsing via toml.zig and std.zon build.zig.zon parsing` | present | present |
| `packages/quickpack/src/tests.zig` | `baseIdentityDigest matches installer effectiveAdapter precedence and extra_deps total order` | present | present |
| `packages/quickpack/src/tests.zig` | `declaration: QPK_RUNTIME_LIB is reserved against recipe env overrides (R4/D5)` | present | present |
| `packages/quickpack/src/tests.zig` | `fsopen (#451): recipe.loadFromFile and loadDeviceProfileFile refuse FIFO without blocking` | present | present |
| `packages/quickpack/src/tests.zig` | `license (#453): Cargo.toml workspace inheritance, pyproject.toml, and malformed TOML fail closed` | present | present |
| `packages/quickpack/src/tests.zig` | `license (#463): unparseable or oversized quickpack.yaml/.quickpack-adapted.yaml fails closed` | present | present |
| `packages/quickpack/src/tests.zig` | `license-gate (#273): accounting invariant returns LicenseAccountingMismatch when an outcome is dropped` | present | present |
| `packages/quickpack/src/tests.zig` | `license-gate (#273): declaredLicense reads root only and fails on unreadable root file` | present | present |
| `packages/quickpack/src/tests.zig` | `license-gate (#273): fault-injecting reader fails at open, first chunk, and middle chunk -> refused` | present | present |
| `packages/quickpack/src/tests.zig` | `license-gate (#273): single-pass ASCII, UTF-16LE, UTF-16BE chunk-boundary overlap and 4 KiB line limit` | present | present |
| `packages/quickpack/src/tests.zig` | `listing cache and selectSharedTag ignore HEAD and refs/heads/* lines` | present | present |
| `packages/quickpack/src/tests.zig` | `lockreader-class DRIFT: installTransactional refuses malformed quickpack.lock with LockfileMalformed` | present | present |
| `packages/quickpack/src/tests.zig` | `lockreader-class DRIFT: rollback refuses malformed history-slot lock with LockfileMalformed` | present | present |
| `packages/quickpack/src/tests.zig` | `manifest: isValidHostMetalBackendRev single owner accepts main and full SHAs only` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk publication class (T12): sweepTrash deletes only .trash-* (including mode-000 subdirs without following symlinks)` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk publication class (T13 & setCurrent): clearProject edge cases and setCurrent temp cleanup` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk publication class (T7): post-rename fsync fault in setPin returns .committed with error and useVersion does not switch current` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk-base-inputs-v1: invariance, sensitivity, default omission, and tag round-trip` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk-tag-verify: Expected requires 40- or 64-hex commit SHA and lowercases` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk-tag-verify: HEAD is exact-only and never falls back to refs/tags/HEAD or refs/heads/HEAD` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk-tag-verify: full-SHA rev naming annotated tag object is refused with RevNotCommit` | present | present |
| `packages/quickpack/src/tests.zig` | `qpk-tag-verify: resolveGitRefFromListing follows git rule order and enforces D1 refusals` | present | present |
| `packages/quickpack/src/tests.zig` | `qsyaml: all shipped manifests, recipes, adapters, and locks decode cleanly` | present | present |
| `packages/quickpack/src/tests.zig` | `qsyaml: lockfile golden key parity (v1, v2 & v3) and N1 null/absent/value contract` | present | present |
| `packages/quickpack/src/tests.zig` | `qsyaml: strict manifest, adapter, and recipe decoding (D3, D7, M01/M05/M06/M07/M11/M13/R17)` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack (#1274): resolveBuildCommand precedence, argv vs shell, per-OS maps, and qpk-build-v4 hashing` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack (#1456): optional weights skipped by default, selective install --weight (root & model), uninstall + store reclaim` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.activation: ScanView preserves refused live store while Generation.open fails and pending+refused returns RecoveryRequired (T3b/T3c)` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.activation: durable fsync ordering, Generation outcomes (P02/P03), and verified recovery` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.activation: hasPendingRecovery handles missing, regular, symlink, FIFO, and non-dir history` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.activation: journalPathBelowHistory normalizes project, absolute runtime, and realpath forms and rejects escapes` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.adapter: Makefile auto-detects as make` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.adapter: ROCm/plasm inline adapter, endpoints filter, and YAML round-trip` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.adapter: auto-detect Rust/CMake/Zig/HF, overlay + shim + extra_deps, endpoint mismatch, and lockfile round-trip` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.adapter: paranoid scanner blocks hostile Cargo build.rs, CMakeLists.txt, and Makefile` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.approval: R26 runtimeDigest binds commit SHA, repo, and version` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.device: quickdevice.yaml capability schema, attested features, and capabilities key refusal` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.entrypoints (#786): consumer specific override with dep.build_cmd agrees across build, install scan, and qpk run` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.entrypoints (#786): install scan, build command, and qpk run agree when package endpoint beats consumer default` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.entrypoints (#786): selectBuildCommand follows canonical entrypoint precedence` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.entrypoints: dep manifest loading, consumer overrides, and build selection fallback` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.entrypoints: hierarchical resolution (exact -> prefix -> default) and validation` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.env (ENV-D3 V8): QUICKSILVER_ENDPOINT wins over inherited QPK_ENDPOINT and deleted env knobs are no-ops` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.fetcher: R24 hf LFS oid verification, empty-tree refusal, commit persistence, and lock resolution` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.fetcher: R24 single-owner pin rule refuses moving refs, unpinned locks, and floating defaults` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.fetcher: sha256Path covers symlinks, nested .git, file modes, depth limit, and unreadable entries` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.fetcher: verifyGeneration enforces full commit SHA via validateLockedPin` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.fetcher: wildcard glob matching` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.fetcher: writeNoticesFile refuses symlink target, symlinked parent dir, and non-regular files` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.generation: P04 and P05 retain displaced history slot after post-commit and post-swap failures` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license (#1018): mlx-serve LICENSE+LICENSE-APACHE-2.0+NOTICE fingerprints MIT, synthesizes MIT AND Apache-2.0, and deduplicates Attribution without Apache boilerplate` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license (#1021 R2): policy rules parse through SpdxParser (tab-separated WITH matches; compound policy entry refused)` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license (#1021): SPDX expression parser honors parens, AND>OR precedence, WITH exceptions, and fails closed` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license (R2): Rust crate with LICENSE + LICENSE-MIT + LICENSE-APACHE stays MIT OR Apache-2.0, unparseable deny reason, and (C)/comment copyright attribution` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license: SPDX detection, fail-closed GPL/AGPL/mixed-header/missing blocks, allowlist & check:false overrides` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license: deterministic THIRD_PARTY_NOTICES.md generation and publish tag computation` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license: dual LICENSE files, ecosystem manifests, deny/allow precedence, wildcard and allow_unknown policies, and adapt denial` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.license: post-adapter tree check (shim + synthesized manifest), lock license, and adapted notices` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.manifest: path traversal, git argument-injection, endpoint, and C identifier validators` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.manifest: shorthand specs (Metal and rejected AMD shortcuts) and YAML lockfile round-trip` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.manifest: strict field types, cross-section duplicate deps, and multi-segment/default precedence` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.monorepo: archive limits fail closed before staging and inner staging dirs are 0700` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.monorepo: default archive limits install repositories above 4096 entries` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.monorepo: extract synthetic monorepo subdir cleanly, block symlink escape & hostile payload` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.monorepo: shorthand //subdir parsing and strict path-traversal rejection` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.monorepo: subdir and version in quickpack.yaml and quickpack.lock round-trip` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.patcher: fail-closed rejection of path traversal, hostile shell payload, and GPL injection` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.patcher: unified diff + replace overlay, post-patch SHA-256 lockfile round-trip & verify` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.release: 36-case matrix and 17 oracle extras via releaseInputError` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.release: validatePublishLock enforces pin, manifest match, and non-endpoint coverage` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.runner: qpk run exports dep env and entrypoints only for dependencies matching active endpoint` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.scanner: paranoid detection of pipe-to-shell, pickle, secrets, and trojan bidi` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.semver: SemVer 2.0 parsing, precedence, and npm-style version ranges` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.semver: deterministic monorepo & root git tag selection from ls-remote` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.transitive: 3-package DAG, diamond match, diamond conflict, 2-node cycle, and lockfile round-trip` | present | present |
| `packages/quickpack/src/tests.zig` | `quickpack.yaml: parse sections, nested maps, sequences, JSON flow, comments, and round-trip` | present | present |
| `packages/quickpack/src/tests.zig` | `runtime.resolve: checkAllAllocationFailures on V29 directory QUICKSILVER_LIB has no double-free or leak` | present | present |
| `packages/quickpack/src/tests.zig` | `runtime.resolve: shared vector table parity (packages/quickpack/testdata/runtime-resolve.tsv)` | present | present |
| `packages/quickpack/src/tests.zig` | `runtime: checkToolchainPin enforces manifest toolchain.quicksilver before build/link (M5/N3)` | present | present |
| `packages/quickpack/src/tests.zig` | `slot-identity PR2 Group 6: full-SHA hf pin survives v2->v3 migration via local hf_api_base` | present | present |
| `packages/quickpack/src/tests.zig` | `slot-identity PR2: Decision 10 version+rev/tag parse refusals, semver listing helpers, and v3 suffix check` | present | present |
| `packages/quickpack/src/tests.zig` | `toml (#453): single owner parser handles sections, arrays, inline tables, escapes, and refuses invalid/unsupported forms` | present | present |
| `packages/quickpack/src/tests.zig` | `unknown-device prompt: non-TTY refuses with list+commands, TTY picks row 2 without saving, matching precedes unsupported` | present | present |
| `packages/quickpack/src/tools.zig` | `error-path: resolveExecutableAlloc` | present | present |
| `packages/quickpack/src/tools.zig` | `error-path: spawnAndRun` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `#496 (#615 L6): runtime install refuses unapproved floating ref with BuildApprovalRequired and mismatched SHA with CommitMismatch` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `runtime (#614): runtime install succeeds on repo content containing scanner.zig while third-party package is still refused` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (#504): real curl sends HF_TOKEN via -K - stdin to loopback HTTP server across revision, tree, and file download` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (B1): failure prints last 8 KiB tail of stderr (20 KiB + FINAL-ERROR) and build_dep inherits stdout/stderr` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (T1, T2, #504): HF fetch passes HF_TOKEN only via -K - stdin, never argv or env; url_download refuses http and never leaks HF_TOKEN` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (T2): classifyCurlUrl enforces https-only except loopback 127.0.0.1` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (T3, I2): untrusted git rows enforce -c flags, GIT_TERMINAL_PROMPT=0, GIT_CEILING_DIRECTORIES, and per-tool env allowlist` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (T5, T7): Exited(3), Signaled(SIGTERM), ToolNotFound, OutputTooLarge, and TimedOut` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (T6): streaming tar_list accepts 1,000,000 entries (>16 MiB) and refuses max_entries + 1 with ArchiveTooLarge` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (TL-2 T4): runtime install routes git and zig build through tools.zig with scrubbed .build env, ZIG_GLOBAL_CACHE_DIR, and Zig lib copy` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (TL-2 T8): runner maps signals to 128+sig and script_env is refused on non-script rows` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (TL-2): build_dep sets GIT_TERMINAL_PROMPT=0` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (TL-2): deadline timeout kills child process group including background grandchildren` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (TL-2): git_publish hardening and openBatch truncated/garbled refusal plus large-blob streaming` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (TL-2): openBatch deinit without finish kills child and background grandchild process group` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools (git-meta I2, #516): build_dep appends git hardening after user GIT_CONFIG_*, sets GIT_CEILING_DIRECTORIES, strips HF_TOKEN, and blocks bare-repo fsmonitor` | present | present |
| `packages/quickpack/src/tools_tests.zig` | `tools: buildCurlAuthConfig escapes quotes/backslashes and rejects control/oversize tokens` | present | present |
| `packages/quickpack/src/tree_walk.zig` | `error-path: walk` | present | present |
| `packages/quickpack/test/stage_e4_test.zig` | `E4 (#905): staged backend:metal and all manifest files: stages build from git archive HEAD` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant (#395): safetensors constants and dtype facts match quickformats single owner` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.awq (#1149): searchAwqScales(.fp16) rejects overflowing scale candidates via IEEE inf` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.bit_alloc: upgrades highest marginal loss/byte layer within budget` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.converter (#1149): GGUF --format fp16 uses IEEE f32->f16 and keeps non-2D source dtype` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.converter (#1149): GGUF --format fp32 full-precision recipe, round-trip, and non-2D source preservation` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.converter (#370): validateConvertOptions refuses --plan for .gguf output` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.converter (#400): fp16/bf16 format override and plan decisions convert F32 tensors and match buildQuantPlan` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.converter: FP8 and F64 Safetensors tensors are rejected, never treated as integers` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.converter: GGUF conversion fails closed on 0-D, >4-D, and non-float tensors` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.converter: InspectSummary.estimateBytes delegates to plans.estimateTensorBytes` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.decode_integration: WeightPlan.fromSafetensors via quicksilver SafetensorsFile` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.gptq_awq: Hessian Cholesky GPTQ and AWQ scale search improve output MSE` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.io: Safetensors v1 writer round-trip + end-to-end GGUF and Safetensors conversion` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.json: std.json.Stringify.encodeJsonString matches legacy escaper byte-for-byte across all 256 bytes` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.metrics_plans: KLD/JSD/Perplexity evaluators and all 9 plans` | present | present |
| `packages/quickquant/src/tests.zig` | `quickquant.repack: cross-format conversion with ErrorMetrics (GGUF Q4_K -> HINT4L, FP8 -> NVFP4, AWQ -> MLX Q4)` | present | present |
| `packages/quickserve/src/engine_host.zig` | `copyVerdictWhyToHost is idempotent on exact and partial aliased thread-local slices (#918)` | present | present |
| `packages/quickserve/src/quicktok_tests.zig` | `quickserve+quicktok: #1163 reasoning_content split on special </think> token (non-stream + stream parity)` | present | present |
| `packages/quickserve/src/quicktok_tests.zig` | `quickserve+quicktok: D5/D6 /v1/completions injection guard, D10 /v1/chat/completions, and arbitrary + {% generation %} templates` | present | present |
| `packages/quickserve/src/quicktok_tests.zig` | `quickserve+quicktok: P6 stateful DecodeStream strips Metaspace leading space and reassembles ByteFallback emoji in SSE and non-streaming` | present | present |
| `packages/quickserve/src/quicktok_tests.zig` | `quickserve+quicktok: model without think pair preserves delta.content empty string on held logprob SSE chunks` | present | present |
| `packages/quickserve/src/quicktok_tests.zig` | `quickserve+quicktok: non-assistant reasoning_content and reasoning are dropped on role-agnostic templates` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `#1028: qsrv memory budget precedence, narrow-only device alloc_ceiling clamp, and startup log` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `#987: serve.engine_options resolves only explicit ./ or ../ prefixes (no key-suffix guessing) and recipe show prints canonical absolute path` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 B1: builtin engine loads embedded Quicksilver recipes from an empty temp dir (no ./recipes), and project ./recipes still overrides` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 B1b: every build-time embedded builtin recipe loads through quickdevice.loadRecipesWithBuffers and validates serve: cleanly` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 B2: recipe show tracks engine_options provenance per top-level key across recipe chain and --engine-options flag` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 B3: --use-generation-config layers per-field default < generation_config < recipe < flag and reports exact sources` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 R11-layout: quickdevice loader reads only recipes/<backend>/, skips loose schema-1 files & non-backend dirs, and reports skips in recipe show (text and --json)` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 R4-dir: relative *_dir path accepts existing directory and refuses missing directory or symlink` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 T1 & T2 & T9: recipe sets context on matching device only, flags beat recipe, settings_json stays empty, R6 no-match root mismatches, canonical startup line lists variants` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 T10: resolveProjectBackend falls back to builtin backends outside qpk project, prompts+saves on BackendChoiceNeeded, and preserves chosen device_id on 2 same-backend GPUs` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 T3: unknown serve key, api_key, engine_settings, settings_json, recipe.name, folder/endpoint mismatch, and missing R4 relative path are refused` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 T4 & T5 & T6: --variant long-context, VariantNotFound lists variants, project extends package recipe, path identity --recipe/QSRV_RECIPE + AmbiguousRecipeName, and qsrv recipe show --json` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 T7 & T8: forced recipe enforces attested nax, interactive 2-section picker asks every time with compatible first and incompatible second, and non-TTY auto-selects without blocking` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 double-free guard: malformed --engine-options and --defaults with matching @variant fail cleanly without double free` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 forced+variant: --recipe / QSRV_RECIPE combined with --variant fails closed` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 probe-options: resolveProjectBackend forwards probe_options (overlay_path and home ~/.quickdevice/device.yaml)` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 project-overrides-package: project file overrides package/embedded recipe (same or different bytes), startup & show name source, intra-project dup stays DuplicateEntry` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S4 vocab-bound: validateResolvedAgainstVocab refuses resolved top_k above model vocab_size with exact source` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `S5 (#825): every shipped recipe in recipes/<backend>/ loads in qsrv with path identity, matches probe-shaped hosts, and every engine_options key has an engine reader` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `optional weight prompt (#1456): recipe serve.weight disambiguates, prompts with size on TTY, refuses non-TTY, and picks from optional catalog` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `qpk model engine lookup (#1455): 0, 1, >1 models on and off a terminal, root kind:model, explicit builtin override, and no persistence` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `qpk weight lookup (#1455): 0, 1, and >1 weight packages on and off a terminal, explicit name/path, and no persistence` | present | present |
| `packages/quickserve/src/recipe_tests.zig` | `serve.weight (#1456): schema parsing, inheritance across recipe chains, invalid name refusal, and trace` | present | present |
| `packages/quickserve/src/tests.zig` | `#1028: EngineHost.open refuses over-budget model via load_bytes BEFORE calling table.open` | present | present |
| `packages/quickserve/src/tests.zig` | `#1028: EngineHost.openDynamic narrows qs_ext_set_memory_budget BEFORE table.open and resets on error/close` | present | present |
| `packages/quickserve/src/tests.zig` | `#1413: FakeEngineState.setMode blocks until active worker job is idle` | present | present |
| `packages/quickserve/src/tests.zig` | `#1413: overflow_burst passes 100/100 under forced slow engine and 100/100 under forced slow reader` | present | present |
| `packages/quickserve/src/tests.zig` | `#1413: source gate forbids bare mode mutations outside FakeEngineState.setMode` | present | present |
| `packages/quickserve/src/tests.zig` | `Q05 + engine_host: openDynamic copies verdict.why into host memory, preflights with checkLoadable, and never dlcloses` | present | present |
| `packages/quickserve/src/tests.zig` | `bench.loadWorkloads: enforces SHA256SUMS, missing files, path safety, and greedy temperature=0` | present | present |
| `packages/quickserve/src/tests.zig` | `bench.runBench: --warmup full\|short\|none and incremental streaming row flush with text_sha256` | present | present |
| `packages/quickserve/src/tests.zig` | `bench.runBench: cold cache hint, warmup unmeasured, HTTP prompt-token parity, cached_tokens refusal, and harness text_sha256` | present | present |
| `packages/quickserve/src/tests.zig` | `cli: parseCommand dispatches qsrv bench flags and rejects missing/HTTP-only flags` | present | present |
| `packages/quickserve/src/tests.zig` | `cli: parses valid flags and rejects invalid/duplicate/missing flags` | present | present |
| `packages/quickserve/src/tests.zig` | `diag: 600-byte open refusal prints whole, 5000-byte refusal prints cut with '~', and D7 open-only info logs` | present | present |
| `packages/quickserve/src/tests.zig` | `diag: HTTP StepClock verifies exact ttft_s/prefill_tok_s/decode_tok_s/wall_s on non-stream and streamed completion` | present | present |
| `packages/quickserve/src/tests.zig` | `diag: HTTP request lines for stop, failed, overflow, disconnected, pre-submit refusal (no line), Stats overwrite, and concurrent writes` | present | present |
| `packages/quickserve/src/tests.zig` | `diag: columns math, edge cases (-), copyTruncated (~), startup report, and macOS footprint` | present | present |
| `packages/quickserve/src/tests.zig` | `diag: server-side decode errors log finish=failed (never disconnected) for both streamed and non-streamed requests` | present | present |
| `packages/quickserve/src/tests.zig` | `engine_host: rejects invalid ABI version and size` | present | present |
| `packages/quickserve/src/tests.zig` | `generation_config: --use-generation-config CLI flag, fsopen loader, bounds, do_sample=false, and HTTP defaults/override` | present | present |
| `packages/quickserve/src/tests.zig` | `http: /health, /v1/models, /v1/completions non-streaming, sampling params, echo, logprobs` | present | present |
| `packages/quickserve/src/tests.zig` | `http: /v1/chat/completions host-owned ChatTemplate (sampling, SSE, non-streaming stop/overflow/fail, 501 unavailable)` | present | present |
| `packages/quickserve/src/tests.zig` | `http: /v1/chat/completions maps tools presence to ChatTemplate has_tools` | present | present |
| `packages/quickserve/src/tests.zig` | `http: L1 edge cases (short Content-Length, Expect 417, duplicate Auth, seed u64, bounds, TokenizerOverflow 400)` | present | present |
| `packages/quickserve/src/tests.zig` | `http: SSE client disconnect cancels active generation on /v1/completions and /v1/chat/completions` | present | present |
| `packages/quickserve/src/tests.zig` | `http: SSE streaming with logprobs emits token_logprobs and top_logprobs` | present | present |
| `packages/quickserve/src/tests.zig` | `http: SSE streaming with split UTF-8, stop sequence, and stream_options.include_usage` | present | present |
| `packages/quickserve/src/tests.zig` | `http: capability refusal, busy 429, and Bearer api-key auth` | present | present |
| `packages/quickserve/src/tests.zig` | `http: concurrent streaming requests and mid-stream disconnect cancellation (TSan-safe)` | present | present |
| `packages/quickserve/src/tests.zig` | `http: max_connections returns 503, idle keep-alive and in-flight shutdown drain cleanly, 431 valid JSON` | present | present |
| `packages/quickserve/src/tests.zig` | `http: ring overflow fails closed (500 non-streaming, error finish_reason on SSE)` | present | present |
| `packages/quickserve/src/tests.zig` | `quickserve (#962): sendRawHttp checkAllAllocationFailures has no leak` | present | present |
| `packages/quickserve/src/tests.zig` | `quickserve.constants: USAGE, defaults, top_logprobs cap, and bound error messages stay in sync with owner constants` | present | present |
| `packages/quickserve/src/tests.zig` | `stop: collectNonStreaming and drainStream cancel and drain engine before ActiveGeneration.deinit` | present | present |
| `packages/quickserve/src/tests.zig` | `stream_bridge: requestCancel causes Sink.event to return .stop` | present | present |
| `packages/quickserve/src/tests.zig` | `stream_bridge: ring overflow returns Action.stop without blocking` | present | present |
| `packages/quickserve/src/tests.zig` | `tokenizer: encodeAlloc returns TokenizerOverflow cleanly without double-free` | present | present |
| `packages/quickserve/src/tests.zig` | `tokenizer: host owns encode policy (D5/D6), DecodeStream (P6), and EngineHost exposes no text hooks (D7)` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.token_stream: SpscTokenRing wrap-around, full, empty, and reset` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.token_stream: SpscTokenRing.len wraparound clamp and Utf8StreamBuffer.push OOM rollback` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.token_stream: StopSequenceMatcher holds partial prefix and detects split stop` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.token_stream: Utf8StreamBuffer holds split 4-byte emoji across 3 pushes` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.token_stream: formatSseDelta escapes JSON and formats OpenAI chunks` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.transfer_ring: double and triple-buffered zero-alloc staging lifecycle` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.weight_stream (#395): unused ShardIndex and IndexError stay deleted` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.weight_stream: HotSlabCache deterministic LRU, pinning, and evictToFit` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.weight_stream: HotSlabCache non-destructive pinned overflow, pin_count saturation, and maxInt overflow safety` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.weight_stream: LayerPrefetchPlan madvise and WindowStreamer prefetch/evict window` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.weight_stream: duplicate layer rejection, protected pre-check, disjoint evict/prefetch, and OOM safety` | present | present |
| `packages/quickstream/src/tests.zig` | `quickstream.weight_stream: inward MADV_DONTNEED vs outward MADV_WILLNEED page alignment` | present | present |
| `packages/quickterm/src/tests.zig` | `quickterm (#826 S1d golden): qpk backend menu and qsrv recipe menu share exact layout and canonical status-line format` | present | present |
| `packages/quickterm/src/tests.zig` | `quickterm: formatStatusLine prints chain, values count, and available variants` | present | present |
| `packages/quickterm/src/tests.zig` | `quickterm: readChoiceOptional with null default rejects empty Enter and requires explicit number` | present | present |
| `packages/quickterm/src/tests.zig` | `quickterm: renderChoices and readChoice support 2 sections, unavailable items, re-prompt, and non-TTY auto-select` | present | present |
| `packages/quicktok/src/golden_tests.zig` | `quicktok golden: full Unicode sweep, D10 refusals, and real HF model replay` | present | present |
| `packages/quicktok/src/tests.zig` | `quicktok: D10 single-owner normalizer, unrestricted Jinja2 + {% generation %}, limits, fsopen discovery, and concurrent render` | present | present |
| `packages/quicktok/src/tests.zig` | `quicktok: DecodeStream returns DecodeFailed on prefix mismatch (InvalidPrefix)` | present | present |
| `packages/quicktok/src/tests.zig` | `quicktok: encode modes (D5/D6), no_truncation/no_padding, UTF-8 check, fsopen, DecodeStream (P6), TSAN concurrency` | present | present |
| `packages/quicktok/src/tests.zig` | `quicktok: loader refuses unsupported model, normalizer, pre_tokenizer, decoder, and post_processor` | present | present |
| `packages/quicktok/src/tests.zig` | `quicktok: template with {%- generation -%} inside loop, tools, effort, and tool-result sorting renders cleanly` | present | present |
| `packages/quicktok/src/tests.zig` | `quicktok: tokenToId, DecodeStream.reset, and multi-turn reasoning_content normalization (#1163)` | present | present |
| `packages/quicktok/src/tests.zig` | `quicktok: utf8LossyAlloc maximal-subpart replacement matches WHATWG / Rust` | present | present |
| `scripts/ci/gpu-test-runner-fixture.zig` | `fail` | present | present |
| `scripts/ci/gpu-test-runner-fixture.zig` | `leak` | present | present |
| `scripts/ci/gpu-test-runner-fixture.zig` | `log_err` | present | present |
| `scripts/ci/gpu-test-runner-fixture.zig` | `pass` | present | present |
| `scripts/ci/gpu-test-runner-fixture.zig` | `skip` | present | present |
| `scripts/qs_aot.zig` | `qs_aot: checkUniqueJobLibFilenames refuses duplicate (stable_stem, mode) collisions` | present | present |
| `scripts/qs_aot.zig` | `qs_aot: parseVerifyStdout conforms to metal_verify_record single-owner rules` | present | present |
| `scripts/qs_aot.zig` | `qs_aot: stableUnitStem and stableLibFilename are index-independent and unique across all metal_units` | present | present |
| `scripts/qs_aot.zig` | `qs_aot: writeUnitDump emits assembled LLM sources, compile flags, and entry points` | present | present |
| `src/abi_facts_tests.zig` | `KernelLanguage matches translated include/quicksilver_backend.h QsKernelLang bidirectionally` | present | present |
| `src/abi_facts_tests.zig` | `PG-V1 (#531, §8.1): QsBackendVTable, enums, init signature, and C ABI structs/constants match include/quicksilver_backend.h` | present | present |
| `src/abi_facts_tests.zig` | `abi-facts (#337): quicksilver.h, quicksilver_ext.h, and c_abi match Zig owners` | present | present |
| `src/abi_facts_tests.zig` | `abi-facts (#409 E08): quickengine.Reason owns finish-reason parity with quickengine.h and quickstream.FinishReason` | present | present |
| `src/abi_facts_tests.zig` | `abi-facts (#409 K30-K36): C headers and kernel source match single Zig owners` | present | present |
| `src/abi_facts_tests.zig` | `abi-facts (#962): collectManifests checkAllAllocationFailures has no leak` | present | present |
| `src/abi_facts_tests.zig` | `backend_catalog (#787): single-owner backend names match manifests, plugins, and registry` | present | present |
| `src/abi_facts_tests.zig` | `package versions agree with quickpack.yaml` | present | present |
| `src/abi_facts_tests.zig` | `§8.1: stricter C ABI signature checker rejects optionality, const, allowzero, sentinel, array, and pointee drift` | present | present |
| `src/backend/math_mode.zig` | `math_mode T1: MathMode omits relaxed and rejects reserved integer 2` | present | present |
| `src/backend/math_mode.zig` | `math_mode T1: MetalStd.langVer returns exact non-zero MTLLanguageVersion constants` | present | present |
| `src/backend/math_mode.zig` | `math_mode T1: fromOrder, resolveMode, groupMathMode, and pipelineMathMode` | present | present |
| `src/backend/math_mode.zig` | `math_mode T1: spec covers every (mode, target) pair and fails closed on non-Metal mlx_safe` | present | present |
| `src/backend/metal.zig` | `metal.compileMslWith: forwards declared unit lang_ver (or latched device version for custom kernels) and math_mode spec` | present | present |
| `src/backend/metal.zig` | `metal.copyH2D and copyD2H: reuse host_ptr and dst_len with zero qs_buffer_contents calls` | present | present |
| `src/backend/metal.zig` | `metal.deviceInfoFromObservation: shares QdObservation and capability.zig rules with quickdevice` | present | present |
| `src/backend/metal.zig` | `metal.staticUnitSha256: caches exact digest for static units and returns null for dynamic copies` | present | present |
| `src/backend/metal.zig` | `metal.streamCreateWith: forwards quickdevice supports_residency_sets and fails closed to 0` | present | present |
| `src/backend/rdna4_hsa.zig` | `rdna4_hsa: isSupportedRdna4Isa accepts GFX12 and rejects RDNA 1-3.5 / CDNA` | present | present |
| `src/c/objc_observe_grep_check.zig` | `fc-specialize scan: exceptions are exact paths, not directories or patterns` | present | present |
| `src/c/objc_observe_grep_check.zig` | `fc-specialize scan: no .m, .mm, or .swift file outside qs_metal.m and the listed tools creates functions or pipelines` | present | present |
| `src/c/objc_observe_grep_check.zig` | `fc-specialize scan: refuses Metal function lookup and pipeline creation fixtures` | present | present |
| `src/c/objc_observe_grep_check.zig` | `objc-observe-grep-check: all repo .m files outside qd_observe.m are clean` | present | present |
| `src/c/objc_observe_grep_check.zig` | `objc-observe-grep-check: refuses string-based ObjC dispatch and @available(macOS 26+) fixtures` | present | present |
| `src/cuda/tuning.zig` | `CUDA RMSNorm launch formula is purely recipe-driven (no chip-name gate, #296 D27 bug test 4)` | present | present |
| `src/cuda_driver_test.zig` | `CUDA driver: CommandBuffer lifecycle K01-K05 parity` | present | present |
| `src/cuda_driver_test.zig` | `CUDA driver: allocations, copies, and NVRTC compile work; commits refuse cleanly with UnsupportedOperation (D3)` | present | present |
| `src/cuda_mlx_test.zig` | `MLX-C RMSNorm BF16 optional weights` | present | present |
| `src/cuda_mlx_test.zig` | `MLX-C RMSNorm reaches CUDA and reads back after eval` | present | present |
| `src/cuda_ops_test.zig` | `CUDA BF16 RMSNorm rejects invalid weight and inline bindings before encoding` | present | present |
| `src/cuda_ops_test.zig` | `CUDA fusedGateUp SwiGLU and GeGLU across rows and tails` | present | present |
| `src/cuda_ops_test.zig` | `CUDA fusedGateUp rejects incompatible shapes, layouts and dtypes` | present | present |
| `src/cuda_ops_test.zig` | `high-level CUDA BF16 RMSNorm weighted and unweighted recipe boundaries` | present | present |
| `src/cuda_ops_test.zig` | `high-level CUDA RMSNorm weighted and unweighted tails` | present | present |
| `src/custom_kernel.zig` | `custom_kernel #1060: PRELUDE_MSL is verbatim Stock MLX utils() and seedPreludeMacros derives from it` | present | present |
| `src/custom_kernel.zig` | `custom_kernel CbC: checkDeclaredWriteInputs, generateSource signature, writtenInputsFromPipeline, and hashBytesExcludingSpans (#875)` | present | present |
| `src/custom_kernel.zig` | `isConstantInput boundary agrees between generated variant name and MSL address space` | present | present |
| `src/eager_v2_toggle_test.zig` | `ENV-O #740 fresh-process Device.initBackend scans QUICKSILVER_BACKEND_PATH` | present | present |
| `src/eager_v2_toggle_test.zig` | `PG-V1 T4: fake C plugin config conflict returns InvalidEnvValue without latching host` | present | present |
| `src/eager_v2_toggle_test.zig` | `PG-V1 T4: host latches eager_v2 ON and fake C plugin receives bit 0 through QsBackendConfig` | present | present |
| `src/eager_v2_toggle_test.zig` | `PG-V2a: host latchEagerV2 does not touch Metal C mirror` | present | present |
| `src/eager_v2_toggle_test.zig` | `T-TOGGLE-1 failed-init-no-latch` | present | present |
| `src/eager_v2_toggle_test.zig` | `T-TOGGLE-1 latch-off` | present | present |
| `src/eager_v2_toggle_test.zig` | `T-TOGGLE-1 latch-on` | present | present |
| `src/eager_v2_toggle_test.zig` | `T-TOGGLE-2 c-latch-off` | present | present |
| `src/eager_v2_toggle_test.zig` | `T-TOGGLE-2 c-latch-on` | present | present |
| `src/env_load_order_test.zig` | `ENV-O L1+L7: lastError then Context.init then discoverBackendsChecked loads plugin with zero failures` | present | present |
| `src/env_load_order_test.zig` | `ENV-O L2: getVTableChecked(.cuda) loads plugin on QUICKSILVER_BACKEND_PATH first call` | present | present |
| `src/env_load_order_test.zig` | `ENV-O L3-invalid: lookupRegistered(.hip) returns InvalidEnvValue on invalid env` | present | present |
| `src/env_load_order_test.zig` | `ENV-O L3: lookupRegistered(.hip) loads plugin on QUICKSILVER_BACKEND_PATH first call` | present | present |
| `src/env_load_order_test.zig` | `ENV-O L4: defaultOrder first call honors QUICKSILVER_MATH_ORDER=mlx` | present | present |
| `src/env_load_order_test.zig` | `ENV-O L5: invalid env fails Context.init then defaultOrder returns InvalidEnvValue without panic` | present | present |
| `src/env_load_order_test.zig` | `ENV-O L6: Device.initDefault twice with QS_EAGER_V2=1 succeeds with eager-v2 on` | present | present |
| `src/ext/llm.zig` | `ext.llm: every dispatched kernel literal matches quickgroup-llm or quickgroup-elem entries` | present | present |
| `src/ext/llm.zig` | `ext.llm: resolveGroupMathMode delegates to metal_units.llmUnitMathMode` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi (#428): qs_backend_load long path keeps non-empty diagnostic with filename in qs_ext_last_error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 01 qs_abi_version clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 02 qs_version_string clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 03 qs_ext_last_error reads without clearing` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 04 qs_ext_init_backend sets fresh error on invalid backend kind` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 05 qs_backend_load sets fresh error and records load failure (R12 / P2)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 06 qs_backend_discover clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 07 qs_backend_is_loaded clears on valid kind and sets error on invalid kind` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 08 qs_backend_name sets fresh error on invalid or unloaded backend` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 09 qs_ext_shutdown clears on success and sets Closed error on repeat` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 10 qs_ext_set_math_order clears on success and sets error on invalid value` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 11 qs_ext_get_math_order clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 12 qs_ext_arena_create sets fresh error on zero capacity and align-up overflow` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 13 qs_ext_arena_destroy clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 14 qs_ext_arena_reset clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 14b qs_ext_arena_reset reports execution failure after context fault (not Busy)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 15 qs_ext_arena_used sets fresh error on null handle` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 16 qs_ext_arena_high_water sets fresh error on null handle` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 17 qs_ext_graph_create clears stale error on success` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 18 qs_ext_graph_destroy clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 19 qs_ext_graph_cmd_count clears on valid handle and sets error on null` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 20 qs_ext_register_op sets error on null/invalid and clears on success` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 21 qs_ext_freeze clears on success and sets error when closed` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 22 qs_ext_has_op clears on valid name, rejects null, and fails Closed` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 23 qs_ext_invoke_op sets error on null/unfrozen/reserved/closed and clears on success` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 24 qs_ext_list_ops clears on success and sets error when closed` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 25 qs_ext_op_count clears on success, rejects null, and fails Closed` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 26 qs_mlx_fast_metal_kernel_set_write_mask validates handle/mask and clears stale error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 27 qs_ext_register_op and qs_ext_invoke_op enforce MAX_OP_INPUTS / MAX_OP_OUTPUTS (#785)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 28 qs_mlx_prewarm_pool clears stale error on budget 0 and explains every 0-byte failure (#396)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 29 qs_mlx_commit_residency clears stale error pre-init and commits when runtime is active (#396)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 30 qs_mlx_set_stream_cb_dispatches reports error pre-init and clears stale error when active (#396)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 31 qs_mlx_set_enable_tf32 / qs_mlx_get_enable_tf32 toggle, restore, and reject invalid values (#1369)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 32 qs_mlx_quantized_matmul_global_scale null and error contract` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 33 qs_mlx_array_writable_data null contract` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 34 qs_mlx_fast_metal_kernel_set_math_mode null and invalid contract` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: 35 qs_mlx_fast_gated_delta_update_states null and error contract` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: Busy qs_ext_shutdown leaves active mlx runtime untouched (kills s2)` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: mixed discovery dir loads valid CUDA plugin and isolates incomplete Metal plugin` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: qs_backend_load fails closed on invalid Metal plugin file with path and PluginLoadFailed in qs_ext_last_error` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: static cabi_error.auditExports covers all 25 exports` | present | present |
| `src/ext_cabi_tests.zig` | `ext_cabi: thread-local error isolation across threads` | present | present |
| `src/gpu_tests/attn.zig` | `gpu: quickgroup-attn BF16 QKV packed-page affine 4/8-bit KV f64 parity + planted control` | present | present |
| `src/gpu_tests/attn.zig` | `gpu: quickgroup-attn BF16 dense NAX SDPA f64 parity + 2-pass bit-exact handoff + non-causal kL<qL` | present | present |
| `src/gpu_tests/attn.zig` | `gpu: quickgroup-attn BF16 lane D=256 split-KV strided chain + verify tree + W=16 vs W=1 row invariance` | present | present |
| `src/gpu_tests/codec_edge_red.zig` | `gpu: #922 PR 1a D02: mlx_from_fp8(0x7F, 0xFF) returns stock MLX 0.33.0 +qNaN` | present | present |
| `src/gpu_tests/codec_edge_red.zig` | `gpu: #922 PR 1a D12: nax_int8 MXFP4 e8m0=254 refused at weight admission (PD5) and raw kernel yields +inf` | present | present |
| `src/gpu_tests/codec_edge_red.zig` | `gpu: #922 PR R A04/A01/A02/A11 red-first: sigmoid f16/strided-f32, SwiGLU, and GeGLU vs stock MLX 0.33.0` | present | present |
| `src/gpu_tests/codec_edge_red.zig` | `gpu: #922 PR R K02/K03/K06/K05 exact: argsort +-0/subnormals and argmax NaN order` | present | present |
| `src/gpu_tests/codec_edge_red.zig` | `gpu: #922 PR R P1/D14/D16 red-first: mlx_qqmm MXFP4 e8m0=0,1,2 FTZ and chooseE8M0 round-up` | present | present |
| `src/gpu_tests/common.zig` | `classifyFp32SubnormalProbe accepts pure ftz/ieee and fails closed on mixed behavior` | present | present |
| `src/gpu_tests/common.zig` | `requireRecordedHostFamily runs only on recorded chip family and skips all others` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #1328 bf16 zero-fptrunc ops.zig kernels (fill, elemwise, elemwise_bcast, gate_mul) edge bits` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #1369 part2 #10a conv_transpose3d stride-2 writes 8 phases directly` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #1369 part2 #10b conv3d pad_and_slice pads directly from strided input/weight` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #1369 part2 #14 isfinite/pad-edge/tile/sdpa-d48 dispatch 0 quickgroup-elem PSOs` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #1369 part2 #9 slice_update_add broadcasts size-1 axes as stride 0 (nd2)` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #1445 cross-dtype mlx_full and mlx_pad convert scalars in Stock GPU copy kernel` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #556 mlx_sin and mlx_cos accurate for large float and integer arguments` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 #1369 dynamic slice & dynamic slice update (Stock MLX route, all widths, strided, broadcast, 4D)` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice1 binary (qs_bin_bf16 unaligned/non-v8, qs_bin_f16, qs_bin_u32) exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice1 compare (bf16, f16, i32, u32, i64, u64, u8) broadcast exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice1 copy_strided_u64 (uint64 + int64) padded 3D transpose exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice1 isfinite (bf16, f16) contiguous + strided exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice1 unary (bf16, f16, i32, u32) contiguous + strided exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice2 arange (bf16, f16, i32, u32) + fill (u8, u16) exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice2 elem_slice_update (u8, u16, u32, u64) stepped + transposed upd exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice2 pad (u8, u64) strided constant + edge exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice2 where (u8, u16, u64) contiguous + 3-way broadcast exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice3b copy_into_slice (u8, u64) strided 3-way concat exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_slice3b tile (general u8/u16/u64 + vec16) padded/strided exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_tail arange (i8, i16, i64, u8, u16, u64) positive/negative/stepped exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_tail cum_axis_f32 (cumsum + cummax, all 4 reverse/inclusive modes, NaN/+-0 bits) exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_tail movement & tile (where_u32, pad_u32, tile_general_u32) exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_elem_tail unary_bool, logical_bool, isfinite_f32, cmp_f32, bin_bf16_bcast_v8 exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_copy cast all 7 dtype pairs bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_copy concat2 u8/u16/u32/vec16 bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_copy copyStrided u8/u16/u32 generic N-D bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_copy fill bf16/u32/f32 scalar and vec4/vec8/vec16 bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_copy takeAxisVec16Bf16 negative wrap and int32/uint32 OOB clamp bit-exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_layout concatAxis 3-way concat_place u8/u16/u32/vec16 bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_layout copyStrided bf16x4/nd_vec16/transpose_tiled/2d_u16/3d_u16 bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_layout elemwiseBroadcast 3D asymmetric bf16/f32 bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_layout sigmoid fast_lossless (bf16 + f32) exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: #667 qs_ops_layout sliceUpdate scalar u8/u16/u32 bit-exact + guard tail` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: Wave 5 sigmoid MathOrder.mlx exact across all 65,536 BF16 bit patterns` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: arange refuses bool and a length above INT_MAX, and takes an infinite step as stock does` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: op_contract embedTakeTile refuses strided views on contiguous-only routes` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: op_contract stride-capable sliceUpdate and copyStrided accept strided inputs bit-exact` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: op_contract tileBf16 and elemwiseBroadcast refuse forbidden aliases and strided outputs` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: ops.elemwiseBf16 v8 tail and scalar parity (#856 PD5)` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)` | present | present |
| `src/gpu_tests/copy_elem.zig` | `gpu: stridedSliceCopyBf16 & concatAxis2 0-ULP exact` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu 35: Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX 0-ULP parity & 4 KiB MedConstRing roundtrip` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu 36: Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA repeat determinism & accuracy` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: D09 (#302) Apple M1-M4 never report supportsNax()` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: Metal 4.0 NAX MetalPerformancePrimitives (mpp::tensor_ops::matmul2d)` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: NAX QMM bfloat store 0-ULP RNE rounding on exact power-of-two grid` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: NAX bf16->fp32 accumulator boundary exactness (+-2^24)` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: NAX int8->int32 Q4-G64 accumulator boundary` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: QS_REQUIRE_NAX env integration obeys process environment` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: QS_REQUIRE_NAX policy fails closed on missing NAX or device and refuses invalid values` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: device info & Metal 4.0 NAX capability` | present | present |
| `src/gpu_tests/device_nax.zig` | `gpu: mlx_device_info matches quickdevice observation and raw OS sysctls (#296/#303)` | present | present |
| `src/gpu_tests/fusion.zig` | `gpu: quickgroup-fusion NAX fused GEMMs (LIN-04 B256F, B/R, Split-K=2 + MOE-11 SwiGLU/FWHT256/Quant)` | present | present |
| `src/gpu_tests/fusion.zig` | `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)` | present | present |
| `src/gpu_tests/fusion.zig` | `gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)` | present | present |
| `src/gpu_tests/fusion_mlx.zig` | `fusion_mlx: gelu and the product in one elementwise kernel have the bits of stock's four, for every gate pattern` | present | present |
| `src/gpu_tests/fusion_mlx.zig` | `fusion_mlx: gelu_approx(a) * b fuses only when the gelu is freed, and gives the separate calls' bits either way` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: FP8-Block128 (2D 128x128 scales) GPU parity across M>64 non-aligned and multi-block scales` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: composable NaxBf16MatmulCore NT and NN parity vs qs_bf16_gemm_nax and f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: swappable epilogues (residual, bias, silu) across dense NT and MLX Q4_G64 vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: swappable format loaders (FP8 E4M3, GGUF Q4_0, GGUF Q8_0, MXFP4 + e8m0=0 FTZ) GPU parity` | present | present |
| `src/gpu_tests/fusion_nax_bf16.zig` | `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 NaxInt8MoeCore grouped-GEMM and weighted scatter-add (all 8 MoE graphs) vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 Qwen4 comptime-specialized LIN-04 and MOE-11 graphs 0-ULP bit-exact parity` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 Qwen4 narrow M16 BN32/BN64 (mixed & xsbm) 0-ULP bit-exact parity vs CPU reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 Wave-31B 0-ULP ping-pong NaxInt8GemvCore (all 7 decode GEMV graphs) vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 native INT8 GGUF Q8_0 (FG=32) loader vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 swappable bias-add epilogue on direct B256f vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 swappable in-TGP HINT4L_G16 loader bit-exact vs 2-pass unpack + INT8 NAX GEMM` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 swappable in-TGP HINT4M_G32 loader vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 swappable in-TGP HINT8_H256 packed loader bit-exact vs unpacked INT8 NAX GEMM` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 swappable residual-add epilogue on HINT4L_G16 vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 vectorized 17B OCP MXFP4->INT8 loader (incl. e8m0=0,1 FTZ & tail u64) vs f64 reference` | present | present |
| `src/gpu_tests/fusion_nax_int8.zig` | `gpu: nax_int8 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, GEMV, and skewed MoE` | present | present |
| `src/gpu_tests/fusion_wave2.zig` | `gpu: wave2 families 1-3 fail-closed InvalidShape probes (MapCore, StridedLayoutCore, RowNormQuantCore)` | present | present |
| `src/gpu_tests/fusion_wave2.zig` | `gpu: wave2 family1 elementwise/gating MapCore parity (9 KGDAG graphs, 10 legacy helpers)` | present | present |
| `src/gpu_tests/fusion_wave2.zig` | `gpu: wave2 family2 StridedLayoutCore ND layout/transpose/ring-write parity (11 KGDAG graphs, 13 legacy helpers)` | present | present |
| `src/gpu_tests/fusion_wave2.zig` | `gpu: wave2 family3 RowNormQuantCore norm/FWHT/quant/HC parity (7 KGDAG graphs, 7 legacy helpers)` | present | present |
| `src/gpu_tests/fusion_wave2b.zig` | `gpu: wave2 family4 Split/Norm/RoPE/MLA-Pack parity (11 KGDAG graphs)` | present | present |
| `src/gpu_tests/fusion_wave2b.zig` | `gpu: wave2 family5 MoeRouterScatterCore parity (5 KGDAG graphs + 20/20 zero-atomic determinism)` | present | present |
| `src/gpu_tests/fusion_wave2b.zig` | `gpu: wave2 family6 SeqPoolConvAttnCore parity (6 KGDAG graphs)` | present | present |
| `src/gpu_tests/fusion_wave2b.zig` | `gpu: wave2 family7 TableLookupGateCore HINT4XL lookup+gate parity (1 KGDAG graph)` | present | present |
| `src/gpu_tests/fusion_wave2b.zig` | `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` | present | present |
| `src/gpu_tests/fusion_x.zig` | `fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine` | present | present |
| `src/gpu_tests/fusion_x.zig` | `fusion X8-X16: Metal GPU parity for RouteHistogram, FixedPointScatter, MaskedSoftmax, CausalConv, DualLoader, Argmax, BoundedTopK, Int8PerChannel` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: #520 MM-1 T4 AOT precompiled vs runtime JIT bit-exact parity and MTLMathFloatingPointFunctionsPrecise` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: #562 D1 custom kernel compiles .mlx_safe under both fast_lossless and mlx math orders` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: KernelBundle prebuilt metallib loader compiles, dispatches, and verifies output on Metal` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: KernelBundle preflight and metallib loader reject missing/empty/precise/corrupt binaries cleanly` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: MathMode.mlx_safe compiles with MTLMathModeSafe + FMA contraction ON and strict IEEE fdiv` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: fc-specialize T1-T5 and function-constant specialization across MSL, metallib, and precompiled cache` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: metal_units production getters hit precompiled metallibs under default and mlx math orders (A1)` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: quickgroup-common portable qs_kernel.h smoke kernel bit-exact sum/max/BF16 NaN parity on Metal` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: quickgroup-formats Metal bit-exact parity on served shapes against quickformats CPU reference` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: quickgroup-fusion standalone RDNA routing kernels bit-exact parity vs rdna_routing_ref` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: quickgroup-llm qs_llm_argmax_partials_f32 bit-exact parity vs llm_ref (ties, -0/+0, NaN, +/-inf, subnormals, 0xffffffff)` | present | present |
| `src/gpu_tests/kernels.zig` | `gpu: registerPrecompiledLibrary shares one MTLLibrary handle and tracks runtime JIT compiles by name` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.3 gdnStep multi-step parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.3 moeRouteTopK parity vs llm_ref (sigmoid+bias, renorm=false, tie-break, bf16 out)` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.3 qs.llm.Step.linear Q4-G64, weight handle rebind and failed-step recovery` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.3 rmsNormResidual and fusedGeglu parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.3 ropePagedKvAppend and pagedGqaAttention parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 ext.llm fusedSwiglu and fusedGateUp parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 ext.llm greedyArgmax parity vs llm_ref (bf16 and f32, tie-break)` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 ext.llm quantLinear parity vs llm_ref (bf16_nt, bf16_nn, q4_g64)` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 ops.kvAppendPairBf16 and qs.llm.Step.attention parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 qs.llm.Step.groupedLinear, combine, topK, recurrent parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 qs.llm.Step.linear bf16_nt/bf16_nn parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 qs.llm.Step.rmsNorm, gated, add, gather, cast parity vs llm_ref` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: L1.4 qs.llm.Step.rope parity vs llm_ref (bf16/f32, neox/traditional, partial dims)` | present | present |
| `src/gpu_tests/llm_ext.zig` | `gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: #1123 qs_llm_rope_paged_kv_bf16 exact 0-ULP parity vs f64 llm_ref` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: #1123 qs_rope_math.h bf16 sin/cos exact 0-ULP across all 65,536 patterns (precise & fast)` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: #225 Lane A KvPool GPU copy-on-write bit-exact across layers and shared page isolation` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: #225 Lane A KvPool contiguous_mode bit-exact vs ops.kvAppendPairBf16 + denseGqaAttention` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: #225 Lane A KvPool ropePagedAppend + pagedAppend + pagedAttention parity vs independent llm_ref` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: #225 Lane B KvPool.replay (full batch, padded B/S inert rows, live GPU CoW, and compactGraphArena)` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: #225 kv kernel bounds guards (negative/OOB slot_mapping skip and negative/OOB physical page skip)` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: llm Layer 1 explicit fusion and Layer 2 step-recording auto-fusion bit-exact vs unfused add+rmsNorm` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: quickgroup-llm Slice 1 single-owner parity (greedyArgmax bf16/f32, gdnStep, combine)` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: quickgroup-llm Slice 2 single-owner parity (fusedSwiglu, fusedGeglu, moeRouteTopK)` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: quickgroup-llm Slice 3 single-owner parity (ropePagedKvAppend, ropePositions bf16/f32)` | present | present |
| `src/gpu_tests/llm_native.zig` | `gpu: quickgroup-llm Slice 4 single-owner parity (rmsNormResidual, pagedGqaAttention, denseGqaAttention)` | present | present |
| `src/gpu_tests/llm_native.zig` | `native llm: append, cancel and attend over a bounded KV prefix` | present | present |
| `src/gpu_tests/llm_native.zig` | `native llm: feed-forward prefill and decode match direct dispatch` | present | present |
| `src/gpu_tests/llm_native.zig` | `native llm: gather, cast, route and update caller-owned recurrent state` | present | present |
| `src/gpu_tests/llm_native.zig` | `native llm: grouped projections preserve token-major route order` | present | present |
| `src/gpu_tests/llm_native.zig` | `native llm: per-token ropePositions matches CPU ref and static rope (BF16/F32, bhsd/bshd, non-multiple D=80)` | present | present |
| `src/gpu_tests/llm_native.zig` | `native llm: sliding-window and soft-capped dense attention match CPU ref (non-multiple D=80)` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #1468 mlx_qqmm and mlx_gather_qqmm on MLX 0.33.0 FP quantized kernels` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #1468 mlx_to_fp8 and mlx_from_fp8 via MLX unary kernels (contiguous, strided, empty)` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #1484 mlx_gather_qqmm per-expert global_scale_w (rhs + qmm matrix paths)` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #579 f32 mlx_matmul of a strided view of a keeps its batch stride` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #667 qs_elem_matmul qs_interval_mm segmented matmul 0-ULP` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #667 qs_elem_matmul qs_mask_mm block-masked matmul bs=32/64 0-ULP` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #667 qs_ops_matmul bf16GemmNt bm8, bf16Gemv n1, and non-NAX bf16GemmNn tiled bit-exact + guard tail` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: #773 qs_bf16_mlx_gemv_nt_m1_bf16 split-K fallback bit-exact vs row-by-row bf16GemvMlx` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: Wave 5 bf16GemmNt MoE router shapes (M=4,8, N=256, K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: Wave 5 q4G64Gemm DFlash2 shapes (M=4,8 x N=256,512,2048 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: Wave 6 bf16GemmNn small-N MoE router shapes (M=4,8 x N=256,512 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: bf16GemmNt & bf16GemmNn BM=8 exact parity & strict M=1 vs M=5 vs M=8 0-ULP row invariance` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: bf16GemmNt (DFlash2 conv shape M=12, K=2048, N=512) & determinism` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: op_contract GEMM/QMM strided inputs return InvalidShape without GPU writes and contiguous controls stay bit-exact` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: q2G64Gemm (DFlash2 affine Q2-G64) parity vs qs_qmm_affine_gen_bf16 & strict M=1/4/7/8 0-ULP row invariance` | present | present |
| `src/gpu_tests/matmul.zig` | `gpu: q4G64Gemm (DFlash2 affine Q4-G64) exact parity & strict M=1 vs M=12 0-ULP row invariance` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `#1259 mlx_gather: single dispatch for 3-index int64/narrow/strided gathers, and the mixed-index refusal` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1059 PR B lazy init ops allocate zero active memory until read and preserve exact bits` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1059 PR B lazy mlx_random_normal_broadcast and mlx_stop_gradient` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1059 PR B mlx_full scalar from a pre-materialization view after root eval` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1059 PR B mlx_pad and slice_update with a pre-materialization view after root eval` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1059 PR B slice and as_strided of a pre-materialization view after root eval` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1187 random uniform bf16/f16 all forms exact vs stock MLX 0.33.0` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1231 Row 1 & Row 2 refuse-then-recover across calls and within same call` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1231 mlx_take_along_axis and GPU op failures record op, error, shapes, and dtypes` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1313 mlx_quantize reads bf16/f16/f32 directly (exact 2/4/6/8-bit and peak memory near stock)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1351 PR 2 mlx_compile fuses extra nn activations, hc_act, gdn_g, and gdn_g_beta` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1351 mlx_compile fuses SwigluOAI with captured alpha/limit, edge matrix, broadcasts, and mutants` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1351 mlx_compile fuses swiglu/silu/gelu/geglu with bit-exact parity, nested compile, and unfused counter` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 MLX_ENABLE_TF32=0 switches f32 matmul, qmm, and sdpa from NAX TF32 to full IEEE-754 f32` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 part3 Class A compiled same-dtype astype/stop_gradient on lazy inputs and empty views` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 part3 Class B2 quantized_matmul N-D batch broadcast and 1-bit affine` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 part3 Class B3 take_along_axis and put_along_axis zero-dim broadcast` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 stock put_along_axis (u8, u16, u32) unique-per-lane + scalar + neg-wrap exact` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 stock take_along_axis (u8, u16, u32, u64) i32 neg-wrap + u32 exact with zero JIT` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1369 stock take_axis (u8, u16, u32, u64) i32 neg-wrap + u32 exact with zero JIT` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1378 mlx_slice_update / inplace / donate refuse higher-rank and non-broadcastable empty-slice updates` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1422 lazy parallel-pread file load across all byte-touching paths, errors, and save-over-same-path` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1441 copy, compare, logical, and reduce preserve Stock MLX layout on transposed/broadcast/reversed inputs` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 a new stream and each thread's default stream have their own identity` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 class C mlx_compile binds lazy same-dtype astype, broadcast ones_like, and argpartition` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 class D1 nvfp4 quantize/dequantize global_scale and FP qmm refusals` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 class D2 complex64 binary ops and unary negative (GPU and CPU)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 complex64 vecdot, sum, and flip across GPU and CPU` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 gather_mm takes 1-D operands and drops the dimension it adds` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 mlx_pad reflect/symmetric and mlx_take_along_axis bool/float indices` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 nvfp4 quantized_matmul global_scale across bf16/f16/f32, routes, and refusals` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1468 nvfp4 quantized_matmul odd scales byte offset declines qmv_mma/qmv_nax` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1478 a lazy fill first materialized inside a compile trace stays off the tape` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1478 compiled astype, stop_gradient, identity, and duplicate output on sliced/transposed/broadcast/reversed inputs` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 a shapeless compiled function returns constants of the shape it is called with` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 a slice update writes in place into an array made lazily, unless something else holds it` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 a view at an unaligned byte offset, bf16 prod on the CPU stream, and complex64 text match stock` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 an operation with nothing to do returns its input, float64 on a GPU stream included` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 batched qvm_splitk quantized_matmul sums each batch entry on its own` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 clip and random apply or refuse a float64 operand, never drop it` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 complex64 unary math, predicates, where, reductions, scans, sort, random, io, indexing, matmul (GPU + CPU)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 einsum contracts through a scalar intermediate` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 fast gated_delta_update intermediate_states and state_at` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 fast metal_kernel math_mode (safe vs fast with reused name)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 hadamard CPU f32 accumulation, put_along empty/i64, f64 CPU ops + GPU refusals` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 quantized calls refuse a float64 biases or global_scale instead of ignoring it` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 signed shiftBytes reversed views, lazy/loaded/f64 slices, and compiled non-contiguous layouts` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 slice updates of a held array make one copy at the eval, or none when the holder is gone` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1484 two threads that work on one stream at once both get right values` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #1494 compiled multi-op elementwise layout matches Stock MLX compiled_check_contiguity` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #397 mlx_fast_* optional array shape and bounds validation` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #505 mlx bitwise and shift ops refuse float dtypes before dispatch` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #505 mlx_remainder int64 and uint64 floor-mod semantics` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #579 quantized_matmul 2/4/8-bit known answers on the gs64 fast path and the generic path` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #579 quantized_matmul refuses x whose last dim is not w.shape[-1] * 32 / bits` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #667 qs_elem_slice4b affine quantize_f32 and dequantize_{bf16,f16} all bit-widths (2,3,4,5,6,8) exact` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #667 qs_elem_slice4b bitonic large argsort (init, local_block, step_global, extract) f32/bf16/f16/i32/u32 exact` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #667 qs_elem_slice4b random_categorical (f32 + bf16, axis_len > 256 + 3D stride) exact vs CPU Gumbel-max` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #667 qs_elem_slice4b threefry_gen (bits, uniform, normal finite, randint) exact vs CPU Threefry2x32-20` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: #667 qs_elem_slice4b threefry_gen normal (mlx_random_normal) exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: MLX operations commit by stock MLX's rule, and a dispatch override replaces it (#1251)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: MLX's own error text reaches the handler as MLX writes it` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: Option 0 host-writable staging (mlx_empty + mlx_array_data_raw parallel scatter, warm reuse, R1 active memory)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: Wave 16 zero-copy strided mlx_reshape view + cross-boundary fallback 0-ULP exact` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: Wave 5 Lane C mlx_eval epoch-aware flush + scalar zeros/ones + vectorized fill + strided concat + full-overwrite slice_update` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: a slice update writes one row of a broadcast, never the memory its rows share` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: abs of 70,000 complex64 elements runs MLX's kernel` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: binary ops' result dtype is stock's rule on every pair of stored dtypes` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: broadcast_arrays refuses shapes that do not broadcast and gives stock's view strides` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: calls after a mlx_clear_cache keep their arrays, results and later clears` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: compiled calls and graph replays that only read a loaded array match the uncompiled call bit for bit` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: complex64 reversed slice, abs and norm, and no -0.0 in L` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: complex64 shape, view, creation, negative, and stop_gradient ops (#1468)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: concatenate's result dtype is stock's promote_types on every pair of stored dtypes` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: drop-in quicksilver.mlx ABI + ext.Arena + ext.ReplayGraph auto-capture` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: every gather_qmm path of MLX 0.33.0 gives the exact answer, with and without NAX` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: expand_dims_axes and squeeze_axes refuse what stock refuses and give stock's view strides` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: map iterators return 0 per entry and 2 at the end` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx gather_mm and gather_qmm broadcast lhs and rhs indices as stock does` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_array_tostring prints as stock's formatter does and refuses an empty handle` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_async_eval coalescing preserves exact host readback flush semantics` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_clear_cache in the middle of work leaves at most its floor cached, and after a synchronize nothing` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_eval returns after its arrays are computed, as stock MLX eval does` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_fast_rope partial rotary 0.75 and 0.5 runs out-of-place and copies only tail [dims..D)` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_load npy refusals with byte swap and fortran order` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_load_safetensors refusals and map set semantics` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_load_safetensors refuses a header with a duplicate key` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_moveaxis refusals and transpose view` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_save_safetensors + mlx_map_string_to_string roundtrip, key sort, padding, overwrite, and empty/zero-byte refusal` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: mlx_set_default_stream sets the default stream of the stream's device` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: negative refuses bool and bitwise_invert refuses floats, as stock's ops.cpp does` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: rms_norm returns result_type(x, weight), as stock's fast.cpp does` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: strided gather_qmm and gather_mm pass lhs/rhs indices without copy dispatches` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `gpu: zero-byte tensors saved by mlx_save_safetensors load back with their shapes` | present | present |
| `src/gpu_tests/mlx_compat.zig` | `mlx_slice_update_{add,prod,max}: one in-place kernel after the copy, source layout kept` | present | present |
| `src/gpu_tests/mxfp.zig` | `gpu: mxfp4 gather_qmm, qsRowQmv, qsGemmNtWiden, and uninit alloc parity` | present | present |
| `src/gpu_tests/mxfp.zig` | `gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity` | present | present |
| `src/gpu_tests/nax_mxfp_codecs_parity.zig` | `gpu: #667 qs_nax_mxfp_codecs dequant_mxfp4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/nax_mxfp_codecs_parity.zig` | `gpu: #667 qs_nax_mxfp_codecs dequant_mxfp8 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/nax_mxfp_codecs_parity.zig` | `gpu: #667 qs_nax_mxfp_codecs dequant_nvfp4 (with global_scale) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/nax_mxfp_codecs_parity.zig` | `gpu: #667 qs_nax_mxfp_codecs quant_mxfp4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/nax_mxfp_codecs_parity.zig` | `gpu: #667 qs_nax_mxfp_codecs quant_mxfp8 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/nax_mxfp_codecs_parity.zig` | `gpu: #667 qs_nax_mxfp_codecs quant_nvfp4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #1190 PR A float ordering exact (cummax, reduce max/min, binary max/min, clip on NaN, +-0, +-inf)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #1190 PR B / #922 K01-K06 argmax, greedyArgmax, argsort/sort/topk, and categorical exact on NaN, +-0, subnormals, +-inf` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #1190 PR C softmax NaN and +-inf exact (ops.softmaxAxis small/tree and mlx_softmax_axis axis=0, f32/bf16/f16)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #1209 #1235 #1362 stock MLX reduce (bf16 + f32, col/row/all, sum + mean) 0-ULP bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #1328 bf16 zero-fptrunc reduce minmax (small & tree) payload NaN, signed zero, subnormal` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #1356 f16 mlx_fast_rms_norm and mlx_fast_layer_norm zero-cast single-dispatch (stock MLX rms_norm.metal + layer_norm.metal)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #1356 f16 mlx_fast_rope zero-cast single-dispatch (stock MLX rope.metal)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #318 rmsNorm contract, float16, large H, empty input & weight=None` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #667 ops_norm_reduce reduceAxis fast_lossless small/tree (bf16/f32/i32)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #667 ops_norm_reduce ropeDynamic fast_lossless (bf16/f32)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #667 ops_norm_reduce softmaxAxis fast_lossless small/tree (bf16/f32)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #667 ops_norm_reduce softmaxAxis mlx looped fallback at 512-thread limit` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #667 qs_elem_slice3 argmax_axis (bf16, i32) multi-pass + tie-break + negative exact` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #667 qs_elem_slice3 cum_axis (bf16, i32) multi-block cumsum (i32) + cummax exact` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: #667 qs_elem_slice3 reduce_axis (u32, i64, u64) multi-pass sum/max/min exact` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: RMSNorm paired Zig and Metal BF16 rounding order` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: Wave 6 vectorized rmsNorm (H=2048, M=8) & strided concat u16x4 parity + 0-ULP determinism` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: logsumexpLastDim block (<=4096) and looped (>4096, 248320 vocab) across f32/bf16/f16 + inf/nan` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: op_contract rmsNorm refuses strided views on contiguous-only routes` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: ops.rmsNorm H>2048 vectorized loop and scalar H%8!=0 parity (#856 PD5)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: reduce follow-up bool all/any (1pass/2pass/col_2pass) and argmax (1pass/2pass 248320/ties/strided)` | present | present |
| `src/gpu_tests/norm_reduce.zig` | `gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism` | present | present |
| `src/gpu_tests/objc_pool_bench.zig` | `bench: objc_pool set_bytes and barrier_buffers pooled vs unpooled` | present | present |
| `src/gpu_tests/objc_pool_runtime_test.zig` | `gpu: objc_pool HOT zero-autorelease measurement (primed bare thread, control, red-first, full coverage)` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 dot_product (K=1031) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm1 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn1_tm4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm1 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemv_bm1_bn8_tm4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemv_bm8_bn1_tm4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn16_sm8 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn2_tn1 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn4_tn4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm1_bn8_tn4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 gemvt_bm4_bn2_tn4 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 wide_nv2_kl32 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 wide_nv3_kl16 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_matmul_mlx_parity.zig` | `gpu: #667 qs_ops_matmul_mlx15 wide_nv5_kl16 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_mlx_parity.zig` | `gpu: #667 qs_ops_mlx12 dense_sdpa_mlx_2pass_{1,2}_bf16 (SK=4096 causal) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_mlx_parity.zig` | `gpu: #667 qs_ops_mlx12 reduce_axis_mlx (small_bf16 + row_bf16, sum + mean) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_mlx_parity.zig` | `gpu: #667 qs_ops_mlx12 rope_mlx + rope_dynamic_mlx (bf16 + f32, NeoX + traditional + large offset) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_mlx_parity.zig` | `gpu: #667 qs_ops_mlx12 sigmoid_mlx_f32 bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/ops_mlx_parity.zig` | `gpu: #667 qs_ops_mlx12 softmax_mlx (bf16 fast, bf16 precise, f32 precise) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/owners.zig` | `gpu: #1190 / #922 owners.zig: qs_kernel.h float ordering and simd32 minmax bit-exact across precise, mlx_safe, and fast` | present | present |
| `src/gpu_tests/owners.zig` | `gpu: #1190 PR B / #922 K01-K06 owners.zig: qs_f32_sort_key_mlx and qs_argmax_better_mlx bit-exact vs CPU twins across precise, mlx_safe, and fast` | present | present |
| `src/gpu_tests/owners.zig` | `gpu: #922 PR 0 owners.zig: qs_bf16_from_f32_hw native bfloat hardware bit-exact across precise, mlx_safe, and fast` | present | present |
| `src/gpu_tests/owners.zig` | `gpu: #922 PR 0 owners.zig: qs_kernel.h device owners bit-exact across precise, mlx_safe, and fast` | present | present |
| `src/gpu_tests/owners.zig` | `gpu: #922 PR 1a owners.zig: FP8/E5M2/E2M1/E8M0/MXFP4 device owners bit-exact across precise, mlx_safe, and fast` | present | present |
| `src/gpu_tests/residency.zig` | `gpu 34: Wave 21 huge-first pool eviction, mlx_empty, 128-way concat & CB dispatch tuning` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #1056 Runtime shutdown resets device ledger wired_limit back to budget` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #1059 PR A managed_payload active memory matches safetensors bytes and releases on drop` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #1259 mlx_gather single-dispatch ReplayGraph/ActiveSession count` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #554 mlx_set_wired_limit and mlx_set_memory_limit enforce residency budget and cache trim on Metal` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #777 T2 KernelBox reuse after shutdown/initBackend and across distinct custom Contexts` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #777 T3+T4 NativeGraph replay/finalize and NativeDirectSession fail closed after shutdown/initBackend` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #777 T5 wrapBorrowedTensor capture retention across source deinit, ImmutableBuffer, bindDynamic drop, and const_arena` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #777 T6 custom ActiveSession isolation without RuntimeOwner init and 0-byte managed_payload on Metal` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #875 CbC M03: declared in-place write orders cleanly and undeclared cast escape fails verify mode` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: #962 SlabPool warmBufferPool helper releases acquired buffer on assertion error` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: NativeGraph replay of a verified custom kernel, then eager operations (#1341)` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: SlabPool custom warmSpecs respects counts, budget, and cache limit` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: SlabPool registers > 768 MiB buffer in MTLResidencySet` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: SlabPool warmBufferPool (16 MiB), budget=0 no-op, and immediate from_pool hits` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: Wave 20 SlabPool purge-on-evict, hold-based backpressure, and residency commit` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: a = mlx_slice_update(a, ...) on an unevaluated source, and after a refused call` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: a = mlx_slice_update(a, ...) writes in place, and copies while anything else holds the old value` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: a managed_payload read-only file mapping is never written in place` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: custom_kernel declared write_in_mask enforces immutable-storage and QUICKSILVER_STRICT_COW guards (#813)` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: graph replay refuses a managed_payload array in a slot the graph writes in place` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: managed_payload residency is lazy on CPU use and registers > 8 GiB on makeArrayResident` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: mlx prewarmPool, prewarmPoolSpecs, and qs_mlx_prewarm_pool C-ABI entrypoint` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: qsWideReserve, qsSliceUpdateDonate, and qsArrayFromHostMmap axis-0 stack (small + >=1 MiB exact)` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: qs_buffer_contents drains ARC autorelease on non-Cocoa worker threads (zero retain leak)` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency #528 Metal handler runs on queue-released CB with residency eviction and verify_graph catches unheld setBuffer` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency #528 host write gate mlx_array_data_raw and Arena reset` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency #528 non-blocking free of in-flight Buffer, Arena, managed_payload, and NativeGraph weight` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency probe-vs-queue agreement and QS_METAL_MAX_INLINE_BYTES replay refusal (#392, #528)` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency rev3.0 T0 (V10): MemPool Metal slabs are hazard-tracked and not heap-allocated` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency rev3.0 T1 (G035 characterization probe): 1000 rounds of FIFO timeline slab reuse across async CBs` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency rev3.0 T13 (#668): failed NativeGraph.finalizeCapture evicts exec_arena from Metal residency set` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency rev3.0 T1b (B1) and T2/Rule 2 (G015): mlx_empty stays idle, timeline reuses immediately at CPU 0, foreign CB blocks reuse` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: residency rev3.0 T5 (G020, G021, G023): managed_payload dtor and tiny_const stay pinned until timeline CB completes` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: teardown r3 G1 (P07): tiny-const array in foreign CB and CPU free survive mlx.shutdown` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: teardown r3 G2 (P17): ConstRing buffer free ordered strictly after foreign unretained CB completion` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: teardown r3 G3 (P08, P11): pooled array, view, and graph-retained pooled array freed after mlx.shutdown` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: teardown r3 G4 (P09, P18): resident managed-payload array survives qs_ext_shutdown, initBackend swap, and cross-Runtime use` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: teardown r3 G5 (P12, P13): graph capture, abort, finalize, and deinit after mlx.shutdown with residency probe` | present | present |
| `src/gpu_tests/residency.zig` | `gpu: teardown r3.1: mlx_split(x, 40000) creates 40,000 live views without refcount overflow panic` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #1022 WrapCache overlapping unequal spans (whole<->slice, reverse convergence, raw dual-handle refusal)` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #1060 stock utils() prelude (bf16 precise::exp/down_silu, fast::exp, atan2/fmod/sinh/rint, complex64_t, NSError text)` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #1155 encReplayBatch mutant-killing non-zero patch+rel offset readback and SIZE_MAX overflow parity` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #1244 a wait polls for its bound, then blocks` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #1309 failed command buffer reports Metal status, NSError domain/code/msg, and leaves process usable` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #392 slice A Metal status mapping and wrapping-vtable error handler path` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #392 slice A S02 nested NativeDirectSession on same thread is refused` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #392 slice A S07 aborted NativeDirectSession fails eval, data, item, waitForEpoch, and sync` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #392 slice A S09 NativeGraph capture on top of NativeDirectSession refuses out-of-order commit` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #875 CbC Metal reflection, compiler const refusal, and verify-readonly-inputs` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #875 MPP tensor<device const half> compile probe` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: #875 live encoder qs_ck dispatch refused under verify mode` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: Area 4 Slice B (#392 K01-K05) Metal CommandBuffer illegal moves return typed errors` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: CustomKernel (MLX-compatible body + template + shape_infos) & ReplayGraph + SharedEvent` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: Lane D1 (16-entry epoch ring, NativeDirectSession, NativeGraph, mlx_slice_update_inplace, TinyConstRing, takeAxisVec16Bf16)` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: Readback(f32) over landed Hold with CommandBuffer producer and late GPU drop (Rev 2.8 §3.3)` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: T-P0-DEBUG-IMP (#481 T-TOGGLE-3) primary stream obeys QS_EAGER_V2` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: T-P0-RSET-LOCK (#481 / #392 R01) residency refcount survives queue release and concurrent commits` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: T-P0-TGMEM (#481) sticky setThreadgroupMemoryLength resets across dispatches and encoders` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: TinyConstRing and MedConstRing boundary payloads and >64 consecutive pinned slots` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: Wave 19 baked ReplayGraph cached-IMP batch replay 0-ULP parity (scheduled/none/every_cmd + inline_bytes + patch_offset)` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: Wave 3B ConcurrentBarrierTracker RAW/WAW/WAR + concatAxis vec16 + mlx_full/mlx_pad + ensureHostReadable 0-ULP vs serial` | present | present |
| `src/gpu_tests/runtime.zig` | `gpu: Wave 3B NativeGraph multi-round output lifetime & self-feedback 0-ULP vs PG=0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1260 non-NAX bf16 full_steel (all head dims + bool/bf16 masks) and split_steel` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1345 PR 2 float16 and float32 SDPA zero-cast proof and mask/sinks dtype promotion` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1345 gpt-oss 20B D=64 64x8 prefill sinks/window + L1 masked NAX SDPA bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1345 vendored bf16 sdpa_vector (D=64,96,128,256; 1-pass, 2-pass, gqa) repeatability` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1345 vendored steel_attention_nax bf16 d64, d128, and d256 aligned and unaligned vs f64 ref` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1358 masked BF16 NAX SDPA (D=256 bool/bf16 + D=128/96/64) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1369 gated_delta_fused_chunk C=8 (non-NAX) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1395 NAX D=512 steel_attention_dsplit bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1395 SDPA D=512/384 unfused, blocked_d512, and error-handler refusals` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1420 bf16 sinks dtype promotion refusal and D=256 backing-rows NaN parity` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1468 SDPA head sizes 72/80/192 and asymmetric (96,64)/(192,128) across bf16/f16/f32` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1484 SDPA D=512 stock vector/2pass/full_nax across bf16/f16/f32 and fail-closed refusal` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #1484 SDPA unfused preserves non-contiguous Q/K/V strides (sliced, transposed, reversed; direct + compiled)` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #562 #1302 ops.sdpaMlxBf16 covers every fused branch and non-NAX routing` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #667 qs_elem_slice5b conv1d (bf16 + f32, stride/pad/dilation/groups) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #667 qs_elem_slice5b encode_fp8 (E4M3FN ±0, subnormals, RNE ties, max, overflow, ±inf, NaN) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #667 qs_elem_slice5b gated_delta (3D/4D gates, initial state, mask skip, GQA hv>hk) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) bit-exact vs Stock MLX 0.33.0` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: #667 qs_elem_slice5b masked SDPA fast_lossless (qs_sdpa_masked_bf16) f64 reference` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: SDPA set_transposed_output zero-copy transpose+reshape, strided Q, and lazy-fill slice_update` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx parity + 0-ULP determinism` | present | present |
| `src/gpu_tests/sdpa.zig` | `gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1028 (follow-up): process external budget narrows Context before load and WrapCache retires sub-spans without double-count` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1028 (review #1 & #3): WrapCache host-OOM leaks 0 lease bytes; small SlabPool miss waits for in-flight GPU drop` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1028: PS-5 Buffer.alloc and PS-4 unbacked wrap fail with OutOfMemory BEFORE backend calls` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1028: SlabPool evicts idle slabs on allocHeadroom miss and fails cleanly when live fills ceiling` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1028: Stock-compatible clamping in setAllocLimitReturningPrevious and setWiredLimitWithRawCap` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1028: two-limit alloc_ceiling vs wired_ceiling table with 4..32 GiB macOS reserve` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1056 (D1): single inequality reserved + wired_unreserved <= budget (never 2x)` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1056 (D1/D2/D5): comptime API surface locks` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1056 (D1/D5): two Contexts share one DeviceFacts ceiling and late drop conserves ledger.wired` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1056 (D4 + N2): macOS unified OS headroom floor and setWiredLimit consistency` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1056 (N1): charged=true wrapped shard wiring has zero double-count, honors wired_limit, and drops safely in any order` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1056 (N3): wiredHeadroom prevents futile SlabPool trim when reserved fills budget` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P1 (D5): discrete LeaseDomain.host_mapped is independent of VRAM and residencyAdd==null is 0-charge no-op` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P1 (M06/G2): Buffer.evict EvictResult, ResidencyPolicy.never, and ResidencyState.denied_tracked` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P1 (M08): WrapCache.deinit drops entries strictly outside WrapCache.mu` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P1 (M18): Context.deinit evicts cached resident wraps before bufferRelease` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P1 (M33): MappedBacking defers munmap and Lease release across in-flight holds (single and sharded)` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P1 (N1): page-rounded admission overflow maps to MemoryBudgetExceeded with 0 mmaps` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P2 (M24 + discrete AlignedWeightArena): CUDA warmSpecsImpl requests unified_shared and discrete copyAligned uses copyFromHost` | present | present |
| `src/memory_budget_owner_tests.zig` | `#1121 P3: inline GpuHold(.external) single drop order, wireTracked auto-rewire, and MemoryLedger wired_limit ownership` | present | present |
| `src/memory_budget_owner_tests.zig` | `#395 (W02/W04): Context-bound close() evicts wraps, commits residency before release, and prevents stale address reuse` | present | present |
| `src/memory_budget_owner_tests.zig` | `#395 (W06): partial failure in wireAll and multi-window wire rolls back wraps and residency` | present | present |
| `src/memory_budget_owner_tests.zig` | `#395 (W08): AlignedWeightArena.deinit() automatically evicts residency and commits before release` | present | present |
| `src/memory_budget_owner_tests.zig` | `#395/#1121 P1: comptime API surface locks single-owner deinit() and unified GpuHold/Lease` | present | present |
| `src/metal_plugin_e2e_test.zig` | `PG-V3 T8 (#531): real libquickmetal plugin executes compute, concurrent encoder, ReplayGraph batch replay, SlabPool, and plugin lastError` | present | present |
| `src/mlx_compat/cabi_audit_tool.zig` | `cabi_audit_tool: abiTypesMatch rejects width, signedness, const, field-order, field-type, and fn-ptr mismatches` | present | present |
| `src/mlx_compat/cabi_audit_tool.zig` | `cabi_audit_tool: auditNoDefinedMathSymbols rejects private/global math defs and allows external libSystem refs` | present | present |
| `src/mlx_compat/host_f64_ops.zig` | `host_f64_ops: deviceBoxFromArr fails closed on float64 and 0-element float64 for unlisted ops` | present | present |
| `src/mlx_compat/host_f64_ops.zig` | `host_f64_ops: table parses and gates listed vs unlisted ops` | present | present |
| `src/mlx_nax_gemm.zig` | `getBlockDims2d matches MLX get_block_dims_common` | present | present |
| `src/mlx_nax_gemm.zig` | `mlx_nax_gemm: single-owner tile tables derive exact kernel names and template args` | present | present |
| `src/mlx_nax_gemm.zig` | `selectKind matches MLX matmul.cpp NAX dispatch thresholds` | present | present |
| `src/mlx_nax_gemm.zig` | `selectSplitkTile and selectFusedTile match MLX matmul.cpp across SKUs` | present | present |
| `src/mlx_nax_gemm.zig` | `splitKPartitionSize and splitKScratchElems match MLX` | present | present |
| `src/mlx_nax_qmm.zig` | `selectDispatchPlan defaults Q4-G64 M>=32 served shapes to BF16 path (int8 off by default)` | present | present |
| `src/mlx_nax_qmm.zig` | `selectDispatchPlan matches MLX quantized.cpp on 80-core M5 Ultra` | present | present |
| `src/op_contract/root.zig` | `op_contract: Rank max bound and 3x3 LayoutCap matrix (row_contiguous, inner_unit, strided)` | present | present |
| `src/op_contract/root.zig` | `op_contract: enum round-trips, OperandRole buffer_wo = 7, and DTypeSet masks fail closed` | present | present |
| `src/op_contract/root.zig` | `op_contract: kernelId, comptimeKernelIds sorting, checkBind binary search, and mints` | present | present |
| `src/op_contract/root.zig` | `op_contract: layoutOf, computeSpan, negative strides, overflow, and overlaps` | present | present |
| `src/op_contract/root.zig` | `op_contract: sdpaDims enforces 4D GQA shape relations and checked element counts` | present | present |
| `src/op_contract/root.zig` | `op_contract: validate checks all 7 steps in exact order, per-route LayoutCap, and buffer_wo alias rules` | present | present |
| `src/op_contract/root.zig` | `op_contract: validateWithLimit allows 64-bit indexed contracts > maxInt(u32) while validate rejects` | present | present |
| `src/op_contract_tests.zig` | `#225 Lane B (R01/R02): ReplayGraph.replay and replayWithMode refuse KV graphs with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract DispatchTicket: bindPipeline enforces route kernel IDs with zero vtable calls on refusal` | present | present |
| `src/op_contract_tests.zig` | `op_contract E01 (A5): rmsNormResidual refuses strided weight and forbidden aliases with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract E01 (A8 & single-clause table): every violated clause fails with typed error and zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract E01 route-to-kernel table: every route binds only a kernel listed for that route` | present | present |
| `src/op_contract_tests.zig` | `op_contract GEMM/GEMV strided access: isolated per-argument OOB checks refuse with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract GEMM/QMM route-to-kernel table: every route binds only kernels listed for that route` | present | present |
| `src/op_contract_tests.zig` | `op_contract GEMM/QMM: NAX pipeline lookup fallback resolves before validate without UnvalidatedDispatch` | present | present |
| `src/op_contract_tests.zig` | `op_contract GEMM/QMM: single-clause failures, strided refusals, at_least extents, raw-stride OOB, and zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract SDPA: denseSdpaBf16, denseSdpaMlx2PassBf16, flashSdpaPrefillBf16, sdpa, and mlx_nax_sdpa route-to-kernel table` | present | present |
| `src/op_contract_tests.zig` | `op_contract T1K: mlx_nax_sdpa route ticket enforces its kernel list and refuses unlisted pipelines with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract T1R: ReplayGraph.replay dispatches threadgroups and threads via mintReplayTicket` | present | present |
| `src/op_contract_tests.zig` | `op_contract T1R: custom_kernel enforces family kernel_id and refuses non-family pipelines with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract T1R: ext/llm ops refuse invalid args, forbidden overlaps, and bad backends with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract checkStridedAccess: exact span boundary accepted and +1 element past end refused` | present | present |
| `src/op_contract_tests.zig` | `op_contract mlx_nax_qmm: q4G64Mlx and q2G64Mlx refuse non-row-contiguous layout on each operand` | present | present |
| `src/op_contract_tests.zig` | `op_contract mlx_sdpa_stock (#1345 PR 2): f16/f32 vector, 2pass, split (NAX+Steel), full (NAX+Steel) dispatch and contracts` | present | present |
| `src/op_contract_tests.zig` | `op_contract ops layout/norm/copy/kv: single-clause refusals, at_least extents, aliasing, and zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract ops route-to-kernel table: every route binds and dispatches only kernels declared for that route` | present | present |
| `src/op_contract_tests.zig` | `op_contract: #1302 sdpaMlxBf16Kernel, sdpaMlxBf16Scratch, and sdpaMlxBf16 cover every branch` | present | present |
| `src/op_contract_tests.zig` | `op_contract: #1345 Stock MLX 0.33.0 SDPA 2-pass decision & block count per architecture letter` | present | present |
| `src/op_contract_tests.zig` | `op_contract: #1358 #1374 1-to-1 MLX v0.33.0 use_split, has_fused_kernel, use_fallback, and unavailable kernel mapping` | present | present |
| `src/op_contract_tests.zig` | `op_contract: Tensor.facts() and llm.preflightOne index_limit integration` | present | present |
| `src/op_contract_tests.zig` | `op_contract: Tensor.isRowContiguous agrees with op_contract.layoutOf across table` | present | present |
| `src/op_contract_tests.zig` | `op_contract: ops elemwiseBroadcast refuses strided output, shape mismatch, bad dtypes, and forbidden aliases with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract: ops rmsNorm and embedTakeTile refuse strided views and aliases with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `op_contract: ops tileBf16 refuses strided layouts, short extents, bad dtypes, and aliasing with zero dispatches` | present | present |
| `src/op_contract_tests.zig` | `stockMlxReducePlan: single-owner Stock MLX 0.33.0 boundary splits (#1209, #1235)` | present | present |
| `src/ops.zig` | `ops: every dispatched kernel literal matches quickgroup-ops or quickgroup-nax entries` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B (N8, P1-1, B-1, P1-2, P1-3): standalone refusal, plugin 0/1/2 GPU join, join key round-trip, and dev.info parity` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B (P03, P04, P06, M06): contract mock VTable at 4 KiB, 16 KiB, and 64 KiB page sizes` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B (P1-1): synthetic cuda:plugin-0 join never inherits another vendor's GPU capacity` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B (P14, D5, D6): unknown facts refuse, and openHostReadOnly returns NotAdmitted on GPU wrap` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B (P15, P16, P17, P19): 4 KiB-aligned parseFromBuffers under fake 64 KiB page & span refusal by name` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B (P25, P50, R6, P1-4): cumulative admission across target + draft + KV buffers, reclaim hook, and allocCovered excess` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B Mutants (R05, R06, N02, N09, N10): zero maps on refusal, size overflow, swap between admit & map, FIFO refusal, zero fd leak` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B Track B (#306): MemoryLedger tracks budget/reserved only (no duplicate active/cached/peak fields)` | present | present |
| `src/pagesize_slice_b_tests.zig` | `Slice B Track B (#306): wrapHostRange .exact checks maxBufferBytes without requiring pageSize` | present | present |
| `src/plugin_boundary.zig` | `plugin_boundary: acceptStr, acceptStruct, acceptLen, and self acceptCode` | present | present |
| `src/registry_lifecycle_tests.zig` | `#774 & #776: Context.initWithVTable, initFromDeviceAndStream, stubVTable, Arena & AlignedWeightArena HoldContext` | present | present |
| `src/registry_lifecycle_tests.zig` | `#776 / B16: dynamic C bridge copy-out last_error, 1024B error buffer, and NULL C-ABI args cleanly` | present | present |
| `src/registry_lifecycle_tests.zig` | `#776: loadBackendPlugin checks abi_ver before struct validation, scanBackendDir enforces expected_kind, and qs.loadBackendPlugin records failures` | present | present |
| `src/registry_lifecycle_tests.zig` | `#826 S1 (REPEAT): runtime backend resolution diagnoses exact resolved kind and refuses multi-GPU without override` | present | present |
| `src/registry_lifecycle_tests.zig` | `#943 (K06): nested direct load inside plugin init declares its own kind and never leaks diagnostics` | present | present |
| `src/registry_lifecycle_tests.zig` | `#943 (K08/K17/K05/K26/K27/K29): file name declares backend kind across direct load, symlink, and discovery` | present | present |
| `src/registry_lifecycle_tests.zig` | `#943 (K14/K15): unknown library names refused without poisoning discovery, and .so.N versioned names attribute to declared kind` | present | present |
| `src/registry_lifecycle_tests.zig` | `NAX PR2 (#858/#579): host derives Metal capabilities from raw plugin facts, passes metal_language_version, leaves CUDA untouched` | present | present |
| `src/registry_lifecycle_tests.zig` | `NAX PR2 B3 (#858): production cfg.metal_language_version == 0 computes host version and rejects mismatch` | present | present |
| `src/registry_lifecycle_tests.zig` | `P0a (#481 TSan): concurrent CommandBuffer completions/retirements while sibling thread encodes lock-free` | present | present |
| `src/registry_lifecycle_tests.zig` | `P0a TSan: real Metal CBs + 1 ms residency timer (skips without Metal/residency)` | present | present |
| `src/registry_lifecycle_tests.zig` | `PG-V1 T2 (#531): missing mandatory C slot refused with PluginAbiMismatch naming exact slot` | present | present |
| `src/registry_lifecycle_tests.zig` | `PG-V3 (#531): Metal plugins load under versioned ABI-4; incomplete/bad-ABI/bad-size Metal plugins fail loudly with PluginAbiMismatch; CUDA unaffected` | present | present |
| `src/registry_lifecycle_tests.zig` | `fsopen (C07, C08): loadBackendPlugin and scanBackendDir refuse bare/@ names and FIFOs without hanging` | present | present |
| `src/registry_lifecycle_tests.zig` | `kernel groups: checkAllAllocationFailures across registerKernel, freeze, and resolveDispatchTable` | present | present |
| `src/registry_lifecycle_tests.zig` | `kernel_groups TSan: concurrent DispatchTable reader leases race shutdown() cleanly` | present | present |
| `src/registry_lifecycle_tests.zig` | `plugin-vtable §5.1 B03 (B1): legacy 2-arg ABI-2 qs_backend_plugin_init is refused without calling it; missing both yields PluginLoadFailed` | present | present |
| `src/registry_lifecycle_tests.zig` | `plugin-vtable §8 (B01): init symbol resolved from a dependent library is refused by acceptCode` | present | present |
| `src/registry_lifecycle_tests.zig` | `plugin-vtable §8 (B03/B05/B06/B08): copy-out out_written mismatch, unterminated inline strings, and host-copy immunity` | present | present |
| `src/registry_lifecycle_tests.zig` | `plugin-vtable §8 (B09): slot pointing at writable data, unmapped page, libc puts, or (macOS) static const is refused` | present | present |
| `src/registry_lifecycle_tests.zig` | `plugin-vtable §8 (B13) & §8.1: buffer_alloc and device_init_default return validation refuses bad values without leaking` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle (#427): real dlopen loadBackendPluginRecorded supersedes earlier kind load failure` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: P19/P20/P24/P29 8-reader vs 1-shutdown kill race` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: P21 userdata holds, conflicting deinit refused, LIFO, and P27 Busy while live` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: P29 listOpNames copies bytes into caller buffer, returns Closed after shutdown` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: P38 write-once backend plugin slot returns AlreadyLoaded on second load` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: Rev 4 P21 + 7c null-userdata refusal and no-deinit borrower holds` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: Rev 4 exclusive image claim at registration, P03 RTLD_NOLOAD pin, and P26 helper-thread WrongRegistry` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: deinit panics with expected message before shutdown or on globalRegistry` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: phase discipline, override refusal, and duplicate refusal` | present | present |
| `src/registry_lifecycle_tests.zig` | `registry_lifecycle: scanBackendDir loads backend extensions in lexicographical order` | present | present |
| `src/residency_hold_tests.zig` | `#1130: setBufferHeld and setTensorAccess keep bound_inline_mask and custom-write guard intact when hold fails` | present | present |
| `src/residency_hold_tests.zig` | `#225 Lane A (D01): DoubleBufferedScheduler.submitAsync(*Step) completes KV leases on waitSlot (ok, failed, off-thread Busy)` | present | present |
| `src/residency_hold_tests.zig` | `#225 Lane A: KvPool close (P08), Phase 1 table-alloc rollback, Phase 2 CoW failure abort, and lease validation` | present | present |
| `src/residency_hold_tests.zig` | `#225 Lane B (R01/R02/R04): Step.beginCapture, KvPool.replay padding/CoW/refusals, and compactGraphArena patch preservation` | present | present |
| `src/residency_hold_tests.zig` | `#225 Part 3: Context.queueId() is strictly distinct and non-zero sequentially and across threads` | present | present |
| `src/residency_hold_tests.zig` | `#225 Part 3: Step KV lease cancel on unsubmitted finish, failed submit (B1), abortRecording, and stray wait` | present | present |
| `src/residency_hold_tests.zig` | `#225 Part 3: Step KV lease normal submit+wait, finish-without-wait, duplicate bind, and queue mismatch` | present | present |
| `src/residency_hold_tests.zig` | `#225 Part 3: Step KV lease terminal GPU error (!isFaulted) vs Case B delayed -2 fault (waitForInflightHandlers)` | present | present |
| `src/residency_hold_tests.zig` | `#225 Part 3: off-owner-thread Step.wait() and Step.finish() return Busy and preserve kv_lease` | present | present |
| `src/residency_hold_tests.zig` | `#744: HoldList.appendOpen returns Error.Busy at MAX_OPEN / MAX_FOREIGN instead of panicking` | present | present |
| `src/residency_hold_tests.zig` | `#962: NativeGraph.beginCapture releases both arenas on attachRecorder error and CaptureState OOM` | present | present |
| `src/residency_hold_tests.zig` | `B18: completion trampoline fired twice panics in every build mode (including ReleaseFast)` | present | present |
| `src/residency_hold_tests.zig` | `B18: completion trampoline refuses forged/unmapped ctx_raw via host ID table (never derefs plugin pointer) in ReleaseFast` | present | present |
| `src/residency_hold_tests.zig` | `B18: completion-ID table exhaustion at 2048 in-flight CBs returns OutOfMemory cleanly and recovers on completion` | present | present |
| `src/residency_hold_tests.zig` | `encoder: commitAsync post-promotion failure retires CmdState so phase is not committed and Step.finish never waits` | present | present |
| `src/residency_hold_tests.zig` | `residency #1317 D1: runtime-1 array write epochs return at once in eval/host-read on runtime 2 (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `residency #1317 D2: mlx_async_eval on runtime-1 array does not spuriously flush runtime-2 open CB (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `residency #1317 D3: runtime-1 array is available after shutdown and on runtime 2 (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `residency #1317 D4: drained runtime-1 array does not poison record_only capture on runtime 2 (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `residency #1317 D5: in-place write on runtime 2 epoch 1 overrides runtime 1 epoch 5 (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `residency #1317 D6: noteBindLocked counts runtime-1 array at matching epoch number on runtime 2 (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `residency #1317 D7: waitForEpoch on saved runtime-1 tokens returns at once on runtime 2 (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `residency #528 (D3 Test 4): commitAndWait routes through completion hook, drops holds, and matches hook status` | present | present |
| `src/residency_hold_tests.zig` | `residency #528 (D3): built-in CUDA/HIP/rdna4 hooks refuse commits cleanly and zero-hold CBs still install the hook` | present | present |
| `src/residency_hold_tests.zig` | `residency #528 (D4): Context.allocBuffer binds to Context hold_ctx so recreating Context recovers cleanly` | present | present |
| `src/residency_hold_tests.zig` | `residency #528 (D4): NOT_TERMINAL marks every distinct HoldContext faulted even past the 8-context stack table` | present | present |
| `src/residency_hold_tests.zig` | `residency #528 (D4): faulted is permanently one-way and is not cleared by a later status-0 CB` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: Arena reset/restore refuse Busy while open, wait while in-flight, and defer bufferRelease on deinit` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: Context.deinit waits for pending handler before freeing wraps, pipelines, queue, or device` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: Debug verify_graph refuses unheld buffer at commit and accepts held/graph-held buffers` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: Hold open/gpu transitions, Busy refusal on open_holds, and blocking waitForReuse` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: NOT_TERMINAL completion leaks holds safely, marks all touched HoldContexts faulted, and wakes sleeping waiters` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: WrapCache wrapped tensor stays live across invalidateRange and deinit until handler` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: WrapCache.wrapExternal releases HoldContext ref on map.put OOM and faulted reset reports execution failure` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: commitAndWait and commitAsync wake blocked waitForReuse via completion hook` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: commitAsync waitForCapacity bounds in-flight CBs to MAX_INFLIGHT_CBS+1 and bounds SlabPool fresh allocations` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: cross-context Arena.reset wakes cleanly across distinct HoldContexts (and >8 contexts)` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: cross-context Hold keeps owner HoldContext alive past owner Context.deinit` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: duplicate addCompletedHandler is refused and commitAndWait/commitAsync run completion sequence via hook` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: endHandler delay between decrement and unlock races Context.deinit and Runtime.deinitInPlace cleanly under TSan` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: handler drops holds before user callback and Context waits on inflight_handlers` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: hook-install and commitAsync failures drop holds cleanly and decrement inflight_handlers` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: llm.Step.begin and Step.finish refuse Busy without leaking arena mark` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: setTensor auto-holds at bind, deduplicates, and drops on pre-commit release` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: stream 0 flushing past MAX_INFLIGHT_CBS in flight drains without deadlock` | present | present |
| `src/residency_hold_tests.zig` | `residency #528: terminal GPU fault drops holds and keeps context healthy; NOT_TERMINAL leaks holds, loses context, and runs callback` | present | present |
| `src/residency_hold_tests.zig` | `residency #635: NOT_TERMINAL on Context A AlignedWeightArena, Arena, and DoubleBufferedScheduler leaves fallback and Context B healthy` | present | present |
| `src/residency_hold_tests.zig` | `residency #777 D3: wrapBorrowedTensor, fromArenaTensor, and const_arena retain owner holds and enforce immutability` | present | present |
| `src/residency_hold_tests.zig` | `residency #777 D4/T6: custom ActiveSession isolation without RuntimeOwner init and 0-byte managed_payload safety` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 B1 stress (TSan): foreign CB single-RMW release races MemPool eviction without UAF` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 Rule 2 (V2 headless): wrapPooledBox binds slab BufferHold so CPU release returns slab for FIFO reuse while CB holds buffer` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 Rule 5a: inflight_dead_bytes triggers backpressure wait on both memory_limit (v6) and pool budget (v6b)` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T0 (V10): qs_buffer_alloc stays hazard-tracked with no Untracked option or MTLHeap` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T10 (G039, V9): backpressure enters loop at >=16 MiB, waits only on committed CBs, never hangs on open CB` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T11 (V3): NOT_TERMINAL on Context A MemPool leaves Context B MemPool healthy` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T12 (V12): MemPool pins MAX_STREAMS == 1 at comptime` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T1b (B1): non-timeline acquire (.idle) skips timeline-bound slab while timeline acquire reuses it` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T2 (G015, V-P05): foreign session CB, llm.Step, and foreign Context CB block timeline reuse` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T3 (V5): foreign CB between promotion and cmdCommitAsync still holds foreign_holds and blocks timeline reuse` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T4 (G016): user session (.idle) acquiring X's class while timeline open CB binds X gets a different slab` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T5 (G020, G021, G023): non-pooled holds stay pinned at CPU 0 until timeline CB completes` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T6 (V6): CPU acquire never returns a slab with in-flight timeline binds` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T7 (G036, V-P14, V-P20): evict, clearCache, setCacheLimit, and >1 GiB unpooled release defer free and never purge busy slabs` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T7b (S2, TSan): foreign Context CB drops Runtime MemPool slab across shutdown without touching freed residency state` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T8 (G037): host OOM on bucket append with busy slab defers free until CB completes` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 T9 (G038): faulted context refuses timeline reuse and deinit leaks busy slabs with zero purges` | present | present |
| `src/residency_hold_tests.zig` | `residency rev3.0 fast paths: foreign raise, deferred drop_epoch, depth cap, seen_holds collision, bloom dedup, foreign notify` | present | present |
| `src/residency_hold_tests.zig` | `runtime lifetime #777 (D1/T1): RuntimeOwner concurrent readers vs shutdown, B1 dtor deadlock-free, re-entrancy & ns bench` | present | present |
| `src/residency_hold_tests.zig` | `runtime lifetime #777 (D2): Context.id is strictly monotonic and non-zero` | present | present |
| `src/residency_hold_tests.zig` | `runtime lifetime #777 (D2/T3+T4): NativeDirectSession & NativeGraph survive shutdown with open_cv wake and zero UAF` | present | present |
| `src/residency_hold_tests.zig` | `runtime lifetime #777 (D2/T4): SlabPool.acquireImpl pins heap core and HoldContext across flush unlock` | present | present |
| `src/residency_hold_tests.zig` | `runtime lifetime #777: NativeGraph.bindDynamic fails closed after shutdown and runtime swap (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `runtime lifetime #777: RuntimeOwner.shutdown from managed_payload dtor returns cleanly without Debug assert (time-limited)` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 H1 (P05): WrapEntry evicts+commits while owner alive and skips dead queue after Context A deinit` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 H2 (T01): shutdownWithGlobalRegistry runs plugin deinit_fn strictly after last Runtime CB completes` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 H3 (P16, C01): commitAsync after Context.deinit returns CommandBufferCommitFailed, stays recording, touches zero dead queue` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 H4 (gate / T7b): active withOwner blocks Runtime.deinitInPlace closeOwner and post-close drop skips dead queue` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 H5 (T07, 1c): beginWithHoldContext and SlabPool refuse mismatched queue and HoldContext` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 H6 (order): commit paused before beginHandler while Context.deinit closes owner gate is refused` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 H7 (cores): SlabPool core and ConstRingCore stay alive until last late release, then free and poison` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3 review: failed alloc balances checked_out (a4), teardown evicts+commits before purge (a5), CmdState unrefs hc (a6), and closed gate skips purge` | present | present |
| `src/residency_hold_tests.zig` | `teardown r3.1: Hold.state 32/10/12/10 lanes support 70,000+ refs, lane isolation, and 2^31-1 boundary` | present | present |
| `src/slice_a_epoch_tests.zig` | `PG-V2b (#531): ActiveStream.commitAndTrackLocked routes commitResidency through residency_stream vtable` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A (#1309): async completion handler alone captures backend cause without cmdWait and isolates epochs` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A (D3 3a): 10,000 eager CBs through ring via completion thread leak zero state slots` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A (D3 3b/3c): NOT_TERMINAL leaks holds & loses context without hanging; terminal fault drops holds & keeps context healthy` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: 5a abort while e-1 runs never makes e-1 look terminal early (R2-1)` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: 5a faulted e handler while e-1 runs delays CPU-signal until e-1 completes (R2-1, G015)` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: 5b out-of-order handlers advance handled_through only over contiguous prefix (R2-2)` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: 5c teardown under pending handler waits until drained before freeing stream (R2-3)` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: S01 flush-to-open atomicity with test-only pause hook preserves strict epoch order and D1` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: S05 busy 128-slot ring records faulted old epoch without dropping new command buffer` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: async fault via completed handler keeps failed epoch sticky while later epoch succeeds` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: cross-thread release waits until external holder commits and epoch is terminal` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: injected cmdWait failures never return waitForEpochTerminal before handler completes` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: open-slot state table covers every (state, event) transition and F05/F07/F13` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: wait table covers every (target state, caller) row` | present | present |
| `src/slice_a_epoch_tests.zig` | `slice A: wrapping vtable handler reporting positive error status records sticky fault` | present | present |
| `src/test_operands.zig` | `qs_test_operands (#962): Operand.logical checkAllAllocationFailures has no leak` | present | present |
| `src/test_operands.zig` | `qs_test_operands: SplitMix Rng and fillBf16/fillF32 match pinned #16 golden values` | present | present |
| `src/test_operands.zig` | `qs_test_operands: dims anti-degeneracy, indices non-identity, and non-zero offset` | present | present |
| `src/test_operands.zig` | `qs_test_operands: every expect* method rejects corrupted pad bytes` | present | present |
| `src/test_operands.zig` | `qs_test_operands: expectEqual, expectUlp, expectNear, and expectSameAs reject wrong last logical element and non-finite mismatches` | present | present |
| `src/test_operands.zig` | `qs_test_operands: finish enforces full host-reference check, pad integrity, and leak token` | present | present |
| `src/test_operands.zig` | `qs_test_operands: literal_bool/i16/f16, mlxScalar, and mlxEmpty guards` | present | present |
| `src/test_operands.zig` | `qs_test_operands: literal_i8 round-trip and dtype guard` | present | present |
| `src/test_operands.zig` | `qs_test_operands: metadataTensor and non-ramp/range qwen4 helpers` | present | present |
| `src/test_operands.zig` | `qs_test_operands: padded layout, contract caps, finite sentinels, and non-zero offsets` | present | present |
| `src/tests.zig` | `#1155 TensorLoc owner: nested replay buffer+inline patch, bounds/N3, sliceDim0(.none), withPatch(.host), resolvePatchView, C-ABI reconcile` | present | present |
| `src/tests.zig` | `#1231 Row 5: swallowed stream-drain flush error leaves no ErrFrame or global error behind` | present | present |
| `src/tests.zig` | `#1231 Row 6 & Row 7a: map iterator return codes and cross-thread ErrFrame isolation` | present | present |
| `src/tests.zig` | `#1231: concurrent mlx_set_error_handler dtor waits until in-flight error handler returns` | present | present |
| `src/tests.zig` | `#1231: runtime error-recording check catches unrecorded -1 and passes across failing mlx_* exports` | present | present |
| `src/tests.zig` | `#1231: user closures and error handlers run outside outer ErrFrame without losing or doubling errors` | present | present |
| `src/tests.zig` | `#1231: views made from bufferless tensors are refused where created with op, error, and shape/dtype` | present | present |
| `src/tests.zig` | `#1369 part3: stock_route batched/1-bit/nvfp4 QMM routing` | present | present |
| `src/tests.zig` | `#1369 stock_slicing: normalizeDynamicSliceInputs, validateDynamicSliceSize, computeDynamicSliceUpdateShape, dynamic copy plans` | present | present |
| `src/tests.zig` | `#1369: captureStart / captureStop route through hal.VTable and QsBackendVTable C bridge` | present | present |
| `src/tests.zig` | `#1450: fallible handle constructors, closure rc, re-entrant handler, long messages, nested handoff, and error-union entry points` | present | present |
| `src/tests.zig` | `#1468 stock_qqmm planQqmm and planGatherQqmm cover MLX 0.33.0 paths` | present | present |
| `src/tests.zig` | `#1468 stock_unary planUnaryPair: ToFP8 and FromFP8 kernel names and wpt` | present | present |
| `src/tests.zig` | `#409 step 1: K02 (llm.KV/appendKV) and K03 (ext.KvPool) deleted; K04 raw paged kernels removed from public API` | present | present |
| `src/tests.zig` | `#505: mlx.checkBinaryOpDType refuses bitwise and shift ops on float dtypes with InvalidDType` | present | present |
| `src/tests.zig` | `#858 PR 3: DeviceInfo.skuTier unifies mlx_nax_gemm, mlx_nax_qmm, mlx_nax_sdpa, and mlx SDPA 2-pass` | present | present |
| `src/tests.zig` | `#858 single observer: metal.zig derives DeviceInfo from qd_observe.QdObservation via capability.zig` | present | present |
| `src/tests.zig` | `Area 4 Slice B (#392 K01-K07): CommandBuffer full state-event table, zero backend calls on refusal` | present | present |
| `src/tests.zig` | `Area 4 Slice C (#392 F01-F04, F11): translated qs_metal.h facts & qs_encoder_set_buffers errors` | present | present |
| `src/tests.zig` | `D09 (#302 / #858): single-owner capability.naxEligible matches MLX rule (macOS 26.2+ and arch gen >= 17)` | present | present |
| `src/tests.zig` | `ENV-O (#740): registry reads QUICKSILVER_BACKEND_PATH directly from config.zig` | present | present |
| `src/tests.zig` | `ENV-O V1-V5 + docs/ENVIRONMENT.md drift: single-owner Memo lookup count, strict grammar, chip-independent CUDA formula, sticky error` | present | present |
| `src/tests.zig` | `FnConstants: Device and C exporter route validated *const FnConstants through kernelCompileFc` | present | present |
| `src/tests.zig` | `FnConstants: sorted canonical bytes, validation, and PipelineCache static key parity` | present | present |
| `src/tests.zig` | `K01-K06 (#392): old-API lifecycle regression tests (compile and fail on main)` | present | present |
| `src/tests.zig` | `K07 (#392): C backend and ext headers document command-buffer consumption and borrowed encoder_raw` | present | present |
| `src/tests.zig` | `P0a (#481): QS_EAGER_V2=0 vs =1 toggles Encoder dedup/lock-free while sticky tgmem reset stays always-on` | present | present |
| `src/tests.zig` | `P0a: config.Memo reads once and caches sticky InvalidEnvValue naming QS_EAGER_V2` | present | present |
| `src/tests.zig` | `PG-V1 T1/T3/T4 (#531): recording C vtable forwards all 8 new slots, config flags, and optionality parity` | present | present |
| `src/tests.zig` | `PG-V2a (#531): validatePluginVTable refuses every mandatory SLOT_MAP slot when NULL per kind` | present | present |
| `src/tests.zig` | `PG-V2a T5 (#531): headless recording vtable observes every SlabPool and Context residency, release, and arch op` | present | present |
| `src/tests.zig` | `PG-V2b (#531): ConstRing routes residency add/remove/commit through ctx.queue vtable` | present | present |
| `src/tests.zig` | `RecurrentStateSlot: enforces non-aliasing, backing storage, and matching sizes` | present | present |
| `src/tests.zig` | `RecurrentStateSlot: partial accept recomputes j accepted tokens from committed into provisional and matches plain decode bit-for-bit` | present | present |
| `src/tests.zig` | `RecurrentStateSlot: per-lane independence in batch of 2 and depth=1 ActiveLease guard` | present | present |
| `src/tests.zig` | `RecurrentStateSlot: reject restores committed state bit-for-bit` | present | present |
| `src/tests.zig` | `RecurrentStateSlot: reject then accept across four rounds matches plain decode bit-for-bit` | present | present |
| `src/tests.zig` | `RecurrentStateSlot: single copy callback idempotency, unbacked/offset guards, and unseeded accept refusal` | present | present |
| `src/tests.zig` | `ReplayGraph: K3 host-address-range overlap orders distinct handles on non-Metal and refuses dual-handle mutable aliasing on Metal` | present | present |
| `src/tests.zig` | `Tensor.tryReshapeView zero-copy strided views and copy fallbacks` | present | present |
| `src/tests.zig` | `VL-E1 R11: C ABI trampoline rejects unknown math mode and memory domain` | present | present |
| `src/tests.zig` | `VL-E1 R12: backend discovery records failed plugin loads and refuses silent fallback` | present | present |
| `src/tests.zig` | `VL-E1 R13: dynamic backend deviceInit preserves unknown warp_size 0` | present | present |
| `src/tests.zig` | `VL-E1 R14 (#249): QsOpDesc.flags defaults to 0 and requires explicit opt-in for DETERMINISTIC and REPLAYABLE` | present | present |
| `src/tests.zig` | `WaveEngine: graph replay entry/exit and back-to-back exec_arena barrier` | present | present |
| `src/tests.zig` | `WaveEngine: immutable managed weight reads do not consume recent_reads slots or overflow` | present | present |
| `src/tests.zig` | `WaveEngine: independent ops overlap with zero barriers; RAW/WAR/WAW emit barriers` | present | present |
| `src/tests.zig` | `WaveEngine: inline-bytes skipped; non-inline buf_raw==0 forces conservative barrier` | present | present |
| `src/tests.zig` | `a run-time kernel is logged once per name` | present | present |
| `src/tests.zig` | `backend ABI v4 (#1082): written_slots and has_written_slots roundtrip through both kernel_compile and kernel_compile_fc adapters` | present | present |
| `src/tests.zig` | `backend.metal: probe-enabled macOS test build exposes Metal test probes` | present | present |
| `src/tests.zig` | `backend.rdna4_hsa: strict GFX12 ISA guard accepts RDNA 4 and rejects RDNA 1-3.5 / CDNA` | present | present |
| `src/tests.zig` | `backend.registry (#427): successful load supersedes earlier per-kind failure record` | present | present |
| `src/tests.zig` | `backend.registry (#428): long plugin path produces non-empty truncated diagnostic preserving filename` | present | present |
| `src/tests.zig` | `backend.registry: QsBackendVTable C ABI exporter and dynamic registration` | present | present |
| `src/tests.zig` | `backend: HAL VTable selection and KernelBundle multi-target routing` | present | present |
| `src/tests.zig` | `buffer: #1022 WrapCache enclosing-span reuse and reverse-order convergence` | present | present |
| `src/tests.zig` | `buffer: computePageBoundsWithPage 4 KiB / 16 KiB / 64 KiB page boundary math` | present | present |
| `src/tests.zig` | `chooseStockRmsNorm and chooseStockLayerNorm match Stock MLX 0.33.0 cutoffs and threadgroup sizing (#1356/#1369)` | present | present |
| `src/tests.zig` | `compile_fuse (#1351 PR 2): extra activations, hc_act, gdn_g, and gdn_g_beta matcher` | present | present |
| `src/tests.zig` | `compile_fuse (#1351): prebuilt activation chain matcher and stock_binary routing` | present | present |
| `src/tests.zig` | `config + Hold: QUICKSILVER_STRICT_COW single-owner routing and Hold.cpuRefCount (#813)` | present | present |
| `src/tests.zig` | `custom_kernel: CbC reflection encoder invariants (written_slots OR, null refusal, inline refusal) (#875)` | present | present |
| `src/tests.zig` | `custom_kernel: MLX-compatible signature, shape_infos, attributes, and 31-slot guard` | present | present |
| `src/tests.zig` | `custom_kernel: computeShapeInfosWithHeader ignores inactive #if branches & comments (31-buffer QSA)` | present | present |
| `src/tests.zig` | `elementsAreDistinct refuses broadcast and overlapping layouts` | present | present |
| `src/tests.zig` | `encoder: live XOR recording refuses attachRecorder on live encoder and verifyLive dual state` | present | present |
| `src/tests.zig` | `ext.Registry: op arity caps (31 inputs, 16 outputs) enforced at registerOp and invokeOp (#785)` | present | present |
| `src/tests.zig` | `ext.plugin_registry: register, freeze, invoke, re-entrant compose, arity/backend/determinism guards, shutdown+deinit` | present | present |
| `src/tests.zig` | `ext.scheduler: single-recording, abort, overlap, poison/reset, overflow, and trace fixtures` | present | present |
| `src/tests.zig` | `flush_policy: defaults, validate boundaries, withDecodeOverride, limitFor, and shouldFlush` | present | present |
| `src/tests.zig` | `flush_policy: the MLX rule commits past stock's limits and leaves graph replays alone` | present | present |
| `src/tests.zig` | `hal.KernelBundle: sourceFor precedence, preflight fail-loudly, prebuilt precise refusal, and compileBundle dispatch` | present | present |
| `src/tests.zig` | `kernel_groups: DispatchTable reader lease (Busy, AlreadyReleased, zero leaks)` | present | present |
| `src/tests.zig` | `kernel_groups: KernelBundle.preflight vetoes empty/missing/invalid-prebuilt artifacts and pinned preflight refusal` | present | present |
| `src/tests.zig` | `kernel_groups: O(1) DispatchTable.get, out-of-bounds refusal, and 1-stage formatStartupLog` | present | present |
| `src/tests.zig` | `kernel_groups: Registry phase guards (NotFrozen, Frozen, Closed)` | present | present |
| `src/tests.zig` | `kernel_groups: deep copies isolate Registry and DispatchTable from caller stack buffers` | present | present |
| `src/tests.zig` | `kernel_groups: devmatch.seal failures at freeze() keep registry .building` | present | present |
| `src/tests.zig` | `kernel_groups: devmatch.selectFiltered deepest match, 6/6 permutation invariance, fallback veto, and recipe pins` | present | present |
| `src/tests.zig` | `kernel_groups: resolveDispatchTable OOM partway leaks zero memory and zero reader leases` | present | present |
| `src/tests.zig` | `kv ledger #225 P2: LeaseToken capability and abandonFaulted quarantine` | present | present |
| `src/tests.zig` | `kv ledger B02/B07/B10/B11: bind allocates pre-execute, cancel mid-step drains until unpin, radix refs stay live` | present | present |
| `src/tests.zig` | `kv ledger C01: contiguous_mode caps sequences to one page and pins until complete` | present | present |
| `src/tests.zig` | `kv ledger D02: out-of-order completion advances len strictly in bind order and failed writer poisons sequence` | present | present |
| `src/tests.zig` | `kv ledger E02/B05: copy-on-write on shared page preserves peer/radix page and rolls back cleanly on cancel` | present | present |
| `src/tests.zig` | `kv ledger E07/B03: end(keep_len) donates only full committed pages under min(keep_len,len) and attachPrefix verifies tokens` | present | present |
| `src/tests.zig` | `kv ledger P07/P08: close refuses active lease, closed ledger refuses ops, idempotent complete` | present | present |
| `src/tests.zig` | `kv ledger P11/B08: SeqHandle generation rejects stale reuse and retires at maxInt(u32) (immediate and via ending)` | present | present |
| `src/tests.zig` | `kv ledger R01/R02, planBind and Phase1 OOM sweeps (multi-item COW bind, end donation, attachPrefix)` | present | present |
| `src/tests.zig` | `kv ledger S03/S04/C02: auto-bind queue affinity, pipelined pending-len reads, completion-only len advance` | present | present |
| `src/tests.zig` | `kv ledger S05: rewind is shrink-only, releases tail pages, refuses open lease` | present | present |
| `src/tests.zig` | `kv ledger S09: lease owns independent table memory across interleaved steps` | present | present |
| `src/tests.zig` | `kv ledger T01: owner-thread check enforced on all mutations and owner-gated handoff` | present | present |
| `src/tests.zig` | `kv ledger attachPrefix refusals: draining, uncommitted, duplicate, non-empty seq, contiguous >1 page` | present | present |
| `src/tests.zig` | `lifecycle.hold: non-test process exit emits zero stderr diagnostic noise` | present | present |
| `src/tests.zig` | `llm preflight: capability_only built-ins never resolve as dispatchable kernels, fail-closed zero caps, and lastRegistryError preservation` | present | present |
| `src/tests.zig` | `llm preflight: every capability_only built-in is a subset of its launcher OpContract (or named unmigrated ops.* exception)` | present | present |
| `src/tests.zig` | `llm preflight: exhaustive 19,968-tuple comparison against legacy preflightOne locks exact diff set` | present | present |
| `src/tests.zig` | `llm preflight: frozen KernelRegistry and DeviceProfile drive Metal, CUDA, and RDNA4` | present | present |
| `src/tests.zig` | `llm_fusion: headless Step recording, deferral, flush order, OOM safety, and negative cases` | present | present |
| `src/tests.zig` | `llm_ref.f64ToBf16: single-rounded RNE avoids double-rounding at bf16 midpoints` | present | present |
| `src/tests.zig` | `metal copyH2D/copyD2H uses host_ptr directly without dereferencing raw Metal buffer` | present | present |
| `src/tests.zig` | `metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs` | present | present |
| `src/tests.zig` | `mlx: #1380 computeUnaryV2Grid exact N=1 coverage and refusal` | present | present |
| `src/tests.zig` | `mlx_* binding sites: every mlx_* AOT binding site resolves via math_mode owner (#919, #520 MM-2b)` | present | present |
| `src/tests.zig` | `mlx_compat: #1369 single-owner MLX_ENABLE_TF32 and MLX_DISABLE_COMPILE follow qsenv and runtime overrides` | present | present |
| `src/tests.zig` | `mlx_compat: exact mlx-c enum values and optional struct ABI layout` | present | present |
| `src/tests.zig` | `mlx_compat: qs_mlx_set_stream_cb_dispatches pre-init returns default 48 without persisting` | present | present |
| `src/tests.zig` | `mlx_nax_gemm & mlx_nax_sdpa: headless dispatch tests` | present | present |
| `src/tests.zig` | `mlx_sdpa_stock (#1345 PR 2): single-owner ops.stockSdpaChoice + planStockSdpaF16F32` | present | present |
| `src/tests.zig` | `native llm: backend-neutral CPU reference oracle (llm_ref)` | present | present |
| `src/tests.zig` | `native llm: projection contracts and backend preflight` | present | present |
| `src/tests.zig` | `native llm: view, slice and structured preflight errors` | present | present |
| `src/tests.zig` | `native llm_ref: every public op rejects usize-overflowing shape products (#1140)` | present | present |
| `src/tests.zig` | `native llm_ref: groupedLinear q4_g64_affine rejects short scales and biases (#364)` | present | present |
| `src/tests.zig` | `native ops keep main math mode when setMathOrder(.mlx) is active; mlx_abi compiles .mlx_stock (#919)` | present | present |
| `src/tests.zig` | `op_contract: isWriteInputSlot and single-owner MAX_METAL_BUFFERS invariants (#875)` | present | present |
| `src/tests.zig` | `order window: a buffer that is bound but not declared counts as written` | present | present |
| `src/tests.zig` | `order window: an operation that is too large for its record is sent whole, between barriers` | present | present |
| `src/tests.zig` | `order window: fusion never changes a value that can still be read, in random programs` | present | present |
| `src/tests.zig` | `order window: independent chains share waves, a single chain keeps its order and its barriers` | present | present |
| `src/tests.zig` | `order window: random programs keep every conflicting pair in order with a barrier between` | present | present |
| `src/tests.zig` | `order window: size 0 leaves the encoder alone, size 1 is program order` | present | present |
| `src/tests.zig` | `order window: the usual program order of an MLP fuses` | present | present |
| `src/tests.zig` | `order window: threadgroup memory of one operation does not reach its new neighbour; direct encoding flushes first` | present | present |
| `src/tests.zig` | `plugin-vtable B1: legacy qs_backend_plugin_init is only presence-checked via lookupSymbol and never called` | present | present |
| `src/tests.zig` | `plugin_boundary: acceptStruct, acceptStr, acceptLen, selfImage, and acceptCode` | present | present |
| `src/tests.zig` | `pool + backend: quickdevice slc_exclusive_bytes wiring and evictToLimitLocked SLC protection (#483 §4.4)` | present | present |
| `src/tests.zig` | `pool option 0 (§4.5.4 Tests 1 & 2): non-blocking parallel CPU scatter under headroom + backpressure under tight limit` | present | present |
| `src/tests.zig` | `pool: half-step sizeClassFor (4 KiB..1 GiB) & unpooled >1 GiB exactness` | present | present |
| `src/tests.zig` | `pool: setSlcBudget stores static chip SLC budget without quickdevice import (Rev 2.8 §4.4)` | present | present |
| `src/tests.zig` | `pool: timeline acquireForGpuTimeline prefers open_holds == 0; without one, small classes allocate and large ones reuse FIFO (#483, #579)` | present | present |
| `src/tests.zig` | `port-1369-part2 #2: CPU-stream FFT matches MLX pocketfft r2c/c2r/c2c/fftblue bit-for-bit` | present | present |
| `src/tests.zig` | `probeKernel selects dispatchable entries ahead of capability_only entries and falls back cleanly` | present | present |
| `src/tests.zig` | `random keys: one sequence per thread, seeding one leaves the others alone` | present | present |
| `src/tests.zig` | `readback: discrete VRAM guard, unbound refusal, stream_epoch fault propagation, and late deinit (Rev 2.8 §3.3)` | present | present |
| `src/tests.zig` | `replay: binding-metadata C-R4 post-schedule output patch slot live alias refusal` | present | present |
| `src/tests.zig` | `replay: binding-metadata P-W1a/P-W1b resolvePatch, Moves exact span parity, and D6 recorder refusal` | present | present |
| `src/tests.zig` | `replay: command recording, inline bytes pool, and patch slot bounds` | present | present |
| `src/tests.zig` | `residency #554: HoldContext residency budget, SlabPool idle unwiring, memory_limit trim, and teardown zero` | present | present |
| `src/tests.zig` | `stock_binary (#1362): routing contract matches Stock MLX v0.33.0` | present | present |
| `src/tests.zig` | `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` | present | present |
| `src/tests.zig` | `stock_conv.dispatch_conv_1D matches stock MLX 0.33.0 conv_1D_gpu dispatch rules (#1369)` | present | present |
| `src/tests.zig` | `stock_copy.planCopy and mapStockCopyUnit match Stock MLX 0.33.0 copy.cpp routing (#1369)` | present | present |
| `src/tests.zig` | `stock_fft: complex64 GPU array is refused by uint64/generic GPU ops (never runs uint64 kernel)` | present | present |
| `src/tests.zig` | `stock_fft: planFft covers Stockham, Rader, Bluestein, four-step pow2, and multi-upload Bluestein` | present | present |
| `src/tests.zig` | `stock_gated_delta & stock_sdpa_blocked (#1369): Stock MLX v0.33.0 decision and kernel-name contract` | present | present |
| `src/tests.zig` | `stock_gather_qmm: MLX 0.33.0's path, kernel name and grid for every kind of call` | present | present |
| `src/tests.zig` | `stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter` | present | present |
| `src/tests.zig` | `stock_kernel (#1369): collapse, 2-D grids and row slices match MLX 0.33.0` | present | present |
| `src/tests.zig` | `stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing` | present | present |
| `src/tests.zig` | `stock_quantize (#1369): stockQuantizeDims and stockFpQuantKernelName match Stock MLX 0.33.0` | present | present |
| `src/tests.zig` | `stock_reduce (#1362): Stock MLX v0.33.0 reduction decision & kernel mapping contract` | present | present |
| `src/tests.zig` | `stock_route (#1000): non-NAX plain MXFP8 and MXFP4 quantized_matmul routing` | present | present |
| `src/tests.zig` | `stock_route (#1360): bf16 4-bit and 2-bit single-row decode + 1-to-1 MLX decision/mapping split` | present | present |
| `src/tests.zig` | `stock_route (#1468): nvfp4 qmv_fast selects narrow r_2 on M5 Max (gen 17 s, N >= 4096)` | present | present |
| `src/tests.zig` | `stock_route (#579): bf16 affine quantized_matmul takes stock's kernels at 6 and 8 bits` | present | present |
| `src/tests.zig` | `stock_route (#579): float16 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` | present | present |
| `src/tests.zig` | `stock_route (#579): float32 AddMM routes (gemv_wide, gemv/gemv_t, steel fused/splitk NAX + non-NAX)` | present | present |
| `src/tests.zig` | `stock_route (#579): float32 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` | present | present |
| `src/tests.zig` | `stock_route.BatchDims.collapse merges the axes MLX's collapse_contiguous_dims merges (#1369)` | present | present |
| `src/tests.zig` | `stock_route.routeMatmul follows MLX 0.33.0's rules for float16 and bfloat16 (#1369)` | present | present |
| `src/tests.zig` | `stock_route.routeMatmul matches stock MLX 0.33.0 NAX and non-NAX rules (#579)` | present | present |
| `src/tests.zig` | `stock_route: #1484 complex64 matmul and gemv routing (non-NAX, small-dev tile, split-K complex64 partials)` | present | present |
| `src/tests.zig` | `stock_route: collapseGatherIndexDims matches MLX add_gather_strides_and_shapes` | present | present |
| `src/tests.zig` | `stock_sort.planSort matches Stock MLX 0.33.0 sort.cpp bn/multi-block/contiguous routing (#1369)` | present | present |
| `src/tests.zig` | `stock_ternary (#1369): Select picks MLX 0.33.0's kernel, layout and grid` | present | present |
| `src/tests.zig` | `types: Arena.init and allocBytes refuse align-up overflow without panicking` | present | present |
| `src/tests.zig` | `types: IEEE-754 RNE f32 <-> bf16 round-trip` | present | present |
| `src/tests.zig` | `types: Tensor contiguous shape, strides, reshape, and sliceDim0` | present | present |
| `src/tests.zig` | `types: alignUpChecked rounds up, rejects invalid alignments and overflow` | present | present |
| `src/tests.zig` | `types: ceilDiv and alignUp match boundary and non-wrapping semantics` | present | present |
| `src/tests.zig` | `weights: Safetensors __metadata__ validation and F8_E4M3/F8_E5M2/F64 dtypes` | present | present |
| `src/tests.zig` | `weights: SafetensorsFile.parseBuffer valid BF16/F32 and malformed bounds rejection` | present | present |
| `src/types.zig` | `#1155 Commit 1: TensorLoc variants, checked advanceBytes/advanceForReplay, rebindBuffer, withPatch, and C-ABI reconcile` | present | present |
| `src/types.zig` | `#1484: TensorLoc.shiftBytes and Tensor.shiftBytes signed shifts and underflow refusals` | present | present |
| `src/weights.zig` | `weights: AlignedWeightArena alignment predicate and mock slab rollover` | present | present |
| `src/weights.zig` | `weights: ShardedSafetensors in-memory index, 0-element & 0-D scalar tensors, and error guards` | present | present |
| `src/weights.zig` | `weights: ShardedSafetensors wrapTensor & wireAll with mock HAL and chunking` | present | present |
| `src/weights.zig` | `weights: ShardedSafetensors.openDir (indexed, model.safetensors, single *.safetensors, ambiguous) & openSingleFile` | present | present |
| `src/weights.zig` | `weights: isSafeShardFilename rejects path traversal, separators, and NUL` | present | present |
| `src/zigcheck/ep1.zig` | `error-path: State.init, checkFile, finalize` | present | present |
| `src/zigcheck/resolved_graph.zig` | `T-REACH resolved graph: reachability, non-test import refusal, fixed filters, unnamed tests, allowlist, and fail-closed (#1196)` | present | present |
| `src/zigcheck/resolved_graph.zig` | `error-path: checkManifestFile, checkManifestBytes, checkManifestBytesWithAllow, ImportWalker.enter, ImportWalker.exit, TestDeclCollector.enter` | present | present |
| `src/zigcheck/root.zig` | `error-path: listUncoveredWithOptions` | present | present |
| `src/zigcheck/rows/cap.zig` | `CAP-3 (#858 PR 3): Apple Silicon SKU substring literal 'Ultra' is confined to capability.zig` | present | present |
| `src/zigcheck/rows/cap.zig` | `CAP-3/4/5 (#304): device capability queries, sysctls, SKU heuristics, and sysfs/CUDA probes fail outside quickdevice` | present | present |
| `src/zigcheck/rows/cap.zig` | `live rows CAP-1 and CAP-2: confine capability rules and qd_observe to declared owners (runner.zig excluded)` | present | present |
| `src/zigcheck/rows/codec.zig` | `CODEC-1: fn_decls_only confines CPU codec twin declarations to their owners while allowing callers and re-exports` | present | present |
| `src/zigcheck/rows/env.zig` | `ENV-Z V6: ENV-1a, ENV-1b, ENV-2, ENV-3, ENV-4 catch every env read/write/lookup/plugin/registry-path bypass outside owners and pass inside owners` | present | present |
| `src/zigcheck/rows/env.zig` | `live row ENV-3 (D2): comptime qsenv.TABLE names confine non-POSIX env literals to qsenv while os_standard HOME passes` | present | present |
| `src/zigcheck/rows/ep1.zig` | `EP-1 coverage & binding: callee forms, manifest clone collisions, spread, and negative mutations` | present | present |
| `src/zigcheck/rows/ep1.zig` | `EP-1 listing & ratchet: force edges, named-test rejection, test_support import check, exact-key ZC-STALE/ZC-SCOPE` | present | present |
| `src/zigcheck/rows/ep1.zig` | `EP-1 live rows: shrink-only exact uncovered length pins` | present | present |
| `src/zigcheck/rows/ep1.zig` | `EP-1 trigger: allocator param, self-field allocator, nested folding, and non-triggers` | present | present |
| `src/zigcheck/rows/fs.zig` | `FS-1, FS-2, FS-D: live table invariants and FS-1 red/green fixtures` | present | present |
| `src/zigcheck/rows/fs.zig` | `FS-2 receiver_aware_calls: catches colliding raw openFile/openDir; allows safe APIs` | present | present |
| `src/zigcheck/rows/fs.zig` | `FS-D literal_arg: enforces literal Policy, catches escapes/aliases/@field, audits typed/entry/home_config/output with ZC-STALE` | present | present |
| `src/zigcheck/rows/fs.zig` | `FS-N (#965): raw std.c.madvise, std.c.MADV, and std.posix.MADV are forbidden outside packages/fsopen` | present | present |
| `src/zigcheck/rows/fs.zig` | `FS-N N4: catches @TypeOf base/init/return and .vtable.dir*/file* escapes; allows non-FS vtable and rowed @TypeOf` | present | present |
| `src/zigcheck/rows/fs.zig` | `FS-N std_path_gate: deny-by-default std paths, N1-N3, B1/B2, O2, and rev 2.3 owned env/loader` | present | present |
| `src/zigcheck/rows/fs.zig` | `FS-N5 extern_gate & FS-N6 no_inline_asm: catches all extern/asm forms, enforces B2 and D5 owner rows` | present | present |
| `src/zigcheck/rows/fus.zig` | `live row FUS-1: kill unauthorized KernelNode traversal` | present | present |
| `src/zigcheck/rows/kv.zig` | `KV-1/KV-2: Step.step_cmd and KvPool internal privacy boundaries (#225 Lane A)` | present | present |
| `src/zigcheck/rows/lg.zig` | `LG-1/LG-2/LG-3: license-gate single caller, decider, and policy-reader confinement (#250)` | present | present |
| `src/zigcheck/rows/llm_ref.zig` | `LLM-REF-LEN-1: forbids raw multiplications in .len guards and for-range bounds in src/llm_ref.zig (#1140)` | present | present |
| `src/zigcheck/rows/me.zig` | `live row ME-1: enforces one-owner ErrFrame facade, commitGlobalError, no unrecorded -1, and no ignored c_int calls` | present | present |
| `src/zigcheck/rows/mem.zig` | `MEM-P1 / MEM-P1a / MEM-P1b / MEM-P2 / MEM-P2a / MEM-P2b: bans retired P1/P2 memory names (#1121)` | present | present |
| `src/zigcheck/rows/mem.zig` | `MEM-P3/P3a/P3b (#1121 P3): retired compat shims, initFallback, charged, and ResidencySlot.resident rejected` | present | present |
| `src/zigcheck/rows/mo.zig` | `live row MO-3 (#919): mlx.zig must call .mlx_abi twins instead of native ops/mlx_* functions` | present | present |
| `src/zigcheck/rows/mo.zig` | `live rows MO-1 and MO-2 (#562): ops and mlx_* cannot read the default order or pick fast` | present | present |
| `src/zigcheck/rows/mp.zig` | `MP-1 and MP-2 enforce single-caller timeline acquire and timeline CB begin` | present | present |
| `src/zigcheck/rows/mu.zig` | `live row MU-1: rejects Metal/kernel source embeds in src/ while allowing non-Metal .tsv/.cu embeds` | present | present |
| `src/zigcheck/rows/oa.zig` | `OA-V1, OA-V1-W, OA-V1-OLD, OA-V1-Z2: validate* camel_prefix semantics, witness refusal, and dispatch confinement` | present | present |
| `src/zigcheck/rows/oa.zig` | `OA-V1-BO-M (#1155): forbids direct t.byteOffset() arithmetic in op_args_scope while allowing op_contract.byteOffset` | present | present |
| `src/zigcheck/rows/objc_pool.zig` | `OBJC-POOL-1/2/3: extern prefix gate, translate-c alias gate, and raw container confinement (#906)` | present | present |
| `src/zigcheck/rows/og.zig` | `OG-1..OG-4 enforce owner gate, residency ownership, commit path, and Hold single-RMW release` | present | present |
| `src/zigcheck/rows/og.zig` | `OG-2b MappedBacking: bans completion-thread Runtime refs (#1121)` | present | present |
| `src/zigcheck/rows/plg.zig` | `PG-V3 T7 (#531/#776): PLG-DLOPEN and PLG-METAL-C refuse non-owner loader and Metal C symbols` | present | present |
| `src/zigcheck/rows/plg.zig` | `zigcheck (#861): src/x_test.zig with extern \` | present | present |
| `src/zigcheck/rows/ps.zig` | `PS-1..PS-6 (#306 Slice B): page-size, align-only page_size_min, wrap/alloc owners, and join-key prefix guards` | present | present |
| `src/zigcheck/rows/qd.zig` | `live row QD-OVERLAY-1 (#366 / #826 Proof Test 9): confine project overlay filename to probe.project_overlay_name` | present | present |
| `src/zigcheck/rows/qd.zig` | `live row QD-PROBE-1 (#826 R9): only quickdevice probes (replaces QPK-2 and QPK-3)` | present | present |
| `src/zigcheck/rows/qd.zig` | `live row QD-RECIPE-1 (#953 B4): manifest.zig parseDepFromMap allow row removed` | present | present |
| `src/zigcheck/rows/qd.zig` | `live rows QD-RECIPE-1 and QD-RECIPE-2 (#826): single recipe YAML parser owner in recipes.zig` | present | present |
| `src/zigcheck/rows/qp_or.zig` | `QP-OR-1: catches every errno-level and domain absent marker in packages/quickpack/src/ and passes fsopen optional reads` | present | present |
| `src/zigcheck/rows/qp_or.zig` | `QP-OR-2: catches every error-dropping handler form at exact line:col and accepts error-returning handlers and cleanup catch {}` | present | present |
| `src/zigcheck/rows/qpk.zig` | `QPK-1: untrusted-git subcommand allowlist enforces single commit reader, listing owner, and staging clone` | present | present |
| `src/zigcheck/rows/qpk.zig` | `QPK-4: Lockfile.decodeForReader is restricted to lock_reader.zig and its manifest.zig definition` | present | present |
| `src/zigcheck/rows/qpk.zig` | `live rows QPK-LOCK-1/2/3, QPK-TARGET-1 (#953 R5/R6): ban device-profile & target-predicate routes in lock/selection files` | present | present |
| `src/zigcheck/rows/rep.zig` | `REP-LOC-1: single-owner binding-location write fence catches writes and allows reads` | present | present |
| `src/zigcheck/rows/rt.zig` | `RT-1 confines RuntimeOwner gate and TLS lease internals to RuntimeOwner (#777 D5)` | present | present |
| `src/zigcheck/rows/rt.zig` | `RT-2 confines RuntimeEpoch opening and raw-u64 epoch stream operations to owners (#1317)` | present | present |
| `src/zigcheck/rows/stdio.zig` | `STDIO-1: refuses positional writers on stdout/stderr (direct, aliased, @field) and allows writerStreaming and non-stdio writers (#1075)` | present | present |
| `src/zigcheck/rows/tl.zig` | `live row TL-1: kill unauthorized process-spawn entry points` | present | present |
| `src/zigcheck/rows/tns.zig` | `MLX-BOX-1 confines _tensor_raw, viewBaseTensor, rawBoxFromArr, and raw()/rawConst() to owner decls` | present | present |
| `src/zigcheck/rows/tns.zig` | `MLX-FALLBACK-1 rejects silent *_fallback routes and legacy SDPA wrappers in MLX compat` | present | present |
| `src/zigcheck/rows/tns.zig` | `MLX-MATH-1 and MLX-MATH-2 forbid transcendental builtins and std.math calls outside host_libm.zig` | present | present |
| `src/zigcheck/rows/tns.zig` | `TNS-LOC-1 confines TensorLoc and tensor_loc to src/types.zig outside test blocks` | present | present |
| `src/zigcheck/rows/to.zig` | `live row TO-1: bans raw operand constructors, aliases, and ad-hoc RNGs in kernel data tests` | present | present |
| `src/zigcheck/rows/ver.zig` | `live row VER-1: kill version constant bypasses` | present | present |
| `src/zigcheck/rules.zig` | `error-path: Walker.evalNoLiteralLaunchSizeRules` | present | present |
| `src/zigcheck/rules.zig` | `error-path: Walker.evalNoRawMulInLenGuardRules` | present | present |
| `src/zigcheck/rules.zig` | `error-path: Walker.evalNoUnrecordedNegOneReturnRules` | present | present |
| `src/zigcheck/tests.zig` | `#467 item 1: HandlerChecker walks deep expressions iteratively without stack overflow` | present | present |
| `src/zigcheck/tests.zig` | `#467 items 2 & 3: 500k semicolons parse-error cap & shared 16 MiB exact boundary in resolved_graph` | present | present |
| `src/zigcheck/tests.zig` | `MG-1: resolved_graph multi-seed alias closure catches leaf alias_root3, direct/transitive/test-block aliases, and fails closed` | present | present |
| `src/zigcheck/tests.zig` | `ZC1 test 1: no_builtin failing (exact line:col), clean comments/strings, owners, and allow` | present | present |
| `src/zigcheck/tests.zig` | `ZC1 test 2: computed @field and @errorFromInt fail closed; literal @field passes` | present | present |
| `src/zigcheck/tests.zig` | `ZC1 test 3: bad escape sequences in string literals and quoted idents fail with ZC-PARSE` | present | present |
| `src/zigcheck/tests.zig` | `ZC1 test 4: violation after a test block fails; *_test.zig and *_tests.zig are both checked` | present | present |
| `src/zigcheck/tests.zig` | `ZC1 test 5: fail-closed self-test across parse, bytes, symlinks, reads, scope, stale, and skips` | present | present |
| `src/zigcheck/tests.zig` | `ZC1 test 6: no_builtin kills its fixture iff active` | present | present |
| `src/zigcheck/tests.zig` | `ast.children reachability: every node in every repo .zig file and Zig lib/std visited once` | present | present |
| `src/zigcheck/tests.zig` | `ast.collectNameTokens (#962): checkAllAllocationFailures has no leak across all 4 append sites` | present | present |
| `src/zigcheck/tests.zig` | `ast.position: classifies parent roles, strips ONLY grouped_expression, distinguishes tuple vs named container fields` | present | present |
| `src/zigcheck/tests.zig` | `live table invariants: unique row ids, sorted families, non-empty allow .name pins, and all rows/*.zig registered` | present | present |
| `src/zigcheck/tests.zig` | `names_only_in_owners: all bypass forms caught at exact line:col with passing controls` | present | present |
| `src/zigcheck/tests.zig` | `names_only_in_owners: template property test across wrappers, receivers, positions, and aliases` | present | present |
| `src/zigcheck/tests.zig` | `no_binop_on_field: inverted position checks, exact line:col, passing controls, and template property test` | present | present |
| `src/zigcheck/tests.zig` | `resolved_graph (#962): checkAllAllocationFailures has no double free or leak` | present | present |
| `src/zigcheck/tests.zig` | `robustness: iterative walk on deep nesting, single ZC-PARSE finding per file, exact 16 MiB walk boundary` | present | present |
| `src/zigcheck/twin_ns.zig` | `error-path: State.init, collectTwinsFromTree, ScanCtx.recordUse, ScanCtx.enter, ScanCtx.exit, checkFile, finalize` | present | present |
| `src/zigcheck/walk.zig` | `error-path: collectZigFiles` | present | present |
| `src/zigcheck/walk.zig` | `error-path: readFileLimited` | present | present |
| `tests/consumer/main.zig` | `B-T4 consumer dep.module embeds all precompiled metal_units entries on macOS` | present | present |

</details>
