# Quickpack verification

[Quickpack epic](QUICKPACK-EPIC.md) · [Support and layout](QUICKPACK-SUPPORT.md)

**Status:** reference page for quicksilver-ai/quicksilver main, checked against cc360cf3 on 2026-12-21. We checked the patcher differential suite sentence against bfe67641 on 2026-12-23, and its skip rule against #1516 (139d0e54) on 2026-12-24.

This page names the main commands that check Quickpack and Quickdevice behavior. The workflow files are the full record of what runs: [ci.yml](../.github/workflows/ci.yml) and [release-qpk.yml](../.github/workflows/release-qpk.yml). Each entry point names the suites it runs, so this page does not list them.

## CI

[ci.yml](../.github/workflows/ci.yml) runs these entry points:

- `zig build test` runs the Zig unit tests, which include `packages/quickpack/src/tests.zig` and `packages/quickdevice/src/tests.zig`.
- In `packages/quickdevice`, `zig build test cli` runs the package's own tests and builds its CLI. `test-selection.py` then checks recipe selection through that CLI. It uses paths relative to `packages/quickdevice`.
- `scripts/test-qpk-projects.sh` runs the shell and Python fixture suites against the built `qpk`.
- `scripts/test-qpk-release-dry-run.sh` runs the release steps against the built `qpk` and `quickdevice` without publishing anything. It runs in its own job, `quickpack-release-linux`, under the same conditions as the Linux Quickpack project suites.
- `scripts/check-qpk-recovery.sh` builds the fault-injection binary `qpk-fault-cli`. It then runs `scripts/test-qpk-recovery.sh` with it.
- `scripts/test-package-qpk.sh --native` checks the native Quickpack package.
- `scripts/test-qpk-acceptance.sh` runs the acceptance flow and writes the receipt that [QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md) describes.
- The patcher differential suite, `scripts/test-qpk-patch-differential.py`, runs in the `quickpack-linux` CI job. That job runs on pushes to `main` and `ci-batch/**`, in the merge queue, on the daily schedule, and on pull requests that touch Quickpack paths. A push to `main` whose tree a green merge batch tested skips it, and so does a scheduled run on a commit that an earlier scheduled run passed. It compares each generated case with strict `git apply -p1`. It drives the patcher through `zig build qpk-patch-probe`, an executable that the release does not ship.

## Release workflow

[release-qpk.yml](../.github/workflows/release-qpk.yml) runs these entry points:

- `zig build quickpack-test` and `zig build quickdevice-test`.
- `scripts/check-qpk-recovery.sh`, `scripts/test-qpk-projects.sh`, `scripts/test-qpk-release-dry-run.sh` and `scripts/test-qpk-acceptance.sh`, as in CI.
- `scripts/test-qpk-installer.sh` rehearses the signed installer. Only the release workflow runs it.
- `scripts/test-qpk-receipts.py` changes a real native receipt to check that the release gate refuses it.
- On a manual start with `dry_run` set, which is the default, the `rehearse-publish` job runs `scripts/prepare-qpk-release.sh` and `scripts/rehearse-qpk-release.py`. They assemble the release files and run `qpk publish` and the installer against a local stand-in for GitHub. Nothing is tagged or published.
