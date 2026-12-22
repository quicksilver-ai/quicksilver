# Quickpack verification

**Status:** reference page for quicksilver-ai/quicksilver main, checked against cc360cf3 on 2026-12-21.

[Quickpack epic](QUICKPACK-EPIC.md) · [Support and layout](QUICKPACK-SUPPORT.md)

This page names the commands that check Quickpack and Quickdevice behavior. It is the one list of their test entry points. Each entry point names the suites it runs, so this page does not list them.

## Executable verification

CI ([ci.yml](../.github/workflows/ci.yml)) and the release workflow ([release-qpk.yml](../.github/workflows/release-qpk.yml)) run these entry points:

- `zig build test` runs the Zig unit tests, which include `packages/quickpack/src/tests.zig` and `packages/quickdevice/src/tests.zig`.
- `scripts/test-qpk-projects.sh` runs the shell and Python fixture suites against the built `qpk`.
- `scripts/check-qpk-recovery.sh` builds a fault-injection `qpk`. It then runs `scripts/test-qpk-recovery.sh` and `scripts/test-qpk-runtime.sh` with it.
- `packages/quickdevice/test-selection.py` checks recipe selection through the built `quickdevice` CLI.
- `scripts/test-package-qpk.sh --native` checks the native Quickpack package in CI.
- `scripts/test-qpk-acceptance.sh` runs the acceptance flow and writes the receipt that [QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md) describes. CI and the release workflow both run it.
- `scripts/test-qpk-installer.sh` rehearses the signed installer in the release workflow.
- The patcher differential suite, `scripts/test-qpk-patch-differential.py`, runs only on pushes to `main`. It compares each generated case with strict `git apply -p1`. It drives the patcher through `zig build qpk-patch-probe`, an executable that the release does not ship.
