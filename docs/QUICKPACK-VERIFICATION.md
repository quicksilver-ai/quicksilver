# Quickpack verification

[Quickpack epic](QUICKPACK-EPIC.md) · [Support and layout](QUICKPACK-SUPPORT.md) · [Lean verification](LEAN-VERIFICATION.md)

The former hand-written Lean protocol models (`Quickpack.lean`, `Protocols.lean`) and `qpk-mutations.py` have been retired in favor of executable native Quickpack tests and automated LLVM IR verification for kernel equivalence (#298).

## Executable verification

Quickpack reproducibility, lock validation, device selection, staging, rollback, GC, license classification, and approval checks are verified directly by native Zig unit tests and shell/Python fixture suites:

- `zig build test` (`packages/quickpack/src/tests.zig`, `packages/quickdevice/src/tests.zig`)
- `scripts/test-qpk-selection.sh`, `scripts/test-qpk-migration.sh`, `scripts/test-qpk-sources.py`, `scripts/test-qpk-device-profile.sh`, `scripts/test-adapters.sh`
- `scripts/test-qpk-patch-differential.py` (unified diff patcher against strict `git apply -p1`, via the non-shipped `zig build qpk-patch-probe` executable)
- `packages/quickdevice/test-selection.py`
