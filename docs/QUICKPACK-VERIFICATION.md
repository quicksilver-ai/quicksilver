# Quickpack verification

[Quickpack epic](QUICKPACK-EPIC.md) · [Support and layout](QUICKPACK-SUPPORT.md)

## Executable verification

Quickpack reproducibility, lock validation, device selection, staging, rollback, GC, license classification, and approval checks are verified directly by native Zig unit tests and shell/Python fixture suites:

- `zig build test` (`packages/quickpack/src/tests.zig`, `packages/quickdevice/src/tests.zig`)
- `scripts/test-qpk-selection.sh`, `scripts/test-qpk-migration.sh`, `scripts/test-qpk-sources.py`, `scripts/test-qpk-device-profile.sh`, `scripts/test-adapters.sh`
- `scripts/test-qpk-patch-differential.py` (unified diff patcher against strict `git apply -p1`, via the non-shipped `zig build qpk-patch-probe` executable)
- `packages/quickdevice/test-selection.py`
