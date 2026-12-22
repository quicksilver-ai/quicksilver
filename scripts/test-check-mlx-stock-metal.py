#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-test for scripts/check-mlx-stock-metal.py (#1060).

Verifies:
  1. Live repo `packages/mlx_stock_metal/` passes cleanly.
  2. One edited byte in `jit/utils_preamble.metal` fails closed (SHA-256 mismatch).
  3. One unlisted `.metal` / `.h` file under `packages/mlx_stock_metal/` fails closed.
  4. One dropped row from `MANIFEST.sha256` fails closed.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys
import tempfile

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
LIVE_PKG_DIR = REPO_ROOT / "packages" / "mlx_stock_metal"

spec = importlib.util.spec_from_file_location("check_mlx_stock_metal", SCRIPTS_DIR / "check-mlx-stock-metal.py")
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def copy_pkg(dst: pathlib.Path) -> pathlib.Path:
    target = dst / "mlx_stock_metal"
    shutil.copytree(LIVE_PKG_DIR, target)
    return target


def main() -> int:
    # 1. Live repo passes.
    errs = mod.check_package(LIVE_PKG_DIR)
    if errs:
        print(f"FAIL live repo check: {errs}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)

        # 2. One edited byte must fail with SHA-256 mismatch.
        pkg1 = copy_pkg(base / "t1")
        pre = pkg1 / "jit" / "utils_preamble.metal"
        raw = bytearray(pre.read_bytes())
        raw[-1] ^= 0x01
        pre.write_bytes(bytes(raw))
        e1 = mod.check_package(pkg1)
        if not any("SHA-256 mismatch" in e for e in e1):
            print(f"FAIL negative test 1 (1 edited byte): expected SHA-256 mismatch, got {e1}", file=sys.stderr)
            return 1

        # 3. One unlisted vendored file must fail.
        pkg2 = copy_pkg(base / "t2")
        (pkg2 / "jit" / "extra.metal").write_text("// rogue\n", encoding="utf-8")
        e2 = mod.check_package(pkg2)
        if not any("unlisted vendored file" in e for e in e2):
            print(f"FAIL negative test 2 (unlisted file): expected unlisted error, got {e2}", file=sys.stderr)
            return 1

        # 4. Dropping the manifest row must fail.
        pkg3 = copy_pkg(base / "t3")
        mpath = pkg3 / "MANIFEST.sha256"
        kept = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if "utils_preamble.metal" not in ln]
        mpath.write_text("\n".join(kept) + "\n", encoding="utf-8")
        e3 = mod.check_package(pkg3)
        if not any("missing required entry" in e for e in e3):
            print(f"FAIL negative test 3 (dropped row): expected missing required entry, got {e3}", file=sys.stderr)
            return 1

    print("test-check-mlx-stock-metal: PASS (live repo + 3 negative tamper tests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
