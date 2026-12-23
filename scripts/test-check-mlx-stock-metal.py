#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-test for scripts/check-mlx-stock-metal.py.

Verifies:
  1. Live repo `packages/mlx_stock_metal/` passes cleanly.
  2. One edited byte in a manifest-listed header fails closed (SHA-256 mismatch).
  3. One unlisted `.metal` / `.h` file anywhere under `packages/mlx_stock_metal/` fails closed.
  4. One dropped row from `MANIFEST.sha256` fails closed (unlisted vendored file).
  5. One missing file on disk for a manifest row fails closed.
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


def first_entry(pkg_dir: pathlib.Path) -> str:
    for raw in (pkg_dir / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            return line.split()[1]
    raise AssertionError("MANIFEST.sha256 has no entries")


def main() -> int:
    # 1. Live repo passes.
    errs = mod.check_package(LIVE_PKG_DIR)
    if errs:
        print(f"FAIL live repo check: {errs}", file=sys.stderr)
        return 1

    sample_rel = first_entry(LIVE_PKG_DIR)

    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)

        # 2. One edited byte must fail with SHA-256 mismatch.
        pkg1 = copy_pkg(base / "t1")
        target = pkg1 / sample_rel
        raw = bytearray(target.read_bytes())
        raw[-1] ^= 0x01
        target.write_bytes(bytes(raw))
        e1 = mod.check_package(pkg1)
        if not any("SHA-256 mismatch" in e for e in e1):
            print(f"FAIL negative test 1 (1 edited byte): expected SHA-256 mismatch, got {e1}", file=sys.stderr)
            return 1

        # 3. One unlisted vendored file in a nested directory must fail.
        pkg2 = copy_pkg(base / "t2")
        rogue = pkg2 / "mlx" / "backend" / "metal" / "kernels" / "extra.h"
        rogue.parent.mkdir(parents=True, exist_ok=True)
        rogue.write_text("// rogue\n", encoding="utf-8")
        e2 = mod.check_package(pkg2)
        if not any("unlisted vendored file" in e for e in e2):
            print(f"FAIL negative test 2 (unlisted file): expected unlisted error, got {e2}", file=sys.stderr)
            return 1

        # 4. Dropping a manifest row must fail (file on disk is now unlisted).
        pkg3 = copy_pkg(base / "t3")
        mpath = pkg3 / "MANIFEST.sha256"
        kept = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if sample_rel not in ln]
        mpath.write_text("\n".join(kept) + "\n", encoding="utf-8")
        e3 = mod.check_package(pkg3)
        if not any("unlisted vendored file" in e for e in e3):
            print(f"FAIL negative test 3 (dropped row): expected unlisted vendored file, got {e3}", file=sys.stderr)
            return 1

        # 5. Deleting a manifest-listed file must fail.
        pkg4 = copy_pkg(base / "t4")
        (pkg4 / sample_rel).unlink()
        e4 = mod.check_package(pkg4)
        if not any("listed file missing on disk" in e for e in e4):
            print(f"FAIL negative test 4 (missing file): expected missing file error, got {e4}", file=sys.stderr)
            return 1

    print("test-check-mlx-stock-metal: PASS (live repo + 4 negative tamper tests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
