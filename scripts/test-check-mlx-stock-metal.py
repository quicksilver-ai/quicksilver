#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-test for scripts/check-mlx-stock-metal.py and scripts/sync-mlx-stock-metal.py (#1060, #1424).

Verifies:
  1. Live repo `packages/mlx_stock_metal/` passes cleanly.
  2. One edited byte in `jit/utils_preamble.metal` fails closed (SHA-256 mismatch).
  3. Unlisted files (`.metal` and non-Metal suffixes like `.inc`) fail closed.
  4. Dropping a `.sha256` sidecar fails closed.
  5. Multi-header subdirectory trees (`mlx/backend/metal/kernels/...`) pass when pinned
     by `<file>.sha256` and fail on any single edited byte or missing file.
  6. Editing both `jit/utils_preamble.metal` and `jit/utils_preamble.metal.sha256` together
     is still rejected by `sync-mlx-stock-metal.py --check-only` against the stock archive.
  7. `sync-mlx-stock-metal.py` write mode leaves all other `.sha256` sidecars untouched.
  8. A checked-in `MANIFEST.sha256` fails closed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import shutil
import sys
import tempfile

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
LIVE_PKG_DIR = REPO_ROOT / "packages" / "mlx_stock_metal"


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


mod = load_module("check_mlx_stock_metal", SCRIPTS_DIR / "check-mlx-stock-metal.py")
sync_mod = load_module("sync_mlx_stock_metal", SCRIPTS_DIR / "sync-mlx-stock-metal.py")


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

        # 3a. One unlisted .metal file must fail.
        pkg2 = copy_pkg(base / "t2")
        (pkg2 / "jit" / "extra.metal").write_text("// rogue\n", encoding="utf-8")
        e2 = mod.check_package(pkg2)
        if not any("unlisted vendored file" in e for e in e2):
            print(f"FAIL negative test 2a (unlisted .metal): expected unlisted error, got {e2}", file=sys.stderr)
            return 1

        # 3b. One unlisted non-Metal file (.inc) must also fail.
        pkg2b = copy_pkg(base / "t2b")
        (pkg2b / "jit" / "extra.inc").write_text("// rogue inc\n", encoding="utf-8")
        e2b = mod.check_package(pkg2b)
        if not any("unlisted vendored file" in e for e in e2b):
            print(f"FAIL negative test 2b (unlisted .inc): expected unlisted error, got {e2b}", file=sys.stderr)
            return 1

        # 4. Dropping the sidecar must fail.
        pkg3 = copy_pkg(base / "t3")
        (pkg3 / "jit" / "utils_preamble.metal.sha256").unlink()
        e3 = mod.check_package(pkg3)
        if not any("missing required entry" in e for e in e3):
            print(f"FAIL negative test 3 (dropped sidecar): expected missing required entry, got {e3}", file=sys.stderr)
            return 1

        # 5. Multi-header subdirectory tree passes when pinned, fails on 1 edited byte or missing file.
        pkg4 = copy_pkg(base / "t4")
        h1 = pkg4 / "mlx" / "backend" / "metal" / "kernels" / "steel" / "synthetic_tree_a.h"
        h2 = pkg4 / "mlx" / "backend" / "metal" / "kernels" / "steel" / "synthetic_tree_b.h"
        h1.parent.mkdir(parents=True, exist_ok=True)
        h1_bytes = b"// stock gemm header\n"
        h2_bytes = b"// stock defines header\n"
        h1.write_bytes(h1_bytes)
        h2.write_bytes(h2_bytes)
        h1.with_name(h1.name + ".sha256").write_text(hashlib.sha256(h1_bytes).hexdigest() + "\n", encoding="utf-8")
        h2.with_name(h2.name + ".sha256").write_text(hashlib.sha256(h2_bytes).hexdigest() + "\n", encoding="utf-8")
        e4 = mod.check_package(pkg4)
        if e4:
            print(f"FAIL test 4 (multi-header tree): expected pass, got {e4}", file=sys.stderr)
            return 1
        h1.write_bytes(b"// stock gemm headeR\n")
        e4b = mod.check_package(pkg4)
        if not any("SHA-256 mismatch" in e for e in e4b):
            print(f"FAIL test 4b (edited tree header): expected SHA-256 mismatch, got {e4b}", file=sys.stderr)
            return 1
        h2.unlink()
        e4c = mod.check_package(pkg4)
        if not any("listed file missing on disk" in e for e in e4c):
            print(f"FAIL test 4c (missing listed file): expected missing file error, got {e4c}", file=sys.stderr)
            return 1

        # 6. Editing BOTH utils_preamble.metal and its .sha256 sidecar passes self-check
        #    but MUST FAIL sync-mlx-stock-metal.py --check-only against the stock binary.
        pkg5 = copy_pkg(base / "t5")
        pre5 = pkg5 / "jit" / "utils_preamble.metal"
        orig_bytes = pre5.read_bytes()
        fake_lib = base / "fake_libmlx.dylib"
        fake_lib.write_bytes(b"\x00header\x00" + orig_bytes + b"\x00trailer\x00")
        ok_clean, msg_clean = sync_mod.check_against_source(fake_lib, pkg5, REPO_ROOT / "scripts" / "ci" / "pins.tsv")
        if not ok_clean:
            print(f"FAIL test 5a (clean sync check): {msg_clean}", file=sys.stderr)
            return 1
        tampered = bytearray(orig_bytes)
        tampered[-1] ^= 0x01
        pre5.write_bytes(bytes(tampered))
        new_sha = hashlib.sha256(bytes(tampered)).hexdigest()
        (pkg5 / "jit" / "utils_preamble.metal.sha256").write_text(new_sha + "\n", encoding="utf-8")
        if mod.check_package(pkg5):
            print("FAIL test 5b: expected self-check to pass when file+sidecar both edited", file=sys.stderr)
            return 1
        ok_tamper, msg_tamper = sync_mod.check_against_source(fake_lib, pkg5, REPO_ROOT / "scripts" / "ci" / "pins.tsv")
        if ok_tamper or "differs from" not in msg_tamper:
            print(f"FAIL test 5c (file+sidecar tamper vs stock): expected failure, got ok={ok_tamper} msg={msg_tamper}", file=sys.stderr)
            return 1

        # 7. sync-mlx-stock-metal.py write mode preserves all other sidecars.
        pkg6 = copy_pkg(base / "t6")
        extra_h = pkg6 / "mlx" / "backend" / "metal" / "kernels" / "extra_keep.h"
        extra_bytes = b"// keep me across sync\n"
        extra_h.write_bytes(extra_bytes)
        extra_sha = extra_h.with_name(extra_h.name + ".sha256")
        extra_sha.write_text(hashlib.sha256(extra_bytes).hexdigest() + "\n", encoding="utf-8")
        sync_mod.sync_preamble(fake_lib, pkg6, REPO_ROOT / "scripts" / "ci" / "pins.tsv")
        if not extra_sha.is_file():
            print("FAIL test 6a (sync write mode dropped extra sidecar)", file=sys.stderr)
            return 1
        if not (pkg6 / "mlx" / "backend" / "metal" / "kernels" / "defines.h.sha256").is_file():
            print("FAIL test 6b (sync write mode dropped existing sidecars)", file=sys.stderr)
            return 1
        e6 = mod.check_package(pkg6)
        if e6:
            print(f"FAIL test 6c (post-sync check_package): {e6}", file=sys.stderr)
            return 1

        # 8. Checked-in MANIFEST.sha256 must fail closed.
        pkg7 = copy_pkg(base / "t7")
        (pkg7 / "MANIFEST.sha256").write_text("# stale\n", encoding="utf-8")
        e7 = mod.check_package(pkg7)
        if not any("MANIFEST.sha256 must not be checked in" in e for e in e7):
            print(f"FAIL test 7 (checked-in MANIFEST.sha256): expected rejection, got {e7}", file=sys.stderr)
            return 1

    print("test-check-mlx-stock-metal: PASS (live repo + tree + sync write preservation + 8 negative tamper tests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
