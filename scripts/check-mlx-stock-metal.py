#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify packages/mlx_stock_metal/MANIFEST.sha256 byte-for-byte (#1060).

Single owner for all vendored Stock MLX 0.33.0 Metal sources (the JIT utils()
preamble and any subdirectory tree of Stock MLX Metal headers).

Fails closed on:
  - any single edited byte in any manifest-listed file,
  - any unlisted file anywhere under packages/mlx_stock_metal/ (outside the
    fixed top-level package metadata files: MANIFEST.sha256, NOTICE, root.zig,
    quickpack.yaml, quickpack.lock, adapters/mlx.yaml),
  - any missing required row (`jit/utils_preamble.metal`) or duplicate/malformed manifest row.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PKG_DIR = REPO_ROOT / "packages" / "mlx_stock_metal"
PACKAGE_META_FILES = frozenset({"MANIFEST.sha256", "NOTICE", "root.zig", "quickpack.yaml", "quickpack.lock", "adapters/mlx.yaml"})
REQUIRED_ENTRIES = ("jit/utils_preamble.metal",)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def check_package(pkg_dir: pathlib.Path, required_entries: tuple[str, ...] = REQUIRED_ENTRIES) -> list[str]:
    errors: list[str] = []
    manifest_path = pkg_dir / "MANIFEST.sha256"
    if not manifest_path.is_file():
        return [f"missing manifest: {manifest_path}"]

    pinned: dict[str, str] = {}
    for lineno, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or not HEX64_RE.match(parts[0]):
            errors.append(f"MANIFEST.sha256:{lineno}: malformed row: {raw!r}")
            continue
        digest, rel = parts[0], parts[1]
        if rel.startswith("/") or ".." in pathlib.PurePosixPath(rel).parts:
            errors.append(f"MANIFEST.sha256:{lineno}: invalid relative path: {rel!r}")
            continue
        if rel in pinned:
            errors.append(f"MANIFEST.sha256:{lineno}: duplicate entry: {rel}")
            continue
        pinned[rel] = digest

    if not pinned:
        errors.append("MANIFEST.sha256: manifest has no entries")

    for req in required_entries:
        if req not in pinned:
            errors.append(f"MANIFEST.sha256: missing required entry {req!r}")

    for rel, want_sha in sorted(pinned.items()):
        fpath = pkg_dir / rel
        if not fpath.is_file():
            errors.append(f"MANIFEST.sha256: listed file missing on disk: {rel}")
            continue
        got_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if got_sha != want_sha:
            errors.append(f"MANIFEST.sha256: SHA-256 mismatch for {rel}: got {got_sha}, want {want_sha}")

    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg_dir).as_posix()
        if rel in PACKAGE_META_FILES:
            continue
        if rel not in pinned:
            errors.append(f"unlisted vendored file in {pkg_dir.name}: {rel}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkg-dir", type=pathlib.Path, default=DEFAULT_PKG_DIR)
    args = ap.parse_args()

    errs = check_package(args.pkg_dir)
    if errs:
        for e in errs:
            print(f"check-mlx-stock-metal FAIL: {e}", file=sys.stderr)
        return 1
    manifest_lines = [
        ln.strip()
        for ln in (args.pkg_dir / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    print(f"check-mlx-stock-metal: OK ({len(manifest_lines)} manifest entries verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
