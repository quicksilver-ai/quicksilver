#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify per-file `<file>.sha256` sidecars under `packages/mlx_stock_metal/` (#1060, #1424).

Single owner for all vendored Stock MLX 0.33.0 Metal sources (the JIT utils()
preamble and any subdirectory tree of Stock MLX Metal headers). Each vendored
file `<rel>` sits next to a 1-line `<rel>.sha256` sibling (no shared manifest).

Fails closed on:
  - any single edited byte in any vendored file,
  - any vendored file missing its `.sha256` sibling,
  - any orphan `.sha256` file without a matching vendored file,
  - any malformed `.sha256` sidecar or leftover checked-in `MANIFEST.sha256`,
  - any missing required entry (`jit/utils_preamble.metal`).
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PKG_DIR = REPO_ROOT / "packages" / "mlx_stock_metal"
PACKAGE_META_FILES = frozenset({"NOTICE", "README.md", "build.zig", "build.zig.zon", "root.zig", "quickpack.yaml", "quickpack.lock", "adapters/mlx.yaml"})
REQUIRED_ENTRIES = ("jit/utils_preamble.metal",)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def read_sha256_sidecar(sidecar: pathlib.Path) -> tuple[str | None, str | None]:
    raw = sidecar.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) != 1 or not HEX64_RE.match(lines[0]):
        return None, f"malformed .sha256 sidecar {sidecar.name}: expected single 64-hex digest"
    return lines[0], None


def check_package(pkg_dir: pathlib.Path, required_entries: tuple[str, ...] = REQUIRED_ENTRIES) -> list[str]:
    errors: list[str] = []
    if not pkg_dir.is_dir():
        return [f"missing package dir: {pkg_dir}"]

    if (pkg_dir / "MANIFEST.sha256").exists():
        errors.append("MANIFEST.sha256 must not be checked in; use per-file <file>.sha256 sidecars")

    pinned: dict[str, str] = {}
    vendored: set[str] = set()

    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg_dir).as_posix()
        if rel in PACKAGE_META_FILES or rel == "MANIFEST.sha256":
            continue
        if rel.endswith(".sha256"):
            target_rel = rel[: -len(".sha256")]
            digest, err = read_sha256_sidecar(p)
            if err:
                errors.append(f"{rel}: {err}")
                continue
            pinned[target_rel] = digest
        else:
            vendored.add(rel)

    if not pinned:
        errors.append("packages/mlx_stock_metal: no .sha256 sidecars found")

    for req in required_entries:
        if req not in pinned:
            errors.append(f"missing required entry {req!r} (expected {req}.sha256)")

    for rel, want_sha in sorted(pinned.items()):
        fpath = pkg_dir / rel
        if not fpath.is_file():
            errors.append(f"{rel}.sha256: listed file missing on disk: {rel}")
            continue
        got_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if got_sha != want_sha:
            errors.append(f"{rel}: SHA-256 mismatch: got {got_sha}, want {want_sha}")

    for rel in sorted(vendored):
        if rel not in pinned:
            errors.append(f"unlisted vendored file in {pkg_dir.name}: {rel} (missing {rel}.sha256)")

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
    count = sum(1 for p in args.pkg_dir.rglob("*.sha256") if p.is_file())
    print(f"check-mlx-stock-metal: OK ({count} per-file .sha256 sidecars verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
