#!/usr/bin/env python3
"""Verify that all Stock MLX source files modeled in `QuicksilverProofs/MlxVersion.lean`
still match their recorded SHA-256 digests and git commit pin.

Usage:
    python3 verify_mlx_pin.py --mlx-root /path/to/mlx
    # or set MLX_SRC=/path/to/mlx
"""

import argparse
import hashlib
import os
import pathlib
import re
import subprocess
import sys

DEFAULT_MLX_ROOT = pathlib.Path(os.environ.get("MLX_SRC", "../../../mlx"))
MLX_VERSION_LEAN = pathlib.Path(__file__).resolve().parent / "QuicksilverProofs" / "MlxVersion.lean"

PINNED_COMMITS = {
    "266a9bd0145351e3c5f95b8341a576ca1d61f1b9": "MLX v0.32.4-160-g266a9bd01 (MLX_VERSION 0.33.0)",
    "6f36d7e7e099bc7927a0ac62f77e32d2bfa9359b": "MLX v0.32.5-28-g6f36d7e7e (MLX_VERSION 0.33.0)",
}


_MODELED_FILES_DEF = re.compile(r"def\s+mlx_v0_33_0_modeled_files\b[^\n]*:=\s*\[")
_FILE_COUNT_THEOREM = re.compile(r"theorem\s+pin_266a9bd01_file_count\b[\s\S]*?files\.length\s*=\s*(\d+)")
_STRUCT_FIELD = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*"([^"\\\n]*)"')
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _parse_digest_struct(body: str, lean_path: pathlib.Path) -> tuple[str, str]:
    fields: dict[str, str] = {}
    pos = 0
    n = len(body)
    while pos < n and body[pos] in " \t\r\n":
        pos += 1
    while pos < n:
        m = _STRUCT_FIELD.match(body, pos)
        if not m:
            raise RuntimeError(
                f"Malformed MlxFileDigest field in {lean_path} at offset {pos}: {body[pos:pos + 40]!r}"
            )
        key, value = m.group(1), m.group(2)
        if key not in ("relPath", "sha256"):
            raise RuntimeError(f"Unknown field {key!r} in MlxFileDigest entry in {lean_path}")
        if key in fields:
            raise RuntimeError(f"Duplicate field {key!r} in MlxFileDigest entry in {lean_path}")
        fields[key] = value
        pos = m.end()
        saw_newline = False
        while pos < n and body[pos] in " \t\r":
            pos += 1
        if pos < n and body[pos] == "\n":
            saw_newline = True
            while pos < n and body[pos] in " \t\r\n":
                pos += 1
        if pos >= n:
            break
        if body[pos] == "," and not saw_newline:
            pos += 1
            while pos < n and body[pos] in " \t\r\n":
                pos += 1
            if pos >= n:
                raise RuntimeError(f"Trailing comma in MlxFileDigest entry in {lean_path}")
        elif not saw_newline:
            raise RuntimeError(
                f"Missing separator between MlxFileDigest fields in {lean_path}: {body[pos:pos + 40]!r}"
            )
    if "relPath" not in fields or "sha256" not in fields:
        raise RuntimeError(
            f"MlxFileDigest entry missing relPath or sha256 field in {lean_path}: {body.strip()!r}"
        )
    if not fields["relPath"]:
        raise RuntimeError(f"Empty relPath in MlxFileDigest entry in {lean_path}")
    if not _SHA256.match(fields["sha256"]):
        raise RuntimeError(
            f"Malformed sha256 field in MlxFileDigest entry for {fields['relPath']!r} in {lean_path}: "
            f"expected 64 lowercase hex chars, got {fields['sha256']!r}"
        )
    return fields["relPath"], fields["sha256"]


def parse_pins(lean_path: pathlib.Path) -> list[tuple[str, str]]:
    text = lean_path.read_text(encoding="utf-8")
    def_match = _MODELED_FILES_DEF.search(text)
    if not def_match:
        raise RuntimeError(f"Failed to locate mlx_v0_33_0_modeled_files list in {lean_path}")
    pos = def_match.end()
    end = text.find("]", pos)
    if end == -1:
        raise RuntimeError(f"Unterminated mlx_v0_33_0_modeled_files list in {lean_path}")
    list_body = text[pos:end]

    entries: list[tuple[str, str]] = []
    i = 0
    n = len(list_body)
    while i < n and list_body[i] in " \t\r\n":
        i += 1
    while i < n:
        if list_body[i] != "{":
            raise RuntimeError(
                f"Unexpected token in mlx_v0_33_0_modeled_files list in {lean_path} at offset {i}: "
                f"{list_body[i:i + 40]!r}"
            )
        close = list_body.find("}", i + 1)
        if close == -1:
            raise RuntimeError(f"Unterminated MlxFileDigest entry in {lean_path}")
        body = list_body[i + 1:close]
        if "{" in body:
            raise RuntimeError(f"Nested braces in MlxFileDigest entry in {lean_path}")
        entries.append(_parse_digest_struct(body, lean_path))
        i = close + 1
        while i < n and list_body[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if list_body[i] != ",":
            raise RuntimeError(
                f"Expected comma between MlxFileDigest entries in {lean_path} at offset {i}: "
                f"{list_body[i:i + 40]!r}"
            )
        i += 1
        while i < n and list_body[i] in " \t\r\n":
            i += 1
        if i >= n:
            raise RuntimeError(f"Trailing comma in mlx_v0_33_0_modeled_files list in {lean_path}")
    if not entries:
        raise RuntimeError(f"Failed to parse any MlxFileDigest entries from {lean_path}")

    seen: set[str] = set()
    for rel_path, _ in entries:
        if rel_path in seen:
            raise RuntimeError(f"Duplicate relPath {rel_path!r} in MlxFileDigest list in {lean_path}")
        seen.add(rel_path)

    count_match = _FILE_COUNT_THEOREM.search(text)
    if not count_match:
        raise RuntimeError(f"Failed to locate pin_266a9bd01_file_count theorem in {lean_path}")
    expected = int(count_match.group(1))
    if expected != len(entries):
        raise RuntimeError(
            f"Parsed {len(entries)} MlxFileDigest entries from {lean_path}, but "
            f"pin_266a9bd01_file_count expects {expected}"
        )
    return entries


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Stock MLX SHA-256 source pins for Quicksilver Lean 4 proofs.")
    parser.add_argument("--mlx-root", type=pathlib.Path, default=DEFAULT_MLX_ROOT)
    args = parser.parse_args()

    mlx_root: pathlib.Path = args.mlx_root
    if not mlx_root.is_dir():
        print(f"ERROR: MLX root not found: {mlx_root}", file=sys.stderr)
        return 2

    try:
        head = subprocess.check_output(
            ["git", "-C", str(mlx_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (subprocess.CalledProcessError, OSError) as exc:
        print(
            f"UNVERIFIED: {mlx_root} is not a git checkout (cannot verify pinned Stock MLX commit): {exc}",
            file=sys.stderr,
        )
        return 1

    if head not in PINNED_COMMITS:
        print(
            f"UNVERIFIED: git HEAD {head} is not one of the pinned commits: {list(PINNED_COMMITS.keys())}",
            file=sys.stderr,
        )
        return 1

    dirty = subprocess.check_output(
        ["git", "-C", str(mlx_root), "status", "--porcelain", "--untracked-files=all"],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()
    if dirty:
        print(
            f"UNVERIFIED: pinned Stock MLX checkout {mlx_root} has uncommitted modifications:\n{dirty}",
            file=sys.stderr,
        )
        return 1

    print(f"COMMIT OK: {head} ({PINNED_COMMITS[head]})")

    pins = parse_pins(MLX_VERSION_LEAN)
    mismatches = 0
    for rel_path, expected_sha in pins:
        full_path = mlx_root / rel_path
        if not full_path.is_file():
            print(f"MISSING:  {rel_path}")
            mismatches += 1
            continue
        actual_sha = sha256_file(full_path)
        if actual_sha != expected_sha:
            print(f"MISMATCH: {rel_path}")
            print(f"  expected: {expected_sha}")
            print(f"  actual:   {actual_sha}")
            mismatches += 1

    if mismatches == 0:
        print(f"PIN CHECK exit 0 (not a verdict): all {len(pins)} modeled Stock MLX files match their recorded SHA-256 digests.")
        return 0
    print(f"PIN CHECK FAILED: {mismatches} of {len(pins)} files diverged — re-verify Lean proofs!", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
