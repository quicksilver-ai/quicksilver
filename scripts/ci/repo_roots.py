# SPDX-License-Identifier: Apache-2.0
"""The one Python reader of `tools/zigcheck/roots.tsv`: the repository's top-level folders and their kinds (#1644).

zigcheck reads the same table at compile time (`tools/zigcheck/roots.zig`) and fails on a top-level folder it does not list.
"""

from __future__ import annotations

import os

ROOTS_TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "zigcheck", "roots.tsv")
KINDS = ("package", "source", "other")


def load(path: str = ROOTS_TSV) -> tuple[tuple[str, str], ...]:
    """(root, kind) rows in table order. It refuses what roots.zig refuses at compile time: a malformed row, a name
    that is not one top-level folder, a name listed twice, an unknown kind. A table without a package root fails too."""
    rows: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            name, kind = line.split("\t")
            if not name or "/" in name:
                raise ValueError(f"{path}: {name!r} is not one top-level folder")
            if any(name == seen for seen, _ in rows):
                raise ValueError(f"{path}: {name!r} is listed twice")
            if kind not in KINDS:
                raise ValueError(f"{path}: unknown kind {kind!r} in row {line!r}")
            rows.append((name, kind))
    if not any(kind == "package" for _, kind in rows):
        raise ValueError(f"{path}: no package root")
    return tuple(rows)


def package_roots(path: str = ROOTS_TSV) -> tuple[str, ...]:
    return tuple(name for name, kind in load(path) if kind == "package")


def all_roots(path: str = ROOTS_TSV) -> tuple[str, ...]:
    return tuple(name for name, _ in load(path))
