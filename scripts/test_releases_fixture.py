#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""Shared >100-entry GitHub Releases pagination fixture (#1549, #1550).

Single fixture owner consumed by both:
- `scripts/test-qpk-installer.sh` (script owner: `install-qpk.sh` `select_latest_qpk_version` / Link pagination)
- `scripts/test-qpk-publish-release.py` (Zig owner: `release_fetch.zig` `fetchPublicReleasesAlloc`)

Generates 125 release entries across 2 pages (100 entries on page 1, 25 on page 2):
- Page 1 contains 98 unrelated package releases, 1 draft `qpk-v99.0.0`, and 1 prerelease `qpk-v98.0.0-rc.1`
  (plus a draft and prerelease for the target package).
- Page 2 contains the target public releases (`qpk-v<qpk_ver>` and optionally `<pkg>-v<pkg_ver>`),
  so any implementation that stops after page 1 or fails to filter drafts/prereleases fails.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


def build_paginated_releases(
    *,
    qpk_version: str = "0.6.0",
    extra_page2_releases: list[dict] | None = None,
) -> list[dict]:
    entries: list[dict] = []
    # Page 1: 100 entries total — drafts, prereleases, and sibling-package noise.
    entries.append({
        "tag_name": "qpk-v99.0.0",
        "draft": True,
        "prerelease": False,
        "assets": [],
    })
    entries.append({
        "tag_name": "qpk-v98.0.0-rc.1",
        "draft": False,
        "prerelease": True,
        "assets": [],
    })
    for i in range(98):
        entries.append({
            "tag_name": f"otherpkg-v0.1.{i}",
            "draft": False,
            "prerelease": False,
            "assets": [],
        })
    assert len(entries) == 100
    # Page 2: real public releases past entry 100.
    entries.append({
        "tag_name": f"qpk-v{qpk_version}",
        "draft": False,
        "prerelease": False,
        "assets": [],
    })
    if extra_page2_releases:
        entries.extend(extra_page2_releases)
    for i in range(24):
        entries.append({
            "tag_name": f"archivepkg-v0.1.{i}",
            "draft": False,
            "prerelease": False,
            "assets": [],
        })
    return entries


def write_pages(out_dir: Path, qpk_version: str = "0.6.0", per_page: int = 100) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = build_paginated_releases(qpk_version=qpk_version)
    written: list[Path] = []
    for idx in range(0, len(entries), per_page):
        page_num = idx // per_page + 1
        p = out_dir / f"page-{page_num}.json"
        p.write_text(json.dumps(entries[idx : idx + per_page]), encoding="utf-8")
        written.append(p)
    return written


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: test_releases_fixture.py <out-dir> [qpk-version]")
    ver = sys.argv[2] if len(sys.argv) >= 3 else "0.6.0"
    write_pages(Path(sys.argv[1]), qpk_version=ver)
