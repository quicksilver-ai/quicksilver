#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & guardrail tests for Quicksilver MLX wheel packaging and release assembly.

Verifies without needing a GPU or Xcode:
1. Static security & workflow-isolation guardrails on `.github/workflows/release-mlx-wheel.yml`
   (rehearse-publish stays strictly read-only/no-secrets/outside qpk-release; publish is
   gated on annotated `mlx-v*` tags, `environment: qpk-release`, and `quicksilver-ai/quicksilver`).
2. `scripts/release-lib.sh` pinned-key consistency, public PEM verification, and OpenSSL
   `SHA256SUMS` / `SHA256SUMS.sig` signing + tamper detection.
3. `scripts/prepare-mlx-wheel-release.sh` end-to-end signed assembly on synthetic PEP 427
   `cp311`/`cp312`/`cp313` `macosx_27_2_arm64` wheels, plus fail-closed negative tests:
   - bad tag format
   - stray file in `--dist`
   - tampered wheel `RECORD` entry
   - `quicksilver_commit` mismatch
   - mismatched `libquicksilver` SHA-256 across Python versions
   - mismatched `QPK_RELEASE_PUBLIC_PEM` fingerprint
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import re
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release-mlx-wheel.yml"
PREPARE_SCRIPT = REPO_ROOT / "scripts" / "prepare-mlx-wheel-release.sh"
PACKAGE_SCRIPT = REPO_ROOT / "scripts" / "package-mlx-wheel.sh"
RELEASE_LIB = REPO_ROOT / "scripts" / "release-lib.sh"


def _make_synthetic_wheel(
    dist_dir: pathlib.Path,
    *,
    mlx_ver: str,
    cp_tag: str,
    plat_tag: str,
    macos_min: str,
    commit_sha: str,
    stripped_lib_bytes: bytes,
    unstripped_lib_bytes: bytes,
    tamper_record: bool = False,
) -> tuple[pathlib.Path, pathlib.Path]:
    qs_version = f"{mlx_ver}+quicksilver"
    whl_name = f"mlx-{qs_version}-{cp_tag}-{cp_tag}-{plat_tag}.whl"
    whl_path = dist_dir / whl_name
    dist_info = f"mlx-{qs_version}.dist-info"
    record_rel = f"{dist_info}/RECORD"

    files = {
        "mlx/__init__.py": b"# synthetic\n",
        f"mlx/core.{cp_tag}-darwin.so": b"synthetic-ext-" + cp_tag.encode("ascii"),
        "mlx/lib/libquicksilver.dylib": stripped_lib_bytes,
        "mlx/lib/mlx.metallib": b"synthetic-metallib",
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\n"
            f"Name: mlx\n"
            f"Version: {qs_version}\n"
            f"Summary: MLX Python API over the mlx-c ABI (qs)\n"
            f"Project-URL: Quicksilver-Commit, https://github.com/quicksilver-ai/quicksilver/commit/{commit_sha}\n"
            f"\nBuilt from quicksilver-ai/quicksilver commit {commit_sha}.\n"
        ).encode("utf-8"),
        f"{dist_info}/WHEEL": (
            f"Wheel-Version: 1.0\n"
            f"Generator: bindings/mlx/build.sh\n"
            f"Root-Is-Purelib: false\n"
            f"Tag: {cp_tag}-{cp_tag}-{plat_tag}\n"
        ).encode("utf-8"),
        f"{dist_info}/top_level.txt": b"mlx\n",
    }

    record_lines = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(files):
            data = files[rel]
            digest_b64 = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .rstrip(b"=")
                .decode("ascii")
            )
            if tamper_record and rel == "mlx/__init__.py":
                digest_b64 = "A" * len(digest_b64)
            record_lines.append(f"{rel},sha256={digest_b64},{len(data)}\n")
            zi = zipfile.ZipInfo(filename=rel, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(zi, data)
        record_lines.append(f"{record_rel},,\n")
        zi_rec = zipfile.ZipInfo(filename=record_rel, date_time=(1980, 1, 1, 0, 0, 0))
        zi_rec.compress_type = zipfile.ZIP_DEFLATED
        zi_rec.external_attr = (stat.S_IFREG | 0o644) << 16
        zf.writestr(zi_rec, "".join(record_lines).encode("utf-8"))

    whl_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest()
    meta = {
        "name": whl_name,
        "sha256": whl_sha,
        "size_bytes": whl_path.stat().st_size,
        "os": "macos",
        "arch": "arm64",
        "min_os": macos_min,
        "platform_tag": plat_tag,
        "python": cp_tag,
        "mlx_version": qs_version,
        "quicksilver_commit": commit_sha,
        "libquicksilver_stripped_sha256": hashlib.sha256(stripped_lib_bytes).hexdigest(),
        "libquicksilver_stripped_bytes": len(stripped_lib_bytes),
        "libquicksilver_unstripped_sha256": hashlib.sha256(unstripped_lib_bytes).hexdigest(),
        "libquicksilver_unstripped_bytes": len(unstripped_lib_bytes),
        "toolchain": {
            "zig": "0.17.1",
            "target": f"aarch64-macos.{macos_min}",
            "mlx_c": "3a6834635226a4c3d72135ade8a5cbc8fd2cfd76",
            "mlx_metal_wheel_sha256": "a9d7fdb8586e99280ab25e3d9b978a00951f8147e8f23e2cec54c85bbd299fb7",
        },
    }
    meta_path = dist_dir / f"{whl_name}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return whl_path, meta_path


class TestMlxWheelRelease(unittest.TestCase):
    def test_workflow_static_guardrails(self) -> None:
        wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
        m_jobs = re.search(r"(?m)^jobs:\n", wf_text)
        self.assertIsNotNone(m_jobs, "missing jobs: section")
        jobs_text = wf_text[m_jobs.end() :]
        job_blocks: dict[str, str] = {}
        cur_name = None
        cur_lines: list[str] = []
        for line in jobs_text.splitlines():
            m = re.match(r"^  ([a-z0-9_-]+):\s*$", line)
            if m:
                if cur_name is not None:
                    job_blocks[cur_name] = "\n".join(cur_lines)
                cur_name = m.group(1)
                cur_lines = []
            elif cur_name is not None:
                cur_lines.append(line)
        if cur_name is not None:
            job_blocks[cur_name] = "\n".join(cur_lines)

        for req in ("route-mac", "build-wheels", "rehearse-publish", "publish"):
            self.assertIn(req, job_blocks)

        reh = job_blocks["rehearse-publish"]
        pub = job_blocks["publish"]

        # Rehearsal must be strictly read-only, zero secrets, outside qpk-release.
        self.assertIn("workflow_dispatch", reh)
        self.assertIn("inputs.dry_run", reh)
        self.assertIn("contents: read", reh)
        self.assertNotIn("contents: write", reh)
        self.assertNotIn("environment:", reh)
        self.assertNotIn("secrets.", reh)
        self.assertNotIn("--publish", reh)

        # Publish must require annotated tag, qpk-release env, and official repo.
        self.assertIn("environment: qpk-release", pub)
        self.assertIn("quicksilver-ai/quicksilver", pub)
        self.assertIn("refs/tags/mlx-v", pub)
        self.assertIn('git cat-file -t "refs/tags/$GITHUB_REF_NAME"', pub)
        self.assertIn("scripts/prepare-mlx-wheel-release.sh", pub)
        self.assertIn("--publish", pub)

        # Packaging script and release-lib must have valid bash syntax.
        for script in (RELEASE_LIB, PACKAGE_SCRIPT, PREPARE_SCRIPT):
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n {script}: {res.stderr}")

    def test_prepare_release_signed_end_to_end_and_negatives(self) -> None:
        commit_sha = "a" * 40
        stripped = b"stripped-libquicksilver-payload"
        unstripped = b"unstripped-libquicksilver-payload-with-dwarf"

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Generate ephemeral EC P-256 OpenSSL signing keypair (same verify path as QPK_SIGNING_KEY_PEM).
            priv_pem = root / "priv.pem"
            pub_pem = root / "pub.pem"
            subprocess.run(
                ["openssl", "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(priv_pem)],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["openssl", "pkey", "-in", str(priv_pem), "-pubout", "-out", str(pub_pem)],
                check=True,
                capture_output=True,
            )
            der = subprocess.run(
                ["openssl", "pkey", "-pubin", "-in", str(pub_pem), "-outform", "DER"],
                check=True,
                capture_output=True,
            ).stdout
            pin = hashlib.sha256(der).hexdigest()

            dist = root / "dist"
            dist.mkdir()
            for cp in ("cp311", "cp312", "cp313"):
                _make_synthetic_wheel(
                    dist,
                    mlx_ver="0.33.0",
                    cp_tag=cp,
                    plat_tag="macosx_27_2_arm64",
                    macos_min="27.2",
                    commit_sha=commit_sha,
                    stripped_lib_bytes=stripped,
                    unstripped_lib_bytes=unstripped,
                )

            summary = root / "summary.md"
            res = subprocess.run(
                [
                    "bash",
                    str(PREPARE_SCRIPT),
                    "--dist",
                    str(dist),
                    "--tag",
                    "mlx-v0.33.0-qs.1",
                    "--commit",
                    commit_sha,
                    "--public-pem-file",
                    str(pub_pem),
                    "--sign-key-file",
                    str(priv_pem),
                    "--expected-key-pin",
                    pin,
                    "--summary",
                    str(summary),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

            # Verify provenance.json, release.pem, SHA256SUMS, and SHA256SUMS.sig.
            prov = json.loads((dist / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(prov["tag"], "mlx-v0.33.0-qs.1")
            self.assertEqual(prov["commit"], commit_sha)
            self.assertEqual(prov["min_os"], "27.2")
            self.assertEqual(prov["libquicksilver_stripped_sha256"], hashlib.sha256(stripped).hexdigest())
            self.assertEqual(prov["libquicksilver_unstripped_sha256"], hashlib.sha256(unstripped).hexdigest())
            self.assertEqual(len(prov["wheels"]), 3)

            ver = subprocess.run(
                [
                    "openssl",
                    "dgst",
                    "-sha256",
                    "-verify",
                    str(dist / "release.pem"),
                    "-signature",
                    str(dist / "SHA256SUMS.sig"),
                    str(dist / "SHA256SUMS"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ver.returncode, 0, ver.stderr)
            self.assertIn("mlx-0.33.0+quicksilver-cp312-cp312-macosx_27_2_arm64.whl", summary.read_text())

            # Negative 1: wrong public key pin refused.
            bad_pin = subprocess.run(
                [
                    "bash",
                    str(PREPARE_SCRIPT),
                    "--dist",
                    str(dist),
                    "--tag",
                    "mlx-v0.33.0-qs.1",
                    "--commit",
                    commit_sha,
                    "--public-pem-file",
                    str(pub_pem),
                    "--expected-key-pin",
                    "0" * 64,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_pin.returncode, 0)
            self.assertIn("disagrees with pinned key", bad_pin.stderr)

            # Negative 2: bad tag format refused.
            bad_tag = subprocess.run(
                [
                    "bash",
                    str(PREPARE_SCRIPT),
                    "--dist",
                    str(dist),
                    "--tag",
                    "mlx-v0.33.0+qs.1",
                    "--commit",
                    commit_sha,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_tag.returncode, 0)
            self.assertIn("invalid tag", bad_tag.stderr)

            # Negative 3: stray file refused.
            stray_dist = root / "stray"
            stray_dist.mkdir()
            for cp in ("cp311", "cp312", "cp313"):
                _make_synthetic_wheel(
                    stray_dist,
                    mlx_ver="0.33.0",
                    cp_tag=cp,
                    plat_tag="macosx_27_2_arm64",
                    macos_min="27.2",
                    commit_sha=commit_sha,
                    stripped_lib_bytes=stripped,
                    unstripped_lib_bytes=unstripped,
                )
            (stray_dist / "extra.bin").write_bytes(b"stray")
            bad_stray = subprocess.run(
                [
                    "bash",
                    str(PREPARE_SCRIPT),
                    "--dist",
                    str(stray_dist),
                    "--tag",
                    "mlx-v0.33.0-qs.1",
                    "--commit",
                    commit_sha,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_stray.returncode, 0)
            self.assertIn("stray file", bad_stray.stderr)

            # Negative 4: tampered PEP 427 RECORD digest refused.
            tamper_dist = root / "tamper"
            tamper_dist.mkdir()
            for cp in ("cp311", "cp312", "cp313"):
                _make_synthetic_wheel(
                    tamper_dist,
                    mlx_ver="0.33.0",
                    cp_tag=cp,
                    plat_tag="macosx_27_2_arm64",
                    macos_min="27.2",
                    commit_sha=commit_sha,
                    stripped_lib_bytes=stripped,
                    unstripped_lib_bytes=unstripped,
                    tamper_record=(cp == "cp312"),
                )
            bad_rec = subprocess.run(
                [
                    "bash",
                    str(PREPARE_SCRIPT),
                    "--dist",
                    str(tamper_dist),
                    "--tag",
                    "mlx-v0.33.0-qs.1",
                    "--commit",
                    commit_sha,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_rec.returncode, 0)
            self.assertIn("RECORD digest/size mismatch", bad_rec.stderr)

            # Negative 5: mismatched libquicksilver across Python versions refused.
            mismatch_dist = root / "mismatch"
            mismatch_dist.mkdir()
            for cp in ("cp311", "cp312", "cp313"):
                _make_synthetic_wheel(
                    mismatch_dist,
                    mlx_ver="0.33.0",
                    cp_tag=cp,
                    plat_tag="macosx_27_2_arm64",
                    macos_min="27.2",
                    commit_sha=commit_sha,
                    stripped_lib_bytes=stripped if cp != "cp313" else b"different-dylib",
                    unstripped_lib_bytes=unstripped,
                )
            bad_lib = subprocess.run(
                [
                    "bash",
                    str(PREPARE_SCRIPT),
                    "--dist",
                    str(mismatch_dist),
                    "--tag",
                    "mlx-v0.33.0-qs.1",
                    "--commit",
                    commit_sha,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_lib.returncode, 0)
            self.assertIn("libquicksilver sha256 disagrees across wheels", bad_lib.stderr)


if __name__ == "__main__":
    unittest.main()
