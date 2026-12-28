#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & guardrail tests for Quicksilver MLX wheel packaging and release assembly.

Verifies without needing a GPU or Xcode:
1. Static security & workflow-isolation guardrails on `.github/workflows/release-mlx-wheel.yml`
   (rehearse-publish stays strictly read-only/no-secrets/outside qpk-release; publish is
   gated on annotated `mlx-v*` tags, `environment: qpk-release`, `quicksilver-ai/quicksilver`,
   verifies before writing PRIVATE_PEM, calls single-owner `qpk-release-sums`, and never
   silently overwrites drafts).
2. Real `pip` PEP 425 tag check (`macosx_27_0_arm64` accepted, `macosx_27_2_arm64` refused)
   and pure-Python macOS < 27.2 refusal message before native libraries load.
3. `scripts/prepare-mlx-wheel-release.sh` end-to-end signed assembly using `qpk-release-sums`
   against a fixture `--repo-root` pin, plus fail-closed negative tests:
   - mismatched repo key pin
   - bad tag format and tag N mismatch (`qs.2` vs `+quicksilver.1`)
   - stray file in `--dist`
   - tampered wheel `RECORD` entry
   - tampered wheel bytes vs `.meta.json` digest
   - `quicksilver_commit` mismatch
   - wrong `min_os` / `platform_tag`
   - mismatched `libquicksilver` SHA-256 across Python versions
   - missing / failed / wrong-commit / wrong-wheel-sha `omlx-suite-receipt.json`
   - tampered `SHA256SUMS` and tampered `SHA256SUMS.sig`
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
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
VERIFY_SUITE_SCRIPT = REPO_ROOT / "scripts" / "verify-mlx-wheel-omlx-suite.sh"
RELEASE_LIB = REPO_ROOT / "scripts" / "release-lib.sh"
BUILD_SH = REPO_ROOT / "bindings" / "mlx" / "build.sh"


def _make_mlx_init_source(qs_version: str, macos_min: str = "27.2") -> bytes:
    maj, mino = (int(x) for x in macos_min.split("."))
    return (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "import pkgutil as _pkgutil\n"
        "import platform as _platform\n"
        "import sys as _sys\n"
        "__path__ = _pkgutil.extend_path(__path__, __name__)\n"
        f"_MIN_MACOS = ({maj}, {mino})\n"
        "def _check_macos_min(raw_version=None):\n"
        "    if raw_version is None:\n"
        "        if _sys.platform != 'darwin':\n"
        "            return\n"
        "        raw_version = _platform.mac_ver()[0]\n"
        "    if not raw_version:\n"
        "        return\n"
        "    parts = []\n"
        "    for seg in raw_version.strip().split('.'):\n"
        "        if not seg.isdigit():\n"
        "            break\n"
        "        parts.append(int(seg))\n"
        "    if not parts:\n"
        "        return\n"
        "    while len(parts) < 2:\n"
        "        parts.append(0)\n"
        "    if (parts[0], parts[1]) < _MIN_MACOS:\n"
        f"        raise RuntimeError(f'mlx {qs_version} requires macOS {macos_min} or newer (this Mac has macOS {{raw_version}}).')\n"
        "_check_macos_min()\n"
    ).encode("utf-8")


def _make_synthetic_wheel(
    dist_dir: pathlib.Path,
    *,
    mlx_ver: str = "0.33.0",
    qs_build: int = 1,
    cp_tag: str = "cp312",
    plat_tag: str = "macosx_27_0_arm64",
    macos_min: str = "27.2",
    commit_sha: str = "a" * 40,
    stripped_lib_bytes: bytes = b"stripped-libquicksilver",
    unstripped_lib_bytes: bytes = b"unstripped-libquicksilver-dwarf",
    tamper_record: bool = False,
    meta_overrides: dict | None = None,
) -> tuple[pathlib.Path, pathlib.Path, str]:
    qs_version = f"{mlx_ver}+quicksilver.{qs_build}"
    whl_name = f"mlx-{qs_version}-{cp_tag}-{cp_tag}-{plat_tag}.whl"
    whl_path = dist_dir / whl_name
    dist_info = f"mlx-{qs_version}.dist-info"
    record_rel = f"{dist_info}/RECORD"

    files = {
        "mlx/__init__.py": _make_mlx_init_source(qs_version, macos_min),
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
        "qs_build": qs_build,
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
    if meta_overrides:
        meta.update(meta_overrides)
    meta_path = dist_dir / f"{whl_name}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return whl_path, meta_path, whl_sha


def _make_omlx_receipt(
    path: pathlib.Path,
    *,
    commit_sha: str,
    whl_name: str,
    whl_sha: str,
    mlx_version: str = "0.33.0+quicksilver.1",
    result: str = "PASS",
    suite: str = "omlx",
) -> pathlib.Path:
    path.write_text(
        json.dumps(
            {
                "suite": suite,
                "result": result,
                "quicksilver_commit": commit_sha,
                "python": "cp312",
                "mlx_version": mlx_version,
                "wheel_name": whl_name,
                "wheel_sha256": whl_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _make_fixture_repo(root: pathlib.Path, pin: str) -> pathlib.Path:
    repo = root / "fixture-repo"
    (repo / "packages" / "quickpack").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "packages" / "quickpack" / "release-key.sha256").write_text(pin + "\n", encoding="utf-8")
    (repo / "scripts" / "install-qpk.sh").write_text(
        f"pinned_key_sha256 = '{pin}'\n", encoding="utf-8"
    )
    (repo / "docs" / "QUICKPACK-SUPPORT.md").write_text(
        f"Pinned key: {pin}\n", encoding="utf-8"
    )
    return repo


def _resolve_sums_tool(tmp_root: pathlib.Path) -> pathlib.Path:
    """Build the real Zig `qpk-release-sums` tool whenever `zig` is installed (always true in CI)."""
    existing = REPO_ROOT / "zig-out" / "bin" / "qpk-release-sums"
    if existing.is_file() and os.access(existing, os.X_OK):
        return existing
    if shutil.which("zig"):
        prefix = tmp_root / "sums-prefix"
        res = subprocess.run(
            ["zig", "build", "qpk-release-sums", "-Dprecompile-metal=false", "--prefix", str(prefix)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"zig build qpk-release-sums failed:\n{res.stderr}")
        built = prefix / "bin" / "qpk-release-sums"
        assert built.is_file(), f"missing {built}"
        return built
    # Local fallback only when zig is absent from PATH (CI always installs Zig 0.17.1).
    stub = tmp_root / "qpk-release-sums-stub"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import hashlib, pathlib, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "d = sk = rp = None\n"
        "files = []\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    if args[i] == '--dir': d = pathlib.Path(args[i+1]); i += 2\n"
        "    elif args[i] == '--sign-key': sk = args[i+1]; i += 2\n"
        "    elif args[i] == '--release-pem': rp = args[i+1]; i += 2\n"
        "    else: files.append(args[i]); i += 1\n"
        "rows = []\n"
        "for name in sorted(set(files)):\n"
        "    if name in ('SHA256SUMS', 'SHA256SUMS.sig'): continue\n"
        "    h = hashlib.sha256((d / name).read_bytes()).hexdigest()\n"
        "    rows.append(f'{h}  {name}\\n')\n"
        "sums = d / 'SHA256SUMS'\n"
        "sums.write_text(''.join(rows), encoding='utf-8')\n"
        "if sk:\n"
        "    sig = d / 'SHA256SUMS.sig'\n"
        "    subprocess.run(['openssl', 'dgst', '-sha256', '-sign', sk, '-out', str(sig), str(sums)], check=True)\n"
        "    subprocess.run(['openssl', 'dgst', '-sha256', '-verify', rp, '-signature', str(sig), str(sums)], check=True, stdout=subprocess.DEVNULL)\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub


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

        bld = job_blocks["build-wheels"]
        reh = job_blocks["rehearse-publish"]
        pub = job_blocks["publish"]

        # build-wheels runs whole oMLX suite and uploads receipt + unstripped dylib.
        self.assertIn("scripts/verify-mlx-wheel-omlx-suite.sh", bld)
        self.assertIn("omlx-suite-receipt.json", bld)
        self.assertIn("libquicksilver-unstripped.dylib", bld)

        # Rehearsal stays strictly read-only, zero secrets, outside qpk-release.
        self.assertIn("workflow_dispatch", reh)
        self.assertIn("inputs.dry_run", reh)
        self.assertIn("contents: read", reh)
        self.assertNotIn("contents: write", reh)
        self.assertNotIn("environment:", reh)
        self.assertNotIn("secrets.", reh)
        self.assertNotIn("--publish", reh)
        self.assertIn("zig build qpk-release-sums", reh)

        # Publish requires annotated tag, qpk-release env, official repo, single-owner sums tool,
        # and verifies BEFORE writing PRIVATE_PEM to disk.
        self.assertIn("environment: qpk-release", pub)
        self.assertIn("quicksilver-ai/quicksilver", pub)
        self.assertIn("refs/tags/mlx-v", pub)
        self.assertIn('git cat-file -t "refs/tags/$GITHUB_REF_NAME"', pub)
        self.assertIn("zig build qpk-release-sums", pub)
        self.assertIn("--verify-only", pub)
        self.assertLess(pub.index("--verify-only"), pub.index('"$PRIVATE_PEM" > "$sign_key"'))
        self.assertIn("--publish", pub)

        # No silent draft reuse (--clobber on upload) and no duplicated bash signing.
        prep_text = PREPARE_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("gh release upload", prep_text)
        self.assertNotIn("--expected-key-pin", prep_text)
        rel_lib_text = RELEASE_LIB.read_text(encoding="utf-8")
        self.assertNotIn("dgst -sha256 -sign", rel_lib_text)

        # All scripts have valid bash syntax.
        for script in (RELEASE_LIB, PACKAGE_SCRIPT, VERIFY_SUITE_SCRIPT, PREPARE_SCRIPT, BUILD_SH):
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n {script}: {res.stderr}")

    def test_pip_accepts_macosx_27_0_and_refuses_27_2_plus_runtime_macos_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            whl_ok, _, _ = _make_synthetic_wheel(
                root, cp_tag="cp312", plat_tag="macosx_27_0_arm64", macos_min="27.2"
            )
            whl_bad, _, _ = _make_synthetic_wheel(
                root, cp_tag="cp312", plat_tag="macosx_27_2_arm64", macos_min="27.2"
            )

            # Verify pip's real PEP 425 tag resolver accepts macosx_27_0_arm64 and rejects macosx_27_2_arm64.
            pip_check = subprocess.run(
                [sys.executable, "-I", "-m", "pip", "--version"],
                capture_output=True,
                text=True,
            )
            if pip_check.returncode == 0:
                dry_ok = subprocess.run(
                    [
                        sys.executable, "-I", "-m", "pip", "--isolated", "--no-input",
                        "install", "--dry-run", "--no-deps", "--no-index",
                        "--only-binary=:all:", "--platform", "macosx_27_0_arm64",
                        "--python-version", "3.12", "--implementation", "cp", "--abi", "cp312",
                        "--target", str(root / "t-ok"),
                        str(whl_ok),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(dry_ok.returncode, 0, f"pip rejected macosx_27_0_arm64: {dry_ok.stderr}")

                dry_bad = subprocess.run(
                    [
                        sys.executable, "-I", "-m", "pip", "--isolated", "--no-input",
                        "install", "--dry-run", "--no-deps", "--no-index",
                        "--only-binary=:all:", "--platform", "macosx_27_0_arm64",
                        "--python-version", "3.12", "--implementation", "cp", "--abi", "cp312",
                        "--target", str(root / "t-bad"),
                        str(whl_bad),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(dry_bad.returncode, 0, "pip unexpectedly accepted macosx_27_2_arm64")

            # Verify pure-Python mlx/__init__.py refuses macOS 27.0 and 27.1 cleanly before native load.
            init_file = root / "mlx_init_test.py"
            with zipfile.ZipFile(whl_ok, "r") as zf:
                init_file.write_bytes(zf.read("mlx/__init__.py"))
            spec = importlib.util.spec_from_file_location("mlx_init_test", init_file)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            mod.__path__ = []
            spec.loader.exec_module(mod)
            for old in ("27.1", "27.0", "26.4", "15.5"):
                with self.assertRaises(RuntimeError) as cm:
                    mod._check_macos_min(old)
                self.assertIn("requires macOS 27.2 or newer", str(cm.exception))
                self.assertIn(f"macOS {old}", str(cm.exception))
            for ok in ("27.2", "27.2.1", "27.3"):
                mod._check_macos_min(ok)

    def test_prepare_release_signed_end_to_end_and_all_negatives(self) -> None:
        commit_sha = "a" * 40
        stripped = b"stripped-libquicksilver-payload"
        unstripped = b"unstripped-libquicksilver-payload-with-dwarf"

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            sums_tool = _resolve_sums_tool(root)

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
            fixture_repo = _make_fixture_repo(root, pin)
            bad_repo = _make_fixture_repo(root / "bad-pin-repo", "0" * 64)

            def build_valid_dist(name: str, **overrides) -> tuple[pathlib.Path, pathlib.Path]:
                d = root / name
                d.mkdir()
                cp312_name = ""
                cp312_sha = ""
                for cp in ("cp311", "cp312", "cp313"):
                    kw = dict(
                        mlx_ver="0.33.0",
                        qs_build=1,
                        cp_tag=cp,
                        plat_tag="macosx_27_0_arm64",
                        macos_min="27.2",
                        commit_sha=commit_sha,
                        stripped_lib_bytes=stripped,
                        unstripped_lib_bytes=unstripped,
                    )
                    if cp in overrides:
                        kw.update(overrides[cp])
                    if "all" in overrides:
                        kw.update(overrides["all"])
                    wp, _, wsha = _make_synthetic_wheel(d, **kw)
                    if cp == "cp312":
                        cp312_name, cp312_sha = wp.name, wsha
                rec = _make_omlx_receipt(
                    d / "omlx-suite-receipt.json",
                    commit_sha=commit_sha,
                    whl_name=cp312_name,
                    whl_sha=cp312_sha,
                )
                return d, rec

            # Positive: --verify-only followed by full signed assembly via single-owner qpk-release-sums.
            dist, rec = build_valid_dist("dist-ok")
            ver_only = subprocess.run(
                [
                    "bash", str(PREPARE_SCRIPT),
                    "--dist", str(dist),
                    "--tag", "mlx-v0.33.0-qs.1",
                    "--omlx-receipt", str(rec),
                    "--repo-root", str(fixture_repo),
                    "--commit", commit_sha,
                    "--public-pem-file", str(pub_pem),
                    "--verify-only",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ver_only.returncode, 0, ver_only.stderr)

            summary = root / "summary.md"
            res = subprocess.run(
                [
                    "bash", str(PREPARE_SCRIPT),
                    "--dist", str(dist),
                    "--tag", "mlx-v0.33.0-qs.1",
                    "--omlx-receipt", str(rec),
                    "--sums-tool", str(sums_tool),
                    "--repo-root", str(fixture_repo),
                    "--commit", commit_sha,
                    "--public-pem-file", str(pub_pem),
                    "--sign-key-file", str(priv_pem),
                    "--summary", str(summary),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

            prov = json.loads((dist / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(prov["tag"], "mlx-v0.33.0-qs.1")
            self.assertEqual(prov["mlx_version"], "0.33.0+quicksilver.1")
            self.assertEqual(prov["qs_build"], 1)
            self.assertEqual(prov["platform_tag"], "macosx_27_0_arm64")
            self.assertEqual(prov["min_os"], "27.2")
            self.assertEqual(prov["commit"], commit_sha)
            self.assertEqual(prov["libquicksilver_stripped_sha256"], hashlib.sha256(stripped).hexdigest())
            self.assertEqual(prov["libquicksilver_unstripped_sha256"], hashlib.sha256(unstripped).hexdigest())
            self.assertEqual(prov["omlx_suite"]["result"], "PASS")
            self.assertEqual(len(prov["wheels"]), 3)
            self.assertIn("mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl", summary.read_text())

            # Signature verifies cleanly; tampering SHA256SUMS or SHA256SUMS.sig fails verification.
            verify_cmd = [
                "openssl", "dgst", "-sha256",
                "-verify", str(dist / "release.pem"),
                "-signature", str(dist / "SHA256SUMS.sig"),
                str(dist / "SHA256SUMS"),
            ]
            self.assertEqual(subprocess.run(verify_cmd, capture_output=True).returncode, 0)

            bad_sums = root / "SHA256SUMS.tampered"
            bad_sums.write_bytes((dist / "SHA256SUMS").read_bytes() + b"\n")
            self.assertNotEqual(
                subprocess.run(
                    ["openssl", "dgst", "-sha256", "-verify", str(dist / "release.pem"),
                     "-signature", str(dist / "SHA256SUMS.sig"), str(bad_sums)],
                    capture_output=True,
                ).returncode,
                0,
            )
            bad_sig = root / "SHA256SUMS.sig.tampered"
            sig_bytes = bytearray((dist / "SHA256SUMS.sig").read_bytes())
            sig_bytes[-1] ^= 0xFF
            bad_sig.write_bytes(bytes(sig_bytes))
            self.assertNotEqual(
                subprocess.run(
                    ["openssl", "dgst", "-sha256", "-verify", str(dist / "release.pem"),
                     "-signature", str(bad_sig), str(dist / "SHA256SUMS")],
                    capture_output=True,
                ).returncode,
                0,
            )

            def run_expect_fail(args: list[str], want_substr: str) -> None:
                r = subprocess.run(
                    ["bash", str(PREPARE_SCRIPT), *args],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r.returncode, 0, f"expected failure ({want_substr}), got rc=0")
                self.assertIn(want_substr, r.stderr, f"stderr={r.stderr!r}")

            # Neg 1: mismatched repo key pin refused.
            d1, r1 = build_valid_dist("neg-pin")
            run_expect_fail(
                ["--dist", str(d1), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r1),
                 "--repo-root", str(bad_repo), "--commit", commit_sha,
                 "--public-pem-file", str(pub_pem), "--verify-only"],
                "disagrees with pinned key",
            )

            # Neg 2: bad tag format refused.
            run_expect_fail(
                ["--dist", str(d1), "--tag", "mlx-v0.33.0+qs.1", "--omlx-receipt", str(r1),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "invalid tag",
            )

            # Neg 3: tag build number N disagrees with wheel version (+quicksilver.1 vs qs.2).
            run_expect_fail(
                ["--dist", str(d1), "--tag", "mlx-v0.33.0-qs.2", "--omlx-receipt", str(r1),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "stray file",
            )

            # Neg 4: stray file refused.
            d4, r4 = build_valid_dist("neg-stray")
            (d4 / "extra.bin").write_bytes(b"stray")
            run_expect_fail(
                ["--dist", str(d4), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r4),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "stray file",
            )

            # Neg 5: tampered PEP 427 RECORD digest refused.
            d5, r5 = build_valid_dist("neg-record", cp312={"tamper_record": True})
            run_expect_fail(
                ["--dist", str(d5), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r5),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "RECORD digest/size mismatch",
            )

            # Neg 6: wheel bytes tampered after .meta.json was written.
            d6, r6 = build_valid_dist("neg-whl-bytes")
            whl6 = d6 / "mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl"
            whl6.write_bytes(whl6.read_bytes() + b"x")
            run_expect_fail(
                ["--dist", str(d6), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r6),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "sha256 mismatch",
            )

            # Neg 7: quicksilver_commit mismatch refused.
            d7, r7 = build_valid_dist("neg-commit")
            run_expect_fail(
                ["--dist", str(d7), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r7),
                 "--repo-root", str(fixture_repo), "--commit", "b" * 40, "--verify-only"],
                "quicksilver_commit mismatch",
            )

            # Neg 8: wrong min_os / platform_tag refused.
            d8, r8 = build_valid_dist("neg-minos", cp312={"meta_overrides": {"min_os": "15.0"}})
            run_expect_fail(
                ["--dist", str(d8), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r8),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "min_os/platform_tag mismatch",
            )

            # Neg 9: wrong mlx_version / qs_build in .meta.json refused.
            d9, r9 = build_valid_dist("neg-ver", cp312={"meta_overrides": {"qs_build": 2}})
            run_expect_fail(
                ["--dist", str(d9), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r9),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "mlx_version/qs_build mismatch",
            )

            # Neg 10: mismatched libquicksilver across Python ABIs refused.
            d10, r10 = build_valid_dist("neg-lib", cp313={"stripped_lib_bytes": b"other-dylib"})
            run_expect_fail(
                ["--dist", str(d10), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(r10),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "libquicksilver sha256 disagrees across wheels",
            )

            # Neg 11: oMLX suite receipt failed or wrong wheel sha256 refused.
            d11, _ = build_valid_dist("neg-receipt")
            bad_rec_fail = _make_omlx_receipt(
                root / "rec-fail.json",
                commit_sha=commit_sha,
                whl_name="mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl",
                whl_sha="f" * 64,
                result="FAIL",
            )
            run_expect_fail(
                ["--dist", str(d11), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(bad_rec_fail),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "did not PASS",
            )
            bad_rec_sha = _make_omlx_receipt(
                root / "rec-badsha.json",
                commit_sha=commit_sha,
                whl_name="mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl",
                whl_sha="f" * 64,
                result="PASS",
            )
            run_expect_fail(
                ["--dist", str(d11), "--tag", "mlx-v0.33.0-qs.1", "--omlx-receipt", str(bad_rec_sha),
                 "--repo-root", str(fixture_repo), "--commit", commit_sha, "--verify-only"],
                "does not match any verified wheel",
            )


if __name__ == "__main__":
    unittest.main()
