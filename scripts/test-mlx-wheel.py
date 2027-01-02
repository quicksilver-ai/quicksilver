#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & guardrail tests for Quicksilver MLX wheel packaging and release assembly.

Verifies without needing a GPU or Xcode:
1. Static security & workflow-isolation guardrails on `.github/workflows/release-mlx-wheel.yml`
   (rehearse-publish stays strictly read-only/no-secrets/outside qpk-release; publish is
   gated on annotated `mlx-v*` tags, `environment: qpk-release`, `quicksilver-ai/quicksilver`,
   verifies before writing PRIVATE_PEM, calls single-owner `qpk-release-sums`, keeps
   `omlx-main.log` and `libquicksilver-unstripped.dylib`, and never silently overwrites drafts).
2. Real `pip` PEP 425 tag check (`macosx_27_0_arm64` accepted, `macosx_27_2_arm64` refused;
   fails if `pip` is missing) and subprocess test of `bindings/mlx/build.sh`'s exact
   generated `mlx/__init__.py` macOS < 27.0 guard (raises `ImportError` before `mlx.core` loads).
3. Direct tests of the real Zig `qpk-release-sums` binary (NO Python fallback): accepts PEP 440
   `+quicksilver.N` wheel names, rejects `/`, `..`, leading `-`, and control bytes.
4. `scripts/prepare-mlx-wheel-release.sh` end-to-end signed assembly using `qpk-release-sums`
   against a fixture `--repo-root` pin, plus fail-closed negative tests:
   - mismatched repo key pin
   - bad tag format and named tag N mismatch (`qs.2` vs `+quicksilver.1`)
   - stray file in `--dist`
   - tampered wheel `RECORD` entry, `METADATA` Version, `WHEEL` Tag, embedded `libquicksilver.dylib`,
     and missing macOS `(27, 0)` guard in `mlx/__init__.py`
   - tampered wheel bytes vs `.meta.json` digest
   - `quicksilver_commit` mismatch
   - wrong `min_os` / `platform_tag`
   - mismatched `libquicksilver` SHA-256 across Python versions
   - missing / failed / wrong-suite / wrong-commit / wrong-mlx-version / wrong-wheel-sha /
     missing-omlx-commit `omlx-suite-receipt.json`
   - tampered `SHA256SUMS` and tampered `SHA256SUMS.sig`
   - existing published release, existing draft in `gh release list`, and non-404 `gh` error (stub `gh`)
"""
from __future__ import annotations

import base64
import hashlib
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
MIN_MACOS_SCRIPT = REPO_ROOT / "scripts" / "mlx-wheel-min-macos.py"
MATH_MODE_ZIG = pathlib.Path("packages/quicksilver-core/backend/math_mode.zig")
COMPAT_SUITES_SCRIPT = REPO_ROOT / "scripts" / "ci" / "compat-suites.sh"
COMPAT_REQS = REPO_ROOT / "scripts" / "ci" / "compat-suites.requirements.txt"
RELEASE_LIB = REPO_ROOT / "scripts" / "release-lib.sh"
BUILD_SH = REPO_ROOT / "bindings" / "mlx" / "build.sh"
FETCH_TAG_SCRIPT = REPO_ROOT / "scripts" / "ci" / "fetch-release-tag.sh"
FETCH_TAG_CALL = 'scripts/ci/fetch-release-tag.sh "$GITHUB_REF_NAME" "$GITHUB_SHA"'


def _render_mlx_init_from_build_sh(qs_version: str, macos_min: str = "27.0") -> bytes:
    """Render the exact `mlx/__init__.py` template directly from `bindings/mlx/build.sh`."""
    src = BUILD_SH.read_text(encoding="utf-8")
    m = re.search(r'cat > "\$pkg/__init__\.py" <<EOF_INIT\n(.*?)\nEOF_INIT\n', src, re.S)
    assert m is not None, "could not find mlx/__init__.py EOF_INIT template in bindings/mlx/build.sh"
    min_major, min_minor = macos_min.split(".")
    rendered = m.group(1)
    rendered = rendered.replace("${min_major}", min_major)
    rendered = rendered.replace("${min_minor}", min_minor)
    rendered = rendered.replace("${version}", qs_version)
    rendered = rendered.replace("${macos_min}", macos_min)
    return (rendered + "\n").encode("utf-8")


def _make_synthetic_wheel(
    dist_dir: pathlib.Path,
    *,
    mlx_ver: str = "0.33.0",
    qs_build: int = 1,
    cp_tag: str = "cp312",
    plat_tag: str = "macosx_27_0_arm64",
    macos_min: str = "27.0",
    commit_sha: str = "a" * 40,
    stripped_lib_bytes: bytes = b"stripped-libquicksilver",
    unstripped_lib_bytes: bytes = b"unstripped-libquicksilver-dwarf",
    tamper_record: bool = False,
    metadata_version_override: str | None = None,
    wheel_tag_override: str | None = None,
    embedded_dylib_bytes: bytes | None = None,
    init_override: bytes | None = None,
    meta_overrides: dict | None = None,
) -> tuple[pathlib.Path, pathlib.Path, str]:
    qs_version = f"{mlx_ver}+quicksilver.{qs_build}"
    whl_name = f"mlx-{qs_version}-{cp_tag}-{cp_tag}-{plat_tag}.whl"
    whl_path = dist_dir / whl_name
    dist_info = f"mlx-{qs_version}.dist-info"
    record_rel = f"{dist_info}/RECORD"

    meta_ver = metadata_version_override if metadata_version_override is not None else qs_version
    tag_line = wheel_tag_override if wheel_tag_override is not None else f"{cp_tag}-{cp_tag}-{plat_tag}"
    dylib_payload = embedded_dylib_bytes if embedded_dylib_bytes is not None else stripped_lib_bytes
    init_payload = (
        init_override
        if init_override is not None
        else _render_mlx_init_from_build_sh(qs_version, macos_min)
    )

    files = {
        "mlx/__init__.py": init_payload,
        f"mlx/core.{cp_tag}-darwin.so": b"synthetic-ext-" + cp_tag.encode("ascii"),
        "mlx/lib/libquicksilver.dylib": dylib_payload,
        "mlx/lib/mlx.metallib": b"synthetic-metallib",
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\n"
            f"Name: mlx\n"
            f"Version: {meta_ver}\n"
            f"Summary: MLX Python API over the mlx-c ABI (qs)\n"
            f"Project-URL: Quicksilver-Commit, https://github.com/quicksilver-ai/quicksilver/commit/{commit_sha}\n"
            f"\nBuilt from quicksilver-ai/quicksilver commit {commit_sha}.\n"
        ).encode("utf-8"),
        f"{dist_info}/WHEEL": (
            f"Wheel-Version: 1.0\n"
            f"Generator: bindings/mlx/build.sh\n"
            f"Root-Is-Purelib: false\n"
            f"Tag: {tag_line}\n"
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


def _make_extra_wheel_record(
    *,
    py_tag: str,
    whl_name: str,
    whl_sha: str,
    mlx_version: str = "0.33.0+quicksilver.1",
    empty_home_install: str = "PASS",
    selfcheck: str = "PASS",
    mlx_result: str = "PASS",
    mlx_skip_sha: str = "3" * 64,
    mlx_skip_count: int = 2,
    mlx_exp_sha: str = "4" * 64,
    mlx_exp_count: int = 10,
    ml_result: str = "PASS",
    ml_summary: str = "85 passed in 12.00s",
) -> dict:
    return {
        "python": py_tag,
        "mlx_version": mlx_version,
        "wheel_name": whl_name,
        "wheel_sha256": whl_sha,
        "empty_home_install": empty_home_install,
        "selfcheck": selfcheck,
        "mlx_suite": {
            "result": mlx_result,
            "skip_tsv_sha256": mlx_skip_sha,
            "skip_count": mlx_skip_count,
            "expected_failures_tsv_sha256": mlx_exp_sha,
            "expected_failure_count": mlx_exp_count,
        },
        "omlx_model_loading": {
            "result": ml_result,
            "tests": ["tests/test_model_loading.py", "tests/test_mlx_lm_sharded_load.py"],
            "pytest_summary": ml_summary,
        },
    }


def _make_omlx_receipt(
    path: pathlib.Path,
    *,
    commit_sha: str,
    whl_name: str,
    whl_sha: str,
    mlx_version: str = "0.33.0+quicksilver.1",
    result: str = "PASS",
    verified: object = True,
    suite: str = "omlx",
    omlx_commit: str = "e5bd856989aec37ab5bd9cf10bd1220f4fbd8ab5",
    empty_home_install: str = "PASS",
    selfcheck: str = "PASS",
    build_run_id: int | None = None,
    skip_tsv_sha256: str = "1" * 64,
    skip_count: int = 3,
    expected_failures_tsv_sha256: str = "2" * 64,
    expected_failure_count: int = 59,
    pytest_summary: str = "59 failed, 1200 passed, 10 skipped in 120.00s",
    extra_wheels: list[dict] | None = None,
    extra_overrides: dict | None = None,
) -> pathlib.Path:
    obj: dict = {
        "suite": suite,
        "result": result,
        "verified": verified,
        "quicksilver_commit": commit_sha,
        "omlx_commit": omlx_commit,
        "python": "cp312",
        "mlx_version": mlx_version,
        "wheel_name": whl_name,
        "wheel_sha256": whl_sha,
        "empty_home_install": empty_home_install,
        "selfcheck": selfcheck,
        "skip_tsv_sha256": skip_tsv_sha256,
        "skip_count": skip_count,
        "expected_failures_tsv_sha256": expected_failures_tsv_sha256,
        "expected_failure_count": expected_failure_count,
        "pytest_summary": pytest_summary,
    }
    if build_run_id is not None:
        obj["build_run_id"] = build_run_id
    if extra_wheels is not None:
        obj["extra_wheels"] = extra_wheels
    if extra_overrides:
        obj.update(extra_overrides)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return path


def _make_fixture_repo(root: pathlib.Path, pin: str) -> pathlib.Path:
    repo = root / "fixture-repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "scripts" / "mlx-wheel-release-key.sha256").write_text(pin + "\n", encoding="utf-8")
    (repo / "docs" / "QUICKPACK-SUPPORT.md").write_text(
        f"Pinned key: {pin}\n", encoding="utf-8"
    )
    (repo / MATH_MODE_ZIG).parent.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / MATH_MODE_ZIG, repo / MATH_MODE_ZIG)
    return repo


def _resolve_sums_tool(tmp_root: pathlib.Path) -> pathlib.Path:
    """Resolve or build the real Zig `qpk-release-sums` tool (never fall back to Python)."""
    existing = REPO_ROOT / "zig-out" / "bin" / "qpk-release-sums"
    if existing.is_file() and os.access(existing, os.X_OK):
        return existing
    zig = shutil.which("zig")
    if not zig:
        raise AssertionError(
            "zig is required to build qpk-release-sums (no Python fallback allowed); "
            "either put zig on PATH or run `zig build qpk-release-sums` first"
        )
    prefix = tmp_root / "sums-prefix"
    res = subprocess.run(
        [zig, "build", "qpk-release-sums", "-Dprecompile-metal=false", "--prefix", str(prefix)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"zig build qpk-release-sums failed:\n{res.stderr}")
    built = prefix / "bin" / "qpk-release-sums"
    assert built.is_file(), f"missing {built}"
    return built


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

        # build-wheels runs on hosted Mac: builds & statically checks wheels WITHOUT importing
        # them, marks output "not verified, needs a receipt", and uploads wheels + unstripped dylib.
        self.assertIn("scripts/package-mlx-wheel.sh", bld)
        self.assertFalse(
            any(
                ln.strip().startswith(("scripts/verify-mlx-wheel-omlx-suite.sh", "bash scripts/verify-mlx-wheel-omlx-suite.sh"))
                for ln in bld.splitlines()
            ),
            "build-wheels must not execute verify-mlx-wheel-omlx-suite.sh on hosted Mac",
        )
        self.assertNotIn("--skip-selfcheck", bld)
        self.assertIn("not verified, needs a receipt", bld)
        self.assertIn("libquicksilver-unstripped.dylib", bld)

        # Rehearsal stays strictly read-only, zero secrets, outside qpk-release, and verifies
        # build_run_id + GPU receipt before assembling unsigned artifacts.
        self.assertIn("workflow_dispatch", reh)
        self.assertIn("inputs.dry_run", reh)
        self.assertIn("contents: read", reh)
        self.assertIn("actions: read", reh)
        self.assertNotIn("contents: write", reh)
        self.assertNotIn("environment:", reh)
        self.assertNotIn("secrets.", reh)
        self.assertNotIn("--publish", reh)
        self.assertIn("zig build qpk-release-sums", reh)
        self.assertIn("--expected-build-run-id", reh)
        self.assertIn("run-id:", reh)

        # Publish requires annotated tag, qpk-release env, official repo, extracts GPU receipt
        # from the annotated tag, validates build_run_id, downloads exact wheels without rebuilding,
        # verifies BEFORE writing PRIVATE_PEM to disk, and calls single-owner qpk-release-sums.
        self.assertIn("environment: qpk-release", pub)
        self.assertIn("quicksilver-ai/quicksilver", pub)
        self.assertIn("refs/tags/mlx-v", pub)
        self.assertIn(FETCH_TAG_CALL, pub)
        self.assertLess(pub.index(FETCH_TAG_CALL), pub.index("--extract-tag-receipt"))
        self.assertIn("run-id:", pub)
        self.assertIn("zig build qpk-release-sums", pub)
        self.assertIn("--verify-only", pub)
        self.assertIn("--expected-build-run-id", pub)
        self.assertLess(pub.index("--verify-only"), pub.index('"$PRIVATE_PEM" > "$sign_key"'))
        self.assertIn("--publish", pub)

        # No silent draft reuse (--clobber on upload) and no duplicated bash signing.
        prep_text = PREPARE_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("gh release upload", prep_text)
        self.assertNotIn("--expected-key-pin", prep_text)
        rel_lib_text = RELEASE_LIB.read_text(encoding="utf-8")
        self.assertNotIn("dgst -sha256 -sign", rel_lib_text)

        # package-mlx-wheel.sh has NO --skip-selfcheck flag, does NOT import mlx, and marks
        # output "not verified, needs a receipt".
        pkg_text = PACKAGE_SCRIPT.read_text(encoding="utf-8")
        pkg_code = re.sub(r"(?m)^\s*#.*$", "", pkg_text)
        self.assertNotIn("--skip-selfcheck", pkg_text)
        self.assertNotIn("import mlx", pkg_code)
        self.assertIn("not verified, needs a receipt", pkg_text)
        bad_flag = subprocess.run(
            ["bash", str(PACKAGE_SCRIPT), "--skip-selfcheck"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad_flag.returncode, 2, f"--skip-selfcheck must be rejected: {bad_flag.stderr}")

        # verify-mlx-wheel-omlx-suite.sh owns GPU empty-HOME install + hash-pinned numpy +
        # smoke_test.py selfcheck across all three ABIs and sets verified=True in receipt.
        ver_text = VERIFY_SUITE_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("compat-suites.requirements.txt", ver_text)
        self.assertIn("--require-hashes -r \"$numpy_req\"", ver_text)
        self.assertLess(ver_text.index("--require-hashes -r \"$numpy_req\""), ver_text.index("smoke_test.py\" selfcheck"))
        self.assertIn('scripts/mlx-wheel-min-macos.py" "$macos_min"', ver_text)
        self.assertIn('"verified": True', ver_text)
        self.assertIn('"empty_home_install": "PASS"', ver_text)
        self.assertIn('"selfcheck": "PASS"', ver_text)

        # All scripts have valid bash syntax.
        for script in (RELEASE_LIB, PACKAGE_SCRIPT, VERIFY_SUITE_SCRIPT, COMPAT_SUITES_SCRIPT, PREPARE_SCRIPT, BUILD_SH):
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n {script}: {res.stderr}")

        # compat-suites.requirements.txt pins valid SHA-256 hashes on every requirement and covers 3.11/3.12/3.13.
        req_lines = [
            ln.strip()
            for ln in COMPAT_REQS.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertTrue(any('python_version == "3.11"' in ln for ln in req_lines))
        self.assertTrue(any('python_version >= "3.12"' in ln for ln in req_lines))
        cur_req = None
        cur_hashes = 0
        for ln in req_lines:
            if ln.startswith("--hash=sha256:"):
                h = ln.split("--hash=sha256:", 1)[1].rstrip("\\").strip()
                self.assertRegex(h, r"^[0-9a-f]{64}$", f"bad hash in compat-suites.requirements.txt: {ln}")
                cur_hashes += 1
            else:
                if cur_req is not None:
                    self.assertGreater(cur_hashes, 0, f"requirement missing --hash: {cur_req}")
                cur_req = ln
                cur_hashes = 0
        if cur_req is not None:
            self.assertGreater(cur_hashes, 0, f"requirement missing --hash: {cur_req}")

    def test_fetch_release_tag_after_a_checkout_of_the_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}

            def git(cwd: pathlib.Path, *args: str) -> str:
                return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()

            key = root / "key"
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
            origin = root / "origin.git"
            work = root / "work"
            git(root, "init", "-q", "--bare", "-b", "main", str(origin))
            git(root, "init", "-q", "-b", "main", str(work))
            for name, value in (
                ("user.name", "CI"),
                ("user.email", "ci@test.local"),
                ("gpg.format", "ssh"),
                ("user.signingkey", str(key)),
            ):
                git(work, "config", name, value)
            git(work, "commit", "-q", "--allow-empty", "-m", "old")
            git(work, "tag", "-s", "-m", "old", "signed-old")
            old = git(work, "rev-parse", "HEAD")
            git(work, "commit", "-q", "--allow-empty", "-m", "release")
            commit = git(work, "rev-parse", "HEAD")
            git(work, "tag", "-s", "-m", "release", "signed")
            git(work, "tag", "-a", "-m", "release", "unsigned")
            git(work, "tag", "light")
            git(work, "push", "-q", str(origin), "main", "--tags")

            stub = root / "bin"
            stub.mkdir()
            gh = stub / "gh"
            gh.write_text('#!/bin/sh\necho "$*" >> "$STUB_LOG"\necho "$STUB_VERIFIED"\nexit "$STUB_EXIT"\n', encoding="utf-8")
            gh.chmod(0o755)
            log = root / "gh.log"

            def fetch(tag: str, *, sha: str = commit, verified: str = "true", gh_exit: int = 0):
                # The git commands of actions/checkout for a pushed tag with fetch-depth 0.
                checkout = root / "checkout"
                shutil.rmtree(checkout, ignore_errors=True)
                git(root, "init", "-q", str(checkout))
                git(checkout, "remote", "add", "origin", str(origin))
                git(checkout, "fetch", "-q", "--prune", "origin", "+refs/heads/*:refs/remotes/origin/*", "+refs/tags/*:refs/tags/*")
                git(checkout, "fetch", "-q", "--no-tags", "--prune", "origin", f"+{commit}:refs/tags/{tag}")
                git(checkout, "checkout", "-q", "--force", f"refs/tags/{tag}")
                self.assertEqual(git(checkout, "cat-file", "-t", f"refs/tags/{tag}"), "commit")
                log.write_text("", encoding="utf-8")
                res = subprocess.run(
                    [str(FETCH_TAG_SCRIPT), tag, sha],
                    cwd=checkout,
                    env={
                        **env,
                        "PATH": f"{stub}{os.pathsep}{env['PATH']}",
                        "GITHUB_REPOSITORY": "quicksilver-ai/quicksilver",
                        "STUB_LOG": str(log),
                        "STUB_VERIFIED": verified,
                        "STUB_EXIT": str(gh_exit),
                    },
                    capture_output=True,
                    text=True,
                )
                return res, checkout

            tag_object = git(work, "rev-parse", "refs/tags/signed")
            res, checkout = fetch("signed")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(git(checkout, "rev-parse", "refs/tags/signed"), tag_object)
            self.assertEqual(
                log.read_text(encoding="utf-8"),
                f"api repos/quicksilver-ai/quicksilver/git/tags/{tag_object} --jq .verification.verified\n",
            )

            for tag, kwargs, want in (
                ("light", {}, "is not an annotated tag"),
                ("unsigned", {}, "has no SSH signature"),
                ("signed-old", {}, f"does not name commit {commit}"),
                ("signed", {"sha": old}, f"does not name commit {old}"),
                ("signed", {"verified": "false"}, "GitHub does not accept the signature"),
                ("signed", {"gh_exit": 1}, ""),
                ("missing", {}, "refs/tags/missing"),
            ):
                with self.subTest(tag=tag, **kwargs):
                    res, _ = fetch(tag, **kwargs)
                    self.assertNotEqual(res.returncode, 0, res.stdout)
                    self.assertIn(want, res.stderr)
                    self.assertEqual(res.stdout, "")

    def test_pip_accepts_macosx_27_0_and_refuses_27_2_plus_subprocess_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            whl_ok, _, _ = _make_synthetic_wheel(
                root, cp_tag="cp312", plat_tag="macosx_27_0_arm64", macos_min="27.0"
            )
            whl_bad, _, _ = _make_synthetic_wheel(
                root, cp_tag="cp312", plat_tag="macosx_27_2_arm64", macos_min="27.0"
            )

            # Fail (do not skip) if pip is missing.
            pip_check = subprocess.run(
                [sys.executable, "-I", "-m", "pip", "--version"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                pip_check.returncode,
                0,
                f"pip is required for PEP 425 tag verification: {pip_check.stderr}",
            )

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

            # Run a real subprocess on the rendered bindings/mlx/build.sh __init__.py reporting
            # macOS 26.6 and verify `import mlx.core` raises ImportError BEFORE mlx/core.py runs.
            pkg_root = root / "pkg-site"
            mlx_dir = pkg_root / "mlx"
            mlx_dir.mkdir(parents=True)
            with zipfile.ZipFile(whl_ok, "r") as zf:
                (mlx_dir / "__init__.py").write_bytes(zf.read("mlx/__init__.py"))
            marker = root / "core_loaded.marker"
            (mlx_dir / "core.py").write_text(
                f"import pathlib; pathlib.Path({str(marker)!r}).write_text('LOADED')\n"
                "raise AssertionError('mlx.core must not load on macOS < 27.0')\n",
                encoding="utf-8",
            )

            sub_271 = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        "import platform, sys\n"
                        f"sys.path.insert(0, {str(pkg_root)!r})\n"
                        "sys.platform = 'darwin'\n"
                        "platform.mac_ver = lambda: ('26.6', ('', '', ''), 'arm64')\n"
                        "try:\n"
                        "    import mlx.core\n"
                        "except ImportError as exc:\n"
                        "    assert 'requires macOS 27.0 or newer' in str(exc), str(exc)\n"
                        "    assert 'macOS 26.6' in str(exc), str(exc)\n"
                        "    assert 'mlx.core' not in sys.modules\n"
                        "    print('GUARD_OK')\n"
                        "else:\n"
                        "    raise SystemExit('expected ImportError on macOS 26.6')\n"
                    ),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(sub_271.returncode, 0, f"stderr:\n{sub_271.stderr}\nstdout:\n{sub_271.stdout}")
            self.assertIn("GUARD_OK", sub_271.stdout)
            self.assertFalse(marker.exists(), "mlx.core was imported despite macOS 26.6 guard!")

            # Verify macOS 27.0 passes the guard and proceeds to import mlx.core.
            (mlx_dir / "core.py").write_text("VALUE = 42\n", encoding="utf-8")
            sub_272 = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        "import platform, sys\n"
                        f"sys.path.insert(0, {str(pkg_root)!r})\n"
                        "sys.platform = 'darwin'\n"
                        "platform.mac_ver = lambda: ('27.0', ('', '', ''), 'arm64')\n"
                        "import mlx.core as mx\n"
                        "assert mx.VALUE == 42\n"
                        "print('ALLOW_OK')\n"
                    ),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(sub_272.returncode, 0, sub_272.stderr)
            self.assertIn("ALLOW_OK", sub_272.stdout)

            # The check of the GPU verification: it passes only for a wheel whose oldest macOS is exactly the given one.
            for wheel_min, ok, text in (
                ("27.0", True, "accepts macOS 27.0, refuses 26.99"),
                ("27.2", False, "must accept macOS 27.0, but: mlx 0.33.0+quicksilver.1 requires macOS 27.2"),
                ("26.0", False, "must refuse macOS 26.99, but accepts it"),
            ):
                # A folder for each wheel: in one folder, Python can take the compiled file of the wheel before.
                site = root / f"site-{wheel_min}"
                (site / "mlx").mkdir(parents=True)
                (site / "mlx" / "__init__.py").write_bytes(_render_mlx_init_from_build_sh("0.33.0+quicksilver.1", wheel_min))
                res = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        (
                            "import platform, runpy, sys\n"
                            f"sys.path.insert(0, {str(site)!r})\n"
                            "platform.mac_ver = lambda: ('99.0', ('', '', ''), 'arm64')\n"
                            "sys.argv = ['mlx-wheel-min-macos.py', '27.0']\n"
                            f"runpy.run_path({str(MIN_MACOS_SCRIPT)!r}, run_name='__main__')\n"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode == 0, ok, f"wheel for {wheel_min}: {res.stdout}{res.stderr}")
                self.assertIn(text, res.stdout + res.stderr)

    def test_qpk_release_sums_accepts_plus_wheel_names_and_rejects_unsafe_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            sums_tool = _resolve_sums_tool(root)
            d = root / "dist"
            d.mkdir()
            w1 = "mlx-0.33.0+quicksilver.1-cp312-cp312-macosx_27_0_arm64.whl"
            w2 = "mlx-0.33.0+quicksilver.1-cp311-cp311-macosx_27_0_arm64.whl"
            (d / w1).write_bytes(b"wheel-312")
            (d / w2).write_bytes(b"wheel-311")

            ok = subprocess.run(
                [str(sums_tool), "--dir", str(d), w1, w2],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, f"qpk-release-sums rejected + wheel name: {ok.stderr}")
            lines = (d / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines,
                [
                    f"{hashlib.sha256(b'wheel-311').hexdigest()}  {w2}",
                    f"{hashlib.sha256(b'wheel-312').hexdigest()}  {w1}",
                ],
            )

            for bad in ("dir/file.whl", "../escape.whl", "a..b.whl", "-leading-dash.whl", "bad\nname.whl"):
                res = subprocess.run(
                    [str(sums_tool), "--dir", str(d), bad],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(res.returncode, 0, f"qpk-release-sums accepted unsafe name {bad!r}")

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
                built_whls: dict[str, tuple[str, str]] = {}
                for cp in ("cp311", "cp312", "cp313"):
                    kw = dict(
                        mlx_ver="0.33.0",
                        qs_build=1,
                        cp_tag=cp,
                        plat_tag="macosx_27_0_arm64",
                        macos_min="27.0",
                        commit_sha=commit_sha,
                        stripped_lib_bytes=stripped,
                        unstripped_lib_bytes=unstripped,
                    )
                    if cp in overrides:
                        kw.update(overrides[cp])
                    if "all" in overrides:
                        kw.update(overrides["all"])
                    wp, _, wsha = _make_synthetic_wheel(d, **kw)
                    built_whls[cp] = (wp.name, wsha)
                cp312_name, cp312_sha = built_whls["cp312"]
                extra_recs = [
                    _make_extra_wheel_record(
                        py_tag=cp,
                        whl_name=built_whls[cp][0],
                        whl_sha=built_whls[cp][1],
                    )
                    for cp in ("cp311", "cp313")
                ]
                rec = _make_omlx_receipt(
                    d / "omlx-suite-receipt.json",
                    commit_sha=commit_sha,
                    whl_name=cp312_name,
                    whl_sha=cp312_sha,
                    extra_wheels=extra_recs,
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
            self.assertEqual(prov["min_os"], "27.0")
            self.assertEqual(prov["commit"], commit_sha)
            self.assertEqual(prov["libquicksilver_stripped_sha256"], hashlib.sha256(stripped).hexdigest())
            self.assertEqual(prov["libquicksilver_unstripped_sha256"], hashlib.sha256(unstripped).hexdigest())
            self.assertEqual(prov["omlx_suite"]["result"], "PASS")
            self.assertEqual(prov["verification_status"], "verified")
            self.assertEqual(prov["verification_scope"]["omlx_full_suite_python"], "cp312")
            self.assertEqual(
                prov["verification_scope"]["mlx_parity_and_model_loading_pythons"],
                ["cp311", "cp313"],
            )
            self.assertEqual(
                prov["verification_scope"]["empty_home_and_selfcheck_pythons"],
                ["cp311", "cp312", "cp313"],
            )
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
                    [
                        "openssl", "dgst", "-sha256",
                        "-verify", str(dist / "release.pem"),
                        "-signature", str(dist / "SHA256SUMS.sig"),
                        str(bad_sums),
                    ],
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
                    [
                        "openssl", "dgst", "-sha256",
                        "-verify", str(dist / "release.pem"),
                        "-signature", str(bad_sig),
                        str(dist / "SHA256SUMS"),
                    ],
                    capture_output=True,
                ).returncode,
                0,
            )

            def run_prepare(
                d: pathlib.Path,
                *,
                tag: str = "mlx-v0.33.0-qs.1",
                receipt: pathlib.Path | None = None,
                repo: pathlib.Path | None = None,
                extra: list[str] | None = None,
                env: dict[str, str] | None = None,
            ) -> subprocess.CompletedProcess[str]:
                cmd = [
                    "bash", str(PREPARE_SCRIPT),
                    "--dist", str(d),
                    "--tag", tag,
                    "--omlx-receipt", str(receipt or (d / "omlx-suite-receipt.json")),
                    "--sums-tool", str(sums_tool),
                    "--repo-root", str(repo or fixture_repo),
                    "--commit", commit_sha,
                    "--public-pem-file", str(pub_pem),
                    "--sign-key-file", str(priv_pem),
                ]
                if extra:
                    cmd.extend(extra)
                return subprocess.run(cmd, capture_output=True, text=True, env=env)

            # Negative 1: wrong repo key pin.
            d_pin, r_pin = build_valid_dist("dist-bad-pin")
            r = run_prepare(d_pin, receipt=r_pin, repo=bad_repo)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("pinned", r.stderr)

            # Negative 1b: the oldest macOS comes from --repo-root, the tree of the commit, not from the tree of the script.
            other_repo = _make_fixture_repo(root / "other-min-repo", pin)
            zig_text = (other_repo / MATH_MODE_ZIG).read_text(encoding="utf-8")
            self.assertIn('pub const MIN_MACOS = "27.0";', zig_text)
            (other_repo / MATH_MODE_ZIG).write_text(
                zig_text.replace('pub const MIN_MACOS = "27.0";', 'pub const MIN_MACOS = "27.2";'), encoding="utf-8"
            )
            d_min, r_min = build_valid_dist("dist-other-min")
            r = run_prepare(d_min, receipt=r_min, repo=other_repo)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("min_os/platform_tag mismatch", r.stderr)

            # Negative 2: bad tag format & named tag N mismatch (qs.2 vs +quicksilver.1).
            d_tag, r_tag = build_valid_dist("dist-bad-tag")
            self.assertNotEqual(run_prepare(d_tag, tag="v0.33.0", receipt=r_tag).returncode, 0)
            r_nm = run_prepare(d_tag, tag="mlx-v0.33.0-qs.2", receipt=r_tag)
            self.assertNotEqual(r_nm.returncode, 0)
            self.assertIn("version/build number disagrees with tag", r_nm.stderr)

            # Negative 3: stray file in dist.
            d_stray, r_stray = build_valid_dist("dist-stray")
            (d_stray / "stray.txt").write_text("nope", encoding="utf-8")
            r = run_prepare(d_stray, receipt=r_stray)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("stray", r.stderr)

            # Negative 4: tampered RECORD inside wheel.
            d_rec, r_rec = build_valid_dist("dist-tamper-rec", cp312={"tamper_record": True})
            r = run_prepare(d_rec, receipt=r_rec)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("RECORD", r.stderr)

            # Negative 5: tampered METADATA Version inside wheel (with valid RECORD).
            d_mver, r_mver = build_valid_dist(
                "dist-bad-meta-ver", cp312={"metadata_version_override": "0.33.0+quicksilver.9"}
            )
            r = run_prepare(d_mver, receipt=r_mver)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("METADATA version mismatch", r.stderr)

            # Negative 6: tampered WHEEL Tag line (with valid RECORD).
            d_wtag, r_wtag = build_valid_dist(
                "dist-bad-wheel-tag", cp312={"wheel_tag_override": "cp312-cp312-macosx_27_2_arm64"}
            )
            r = run_prepare(d_wtag, receipt=r_wtag)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("WHEEL missing", r.stderr)

            # Negative 7: embedded libquicksilver.dylib digest mismatch (with valid RECORD).
            d_dylib, r_dylib = build_valid_dist(
                "dist-bad-dylib", cp312={"embedded_dylib_bytes": b"tampered-dylib-bytes"}
            )
            r = run_prepare(d_dylib, receipt=r_dylib)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("embedded libquicksilver.dylib sha256 mismatch", r.stderr)

            # Negative 8: missing macOS (27, 0) guard in mlx/__init__.py.
            d_guard, r_guard = build_valid_dist(
                "dist-bad-guard", cp312={"init_override": b"# no macos guard\n"}
            )
            r = run_prepare(d_guard, receipt=r_guard)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("missing macOS guard", r.stderr)

            # Negative 9: wheel bytes tampered after .meta.json was written.
            d_mut, r_mut = build_valid_dist("dist-mutated-whl")
            whl_312 = next(d_mut.glob("*cp312*.whl"))
            whl_312.write_bytes(whl_312.read_bytes() + b"x")
            r = run_prepare(d_mut, receipt=r_mut)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("sha256 mismatch", r.stderr)

            # Negative 10: quicksilver_commit mismatch in .meta.json.
            d_sha, r_sha = build_valid_dist("dist-bad-sha", cp311={"meta_overrides": {"quicksilver_commit": "b" * 40}})
            r = run_prepare(d_sha, receipt=r_sha)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("quicksilver_commit", r.stderr)

            # Negative 11: wrong min_os / platform_tag in .meta.json.
            d_os, r_os = build_valid_dist("dist-bad-os", cp313={"meta_overrides": {"min_os": "15.0"}})
            r = run_prepare(d_os, receipt=r_os)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("min_os", r.stderr)

            # Negative 12: mismatched libquicksilver sha256 across Python versions.
            d_mix, r_mix = build_valid_dist("dist-mix-lib", cp313={"stripped_lib_bytes": b"different-lib"})
            r = run_prepare(d_mix, receipt=r_mix)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("disagrees across wheels", r.stderr)

            # Negative 13: missing / failed / unverified / wrong-suite / wrong-commit /
            # wrong-version / wrong-wheel-sha / missing-empty-home-or-selfcheck /
            # wrong-build-run-id / missing-omlx-commit / two-of-three wheels in dist or receipt /
            # one-byte wheel change (even when .meta.json is updated to match the changed wheel).
            d_rec_bad, _ = build_valid_dist("dist-bad-omlx")
            cp311_whl = next(d_rec_bad.glob("*cp311*.whl"))
            cp312_whl = next(d_rec_bad.glob("*cp312*.whl"))
            cp313_whl = next(d_rec_bad.glob("*cp313*.whl"))
            cp311_sha = hashlib.sha256(cp311_whl.read_bytes()).hexdigest()
            cp312_sha = hashlib.sha256(cp312_whl.read_bytes()).hexdigest()
            cp313_sha = hashlib.sha256(cp313_whl.read_bytes()).hexdigest()
            valid_extras = [
                _make_extra_wheel_record(py_tag="cp311", whl_name=cp311_whl.name, whl_sha=cp311_sha),
                _make_extra_wheel_record(py_tag="cp313", whl_name=cp313_whl.name, whl_sha=cp313_sha),
            ]
            self.assertNotEqual(run_prepare(d_rec_bad, receipt=root / "nonexistent.json").returncode, 0)
            for label, r_kw in (
                ("failed", {"result": "FAIL", "extra_wheels": valid_extras}),
                ("not-verified", {"verified": False, "extra_wheels": valid_extras}),
                ("missing-selfcheck-cp312", {"selfcheck": "SKIPPED", "extra_wheels": valid_extras}),
                ("missing-empty-home-cp312", {"empty_home_install": "FAIL", "extra_wheels": valid_extras}),
                ("wrong-suite", {"suite": "mlx", "extra_wheels": valid_extras}),
                ("wrong-commit", {"commit_sha": "c" * 40, "extra_wheels": valid_extras}),
                ("wrong-mlx-ver", {"mlx_version": "0.33.0+quicksilver.2", "extra_wheels": valid_extras}),
                ("wrong-wheel-sha", {"whl_sha": "0" * 64, "extra_wheels": valid_extras}),
                ("bad-omlx-commit", {"omlx_commit": "not-a-sha", "extra_wheels": valid_extras}),
                ("no-extra-wheels", {"extra_wheels": None}),
                ("two-of-three-in-receipt-missing-cp311", {"extra_wheels": [valid_extras[1]]}),
                ("two-of-three-in-receipt-missing-cp313", {"extra_wheels": [valid_extras[0]]}),
                (
                    "cp311-selfcheck-fail",
                    {
                        "extra_wheels": [
                            _make_extra_wheel_record(
                                py_tag="cp311", whl_name=cp311_whl.name, whl_sha=cp311_sha, selfcheck="FAIL"
                            ),
                            valid_extras[1],
                        ]
                    },
                ),
                (
                    "cp313-empty-home-fail",
                    {
                        "extra_wheels": [
                            valid_extras[0],
                            _make_extra_wheel_record(
                                py_tag="cp313", whl_name=cp313_whl.name, whl_sha=cp313_sha, empty_home_install="FAIL"
                            ),
                        ]
                    },
                ),
                (
                    "cp311-mlx-fail",
                    {
                        "extra_wheels": [
                            _make_extra_wheel_record(
                                py_tag="cp311", whl_name=cp311_whl.name, whl_sha=cp311_sha, mlx_result="FAIL"
                            ),
                            valid_extras[1],
                        ]
                    },
                ),
                (
                    "cp313-model-load-fail",
                    {
                        "extra_wheels": [
                            valid_extras[0],
                            _make_extra_wheel_record(
                                py_tag="cp313", whl_name=cp313_whl.name, whl_sha=cp313_sha, ml_result="FAIL"
                            ),
                        ]
                    },
                ),
                (
                    "cp313-bad-sha",
                    {
                        "extra_wheels": [
                            valid_extras[0],
                            _make_extra_wheel_record(py_tag="cp313", whl_name=cp313_whl.name, whl_sha="0" * 64),
                        ]
                    },
                ),
            ):
                bad_r = _make_omlx_receipt(
                    root / f"rec-{label}.json",
                    commit_sha=r_kw.get("commit_sha", commit_sha),
                    whl_name=cp312_whl.name,
                    whl_sha=r_kw.get("whl_sha", cp312_sha),
                    mlx_version=r_kw.get("mlx_version", "0.33.0+quicksilver.1"),
                    result=r_kw.get("result", "PASS"),
                    verified=r_kw.get("verified", True),
                    suite=r_kw.get("suite", "omlx"),
                    omlx_commit=r_kw.get("omlx_commit", "e5bd856989aec37ab5bd9cf10bd1220f4fbd8ab5"),
                    empty_home_install=r_kw.get("empty_home_install", "PASS"),
                    selfcheck=r_kw.get("selfcheck", "PASS"),
                    extra_wheels=r_kw.get("extra_wheels"),
                )
                r = run_prepare(d_rec_bad, receipt=bad_r)
                self.assertNotEqual(r.returncode, 0, f"expected failure for omlx receipt case {label}")

            # Negative 13b: two of three wheels present in dist (missing cp311 wheel).
            d_two, r_two = build_valid_dist("dist-two-of-three")
            next(d_two.glob("*cp311*.whl")).unlink()
            r = run_prepare(d_two, receipt=r_two)
            self.assertNotEqual(r.returncode, 0, "expected failure when only 2 of 3 wheels exist in dist")
            self.assertIn("missing or empty wheel", r.stderr)

            # Negative 13c: one changed byte in any wheel (cp311, cp312, or cp313), even when
            # the wheel is validly re-packed with matching RECORD and updated .meta.json, fails
            # closed against the original GPU receipt.
            for changed_cp in ("cp311", "cp312", "cp313"):
                d_1b, r_1b = build_valid_dist(f"dist-1byte-{changed_cp}")
                # Rebuild ONLY that wheel with a 1-byte change in its extension payload, updating
                # its .meta.json to match, while keeping r_1b bound to the original wheel sha256.
                _make_synthetic_wheel(
                    d_1b,
                    mlx_ver="0.33.0",
                    qs_build=1,
                    cp_tag=changed_cp,
                    plat_tag="macosx_27_0_arm64",
                    macos_min="27.0",
                    commit_sha=commit_sha,
                    stripped_lib_bytes=stripped,
                    unstripped_lib_bytes=unstripped,
                    init_override=(
                        _render_mlx_init_from_build_sh("0.33.0+quicksilver.1", "27.0") + b"\n"
                    ),
                )
                r = run_prepare(d_1b, receipt=r_1b)
                self.assertNotEqual(
                    r.returncode,
                    0,
                    f"expected failure for 1-byte changed {changed_cp} wheel against original receipt",
                )
                self.assertIn("does not match", r.stderr)

            # Negative 13d: --expected-build-run-id mismatch.
            d_rid, _ = build_valid_dist("dist-run-id")
            r_rid = _make_omlx_receipt(
                root / "rec-run-id.json",
                commit_sha=commit_sha,
                whl_name=cp312_whl.name,
                whl_sha=cp312_sha,
                build_run_id=123456,
                extra_wheels=valid_extras,
            )
            r_ok_rid = run_prepare(d_rid, receipt=r_rid, extra=["--expected-build-run-id", "123456", "--verify-only"])
            self.assertEqual(r_ok_rid.returncode, 0, r_ok_rid.stderr)
            r_bad_rid = run_prepare(d_rid, receipt=r_rid, extra=["--expected-build-run-id", "999999", "--verify-only"])
            self.assertNotEqual(r_bad_rid.returncode, 0)
            self.assertIn("build_run_id", r_bad_rid.stderr)

            # Positive & negative tests for --extract-tag-receipt on a real git repo.
            tag_repo = root / "tag-repo"
            tag_repo.mkdir()
            subprocess.run(["git", "-C", str(tag_repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(tag_repo), "config", "user.email", "ci@test.local"], check=True)
            subprocess.run(["git", "-C", str(tag_repo), "config", "user.name", "CI"], check=True)
            (tag_repo / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(tag_repo), "add", "README.md"], check=True)
            subprocess.run(["git", "-C", str(tag_repo), "commit", "-q", "-m", "init"], check=True)
            tag_msg = (
                "Release mlx 0.33.0+quicksilver.1\n\n"
                "---BEGIN OMLX-SUITE-RECEIPT---\n"
                + r_rid.read_text(encoding="utf-8")
                + "---END OMLX-SUITE-RECEIPT---\n"
            )
            subprocess.run(
                ["git", "-C", str(tag_repo), "tag", "-a", "mlx-v0.33.0-qs.1", "-m", tag_msg],
                check=True,
            )
            subprocess.run(["git", "-C", str(tag_repo), "tag", "mlx-v0.33.0-qs.2"], check=True)  # lightweight
            subprocess.run(
                ["git", "-C", str(tag_repo), "tag", "-a", "mlx-v0.33.0-qs.3", "-m", "no receipt here"],
                check=True,
            )
            extracted = root / "extracted-receipt.json"
            ex_ok = subprocess.run(
                [
                    "bash", str(PREPARE_SCRIPT),
                    "--extract-tag-receipt", "mlx-v0.33.0-qs.1",
                    "--out-receipt", str(extracted),
                    "--repo-root", str(tag_repo),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ex_ok.returncode, 0, ex_ok.stderr)
            self.assertEqual(json.loads(extracted.read_text(encoding="utf-8"))["build_run_id"], 123456)
            for bad_tag, want_err in (
                ("mlx-v0.33.0-qs.2", "annotated tag"),
                ("mlx-v0.33.0-qs.3", "BEGIN OMLX-SUITE-RECEIPT"),
            ):
                ex_bad = subprocess.run(
                    [
                        "bash", str(PREPARE_SCRIPT),
                        "--extract-tag-receipt", bad_tag,
                        "--out-receipt", str(root / f"bad-{bad_tag}.json"),
                        "--repo-root", str(tag_repo),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(ex_bad.returncode, 0)
                self.assertIn(want_err, ex_bad.stderr)

            # Negative 14: existing release, existing draft in list, and non-404 gh error via stub gh.
            stub_bin = root / "stub-bin"
            stub_bin.mkdir()
            gh_stub = stub_bin / "gh"
            gh_stub.write_text(
                "#!/usr/bin/env bash\n"
                "mode=\"${STUB_GH_MODE:?}\"\n"
                "if [[ \"$1 $2\" == 'release view' ]]; then\n"
                "  case \"$mode\" in\n"
                "    exists) echo '{\"tagName\":\"mlx-v0.33.0-qs.1\"}'; exit 0 ;;\n"
                "    draft_in_list) echo 'release not found' >&2; exit 1 ;;\n"
                "    http_502) echo 'HTTP 502: Bad Gateway' >&2; exit 1 ;;\n"
                "  esac\n"
                "elif [[ \"$1 $2\" == 'release list' ]]; then\n"
                "  case \"$mode\" in\n"
                "    draft_in_list) echo '[{\"tagName\":\"mlx-v0.33.0-qs.1\",\"isDraft\":true}]'; exit 0 ;;\n"
                "    *) echo '[]'; exit 0 ;;\n"
                "  esac\n"
                "fi\n"
                "echo \"unexpected gh invocation: $*\" >&2; exit 99\n",
                encoding="utf-8",
            )
            gh_stub.chmod(0o755)

            for mode, expect_msg in (
                ("exists", "refusing to overwrite existing release or draft"),
                ("draft_in_list", "refusing to overwrite existing draft"),
                ("http_502", "failed to query existing release state"),
            ):
                d_pub, r_pub = build_valid_dist(f"dist-pub-{mode}")
                env = dict(os.environ)
                env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
                env["STUB_GH_MODE"] = mode
                r = run_prepare(d_pub, receipt=r_pub, extra=["--publish"], env=env)
                self.assertNotEqual(r.returncode, 0, f"expected --publish refusal for gh mode {mode}")
                self.assertIn(expect_msg, r.stderr, f"mode={mode} stderr={r.stderr}")


if __name__ == "__main__":
    unittest.main()
