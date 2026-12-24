#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and run-time receipt regression tests for scripts/check-gate-runners.py (#469, #1141)."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECKER = REPO_ROOT / "scripts" / "check-gate-runners.py"
RUN_TEST = REPO_ROOT / "scripts" / "ci" / "run-test"
TABLE_HEADER = "script\trunners\twhen\towner\treason\n"


def get_qsyaml_bin() -> pathlib.Path:
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("check_gate_runners", CHECKER)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.resolve_qsyaml_bin(REPO_ROOT, None)


def make_fixture(
    tmp: pathlib.Path,
    *,
    workflow_text: str,
    table_rows: list[str],
    scripts: dict[str, str],
) -> pathlib.Path:
    root = tmp / "repo"
    (root / ".github" / "workflows").mkdir(parents=True)
    (root / ".github" / "workflows" / "ci.yml").write_text(workflow_text, encoding="utf-8")
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    for rel, body in scripts.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (root / "scripts" / "gate-runners.tsv").write_text(
        TABLE_HEADER + "".join(f"{r}\n" for r in table_rows),
        encoding="utf-8",
    )
    return root


GOOD_WORKFLOW = (
    'name: CI\n'
    '"on": push\n'
    'jobs:\n'
    '  gate:\n'
    '    runs-on: ubuntu-24.04\n'
    '    env:\n'
    '      QS_GATE_RECEIPT_FILE: /tmp/qs-gate-receipts-${{ github.run_id }}-${{ github.run_attempt }}-gate.tsv\n'
    '    steps:\n'
    '      - run: scripts/ci/run-test scripts/test-a.sh\n'
    '      - name: Verify gate-runner receipts\n'
    '        run: python3 scripts/check-gate-runners.py --verify-receipts "$QS_GATE_RECEIPT_FILE" '
    '--runner ci:ci.yml:gate --event "${{ github.event_name }}"\n'
)


def install_fixture_run_test(root: pathlib.Path) -> pathlib.Path:
    dst = root / "scripts" / "ci" / "run-test"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RUN_TEST, dst)
    return dst


class GateRunnersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qsyaml_bin = get_qsyaml_bin()

    def run_static(self, repo_root: pathlib.Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(CHECKER),
                "--check-static",
                "--repo-root",
                str(repo_root),
                "--qsyaml-bin",
                str(self.qsyaml_bin),
            ],
            capture_output=True,
            text=True,
        )

    def run_verify(
        self,
        table_path: pathlib.Path,
        receipt_path: pathlib.Path,
        runner: str,
        event: str,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(CHECKER),
                "--table",
                str(table_path),
                "--verify-receipts",
                str(receipt_path),
                "--runner",
                runner,
                "--event",
                event,
            ],
            capture_output=True,
            text=True,
        )

    def test_01_live_repo_static_passes(self) -> None:
        res = self.run_static(REPO_ROOT)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("gate-runners static check:", res.stdout)

    def test_02_run_test_writes_receipts_for_sh_py_isolated_and_rb(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/check-iso.py\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/check-py.py\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/check-rb.rb\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-sh.sh\tci:ci.yml:gate\talways\tci\t-",
                ],
                scripts={
                    "scripts/test-sh.sh": "#!/usr/bin/env bash\nset -euo pipefail\necho sh_ok\n",
                    "scripts/check-py.py": "#!/usr/bin/env python3\nprint('py_ok')\n",
                    "scripts/check-iso.py": "#!/usr/bin/env python3\nimport sys\nassert sys.flags.isolated == 1\n",
                    "scripts/check-rb.rb": "#!/usr/bin/env ruby\nputs 'rb_ok'\n",
                },
            )
            fixture_rt = install_fixture_run_test(root)
            receipt = pathlib.Path(td) / "receipts.tsv"
            env = dict(os.environ, QS_GATE_RECEIPT_FILE=str(receipt))
            for cmd in (
                [str(fixture_rt), "scripts/test-sh.sh"],
                [str(fixture_rt), "scripts/check-py.py"],
                [str(fixture_rt), "--isolated", "scripts/check-iso.py"],
                [str(fixture_rt), "scripts/check-rb.rb"],
            ):
                p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

            lines = receipt.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines,
                [
                    "scripts/test-sh.sh",
                    "scripts/check-py.py",
                    "scripts/check-iso.py",
                    "scripts/check-rb.rb",
                ],
            )
            ver = self.run_verify(root / "scripts" / "gate-runners.tsv", receipt, "ci:ci.yml:gate", "pull_request")
            self.assertEqual(ver.returncode, 0, ver.stdout + ver.stderr)
            self.assertIn("4/4 gate script(s) verified", ver.stdout)

    def test_03_run_test_writes_no_receipt_on_failure_early_exit_or_bad_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/check-fail.py\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/check-fail.rb\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-early-exit.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-fail.sh\tci:ci.yml:gate\talways\tci\t-",
                ],
                scripts={
                    "scripts/test-fail.sh": "#!/usr/bin/env bash\nexit 1\n",
                    "scripts/test-early-exit.sh": "#!/usr/bin/env bash\nexit 0\n",
                    "scripts/check-fail.py": "#!/usr/bin/env python3\nraise SystemExit(1)\n",
                    "scripts/check-fail.rb": "#!/usr/bin/env ruby\nexit 1\n",
                },
            )
            fixture_rt = install_fixture_run_test(root)
            receipt = pathlib.Path(td) / "receipts.tsv"
            env = dict(os.environ, QS_GATE_RECEIPT_FILE=str(receipt))
            for cmd in (
                [str(fixture_rt), "scripts/test-fail.sh"],
                [str(fixture_rt), "scripts/test-early-exit.sh"],
                [str(fixture_rt), "scripts/check-fail.py"],
                [str(fixture_rt), "scripts/check-fail.rb"],
                [str(fixture_rt), "--isolated", "scripts/test-fail.sh"],
            ):
                p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
                self.assertNotEqual(p.returncode, 0, f"expected failure for {cmd}")
            self.assertFalse(receipt.exists(), "failing or early-exit runs must not write receipt file")

    def test_03b_real_run_test_refuses_outside_repo_fixture_from_fixture_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=GOOD_WORKFLOW,
                table_rows=["scripts/test-x.sh\tci:ci.yml:gate\talways\tci\t-"],
                scripts={"scripts/test-x.sh": "#!/usr/bin/env bash\necho ok\n"},
            )
            receipt = pathlib.Path(td) / "receipts.tsv"
            env = dict(os.environ, QS_GATE_RECEIPT_FILE=str(receipt))
            p = subprocess.run(
                [str(RUN_TEST), "scripts/test-x.sh"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertFalse(
                receipt.exists(),
                "real run-test must not record receipts for scripts outside its own repo_root",
            )

    def test_04_skipped_shell_constructs_fail_receipt_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/test-and.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-case.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-for.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-if.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-or-true.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-ran.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-while.sh\tci:ci.yml:gate\talways\tci\t-",
                ],
                scripts={
                    "scripts/test-if.sh": "#!/usr/bin/env bash\necho ok\n",
                    "scripts/test-case.sh": "#!/usr/bin/env bash\necho ok\n",
                    "scripts/test-while.sh": "#!/usr/bin/env bash\necho ok\n",
                    "scripts/test-for.sh": "#!/usr/bin/env bash\necho ok\n",
                    "scripts/test-and.sh": "#!/usr/bin/env bash\necho ok\n",
                    "scripts/test-or-true.sh": "#!/usr/bin/env bash\nexit 1\n",
                    "scripts/test-ran.sh": "#!/usr/bin/env bash\necho ok\n",
                },
            )
            fixture_rt = install_fixture_run_test(root)
            receipt = pathlib.Path(td) / "receipts.tsv"
            env = dict(os.environ, QS_GATE_RECEIPT_FILE=str(receipt), RUN_TEST=str(fixture_rt))
            job_script = (
                'set -euo pipefail\n'
                'if false; then "$RUN_TEST" scripts/test-if.sh; fi\n'
                'case no in yes) "$RUN_TEST" scripts/test-case.sh ;; esac\n'
                'while false; do "$RUN_TEST" scripts/test-while.sh; done\n'
                'for x in; do "$RUN_TEST" scripts/test-for.sh; done\n'
                'false && "$RUN_TEST" scripts/test-and.sh || true\n'
                '"$RUN_TEST" scripts/test-or-true.sh || true\n'
                '"$RUN_TEST" scripts/test-ran.sh\n'
            )
            run_job = subprocess.run(["/bin/bash", "-c", job_script], cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(run_job.returncode, 0, run_job.stdout + run_job.stderr)

            ver = self.run_verify(root / "scripts" / "gate-runners.tsv", receipt, "ci:ci.yml:gate", "push")
            self.assertNotEqual(ver.returncode, 0)
            for skipped in (
                "scripts/test-if.sh",
                "scripts/test-case.sh",
                "scripts/test-while.sh",
                "scripts/test-for.sh",
                "scripts/test-and.sh",
                "scripts/test-or-true.sh",
            ):
                self.assertIn(skipped, ver.stderr)
            self.assertNotIn("scripts/test-ran.sh", ver.stderr)

    def test_05_event_filtering_push_vs_pull_request(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/test-always.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-push-only.sh\tci:ci.yml:gate\tpush\tci\t-",
                ],
                scripts={
                    "scripts/test-always.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-push-only.sh": "#!/usr/bin/env bash\n",
                },
            )
            receipt = pathlib.Path(td) / "receipts.tsv"
            receipt.write_text("scripts/test-always.sh\n", encoding="utf-8")
            table = root / "scripts" / "gate-runners.tsv"

            pr_res = self.run_verify(table, receipt, "ci:ci.yml:gate", "pull_request")
            self.assertEqual(pr_res.returncode, 0, pr_res.stdout + pr_res.stderr)

            push_res = self.run_verify(table, receipt, "ci:ci.yml:gate", "push")
            self.assertNotEqual(push_res.returncode, 0)
            self.assertIn("scripts/test-push-only.sh", push_res.stderr)

            receipt.write_text("scripts/test-always.sh\nscripts/test-push-only.sh\n", encoding="utf-8")
            push_ok = self.run_verify(table, receipt, "ci:ci.yml:gate", "push")
            self.assertEqual(push_ok.returncode, 0, push_ok.stdout + push_ok.stderr)

    def test_06_missing_receipt_file_and_unknown_runner_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=GOOD_WORKFLOW,
                table_rows=["scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-"],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            table = root / "scripts" / "gate-runners.tsv"
            missing = pathlib.Path(td) / "does-not-exist.tsv"
            r1 = self.run_verify(table, missing, "ci:ci.yml:gate", "push")
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("receipt file missing", r1.stderr)

            r2 = self.run_verify(table, missing, "ci:ci.yml:typo", "push")
            self.assertNotEqual(r2.returncode, 0)
            self.assertIn("unknown runner", r2.stderr)

    def test_07_static_unlisted_stale_duplicate_unsorted_symlink_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            # Unlisted
            r_unlisted = make_fixture(
                base / "u",
                workflow_text=GOOD_WORKFLOW,
                table_rows=["scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-"],
                scripts={
                    "scripts/test-a.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-orphan.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_static(r_unlisted)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("unlisted gate script 'scripts/test-orphan.sh'", res.stderr)

            # Stale
            r_stale = make_fixture(
                base / "s",
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-gone.sh\tmanual\t-\tci\tRemoved",
                ],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_static(r_stale)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("stale row", res.stderr)

            # Duplicate
            r_dup = make_fixture(
                base / "d",
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-",
                ],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_static(r_dup)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("duplicate row", res.stderr)

            # Unsorted
            r_unsorted = make_fixture(
                base / "o",
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/test-b.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-",
                ],
                scripts={
                    "scripts/test-a.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-b.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_static(r_unsorted)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("table must be sorted by script", res.stderr)

            # Symlink
            r_sym = make_fixture(
                base / "l",
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-link.sh\tci:ci.yml:gate\talways\tci\t-",
                ],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            (r_sym / "scripts" / "test-link.sh").symlink_to("test-a.sh")
            res = self.run_static(r_sym)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("must not be a symlink", res.stderr)

    def test_08_static_rejects_missing_env_disabled_job_or_tampered_final_step(self) -> None:
        bad_workflows = {
            "missing_env": (
                'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
                '      - run: python3 scripts/check-gate-runners.py --verify-receipts "$QS_GATE_RECEIPT_FILE" '
                '--runner ci:ci.yml:gate --event "${{ github.event_name }}"\n',
                "QS_GATE_RECEIPT_FILE",
            ),
            "job_if_false": (
                GOOD_WORKFLOW.replace("runs-on: ubuntu-24.04", "if: false\n    runs-on: ubuntu-24.04"),
                "disabled by constant-false if:",
            ),
            "job_coe": (
                GOOD_WORKFLOW.replace("runs-on: ubuntu-24.04", "continue-on-error: true\n    runs-on: ubuntu-24.04"),
                "must not set continue-on-error",
            ),
            "final_step_if": (
                GOOD_WORKFLOW.replace(
                    "- name: Verify gate-runner receipts",
                    "- name: Verify gate-runner receipts\n        if: github.event_name == 'push'",
                ),
                "must be unconditional (no if:)",
            ),
            "final_step_coe": (
                GOOD_WORKFLOW.replace(
                    "- name: Verify gate-runner receipts",
                    "- name: Verify gate-runner receipts\n        continue-on-error: true",
                ),
                "must not set continue-on-error",
            ),
            "final_step_or_true": (
                GOOD_WORKFLOW.replace(
                    '--event "${{ github.event_name }}"',
                    '--event "${{ github.event_name }}" || true',
                ),
                "final step command must be exact",
            ),
            "final_step_wrong_runner": (
                GOOD_WORKFLOW.replace("--runner ci:ci.yml:gate", "--runner ci:ci.yml:other"),
                "final step command must be exact",
            ),
            "verifier_not_last": (
                GOOD_WORKFLOW + "      - run: scripts/ci/run-test scripts/test-a.sh\n",
                "final step command must be exact",
            ),
            "job_env_runner_context": (
                GOOD_WORKFLOW.replace(
                    "/tmp/qs-gate-receipts-${{ github.run_id }}-${{ github.run_attempt }}-gate.tsv",
                    "${{ runner.temp }}/receipts.tsv",
                ),
                "must not reference runner.* context",
            ),
        }
        with tempfile.TemporaryDirectory() as td:
            for name, (wf, needle) in bad_workflows.items():
                root = make_fixture(
                    pathlib.Path(td) / name,
                    workflow_text=wf,
                    table_rows=["scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-"],
                    scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
                )
                res = self.run_static(root)
                self.assertNotEqual(res.returncode, 0, f"{name} unexpectedly passed")
                self.assertIn(needle, res.stderr, f"{name}: {res.stderr}")

    def test_09_manual_row_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r_bad = make_fixture(
                pathlib.Path(td) / "bad",
                workflow_text=GOOD_WORKFLOW,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\talways\tci\t-",
                    "scripts/test-m.sh\tmanual\talways\tci\t-",
                ],
                scripts={
                    "scripts/test-a.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-m.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_static(r_bad)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("must set when to '-'", res.stderr)
            self.assertIn("must provide a non-empty reason", res.stderr)

    def test_10_checker_uses_only_qsyaml_no_pyyaml(self) -> None:
        src = CHECKER.read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"^\s*(?:import\s+yaml|from\s+yaml\b)", src, re.M),
            "check-gate-runners.py must parse workflows via qsyaml-to-json, not PyYAML",
        )

    def test_11_scoped_group_runner_validation(self) -> None:
        scoped_wf = (
            'name: CI\n'
            '"on": push\n'
            'jobs:\n'
            '  macos-ci:\n'
            '    runs-on: ubuntu-24.04\n'
            '    env:\n'
            '      QS_GATE_RECEIPT_FILE: /tmp/qs-gate-receipts-${{ github.run_id }}-${{ github.run_attempt }}-macos-ci.tsv\n'
            '    steps:\n'
            '      - name: Setup\n'
            '        id: setup\n'
            '        run: echo ok\n'
            '      - env:\n'
            '          QS_GATE_RECEIPT_FILE: ${{ env.QS_GATE_RECEIPT_FILE }}.cpu\n'
            '        if: ${{ !cancelled() && steps.setup.outcome == \'success\' }}\n'
            '        run: scripts/ci/run-test scripts/test-a.sh\n'
            '      - name: Verify CPU receipts\n'
            '        if: ${{ !cancelled() && steps.setup.outcome == \'success\' }}\n'
            '        run: python3 scripts/check-gate-runners.py --verify-receipts "${QS_GATE_RECEIPT_FILE}.cpu" '
            '--runner ci:ci.yml:macos-ci:cpu --event "${{ github.event_name }}"\n'
        )
        scoped_pkg_wf = (
            'name: CI\n'
            '"on": push\n'
            'jobs:\n'
            '  macos-ci:\n'
            '    runs-on: ubuntu-24.04\n'
            '    env:\n'
            '      QS_GATE_RECEIPT_FILE: /tmp/qs-gate-receipts-${{ github.run_id }}-${{ github.run_attempt }}-macos-ci.tsv\n'
            '    steps:\n'
            '      - name: Setup\n'
            '        id: setup\n'
            '        run: echo ok\n'
            '      - env:\n'
            '          QS_GATE_RECEIPT_FILE: ${{ env.QS_GATE_RECEIPT_FILE }}.package-graph\n'
            '        if: ${{ !cancelled() && steps.setup.outcome == \'success\' && (github.event_name != \'pull_request\' || needs.pr-fast-gate.outputs.run_e_checks == \'true\') }}\n'
            '        run: scripts/ci/run-test scripts/test-a.sh\n'
            '      - name: Verify package-graph receipts\n'
            '        if: ${{ !cancelled() && steps.setup.outcome == \'success\' && (github.event_name != \'pull_request\' || needs.pr-fast-gate.outputs.run_e_checks == \'true\') }}\n'
            '        run: python3 scripts/check-gate-runners.py --verify-receipts "${QS_GATE_RECEIPT_FILE}.package-graph" '
            '--runner ci:ci.yml:macos-ci:package-graph --event "${{ github.event_name }}"\n'
        )
        with tempfile.TemporaryDirectory() as td:
            r_good = make_fixture(
                pathlib.Path(td) / "good",
                workflow_text=scoped_wf,
                table_rows=["scripts/test-a.sh\tci:ci.yml:macos-ci:cpu\talways\tci\t-"],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_static(r_good)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

            r_pkg = make_fixture(
                pathlib.Path(td) / "good_pkg",
                workflow_text=scoped_pkg_wf,
                table_rows=["scripts/test-a.sh\tci:ci.yml:macos-ci:package-graph\talways\tci\t-"],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            res_pkg = self.run_static(r_pkg)
            self.assertEqual(res_pkg.returncode, 0, res_pkg.stdout + res_pkg.stderr)

            for name, bad_wf, needle in (
                (
                    "missing_group_verifier",
                    scoped_wf.replace("ci:ci.yml:macos-ci:cpu", "ci:ci.yml:macos-ci:other"),
                    "missing verifier step",
                ),
                (
                    "group_verifier_disabled",
                    scoped_wf.replace(
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && steps.setup.outcome == 'success' }}",
                        "- name: Verify CPU receipts\n        if: false",
                    ),
                    "disabled by constant-false if:",
                ),
                (
                    "group_verifier_coe",
                    scoped_wf.replace(
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && steps.setup.outcome == 'success' }}",
                        "- name: Verify CPU receipts\n        continue-on-error: true",
                    ),
                    "must not set continue-on-error",
                ),
                (
                    "group_verifier_event_schedule",
                    scoped_wf.replace(
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && steps.setup.outcome == 'success' }}",
                        "- name: Verify CPU receipts\n        if: ${{ github.event_name == 'schedule' }}",
                    ),
                    "disallowed clause",
                ),
                (
                    "group_verifier_event_push",
                    scoped_wf.replace(
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && steps.setup.outcome == 'success' }}",
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && github.event_name == 'push' }}",
                    ),
                    "disallowed clause",
                ),
                (
                    "group_verifier_unmatched_pkg_trigger",
                    scoped_wf.replace(
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && steps.setup.outcome == 'success' }}",
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && (github.event_name != 'pull_request' || needs.pr-fast-gate.outputs.run_e_checks == 'true') }}",
                    ),
                    "not shared by all group script steps",
                ),
                (
                    "group_verifier_unknown_step_id",
                    scoped_wf.replace(
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && steps.setup.outcome == 'success' }}",
                        "- name: Verify CPU receipts\n        if: ${{ !cancelled() && steps.missing_id.outcome == 'success' }}",
                    ),
                    "unknown or later step id",
                ),
                (
                    "group_verifier_before_script",
                    scoped_wf + (
                        '      - env:\n'
                        '          QS_GATE_RECEIPT_FILE: ${{ env.QS_GATE_RECEIPT_FILE }}.cpu\n'
                        '        run: scripts/ci/run-test scripts/test-a.sh\n'
                    ),
                    "must appear after all group script steps",
                ),
            ):
                r_bad = make_fixture(
                    pathlib.Path(td) / name,
                    workflow_text=bad_wf,
                    table_rows=["scripts/test-a.sh\tci:ci.yml:macos-ci:cpu\talways\tci\t-"],
                    scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
                )
                bres = self.run_static(r_bad)
                self.assertNotEqual(bres.returncode, 0, f"{name} unexpectedly passed")
                self.assertIn(needle, bres.stderr, f"{name}: {bres.stderr}")


if __name__ == "__main__":
    unittest.main()
