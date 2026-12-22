#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and negative regression tests for scripts/check-gate-runners.py (#469 Owner R)."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECKER = REPO_ROOT / "scripts" / "check-gate-runners.py"
TABLE_HEADER = "script\trunner\tvia\towner\treason\n"


def get_qsyaml_bin() -> pathlib.Path:
    # Ensure qsyaml-to-json is built once via the checker's resolver.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import importlib.util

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
    build_zig: str = "",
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
    if build_zig:
        (root / "build.zig").write_text(build_zig, encoding="utf-8")
    return root


class GateRunnersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qsyaml_bin = get_qsyaml_bin()

    def run_checker(self, repo_root: pathlib.Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(CHECKER),
                "--repo-root",
                str(repo_root),
                "--qsyaml-bin",
                str(self.qsyaml_bin),
            ],
            capture_output=True,
            text=True,
        )

    def test_01_live_repo_passes(self) -> None:
        res = self.run_checker(REPO_ROOT)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("gate-runners check:", res.stdout)

    def test_02_unlisted_script_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: scripts/ci/run-test scripts/test-a.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=["scripts/test-a.sh\tci:ci.yml:gate\tdirect\tci\t-"],
                scripts={
                    "scripts/test-a.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-orphan.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("unlisted gate script 'scripts/test-orphan.sh'", res.stderr)

    def test_03_stale_row_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: scripts/ci/run-test scripts/test-a.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-deleted.sh\tmanual\t-\tci\tRemoved script",
                ],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("stale row, script does not exist: 'scripts/test-deleted.sh'", res.stderr)

    def test_04_script_only_in_paths_filter_fails(self) -> None:
        wf = (
            'name: CI\n"on":\n  push:\n    paths:\n      - "scripts/test-paths-only.sh"\n'
            'jobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: echo ok\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=["scripts/test-paths-only.sh\tci:ci.yml:gate\tdirect\tci\t-"],
                scripts={"scripts/test-paths-only.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("not invoked as an active unconditional command", res.stderr)

    def test_05_script_only_in_comment_or_echo_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: |\n'
            '          # scripts/test-comment.sh\n'
            '          echo scripts/test-echo.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-comment.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-echo.sh\tci:ci.yml:gate\tdirect\tci\t-",
                ],
                scripts={
                    "scripts/test-comment.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-echo.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("scripts/test-comment.sh", res.stderr)
            self.assertIn("scripts/test-echo.sh", res.stderr)

    def test_06_wrong_job_id_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n'
            '  job_a:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: scripts/test-a.sh\n'
            '  job_b:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: echo ok\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=["scripts/test-a.sh\tci:ci.yml:job_b\tdirect\tci\t-"],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("job 'job_b'", res.stderr)

    def test_07_env_gated_child_in_parent_script_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: scripts/ci/run-test scripts/check-parent.sh\n'
        )
        parent_body = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "scripts/ci/run-test scripts/test-real-child.sh\n"
            "if [[ ${QS_METAL_TESTS:-0} == 1 ]]; then\n"
            "  scripts/ci/run-test scripts/check-gated-child.sh\n"
            "fi\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/check-gated-child.sh\tci:ci.yml:gate\tscript:scripts/check-parent.sh\tmetal\t-",
                    "scripts/check-parent.sh\tci:ci.yml:gate\tdirect\tmetal\t-",
                    "scripts/test-real-child.sh\tci:ci.yml:gate\tscript:scripts/check-parent.sh\tmetal\t-",
                ],
                scripts={
                    "scripts/check-parent.sh": parent_body,
                    "scripts/test-real-child.sh": "#!/usr/bin/env bash\n",
                    "scripts/check-gated-child.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("check-gated-child.sh", res.stderr)
            self.assertNotIn("test-real-child.sh", res.stderr)

    def test_08_via_script_cycle_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: echo ok\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\tscript:scripts/test-b.sh\tci\t-",
                    "scripts/test-b.sh\tci:ci.yml:gate\tscript:scripts/test-a.sh\tci\t-",
                ],
                scripts={
                    "scripts/test-a.sh": "scripts/test-b.sh\n",
                    "scripts/test-b.sh": "scripts/test-a.sh\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("cycle in via script chain", res.stderr)

    def test_09_build_step_verification_catches_missing_step_or_build_zig_ref(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: zig build qsenv-test\n'
        )
        build_zig = (
            'const qsenv_test_step = b.step("qsenv-test", "qsenv");\n'
            'const check_env_names_cmd = b.addSystemCommand(&.{ "python3", "scripts/check-env.py" });\n'
            'qsenv_test_step.dependOn(&check_env_names_cmd.step);\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/check-env.py\tci:ci.yml:gate\tbuild:qsenv-test\tci\t-",
                    "scripts/test-unwired-step.sh\tci:ci.yml:gate\tbuild:missing-step\tci\t-",
                ],
                scripts={
                    "scripts/check-env.py": "#!/usr/bin/env python3\n",
                    "scripts/test-unwired-step.sh": "#!/usr/bin/env bash\n",
                },
                build_zig=build_zig,
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("missing-step", res.stderr)
            self.assertIn("dependOn chain does not reach", res.stderr)
            self.assertNotIn("check-env.py", res.stderr)

    def test_10_manual_requires_reason_and_dash_via(self) -> None:
        wf = 'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: echo ok\n'
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=["scripts/test-m.sh\tmanual\t-\tci\t-"],
                scripts={"scripts/test-m.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("must provide a non-empty reason", res.stderr)

    def test_11_duplicate_row_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: scripts/test-a.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-a.sh\tci:ci.yml:gate\tdirect\tci\t-",
                ],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("duplicate row", res.stderr)

    def test_12_checker_uses_only_qsyaml_no_pyyaml(self) -> None:
        src = CHECKER.read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"^\s*(?:import\s+yaml|from\s+yaml\b)", src, re.M),
            "check-gate-runners.py must parse workflows via qsyaml-to-json, not PyYAML",
        )

    def test_13_step_continue_on_error_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - continue-on-error: true\n'
            '        run: scripts/ci/run-test scripts/test-coe.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=["scripts/test-coe.sh\tci:ci.yml:gate\tdirect\tci\t-"],
                scripts={"scripts/test-coe.sh": "#!/usr/bin/env bash\n"},
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("scripts/test-coe.sh", res.stderr)

    def test_14_step_if_false_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - if: false\n'
            '        run: scripts/test-if-bool.sh\n'
            '      - if: ${{ false }}\n'
            '        run: scripts/test-if-expr.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-if-bool.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-if-expr.sh\tci:ci.yml:gate\tdirect\tci\t-",
                ],
                scripts={
                    "scripts/test-if-bool.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-if-expr.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("scripts/test-if-bool.sh", res.stderr)
            self.assertIn("scripts/test-if-expr.sh", res.stderr)

    def test_15_job_if_false_and_continue_on_error_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n'
            '  disabled_job:\n    if: false\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: scripts/test-job-false.sh\n'
            '  soft_job:\n    continue-on-error: true\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: scripts/test-job-coe.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-job-coe.sh\tci:ci.yml:soft_job\tdirect\tci\t-",
                    "scripts/test-job-false.sh\tci:ci.yml:disabled_job\tdirect\tci\t-",
                ],
                scripts={
                    "scripts/test-job-coe.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-job-false.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("scripts/test-job-false.sh", res.stderr)
            self.assertIn("scripts/test-job-coe.sh", res.stderr)

    def test_16_short_circuited_and_swallowed_calls_fail(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: |\n'
            '          scripts/check-parent.sh\n'
            '          scripts/test-wf-or-true.sh || true\n'
            '          [ -n "$X" ] && scripts/test-wf-and.sh\n'
        )
        parent_body = (
            "#!/usr/bin/env bash\n"
            'set -euo pipefail\n'
            '[ -n "$X" ] && scripts/test-child-and.sh\n'
            'scripts/test-child-or-true.sh || true\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/check-parent.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-child-and.sh\tci:ci.yml:gate\tscript:scripts/check-parent.sh\tci\t-",
                    "scripts/test-child-or-true.sh\tci:ci.yml:gate\tscript:scripts/check-parent.sh\tci\t-",
                    "scripts/test-wf-and.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-wf-or-true.sh\tci:ci.yml:gate\tdirect\tci\t-",
                ],
                scripts={
                    "scripts/check-parent.sh": parent_body,
                    "scripts/test-child-and.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-child-or-true.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-wf-and.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-wf-or-true.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            for name in (
                "scripts/test-child-and.sh",
                "scripts/test-child-or-true.sh",
                "scripts/test-wf-and.sh",
                "scripts/test-wf-or-true.sh",
            ):
                self.assertIn(name, res.stderr)
            self.assertNotIn("scripts/check-parent.sh)", res.stderr)

    def test_17_build_step_dependon_graph_enforced(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: zig build qsenv-test test\n'
        )
        # check-other.py is attached only to `other_step`; check-detached.py has no dependOn;
        # test-two-hop.sh is reached via test_step -> sub_step -> run_two_hop (2 hops).
        build_zig = (
            'const test_step = b.step("test", "all");\n'
            'const sub_step = b.step("sub", "sub");\n'
            'const qsenv_test_step = b.step("qsenv-test", "qsenv");\n'
            'const other_step = b.step("other", "other");\n'
            'const cmd_other = b.addSystemCommand(&.{ "python3", "scripts/check-other.py" });\n'
            'other_step.dependOn(&cmd_other.step);\n'
            'const cmd_detached = b.addSystemCommand(&.{ "python3", "scripts/check-detached.py" });\n'
            'const run_two_hop = b.addSystemCommand(&.{ "scripts/ci/run-test", "scripts/test-two-hop.sh" });\n'
            'sub_step.dependOn(&run_two_hop.step);\n'
            'test_step.dependOn(sub_step);\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/check-detached.py\tci:ci.yml:gate\tbuild:qsenv-test\tci\t-",
                    "scripts/check-other.py\tci:ci.yml:gate\tbuild:qsenv-test\tci\t-",
                    "scripts/test-two-hop.sh\tci:ci.yml:gate\tbuild:test\tci\t-",
                ],
                scripts={
                    "scripts/check-detached.py": "#!/usr/bin/env python3\n",
                    "scripts/check-other.py": "#!/usr/bin/env python3\n",
                    "scripts/test-two-hop.sh": "#!/usr/bin/env bash\n",
                },
                build_zig=build_zig,
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("scripts/check-detached.py", res.stderr)
            self.assertIn("scripts/check-other.py", res.stderr)
            self.assertNotIn("scripts/test-two-hop.sh", res.stderr)

    def test_18_unsorted_table_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: |\n'
            '          scripts/test-a.sh\n'
            '          scripts/test-b.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-b.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-a.sh\tci:ci.yml:gate\tdirect\tci\t-",
                ],
                scripts={
                    "scripts/test-a.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-b.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("table must be sorted by script", res.stderr)

    def test_19_symlink_script_fails(self) -> None:
        wf = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: |\n'
            '          scripts/test-a.sh\n'
            '          scripts/test-link.sh\n'
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf,
                table_rows=[
                    "scripts/test-a.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-link.sh\tci:ci.yml:gate\tdirect\tci\t-",
                ],
                scripts={"scripts/test-a.sh": "#!/usr/bin/env bash\n"},
            )
            (root / "scripts" / "test-link.sh").symlink_to("test-a.sh")
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("must not be a symlink", res.stderr)

    def test_20_parent_exit_and_cli_flag_args_checked(self) -> None:
        wf_flag = (
            'name: CI\n"on": push\njobs:\n  gate:\n    runs-on: ubuntu-24.04\n    steps:\n'
            '      - run: |\n'
            '          scripts/check-parent.sh --print-status\n'
            '          scripts/check-exiter.sh\n'
        )
        parent_body = (
            "#!/usr/bin/env bash\n"
            'if [[ ${1:-} == "--print-status" ]]; then\n'
            '  echo status\n'
            'else\n'
            '  scripts/test-else-child.sh\n'
            'fi\n'
        )
        exiter_body = (
            "#!/usr/bin/env bash\n"
            "exit 0\n"
            "scripts/test-after-exit.sh\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(
                pathlib.Path(td),
                workflow_text=wf_flag,
                table_rows=[
                    "scripts/check-exiter.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/check-parent.sh\tci:ci.yml:gate\tdirect\tci\t-",
                    "scripts/test-after-exit.sh\tci:ci.yml:gate\tscript:scripts/check-exiter.sh\tci\t-",
                    "scripts/test-else-child.sh\tci:ci.yml:gate\tscript:scripts/check-parent.sh\tci\t-",
                ],
                scripts={
                    "scripts/check-exiter.sh": exiter_body,
                    "scripts/check-parent.sh": parent_body,
                    "scripts/test-after-exit.sh": "#!/usr/bin/env bash\n",
                    "scripts/test-else-child.sh": "#!/usr/bin/env bash\n",
                },
            )
            res = self.run_checker(root)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("scripts/test-after-exit.sh", res.stderr)
            self.assertIn("scripts/test-else-child.sh", res.stderr)


if __name__ == "__main__":
    unittest.main()
