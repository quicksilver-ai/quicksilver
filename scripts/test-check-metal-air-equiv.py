#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-tests and negative controls for scripts/check-metal-air-equiv.py (#922)."""
from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "check-metal-air-equiv.py"


def _make_mock_xcrun(bin_dir: Path) -> None:
    """Install a mock xcrun/metal pair that reflects math-mode flags into LLVM IR."""
    metal = bin_dir / "mock-metal"
    metal.write_text(
        """#!/usr/bin/env python3
import hashlib, sys
args = sys.argv[1:]
if "--version" in args:
    print("Apple metal version 32023.922.4 (mock)")
    sys.exit(0)
out_idx = args.index("-o") + 1
out_path = args[out_idx]
src_path = args[out_idx - 2]
src = open(src_path, "r", encoding="utf-8").read()
contract_on = "-DQS_FP_CONTRACT_ON=1" in args
fast_math = "-DQS_FAST_MATH=1" in args
op = "llvm.fmuladd.f32" if contract_on else "fmul_fadd"
if fast_math:
    op += "_fast"
digest = hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]
ir = (
    'target datalayout = "e-p:64:64:64"\\n'
    'target triple = "air64-apple-macosx15.0.0"\\n'
    f'define void @mock_helper() #0 {{\\n  ; op={op}\\n  ret void\\n}}\\n'
    f'define void @mock_kernel() #0 {{\\n  call void @mock_helper()\\n  ; src={digest}\\n  ret void\\n}}\\n'
    'attributes #0 = { nounwind }\\n'
    '!air.kernel = !{!0}\\n'
    '!0 = !{void ()* @mock_kernel, !1}\\n'
    '!1 = !{}\\n'
)
with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(ir)
""",
        encoding="utf-8",
    )
    metal.chmod(metal.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    xcrun = bin_dir / "xcrun"
    xcrun.write_text(
        f"""#!/usr/bin/env python3
import sys
args = sys.argv[1:]
if "--find" in args and "metal" in args:
    print({str(metal)!r})
    sys.exit(0)
if "--show-sdk-path" in args:
    print("/mock/sdk")
    sys.exit(0)
sys.exit(1)
""",
        encoding="utf-8",
    )
    xcrun.chmod(xcrun.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class TestCheckMetalAirEquiv(unittest.TestCase):
    def test_mock_positive_and_negative_control(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_air_equiv_") as td:
            bin_dir = Path(td)
            _make_mock_xcrun(bin_dir)
            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"

            # Positive control: HEAD vs HEAD with identical mode passes (rc=0).
            ok = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo",
                    str(REPO_ROOT),
                    "--base",
                    "HEAD",
                    "--cand",
                    "HEAD",
                    "--unit",
                    "kg_ops_sdpa",
                    "--use-xcrun",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertIn("1/1 kernel-mode pairs IDENTICAL", ok.stdout)

            # Negative control: overriding kg_ops_sdpa from mlx_safe -> precise MUST fail (rc=1).
            bad = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo",
                    str(REPO_ROOT),
                    "--base",
                    "HEAD",
                    "--cand",
                    "HEAD",
                    "--unit",
                    "kg_ops_sdpa",
                    "--override-cand-mode",
                    "kg_ops_sdpa=precise",
                    "--use-xcrun",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
            self.assertIn("0/1 kernel-mode pairs IDENTICAL", bad.stdout)
            self.assertIn("DIFF", bad.stdout)


if __name__ == "__main__":
    unittest.main()
