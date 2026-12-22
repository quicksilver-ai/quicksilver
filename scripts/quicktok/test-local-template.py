#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Optional local chat-template verification harness for `packages/quicktok`.

Reads a local unmodified Jinja2 template path from `QUICKTOK_LOCAL_TEMPLATE`.
When `QUICKTOK_LOCAL_TEMPLATE` is unset, prints a clear SKIP message and exits 0.

Optional environment variables:
  QUICKTOK_GOLDEN_DRIVER     Path to `quicktok-golden-driver` (default: zig-out/bin/quicktok-golden-driver)
  QUICKTOK_LOCAL_WORKLOADS   Colon-separated OpenAI chat-request JSON files to normalize & render
  QUICKTOK_LOCAL_REF_TEMPLATE Optional reference template to assert byte-identical rendered output
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile


def call_driver(proc: subprocess.Popen[str], payload: dict) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("quicktok-golden-driver closed stdout unexpectedly")
    return json.loads(line)


def main() -> int:
    tpl_path = os.environ.get("QUICKTOK_LOCAL_TEMPLATE", "").strip()
    if not tpl_path:
        print("SKIP: QUICKTOK_LOCAL_TEMPLATE is unset (set it to a local .jinja template to run this optional test)")
        return 0

    if not os.path.isfile(tpl_path):
        print(f"FAIL: QUICKTOK_LOCAL_TEMPLATE does not exist: {tpl_path}", file=sys.stderr)
        return 1

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    driver = os.environ.get(
        "QUICKTOK_GOLDEN_DRIVER",
        os.path.join(repo_root, "zig-out", "bin", "quicktok-golden-driver"),
    )
    if not os.path.isfile(driver) or not os.access(driver, os.X_OK):
        print(f"FAIL: quicktok-golden-driver not found or not executable: {driver}", file=sys.stderr)
        print("Build it first with: zig build quicktok-golden-driver", file=sys.stderr)
        return 1

    ref_tpl_path = os.environ.get("QUICKTOK_LOCAL_REF_TEMPLATE", "").strip()
    if ref_tpl_path and not os.path.isfile(ref_tpl_path):
        print(f"FAIL: QUICKTOK_LOCAL_REF_TEMPLATE does not exist: {ref_tpl_path}", file=sys.stderr)
        return 1

    workloads_env = os.environ.get("QUICKTOK_LOCAL_WORKLOADS", "").strip()
    workload_paths = [p for p in workloads_env.split(":") if p] if workloads_env else []
    for wp in workload_paths:
        if not os.path.isfile(wp):
            print(f"FAIL: workload file does not exist: {wp}", file=sys.stderr)
            return 1

    requests: list[tuple[str, str]] = []
    for wp in workload_paths:
        with open(wp, "r", encoding="utf-8") as fh:
            requests.append((os.path.basename(wp), fh.read()))
    # Always exercise a multi-turn assistant message (hits {% generation %} blocks when present).
    requests.append((
        "synthetic_multiturn",
        json.dumps({
            "messages": [
                {"role": "user", "content": "First turn"},
                {"role": "assistant", "content": "Answer.", "reasoning_content": "Step."},
                {"role": "user", "content": "Second turn"},
            ],
            "chat_template_kwargs": {"enable_thinking": True},
        }),
    ))

    with tempfile.TemporaryDirectory(prefix="quicktok-local-tpl-") as td:
        orig_dir = os.path.join(td, "orig")
        os.makedirs(orig_dir)
        shutil.copyfile(tpl_path, os.path.join(orig_dir, "chat_template.jinja"))

        ref_dir = None
        if ref_tpl_path:
            ref_dir = os.path.join(td, "ref")
            os.makedirs(ref_dir)
            shutil.copyfile(ref_tpl_path, os.path.join(ref_dir, "chat_template.jinja"))

        proc = subprocess.Popen(
            [driver],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for name, raw_req in requests:
                nr = call_driver(proc, {"op": "normalize", "raw_request": raw_req})
                if not nr.get("ok"):
                    print(f"FAIL normalize {name}: {nr}", file=sys.stderr)
                    return 1
                norm = nr["normalized"]

                op_o = call_driver(proc, {"op": "open_template", "model_dir": orig_dir, "variant": None})
                if not op_o.get("ok"):
                    print(f"FAIL open_template(orig) {name}: {op_o}", file=sys.stderr)
                    return 1
                ro = call_driver(proc, {"op": "render", "normalized_request": norm, "now_unix": 1700000000})
                if not ro.get("ok"):
                    print(f"FAIL render(orig) {name}: {ro}", file=sys.stderr)
                    return 1
                rendered = ro["rendered"]
                sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]

                if ref_dir is not None:
                    op_r = call_driver(proc, {"op": "open_template", "model_dir": ref_dir, "variant": None})
                    if not op_r.get("ok"):
                        print(f"FAIL open_template(ref) {name}: {op_r}", file=sys.stderr)
                        return 1
                    rr = call_driver(proc, {"op": "render", "normalized_request": norm, "now_unix": 1700000000})
                    if not rr.get("ok"):
                        print(f"FAIL render(ref) {name}: {rr}", file=sys.stderr)
                        return 1
                    if rendered != rr["rendered"]:
                        print(f"FAIL {name}: rendered output differs from QUICKTOK_LOCAL_REF_TEMPLATE", file=sys.stderr)
                        return 1
                    print(f"PASS {name}: rendered byte-identical to ref ({len(rendered.encode('utf-8'))} bytes, sha256={sha})")
                else:
                    print(f"PASS {name}: rendered ({len(rendered.encode('utf-8'))} bytes, sha256={sha})")
        finally:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
