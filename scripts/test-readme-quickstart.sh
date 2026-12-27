#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs the "Quickstart" section of README.md from start to end, as a new user on a Mac would.
# The README is the only copy of the steps: this script reads them from the README of the commit
# under test and runs them in a fresh HOME with a fresh Zig cache. The headless line of the README
# (`qpk approve ... && qpk install --allow-builds`) replaces its interactive `qpk install`.
#
# The commit must be on GitHub, because `backend:metal` fetches quickmetal at the commit that qpk
# was built from. It needs macOS with the pinned Metal compiler, Zig 0.17.1 on PATH and network.
#
# Usage: scripts/ci/run-test scripts/test-readme-quickstart.sh <40-hex commit> [NEW_EVIDENCE_DIR]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
qs_run_python_block python3 -I - "$@" <<'PY'
import os, platform, re, signal, subprocess, sys, tempfile, threading, time
from pathlib import Path

REPO_URL = "https://github.com/quicksilver-ai/quicksilver.git"
RUN_LIMIT_S = 3 * 3600

def fail(message):
    raise SystemExit("test-readme-quickstart: FAIL: " + message)

if len(sys.argv) not in (2, 3) or not re.fullmatch(r"[0-9a-f]{40}", sys.argv[1]):
    fail("usage: test-readme-quickstart.sh <40-hex commit> [NEW_EVIDENCE_DIR]")
if platform.system() != "Darwin":
    fail("the quickstart needs macOS with the pinned Metal compiler")
commit = sys.argv[1]
if len(sys.argv) == 3:
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=False)
else:
    out = Path(tempfile.mkdtemp(prefix="qs-readme-quickstart-")).resolve()
print("Quickstart evidence:", out, flush=True)
transcript = out / "transcript.txt"

def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, stdin=subprocess.DEVNULL,
                   env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1"))

# A checkout of exactly this commit, fetched from GitHub: this also proves that GitHub has it.
src = out / "quicksilver"
src.mkdir()
git("init", "-q", cwd=src)
git("fetch", "-q", "--depth", "1", REPO_URL, commit, cwd=src)
git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=src)
head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, check=True,
                      capture_output=True, text=True).stdout.strip()
if head != commit:
    fail(f"checkout is at {head}, not {commit}")

def quickstart_blocks(readme):
    lines = readme.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("## Quickstart")]
    if len(starts) != 1:
        fail(f"README.md has {len(starts)} '## Quickstart' headings, expected 1")
    blocks, block = [], None
    for line in lines[starts[0] + 1:]:
        if line.startswith("## "):
            break
        if block is None and line.strip() == "```sh":
            block = []
        elif block is not None and line.strip() == "```":
            blocks.append(block)
            block = None
        elif block is not None:
            block.append(line)
    if block is not None or len(blocks) != 2:
        fail(f"the Quickstart section has {len(blocks)} closed sh blocks, expected 2 (build, project)")
    return blocks

build, project = quickstart_blocks((src / "README.md").read_text())
headless = [i for i, line in enumerate(project) if re.match(r"#\s*qpk approve .*--allow-builds", line)]
interactive = [i for i, line in enumerate(project) if re.match(r"qpk install(\s+#.*)?$", line)]
if len(headless) != 1 or len(interactive) != 1:
    fail("the project block needs one '# qpk approve ... --allow-builds' line and one plain 'qpk install' line")
project[interactive[0]] = re.sub(r"^#\s*", "", project[headless[0]])
del project[headless[0]]

script = out / "quickstart.sh"
# The README names the toolchain check in its text, not in a block, so it runs first here.
toolchain_check = "bash scripts/ci/fetch-pinned.sh --verify metal-toolchain"
script.write_text("set -euxo pipefail\n" + "\n".join([toolchain_check, *build, *project]) + "\n")

home = out / "home"
home.mkdir()
env = {k: v for k, v in os.environ.items()
       if k != "ZDOTDIR" and not k.startswith(("XDG_", "QPK_", "QUICKPACK_", "QUICKDEVICE_", "QUICKSILVER_", "QSRV_", "QS_"))}
env.update(HOME=str(home), ZIG_GLOBAL_CACHE_DIR=str(out / "zig-cache"), LC_ALL="C",
           GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", QPK_NO_MODIFY_PATH="1")

def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

def stop_on_term(signum, frame):
    raise SystemExit(f"test-readme-quickstart: stopped by signal {signum}")

signal.signal(signal.SIGTERM, stop_on_term)
with transcript.open("w", buffering=1) as log:
    proc = subprocess.Popen(["bash", str(script)], cwd=src, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    watchdog = threading.Timer(RUN_LIMIT_S, kill_group, (proc,))
    watchdog.start()
    started = time.monotonic()
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(f"{time.monotonic() - started:8.1f}s {line}")
        rc = proc.wait()
    finally:
        watchdog.cancel()
        kill_group(proc)
if rc != 0:
    fail(f"a quickstart step exited {rc}; the step is the last '+' line in {transcript}")

app = out / "my-llm-app"
plugin = app / ".quickpack" / "backends" / "libquickmetal.dylib"
lock = app / "quickpack.lock"
if not plugin.is_file():
    fail(f"{plugin} is missing after the install")
if not lock.is_file():
    fail(f"{lock} is missing after the install")
lock_text = lock.read_text()
if commit not in lock_text:
    fail(f"quickpack.lock does not pin quickmetal at the commit under test {commit}")
if "turbonax" not in lock_text:
    fail("quickpack.lock has no turbonax entry")
print("test-readme-quickstart: PASS", commit, flush=True)
PY
