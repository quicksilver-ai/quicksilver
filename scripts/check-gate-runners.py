#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed self-check for scripts/gate-runners.tsv (Area 9 Owner R, #469).

Verifies that every gate script under scripts/ (matching test-* or check-*,
excluding sourced helper scripts/ci/test-lib.sh) is declared in
scripts/gate-runners.tsv and that every ci:<workflow>:<job> entry is actually
invoked as an unconditional command in that job's run: steps (directly, via a
verified parent ci: script, or via a zig build <step> whose dependOn chain
reaches the script's addSystemCommand in build.zig).

Workflow YAML files are parsed exclusively through qsyaml-to-json so the
repository keeps a single YAML parser.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys

REPO_ROOT_DEFAULT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_HEADER = "script\trunner\tvia\towner\treason"
NON_GATE_LIBRARIES = frozenset({"scripts/ci/test-lib.sh"})

QSYAML_SOURCES = (
    "packages/qsyaml/src/qsyaml.zig",
    "packages/qsyaml/src/json_cli.zig",
    "packages/qsyaml/build.zig",
)

# Command wrappers that execute their target script argument as a command.
RUNNER_WRAPPERS = frozenset({
    "bash",
    "sh",
    "python3",
    "python",
    "ruby",
    "env",
    "exec",
    "time",
    "scripts/ci/run-test",
})

ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
HEREDOC_START_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
FUNC_START_RE = re.compile(r"^\s*(?:function\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\(\s*\)\s*\{\s*$")
IF_START_RE = re.compile(r"^\s*if\b")
ELIF_RE = re.compile(r"^\s*elif\b")
ELSE_RE = re.compile(r"^\s*else\b")
FI_RE = re.compile(r"^\s*fi\b")
# Matches exact CLI flag dispatch like: if [[ ${1:-} == "--print-status" ]]; then
CLI_FLAG_EQ_RE = re.compile(
    r"""\$\{?1(?::-)?\}?\s*(?:==|=)\s*["']([^"'\s]+)["']"""
)
EXPR_WRAP_RE = re.compile(r"^\$\{\{(.*)\}\}$", re.S)

BUILD_STEP_ASSIGN_RE = re.compile(r"""\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*b\.step\(\s*"([^"]+)""")
BUILD_STEP_INLINE_DEP_RE = re.compile(
    r"""\bb\.step\(\s*"([^"]+)"[^)]*\)\s*\.dependOn\(\s*&?([A-Za-z_][A-Za-z0-9_]*)(?:\.step)?\s*\)"""
)
BUILD_DEPEND_ON_RE = re.compile(
    r"""\b([A-Za-z_][A-Za-z0-9_]*)\.dependOn\(\s*&?([A-Za-z_][A-Za-z0-9_]*)(?:\.step)?\s*\)"""
)
BUILD_SYS_CMD_RE = re.compile(r"""\bconst\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*b\.addSystemCommand\(""")


def resolve_qsyaml_bin(repo_root: pathlib.Path, explicit_bin: str | None) -> pathlib.Path:
    if explicit_bin:
        p = pathlib.Path(explicit_bin)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise RuntimeError(f"qsyaml-to-json binary missing or not executable: {explicit_bin}")
        return p

    default_bin = repo_root / "zig-out" / "bin" / "qsyaml-to-json"
    fresh = default_bin.is_file() and os.access(default_bin, os.X_OK)
    if fresh:
        bin_mtime = default_bin.stat().st_mtime
        for rel in QSYAML_SOURCES:
            src = repo_root / rel
            if src.exists() and src.stat().st_mtime > bin_mtime:
                fresh = False
                break
    if fresh:
        return default_bin

    try:
        res = subprocess.run(
            ["zig", "build", "qsyaml-to-json", "-Dprecompile-metal=false"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise RuntimeError(f"cannot build qsyaml-to-json: {exc}") from exc
    if res.returncode != 0 or not (default_bin.is_file() and os.access(default_bin, os.X_OK)):
        detail = res.stderr.strip() or f"zig build qsyaml-to-json exited {res.returncode}"
        raise RuntimeError(f"cannot build qsyaml-to-json: {detail}")
    return default_bin


def parse_workflow_yaml(qsyaml_bin: pathlib.Path, wf_path: pathlib.Path) -> dict:
    res = subprocess.run(
        [str(qsyaml_bin)],
        input=wf_path.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = res.stderr.strip() or f"qsyaml-to-json exited {res.returncode}"
        raise RuntimeError(f"{wf_path}: {detail}")
    doc = json.loads(res.stdout)
    if not isinstance(doc, dict):
        raise RuntimeError(f"{wf_path}: workflow root must be a mapping")
    return doc


def unwrap_expr(val: str) -> str:
    s = val.strip()
    m = EXPR_WRAP_RE.match(s)
    if m:
        s = m.group(1).strip()
    return s


def is_disabled_by_if(val: object) -> bool:
    """Return True when a job or step `if:` is a constant false."""
    if val is None:
        return False
    if isinstance(val, bool):
        return not val
    if isinstance(val, (int, float)):
        return val == 0
    if isinstance(val, str):
        inner = unwrap_expr(val).lower()
        return inner in ("false", "0", "!true", "''", '""')
    return False


def is_continue_on_error(val: object) -> bool:
    """Return True when `continue-on-error` is enabled or non-constant-false (fail closed)."""
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        inner = unwrap_expr(val).lower()
        return inner != "false"
    return True


def normalize_script_token(tok: str) -> str:
    s = tok.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1]
    for prefix in (
        "$GITHUB_WORKSPACE/",
        "${GITHUB_WORKSPACE}/",
        "$PWD/",
        "${PWD}/",
        "$ROOT/",
        "${ROOT}/",
        "./",
    ):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def split_shell_commands(line: str) -> list[tuple[list[str], str | None, str | None]]:
    """Split a logical shell line into (tokens, prev_op, next_op), ignoring comments."""
    try:
        lex = shlex.shlex(line, posix=True)
        lex.whitespace_split = True
        lex.commenters = "#"
        tokens = list(lex)
    except ValueError:
        stripped = re.sub(r"(^|\s)#.*$", "", line).strip()
        if not stripped:
            return []
        tokens = stripped.split()

    raw_cmds: list[list[str]] = []
    ops: list[str] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in ("&&", "||", ";", "|"):
            if cur:
                raw_cmds.append(cur)
                ops.append(tok)
                cur = []
        else:
            cur.append(tok)
    if cur:
        raw_cmds.append(cur)

    result: list[tuple[list[str], str | None, str | None]] = []
    for idx, cmd in enumerate(raw_cmds):
        prev_op = ops[idx - 1] if idx > 0 else None
        next_op = ops[idx] if idx < len(ops) else None
        result.append((cmd, prev_op, next_op))
    return result


def extract_invoked_command(tokens: list[str]) -> tuple[str | None, list[str]]:
    """Return (invoked_script_or_cmd, remaining_args) after stripping env assignments and wrappers."""
    i = 0
    while i < len(tokens) and ENV_ASSIGN_RE.match(tokens[i]):
        i += 1
    if i >= len(tokens):
        return None, []

    while i < len(tokens):
        norm = normalize_script_token(tokens[i])
        if norm in RUNNER_WRAPPERS:
            i += 1
            while i < len(tokens) and tokens[i].startswith("-") and tokens[i] != "--":
                i += 1
            if i < len(tokens) and tokens[i] == "--":
                i += 1
            while i < len(tokens) and ENV_ASSIGN_RE.match(tokens[i]):
                i += 1
            continue
        return norm, tokens[i + 1:]
    return None, []


def join_continuations(text: str) -> list[str]:
    out: list[str] = []
    buf = ""
    for raw in text.splitlines():
        if buf:
            line = buf + " " + raw.lstrip()
            buf = ""
        else:
            line = raw
        if line.rstrip().endswith("\\") and not line.lstrip().startswith("#"):
            buf = line.rstrip()[:-1]
        else:
            out.append(line)
    if buf:
        out.append(buf)
    return out


def collect_shell_invocations(
    text: str,
    *,
    allow_conditionals: bool,
    caller_args_list: list[list[str]] | None = None,
) -> tuple[dict[str, list[list[str]]], set[str]]:
    """Return ({invoked_script: [args, ...]}, zig_build_steps) from a shell script or run: block.

    A command counts only when it is not short-circuited (prev_op in (None, ';'))
    and its exit status is not swallowed (next_op not in ('||', '|')).

    When allow_conditionals is False (parent gate scripts), commands inside shell
    functions, heredocs, conditional `if` blocks, or after an unconditional `exit`
    are excluded. For an exact `$1 == "<flag>"` dispatch, the `else` branch counts
    only if `caller_args_list` contains at least one workflow invocation whose
    first argument is not `<flag>`.
    """
    scripts: dict[str, list[list[str]]] = {}
    zig_steps: set[str] = set()
    heredoc_end: str | None = None
    in_func = False
    brace_depth = 0
    # Each frame is (cli_flag_val_or_None, branch_is_unconditional)
    if_stack: list[tuple[str | None, bool]] = []

    for line in join_continuations(text):
        stripped = line.strip()
        if heredoc_end is not None:
            if stripped == heredoc_end:
                heredoc_end = None
            continue

        if not stripped or stripped.startswith("#"):
            continue

        if not allow_conditionals:
            if in_func:
                if stripped == "}":
                    in_func = False
                continue
            if FUNC_START_RE.match(line):
                in_func = True
                continue
            if brace_depth > 0:
                if stripped.endswith("{"):
                    brace_depth += 1
                if stripped == "}" or stripped.startswith("}"):
                    brace_depth -= 1
                continue
            if stripped.endswith("{") and ("||" in stripped or "&&" in stripped):
                brace_depth += 1
                continue

        hd_match = HEREDOC_START_RE.search(line)
        next_heredoc = hd_match.group(2) if hd_match else None

        if not allow_conditionals:
            if IF_START_RE.match(line):
                m_flag = CLI_FLAG_EQ_RE.search(line)
                flag_val = m_flag.group(1) if m_flag else None
                if_stack.append((flag_val, False))
                if FI_RE.search(line):
                    if_stack.pop()
                if next_heredoc:
                    heredoc_end = next_heredoc
                continue
            if ELIF_RE.match(line) and if_stack:
                if_stack[-1] = (None, False)
                if next_heredoc:
                    heredoc_end = next_heredoc
                continue
            if ELSE_RE.match(line) and if_stack:
                flag_val, _ = if_stack[-1]
                else_ok = False
                if flag_val is not None and caller_args_list:
                    else_ok = any(
                        (not cargs) or normalize_script_token(cargs[0]) != flag_val
                        for cargs in caller_args_list
                    )
                if_stack[-1] = (flag_val, else_ok)
                if next_heredoc:
                    heredoc_end = next_heredoc
                continue
            if FI_RE.match(line) and if_stack:
                if_stack.pop()
                if next_heredoc:
                    heredoc_end = next_heredoc
                continue

        unconditional = allow_conditionals or all(ok for _, ok in if_stack)
        if unconditional:
            for cmd_tokens, prev_op, next_op in split_shell_commands(line):
                # Reject short-circuited (`&&`/`||`/`|`) and error-swallowed (`|| true`) calls.
                if prev_op not in (None, ";"):
                    continue
                if next_op in ("||", "|"):
                    continue
                cmd, args = extract_invoked_command(cmd_tokens)
                if not cmd:
                    continue
                if not allow_conditionals and cmd == "exit":
                    return scripts, zig_steps
                if cmd.startswith("scripts/"):
                    scripts.setdefault(cmd, []).append(args)
                elif cmd == "zig" and args and args[0] == "build":
                    for a in args[1:]:
                        if a.startswith("-"):
                            continue
                        zig_steps.add(a)

        if next_heredoc:
            heredoc_end = next_heredoc

    return scripts, zig_steps


def discover_gate_scripts(repo_root: pathlib.Path) -> list[str]:
    scripts_dir = repo_root / "scripts"
    found: list[str] = []
    if not scripts_dir.is_dir():
        return found
    for path in scripts_dir.rglob("*"):
        if "__pycache__" in path.parts:
            continue
        if not (path.is_file() or path.is_symlink()):
            continue
        if path.suffix in (".pyc", ".pyo"):
            continue
        name = path.name
        if not (name.startswith("test-") or name.startswith("check-")):
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel in NON_GATE_LIBRARIES:
            continue
        found.append(rel)
    return sorted(found)


def parse_build_zig_graph(
    build_zig_text: str,
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    """Parse b.step bindings, dependOn edges, and addSystemCommand script bindings from build.zig.

    Returns (step_name_to_vars, var_depend_edges, script_to_cmd_vars).
    """
    code_lines = [line.split("//", 1)[0] for line in build_zig_text.splitlines()]
    code = "\n".join(code_lines)

    step_name_to_vars: dict[str, set[str]] = {}
    edges: dict[str, set[str]] = {}
    script_to_cmd_vars: dict[str, set[str]] = {}

    for m in BUILD_STEP_ASSIGN_RE.finditer(code):
        var_name, step_name = m.group(1), m.group(2)
        step_name_to_vars.setdefault(step_name, set()).add(var_name)

    for m in BUILD_STEP_INLINE_DEP_RE.finditer(code):
        step_name, child_var = m.group(1), m.group(2)
        synth = f"__step__:{step_name}"
        step_name_to_vars.setdefault(step_name, set()).add(synth)
        edges.setdefault(synth, set()).add(child_var)

    for m in BUILD_DEPEND_ON_RE.finditer(code):
        parent_var, child_var = m.group(1), m.group(2)
        edges.setdefault(parent_var, set()).add(child_var)

    # Match `const <var> = b.addSystemCommand(...);` statements (single or multi-line).
    for m in BUILD_SYS_CMD_RE.finditer(code):
        cmd_var = m.group(1)
        stmt_end = code.find(");", m.end())
        if stmt_end == -1:
            continue
        stmt = code[m.start():stmt_end + 2]
        for sm in re.finditer(r'"(scripts/[^"]+)"', stmt):
            script_to_cmd_vars.setdefault(sm.group(1), set()).add(cmd_var)

    return step_name_to_vars, edges, script_to_cmd_vars


def build_zig_step_reaches_script(
    build_graph: tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]],
    step_name: str,
    script: str,
) -> bool:
    step_name_to_vars, edges, script_to_cmd_vars = build_graph
    roots = step_name_to_vars.get(step_name)
    targets = script_to_cmd_vars.get(script)
    if not roots or not targets:
        return False

    seen: set[str] = set(roots)
    q: deque[str] = deque(roots)
    while q:
        cur = q.popleft()
        if cur in targets:
            return True
        for nxt in edges.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def parse_table(table_path: pathlib.Path, errs: list[str]) -> list[tuple[int, str, str, str, str, str]]:
    if not table_path.is_file():
        errs.append(f"{table_path}: missing gate-runners table")
        return []
    rows: list[tuple[int, str, str, str, str, str]] = []
    header_seen = False
    for line_no, raw in enumerate(table_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not header_seen:
            header_seen = True
            if raw != EXPECTED_HEADER:
                errs.append(f"{table_path}:{line_no}: expected header {EXPECTED_HEADER!r}, got {raw!r}")
            continue
        cols = raw.split("\t")
        if len(cols) != 5 or any(not c.strip() for c in cols):
            errs.append(f"{table_path}:{line_no}: expected 5 non-empty tab-separated columns: {raw!r}")
            continue
        rows.append((line_no, cols[0], cols[1], cols[2], cols[3], cols[4]))
    if not header_seen:
        errs.append(f"{table_path}: empty table (missing header)")
    return rows


def check_repo(
    repo_root: pathlib.Path,
    table_path: pathlib.Path,
    qsyaml_bin: pathlib.Path,
) -> tuple[list[str], int]:
    errs: list[str] = []
    rows = parse_table(table_path, errs)
    by_script: dict[str, tuple[int, str, str, str, str]] = {}
    prev_script: str | None = None

    for line_no, script, runner, via, owner, reason in rows:
        if script in by_script:
            errs.append(f"{table_path}:{line_no}: duplicate row for {script!r}")
            continue
        if prev_script is not None and script < prev_script:
            errs.append(f"{table_path}:{line_no}: table must be sorted by script ({script!r} after {prev_script!r})")
        prev_script = script
        by_script[script] = (line_no, runner, via, owner, reason)

        full = repo_root / script
        if full.is_symlink():
            errs.append(f"{table_path}:{line_no}: {script!r} must not be a symlink")
        elif not full.is_file():
            errs.append(f"{table_path}:{line_no}: stale row, script does not exist: {script!r}")

    discovered = discover_gate_scripts(repo_root)
    for script in discovered:
        if script not in by_script:
            errs.append(f"{table_path}: unlisted gate script {script!r} (add a row to scripts/gate-runners.tsv)")

    wf_cache: dict[str, dict | None] = {}
    job_invocations_cache: dict[tuple[str, str], tuple[dict[str, list[list[str]]], set[str]] | None] = {}

    def get_job_invocations(
        wf_name: str, job_id: str, ctx: str
    ) -> tuple[dict[str, list[list[str]]], set[str]] | None:
        key = (wf_name, job_id)
        if key in job_invocations_cache:
            return job_invocations_cache[key]
        if wf_name not in wf_cache:
            wf_path = repo_root / ".github" / "workflows" / wf_name
            if not wf_path.is_file() or wf_path.is_symlink():
                errs.append(f"{ctx}: workflow file not found: .github/workflows/{wf_name}")
                wf_cache[wf_name] = None
            else:
                try:
                    wf_cache[wf_name] = parse_workflow_yaml(qsyaml_bin, wf_path)
                except RuntimeError as exc:
                    errs.append(f"{ctx}: {exc}")
                    wf_cache[wf_name] = None
        doc = wf_cache[wf_name]
        if doc is None:
            job_invocations_cache[key] = None
            return None
        jobs = doc.get("jobs")
        if not isinstance(jobs, dict) or job_id not in jobs or not isinstance(jobs[job_id], dict):
            errs.append(f"{ctx}: job {job_id!r} not found in .github/workflows/{wf_name}")
            job_invocations_cache[key] = None
            return None
        job = jobs[job_id]
        steps = job.get("steps")
        if not isinstance(steps, list):
            errs.append(f"{ctx}: job {job_id!r} in .github/workflows/{wf_name} has no steps list")
            job_invocations_cache[key] = None
            return None

        all_scripts: dict[str, list[list[str]]] = {}
        all_zig_steps: set[str] = set()
        if not is_disabled_by_if(job.get("if")) and not is_continue_on_error(job.get("continue-on-error")):
            for step in steps:
                if not isinstance(step, dict):
                    continue
                if is_disabled_by_if(step.get("if")) or is_continue_on_error(step.get("continue-on-error")):
                    continue
                run_val = step.get("run")
                if isinstance(run_val, str):
                    s_map, z_set = collect_shell_invocations(run_val, allow_conditionals=True)
                    for sc, arg_lists in s_map.items():
                        all_scripts.setdefault(sc, []).extend(arg_lists)
                    all_zig_steps.update(z_set)
        job_invocations_cache[key] = (all_scripts, all_zig_steps)
        return job_invocations_cache[key]

    parent_invocations_cache: dict[tuple[str, str], dict[str, list[list[str]]]] = {}

    def get_parent_invocations(
        parent_script: str, runner: str, caller_args_list: list[list[str]]
    ) -> dict[str, list[list[str]]]:
        key = (parent_script, runner)
        if key not in parent_invocations_cache:
            p = repo_root / parent_script
            if p.is_file() and not p.is_symlink():
                s_map, _ = collect_shell_invocations(
                    p.read_text(encoding="utf-8"),
                    allow_conditionals=False,
                    caller_args_list=caller_args_list,
                )
                parent_invocations_cache[key] = s_map
            else:
                parent_invocations_cache[key] = {}
        return parent_invocations_cache[key]

    build_zig_path = repo_root / "build.zig"
    build_zig_text = build_zig_path.read_text(encoding="utf-8") if build_zig_path.is_file() else ""
    build_graph = parse_build_zig_graph(build_zig_text)

    # Memoize verified ci: rows -> (ok, caller_args_list)
    verified: dict[str, tuple[bool, list[list[str]]]] = {}

    def verify_row(script: str, visiting: set[str]) -> tuple[bool, list[list[str]]]:
        if script in verified:
            return verified[script]
        line_no, runner, via, _owner, reason = by_script[script]
        ctx = f"{table_path}:{line_no} ({script})"

        if runner in ("manual", "box-queue"):
            ok = True
            if via != "-":
                errs.append(f"{ctx}: {runner} row must set via to '-', got {via!r}")
                ok = False
            if reason == "-":
                errs.append(f"{ctx}: {runner} row must provide a non-empty reason (not '-')")
                ok = False
            verified[script] = (ok, [])
            return verified[script]

        if not runner.startswith("ci:"):
            errs.append(f"{ctx}: invalid runner {runner!r} (expected ci:<workflow>:<job>, box-queue, or manual)")
            verified[script] = (False, [])
            return verified[script]

        parts = runner.split(":")
        if len(parts) != 3 or not parts[1] or not parts[2]:
            errs.append(f"{ctx}: malformed ci runner {runner!r} (expected ci:<workflow>:<job>)")
            verified[script] = (False, [])
            return verified[script]
        wf_name, job_id = parts[1], parts[2]

        if reason != "-":
            errs.append(f"{ctx}: ci row must set reason to '-', got {reason!r}")
            verified[script] = (False, [])
            return verified[script]

        inv = get_job_invocations(wf_name, job_id, ctx)
        if inv is None:
            verified[script] = (False, [])
            return verified[script]
        wf_scripts, wf_zig_steps = inv

        if via == "direct":
            if script not in wf_scripts:
                errs.append(
                    f"{ctx}: not invoked as an active unconditional command in "
                    f".github/workflows/{wf_name} job {job_id!r} run: steps"
                )
                verified[script] = (False, [])
                return verified[script]
            verified[script] = (True, wf_scripts[script])
            return verified[script]

        if via.startswith("script:"):
            parent = via[len("script:"):]
            if parent == script:
                errs.append(f"{ctx}: script cannot list itself as via parent")
                verified[script] = (False, [])
                return verified[script]
            if parent not in by_script:
                errs.append(f"{ctx}: via parent {parent!r} is not in {table_path}")
                verified[script] = (False, [])
                return verified[script]
            if parent in visiting:
                errs.append(f"{ctx}: cycle in via script chain involving {parent!r}")
                verified[script] = (False, [])
                return verified[script]
            parent_runner = by_script[parent][1]
            if parent_runner != runner:
                errs.append(
                    f"{ctx}: via parent {parent!r} has runner {parent_runner!r}, expected {runner!r}"
                )
                verified[script] = (False, [])
                return verified[script]
            parent_ok, parent_args = verify_row(parent, visiting | {script})
            if not parent_ok:
                verified[script] = (False, [])
                return verified[script]
            parent_calls = get_parent_invocations(parent, runner, parent_args)
            if script not in parent_calls:
                errs.append(
                    f"{ctx}: parent {parent!r} does not unconditionally invoke {script!r} as a command"
                )
                verified[script] = (False, [])
                return verified[script]
            verified[script] = (True, parent_calls[script])
            return verified[script]

        if via.startswith("build:"):
            step_name = via[len("build:"):]
            if not step_name:
                errs.append(f"{ctx}: empty build step name in via {via!r}")
                verified[script] = (False, [])
                return verified[script]
            ok = True
            if step_name not in wf_zig_steps:
                errs.append(
                    f"{ctx}: .github/workflows/{wf_name} job {job_id!r} does not run `zig build ... {step_name}`"
                )
                ok = False
            if not build_zig_step_reaches_script(build_graph, step_name, script):
                errs.append(
                    f"{ctx}: build.zig step {step_name!r} dependOn chain does not reach "
                    f"an addSystemCommand invoking {script!r}"
                )
                ok = False
            verified[script] = (ok, [])
            return verified[script]

        errs.append(f"{ctx}: invalid via {via!r} (expected direct, script:<parent>, or build:<step>)")
        verified[script] = (False, [])
        return verified[script]

    for script in sorted(by_script):
        verify_row(script, set())

    return errs, len(by_script)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify scripts/gate-runners.tsv against workflows and scripts.")
    parser.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT))
    parser.add_argument("--table", default=None)
    parser.add_argument("--qsyaml-bin", default=None)
    args = parser.parse_args(argv)

    repo_root = pathlib.Path(args.repo_root).resolve()
    table_path = pathlib.Path(args.table).resolve() if args.table else (repo_root / "scripts" / "gate-runners.tsv")

    try:
        qsyaml_bin = resolve_qsyaml_bin(repo_root, args.qsyaml_bin)
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    errs, count = check_repo(repo_root, table_path, qsyaml_bin)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(f"gate-runners check: {count} gate script(s) verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
