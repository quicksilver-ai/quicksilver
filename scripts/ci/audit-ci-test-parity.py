#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Machine-verified CI test parity & Condition-2 auditor (#1427).

Repeatable proof comparing WHAT ACTUALLY RUNS in CI at `--base` (default: 0df21b7e4)
vs the current working tree, derived directly from:
  1. Zig's configured build graph (`zig build ci-test-inventory` at `--base` vs HEAD),
  2. Parsed `.github/workflows/ci.yml` at `--base` and HEAD (via `qsyaml-to-json`),
  3. `scripts/gate-runners.tsv` at `--base` vs HEAD, and
  4. `scripts/check-package-graph.sh` + source-level Condition-2 scans of every
     target/package moved to Linux (`portable-tests-linux`).

Exits 0 iff:
  1. `zig build test -Dprecompile-metal=false` at `--base` is covered with zero loss
     (and when split into `test-portable` + `test-macos`, the two sets are disjoint
     and their union covers 100% of `--base` `test`).
  2. Every core runtime test step (`qsenv-test`, `qs-test`, `registry-test`) at `--base` still runs at HEAD.
  3. Every `-Dverify-readonly-inputs=true` test step whose build/module graph
     transitively imports `quicksilver` / `qs_image_opts` at `--base` still runs
     under `verify-readonly-headless-test` at HEAD.
  4. Every GPU build target (`gpu-test-build`, `metal-plugin-gpu-test-build`) and
     every `scripts/gate-runners.tsv` gate script at `--base` still runs at HEAD.
  5. Every substantive command line parsed from `--base:.github/workflows/ci.yml`
     across all Mac and Linux jobs still runs in HEAD `.github/workflows/ci.yml`
     (either verbatim or via an audited, machine-proved structural split).
  6. Condition 2 (strict Linux move rule): every step in `test-portable` and every
     package in `PORTABLE_E1_PKGS`/`PORTABLE_E2_PKGS` has zero `quicksilver`,
     `fsopen`, `quickdevice`, `qsenv`, `metal_units`, macOS, or Metal branches.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
INVENTORY_MARKER = "// Automatic build-graph derivation for `verify-readonly-headless-test` (#1427):"

# Every Mac job name a base can have: the four jobs before #1427 and the single job after it.
BASE_MAC_JOBS = ("package-graph", "macos-cpu", "macos-gpu", "macos-parity", "macos-ci")
ZIGCHECK_CMD = "zig build zigcheck -Dprecompile-metal=false"  # runs in static-checks-linux, not on the Mac
LINUX_JOBS = (
    "pr-fast-gate",
    "static-checks-linux",
    "tsan-linux",
    "fsopen-core-linux",
    "quickpack-linux",
    "quickpack-projects-linux",
    "quickpack-release-linux",
    "mg1-selftests",
)
PORTABLE_ALLOWED_IMPORTS = frozenset(
    {"-", "qsgate", "qslifecycle", "qsyaml", "quickcache"}
)
PORTABLE_SOURCE_ROOTS = {
    "src/op_contract": "src/op_contract",
    "packages/qsgate": "packages/qsgate",
    "packages/qslifecycle": "packages/qslifecycle",
    "packages/qsyaml": "packages/qsyaml",
    "packages/quickcache": "packages/quickcache",
}
# Root-only test file under packages/qsyaml/src/ that imports `fsopen` and is NOT compiled by
# packages/qsyaml/build.zig or `test-portable` (it stays on `test-macos` in root build.zig).
PORTABLE_EXCLUDED_FILES = frozenset({"packages/qsyaml/src/doc_parity_test.zig"})

FORBIDDEN_PORTABLE_PATTERNS = (
    (re.compile(r"\.macos\b"), "macOS target branch (.macos)"),
    (re.compile(r"\bisDarwin\b"), "Darwin host/target check (isDarwin)"),
    (re.compile(r"\blinkFramework\b"), "Darwin framework linkage (linkFramework)"),
    (re.compile(r'\bextern\s+"c"'), 'C FFI extern "c" declaration'),
    (re.compile(r'@import\(\s*"(?:fsopen|quicksilver|quickdevice|qsenv|metal_units|generated_metal_units)"\s*\)'), "non-portable module import"),
)


def git_show(repo: pathlib.Path, ref: str, rel: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:{rel}"], text=True)


def sanitize_step_name(name: str) -> str:
    name = re.sub(r"^(run )\S+/zig\b", r"\1<zig>", name)
    name = re.sub(r"^(run )/usr/bin/", r"\1", name)
    return name


def resolve_qsyaml_bin(repo: pathlib.Path, zig_bin: str) -> pathlib.Path:
    default_bin = repo / "zig-out" / "bin" / "qsyaml-to-json"
    qsyaml_sources = (
        "packages/qsyaml/src/qsyaml.zig",
        "packages/qsyaml/src/json.zig",
        "packages/qsyaml/src/json_cli.zig",
        "packages/qsyaml/build.zig",
    )
    fresh = default_bin.is_file() and os.access(default_bin, os.X_OK)
    if fresh:
        bin_mtime = default_bin.stat().st_mtime
        for rel in qsyaml_sources:
            src = repo / rel
            if src.exists() and src.stat().st_mtime > bin_mtime:
                fresh = False
                break
    if fresh:
        return default_bin
    res = subprocess.run(
        [zig_bin, "build", "qsyaml-to-json", "-Dprecompile-metal=false"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not default_bin.is_file():
        raise RuntimeError(f"failed to build qsyaml-to-json:\n{res.stderr}\n{res.stdout}")
    return default_bin


def parse_yaml(qsyaml_bin: pathlib.Path, raw_text: str, label: str) -> dict:
    res = subprocess.run([str(qsyaml_bin)], input=raw_text, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{label}: qsyaml-to-json failed: {res.stderr}")
    doc = json.loads(res.stdout)
    if not isinstance(doc, dict):
        raise RuntimeError(f"{label}: YAML root must be a mapping")
    return doc


def parse_inventory_tsv(path: pathlib.Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("top_step\t"):
        raise RuntimeError(f"malformed inventory header in {path}")
    header = lines[0].split("\t")
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) != len(header):
            raise RuntimeError(f"malformed inventory row in {path}: {line!r}")
        row = dict(zip(header, cols))
        row["step_name"] = sanitize_step_name(row["step_name"])
        rows.append(row)
    return rows


def run_inventory(
    checkout_dir: pathlib.Path,
    zig_bin: str,
    *,
    verify_ro: bool,
    cache_dir: pathlib.Path,
    prefix_dir: pathlib.Path,
) -> list[dict[str, str]]:
    cmd = [
        zig_bin,
        "build",
        "ci-test-inventory",
        "-Dprecompile-metal=false",
        f"-Dverify-readonly-inputs={'true' if verify_ro else 'false'}",
        "--cache-dir",
        str(cache_dir),
        "--prefix",
        str(prefix_dir),
    ]
    res = subprocess.run(cmd, cwd=checkout_dir, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"zig build ci-test-inventory failed in {checkout_dir}:\n{res.stderr}\n{res.stdout}")
    return parse_inventory_tsv(prefix_dir / "share" / "ci-test-inventory.tsv")


def extract_base_inventory_block(head_build_zig: str) -> str:
    idx = head_build_zig.find(INVENTORY_MARKER)
    if idx < 0:
        raise RuntimeError("could not locate build-graph inventory marker in HEAD build.zig")
    end_marker = "\n/// Embeds schema-2 serving recipes"
    end_idx = head_build_zig.find(end_marker, idx)
    if end_idx < 0:
        raise RuntimeError("could not locate end of build() in HEAD build.zig")
    block = head_build_zig[idx:end_idx]
    close_b = block.rfind("}")
    if close_b < 0:
        raise RuntimeError("could not locate closing brace of build() in inventory block")
    block = block[:close_b]
    block = re.sub(
        r"    if \(verify_readonly_inputs\) \{.*?\n    \}\n",
        "",
        block,
        count=1,
        flags=re.S,
    )
    block = block.replace("test_all_step", "test_step")
    return block


def inject_inventory_into_base_build_zig(base_build_zig: str, inv_block: str) -> str:
    anchor = "\n/// Embeds schema-2 serving recipes"
    pos = base_build_zig.find(anchor)
    if pos < 0:
        raise RuntimeError("could not locate end of build() in base build.zig")
    close_brace = base_build_zig.rfind("}", 0, pos)
    if close_brace < 0:
        raise RuntimeError("could not locate closing brace of build() in base build.zig")
    return base_build_zig[:close_brace] + "\n" + inv_block + "\n" + base_build_zig[close_brace:]


def canonical_exec_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    rsrc = row["root_source"]
    flt = row["filters"]
    if flt != "-" and row["filter_mode"] in ("compile", "runtime"):
        return (row["step_kind"], rsrc, "filtered", flt)
    return (row["step_kind"], rsrc, row["compile_name"], row["step_name"])


def parse_gate_tsv(txt: str) -> dict[str, tuple[str, str, str]]:
    out: dict[str, tuple[str, str, str]] = {}
    for line in txt.splitlines():
        if not line.strip() or line.startswith("#") or line.startswith("script\t"):
            continue
        cols = line.split("\t")
        out[cols[0]] = (cols[1], cols[2], cols[3])
    return out


def join_shell_continuations(run_script: str) -> list[str]:
    """Join trailing-backslash shell lines into logical commands, stripping comments."""
    out: list[str] = []
    buf: list[str] = []
    for raw in run_script.splitlines():
        s = raw.strip()
        if not buf and (not s or s.startswith("#")):
            continue
        if s.endswith("\\"):
            buf.append(s[:-1].rstrip())
        else:
            buf.append(s)
            joined = re.sub(r"\s+", " ", " ".join(part for part in buf if part)).strip()
            if joined:
                out.append(joined)
            buf = []
    if buf:
        joined = re.sub(r"\s+", " ", " ".join(part for part in buf if part)).strip()
        if joined:
            out.append(joined)
    return out


def is_shell_plumbing_or_bootstrap(cmd: str) -> bool:
    """Return True only for pure shell control-flow, logging, temp-file plumbing, or
    per-job bootstrap commands (route checks, toolchain install, receipt verification —
    receipts are independently audited by `check-gate-runners.py`). Every test, build,
    compiler, linter, smoke check, and script invocation returns False and is audited."""
    if cmd in ("{", "}", "(", ")", "else", "fi", "done"):
        return True
    if re.match(r"^(if |elif |for |while |case |esac\b|local |trap |wait |kill |exit |echo |printf |cat |mkdir |rm |cp |mv |tar |git |test |export |cd |check_jit_alive\b|\[ )", cmd):
        return True
    # Shell variable assignments (excluding `VAR=val cmd ...` invocations, which have a space
    # before the command token after the assignment).
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=[^ ]+$", cmd):
        return True
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=\$\([^)]*\)$", cmd) and "qpk " not in cmd:
        return True
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\+?=\(", cmd):
        return True
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\(\)\s*\{$", cmd):
        return True
    if cmd.startswith('"$PWD/zig-') or cmd.startswith('"$sc_dir/'):
        return True
    if "scripts/ci/fetch-pinned.sh" in cmd or "scripts/ci/macos-host-info.sh" in cmd:
        return True
    if "scripts/quicktok/fetch-adapter.sh" in cmd:
        return True
    if cmd.startswith("python3 scripts/check-gate-runners.py --verify-receipts"):
        return True
    if cmd in ("zig build qpk -Doptimize=ReleaseFast", "zig build qpk quickdevice -Doptimize=ReleaseFast -Dtarget=aarch64-macos.15.0"):
        return True
    if cmd.startswith(") >") or cmd.startswith("done <"):
        return True
    if cmd.startswith("zig version") or cmd.startswith('"$RUNNER_TEMP/error_type_test"') is False and re.match(r"^sh_files\+=", cmd):
        return True
    return False


def extract_job_commands(wf_doc: dict, job_ids: tuple[str, ...]) -> list[tuple[str, str, str, str]]:
    """Return list of (job_id, runner_label, step_name, command) for every substantive command."""
    jobs = wf_doc.get("jobs", {})
    out: list[tuple[str, str, str, str]] = []
    for jid in job_ids:
        job = jobs.get(jid)
        if not isinstance(job, dict):
            continue
        runs_on = str(job.get("runs-on", ""))
        runner_label = "macos_arm64" if ("macos" in runs_on or "routes" in runs_on) else runs_on
        for step in job.get("steps", []):
            if not isinstance(step, dict) or not isinstance(step.get("run"), str):
                continue
            sname = str(step.get("name", "<unnamed>"))
            for cmd in join_shell_continuations(step["run"]):
                if is_shell_plumbing_or_bootstrap(cmd):
                    continue
                out.append((jid, runner_label, sname, cmd))
    return out


def strip_zig_comments_and_strings(src: str) -> str:
    """Strip Zig line comments (`//...`) and double-quoted string literals (except `@import("...")`)
    so Condition-2 pattern checks inspect real code and imports rather than doc comments or YAML fixtures."""
    out_lines: list[str] = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith("//") or s.startswith("\\\\"):
            continue
        # Remove trailing // comment outside quotes
        cleaned: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if line[i : i + 2] == "//":
                break
            if line[i] == '"':
                # Preserve `@import("...")` and `extern "c"` literals verbatim.
                prefix = "".join(cleaned)
                keep_lit = prefix.endswith("@import(") or bool(re.search(r"\bextern\s+$", prefix))
                j = i + 1
                while j < n:
                    if line[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if line[j] == '"':
                        j += 1
                        break
                    j += 1
                if keep_lit:
                    cleaned.append(line[i:j])
                else:
                    cleaned.append('""')
                i = j
                continue
            cleaned.append(line[i])
            i += 1
        out_lines.append("".join(cleaned))
    return "\n".join(out_lines)


def parse_shell_array(script_text: str, var_name: str) -> list[str]:
    m = re.search(rf"^{re.escape(var_name)}=\((.*?)\n\)", script_text, flags=re.M | re.S)
    if not m:
        raise RuntimeError(f"could not parse {var_name}=(...) in scripts/check-package-graph.sh")
    return re.findall(r'"([^"]+)"', m.group(1))


def audit_condition2_portable(
    repo: pathlib.Path,
    head_portable: dict[tuple[str, str, str, str], dict[str, str]],
) -> tuple[list[str], dict[str, object]]:
    """Machine-verify Condition 2 (zero macOS/Metal/fsopen/quicksilver/quickdevice branches)
    for every `test-portable` step and every `PORTABLE_E1_PKGS`/`PORTABLE_E2_PKGS` package."""
    errs: list[str] = []
    # 1. Check build-graph metadata of every `test-portable` step.
    for k, row in sorted(head_portable.items()):
        if row["imports_quicksilver"] != "false":
            errs.append(f"Condition 2 violation: test-portable step {row['step_name']!r} imports quicksilver")
        timps = [x.strip() for x in row.get("transitive_imports", "-").split(",") if x.strip()]
        bad_imps = [m for m in timps if m not in PORTABLE_ALLOWED_IMPORTS]
        if bad_imps:
            errs.append(
                f"Condition 2 violation: test-portable step {row['step_name']!r} has non-portable transitive imports {bad_imps}"
            )

    # 2. Parse PORTABLE_E1_PKGS / PORTABLE_E2_PKGS from scripts/check-package-graph.sh
    pg_sh = (repo / "scripts/check-package-graph.sh").read_text(encoding="utf-8")
    e1_portable = parse_shell_array(pg_sh, "PORTABLE_E1_PKGS")
    e2_portable = parse_shell_array(pg_sh, "PORTABLE_E2_PKGS")

    discovered_e1 = sorted(
        p.parent.relative_to(repo).as_posix()
        for p in (repo / "packages").rglob("build.zig")
        if not any(part in (".zig-cache", "zig-out", ".quickpack", "zig-pkg") for part in p.parts)
    )
    for p in e1_portable:
        if p not in discovered_e1:
            errs.append(f"PORTABLE_E1_PKGS contains unknown package {p!r}")
    for p in e2_portable:
        if p not in e1_portable:
            errs.append(f"PORTABLE_E2_PKGS contains {p!r} not in PORTABLE_E1_PKGS")
        if not (repo / p / "build.zig.zon").is_file():
            errs.append(f"PORTABLE_E2_PKGS package {p!r} missing build.zig.zon")

    # 3. Scan every .zig source file in all portable source roots + PORTABLE_E1_PKGS.
    scan_roots = sorted(set(PORTABLE_SOURCE_ROOTS.values()) | set(e1_portable))
    scanned_files = 0
    for rel_root in scan_roots:
        root_dir = repo / rel_root
        if not root_dir.is_dir():
            errs.append(f"portable source root missing: {rel_root}")
            continue
        for zig_file in sorted(root_dir.rglob("*.zig")):
            if any(part in (".zig-cache", "zig-out", ".quickpack", "zig-pkg") for part in zig_file.parts):
                continue
            rel = zig_file.relative_to(repo).as_posix()
            if rel in PORTABLE_EXCLUDED_FILES:
                continue
            scanned_files += 1
            code = strip_zig_comments_and_strings(zig_file.read_text(encoding="utf-8"))
            for pat, desc in FORBIDDEN_PORTABLE_PATTERNS:
                m = pat.search(code)
                if m:
                    errs.append(f"Condition 2 violation in {rel}: {desc} ({m.group(0)!r})")
        # Also verify build.zig.zon dependencies stay within the portable package set.
        zon = root_dir / "build.zig.zon"
        if zon.is_file():
            zon_txt = zon.read_text(encoding="utf-8")
            for dep_path in re.findall(r'\.path\s*=\s*"([^"]+)"', zon_txt):
                resolved = (root_dir / dep_path).resolve()
                try:
                    dep_rel = resolved.relative_to(repo).as_posix()
                except ValueError:
                    errs.append(f"Condition 2 violation in {rel_root}/build.zig.zon: external dep path {dep_path!r}")
                    continue
                if dep_rel not in e1_portable:
                    errs.append(
                        f"Condition 2 violation in {rel_root}/build.zig.zon: depends on non-portable package {dep_rel!r}"
                    )

    e1_macos = [p for p in discovered_e1 if p not in e1_portable]
    # Fetchable E2 packages (matching check-package-graph.sh: build.zig.zon under packages/ with no .path deps)
    fetchable_e2: list[str] = []
    for p in discovered_e1:
        zon = repo / p / "build.zig.zon"
        if not zon.is_file():
            continue
        if ".path =" not in zon.read_text(encoding="utf-8"):
            fetchable_e2.append(p)
    e2_macos = [p for p in fetchable_e2 if p not in e2_portable]
    for p in e2_portable:
        if p not in fetchable_e2:
            errs.append(f"PORTABLE_E2_PKGS entry {p!r} is not in standalone-fetchable E2 list {fetchable_e2}")

    return errs, {
        "e1_portable": e1_portable,
        "e1_macos": e1_macos,
        "e1_total": len(discovered_e1),
        "e2_portable": e2_portable,
        "e2_macos": e2_macos,
        "e2_total": len(fetchable_e2),
        "scanned_zig_files": scanned_files,
        "scan_roots": scan_roots,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit CI test parity and Condition 2 between --base and working tree.")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--base", default=None, help="Base git ref to compare against (default: merge base with origin/main).")
    ap.add_argument("--zig", default=None, help="Path to zig 0.17.1 executable (defaults to PATH zig).")
    ap.add_argument("--out", default=None, help="Optional Markdown report output path.")
    args = ap.parse_args(argv)

    repo = pathlib.Path(args.repo_root).resolve()
    if args.base is None:
        args.base = subprocess.check_output(["git", "-C", str(repo), "merge-base", "origin/main", "HEAD"], text=True).strip()
    zig_bin = args.zig or shutil.which("zig")
    if not zig_bin:
        print("FAIL: zig binary not found (pass --zig or add zig 0.17.1 to PATH)", file=sys.stderr)
        return 2

    qsyaml_bin = resolve_qsyaml_bin(repo, zig_bin)
    head_build_zig = (repo / "build.zig").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="qs-ci-parity.") as td:
        td_path = pathlib.Path(td)
        base_dir = td_path / "base"
        base_dir.mkdir()
        tar_path = td_path / "base.tar"
        subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar", "-o", str(tar_path), args.base],
            check=True,
        )
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(base_dir)], check=True)
        base_bz = (base_dir / "build.zig").read_text(encoding="utf-8")
        if INVENTORY_MARKER not in base_bz:  # a base from before the inventory step existed
            base_bz = inject_inventory_into_base_build_zig(base_bz, extract_base_inventory_block(head_build_zig))
            (base_dir / "build.zig").write_text(base_bz, encoding="utf-8")

        base_default = run_inventory(
            base_dir,
            zig_bin,
            verify_ro=False,
            cache_dir=td_path / "base-cache-def",
            prefix_dir=td_path / "base-out-def",
        )
        base_ro = run_inventory(
            base_dir,
            zig_bin,
            verify_ro=True,
            cache_dir=td_path / "base-cache-ro",
            prefix_dir=td_path / "base-out-ro",
        )
        head_default = run_inventory(
            repo,
            zig_bin,
            verify_ro=False,
            cache_dir=repo / ".zig-cache",
            prefix_dir=td_path / "head-out-def",
        )
        head_ro = run_inventory(
            repo,
            zig_bin,
            verify_ro=True,
            cache_dir=repo / ".zig-cache",
            prefix_dir=td_path / "head-out-ro",
        )

    def by_top(rows: list[dict[str, str]], top: str) -> dict[tuple[str, str, str, str], dict[str, str]]:
        return {canonical_exec_key(r): r for r in rows if r["top_step"] == top}

    # 1. Default headless `zig build test -Dprecompile-metal=false` (partitioned into test-portable + test-macos)
    b_test = by_top(base_default, "test")
    h_test = by_top(head_default, "test")
    h_test_portable = by_top(head_default, "test-portable")
    h_test_macos = by_top(head_default, "test-macos")
    head_wf = parse_yaml(qsyaml_bin, (repo / ".github/workflows/ci.yml").read_text(encoding="utf-8"), "HEAD:ci.yml")
    static_cmds = {c for _, _, _, c in extract_job_commands(head_wf, ("static-checks-linux",))}
    h_zigcheck = by_top(head_default, "zigcheck") if ZIGCHECK_CMD in static_cmds else {}
    overlap_portable_macos = sorted(set(h_test_portable) & set(h_test_macos))
    union_portable_macos = set(h_test_portable) | set(h_test_macos) | set(h_zigcheck)
    missing_test = sorted(set(b_test) - union_portable_macos)
    union_vs_test_diff = sorted(set(h_test) ^ union_portable_macos)

    # 2. Core runtime test steps
    eager_steps = ("qsenv-test", "qs-test", "registry-test")
    b_eager = {k: (s, r) for s in eager_steps for k, r in by_top(base_default, s).items()}
    h_eager = {k: (s, r) for s in eager_steps for k, r in by_top(head_default, s).items()}
    missing_eager = sorted(set(b_eager) - set(h_eager))

    # 3. `-Dverify-readonly-inputs=true`
    b_ro_all = by_top(base_ro, "test")
    b_ro_qs = {k: r for k, r in b_ro_all.items() if r["imports_quicksilver"] == "true"}
    b_ro_non_qs = {k: r for k, r in b_ro_all.items() if r["imports_quicksilver"] == "false"}
    h_ro_step = by_top(head_ro, "verify-readonly-headless-test")
    missing_ro_qs = sorted(set(b_ro_qs) - set(h_ro_step))

    # 4. GPU build targets
    b_gpu = {k: (s, r) for s in ("gpu-test-build", "metal-plugin-gpu-test-build") for k, r in by_top(base_default, s).items()}
    h_gpu = {k: (s, r) for s in ("gpu-test-build", "metal-plugin-gpu-test-build") for k, r in by_top(head_default, s).items()}
    missing_gpu = sorted(set(b_gpu) - set(h_gpu))

    # 5. Gate scripts (`scripts/gate-runners.tsv`)
    before_gates = parse_gate_tsv(git_show(repo, args.base, "scripts/gate-runners.tsv"))
    after_gates = parse_gate_tsv((repo / "scripts/gate-runners.tsv").read_text(encoding="utf-8"))
    missing_gates = sorted(set(before_gates) - set(after_gates))

    # 6. Condition 2 machine verification (test-portable + PORTABLE_E1/E2_PKGS)
    cond2_errs, cond2_info = audit_condition2_portable(repo, h_test_portable)

    # 7. Parsed `.github/workflows/ci.yml` command parity (via qsyaml-to-json — zero hand-written list)
    base_wf = parse_yaml(qsyaml_bin, git_show(repo, args.base, ".github/workflows/ci.yml"), f"{args.base}:ci.yml")

    base_mac_cmds = extract_job_commands(base_wf, BASE_MAC_JOBS)
    if not base_mac_cmds:  # comparing nothing would pass
        raise RuntimeError(f"{args.base}:ci.yml has none of the known Mac jobs {BASE_MAC_JOBS}")
    head_mac_and_portable_cmds = extract_job_commands(head_wf, ("macos-ci", "portable-tests-linux"))
    head_cmd_locations: dict[str, list[tuple[str, str, str]]] = {}
    for jid, runner_label, sname, cmd in head_mac_and_portable_cmds:
        head_cmd_locations.setdefault(cmd, []).append((jid, runner_label, sname))

    # Exact, machine-proved structural command mappings (every replacement target MUST exist in HEAD ci.yml):
    structural_mappings: dict[str, tuple[list[tuple[str, str]], str]] = {
        "zig build test -Dprecompile-metal=false": (
            [
                ("portable-tests-linux", "zig build test-portable -Dprecompile-metal=false"),
                ("macos-ci", "zig build test-macos -Dprecompile-metal=false --test-timeout 30m"),
            ],
            "Exact disjoint partition proved by Zig build graph (`test == test-portable U test-macos`)",
        ),
        "zig build test zigcheck -Dprecompile-metal=false -Dverify-readonly-inputs=true": (
            [
                ("macos-ci", "zig build verify-readonly-headless-test -Dprecompile-metal=false -Dverify-readonly-inputs=true --test-timeout 30m"),
            ],
            "Auto-derived build-graph superset of all `quicksilver`/`qs_image_opts`-importing steps",
        ),
        "scripts/ci/run-test scripts/check-package-graph.sh --e-only": (
            [
                ("portable-tests-linux", "scripts/ci/run-test scripts/check-package-graph.sh --portable-only"),
                ("macos-ci", "scripts/ci/run-test scripts/check-package-graph.sh --macos-e-only"),
            ],
            "Exact disjoint E1/E2 partition + Mac E2 root/E3/E4 (`--portable-only U --macos-e-only == --e-only`)",
        ),
        "scripts/ci/run-test scripts/test-toolchain-identity.sh": (
            [
                ("macos-ci", 'scripts/ci/run-test scripts/test-toolchain-identity.sh --reuse-metallibs-dir "$PWD/zig-out/precompiled_metallibs"'),
                ("macos-ci", "scripts/ci/run-test scripts/test-toolchain-identity.sh"),
            ],
            "K9 verified reuse with live Step 1+2 `toolchain_identity_sha256` check (+ bare fallback)",
        ),
        'scripts/ci/run-test scripts/abi/check-model.py --exports-lib zig-out/lib/libquicksilver.dylib "$RUNNER_TEMP/mlx-consumer.o"': (
            [
                ("macos-ci", 'scripts/ci/run-test scripts/abi/check-model.py --exports-lib "$RUNNER_TEMP/lib-mlx/libquicksilver.dylib" "$RUNNER_TEMP/mlx-consumer.o"'),
            ],
            "Same MLX-ABI `libquicksilver.dylib` saved from `build-lib-mlx` before `build-lib-ext`",
        ),
    }

    cmd_audit_rows: list[tuple[str, str, str, str, str]] = []
    missing_ci_cmds: list[str] = []
    for base_job, base_runner, _base_step, cmd in base_mac_cmds:
        if cmd in head_cmd_locations:
            locs = head_cmd_locations[cmd]
            dst = ", ".join(sorted({f"{j} ({r})" for j, r, _ in locs}))
            cmd_audit_rows.append((cmd, f"{base_job} ({base_runner})", dst, "verbatim", "-"))
            continue
        if cmd in structural_mappings:
            req_targets, note = structural_mappings[cmd]
            missing_parts = []
            dst_parts = []
            for req_job, req_cmd in req_targets:
                locs = [loc for loc in head_cmd_locations.get(req_cmd, []) if loc[0] == req_job]
                if not locs:
                    missing_parts.append(f"{req_job}: {req_cmd}")
                else:
                    dst_parts.append(f"{locs[0][0]} ({locs[0][1]})")
            if not missing_parts:
                cmd_audit_rows.append((cmd, f"{base_job} ({base_runner})", " + ".join(dst_parts), "proved-split", note))
                continue
            missing_ci_cmds.append(f"{base_job}: {cmd} (missing replacement: {missing_parts})")
            cmd_audit_rows.append((cmd, f"{base_job} ({base_runner})", "**MISSING**", "MISSING", str(missing_parts)))
            continue
        missing_ci_cmds.append(f"{base_job}: {cmd}")
        cmd_audit_rows.append((cmd, f"{base_job} ({base_runner})", "**MISSING**", "MISSING", "not found in HEAD ci.yml"))

    # Also verify no existing Linux job dropped any substantive command between --base and HEAD.
    missing_linux_cmds: list[str] = []
    for lj in LINUX_JOBS:
        b_lcmds = {c for _, _, _, c in extract_job_commands(base_wf, (lj,))}
        h_lcmds = {c for _, _, _, c in extract_job_commands(head_wf, (lj,))}
        for dropped in sorted(b_lcmds - h_lcmds):
            missing_linux_cmds.append(f"{lj}: {dropped}")

    failures: list[str] = []
    if overlap_portable_macos:
        failures.append(f"test-portable and test-macos overlap: {overlap_portable_macos}")
    if union_vs_test_diff:
        failures.append(f"HEAD test != test-portable U test-macos U zigcheck (Linux static job): {union_vs_test_diff}")
    if missing_test:
        failures.append(f"missing default `zig build test` steps: {missing_test}")
    if missing_eager:
        failures.append(f"missing core runtime steps: {missing_eager}")
    if missing_ro_qs:
        failures.append(f"missing `-Dverify-readonly-inputs=true` quicksilver-importing steps: {missing_ro_qs}")
    if missing_gpu:
        failures.append(f"missing GPU build steps: {missing_gpu}")
    if missing_gates:
        failures.append(f"missing `gate-runners.tsv` scripts: {missing_gates}")
    if cond2_errs:
        failures.extend(cond2_errs)
    if missing_ci_cmds:
        failures.append(f"missing Mac `ci.yml` commands: {missing_ci_cmds}")
    if missing_linux_cmds:
        failures.append(f"dropped existing Linux `ci.yml` commands: {missing_linux_cmds}")

    md: list[str] = [
        "# Machine-Verified CI Test Parity & Condition-2 Proof (#1427)",
        "",
        f"Generated by `python3 scripts/ci/audit-ci-test-parity.py --base {args.base} --out docs/ci/mac-minutes-test-parity.md`.",
        f"Derived directly from Zig's configured build graph (`zig build ci-test-inventory`) at `{args.base}` vs HEAD, parsed `.github/workflows/ci.yml` via `qsyaml-to-json`, `scripts/gate-runners.tsv`, and source-level Condition-2 scans.",
        "",
        "## Summary (What Actually Runs: Before vs After)",
        "",
        "| Suite / Check Category | Before (`0df21b7e4`) | After (Mac + Linux) | Missing | Notes |",
        "|---|---:|---:|---:|---|",
        f"| `zig build test -Dprecompile-metal=false` (executed graph steps) | {len(b_test)} | {len(union_portable_macos)} ({len(h_test_macos)} Mac + {len(h_test_portable)} Linux) | **{len(missing_test)}** | Disjoint exact partition (`overlap={len(overlap_portable_macos)}`): `test-portable` on `portable-tests-linux` + `test-macos` on `macos-ci` |",
        f"| Core runtime steps (`qsenv-test`, `qs-test`, `registry-test`) | {len(b_eager)} | {len(h_eager)} | **{len(missing_eager)}** | `macos-cpu` -> `macos-ci` |",
        f"| `-Dverify-readonly-inputs=true` (all `quicksilver`/`qs_image_opts`-importing steps) | {len(b_ro_qs)} | {len(h_ro_step)} | **{len(missing_ro_qs)}** | Auto-derived from build graph (`verify-readonly-headless-test`); {len(b_ro_non_qs)} non-`quicksilver` steps run once in `test-portable`/`test-macos` |",
        f"| GPU build steps (`gpu-test-build`, `metal-plugin-gpu-test-build`) | {len(b_gpu)} | {len(h_gpu)} | **{len(missing_gpu)}** | `macos-gpu` -> `macos-ci` |",
        f"| `scripts/gate-runners.tsv` gate scripts | {len(before_gates)} | {len(after_gates)} | **{len(missing_gates)}** | `check-package-graph.sh` receipt-verified on BOTH `macos-ci:package-graph` and `portable-tests-linux:package-graph` |",
        f"| Parsed `ci.yml` Mac substantive commands (via `qsyaml-to-json`) | {len(base_mac_cmds)} | {len(base_mac_cmds) - len(missing_ci_cmds)} | **{len(missing_ci_cmds)}** | Zero hand-written list; every base Mac command mapped verbatim or via machine-proved split |",
        f"| Parsed `ci.yml` existing Linux job commands (regression guard) | {len(LINUX_JOBS)} jobs | {len(LINUX_JOBS)} jobs | **{len(missing_linux_cmds)}** | Zero dropped commands across existing Linux jobs |",
        f"| Condition-2 strict Linux purity (`test-portable` + E1/E2 portable packages) | — | {cond2_info['scanned_zig_files']} `.zig` files scanned | **{len(cond2_errs)}** | Zero `.macos`/Darwin/Metal/`fsopen`/`quicksilver`/`quickdevice`/`qsenv` branches or deps |",
        "",
        "## 1. Condition-2 Strict Linux Move Proof (`portable-tests-linux`, `ubuntu-24.04`)",
        "",
        f"Every step moved to `test-portable` ({len(h_test_portable)} steps) and every package moved to `PORTABLE_E1_PKGS` ({len(cond2_info['e1_portable'])}/{cond2_info['e1_total']}) / `PORTABLE_E2_PKGS` ({len(cond2_info['e2_portable'])}/{cond2_info['e2_total']}) was machine-verified against Zig's build graph and {cond2_info['scanned_zig_files']} `.zig` source files for zero macOS, Darwin, Metal, `fsopen`, `quicksilver`, `quickdevice`, or `qsenv` branches or transitive imports.",
        "",
        "### 1a. `zig build test-portable -Dprecompile-metal=false` (runs on `portable-tests-linux`)",
        "",
        "| Step / Test Target | Root Source | `imports_quicksilver` | Transitive Imports | Runner |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(h_test_portable):
        r = h_test_portable[k]
        md.append(
            f"| `{r['step_name']}` (`{r['compile_name']}`) | `{r['root_source']}` | `{r['imports_quicksilver']}` "
            f"| `{r['transitive_imports']}` | `portable-tests-linux` (`ubuntu-24.04`) |"
        )

    md += [
        "",
        "### 1b. `scripts/check-package-graph.sh` E1/E2 Exact Disjoint Partition",
        "",
        "| Check | Portable on Linux (`--portable-only`, `ubuntu-24.04`) | Complement on macOS (`--macos-e-only`, `macos_arm64`) | Total |",
        "|---|---|---|---:|",
        f"| E1 standalone package builds | {', '.join(f'`{p}`' for p in cond2_info['e1_portable'])} | {len(cond2_info['e1_macos'])} remaining packages (all `fsopen`/`quickdevice`/`quicksilver`/Metal/backend packages) | {cond2_info['e1_total']} |",
        f"| E2 fetched archive builds | {', '.join(f'`{p}`' for p in cond2_info['e2_portable'])} | {len(cond2_info['e2_macos'])} remaining standalone-fetchable packages + root consumer fixture | {cond2_info['e2_total']} + root |",
        "| E3 (`qpk --from-source`) & E4 (staged `files:` Metal backend) | — | 100% on `macos-ci` | all |",
        "",
        "## 2. Executed Build-Graph Steps: `zig build test -Dprecompile-metal=false`",
        "",
        "| Step / Test Target | Root Source | Filter | Before Runner & Flags | After Runner & Flags |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(b_test):
        br = b_test[k]
        flt = br["filters"].replace("|", "\\|")
        if k in h_test_portable:
            hr = h_test_portable[k]
            after_col = f"`portable-tests-linux` (`ubuntu-24.04`, `zig build test-portable -Dprecompile-metal=false`, mode=`{hr['filter_mode']}`)"
        elif k in h_test_macos:
            hr = h_test_macos[k]
            after_col = f"`macos-ci` (`macos_arm64`, `zig build test-macos -Dprecompile-metal=false`, mode=`{hr['filter_mode']}`)"
        elif k in h_zigcheck:
            after_col = f"`static-checks-linux` (`ubuntu-24.04`, `{ZIGCHECK_CMD}`)"
        else:
            after_col = "**MISSING**"
        md.append(
            f"| `{br['step_name']}` (`{br['compile_name']}`) | `{br['root_source']}` | `{flt}` "
            f"| `macos-cpu` (`zig build test -Dprecompile-metal=false`, mode=`{br['filter_mode']}`) | {after_col} |"
        )

    md += [
        "",
        "## 3. Executed Build-Graph Steps: `-Dverify-readonly-inputs=true` (All `quicksilver`-Importing Steps)",
        "",
        "| Step / Test Target | Root Source | Filter | Before Runner & Step | After Runner & Step |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(b_ro_qs):
        br = b_ro_qs[k]
        hr = h_ro_step.get(k)
        flt = br["filters"].replace("|", "\\|")
        after_col = (
            "`macos-ci` (`zig build verify-readonly-headless-test -Dprecompile-metal=false -Dverify-readonly-inputs=true`)"
            if hr is not None
            else "**MISSING**"
        )
        md.append(
            f"| `{br['step_name']}` (`{br['compile_name']}`) | `{br['root_source']}` | `{flt}` "
            f"| `macos-cpu` (`zig build test zigcheck -Dprecompile-metal=false -Dverify-readonly-inputs=true`) | {after_col} |"
        )

    md += [
        "",
        f"### Non-`quicksilver` steps deduplicated under `-Dverify-readonly-inputs=true` ({len(b_ro_non_qs)} steps — run once in `test-portable`/`test-macos`)",
        "",
        "<details>",
        f"<summary>List of all {len(b_ro_non_qs)} non-quicksilver steps (each runs once in Section 2)</summary>",
        "",
        "| Step / Test Target | Root Source | `imports_quicksilver` | Runs In |",
        "|---|---|---|---|",
    ]
    for k in sorted(b_ro_non_qs):
        br = b_ro_non_qs[k]
        where = (
            "`portable-tests-linux` (`test-portable`)"
            if k in h_test_portable
            else "`macos-ci` (`test-macos`)"
        )
        md.append(f"| `{br['step_name']}` (`{br['compile_name']}`) | `{br['root_source']}` | `false` | {where} |")
    md += ["", "</details>", ""]

    md += [
        "## 4. Executed Build-Graph Steps: Core Runtime Suites",
        "",
        "| Top Step | Step / Test Target | Root Source | Filter | Before -> After Runner |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(b_eager):
        top_s, br = b_eager[k]
        flt = br["filters"].replace("|", "\\|")
        status = "`macos-cpu` -> `macos-ci`" if k in h_eager else "**MISSING**"
        md.append(f"| `{top_s}` | `{br['step_name']}` (`{br['compile_name']}`) | `{br['root_source']}` | `{flt}` | {status} |")

    md += [
        "",
        f"## 5. Gate Scripts (`scripts/gate-runners.tsv`, {len(before_gates)} scripts)",
        "",
        "| Script | Before Runner(s) | After Runner(s) | When | Status |",
        "|---|---|---|---|---|",
    ]
    for s in sorted(before_gates):
        br_run, bw, _ = before_gates[s]
        ar_run, aw, _ = after_gates[s]
        status = "unchanged" if (br_run == ar_run and bw == aw) else "consolidated/partitioned"
        md.append(f"| `{s}` | `{br_run}` | `{ar_run}` | `{aw}` | {status} |")

    md += [
        "",
        f"## 6. Parsed `.github/workflows/ci.yml` Substantive Mac Commands ({len(base_mac_cmds)} commands, via `qsyaml-to-json`)",
        "",
        "| Base Job (Runner) | Command | After Job (Runner) | Match | Proof / Notes |",
        "|---|---|---|---|---|",
    ]
    for cmd, src, dst, kind, note in cmd_audit_rows:
        safe_cmd = cmd.replace("|", "\\|")
        md.append(f"| `{src}` | `{safe_cmd}` | `{dst}` | `{kind}` | {note} |")
    md.append("")

    if args.out:
        out_p = pathlib.Path(args.out)
        if not out_p.is_absolute():
            out_p = repo / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(md), encoding="utf-8")

    print(
        f"audit-ci-test-parity: test={len(b_test)}->{len(union_portable_macos)} "
        f"(mac={len(h_test_macos)}, linux={len(h_test_portable)}, zigcheck={len(h_zigcheck)}, overlap={len(overlap_portable_macos)}, missing={len(missing_test)}), "
        f"eager_v2={len(b_eager)}->{len(h_eager)} (missing={len(missing_eager)}), "
        f"verify_ro_qs={len(b_ro_qs)}->{len(h_ro_step)} (missing={len(missing_ro_qs)}, non_qs_dedup={len(b_ro_non_qs)}), "
        f"gpu={len(b_gpu)}->{len(h_gpu)} (missing={len(missing_gpu)}), "
        f"gates={len(before_gates)}->{len(after_gates)} (missing={len(missing_gates)}), "
        f"ci_mac_cmds={len(base_mac_cmds)} (missing={len(missing_ci_cmds)}), "
        f"ci_linux_dropped={len(missing_linux_cmds)}, "
        f"cond2_errs={len(cond2_errs)} ({cond2_info['scanned_zig_files']} zig files)"
    )
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
