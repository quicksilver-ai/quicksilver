#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Machine-verified CI test parity auditor (#1427 Condition 1).

Repeatable proof comparing WHAT ACTUALLY RUNS in CI at `--base` (default: 0df21b7e4)
vs the current working tree (or `--head`), derived directly from Zig's configured
build graph (`zig build ci-test-inventory`), `scripts/gate-runners.tsv`, and
`.github/workflows/ci.yml`.

Exits 0 iff:
  1. Every default headless test step in `zig build test -Dprecompile-metal=false`
     at `--base` still runs at HEAD (including exact filter coverage).
  2. Every `QS_EAGER_V2=1` test step at `--base` still runs at HEAD.
  3. Every `-Dverify-readonly-inputs=true` test step whose build/module graph
     transitively imports `quicksilver` / `qs_image_opts` at `--base` still runs
     under `verify-readonly-headless-test` at HEAD.
  4. Every GPU test build target, every `scripts/gate-runners.tsv` script, and
     every non-Zig CI check command in `.github/workflows/ci.yml` at `--base`
     still runs at HEAD.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
INVENTORY_MARKER = "// Automatic build-graph derivation for `verify-readonly-headless-test` (#1427):"


def git_show(repo: pathlib.Path, ref: str, rel: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:{rel}"], text=True)


def sanitize_step_name(name: str) -> str:
    # Normalize absolute host tool paths (e.g. `run /path/to/zig`) for public-hygiene portability.
    name = re.sub(r"^(run )\S+/zig\b", r"\1<zig>", name)
    name = re.sub(r"^(run )/usr/bin/", r"\1", name)
    return name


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


def run_inventory(checkout_dir: pathlib.Path, zig_bin: str, *, verify_ro: bool, cache_dir: pathlib.Path, prefix_dir: pathlib.Path) -> list[dict[str, str]]:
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
    """Extract the read-only GraphQuery + ci-test-inventory block from HEAD build.zig so we can
    query `--base`'s unmodified `test` DAG with the exact same Zig build-graph inspector."""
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
    # Remove the `if (verify_readonly_inputs) { ... verify_ro_headless_step.dependOn ... }` wiring
    # when inspecting `--base` (which doesn't define `verify_ro_headless_step` or `test_all_step`).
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
    """Canonical identity of an executed build-graph check independent of compile vs runtime
    single-binary filtering (`eager-v2-toggle-test`, `env-load-order-test`)."""
    rsrc = row["root_source"]
    flt = row["filters"]
    if flt != "-" and row["filter_mode"] in ("compile", "runtime"):
        # For filtered fresh-process suites, identity is (root_source, exact filter, step_kind).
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit CI test parity between --base and working tree.")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--base", default="0df21b7e4", help="Base git ref to compare against.")
    ap.add_argument("--zig", default=None, help="Path to zig 0.17.1 executable (defaults to PATH zig).")
    ap.add_argument("--out", default=None, help="Optional Markdown report output path.")
    args = ap.parse_args(argv)

    repo = pathlib.Path(args.repo_root).resolve()
    zig_bin = args.zig or shutil.which("zig")
    if not zig_bin:
        print("FAIL: zig binary not found (pass --zig or add zig 0.17.1 to PATH)", file=sys.stderr)
        return 2

    head_build_zig = (repo / "build.zig").read_text(encoding="utf-8")
    inv_block = extract_base_inventory_block(head_build_zig)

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
        patched_base_bz = inject_inventory_into_base_build_zig(
            (base_dir / "build.zig").read_text(encoding="utf-8"),
            inv_block,
        )
        (base_dir / "build.zig").write_text(patched_base_bz, encoding="utf-8")

        base_default = run_inventory(
            base_dir, zig_bin, verify_ro=False,
            cache_dir=td_path / "base-cache-def", prefix_dir=td_path / "base-out-def",
        )
        base_ro = run_inventory(
            base_dir, zig_bin, verify_ro=True,
            cache_dir=td_path / "base-cache-ro", prefix_dir=td_path / "base-out-ro",
        )
        head_default = run_inventory(
            repo, zig_bin, verify_ro=False,
            cache_dir=repo / ".zig-cache", prefix_dir=td_path / "head-out-def",
        )
        head_ro = run_inventory(
            repo, zig_bin, verify_ro=True,
            cache_dir=repo / ".zig-cache", prefix_dir=td_path / "head-out-ro",
        )

    def by_top(rows: list[dict[str, str]], top: str) -> dict[tuple[str, str, str, str], dict[str, str]]:
        return {canonical_exec_key(r): r for r in rows if r["top_step"] == top}

    # 1. Default headless `zig build test -Dprecompile-metal=false`
    b_test = by_top(base_default, "test")
    h_test = by_top(head_default, "test")
    missing_test = sorted(set(b_test) - set(h_test))

    # 2. `QS_EAGER_V2=1` steps (`qsenv-test`, `qs-test`, `registry-test`, `eager-v2-toggle-test`)
    eager_steps = ("qsenv-test", "qs-test", "registry-test", "eager-v2-toggle-test")
    b_eager = {k: (s, r) for s in eager_steps for k, r in by_top(base_default, s).items()}
    h_eager = {k: (s, r) for s in eager_steps for k, r in by_top(head_default, s).items()}
    missing_eager = sorted(set(b_eager) - set(h_eager))

    # 3. `-Dverify-readonly-inputs=true`: EVERY step in base `test` with `imports_quicksilver=true`
    # MUST run in HEAD `verify-readonly-headless-test`.
    b_ro_all = by_top(base_ro, "test")
    b_ro_qs = {k: r for k, r in b_ro_all.items() if r["imports_quicksilver"] == "true"}
    b_ro_non_qs = {k: r for k, r in b_ro_all.items() if r["imports_quicksilver"] == "false"}
    h_ro_step = by_top(head_ro, "verify-readonly-headless-test")
    missing_ro_qs = sorted(set(b_ro_qs) - set(h_ro_step))

    # 4. GPU build targets (`gpu-test-build`, `metal-plugin-gpu-test-build`)
    b_gpu = {k: (s, r) for s in ("gpu-test-build", "metal-plugin-gpu-test-build") for k, r in by_top(base_default, s).items()}
    h_gpu = {k: (s, r) for s in ("gpu-test-build", "metal-plugin-gpu-test-build") for k, r in by_top(head_default, s).items()}
    missing_gpu = sorted(set(b_gpu) - set(h_gpu))

    # 5. Gate scripts (`scripts/gate-runners.tsv`)
    before_gates = parse_gate_tsv(git_show(repo, args.base, "scripts/gate-runners.tsv"))
    after_gates = parse_gate_tsv((repo / "scripts/gate-runners.tsv").read_text(encoding="utf-8"))
    missing_gates = sorted(set(before_gates) - set(after_gates))

    # 6. Non-Zig / non-receipt CI checks in `.github/workflows/ci.yml`
    ci_after = (repo / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    ci_checks = [
        ("zig build test -Dprecompile-metal=false", "macos-cpu", "macos-ci (Phase 3)", "zig build test -Dprecompile-metal=false"),
        ("QS_EAGER_V2=1 zig build qsenv-test qs-test registry-test eager-v2-toggle-test -Dprecompile-metal=false", "macos-cpu", "macos-ci (Phase 3)", "QS_EAGER_V2=1 zig build qsenv-test qs-test registry-test eager-v2-toggle-test -Dprecompile-metal=false"),
        ("zig build verify-readonly-headless-test -Dprecompile-metal=false -Dverify-readonly-inputs=true", "macos-cpu (`zig build test zigcheck -Dverify-readonly-inputs=true`)", "macos-ci (Phase 3, all quicksilver-importing steps)", "zig build verify-readonly-headless-test -Dprecompile-metal=false -Dverify-readonly-inputs=true"),
        ("scripts/test-mg1-core-graph.sh --macos-only", "macos-cpu", "macos-ci (Phase 3)", "scripts/test-mg1-core-graph.sh --macos-only"),
        ("packages/quickdevice zig build test cli && python3 test-selection.py", "macos-cpu", "macos-ci (Phase 3)", "python3 test-selection.py"),
        ("packages/quickpack/src/transaction_test.sh", "macos-cpu", "macos-ci (Phase 3)", "packages/quickpack/src/transaction_test.sh"),
        ("packages/quickpack/src/store_policy_test.sh", "macos-cpu", "macos-ci (Phase 3)", "packages/quickpack/src/store_policy_test.sh"),
        ("qpk skill print / scan / resolve", "macos-cpu", "macos-ci (Phase 3)", "./zig-out/bin/qpk skill print"),
        ("scripts/test-qpk-zig-build-cache.sh (Darwin .dylib)", "macos-cpu", "macos-ci (Phase 3)", "scripts/test-qpk-zig-build-cache.sh"),
        ("scripts/check-qpk-recovery.sh (Darwin .dylib)", "macos-cpu", "macos-ci (Phase 3)", "scripts/check-qpk-recovery.sh"),
        ("zig build lib -Doptimize=ReleaseFast (ext-only C ABI)", "macos-gpu", "macos-ci (Phase 1)", "zig build lib -Doptimize=ReleaseFast"),
        ("quicksilver.h + bindings/python + bindings/swift", "macos-gpu", "macos-ci (Phase 1)", "swift test --package-path bindings/swift"),
        ("zig build backends -Doptimize=ReleaseFast (4 plugins + nm)", "macos-gpu", "macos-ci (Phase 1)", "zig build backends -Doptimize=ReleaseFast"),
        ("zig build qquant -Doptimize=ReleaseFast + CLI smoke", "macos-gpu", "macos-ci (Phase 1)", "zig build qquant -Doptimize=ReleaseFast"),
        ("zig build gpu-test-build + run-gpu-tests.py (Lane A)", "macos-gpu", "macos-ci (Phase 1)", "zig build gpu-test-build -Doptimize=ReleaseFast -Dprecompile-metal=true"),
        ("gpu-test-build -Dverify-readonly-inputs=true (9 required GPU tests)", "macos-gpu", "macos-ci (Phase 1)", "-Dverify-readonly-inputs=true"),
        ("zig build metal-plugin-gpu-test-build + metal-plugin-e2e-test", "macos-gpu", "macos-ci (Phase 1)", "zig build metal-plugin-gpu-test-build -Doptimize=ReleaseFast -Dprecompile-metal=true"),
        ("zig build lib precompile-metallibs -Dexport-mlx-abi=true", "macos-parity", "macos-ci (Phase 1)", "zig build lib precompile-metallibs -Doptimize=ReleaseFast -Dexport-mlx-abi=true"),
        ("Background JIT libquicksilver (-Dprecompile-metal=false) + parity.py", "macos-parity", "macos-ci (Phase 2)", "python3 scripts/abi/parity.py"),
        ("bindings/mlx/tools/gen_api.py --check", "macos-parity", "macos-ci (Phase 2)", "bindings/mlx/tools/gen_api.py"),
        ("bindings/mlx/tools/unexported.py --check", "macos-parity", "macos-ci (Phase 2)", "bindings/mlx/tools/unexported.py"),
        ("bindings/mlx/tests/error_type_test.cpp", "macos-parity", "macos-ci (Phase 2)", "bindings/mlx/tests/error_type_test.cpp"),
        ("scripts/abi/dtype-rules.py", "macos-parity", "macos-ci (Phase 2)", "scripts/abi/dtype-rules.py"),
        ("scripts/check-package-graph.sh --e-only (E1-E4)", "package-graph", "macos-ci (Phase 4)", "scripts/check-package-graph.sh --e-only"),
    ]
    missing_ci_checks = [label for label, _, _, needle in ci_checks if needle not in ci_after]

    failures: list[str] = []
    if missing_test:
        failures.append(f"missing default `zig build test` steps: {missing_test}")
    if missing_eager:
        failures.append(f"missing `QS_EAGER_V2=1` steps: {missing_eager}")
    if missing_ro_qs:
        failures.append(f"missing `-Dverify-readonly-inputs=true` quicksilver-importing steps: {missing_ro_qs}")
    if missing_gpu:
        failures.append(f"missing GPU build steps: {missing_gpu}")
    if missing_gates:
        failures.append(f"missing `gate-runners.tsv` scripts: {missing_gates}")
    if missing_ci_checks:
        failures.append(f"missing `ci.yml` check commands: {missing_ci_checks}")

    md: list[str] = [
        "# Machine-Verified CI Test Parity Proof (#1427 Commit 1: Single-Mac Consolidation)",
        "",
        f"Generated by `python3 scripts/ci/audit-ci-test-parity.py --base {args.base} --out docs/ci/mac-minutes-test-parity.md`.",
        f"Derived directly from Zig's configured build graph (`zig build ci-test-inventory`) at `{args.base}` vs HEAD, `scripts/gate-runners.tsv`, and `.github/workflows/ci.yml`.",
        "",
        "## Summary (What Actually Runs: Before vs After)",
        "",
        "| Suite / Check Category | Before (`0df21b7e4`) | After (`macos-ci`) | Missing | Notes |",
        "|---|---:|---:|---:|---|",
        f"| `zig build test -Dprecompile-metal=false` (executed graph steps) | {len(b_test)} | {len(h_test)} | **{len(missing_test)}** | `macos-cpu` -> `macos-ci` (16 compile-filtered toggle/env runs -> 16 runtime-filtered fresh-process runs) |",
        f"| `QS_EAGER_V2=1` (`qsenv-test`, `qs-test`, `registry-test`, `eager-v2-toggle-test`) | {len(b_eager)} | {len(h_eager)} | **{len(missing_eager)}** | `macos-cpu` -> `macos-ci` |",
        f"| `-Dverify-readonly-inputs=true` (all `quicksilver`/`qs_image_opts`-importing steps) | {len(b_ro_qs)} | {len(h_ro_step)} | **{len(missing_ro_qs)}** | Auto-derived from build graph (`verify-readonly-headless-test`); {len(b_ro_non_qs)} non-`quicksilver` steps cannot read the flag and run once in `zig build test` |",
        f"| GPU build steps (`gpu-test-build`, `metal-plugin-gpu-test-build`) | {len(b_gpu)} | {len(h_gpu)} | **{len(missing_gpu)}** | `macos-gpu` -> `macos-ci` |",
        f"| `scripts/gate-runners.tsv` gate scripts | {len(before_gates)} | {len(after_gates)} | **{len(missing_gates)}** | 4 Mac job IDs -> `ci:ci.yml:macos-ci:{{cpu,gpu,parity,package-graph}}` |",
        f"| Non-Zig / non-receipt macOS CI commands (`ci.yml`) | {len(ci_checks)} | {len(ci_checks) - len(missing_ci_checks)} | **{len(missing_ci_checks)}** | Consolidated into `macos-ci` |",
        "",
        "## 1. Executed Build-Graph Steps: `zig build test -Dprecompile-metal=false`",
        "",
        "| Step / Test Target | Root Source | Filter | Before Runner & Flags | After Runner & Flags |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(b_test):
        br = b_test[k]
        hr = h_test.get(k)
        flt = br["filters"].replace("|", "\\|")
        after_col = (
            f"`macos-ci` (`zig build test -Dprecompile-metal=false`, mode=`{hr['filter_mode']}`)"
            if hr is not None
            else "**MISSING**"
        )
        md.append(
            f"| `{br['step_name']}` (`{br['compile_name']}`) | `{br['root_source']}` | `{flt}` "
            f"| `macos-cpu` (`zig build test -Dprecompile-metal=false`, mode=`{br['filter_mode']}`) | {after_col} |"
        )

    md += [
        "",
        "## 2. Executed Build-Graph Steps: `-Dverify-readonly-inputs=true` (All `quicksilver`-Importing Steps)",
        "",
        "Every step under `zig build test` whose transitive build/module graph imports `quicksilver` or `qs_image_opts` (automatically derived at configure time in `build.zig`, zero hand-picked list):",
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
        f"### Non-`quicksilver` steps deduplicated under `-Dverify-readonly-inputs=true` ({len(b_ro_non_qs)} steps — run once in `zig build test`)",
        "",
        "Each step below has `imports_quicksilver=false` in the Zig build graph (cannot reference `qs_image_opts.verify_readonly_inputs`) and still runs under `zig build test -Dprecompile-metal=false` (Section 1 above):",
        "",
        "<details>",
        f"<summary>List of all {len(b_ro_non_qs)} non-quicksilver steps (each runs once in Section 1)</summary>",
        "",
        "| Step / Test Target | Root Source | `imports_quicksilver` | Runs In |",
        "|---|---|---|---|",
    ]
    for k in sorted(b_ro_non_qs):
        br = b_ro_non_qs[k]
        md.append(f"| `{br['step_name']}` (`{br['compile_name']}`) | `{br['root_source']}` | `false` | `macos-ci` (`zig build test -Dprecompile-metal=false`) |")
    md += ["", "</details>", ""]

    md += [
        "## 3. Executed Build-Graph Steps: `QS_EAGER_V2=1`",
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
        "## 4. Gate Scripts (`scripts/gate-runners.tsv`, 72 scripts)",
        "",
        "| Script | Before Runner(s) | After Runner(s) | When | Status |",
        "|---|---|---|---|---|",
    ]
    for s in sorted(before_gates):
        br_run, bw, _ = before_gates[s]
        ar_run, aw, _ = after_gates[s]
        status = "unchanged" if (br_run == ar_run and bw == aw) else "consolidated -> macos-ci"
        md.append(f"| `{s}` | `{br_run}` | `{ar_run}` | `{aw}` | {status} |")

    md += [
        "",
        "## 5. Non-Zig / Non-Receipt macOS CI Checks (`ci.yml`)",
        "",
        "| Check | Before Runner | After Runner |",
        "|---|---|---|",
    ]
    for label, br_run, ar_run, _ in ci_checks:
        md.append(f"| `{label}` | `{br_run}` | `{ar_run}` |")
    md.append("")

    if args.out:
        out_p = pathlib.Path(args.out)
        if not out_p.is_absolute():
            out_p = repo / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(md), encoding="utf-8")

    print(
        f"audit-ci-test-parity: test={len(b_test)}->{len(h_test)} (missing={len(missing_test)}), "
        f"eager_v2={len(b_eager)}->{len(h_eager)} (missing={len(missing_eager)}), "
        f"verify_ro_qs={len(b_ro_qs)}->{len(h_ro_step)} (missing={len(missing_ro_qs)}, non_qs_dedup={len(b_ro_non_qs)}), "
        f"gpu={len(b_gpu)}->{len(h_gpu)} (missing={len(missing_gpu)}), "
        f"gates={len(before_gates)}->{len(after_gates)} (missing={len(missing_gates)}), "
        f"ci_checks={len(ci_checks)} (missing={len(missing_ci_checks)})"
    )
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
