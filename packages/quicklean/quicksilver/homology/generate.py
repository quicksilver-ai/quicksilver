#!/usr/bin/env python3
"""Generate METAL-HOMOLOGY.tsv fresh from Metal Clang JSON ASTs (L46 / #238).

Language-engine AST dumping is delegated to the `metalean` Quickpack plugin
(`dump.sh --kernels`). `targets/homology-map.tsv` provides the curated pairing
input list (which Quicksilver kernel replaces which MLX kernel); this generator
validates 100% AST coverage of every compiler-discovered Quicksilver kernel,
switch case, and pinned MLX target, computes source spans and SHA-256 digests,
and emits fresh output with `status = unverified` waiting for automated
generated obligations (#298) and the verdict ledger (#238).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass

TSV_HEADER = [
    "qs_kernel",
    "qs_span",
    "qs_sha256",
    "family",
    "mlx_kernel",
    "mlx_span",
    "mlx_sha256",
    "template_instantiation",
    "status",
    "theorem",
]

VALID_KINDS = {"homologous", "non-homologous"}
VALID_STATUSES = {"unverified", "non-homologous"}
INLINE_SPLITK_ACCUM_FILE = "src/mlx_nax_gemm.zig"
INLINE_SPLITK_ACCUM_KERNEL = "qs_mlx_gemm_splitk_accum_bf16_f32"


@dataclass
class AstDecl:
    file: str
    kind: str
    name: str
    short_name: str
    host_name: str
    template_args: list[str]
    start: int
    stop: int
    template_start: int
    template_stop: int
    switch_cases: list[str]
    attrs: list[dict]


def line_range(source: bytes, start: int, stop: int) -> tuple[int, int]:
    if start < 0 or stop <= start or stop > len(source):
        raise ValueError(f"invalid byte span [{start}, {stop}) for {len(source)}-byte file")
    start_line = source.count(b"\n", 0, start) + 1
    end_pos = stop - 1
    while end_pos > start and source[end_pos : end_pos + 1] in (b"\n", b"\r"):
        end_pos -= 1
    end_line = source.count(b"\n", 0, end_pos) + 1
    return start_line, end_line


def sha256_bytes(chunks: list[bytes]) -> str:
    h = hashlib.sha256()
    for i, c in enumerate(chunks):
        if i > 0:
            h.update(b"\n")
        h.update(c)
    return h.hexdigest()


def run_metalean_kernels(
    metalean: pathlib.Path,
    source_path: pathlib.Path,
    file_label: str,
    std: str,
    include_dirs: list[pathlib.Path],
    prelude_files: list[pathlib.Path],
) -> list[AstDecl]:
    cmd = [
        "bash",
        str(metalean / "dump.sh"),
        "--kernels",
        "--std",
        std,
        "--file",
        file_label,
    ]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    for pre in prelude_files:
        cmd.extend(["--prelude", str(pre)])
    cmd.append(str(source_path))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"metalean --kernels failed for {file_label} (exit {proc.returncode}):\n{proc.stderr}"
        )

    decls: list[AstDecl] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        decls.append(
            AstDecl(
                file=obj["file"],
                kind=obj["kind"],
                name=obj["name"],
                short_name=obj["short_name"],
                host_name=obj.get("host_name", ""),
                template_args=obj.get("template_args", []),
                start=int(obj["start"]),
                stop=int(obj["stop"]),
                template_start=int(obj.get("template_start", -1)),
                template_stop=int(obj.get("template_stop", -1)),
                switch_cases=[str(c) for c in obj.get("switch_cases", [])],
                attrs=obj.get("attrs", []),
            )
        )
    return decls


def resolve_host_name(decl: AstDecl, source: bytes) -> tuple[str, int, int]:
    """Resolve [[host_name("...")]] from the AST attribute span."""
    attr_start = decl.start
    attr_stop = decl.stop
    for attr in decl.attrs:
        if attr.get("kind", "").endswith("HostNameAttr"):
            a_start = int(attr.get("start", -1))
            a_stop = int(attr.get("stop", -1))
            if 0 <= a_start < a_stop <= len(source):
                attr_start, attr_stop = a_start, a_stop
            break

    if decl.host_name:
        cleaned = decl.host_name.strip()
        if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
            cleaned = cleaned[1:-1]
        if cleaned:
            return cleaned, attr_start, attr_stop

    if 0 <= attr_start < attr_stop <= len(source):
        snippet = source[attr_start:attr_stop].decode("utf-8", errors="replace")
        m = re.search(r'"([^"]+)"', snippet)
        if m:
            return m.group(1), attr_start, attr_stop
        line_start = source.rfind(b"\n", 0, attr_start) + 1
        line_end = source.find(b"\n", attr_start)
        if line_end == -1:
            line_end = len(source)
        line_text = source[line_start:line_end].decode("utf-8", errors="replace")
        m = re.search(r'"([^"]+)"', line_text)
        if m:
            return m.group(1), line_start, line_end

    raise RuntimeError(
        f"Unable to resolve host_name for kernel_instantiation {decl.name} in {decl.file}"
    )


def extract_inline_splitk_accum(zig_path: pathlib.Path) -> tuple[bytes, int]:
    """Extract inline SPLITK_ACCUM_SOURCE MSL literal and its 1-based starting line."""
    lines = zig_path.read_text(encoding="utf-8").splitlines(keepends=True)
    in_lit = False
    msl_lines: list[str] = []
    start_line = 0
    for lineno, line in enumerate(lines, 1):
        if not in_lit:
            if "const SPLITK_ACCUM_SOURCE" in line:
                in_lit = True
            continue
        stripped = line.lstrip()
        if stripped.startswith("\\\\"):
            if start_line == 0:
                start_line = lineno
            msl_lines.append(stripped[2:])
        elif msl_lines:
            break
    if not msl_lines:
        raise RuntimeError(f"Failed to locate SPLITK_ACCUM_SOURCE in {zig_path}")
    return "".join(msl_lines).encode("utf-8"), start_line


def discover_quicksilver(
    repo_root: pathlib.Path, metalean: pathlib.Path
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], dict]]:
    """Return (kernels, helpers) keyed by (rel_file, name)."""
    kernels: dict[tuple[str, str], dict] = {}
    helpers: dict[tuple[str, str], dict] = {}

    metal_dir = repo_root / "src/metal"
    gemm_prelude = metal_dir / "qs_mlx_nax_gemm.metal"

    for metal_path in sorted(metal_dir.glob("*.metal")):
        rel = metal_path.relative_to(repo_root).as_posix()
        source = metal_path.read_bytes()
        std = "4.0" if "nax" in metal_path.name else "3.2"
        preludes = (
            [gemm_prelude]
            if metal_path.name.endswith(("_splitk.metal", "_fused.metal"))
            else []
        )
        decls = run_metalean_kernels(metalean, metal_path, rel, std, [], preludes)

        instantiated_templates: set[str] = set()
        for d in decls:
            if d.kind == "kernel_instantiation":
                instantiated_templates.add(d.name)
                instantiated_templates.add(d.short_name)

        for d in decls:
            if d.kind in ("function", "function_template"):
                s_line, e_line = line_range(source, d.start, d.stop)
                info = {
                    "span": f"{s_line}-{e_line}",
                    "bytes": source[d.start : d.stop],
                    "switch_cases": d.switch_cases,
                }
                helpers[(rel, d.short_name)] = info
                helpers[(rel, d.name)] = info
            elif d.kind == "kernel":
                s_line, e_line = line_range(source, d.start, d.stop)
                kernels[(rel, d.short_name)] = {
                    "span": f"{s_line}-{e_line}",
                    "bytes": [source[d.start : d.stop]],
                    "switch_cases": d.switch_cases,
                    "kind": "kernel",
                }
            elif d.kind == "kernel_instantiation":
                host_name, a_start, a_stop = resolve_host_name(d, source)
                t_start = d.template_start if d.template_start >= 0 else d.start
                t_stop = d.template_stop if d.template_stop > t_start else d.stop
                ts_line, te_line = line_range(source, t_start, t_stop)
                as_line, ae_line = line_range(source, a_start, a_stop)
                span_str = f"{ts_line}-{te_line}+{as_line}-{ae_line}"
                chunks = [source[t_start:t_stop], source[a_start:a_stop]]
                kernels[(rel, host_name)] = {
                    "span": span_str,
                    "bytes": chunks,
                    "switch_cases": d.switch_cases,
                    "kind": "kernel_instantiation",
                }
            elif d.kind == "kernel_template":
                if d.name in instantiated_templates or d.short_name in instantiated_templates:
                    continue
                s_line, e_line = line_range(source, d.start, d.stop)
                kernels[(rel, d.short_name)] = {
                    "span": f"{s_line}-{e_line}",
                    "bytes": [source[d.start : d.stop]],
                    "switch_cases": d.switch_cases,
                    "kind": "kernel_template",
                }

    # Also discover the inline MSL kernel in src/mlx_nax_gemm.zig via metalean.
    zig_path = repo_root / INLINE_SPLITK_ACCUM_FILE
    if zig_path.is_file():
        msl_bytes, zig_base_line = extract_inline_splitk_accum(zig_path)
        with tempfile.TemporaryDirectory() as td:
            tmp_msl = pathlib.Path(td) / "splitk_accum.metal"
            tmp_msl.write_bytes(msl_bytes)
            decls = run_metalean_kernels(
                metalean, tmp_msl, INLINE_SPLITK_ACCUM_FILE, "3.2", [], []
            )
            for d in decls:
                if d.kind == "kernel":
                    s_off, e_off = line_range(msl_bytes, d.start, d.stop)
                    s_line = zig_base_line + s_off - 1
                    e_line = zig_base_line + e_off - 1
                    kernels[(INLINE_SPLITK_ACCUM_FILE, d.short_name)] = {
                        "span": f"{s_line}-{e_line}",
                        "bytes": [msl_bytes[d.start : d.stop]],
                        "switch_cases": d.switch_cases,
                        "kind": "kernel",
                    }

    return kernels, helpers


def discover_mlx(
    mlx_src: pathlib.Path,
    metalean: pathlib.Path,
    preludes_cfg: dict[str, dict],
    mlx_files: set[str],
) -> dict[tuple[str, str], dict]:
    """Discover pinned MLX declarations via metalean --kernels."""
    found: dict[tuple[str, str], list[tuple[int, int, bytes]]] = defaultdict(list)

    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        for rel in sorted(mlx_files):
            if rel not in preludes_cfg:
                raise RuntimeError(f"MLX file missing from mlx-preludes.json: {rel}")
            cfg = preludes_cfg[rel]
            full_path = mlx_src / rel
            if not full_path.is_file():
                raise RuntimeError(f"Pinned MLX file not found: {full_path}")
            source = full_path.read_bytes()
            pre_files: list[pathlib.Path] = []
            if cfg.get("preludes"):
                pre_path = td_path / (rel.replace("/", "_") + ".pre.h")
                pre_path.write_text("\n".join(cfg["preludes"]) + "\n", encoding="utf-8")
                pre_files.append(pre_path)

            decls = run_metalean_kernels(
                metalean,
                full_path,
                rel,
                cfg.get("std", "3.2"),
                [mlx_src],
                pre_files,
            )
            for d in decls:
                if d.kind not in (
                    "kernel",
                    "kernel_template",
                    "function",
                    "function_template",
                    "functor_struct",
                    "class_template",
                ):
                    continue
                s_line, e_line = line_range(source, d.start, d.stop)
                chunk = source[d.start : d.stop]
                found[(rel, d.name)].append((s_line, e_line, chunk))
                if d.short_name != d.name:
                    found[(rel, d.short_name)].append((s_line, e_line, chunk))

    resolved: dict[tuple[str, str], dict] = {}
    for key, entries in found.items():
        # Deduplicate identical spans (e.g. if short_name == name).
        uniq: list[tuple[int, int, bytes]] = []
        seen_spans: set[tuple[int, int]] = set()
        for s_line, e_line, chunk in entries:
            if (s_line, e_line) not in seen_spans:
                seen_spans.add((s_line, e_line))
                uniq.append((s_line, e_line, chunk))
        uniq.sort(key=lambda x: (x[0], x[1]))
        span_str = "+".join(f"{s}-{e}" for s, e, _ in uniq)
        resolved[key] = {
            "span": f"{key[0]}:{span_str}",
            "sha256": sha256_bytes([c for _, _, c in uniq]),
        }
    return resolved


def load_homology_map(map_path: pathlib.Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with map_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        expected = [
            "qs_file",
            "qs_kernel",
            "qs_op",
            "qs_helper",
            "family",
            "mlx_file",
            "mlx_kernel",
            "template_instantiation",
            "kind",
            "notes",
        ]
        if reader.fieldnames != expected:
            raise RuntimeError(
                f"Unexpected homology-map.tsv header: {reader.fieldnames!r} != {expected!r}"
            )
        for idx, row in enumerate(reader, 2):
            if row["kind"] not in VALID_KINDS:
                raise RuntimeError(f"{map_path}:{idx}: invalid kind {row['kind']!r}")
            rows.append(row)
    return rows


def base_kernel_name(qs_kernel: str) -> str:
    return qs_kernel.split("[", 1)[0].split("@", 1)[0]


def build_tsv_rows(
    map_rows: list[dict[str, str]],
    qs_kernels: dict[tuple[str, str], dict],
    qs_helpers: dict[tuple[str, str], dict],
    mlx_decls: dict[tuple[str, str], dict],
) -> list[list[str]]:
    errors: list[str] = []
    seen_row_names: set[str] = set()
    covered_kernels: set[tuple[str, str]] = set()
    covered_ops: dict[tuple[str, str], set[str]] = defaultdict(set)
    kernel_helpers: dict[tuple[str, str], set[str]] = defaultdict(set)

    out_rows: list[list[str]] = []

    for row in map_rows:
        qs_file = row["qs_file"]
        qs_kernel = row["qs_kernel"]
        base_name = base_kernel_name(qs_kernel)
        qs_op = row["qs_op"]
        qs_helper_field = row["qs_helper"]
        family = row["family"]
        mlx_file = row["mlx_file"]
        mlx_kernel = row["mlx_kernel"]
        template_inst = row["template_instantiation"]
        kind = row["kind"]

        if qs_kernel in seen_row_names:
            errors.append(f"Duplicate qs_kernel in homology-map.tsv: {qs_kernel}")
            continue
        seen_row_names.add(qs_kernel)

        key = (qs_file, base_name)
        if key not in qs_kernels:
            errors.append(f"Stale/unknown Quicksilver kernel in homology-map.tsv: {qs_file}:{base_name}")
            continue
        covered_kernels.add(key)

        if kind == "non-homologous" and ("_mlx_" in base_name or base_name.startswith("qs_mlx_")):
            errors.append(f"MLX-homologous kernel cannot be marked non-homologous: {qs_kernel}")

        kinfo = qs_kernels[key]
        span_parts = [kinfo["span"]]
        hash_chunks = list(kinfo["bytes"])

        if qs_op != "-":
            covered_ops[key].add(qs_op)

        if qs_helper_field != "-":
            for helper_name in qs_helper_field.split(","):
                helper_name = helper_name.strip()
                hkey = (qs_file, helper_name)
                if hkey not in qs_helpers:
                    errors.append(f"Missing helper {helper_name} in {qs_file} for {qs_kernel}")
                    continue
                hinfo = qs_helpers[hkey]
                span_parts.append(hinfo["span"])
                hash_chunks.append(hinfo["bytes"])
                kernel_helpers[key].add(helper_name)

        qs_span = f"{qs_file}:{'+'.join(span_parts)}"
        qs_sha = sha256_bytes(hash_chunks)

        if kind == "non-homologous":
            reason = (row.get("notes") or "").strip()
            if not reason or reason == "-":
                errors.append(
                    f"non-homologous row requires a non-empty reason in notes: {qs_kernel}"
                )
            if mlx_file != "-" or mlx_kernel != "-":
                errors.append(f"non-homologous row must use '-' for mlx_file/mlx_kernel: {qs_kernel}")
            mlx_span = "-"
            mlx_sha = "-"
            status = "non-homologous"
            theorem = "-"
        else:
            mkey = (mlx_file, mlx_kernel)
            if mkey not in mlx_decls:
                errors.append(
                    f"Pinned MLX target not found in AST: {mlx_file}:{mlx_kernel} (for {qs_kernel})"
                )
                mlx_span = "-"
                mlx_sha = "-"
            else:
                mlx_span = mlx_decls[mkey]["span"]
                mlx_sha = mlx_decls[mkey]["sha256"]

            status = "unverified"
            theorem = "-"

        out_rows.append(
            [
                qs_kernel,
                qs_span,
                qs_sha,
                family,
                mlx_kernel,
                mlx_span,
                mlx_sha,
                template_inst,
                status,
                theorem,
            ]
        )

    # Fail closed on any unmapped compiler-discovered Quicksilver kernel.
    unmapped = sorted(set(qs_kernels.keys()) - covered_kernels)
    for rel, name in unmapped:
        errors.append(f"Unmapped Quicksilver Metal kernel discovered by AST: {rel}:{name}")

    # Fail closed on any unmapped switch cases in switch-dispatched kernels or helpers.
    for key, kinfo in sorted(qs_kernels.items()):
        rel, name = key
        # Check inline switch(p.op) kernels (exclude qs_cast_any whose switches are dtype IDs).
        if name != "qs_cast_any" and kinfo["switch_cases"]:
            expected_cases = set(kinfo["switch_cases"])
            missing = sorted(expected_cases - covered_ops.get(key, set()), key=lambda s: int(s))
            if missing:
                errors.append(
                    f"Unmapped switch cases in {rel}:{name}: {missing}"
                )
        # Check switch-dispatched helpers (e.g. qs_apply_unary_f, qs_apply_bin_f, qs_apply_cmp_f).
        for helper_name in sorted(kernel_helpers.get(key, set())):
            hinfo = qs_helpers.get((rel, helper_name))
            if hinfo and hinfo["switch_cases"]:
                expected_cases = set(hinfo["switch_cases"])
                missing = sorted(expected_cases - covered_ops.get(key, set()), key=lambda s: int(s))
                if missing:
                    errors.append(
                        f"Unmapped switch cases via helper {helper_name} in {rel}:{name}: {missing}"
                    )

    if errors:
        msg = "\n".join(f"  - {e}" for e in errors)
        raise RuntimeError(f"Homology map validation failed ({len(errors)} error(s)):\n{msg}")

    out_rows.sort(key=lambda r: (r[3], r[0]))
    return out_rows


def format_tsv(rows: list[list[str]]) -> str:
    lines = ["\t".join(TSV_HEADER)]
    for r in rows:
        lines.append("\t".join(r))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate METAL-HOMOLOGY.tsv from compiler ASTs")
    qs_dir = pathlib.Path(__file__).resolve().parent.parent
    default_repo = qs_dir.parents[2]
    parser.add_argument("--repo-root", type=pathlib.Path, default=default_repo)
    parser.add_argument("--metalean", type=pathlib.Path, default=None)
    parser.add_argument("--mlx-src", type=pathlib.Path, default=None)
    parser.add_argument(
        "--map",
        type=pathlib.Path,
        default=qs_dir / "targets/homology-map.tsv",
    )
    parser.add_argument(
        "--preludes",
        type=pathlib.Path,
        default=qs_dir / "targets/mlx-preludes.json",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        required=True,
    )
    args = parser.parse_args()

    metalean = args.metalean or (
        pathlib.Path(os.environ["METALEAN"]) if os.environ.get("METALEAN") else None
    )
    mlx_src = args.mlx_src or (
        pathlib.Path(os.environ["MLX_SRC"]) if os.environ.get("MLX_SRC") else None
    )
    if not metalean or not metalean.is_dir():
        print("INCOMPLETE: --metalean or METALEAN env var is required", file=sys.stderr)
        return 2
    if not mlx_src or not mlx_src.is_dir():
        print("INCOMPLETE: --mlx-src or MLX_SRC env var is required", file=sys.stderr)
        return 2

    map_rows = load_homology_map(args.map)
    preludes_cfg = json.loads(args.preludes.read_text(encoding="utf-8"))
    mlx_files = {r["mlx_file"] for r in map_rows if r["mlx_file"] != "-"}

    qs_kernels, qs_helpers = discover_quicksilver(args.repo_root, metalean)
    mlx_decls = discover_mlx(mlx_src, metalean, preludes_cfg, mlx_files)
    out_rows = build_tsv_rows(map_rows, qs_kernels, qs_helpers, mlx_decls)
    if not out_rows:
        print("ERROR: homology generator produced 0 rows", file=sys.stderr)
        return 1
    generated = format_tsv(out_rows)

    counts = defaultdict(int)
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    non_homologous: list[str] = []
    for r in out_rows:
        st = r[8]
        fam = r[3]
        counts[st] += 1
        by_family[fam][st] += 1
        if st == "non-homologous":
            non_homologous.append(r[0])

    print(
        f"METAL-HOMOLOGY PAIRED (MLX vs Quicksilver): total={counts['unverified']} "
        f"(unverified={counts['unverified']}; verdicts owned by ledger)"
    )
    print(
        f"METAL-HOMOLOGY NON-HOMOLOGOUS (Quicksilver-only): total={counts['non-homologous']}"
    )
    for fam in sorted(by_family):
        fc = by_family[fam]
        print(
            f"  family {fam}: unverified={fc['unverified']} non-homologous={fc['non-homologous']}"
        )
    if non_homologous:
        print(f"  Quicksilver-only (non-homologous, {len(non_homologous)}): {', '.join(non_homologous)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Generated {args.output} ({len(out_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
