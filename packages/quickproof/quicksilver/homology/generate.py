#!/usr/bin/env python3
"""Generate METAL-HOMOLOGY.tsv fresh from Metal Clang JSON ASTs (L43, L46, L47, L49, L50, L51 / #238).

Language-engine AST dumping is delegated to the `metalean` Quickpack plugin
(`dump.sh --filter`). `targets/homology-map.tsv` provides the curated pairing
input list (which Quicksilver kernel replaces which MLX kernel); this generator
validates 100% AST coverage of every compiler-discovered Quicksilver kernel,
switch case (no out-of-range, non-switch, or duplicate `qs_op`), pinned MLX
target, real MLX `.metal` instantiation (or Clang-compiled JIT instantiation
for JIT-only indexing headers), and device buffer element type compatibility
between both ASTs. It computes source spans and SHA-256 digests and emits fresh
output with `status = unverified` waiting for automated generated obligations
(#298) and the verdict ledger (#238).

Scope limit on inline MSL discovery:
  Production inline MSL discovery currently scans ONLY `const SPLITK_ACCUM_SOURCE`
  in `src/mlx_nax_gemm.zig` (all other inline MSL literals in the repo live in
  tests or user custom-kernel strings). Any new production inline MSL kernel
  added elsewhere must be moved to `src/metal/*.metal` or registered here.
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
    "kind",
    "mlx_kernel",
    "mlx_span",
    "mlx_sha256",
    "template_instantiation",
    "buffer_mismatch",
    "binding",
    "binding_sha256",
    "status",
    "theorem",
]

VALID_KINDS = {"homologous", "adapted", "non-homologous"}
VALID_STATUSES = {"unverified", "non-homologous"}
BUF_MISMATCH_RE = re.compile(r"\bbuf_mismatch=([^\s;]+(?:;[^\s;]+)*)")
BINDING_SCHEMA = "quicksilver/homology-binding/v1"

BUILTIN_ROLE_ATTRS: dict[str, set[str]] = {
    "threadgroup_position_in_grid": {"MetalThreadGroupPosGridAttr"},
    "thread_in_threadgroup": {"MetalThreadIndexGroupAttr", "MetalThreadPosGroupAttr"},
    "threads_per_threadgroup": {"MetalThreadsPerGroupAttr"},
    "thread_index_in_simdgroup": {"MetalThreadIndexSIMDGroupAttr"},
    "simdgroup_index_in_threadgroup": {"MetalSIMDGroupIndexGroupAttr"},
}

# Production inline MSL discovery scope limit: only SPLITK_ACCUM_SOURCE in
# src/mlx_nax_gemm.zig is scanned; new production inline MSL kernels elsewhere
# will not be discovered unless moved to src/metal/*.metal or registered here.
INLINE_SPLITK_ACCUM_FILE = "src/mlx_nax_gemm.zig"
INLINE_SPLITK_ACCUM_KERNEL = "qs_mlx_gemm_splitk_accum_bf16_f32"

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
KERNELS_PARAMS_JQ = SCRIPT_DIR / "kernels_params.jq"
MLX_INST_PARAMS_JQ = SCRIPT_DIR / "mlx_inst_params.jq"

INST_DECLTYPE_RE = re.compile(
    r"template\s+\[\[host_name\(\s*([^)]+?)\s*\)\]\]\s*\[\[kernel\]\]\s*"
    r"decltype\(([^;]+?)\)\s*([^;]+?);"
)
INST_VOID_START_RE = re.compile(
    r"template\s+\[\[host_name\(\s*([^)]+?)\s*\)\]\]\s*\[\[kernel\]\]\s*"
    r"void\s+([A-Za-z_][A-Za-z0-9_]*)\s*<"
)
HOST_NAME_ATTR_RE = re.compile(r'\bhost_name\s*\(\s*((?:"[^"]*"\s*)+)\)')


@dataclass
class AstDecl:
    file: str
    kind: str
    name: str
    short_name: str
    host_name: str
    template_args: list[str]
    template_type_params: list[str]
    start: int
    stop: int
    template_start: int
    template_stop: int
    switch_cases: list[str]
    op_eq_cases: list[str]
    attrs: list[dict]
    params: list[dict]
    fields: list[dict]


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


def join_c_string_literals(raw: str) -> str:
    parts = re.findall(r'"([^"]*)"', raw)
    return "".join(parts)


def extract_balanced_angles(text: str, lt_pos: int) -> tuple[str, int]:
    depth = 0
    for i in range(lt_pos, len(text)):
        ch = text[i]
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                return text[lt_pos : i + 1], i + 1
    raise ValueError("Unbalanced template angle brackets")


def parse_top_level_args(args_str: str) -> list[str]:
    s = args_str.strip()
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1]
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch == "<":
            depth += 1
            cur.append(ch)
        elif ch == ">":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        tail = "".join(cur).strip()
        if tail:
            parts.append(tail)
    return parts


def canon_element_type(raw: str) -> str:
    t = re.sub(r"\s+", " ", raw.strip()).replace("metal::", "")
    m = re.match(r".*\bmlx_atomic<\s*([^>]+?)\s*>", t)
    if m:
        t = m.group(1)
    t_base = re.sub(r"\b(const|device|constant|threadgroup|volatile)\b", "", t)
    t_base = t_base.replace("*", "").replace("&", "").strip()
    t_base = re.sub(r"\s+", " ", t_base)
    aliases = {
        "bfloat": "bfloat16_t",
        "bfloat16": "bfloat16_t",
        "bf16": "bfloat16_t",
        "float16_t": "half",
        "float16": "half",
        "f16": "half",
        "float32": "float",
        "f32": "float",
        "int": "int32_t",
        "i32": "int32_t",
        "int32": "int32_t",
        "uint": "uint32_t",
        "u32": "uint32_t",
        "uint32": "uint32_t",
        "unsigned int": "uint32_t",
        "long": "int64_t",
        "i64": "int64_t",
        "int64": "int64_t",
        "long long": "int64_t",
        "ulong": "uint64_t",
        "u64": "uint64_t",
        "uint64": "uint64_t",
        "unsigned long": "uint64_t",
        "unsigned long long": "uint64_t",
        "short": "int16_t",
        "i16": "int16_t",
        "int16": "int16_t",
        "ushort": "uint16_t",
        "u16": "uint16_t",
        "uint16": "uint16_t",
        "unsigned short": "uint16_t",
        "char": "int8_t",
        "signed char": "int8_t",
        "i8": "int8_t",
        "int8": "int8_t",
        "uchar": "uint8_t",
        "unsigned char": "uint8_t",
        "u8": "uint8_t",
        "uint8": "uint8_t",
        "bool_": "bool",
    }
    return aliases.get(t_base, t_base)


def extract_device_buffers(params: list[dict]) -> list[tuple[str, str, str]]:
    """Return [(ro|rw, param_name, canonical_element_type), ...] for all device pointer parameters."""
    bufs: list[tuple[str, str, str]] = []
    for p in params:
        q = p.get("desugared") or p.get("qual") or ""
        if "device" in q and "*" in q:
            mode = "ro" if re.search(r"\bconst\b", q) else "rw"
            bufs.append((mode, p.get("name", ""), canon_element_type(q)))
    return bufs


def template_args_match(src_args: list[str], ast_args: list[str]) -> bool:
    """Match preprocessed source template args against Clang AST TemplateArgument spellings."""
    if len(src_args) > len(ast_args):
        return False
    for s, a in zip(src_args, ast_args):
        s, a = s.strip(), a.strip()
        if s == a:
            continue
        if s in ("true", "1") and a in ("1", "-1", "true"):
            continue
        if s in ("false", "0") and a in ("0", "false"):
            continue
        if canon_element_type(s) == canon_element_type(a):
            continue
        if "<" in s and "<" in a:
            sn, sa = s.split("<", 1)
            an, aa = a.split("<", 1)
            if sn.strip() == an.strip():
                if aa.strip() == ">":
                    continue
                if template_args_match(
                    parse_top_level_args("<" + sa), parse_top_level_args("<" + aa)
                ):
                    continue
        return False
    return True


def parse_preprocessed_instantiations(
    preprocessed_src: str,
) -> tuple[list[tuple[str, str, list[str], str]], list[tuple[int, int]]]:
    """Parse compiler-preprocessed Metal output into [(host_name, tpl_name, args, stmt)] and spans."""
    entries: list[tuple[str, str, list[str], str]] = []
    spans: list[tuple[int, int]] = []

    for m in INST_DECLTYPE_RE.finditer(preprocessed_src):
        hn = join_c_string_literals(m.group(1))
        if not hn:
            continue
        fn_expr = re.sub(r"\s+", " ", m.group(3).strip())
        if "<" in fn_expr:
            tname = fn_expr.split("<", 1)[0].strip()
            targs = parse_top_level_args(fn_expr[len(tname) :])
        else:
            tname = fn_expr
            targs = []
        entries.append((hn, tname, targs, m.group(0)))
        spans.append((m.start(), m.end()))

    for m in INST_VOID_START_RE.finditer(preprocessed_src):
        hn = join_c_string_literals(m.group(1))
        if not hn:
            continue
        tname = m.group(2)
        args_str, end_pos = extract_balanced_angles(preprocessed_src, m.end() - 1)
        semi = preprocessed_src.find(";", end_pos)
        if semi == -1:
            raise RuntimeError(f"Unterminated kernel instantiation for host_name {hn!r}")
        stmt = preprocessed_src[m.start() : semi + 1]
        targs = parse_top_level_args(args_str)
        entries.append((hn, tname, targs, stmt))
        spans.append((m.start(), semi + 1))

    return entries, spans


def preprocess_metal(
    source_path: pathlib.Path,
    std: str,
    include_dirs: list[pathlib.Path],
    prelude_files: list[pathlib.Path],
) -> str:
    cmd = ["xcrun", "-sdk", "macosx", "metal", f"-std=metal{std}", "-E", "-P"]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    for pre in prelude_files:
        cmd.extend(["-include", str(pre)])
    cmd.append(str(source_path))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"xcrun metal -E -P failed for {source_path} (exit {proc.returncode}):\n{proc.stderr}"
        )
    return proc.stdout


def run_metalean_filter(
    metalean: pathlib.Path,
    jq_filter: pathlib.Path,
    source_path: pathlib.Path,
    file_label: str,
    std: str,
    include_dirs: list[pathlib.Path],
    prelude_files: list[pathlib.Path],
) -> list[dict]:
    cmd = [
        "bash",
        str(metalean / "dump.sh"),
        "--filter",
        str(jq_filter),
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
            f"metalean AST dump failed for {file_label} (exit {proc.returncode}):\n{proc.stderr}"
        )

    out: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


def run_metalean_kernels(
    metalean: pathlib.Path,
    source_path: pathlib.Path,
    file_label: str,
    std: str,
    include_dirs: list[pathlib.Path],
    prelude_files: list[pathlib.Path],
) -> list[AstDecl]:
    objs = run_metalean_filter(
        metalean,
        KERNELS_PARAMS_JQ,
        source_path,
        file_label,
        std,
        include_dirs,
        prelude_files,
    )
    decls: list[AstDecl] = []
    for obj in objs:
        decls.append(
            AstDecl(
                file=obj["file"],
                kind=obj["kind"],
                name=obj["name"],
                short_name=obj["short_name"],
                host_name=obj.get("host_name", ""),
                template_args=obj.get("template_args", []),
                template_type_params=obj.get("template_type_params", []),
                start=int(obj["start"]),
                stop=int(obj["stop"]),
                template_start=int(obj.get("template_start", -1)),
                template_stop=int(obj.get("template_stop", -1)),
                switch_cases=[str(c) for c in obj.get("switch_cases", [])],
                op_eq_cases=[str(c) for c in obj.get("op_eq_cases", [])],
                attrs=obj.get("attrs", []),
                params=obj.get("params", []),
                fields=obj.get("fields", []),
            )
        )
    return decls


def resolve_host_name(
    decl: AstDecl,
    source: bytes,
    preprocessed_insts: list[tuple[str, str, list[str], str]] | None = None,
) -> tuple[str, int, int]:
    """Resolve [[host_name("...")]] strictly from the AST attr or compiler preprocessor.

    Fails closed when no HostNameAttr is present or when neither the AST attribute
    nor compiler-preprocessed expansion yields a unique host_name. Never falls back
    to scanning for an arbitrary quoted string on the source line.
    """
    host_attr = None
    for attr in decl.attrs:
        if attr.get("kind", "").endswith("HostNameAttr"):
            host_attr = attr
            break
    if host_attr is None:
        raise RuntimeError(
            f"Missing HostNameAttr on kernel_instantiation {decl.name} in {decl.file}"
        )

    a_start = int(host_attr.get("start", -1))
    a_stop = int(host_attr.get("stop", -1))
    if not (0 <= a_start < a_stop <= len(source)):
        raise RuntimeError(
            f"Invalid HostNameAttr span [{a_start}, {a_stop}) for {decl.name} in {decl.file}"
        )

    if decl.host_name:
        cleaned = decl.host_name.strip()
        if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
            cleaned = cleaned[1:-1]
        if cleaned:
            return cleaned, a_start, a_stop

    snippet = source[a_start:a_stop].decode("utf-8", errors="replace")
    m = HOST_NAME_ATTR_RE.search(snippet)
    if m:
        host = join_c_string_literals(m.group(1))
        if host:
            return host, a_start, a_stop

    if preprocessed_insts is not None:
        ta = decl.template_args
        exact_hits = [
            hn
            for hn, tn, kta, _ in preprocessed_insts
            if (tn == decl.name or tn.split("::")[-1] == decl.short_name)
            and len(kta) == len(ta)
            and template_args_match(kta, ta)
        ]
        hits = exact_hits or [
            hn
            for hn, tn, kta, _ in preprocessed_insts
            if (tn == decl.name or tn.split("::")[-1] == decl.short_name)
            and template_args_match(kta, ta)
        ]
        if len(hits) == 1:
            return hits[0], a_start, a_stop
        raise RuntimeError(
            f"Expected unique compiler-expanded host_name for {decl.name}{ta} in {decl.file}, "
            f"got {hits!r}"
        )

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
) -> tuple[
    dict[tuple[str, str], dict],
    dict[tuple[str, str], dict],
    dict[tuple[str, str], set[str]],
]:
    """Return (kernels, helpers, structs) keyed by (rel_file, name)."""
    kernels: dict[tuple[str, str], dict] = {}
    helpers: dict[tuple[str, str], dict] = {}
    structs: dict[tuple[str, str], set[str]] = {}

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
        has_instantiations = False
        for d in decls:
            if d.kind == "kernel_instantiation":
                has_instantiations = True
                instantiated_templates.add(d.name)
                instantiated_templates.add(d.short_name)

        preprocessed_insts = None
        if has_instantiations:
            pp_src = preprocess_metal(metal_path, std, [], preludes)
            preprocessed_insts, _ = parse_preprocessed_instantiations(pp_src)

        for d in decls:
            if d.kind in ("struct_decl", "functor_struct") and d.fields:
                fnames = {f["name"] for f in d.fields if f.get("name")}
                structs[(rel, d.short_name)] = fnames
                structs[(rel, d.name)] = fnames
            if d.kind in ("function", "function_template"):
                s_line, e_line = line_range(source, d.start, d.stop)
                info = {
                    "span": f"{s_line}-{e_line}",
                    "bytes": source[d.start : d.stop],
                    "switch_cases": d.switch_cases,
                    "op_eq_cases": d.op_eq_cases,
                }
                helpers[(rel, d.short_name)] = info
                helpers[(rel, d.name)] = info
            elif d.kind == "kernel":
                s_line, e_line = line_range(source, d.start, d.stop)
                kernels[(rel, d.short_name)] = {
                    "span": f"{s_line}-{e_line}",
                    "bytes": [source[d.start : d.stop]],
                    "switch_cases": d.switch_cases,
                    "op_eq_cases": d.op_eq_cases,
                    "kind": "kernel",
                    "params": d.params,
                    "device_buffers": extract_device_buffers(d.params),
                    "template_type_params": [],
                }
            elif d.kind == "kernel_instantiation":
                host_name, a_start, a_stop = resolve_host_name(
                    d, source, preprocessed_insts=preprocessed_insts
                )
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
                    "op_eq_cases": d.op_eq_cases,
                    "kind": "kernel_instantiation",
                    "params": d.params,
                    "device_buffers": extract_device_buffers(d.params),
                    "template_type_params": [],
                }
            elif d.kind == "kernel_template":
                if d.name in instantiated_templates or d.short_name in instantiated_templates:
                    continue
                s_line, e_line = line_range(source, d.start, d.stop)
                kernels[(rel, d.short_name)] = {
                    "span": f"{s_line}-{e_line}",
                    "bytes": [source[d.start : d.stop]],
                    "switch_cases": d.switch_cases,
                    "op_eq_cases": d.op_eq_cases,
                    "kind": "kernel_template",
                    "params": d.params,
                    "device_buffers": extract_device_buffers(d.params),
                    "template_type_params": d.template_type_params,
                }

    # Also discover the sole production inline MSL kernel in src/mlx_nax_gemm.zig.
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
                        "op_eq_cases": d.op_eq_cases,
                        "kind": "kernel",
                        "params": d.params,
                        "device_buffers": extract_device_buffers(d.params),
                        "template_type_params": [],
                    }

    return kernels, helpers, structs


def effective_mlx_preludes(rel: str, cfg: dict) -> list[str]:
    """Ensure every non-.metal MLX header compiles as Metal (never as C)."""
    preludes = list(cfg.get("preludes") or [])
    if not rel.endswith(".metal") and not preludes:
        preludes = ["#include <metal_stdlib>"]
    return preludes


def discover_mlx(
    mlx_src: pathlib.Path,
    metalean: pathlib.Path,
    preludes_cfg: dict[str, dict],
    mlx_files: set[str],
) -> dict[tuple[str, str], dict]:
    """Discover pinned MLX declarations via metalean."""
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
            pre_lines = effective_mlx_preludes(rel, cfg)
            if pre_lines:
                pre_path = td_path / (rel.replace("/", "_") + ".pre.h")
                pre_path.write_text("\n".join(pre_lines) + "\n", encoding="utf-8")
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


def discover_mlx_instantiations(
    mlx_src: pathlib.Path,
    metalean: pathlib.Path,
    preludes_cfg: dict[str, dict],
    map_rows: list[dict[str, str]],
) -> dict[tuple[str, str], dict]:
    """Compile and inspect referenced MLX instantiations from pinned MLX `.metal` files.

    Returns a dict keyed by (mlx_file, template_instantiation) -> {
        "template_name": str,
        "template_args": list[str],
        "device_buffers": list[tuple[str, str]],
        "source_metal": str,
    }.
    """
    # Collect referenced instantiations grouped by mlx_file.
    wanted_by_mlx_file: dict[str, set[str]] = defaultdict(set)
    for row in map_rows:
        if row["kind"] in ("homologous", "adapted"):
            wanted_by_mlx_file[row["mlx_file"]].add(row["template_instantiation"])

    # Preprocess each referenced MLX .metal file once to build the real host_name catalog.
    metal_cache: dict[str, tuple[str, list[tuple[str, str, list[str], str]], list[tuple[int, int]]]] = {}
    needed_metals: set[str] = set()
    for mf in wanted_by_mlx_file:
        cfg = preludes_cfg.get(mf, {})
        for mrel in cfg.get("instantiation_metals") or []:
            needed_metals.add(mrel)

    for mrel in sorted(needed_metals):
        mpath = mlx_src / mrel
        if not mpath.is_file():
            raise RuntimeError(f"Pinned MLX instantiation .metal file not found: {mpath}")
        std = "4.0" if "_nax" in mrel else "3.2"
        pp_src = preprocess_metal(mpath, std, [mlx_src], [])
        entries, spans = parse_preprocessed_instantiations(pp_src)
        metal_cache[mrel] = (pp_src, entries, spans)

    # Map each referenced .metal host_name to its exact .metal file and statement.
    ref_metal_hns: dict[str, dict[str, tuple[str, list[str], str]]] = defaultdict(dict)
    ref_jit_exprs: dict[str, set[str]] = defaultdict(set)
    key_to_source_metal: dict[tuple[str, str], str] = {}

    for mf, inst_names in sorted(wanted_by_mlx_file.items()):
        cfg = preludes_cfg.get(mf)
        if cfg is None:
            continue
        if cfg.get("jit_only"):
            for ti in sorted(inst_names):
                if ti.startswith("jit:") and "<" in ti and ti.endswith(">"):
                    ref_jit_exprs[mf].add(ti)
        else:
            mrels = cfg.get("instantiation_metals") or []
            for ti in sorted(inst_names):
                for mrel in mrels:
                    _, entries, _ = metal_cache[mrel]
                    for hn, tn, ta, stmt in entries:
                        if hn == ti:
                            ref_metal_hns[mrel][ti] = (tn, ta, stmt)
                            key_to_source_metal[(mf, ti)] = mrel
                            break
                    if (mf, ti) in key_to_source_metal:
                        break

    resolved_by_metal_hn: dict[tuple[str, str], dict] = {}
    resolved: dict[tuple[str, str], dict] = {}

    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)

        # Compile ONLY the referenced instantiations per MLX .metal file through Clang AST.
        for mrel, hn_map in sorted(ref_metal_hns.items()):
            std = "4.0" if "_nax" in mrel else "3.2"
            pp_src, _, spans = metal_cache[mrel]
            spans_sorted = sorted(spans)
            pieces: list[str] = []
            pos = 0
            for s, e in spans_sorted:
                if s > pos:
                    pieces.append(pp_src[pos:s])
                pos = max(pos, e)
            pieces.append(pp_src[pos:])
            kept_stmts = [stmt for _, _, stmt in hn_map.values()]
            filtered_src = "".join(pieces) + "\n" + "\n".join(kept_stmts) + "\n"
            tmp_metal = td_path / mrel.replace("/", "_")
            tmp_metal.write_text(filtered_src, encoding="utf-8")

            ast_decls = run_metalean_filter(
                metalean, MLX_INST_PARAMS_JQ, tmp_metal, mrel, std, [], []
            )
            for hn, (tn, ta, _) in hn_map.items():
                hits = [
                    d
                    for d in ast_decls
                    if d["name"] == tn and template_args_match(ta, d.get("template_args", []))
                ]
                if not hits:
                    raise RuntimeError(
                        f"Clang AST did not produce instantiation for {mrel} host_name={hn!r} "
                        f"({tn}{ta})"
                    )
                resolved_by_metal_hn[(mrel, hn)] = {
                    "template_name": tn,
                    "template_args": ta,
                    "params": hits[0].get("params", []),
                    "device_buffers": extract_device_buffers(hits[0].get("params", [])),
                    "source_metal": mrel,
                }

        # Compile JIT-only indexing instantiations directly through Clang AST.
        for mf, jits in sorted(ref_jit_exprs.items()):
            cfg = preludes_cfg[mf]
            std = cfg.get("std", "3.2")
            lines = effective_mlx_preludes(mf, cfg) + [f'#include "{mf}"']
            jit_meta: list[tuple[str, str, list[str]]] = []
            for i, ti in enumerate(sorted(jits)):
                expr = ti[len("jit:") :]
                tn = expr.split("<", 1)[0].strip()
                ta = parse_top_level_args(expr[len(tn) :])
                lines.append(
                    f'template [[host_name("__jit_{i}")]] [[kernel]] decltype({expr}) {expr};'
                )
                jit_meta.append((ti, tn, ta))
            tmp_metal = td_path / (mf.replace("/", "_") + ".metal")
            tmp_metal.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ast_decls = run_metalean_filter(
                metalean, MLX_INST_PARAMS_JQ, tmp_metal, mf, std, [mlx_src], []
            )
            for ti, tn, ta in jit_meta:
                hits = [
                    d
                    for d in ast_decls
                    if d["name"] == tn and template_args_match(ta, d.get("template_args", []))
                ]
                if not hits:
                    raise RuntimeError(
                        f"Clang AST did not produce JIT instantiation {ti!r} in {mf}"
                    )
                resolved[(mf, ti)] = {
                    "template_name": tn,
                    "template_args": ta,
                    "params": hits[0].get("params", []),
                    "device_buffers": extract_device_buffers(hits[0].get("params", [])),
                    "source_metal": mf,
                }

    for (mf, ti), mrel in key_to_source_metal.items():
        if (mrel, ti) in resolved_by_metal_hn:
            resolved[(mf, ti)] = resolved_by_metal_hn[(mrel, ti)]

    return resolved


def inst_matches_mlx_kernel(
    mlx_kernel: str, template_name: str, template_args: list[str]
) -> bool:
    """Verify an MLX instantiation belongs to `mlx_kernel` (either template or functor arg)."""
    if template_name == mlx_kernel:
        return True
    for arg in template_args:
        base = arg.split("<", 1)[0].strip().split("::")[-1]
        if base == mlx_kernel:
            return True
    return False


def _type_compat(qs_type: str, mlx_type: str) -> bool:
    return qs_type == mlx_type or (qs_type == "uint8_t" and mlx_type == "bool")


def compute_buffer_mismatches(
    qs_buffers: list[tuple[str, str, str]],
    qs_template_type_params: list[str],
    mlx_buffers: list[tuple[str, str, str]],
) -> list[str]:
    """Return canonical AST-derived buffer element type mismatches between QS and MLX.

    Each entry has the form `<mode>:<qs_param>:<qs_type>!=<mlx_types_csv>` (or
    `tparam:<param>:<modes>!=none` when a QS kernel_template type parameter has
    no consistent concrete MLX buffer element type). An empty list means every
    QS `ro` (`const device T*`) buffer element type appears in MLX's `ro` types
    and every QS `rw` (`device T*`) buffer element type appears in MLX's `rw`
    types (with `uint8_t` <-> `bool` as the only 1-byte boolean equivalence).
    """
    mlx_ro = sorted({t for m, _, t in mlx_buffers if m == "ro"})
    mlx_rw = sorted({t for m, _, t in mlx_buffers if m == "rw"})
    mlx_ro_set = set(mlx_ro)
    mlx_rw_set = set(mlx_rw)
    tparams = set(qs_template_type_params)
    mismatches: list[str] = []

    for mode, pname, qt in qs_buffers:
        if qt in tparams:
            continue
        param_label = pname or "_"
        if mode == "ro":
            if not any(_type_compat(qt, mt) for mt in mlx_ro_set):
                mismatches.append(f"ro:{param_label}:{qt}!={','.join(mlx_ro) or 'none'}")
        else:
            if not any(_type_compat(qt, mt) for mt in mlx_rw_set):
                mismatches.append(f"rw:{param_label}:{qt}!={','.join(mlx_rw) or 'none'}")

    if tparams:
        used_modes: dict[str, set[str]] = defaultdict(set)
        for m, _, t in qs_buffers:
            if t in tparams:
                used_modes[t].add(m)
        for tp, modes in sorted(used_modes.items()):
            candidates: set[str] | None = None
            if "ro" in modes:
                candidates = set(mlx_ro_set) if candidates is None else (candidates & mlx_ro_set)
            if "rw" in modes:
                candidates = set(mlx_rw_set) if candidates is None else (candidates & mlx_rw_set)
            if not candidates:
                mismatches.append(f"tparam:{tp}:{','.join(sorted(modes))}!=none")

    return sorted(dict.fromkeys(mismatches))


def parse_declared_buffer_mismatch(notes: str) -> str:
    """Extract the `buf_mismatch=<spec>` declaration from an `adapted` row's notes."""
    m = BUF_MISMATCH_RE.search(notes or "")
    return m.group(1).strip() if m else ""


def _strip_struct_type_name(qual: str) -> str:
    t = re.sub(r"\b(const|constant|device|thread|threadgroup|volatile|struct)\b", "", qual)
    t = t.replace("&", "").replace("*", "").strip()
    return re.sub(r"\s+", " ", t)


def validate_binding(
    binding_ref: str,
    qs_dir: pathlib.Path,
    row: dict[str, str],
    base_name: str,
    qs_kinfo: dict,
    qs_structs: dict[tuple[str, str], set[str]],
    mlx_iinfo: dict,
    binding_cache: dict[str, tuple[dict, str]],
) -> tuple[str | None, list[str]]:
    """Validate a per-family binding JSON entry against Clang ASTs on both sides.

    Returns (binding_sha256_or_None, errors).
    """
    errs: list[str] = []
    qs_file = row["qs_file"]
    qs_kernel = row["qs_kernel"]
    mlx_kernel = row["mlx_kernel"]
    template_inst = row["template_instantiation"]

    if binding_ref.startswith("/") or ".." in pathlib.PurePosixPath(binding_ref).parts:
        return None, [f"Invalid binding path {binding_ref!r} for {qs_kernel}"]

    if binding_ref not in binding_cache:
        bpath = (qs_dir / binding_ref).resolve()
        qs_root = qs_dir.resolve()
        try:
            bpath.relative_to(qs_root)
        except ValueError:
            return None, [f"Binding path escapes package root: {binding_ref!r} ({qs_kernel})"]
        if not bpath.is_file():
            return None, [f"Missing binding file {binding_ref!r} for {qs_kernel}"]
        raw_bytes = bpath.read_bytes()
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return None, [f"Invalid JSON in binding file {binding_ref!r}: {exc}"]
        binding_cache[binding_ref] = (doc, sha256_bytes([raw_bytes]))

    doc, b_sha = binding_cache[binding_ref]
    if doc.get("schema") != BINDING_SCHEMA:
        errs.append(
            f"Binding file {binding_ref!r} has schema {doc.get('schema')!r} != {BINDING_SCHEMA!r}"
        )
    bindings_map = doc.get("bindings")
    if not isinstance(bindings_map, dict) or qs_kernel not in bindings_map:
        return None, errs + [f"Binding file {binding_ref!r} has no entry for {qs_kernel!r}"]

    entry = bindings_map[qs_kernel]
    if entry.get("qs_kernel") != base_name:
        errs.append(
            f"Binding {qs_kernel} qs_kernel={entry.get('qs_kernel')!r} != {base_name!r}"
        )
    if entry.get("mlx_kernel") != mlx_kernel:
        errs.append(
            f"Binding {qs_kernel} mlx_kernel={entry.get('mlx_kernel')!r} != {mlx_kernel!r}"
        )
    if entry.get("mlx_host_name") != template_inst:
        errs.append(
            f"Binding {qs_kernel} mlx_host_name={entry.get('mlx_host_name')!r} != {template_inst!r}"
        )

    qs_params = {p["name"]: p for p in qs_kinfo.get("params", []) if p.get("name")}
    mlx_params = {p["name"]: p for p in mlx_iinfo.get("params", []) if p.get("name")}

    def check_qs_ref(ref: str, ctx: str) -> None:
        if "." in ref:
            pname, fname = ref.split(".", 1)
            if pname not in qs_params:
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): unknown QS param {pname!r} in ref {ref!r}"
                )
                return
            stype = _strip_struct_type_name(qs_params[pname].get("qual", ""))
            fields = qs_structs.get((qs_file, stype)) or qs_structs.get(
                (qs_file, stype.split("::")[-1])
            )
            if not fields:
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): QS param {pname!r} type {stype!r} "
                    f"has no AST struct fields in {qs_file}"
                )
            elif fname not in fields:
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): unknown field {fname!r} on QS struct "
                    f"{stype!r} (AST fields: {sorted(fields)})"
                )
        else:
            if ref not in qs_params:
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): unknown QS param {ref!r} "
                    f"(AST params: {sorted(qs_params)})"
                )

    launch_grid = entry.get("launch_grid")
    if not isinstance(launch_grid, dict) or not launch_grid.get("lsize_expr"):
        errs.append(f"Binding {qs_kernel}: missing launch_grid.lsize_expr")
    else:
        for ref in launch_grid.get("qs_refs", []):
            check_qs_ref(ref, "launch_grid")

    builtins = entry.get("builtins")
    if not isinstance(builtins, list) or not builtins:
        errs.append(f"Binding {qs_kernel}: builtins must be a non-empty list")
    else:
        for bi in builtins:
            role = bi.get("role", "")
            qp = bi.get("qs_param", "")
            mp = bi.get("mlx_param", "")
            allowed = BUILTIN_ROLE_ATTRS.get(role)
            if not allowed:
                errs.append(f"Binding {qs_kernel}: unknown builtin role {role!r}")
                continue
            if qp not in qs_params:
                errs.append(f"Binding {qs_kernel}: unknown QS builtin param {qp!r}")
            else:
                q_attrs = set(qs_params[qp].get("attrs", []))
                if not (q_attrs & allowed):
                    errs.append(
                        f"Binding {qs_kernel}: QS param {qp!r} attrs {sorted(q_attrs)} "
                        f"do not match builtin role {role!r} ({sorted(allowed)})"
                    )
            if mp not in mlx_params:
                errs.append(f"Binding {qs_kernel}: unknown MLX builtin param {mp!r}")
            else:
                m_attrs = set(mlx_params[mp].get("attrs", []))
                if not (m_attrs & allowed):
                    errs.append(
                        f"Binding {qs_kernel}: MLX param {mp!r} attrs {sorted(m_attrs)} "
                        f"do not match builtin role {role!r} ({sorted(allowed)})"
                    )

    mlx_dev_bufs = {
        p["name"]
        for p in mlx_iinfo.get("params", [])
        if p.get("name") and "device" in (p.get("desugared") or p.get("qual") or "") and "*" in (p.get("desugared") or p.get("qual") or "")
    }
    mlx_const_scalars = {
        p["name"]
        for p in mlx_iinfo.get("params", [])
        if p.get("name") and "constant" in (p.get("desugared") or p.get("qual") or "") and "*" not in (p.get("desugared") or p.get("qual") or "")
    }
    qs_dev_bufs = {
        p["name"]
        for p in qs_kinfo.get("params", [])
        if p.get("name") and "device" in (p.get("desugared") or p.get("qual") or "") and "*" in (p.get("desugared") or p.get("qual") or "")
    }

    variants = entry.get("variants")
    if not isinstance(variants, dict) or not variants:
        errs.append(f"Binding {qs_kernel}: variants must be a non-empty object")
    else:
        for vname, vspec in sorted(variants.items()):
            buffers = vspec.get("buffers")
            if not isinstance(buffers, dict):
                errs.append(f"Binding {qs_kernel}[{vname}]: missing buffers object")
                continue
            missing_bufs = sorted(mlx_dev_bufs - set(buffers.keys()))
            if missing_bufs:
                errs.append(
                    f"Binding {qs_kernel}[{vname}]: unbound MLX device buffer(s): {missing_bufs}"
                )
            for mbuf, bspec in sorted(buffers.items()):
                if mbuf not in mlx_dev_bufs:
                    errs.append(
                        f"Binding {qs_kernel}[{vname}]: unknown MLX device buffer {mbuf!r}"
                    )
                if "qs_param" in bspec:
                    qp = bspec["qs_param"]
                    if qp not in qs_dev_bufs:
                        errs.append(
                            f"Binding {qs_kernel}[{vname}]: buffer {mbuf!r} qs_param {qp!r} "
                            f"is not a QS device buffer (AST: {sorted(qs_dev_bufs)})"
                        )
                elif "const_buffer" in bspec:
                    cb = bspec["const_buffer"]
                    if not isinstance(cb, dict) or not all(
                        k in cb for k in ("dtype", "len", "value")
                    ):
                        errs.append(
                            f"Binding {qs_kernel}[{vname}]: buffer {mbuf!r} const_buffer "
                            f"requires dtype, len, and value"
                        )
                    if "qs_unused_param" in bspec:
                        check_qs_ref(bspec["qs_unused_param"], f"{vname}.buffers.{mbuf}")
                else:
                    errs.append(
                        f"Binding {qs_kernel}[{vname}]: buffer {mbuf!r} must specify "
                        f"qs_param or const_buffer"
                    )
                for ref in bspec.get("qs_refs", []):
                    check_qs_ref(ref, f"{vname}.buffers.{mbuf}")

            scalars = vspec.get("scalars")
            if not isinstance(scalars, dict):
                errs.append(f"Binding {qs_kernel}[{vname}]: missing scalars object")
                continue
            missing_scalars = sorted(mlx_const_scalars - set(scalars.keys()))
            if missing_scalars:
                errs.append(
                    f"Binding {qs_kernel}[{vname}]: unbound MLX scalar param(s): {missing_scalars}"
                )
            for msc, sspec in sorted(scalars.items()):
                if msc not in mlx_const_scalars:
                    errs.append(
                        f"Binding {qs_kernel}[{vname}]: unknown MLX scalar param {msc!r}"
                    )
                if not isinstance(sspec, dict) or not sspec.get("expr"):
                    errs.append(
                        f"Binding {qs_kernel}[{vname}]: scalar {msc!r} requires non-empty expr"
                    )
                else:
                    for ref in sspec.get("qs_refs", []):
                        check_qs_ref(ref, f"{vname}.scalars.{msc}")

            for pre in vspec.get("preconditions", []):
                for ref in pre.get("qs_refs", []):
                    check_qs_ref(ref, f"{vname}.preconditions")

    return (None if errs else b_sha), errs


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
            "binding",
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
    mlx_insts: dict[tuple[str, str], dict],
    qs_structs: dict[tuple[str, str], set[str]] | None = None,
    qs_dir: pathlib.Path | None = None,
) -> list[list[str]]:
    errors: list[str] = []
    seen_row_names: set[str] = set()
    seen_kernel_ops: set[tuple[str, str, str]] = set()
    covered_kernels: set[tuple[str, str]] = set()
    homologous_kernels: set[tuple[str, str]] = set()
    covered_ops: dict[tuple[str, str], set[str]] = defaultdict(set)
    kernel_helpers: dict[tuple[str, str], set[str]] = defaultdict(set)
    binding_cache: dict[str, tuple[dict, str]] = {}
    structs_map = qs_structs or {}
    pkg_dir = qs_dir or (SCRIPT_DIR.parent)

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
            errors.append(
                f"Stale/unknown Quicksilver kernel in homology-map.tsv: {qs_file}:{base_name}"
            )
            continue
        covered_kernels.add(key)

        if kind == "non-homologous" and ("_mlx_" in base_name or base_name.startswith("qs_mlx_")):
            errors.append(f"MLX-homologous kernel cannot be marked non-homologous: {qs_kernel}")

        kinfo = qs_kernels[key]
        span_parts = [kinfo["span"]]
        hash_chunks = list(kinfo["bytes"])
        row_switch_cases: set[str] = set(kinfo.get("switch_cases", []))
        row_op_cases: set[str] = set(kinfo.get("switch_cases", [])) | set(
            kinfo.get("op_eq_cases", [])
        )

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
                row_switch_cases.update(hinfo.get("switch_cases", []))
                row_op_cases.update(hinfo.get("switch_cases", []))
                row_op_cases.update(hinfo.get("op_eq_cases", []))

        # Validate qs_op strictly against AST switch / p.op== cases and reject duplicates.
        if qs_op != "-":
            if not row_op_cases:
                errors.append(
                    f"qs_op={qs_op!r} specified on kernel with no AST op dispatch cases: "
                    f"{qs_file}:{base_name} (row {qs_kernel})"
                )
            elif qs_op not in row_op_cases:
                errors.append(
                    f"qs_op={qs_op!r} is not an AST op case of {qs_file}:{base_name} "
                    f"(valid cases: {sorted(row_op_cases)})"
                )
            else:
                op_key = (qs_file, base_name, qs_op)
                if op_key in seen_kernel_ops:
                    errors.append(
                        f"Duplicate (qs_file, kernel, qs_op) pairing for "
                        f"{qs_file}:{base_name} op={qs_op} (row {qs_kernel})"
                    )
                else:
                    seen_kernel_ops.add(op_key)
                    covered_ops[key].add(qs_op)
        elif kind in ("homologous", "adapted") and row_switch_cases:
            errors.append(
                f"Missing qs_op on switch-dispatched {kind} kernel {qs_file}:{base_name} "
                f"(row {qs_kernel})"
            )

        qs_span = f"{qs_file}:{'+'.join(span_parts)}"
        qs_sha = sha256_bytes(hash_chunks)
        buf_mismatch_col = "-"
        binding_ref = (row.get("binding") or "-").strip()
        binding_sha = "-"

        if kind == "non-homologous":
            reason = (row.get("notes") or "").strip()
            if not reason or reason == "-":
                errors.append(
                    f"non-homologous row requires a non-empty reason in notes: {qs_kernel}"
                )
            if mlx_file != "-" or mlx_kernel != "-" or template_inst != "-":
                errors.append(
                    f"non-homologous row must use '-' for mlx_file/mlx_kernel/template_instantiation: "
                    f"{qs_kernel}"
                )
            if binding_ref != "-":
                errors.append(
                    f"non-homologous row must not declare a binding: {qs_kernel} ({binding_ref!r})"
                )
            mlx_span = "-"
            mlx_sha = "-"
            status = "non-homologous"
            theorem = "-"
        else:
            homologous_kernels.add(key)
            if kind == "adapted" and binding_ref != "-":
                errors.append(
                    f"adapted row must not declare a 1:1 binding: {qs_kernel} ({binding_ref!r})"
                )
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

            ikey = (mlx_file, template_inst)
            if ikey not in mlx_insts:
                errors.append(
                    f"template_instantiation {template_inst!r} is not a real MLX AST "
                    f"instantiation for {mlx_file} (row {qs_kernel})"
                )
            else:
                iinfo = mlx_insts[ikey]
                if not inst_matches_mlx_kernel(
                    mlx_kernel, iinfo["template_name"], iinfo["template_args"]
                ):
                    errors.append(
                        f"template_instantiation {template_inst!r} ({iinfo['template_name']}"
                        f"<{', '.join(iinfo['template_args'])}>) does not match mlx_kernel "
                        f"{mlx_kernel!r} (row {qs_kernel})"
                    )
                else:
                    mismatches = compute_buffer_mismatches(
                        kinfo.get("device_buffers", []),
                        kinfo.get("template_type_params", []),
                        iinfo.get("device_buffers", []),
                    )
                    if kind == "homologous":
                        if mismatches:
                            errors.append(
                                f"Buffer element type mismatch for {qs_kernel} -> {template_inst}: "
                                f"{'; '.join(mismatches)}"
                            )
                        elif binding_ref != "-":
                            b_sha, b_errs = validate_binding(
                                binding_ref,
                                pkg_dir,
                                row,
                                base_name,
                                kinfo,
                                structs_map,
                                iinfo,
                                binding_cache,
                            )
                            if b_errs:
                                errors.extend(b_errs)
                            elif b_sha:
                                binding_sha = b_sha
                    else:  # kind == "adapted"
                        if not mismatches:
                            errors.append(
                                f"adapted row {qs_kernel} -> {template_inst} has matching buffer "
                                f"element types and must use kind='homologous'"
                            )
                        else:
                            actual_spec = ";".join(mismatches)
                            declared_spec = parse_declared_buffer_mismatch(row.get("notes", ""))
                            if not declared_spec:
                                errors.append(
                                    f"adapted row {qs_kernel} must declare AST mismatch in notes "
                                    f"via buf_mismatch={actual_spec}"
                                )
                            elif declared_spec != actual_spec:
                                errors.append(
                                    f"adapted row {qs_kernel} declared buf_mismatch={declared_spec!r} "
                                    f"differs from AST mismatch {actual_spec!r}"
                                )
                            else:
                                buf_mismatch_col = actual_spec

            status = "unverified"
            theorem = "-"

        out_rows.append(
            [
                qs_kernel,
                qs_span,
                qs_sha,
                family,
                kind,
                mlx_kernel,
                mlx_span,
                mlx_sha,
                template_inst,
                buf_mismatch_col,
                binding_ref,
                binding_sha,
                status,
                theorem,
            ]
        )

    # Fail closed on any unmapped compiler-discovered Quicksilver kernel.
    unmapped = sorted(set(qs_kernels.keys()) - covered_kernels)
    for rel, name in unmapped:
        errors.append(f"Unmapped Quicksilver Metal kernel discovered by AST: {rel}:{name}")

    # Fail closed on any unmapped switch cases in homologous switch-dispatched kernels or helpers,
    # and on any unmapped p.op== cases for op-split kernels.
    for key in sorted(homologous_kernels):
        rel, name = key
        kinfo = qs_kernels[key]
        if kinfo.get("switch_cases"):
            expected_cases = set(kinfo["switch_cases"])
            missing = sorted(expected_cases - covered_ops.get(key, set()), key=lambda s: int(s))
            if missing:
                errors.append(f"Unmapped switch cases in {rel}:{name}: {missing}")
        if covered_ops.get(key) and kinfo.get("op_eq_cases"):
            expected_eq = set(kinfo["op_eq_cases"])
            missing_eq = sorted(expected_eq - covered_ops.get(key, set()))
            if missing_eq:
                errors.append(f"Unmapped p.op== cases in {rel}:{name}: {missing_eq}")
        for helper_name in sorted(kernel_helpers.get(key, set())):
            hinfo = qs_helpers.get((rel, helper_name))
            if hinfo and hinfo.get("switch_cases"):
                expected_cases = set(hinfo["switch_cases"])
                missing = sorted(
                    expected_cases - covered_ops.get(key, set()), key=lambda s: int(s)
                )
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

    qs_kernels, qs_helpers, qs_structs = discover_quicksilver(args.repo_root, metalean)
    mlx_decls = discover_mlx(mlx_src, metalean, preludes_cfg, mlx_files)
    mlx_insts = discover_mlx_instantiations(mlx_src, metalean, preludes_cfg, map_rows)
    out_rows = build_tsv_rows(
        map_rows,
        qs_kernels,
        qs_helpers,
        mlx_decls,
        mlx_insts,
        qs_structs=qs_structs,
        qs_dir=qs_dir,
    )
    if not out_rows:
        print("ERROR: homology generator produced 0 rows", file=sys.stderr)
        return 1
    generated = format_tsv(out_rows)

    counts = defaultdict(int)
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    non_homologous: list[str] = []
    adapted: list[str] = []
    for r in out_rows:
        kd = r[4]
        fam = r[3]
        counts[kd] += 1
        by_family[fam][kd] += 1
        if kd == "non-homologous":
            non_homologous.append(r[0])
        elif kd == "adapted":
            adapted.append(f"{r[0]} ({r[9]})")

    print(
        f"METAL-HOMOLOGY PAIRED (MLX vs Quicksilver): homologous={counts['homologous']} "
        f"adapted={counts['adapted']} (all unverified; verdicts owned by ledger)"
    )
    print(
        f"METAL-HOMOLOGY NON-HOMOLOGOUS (Quicksilver-only): total={counts['non-homologous']}"
    )
    for fam in sorted(by_family):
        fc = by_family[fam]
        print(
            f"  family {fam}: homologous={fc['homologous']} adapted={fc['adapted']} "
            f"non-homologous={fc['non-homologous']}"
        )
    if adapted:
        print(f"  MLX-scope adapted ({len(adapted)}): {', '.join(adapted)}")
    if non_homologous:
        print(
            f"  Quicksilver-only (non-homologous, {len(non_homologous)}): "
            f"{', '.join(non_homologous)}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(generated, encoding="utf-8")
    print(f"Generated {args.output} ({len(out_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
