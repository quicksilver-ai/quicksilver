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

Binding expressions: this generator owns the binding grammar. Next to every
referenced binding file it keeps a committed Lean export (`<name>.lean`, schema
`quicksilver/homology-binding-lean/v1`): a Lean module that builds the parse
trees as values of llvmlean's typed input structures (`Llvmlean.Export`, node
set documented at binding_tree_to_json). Every string goes through one escaper
(lean_string) into a string literal; every float is exact bits (float_bits).
`--binding-exports-only` is the one freshness check (exit 1 when an export is
stale, missing or orphaned; check.sh runs it as its own step), and
`--binding-exports-only --write-binding-exports` regenerates them. Binding files
live at exactly `targets/bindings/<name>.json`.

Scope limit on inline MSL discovery:
  Production inline MSL discovery currently scans ONLY `const SPLITK_ACCUM_SOURCE`
  in `src/mlx_nax_gemm.zig` (all other inline MSL literals in the repo live in
  tests or user custom-kernel strings). Any new production inline MSL kernel
  added elsewhere must be moved to `src/metal/*.metal` or registered here.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import stat
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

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
ALL_BUILTIN_ATTRS: set[str] = set().union(*BUILTIN_ROLE_ATTRS.values())
# The builtins a domain may read: the launch's threads per threadgroup. Per-threadgroup and
# per-thread builtins vary within one launch, so no domain may depend on them.
DOMAIN_BUILTIN_ROLES: set[str] = {"threads_per_threadgroup"}
VALID_THREADGROUP_DIMS: set[str] = {"1D", "2D", "3D"}

# Closed (required, optional) key sets shared by the AST validator and the export.
BINDING_FILE_KEYS = ({"schema", "family", "bindings"}, {"notes"})
BINDING_ENTRY_KEYS = (
    {"qs_kernel", "mlx_kernel", "mlx_host_name", "domain", "launch_grid", "builtins", "variants"},
    set(),
)
LAUNCH_GRID_KEYS = ({"threadgroup_dims", "lsize_expr", "tgid_bound"}, set())
BUILTIN_KEYS = ({"role", "qs_param", "mlx_param"}, {"reason"})
VARIANT_KEYS = ({"buffers", "scalars", "preconditions"}, set())
QS_BUFFER_KEYS = ({"qs_param"}, {"row_slice"})
CONST_BUFFER_BINDING_KEYS = ({"const_buffer"}, {"qs_unused_param"})
CONST_BUFFER_KEYS = ({"dtype", "len", "value"}, set())
SCALAR_KEYS = ({"expr"}, set())

BINDING_EXPORT_SCHEMA = "quicksilver/homology-binding-lean/v1"
BINDING_EXPORT_SUFFIX = ".lean"
BINDINGS_DIR = "targets/bindings"
# The llvmlean module that defines the export's types (Llvmlean.Binding.Export).
LEAN_EXPORT_IMPORT = "Llvmlean.Export"
# A binding name whose Lean module name (`rms_norm` -> `RmsNorm`) is an identifier.
LEAN_MODULE_NAME_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
# The closed node set's operators, by llvmlean constructor (Llvmlean.Expr.BinOp, CmpOp, Fn).
LEAN_BINOPS = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "mod"}
LEAN_CMPS = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
LEAN_CALLS = {"min": "min", "max": "max", "ceil": "ceil"}
# Float formats of a const_buffer, by canonical dtype: (FloatBits constructor, mantissa bits,
# exponent bits).
FLOAT_FORMATS = {"bfloat16_t": ("bf16", 7, 8), "float": ("f32", 23, 8)}
BINDING_REF_RE = re.compile(re.escape(BINDINGS_DIR) + r"/([A-Za-z0-9_][A-Za-z0-9_.-]*)\.json")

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


def param_addr_space(p: dict) -> str:
    """Return AST address space ('device'|'constant'|'threadgroup'|'thread'|'')."""
    if "addr_space" not in p:
        raise RuntimeError(
            f"AST ParmVarDecl {p.get('name')!r} is missing required 'addr_space' field"
        )
    return str(p["addr_space"] or "")


def param_is_ptr(p: dict) -> bool:
    if "is_ptr" not in p:
        raise RuntimeError(
            f"AST ParmVarDecl {p.get('name')!r} is missing required 'is_ptr' field"
        )
    return bool(p["is_ptr"])


def classify_param(p: dict) -> str:
    """Classify a ParmVarDecl strictly from AST attrs and address space."""
    attrs = set(p.get("attrs", []))
    if attrs & ALL_BUILTIN_ATTRS:
        return "builtin"
    space = param_addr_space(p)
    is_ptr = param_is_ptr(p)
    if space == "device" and is_ptr:
        return "device_buffer"
    if space == "constant" and not is_ptr:
        return "constant_scalar"
    return "other"


def extract_device_buffers(params: list[dict]) -> list[tuple[str, str, str]]:
    """Return [(ro|rw, param_name, canonical_element_type), ...] for all device pointer parameters."""
    bufs: list[tuple[str, str, str]] = []
    for p in params:
        if classify_param(p) == "device_buffer":
            q = p.get("desugared") or p.get("qual") or ""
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


_EXPR_TOKEN_RE = re.compile(
    r"\s*(?:(?P<op>&&|==|!=|<=|>=|[<>+\-*/%(),])"
    r"|(?P<num>[0-9]+)"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?))"
)


def _tokenize_binding_expr(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expression must be a non-empty string")
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos].isspace():
            pos += 1
            continue
        m = _EXPR_TOKEN_RE.match(text, pos)
        if not m:
            raise ValueError(f"unexpected syntax near {text[pos:]!r}")
        kind = m.lastgroup or ""
        val = m.group(kind)
        pos = m.end()
        if kind == "num" and pos < n and (text[pos].isalnum() or text[pos] in "._"):
            raise ValueError(f"invalid numeric literal near {text[m.start():]!r}")
        if kind == "ident" and pos < n and text[pos] == ".":
            raise ValueError(f"nested or trailing dot not allowed near {text[m.start():]!r}")
        tokens.append((kind, val))
    return tokens


class _BindingExprParser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.refs: set[str] = set()
        self.disjoint_groups: list[list[str]] = []

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected_op: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ValueError(
                f"unexpected end of expression (expected {expected_op!r})"
                if expected_op
                else "unexpected end of expression"
            )
        if expected_op is not None and (tok[0] != "op" or tok[1] != expected_op):
            raise ValueError(f"expected {expected_op!r}, got {tok[1]!r}")
        self.pos += 1
        return tok

    def parse_arith(self) -> tuple:
        node, refs = self._add_expr()
        if self.peek() is not None:
            raise ValueError(f"unexpected trailing token {self.peek()[1]!r}")
        self.refs.update(refs)
        return node

    def parse_bool(self) -> tuple:
        node = self._bool_expr()
        if self.peek() is not None:
            raise ValueError(f"unexpected trailing token {self.peek()[1]!r}")
        return node

    def _bool_expr(self) -> tuple:
        operands = [self._bool_atom()]
        while self.peek() == ("op", "&&"):
            self.consume("&&")
            operands.append(self._bool_atom())
        if len(operands) == 1:
            return operands[0]
        return ("and", tuple(operands))

    def _bool_atom(self) -> tuple:
        tok = self.peek()
        if tok is None:
            raise ValueError("expected boolean expression")
        if tok == ("op", "("):
            saved = self.pos
            saved_refs = set(self.refs)
            saved_disj = list(self.disjoint_groups)
            try:
                self.consume("(")
                node = self._bool_expr()
                self.consume(")")
                return node
            except ValueError:
                self.pos = saved
                self.refs = saved_refs
                self.disjoint_groups = saved_disj
        if tok == ("ident", "disjoint") and (
            self.pos + 1 < len(self.tokens) and self.tokens[self.pos + 1] == ("op", "(")
        ):
            self.consume()
            self.consume("(")
            args: list[str] = []
            while True:
                at = self.consume()
                if at[0] != "ident" or "." in at[1]:
                    raise ValueError(f"disjoint(...) expects plain buffer parameter name, got {at[1]!r}")
                args.append(at[1])
                if self.peek() == ("op", ","):
                    self.consume(",")
                    continue
                break
            self.consume(")")
            if len(args) < 2:
                raise ValueError("disjoint(...) requires at least 2 buffer arguments")
            if len(set(args)) != len(args):
                raise ValueError(f"duplicate buffer argument in disjoint({', '.join(args)})")
            self.disjoint_groups.append(args)
            return ("disjoint", tuple(args))
        lhs, lhs_refs = self._add_expr()
        op_tok = self.peek()
        if op_tok is None or op_tok[0] != "op" or op_tok[1] not in ("==", "!=", "<=", ">=", "<", ">"):
            raise ValueError(
                f"expected comparison operator, got {op_tok[1]!r}" if op_tok else "expected comparison operator"
            )
        op = self.consume()[1]
        rhs, rhs_refs = self._add_expr()
        comp_refs = lhs_refs | rhs_refs
        if not comp_refs:
            raise ValueError("constant-only comparison is forbidden (vacuous hypothesis)")
        self.refs.update(comp_refs)
        return ("cmp", op, lhs, rhs)

    def _add_expr(self) -> tuple[tuple, set[str]]:
        node, refs = self._mul_expr()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.consume()[1]
            rhs, rrefs = self._mul_expr()
            node = ("binop", op, node, rhs)
            refs = refs | rrefs
        return node, refs

    def _mul_expr(self) -> tuple[tuple, set[str]]:
        node, refs = self._unary_expr()
        while self.peek() in (("op", "*"), ("op", "/"), ("op", "%")):
            op = self.consume()[1]
            rhs, rrefs = self._unary_expr()
            if op in ("/", "%") and rhs == ("num", 0):
                raise ValueError("division or modulo by zero")
            node = ("binop", op, node, rhs)
            refs = refs | rrefs
        return node, refs

    def _unary_expr(self) -> tuple[tuple, set[str]]:
        if self.peek() == ("op", "-"):
            self.consume("-")
            sub, refs = self._unary_expr()
            if sub[0] == "num":
                return ("num", -int(sub[1])), refs
            return ("unary", "-", sub), refs
        return self._primary()

    def _primary(self) -> tuple[tuple, set[str]]:
        tok = self.peek()
        if tok is None:
            raise ValueError("expected arithmetic expression")
        if tok[0] == "num":
            self.consume()
            return ("num", int(tok[1])), set()
        if tok == ("op", "("):
            self.consume("(")
            node, refs = self._add_expr()
            self.consume(")")
            return node, refs
        if tok[0] == "ident":
            name = self.consume()[1]
            if self.peek() == ("op", "("):
                self.consume("(")
                if name in ("min", "max"):
                    a, arefs = self._add_expr()
                    self.consume(",")
                    b, brefs = self._add_expr()
                    self.consume(")")
                    return ("call", name, (a, b)), (arefs | brefs)
                if name == "ceil":
                    a, arefs = self._add_expr()
                    self.consume(")")
                    return ("call", name, (a,)), arefs
                raise ValueError(f"unsupported function {name!r} in arithmetic expression")
            return ("ident", name), {name}
        raise ValueError(f"unexpected token {tok[1]!r} in arithmetic expression")


def parse_binding_arith_expr(text: str) -> tuple[tuple, set[str]]:
    """Parse an arithmetic binding expression into (parse tree, referenced names)."""
    parser = _BindingExprParser(_tokenize_binding_expr(text))
    node = parser.parse_arith()
    return node, parser.refs


def parse_binding_bool_expr(text: str) -> tuple[tuple, set[str], list[list[str]]]:
    """Parse a boolean binding expression into (parse tree, referenced names, disjoint groups)."""
    parser = _BindingExprParser(_tokenize_binding_expr(text))
    node = parser.parse_bool()
    return node, parser.refs, parser.disjoint_groups


def binding_tree_to_json(node: tuple) -> dict:
    """Serialise a parser tree to the closed node set of BINDING_EXPORT_SCHEMA.

    generate.py owns the binding expression grammar; consumers evaluate these
    trees and never parse binding expression text. The node set is closed:

      {"num": n}                      integer literal (unary minus on a literal folds in)
      {"ident": [name, ...]}          QS param path: ["tgid"], or ["p", "H"] for `p.H`
      {"neg": x}                      unary minus on a non-literal
      {"binop": op, "l": x, "r": y}   op in + - * / %
      {"call": f, "args": [x, ...]}   f in min/2, max/2, ceil/1
      {"cmp": op, "l": x, "r": y}     op in == != < <= > >=
      {"and": [b, b, ...]}            n-ary conjunction (2+ operands)
      {"disjoint": [buffer, ...]}     QS device buffer names, pairwise disjoint

    The grammar has no `||` and no `!`, so there are no "or" / "not" nodes. Any
    other tree shape raises RuntimeError.
    """
    tag = node[0] if isinstance(node, tuple) and node else None
    if tag == "num" and len(node) == 2 and type(node[1]) is int:
        return {"num": node[1]}
    if tag == "ident" and len(node) == 2 and isinstance(node[1], str):
        return {"ident": node[1].split(".")}
    if tag == "unary" and len(node) == 3 and node[1] == "-":
        return {"neg": binding_tree_to_json(node[2])}
    if tag == "binop" and len(node) == 4 and node[1] in ("+", "-", "*", "/", "%"):
        return {"binop": node[1], "l": binding_tree_to_json(node[2]), "r": binding_tree_to_json(node[3])}
    if tag == "call" and len(node) == 3 and node[1] in ("min", "max", "ceil"):
        return {"call": node[1], "args": [binding_tree_to_json(a) for a in node[2]]}
    if tag == "cmp" and len(node) == 4 and node[1] in ("==", "!=", "<", "<=", ">", ">="):
        return {"cmp": node[1], "l": binding_tree_to_json(node[2]), "r": binding_tree_to_json(node[3])}
    if tag == "and" and len(node) == 2 and len(node[1]) >= 2:
        return {"and": [binding_tree_to_json(a) for a in node[1]]}
    if tag == "disjoint" and len(node) == 2 and all(isinstance(a, str) for a in node[1]):
        return {"disjoint": list(node[1])}
    raise RuntimeError(f"binding parse tree node has no export form: {node!r}")


def _strip_struct_type_name(qual: str) -> str:
    t = re.sub(r"\b(const|constant|device|thread|threadgroup|volatile|struct)\b", "", qual)
    t = t.replace("&", "").replace("*", "").strip()
    return re.sub(r"\s+", " ", t)


def _check_closed_keys(
    obj: object,
    required: set[str],
    optional: set[str],
    ctx: str,
    errs: list[str],
) -> bool:
    if not isinstance(obj, dict):
        errs.append(f"{ctx}: must be a JSON object")
        return False
    keys = set(obj.keys())
    missing = sorted(required - keys)
    extra = sorted(keys - (required | optional))
    if missing:
        errs.append(f"{ctx}: missing required key(s): {missing}")
    if extra:
        errs.append(f"{ctx}: unknown key(s): {extra}")
    return not missing and not extra


def binding_path(qs_dir: pathlib.Path, binding_ref: str) -> pathlib.Path:
    """Resolve a binding file reference, which must be exactly `targets/bindings/<name>.json`.

    Raises ValueError for any other shape (subfolders, `..`, absolute paths,
    other suffixes) or when the resolved file escapes the package root.
    """
    m = BINDING_REF_RE.fullmatch(binding_ref)
    if not m:
        raise ValueError(
            f"Invalid binding path {binding_ref!r} (must be {BINDINGS_DIR}/<name>.json)"
        )
    bpath = (qs_dir / binding_ref).resolve()
    try:
        bpath.relative_to(qs_dir.resolve())
    except ValueError:
        raise ValueError(f"Binding path escapes package root: {binding_ref!r}") from None
    return bpath


def _json_int(text: str) -> int | Decimal:
    """A JSON integer: an int, except `-0`, which keeps its sign as Decimal('-0')."""
    return Decimal(text) if text == "-0" else int(text)


def load_binding_file(qs_dir: pathlib.Path, binding_ref: str) -> tuple[object, bytes]:
    """Return (parsed JSON document, raw bytes) of a binding file; raise ValueError on failure.

    A JSON number with a fraction or exponent is read as an exact Decimal (never rounded to a
    binary float), so float_bits sees the decimal the file states, sign of zero included.
    """
    bpath = binding_path(qs_dir, binding_ref)
    if not bpath.is_file():
        raise ValueError(f"Missing binding file {binding_ref!r}")
    raw_bytes = bpath.read_bytes()
    try:
        return json.loads(raw_bytes.decode("utf-8"), parse_float=Decimal, parse_int=_json_int), raw_bytes
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in binding file {binding_ref!r}: {exc}") from None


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
    family = row["family"]
    mlx_kernel = row["mlx_kernel"]
    template_inst = row["template_instantiation"]

    if binding_ref not in binding_cache:
        try:
            doc, raw_bytes = load_binding_file(qs_dir, binding_ref)
        except ValueError as exc:
            return None, [f"{exc} ({qs_kernel})"]
        binding_cache[binding_ref] = (doc, sha256_bytes([raw_bytes]))

    doc, b_sha = binding_cache[binding_ref]
    _check_closed_keys(doc, *BINDING_FILE_KEYS, f"Binding file {binding_ref!r}", errs)
    if isinstance(doc, dict):
        if doc.get("schema") != BINDING_SCHEMA:
            errs.append(
                f"Binding file {binding_ref!r} has schema {doc.get('schema')!r} != {BINDING_SCHEMA!r}"
            )
        if doc.get("family") != family:
            errs.append(
                f"Binding file {binding_ref!r} has family {doc.get('family')!r} != row family {family!r}"
            )
        bindings_map = doc.get("bindings")
    else:
        bindings_map = None

    if not isinstance(bindings_map, dict) or qs_kernel not in bindings_map:
        return None, errs + [f"Binding file {binding_ref!r} has no entry for {qs_kernel!r}"]

    entry = bindings_map[qs_kernel]
    if not _check_closed_keys(entry, *BINDING_ENTRY_KEYS, f"Binding {qs_kernel}", errs):
        if not isinstance(entry, dict):
            return None, errs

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

    qs_dev_bufs: set[str] = set()
    qs_const_scalars: set[str] = set()
    qs_builtin_params: set[str] = set()
    qs_buf_info: dict[str, tuple[str, str]] = {}
    for pname, p in qs_params.items():
        cls = classify_param(p)
        if cls == "device_buffer":
            qs_dev_bufs.add(pname)
            q = p.get("desugared") or p.get("qual") or ""
            mode = "ro" if re.search(r"\bconst\b", q) else "rw"
            qs_buf_info[pname] = (mode, canon_element_type(q))
        elif cls == "constant_scalar":
            qs_const_scalars.add(pname)
        elif cls == "builtin":
            qs_builtin_params.add(pname)
        else:
            errs.append(
                f"Binding {qs_kernel}: unclassified QS AST param {pname!r} ({p.get('qual')!r})"
            )

    mlx_dev_bufs: set[str] = set()
    mlx_const_scalars: set[str] = set()
    mlx_builtin_params: set[str] = set()
    mlx_buf_info: dict[str, tuple[str, str]] = {}
    for pname, p in mlx_params.items():
        cls = classify_param(p)
        if cls == "device_buffer":
            mlx_dev_bufs.add(pname)
            q = p.get("desugared") or p.get("qual") or ""
            mode = "ro" if re.search(r"\bconst\b", q) else "rw"
            mlx_buf_info[pname] = (mode, canon_element_type(q))
        elif cls == "constant_scalar":
            mlx_const_scalars.add(pname)
        elif cls == "builtin":
            mlx_builtin_params.add(pname)
        else:
            errs.append(
                f"Binding {qs_kernel}: unclassified MLX AST param {pname!r} ({p.get('qual')!r})"
            )

    def struct_fields_for_qs_param(pname: str) -> set[str] | None:
        p = qs_params.get(pname)
        if not p:
            return None
        stype = _strip_struct_type_name(p.get("qual", ""))
        return qs_structs.get((qs_file, stype)) or qs_structs.get((qs_file, stype.split("::")[-1]))

    def check_qs_ref(
        ref: str,
        ctx: str,
        *,
        allow_buffers: bool = False,
        allow_builtins: bool = True,
    ) -> None:
        if "." in ref:
            pname, fname = ref.split(".", 1)
            if pname not in qs_params:
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): unknown QS param {pname!r} in ref {ref!r}"
                )
                return
            fields = struct_fields_for_qs_param(pname)
            stype = _strip_struct_type_name(qs_params[pname].get("qual", ""))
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
            elif ref in qs_dev_bufs and not allow_buffers:
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): device buffer {ref!r} may only appear inside disjoint(...)"
                )
            elif struct_fields_for_qs_param(ref):
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): struct param {ref!r} must select a field (e.g. {ref}.<field>)"
                )
            elif ref in qs_builtin_params and not allow_builtins:
                errs.append(
                    f"Binding {qs_kernel} ({ctx}): builtin param {ref!r} not allowed in scalar expression"
                )

    entry_refs: set[str] = set()

    domain = entry.get("domain")
    try:
        _, dom_refs, _ = parse_binding_bool_expr(domain)
        entry_refs.update(dom_refs)
        for ref in sorted(dom_refs):
            check_qs_ref(ref, "domain")
    except ValueError as exc:
        errs.append(f"Binding {qs_kernel} (domain): invalid expression {domain!r}: {exc}")

    launch_grid = entry.get("launch_grid")
    tg_dims = ""
    if _check_closed_keys(launch_grid, *LAUNCH_GRID_KEYS, f"Binding {qs_kernel}.launch_grid", errs):
        tg_dims = launch_grid.get("threadgroup_dims", "")
        if tg_dims not in VALID_THREADGROUP_DIMS:
            errs.append(
                f"Binding {qs_kernel}.launch_grid: threadgroup_dims {tg_dims!r} "
                f"must be one of {sorted(VALID_THREADGROUP_DIMS)}"
            )
        try:
            _, ls_refs = parse_binding_arith_expr(launch_grid["lsize_expr"])
            entry_refs.update(ls_refs)
            for ref in sorted(ls_refs):
                check_qs_ref(ref, "launch_grid.lsize_expr")
        except ValueError as exc:
            errs.append(
                f"Binding {qs_kernel} (launch_grid.lsize_expr): invalid expression "
                f"{launch_grid['lsize_expr']!r}: {exc}"
            )
        try:
            _, tg_refs, _ = parse_binding_bool_expr(launch_grid["tgid_bound"])
            entry_refs.update(tg_refs)
            for ref in sorted(tg_refs):
                check_qs_ref(ref, "launch_grid.tgid_bound")
        except ValueError as exc:
            errs.append(
                f"Binding {qs_kernel} (launch_grid.tgid_bound): invalid expression "
                f"{launch_grid['tgid_bound']!r}: {exc}"
            )

    builtins = entry.get("builtins")
    requires_1d_threadgroup = False
    if not isinstance(builtins, list) or not builtins:
        errs.append(f"Binding {qs_kernel}: builtins must be a non-empty list")
    else:
        seen_roles: set[str] = set()
        bound_qs_builtins: set[str] = set()
        bound_mlx_builtins: set[str] = set()
        for idx, bi in enumerate(builtins):
            bctx = f"Binding {qs_kernel}.builtins[{idx}]"
            if not _check_closed_keys(bi, *BUILTIN_KEYS, bctx, errs):
                continue
            role = bi["role"]
            qp = bi["qs_param"]
            mp = bi["mlx_param"]
            allowed = BUILTIN_ROLE_ATTRS.get(role)
            if not allowed:
                errs.append(f"{bctx}: unknown builtin role {role!r}")
                continue
            if role in seen_roles:
                errs.append(f"{bctx}: duplicate builtin role {role!r}")
                continue
            seen_roles.add(role)
            if qp is None and mp is None:
                errs.append(f"{bctx}: at least one of qs_param/mlx_param must be non-null")
                continue
            if (qp is None or mp is None):
                reason = bi.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    errs.append(f"{bctx}: unpaired builtin requires non-empty reason")
            elif "reason" in bi:
                errs.append(f"{bctx}: reason is only allowed on unpaired builtins")

            q_matched: set[str] = set()
            m_matched: set[str] = set()
            if qp is None:
                qs_with_role = [
                    name for name in sorted(qs_builtin_params)
                    if set(qs_params[name].get("attrs", [])) & allowed
                ]
                if qs_with_role:
                    errs.append(
                        f"{bctx}: qs_param is null for role {role!r} but QS AST has "
                        f"builtin(s) {qs_with_role}"
                    )
            else:
                if not isinstance(qp, str) or qp not in qs_builtin_params:
                    errs.append(f"{bctx}: unknown QS builtin param {qp!r}")
                elif qp in bound_qs_builtins:
                    errs.append(f"{bctx}: duplicate QS builtin param {qp!r}")
                else:
                    bound_qs_builtins.add(qp)
                    q_attrs = set(qs_params[qp].get("attrs", []))
                    q_matched = q_attrs & allowed
                    if not q_matched:
                        errs.append(
                            f"{bctx}: QS param {qp!r} attrs {sorted(q_attrs)} "
                            f"do not match builtin role {role!r} ({sorted(allowed)})"
                        )

            if mp is None:
                mlx_with_role = [
                    name for name in sorted(mlx_builtin_params)
                    if set(mlx_params[name].get("attrs", [])) & allowed
                ]
                if mlx_with_role:
                    errs.append(
                        f"{bctx}: mlx_param is null for role {role!r} but MLX AST has "
                        f"builtin(s) {mlx_with_role}"
                    )
            else:
                if not isinstance(mp, str) or mp not in mlx_builtin_params:
                    errs.append(f"{bctx}: unknown MLX builtin param {mp!r}")
                elif mp in bound_mlx_builtins:
                    errs.append(f"{bctx}: duplicate MLX builtin param {mp!r}")
                else:
                    bound_mlx_builtins.add(mp)
                    m_attrs = set(mlx_params[mp].get("attrs", []))
                    m_matched = m_attrs & allowed
                    if not m_matched:
                        errs.append(
                            f"{bctx}: MLX param {mp!r} attrs {sorted(m_attrs)} "
                            f"do not match builtin role {role!r} ({sorted(allowed)})"
                        )

            if role == "thread_in_threadgroup" and q_matched and m_matched and q_matched != m_matched:
                requires_1d_threadgroup = True

        unbound_mlx_bi = sorted(mlx_builtin_params - bound_mlx_builtins)
        if unbound_mlx_bi:
            errs.append(f"Binding {qs_kernel}: unbound MLX builtin param(s): {unbound_mlx_bi}")
        unbound_qs_bi = sorted(qs_builtin_params - bound_qs_builtins)
        if unbound_qs_bi:
            errs.append(f"Binding {qs_kernel}: unbound QS builtin param(s): {unbound_qs_bi}")

    if requires_1d_threadgroup and tg_dims != "1D":
        errs.append(
            f"Binding {qs_kernel}: pairing thread_index_in_threadgroup with "
            f"thread_position_in_threadgroup requires launch_grid.threadgroup_dims == '1D' "
            f"(got {tg_dims!r})"
        )

    variants = entry.get("variants")
    if not isinstance(variants, dict) or not variants:
        errs.append(f"Binding {qs_kernel}: variants must be a non-empty object")
    else:
        for vname, vspec in sorted(variants.items()):
            vctx = f"Binding {qs_kernel}[{vname}]"
            if not _check_closed_keys(vspec, *VARIANT_KEYS, vctx, errs):
                continue

            variant_refs: set[str] = set(entry_refs)
            used_qs_bufs: set[str] = set()
            unused_qs_bufs: set[str] = set()

            buffers = vspec["buffers"]
            if not isinstance(buffers, dict):
                errs.append(f"{vctx}: buffers must be an object")
            else:
                missing_bufs = sorted(mlx_dev_bufs - set(buffers.keys()))
                if missing_bufs:
                    errs.append(f"{vctx}: unbound MLX device buffer(s): {missing_bufs}")
                extra_bufs = sorted(set(buffers.keys()) - mlx_dev_bufs)
                if extra_bufs:
                    errs.append(f"{vctx}: unknown MLX device buffer(s): {extra_bufs}")

                for mbuf, bspec in sorted(buffers.items()):
                    bctx = f"{vctx}.buffers.{mbuf}"
                    if not isinstance(bspec, dict):
                        errs.append(f"{bctx}: must be an object")
                        continue
                    has_qp = "qs_param" in bspec
                    has_cb = "const_buffer" in bspec
                    if has_qp and has_cb:
                        errs.append(f"{bctx}: cannot specify both qs_param and const_buffer")
                        continue
                    if has_qp:
                        if not _check_closed_keys(bspec, *QS_BUFFER_KEYS, bctx, errs):
                            continue
                        qp = bspec["qs_param"]
                        if not isinstance(qp, str) or qp not in qs_dev_bufs:
                            errs.append(
                                f"{bctx}: qs_param {qp!r} is not a QS device buffer "
                                f"(AST: {sorted(qs_dev_bufs)})"
                            )
                        elif qp in used_qs_bufs or qp in unused_qs_bufs:
                            errs.append(
                                f"{bctx}: QS device buffer {qp!r} is bound more than once "
                                f"(buffer map must be one-to-one)"
                            )
                        else:
                            used_qs_bufs.add(qp)
                            if mbuf in mlx_buf_info:
                                m_mode, m_elem = mlx_buf_info[mbuf]
                                q_mode, q_elem = qs_buf_info[qp]
                                if m_mode == "rw" and q_mode != "rw":
                                    errs.append(
                                        f"{bctx}: writable MLX buffer {mbuf!r} cannot bind "
                                        f"read-only QS buffer {qp!r}"
                                    )
                                if not _type_compat(q_elem, m_elem):
                                    errs.append(
                                        f"{bctx}: QS buffer {qp!r} dtype {q_elem!r} != "
                                        f"MLX buffer {mbuf!r} dtype {m_elem!r}"
                                    )
                        if "row_slice" in bspec:
                            try:
                                _, rs_refs = parse_binding_arith_expr(bspec["row_slice"])
                                variant_refs.update(rs_refs)
                                for ref in sorted(rs_refs):
                                    check_qs_ref(ref, f"{vname}.buffers.{mbuf}.row_slice")
                            except ValueError as exc:
                                errs.append(
                                    f"{bctx}.row_slice: invalid expression "
                                    f"{bspec['row_slice']!r}: {exc}"
                                )
                    elif has_cb:
                        if not _check_closed_keys(bspec, *CONST_BUFFER_BINDING_KEYS, bctx, errs):
                            continue
                        cb = bspec["const_buffer"]
                        if _check_closed_keys(cb, *CONST_BUFFER_KEYS, f"{bctx}.const_buffer", errs):
                            cb_dtype = cb["dtype"]
                            cb_len = cb["len"]
                            cb_val = cb["value"]
                            if not isinstance(cb_dtype, str) or not cb_dtype.strip():
                                errs.append(f"{bctx}.const_buffer.dtype: must be a non-empty string")
                            elif mbuf in mlx_buf_info:
                                _, m_elem = mlx_buf_info[mbuf]
                                if canon_element_type(cb_dtype) != m_elem:
                                    errs.append(
                                        f"{bctx}.const_buffer.dtype: {cb_dtype!r} "
                                        f"(canonical {canon_element_type(cb_dtype)!r}) != "
                                        f"MLX buffer {mbuf!r} dtype {m_elem!r}"
                                    )
                            if isinstance(cb_len, bool) or not isinstance(cb_len, int) or cb_len < 1:
                                errs.append(
                                    f"{bctx}.const_buffer.len: must be an integer >= 1 (got {cb_len!r})"
                                )
                            if (
                                isinstance(cb_val, bool)
                                or not isinstance(cb_val, (int, float, Decimal))
                                or not math.isfinite(cb_val)
                            ):
                                errs.append(
                                    f"{bctx}.const_buffer.value: must be a finite number (got {cb_val!r})"
                                )
                        if "qs_unused_param" in bspec:
                            qu = bspec["qs_unused_param"]
                            if not isinstance(qu, str) or qu not in qs_dev_bufs:
                                errs.append(
                                    f"{bctx}.qs_unused_param: {qu!r} is not a QS device buffer "
                                    f"(AST: {sorted(qs_dev_bufs)})"
                                )
                            elif qu in used_qs_bufs or qu in unused_qs_bufs:
                                errs.append(
                                    f"{bctx}.qs_unused_param: QS device buffer {qu!r} "
                                    f"already bound in this variant"
                                )
                            else:
                                unused_qs_bufs.add(qu)
                    else:
                        errs.append(f"{bctx}: must specify qs_param or const_buffer")

                unbound_qs_bufs = sorted(qs_dev_bufs - (used_qs_bufs | unused_qs_bufs))
                if unbound_qs_bufs:
                    errs.append(f"{vctx}: unbound QS device buffer(s): {unbound_qs_bufs}")

            scalars = vspec["scalars"]
            if not isinstance(scalars, dict):
                errs.append(f"{vctx}: scalars must be an object")
            else:
                missing_scalars = sorted(mlx_const_scalars - set(scalars.keys()))
                if missing_scalars:
                    errs.append(f"{vctx}: unbound MLX scalar param(s): {missing_scalars}")
                extra_scalars = sorted(set(scalars.keys()) - mlx_const_scalars)
                if extra_scalars:
                    errs.append(f"{vctx}: unknown MLX scalar param(s): {extra_scalars}")
                for msc, sspec in sorted(scalars.items()):
                    sctx = f"{vctx}.scalars.{msc}"
                    if not _check_closed_keys(sspec, *SCALAR_KEYS, sctx, errs):
                        continue
                    try:
                        _, sc_refs = parse_binding_arith_expr(sspec["expr"])
                        variant_refs.update(sc_refs)
                        for ref in sorted(sc_refs):
                            check_qs_ref(
                                ref, f"{vname}.scalars.{msc}", allow_builtins=False
                            )
                    except ValueError as exc:
                        errs.append(f"{sctx}.expr: invalid expression {sspec['expr']!r}: {exc}")

            preconditions = vspec["preconditions"]
            all_disjoint_groups: list[list[str]] = []
            if not isinstance(preconditions, list) or not preconditions:
                errs.append(f"{vctx}: preconditions must be a non-empty list of expressions")
            else:
                for pidx, pre in enumerate(preconditions):
                    pctx = f"{vctx}.preconditions[{pidx}]"
                    if not isinstance(pre, str):
                        errs.append(f"{pctx}: must be a string expression")
                        continue
                    try:
                        _, p_refs, p_disj = parse_binding_bool_expr(pre)
                        variant_refs.update(p_refs)
                        all_disjoint_groups.extend(p_disj)
                        for ref in sorted(p_refs):
                            check_qs_ref(
                                ref,
                                f"{vname}.preconditions[{pidx}]",
                                allow_buffers=False,
                            )
                        for grp in p_disj:
                            for buf_name in grp:
                                if buf_name not in qs_dev_bufs:
                                    errs.append(
                                        f"{pctx}: disjoint(...) argument {buf_name!r} "
                                        f"is not a QS device buffer"
                                    )
                    except ValueError as exc:
                        errs.append(f"{pctx}: invalid expression {pre!r}: {exc}")

            if len(used_qs_bufs) >= 2:
                if not any(used_qs_bufs.issubset(set(g)) for g in all_disjoint_groups):
                    errs.append(
                        f"{vctx}: preconditions must include disjoint(...) covering all "
                        f"bound QS buffers {sorted(used_qs_bufs)}"
                    )

            referenced_qs_roots = {r.split(".", 1)[0] for r in variant_refs}
            for cp in sorted(qs_const_scalars):
                fields = struct_fields_for_qs_param(cp)
                if fields:
                    missing_fields = sorted(
                        f for f in fields if f"{cp}.{f}" not in variant_refs
                    )
                    if missing_fields:
                        errs.append(
                            f"{vctx}: unconstrained QS struct field(s) on {cp!r}: {missing_fields}"
                        )
                elif cp not in referenced_qs_roots:
                    errs.append(f"{vctx}: unbound QS constant param {cp!r}")

    return (None if errs else b_sha), errs


def _bare_idents(node: object) -> list[str]:
    """The one-segment idents (builtin names, not `p.<field>`) a closed-set tree reads."""
    if not isinstance(node, dict):
        return []
    if set(node) == {"ident"}:
        path = node["ident"]
        return [path[0]] if isinstance(path, list) and len(path) == 1 else []
    out: list[str] = []
    for value in node.values():
        for child in value if isinstance(value, list) else [value]:
            out.extend(_bare_idents(child))
    return out


def build_binding_export(binding_ref: str, doc: object, raw_bytes: bytes) -> dict:
    """Parse every expression of a binding file into its export document.

    Fails closed (RuntimeError) on any shape error or any expression the binding
    grammar cannot parse; raw expression text is never emitted.
    """
    errs: list[str] = []

    def tree(text: object, ctx: str, parse) -> dict | None:
        try:
            return binding_tree_to_json(parse(text)[0])
        except ValueError as exc:
            errs.append(f"{ctx}: invalid expression {text!r}: {exc}")
            return None

    def arith(text: object, ctx: str) -> dict | None:
        return tree(text, ctx, parse_binding_arith_expr)

    def boolean(text: object, ctx: str) -> dict | None:
        return tree(text, ctx, parse_binding_bool_expr)

    def name(value: object, ctx: str, *, nullable: bool = False) -> str | None:
        if value is None and nullable:
            return None
        if not isinstance(value, str) or not value:
            errs.append(f"{ctx}: must be a non-empty string")
        return value

    fctx = f"Binding file {binding_ref!r}"
    if not _check_closed_keys(doc, *BINDING_FILE_KEYS, fctx, errs):
        raise RuntimeError("Binding export failed:\n  - " + "\n  - ".join(errs))
    if doc["schema"] != BINDING_SCHEMA:
        errs.append(f"{fctx}: schema {doc['schema']!r} != {BINDING_SCHEMA!r}")
    name(doc["family"], f"{fctx}.family")
    bindings_map = doc["bindings"]
    if not isinstance(bindings_map, dict) or not bindings_map:
        errs.append(f"{fctx}: bindings must be a non-empty object")
        bindings_map = {}

    out_bindings: dict[str, dict] = {}
    for bname, entry in sorted(bindings_map.items()):
        ectx = f"Binding {bname}"
        if not _check_closed_keys(entry, *BINDING_ENTRY_KEYS, ectx, errs):
            continue
        out_entry: dict[str, object] = {
            key: name(entry[key], f"{ectx}.{key}")
            for key in ("qs_kernel", "mlx_kernel", "mlx_host_name")
        }
        out_entry["domain"] = boolean(entry["domain"], f"{ectx}.domain")

        lg = entry["launch_grid"]
        if _check_closed_keys(lg, *LAUNCH_GRID_KEYS, f"{ectx}.launch_grid", errs):
            if lg["threadgroup_dims"] not in VALID_THREADGROUP_DIMS:
                errs.append(f"{ectx}.launch_grid.threadgroup_dims: {lg['threadgroup_dims']!r}")
            out_entry["launch_grid"] = {
                "threadgroup_dims": lg["threadgroup_dims"],
                "lsize_expr": arith(lg["lsize_expr"], f"{ectx}.launch_grid.lsize_expr"),
                "tgid_bound": boolean(lg["tgid_bound"], f"{ectx}.launch_grid.tgid_bound"),
            }

        builtins = entry["builtins"]
        out_builtins: list[dict] = []
        if not isinstance(builtins, list) or not builtins:
            errs.append(f"{ectx}.builtins: must be a non-empty list")
        else:
            for idx, bi in enumerate(builtins):
                bctx = f"{ectx}.builtins[{idx}]"
                if not _check_closed_keys(bi, *BUILTIN_KEYS, bctx, errs):
                    continue
                if not isinstance(bi["role"], str) or bi["role"] not in BUILTIN_ROLE_ATTRS:
                    errs.append(f"{bctx}: unknown builtin role {bi['role']!r}")
                out_builtins.append(
                    {
                        "role": bi["role"],
                        "qs_param": name(bi["qs_param"], f"{bctx}.qs_param", nullable=True),
                        "mlx_param": name(bi["mlx_param"], f"{bctx}.mlx_param", nullable=True),
                    }
                )
        out_entry["builtins"] = out_builtins
        # A name a domain reads without `p.` must be the QS argument a builtin row gives one of
        # DOMAIN_BUILTIN_ROLES (validate_binding checks that row's role against the QS AST).
        roles = {b["qs_param"]: b["role"] for b in out_builtins if b["qs_param"] is not None}
        for ident in _bare_idents(out_entry["domain"]):
            if roles.get(ident) not in DOMAIN_BUILTIN_ROLES:
                errs.append(
                    f"{ectx}.domain: `{ident}` is not the QS argument of a builtin row with role "
                    f"in {sorted(DOMAIN_BUILTIN_ROLES)} (row role: {roles.get(ident)!r})"
                )

        variants = entry["variants"]
        out_variants: dict[str, dict] = {}
        if not isinstance(variants, dict) or not variants:
            errs.append(f"{ectx}.variants: must be a non-empty object")
            variants = {}
        for vname, vspec in sorted(variants.items()):
            vctx = f"{ectx}[{vname}]"
            if not _check_closed_keys(vspec, *VARIANT_KEYS, vctx, errs):
                continue
            out_buffers: dict[str, dict] = {}
            buffers = vspec["buffers"]
            if not isinstance(buffers, dict) or not buffers:
                errs.append(f"{vctx}.buffers: must be a non-empty object")
                buffers = {}
            for mbuf, bspec in sorted(buffers.items()):
                bctx = f"{vctx}.buffers.{mbuf}"
                if isinstance(bspec, dict) and "qs_param" in bspec:
                    if not _check_closed_keys(bspec, *QS_BUFFER_KEYS, bctx, errs):
                        continue
                    out_buf: dict[str, object] = {"qs_param": name(bspec["qs_param"], f"{bctx}.qs_param")}
                    if "row_slice" in bspec:
                        out_buf["row_slice"] = arith(bspec["row_slice"], f"{bctx}.row_slice")
                elif isinstance(bspec, dict) and "const_buffer" in bspec:
                    if not _check_closed_keys(bspec, *CONST_BUFFER_BINDING_KEYS, bctx, errs):
                        continue
                    cb = bspec["const_buffer"]
                    if not _check_closed_keys(cb, *CONST_BUFFER_KEYS, f"{bctx}.const_buffer", errs):
                        continue
                    dtype, length, value = cb["dtype"], cb["len"], cb["value"]
                    if not isinstance(dtype, str) or not dtype.strip():
                        errs.append(f"{bctx}.const_buffer.dtype: must be a non-empty string")
                        dtype = ""
                    if type(length) is not int or length < 1:
                        errs.append(f"{bctx}.const_buffer.len: must be an integer >= 1")
                    canon = canon_element_type(dtype)
                    try:
                        bits = float_bits(value, canon)
                    except ValueError as exc:
                        errs.append(f"{bctx}.const_buffer.value: {exc}")
                        bits = 0
                    out_buf = {"const_buffer": {"dtype": canon, "len": length, "bits": bits}}
                    if "qs_unused_param" in bspec:
                        out_buf["qs_unused_param"] = name(
                            bspec["qs_unused_param"], f"{bctx}.qs_unused_param"
                        )
                else:
                    errs.append(f"{bctx}: must specify qs_param or const_buffer")
                    continue
                out_buffers[mbuf] = out_buf

            scalars = vspec["scalars"]
            out_scalars: dict[str, dict | None] = {}
            if not isinstance(scalars, dict):
                errs.append(f"{vctx}.scalars: must be an object")
                scalars = {}
            for msc, sspec in sorted(scalars.items()):
                sctx = f"{vctx}.scalars.{msc}"
                if _check_closed_keys(sspec, *SCALAR_KEYS, sctx, errs):
                    out_scalars[msc] = arith(sspec["expr"], f"{sctx}.expr")

            preconditions = vspec["preconditions"]
            if not isinstance(preconditions, list) or not preconditions:
                errs.append(f"{vctx}.preconditions: must be a non-empty list")
                preconditions = []
            out_variants[vname] = {
                "buffers": out_buffers,
                "scalars": out_scalars,
                "preconditions": [
                    boolean(pre, f"{vctx}.preconditions[{pidx}]")
                    for pidx, pre in enumerate(preconditions)
                ],
            }
        out_entry["variants"] = out_variants
        out_bindings[bname] = out_entry

    if errs:
        msg = "\n".join(f"  - {e}" for e in errs)
        raise RuntimeError(f"Binding export failed for {binding_ref!r} ({len(errs)} error(s)):\n{msg}")
    return {
        "schema": BINDING_EXPORT_SCHEMA,
        "source": binding_ref,
        "source_sha256": sha256_bytes([raw_bytes]),
        "family": doc["family"],
        "bindings": out_bindings,
    }


def float_bits(value: object, dtype: str) -> int:
    """The exact bit pattern of the decimal `value` in the float format of `dtype`.

    The one owner of decimal-to-bits: the value must be exactly representable as a normal
    number or as zero (a decimal that would round, a subnormal, or a value beyond the format's
    range raises ValueError). The sign of zero is kept, so -0.0 gives the sign bit alone.
    """
    fmt = FLOAT_FORMATS.get(dtype)
    if fmt is None:
        raise ValueError(f"dtype {dtype!r} has no exact float encoding (known: {sorted(FLOAT_FORMATS)})")
    _, mant, expo = fmt
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)) or (
        isinstance(value, Decimal) and not value.is_finite()
    ):
        raise ValueError(f"{value!r} is not a finite decimal number")
    negative = value.is_signed() if isinstance(value, Decimal) else value < 0
    sign = int(negative) << (mant + expo)
    if value == 0:
        return sign
    # Bound the decimal exponent before any exact arithmetic, so a value like 1e999999999 is
    # refused at once instead of building a huge Fraction: a normal number of the format lies in
    # [2^(1-bias), 2^(bias+1)), whose decimal exponents are within [lo, hi].
    bias = 2 ** (expo - 1) - 1
    lo = math.floor((1 - bias) * math.log10(2)) - 1
    hi = math.ceil((bias + 1) * math.log10(2))
    in_range = (
        lo <= value.adjusted() <= hi if isinstance(value, Decimal) else abs(value).bit_length() <= bias + 1
    )
    if not in_range:
        shown = f"{value:.6g}" if isinstance(value, Decimal) else f"an integer of {abs(value).bit_length()} bits"
        raise ValueError(f"{shown} is not a normal number of {dtype}")
    q = abs(Fraction(value))
    k = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** k > q:
        k -= 1
    scaled = q / Fraction(2) ** k * 2**mant  # 2^mant <= scaled < 2^(mant+1)
    if scaled.denominator != 1:
        raise ValueError(f"{value} is not exactly representable in {dtype}")
    biased = k + bias
    if not 1 <= biased <= 2**expo - 2:
        raise ValueError(f"{value} is not a normal number of {dtype}")
    return sign | biased << mant | (scaled.numerator - 2**mant)


def lean_string(s: object) -> str:
    """The one escaper of the Lean export: `s` as one Lean string literal that decodes to `s`.

    Printable ASCII stays, except `"` and `\\`, which are escaped; every other character is
    `\\uXXXX` (Lean's escape has exactly four hex digits). A lone surrogate or a character
    above U+FFFF has no such escape and raises ValueError. The result never ends a literal
    early and never leaves anything in code position.
    """
    if not isinstance(s, str):
        raise ValueError(f"{s!r} is not a string")
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch in ('"', "\\"):
            out.append("\\" + ch)
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        elif 0xD800 <= o < 0xE000:
            raise ValueError(f"{s!r} holds a lone surrogate U+{o:04X}, which no Lean string holds")
        elif o > 0xFFFF:
            raise ValueError(f"{s!r} holds U+{o:X}, above U+FFFF, which has no Lean escape")
        else:
            out.append(f"\\u{o:04X}")
    out.append('"')
    return "".join(out)


def lean_module_name(binding_ref: str) -> str:
    """The Lean module (and namespace) name of a binding's export: `rms_norm` -> `RmsNorm`.

    Only binding names of lowercase words joined by `_` have one; any other name raises
    ValueError, so no input text reaches code position.
    """
    m = BINDING_REF_RE.fullmatch(binding_ref)
    name = m.group(1) if m else ""
    if not LEAN_MODULE_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Binding {binding_ref!r}: name {name!r} has no Lean module name "
            "(lowercase letters and digits in words joined by '_', starting with a letter)"
        )
    return "".join(w[0].upper() + w[1:] for w in name.split("_"))


def lean_tree(node: object) -> str:
    """A tree of the closed node set (binding_tree_to_json) as a Llvmlean.Expr.Ex term.

    Operators come from fixed tables, names go through lean_string, a negative literal is
    `.neg (.num n)`; any other node raises RuntimeError.
    """
    if not isinstance(node, dict):
        raise RuntimeError(f"binding tree node is not an object: {node!r}")
    keys = set(node)
    if keys == {"num"} and type(node["num"]) is int:
        n = node["num"]
        return f".num {n}" if n >= 0 else f".neg (.num {-n})"
    if keys == {"ident"} and isinstance(node["ident"], list) and node["ident"]:
        return f".var {lean_string('.'.join(node['ident']))}"
    if keys == {"neg"}:
        return f".neg ({lean_tree(node['neg'])})"
    if keys == {"binop", "l", "r"} and node["binop"] in LEAN_BINOPS:
        return f".binop .{LEAN_BINOPS[node['binop']]} ({lean_tree(node['l'])}) ({lean_tree(node['r'])})"
    if keys == {"call", "args"} and node["call"] in LEAN_CALLS and isinstance(node["args"], list):
        args = ", ".join(lean_tree(a) for a in node["args"])
        return f".call .{LEAN_CALLS[node['call']]} [{args}]"
    if keys == {"cmp", "l", "r"} and node["cmp"] in LEAN_CMPS:
        return f".cmp .{LEAN_CMPS[node['cmp']]} ({lean_tree(node['l'])}) ({lean_tree(node['r'])})"
    if keys == {"and"} and isinstance(node["and"], list):
        return f".and [{', '.join(lean_tree(a) for a in node['and'])}]"
    if keys == {"disjoint"} and isinstance(node["disjoint"], list):
        return f".disjoint [{', '.join(lean_string(b) for b in node['disjoint'])}]"
    raise RuntimeError(f"binding tree node has no Lean form: {node!r}")


def _lean_opt(value: str | None) -> str:
    return "none" if value is None else f"(some {lean_string(value)})"


def _lean_buffer(buf: dict) -> str:
    if "const_buffer" in buf:
        cb = buf["const_buffer"]
        ctor, mant, expo = FLOAT_FORMATS[cb["dtype"]]
        digits = (1 + mant + expo) // 4
        return (
            f".const (.{ctor} 0x{cb['bits']:0{digits}X}) {cb['len']} "
            f"{_lean_opt(buf.get('qs_unused_param'))}"
        )
    row_slice = buf.get("row_slice")
    rs = "none" if row_slice is None else f"(some ({lean_tree(row_slice)}))"
    return f".qs {lean_string(buf['qs_param'])} {rs}"


def render_lean_export(binding_ref: str, export: dict) -> str:
    """The Lean module of an export (build_binding_export): one `Llvmlean.Binding.Export` value.

    Deterministic: entries, variants, buffers and scalars in the export's (sorted) order. Every
    string is a lean_string literal inside a constructor or a field; nothing taken from the
    binding is ever in code position (the module name is lean_module_name's identifier).
    """
    q = lean_string
    module = lean_module_name(binding_ref)
    entries: list[str] = []
    for key, e in export["bindings"].items():
        lg = e["launch_grid"]
        builtins = ",\n".join(
            f"        {{ role := {q(b['role'])}, qsParam := {_lean_opt(b['qs_param'])}, "
            f"mlxParam := {_lean_opt(b['mlx_param'])} }}"
            for b in e["builtins"]
        )
        variants: list[str] = []
        for vname, v in e["variants"].items():
            bufs = ",\n".join(f"            ({q(n)}, {_lean_buffer(b)})" for n, b in v["buffers"].items())
            scalars = ",\n".join(f"            ({q(n)}, {lean_tree(t)})" for n, t in v["scalars"].items())
            pres = ",\n".join(f"            {lean_tree(p)}" for p in v["preconditions"])
            variants.append(
                f"        ({q(vname)}, {{\n"
                f"          buffers := [\n{bufs}],\n"
                f"          scalars := [\n{scalars}],\n"
                f"          preconditions := [\n{pres}] }})"
            )
        entries.append(
            f"    ({q(key)}, {{\n"
            f"      qsKernel := {q(e['qs_kernel'])},\n"
            f"      mlxKernel := {q(e['mlx_kernel'])},\n"
            f"      mlxHostName := {q(e['mlx_host_name'])},\n"
            f"      domain := {lean_tree(e['domain'])},\n"
            f"      launchGrid := {{\n"
            f"        threadgroupDims := {q(lg['threadgroup_dims'])},\n"
            f"        lsizeExpr := {lean_tree(lg['lsize_expr'])},\n"
            f"        tgidBound := {lean_tree(lg['tgid_bound'])} }},\n"
            f"      builtins := [\n{builtins}],\n"
            f"      variants := [\n" + ",\n".join(variants) + "] })"
        )
    return (
        "-- Generated by quicksilver packages/quickproof/quicksilver/homology/generate.py\n"
        "-- (--binding-exports-only --write-binding-exports). Do not edit.\n"
        f"import {LEAN_EXPORT_IMPORT}\n"
        "\n"
        f"namespace Bindings.{module}\n"
        "\n"
        "/-- The binding export: every expression of the binding file as a parse tree. -/\n"
        "def exported : Llvmlean.Binding.Export where\n"
        f"  schema := {q(export['schema'])}\n"
        f"  source := {q(export['source'])}\n"
        f"  sourceSha256 := {q(export['source_sha256'])}\n"
        f"  family := {q(export['family'])}\n"
        "  entries := [\n" + ",\n".join(entries) + "]\n"
        "\n"
        f"end Bindings.{module}\n"
    )


def binding_export_ref(binding_ref: str) -> str:
    """`targets/bindings/<name>.json` -> `targets/bindings/<name>.lean`."""
    return binding_ref[: -len(".json")] + BINDING_EXPORT_SUFFIX


def render_binding_exports(qs_dir: pathlib.Path, map_rows: list[dict[str, str]]) -> dict[str, str]:
    """Return {export_ref: deterministic Lean text} for every binding file the map references.

    Every entry of an exported binding file must be referenced by a homologous
    homology-map row, so every exported entry is also AST-validated by
    build_tsv_rows.
    """
    errs: list[str] = []
    rows_by_ref: dict[str, set[str]] = defaultdict(set)
    for row in map_rows:
        ref = (row.get("binding") or "-").strip()
        if ref == "-":
            continue
        if row["kind"] != "homologous":
            errs.append(f"{row['kind']} row must not declare a binding: {row['qs_kernel']} ({ref!r})")
            continue
        rows_by_ref[ref].add(row["qs_kernel"])

    rendered: dict[str, str] = {}
    for ref, row_kernels in sorted(rows_by_ref.items()):
        try:
            doc, raw_bytes = load_binding_file(qs_dir, ref)
        except ValueError as exc:
            errs.append(str(exc))
            continue
        export = build_binding_export(ref, doc, raw_bytes)
        entries = set(export["bindings"])
        unreferenced = sorted(entries - row_kernels)
        if unreferenced:
            errs.append(
                f"Binding file {ref!r} entries not referenced by any homologous "
                f"homology-map row (never AST-validated): {unreferenced}"
            )
        missing = sorted(row_kernels - entries)
        if missing:
            errs.append(f"Binding file {ref!r} has no entry for row(s): {missing}")
        try:
            rendered[binding_export_ref(ref)] = render_lean_export(ref, export)
        except ValueError as exc:
            errs.append(f"Binding file {ref!r}: {exc}")

    if errs:
        msg = "\n".join(f"  - {e}" for e in errs)
        raise RuntimeError(f"Binding export failed ({len(errs)} error(s)):\n{msg}")
    return rendered


class BindingExportRefused(RuntimeError):
    """An export path exists but is not a regular file (for example a symlink)."""


def _non_regular_kind(path: pathlib.Path) -> str | None:
    """Describe an existing non-regular file at `path` (never following links); None otherwise."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(mode):
        return "a symlink"
    if not stat.S_ISREG(mode):
        return "not a regular file"
    return None


def _replace_file(path: pathlib.Path, data: bytes) -> None:
    """Write `data` to a temp file beside `path`, then atomically rename it over `path`."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _export_files_under(root: pathlib.Path) -> list[pathlib.Path]:
    """Every `*.lean` entry at any depth under `root`, without following symlinks."""
    found: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            if name.endswith(BINDING_EXPORT_SUFFIX):
                found.append(pathlib.Path(dirpath) / name)
    return sorted(found)


def sync_binding_exports(
    qs_dir: pathlib.Path, map_rows: list[dict[str, str]], *, write: bool
) -> list[str]:
    """Compare every committed binding export with a fresh render.

    Returns the stale, missing or orphaned export paths (empty when up to
    date). With write=True, rewrites stale exports and deletes orphans instead.
    Raises BindingExportRefused, before touching any file, when an export path
    exists but is not a regular file: writes never follow a symlink.
    """
    rendered = render_binding_exports(qs_dir, map_rows)
    stale: list[str] = []
    refused: list[str] = []
    writes: list[tuple[pathlib.Path, bytes]] = []
    unlinks: list[pathlib.Path] = []
    for ref, text in sorted(rendered.items()):
        path = qs_dir / ref
        fresh = text.encode("utf-8")
        kind = _non_regular_kind(path)
        if kind:
            refused.append(f"{ref} is {kind}")
        elif not path.exists():
            writes.append((path, fresh))
            stale.append(f"{ref} (missing)")
        elif path.read_bytes() != fresh:
            writes.append((path, fresh))
            stale.append(ref)
    for path in _export_files_under(qs_dir / BINDINGS_DIR):
        ref = path.relative_to(qs_dir).as_posix()
        if ref in rendered:
            continue
        if _non_regular_kind(path) == "not a regular file":
            refused.append(f"{ref} is not a regular file")
            continue
        unlinks.append(path)
        stale.append(f"{ref} (orphan: no homology-map row references its source)")
    if refused:
        raise BindingExportRefused(
            "refusing binding export path(s) that are not regular files: " + "; ".join(refused)
        )
    if write:
        for path, data in writes:
            _replace_file(path, data)
        for path in unlinks:
            path.unlink()
    return stale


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


def sync_binding_exports_cli(
    qs_dir: pathlib.Path, map_rows: list[dict[str, str]], write: bool
) -> int:
    try:
        stale = sync_binding_exports(qs_dir, map_rows, write=write)
    except BindingExportRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if write:
        for ref in stale:
            print(f"Synced binding export {ref}")
        return 0
    if stale:
        print(
            "STALE: committed binding Lean export(s) differ from a fresh parse: "
            + ", ".join(stale)
            + "\n  regenerate with: python3 packages/quickproof/quicksilver/homology/generate.py "
            "--binding-exports-only --write-binding-exports",
            file=sys.stderr,
        )
        return 1
    print("Binding Lean exports up to date")
    return 0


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
    parser.add_argument("--output", type=pathlib.Path, default=None)
    parser.add_argument(
        "--binding-exports-only",
        action="store_true",
        help="only check the committed <binding>.lean exports against a fresh parse "
        "(exit 1 when stale); skips AST discovery. check.sh runs this as its own step.",
    )
    parser.add_argument(
        "--write-binding-exports",
        action="store_true",
        help="with --binding-exports-only: rewrite stale exports and delete orphans",
    )
    args = parser.parse_args()

    if args.binding_exports_only:
        unused = [
            flag
            for flag, value in (
                ("--output", args.output),
                ("--metalean", args.metalean),
                ("--mlx-src", args.mlx_src),
            )
            if value is not None
        ]
        if unused:
            parser.error(f"{', '.join(unused)} not used with --binding-exports-only")
        return sync_binding_exports_cli(qs_dir, load_homology_map(args.map), args.write_binding_exports)
    if args.write_binding_exports:
        parser.error("--write-binding-exports requires --binding-exports-only")
    if args.output is None:
        parser.error("--output is required unless --binding-exports-only is given")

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
