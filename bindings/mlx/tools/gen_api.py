#!/usr/bin/env python3
"""Generate the MLX C++ API definitions that call the mlx-c ABI.

    python3 -I bindings/mlx/tools/gen_api.py <oracle stage> [--check]

<oracle stage> is the directory scripts/abi/oracle.sh builds: <stage>/include holds the pinned
mlx-c with its patches applied, <stage>/wheel/mlx/include holds MLX 0.33.0's headers from the
pinned mlx-metal wheel. mlx-c is generated one to one from those headers: every mlx_* function
calls exactly one mlx::core function. This tool reads that call with clang's AST (the callee's
declared C++ type and the argument expression for each C++ parameter) and writes the inverse:
a definition of the C++ function, with the declared signature, that converts its arguments to
the C parameters and calls the mlx_* function through the bridge (src/bridge.h).

Outputs (both committed; --check fails if they differ from what would be written):
  src/gen/api_gen.cpp  the definitions
  src/gen/api_gen.tsv  one row per mlx-c function: C name, C++ function, status, note
Status `generated` means a definition was written. `manual` means the C++ side is written by
hand in src/ or is refused there (the note says why the generator skipped it).
"""
import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_CPP = ROOT / "src/gen/api_gen.cpp"
OUT_TSV = ROOT / "src/gen/api_gen.tsv"

# mlx-c source files whose functions wrap MLX's public C++ API.
FILES = [
    "ops.cpp", "fast.cpp", "random.cpp", "linalg.cpp", "fft.cpp", "memory.cpp",
    "metal.cpp", "cuda.cpp", "transforms.cpp", "transforms_impl.cpp", "compile.cpp",
    "io.cpp", "stream.cpp", "device.cpp", "export.cpp", "distributed.cpp",
    "distributed_group.cpp", "graph_utils.cpp", "version.cpp",
]

# mlx-c functions whose C++ side is hand-written in src/ (the bridge needs more than a
# one-to-one call there: stream and device registries, closures, kernels, readers).
HAND = {
    "stream.cpp": "streams and devices are hand-written in src/stream.cpp",
    "device.cpp": "streams and devices are hand-written in src/stream.cpp",
    "compile.cpp": "compile is hand-written in src/compile.cpp over mlx-c closures",
    "export.cpp": "export has no route through the bridge; refused in src/refused.cpp",
    "distributed.cpp": "distributed is refused in src/refused.cpp",
    "distributed_group.cpp": "distributed is refused in src/refused.cpp",
    "graph_utils.cpp": "graph export is refused in src/refused.cpp",
    "transforms_impl.cpp": "vmap is refused in src/refused.cpp",
}


def walk(node, fn):
    fn(node)
    for child in node.get("inner", []) or []:
        walk(child, fn)


def extract(stage):
    recs = []
    for name in FILES:
        path = stage / "include/mlx/c" / name
        src = path.read_bytes()
        text = lambda a, b: src[a:b].decode()
        ast = subprocess.run(
            ["clang++", "-std=c++20", f"-I{stage}/include", f"-I{stage}/wheel/mlx/include",
             "-Xclang", "-ast-dump=json", "-Xclang", "-ast-dump-filter=mlx",
             "-fsyntax-only", str(path)],
            capture_output=True, text=True, check=True).stdout
        # Only the extern "C" functions this file defines (the dump also holds the private
        # inline helpers of mlx-c's headers).
        own = set(re.findall(r'extern "C"[^(]*?\b(mlx_\w+)\(', src.decode()))
        # Callees MLX's headers define inline need no definition: the ids (valid within this
        # one dump) of mlx::core function declarations that have a body.
        dec = json.JSONDecoder()
        nodes, j = [], 0
        while j < len(ast):
            while j < len(ast) and ast[j] in " \n\r\t":
                j += 1
            if j >= len(ast):
                break
            node, j = dec.raw_decode(ast, j)
            nodes.append(node)
        inline_ids = set()
        for top in nodes:
            def note(n):
                if n.get("kind") in ("FunctionDecl", "CXXMethodDecl") and any(
                        c.get("kind") == "CompoundStmt" for c in n.get("inner", [])):
                    inline_ids.add(n["id"])
            if not top.get("name", "").startswith("mlx_"):
                walk(top, note)
        i, seen = 0, set()
        for node in nodes:
            if node.get("kind") != "FunctionDecl" or not node.get("name", "").startswith("mlx_"):
                continue
            if not any(c.get("kind") == "CompoundStmt" for c in node.get("inner", [])):
                continue
            if node["name"] not in own or node["name"] in seen:
                continue
            seen.add(node["name"])
            params = [(p.get("name"), p["type"]["qualType"]) for p in node.get("inner", [])
                      if p.get("kind") == "ParmVarDecl"]
            calls = []

            def visit(n):
                if n.get("kind") != "CallExpr":
                    return
                callee = n["inner"][0]
                ref = []
                walk(callee, lambda m: ref.append(m) if m.get("kind") == "DeclRefExpr" else None)
                if not ref or "referencedDecl" not in ref[0]:
                    return
                rng = callee["range"]
                b, e = rng["begin"].get("offset"), rng["end"].get("offset")
                ctext = text(b, e + rng["end"].get("tokLen", 0)) if b is not None and e is not None else ""
                if not ctext.startswith("mlx::core::"):
                    return
                args = []
                for a in n["inner"][1:]:
                    ab, ae = a["range"]["begin"].get("offset"), a["range"]["end"].get("offset")
                    tl = a["range"]["end"].get("tokLen", 0)
                    a_text = text(ab, ae + tl) if ab is not None and ae is not None else "?"
                    # A patch passes a missing C++ parameter as a constant and names it in a
                    # trailing `/* default of <header> <function>(<param>) */` comment.
                    tail = src[ae + tl:].split(b"\n", 1)[0].decode() if ae is not None else ""
                    m = re.search(r"/\* default of \S+ \w+\((\w+)\) \*/", tail)
                    args.append({"text": a_text, "param": m.group(1) if m else None})
                calls.append({"qual": ctext, "type": ref[0]["referencedDecl"]["type"]["qualType"],
                              "args": args, "inline": ref[0]["referencedDecl"]["id"] in inline_ids})

            walk(node, visit)
            recs.append({"file": name, "name": node["name"], "params": params, "calls": calls})
    return recs


def split_top(s, sep=","):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def split_fn_type(t):
    # "array (const array &, StreamOrDevice)" -> ("array", [...]); find the parameter list's
    # opening parenthesis at template depth 0.
    depth = 0
    for i, ch in enumerate(t):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            return t[:i].strip(), split_top(t[i + 1:t.rindex(")")])
    raise ValueError(t)


def norm(t):
    t = re.sub(r"\bconst\b", "", t).replace("&", "")
    return re.sub(r"\s+", " ", t).strip().replace("< ", "<").replace(" >", ">")


IDENT = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\b")


class Skip(Exception):
    pass


# mlx-c functions whose MLX implementation resolves a default stream on the CPU unless CUDA
# is available (mlx/io/load.cpp); the bridge must pick the same default.
IO_STREAM = {"mlx_load"}


def convert(ctype, argrec, cparams, pname, cname=""):
    """Return (list of (cparam name, C expression), precheck statement or None)."""
    arg = argrec["text"]
    what = argrec["param"] or pname
    refs = [w for w in IDENT.findall(arg) if w in cparams]
    refs = list(dict.fromkeys(refs))
    t = norm(ctype)
    if not refs:
        # A value the patched mlx-c passes as a constant (a C++ parameter the ABI lacks).
        lit = arg.strip()
        if lit == "std::nullopt":
            return [], f"if ({pname}.has_value()) bridge::not_in_abi(__func__, \"{what}\");"
        if re.fullmatch(r"-?\d+(\.\d+)?f?|true|false", lit):
            return [], f"if ({pname} != {lit}) bridge::not_in_abi(__func__, \"{what}\");"
        raise Skip(f"constant argument {lit!r} for {ctype}")
    one = lambda e: ([(refs[0], e)], None)
    if t == "array":
        return one(f"bridge::H({pname})")
    if t == "StreamOrDevice" and cname in IO_STREAM:
        return one(f"bridge::S_io({pname})")
    if t in ("StreamOrDevice", "Stream"):
        return one(f"bridge::S({pname})")
    if t == "Dtype":
        return one(f"bridge::D({pname})")
    if t == "FFTNorm":
        return one(f"bridge::FN({pname})")
    if t in ("bool", "int", "float", "double", "size_t", "uint64_t", "std::uintptr_t"):
        return one(pname)
    if t == "std::string":
        return one(f"{pname}.c_str()")
    if t in ("Shape", "Strides", "std::vector<int>"):
        if len(refs) != 2:
            raise Skip(f"{ctype} from {arg!r}")
        return [(refs[0], f"{pname}.data()"), (refs[1], f"{pname}.size()")], None
    if t == "std::optional<array>":
        return one(f"bridge::OA({pname})")
    if t == "std::optional<int>":
        return one(f"mlx_optional_int{{{pname}.value_or(0), {pname}.has_value()}}")
    if t == "std::optional<float>":
        return one(f"mlx_optional_float{{{pname}.value_or(0.0f), {pname}.has_value()}}")
    if t == "std::optional<Dtype>":
        return one(f"bridge::OD({pname})")
    if t == "std::optional<std::vector<int>>":
        if len(refs) != 2:
            raise Skip(f"{ctype} from {arg!r}")
        return [(refs[0], f"bridge::OVP({pname})"), (refs[1], f"bridge::OVN({pname})")], None
    if t == "std::pair<int, int>":
        return [(refs[0], f"{pname}.first"), (refs[1], f"{pname}.second")], None
    if t == "std::tuple<int, int, int>":
        return [(r, f"std::get<{k}>({pname})") for k, r in enumerate(refs)], None
    if t == "std::vector<array>":
        return one(f"bridge::VA({pname}).get()")
    if t == "Device":
        return one(f"bridge::DV({pname}).get()")
    raise Skip(f"parameter type {ctype}")


RESULT = {
    "array": ("bridge::OutArray", 1),
    "std::vector<array>": ("bridge::OutVec", 1),
    "std::pair<array, array>": ("bridge::OutArray", 2),
    "std::tuple<array, array, array>": ("bridge::OutArray", 3),
    "std::pair<std::vector<array>, std::vector<array>>": ("bridge::OutVec", 2),
}


# Families whose MLX definitions make the variants equal (mlx/ops.cpp): F(a, axis) is
# F(a, {axis}), and F(a) is F(a, {0, ..., ndim-1}). squeeze(a) drops every size-1 axis, so
# only its single-axis form is equal; transpose and roll variants differ and are not listed.
SINGLE_AXIS = {"all", "any", "sum", "prod", "max", "min", "mean", "logsumexp", "var", "std",
               "softmax", "count_nonzero", "median", "flip", "squeeze"}
ALL_AXES = SINGLE_AXIS - {"squeeze"}


def call_lines(rec, fill, src, by_name):
    """The MLXC_CALL of `rec`, with fallbacks to sibling mlx-c functions that compute the same
    result for the given arguments, taken only when the library does not export `rec`:
      mlx_F_axes(a, axes, ...) -> mlx_F_axis(a, axes[0], ...) when axes has one element,
                               -> mlx_F(a, ...) when axes is 0, 1, ..., ndim-1;
      mlx_F_axis(a, axis, ...) -> mlx_F_axes(a, {axis}, ...).
    MLX defines F(a, axis) and F(a) as F(a, {axis}) and F(a, all axes), so the result is the
    same array."""
    cparams = [p for p, _ in rec["params"]]
    ctypes = dict(rec["params"])
    name = rec["name"]

    def call(r, extra):
        ps = [p for p, _ in r["params"]]
        for p, t in r["params"]:
            if p in extra:
                continue
            if p not in fill or ctypes.get(p) != t:
                return None
        args = ", ".join(extra.get(p, fill.get(p)) for p in ps)
        return f"MLXC_CALL({r['name']}{', ' if args else ''}{args});"

    alts = []
    m = re.fullmatch(r"(mlx_\w+)_axes", name)
    family = m and m.group(1)[len("mlx_"):]
    if m and "axes" in src and "a" in src and family in SINGLE_AXIS:
        vec, arr = src["axes"], src["a"]
        sib = by_name.get(m.group(1) + "_axis")
        if sib:
            c = call(sib, {"axis": f"{vec}[0]"})
            if c:
                alts.append((f"{vec}.size() == 1", sib["name"], c))
        sib = by_name.get(m.group(1)) if family in ALL_AXES else None
        if sib:
            c = call(sib, {})
            if c:
                alts.append((f"bridge::all_axes({vec}, {arr}.ndim())", sib["name"], c))
    m = re.fullmatch(r"(mlx_\w+)_axis", name)
    if m and "axis" in src and m.group(1)[len("mlx_"):] in SINGLE_AXIS:
        sib = by_name.get(m.group(1) + "_axes")
        if sib:
            c = call(sib, {"axes": f"&{src['axis']}", "axes_num": "1"})
            if c:
                alts.append(("true", sib["name"], c))
    primary = call(rec, {})
    if not alts:
        return [primary]
    lines = []
    for k, (cond, sib, c) in enumerate(alts):
        kw = "if" if k == 0 else "} else if"
        lines.append(f"{kw} (!MLXC_HAS({name}) && {cond} && MLXC_HAS({sib})) {{")
        lines.append(f"  {c}")
    lines.append("} else {")
    lines.append(f"  {primary}")
    lines.append("}")
    return lines


def generate(rec, by_name):
    core = rec["calls"]
    if rec["file"] in HAND:
        raise Skip(HAND[rec["file"]])
    if len(core) != 1:
        raise Skip(f"{len(core)} mlx::core calls")
    call = core[0]
    if call["inline"]:
        raise Skip("the callee is defined inline in MLX's header")
    qual = call["qual"].rstrip("(").strip()
    ns, fname = qual.rsplit("::", 1)
    ret, ptypes = split_fn_type(call["type"])
    if len(ptypes) != len(call["args"]):
        raise Skip("argument count differs from parameter count")
    cparams = [p for p, _ in rec["params"]]
    ctypes = dict(rec["params"])
    outs = [p for p in cparams if re.fullmatch(r"res(_\d+)?", p or "")]
    ins = [p for p in cparams if p not in outs]
    fill, checks, src = {}, [], {}
    sig = []
    for k, (pt, arg) in enumerate(zip(ptypes, call["args"])):
        pname = f"p{k}"
        sig.append(f"{pt} {pname}")
        pairs, check = convert(pt, arg, ins, pname, rec["name"])
        if check:
            checks.append(check)
        for cp, expr in pairs:
            if cp in fill:
                raise Skip(f"C parameter {cp} fed twice")
            fill[cp] = expr
            src[cp] = pname
    missing = [p for p in ins if p not in fill]
    if missing:
        raise Skip(f"C parameters not fed: {missing}")
    rnorm = norm(ret)
    body = list(checks)
    if rnorm == "void":
        if outs:
            raise Skip("void with outputs")
        body.extend(call_lines(rec, fill, src, by_name))
    elif rnorm in RESULT:
        kind, n = RESULT[rnorm]
        if len(outs) != n:
            raise Skip(f"{rnorm} with {len(outs)} outputs")
        want = "mlx_array *" if kind == "bridge::OutArray" else "mlx_vector_array *"
        if any(ctypes[o] != want for o in outs):
            raise Skip(f"output types {[ctypes[o] for o in outs]}")
        for k in range(n):
            body.append(f"{kind} r{k};")
            fill[outs[k]] = f"r{k}.out()"
        body.extend(call_lines(rec, fill, src, by_name))
        takes = [f"r{k}.take()" for k in range(n)]
        body.append(f"return {takes[0]};" if n == 1 else f"return {{{', '.join(takes)}}};")
    elif rnorm in ("size_t", "bool", "int"):
        if len(outs) != 1 or norm(ctypes[outs[0]]) not in (f"{rnorm} *", f"{rnorm}*"):
            raise Skip(f"{rnorm} result through {[ctypes.get(o) for o in outs]}")
        body.append(f"{rnorm} r0{{}};")
        fill[outs[0]] = "&r0"
        body.extend(call_lines(rec, fill, src, by_name))
        body.append("return r0;")
    else:
        raise Skip(f"return type {ret}")
    return ns, f"{ret} {fname}({', '.join(sig)})", body, f"{ns}::{fname}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv[1:]
    if len(args) != 1:
        sys.exit(__doc__)
    stage = pathlib.Path(args[0]).resolve()
    recs = extract(stage)
    defs, rows, seen = {}, [], {}
    by_name = {r["name"]: r for r in recs}
    for rec in sorted(recs, key=lambda r: (r["file"], r["name"])):
        try:
            ns, sig, body, cxx = generate(rec, by_name)
        except Skip as e:
            cxx = rec["calls"][0]["qual"].rstrip("(").strip() if len(rec["calls"]) == 1 else "-"
            rows.append((rec["name"], cxx, "manual", str(e)))
            continue
        key = (ns, sig)
        if key in seen:
            rows.append((rec["name"], cxx, "manual", f"same C++ overload as {seen[key]}"))
            continue
        seen[key] = rec["name"]
        defs.setdefault(ns, []).append((sig, body, rec["name"]))
        rows.append((rec["name"], cxx, "generated", sig))
    out = ["// Generated by bindings/mlx/tools/gen_api.py from the pinned mlx-c (with its",
           "// scripts/abi/mlx-c-patches) and MLX 0.33.0's headers. Do not edit.",
           "// Each definition is the inverse of one mlx-c wrapper: it converts the C++",
           "// arguments to the C parameters and calls the mlx_* function.",
           "",
           '#include "bridge.h"',
           '#include "mlx/mlx.h"',
           ""]
    for ns in sorted(defs):
        out.append(f"namespace {ns} {{")
        out.append("")
        for sig, body, cname in defs[ns]:
            out.append(f"// {cname}")
            out.append(f"{sig} {{")
            out.extend("  " + b for b in body)
            out.append("}")
            out.append("")
        out.append(f"}} // namespace {ns}")
        out.append("")
    cpp = "\n".join(out)
    tsv = "mlx_c\tcxx\tstatus\tnote\n" + "".join("\t".join(r) + "\n" for r in rows)
    if check:
        bad = [p for p, s in ((OUT_CPP, cpp), (OUT_TSV, tsv)) if not p.exists() or p.read_text() != s]
        if bad:
            sys.exit(f"gen_api: out of date: {', '.join(map(str, bad))}")
        print("gen_api: up to date")
        return
    OUT_CPP.parent.mkdir(parents=True, exist_ok=True)
    OUT_CPP.write_text(cpp)
    OUT_TSV.write_text(tsv)
    n = sum(1 for r in rows if r[2] == "generated")
    print(f"gen_api: {n} generated, {len(rows) - n} manual")


if __name__ == "__main__":
    main()
