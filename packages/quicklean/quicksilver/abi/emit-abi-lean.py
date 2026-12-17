#!/usr/bin/env python3
"""Emit QuicksilverProofs/GeneratedAbi.lean strictly from clanglean & ziglean AST JSONL.

Zero regex over C or Zig source files: reads only compiler AST records emitted by
clanglean (`dump.sh --abi-decls`) and ziglean (`inspect.zig --abi-fns`), parses
structured type descriptors fail-closed, and hashes the audited source spans.
"""
import hashlib
import json
from pathlib import Path
import sys


C_PRIMITIVES = {
    "void": ".void",
    "bool": ".bool",
    "_Bool": ".bool",
    "char": ".int 8 true",
    "signed char": ".int 8 true",
    "int8_t": ".int 8 true",
    "unsigned char": ".int 8 false",
    "uint8_t": ".int 8 false",
    "short": ".int 16 true",
    "short int": ".int 16 true",
    "signed short": ".int 16 true",
    "int16_t": ".int 16 true",
    "unsigned short": ".int 16 false",
    "unsigned short int": ".int 16 false",
    "uint16_t": ".int 16 false",
    "int": ".int 32 true",
    "signed": ".int 32 true",
    "signed int": ".int 32 true",
    "int32_t": ".int 32 true",
    "unsigned": ".int 32 false",
    "unsigned int": ".int 32 false",
    "uint32_t": ".int 32 false",
    "long": ".int 64 true",
    "long int": ".int 64 true",
    "signed long": ".int 64 true",
    "long long": ".int 64 true",
    "signed long long": ".int 64 true",
    "int64_t": ".int 64 true",
    "ssize_t": ".int 64 true",
    "unsigned long": ".int 64 false",
    "unsigned long int": ".int 64 false",
    "unsigned long long": ".int 64 false",
    "uint64_t": ".int 64 false",
    "size_t": ".int 64 false",
    "float": ".float 32",
    "double": ".float 64",
}

ZIG_PRIMITIVES = {
    "void": ".void",
    "anyopaque": ".void",
    "bool": ".bool",
    "i8": ".int 8 true",
    "u8": ".int 8 false",
    "i16": ".int 16 true",
    "u16": ".int 16 false",
    "i32": ".int 32 true",
    "c_int": ".int 32 true",
    "u32": ".int 32 false",
    "c_uint": ".int 32 false",
    "i64": ".int 64 true",
    "isize": ".int 64 true",
    "c_long": ".int 64 true",
    "c_longlong": ".int 64 true",
    "u64": ".int 64 false",
    "usize": ".int 64 false",
    "c_ulong": ".int 64 false",
    "c_ulonglong": ".int 64 false",
    "f16": ".float 16",
    "f32": ".float 32",
    "f64": ".float 64",
}


def is_ident(s: str) -> bool:
    if not s:
        return False
    return (s[0].isalpha() or s[0] == "_") and all(c.isalnum() or c == "_" for c in s)


def split_top_level(s: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced brackets in {s!r}")
        elif ch == sep and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    if depth != 0:
        raise ValueError(f"Unclosed brackets in {s!r}")
    tail = s[start:].strip()
    if tail or parts:
        parts.append(tail)
    return parts


def find_matching_paren(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unclosed '(' in {s!r}")


def strip_word_prefix(s: str, word: str) -> tuple[bool, str]:
    if s.startswith(word) and (len(s) == len(word) or s[len(word)].isspace()):
        return True, s[len(word) :].strip()
    return False, s


def strip_word_suffix(s: str, word: str) -> tuple[bool, str]:
    if s.endswith(word) and (len(s) == len(word) or s[len(s) - len(word) - 1].isspace() or s[len(s) - len(word) - 1] == "*"):
        return True, s[: len(s) - len(word)].strip()
    return False, s


def parse_c_type(raw: str) -> str:
    s = " ".join(raw.strip().split())
    if not s:
        raise ValueError("Empty C type")

    # Function pointer: <ret> (*)(<params>) or <ret> (*const)(<params>)
    for marker in ("(*)(", "(*const)(", "(* const)("):
        idx = s.find(marker)
        if idx != -1:
            ret_str = s[:idx].strip()
            params_open = idx + len(marker) - 1
            params_close = find_matching_paren(s, params_open)
            if params_close != len(s) - 1:
                raise ValueError(f"Unexpected trailing tokens in C fnPtr: {raw!r}")
            ret_lean = parse_c_type(ret_str)
            params_inner = s[params_open + 1 : params_close].strip()
            if not params_inner or params_inner == "void":
                params_lean = "[]"
            else:
                items = [parse_c_type(p) for p in split_top_level(params_inner)]
                params_lean = "[" + ", ".join(items) + "]"
            return f"(.fnPtr true .c {ret_lean} {params_lean})"

    # Strip trailing qualifiers on a pointer itself (e.g. `int *const`, `void *restrict`).
    for qual in ("const", "restrict", "__restrict"):
        matched, rest = strip_word_suffix(s, qual)
        if matched and rest.endswith("*"):
            s = rest

    if s.endswith("*"):
        base = s[:-1].strip()
        is_const = False
        # Pointee const may appear either as prefix (`const int *`) or suffix (`int const *`).
        m_pre, rest_pre = strip_word_prefix(base, "const")
        if m_pre and "*" not in rest_pre:
            is_const = True
            base = rest_pre
        else:
            m_suf, rest_suf = strip_word_suffix(base, "const")
            if m_suf:
                is_const = True
                base = rest_suf
        pointee = parse_c_type(base)
        return f"(.ptr {'true' if is_const else 'false'} true false {pointee})"

    # Strip outer value-level `const` / `struct` / `enum` for non-pointer types.
    _, s = strip_word_prefix(s, "const")
    _, s = strip_word_prefix(s, "struct")
    _, s = strip_word_prefix(s, "enum")

    if s in C_PRIMITIVES:
        return f"({C_PRIMITIVES[s]})"
    if is_ident(s):
        return f'(.named "{s}")'
    raise ValueError(f"Unsupported C ABI type: {raw!r}")


def parse_c_fn_return(fn_qual_type: str) -> str:
    s = " ".join(fn_qual_type.strip().split())
    if not s.endswith(")"):
        raise ValueError(f"Expected C function type ending in ')': {fn_qual_type!r}")
    depth = 0
    open_idx = -1
    for i in range(len(s) - 1, -1, -1):
        if s[i] == ")":
            depth += 1
        elif s[i] == "(":
            depth -= 1
            if depth == 0:
                open_idx = i
                break
    if open_idx <= 0:
        raise ValueError(f"Could not split C function return type: {fn_qual_type!r}")
    return parse_c_type(s[:open_idx].strip())


def parse_zig_fn_type(rest: str, nullable: bool) -> str:
    if not rest.startswith("("):
        raise ValueError(f"Expected '(' after Zig fn: {rest!r}")
    close_idx = find_matching_paren(rest, 0)
    params_inner = rest[1:close_idx].strip()
    after = rest[close_idx + 1 :].strip()

    cc = ".other"
    if after.startswith("callconv("):
        cc_close = find_matching_paren(after, len("callconv"))
        cc_val = after[len("callconv(") : cc_close].strip()
        cc = ".c" if cc_val == ".c" else ".other"
        after = after[cc_close + 1 :].strip()

    if not after:
        raise ValueError(f"Missing return type in Zig fnPtr: {rest!r}")
    ret_lean = parse_zig_type(after)
    if not params_inner:
        params_lean = "[]"
    else:
        param_items = []
        for p in split_top_level(params_inner):
            # Support optional parameter names inside fn types (`x: ?*anyopaque`).
            if ":" in p:
                _, p = p.split(":", 1)
                p = p.strip()
            param_items.append(parse_zig_type(p))
        params_lean = "[" + ", ".join(param_items) + "]"
    return f"(.fnPtr {'true' if nullable else 'false'} {cc} {ret_lean} {params_lean})"


def parse_zig_type(raw: str) -> str:
    s = " ".join(raw.strip().split())
    if not s:
        raise ValueError("Empty Zig type")

    nullable = False
    if s.startswith("?"):
        nullable = True
        s = s[1:].strip()
        if not (s.startswith("*") or s.startswith("[*]") or s.startswith("[*c]")):
            raise ValueError(f"Unsupported non-pointer Zig optional ABI type: {raw!r}")

    if s.startswith("[*c]"):
        rest = s[4:].strip()
        is_const, rest = strip_word_prefix(rest, "const")
        pointee = parse_zig_type(rest)
        return f"(.ptr {'true' if is_const else 'false'} true true {pointee})"

    if s.startswith("[*]"):
        rest = s[3:].strip()
        is_const, rest = strip_word_prefix(rest, "const")
        pointee = parse_zig_type(rest)
        return f"(.ptr {'true' if is_const else 'false'} {'true' if nullable else 'false'} true {pointee})"

    if s.startswith("*"):
        rest = s[1:].strip()
        is_const, after_const = strip_word_prefix(rest, "const")
        if is_const:
            is_fn, after_fn = strip_word_prefix(after_const, "fn")
            if is_fn:
                return parse_zig_fn_type(after_fn, nullable)
            pointee = parse_zig_type(after_const)
            return f"(.ptr true {'true' if nullable else 'false'} false {pointee})"
        is_fn, after_fn = strip_word_prefix(rest, "fn")
        if is_fn:
            return parse_zig_fn_type(after_fn, nullable)
        pointee = parse_zig_type(rest)
        return f"(.ptr false {'true' if nullable else 'false'} false {pointee})"

    if s in ZIG_PRIMITIVES:
        return f"({ZIG_PRIMITIVES[s]})"
    if "." in s:
        seg = s.rsplit(".", 1)[-1]
        if is_ident(seg):
            return f'(.named "{seg}")'
    if is_ident(s):
        return f'(.named "{s}")'
    raise ValueError(f"Unsupported Zig ABI type: {raw!r}")


def format_sig(def_name: str, sym: str, cc: str, ret_lean: str, params_lean: list[str]) -> str:
    params_body = ",\n    ".join(params_lean)
    return (
        f"def {def_name} : AbiSig where\n"
        f'  name := "{sym}"\n'
        f"  cc := {cc}\n"
        f"  ret := {ret_lean}\n"
        f"  params := [\n    {params_body}\n  ]\n"
    )


def span_bytes(path: Path, start: int, stop: int) -> bytes:
    data = path.read_bytes()
    if start < 0 or stop > len(data) or stop <= start:
        raise ValueError(f"Invalid source span {start}..{stop} in {path}")
    return data[start:stop]


def main() -> None:
    if len(sys.argv) != 8:
        sys.exit(
            "Usage: emit-abi-lean.py <prelude.lean.in> <symbol> <c_header_path> <c_abi.jsonl> <zig_src_path> <zig_abi.jsonl> <out.lean>"
        )

    prelude_path = Path(sys.argv[1])
    symbol = sys.argv[2]
    c_header_path = Path(sys.argv[3])
    c_jsonl_path = Path(sys.argv[4])
    zig_src_path = Path(sys.argv[5])
    zig_jsonl_path = Path(sys.argv[6])
    out_path = Path(sys.argv[7])

    c_recs = [
        json.loads(line)
        for line in c_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    c_matches = [
        r for r in c_recs if r.get("kind") == "FunctionDecl" and r.get("name") == symbol
    ]
    if not c_matches:
        sys.exit(f"Missing C FunctionDecl for {symbol} in {c_jsonl_path}")
    c_rec = c_matches[-1]
    if c_rec.get("variadic"):
        sys.exit(f"Variadic C function not supported in ABI contract: {symbol}")

    zig_recs = [
        json.loads(line)
        for line in zig_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    zig_matches = [r for r in zig_recs if r.get("name") == symbol]
    if len(zig_matches) != 1:
        sys.exit(f"Expected exactly 1 Zig fn_decl for {symbol}, got {len(zig_matches)}")
    zig_rec = zig_matches[0]

    c_ret = parse_c_fn_return(c_rec["ty"])
    c_params = [parse_c_type(p["ty"]) for p in c_rec["params"]]

    zig_cc = ".c" if zig_rec.get("callconv") == "c" else ".other"
    zig_ret = parse_zig_type(zig_rec["ret"])
    zig_params = [parse_zig_type(p["ty"]) for p in zig_rec["params"]]

    h = hashlib.sha256()
    h.update(b"c\x00")
    h.update(span_bytes(c_header_path, int(c_rec["start"]), int(c_rec["stop"])))
    h.update(b"\x00zig\x00")
    h.update(span_bytes(zig_src_path, int(zig_rec["start"]), int(zig_rec["stop"])))
    digest = h.hexdigest()

    out = [
        prelude_path.read_text(encoding="utf-8").rstrip(),
        "",
        format_sig(f"c_{symbol}", symbol, ".c", c_ret, c_params).rstrip(),
        "",
        format_sig(f"zig_{symbol}", symbol, zig_cc, zig_ret, zig_params).rstrip(),
        "",
        f"-- Audited source spans SHA-256 {digest}",
        "end QuicksilverProofs.AbiContract",
        "",
    ]
    out_path.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
