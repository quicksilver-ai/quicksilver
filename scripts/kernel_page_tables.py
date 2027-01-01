# SPDX-License-Identifier: Apache-2.0
"""Tables for the kernel pages, made from the kernel sources.

`check-kernel-pages.py` imports this module. The module owns the text between the
two markers on a kernel page and nothing else on the page:

    <!-- generated: begin -->
    <!-- generated: end -->

Sources of the text:
  - the kernel signatures in the page's kernel file: slot, name, type, access;
  - `tools/zigcheck/kernel_gpu_coverage.tsv`: the exported kernel names of the file;
  - the `extern struct`s in `packages/quickgroup-*/**/*_abi.zig`: parameter fields;
  - the `.unit` file beside the kernel file: backends, math modes, Metal version.

The parser raises `TableError` for everything it does not know. It never leaves a
kernel or a buffer out without a message.
"""
from __future__ import annotations

import pathlib
import posixpath
import re

BEGIN = "<!-- generated: begin -->"
END = "<!-- generated: end -->"
COVERAGE_TSV = "tools/zigcheck/kernel_gpu_coverage.tsv"
ABI_PREFIX = "packages/quickgroup-"

SYSTEM_VALUES = frozenset({
    "thread_position_in_grid", "thread_position_in_threadgroup",
    "thread_index_in_threadgroup", "thread_index_in_simdgroup",
    "threadgroup_position_in_grid", "threadgroups_per_grid",
    "threads_per_threadgroup", "threads_per_grid", "threads_per_simdgroup",
    "simdgroup_index_in_threadgroup", "simdgroups_per_threadgroup",
    "quadgroup_index_in_threadgroup", "thread_index_in_quadgroup",
})
MACRO_BUFFERS = {
    "QS_BUF_IN": ("device", True, "*"),
    "QS_BUF_OUT": ("device", False, "*"),
    "QS_BUF_CONST": ("constant", True, "*"),
    "QS_BUF_SHARED": ("threadgroup", False, "*"),
    "QS_PARAM": ("constant", True, "&"),
}

COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
DIRECTIVE = re.compile(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", re.M)
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"(mlx/[^"]+)"', re.M)
ENTRY = re.compile(
    r"\bQS_KERNEL\s+(?P<a>\w+)\s*\("
    r"|\[\[\s*kernel\b(?:(?!\]\]).)*\]\]\s*void\s+(?P<b>\w+)\s*\("
    r"|\bkernel\s+void\s+(?P<c>\w+)\s*\(",
    re.S,
)
STRING = re.compile(r'"[^"\n]*"')
KERNEL_WORD = re.compile(r"\bQS_KERNEL\b|\bkernel\b")
INSTANTIATE = re.compile(r'\b\w*(?:INSTANTIATE|instantiate)\w*\(\s*"(\w+)"\s*,\s*([\w:]+)')
# A macro that adds system values at the end of the arguments.
ATTRS_MACRO = re.compile(r"\s*\bQS_(?:\w+_)?ATTRS\s*$")
BUFFER = re.compile(
    r"^(?P<c1>const\s+)?(?P<space>device|constant|threadgroup)\s+(?P<c2>const\s+)?"
    r"(?P<type>.+?)\s*(?P<ptr>[*&])\s*(?P<name>\w+)$",
    re.S,
)
STRUCT = re.compile(r"^pub const (\w+) = extern struct \{\n(.*?)^\};", re.S | re.M)
STRUCT_ALIAS = re.compile(r'\b(?:msl|portable)StructNamed\(\s*(\w+)\s*,\s*"(\w+)"')
FIELD = re.compile(r"^(\w+):\s*([^=,]+?)\s*(?:=[^,]*)?,$")
METAL_STD = re.compile(r"^metal(\d+)_(\d+)$")


class TableError(Exception):
    """The sources hold something that this module cannot turn into a table."""


def split_top(text: str) -> list[str]:
    """Split at the commas that are not inside brackets."""
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [" ".join(p.split()) for p in parts if p.strip()]


def closing_paren(text: str, start: int) -> int:
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise TableError("a kernel signature has no closing parenthesis")


def parse_param(text: str) -> tuple[str, str, str, str] | None:
    """One kernel argument as (slot, name, type, access). None for a system value."""
    macro = re.match(r"^(QS_\w+)\((.*)\)$", text, re.S)
    if macro and macro.group(1) in MACRO_BUFFERS:
        args = split_top(macro.group(2))
        if len(args) < 3:
            raise TableError(f"cannot read the argument '{text}'")
        space, const, ptr = MACRO_BUFFERS[macro.group(1)]
        ctype, name, slot = ", ".join(args[:-2]), args[-2], args[-1]
        if not slot.isdigit() or not name.isidentifier():
            raise TableError(f"cannot read the argument '{text}'")
    else:
        attrs = re.findall(r"\[\[\s*(.*?)\s*\]\]", text)
        if len(attrs) != 1:
            raise TableError(f"cannot read the argument '{text}'")
        if attrs[0] in SYSTEM_VALUES:
            return None
        place = re.match(r"^(buffer|threadgroup)\((\d+)\)$", attrs[0])
        decl = BUFFER.match(text[:text.index("[[")].strip())
        if place is None or decl is None:
            raise TableError(f"cannot read the argument '{text}'")
        space, ptr = decl.group("space"), decl.group("ptr")
        if (place.group(1) == "threadgroup") != (space == "threadgroup"):
            raise TableError(f"the attribute and the address space differ in '{text}'")
        const = bool(decl.group("c1") or decl.group("c2"))
        ctype, name, slot = decl.group("type"), decl.group("name"), place.group(2)
    if space == "threadgroup":
        return f"threadgroup {slot}", name, ctype, "threadgroup memory"
    if space == "constant":
        return slot, name, ctype, "constant"
    return slot, name, ctype, "read" if const else "read and write"


def parse_kernels(text: str) -> tuple[list[tuple[str, bool, tuple]], list[tuple[str, str]]]:
    """The kernel functions of one file as (name, is_template, rows), and the
    (exported name, function) pairs that the file instantiates with a literal name."""
    code = COMMENT.sub(" ", text)
    for directive in DIRECTIVE.findall(code):
        macro = re.match(r"\s*#\s*define\s+(QS_\w*ATTRS)\b", directive)
        if macro and re.search(r"\[\[\s*(?:buffer|threadgroup|texture)\(", directive):
            raise TableError(f"the macro {macro.group(1)} hides a buffer")
    body = DIRECTIVE.sub("", code)
    found = list(ENTRY.finditer(body))
    words = len(KERNEL_WORD.findall(STRING.sub('""', body)))
    if words != len(found):
        raise TableError(f"the file says 'kernel' {words} times, but {len(found)} signatures were read")
    kernels = []
    for m in found:
        name = m.group("a") or m.group("b") or m.group("c")
        args = body[m.end():closing_paren(body, m.end())]
        args = ATTRS_MACRO.sub("", args)
        try:
            rows = tuple(r for r in map(parse_param, split_top(args)) if r is not None)
        except TableError as err:
            raise TableError(f"{name}: {err}") from None
        slots = [r[0] for r in rows]
        if len(set(slots)) != len(slots):
            raise TableError(f"{name}: two arguments use the same slot")
        if any(name == other for other, _, _ in kernels):
            raise TableError(f"{name}: declared twice in this file")
        kernels.append((name, body[:m.start()].rstrip().endswith(">"), rows))
    pairs = [(m.group(1), m.group(2).rsplit("::", 1)[-1]) for m in INSTANTIATE.finditer(body)]
    return kernels, pairs


def coverage_names(root: pathlib.Path, basename: str) -> list[str]:
    names = []
    for line in (root / COVERAGE_TSV).read_text(encoding="utf-8").splitlines():
        cells = line.split("\t")
        if not line.startswith("#") and len(cells) > 1 and cells[1] == basename:
            names.append(cells[0])
    return names


def params_structs(root: pathlib.Path, files: set[str]) -> dict[str, list[tuple[str, str]]]:
    """Every parameter struct by the name that the shader uses."""
    structs: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(f for f in files if f.startswith(ABI_PREFIX) and f.endswith("_abi.zig")):
        text = (root / path).read_text(encoding="utf-8")
        aliases = dict(STRUCT_ALIAS.findall(text))
        for m in STRUCT.finditer(text):
            fields = []
            for raw in m.group(2).splitlines():
                line = raw.split("//", 1)[0].strip()
                if not line or line.startswith("pub const "):
                    continue
                field = FIELD.match(line)
                if field is None:
                    raise TableError(f"{path}: cannot read the field '{line}' of {m.group(1)}")
                fields.append((field.group(1), field.group(2)))
            name = aliases.get(m.group(1), m.group(1))
            if structs.get(name, fields) != fields:
                raise TableError(f"{path}: {name} is declared twice with different fields")
            structs[name] = fields
    return structs


def unit_line(text: str) -> str:
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip()
    for key in ("backends", "modes"):
        if key not in values:
            raise TableError(f"the .unit file has no '{key}'")
    backends = ", ".join(v.strip() for v in values["backends"].split(","))
    modes = ", ".join(f"`{v.strip()}`" for v in values["modes"].split(","))
    if "id" not in values:
        return f"The `.unit` file gives this file no unit id. Backends: {backends}. Math modes: {modes}."
    std = METAL_STD.match(values.get("metal_std", ""))
    if std is None:
        raise TableError("cannot read 'metal_std' in the .unit file")
    return (f"Unit `{values['id']}`. Backends: {backends}. Math modes: {modes}. "
            f"Metal {std.group(1)}.{std.group(2)}.")


def name_list(names: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)


def render(root: pathlib.Path, source: str, files: set[str]) -> str:
    """The text between the markers for one kernel file, without the markers."""
    if source.endswith(".qkh.hpp"):
        raise TableError(f"{source}: there are no tables for the cores of a graph")
    if f"{source}.unit" not in files:
        raise TableError(f"{source}: there is no .unit file beside it")
    text = (root / source).read_text(encoding="utf-8")
    kernels, pairs = parse_kernels(text)
    includes = INCLUDE.findall(COMMENT.sub(" ", text))

    made: dict[str, list[str]] = {name: [] for name, template, _ in kernels if template}
    for exported, function in pairs:
        if function not in made:
            if includes:
                continue  # A template of MLX. The text below says that these names are not listed.
            raise TableError(f"{source}: '{exported}' is made from '{function}', which is not a template here")
        made[function].append(exported)
    plain = [name for name, template, _ in kernels if not template]
    exported_names = coverage_names(root, posixpath.basename(source))
    if exported_names:
        known = set(plain).union(*made.values())
        extra = sorted(known - set(exported_names))
        if extra:
            raise TableError(f"{source}: {COVERAGE_TSV} does not list {', '.join(extra)}")
        rest = [n for n in exported_names if n not in known]
        empty = [function for function, names in made.items() if not names]
        if rest and len(empty) != 1:
            raise TableError(f"{source}: no signature found for {', '.join(rest)}")
        if rest:
            made[empty[0]] = rest
        elif empty:
            raise TableError(f"{source}: no kernel name found for the template {', '.join(empty)}")
    if exported_names and not kernels:
        raise TableError(f"{source}: no kernel signature found")

    structs = params_structs(root, files)
    out: list[str] = []
    if kernels:
        # Kernels with the same arguments share their rows.
        groups: dict[tuple, list[str]] = {}
        for name, _, rows in kernels:
            groups.setdefault(rows, []).append(name)
        out += ["| Kernel | Slot | Name | Type | Access |", "|---|---|---|---|---|"]
        used: list[str] = []
        for rows, names in groups.items():
            if not rows:
                raise TableError(f"{source}: {names[0]} has no buffers")
            for i, (slot, name, ctype, access) in enumerate(rows):
                first = name_list(names) if i == 0 else ""
                if ctype in structs and access == "constant":
                    access = "parameters"
                    if ctype not in used:
                        used.append(ctype)
                elif ctype.startswith("Qs"):
                    raise TableError(f"{source}: {ctype} is not in any *_abi.zig file")
                out.append(f"| {first} | {slot} | `{name}` | `{ctype}` | {access} |")
        if used:
            out += ["", "| Parameters | Field | Type |", "|---|---|---|"]
            for struct in used:
                for i, (field, ftype) in enumerate(structs[struct]):
                    out.append(f"| {f'`{struct}`' if i == 0 else ''} | `{field}` | `{ftype}` |")
        for function, names in made.items():
            if names:
                out += ["", f"The template `{function}` makes these kernels: {name_list(names)}."]
            else:
                out += ["", f"Macros make the kernel names of the template `{function}`. They are not listed here."]
        out.append("")
    if includes:
        out += [f"This file includes code from MLX: {name_list(includes)}. "
                "The kernels that it makes from that code are not listed here.", ""]
    if not kernels and not includes:
        out += ["This file declares no kernel.", ""]
    try:
        out.append(unit_line((root / f"{source}.unit").read_text(encoding="utf-8")))
    except TableError as err:
        raise TableError(f"{source}: {err}") from None
    return "\n".join(out)


def split_page(page: str, text: str) -> tuple[str, str, str] | None:
    """(before, generated text, after). None when the page has no markers."""
    begins, ends = text.count(BEGIN), text.count(END)
    if begins == 0 and ends == 0:
        return None
    if begins != 1 or ends != 1 or text.index(BEGIN) > text.index(END):
        raise TableError(f"{page}: needs one '{BEGIN}' and, after it, one '{END}'")
    before, rest = text.split(BEGIN)
    inside, after = rest.split(END)
    return before, inside, after


def updated_page(root: pathlib.Path, page: str, source: str, files: set[str]) -> str | None:
    """The page with a current generated text. None when the page has no markers."""
    parts = split_page(page, (root / page).read_text(encoding="utf-8"))
    if parts is None:
        return None
    return f"{parts[0]}{BEGIN}\n{render(root, source, files)}\n{END}{parts[2]}"


SELFTEST_KERNEL = '''\
#define T_INSTANTIATE(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
// kernel void commented_out(device int* a [[buffer(0)]]) {}
QS_KERNEL k_macro(
    QS_BUF_IN(float, src, 0),
    QS_BUF_OUT(qs_u8, out, 1),
    QS_PARAM(QsAParams, p, 2)
    QS_METAL_GRID1_ATTRS
) {}
kernel void k_raw(const device vec<float, 4>* a [[buffer(0)]], // a, comment
    device float& b [[buffer(1)]], constant int& n [[buffer(2)]],
    uint quad [[quadgroup_index_in_threadgroup]],
    threadgroup float* tmp [[threadgroup(0)]],
    uint2 gid [[thread_position_in_grid]]) { static_assert(true, "a kernel"); }
template <typename T, int N>
[[kernel, max_total_threads_per_threadgroup(N * 32)]] void k_impl(
    const device T* a [[buffer(0)]], const constant QsAParams* p [[buffer(1)]]) {}
T_INSTANTIATE("k_impl_4", k_impl, float, 4)
'''
SELFTEST_ABI = '''\
pub const AParams = extern struct {
    pub const tag: Tag = .generated;

    M: u32, // rows
    strides: [3]i64,
    _pad: i32 = 0,
};
const HEADER = portableStructNamed(AParams, "QsAParams");
'''
SELFTEST_UNIT = "id = kg_a\nbackends = metal,cuda\nmodes = precise, fast\nmetal_std = metal3_2\n"
SELFTEST_TSV = "# comment\nk_macro\ta.metal\tx\tany\nk_raw\ta.metal\tx\tany\nk_impl_4\ta.metal\tx\tany\n"
SELFTEST_EXPECTED = '''\
| Kernel | Slot | Name | Type | Access |
|---|---|---|---|---|
| `k_macro` | 0 | `src` | `float` | read |
|  | 1 | `out` | `qs_u8` | read and write |
|  | 2 | `p` | `QsAParams` | parameters |
| `k_raw` | 0 | `a` | `vec<float, 4>` | read |
|  | 1 | `b` | `float` | read and write |
|  | 2 | `n` | `int` | constant |
|  | threadgroup 0 | `tmp` | `float` | threadgroup memory |
| `k_impl` | 0 | `a` | `T` | read |
|  | 1 | `p` | `QsAParams` | parameters |

| Parameters | Field | Type |
|---|---|---|
| `QsAParams` | `M` | `u32` |
|  | `strides` | `[3]i64` |
|  | `_pad` | `i32` |

The template `k_impl` makes these kernels: `k_impl_4`.

Unit `kg_a`. Backends: metal, cuda. Math modes: `precise`, `fast`. Metal 3.2.'''


SELFTEST_SOURCE = "packages/quickgroup-g/kernels/a.metal"
SELFTEST_TREE = {
    SELFTEST_SOURCE: SELFTEST_KERNEL,
    f"{SELFTEST_SOURCE}.unit": SELFTEST_UNIT,
    "packages/quickgroup-g/g_abi.zig": SELFTEST_ABI,
    COVERAGE_TSV: SELFTEST_TSV,
}


def write_selftest_tree(root: pathlib.Path) -> set[str]:
    for rel, body in SELFTEST_TREE.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding="utf-8")
    return set(SELFTEST_TREE)


def selftest(root: pathlib.Path) -> None:
    """Runs in an empty folder. Each planted fault must raise TableError with its text."""
    source, good = SELFTEST_SOURCE, SELFTEST_TREE

    def write(tree: dict[str, str]) -> None:
        for rel, body in tree.items():
            (root / rel).write_text(body, encoding="utf-8")

    files = write_selftest_tree(root)
    got = render(root, source, files)
    if got != SELFTEST_EXPECTED:
        raise SystemExit(f"selftest: wrong tables:\n{got}")
    faults = [
        (source, "[[buffer(1)]], constant int&", "[[texture(1)]], constant int&", "cannot read the argument"),
        (source, "[[thread_position_in_grid]]", "[[new_value]]", "cannot read the argument"),
        (source, "constant int& n [[buffer(2)]]", "constant int& n [[buffer(1)]]", "same slot"),
        (source, "QS_KERNEL k_macro(", "QS_KERNEL (k_macro)(", "signatures were read"),
        (source, "#define T_INSTANTIATE", "#define QS_METAL_GRID1_ATTRS , device int* x [[buffer(9)]]\n#define T_INSTANTIATE",
         "QS_METAL_GRID1_ATTRS hides a buffer"),
        (source, "QS_KERNEL k_macro(", "QS_KERNEL k_raw(", "declared twice"),
        (source, "QS_PARAM(QsAParams", "QS_PARAM(QsBParams", "not in any *_abi.zig"),
        (source, '"k_impl_4", k_impl', '"k_impl_4", k_other', "not a template"),
        (source, '"k_impl_4"', '"k_impl_8"', "does not list k_impl_8"),
        (COVERAGE_TSV, "k_impl_4\t", "k_impl_4\ta.metal\tx\tany\nk_gone\t", "no signature found for k_gone"),
        ("packages/quickgroup-g/g_abi.zig", "M: u32,", "M: u32", "cannot read the field"),
        (f"{source}.unit", "metal_std = metal3_2", "metal_std = new", "metal_std"),
        (f"{source}.unit", "backends = metal,cuda\n", "", "no 'backends'"),
    ]
    for path, old, new, message in faults:
        if good[path].count(old) != 1:
            raise SystemExit(f"selftest: '{old}' must be in {path} once")
        write({path: good[path].replace(old, new)})
        try:
            render(root, source, files)
        except TableError as err:
            if message not in str(err):
                raise SystemExit(f"selftest: planted '{new}', got the wrong message: {err}") from None
        else:
            raise SystemExit(f"selftest: planted '{new}' in {path} was not reported")
        write({path: good[path]})
    page = "packages/quickgroup-g/kernels/a.md"
    write({page: f"# a.metal\n\nText.\n\n{BEGIN}\nold\n{END}\n\nMore.\n"})
    if updated_page(root, page, source, files) != f"# a.metal\n\nText.\n\n{BEGIN}\n{SELFTEST_EXPECTED}\n{END}\n\nMore.\n":
        raise SystemExit("selftest: the text outside the markers changed")
    for bad in (f"{BEGIN}\n", f"{END}\n{BEGIN}\n", f"{BEGIN}\n{BEGIN}\n{END}\n"):
        write({page: bad})
        try:
            updated_page(root, page, source, files)
        except TableError:
            continue
        raise SystemExit(f"selftest: wrong markers were not reported: {bad!r}")
