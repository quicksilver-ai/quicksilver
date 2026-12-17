#!/usr/bin/env bash
# Standalone verification gate for Quicksilver's Lean 4 formal proofs.
# Runs alongside `zig build test` (invoked via `zig build quicklean`, `zig build check`, or CI).
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

MLX_ROOT="${1:-${MLX_SRC:-}}"
if [ -z "$MLX_ROOT" ] || [ ! -d "$MLX_ROOT" ]; then
  echo "INCOMPLETE: MLX_SRC must point to the pinned Stock MLX 0.33.0 checkout (SHA-256 and commit pin check unverified)" >&2
  exit 1
fi

if [ -z "${QL_INPUT:-}" ] || [ ! -d "${QL_INPUT:-}" ]; then
  echo "INCOMPLETE: QL_INPUT must point to freshly extracted artifacts (committed artifacts cannot verify extraction or stock_rms_order)" >&2
  exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar --exclude=.lake --exclude=__pycache__ -cf - . | tar -xf - -C "$work"
cd "$work"
DIR="$PWD"
cp "$QL_INPUT/GeneratedAlias.lean" "$QL_INPUT/GeneratedMathOrder.lean" QuicksilverProofs/

LAKE_BIN="$(command -v lake 2>/dev/null || true)"
if [ -z "$LAKE_BIN" ] && [ -x "$HOME/.elan/bin/lake" ]; then
  LAKE_BIN="$HOME/.elan/bin/lake"
fi
if [ -z "$LAKE_BIN" ]; then
  echo "ERROR: Lean 4 'lake' not found on PATH or ~/.elan/bin/lake." >&2
  echo "Install elan (https://github.com/leanprover/elan) — toolchain $(cat lean-toolchain) is auto-selected." >&2
  exit 1
fi

echo "==> [quicklean] Building Lean 4 verification suite ($("$LAKE_BIN" --version | head -n 1))"
"$LAKE_BIN" build
if [[ -n ${QL_OUTPUT:-} ]]; then
  echo "code obligations: unverified (no generated obligation ledger; Lean build only, not a verdict)" | tee "$QL_OUTPUT/audit.log"
else
  echo "code obligations: unverified (no generated obligation ledger; Lean build only, not a verdict)"
fi

echo "==> [quicklean] Auditing for zero sorry / admit / custom axiom"
python3 - << 'PY'
import pathlib, re, sys

root = pathlib.Path(".")
files = sorted(root.glob("QuicksilverProofs/**/*.lean")) + [root / "QuicksilverProofs.lean"]
bad = []

def strip_comments(src: str) -> str:
    # Remove nested /- ... -/ block comments and -- line comments, while
    # skipping Lean literals so comment delimiters inside them are ignored:
    #   "..." strings (\" and \\ escapes), r#"..."# raw strings,
    #   s!"..."/m!"..."/f!"..." interpolated strings with {..} interpolation,
    #   '...' char literals, and «...» guillemet identifiers.
    out = []
    n = len(src)

    def is_ident_char(c: str) -> bool:
        return c.isalnum() or c in "_'!?"

    def skip_char_lit(i: int):
        # i points at "'"; return index after the closing "'" if it is a char
        # literal, else None (an identifier prime or stray quote).
        j = i + 1
        if j >= n:
            return None
        if src[j] == "\\":
            j += 2
            while j < n and src[j] != "'" and src[j] != "\n":
                j += 1
        else:
            if src[j] in "'\n":
                return None
            j += 1
        if j < n and src[j] == "'":
            return j + 1
        return None

    def skip_balanced_string(i: int) -> int:
        # i points at '"'; return index after the closing quote (or n).
        j = i + 1
        while j < n:
            if src[j] == "\\":
                j += 2
                continue
            if src[j] == '"':
                return j + 1
            j += 1
        return n

    def skip_block_comment(i: int) -> int:
        # i points at "/-"; return index after the matching "-/" (nesting aware).
        depth = 1
        j = i + 2
        while j < n and depth > 0:
            if src[j:j+2] == "/-":
                depth += 1
                j += 2
            elif src[j:j+2] == "-/":
                depth -= 1
                j += 2
            else:
                if src[j] == "\n":
                    out.append("\n")
                j += 1
        return j

    def scan_interp_string(i: int) -> int:
        # i points at the opening '"' of an interpolated string. Contents are
        # kept verbatim; {...} interpolations are scanned as code.
        start = i
        j = i + 1
        while j < n:
            c = src[j]
            if c == "\\":
                j += 2
                continue
            if c == '"':
                j += 1
                break
            if c == "{" and j + 1 < n and src[j + 1] == "{":
                j += 2
                continue
            if c == "{":
                k = j + 1
                brace = 1
                while k < n and brace > 0:
                    if src[k] == "{":
                        brace += 1
                        k += 1
                    elif src[k] == "}":
                        brace -= 1
                        k += 1
                    elif src[k] == '"':
                        k = skip_balanced_string(k)
                    elif src[k] == "'" and not (k > 0 and is_ident_char(src[k - 1])):
                        e = skip_char_lit(k)
                        k = e if e is not None else k + 1
                    elif src[k] == "«":
                        e = src.find("»", k + 1)
                        k = n if e < 0 else e + 1
                    elif src[k:k+2] == "--":
                        while k < n and src[k] != "\n":
                            k += 1
                    elif src[k:k+2] == "/-":
                        depth = 1
                        k += 2
                        while k < n and depth > 0:
                            if src[k:k+2] == "/-":
                                depth += 1
                                k += 2
                            elif src[k:k+2] == "-/":
                                depth -= 1
                                k += 2
                            else:
                                k += 1
                    else:
                        k += 1
                j = k
                continue
            j += 1
        out.append(src[start:min(j, n)])
        return min(j, n)

    i = 0
    while i < n:
        c = src[i]
        preceded_by_ident = i > 0 and is_ident_char(src[i - 1])
        if src[i:i+2] == "--":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src[i:i+2] == "/-":
            i = skip_block_comment(i)
            continue
        # Raw string literal: r#"..."# (one or more hashes; bare r"..." is an
        # identifier applied to a normal string with backslash escapes).
        if c == "r" and not preceded_by_ident:
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j > i + 1 and j < n and src[j] == '"':
                end_marker = '"' + "#" * (j - (i + 1))
                k = src.find(end_marker, j + 1)
                k = n if k < 0 else k + len(end_marker)
                out.append(src[i:k])
                i = k
                continue
        # Interpolated string literal: s!"...", m!"...", f!"...".
        if c in "smf" and not preceded_by_ident and src[i:i+2] == c + "!":
            if i + 2 < n and src[i + 2] == '"':
                out.append(src[i:i+2])
                i = scan_interp_string(i + 2)
                continue
        if c == '"':
            k = skip_balanced_string(i)
            out.append(src[i:k])
            i = k
            continue
        if c == "'" and not preceded_by_ident:
            k = skip_char_lit(i)
            if k is not None:
                out.append(src[i:k])
                i = k
                continue
        if c == "«":
            k = src.find("»", i + 1)
            k = n if k < 0 else k + 1
            out.append(src[i:k])
            i = k
            continue
        out.append(c)
        i += 1
    return "".join(out)

pat = re.compile(r"\b(sorry|admit|axiom)\b")
for p in files:
    code = strip_comments(p.read_text(encoding="utf-8"))
    for lineno, line in enumerate(code.splitlines(), 1):
        m = pat.search(line)
        if m:
            bad.append(f"{p}:{lineno}: forbidden '{m.group(1)}' in `{line.strip()}`")

if bad:
    print("ERROR: forbidden proof escape hatches detected:", file=sys.stderr)
    for b in bad:
        print("  " + b, file=sys.stderr)
    sys.exit(1)
print(f"AUDIT exit 0 (not a verdict): 0 sorry, 0 admit, 0 custom axiom across {len(files)} Lean modules.")
PY

echo "==> [quicklean] Verifying 28 Stock MLX 0.33.0 SHA-256 pins against $MLX_ROOT"
python3 verify_mlx_pin.py --mlx-root "$MLX_ROOT"
(cd "$MLX_ROOT" && shasum -a 256 -c "$DIR/ast/stock.sha256")

echo "==> [quicklean] LEAN 4 CHECKS exit 0 (not a verdict)"
