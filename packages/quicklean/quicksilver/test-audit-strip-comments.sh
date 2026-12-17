#!/usr/bin/env bash
# Regression tests for the embedded Lean audit in verify.sh: strip_comments must
# not be fooled by Lean string literals, char literals, interpolated strings, raw
# strings, or guillemet identifiers containing comment delimiters.
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# Extract the embedded `python3 - << 'PY' ... PY` audit from verify.sh.
awk '/^python3 - << .PY./ { f = 1; next } /^PY$/ { f = 0 } f' "$DIR/verify.sh" > "$tmp/audit.py"
if [ ! -s "$tmp/audit.py" ]; then
    echo "FAIL: could not extract embedded audit from verify.sh" >&2
    exit 1
fi

run_audit() {
    local name="$1"
    shift
    local dir="$tmp/$name"
    mkdir -p "$dir/QuicksilverProofs"
    printf 'def root : Nat := 1\n' > "$dir/QuicksilverProofs.lean"
    printf '%s' "$1" > "$dir/QuicksilverProofs/Evil.lean"
    local rc=0
    (cd "$dir" && python3 -I "$tmp/audit.py") >"$dir/out" 2>"$dir/err" || rc=$?
    RUN_RC=$rc
    RUN_OUT="$(cat "$dir/out")"
    RUN_ERR="$(cat "$dir/err")"
}

expect_detect() {
    local name="$1" needle="$2" src="$3"
    run_audit "$name" "$src"
    if [ "$RUN_RC" -ne 1 ] || ! grep -q "forbidden '$needle'" "$tmp/$name/err"; then
        echo "FAIL ($name): expected exit 1 reporting forbidden '$needle', got rc=$RUN_RC" >&2
        echo "stdout: $RUN_OUT" >&2
        echo "stderr: $RUN_ERR" >&2
        exit 1
    fi
    echo "OK $name"
}

expect_clean() {
    local name="$1" src="$2"
    run_audit "$name" "$src"
    if [ "$RUN_RC" -ne 0 ]; then
        echo "FAIL ($name): expected exit 0, got rc=$RUN_RC" >&2
        echo "stdout: $RUN_OUT" >&2
        echo "stderr: $RUN_ERR" >&2
        exit 1
    fi
    echo "OK $name"
}

# String literal containing "/-" must not open a block comment and hide sorry.
expect_detect string_open_comment "sorry" \
'def sepOpen : String := "/-"
theorem leak : False := sorry
def sepClose : String := "-/"
'

# String literal containing "--" must not start a line comment that hides sorry.
expect_detect string_line_comment "sorry" \
'def s : String := "--" ++ toString (sorry)
'

# Escaped quote inside a string must not end the string early; the later "/-"
# stays inside the string and must not open a block comment.
expect_detect string_escaped_quote "sorry" \
'def s : String := "quote \" /- still string"
theorem leak : False := sorry
def e : String := "-/"
'

# A string ending in an escaped backslash closes there; a naive parser that
# treats \" as an escape would keep the string open and swallow the next
# "/-" (opening a phantom block comment that hides sorry).
expect_detect string_escaped_backslash "sorry" \
'def esc : String := "ends with backslash \\"
def openC : String := "/-"
theorem leak : False := sorry
def closeC : String := "-/"
'

# Char literal containing a double quote must not open a string literal.
expect_detect char_literal_quote "sorry" \
"def q : Char := '\"'
def a : String := \"x\"
def openC : String := \"/-\"
theorem leak : False := sorry
def closeC : String := \"-/\"
"

# Char literal containing a slash must not disturb the following sorry.
expect_detect char_literal_slash "sorry" \
"def c : Char := '/'
theorem leak : False := sorry
"

# Interpolated string containing "/-" must not open a block comment.
expect_detect interpolated_string "sorry" \
'def msg : String := s!"value {1 + 2} /- not a comment"
theorem leak : False := sorry
def e : String := "-/"
'

# Interpolated string with a nested string containing "}" in the interpolation,
# followed by "/-" in the tail of the interpolated string.
expect_detect interpolated_nested_string "sorry" \
'def m : String := s!"{if true then "}" else ""} /-"
theorem leak : False := sorry
def e : String := "-/"
'

# Interpolated string whose interpolation contains a nested string with "/-":
# a parser that ignores interpolation closes the outer string at the nested
# opening quote and lets "/-" open a block comment that hides sorry.
expect_detect interpolated_nested_comment "sorry" \
'def m : String := s!"{if true then "/-" else ""}"
theorem leak : False := sorry
def e : String := "-/"
'

# Raw string literal with hash delimiters containing quotes and "/-".
# The odd quote before "/-" closes a parser that mis-reads the raw string.
expect_detect raw_string "sorry" \
'def raw : String := r#" " /- "#
theorem leak : False := sorry
def e : String := "-/"
'

# r"..." with zero hashes is NOT a Lean raw string: it is identifier r applied
# to a normal string with \" escapes, so the escaped quote ends nothing and
# /- stays inside the string.
expect_detect r_ident_plain_string "sorry" \
'def x := r"\" /-"
theorem leak : False := sorry
def e := "-/"
'

# Guillemet identifier containing "/-" must not open a block comment.
expect_detect guillemet_identifier "sorry" \
'def «sep /- id» : Nat := 1
theorem leak : False := sorry
'

# Plain code sorry is still detected.
expect_detect plain_sorry "sorry" \
'theorem leak : False := sorry
'

# Real comments are still stripped (sorry/admit/axiom inside comments allowed).
expect_clean comments_only \
'-- sorry admit axiom
/- outer /- inner sorry -/ still comment -
admit axiom -/
theorem ok : True := trivial
'

# Real doc comments are still stripped.
expect_clean doc_comment \
'/-- doc comment mentioning sorry and axiom and admit -/
theorem ok : True := trivial
'

# The real QuicksilverProofs tree must still audit clean.
rc=0
(cd "$DIR" && python3 -I "$tmp/audit.py") >"$tmp/tree.out" 2>"$tmp/tree.err" || rc=$?
if [ "$rc" -ne 0 ]; then
    echo "FAIL (real_tree): repository Lean sources failed audit (rc=$rc)" >&2
    cat "$tmp/tree.out" "$tmp/tree.err" >&2
    exit 1
fi
echo "OK real_tree"

echo "ALL AUDIT STRIP_COMMENTS TESTS PASSED"
