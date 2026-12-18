#!/usr/bin/env python3
"""Unit tests for verify_mlx_pin.py parse_pins (Issue #358).

parse_pins must parse every MlxFileDigest entry of the modeled file list
structurally and fail closed on malformed entries, duplicate paths, or a
count mismatch with pin_266a9bd01_file_count, instead of silently dropping
entries the regex does not match.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

QUICKSILVER_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(QUICKSILVER_DIR))
import verify_mlx_pin as vmp  # noqa: E402

REAL_LEAN = QUICKSILVER_DIR / "QuicksilverProofs" / "MlxVersion.lean"
HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64


def _entry(rel_path: str, sha: str, *, comma: bool = False, reorder: bool = False) -> str:
    sep = ", " if comma else "\n      "
    rel = f'relPath := "{rel_path}"'
    sha_field = f'sha256 := "{sha}"'
    body = f"{sha_field}{sep}{rel}" if reorder else f"{rel}{sep}{sha_field}"
    return "{ " + body + " }"


def _lean_source(entries: str, count: int | None = None) -> str:
    if count is None:
        count = entries.count("relPath")
    return (
        "namespace QuicksilverProofs\n\n"
        "def mlx_v0_33_0_modeled_files : List MlxFileDigest :=\n"
        f"  [ {entries}\n  ]\n\n"
        "theorem pin_266a9bd01_file_count :\n"
        f"    Mlx_v0_33_0_266a9bd01.files.length = {count} := by\n"
        "  decide\n\n"
        "end QuicksilverProofs\n"
    )


class ParsePinsTests(unittest.TestCase):
    def _parse(self, text: str) -> list[tuple[str, str]]:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "MlxVersion.lean"
            path.write_text(text, encoding="utf-8")
            return vmp.parse_pins(path)

    def _assert_rejected(self, text: str, needle: str | None = None) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "MlxVersion.lean"
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                vmp.parse_pins(path)
            if needle is not None:
                self.assertIn(needle, str(ctx.exception))

    def test_repo_modeled_files_parse_to_28_unique_entries(self) -> None:
        pins = vmp.parse_pins(REAL_LEAN)
        self.assertEqual(len(pins), 28)
        paths = [rel for rel, _ in pins]
        self.assertEqual(len(set(paths)), 28)
        for rel, sha in pins:
            self.assertRegex(sha, r"^[0-9a-f]{64}$", rel)
        self.assertIn(
            ("mlx/array.cpp", "1b00e14138d085ae990c2db3f97a8bf28315ea46218d7ee7f9bcade22977a643"),
            pins,
        )

    def test_reordered_fields_are_parsed(self) -> None:
        entries = _entry("mlx/ok.cpp", HEX_A) + ",\n  " + _entry("mlx/swap.cpp", HEX_B, reorder=True)
        self.assertEqual(
            self._parse(_lean_source(entries, count=2)),
            [("mlx/ok.cpp", HEX_A), ("mlx/swap.cpp", HEX_B)],
        )

    def test_comma_separated_fields_are_parsed(self) -> None:
        entries = _entry("mlx/ok.cpp", HEX_A, comma=True) + ",\n  " + _entry("mlx/comma.cpp", HEX_B, comma=True)
        self.assertEqual(
            self._parse(_lean_source(entries, count=2)),
            [("mlx/ok.cpp", HEX_A), ("mlx/comma.cpp", HEX_B)],
        )

    def test_single_line_whitespace_separated_fields_are_parsed(self) -> None:
        entries = _entry("mlx/ok.cpp", HEX_A) + ", " + _entry("mlx/oneline.cpp", HEX_B)
        self.assertEqual(
            self._parse(_lean_source(entries, count=2)),
            [("mlx/ok.cpp", HEX_A), ("mlx/oneline.cpp", HEX_B)],
        )

    def test_uppercase_hex_digest_is_rejected(self) -> None:
        bad = _entry("mlx/bad.cpp", HEX_B.upper())
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2), "sha256")

    def test_short_digest_is_rejected(self) -> None:
        bad = _entry("mlx/bad.cpp", HEX_B[:63])
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2), "sha256")

    def test_overlong_digest_is_rejected(self) -> None:
        bad = _entry("mlx/bad.cpp", HEX_B + "d")
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2), "sha256")

    def test_non_hex_digest_is_rejected(self) -> None:
        bad = _entry("mlx/bad.cpp", "g" * 64)
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2), "sha256")

    def test_duplicate_rel_path_is_rejected(self) -> None:
        entries = _entry("mlx/dup.cpp", HEX_A) + ", " + _entry("mlx/dup.cpp", HEX_B)
        self._assert_rejected(_lean_source(entries, count=2), "Duplicate relPath")

    def test_duplicate_field_is_rejected(self) -> None:
        bad = '{ relPath := "mlx/bad.cpp", sha256 := "' + HEX_B + '", sha256 := "' + HEX_C + '" }'
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2), "Duplicate field")

    def test_unknown_field_is_rejected(self) -> None:
        bad = '{ relPath := "mlx/bad.cpp", sha256 := "' + HEX_B + '", mode := "x" }'
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2), "Unknown field")

    def test_missing_sha256_field_is_rejected(self) -> None:
        bad = '{ relPath := "mlx/bad.cpp" }'
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2))

    def test_missing_rel_path_field_is_rejected(self) -> None:
        bad = '{ sha256 := "' + HEX_B + '" }'
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2))

    def test_empty_rel_path_is_rejected(self) -> None:
        bad = _entry("", HEX_B)
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2))

    def test_unquoted_value_is_rejected(self) -> None:
        bad = '{ relPath := mlx/bad.cpp, sha256 := "' + HEX_B + '" }'
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2))

    def test_missing_separator_between_fields_is_rejected(self) -> None:
        bad = '{ relPath := "mlx/bad.cpp"sha256 := "' + HEX_B + '" }'
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A) + ", " + bad, count=2))

    def test_unparsed_token_in_list_is_rejected(self) -> None:
        entries = _entry("mlx/ok.cpp", HEX_A) + ", garbage"
        self._assert_rejected(_lean_source(entries, count=1))

    def test_unterminated_struct_is_rejected(self) -> None:
        entries = _entry("mlx/ok.cpp", HEX_A) + ', { relPath := "mlx/bad.cpp"'
        self._assert_rejected(_lean_source(entries, count=1))

    def test_unterminated_list_is_rejected(self) -> None:
        text = (
            "namespace QuicksilverProofs\n"
            "def mlx_v0_33_0_modeled_files : List MlxFileDigest :=\n"
            f"  [ {_entry('mlx/ok.cpp', HEX_A)}\n\n"
            "theorem pin_266a9bd01_file_count :\n"
            "    Mlx_v0_33_0_266a9bd01.files.length = 1 := by\n"
            "  decide\n"
            "end QuicksilverProofs\n"
        )
        self._assert_rejected(text)

    def test_empty_list_is_rejected(self) -> None:
        self._assert_rejected(_lean_source("", count=0))

    def test_missing_modeled_files_def_is_rejected(self) -> None:
        text = (
            "namespace QuicksilverProofs\n"
            "theorem pin_266a9bd01_file_count :\n"
            "    Mlx_v0_33_0_266a9bd01.files.length = 0 := by\n"
            "  decide\n"
            "end QuicksilverProofs\n"
        )
        self._assert_rejected(text)

    def test_entry_count_mismatch_with_theorem_is_rejected(self) -> None:
        self._assert_rejected(_lean_source(_entry("mlx/ok.cpp", HEX_A), count=2), "expected 2")

    def test_missing_file_count_theorem_is_rejected(self) -> None:
        text = (
            "namespace QuicksilverProofs\n"
            "def mlx_v0_33_0_modeled_files : List MlxFileDigest :=\n"
            f"  [ {_entry('mlx/ok.cpp', HEX_A)}\n  ]\n"
            "end QuicksilverProofs\n"
        )
        self._assert_rejected(text, "pin_266a9bd01_file_count")


if __name__ == "__main__":
    unittest.main()
