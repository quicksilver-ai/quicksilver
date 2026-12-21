#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Golden parity and 100% template branch-coverage verifier for `packages/quicktok`.

Fail-closed guarantees (D4/D5/D6/D8/D10):
- Never skips on missing Python packages, missing/incompatible `libquicktok`, or missing HF files.
- Sweeps all 1,112,064 Unicode scalar values (0x0000..=0xD7FF, 0xE000..=0x10FFFF) unfiltered by
  Python's `unicodedata` across all pinned Apache-2.0 models (0 diffs).
- Verifies all 4 `(add_special_tokens, encode_special_tokens)` pairs and proves raw prompt text
  cannot inject special token IDs when `encode_special_tokens=True` (D5/D6).
- Verifies step-by-step `DecodeStream` parity (`skip_special_tokens=True/False`) across SentencePiece
  (`Metaspace`/`Strip`/`ByteFallback`/`Fuse`) and `ByteLevel` decoders.
- Calls `libquicktok`'s `qt_normalize_chat_request` via ctypes (D10 single-owner normalizer) and
  proves byte-exact parity against HuggingFace `transformers` `AutoTokenizer.apply_chat_template`
  plus end-to-end `tokenize=True` double-BOS parity across all allowlisted Apache-2.0 templates.
- Enforces 100% reachable branch coverage via `coverage.py`, proving every unreached branch is
  either a Jinja2 compiler guard or a request-layer refusal verified against `qt_normalize_chat_request`.
- Optionally exports a manifest (`--export-zig-dir`) for Zig-side replay via `quicktok-golden-test`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone

import coverage
import huggingface_hub
import jinja2
import tokenizers
import transformers
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

EXPECTED_TOKENIZERS_VER = "0.22.1"
EXPECTED_MINIJINJA_VER = "2.24.0"
EXPECTED_REGEX_BACKEND = "onig"
EXPECTED_ABI_REV = 3
EXPECTED_JINJA2_VER = "3.1.6"
EXPECTED_MARKUPSAFE_VER = "3.0.4"
EXPECTED_TRANSFORMERS_VER = "4.57.3"
EXPECTED_COVERAGE_VER = "7.6.12"
EXPECTED_HF_HUB_VER = "0.36.2"

QT_OK = 0
QT_ERR_INVALID_ARG = 1
QT_ERR_NOT_FOUND = 6
QT_ERR_TEMPLATE_ERROR = 10
QT_ERR_UNSUPPORTED_FEATURE = 11
QT_ERR_UNSUPPORTED_CONTENT_PART = 12

# Pinned Apache-2.0 HuggingFace repositories and commit SHAs (D4/D8).
MODELS = [
    {
        "name": "qwen3-0.6b",
        "repo_id": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "files": ["tokenizer.json", "tokenizer_config.json"],
        "template_file": None,
        "sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        "injection_token": "<|im_end|>",
        "injection_token_id": 151645,
        "expected_error_cases": frozenset({"tool_call_with_content_and_args_dict"}),
        # Exact (compiled_line_no, stripped_compiled_line, sorted_missing_target_lines) under pinned
        # Jinja2==3.1.6 and coverage==7.6.12. Both unexpected unreached arcs AND stale excuses fail closed:
        # - Jinja2 compiler Namespace guards (`isinstance(..., Namespace)`)
        # - `tool_call.arguments is string` (D10 normalizer always parses JSON string arguments to objects)
        "expected_missing_branches": frozenset({
            (78, "if not isinstance(l_0_ns, Namespace):", (79,)),
            (81, "if not isinstance(l_0_ns, Namespace):", (82,)),
            (145, "if t_5(environment.getattr(l_2_tool_call, 'arguments')):", (146,)),
        }),
        # Exact (compiled_line_no, stripped_compiled_line) from `analysis.missing` (unexecuted statements):
        # - Jinja2 compiler filter/test KeyError guards (lines 18..45)
        # - Jinja2 compiler Namespace guards (lines 79, 82)
        # - D10-unreachable string-arguments body (lines 146, 147)
        "expected_missing_lines": frozenset({
            (18, "except KeyError:"),
            (19, "@internalcode"),
            (20, "def t_1(*unused):"),
            (21, 'raise TemplateRuntimeError("No filter named \'length\' found.")'),
            (24, "except KeyError:"),
            (25, "@internalcode"),
            (26, "def t_2(*unused):"),
            (27, 'raise TemplateRuntimeError("No filter named \'tojson\' found.")'),
            (30, "except KeyError:"),
            (31, "@internalcode"),
            (32, "def t_3(*unused):"),
            (33, 'raise TemplateRuntimeError("No test named \'defined\' found.")'),
            (36, "except KeyError:"),
            (37, "@internalcode"),
            (38, "def t_4(*unused):"),
            (39, 'raise TemplateRuntimeError("No test named \'false\' found.")'),
            (42, "except KeyError:"),
            (43, "@internalcode"),
            (44, "def t_5(*unused):"),
            (45, 'raise TemplateRuntimeError("No test named \'string\' found.")'),
            (79, 'raise TemplateRuntimeError("cannot assign attribute on non-namespace object")'),
            (82, 'raise TemplateRuntimeError("cannot assign attribute on non-namespace object")'),
            (146, "pass"),
            (147, "yield str(environment.getattr(l_2_tool_call, 'arguments'))"),
        }),
    },
    {
        "name": "qwen3.5-0.8b",
        "repo_id": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "files": ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"],
        "template_file": "chat_template.jinja",
        "sha256": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
        "injection_token": "<|im_end|>",
        "injection_token_id": 248046,
        "expected_error_cases": frozenset({"mid_system", "no_user_query", "developer_role"}),
        # Exact (compiled_line_no, stripped_compiled_line, sorted_missing_target_lines) under D10:
        # - Jinja2 compiler macro-arg & Namespace guards
        # - Multimodal list content (`render_content` list/image/video/text-item loop): D10 flattens
        #   text-part arrays to string and refuses non-text parts (QT_ERR_UNSUPPORTED_CONTENT_PART)
        # - Non-string/non-null/non-list content & empty messages: refused by D10 (QT_ERR_INVALID_ARG)
        "expected_missing_branches": frozenset({
            (111, "if l_1_content is missing:", (112,)),
            (113, "if l_1_do_vision_count is missing:", (114,)),
            (123, "elif (t_8(l_1_content) and (not t_9(l_1_content))):", (124,)),
            (125, "for l_2_item in l_1_content:", (126, 179)),
            (129, "if ((('image' in l_2_item) or ('image_url' in l_2_item)) or (environment.getattr(l_2_item, 'type') == 'image')):", (130, 149)),
            (131, "if l_1_is_system_content:", (132, 136)),
            (136, "if l_1_do_vision_count:", (137, 141)),
            (138, "if not isinstance(l_0_image_count, Namespace):", (139, 140)),
            (141, "if (undefined(name='add_vision_id') if l_2_add_vision_id is missing else l_2_add_vision_id):", (142, 146)),
            (149, "elif (('video' in l_2_item) or (environment.getattr(l_2_item, 'type') == 'video')):", (150, 169)),
            (151, "if l_1_is_system_content:", (152, 156)),
            (156, "if l_1_do_vision_count:", (157, 161)),
            (158, "if not isinstance(l_0_video_count, Namespace):", (159, 160)),
            (161, "if (undefined(name='add_vision_id') if l_2_add_vision_id is missing else l_2_add_vision_id):", (162, 166)),
            (169, "elif ('text' in l_2_item):", (170, 175)),
            (180, "elif (t_10(l_1_content) or t_14(l_1_content)):", (186,)),
            (193, "if (not (undefined(name='messages') if l_0_messages is missing else l_0_messages)):", (194,)),
            (240, "if not isinstance(l_0_ns, Namespace):", (241,)),
            (243, "if not isinstance(l_0_ns, Namespace):", (244,)),
        }),
        # Exact (compiled_line_no, stripped_compiled_line) from `analysis.missing`:
        # - Jinja2 compiler filter/test KeyError guards (lines 20..101)
        # - Jinja2 compiler macro-arg & Namespace guards (lines 112, 114, 139, 159, 241, 244)
        # - D10-unreachable multimodal list body (lines 124..179), invalid content else (186..187),
        #   and empty messages raise_exception (194..195)
        "expected_missing_lines": frozenset({
            (20, "except KeyError:"),
            (21, "@internalcode"),
            (22, "def t_1(*unused):"),
            (23, 'raise TemplateRuntimeError("No filter named \'items\' found.")'),
            (26, "except KeyError:"),
            (27, "@internalcode"),
            (28, "def t_2(*unused):"),
            (29, 'raise TemplateRuntimeError("No filter named \'length\' found.")'),
            (32, "except KeyError:"),
            (33, "@internalcode"),
            (34, "def t_3(*unused):"),
            (35, 'raise TemplateRuntimeError("No filter named \'safe\' found.")'),
            (38, "except KeyError:"),
            (39, "@internalcode"),
            (40, "def t_4(*unused):"),
            (41, 'raise TemplateRuntimeError("No filter named \'string\' found.")'),
            (44, "except KeyError:"),
            (45, "@internalcode"),
            (46, "def t_5(*unused):"),
            (47, 'raise TemplateRuntimeError("No filter named \'tojson\' found.")'),
            (50, "except KeyError:"),
            (51, "@internalcode"),
            (52, "def t_6(*unused):"),
            (53, 'raise TemplateRuntimeError("No filter named \'trim\' found.")'),
            (56, "except KeyError:"),
            (57, "@internalcode"),
            (58, "def t_7(*unused):"),
            (59, 'raise TemplateRuntimeError("No test named \'defined\' found.")'),
            (62, "except KeyError:"),
            (63, "@internalcode"),
            (64, "def t_8(*unused):"),
            (65, 'raise TemplateRuntimeError("No test named \'iterable\' found.")'),
            (68, "except KeyError:"),
            (69, "@internalcode"),
            (70, "def t_9(*unused):"),
            (71, 'raise TemplateRuntimeError("No test named \'mapping\' found.")'),
            (74, "except KeyError:"),
            (75, "@internalcode"),
            (76, "def t_10(*unused):"),
            (77, 'raise TemplateRuntimeError("No test named \'none\' found.")'),
            (80, "except KeyError:"),
            (81, "@internalcode"),
            (82, "def t_11(*unused):"),
            (83, 'raise TemplateRuntimeError("No test named \'sequence\' found.")'),
            (86, "except KeyError:"),
            (87, "@internalcode"),
            (88, "def t_12(*unused):"),
            (89, 'raise TemplateRuntimeError("No test named \'string\' found.")'),
            (92, "except KeyError:"),
            (93, "@internalcode"),
            (94, "def t_13(*unused):"),
            (95, 'raise TemplateRuntimeError("No test named \'true\' found.")'),
            (98, "except KeyError:"),
            (99, "@internalcode"),
            (100, "def t_14(*unused):"),
            (101, 'raise TemplateRuntimeError("No test named \'undefined\' found.")'),
            (112, 'l_1_content = undefined("parameter \'content\' was not provided", name=\'content\')'),
            (114, 'l_1_do_vision_count = undefined("parameter \'do_vision_count\' was not provided", name=\'do_vision_count\')'),
            (124, "pass"),
            (125, "for l_2_item in l_1_content:"),
            (126, "l_2_add_vision_id = resolve('add_vision_id')"),
            (127, "_loop_vars = {}"),
            (128, "pass"),
            (129, "if ((('image' in l_2_item) or ('image_url' in l_2_item)) or (environment.getattr(l_2_item, 'type') == 'image')):"),
            (130, "pass"),
            (131, "if l_1_is_system_content:"),
            (132, "pass"),
            (133, "t_15.append("),
            (136, "if l_1_do_vision_count:"),
            (137, "pass"),
            (138, "if not isinstance(l_0_image_count, Namespace):"),
            (139, 'raise TemplateRuntimeError("cannot assign attribute on non-namespace object")'),
            (140, "l_0_image_count['value'] = (environment.getattr((undefined(name='image_count') if l_0_image_count is missing else l_0_image_count), 'value') + 1)"),
            (141, "if (undefined(name='add_vision_id') if l_2_add_vision_id is missing else l_2_add_vision_id):"),
            (142, "pass"),
            (146, "t_15.append("),
            (149, "elif (('video' in l_2_item) or (environment.getattr(l_2_item, 'type') == 'video')):"),
            (150, "pass"),
            (151, "if l_1_is_system_content:"),
            (152, "pass"),
            (153, "t_15.append("),
            (156, "if l_1_do_vision_count:"),
            (157, "pass"),
            (158, "if not isinstance(l_0_video_count, Namespace):"),
            (159, 'raise TemplateRuntimeError("cannot assign attribute on non-namespace object")'),
            (160, "l_0_video_count['value'] = (environment.getattr((undefined(name='video_count') if l_0_video_count is missing else l_0_video_count), 'value') + 1)"),
            (161, "if (undefined(name='add_vision_id') if l_2_add_vision_id is missing else l_2_add_vision_id):"),
            (162, "pass"),
            (163, "t_15.append("),
            (166, "t_15.append("),
            (169, "elif ('text' in l_2_item):"),
            (170, "pass"),
            (171, "t_15.append("),
            (175, "pass"),
            (176, "t_15.append("),
            (179, "l_2_item = l_2_add_vision_id = missing"),
            (186, "pass"),
            (187, "t_15.append("),
            (194, "pass"),
            (195, "yield str(environment.call(context, (undefined(name='raise_exception') if l_0_raise_exception is missing else l_0_raise_exception), 'No messages provided.'))"),
            (241, 'raise TemplateRuntimeError("cannot assign attribute on non-namespace object")'),
            (244, 'raise TemplateRuntimeError("cannot assign attribute on non-namespace object")'),
        }),
    },
    {
        "name": "smollm2-135m",
        "repo_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "files": ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
        "template_file": None,
        "sha256": "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788",
        "injection_token": "<|im_end|>",
        "injection_token_id": 2,
        "expected_error_cases": frozenset({"tool_call_null_content_and_reasoning"}),
        "expected_missing_branches": frozenset(),
        "expected_missing_lines": frozenset(),
    },
    {
        "name": "tinyllama-1.1b",
        "repo_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "revision": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        "files": ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
        "template_file": None,
        "sha256": "66291cf0045c2425a3a667cf3cbb7af2b11f09e025c02f97245323ab79119362",
        "injection_token": "</s>",
        "injection_token_id": 2,
        "expected_error_cases": frozenset({"tool_call_null_content_and_reasoning"}),
        "expected_missing_branches": frozenset(),
        "expected_missing_lines": frozenset(),
    },
]

SPECIAL_TOKEN_KEYS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
)

FIXED_NOW_UNIX = 1700000000  # 2023-11-14T22:13:20Z


class QtInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("tokenizers_version", ctypes.c_char_p),
        ("regex_backend", ctypes.c_char_p),
        ("minijinja_version", ctypes.c_char_p),
    ]


class QtLib:
    def __init__(self, path: str):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"libquicktok not found at {path}")
        self.lib = ctypes.CDLL(path)
        self.lib.qt_abi_version.restype = ctypes.c_uint32
        self.lib.qt_info.argtypes = [ctypes.POINTER(QtInfo)]
        self.lib.qt_info.restype = ctypes.c_uint32
        self.lib.qt_last_error.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        self.lib.qt_last_error.restype = ctypes.c_size_t
        self.lib.qt_tok_open_json.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)
        ]
        self.lib.qt_tok_open_json.restype = ctypes.c_uint32
        self.lib.qt_tok_free.argtypes = [ctypes.c_void_p]
        self.lib.qt_tok_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_bool, ctypes.c_bool,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)), ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.qt_tok_encode.restype = ctypes.c_uint32
        self.lib.qt_u32_free.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
        self.lib.qt_bytes_free.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
        self.lib.qt_decode_stream_new.argtypes = [
            ctypes.c_void_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)
        ]
        self.lib.qt_decode_stream_new.restype = ctypes.c_uint32
        self.lib.qt_decode_stream_step.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.qt_decode_stream_step.restype = ctypes.c_uint32
        self.lib.qt_decode_stream_free.argtypes = [ctypes.c_void_p]
        self.lib.qt_normalize_chat_request.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.qt_normalize_chat_request.restype = ctypes.c_uint32
        self.lib.qt_tpl_allowlist_count.argtypes = []
        self.lib.qt_tpl_allowlist_count.restype = ctypes.c_size_t
        self.lib.qt_tpl_allowlist_sha256.argtypes = [ctypes.c_size_t, ctypes.c_char_p]
        self.lib.qt_tpl_allowlist_sha256.restype = ctypes.c_uint32
        self.lib.qt_tpl_is_allowlisted.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
        self.lib.qt_tpl_is_allowlisted.restype = ctypes.c_bool
        self.lib.qt_tpl_open.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.qt_tpl_open.restype = ctypes.c_uint32
        self.lib.qt_tpl_render.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_int64, ctypes.c_bool,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.qt_tpl_render.restype = ctypes.c_uint32
        self.lib.qt_tpl_free.argtypes = [ctypes.c_void_p]

        abi = self.lib.qt_abi_version()
        if abi != EXPECTED_ABI_REV:
            raise RuntimeError(f"ABI mismatch: got {abi}, expected {EXPECTED_ABI_REV}")
        info = QtInfo(struct_size=ctypes.sizeof(QtInfo))
        rc = self.lib.qt_info(ctypes.byref(info))
        if rc != QT_OK:
            raise RuntimeError(f"qt_info failed rc={rc}: {self.last_error()}")
        if info.abi_version != EXPECTED_ABI_REV:
            raise RuntimeError(f"qt_info abi_version mismatch: {info.abi_version}")
        if info.tokenizers_version.decode() != EXPECTED_TOKENIZERS_VER:
            raise RuntimeError(f"tokenizers_version mismatch: {info.tokenizers_version!r}")
        if info.minijinja_version.decode() != EXPECTED_MINIJINJA_VER:
            raise RuntimeError(f"minijinja_version mismatch: {info.minijinja_version!r}")
        if info.regex_backend.decode() != EXPECTED_REGEX_BACKEND:
            raise RuntimeError(f"regex_backend mismatch: {info.regex_backend!r}")

    def last_error(self) -> str:
        n = self.lib.qt_last_error(None, 0)
        if n == 0:
            return ""
        buf = ctypes.create_string_buffer(n + 1)
        self.lib.qt_last_error(buf, n + 1)
        return buf.value.decode("utf-8", errors="replace")

    def open_tokenizer(self, raw_bytes: bytes):
        h = ctypes.c_void_p()
        rc = self.lib.qt_tok_open_json(raw_bytes, len(raw_bytes), ctypes.byref(h))
        if rc != QT_OK:
            raise RuntimeError(f"qt_tok_open_json rc={rc}: {self.last_error()}")
        return h

    def encode(self, h, text: str, add_special: bool, encode_special: bool) -> list[int]:
        raw = text.encode("utf-8")
        out_p = ctypes.POINTER(ctypes.c_uint32)()
        out_n = ctypes.c_size_t(0)
        rc = self.lib.qt_tok_encode(
            h, raw, len(raw), add_special, encode_special, ctypes.byref(out_p), ctypes.byref(out_n)
        )
        if rc != QT_OK:
            raise RuntimeError(f"qt_tok_encode rc={rc}: {self.last_error()}")
        try:
            return [out_p[i] for i in range(out_n.value)] if out_n.value else []
        finally:
            self.lib.qt_u32_free(out_p, out_n.value)

    def decode_stream_steps(self, h, ids: list[int], skip_special: bool) -> list[str]:
        sh = ctypes.c_void_p()
        rc = self.lib.qt_decode_stream_new(h, skip_special, ctypes.byref(sh))
        if rc != QT_OK:
            raise RuntimeError(f"qt_decode_stream_new rc={rc}: {self.last_error()}")
        try:
            deltas = []
            for tid in ids:
                out_p = ctypes.POINTER(ctypes.c_uint8)()
                out_n = ctypes.c_size_t(0)
                rc = self.lib.qt_decode_stream_step(sh, tid, ctypes.byref(out_p), ctypes.byref(out_n))
                if rc != QT_OK:
                    raise RuntimeError(f"qt_decode_stream_step rc={rc}: {self.last_error()}")
                deltas.append(ctypes.string_at(out_p, out_n.value).decode("utf-8") if out_n.value else "")
            return deltas
        finally:
            self.lib.qt_decode_stream_free(sh)

    def normalize_raw(self, req_obj: dict) -> tuple[int, str]:
        raw = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")
        out_p = ctypes.POINTER(ctypes.c_uint8)()
        out_n = ctypes.c_size_t(0)
        rc = self.lib.qt_normalize_chat_request(raw, len(raw), ctypes.byref(out_p), ctypes.byref(out_n))
        if rc != QT_OK:
            return rc, self.last_error()
        try:
            return QT_OK, ctypes.string_at(out_p, out_n.value).decode("utf-8")
        finally:
            self.lib.qt_bytes_free(out_p, out_n.value)

    def normalize(self, req_obj: dict) -> str:
        rc, out = self.normalize_raw(req_obj)
        if rc != QT_OK:
            raise RuntimeError(f"qt_normalize_chat_request rc={rc}: {out}")
        return out

    def allowlist_shas(self) -> list[str]:
        count = self.lib.qt_tpl_allowlist_count()
        if count == 0:
            raise AssertionError("compiled libquicktok allowlist is empty")
        shas: list[str] = []
        seen: set[str] = set()
        for i in range(count):
            hex_buf = ctypes.create_string_buffer(65)
            rc = self.lib.qt_tpl_allowlist_sha256(i, hex_buf)
            if rc != QT_OK:
                raise RuntimeError(f"qt_tpl_allowlist_sha256({i}) rc={rc}: {self.last_error()}")
            s = hex_buf.raw[:64].decode("ascii")
            if not re.fullmatch(r"[0-9a-f]{64}", s):
                raise AssertionError(f"invalid allowlist sha256 at index {i}: {s!r}")
            if s in seen:
                raise AssertionError(f"duplicate allowlist sha256 at index {i}: {s}")
            seen.add(s)
            shas.append(s)
        oob_buf = ctypes.create_string_buffer(65)
        oob_rc = self.lib.qt_tpl_allowlist_sha256(count, oob_buf)
        if oob_rc != QT_ERR_NOT_FOUND:
            raise AssertionError(f"qt_tpl_allowlist_sha256({count}) expected QT_ERR_NOT_FOUND, got {oob_rc}")
        return shas

    def is_allowlisted(self, tpl_str: str) -> tuple[bool, str]:
        tb = tpl_str.encode("utf-8")
        hex_buf = ctypes.create_string_buffer(65)
        ok = self.lib.qt_tpl_is_allowlisted(tb, len(tb), hex_buf)
        return bool(ok), hex_buf.raw[:64].decode("ascii")

    def open_template(self, tpl_str: str, special_tokens: dict):
        tb = tpl_str.encode("utf-8")
        sb = json.dumps(special_tokens, ensure_ascii=False).encode("utf-8")
        h = ctypes.c_void_p()
        rc = self.lib.qt_tpl_open(tb, len(tb), sb, len(sb), ctypes.byref(h))
        if rc != QT_OK:
            raise RuntimeError(f"qt_tpl_open rc={rc}: {self.last_error()}")
        return h

    def render_template(self, h, norm_json: str, now_unix: int | None = FIXED_NOW_UNIX) -> tuple[int, str]:
        raw = norm_json.encode("utf-8")
        out_p = ctypes.POINTER(ctypes.c_uint8)()
        out_n = ctypes.c_size_t(0)
        rc = self.lib.qt_tpl_render(
            h, raw, len(raw),
            now_unix if now_unix is not None else 0,
            now_unix is not None,
            ctypes.byref(out_p), ctypes.byref(out_n),
        )
        if rc != QT_OK:
            return rc, self.last_error()
        try:
            return QT_OK, ctypes.string_at(out_p, out_n.value).decode("utf-8")
        finally:
            self.lib.qt_bytes_free(out_p, out_n.value)


def verify_python_versions() -> None:
    checks = [
        ("tokenizers", tokenizers.__version__, EXPECTED_TOKENIZERS_VER),
        ("transformers", transformers.__version__, EXPECTED_TRANSFORMERS_VER),
        ("jinja2", jinja2.__version__, EXPECTED_JINJA2_VER),
        ("markupsafe", importlib.metadata.version("MarkupSafe"), EXPECTED_MARKUPSAFE_VER),
        ("coverage", coverage.__version__, EXPECTED_COVERAGE_VER),
        ("huggingface_hub", huggingface_hub.__version__, EXPECTED_HF_HUB_VER),
    ]
    for name, actual, expected in checks:
        if actual != expected:
            raise RuntimeError(f"pinned wheel mismatch for {name}: got {actual}, expected {expected}")


def verify_allowlist_bijection(qt: QtLib) -> None:
    """Prove every SHA-256 in the compiled `libquicktok` allowlist has a golden entry here."""
    found = qt.allowlist_shas()
    rust_set = set(found)
    golden_set = {m["sha256"] for m in MODELS}
    if rust_set != golden_set:
        missing_goldens = sorted(rust_set - golden_set)
        missing_rust = sorted(golden_set - rust_set)
        raise AssertionError(
            f"compiled allowlist <-> MODELS sha256 mismatch: "
            f"unverified_in_allowlist={missing_goldens}, absent_from_allowlist={missing_rust}"
        )
    print(f"[PASS] compiled allowlist <-> golden MODELS bijection ({len(rust_set)}/{len(rust_set)} sha256 entries)")


def verify_d10_request_refusals(qt: QtLib) -> None:
    """Prove every D10-unreachable template branch is refused in the request layer."""
    cases = [
        ("image_url_part", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}]}]}, QT_ERR_UNSUPPORTED_CONTENT_PART),
        ("image_part", {"messages": [{"role": "user", "content": [{"type": "image", "image": "a.png"}]}]}, QT_ERR_UNSUPPORTED_CONTENT_PART),
        ("video_part", {"messages": [{"role": "user", "content": [{"type": "video", "video": "a.mp4"}]}]}, QT_ERR_UNSUPPORTED_CONTENT_PART),
        ("continue_final_message", {"messages": [{"role": "user", "content": "hi"}], "continue_final_message": True}, QT_ERR_UNSUPPORTED_FEATURE),
        ("continue_final_message_kwargs", {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"continue_final_message": True}}, QT_ERR_UNSUPPORTED_FEATURE),
        ("documents", {"messages": [{"role": "user", "content": "hi"}], "documents": [{"title": "d"}]}, QT_ERR_UNSUPPORTED_FEATURE),
        ("empty_messages", {"messages": []}, QT_ERR_INVALID_ARG),
        ("int_content", {"messages": [{"role": "user", "content": 123}]}, QT_ERR_INVALID_ARG),
        ("malformed_tool_args", {"messages": [{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]}]}, QT_ERR_INVALID_ARG),
    ]
    for cname, req, expected_rc in cases:
        rc, diag = qt.normalize_raw(req)
        if rc != expected_rc:
            raise AssertionError(f"D10 refusal {cname}: expected rc={expected_rc}, got rc={rc} ({diag!r})")
    print(f"[PASS] D10 request-layer refusals ({len(cases)}/{len(cases)} exact status codes)")


def fetch_model_dir(m: dict, cache_dir: str | None, offline: bool) -> str:
    paths = {}
    for fname in m["files"]:
        p = huggingface_hub.hf_hub_download(
            repo_id=m["repo_id"],
            filename=fname,
            revision=m["revision"],
            cache_dir=cache_dir,
            local_files_only=offline,
        )
        paths[fname] = p
    return os.path.dirname(paths["tokenizer.json"])


def build_unicode_chunks(chunk_size: int = 2048) -> list[str]:
    """Every single Unicode scalar value (1,112,064 total, unfiltered by unicodedata)."""
    scalars = [chr(cp) for cp in range(0x0000, 0xD800)] + [chr(cp) for cp in range(0xE000, 0x110000)]
    if len(scalars) != 1_112_064:
        raise AssertionError(f"expected 1,112,064 Unicode scalars, got {len(scalars)}")
    return ["".join(scalars[i:i + chunk_size]) for i in range(0, len(scalars), chunk_size)]


def load_special_tokens(model_dir: str) -> dict:
    out = {}
    for fname in ("special_tokens_map.json", "tokenizer_config.json"):
        p = os.path.join(model_dir, fname)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for k in SPECIAL_TOKEN_KEYS:
            if k in data:
                v = data[k]
                if isinstance(v, dict) and isinstance(v.get("content"), str) and v["content"]:
                    out[k] = v["content"]
                elif isinstance(v, str) and v:
                    out[k] = v
                elif isinstance(v, list) and v:
                    out[k] = v
    return out


def build_chat_cases() -> list[tuple[str, dict]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather <city> & 'units'",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string"},
                    },
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "No params",
            },
        },
    ]
    return [
        ("plain_user", {"messages": [{"role": "user", "content": "Hello!"}]}),
        ("no_gen_prompt", {"messages": [{"role": "user", "content": "Hello!"}], "add_generation_prompt": False}),
        ("text_parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]}]}),
        ("system_user", {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]}),
        ("multi_turn", {"messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "U2"},
        ]}),
        ("assistant_reasoning_field", {"messages": [
            {"role": "user", "content": "Solve 2+2"},
            {"role": "assistant", "reasoning_content": "Two plus two is four.", "content": "4"},
            {"role": "user", "content": "Check"},
            {"role": "assistant", "reasoning_content": "Still four.", "content": "Confirmed 4"},
        ], "add_generation_prompt": False}),
        ("assistant_think_inline", {"messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "<think>\nr1\n</think>\n\nb1"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "<think>\nr2\n</think>\n\nb2"},
            {"role": "user", "content": "d"},
        ]}),
        ("assistant_think_last", {"messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "<think>\nstep\n</think>\n\nfinal"},
        ], "add_generation_prompt": False}),
        ("thinking_off", {"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": False}}),
        ("thinking_on", {"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": True}}),
        ("tools_no_system", {"messages": [{"role": "user", "content": "Weather in Hà Nội?"}], "tools": tools}),
        ("tools_with_system", {"messages": [{"role": "system", "content": "Help."}, {"role": "user", "content": "Weather?"}], "tools": tools}),
        ("tool_call_roundtrip", {"messages": [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"z\": 1.0, \"a\": \"Paris <&>\", \"big\": 1e16, \"small\": 1e-5, \"ok\": true}"}}
            ]},
            {"role": "tool", "content": "{\"temp\": 20}"},
            {"role": "tool", "content": "{\"humidity\": 50}"},
            {"role": "assistant", "content": "It is 20C."},
            {"role": "user", "content": "Thanks!"},
        ], "tools": tools}),
        ("tool_call_null_content_and_reasoning", {"messages": [
            {"role": "user", "content": "Run tool"},
            {"role": "assistant", "content": None, "reasoning_content": "Need tool.", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo", "n": 2}}}
            ]},
            {"role": "tool", "content": "25C"},
        ], "tools": tools}),
        ("tool_call_with_content_and_args_dict", {"messages": [
            {"role": "user", "content": "Run tool"},
            {"role": "assistant", "content": "Calling now", "tool_calls": [
                {"name": "ping", "arguments": {}},
                {"type": "function", "function": {
                    "name": "get_weather",
                    "arguments": {"nested": {"z": 2, "a": 1}, "tags": ["a", "b", 1.0], "city": "NYC"},
                }},
                {"type": "function", "function": {"name": "no_args"}},
            ]},
            {"role": "tool", "content": "pong"},
            {"role": "user", "content": "Next"},
        ], "tools": tools}),
        ("multi_step_tool_no_reasoning", {"messages": [
            {"role": "user", "content": "Step 1"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "ping", "arguments": {}}}
            ]},
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "content": "All done"},
        ], "add_generation_prompt": False, "tools": tools}),
        ("user_tool_response_wrapped", {"messages": [
            {"role": "user", "content": "Ask"},
            {"role": "assistant", "content": "Calling"},
            {"role": "user", "content": "<tool_response>\nres\n</tool_response>"},
            {"role": "assistant", "content": "Final"},
        ], "add_generation_prompt": False}),
        ("tools_empty_system", {"messages": [
            {"role": "system", "content": "   "},
            {"role": "user", "content": "Hi"},
        ], "tools": tools}),
        ("mid_system", {"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Mid-system"},
            {"role": "user", "content": "Bye"},
        ]}),
        ("no_user_query", {"messages": [
            {"role": "system", "content": "Only system"},
        ]}),
        ("tool_first_and_last", {"messages": [
            {"role": "tool", "content": "orphan"},
            {"role": "user", "content": "Ask"},
            {"role": "tool", "content": "tail"},
        ]}),
        ("developer_role", {"messages": [{"role": "developer", "content": "Dev rule"}, {"role": "user", "content": "Hi"}]}),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify quicktok against HF tokenizers & transformers goldens")
    ap.add_argument("--lib", required=True, help="Path to built libquicktok.{dylib,so}")
    ap.add_argument("--cache-dir", default=None, help="Optional HuggingFace cache directory")
    ap.add_argument("--offline", action="store_true", help="Require all HF files to already exist in cache")
    ap.add_argument("--export-zig-dir", default=None, help="Write golden_manifest.json for Zig quicktok-golden-test replay")
    args = ap.parse_args()

    verify_python_versions()
    qt = QtLib(args.lib)
    verify_allowlist_bijection(qt)
    verify_d10_request_refusals(qt)

    unicode_chunks = build_unicode_chunks()
    chat_cases = build_chat_cases()
    manifest_models = []

    for m in MODELS:
        print(f"\n=== {m['name']} ({m['repo_id']}@{m['revision'][:12]}) ===")
        model_dir = fetch_model_dir(m, args.cache_dir, args.offline)
        tok_path = os.path.join(model_dir, "tokenizer.json")
        with open(tok_path, "rb") as f:
            tok_bytes = f.read()

        py_tok = tokenizers.Tokenizer.from_file(tok_path)
        py_tok.no_truncation()
        py_tok.no_padding()
        qt_tok = qt.open_tokenizer(tok_bytes)
        encode_goldens = []
        stream_goldens = []
        chat_goldens = []

        try:
            # 1. Full 1,112,064 Unicode scalar sweep
            py_tok.encode_special_tokens = False
            for idx, chunk in enumerate(unicode_chunks):
                py_ids = py_tok.encode(chunk, add_special_tokens=False).ids
                qt_ids = qt.encode(qt_tok, chunk, False, False)
                if py_ids != qt_ids:
                    raise AssertionError(f"{m['name']} unicode chunk {idx} mismatch: py={len(py_ids)} qt={len(qt_ids)}")
            print(f"  [PASS] 1,112,064 Unicode scalar sweep ({len(unicode_chunks)} chunks, 0 diffs)")

            # 2. All 4 (add_special_tokens, encode_special_tokens) pairs + prompt injection check
            special_probes = [
                f"prefix {m['injection_token']} suffix",
                "<|im_start|>user\nhi<|im_end|>\n<|endoftext|>",
                "<s>[INST] hello [/INST]</s>",
                "<think>reasoning</think> answer",
                "plain text with emoji 😀👍🏽 and Việt Nam 日本語",
            ]
            for add_sp in (False, True):
                for enc_sp in (False, True):
                    py_tok.encode_special_tokens = enc_sp
                    for probe in special_probes:
                        py_ids = py_tok.encode(probe, add_special_tokens=add_sp).ids
                        qt_ids = qt.encode(qt_tok, probe, add_sp, enc_sp)
                        if py_ids != qt_ids:
                            raise AssertionError(
                                f"{m['name']} mode ({add_sp},{enc_sp}) mismatch on {probe!r}: py={py_ids} qt={qt_ids}"
                            )
                        encode_goldens.append({
                            "text": probe,
                            "add_special_tokens": add_sp,
                            "encode_special_tokens": enc_sp,
                            "ids": qt_ids,
                        })

            # Explicit D5/D6 raw-prompt injection assertion:
            inj_text = f"raw {m['injection_token']} prompt"
            inj_ids_blocked = qt.encode(qt_tok, inj_text, True, True)
            if m["injection_token_id"] in inj_ids_blocked:
                raise AssertionError(
                    f"{m['name']} encode_special_tokens=True leaked special token ID {m['injection_token_id']}: {inj_ids_blocked}"
                )
            inj_ids_matched = qt.encode(qt_tok, inj_text, False, False)
            if m["injection_token_id"] not in inj_ids_matched:
                raise AssertionError(
                    f"{m['name']} encode_special_tokens=False failed to match special token ID {m['injection_token_id']}: {inj_ids_matched}"
                )
            print("  [PASS] 4-mode (add_special_tokens x encode_special_tokens) + D5/D6 injection guard (0 diffs)")

            # 3. DecodeStream streaming goldens (skip_special=True/False)
            stream_samples = [
                "Hello world! 😀 Việt Nam 日本語",
                "  leading spaces and \nnewlines\twith emoji 👍🏽",
            ]
            for skip_sp in (True, False):
                py_tok.encode_special_tokens = False
                for sample in stream_samples:
                    ids = py_tok.encode(sample, add_special_tokens=True).ids
                    py_ds = tokenizers.decoders.DecodeStream(skip_special_tokens=skip_sp)
                    py_deltas = [(py_ds.step(py_tok, tid) or "") for tid in ids]
                    qt_deltas = qt.decode_stream_steps(qt_tok, ids, skip_sp)
                    if py_deltas != qt_deltas:
                        raise AssertionError(
                            f"{m['name']} DecodeStream(skip={skip_sp}) mismatch on {sample!r}:\n  py={py_deltas}\n  qt={qt_deltas}"
                        )
                    stream_goldens.append({
                        "skip_special_tokens": skip_sp,
                        "ids": ids,
                        "deltas": qt_deltas,
                    })
            print("  [PASS] DecodeStream step-by-step parity (skip_special=True/False, 0 diffs)")

            # 4. Chat template allowlist, transformers parity, double-BOS check, and 100% branch coverage
            if m["template_file"]:
                with open(os.path.join(model_dir, m["template_file"]), encoding="utf-8") as f:
                    tpl_str = f.read()
            else:
                with open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8") as f:
                    tpl_str = json.load(f)["chat_template"]

            sha = hashlib.sha256(tpl_str.encode("utf-8")).hexdigest()
            if sha != m["sha256"]:
                raise AssertionError(f"{m['name']} template sha256 mismatch: {sha} != {m['sha256']}")
            allow_ok, qt_sha = qt.is_allowlisted(tpl_str)
            if not allow_ok or qt_sha != m["sha256"]:
                raise AssertionError(f"{m['name']} qt_tpl_is_allowlisted mismatch: ok={allow_ok} sha={qt_sha}")

            special_tokens = load_special_tokens(model_dir)
            qt_tpl = qt.open_template(tpl_str, special_tokens)
            hf_tok = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            for sp_k, sp_v in hf_tok.special_tokens_map.items():
                if sp_k in SPECIAL_TOKEN_KEYS and isinstance(sp_v, str) and sp_v:
                    if special_tokens.get(sp_k) != sp_v:
                        raise AssertionError(
                            f"{m['name']} special token mismatch for {sp_k}: loaded={special_tokens.get(sp_k)!r} hf={sp_v!r}"
                        )

            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
            env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
                x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
            )
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(jinja2.exceptions.TemplateError(msg))
            env.globals["strftime_now"] = lambda fmt: datetime.fromtimestamp(FIXED_NOW_UNIX, tz=timezone.utc).strftime(fmt)
            py_src = env.compile(tpl_str, raw=True)

            try:
                with tempfile.TemporaryDirectory() as td:
                    py_file = os.path.join(td, f"{m['name']}_tpl.py")
                    with open(py_file, "w", encoding="utf-8") as f:
                        f.write(py_src)

                    cov = coverage.Coverage(branch=True, include=[py_file], data_file=None)
                    cov.start()
                    code = compile(py_src, py_file, "exec")
                    cov_tpl = jinja2.Template.from_code(env, code, env.make_globals(None), None)

                    actual_error_cases: set[str] = set()
                    for cname, raw_req in chat_cases:
                        norm_json = qt.normalize(raw_req)
                        norm_obj = json.loads(norm_json)
                        msgs = norm_obj["messages"]
                        add_gen = norm_obj["add_generation_prompt"]
                        tools = norm_obj.get("tools")
                        kwargs = dict(norm_obj.get("chat_template_kwargs") or {})

                        qt_rc, qt_out = qt.render_template(qt_tpl, norm_json, FIXED_NOW_UNIX)

                        try:
                            hf_out = hf_tok.apply_chat_template(
                                msgs,
                                tools=tools,
                                tokenize=False,
                                add_generation_prompt=add_gen,
                                **kwargs,
                            )
                            hf_err = None
                        except Exception as e:
                            hf_out = None
                            hf_err = str(e)

                        ctx = dict(special_tokens)
                        ctx.update(kwargs)
                        ctx["messages"] = msgs
                        ctx["add_generation_prompt"] = add_gen
                        if tools is not None:
                            ctx["tools"] = tools
                        try:
                            cov_out = cov_tpl.render(**ctx)
                            cov_err = None
                        except Exception as e:
                            cov_out = None
                            cov_err = str(e)

                        if hf_err is not None:
                            actual_error_cases.add(cname)
                            if cov_err is None:
                                raise AssertionError(
                                    f"{m['name']} case {cname}: transformers raised {hf_err!r} but coverage template succeeded"
                                )
                            if qt_rc != QT_ERR_TEMPLATE_ERROR:
                                raise AssertionError(
                                    f"{m['name']} case {cname}: transformers raised {hf_err!r} but quicktok returned rc={qt_rc}"
                                )
                            chat_goldens.append({
                                "name": cname,
                                "raw_request": json.dumps(raw_req, ensure_ascii=False),
                                "expect_error": True,
                            })
                        else:
                            if cov_err is not None:
                                raise AssertionError(
                                    f"{m['name']} case {cname}: coverage template raised {cov_err!r} while transformers succeeded"
                                )
                            if cov_out != hf_out:
                                raise AssertionError(
                                    f"{m['name']} case {cname}: coverage template output differs from transformers:\n"
                                    f"  HF:  {hf_out!r}\n  COV: {cov_out!r}"
                                )
                            if qt_rc != QT_OK:
                                raise AssertionError(
                                    f"{m['name']} case {cname}: quicktok failed rc={qt_rc} ({qt_out!r}) while transformers succeeded"
                                )
                            if qt_out != hf_out:
                                raise AssertionError(
                                    f"{m['name']} case {cname} DIFF:\n  HF: {hf_out!r}\n  QT: {qt_out!r}"
                                )
                            hf_ids = list(hf_tok.apply_chat_template(
                                msgs,
                                tools=tools,
                                tokenize=True,
                                add_generation_prompt=add_gen,
                                **kwargs,
                            ))
                            qt_e2e_ids = qt.encode(qt_tok, qt_out, False, False)
                            if hf_ids != qt_e2e_ids:
                                raise AssertionError(
                                    f"{m['name']} case {cname} end-to-end tokenize/double-BOS diff: hf={hf_ids[:8]} qt={qt_e2e_ids[:8]}"
                                )
                            chat_goldens.append({
                                "name": cname,
                                "raw_request": json.dumps(raw_req, ensure_ascii=False),
                                "expect_error": False,
                                "rendered": qt_out,
                                "token_ids": qt_e2e_ids,
                            })

                    if actual_error_cases != m["expected_error_cases"]:
                        raise AssertionError(
                            f"{m['name']} error-case set mismatch: "
                            f"actual={sorted(actual_error_cases)} expected={sorted(m['expected_error_cases'])}"
                        )

                    cov.stop()
                    analysis = cov._analyze(py_file)
                    py_lines = py_src.splitlines()
                    observed_missing_branches = frozenset(
                        (
                            ln,
                            py_lines[ln - 1].strip() if 0 < ln <= len(py_lines) else "",
                            tuple(sorted(arcs)),
                        )
                        for ln, arcs in analysis.missing_branch_arcs().items()
                    )
                    expected_missing_branches = m["expected_missing_branches"]
                    if observed_missing_branches != expected_missing_branches:
                        extra = sorted(observed_missing_branches - expected_missing_branches)
                        stale = sorted(expected_missing_branches - observed_missing_branches)
                        raise AssertionError(
                            f"{m['name']} branch coverage mismatch:\n"
                            f"  unreached_not_excused={extra}\n"
                            f"  stale_excuses_now_reached={stale}"
                        )
                    observed_missing_lines = frozenset(
                        (
                            ln,
                            py_lines[ln - 1].strip() if 0 < ln <= len(py_lines) else "",
                        )
                        for ln in analysis.missing
                    )
                    expected_missing_lines = m["expected_missing_lines"]
                    if observed_missing_lines != expected_missing_lines:
                        extra = sorted(observed_missing_lines - expected_missing_lines)
                        stale = sorted(expected_missing_lines - observed_missing_lines)
                        raise AssertionError(
                            f"{m['name']} line coverage mismatch:\n"
                            f"  unexecuted_not_excused={extra}\n"
                            f"  stale_line_excuses_now_executed={stale}"
                        )
                    print(
                        f"  [PASS] {len(chat_cases)}/{len(chat_cases)} transformers.apply_chat_template byte-exact + "
                        f"coverage render parity + double-BOS 0 diffs + exact error set ({len(actual_error_cases)}) + "
                        f"100% reachable branch+line coverage "
                        f"({len(observed_missing_branches)} exact branch guards, {len(observed_missing_lines)} exact line guards)"
                    )
            finally:
                qt.lib.qt_tpl_free(qt_tpl)
        finally:
            qt.lib.qt_tok_free(qt_tok)

        manifest_models.append({
            "name": m["name"],
            "model_dir": model_dir,
            "sha256": m["sha256"],
            "now_unix": FIXED_NOW_UNIX,
            "encode_cases": encode_goldens,
            "decode_stream_cases": stream_goldens,
            "chat_cases": chat_goldens,
        })

    if args.export_zig_dir:
        os.makedirs(args.export_zig_dir, exist_ok=True)
        out_path = os.path.join(args.export_zig_dir, "golden_manifest.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"models": manifest_models}, f, ensure_ascii=False)
        print(f"\nWrote Zig golden manifest: {out_path}")

    print("\nALL QUICKTOK GOLDEN CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
