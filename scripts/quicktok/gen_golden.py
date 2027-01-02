#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Golden parity and 100% template branch-coverage verifier for pure-Zig `packages/quicktok`.

Fail-closed guarantees (D4/D5/D6/D8/D10):
- Never skips on missing Python packages, missing `quicktok-golden-driver`, or missing HF files.
- Sweeps all 1,112,064 Unicode scalar values (0x0000..=0xD7FF, 0xE000..=0x10FFFF) unfiltered by
  Python's `unicodedata` across all pinned Apache-2.0 models (0 diffs).
- Checks that `hf_nfc_barriers.zig` is what `nfc_barriers.py` makes, and encodes each of its two-code-point texts.
- Verifies all 4 `(add_special_tokens, encode_special_tokens)` pairs and proves raw prompt text
  cannot inject special token IDs when `encode_special_tokens=True` (D5/D6).
- Verifies step-by-step `DecodeStream` parity (`skip_special_tokens=True/False`) across SentencePiece
  (`Metaspace`/`Strip`/`ByteFallback`/`Fuse`) and `ByteLevel` decoders.
- Calls `packages/quicktok`'s D10 single-owner normalizer and Jinja2 template renderer via
  `quicktok-golden-driver` (NDJSON CLI) and proves byte-exact parity against HuggingFace
  `transformers` `AutoTokenizer.apply_chat_template` plus end-to-end `tokenize=True` double-BOS
  parity across the 4 pinned Apache-2.0 CI golden models.
- Enforces 100% reachable branch coverage via `coverage.py`, proving every unreached branch is
  either a Jinja2 compiler guard or a request-layer refusal verified against `normalizeChatRequestAlloc`.
- Optionally exports a self-contained bundle (`--export-zig-dir`) with relative model directories,
  543 Unicode chunk SHA-256 digests, and D10 refusal cases for native 3-target replay via
  `zig build quicktok-golden-test`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
from datetime import datetime, timezone

import coverage
import huggingface_hub
import jinja2
import tokenizers
import transformers
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

import nfc_barriers

EXPECTED_TOKENIZERS_VER = "0.22.1"
EXPECTED_JINJA2_VER = "3.1.6"
EXPECTED_MARKUPSAFE_VER = "3.0.4"
EXPECTED_TRANSFORMERS_VER = "4.57.3"
EXPECTED_COVERAGE_VER = "7.6.12"
EXPECTED_HF_HUB_VER = "0.36.2"

# Pinned Apache-2.0 HuggingFace repositories and commit SHAs (D4/D8).
MODELS = [
    {
        "name": "qwen3-0.6b",
        "repo_id": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "files": ["tokenizer.json", "tokenizer_config.json"],
        "gguf_extra_files": ["config.json"],
        "gguf_expected_vocab_no_added": 151643,
        "gguf_extra_added_tokens": 0,
        "gguf_upgraded_control_tokens": (
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
        ),
        "gguf_preserved_user_defined_tokens": (
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ),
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
        "gguf_extra_files": ["config.json"],
        "gguf_expected_vocab_no_added": 248044,
        "gguf_extra_added_tokens": 7,
        "gguf_upgraded_control_tokens": (
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<tts_pad>",
            "<tts_text_bos>",
            "<tts_text_eod>",
            "<tts_text_bos_single>",
            "<|audio_pad|>",
        ),
        "gguf_preserved_user_defined_tokens": (
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ),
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
        "gguf_extra_files": ["config.json"],
        "gguf_expected_vocab_no_added": 49135,
        "gguf_extra_added_tokens": 0,
        "gguf_upgraded_control_tokens": (),
        "gguf_preserved_user_defined_tokens": (),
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
        "gguf_extra_files": ["config.json", "tokenizer.model"],
        "gguf_expected_vocab_no_added": 32000,
        "gguf_extra_added_tokens": 0,
        "gguf_upgraded_control_tokens": (),
        "gguf_preserved_user_defined_tokens": (),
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

# A pack whose tokenizer is tiktoken.model, with the reference tokenizer as Python code beside it (#2079).
TIKTOKEN_PACK = {
    "name": "qwen4-35b-a3b-oq4e",
    "repo_id": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "revision": "b2ba2a33a33b9885ec2795ad418bcf54735499d1",
    "module": "tokenization_qwen4",
    "class": "Qwen4Tokenizer",
    "sha256": {
        "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
        "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
        "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
        "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    },
}
# The files that qsrv reads.
TIKTOKEN_PACK_FILES = ("tiktoken.model", "tokenizer_config.json")

TIKTOKEN_TEXTS = [
    "Hello world! It's 12:34, and we'll see what they've done.",
    "def add(a, b):\n    return a + b  # 1234567890\n\n\n\tprint(add(1, 2))\r\n",
    "  leading,   inner  and trailing spaces   \n \n\n",
    "Việt Nam, Zürich, naïve café, Ελλάδα, Россия, 日本語の文章, 한국어, العربية, हिन्दी",
    # The same words with combining marks: the reference does not normalize the text.
    "Vie\u0323\u0302t Nam, Zu\u0308rich, nai\u0308ve cafe\u0301, \u1112\u1161\u11ab\u1100\u116e\u11a8, \u212b, \ufb01",
    "\"])\u064e\u0628 ();\u0e31\u0e19 //\u0bbe\u0b95",
    "😀👍🏽👨‍👩‍👧‍👦 🇯🇵 ﷽ \u200b\u00a0\u3000|",
    # U+FE0F, the emoji selector, is a combining mark too.
    "Note \u26a0\ufe0f: we \u2764\ufe0f tests!!\u2600\ufe0f (\u2714\ufe0f)\n\u2139\ufe0f 1\ufe0f\u20e3",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nplan\n</think>\n\nok<|im_end|>",
    "<tool_call>\n<function=get>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>",
    "{\"key\": [1, 2.5, null, true], \"path\": \"C:\\\\dir\\\\file.txt\", \"url\": \"https://example.com/a?b=c&d=%20\"}",
]


class QtDriver:
    """NDJSON subprocess client for `zig-out/bin/quicktok-golden-driver`."""

    def __init__(self, path: str):
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"quicktok-golden-driver not found or not executable at {path}")
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)
        stderr_out = self.proc.stderr.read() if self.proc.stderr else ""
        if self.proc.returncode != 0:
            raise RuntimeError(f"quicktok-golden-driver exited rc={self.proc.returncode}: {stderr_out}")

    def _call(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            stderr_out = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"quicktok-golden-driver closed stdout unexpectedly: {stderr_out}")
        return json.loads(line)

    def open_tokenizer(self, model_dir: str) -> None:
        resp = self._call({"op": "open_tokenizer", "model_dir": model_dir})
        if not resp.get("ok"):
            raise RuntimeError(f"open_tokenizer({model_dir}) failed: {resp}")

    def vocab_size(self, with_added: bool = True) -> int:
        resp = self._call({"op": "vocab_size", "with_added": with_added})
        if not resp.get("ok"):
            raise RuntimeError(f"vocab_size({with_added}) failed: {resp}")
        return int(resp["vocab_size"])

    def encode(self, text: str, add_special: bool, encode_special: bool) -> list[int]:
        resp = self._call({
            "op": "encode",
            "text": text,
            "add_special_tokens": add_special,
            "encode_special_tokens": encode_special,
        })
        if not resp.get("ok"):
            raise RuntimeError(f"encode failed: {resp}")
        return resp["ids"]

    def decode(self, ids: list[int], skip_special: bool) -> str:
        resp = self._call({
            "op": "decode",
            "ids": ids,
            "skip_special_tokens": skip_special,
        })
        if not resp.get("ok"):
            raise RuntimeError(f"decode failed: {resp}")
        return resp["text"]

    def render_encode_spans(
        self,
        norm_json: str,
        now_unix: int | None = FIXED_NOW_UNIX,
        add_special: bool = False,
    ) -> tuple[str | None, str, list[int]]:
        resp = self._call({
            "op": "render_encode_spans",
            "normalized_request": norm_json,
            "now_unix": now_unix,
            "add_special_tokens": add_special,
        })
        if resp.get("ok"):
            return None, resp["rendered"], resp["ids"]
        return resp.get("error", "UnknownError"), resp.get("detail", ""), []

    def decode_stream_steps(self, ids: list[int], skip_special: bool) -> list[str]:
        resp = self._call({
            "op": "decode_stream",
            "ids": ids,
            "skip_special_tokens": skip_special,
        })
        if not resp.get("ok"):
            raise RuntimeError(f"decode_stream failed: {resp}")
        return resp["deltas"]

    def normalize_raw(self, req_obj: dict) -> tuple[str | None, str]:
        raw = json.dumps(req_obj, ensure_ascii=False)
        resp = self._call({"op": "normalize", "raw_request": raw})
        if resp.get("ok"):
            return None, resp["normalized"]
        return resp.get("error", "UnknownError"), resp.get("detail", "")

    def normalize(self, req_obj: dict) -> str:
        err, out = self.normalize_raw(req_obj)
        if err is not None:
            raise RuntimeError(f"normalize failed ({err}): {out}")
        return out

    def open_template(self, model_dir: str, variant: str | None = None) -> None:
        resp = self._call({"op": "open_template", "model_dir": model_dir, "variant": variant})
        if not resp.get("ok"):
            raise RuntimeError(f"open_template({model_dir}, {variant!r}) failed: {resp}")

    def render_template(self, norm_json: str, now_unix: int | None = FIXED_NOW_UNIX) -> tuple[str | None, str]:
        resp = self._call({
            "op": "render",
            "normalized_request": norm_json,
            "now_unix": now_unix,
        })
        if resp.get("ok"):
            return None, resp["rendered"]
        return resp.get("error", "UnknownError"), resp.get("detail", "")


def hash_u32_le_hex(ids: list[int]) -> str:
    h = hashlib.sha256()
    if ids:
        h.update(struct.pack(f"<{len(ids)}I", *ids))
    return h.hexdigest()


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


def verify_d10_request_refusals(qt: QtDriver) -> list[dict]:
    """Prove every D10-unreachable template branch is refused in the request layer."""
    cases = [
        ("image_url_part", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}]}]}, "UnsupportedContentPart"),
        ("image_part", {"messages": [{"role": "user", "content": [{"type": "image", "image": "a.png"}]}]}, "UnsupportedContentPart"),
        ("video_part", {"messages": [{"role": "user", "content": [{"type": "video", "video": "a.mp4"}]}]}, "UnsupportedContentPart"),
        ("continue_final_message", {"messages": [{"role": "user", "content": "hi"}], "continue_final_message": True}, "UnsupportedFeature"),
        ("continue_final_message_kwargs", {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"continue_final_message": True}}, "UnsupportedFeature"),
        ("documents", {"messages": [{"role": "user", "content": "hi"}], "documents": [{"title": "d"}]}, "UnsupportedFeature"),
        ("documents_kwargs", {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"documents": [{"title": "d"}]}}, "UnsupportedFeature"),
        ("empty_messages", {"messages": []}, "InvalidArg"),
        ("int_content", {"messages": [{"role": "user", "content": 123}]}, "InvalidArg"),
        ("malformed_tool_args", {"messages": [{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]}]}, "InvalidArg"),
    ]
    exported = []
    for cname, req, expected_err in cases:
        err, diag = qt.normalize_raw(req)
        if err != expected_err:
            raise AssertionError(f"D10 refusal {cname}: expected error={expected_err}, got err={err!r} ({diag!r})")
        exported.append({
            "name": cname,
            "raw_request": json.dumps(req, ensure_ascii=False),
            "expected_error": expected_err,
        })
    print(f"[PASS] D10 request-layer refusals ({len(cases)}/{len(cases)} exact error codes)")
    return exported


def fetch_model_dir(m: dict, cache_dir: str | None, offline: bool, extra_files: list[str] | None = None) -> str:
    paths = {}
    for fname in list(m["files"]) + list(extra_files or []):
        p = huggingface_hub.hf_hub_download(
            repo_id=m["repo_id"],
            filename=fname,
            revision=m["revision"],
            cache_dir=cache_dir,
            local_files_only=offline,
        )
        paths[fname] = p
    return os.path.dirname(paths["tokenizer_config.json"])


def convert_vocab_only_gguf(llama_cpp_dir: str, hf_dir: str, out_gguf: str) -> None:
    conv = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    if not os.path.isfile(conv):
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found in --llama-cpp-dir: {llama_cpp_dir}")
    cmd = [sys.executable, conv, "--vocab-only", "--outfile", out_gguf, hf_dir]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not os.path.isfile(out_gguf):
        raise RuntimeError(
            f"convert_hf_to_gguf.py --vocab-only failed (rc={proc.returncode}) for {hf_dir}:\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )


def verify_gguf_parity(
    qt: QtDriver,
    m: dict,
    hf_dir: str,
    gguf_dir: str,
    unicode_chunks: list[str],
    unicode_chunk_shas: list[str],
    encode_goldens: list[dict],
    stream_goldens: list[dict],
    chat_goldens: list[dict],
    hf_vocab_with_added: int,
) -> None:
    """Verify GGUF-only model directory matches HF goldens and README known-differences contract."""
    qt.open_tokenizer(hf_dir)
    qt.open_template(hf_dir, None)
    hf_span_goldens: list[tuple[str, bool, str | None, list[int]]] = []
    for cc in chat_goldens:
        norm_json = qt.normalize(json.loads(cc["raw_request"]))
        err, rendered, ids = qt.render_encode_spans(norm_json, FIXED_NOW_UNIX, False)
        hf_span_goldens.append((cc["name"], cc["expect_error"], err, ids))

    qt.open_tokenizer(gguf_dir)
    qt.open_template(gguf_dir, None)

    gguf_vocab_all = qt.vocab_size(True)
    expected_vocab_all = hf_vocab_with_added + m["gguf_extra_added_tokens"]
    if gguf_vocab_all != expected_vocab_all:
        raise AssertionError(
            f"{m['name']} GGUF vocabSize(true)={gguf_vocab_all} != expected {expected_vocab_all} "
            f"(HF {hf_vocab_with_added} + {m['gguf_extra_added_tokens']} converter-added tokens)"
        )
    gguf_vocab_base = qt.vocab_size(False)
    if gguf_vocab_base != m["gguf_expected_vocab_no_added"]:
        raise AssertionError(
            f"{m['name']} GGUF vocabSize(false)={gguf_vocab_base} != expected {m['gguf_expected_vocab_no_added']}"
        )

    # 1. All 1,112,064 Unicode scalar values must match HF chunk SHA-256 digests bit-for-bit.
    for idx, (chunk, expected_sha) in enumerate(zip(unicode_chunks, unicode_chunk_shas)):
        got_sha = hash_u32_le_hex(qt.encode(chunk, False, False))
        if got_sha != expected_sha:
            raise AssertionError(f"{m['name']} GGUF unicode chunk {idx} sha mismatch: {got_sha} != {expected_sha}")

    # 2. All 4-mode encode goldens.
    for ec in encode_goldens:
        got_ids = qt.encode(ec["text"], ec["add_special_tokens"], ec["encode_special_tokens"])
        if got_ids != ec["ids"]:
            raise AssertionError(
                f"{m['name']} GGUF encode ({ec['add_special_tokens']},{ec['encode_special_tokens']}) "
                f"mismatch on {ec['text']!r}: gguf={got_ids} hf={ec['ids']}"
            )

    # 3. All DecodeStream step-by-step goldens.
    for dc in stream_goldens:
        got_deltas = qt.decode_stream_steps(dc["ids"], dc["skip_special_tokens"])
        if got_deltas != dc["deltas"]:
            raise AssertionError(
                f"{m['name']} GGUF DecodeStream(skip={dc['skip_special_tokens']}) mismatch: "
                f"gguf={got_deltas} hf={dc['deltas']}"
            )

    # 4. All 22 chat template cases (render, flat encode, and origin-tagged render_encode_spans).
    for cc, (_, expect_err, hf_err, hf_span_ids) in zip(chat_goldens, hf_span_goldens):
        norm_json = qt.normalize(json.loads(cc["raw_request"]))
        gguf_err, gguf_rendered, gguf_span_ids = qt.render_encode_spans(norm_json, FIXED_NOW_UNIX, False)
        if expect_err:
            if gguf_err != "TemplateError" or hf_err != "TemplateError":
                raise AssertionError(
                    f"{m['name']} GGUF chat error case {cc['name']}: gguf_err={gguf_err!r} hf_err={hf_err!r}"
                )
        else:
            if gguf_err is not None:
                raise AssertionError(f"{m['name']} GGUF chat case {cc['name']} failed: {gguf_err}")
            if gguf_rendered != cc["rendered"]:
                raise AssertionError(f"{m['name']} GGUF chat case {cc['name']} render mismatch")
            flat_ids = qt.encode(gguf_rendered, False, False)
            if flat_ids != cc["token_ids"]:
                raise AssertionError(f"{m['name']} GGUF chat case {cc['name']} flat token_ids mismatch")
            if gguf_span_ids != hf_span_ids:
                raise AssertionError(
                    f"{m['name']} GGUF chat case {cc['name']} render_encode_spans mismatch: "
                    f"gguf={gguf_span_ids} hf={hf_span_ids}"
                )

    # 5. Documented GGUF converter CONTROL vs USER_DEFINED contract (packages/quicktok/README.md).
    for tok_text in m["gguf_upgraded_control_tokens"]:
        ids = qt.encode(tok_text, False, False)
        if len(ids) != 1:
            raise AssertionError(f"{m['name']} GGUF expected single CONTROL token for {tok_text!r}, got {ids}")
        if qt.decode(ids, True) != "":
            raise AssertionError(
                f"{m['name']} GGUF converter change: {tok_text!r} is no longer skipped by skip_special_tokens=True"
            )
        if qt.decode(ids, False) != tok_text:
            raise AssertionError(f"{m['name']} GGUF decode(skip=False) mismatch for {tok_text!r}")
        if len(qt.encode(tok_text, False, True)) <= 1:
            raise AssertionError(
                f"{m['name']} GGUF converter change: {tok_text!r} was not blocked by encode_special_tokens=True"
            )
    for tok_text in m["gguf_preserved_user_defined_tokens"]:
        ids = qt.encode(tok_text, False, False)
        if len(ids) != 1:
            raise AssertionError(f"{m['name']} GGUF expected single USER_DEFINED token for {tok_text!r}, got {ids}")
        if qt.decode(ids, True) != tok_text:
            raise AssertionError(
                f"{m['name']} GGUF regression: {tok_text!r} dropped by skip_special_tokens=True (must stay USER_DEFINED)"
            )
        if qt.encode(tok_text, False, True) != ids:
            raise AssertionError(
                f"{m['name']} GGUF regression: {tok_text!r} changed under encode_special_tokens=True"
            )

    print(
        f"  [PASS] GGUF-only parity: vocab={gguf_vocab_all} (base={gguf_vocab_base}), "
        f"1,112,064 Unicode scalars (0 diffs), {len(encode_goldens)} 4-mode encode, "
        f"{len(stream_goldens)} DecodeStream, {len(chat_goldens)} chat + render_encode_spans, "
        f"{len(m['gguf_upgraded_control_tokens'])} documented CONTROL / "
        f"{len(m['gguf_preserved_user_defined_tokens'])} USER_DEFINED tokens verified"
    )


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


def load_tiktoken_reference(model_dir: str):
    """The pack's own tokenizer class (#2079). Its files run only if they are the pinned ones."""
    wrong = []
    for fname, expected in TIKTOKEN_PACK["sha256"].items():
        with open(os.path.join(model_dir, fname), "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if actual != expected:
            wrong.append(f"{fname}: got {actual}, expected {expected}")
    if wrong:
        raise AssertionError("tiktoken pack sha256 mismatch: " + "; ".join(wrong))
    # `tokenization_qwen4.py` imports the file beside it, so both need a package.
    package = types.ModuleType("quicktok_tiktoken_pack")
    package.__path__ = [model_dir]
    sys.modules[package.__name__] = package
    module = importlib.import_module(f"{package.__name__}.{TIKTOKEN_PACK['module']}")
    return getattr(module, TIKTOKEN_PACK["class"]).from_pretrained(model_dir)


def verify_tiktoken_pack(qt: QtDriver, model_dir: str, unicode_chunks: list[str]) -> dict:
    """Same token ids as the pack's own tokenizer, from `tiktoken.model` and `tokenizer_config.json`."""
    name = TIKTOKEN_PACK["name"]
    print(f"\n=== {name} (tiktoken.model) ===")
    ref = load_tiktoken_reference(model_dir)
    qt.open_tokenizer(model_dir)
    if qt.vocab_size(False) != ref.num_base_tokens:
        raise AssertionError(f"{name}: {qt.vocab_size(False)} base tokens, expected {ref.num_base_tokens}")

    def same(text: str, special: bool) -> list[int]:
        want = ref.tokenize_segment(text, allow_special=special)
        got = qt.encode(text, False, not special)
        if got != want:
            raise AssertionError(f"{name} (special={special}) mismatch on {text!r}:\n  reference={want}\n  quicktok={got}")
        return got

    chunk_shas = [hash_u32_le_hex(same(chunk, True)) for chunk in unicode_chunks]
    print(f"  [PASS] 1,112,064 Unicode scalar sweep ({len(chunk_shas)} chunks, 0 diffs)")

    encode_goldens = []
    for text in TIKTOKEN_TEXTS:
        for special in (True, False):
            encode_goldens.append({
                "text": text,
                "add_special_tokens": False,
                "encode_special_tokens": not special,
                "ids": same(text, special),
            })
    for token_id, content in sorted((i, c) for c, i in ref.special_tokens.items() if not c.startswith("<|reserved_token_")):
        if same(f"a{content}b", True).count(token_id) != 1:
            raise AssertionError(f"{name}: special token {content!r} is not id {token_id}")
    print(f"  [PASS] {len(TIKTOKEN_TEXTS)} texts with and without special tokens, and every named special token (0 diffs)")

    # Texts of random vocabulary entries reach far more merges than natural text.
    rng = random.Random(2079)
    for _ in range(3000):
        ids = [rng.randrange(ref.num_base_tokens) for _ in range(rng.randrange(1, 40))]
        same(b"".join(ref.model.decode_single_token_bytes(i) for i in ids).decode("utf-8", "ignore"), False)
    print("  [PASS] 3000 texts of random vocabulary entries (0 diffs)")

    stream_goldens = []
    for text in TIKTOKEN_TEXTS:
        ids = ref.tokenize_segment(text, allow_special=True)
        deltas = qt.decode_stream_steps(ids, False)
        if not text == ref.decode(ids) == qt.decode(ids, False) == "".join(deltas):
            raise AssertionError(f"{name}: {text!r} does not come back from its ids")
        stream_goldens.append({"skip_special_tokens": False, "ids": ids, "deltas": deltas})
    print("  [PASS] decode and DecodeStream give the text back (0 diffs)")
    return {
        "name": name,
        "encode_cases": encode_goldens,
        "decode_stream_cases": stream_goldens,
        "unicode_chunk_sha256s": chunk_shas,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify pure-Zig quicktok against HF tokenizers & transformers goldens")
    ap.add_argument("--driver", required=True, help="Path to built quicktok-golden-driver executable")
    ap.add_argument("--cache-dir", default=None, help="Optional HuggingFace cache directory")
    ap.add_argument("--offline", action="store_true", help="Require all HF files to already exist in cache")
    ap.add_argument("--export-zig-dir", default=None, help="Write self-contained golden bundle for Zig quicktok-golden-test replay")
    ap.add_argument("--llama-cpp-dir", default=None, help="Path to pinned llama.cpp checkout containing convert_hf_to_gguf.py for --vocab-only GGUF parity")
    ap.add_argument("--only-tiktoken-dir", default=None, help="Check only the tiktoken pack, from this local folder")
    args = ap.parse_args()

    verify_python_versions()
    qt = QtDriver(args.driver)
    try:
        if args.only_tiktoken_dir:
            verify_tiktoken_pack(qt, os.path.abspath(args.only_tiktoken_dir), build_unicode_chunks())
            return 0

        refusal_goldens = verify_d10_request_refusals(qt)

        nfc_barriers.check()
        nfc_probes = nfc_barriers.probes()
        unicode_chunks = build_unicode_chunks()
        chat_cases = build_chat_cases()
        manifest_models = []

        for m in MODELS:
            print(f"\n=== {m['name']} ({m['repo_id']}@{m['revision'][:12]}) ===")
            extra_files = m["gguf_extra_files"] if args.llama_cpp_dir else None
            model_dir = fetch_model_dir(m, args.cache_dir, args.offline, extra_files=extra_files)
            tok_path = os.path.join(model_dir, "tokenizer.json")

            py_tok = tokenizers.Tokenizer.from_file(tok_path)
            py_tok.no_truncation()
            py_tok.no_padding()
            qt.open_tokenizer(model_dir)
            hf_vocab_with_added = qt.vocab_size(True)
            encode_goldens = []
            stream_goldens = []
            chat_goldens = []
            unicode_chunk_shas = []

            # 1. Full 1,112,064 Unicode scalar sweep
            py_tok.encode_special_tokens = False
            for idx, chunk in enumerate(unicode_chunks):
                py_ids = py_tok.encode(chunk, add_special_tokens=False).ids
                qt_ids = qt.encode(chunk, False, False)
                if py_ids != qt_ids:
                    # Find exact first differing scalar for actionable diagnostics.
                    first_diff = ""
                    for pos, ch in enumerate(chunk):
                        p1 = py_tok.encode(ch, add_special_tokens=False).ids
                        q1 = qt.encode(ch, False, False)
                        if p1 != q1:
                            first_diff = f" (first diff scalar U+{ord(ch):04X} at chunk[{pos}]: py={p1} qt={q1})"
                            break
                    raise AssertionError(
                        f"{m['name']} unicode chunk {idx} mismatch: py={len(py_ids)} qt={len(qt_ids)}{first_diff}"
                    )
                unicode_chunk_shas.append(hash_u32_le_hex(qt_ids))
            print(f"  [PASS] 1,112,064 Unicode scalar sweep ({len(unicode_chunks)} chunks, 0 diffs)")

            for probe in nfc_probes:
                py_ids = py_tok.encode(probe, add_special_tokens=False).ids
                qt_ids = qt.encode(probe, False, False)
                if py_ids != qt_ids:
                    raise AssertionError(f"{m['name']} NFC mismatch on {probe!a}: py={py_ids} qt={qt_ids}")
            print(f"  [PASS] {len(nfc_probes)} NFC texts of two code points (0 diffs)")

            # 2. All 4 (add_special_tokens, encode_special_tokens) pairs + prompt injection check
            special_probes = [
                f"prefix {m['injection_token']} suffix",
                "<|im_start|>user\nhi<|im_end|>\n<|endoftext|>",
                "<s>[INST] hello [/INST]</s>",
                "<think>reasoning</think> answer",
                "plain text with emoji 😀👍🏽 and Việt Nam 日本語",
                # Combining marks after punctuation: vowel signs, and the emoji selector U+FE0F.
                "\"])\u064e\u0628 ();\u0e31\u0e19 //\u0bbe\u0b95",
                "Note \u26a0\ufe0f: we \u2764\ufe0f tests!!\u2600\ufe0f (\u2714\ufe0f)\n\u2139\ufe0f 1\ufe0f\u20e3",
                " ".join(nfc_probes),  # for the replay on the other targets
            ]
            for add_sp in (False, True):
                for enc_sp in (False, True):
                    py_tok.encode_special_tokens = enc_sp
                    for probe in special_probes:
                        py_ids = py_tok.encode(probe, add_special_tokens=add_sp).ids
                        qt_ids = qt.encode(probe, add_sp, enc_sp)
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
            inj_ids_blocked = qt.encode(inj_text, True, True)
            if m["injection_token_id"] in inj_ids_blocked:
                raise AssertionError(
                    f"{m['name']} encode_special_tokens=True leaked special token ID {m['injection_token_id']}: {inj_ids_blocked}"
                )
            inj_ids_matched = qt.encode(inj_text, False, False)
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
            py_tok.encode_special_tokens = False
            stream_ids = [(repr(s), py_tok.encode(s, add_special_tokens=True).ids) for s in stream_samples]
            # Byte tokens on both sides of an added token (SentencePiece vocabularies only).
            byte_ids = [py_tok.token_to_id(t) for t in ("<0xE4>", "<0x61>")]
            around_added = "byte tokens around an added token"
            if None not in byte_ids:
                stream_ids.append((around_added, [byte_ids[0], m["injection_token_id"], byte_ids[1]]))
            for skip_sp in (True, False):
                for sample, ids in stream_ids:
                    py_ds = tokenizers.decoders.DecodeStream(skip_special_tokens=skip_sp)
                    py_deltas = [(py_ds.step(py_tok, tid) or "") for tid in ids]
                    qt_deltas = qt.decode_stream_steps(ids, skip_sp)
                    want_deltas = py_deltas
                    if skip_sp and sample == around_added:
                        # The skipped token leaves one row of byte tokens, E4 61. HF replaces the whole row and holds it.
                        # quicktok keeps the complete character "a" of the row, so that sent text never changes (#2102).
                        if py_deltas != ["", "", ""]:
                            raise AssertionError(f"{m['name']}: HF DecodeStream changed on {sample}: py={py_deltas}")
                        want_deltas = ["", "", "\ufffda"]
                    if want_deltas != qt_deltas:
                        raise AssertionError(
                            f"{m['name']} DecodeStream(skip={skip_sp}) mismatch on {sample}:\n  want={want_deltas}\n  qt={qt_deltas}"
                        )
                    stream_goldens.append({
                        "skip_special_tokens": skip_sp,
                        "ids": ids,
                        "deltas": qt_deltas,
                    })
            print("  [PASS] DecodeStream step-by-step (skip_special=True/False, equal to HF except for the row of #2102)")

            # 4. Chat template transformers parity, double-BOS check, and 100% branch coverage
            if m["template_file"]:
                with open(os.path.join(model_dir, m["template_file"]), encoding="utf-8") as f:
                    tpl_str = f.read()
            else:
                with open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8") as f:
                    tpl_str = json.load(f)["chat_template"]

            sha = hashlib.sha256(tpl_str.encode("utf-8")).hexdigest()
            if sha != m["sha256"]:
                raise AssertionError(f"{m['name']} template sha256 mismatch: {sha} != {m['sha256']}")

            special_tokens = load_special_tokens(model_dir)
            qt.open_template(model_dir, None)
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

                    qt_err, qt_out = qt.render_template(norm_json, FIXED_NOW_UNIX)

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
                        if qt_err != "TemplateError":
                            raise AssertionError(
                                f"{m['name']} case {cname}: transformers raised {hf_err!r} but quicktok returned err={qt_err!r} ({qt_out!r})"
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
                        if qt_err is not None:
                            raise AssertionError(
                                f"{m['name']} case {cname}: quicktok failed err={qt_err!r} ({qt_out!r}) while transformers succeeded"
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
                        qt_e2e_ids = qt.encode(qt_out, False, False)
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

            exported_gguf_dir: str | None = None
            if args.llama_cpp_dir:
                with tempfile.TemporaryDirectory() as gtmp:
                    gguf_only_dir = os.path.join(gtmp, m["name"])
                    os.makedirs(gguf_only_dir, exist_ok=True)
                    gguf_path = os.path.join(gguf_only_dir, "model.gguf")
                    convert_vocab_only_gguf(args.llama_cpp_dir, model_dir, gguf_path)
                    verify_gguf_parity(
                        qt=qt,
                        m=m,
                        hf_dir=model_dir,
                        gguf_dir=gguf_only_dir,
                        unicode_chunks=unicode_chunks,
                        unicode_chunk_shas=unicode_chunk_shas,
                        encode_goldens=encode_goldens,
                        stream_goldens=stream_goldens,
                        chat_goldens=chat_goldens,
                        hf_vocab_with_added=hf_vocab_with_added,
                    )
                    if args.export_zig_dir:
                        rel_gguf = os.path.join("gguf_models", m["name"])
                        dst_gguf_dir = os.path.join(args.export_zig_dir, rel_gguf)
                        os.makedirs(dst_gguf_dir, exist_ok=True)
                        shutil.copy2(gguf_path, os.path.join(dst_gguf_dir, "model.gguf"))
                        exported_gguf_dir = rel_gguf

            exported_model_dir = model_dir
            if args.export_zig_dir:
                rel_dir = os.path.join("models", m["name"])
                dst_dir = os.path.join(args.export_zig_dir, rel_dir)
                os.makedirs(dst_dir, exist_ok=True)
                for fname in m["files"]:
                    shutil.copy2(os.path.join(model_dir, fname), os.path.join(dst_dir, fname))
                exported_model_dir = rel_dir

            model_entry = {
                "name": m["name"],
                "model_dir": exported_model_dir,
                "sha256": m["sha256"],
                "now_unix": FIXED_NOW_UNIX,
                "encode_cases": encode_goldens,
                "decode_stream_cases": stream_goldens,
                "chat_cases": chat_goldens,
                "unicode_chunk_sha256s": unicode_chunk_shas,
            }
            if exported_gguf_dir is not None:
                model_entry["gguf_model_dir"] = exported_gguf_dir
            manifest_models.append(model_entry)

        pack_dir = fetch_model_dir({**TIKTOKEN_PACK, "files": list(TIKTOKEN_PACK["sha256"])}, args.cache_dir, args.offline)
        tiktoken_entry = verify_tiktoken_pack(qt, pack_dir, unicode_chunks)

        if args.export_zig_dir:
            os.makedirs(args.export_zig_dir, exist_ok=True)
            tiktoken_entry["model_dir"] = os.path.join("models", TIKTOKEN_PACK["name"])
            dst_dir = os.path.join(args.export_zig_dir, tiktoken_entry["model_dir"])
            os.makedirs(dst_dir, exist_ok=True)
            for fname in TIKTOKEN_PACK_FILES:
                shutil.copy2(os.path.join(pack_dir, fname), os.path.join(dst_dir, fname))
            out_path = os.path.join(args.export_zig_dir, "golden_manifest.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"models": manifest_models, "tiktoken_model": tiktoken_entry, "refusal_cases": refusal_goldens}, f, ensure_ascii=False)
            print(f"\nWrote Zig golden bundle: {out_path}")

        print("\nALL QUICKTOK GOLDEN CHECKS PASSED")
        return 0
    finally:
        qt.close()


if __name__ == "__main__":
    sys.exit(main())
