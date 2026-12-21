#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""Cross-language environment variable name check against qsenv.TABLE.

Reads the authoritative variable name list from `qsenv-gen-docs --print-names`
and scans non-Zig repository files (bindings, public C headers, scripts, CI
workflows) for `QPK_*`, `QUICKSILVER_*`, `QUICKPACK_*`, `QUICKDEVICE_*`, and
`QS_*` names, failing on any name not present in `qsenv.TABLE` or the explicit
non-runtime constant/fixture list below.
"""

from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

NAME_RE = re.compile(r"\b(?:QPK|QUICKSILVER|QUICKPACK|QUICKDEVICE|QS)_[A-Z0-9_]+\b")

# Non-runtime constants, compiler macros, installer knobs, CI harness variables,
# and dynamic qpk child-env examples that intentionally live outside qsenv.TABLE.
NON_TABLE_PREFIXES = (
    # C/Python/Metal ABI & capability constants (include/quicksilver_backend.h, bindings/)
    "QS_ACCEL_",
    "QS_BACKEND_",
    "QS_LANG_",
    "QS_MEM_",
    "QS_OP_FLAG_",
    "QS_PLUGIN_",
    "QUICKSILVER_ABI_",
    "QUICKSILVER_VERSION_",
    # Dynamic per-dependency qpk run exports (`QPK_<KIND>_<UPPER_NAME>`, `QPK_ENTRY_*`)
    "QPK_ENTRY_",
    "QPK_LIB_",
    # CI distribution checksum vars (`QPK_ZIG_*_SHA256`) and test failpoints (`QPK_TEST_*`)
    "QPK_ZIG_",
    "QPK_TEST_",
    "QPK_PATCH_DIFF_",
)

NON_TABLE_EXACT = {
    # Header include guard & Metal shader compile-policy macros
    "QUICKSILVER_BACKEND_H",
    "QS_BUF_IN",
    "QS_BUF_OUT",
    "QS_FAST_MATH",
    "QS_FP_CONTRACT_ON",
    "QS_KERNEL",
    "QS_METAL_ATTRS",
    "QS_REQUIRE_PRECISE",
    # Standalone installer & release-qpk.yml packaging variables
    "QPK_ARCHIVE",
    "QPK_INSTALL_DIR",
    "QPK_INSTALL_FAULT",
    "QPK_RELEASE_KEY",
    "QPK_RELEASE_KEY_SHA256",
    "QPK_RELEASE_PUBLIC_PEM",
    "QPK_SIGNING_KEY_PEM",
    "QPK_VERSION",
    # CI test harness toggles (outside runtime qsenv)
    "QS_GPU_RUNNER_FIXTURE_BIN",
    "QS_REQUIRE_METAL_AOT",
    "QS_REQUIRE_NAX",
    # Recipe-declared QPK_SETTING_* keys tested in scripts/
    "QPK_SETTING_NAX",
    "QPK_SETTING_TILE",
    # Script-local shell variables & test fixtures
    "QPK_BIN",
    "QPK_EP",
    "QPK_FAULT_CLI",
    "QPK_FEATURES",
    "QPK_GPU_FAMILY",
    "QPK_KEEP_EVIDENCE",
    "QPK_KERNEL_FIXTURE",
    "QPK_VENDOR",
    "QS_AOT",
    "QS_EP",
    "QS_LANES",
    "QS_METAL_TESTS",
}

SCAN_DIRS = ("bindings", "scripts", ".github/workflows")
SCAN_SINGLE_FILES = ("include/quicksilver_backend.h",)
SKIP_SUFFIXES = (".zig", ".metal", ".metallib", ".air", ".png", ".jpg", ".pdf", ".tar.gz")


def load_table_names(names_exe: str) -> set[str]:
    proc = subprocess.run(
        [names_exe, "--print-names"],
        capture_output=True,
        text=True,
        check=True,
    )
    names = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    if not names:
        raise RuntimeError(f"{names_exe} --print-names returned an empty list")
    return names


def is_allowed(name: str, table_names: set[str]) -> bool:
    if name in table_names:
        return True
    if name in NON_TABLE_EXACT:
        return True
    return any(name.startswith(prefix) for prefix in NON_TABLE_PREFIXES)


_OS_ENV_FUNCS = frozenset({"getenv", "getenvb", "putenv", "unsetenv"})
_OS_EXEC_ENV_POS = {
    "execve": 2,
    "execvpe": 2,
    "spawnve": 3,
    "spawnvpe": 3,
    "posix_spawn": 2,
    "posix_spawnp": 2,
}
_ENV_MAPPING_KEY_METHODS = frozenset({"get", "pop", "setdefault"})
_ENV_PARAM_NAMES = frozenset({"env", "env_overrides", "extra_env"})


def _literal_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, bytes):
            return node.value.decode("latin-1")
    return None


def _extract_str_keys(
    node: ast.AST,
    const_map: dict[str, list[tuple[int, str]]],
    seen: set[str] | None = None,
) -> list[tuple[int, str]]:
    lit = _literal_str(node)
    if lit is not None:
        return [(getattr(node, "lineno", 0), lit)]
    if isinstance(node, ast.Name):
        if seen is None:
            seen = set()
        if node.id in seen:
            return []
        seen = seen | {node.id}
        return list(const_map.get(node.id, ()))
    if isinstance(node, ast.JoinedStr):
        out: list[tuple[int, str]] = []
        for v in node.values:
            out.extend(_extract_str_keys(v, const_map, seen))
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _extract_str_keys(node.left, const_map, seen) + _extract_str_keys(
            node.right, const_map, seen
        )
    if isinstance(node, ast.IfExp):
        return _extract_str_keys(node.body, const_map, seen) + _extract_str_keys(
            node.orelse, const_map, seen
        )
    return []


def _extract_const_strings_from_rhs(
    node: ast.AST,
    const_map: dict[str, list[tuple[int, str]]],
) -> list[tuple[int, str]]:
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out: list[tuple[int, str]] = []
        for elt in node.elts:
            out.extend(_extract_str_keys(elt, const_map))
        return out
    return _extract_str_keys(node, const_map)


def _extract_dict_keys(
    node: ast.AST,
    const_map: dict[str, list[tuple[int, str]]],
    dict_vars: dict[str, list[ast.AST]],
    seen_vars: set[str] | None = None,
) -> list[tuple[int, str]]:
    if isinstance(node, ast.Dict):
        out: list[tuple[int, str]] = []
        for k, v in zip(node.keys, node.values):
            if k is None:
                out.extend(_extract_dict_keys(v, const_map, dict_vars, seen_vars))
            else:
                out.extend(_extract_str_keys(k, const_map))
        return out
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        out = []
        if node.args:
            out.extend(_extract_dict_keys(node.args[0], const_map, dict_vars, seen_vars))
        for kw in node.keywords:
            if kw.arg is None:
                out.extend(_extract_dict_keys(kw.value, const_map, dict_vars, seen_vars))
            else:
                out.append((getattr(kw, "lineno", getattr(node, "lineno", 0)), kw.arg))
        return out
    if isinstance(node, (ast.List, ast.Tuple)):
        out = []
        for elt in node.elts:
            if isinstance(elt, (ast.Tuple, ast.List)) and len(elt.elts) == 2:
                out.extend(_extract_str_keys(elt.elts[0], const_map))
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _extract_dict_keys(node.left, const_map, dict_vars, seen_vars) + _extract_dict_keys(
            node.right, const_map, dict_vars, seen_vars
        )
    if isinstance(node, ast.Name):
        if seen_vars is None:
            seen_vars = set()
        if node.id in seen_vars:
            return []
        seen_vars = seen_vars | {node.id}
        out = []
        for rhs in dict_vars.get(node.id, ()):
            out.extend(_extract_dict_keys(rhs, const_map, dict_vars, seen_vars))
        return out
    return []


def _collect_imports(tree: ast.AST) -> tuple[set[str], set[str], set[str], dict[str, int]]:
    os_aliases: set[str] = {"os"}
    environ_aliases: set[str] = set()
    env_func_aliases: set[str] = set()
    exec_env_aliases: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    os_aliases.add(alias.asname or "os")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name in ("environ", "environb"):
                    environ_aliases.add(local)
                elif alias.name in _OS_ENV_FUNCS:
                    env_func_aliases.add(local)
                elif alias.name in _OS_EXEC_ENV_POS:
                    exec_env_aliases[local] = _OS_EXEC_ENV_POS[alias.name]
    return os_aliases, environ_aliases, env_func_aliases, exec_env_aliases


def _is_direct_environ(node: ast.AST, os_aliases: set[str], environ_aliases: set[str]) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("environ", "environb"):
        return isinstance(node.value, ast.Name) and node.value.id in os_aliases
    return isinstance(node, ast.Name) and node.id in environ_aliases


def _node_references_env(
    node: ast.AST,
    os_aliases: set[str],
    environ_aliases: set[str],
    env_vars: set[str],
) -> bool:
    for sub in ast.walk(node):
        if _is_direct_environ(sub, os_aliases, environ_aliases):
            return True
        if isinstance(sub, ast.Name) and sub.id in env_vars:
            return True
    return False


def _expr_is_env_mapping(
    node: ast.AST,
    os_aliases: set[str],
    environ_aliases: set[str],
    env_vars: set[str],
) -> bool:
    if _is_direct_environ(node, os_aliases, environ_aliases):
        return True
    if isinstance(node, ast.Name) and node.id in env_vars:
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "copy":
            return _expr_is_env_mapping(node.func.value, os_aliases, environ_aliases, env_vars)
        if isinstance(node.func, ast.Name) and node.func.id == "dict" and node.args:
            return _expr_is_env_mapping(node.args[0], os_aliases, environ_aliases, env_vars)
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if k is None and _expr_is_env_mapping(v, os_aliases, environ_aliases, env_vars):
                return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _expr_is_env_mapping(
            node.left, os_aliases, environ_aliases, env_vars
        ) or _expr_is_env_mapping(node.right, os_aliases, environ_aliases, env_vars)
    if isinstance(node, ast.DictComp):
        for gen in node.generators:
            if _node_references_env(gen.iter, os_aliases, environ_aliases, env_vars):
                return True
    return False


def _iter_scope_nodes(root: ast.AST) -> list[ast.AST]:
    """Return AST nodes inside `root` without descending into nested FunctionDef/ClassDef."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(ast.iter_child_nodes(root))
    while stack:
        cur = stack.pop()
        out.append(cur)
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _call_env_arg_pos(
    call: ast.Call,
    os_aliases: set[str],
    exec_env_aliases: dict[str, int],
) -> int | None:
    if isinstance(call.func, ast.Attribute):
        if isinstance(call.func.value, ast.Name) and call.func.value.id in os_aliases:
            return _OS_EXEC_ENV_POS.get(call.func.attr)
    elif isinstance(call.func, ast.Name):
        return exec_env_aliases.get(call.func.id)
    return None


def _is_env_func_call(
    call: ast.Call,
    os_aliases: set[str],
    env_func_aliases: set[str],
) -> bool:
    if isinstance(call.func, ast.Attribute):
        return (
            isinstance(call.func.value, ast.Name)
            and call.func.value.id in os_aliases
            and call.func.attr in _OS_ENV_FUNCS
        )
    return isinstance(call.func, ast.Name) and call.func.id in env_func_aliases


def _analyze_scope_env_vars(
    scope_nodes: list[ast.AST],
    param_names: list[str],
    os_aliases: set[str],
    environ_aliases: set[str],
    exec_env_aliases: dict[str, int],
    parent_const_map: dict[str, list[tuple[int, str]]],
) -> tuple[set[str], dict[str, list[tuple[int, str]]], dict[str, list[ast.AST]], set[str]]:
    const_map: dict[str, list[tuple[int, str]]] = {k: list(v) for k, v in parent_const_map.items()}
    dict_vars: dict[str, list[ast.AST]] = {}
    env_vars: set[str] = {p for p in param_names if p in _ENV_PARAM_NAMES}
    env_params_used: set[str] = set(env_vars)

    for node in scope_nodes:
        if isinstance(node, ast.Assign):
            rhs_strs = _extract_const_strings_from_rhs(node.value, const_map)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    if rhs_strs:
                        const_map.setdefault(tgt.id, []).extend(rhs_strs)
                    dict_vars.setdefault(tgt.id, []).append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            rhs_strs = _extract_const_strings_from_rhs(node.value, const_map)
            if rhs_strs:
                const_map.setdefault(node.target.id, []).extend(rhs_strs)
            dict_vars.setdefault(node.target.id, []).append(node.value)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            iter_strs = _extract_const_strings_from_rhs(node.iter, const_map)
            if iter_strs:
                const_map.setdefault(node.target.id, []).extend(iter_strs)

    # Seed env_vars from `env=<var>` kwargs and os.execve/spawnve env args.
    for node in scope_nodes:
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "env" and isinstance(kw.value, ast.Name):
                    env_vars.add(kw.value.id)
            pos = _call_env_arg_pos(node, os_aliases, exec_env_aliases)
            if pos is not None and pos < len(node.args) and isinstance(node.args[pos], ast.Name):
                env_vars.add(node.args[pos].id)

    # Fixed-point propagate assignments from env mappings and param flow into env mappings.
    changed = True
    while changed:
        changed = False
        for node in scope_nodes:
            if isinstance(node, ast.Assign):
                if _expr_is_env_mapping(node.value, os_aliases, environ_aliases, env_vars):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id not in env_vars:
                            env_vars.add(tgt.id)
                            changed = True
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                if _expr_is_env_mapping(node.value, os_aliases, environ_aliases, env_vars):
                    if node.target.id not in env_vars:
                        env_vars.add(node.target.id)
                        changed = True
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
                if _expr_is_env_mapping(node.func.value, os_aliases, environ_aliases, env_vars):
                    if node.args and isinstance(node.args[0], ast.Name):
                        name = node.args[0].id
                        if name in param_names and name not in env_params_used:
                            env_params_used.add(name)
                            changed = True
                        if name not in env_vars:
                            env_vars.add(name)
                            changed = True
            elif isinstance(node, ast.For):
                # Detect `for k, v in param.items(): env[k] = v`
                if (
                    isinstance(node.iter, ast.Call)
                    and isinstance(node.iter.func, ast.Attribute)
                    and node.iter.func.attr == "items"
                    and isinstance(node.iter.func.value, ast.Name)
                    and node.iter.func.value.id in param_names
                ):
                    pname = node.iter.func.value.id
                    if pname not in env_params_used:
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Subscript) and _expr_is_env_mapping(
                                sub.value, os_aliases, environ_aliases, env_vars
                            ):
                                env_params_used.add(pname)
                                env_vars.add(pname)
                                changed = True
                                break

    for p in param_names:
        if p in env_vars:
            env_params_used.add(p)

    return env_vars, const_map, dict_vars, env_params_used


def _collect_helper_env_params(
    tree: ast.AST,
    os_aliases: set[str],
    environ_aliases: set[str],
    exec_env_aliases: dict[str, int],
    module_const_map: dict[str, list[tuple[int, str]]],
) -> dict[str, list[tuple[int, str]]]:
    helpers: dict[str, list[tuple[int, str]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_args = list(node.args.posonlyargs) + list(node.args.args)
            param_names = [a.arg for a in all_args] + [a.arg for a in node.args.kwonlyargs]
            scope_nodes = _iter_scope_nodes(node)
            _, _, _, env_params = _analyze_scope_env_vars(
                scope_nodes,
                param_names,
                os_aliases,
                environ_aliases,
                exec_env_aliases,
                module_const_map,
            )
            if not env_params:
                continue
            # Strip leading `self`/`cls` for method call positional indexing.
            pos_args = [a.arg for a in all_args]
            offset = 1 if pos_args and pos_args[0] in ("self", "cls") else 0
            entries: list[tuple[int, str]] = []
            for idx, pname in enumerate(pos_args):
                if pname in env_params:
                    entries.append((idx - offset, pname))
            for a in node.args.kwonlyargs:
                if a.arg in env_params:
                    entries.append((-1, a.arg))
            if entries:
                helpers.setdefault(node.name, []).extend(entries)
    return helpers


def scan_python_file(path: Path, rel: str, table_names: set[str]) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{rel}:0: unreadable file ({exc})"]
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno or 0}: syntax error in python file ({exc.msg})"]

    os_aliases, environ_aliases, env_func_aliases, exec_env_aliases = _collect_imports(tree)
    module_nodes = _iter_scope_nodes(tree)
    _, module_const_map, _, _ = _analyze_scope_env_vars(
        module_nodes, [], os_aliases, environ_aliases, exec_env_aliases, {}
    )
    helper_env_params = _collect_helper_env_params(
        tree, os_aliases, environ_aliases, exec_env_aliases, module_const_map
    )

    candidate_keys: list[tuple[int, str]] = []

    scopes: list[tuple[list[ast.AST], list[str]]] = [(module_nodes, [])]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pnames = (
                [a.arg for a in node.args.posonlyargs]
                + [a.arg for a in node.args.args]
                + [a.arg for a in node.args.kwonlyargs]
            )
            scopes.append((_iter_scope_nodes(node), pnames))
        elif isinstance(node, ast.ClassDef):
            scopes.append((_iter_scope_nodes(node), []))

    for scope_nodes, pnames in scopes:
        env_vars, const_map, dict_vars, _ = _analyze_scope_env_vars(
            scope_nodes,
            pnames,
            os_aliases,
            environ_aliases,
            exec_env_aliases,
            module_const_map,
        )

        # Any dict variable that flows into env (e.g. `d = {'QPK_X': '1'}; subprocess.run(..., env=d)`)
        for evar in sorted(env_vars):
            for rhs in dict_vars.get(evar, ()):
                candidate_keys.extend(_extract_dict_keys(rhs, const_map, dict_vars))

        for node in scope_nodes:
            # 1. Subscript on env mapping (`env['FOO']`, `env['FOO'] = '1'`, `del env['FOO']`)
            if isinstance(node, ast.Subscript) and _expr_is_env_mapping(
                node.value, os_aliases, environ_aliases, env_vars
            ):
                candidate_keys.extend(_extract_str_keys(node.slice, const_map))

            # 2. Membership check (`'FOO' in os.environ`, `'FOO' not in env`)
            elif isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators):
                    if isinstance(op, (ast.In, ast.NotIn)) and _expr_is_env_mapping(
                        comp, os_aliases, environ_aliases, env_vars
                    ):
                        candidate_keys.extend(_extract_str_keys(node.left, const_map))

            # 3. Dict merge / unpack deriving from env (`{**os.environ, 'FOO': '1'}`, `os.environ | {'FOO': '1'}`)
            elif isinstance(node, (ast.Dict, ast.BinOp)) and _expr_is_env_mapping(
                node, os_aliases, environ_aliases, env_vars
            ):
                candidate_keys.extend(_extract_dict_keys(node, const_map, dict_vars))

            # 3b. In-place union into env mapping (`env |= {'FOO': '1'}`)
            elif (
                isinstance(node, ast.AugAssign)
                and isinstance(node.op, ast.BitOr)
                and _expr_is_env_mapping(node.target, os_aliases, environ_aliases, env_vars)
            ):
                candidate_keys.extend(_extract_dict_keys(node.value, const_map, dict_vars))

            # 4. Calls: env mapping methods, os.getenv/putenv/unsetenv, dict(env, K=...), env=, execve, helpers
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and _expr_is_env_mapping(
                    node.func.value, os_aliases, environ_aliases, env_vars
                ):
                    if node.func.attr in _ENV_MAPPING_KEY_METHODS:
                        if node.args:
                            candidate_keys.extend(_extract_str_keys(node.args[0], const_map))
                        for kw in node.keywords:
                            if kw.arg == "key":
                                candidate_keys.extend(_extract_str_keys(kw.value, const_map))
                    elif node.func.attr == "update":
                        if node.args:
                            candidate_keys.extend(_extract_dict_keys(node.args[0], const_map, dict_vars))
                        for kw in node.keywords:
                            if kw.arg is None:
                                candidate_keys.extend(_extract_dict_keys(kw.value, const_map, dict_vars))
                            else:
                                candidate_keys.append((getattr(kw, "lineno", node.lineno), kw.arg))

                if _is_env_func_call(node, os_aliases, env_func_aliases):
                    if node.args:
                        candidate_keys.extend(_extract_str_keys(node.args[0], const_map))
                    for kw in node.keywords:
                        if kw.arg == "key":
                            candidate_keys.extend(_extract_str_keys(kw.value, const_map))

                if isinstance(node.func, ast.Name) and node.func.id == "dict" and _expr_is_env_mapping(
                    node, os_aliases, environ_aliases, env_vars
                ):
                    candidate_keys.extend(_extract_dict_keys(node, const_map, dict_vars))

                for kw in node.keywords:
                    if kw.arg == "env":
                        candidate_keys.extend(_extract_dict_keys(kw.value, const_map, dict_vars))

                exec_pos = _call_env_arg_pos(node, os_aliases, exec_env_aliases)
                if exec_pos is not None and exec_pos < len(node.args):
                    candidate_keys.extend(_extract_dict_keys(node.args[exec_pos], const_map, dict_vars))

                # `unittest.mock.patch.dict(os.environ, {'FOO': '1'}, BAR='2')` or `patch.dict('os.environ', ...)`
                if node.args and (
                    _expr_is_env_mapping(node.args[0], os_aliases, environ_aliases, env_vars)
                    or _literal_str(node.args[0]) in ("os.environ", "os.environb")
                ):
                    if len(node.args) >= 2:
                        candidate_keys.extend(_extract_dict_keys(node.args[1], const_map, dict_vars))
                    for kw in node.keywords:
                        if kw.arg is None:
                            candidate_keys.extend(_extract_dict_keys(kw.value, const_map, dict_vars))
                        elif kw.arg != "clear":
                            candidate_keys.append((getattr(kw, "lineno", node.lineno), kw.arg))

                callee_name: str | None = None
                if isinstance(node.func, ast.Name):
                    callee_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    callee_name = node.func.attr
                if callee_name and callee_name in helper_env_params:
                    for pos_idx, pname in helper_env_params[callee_name]:
                        if 0 <= pos_idx < len(node.args):
                            candidate_keys.extend(
                                _extract_dict_keys(node.args[pos_idx], const_map, dict_vars)
                            )
                        for kw in node.keywords:
                            if kw.arg == pname:
                                candidate_keys.extend(_extract_dict_keys(kw.value, const_map, dict_vars))

    findings: list[str] = []
    seen_findings: set[tuple[int, str]] = set()
    for lineno, raw in candidate_keys:
        for match in NAME_RE.finditer(raw):
            name = match.group(0)
            if not is_allowed(name, table_names):
                key = (lineno, name)
                if key not in seen_findings:
                    seen_findings.add(key)
                    findings.append(
                        f"{rel}:{lineno}: unknown env name '{name}' (not in qsenv.TABLE)"
                    )
    findings.sort()
    return findings


def scan_file(path: Path, rel: str, table_names: set[str]) -> list[str]:
    if path.suffix == ".py":
        return scan_python_file(path, rel, table_names)
    findings: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return [f"{rel}:0: unreadable file ({exc})"]
    for lineno, line in enumerate(text.splitlines(), 1):
        for match in NAME_RE.finditer(line):
            name = match.group(0)
            if not is_allowed(name, table_names):
                findings.append(
                    f"{rel}:{lineno}: unknown env name '{name}' (not in qsenv.TABLE)"
                )
    return findings


def iter_non_zig_files(repo_root: Path) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for single in SCAN_SINGLE_FILES:
        p = repo_root / single
        if not p.is_file():
            raise FileNotFoundError(f"missing scan file: {single}")
        out.append((p, single))
    for sub in SCAN_DIRS:
        base = repo_root / sub
        if not base.is_dir():
            raise FileNotFoundError(f"missing scan dir: {sub}")
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                d for d in dirnames if d not in (".git", ".zig-cache", "__pycache__", ".build")
            )
            for fname in sorted(filenames):
                if fname.endswith(SKIP_SUFFIXES):
                    continue
                if fname == "check-env-names.py":
                    continue
                p = Path(dirpath) / fname
                rel = p.relative_to(repo_root).as_posix()
                out.append((p, rel))
    return out


def run_self_test(table_names: set[str]) -> int:
    with tempfile.TemporaryDirectory(prefix="qs-env-names-selftest-") as td:
        root = Path(td)
        bad = root / "bad.sh"
        bad.write_text("#!/usr/bin/env bash\nQPK_DEVICEX=foo\n", encoding="utf-8")
        bad_findings = scan_file(bad, "bad.sh", table_names)
        if not any("QPK_DEVICEX" in f for f in bad_findings):
            print("FAIL self-test: QPK_DEVICEX was not caught", file=sys.stderr)
            return 1

        good = root / "good.sh"
        good.write_text("#!/usr/bin/env bash\nQPK_DEVICE=apple-m5\n", encoding="utf-8")
        good_findings = scan_file(good, "good.sh", table_names)
        if good_findings:
            print(f"FAIL self-test: valid QPK_DEVICE rejected: {good_findings}", file=sys.stderr)
            return 1

        # Python macro/non-env strings must pass without false positives.
        good_py = root / "good.py"
        good_py.write_text(
            "import os, re, subprocess\n"
            "MACROS = {'QS_STATIC_ASSERT', 'QS_FUNC', 'QS_DEVICE', 'QS_FORCEINLINE', 'QS_STATIC_CONSTEXPR', 'QS_GREEDY_ARGMAX_'}\n"
            "PAT = re.compile(r'\\bQS_GREEDY_ARGMAX_REDUCE_TG256\\b')\n"
            "NOTE = 'QPK_NON_ENV_DOCSTRING_TOKEN'\n"
            "val = os.environ.get('QUICKSILVER_LIB')\n"
            "env = dict({k: v for k, v in os.environ.items()}, QUICKSILVER_MATH_ORDER='mlx')\n"
            "subprocess.run(['true'], env={'QUICKPACK_HOME': '/tmp'})\n",
            encoding="utf-8",
        )
        good_py_findings = scan_file(good_py, "good.py", table_names)
        if good_py_findings:
            print(f"FAIL self-test: valid Python macro strings or table env vars rejected: {good_py_findings}", file=sys.stderr)
            return 1

        # Python env reads/writes of unknown names must fail across all env access forms.
        bad_py_cases = [
            ("macro_in_env", "import os\n_ = os.environ.get('QS_STATIC_ASSERT')\n", "QS_STATIC_ASSERT"),
            ("sub", "import os\n_ = os.environ['QPK_BOGUS_SUB']\n", "QPK_BOGUS_SUB"),
            ("set", "import os\nos.environ['QPK_BOGUS_SET'] = '1'\n", "QPK_BOGUS_SET"),
            ("del", "import os\ndel os.environ['QPK_BOGUS_DEL']\n", "QPK_BOGUS_DEL"),
            ("get", "import os\n_ = os.environ.get('QPK_BOGUS_GET')\n", "QPK_BOGUS_GET"),
            ("pop", "import os\nos.environ.pop('QPK_BOGUS_POP', None)\n", "QPK_BOGUS_POP"),
            ("setdefault", "import os\nos.environ.setdefault('QPK_BOGUS_DEF', '1')\n", "QPK_BOGUS_DEF"),
            ("update_dict", "import os\nos.environ.update({'QPK_BOGUS_UPD': '1'})\n", "QPK_BOGUS_UPD"),
            ("update_kw", "import os\nos.environ.update(QPK_BOGUS_KW='1')\n", "QPK_BOGUS_KW"),
            ("update_pair", "import os\nos.environ.update([('QPK_BOGUS_PAIR', '1')])\n", "QPK_BOGUS_PAIR"),
            ("in_check", "import os\n_ = 'QPK_BOGUS_IN' in os.environ\n", "QPK_BOGUS_IN"),
            ("environb", "import os\n_ = os.environb[b'QPK_BOGUS_BYTES']\n", "QPK_BOGUS_BYTES"),
            ("getenv", "import os\n_ = os.getenv('QPK_BOGUS_GETENV')\n", "QPK_BOGUS_GETENV"),
            ("putenv", "import os\nos.putenv('QPK_BOGUS_PUTENV', '1')\n", "QPK_BOGUS_PUTENV"),
            ("unsetenv", "import os\nos.unsetenv('QPK_BOGUS_UNSETENV')\n", "QPK_BOGUS_UNSETENV"),
            ("alias_import", "from os import environ as E, getenv as g\n_ = E['QPK_BOGUS_E']\n_ = g('QPK_BOGUS_G')\n", "QPK_BOGUS_E"),
            ("alias_getenv", "from os import getenv as g\n_ = g('QPK_BOGUS_G')\n", "QPK_BOGUS_G"),
            ("os_alias", "import os as _os\n_ = _os.environ.get('QPK_BOGUS_OSALIAS')\n", "QPK_BOGUS_OSALIAS"),
            ("subproc_lit", "import subprocess\nsubprocess.run(['true'], env={'QPK_BOGUS_SUBPROC': '1'})\n", "QPK_BOGUS_SUBPROC"),
            ("copy_mut", "import os, subprocess\ne = os.environ.copy()\ne['QPK_BOGUS_COPY'] = '1'\nsubprocess.run(['true'], env=e)\n", "QPK_BOGUS_COPY"),
            ("dict_kw", "import os\ne = dict({k: v for k, v in os.environ.items()}, QPK_BOGUS_DICTKW='1')\n", "QPK_BOGUS_DICTKW"),
            ("unpack", "import os\ne = {**os.environ, 'QPK_BOGUS_UNPACK': '1'}\n", "QPK_BOGUS_UNPACK"),
            ("bitor", "import os\ne = os.environ | {'QPK_BOGUS_PIPE': '1'}\n", "QPK_BOGUS_PIPE"),
            ("var_dict", "import subprocess\nd = {'QPK_BOGUS_VAR': '1'}\nsubprocess.run(['true'], env=d)\n", "QPK_BOGUS_VAR"),
            ("const_key", "import os\nK = 'QPK_BOGUS_CONST'\n_ = os.environ.get(K)\n", "QPK_BOGUS_CONST"),
            (
                "helper_fwd",
                "import os, subprocess\n"
                "def _run(env_overrides):\n"
                "    e = os.environ.copy()\n"
                "    e.update(env_overrides)\n"
                "    return subprocess.run(['true'], env=e)\n"
                "_run({'QPK_BOGUS_FWD': '1'})\n",
                "QPK_BOGUS_FWD",
            ),
            ("execve", "import os\nos.execve('/bin/true', ['true'], {'QPK_BOGUS_EXEC': '1'})\n", "QPK_BOGUS_EXEC"),
            ("ior", "import os\ne = os.environ.copy()\ne |= {'QPK_BOGUS_IOR': '1'}\n", "QPK_BOGUS_IOR"),
            ("patch_dict", "import os\nfrom unittest.mock import patch\npatch.dict(os.environ, {'QPK_BOGUS_PATCH': '1'})\n", "QPK_BOGUS_PATCH"),
            ("patch_dict_str", "from unittest.mock import patch\npatch.dict('os.environ', QPK_BOGUS_PATCHKW='1')\n", "QPK_BOGUS_PATCHKW"),
            (
                "method_fwd",
                "import os, subprocess\n"
                "class T:\n"
                "    def _run(self, cwd, env_overrides):\n"
                "        e = os.environ.copy()\n"
                "        for k, v in env_overrides.items():\n"
                "            e[k] = v\n"
                "        return subprocess.run(['true'], cwd=cwd, env=e)\n"
                "    def test(self):\n"
                "        self._run('.', {'QPK_BOGUS_METHOD': '1'})\n",
                "QPK_BOGUS_METHOD",
            ),
        ]
        for label, src, expected in bad_py_cases:
            p = root / f"bad_{label}.py"
            p.write_text(src, encoding="utf-8")
            findings = scan_file(p, p.name, table_names)
            if not any(expected in f for f in findings):
                print(f"FAIL self-test ({label}): {expected} was not caught (got {findings})", file=sys.stderr)
                return 1

        # SyntaxError in a Python file must fail closed.
        syntax_bad = root / "syntax_bad.py"
        syntax_bad.write_text("def broken(:\n", encoding="utf-8")
        syntax_findings = scan_file(syntax_bad, "syntax_bad.py", table_names)
        if not syntax_findings:
            print("FAIL self-test: Python SyntaxError did not fail closed", file=sys.stderr)
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names-exe", required=True, help="Path to qsenv-gen-docs binary")
    ap.add_argument("--repo-root", default=".", help="Repository root to scan")
    ap.add_argument("--self-test", action="store_true", help="Run negative/positive fixture self-test")
    args = ap.parse_args()

    table_names = load_table_names(args.names_exe)
    if args.self_test:
        rc = run_self_test(table_names)
        if rc != 0:
            return rc

    repo_root = Path(args.repo_root).resolve()
    findings: list[str] = []
    try:
        files_to_scan = iter_non_zig_files(repo_root)
    except FileNotFoundError as exc:
        print(f"check-env-names: FAIL ({exc})", file=sys.stderr)
        return 1
    for path, rel in files_to_scan:
        findings.extend(scan_file(path, rel, table_names))

    if findings:
        for line in findings:
            print(line, file=sys.stderr)
        print(f"check-env-names: FAIL ({len(findings)} unknown env name(s))", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
