#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-test for scripts/check-kernel-owners.py (#922 PR 0).

Plants every existing helper spelling from the class map (elem, ops, llm, nax, formats)
and verifies the ratchet catches each one, catches E2 hash tampering, catches illegal
`*_turbonax` calls outside CTRL_FIDELITY-backed groups, and accepts kernel entries.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile

SCRIPT = pathlib.Path(__file__).resolve().parent / "check-kernel-owners.py"
spec = importlib.util.spec_from_file_location("check_kernel_owners", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mod)


def make_fixture(tmp: pathlib.Path, rel: str, content: str) -> None:
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def main() -> int:
    # 1. Every helper spelling from paths.tsv must be caught when its family is enabled.
    planted_cases = [
        ("e2m1", "packages/groups/nax_bf16/kernels/x.qkh.hpp", "inline float qs_fmt_e2m1_to_f32(uint nib) { return 0.0f; }\n"),
        ("e8m0", "packages/groups/nax_int8/kernels/x.qkh.hpp", "inline float qs_mxfp4_e8m0_to_sw_x4(uint e) { return 0.0f; }\n"),
        ("e4m3", "packages/groups/ops/kernels/x.qk.hpp", "inline float decode_e4m3_local(uchar b) { return 0.0f; }\n"),
        ("e5m2", "packages/groups/formats/kernels/x.qk.hpp", "inline float qs_fmt_decode_fp8_e5m2_scalar(uchar b) { return 0.0f; }\n"),
        ("fp8", "packages/groups/elem/kernels/x.qk.hpp", "inline uchar encode_fp8_copy(float v) { return 0; }\n"),
        ("mxfp4", "packages/groups/nax_bf16/kernels/x.qkh.hpp", "inline float qs_fmt_mxfp4_scale_nib_f32(uint a) { return 0.0f; }\n"),
        ("pack_e4", "packages/groups/elem/kernels/x.qk.hpp", "inline uchar qs_pack_e4(float x) { return 0; }\n"),
        ("unpack_e4", "packages/groups/elem/kernels/x.qk.hpp", "inline float qs_unpack_e4(uchar x) { return 0.0f; }\n"),
        ("round4", "packages/groups/elem/kernels/x.qk.hpp", "inline float qs_round4(float x) { return 0.0f; }\n"),
        ("sigmoid", "packages/groups/elem/kernels/x.qk.hpp", "inline float qs_safe_sigmoid(float x) { return 0.0f; }\n"),
        ("sigmoid", "packages/groups/ops/kernels/x.qk.hpp", "inline float qs_ops_safe_sigmoid(float x) { return 0.0f; }\n"),
        ("silu", "packages/groups/ops/kernels/x.qk.hpp", "inline float local_silu_f32(float x) { return x; }\n"),
        ("swiglu", "packages/groups/llm/kernels/x.qk.hpp", "inline float local_swiglu(float g, float u) { return g * u; }\n"),
        ("gelu", "packages/groups/llm/kernels/x.qk.hpp", "inline float local_gelu_approx(float x) { return x; }\n"),
        ("sort_key", "packages/groups/elem/kernels/x.qk.hpp", "inline uint qs_float_to_sort_key(float v) { return 0u; }\n"),
        ("argmax", "packages/groups/elem/kernels/x.qk.hpp", "#define LOCAL_ARGMAX_STEP(a, b) ((a) > (b))\n"),
        ("topk", "packages/groups/llm/kernels/x.qk.hpp", "inline bool local_topk_better(float a, float b) { return a > b; }\n"),
        ("to_bf16", "src/cuda/x.cu", "__device__ unsigned short local_to_bf16(float x) { return 0; }\n"),
        ("to_i8", "packages/groups/nax_int8/kernels/x.qkh.hpp", "inline char qs_mxfp4_byte_to_i8x2(uchar b) { return 0; }\n"),
        ("levels", "packages/groups/elem/kernels/x.qk.hpp", "constant float qs_levels[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};\n"),
    ]
    for fam, rel, code in planted_cases:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            make_fixture(root, rel, code)
            errs = mod.check_repo(root, enabled_families=(fam,), e2_hashes={}, check_e2=False, require_ctrl_tsv=False)
            assert any(f"NAME-BAN[{fam}]" in e for e in errs), f"missed planted {fam} in {rel}: {errs}"

    # 2a. Exempt kernel entry that DOES call its qs_kernel.h owner passes.
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(
            root,
            "packages/groups/ops/kernels/k.qk.hpp",
            "kernel void qs_sigmoid_mlx_bf16(device float* x [[buffer(0)]]) { x[0] = qs_sigmoid_mlx_f32(x[0]); }\n"
            "QS_KERNEL qs_argmax_axis_f32(QS_BUF_OUT(float, y, 0)) { QS_GREEDY_ARGMAX_REDUCE_TG256(a, b, c, d, e, f); }\n",
        )
        errs = mod.check_repo(root, enabled_families=mod.ALL_FAMILIES, e2_hashes={}, check_e2=False, require_ctrl_tsv=False)
        assert not errs, f"exempt kernel entries calling K owners should pass: {errs}"

    # 2b. Exempt kernel entry that does NOT call a K owner of its family fails (Design §7).
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(
            root,
            "packages/groups/ops/kernels/k_bad.qk.hpp",
            "kernel void qs_sigmoid_mlx_bf16(device float* x [[buffer(0)]]) { x[0] = 1.0f / (1.0f + exp(-x[0])); }\n"
            "QS_KERNEL qs_argmax_axis_f32(QS_BUF_OUT(float, y, 0)) { y[0] = 0.0f; }\n",
        )
        errs = mod.check_repo(root, enabled_families=("sigmoid", "argmax"), e2_hashes={}, check_e2=False, require_ctrl_tsv=False)
        assert any("EXEMPT-ENTRY-NO-K-OWNER[sigmoid]" in e for e in errs), f"missing sigmoid K-owner failure: {errs}"
        assert any("EXEMPT-ENTRY-NO-K-OWNER[argmax]" in e for e in errs), f"missing argmax K-owner failure: {errs}"

    # 3. Owner header (`qs_kernel.h`) and E1 reference tree are exempt; `qs_rope_math.h` is exempt
    #    ONLY for `to_bf16` (other families inside `qs_rope_math.h` and all other headers under
    #    `packages/groups/common/include/` still fail).
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(root, mod.OWNER_HEADER, "inline float qs_safe_sigmoid(float x) { return x; }\n")
        make_fixture(root, "packages/groups/common/include/qs_rope_math.h", "inline bfloat qs_rope_df_to_bf16(float x) { return bfloat(x); }\n")
        make_fixture(root, "packages/groups/qwen4/reference/ref.metal", "inline float qs_safe_sigmoid(float x) { return x; }\n")
        errs = mod.check_repo(root, enabled_families=mod.ALL_FAMILIES, e2_hashes={}, check_e2=False, require_ctrl_tsv=False)
        assert not errs, f"owner headers and E1 must be exempt: {errs}"
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(root, "packages/groups/common/include/qs_rope_math.h", "inline float rogue_sigmoid(float x) { return x; }\n")
        errs = mod.check_repo(root, enabled_families=mod.ALL_FAMILIES, e2_hashes={}, check_e2=False, require_ctrl_tsv=False)
        assert any("NAME-BAN[sigmoid]" in e for e in errs), f"qs_rope_math.h must still be checked for non-to_bf16 families: {errs}"
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(root, "packages/groups/common/include/other_helper.h", "inline bfloat rogue_to_bf16(float x) { return bfloat(x); }\n")
        errs = mod.check_repo(root, enabled_families=("to_bf16",), e2_hashes={}, check_e2=False, require_ctrl_tsv=False)
        assert any("NAME-BAN[to_bf16]" in e for e in errs), f"non-owner header under common/include must be checked: {errs}"

    # 4. E2 hash tampering fails.
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(root, "packages/groups/nax/kernels/qs_mlx_nax_qmm.metal", "// tampered\n")
        errs = mod.check_repo(
            root,
            enabled_families=(),
            e2_hashes={"packages/groups/nax/kernels/qs_mlx_nax_qmm.metal": "0" * 64},
            check_e2=True,
            require_ctrl_tsv=False,
        )
        assert any("E2-HASH" in e for e in errs), f"E2 tamper not caught: {errs}"

    # 5. `_turbonax` policy parses CTRL_FIDELITY.tsv: missing TSV fails closed, unreferenced
    #    files (even under fusion/) fail, bogus IDs fail, active CTRL IDs pass.
    ctrl_tsv_sample = (
        "family\tkey\tbytes\tctrl_sha\n"
        "Apple M5 Max;macos=27\tDRF-04/test_norm\t64\t" + ("0" * 64) + "\n"
    )
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(root, "packages/groups/elem/kernels/bad.qk.hpp", "kernel void k() { float y = qs_silu_turbonax(1.0f); }\n")
        errs = mod.check_repo(root, enabled_families=(), e2_hashes={}, check_e2=False, require_ctrl_tsv=True)
        assert any("CTRL-TSV-MISSING" in e for e in errs), f"missing CTRL TSV did not fail closed: {errs}"
        assert any("POLICY-TURBONAX" in e for e in errs), f"_turbonax policy leak not caught: {errs}"

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(root, mod.CTRL_FIDELITY_PATH, ctrl_tsv_sample)
        make_fixture(root, "packages/groups/fusion/kernels/no_ctrl.qkh.hpp", "// FAKE-99\nkernel void k() { float y = qs_silu_turbonax(1.0f); }\n")
        errs = mod.check_repo(root, enabled_families=(), e2_hashes={}, check_e2=False, require_ctrl_tsv=True)
        assert any("POLICY-TURBONAX" in e for e in errs), f"_turbonax without real CTRL ID should fail even in fusion/: {errs}"

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        make_fixture(root, mod.CTRL_FIDELITY_PATH, ctrl_tsv_sample)
        make_fixture(root, "packages/groups/fusion/kernels/ok.qkh.hpp", "// DRF-04 epilogue\nkernel void k() { float y = qs_silu_turbonax(1.0f); }\n")
        errs = mod.check_repo(root, enabled_families=(), e2_hashes={}, check_e2=False, require_ctrl_tsv=True)
        assert not errs, f"_turbonax with active CTRL_FIDELITY.tsv ID should pass: {errs}"

    # 6. All 19 families are enabled, and live repository passes with pinned E2 hashes and live CTRL_FIDELITY.tsv.
    assert set(mod.ENABLED_FAMILIES) == set(mod.ALL_FAMILIES), (
        f"expected all families enabled: missing {set(mod.ALL_FAMILIES) - set(mod.ENABLED_FAMILIES)}"
    )
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    live_errs = mod.check_repo(repo_root)
    assert not live_errs, f"live repo check failed: {live_errs}"

    print(f"test-check-kernel-owners: PASS ({len(planted_cases)} planted spellings + 7 policy/exempt checks + live repo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
