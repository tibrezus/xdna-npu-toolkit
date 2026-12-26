"""#176 part 2: fused activation epilogue codegen + measurement helpers + decision.

Device-free: exercises the source patch functions on synthetic mm.cc /
whole_array.py text (the real toolchain sources only exist on the NPU host),
the pure statistics/cosine/activation helpers, and pins the recorded decision
(not adopted) so an unrecorded adoption fails here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "iron" / "designs"))

import build_fused_epilogue as bfe  # noqa: E402
import measure_fused_epilogue as mfe  # noqa: E402


def _synthetic_mm() -> str:
    stores = []
    for i in range(16):
        stores.append(f"          aie::store_v(pC1, C{i:02d}.template to_vector<T_out>());")
        stores.append(
            "          aie::store_v(pC2,\n"
            f"                       aie::transpose(C{i:02d}.template to_vector<T_out>(), r, t));")
    body = "\n".join(stores)
    return (
        '#include "zero.cc"\n'
        "// other kernels\n"
        "static inline void matmul_vectorized_2x2_mmul() {\n"
        "  aie::store_v(pC1, C00.template to_vector<T_out>());\n"
        "}\n"
        + bfe._OLD_4X4_SIG + "\n"
        + body + "\n"
        "}\n"
        "\n#ifdef B_COL_MAJ\n"
        'extern "C" {}\n'
        '} // extern "C"\n'
    )


def test_fuse_kernel_source_is_identity_for_unfused():
    src = _synthetic_mm()
    assert bfe.fuse_kernel_source(src, "unfused") == src


def test_fuse_kernel_source_wraps_only_the_4x4_stores_and_adds_the_epi_entry():
    src = _synthetic_mm()
    out = bfe.fuse_kernel_source(src, "gelu")
    assert out.count("maybe_epi<EPI>(") == bfe.STORES == 32
    assert out.count("fused_epilogue(") >= 1
    assert "matmul_epi_bf16_bf16" in out and "bool EPI = false" in out
    assert "EPILOGUE_GELU" in out and "#include <lut_based_ops.h>" in out
    # the 2x2 body is NOT wrapped (it has no EPI template parameter)
    two_by_two = out.split("matmul_vectorized_2x2_mmul()")[1].split("}")[0]
    assert "maybe_epi" not in two_by_two
    assert "aie::store_v(pC1, maybe_epi<EPI>" in out
    assert "aie::transpose(maybe_epi<EPI>(" in out
    # silu and gelu are different epilogue bodies
    silu = bfe.fuse_kernel_source(src, "silu")
    assert "EPILOGUE_SILU" in silu and silu != out


def test_fuse_kernel_source_rejects_bad_inputs():
    src = _synthetic_mm()
    for bad in ("relu", ""):
        try:
            bfe.fuse_kernel_source(src, bad)
        except ValueError as e:
            assert "unknown variant" in str(e)
        else:
            raise AssertionError(bad)
    try:
        bfe.fuse_kernel_source(src.replace('#include "zero.cc"', ""), "silu")
    except ValueError as e:
        assert "zero.cc" in str(e)
    else:
        raise AssertionError("missing anchor accepted")
    # drop one executable store line: the patch must refuse the drift
    broken = src.replace(
        "          aie::store_v(pC1, C00.template to_vector<T_out>());\n", "", 1)
    assert broken != src
    try:
        bfe.fuse_kernel_source(broken, "silu")
    except ValueError as e:
        assert "store_v" in str(e)
    else:
        raise AssertionError("wrong store count accepted")


def test_patch_emitter_source_peels_the_last_k_tile():
    src = ("def f():\n" + bfe._EMITTER_FUNC_OLD + "\n"
           + bfe._EMITTER_LOOP_OLD + "\n    pass\n")
    out = bfe.patch_emitter_source(src, 6)
    assert "matmul_epi = external_func(" in out
    assert out.count("matmul_epi(elem_in_a, elem_in_b, elem_out)") == 1
    assert out.count("matmul(elem_in_a, elem_in_b, elem_out)") == 5
    assert "for _ in range_(K // k)" not in out
    # the epi call is LAST in the unrolled sequence
    assert out.rindex("matmul_epi(elem_in_a") > out.rindex(
        "matmul(elem_in_a, elem_in_b, elem_out)")
    one = bfe.patch_emitter_source(src, 1)
    assert one.count("matmul(elem_in_a, elem_in_b, elem_out)") == 0
    assert one.count("matmul_epi(elem_in_a, elem_in_b, elem_out)") == 1


def test_patch_emitter_source_is_loud_on_drift_and_bad_k_tiles():
    src = "def f():\n" + bfe._EMITTER_FUNC_OLD + "\n" + bfe._EMITTER_LOOP_OLD
    for k in (0, -1):
        try:
            bfe.patch_emitter_source(src, k)
        except ValueError:
            pass
        else:
            raise AssertionError(f"k_tiles={k} accepted")
    try:
        bfe.patch_emitter_source(img := "unrelated", 1)
    except ValueError as e:
        assert "no longer contains" in str(e)
    else:
        raise AssertionError(f"unrelated emitter accepted: {img}")


def test_measurement_helpers():
    stats = mfe.summarize([3.0, 1.0, 4.0, 2.0])
    assert stats == {"n": 4, "min": 1.0, "median": 2.5, "mean": 2.5,
                     "max": 4.0, "p25": 2.0, "p75": 4.0}
    assert abs(mfe.cosine([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-12
    assert mfe.cosine([0, 0], [1, 0]) == 0.0
    x = np.array([1.0, 2.0, -1.0], dtype=np.float32)
    assert mfe.act(x.astype(ml_dtypes.bfloat16), "unfused").dtype == ml_dtypes.bfloat16
    si = mfe.act(x.astype(ml_dtypes.bfloat16), "silu").astype(np.float32)
    assert abs(float(si[0]) - 0.73106) < 0.01
    ge = mfe.act(x.astype(ml_dtypes.bfloat16), "gelu").astype(np.float32)
    assert abs(float(ge[0]) - 0.84134) < 0.01


def test_the_record_pins_the_decision_and_the_evaluation():
    rec = (ROOT / "iron" / "results" / "fused-epilogue-measurements.md").read_text()
    assert "Decision: NOT adopted" in rec
    for fact in ("M=4096, K=384, N=1536", "64x64x32", "60 samples",
                 "round-robin interleaved", "one session", "#156",
                 "9.347", "9.281", "8.436", "10.781", "0.999905",
                 "accelerator-dtypes.md", "npu_geometry.py", "NPU_BATCH = 64"):
        assert fact in rec, f"record lost fact: {fact!r}"
    # the decision guard: the shipped compiler still uses stock mm.cc
    compile_py = (ROOT / "engine" / "compile.py").read_text()
    assert "EPILOGUE" not in compile_py and "matmul_epi" not in compile_py
    assert '"mm.cc"' in compile_py


def test_the_record_records_the_silu_correction_with_the_old_claim_visible():
    rec = (ROOT / "iron" / "results" / "fused-epilogue-measurements.md").read_text()
    flat = " ".join(rec.split())
    assert 'no shipped model uses SiLU' in flat
    assert "was false" in flat
    assert "Qwen3-Embedding-0.6B" in flat and "serve/qwen_forward.py" in flat
