"""#154: the durable facts behind "no fused-attention route is adopted".

The on-device numbers live in iron/results/fused-attention-bound-measurements.md
(device timing is CI-only by policy, so it never runs here). What is pinned here are
the DECISION FACTS that carry the verdict and hold with no hardware: the arithmetic
that bounds each route, and the structural reason the obvious dtype fix is a no-op.

Every test asserts its NEGATIVE control too (the repo rule: a test that cannot tell
correct from broken is itself the defect). Shapes come from the frozen
serve/qwen_forward.py constants so a drift in EITHER file breaks the pin.
"""
from __future__ import annotations
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
QWEN = ROOT / "serve/qwen_forward.py"


def _qwen_geom():
    """H, NL, NQ, NKV, HD from the frozen forward's own constants line, plus the
    benchmark's B,S (serve/qwen_forward.py forward + serve/bench_qwen.py both use 64)."""
    src = QWEN.read_text(encoding="utf-8")
    m = re.search(r"^H = (\d+); NL = (\d+); NQ = (\d+); NKV = (\d+); HD = (\d+)", src, re.M)
    assert m, "the frozen geometry line moved -- update this reader before trusting any shape arithmetic"
    H, NL, NQ, NKV, HD = (int(g) for g in m.groups())
    return dict(B=64, S=64, NQ=NQ, NKV=NKV, HD=HD, NL=NL, rep=NQ // NKV)


def _mmul(M, K, N):
    return M * K * N


def _dma_bytes(M, K, N):
    # bf16: read A and B, write C once
    return (M * K + K * N + M * N) * 2


def test_scores_alone_is_15_and_the_span_is_30():
    """Sec.6 of the capability doc says "15.0 GMAC per forward" for the attention
    matmul. That is `q @ k^T` ALONE; the span is TWO same-class matmuls (scores +
    `attn @ v`). #154 corrects the figure in place."""
    g = _qwen_geom()
    # one zero-waste unit is per (batch, kv-head): the rep query heads concatenate on M
    unit = _mmul(g["rep"] * g["S"], g["HD"], g["S"])
    scores = unit * g["B"] * g["NKV"] * g["NL"]
    span = 2 * scores
    assert abs(scores / 1e9 - 15.0) < 0.1, scores
    assert abs(span / 1e9 - 30.1) < 0.2, span
    # NEGATIVE control: counting ONE matmul gives 15, so a doc that says the SPAN
    # is 15.0 is under-counting by exactly a factor of 2 -- not a rounding artefact.
    assert span / scores == 2


def test_route_a_break_even_is_below_the_measured_dispatch_floor():
    """Route A = one device exec per attention unit. Its break-even per job is the
    HOST span divided by the JOB COUNT. The measured amortized floor on this box is
    ~100 us/job (0.0978 -> 0.1005 from n=512 to n=2048, i.e. flat), so the bound
    depends on job COUNT, not kernel quality. Pinned device-free: the job count
    and the resulting inequality, read off the frozen geometry.
    """
    g = _qwen_geom()
    jobs = 2 * g["B"] * g["NKV"] * g["NL"]            # both matmuls, per (b,kvh) unit
    assert jobs == 28672
    HOST_MS_RANGE = (394.0, 474.0)   # named in-situ span and Sec.6's single-run figure
    break_even_us = [h * 1000 / jobs for h in HOST_MS_RANGE]
    assert all(13.0 < be < 20.0 for be in break_even_us), break_even_us
    FLOOR_US = 100.0                                  # measured amortized dispatch floor
    assert all(FLOOR_US / be > 5.0 for be in break_even_us)   # 6-7x over, before any arithmetic
    # dispatch-only forward cost already exceeds the host baseline
    assert jobs * FLOOR_US / 1e6 > 2 * HOST_MS_RANGE[0] / 1e3
    # NEGATIVE control: the bound is JOB-COUNT driven. 8x fewer jobs (one unit per
    # (b,kvh) per MATMUL rather than 512 tiny ones) clears the floor.
    fat = jobs // 8
    assert HOST_MS_RANGE[1] * 1000 / fat > FLOOR_US, "control vacuous: floor would bind anyway"


def test_flatten_waste_is_exactly_nkv_and_holes_are_garbage():
    """Route B flattens one sequence's scores into [NQ*S, HD] @ [HD, NKV*S] with a
    BLOCK-DIAGONAL B (GQA merged). That pays exactly NKV times the useful work, and
    the off-diagonal blocks are NOT usable values -- they must be discarded, which
    is host-side work the NPU route still pays."""
    g = _qwen_geom()
    S, NQ, NKV, HD, rep = g["S"], g["NQ"], g["NKV"], g["HD"], g["rep"]
    flat = _mmul(NQ * S, HD, NKV * S)                       # == rb_s, 67.1 MMUL/call
    useful = NQ * _mmul(S, HD, S)                           # per (b, layer): 8.4 MMUL
    assert flat % useful == 0 and flat // useful == NKV, (flat, useful)
    # the holes are structurally required: B's columns for kv-head h are shared by
    # rep query heads, so A's rows for kv-head h MUST NOT see kv-head h'!=h columns.
    rng = np.random.default_rng(7)
    A = rng.standard_normal((NQ * S, HD))
    Bd = np.zeros((HD, NKV * S))
    for h in range(NKV):
        Bd[:, h * S:(h + 1) * S] = rng.standard_normal((HD, S))
    C = A @ Bd          # the flatten's real output: every cell is COMPUTED...
    # ...and (NKV-1)/NKV of it is garbage: row-block r (query rows of kv-head r//rep)
    # may only keep column-block r//rep. The other NKV-1 blocks per row-block are
    # computed and must be discarded -- that IS the 8x, and it is host-side work the
    # NPU route still pays.
    # enumerate independently: row-block r keeps ONLY column-block r//rep
    kept = sum(1 for r in range(NQ) for c in range(NKV) if c == r // rep)
    assert kept == NQ and kept * NKV == NQ * NKV, (kept, NQ, NKV)
    # diagonal blocks reproduce the useful scores; an off-diagonal block is a DIFFERENT
    # kv-head's product, so it is present in C yet unusable.
    q0 = A[0:S]
    diag = q0 @ Bd[:, 0:S]
    off = q0 @ Bd[:, S:2 * S]
    assert np.abs(C[0:S, 0:S] - diag).max() < 1e-9, "C's diagonal is not the useful score"
    assert np.abs(C[0:S, S:2 * S] - off).max() < 1e-9, "C carries the hole blocks as computed"
    assert np.abs(off - diag).max() > 1e-2
    # NEGATIVE control: waste 1 IS achievable, but only with NKV SEPARATE GEMMs of
    # N=S (no holes) -- i.e. exactly route A's job count. Merging them into one
    # instruction stream forces N = NKV*S, and the NKV-1 hole blocks per row-block
    # are computed and thrown away. So the 8x is structural, not a counting artefact.
    no_holes = _mmul(rep * S, HD, S) * NKV       # NKV GEMMs of [rep*S,HD]@[HD,S] per (b, layer)
    assert no_holes // useful == 1, (no_holes, useful)
    assert flat // no_holes == NKV, (flat, no_holes)


def test_attention_spans_are_dma_limited_vs_production_gemms():
    """The generalizable bound: MMUL per DMA byte. The production GEMMs that DO
    amortize sit at ~323; the attention shapes sit at 16-47. Fusion cannot change
    this ratio -- only bigger tiles / fewer calls can."""
    attn = [(128, 128, 64), (1024, 128, 512), (1024, 512, 128)]
    prod = (4096, 3072, 1024)                                  # qkv, Sec.6's 590 GOP/s anchor
    ia = [_mmul(*s) / _dma_bytes(*s) for s in attn]
    ip = _mmul(*prod) / _dma_bytes(*prod)
    assert max(ia) < ip / 4, (ia, ip)
    # NEGATIVE control: the ordering is not an artefact of picking a big prod GEMM
    # -- the SAME attention shape class with K and N both at 8192 clears the band.
    assert _mmul(1024, 8192, 8192) / _dma_bytes(1024, 8192, 8192) > ip / 2


def test_the_float_cast_at_the_scores_matmul_is_a_no_op():
    """The record's "9.3 % in fp32" invites deleting `.float()`. It changes NOTHING:
    apply_rope multiplies by `_rope_cos_sin`'s float32 cos/sin, so q and k are ALREADY
    float32 at the matmul. This is why a "does the output change?" check would pass
    and tell you nothing -- the dtype of the LUT, not the cast site, decides."""
    x = np.ones((4, 8), dtype=np.float32)
    bf = x.astype(np.bfloat16) if hasattr(np, "bfloat16") else x.astype(np.float16)
    cos = np.arange(8, dtype=np.float32) * 0.1                     # _rope_cos_sin's dtype
    promoted = (bf * cos).dtype
    assert promoted == np.float32, "float32 LUT should promote the bf16 activations"
    assert (bf.astype(promoted)).dtype == promoted                 # the .float() is redundant
    # NEGATIVE control: with a bf16 LUT the activations STAY narrow -- so the no-op
    # is specific to the float32 LUT and NOT a general property of the expression.
    narrow = (bf * cos.astype(bf.dtype)).dtype
    assert narrow == bf.dtype, "control vacuous: bf16 LUT would also promote"
    # the frozen source agrees: the matmul casts, and apply_rope promotes upstream.
    src = QWEN.read_text(encoding="utf-8")
    assert "q.float() @ k.float().transpose(-2,-1)" in src
    assert "torch.arange(0, head_dim, 2).float()" in src and "x * cos_full + rot * sin_full" in src


def test_the_build_harness_covers_the_route_shapes_not_the_cmake_path():
    """Static contract on iron/designs/build_attention_gemms.sh. EVERY assertion runs
    against EXECUTED lines joined into LOGICAL lines (continuations folded) -- the
    prose legitimately NAMES lut_based_ops.cpp, the cmake blocker and the probe shapes,
    so a substring check over the whole file is satisfied by comments and would pass
    on a harness that does none of it (the repo's dominant defect: a guard that
    passes on the drift it exists to catch). All four mutations below are probed RED.
    """
    sh = ROOT / "iron/designs/build_attention_gemms.sh"
    src = sh.read_text(encoding="utf-8")
    code = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    logical, buf = [], ""
    for ln in code:
        if ln.rstrip().endswith("\\"):
            buf += ln.rstrip()[:-1]
            continue
        logical.append((buf + ln).strip())
        buf = ""
    joined = "\n".join(logical)
    assert "aie2-none-unknown-elf" in joined and "aiecc " in joined and "--trace_size 0" in joined
    assert re.search(r"whole_array\.py", joined) and re.search(r"softmax\.py", joined)
    # the four builds must be INVOKED, not merely defined or discussed (a commented-
    # out call site, or a function definition that merely contains the name, fails).
    invoked = [ln for ln in logical if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\(\)\s*\{", ln)]
    for call in ("build unit", "build rb_s", "build rb_v", "build_softmax"):
        assert any(call in ln for ln in invoked), f"harness no longer INVOKES {call}"
    # softmax facts, attached to the softmax.cc COMPILE itself (the AIE2 runtime
    # -I also appears on the lut compile, so a file-wide `any` would hide its loss).
    softmax_cc = [ln for ln in logical if "aie2/softmax.cc" in ln and "-c" in ln]
    assert softmax_cc, "softmax.cc no longer compiled for AIE2"
    assert all("aie_runtime_lib/AIE2" in ln for ln in softmax_cc), \
        "softmax.cc compile lost -I aie_runtime_lib/AIE2 (lut_based_ops.h lives there)"
    assert any("lut_based_ops.cpp" in ln for ln in logical), "lut_based_ops.cpp not compiled"
    assert any("ar rcs kernels.a softmax.o lut_based_ops.o" in ln for ln in logical), \
        "kernels.a must hold BOTH softmax.o and lut_based_ops.o (4 undefined symbols otherwise)"
    # Tile dims must be DERIVED FROM the emitted MLIR, not passed by the caller:
    # aiecc reuses a stale mm_<m>x<k>x<n>.o named after the TILES, so two different
    # GEMMs with the same tiles come out as BYTE-IDENTICAL xclbins. Assert the
    # mechanism (grep the .mlir for the kernel object name; then feed those dims
    # to -DDIM_*). Asserting the WORD "link_with" would match an error STRING on
    # an executed line and pass on a harness that hardcodes the name -- probed.
    assert any("grep" in ln and ".mlir" in ln and "mm_" in ln for ln in logical), \
        "kernel object name no longer read from the emitted MLIR"
    dim_lines = [ln for ln in logical if "-DDIM_M=" in ln]
    assert dim_lines, "no -DDIM_M= compile"
    assert any("$dm" in ln and "-DDIM_M=" in ln for ln in dim_lines), \
        "-DDIM_M= must come from the parsed dims, not a literal"
    # The record's table quotes these EXACT shapes (unit 128x128x64 = 1.0 MMUL;
    # rb_s 1024x128x512 and rb_v 1024x512x128 = 67.1 MMUL each). A harness whose
    # dims drift no longer reproduces the measured numbers, so pin the invocation
    # lines, not just their existence -- probed by changing a dim.
    shapes = {"build unit": "-M 128  -K 128  -N 64", "build rb_s": "-K 128  -N 512", "build rb_v": "-K 512  -N 128"}
    for call, dims in shapes.items():
        line = [ln for ln in invoked if call in ln]
        assert line and dims in line[0], f"{call} invocation lost its measured dims {dims}"

    offenders = [ln for ln in logical if re.search(r"\bcmake\b|\bmake -C\b", ln)]
    assert not offenders, "harness reintroduced the cmake/make path: %r" % offenders


def test_the_record_keeps_both_corrections_visible():
    """ADR-0001: corrections stay visible beside the original claim."""
    root = ROOT
    new = (root / "iron/results/fused-attention-bound-measurements.md").read_text(encoding="utf-8")
    cap = (root / "iron/results/npu-capability-coverage.md").read_text(encoding="utf-8")
    assert "15.0 GMAC per forward" in cap and "corrected by #154" in cap
    assert "30.1 MMUL per forward" in cap
    assert "Scope of this section, corrected by #154" in cap
    assert "28672" in new and "46.5" in new and "13.7" in new
    # the no-op claim must not be recorded as a win
    assert "1.011" in new and "1.042" in new


def test_adoption_requires_a_shape_the_host_cannot_beat_in_fewer_calls():
    """The positive form of the bound, so the next attempt is aimed correctly: for a
    route to pay off, ONE call must carry at least (dispatch floor) of host work AND
    the shape must clear the DMA-intensity band. Reports the Qwen attention gap; a
    future change that moves attention on-device must move this line with EVIDENCE.
    """
    g = _qwen_geom()
    per_call_host_ms = (474.0 * 1000) / (2 * g["NL"])          # if ONE call per layer
    assert per_call_host_ms > 100.0, per_call_host_ms        # ...and it does: 8.5 ms/layer
    # so the failure is NOT "too many calls if you batch them" -- batching per LAYER
    # IS affordable. What is NOT affordable is the flatten's 8x waste and 46 MMUL/byte
    # intensity, and the one-kernel-body route that would need is UNMEASURED (record
    # Sec.6). Assert the waste/intensity facts that close the MEASURED routes.
    assert _mmul(1024, 128, 512) / _dma_bytes(1024, 128, 512) < 60
    # NEGATIVE control: a high-intensity shape at the same call count is affordable,
    # so the bound is intensity/waste, not the per-layer call budget.
    assert _mmul(1024, 8192, 8192) / _dma_bytes(1024, 8192, 8192) > 200
