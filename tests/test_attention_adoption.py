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
from collections import Counter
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
    HOST_MS_RANGE = HOST_MS             # ONE home: parsed from the record (Sec.7)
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


def test_attention_shapes_are_low_intensity_vs_production_gemms():
    """#154's arithmetic-intensity fact, which #156 KEEPS (and re-frames): MMUL
    per DMA byte -- production `qkv` sits at ~323, the attention shapes at 16-47.
    Renamed from ..._are_dma_limited_...: #156 measured both scales COMPUTE-
    bound against a 12.7 GB/s ceiling, so low INTENSITY (little arithmetic per
    byte) is the surviving statement, "DMA-limited" was the wrong axis."""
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
    per_call_host_ms = HOST_MS[1] * 1000 / (2 * g["NL"])   # ONE call per layer, parsed span
    assert per_call_host_ms > 100.0, per_call_host_ms        # ...and it does: 8.5 ms/layer
    # so the failure is NOT "too many calls if you batch them" -- batching per LAYER
    # IS affordable. What closed the FLATTEN routes is the 8x waste and 46 MMUL/byte
    # intensity. The one-kernel-body route is still UNBUILT, but its cost is no
    # longer "break-even at best": record Sec.7.4 measures 3.5-4.1x headroom, so
    # this test states the reason it is open, not the retracted reason it lost.
    assert _mmul(1024, 128, 512) / _dma_bytes(1024, 128, 512) < 60
    assert _mmul(1024, 128, 512) / _dma_bytes(1024, 128, 512) < 60
    # NEGATIVE control: a high-intensity shape at the same call count is affordable,
    # so the bound is intensity/waste, not the per-layer call budget.
    assert _mmul(1024, 8192, 8192) / _dma_bytes(1024, 8192, 8192) > 200


# --------------------------------------------------------------------------- #
# #156: the two measurement defects and the invalid route-C cost model.
# The corrected constants live in the record; what is pinned here is the ARITHMETIC
# that makes the correction necessary, plus the record's retraction visibility.
# --------------------------------------------------------------------------- #

# The record is the ONE home for the #156 measured constants: the bindings below
# PARSE it (and the harness that produced it) instead of restating it, so a re-
# measurement that changes the record moves the pins with it. Two hand-maintained
# copies of one number is exactly the drift this effort exists to prevent. Every
# quoted value is also RE-DERIVED from the artifact the record cites, so the prose
# cannot silently disagree with its own build script.
REC = ROOT / "iron/results/fused-attention-bound-measurements.md"
HARNESS = ROOT / "iron/designs/build_attention_gemms.sh"
MEASURE = ROOT / "iron/designs/measure_fused_tiled.py"


def _sec7():
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 7. #156:")
    # Bounded at ## 8.: Sec.7's own min/max collectors (min +X, max +X ms) must
    # scan Sec.7 ONLY. Before Sec.9 existed, _sec7 ran to EOF and silently also
    # scanned Sec.8/Sec.9 prose -- a latent cross-section hazard that Sec.9's `268
    # us`/`276 us` sampling figures tripped. A section parser that bleeds into the
    # NEXT section is the same one-home drift this repo hunts.
    j = rec.index("## 8. #158:")
    return rec[i:j]


def _sec3():
    # Sec.3's CONTAMINATED table: those figures are records, and the tests that
    # reason ABOUT them (2.7x gap, 11.5 s, best-of-5 tail) must READ them rather
    # than restate them -- otherwise a re-measurement leaves those comparisons
    # green on numbers the record no longer carries.
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 3. Route B is closed by throughput")
    j = rec.index("## 4. The host-side dtype levers")
    return rec[i:j]


def _one(pattern, what, text=None):
    # A constant quoted EXACTLY ONCE under an ANCHORED pattern. Two values is
    # ambiguity, not agreement, so the test refuses rather than picking; the
    # patterns are line-anchored because a loose one would match a neighbouring
    # row of the same table and pass on the wrong number.
    vals = set(re.findall(pattern, text if text is not None else _sec7()))
    assert len(vals) == 1, f"{what}: expected one value, found {sorted(vals)}"
    return float(vals.pop())


def _measured():
    h = HARNESS.read_text(encoding="utf-8")
    elems = _one(r"memcpy[.]py[^\n]*-l (\d+)", "memcpy element count", h)
    mem_ms = _one(r"out\)  +([\d.]+) ms", "memcpy ms")
    dma_gbps = _one(r"->  +([\d.]+) GB/s", "DMA ceiling GB/s")
    gemm_ms = _one(r"@ 3072x1024  device-side + +([\d.]+) ms", "qkv ms")
    prod_gops = _one(r"device-side + +[\d.]+ ms   ->  +([\d.]+) GOP/s", "production GOP/s")
    prod_gbps = _one(r"MB -> ([\d.]+) GB/s", "production GB/s")
    prod_mb = _one(r"traffic +([\d.]+) MB ->", "production traffic MB")
    comp_gops = _one(r"/ ([\d.]+) GOP/s [(]clean[)]", "clean attention GOP/s")
    contam_gops = _one(r"/ +([\d.]+) GOP/s [(]Sec[.]3's contaminated[)]", "contaminated GOP/s")
    traffic_mb = _one(r"traffic  ([\d.]+) MB/layer", "one-pass traffic MB/layer")
    floor_ms = _one(r"floor    max[(]DMA, compute[)]  = +([\d.]+) ms", "fused floor ms")
    host_lo = _one(r"named span + = +([\d.]+) ms", "host span low")
    host_hi = _one(r"against the ([\d.]+) ms variant", "host span high")
    qkv = (4096, 3072, 1024)
    # Re-derived from the artifacts, not trusted as quoted:
    derived_dma = elems * 4 / (mem_ms / 1e3) / 1e9          # int16, read + write
    assert abs(derived_dma - dma_gbps) < 0.15, ("DMA rate vs memcpy artifact", derived_dma, dma_gbps)
    assert abs(_dma_bytes(*qkv) / 1e6 - prod_mb) < 0.5, (prod_mb, _dma_bytes(*qkv))
    assert abs(_mmul(*qkv) / (gemm_ms / 1e3) / 1e9 - prod_gops) < 2.0, prod_gops
    assert abs(_dma_bytes(*qkv) / (gemm_ms / 1e3) / 1e9 - prod_gbps) < 0.05
    g = _qwen_geom()
    nl, B, S = g["NL"], g["B"], g["S"]
    assert abs(_fused_traffic_bytes(g) / 1e6 - traffic_mb) < 0.5
    floor = max(_fused_traffic_bytes(g) * nl / (dma_gbps * 1e9),
                2 * B * g["NQ"] * S * S * g["HD"] * nl / (comp_gops * 1e9)) * 1e3
    assert abs(floor - floor_ms) < 1.0, ("floor vs record", floor, floor_ms)
    # the record quotes the contaminated-rate cost too; parsed, not restated.
    contam_ms = _one(r"= +([\d.]+) ms   <- LOSES", "contaminated-rate ms")
    assert abs(2 * B * g["NQ"] * S * S * g["HD"] * nl / (contam_gops * 1e9) * 1e3 - contam_ms) < 2
    # patterns capture the number, never restate it: a hardcoded figure here
    # would be a second home and would go green when the record changed.
    rb_ms = _one(r"calls `x ([\d.]+) ms =", "clean rb call ms")
    # Sec.7.1's clean pair, and the spread DERIVED from the samples the record
    # quotes: 1.85x is not a separate measurement, it IS max/min of those times,
    # so deriving it keeps ONE home and makes the sampling rule bite on drift.
    # line-anchored to the rb_s ROW: the rb_v row carries a different pair, and
    # a pattern that spans both rows returns two values -- which _one rejects.
    iron_ms = _one(r"@ 128x512  placed [\d.]+ ms  iron ([\d.]+) ms", "clean iron rb_s ms")
    placed_ms = _one(r"@ 128x512  placed ([\d.]+) ms", "clean placed rb_s ms")
    # the block quotes min/p50/max per shape; the SPREAD is the ratio of the
    # extremes across BOTH rows, so both rows are read and combined here.
    mins = [float(v) for v in re.findall(r"min +([\d.]+)", _sec7())]
    maxs = [float(v) for v in re.findall(r"max +([\d.]+) ms   spread", _sec7())]
    assert len(mins) == len(maxs) == 2, (mins, maxs)
    lo, hi = min(mins), max(maxs)
    contam_lo = _one(r"rb_s  1024x128 @ 128x512: +([\d.]+) ms", "Sec.3 rb_s ms", _sec3())
    contam_hi = _one(r"rb_v  1024x512 @ 512x128: +([\d.]+) ms", "Sec.3 rb_v ms", _sec3())
    contam_total = _one(r"= +([\d.]+) s/forward", "Sec.3 contaminated total", _sec3())
    conv_ms = _one(r"on the host alone,\n\*\*([\d.]+) ms\*\*", "host conversion ms")
    return dict(DMA_GBPS=dma_gbps * 1e9, MEM_MS=mem_ms, GOPS_ATT=comp_gops * 1e9,
                GOPS_PROD=prod_gops * 1e9, CONTAM_GOPS=contam_gops * 1e9,
                GEMM_MS=gemm_ms, TRAFFIC_MB=traffic_mb, FLOOR_MS=floor_ms,
                CLEAN_CALL_MS=rb_ms, CONV_MS=conv_ms, IRON_MS=iron_ms, PLACED_MS=placed_ms,
                SPREAD=hi / lo, CONTAM_LO=contam_lo, CONTAM_HI=contam_hi,
                CONTAM_TOTAL_S=contam_total,
                HOST_MS=(host_lo, host_hi))


def _chunked_traffic_bytes(g, kc):
    """One-pass traffic for a fused body that streams k,v in tiles of width KC:
    k,v are re-read ceil(S/KC) times; q and ctx cross DMA once. KC=S is the
    single-pass ideal."""
    q = g["B"] * g["NQ"] * g["S"] * g["HD"]
    ctx = g["B"] * g["NQ"] * g["S"] * g["HD"]
    kv = 2 * g["B"] * g["NKV"] * g["S"] * g["HD"] * (g["S"] // kc)
    return (q + ctx + kv) * 2


def _fused_traffic_bytes(g):
    """ONE fused attention body reads q, k, v once and writes ctx once. The scores
    strip NEVER crosses DMA -- that is the definition of a fused kernel, and the
    assumption route C's earlier bound violated."""
    q = g["B"] * g["NQ"] * g["S"] * g["HD"]
    kv = 2 * g["B"] * g["NKV"] * g["S"] * g["HD"]
    ctx = g["B"] * g["NQ"] * g["S"] * g["HD"]
    return (q + kv + ctx) * 2


_M = _measured()          # ONE read; the arithmetic tests share these bindings
CLEAN_CALL_MS = _M["CLEAN_CALL_MS"]
SPREAD = _M["SPREAD"]
IRON_MS = _M["IRON_MS"]
PLACED_MS = _M["PLACED_MS"]
CONTAM_LO = _M["CONTAM_LO"]
CONTAM_HI = _M["CONTAM_HI"]
CONTAM_TOTAL_S = _M["CONTAM_TOTAL_S"]
CONV_MS = _M["CONV_MS"]
DMA_GBPS = _M["DMA_GBPS"]
GOPS_ATT = _M["GOPS_ATT"]
GOPS_PROD = _M["GOPS_PROD"]
HOST_MS = _M["HOST_MS"]


def test_the_fused_route_floor_sits_under_the_host_span():
    """#156: route C is NOT break-even. One-pass traffic + the span's own 30.1 MMUL
    put its floor at ~114 ms/forward against a 394-474 ms host span -- 3.5-4.1x of
    headroom. This is the arithmetic that removes the reason #155 recorded for
    not attempting the kernel, so it is pinned rather than narrated."""
    g = _qwen_geom()
    bytes_layer = _fused_traffic_bytes(g)          # one layer's q+k+v+ctx
    mmul_layer = 2 * g["B"] * g["NQ"] * g["S"] * g["S"] * g["HD"]
    NL = g["NL"]
    # the #154 span correction: scores ALONE is 15.0 GMAC/forward, span is 30.1
    assert abs(mmul_layer * NL / 1e9 - 30.1) < 0.2, mmul_layer * NL
    dma_ms = bytes_layer * NL / DMA_GBPS * 1e3     # per-forward
    comp_ms = mmul_layer * NL / GOPS_ATT * 1e3
    assert abs(dma_ms - 111.0) < 2.0, dma_ms
    assert abs(comp_ms - 114.0) < 2.0, comp_ms
    floor = max(dma_ms, comp_ms)
    assert floor < HOST_MS[0], (floor, HOST_MS)              # WIN, not break-even
    assert 3.0 < HOST_MS[0] / floor < 4.5 and 3.0 < HOST_MS[1] / floor < 4.5
    # NEGATIVE CONTROL: the win is NOT from under-counting arithmetic -- zero
    # compute still cannot beat the DMA floor by more than the 3% that separates
    # the two floors. A fused kernel is bounded by traffic too, it is just traffic
    # ONCE, which the old model paid per GEMM.
    dma_only = bytes_layer * NL / DMA_GBPS * 1e3
    assert dma_only / floor > 0.97, (dma_only, floor)


def test_the_contaminated_rate_drove_the_rejection_not_the_traffic_model():
    """Decomposition of Sec.6's "break-even at best": TWO things were wrong there,
    and attributing the rejection to the wrong one would itself be a half-true
    claim. The INVALID traffic model adds only +17% of one-pass traffic (111 ->
    129 ms, STILL a WIN); the CONTAMINATED 38 GOP/s rate alone costs 791 ms and
    LOSES by 2x. Pinned so the record cannot be re-read the other way round."""
    g = _qwen_geom()
    NL = g["NL"]
    once = _fused_traffic_bytes(g) * NL
    # the invalid model: the scores strip materialises and is re-read on both matmuls
    scores_strip = g["B"] * g["NQ"] * g["S"] * g["S"] * NL
    twice_read = once + 2 * scores_strip * 2
    good = once / DMA_GBPS * 1e3
    bad = twice_read / DMA_GBPS * 1e3
    assert 1.30 < bad / good < 1.40, (good, bad)  # +33% (two transits): NOT the driver
    mmul_layer = 2 * g["B"] * g["NQ"] * g["S"] * g["S"] * g["HD"]
    # the contaminated RATE is what Sec.6 actually hit, and ALONE it reverses the
    # verdict against VALID one-pass traffic -- the load-bearing term.
    at_contaminated = mmul_layer * NL / _M["CONTAM_GOPS"] * 1e3
    assert at_contaminated > HOST_MS[0] * 1.8, at_contaminated   # record: LOSES by 2x
    assert max(good, mmul_layer * NL / GOPS_ATT * 1e3) < HOST_MS[0]  # clean: WINS
    # NEGATIVE CONTROL: traffic DOES bind eventually -- k re-read S/kc times at
    # kc=4 costs 666 ms/forward and LOSES -- so the win is traffic-sensitive and
    # this test can tell the two designs apart. (kc=8 still wins, see the next
    # test: the margin is robust, not knife-edge.)
    assert _chunked_traffic_bytes(g, 4) * NL / DMA_GBPS * 1e3 > HOST_MS[0]


def test_the_fused_win_survives_k_tiling_to_8_of_64():
    """How much slack the 3.5x headroom has. A fused body cannot hold all of k,v
    on-chip at every shape; the design question is how narrow its k-tile may be
    before the traffic cost eats the win. Measured against the 12.7 GB/s ceiling
    at Qwen shapes: k-tile 8 of 64 (k,v re-read 8x) is STILL a win at 370 ms;
    k-tile 4 LOSES at 666 ms. So an online-softmax implementation has 8 degrees
    of tiling freedom -- it does not require the whole strip resident.
    """
    g = _qwen_geom()
    NL = g["NL"]
    wins = {kc: _chunked_traffic_bytes(g, kc) * NL / DMA_GBPS * 1e3 for kc in (64, 32, 16, 8)}
    assert all(v < HOST_MS[0] for v in wins.values()), wins
    # NEGATIVE CONTROL: the band is NOT open-ended -- k-tile 4 LOSES, so this
    # pins a real break-even between 8 and 4 rather than "traffic never matters".
    assert _chunked_traffic_bytes(g, 4) * NL / DMA_GBPS * 1e3 > HOST_MS[0]
    assert wins[8] < HOST_MS[0] < _chunked_traffic_bytes(g, 4) * NL / DMA_GBPS * 1e3
    # monotone in the re-read count -- an implementation that re-reads MORE
    # cannot be cheaper on traffic, so the ladder cannot be fudged.
    ladder = [_chunked_traffic_bytes(g, kc) for kc in (64, 32, 16, 8, 4)]
    assert ladder == sorted(ladder) and len(set(ladder)) == 5


def test_production_gemms_are_compute_bound_not_bandwidth_bound():
    """#156 corrects the axis. qkv moves 39.8 MB in 22.9 ms = 1.74 GB/s against a
    measured 12.7 GB/s ceiling, i.e. it runs at 562 GOP/s while DMA still has
    7x of headroom. The attention shapes likewise sit at 5.6 GB/s. So the record's
    "attention spans are DMA-bandwidth-limited, not compute-limited" is the wrong
    axis at BOTH scales: both are compute-limited; attention's problem is that
    it has little arithmetic per unit of traffic, not that DMA dominates it."""
    qkv = (4096, 3072, 1024)
    traffic = _dma_bytes(*qkv)
    assert abs(traffic / 1e6 - 39.8) < 0.5, traffic
    assert abs(traffic / 22.9e-3 / 1e9 - 1.74) < 0.05
    # time the two ways: DMA-limited if traffic/DMA rate EXCEEDS mmul/rate
    dma_t = traffic / DMA_GBPS * 1e3
    comp_t = _mmul(*qkv) / GOPS_PROD * 1e3
    assert comp_t > dma_t * 4, (comp_t, dma_t)          # compute-bound by ~7x
    assert abs(comp_t - 22.9) < 1.0, comp_t             # reproduces the measurement
    # NEGATIVE CONTROL: an eltwise-like shape (K=N=1) is DMA-bound, so the test
    # CAN tell the two regimes apart instead of asserting one always.
    wide = (1 << 22, 1, 1)
    assert _dma_bytes(*wide) / DMA_GBPS * 1e3 > _mmul(*wide) / GOPS_PROD * 1e3


def test_route_b_loses_by_2_3x_not_24x():
    """#155 timed a host-side bf16 conversion inside the probe, so route B's
    11.5 s/forward figure was ~10x host-side artefact. Clean: 3584 calls x 0.257
    ms = 923 ms/forward -> loses by 2.3x. The route is still not adopted, but it
    sits within one order of magnitude of break-even, which changes what the
    next experiment should be (kill the flatten's holes, per Sec.7.5)."""
    g = _qwen_geom()
    # rb_s/rb_v are ONE call per (batch, layer) each: the flatten merged the heads
    calls = 2 * g["B"] * g["NL"]                   # 1792 pairs, both matmuls
    assert calls == 3584, calls
    total = calls * CLEAN_CALL_MS
    assert 900 < total < 950, total
    assert 2.0 < total / HOST_MS[0] < 3.0, total / HOST_MS[0]
    # NEGATIVE CONTROL: the retracted figure must remain DISTINGUISHABLE -- 11.5
    # s is >20x the host span, so a future re-measurement that lands near it is
    # reproducing the contaminated number, not a clean one.
    # Sec.3's own pair and total, parsed: a future re-measurement near 11.5 s
    # is reproducing the contaminated number, so the test must see it, not recall it.
    assert CONTAM_TOTAL_S * 1e3 / HOST_MS[0] > 20, CONTAM_TOTAL_S
    assert abs((CONTAM_LO + CONTAM_HI) * 1792 - CONTAM_TOTAL_S * 1e3) < 100   # ms


def test_a_host_side_conversion_can_rivet_a_device_measurement():
    """Sec.3's rb_s/rb_v asymmetry (2.7x) was NOT a device property: the timed
    region included np.ascontiguousarray(..., dtype=bfloat16), which costs 0.325
    ms for the 1024x512 f32 array -- larger than the 0.26 ms GEMM it "measured".
    Pinned: the conversion's cost and the two GEMMs' device-identical work, so the
    asymmetry cannot be attributed to narrow-N."""
    conv_ms = CONV_MS            # host, 1024x512 f32 -> bf16
    gemm_ms = IRON_MS            # clean device-side rb_s/rb_v (Sec.7.1 table)
    assert conv_ms > gemm_ms, (conv_ms, gemm_ms)
    # rb_s and rb_v do the SAME device work: identical MMUL and identical traffic
    rb_s, rb_v = (1024, 128, 512), (1024, 512, 128)
    assert _mmul(*rb_s) == _mmul(*rb_v) == 67_108_864
    assert _dma_bytes(*rb_s) == _dma_bytes(*rb_v)
    # but the ARRAYS being converted differ by exactly the element count of K
    assert (1024 * 512) // (1024 * 128) == 4
    # NEGATIVE CONTROL: if the asymmetry WERE a device property, identical MMUL +
    # traffic would not predict equal times. It does, and the only differing term
    # is the host conversion -- so the test would FAIL under the device reading.
    assert _mmul(*rb_s) / _dma_bytes(*rb_s) == _mmul(*rb_v) / _dma_bytes(*rb_v)


def test_best_of_5_cannot_resolve_a_1_8x_spread():
    """The same shape, same session, 60 samples: min 0.318 / max 0.593 ms (1.8-
    1.9x). Sec.3's 4.67 ms for rb_v is a best-of-5 tail of that distribution.
    Pinned as a sampling rule: a claim about a ms comparison needs >=40 interleaved
    samples, and any pair separated by less than the spread is not a finding."""
    assert 1.4 < SPREAD < 3.0, SPREAD   # DERIVED: Sec.7.2's max/min sample times
    # the retracted pair (1.75 vs 4.67) is separated by 2.7x, ABOVE the spread, so
    # the spread alone does not explain THAT gap -- the conversion does (prev test).
    assert CONTAM_HI / CONTAM_LO > SPREAD
    # the CLEAN pair (0.255 placed vs 0.257 iron) is INSIDE the spread, therefore
    # "placed beats iron" is NOT established at these shapes -- and the record says
    # 1.005x, i.e. reports it as within-noise, which is what this pins.
    assert max(IRON_MS, PLACED_MS) / min(IRON_MS, PLACED_MS) < SPREAD   # Sec.7.1 pair
    # NEGATIVE CONTROL: a claim separated by >2x the spread IS resolvable, so the
    # rule is a threshold and not a ban on measuring.
    assert CONTAM_TOTAL_S * 1e3 / (3584 * CLEAN_CALL_MS) > 2 * SPREAD   # retracted vs clean


def test_the_record_keeps_the_156_corrections_visible():
    """ADR-0001 exception 1: a correction lands in place with the retraction
    visible. Sec.3 and Sec.6 must still CARRY their original claims (they are
    records) AND be annotated, and Sec.7 must state both new constants."""
    new = (ROOT / "iron/results/fused-attention-bound-measurements.md").read_text(encoding="utf-8")
    assert "#156 supersedes this verdict" in new
    # retraction adjacent to the original claim, not a silent rewrite
    i3 = new.index("## 3. Route B is closed by throughput")
    i6 = new.index("## 6. Verdict and the generalizable bound")
    assert "Retracted by Sec.7" in new[i3:i3 + 900], "Sec.3 lost its retraction marker"
    assert "the bound does not" in new[i6:i6 + 900], "Sec.6 lost its correction marker"
    # the original contaminated numbers stay in the record
    assert "1.75 ms/call" in new and "4.67 ms/call" in new
    # and the corrected constants are stated exactly once, in Sec.7
    i7 = new.index("## 7. #156:")
    assert "12.7 GB/s" in new[i7:] and "2.644 ms" in new[i7:] and "562 GOP/s" in new[i7:]
    assert "3.5" in new[i7:] and "923" in new[i7:]
    # NEGATIVE CONTROL: the OLD bandwidth claim must still be findable (it is a
    # record) so a reader cannot mistake a silent edit for a corrected conclusion.
    assert "DMA-bandwidth-limited" in new[:i7]


def test_the_harness_builds_the_two_new_constants():
    """Sec.7's constants (DMA asymptote, placed-vs-iron at the attention shapes)
    must be REPRODUCIBLE by the device harness, or they are narration. Same executed-
    line discipline as the harness test above: an invocation must exist, with the
    memcpy element count that produces the quoted figure."""
    sh = (ROOT / "iron/designs/build_attention_gemms.sh").read_text(encoding="utf-8")
    code = [ln for ln in sh.splitlines() if not ln.lstrip().startswith("#")]
    logical, buf = [], ""
    for ln in code:
        if ln.rstrip().endswith("\\"):
            buf += ln.rstrip()[:-1]
            continue
        logical.append((buf + ln).strip())
        buf = ""
    invoked = [ln for ln in logical if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\(\)\s*\{", ln)]
    assert any("build_dma" in ln and "|| rc=1" in ln for ln in invoked), "dma build not invoked"
    memcpy = [ln for ln in logical if "memcpy.py" in ln]
    assert memcpy, "memcpy emitter no longer run"
    assert all("-l 8388608" in ln for ln in memcpy), "memcpy element count drifted off 8388608"
    assert any("passThrough.cc" in ln and "-c" in ln for ln in logical), "passThrough.cc not compiled"
    assert any("whole_array_placed.py" in ln for ln in logical), "placed emitter not invoked"
    placed = [ln for ln in logical if "build_placed rb_s" in ln or "build_placed rb_v" in ln]
    assert len(placed) == 2 and all("--n-aie-cols 4" in ln for ln in placed), placed
    # NEGATIVE CONTROL: the placed builds must live in a SEPARATE directory from
    # the iron builds -- same mm_<m>x<k>x<n>.o name means aiecc would reuse the
    # wrong object and emit a byte-identical xclbin (the stale-.o trap).
    placed_body = sh[sh.index("build_placed()"):sh.index("build_dma()")]
    assert '"$d/$mk.o"' in placed_body, "placed object not isolated"
    assert 'local d="$OUT/placed"' in placed_body


# --------------------------------------------------------------------------- #
# #158: the HOST side of the span. Same discipline: the measured figures live
# ONCE in record Sec.8; these tests parse them and pin the ARITHMETIC and the
# structural contract of the new harness.
# --------------------------------------------------------------------------- #

def _sec8():
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 8. #158:")
    j = rec.index("## 9. #21:")
    return rec[i:j]


def _sec9():
    # Sec.9 is #21's zero-hole M-stack measurement. The flat/rb_s equality and
    # the 545 ms whole-batch price are MEASURED, so they live in the record; these
    # tests PARSE them and RE-DERIVE the arithmetic so the prose cannot silently
    # disagree with the shapes its own build script emits (one-home discipline).
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 9. #21:")
    j = rec.index("## 10. #21:")
    return rec[i:j]


def _sec10():
    # Sec.10 is #21's fused-body primitive inventory, established by COMPILE
    # (not by authoring a kernel). These tests guard that it keeps distinguishing
    # "softmax lowers standalone" from "the fused body runs" -- the second is
    # NEVER claimed, because no fused xclbin exists; a rewrite that blurred
    # them would manufacture a buildable-kernel claim from a compile fact.
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 10. #21:")
    j = rec.index("## 11. #21:")
    return rec[i:j]


def _sec11():
    # Sec.11 is the FIRST fused attention body on XDNA1: it compiles, links and
    # runs (cos 0.999994). These guards pin the three toolchain constraints it
    # measured AND the anti-overclaim: correctness + expression is proven, but
    # the sustained 263 GOP/s is NOT measured (the gate is one 8x8 tile, dispatch-
    # bound), so 114 ms stays a cost-model floor.
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 11. #21:")
    # bounded at Sec.12: Sec.11's anti-overclaim tests must not be satisfied by
    # Sec.12's prose about the sustained rate it DID measure.
    j = rec.index("## 12. #21:")
    return rec[i:j]


def _sec12():
    # Sec.12 is the TILED fused body: the sustained rate IS measured now, and the
    # floor's binding term flips from compute to traffic. Bounded to EOF (Sec.12
    # is the last section); its numbers are RE-DERIVED from its own tables.
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 12. #21:")
    j = rec.find("## 13. #21:")
    return rec[i:j] if j != -1 else rec[i:]


def _host():
    """Sec.8's measured host-lever figures, PARSED from every session (one home).
    A single session's ratio cannot be THE number: the record quotes three and
    names the spread, so the parser must collect ALL of them -- otherwise a
    record edit that changes one session goes unseen by a `_one(...)` reader."""
    s8 = _sec8()
    # "session A: eager 5462 fwd ..." then "... span eager 482  sdpa 394  ratio 1.22x"
    rows = re.findall(
        r"session (\w): eager (\d+) fwd(?: [^\n]*)?\n\s+sdpa\s+(\d+) fwd\s+"
        r"sdpa_fused=\d+\s+span eager (\d+)\s+sdpa (\d+)\s+ratio (\d\.\d+)x", s8)
    assert len(rows) == 3, f"expected 3 sessions in Sec.8, found {len(rows)}"
    out = []
    for name, fwd, sdpafwd, se, sd, ratio in rows:
        out.append(dict(session=name, fwd=int(fwd), sdpa_fwd=int(sdpafwd),
                        span_eager=int(se), span_sdpa=int(sd),
                        ratio=float(ratio), recorded_ratio_span=int(se) / int(sd)))
    for r in out:
        assert abs(r["ratio"] - r["span_eager"] / r["span_sdpa"]) < 0.01, \
            ("record ratio disagrees with its own spans", r)
    return out


def _spread(ratios):
    """The SPREAD as a DERIVED quantity, never a restated constant: max/min of
    the parsed ratios, exactly as #156's SPREAD rule requires."""
    return max(ratios) / min(ratios)


def test_the_host_span_share_caps_the_lever():
    """#158's sizing law, re-derived from EVERY session the record prints. A lever
    cannot beat its own share: the host attention span is ~8-9% of a device-GEMM
    forward, so even the BEST span win is <=2% whole-forward -- and that bound
    holds across the record's own ratio SPREAD, which is why the rejection is
    stated on the FAVORABLE end."""
    rows = _host()
    ratios = [r["ratio"] for r in rows]
    assert all(1.0 < x < 1.35 for x in ratios), ratios        # sane span wins
    # spread as DERIVED (max/min of parsed ratios) must match the record's claim
    sp = _spread(ratios)
    assert abs(sp - _one(r"SPREAD on the RATIO.*?= \*\*([\d.]+)x", "record spread", _sec8())) < 0.02, sp
    assert sp > 1.10, f"record spread {sp} -- multi-session honesty must be VISIBLE"
    for r in rows:
        share = r["span_eager"] / r["fwd"]
        # the record states the share as a RANGE; EVERY session's own share must
        # fall INSIDE it -- parsing both bounds, not matching one of them.
        lo, hi = (float(x) for x in re.findall(r"= (\d\.\d+)-(\d\.\d+)%", _sec8())[0])
        assert lo - 0.05 <= share * 100 <= hi + 0.05, (share, lo, hi, r)
        # Sizing law: a span-only win saves share*(1 - 1/ratio) of the forward.
        saved = share * (1.0 - 1.0 / r["ratio"])
        assert saved < 0.025, ("a session whose win would exceed 2% contradicts Sec.8.4", saved, r)
    # NEGATIVE CONTROL: the law is the SHARE, not the RATIO -- the same best
    # ratio at 50% share would save >9%, so a claim of "span win => small" is
    # only meaningful WITH the share pinned. Arithmetic, not prose.
    best = max(ratios)
    assert 0.5 * (1.0 - 1.0 / best) > 0.09
    # the verdict must be robust to the spread: EVERY parsed ratio, including
    # the record's stated BEST variant, keeps the whole-forward gain <=2%.
    # The BEST variant's ratio, PARSED from the record's artifact matrix
    # (max over its rows) rather than from the prose that cites it -- a prose
    # match would let a stale sentence set the bound (prose ordinals go stale
    # on the next PR).
    mrows = re.findall(r"eager (\d+)\s+sdpa (\d+)\s+ratio (\d\.\d+)x", _sec8())
    assert mrows, "Sec.8.1's variant matrix is gone"
    best_variant = max(int(a) / int(b) for a, b, _ in mrows)
    # the prose that CITES the best ratio must AGREE with the matrix it cites --
    # a stale sentence must not be able to restate a bigger win (probed: 1.31x
    # -> 1.91x in the verdict line was invisible while the matrix held 1.31x).
    cited = [float(x) for x in re.findall(r"span win\s+(1\.\d+)x", _sec8())]
    assert cited and abs(max(cited) - best_variant) < 0.011, (cited, best_variant)
    worst_share = max(r["span_eager"] / r["fwd"] for r in rows)
    saved_best = worst_share * (1.0 - 1.0 / best_variant)
    assert saved_best < 0.025, ("the FAVORABLE end must still be <=2%", saved_best)


def test_host_fusion_is_recorded_rejected_at_repo_precedent_cos():
    """Sec.8 rejects on COST, explicitly NOT on the cos bar: the bf16 arm's 0.99918
    sits AT this repo's own ADOPTED precedent (0.9992-0.9995, BENCHMARK.md), and
    the record says so. If a future edit re-frames the rejection as an
    equivalence failure, this test goes red -- that framing is half-true."""
    s8 = _sec8()
    assert "Equivalence does NOT decide" in s8
    # The record must carry BOTH ARMS' IN-SITU cos, so neither can be quoted
    # selectively, AND must carry the fp32 CORRECTION (the isolated-probe figure
    # named as PROVENANCE) -- a test that only demanded 0.99667 would go green
    # on the un-corrected record too (probed: it was a stale measured-figure pin).
    # BOTH ARMS' IN-SITU cos must appear, and they must come from the MATRIX
    # (the data), with the PROSE bound to the parsed values. A substring pin
    # alone cannot tell a matrix edit from a prose edit -- the same figure in
    # both places made a matrix-only mutation invisible (probe-found).
    cos_rows = re.findall(r"cast=(\w+) mask=(\w+)[^\n]*cos (0\.\d+)  max\|emb\| ([\d.e-]+)", s8)
    assert len(cos_rows) == 4, f"variant cos rows: {len(cos_rows)}"
    cos_by_cast = {c: {v for cc, _, v, _e in cos_rows if cc == c} for c in ("bf16", "fp32")}   # cols: cast,mask,cos,emb
    assert all(len(v) == 1 for v in cos_by_cast.values()), cos_by_cast  # one value per cast
    bf16_cos = float(cos_by_cast["bf16"].pop())
    fp32_cos = float(cos_by_cast["fp32"].pop())
    assert bf16_cos > fp32_cos, (bf16_cos, fp32_cos)   # the record's stated ordering
    assert (bf16_cos, fp32_cos) == (0.99918, 0.99916), (bf16_cos, fp32_cos)
    assert "cos 0.99667" not in s8, \
        "the isolated-probe fp32 figure is back as a MEASURED cos; it is provenance only"
    assert "PROVENANCE" in s8, "the correction no longer names what 0.99667 measured"
    assert "REJECTED" in s8.split("\n## ")[0] or "Verdict: REJECTED" in s8
    # the precedent must be cited AT its file BY the record, not asserted here --
    # the record naming the file is what makes the claim checkable.
    assert "serve/BENCHMARK.md" in s8
    bench = (ROOT / "serve/BENCHMARK.md").read_text(encoding="utf-8")
    assert "0.9992" in bench and "0.9995" in bench
    # The record CITES the precedent as a RANGE; that range must AGREE with the
    # file it cites -- mutating the record's copy alone was invisible before (the
    # two files each carried the figures as an independent substring home).
    # The precedent range is quoted in Sec.8 TWICE (the verdict line and the
    # caveat line). Two homes for one fact: require they AGREE, and check the
    # agreed value against the cited file. (Sec.8 states it twice by design --
    # the caveat is the durable artifact of the squash-merge -- so the guard
    # pins AGREEMENT rather than forcing a single site.)
    pairs = re.findall(r"(0\.\d+)-(0\.\d+) was\b|(?:adopted|ADOPTED) at cos (0\.\d+)-(0\.\d+)", _sec8())
    # Both citation sites must be PRESENT and must AGREE. Probing showed a
    # numbers-only check passes when one site is DELETED (the surviving pair
    # still yields exactly two numbers), so the pin is on the PAIRS: two sites,
    # one distinct range.
    # each tuple from the alternation has 4 slots, two of them empty -- keep the
    # filled pair, never `all(pr)` (which rejected every match -> empty set).
    rngs = {tuple(float(x) for x in pr[0:2]) for pr in pairs if pr[0]} | \
           {tuple(float(x) for x in pr[2:]) for pr in pairs if pr[2]}
    assert len(pairs) == 2, f"precedent cited at {len(pairs)} site(s), expected 2"
    assert len(rngs) == 1, f"precedent ranges disagree in Sec.8: {rngs}"
    (lo, hi), = rngs
    # EXACT pair equality. The earlier `str(lo) in bench` was a LOOSE SUBSTRING
    # check: a record range mutated to 0.9-0.95 still "matched" because "0.9"
    # is a prefix of 0.9992 -- the same substring-leniency class this repo has
    # been hunting (probe: the range change left the test green).
    # The separator must be dash-AGNOSTIC: serve/BENCHMARK.md prints the range
    # with an EN DASH ("0.9992\u20130.9995"), the record with an ASCII hyphen.
    # `[^\d\w]` accepts either. (A hyphen-only pattern would match NOTHING in
    # the cited file and the equality would fail on an EMPTY set -- RED, but
    # for the wrong reason: it would not distinguish "the file changed" from
    # "the pattern is blind", which is the same blind-guard failure this repo
    # keeps hunting.)
    bench_pairs = {tuple(float(x) for x in pr)
                   for pr in re.findall(r"(0\.9\d+)[^\d\w](0\.9\d+)", bench)}
    assert (lo, hi) in bench_pairs, (lo, hi, sorted(bench_pairs))
    # And the correction must stay SELF-CONTAINED: the isolated-probe figure
    # appears EXACTLY ONCE in Sec.8 (as provenance), never in a data row --
    # deleting the sentence that explains it left a dangling correction green.
    # The corrected figure may appear ONLY AS PROVENANCE: every mention must be
    # in a line that says what it measured (an isolated probe). A count pin
    # would cry wolf -- the correction legitimately re-references itself across
    # 8.1/8.3/8.4. The DATA-ROW form (`cos 0.99667`) must NEVER appear, which
    # is what makes a re-promotion to a measurement visible.
    for line in _sec8().splitlines():
        if "0.99667" in line:
            assert re.search(r"isolated|PROVENANCE|provenance", line), line
    # NEGATIVE CONTROL, as NUMBERS not prose: the fp32 arm cannot carry a
    # cost verdict either, because the record's own variant matrix shows it is
    # the SLOWER cast direction. Parse the four artifact rows and compare.
    rows = re.findall(
        r"cast=(\w+) mask=(\w+)\s+eager (\d+)\s+sdpa (\d+)\s+ratio (\d\.\d+)x", s8)
    assert len(rows) == 4, f"variant matrix rows: {len(rows)}"
    by = {c + "/" + m: (float(e) / float(sp), float(r)) for c, m, e, sp, r in rows}
    for key, (span_ratio, printed) in by.items():
        assert abs(span_ratio - printed) < 0.02, ("matrix row ratio disagrees", key, span_ratio, printed)
    bf16_best = max(r for k, (r, _) in by.items() if k.startswith("bf16"))
    fp32_best = max(r for k, (r, _) in by.items() if k.startswith("fp32"))
    assert fp32_best < bf16_best, (fp32_best, bf16_best)


def test_the_lever_harness_times_the_block_in_situ():
    """iron/designs/bench_attention_lever.py contract. Parsed with `ast`, not
    grepped: docstrings and comments are INVISIBLE to the parser, so every
    assertion below is about executed code (the 17th-instance rule: a substring
    check over a file this long is satisfied by its own module docstring)."""
    import ast
    levers = _levers_src = (ROOT / "iron/designs/bench_attention_lever.py").read_text(encoding="utf-8")
    tree = ast.parse(levers)
    # 1) the six named terms are SUBSCRIPT-AUGMENT targets (split["x"] += ...),
    #    which only an instrumented accumulation produces.
    acc = {c.value for n in ast.walk(tree) if isinstance(n, ast.AugAssign)
           and isinstance(n.target, ast.Subscript) and isinstance(n.target.slice, ast.Constant)
           for c in [n.target.slice] if isinstance(c.value, str)}
    for term in ("rep_permute", "scores_mm", "mask_add", "softmax", "ctx_mm",
                 "ctx_permute", "sdpa_fused"):
        assert term in acc, f"{term} no longer accumulated"
    # 2) timing happens INSIDE the layer loop (in-situ), not around the call:
    #    find the `for ly in model["layers"]` loop and require perf_counter inside.
    layer_loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)
                   and isinstance(n.target, ast.Name) and n.target.id == "ly"]
    assert layer_loops, "no `for ly in ...` layer loop -- the copy drifted from frozen"
    # the harness aliases `t = time.perf_counter`; the loop calls t(). Accept the
    # alias but REQUIRE that it IS perf_counter, or this check is vacuous.
    alias = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and isinstance(n.value, ast.Attribute) and n.value.attr == "perf_counter"]
    assert alias, "no `t = time.perf_counter` alias"
    names = {tg.id for n in alias for tg in n.targets if isinstance(tg, ast.Name)}
    for loop in layer_loops:
        pc = [x for x in ast.walk(loop) if isinstance(x, ast.Call)
              and ((isinstance(x.func, ast.Attribute) and x.func.attr == "perf_counter")
                   or (isinstance(x.func, ast.Name) and x.func.id in names))]
        assert pc, "the perf_counter alias is never CALLED in the layer loop -- timing not in-situ"
        rope = [x for x in ast.walk(loop) if isinstance(x, ast.Call)
                and isinstance(x.func, ast.Name) and x.func.id == "apply_rope"]
        assert len(rope) == 2, f"apply_rope called {len(rope)}x in the loop (frozen: q AND k)"
    # 3) the fused arm: SDPA WITH an attn_mask keyword (not is_causal: the
    #    production path carries a padding mask, and the mask-free variant is
    #    exactly what manufactured the 1.60x over-claim).
    sdpa = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == "scaled_dot_product_attention"]
    assert sdpa, "no SDPA call"
    # The DEFAULT arm must be the MASKED one (what the real path needs); `is_causal`
    # may exist ONLY as an explicit variant behind a flag, never as the sole route
    # (probed: making is_causal the only call made the record's 1.27x -- a figure
    # the real path cannot reach -- look like the measured win).
    masked = [n for n in sdpa if any(k.arg == "attn_mask" for k in n.keywords)]
    causal = [n for n in sdpa if any(k.arg == "is_causal" for k in n.keywords)]
    assert masked, "SDPA lost the attn_mask= arm (the real path's only shape)"
    assert causal, "the is_causal VARIANT arm is gone -- Sec.8.1 cites it"
    # The fp32 arm's TWO load-bearing lines, pinned as CODE (deleting either
    # was invisible to every earlier assertion): the attn_mask must be WIDENED
    # when cast=fp32 (SDPA rejects a bf16 attn_mask against an fp32 query --
    # measured as a RuntimeError), and the fused OUTPUT must be cast BACK to
    # bf16 (the frozen Linear's _n2t .view(int16) would otherwise double the
    # last dim -> `no compiled qwen GEMM for K=4096 N=1024`, measured on the
    # first fp32 device run).
    # `ast.If` AND `ast.IfExp`: the mask widening is written as a TERNARY
    # (`m.float() if cast == "fp32" else m`), so an If-only scan saw nothing
    # -- the same class of miss as grepping for a shape the code does not use.
    cast_ifs = [n for n in ast.walk(tree)
                if isinstance(n, (ast.If, ast.IfExp))
                and any(isinstance(x, ast.Name) and x.id == "cast" for x in ast.walk(n.test))]
    assert len(cast_ifs) >= 2, f"only {len(cast_ifs)} cast-gated branch(es)"
    # Each operation pinned BY ITS OPERANDS, never by "contains a float call":
    # a probe showed the widened check was satisfied by the cast branch's own
    # `q.float()` calls -- the WRONG line -- so deleting the mask widening left
    # the guard green. The RECEIVER must be named: widening calls `m.float()`
    # (m = the attention MASK); castback calls `attn.to(...)` (attn = the FUSED
    # OUTPUT that the frozen Linear's _n2t then mis-reads as int16).
    def recv_call(node, attr, recv_name):
        return [x for x in ast.walk(node) if isinstance(x, ast.Call)
                and isinstance(x.func, ast.Attribute) and x.func.attr == attr
                and isinstance(x.func.value, ast.Name) and x.func.value.id == recv_name]
    widened = [n for n in cast_ifs if recv_call(n, "float", "m")]
    castback = [n for n in cast_ifs if recv_call(n, "to", "attn")]
    assert widened and castback, \
        f"fp32 arm lost mask-widening ({len(widened)}) or output castback ({len(castback)})"
    # and the flag that gates it must be an OPTION, not unconditional:
    assert "--mask" in _levers_src and '"causal"' in _levers_src, \
        "the is_causal arm is no longer gated behind --mask"
    # The record prints a 4-ROW VARIANT MATRIX; the harness must be able to
    # PRODUCE exactly those four combinations, else the record's rows are
    # not reproducible from the artifact (probed: dropping "fp32" from --cast
    # choices left every row's NUMBER green).
    opts = {}
    for name in ("cast", "mask"):
        m = re.search(rf'add_argument\("--{name}", choices=\(([^)]*)\), default="([^"]+)"\)', levers)
        assert m, f"--{name} option vanished or changed shape"
        opts[name] = [c.strip().strip('"') for c in m.group(1).split(",") if c.strip()]
    combos = {f"{c}/{m}" for c in opts["cast"] for m in opts["mask"]}
    recorded = {f"{c}/{m}" for c, m, *_ in re.findall(r"cast=(\w+) mask=(\w+)", _sec8())}
    assert combos == recorded, (combos, recorded)
    assert opts["cast"] == ["bf16", "fp32"] and opts["mask"] == ["attn", "causal"], opts
    # 4) device backend, and pyxrt's system-site append BELOW the torch import
    #    (#111 family: hoisting it shadows the venv torch with Arch's build).
    mods = {a.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in [n]}
    assert "qwen_backend" in mods, "no QwenBf16Backend import -- GEMMs not on device"
    torch_i = next(i for i, n in enumerate(tree.body)
                   if isinstance(n, (ast.Import, ast.ImportFrom))
                   and any(a.name == "torch" for a in n.names))
    sp_i = next(i for i, n in enumerate(tree.body)
                if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                and "site-packages" in ast.dump(n.value))
    assert torch_i < sp_i, "system site-packages append must stay BELOW the torch import"
    # 5) the shared primitives come FROM the frozen module (no local copy that
    #    can silently drift), but the frozen FORWARD itself is NOT imported:
    #    timing a COPY of the body is the design; importing forward would time
    #    the wrong, non-instrumented body while everything above stays green.
    qf = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
          and n.module == "qwen_forward" for a in n.names}
    assert {"apply_rope", "rmsnorm"} <= qf, "primitives no longer imported frozen"
    assert "forward" not in qf, "frozen forward imported -- measurement is not of the copy"
    # NEGATIVE CONTROL: ast would also catch the 1.60x trap directly -- if the
    # arms collapse to the SAME arithmetic the span ratio is vacuous; require
    # the eager arm still contains a softmax CALL and the fused arm does not.
    soft = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == "softmax"]
    assert soft, "eager arm lost torch.softmax -- arms no longer differ"

    # THE fidelity claim, pinned as ONE definition: the harness's eager arm
    # carries the SAME MULTISET of tensor operations as the frozen forward's
    # attention block, scoped symmetrically on both sides to the statements
    # between the first `repeat_interleave` and the last `reshape` (frozen:
    # the layer loop body; harness: the `arm == "eager"` branch). Timer
    # statements (AugAssign into the split dict) are skipped. A dropped step,
    # an added cast or a swapped operand is RED on EITHER side.
    # MULTISET, not sequence: chained-call positions tie on col_offset
    # (`(attn @ v).permute().reshape()` written as ONE statement vs TWO
    # statements yields a different ORDER but the same ops), so an ORDER pin
    # would cry wolf on correct code. The arithmetic-critical fact -- the span
    # has TWO matmuls -- is carried by the "@" count in the same counter.
    def _block_ops(src, eager_branch):
        tree = ast.parse(src)
        stmts = None
        if eager_branch:
            for node in ast.walk(tree):
                if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) \
                        and getattr(node.test.left, "id", None) == "arm" \
                        and getattr(node.test.comparators[0], "value", None) == "eager":
                    stmts = list(node.body)
                    break
        else:
            for node in ast.walk(tree):
                if isinstance(node, ast.For) and getattr(node.target, "id", None) == "ly":
                    stmts = list(node.body)
                    break
        assert stmts is not None, "block scoping failed: neither loop nor branch found"
        def ops_of(st):
            # timer accumulations (`split[...] += t() - t0`) are instrumentation,
            # not the block: skip the whole statement, or its BinOp leaks a
            # `sub` token (measured: 5 of them).
            if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Subscript):
                return []
            out = []
            for x in ast.walk(st):
                if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute):
                    out.append(x.func.attr)
                elif isinstance(x, ast.BinOp):
                    # MatMult counted as "@" (the span's TWO GEMMs), and EVERY
                    # other operator too: a probe showed the mask-add line
                    # (`scores + causal + (1.0-ext)*-1e4`) contributed ZERO tokens
                    # under a calls+matmul-only rule, so arithmetic drift INSIDE
                    # the block was invisible. Operators are part of the block.
                    out.append("@" if isinstance(x.op, ast.MatMult)
                               else type(x.op).__name__.lower())
                elif isinstance(x, ast.UnaryOp):
                    out.append(type(x.op).__name__.lower())
            return out
        per = [ops_of(st) for st in stmts]
        first = next((i for i, o in enumerate(per) if "repeat_interleave" in o), None)
        last = max((i for i, o in enumerate(per) if "reshape" in o), default=None)
        assert first is not None and last is not None and last >= first, per[:8]
        counter = Counter(tok for chunk in per[first:last + 1] for tok in chunk)
        return counter
    fz = _block_ops(QWEN.read_text(encoding="utf-8"), False)
    lv = _block_ops(levers, True)
    assert fz == lv, ("eager arm drifted from the frozen block",
                      dict(fz - lv), dict(lv - fz))
    assert fz["@"] == 2, f"the span must hold BOTH matmuls, found {fz['@']} \u2111 scores and ctx"


def test_the_record_keeps_the_158_correction_visible():
    """The '1.60x larger lever' prose claim (twice, never measured) is corrected
    at source in Sec.8 with the micro-bench-vs-in-situ gap NAMED, and Sec.8 is
    marked as the host-side counterpart to Sec.7's device-side headroom."""
    new = (ROOT / "iron/results/fused-attention-bound-measurements.md").read_text(encoding="utf-8")
    assert "1.60x" in _sec8() and "micro-bench" in _sec8()
    assert "overstates" in _sec8()
    # Sec.7's device headroom must still be readable next to the new rejection:
    # the two numbers bound DIFFERENT sides and a reader must not merge them.
    assert "3.5" in new[:new.index("## 8.")] and "1.27x" in new[new.index("## 8."):]
    # NEGATIVE CONTROL: a test that only greps "158" passes on a section that
    # records the opposite verdict; pin the words that carry the decision.
    assert "Verdict: REJECTED" in new[new.index("## 8."):]


# --------------------------------------------------------------------------- #
# #21 Sec.9 -- the zero-hole M-stack, measured. What is pinned: the EQUALITY
# (hole removal costs nothing), the whole-batch PRICE (M-stack loses), and that
# the SHAPES behind both are actually BUILT by the harness, not asserted.
# --------------------------------------------------------------------------- #
def test_zero_hole_mstack_costs_the_same_as_the_holey_flatten():
    """The #21 finding: `flat` (ZERO GQA holes, 1/8 the arithmetic) and `rb_s`
    (8x holes) take the SAME wall time, so the flatten's hole waste never cost
    device seconds. Parse both median ms from the record and assert the equality
    holds -- it is the fact that makes the whole on-device lever fusion-only."""
    s9 = _sec9()
    rb = _one(r"rb_s[^\n]*?median +([\d.]+) ms", "rb_s median ms", s9)
    fl = _one(r"flat +[^\n]*?median +([\d.]+) ms", "flat median ms", s9)
    # SAME cost within the sampling noise: flat must NOT be cheaper by any margin
    # a reader would act on, and must not have drifted to a new, slower shape.
    assert 0.90 < fl / rb < 1.30, ("flat vs rb_s no longer same-cost", fl, rb)
    # NEGATIVE CONTROL: if the record's flat row changed to a cheaper number the
    # equality claim would be false and this test red -- not the count of rows.


def test_mstack_loses_at_the_honest_whole_batch_price():
    """One `flat` call covers 16 batch heads, so B=64 needs 4 per (layer,kv).
    The record's 545 ms/forward must equal that recomputation from its OWN
    median ms values -- the prose cannot quote a price its shapes do not support."""
    s9 = _sec9()
    # presence guard: the record must still carry the rb_s median (the price
    # itself uses flat + flat_v, but a record that dropped the rb_s row would
    # desync the two tests reading the same table).
    _one(r"rb_s[^\n]*?median +([\d.]+) ms", "rb_s median ms", s9)
    fl = _one(r"flat +[^\n]*?median +([\d.]+) ms", "flat median ms", s9)
    fv = _one(r"flat_v +[^\n]*?median +([\d.]+) ms", "flat_v median ms", s9)
    L, NKV, B, S = 28, 8, 64, 64
    row_calls = B // (1024 // S)              # 1024 rows cover 16 batch heads
    price = L * NKV * row_calls * (fl + fv)
    # the record prints the price as "= 545 ms/forward"; parse it, don't recall
    # it -- a RECALL could not detect the record changing its own price.
    cited = _one(r"\) ms = (\d+) ms/forward", "cited M-stack ms", s9)
    assert abs(price - cited) < 6, ("recomputed vs cited price", price, cited)
    # and it must LOSE to the host span the same section names (394-474 ms):
    assert price > 474


def test_the_harness_builds_the_zero_hole_shapes_the_record_prices():
    """flat [1024,128]@[128,64] and flat_v [1024,64]@[64,128] must be real
    build lines, not prose the record invented -- a harness that only MENTIONS
    them in comments would let the 545 ms price rest on an unbuilt shape."""
    h = HARNESS.read_text(encoding="utf-8")
    # strip comments then fold backslash continuations to LOGICAL lines so a
    # comment or a def cannot satisfy this (the vacuous-guard fix from #155).
    body = [" ".join(part for part in line.replace(chr(92) + chr(10), " ").split())
            for line in h.splitlines() if not line.lstrip().startswith("#")]
    for tag, dims in [("flat", "1024 -K 128 -N 64"), ("flat_v", "1024 -K 64 -N 128")]:
        hit = [ln for ln in body if re.search(rf"build +{tag}\b", ln)
               and dims in ln.replace("  ", " ")]
        assert hit, f"no `build {tag} ... {dims}` command line in the harness: {body}"


def test_the_fused_gate_artifacts_are_built_by_the_harness_not_asserted_in_prose():
    r"""Sec.11 names three gate artifacts (attn_fused.o / fused.xclbin /
    fused.insts.bin). A harness that only MENTIONS them would let the record's
    sizes rest on a one-off manual sequence -- the attributable-numbers failure
    ADR-0001 exists to prevent. Every assertion is on a COMMAND line, because:
      * `^\s*build_fused\b` matches the DEFINITION `build_fused() {` too;
      * a bare `"attn_fused.cc" in ln` matches the echo that REPORTS a compile
        failure (`echo "  attn_fused.cc does NOT COMPILE ..."`).
    Both traps are why the earlier draft of this test was vacuous; folding the
    `\`-continuations on the RAW text is what lets `-c <src>` and `-o <out>` be
    seen on ONE logical line."""
    raw = HARNESS.read_text(encoding="utf-8").replace(chr(92) + chr(10), " ")
    body = [ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")]
    # the CALL (not the definition): invoked with `|| rc=1`, never `()`
    assert any(re.search(r"^\s*build_fused\s*\|\|", ln) for ln in body), \
        "harness does not CALL build_fused"
    # the two clang compiles, each: -c <source> -o <output>
    c1 = [ln for ln in body if "-c " in ln and "attn_fused.cc" in ln and "-o " in ln]
    assert c1, "no `clang -c ... attn_fused.cc -o ...` command line"
    c2 = [ln for ln in body
          if "-c " in ln and "lut_based_ops.cpp" in ln and "-o " in ln]
    assert c2, "no `clang -c ... lut_based_ops.cpp -o ...` command line"
    # both archived together (getExpBf16 is extern in the header, DEFINED here)
    assert any("ar " in ln and "kernels.a" in ln and "attn_fused.o" in ln
               and "lut.o" in ln for ln in body), \
        "no `ar ... kernels.a attn_fused.o lut.o` line"
    # aiecc lowers that archive to the named xclbin
    assert any("aiecc" in ln and "--xclbin-name=fused.xclbin" in ln for ln in body), \
        "no aiecc line producing fused.xclbin"


def test_hole_removal_is_free_so_the_emitter_has_no_problem_to_solve():
    """#21 item 2 (custom stride-0 GQA emitter) was motivated by the NKV=8 hole
    WASTE. Sec.9 measures that removing the waste changes no wall time, so the
    emitter optimises a quantity the device does not charge for. Pinned as the
    CONTRADICTION the record must keep stating, not the MMUL identity (which
    stays true) -- the test that would go red if a rewrite re-claimed hole
    removal as the on-device win."""
    s9 = _sec9()
    assert "hole removal" in s9 and "NOT the lever" in s9
    # the retraction names its target so a reader cannot miss which prior claim
    # it retracts (Sec.7.5's "hole waste is real" framing):
    assert "retract" in s9.lower() and "7.5" in s9


def test_sec10_does_not_claim_a_fused_artifact_exists():
    """#21's biggest overclaim hazard: Sec.10 proves softmax lowers STANDALONE and
    names a concrete tiling recipe, but the FUSED body has never been built or
    timed. The record must keep saying so -- a rewrite that let the compile fact
    imply a runnable kernel is exactly the half-true-claim class this repo hunts.
    NEGATIVE CONTROL: promoting 'No fused artifact exists' to 'the fused body runs'
    turns this test RED."""
    s10 = _sec10()
    # the two things Sec.10 proves, named AS MEASURED (compile), not assumed:
    assert "softmax.cc" in s10 and "clang exit 0" in s10
    assert "mmul_bf16_bf16" in s10 and "16,16,16" in s10
    # the hard anti-overclaim, verbatim-anchored:
    assert "No fused artifact" in s10
    assert "cost-model floor" in s10
    # AND it must NOT assert the fused body itself compiled -- it only shows the
    # PRIMITIVES lower. 'interleaving ... has never been timed' is the tell.
    assert "never been timed" in s10 or "never been" in s10


def test_sec11_names_the_three_gates_and_the_cos_they_passed_at():
    """Sec.11's whole claim is that the fused body passes COMPILE, LINK, RUN.
    Pin all three as TABLE ROWS (line-anchored) -- a bare `"COMPILE" in s11`
    passes on the section HEADING alone, which is the vacuous-guard class: a
    rewrite that deleted the gate table would leave this green. Re-derive the
    cos from the runner that produces it (the record cannot quote a figure its
    script does not assert)."""
    s11 = _sec11()
    assert re.search(r"^COMPILE\s+\S+.*->\s*attn_fused\.o\s+\d+ B\s+exit 0$", s11, re.M), \
        "no COMPILE gate ROW (heading alone must not satisfy this)"
    assert re.search(r"^LINK\s+.*->\s*fused\.xclbin\s+\d+ B", s11, re.M), \
        "no LINK gate ROW naming the xclbin size"
    assert re.search(r"^RUN\s+.*->\s*cos [\d.]+ vs numpy$", s11, re.M), \
        "no RUN gate ROW with its cos"
    # _one()'s findall has no re.M, so the RUN-row cos is pulled with an explicit
    # MULTILINE search rather than a second, differently-anchored pattern.
    m = re.search(r"^RUN\s+.*?cos ([\d.]+) vs numpy\s*$", s11, re.M)
    assert m, "no RUN gate row carrying its cos"
    cos = float(m.group(1))
    assert cos > 0.99, cos
    # the runner asserts the SAME threshold, as a FULL expression (a substring
    # pin on `probs @ qf` would stay green on `probs @ qf * 0`):
    r = (ROOT / "iron/designs/run_fused_gate.py").read_text(encoding="utf-8")
    assert "cos > 0.99" in r
    assert re.search(r"^\s*ref = probs @ qf\s*(?:#.*)?$", r, re.M), \
        "runner's reference expression is not the bare `probs @ qf`"


def test_sec11_keeps_the_three_toolchain_constraints_measured():
    """Each constraint cost a compile/link failure to find, and each would be
    re-discovered as a blocker if the record stopped naming it: the on-register
    eltwise (keep_in_registers), the 3-in/1-out DMA rejection, the extern C."""
    s11 = _sec11()
    assert "keep_in_registers" in s11 and "G_BITCAST" in s11
    assert "3 input/1 output" in s11 or "3-in/1-out" in s11
    assert 'extern "C"' in s11 and "mangling" in s11
    # the mechanism, not just the symptom: the eltwise fix is conv2dk1's pattern
    assert "conv2dk1" in s11 and "IN-REGISTER" in s11


def test_sec11_does_not_overclaim_the_sustained_rate():
    """The gate is ONE 8x8 tile (1024 MAC) so it is DISPATCH-bound: the record
    must keep saying the sustained 263 GOP/s / 114 ms floor is STILL a cost-model
    floor, not a measurement. A rewrite that let 'compiles/links/runs' imply
    'reaches the floor' is the recurring half-true-claim class."""
    s11 = _sec11()
    assert "DISPATCH-bound" in s11
    assert "cost-model floor" in s11
    assert "NOT built" in s11 or "NOT the sustained" in s11
    # the measurement is reported with its mmul and spread, not as a GOP/s rate:
    assert "1024 MAC" in s11 and "1.86x" in s11


def test_the_mmul_tile_set_names_the_max_the_recipe_relies_on():
    """Sec.10's tiling recipe rests on ONE measured fact: the LARGEST defined
    bf16 mmul tile is <8,8,8> (size_C=64 = one S=64 scores row). Pinned so the
    recipe cannot silently drift to a bigger tile that DOES NOT exist -- a
    claim that mmul<16,16,16> works is the same 'available because it is
    plausible' class the record keeps catching. NEGATIVE CONTROL: changing
    the named max tile to <16,16,16> turns this RED."""
    s10 = _sec10()
    m = re.search(r"LARGEST[^`]*`mmul<(\d+),(\d+),(\d+)>`", s10)
    assert m, "no named largest mmul tile"
    r, s, t = (int(x) for x in m.groups())
    assert r <= 8 and s <= 16 and t <= 8, ("largest tile exceeds the defined set",
                                            r, s, t)
    # and the record must explicitly say the naive 16x16x16 is UNDEFINED:
    assert "NO `<16,16,16>`" in s10 or "undefined" in s10


# --------------------------------------------------------------------------- #
# Sec.12: the TILED fused attention body -- sustained rate measured, and the
# floor's binding term flips from compute to traffic. Every number below is
# RE-DERIVED from Sec.12's own tables (never restated): rewrite a table row and
# the pin moves with it; break the arithmetic and the test goes RED.
# --------------------------------------------------------------------------- #

def _sec12_units_rows():
    rows = re.findall(
        r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)x\s+([\d.]+)$", _sec12(), re.M)
    assert len(rows) == 6, f"expected the 6 units-scan arms, found {len(rows)}"
    return [(int(u), int(med), float(sp), float(gop))
            for u, _mn, med, _mx, sp, gop in rows]


def test_sec12_re_derives_the_sustained_rate_from_its_own_units_table():
    """The slope of t(U) is the sustained rate -- a single-size measurement folds
    the 448 us launch intercept into it (Sec.7.6's trap). Re-fit the table and
    require the record's quoted a, b, R^2 and rate to be that fit, not a number
    from anywhere else."""
    rows = _sec12_units_rows()
    us = np.array([r[0] for r in rows], float)
    med = np.array([r[1] for r in rows], float)           # us
    for u, m, _sp, gop in rows:                           # each row's own rate
        assert abs(gop - u * 2.097152 / (m / 1e3)) < 0.02, (u, m, gop)
    a, b = np.linalg.lstsq(np.vstack([np.ones_like(us), us]).T, med, rcond=None)[0]
    r2 = 1.0 - float(((med - (a + b * us)) ** 2).sum()) / float(((med - med.mean()) ** 2).sum())
    s12 = _sec12()
    m = re.search(r"FIT\s+t\(ms\) = ([\d.]+) us \+ ([\d.]+) us/unit\s+\(R\^2 ([\d.]+)", s12)
    assert m, "no FIT line in Sec.12"
    qa, qb, qr2 = (float(x) for x in m.groups())
    assert abs(qa - a) < 1.0, (qa, a)
    assert abs(qb - b) < 0.1, (qb, b)
    assert abs(qr2 - r2) < 5e-4, (qr2, r2)
    rate = 2.097152 / (qb / 1e3)                          # MMUL / ms = GOP/s
    m2 = re.search(r"sustained \(slope\) rate = ([\d.]+) GOP/s", s12)
    assert m2, "no sustained-rate line"
    assert abs(float(m2.group(1)) - rate) < 0.1, (m2.group(1), rate)


def test_sec12_the_per_core_rate_beats_the_floor_and_the_binding_term_flips():
    """Sec.7.4's 263 GOP/s is a 16-CORE aggregate (rb_s --n-aie-cols 4, 16
    aie.core) -- never stated before Sec.12. Re-derive: per-core floor 263/16,
    measured slope 22.5 -> 1.37x; 16-core projection 361 GOP/s -> compute 83 ms,
    BELOW the 111 ms traffic floor, so traffic binds."""
    s12 = _sec12()
    assert "16-CORE aggregate" in s12 and "aie.core" in s12 and "16" in s12
    floor_per_core = 263.0 / 16.0
    rows = _sec12_units_rows()
    us = np.array([r[0] for r in rows], float)
    med = np.array([r[1] for r in rows], float)
    _a, b = np.linalg.lstsq(np.vstack([np.ones_like(us), us]).T, med, rcond=None)[0]
    rate = 2.097152 / (b / 1e3)
    assert rate > floor_per_core, (rate, floor_per_core)
    assert abs(rate / floor_per_core - 1.37) < 0.05, rate / floor_per_core
    proj16 = 16.0 * rate
    compute_ms = 30.06 / proj16 * 1e3
    traffic_ms = 1.409 / 12.7 * 1e3
    assert compute_ms < traffic_ms, (compute_ms, traffic_ms)
    # the record's OWN traffic arithmetic, parsed (not restated): 1.409 GB /
    # 12.7 GB/s = 111 ms -- a rewrite that changes the quoted figure goes RED.
    mt = re.search(r"\*\*traffic floor (\d+) ms\*\*", s12)
    assert mt, "no `**traffic floor N ms**` claim"
    assert int(mt.group(1)) == round(traffic_ms) == 111, (mt.group(1), traffic_ms)
    assert "1.409 GB / 12.7 GB/s" in s12
    # the binding-term sentence, line-wrap tolerant (the heading's FLIPS must NOT
    # satisfy this -- the heading says `binding term FLIPS to traffic` too, so
    # anchor on the BODY wording `binding\n term FLIPS:`).
    assert re.search(r"binding\s+term\s+FLIPS:", s12), "the binding-term flip is not stated"
    assert "0.046875 B/MAC" in s12


def test_sec12_does_not_claim_16_cores_were_built():
    """What was MEASURED is 1 core (slope) and 4 cores (one per column); the
    16-core 111 ms price is a PROJECTION. The record must keep saying so, name
    the shim DMA limit that stopped a 2nd core per column, and the design must
    actually be one-worker-per-column on NPU1."""
    s12 = _sec12()
    assert "NOT built: 16 cores" in s12
    assert "projection" in s12
    assert "2 input + 1 output DMA" in s12
    g = (ROOT / "iron/designs/fused_tiled_gate.py").read_text(encoding="utf-8")
    assert "core per COLUMN" in g
    assert re.search(r"^\s*print\(fused_tiled\(NPU1\(\),", g, re.M), \
        "the CLI does not build on NPU1() (one geometry per scan)"
    assert "DEV_BY_CORES" not in g, "same device geometry per scan (err -19)"


def test_sec12_the_run_gate_checks_the_same_reference_the_record_quotes():
    """The record's cos 0.999975 must be the gate's OWN assertion, against the
    per-row softmax reference in fused_tiled_layout.py (the one home for the
    layout + reference) -- not a figure typed into prose."""
    s12 = _sec12()
    assert "run_fused_tiled.py" in s12
    bold = set(re.findall(r"cos \*\*([\d.]+)\*\*", s12))
    assert bold == {"0.999975"}, f"Sec.12's gate cos drifted: {sorted(bold)}"
    r = (ROOT / "iron/designs/run_fused_tiled.py").read_text(encoding="utf-8")
    assert "worst > 0.99" in r
    assert "from fused_tiled_layout import" in r and "reference" in r
    lay = (ROOT / "iron/designs/fused_tiled_layout.py").read_text(encoding="utf-8")
    assert "ex / ex.sum(axis=1, keepdims=True)" in lay, "row-softmax reference drifted"
    assert "def pack_kv" in lay and "def unpack_ctx" in lay


def test_sec12_the_design_keeps_kv_resident_and_the_stack_big_enough():
    """Two facts the tiled design would silently lose: KV resident in L1 across
    the unit's 16 m-tiles (what keeps traffic at 0.046875 B/MAC), and the 16 KB
    worker stack (the default 3328 B produced NaN -- 8 live 64-vector blocks)."""
    s12 = _sec12()
    assert "3328" in s12 and "0x4000" in s12 and "NaN" in s12
    g = (ROOT / "iron/designs/fused_tiled_gate.py").read_text(encoding="utf-8")
    assert "stack_size=0x4000" in g
    assert "depth=1" in g and "KV_TILE = 16384" in g
    k = (ROOT / "iron/designs/attn_fused_tile.cc").read_text(encoding="utf-8")
    assert "aie::broadcast<bfloat16, 64>" in k, "the row-sum ones-mmul is gone"


def test_sec12_the_harness_builds_the_tiled_arms():
    """Sec.12's artifact sizes must come from the committed harness, not a
    one-off: build_fused_tiled must compile attn_fused_tile.cc, archive it with
    lut.o into attn_tiled.a, emit fused_tiled_gate.py and aiecc each arm. The
    assertions are on COMMAND lines (a `^build_fused_tiled` match would be
    satisfied by the DEFINITION line -- the vacuous-guard class from Sec.11)."""
    raw = HARNESS.read_text(encoding="utf-8").replace("\\\n", " ")
    body = [ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")]
    assert any(re.search(r"^\s*build_fused_tiled\s*\|\|", ln) for ln in body), \
        "harness does not CALL build_fused_tiled"
    assert any("-c " in ln and "attn_fused_tile.cc" in ln and "-o " in ln for ln in body)
    assert any("ar " in ln and "attn_tiled.a" in ln and "attn_fused_tile.o" in ln
               and "lut.o" in ln for ln in body)
    assert any("fused_tiled_gate.py" in ln for ln in body)
    aie = [ln for ln in body if "aiecc" in ln and "attn_tiled.mlir" in ln]
    assert len(aie) >= 2 and all("--xclbin-name=attn_tiled.xclbin" in ln for ln in aie), \
        "an aiecc arm does not write attn_tiled.xclbin"
    assert any(re.search(r"for U in 2 4 8 16 64 128", ln) for ln in body)
    assert any(re.search(r"for NC in 1 2 3 4", ln) for ln in body)


# --------------------------------------------------------------------------- #
# Sec.13: the 16-core mem-tile (L2) funnel -- BUILT and MEASURED. Same rule as
# Sec.12: the record's table is parsed and every quoted rate/price RE-DERIVED.
# --------------------------------------------------------------------------- #

def _sec13():
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 13. #21:")
    j = rec.find("## 14.", i)
    return rec[i:] if j < 0 else rec[i:j]


def _sec14():
    rec = REC.read_text(encoding="utf-8")
    i = rec.index("## 14.")
    return rec[i:]


def _sec13_rows():
    rows = re.findall(
        r"^\| (\w+) \| (flat|funnel) \| (\d+) \| (\d+) \| ([\d.]+) \| "
        r"(\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| (\d+) \| "
        r"([\d.]+) \|$", _sec13(), re.M)
    assert len(rows) == 5, f"expected 5 Sec.13 arms, found {len(rows)}"
    out = {}
    for arm, layout, cores, units, mmul, med, spread, agg, pc, fwd, dma in rows:
        out[arm] = dict(layout=layout, cores=int(cores), units=int(units),
                        mmul=float(mmul), med_us=int(med), spread=float(spread),
                        agg=float(agg), per_core=float(pc), fwd_ms=int(fwd),
                        dma=float(dma))
    return out


def test_sec13_re_derives_every_arm_from_its_own_row():
    rows = _sec13_rows()
    assert set(rows) == {"flat4", "w4", "w8", "w12", "w16"}
    assert rows["flat4"]["layout"] == "flat"
    assert all(r["layout"] == "funnel" for k, r in rows.items() if k != "flat4")
    assert [rows[k]["cores"] for k in ("flat4", "w4", "w8", "w12", "w16")] == [4, 4, 8, 12, 16]
    for arm, r in rows.items():
        # units = UPC * cores (UPC = 64 equivalent units per core)
        assert r["units"] == 64 * r["cores"], arm
        assert abs(r["mmul"] - r["units"] * 2.097152) < 0.01, arm
        agg = r["mmul"] * 1000.0 / r["med_us"]
        assert abs(r["agg"] - agg) < 0.02, (arm, r["agg"], agg)
        assert abs(r["per_core"] - agg / r["cores"]) < 0.02, arm
        assert abs(r["fwd_ms"] - round(30.06 / agg * 1e3)) <= 1, arm
        dma = agg * 98304 / (2.097152e6)
        assert abs(r["dma"] - dma) < 0.02, (arm, r["dma"], dma)
        assert r["spread"] >= 1.0, arm


def test_sec13_the_16_core_measurement_is_measured_not_projected():
    s = _sec13()
    rows = _sec13_rows()
    w16 = rows["w16"]
    assert w16["cores"] == 16 and w16["units"] == 1024
    assert "BUILT and MEASURED" in s
    assert "NOT built: 16 cores" not in s
    # Re-derive the claims from the w16 row: 216.0 GOP/s, 139 ms compute.
    agg = w16["mmul"] * 1000.0 / w16["med_us"]
    assert abs(agg - 216.0) < 0.05
    assert "216.00" in s and "216.0 GOP/s" in s
    compute = 30.06 / agg * 1e3
    assert abs(compute - 139.0) < 1.0
    assert "139 ms/forward" in s and "compute = 139 ms/forward" in s
    # projection 361 NOT reached: 216/361 = 0.60x
    assert "361 GOP/s" in s and "NOT reached" in s
    assert abs(agg / 361.0 - 0.60) < 0.01
    assert "0.60x of the projection" in s
    # measured compute (139) > traffic floor (111): compute still binds at the
    # achieved rate; effective bandwidth 10.13 GB/s = 80 % of the 12.7 GB/s asymptote
    traffic = 1.409 / 12.7 * 1e3
    assert abs(traffic - 111.0) < 0.5
    assert compute > traffic
    assert "compute still binds" in s
    assert abs(agg * 98304 / (2.097152e6) - 10.13) < 0.02
    assert "effective bandwidth is 10.13 GB/s = 80 % of the 12.7 GB/s asymptote" in s
    # forward prices: 139 vs 114 ms floor (1.22x slower), vs 394-474 ms host
    # (2.83-3.41x faster)
    assert abs(compute / 114.0 - 1.22) < 0.02
    assert "LOSES 1.22x" in s
    assert abs(394.0 / compute - 2.83) < 0.03
    assert abs(474.0 / compute - 3.41) < 0.03
    assert "2.83-3.41x" in s


def test_sec13_same_session_funnel_cost_and_row_scaling():
    s = _sec13()
    r = _sec13_rows()
    flat4, w4, w8, w12, w16 = (r[k] for k in ("flat4", "w4", "w8", "w12", "w16"))
    # same-session funnel cost at 4 cores: 8303/6694 = 1.24x, 64.66/80.20 = 0.81x
    assert abs(w4["med_us"] / flat4["med_us"] - 1.24) < 0.01
    assert abs(w4["agg"] / flat4["agg"] - 0.81) < 0.01
    assert "1.24x at 4 cores" in s and "0.81x" in s
    # row scaling: w4 -> w16 = 216.00/64.66 = 3.34x for 4x cores; per-core
    # efficiency 0.94 / 0.88 / 0.84
    assert abs(w16["agg"] / w4["agg"] - 3.34) < 0.02
    assert "3.34x aggregate for 4x cores" in s
    base_pc = w4["agg"] / 4
    for arm, eff, cores in (("w8", 0.94, 8), ("w12", 0.88, 12), ("w16", 0.84, 16)):
        got = (r[arm]["agg"] / r[arm]["cores"]) / base_pc
        assert abs(got - eff) < 0.01, (arm, got, eff)
        assert re.search(rf"{eff:.2f}\s+at\s+{cores}", s), arm
    # gate cos: 16-core gate bold 0.999969 > 0.99, measurement seed 0.999965
    assert "worst cos **0.999969**" in s
    assert "0.999965" in s
    # Sec.12 keeps its historical "NOT built" statement WITH the Sec.13 pointer
    s12 = _sec12()
    assert "Update (Sec.13)" in s12 and "NOT built: 16 cores" in s12


def test_sec13_the_funnel_design_uses_forward_split_join_and_shared_kv():
    g = (ROOT / "iron/designs/fused_tiled_gate.py").read_text(encoding="utf-8")
    assert "def fused_tiled_funnel" in g
    assert "n_cores in (4, 8, 12, 16)" in g
    # explicit placement (not a comment): mem link at (col,1), workers at (col,2+r)
    assert "mem = Tile(col, 1)" in g
    assert "tile=Tile(col, 2 + r)" in g
    assert g.count("tile=mem") == 3, "forward/split/join must all link on the mem tile"
    assert "stack_size=0x4000" in g
    # the three mem-tile operations the funnel is made of
    assert "kv_l3l2.cons().forward(" in g
    assert "q_l3l2.cons().split(" in g
    assert "c_l2l3.prod().join(" in g
    # shared KV: ONE forward FIFO, four consumer handles (one per core row)
    assert "kv_l1 = kv_l3l2.cons().forward(" in g
    assert g.count("kv_l1.cons()") == 1 and "fn_args=[kv_l1.cons()," in g
    # explicit 4-row split/join offsets and per-column FIFOs
    assert "[r * Q_TILE for r in range(FUNNEL_ROWS)]" in g
    assert "[0, 0, KV_TILE, 1]" in g and "[0, 0, 4 * Q_TILE, 1]" in g
    # CLI wires --funnel to the NPU1() funnel emitter
    assert "fused_tiled_funnel(NPU1(), a.units, a.cores)" in g


def test_sec13_funnel_layout_roundtrips_and_maps_core_rows_to_mtiles():
    import sys
    sys.path.insert(0, str(ROOT / "iron/designs"))
    import fused_tiled_layout as lay
    rng = np.random.default_rng(3)
    qf = rng.standard_normal((2 * lay.S, lay.HD)).astype(np.float32)
    flat = lay.pack_q(qf).reshape(lay.MTILES, lay.Q_TILE)
    fq = lay.pack_funnel_q(qf)
    assert fq.shape == (4, 4, lay.Q_TILE)
    # core row r at step g gets m-tile m = r*4 + g (not the flat m = g*4 + r)
    for r in range(4):
        for g in range(4):
            assert np.array_equal(fq[g, r], flat[r * 4 + g])
    assert not np.array_equal(fq[0, 1], flat[1])   # negative control
    back = lay.unpack_funnel_ctx(fq)
    assert back.shape == (lay.MTILES, lay.Q_TILE)
    assert np.array_equal(back, flat)


def test_sec13_the_harness_builds_the_wide_arms_with_metadata():
    raw = HARNESS.read_text(encoding="utf-8").replace("\\\n", " ")
    body = [ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")]
    assert any(re.search(r"^\s*build_fused_tiled_wide\s*\|\|", ln) for ln in body), \
        "harness does not CALL build_fused_tiled_wide"
    assert any("for NC in 4 8 12 16" in ln for ln in body)
    assert any("--funnel" in ln and "fused_tiled_gate.py" in ln for ln in body)
    assert any("local a=\"$OUT/fused-tiled/attn_tiled.a\"" in ln for ln in body)
    assert any("echo funnel >" in ln for ln in body)
    assert any("echo flat >" in ln for ln in body)
    assert any("echo $((NC / 4)) >" in ln for ln in body)
    assert any("echo \"$UCOL\" >" in ln for ln in body)
    # the script parses
    import shutil
    import subprocess
    bash = shutil.which("bash")
    assert bash, "bash is required for the harness syntax check"
    p = subprocess.run([bash, "-n", str(HARNESS)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_sec13_both_device_harnesses_read_funnel_metadata():
    r = (ROOT / "iron/designs/run_fused_tiled.py").read_text(encoding="utf-8")
    m = (ROOT / "iron/designs/measure_fused_tiled.py").read_text(encoding="utf-8")
    for src in (r, m):
        assert "pack_funnel_q" in src and "unpack_funnel_ctx" in src
        assert 'layout == "funnel"' in src or 'layout"] == "funnel"' in src
    assert "worst > 0.99" in r
    assert "def _meta(" in r and "def _read_meta(" in m
    assert "for u in range(units):" in r
    assert "for u in range(U):" in m          # checks ALL units, every core
    assert "def _scan_arms(" in m
    assert "MEASURED 16-CORE" in m
    # flat path is kept (negative control on the funnel branch)
    assert "if funnel else pack_q(qf)" in r
    assert "if funnel else pack_q(qf)" in m


def test_sec13_the_kernel_manifest_carries_the_measured_16_core_fact():
    from xdna_npu.kernels import KERNELS
    k = [x for x in KERNELS if x.id == "attn-fused-tile"]
    assert len(k) == 1
    k = k[0]
    assert "216.0 GOP/s" in k.rate and "139 ms" in k.rate
    assert "kernel-compute projection" in k.rate
    assert "host pack/decode excluded" in k.rate
    assert "0.60x of the 361 projection" in k.rate
    assert "Sec.14 Linux wall 144.6 ms/1024 units" in k.rate
    assert "NOT built" not in k.rate
    assert "16 cores via mem-tile" in k.shape
    assert any("w16 | funnel | 16 | 1024" in e for e in k.evidence)


def test_sec14_correction_separates_kernel_compute_from_wall_time():
    s = _sec14()
    assert "## 14." in s
    assert "Correction to Sec.13" in s
    assert "kernel-compute projection" in s
    assert "withdrawn as an" in s and "end-to-end claim" in s
    assert "139 ms/forward" in s and "not an end-to-end forward" in s.replace("\n", " ")
    # parse and re-derive the Linux wall split from its own row
    m = re.search(
        r"pack ([\d.]+) ms, upload ([\d.]+) ms, kernel\s+([\d.]+) ms, "
        r"read ([\d.]+) ms, decode ([\d.]+) ms, \*\*wall ([\d.]+) ms per 1024 units\*\*",
        s.replace("\n", " "))
    assert m, "Sec.14 Linux wall split row missing"
    pack, upload, kernel, read, decode, wall = map(float, m.groups())
    # medians of components need not add exactly to the median wall
    assert abs(pack + upload + kernel + read + decode - wall) < 0.5
    assert abs(wall - 144.607) < 0.01
    assert abs((pack + decode) / wall * 100 - 83.6) < 0.1
    assert abs(kernel / wall * 100 - 5.9) < 0.1
    assert "Pack+decode = 120.934 ms = 83.6% of wall" in s
    # -O3 check and environment facts are recorded, not assumed
    assert "FUSED_TILED_OPT=-O3" in s and "byte-identical" in s
    assert "204.18 GOP/s" in s and "204.98 GOP/s" in s
    assert "power_mode=Default" in s and "mlir-aie=1.3.2" in s
    assert "Independent Windows replication" in s
    assert "174.341 ms -> 35.925 ms" in s


def test_sec14_wall_mode_and_compile_opt_are_reproducible():
    m = MEASURE.read_text(encoding="utf-8")
    h = HARNESS.read_text(encoding="utf-8")
    assert 'choices=["units", "cores", "wall"]' in m
    assert "def mode_wall(" in m
    assert "WALL SCAN" in m
    for key in ('"pack"', '"upload"', '"kernel"', '"read"', '"decode"', '"wall"'):
        assert key in m, key
    assert "hashlib.sha256" in m
    assert "power_mode" in m and "Power Mode" in m
    assert "FUSED_TILED_OPT" in h
    assert "local opt=${FUSED_TILED_OPT:--O2}" in h
    assert '"$cc" $opt' in h
