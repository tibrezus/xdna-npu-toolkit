#!/usr/bin/env python3
"""RUN + TIME the compiled bf16 attention-shape GEMMs on the Phoenix NPU.

Issue #21 (continues #154/#156). Before authoring any fused AIE2 kernel body, the
load-bearing unknown is WHERE attention's cost lives: per-instruction-stream
dispatch, or the arithmetic. Two artifacts `build_attention_gemms.sh` already
produces bracket that question at two points of the design space:

    unit   128x128 @ 128x64    = ONE attention unit's scores GEMM, ZERO GQA holes
    rb_s   1024x128 @ 128x512  = EIGHT units' rows AND cols flattened into ONE
                                 design, so it computes 64 block-pairs where only
                                 8 are useful (the NKV=8 hole waste)

`rb_s` therefore carries 8 units' worth of USEFUL work in one instruction stream,
`unit` carries 1. Their per-unit cost is exactly the prize a batched-unit design
(per-unit DMA, no holes, one stream -- the #21 item-2 mechanism) could win, and
it is measurable with NO new C++.

Sampling discipline is #156's, and it is the reason this script exists:
  * bf16 conversion and buffer fill happen OUTSIDE the timed region -- Sec.7.1
    shows a host-side conversion inside the timing manufactured the old 38 GOP/s
    rate that drove a wrong rejection;
  * >=40 samples in ONE session per shape, and the within-session SPREAD is
    REPORTED, not averaged or min-ed away -- Sec.7.2 shows best-of-N hid a 1.86x
    spread, and no cross-session ms comparison is ever made here.

XRT call shape is run_gemm.py's proven one (register_xclbin -> hw_context ->
kernel(ctx, name) -> kern(3, instr_bo, n, a, b, c, 0, 0)); dev.load_xclbin
returns EOPNOTSUPP on amdxdna firmware.
"""
from __future__ import annotations
import glob
import sys
import time

import numpy as np
import ml_dtypes

# pyxrt lives in the Arch system site-packages, deliberately never on PYTHONPATH
# (it also carries a slow torch build that must not shadow the venv's). Import
# the venv torch FIRST, then append -- the same order engine/backends.py uses.
import torch  # noqa: F401  (order matters; see engine/backends.py)
sys.path += glob.glob("/usr/lib/python3.*/site-packages")
import pyxrt  # noqa: E402


def measure(xclbin: str, insts: str, M: int, K: int, N: int, out_bf16: bool,
            samples: int, verify: bool) -> dict:
    dev = pyxrt.device(0)
    xcl = pyxrt.xclbin(xclbin)
    dev.register_xclbin(xcl)
    ctx = pyxrt.hw_context(dev, xcl.get_uuid())
    kname = [k.get_name() for k in xcl.get_kernels()][0]
    kern = pyxrt.kernel(ctx, kname)

    with open(insts, "rb") as f:
        instr = np.frombuffer(f.read(), dtype=np.uint8)
    instr_bytes = len(instr)

    HOST_ONLY = pyxrt.bo.flags.host_only
    CACHEABLE = pyxrt.bo.flags.cacheable
    TO_DEV = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    FROM_DEV = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def make_bo(nbytes: int, dtype, gid: int, flags=HOST_ONLY, fill=None):
        bo = pyxrt.bo(dev, nbytes, flags, kern.group_id(gid))
        arr = np.frombuffer(bo.map(), dtype=dtype)
        if fill is not None:
            arr[:] = fill
            bo.sync(TO_DEV, nbytes, 0)
        return bo, arr

    # ---- inputs: built + converted + synced OUTSIDE any timed region ----
    rng = np.random.default_rng(1234)
    A_src = (rng.standard_normal(M * K) * 0.05).astype(ml_dtypes.bfloat16)
    B_src = (rng.standard_normal(K * N) * 0.05).astype(ml_dtypes.bfloat16)
    out_dtype = np.int16 if out_bf16 else np.int32
    item = 2 if out_bf16 else 4

    bo_i, _ = make_bo(instr_bytes, np.uint8, 1, flags=CACHEABLE, fill=instr)
    bo_a, _ = make_bo(A_src.nbytes, out_dtype, 3, fill=A_src.view(out_dtype))
    bo_b, _ = make_bo(B_src.nbytes, out_dtype, 4, fill=B_src.view(out_dtype))
    bo_c, c_arr = make_bo(M * N * item, out_dtype, 5, fill=np.zeros(M * N, dtype=out_dtype))

    def once():
        h = kern(3, bo_i, instr_bytes, bo_a, bo_b, bo_c, 0, 0)
        st = h.wait()
        assert str(st) == str(pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED), st

    once()   # warmup + a first real execution, untimed

    cos = float("nan")
    if verify:
        bo_c.sync(FROM_DEV, M * N * item, 0)
        got = c_arr.view(ml_dtypes.bfloat16 if out_bf16 else out_dtype
                         ).astype(np.float32).reshape(M, N).copy()
        ref = (A_src.astype(np.float32).reshape(M, K)
               @ B_src.astype(np.float32).reshape(K, N))
        if out_bf16:
            ref = ref.astype(ml_dtypes.bfloat16).astype(np.float32)
        num = np.dot(got.ravel(), ref.ravel())
        den = np.linalg.norm(got.ravel()) * np.linalg.norm(ref.ravel()) + 1e-30
        cos = float(num / den)

    # ---- ONE session, >=40 samples, no re-fill between samples ----
    ts = []
    for _ in range(samples):
        t0 = time.perf_counter()
        once()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    # A 3 ms max against a 0.27 ms median is NOT a spread, it is a SECOND
    # MODE. Summarising with min/med/max hides whether the shape is one
    # tight band with rare stalls or bimodal, and #156's discipline is that
    # the distribution, not the median, is what gets quoted.
    hist = {}
    for t in ts:
        hist[round(t * 1e3, 1)] = hist.get(round(t * 1e3, 1), 0) + 1
    bands = sorted(hist.items())
    # MMUL uses the RECORD's definition so the rates are comparable to Sec.7.3's
    # 263 GOP/s: one MAC is ONE count, printed in millions (rb_s = 1024*128*512
    # = 67.1, which is exactly the 67.1 MMUL Sec.3 and Sec.7.4 both quote), and
    # the record's "GOP/s" is MMUL/ms -- check: 4096*3072*1024/22.9 ms = 563,
    # matching its 562 GOP/s anchor. A second definition of the same symbol here
    # would be a second home that drifts.
    mmul = M * K * N / 1e6
    traffic = (M * K + K * N + M * N) * item
    return dict(M=M, K=K, N=N, hist=bands, mmul=mmul, traffic_mb=traffic / 2**20,
                min_ms=ts[0] * 1e3, med_ms=ts[len(ts) // 2] * 1e3, max_ms=ts[-1] * 1e3,
                spread=ts[-1] / ts[0], samples=len(ts), cos=cos, insts_bytes=instr_bytes)


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "/venv/_scratch/attn-base"
    samples = int(sys.argv[2]) if len(sys.argv) > 2 else 44

    # units = how many ATTENTION units' worth of USEFUL work one call carries.
    # unit: 128 rows = 2 q-heads x 64 ctx, 64 cols -> one (b, qh) unit's scores.
    # rb_s: 1024 rows = 16 q-heads x 64 ctx (one batch's q-heads for ONE kv head),
    #       512 cols = 8 kv-heads x 64 ctx -> 8 useful units + 8x holes.
    shapes = [("unit", 128, 128, 64, 1),
              ("rb_s", 1024, 128, 512, 8),
              ("rb_v", 1024, 512, 128, 8),
              # #21 item-2's design point: the 8 units of ONE kv head stacked along
              # M with a SHARED k-strip -> zero holes; 8 units' work, 1 call.
              ("flat", 1024, 128, 64, 8),
              ("flat_v", 1024, 64, 128, 8)]
    print(f"shape {'':6s} MxK@KxN      min   med   max ms  spread  us/unit  cos  "
          f"MMUL  GB/s")
    for tag, M, K, N, units in shapes:
        r = measure(f"{out}/{tag}.xclbin", f"{out}/{tag}.insts.bin",
                    M, K, N, out_bf16=True, samples=samples, verify=True)
        gbs = (r["traffic_mb"] * 2**20) / (r["med_ms"] * 1e-3) / 1e9
        gop = r["mmul"] / r["med_ms"]
        print(f"{tag:6s} {M}x{K}@{K}x{N}  {r['min_ms']:.3f} {r['med_ms']:.3f} "
              f"{r['max_ms']:.3f}  {r['spread']:.2f}x  {r['med_ms']*1e3/units:6.1f} "
              f"{r['cos']:.6f} {r['mmul']:.1f} MMUL {gop:.0f} GOP/s {gbs:.2f} GB/s  "
              f"{r['samples']} smples insts {r['insts_bytes']} B")
        # the DISTRIBUTION, not the summary: which of these shapes is bimodal
        # and how wide its tight band is, is what a later session must be able
        # to compare against without re-deriving it from min/max.
        print("        samples ms: " + " ".join(f"{k}x{n}" for k, n in r["hist"]))
        print("    samples ms: " + " ".join(f"{k}x{n}" for k, n in r["hist"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
