#!/usr/bin/env python3
"""Measure the fused attention GATE kernel's per-call cost (issue #21).

Gates 1-4 passed (compile/link/run, cos 0.999994). This answers the NEXT thing
the record asks -- does the fused arithmetic SUSTAIN the ~263 GOP/s Sec.7.4's
114 ms floor rests on? -- and is HONEST about what a SINGLE-TILE gate can say.

The gate processes ONE 8x8 tile: scores=q@kt (8x8 @ 8x8), softmax over the 64
strip, ctx=probs@q. That is 2*512 = 1024 MACs = 0.001024 MMUL (the record's
definition: 1 MAC, in millions). At that size a per-call measurement is
DISPATCH-bound, NOT compute-bound -- exactly Sec.7.6's route-A finding (the ~98 us
floor). So this measurement BOUNDS the arithmetic's expressibility and the
softmax's marginal cost per tile; it does NOT measure the SUSTAINED 263 GOP/s,
which needs the fused op tiled across MxN in ONE instruction stream (the whole_array
tb/pingpong loop), which is NOT built. The record must say which of the two it did.

Discipline is #156's: conversions OUTSIDE the timed region, >=40 interleaved
samples in ONE session, the within-session SPREAD REPORTED not averaged away, no
cross-session ms comparison. Prints the sample HISTOGRAM (a min/median/max triple
hides a second mode).
"""
from __future__ import annotations
import glob, sys, time
import numpy as np
import ml_dtypes
import torch  # noqa: F401 (venv torch before pyxrt's)
sys.path += glob.glob("/usr/lib/python3.*/site-packages")
import pyxrt


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/venv/_scratch/fused-gate"
    samples = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    T = 8
    dev = pyxrt.device(0)
    xcl = pyxrt.xclbin(f"{out}/fused.xclbin")
    dev.register_xclbin(xcl)
    ctx = pyxrt.hw_context(dev, xcl.get_uuid())
    kname = [k.get_name() for k in xcl.get_kernels()][0]
    kern = pyxrt.kernel(ctx, kname)

    with open(f"{out}/fused.insts.bin", "rb") as f:
        instr = np.frombuffer(f.read(), dtype=np.uint8)

    HOST = pyxrt.bo.flags.host_only; CACHE = pyxrt.bo.flags.cacheable
    TO = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE

    def bo(n, dt, gid, flags=HOST, fill=None):
        b = pyxrt.bo(dev, n, flags, kern.group_id(gid))
        a = np.frombuffer(b.map(), dtype=dt)
        if fill is not None:
            a[:] = fill; b.sync(TO, n, 0)
        return b, a

    N = T*T*2
    rng = np.random.default_rng(7)
    q  = (rng.standard_normal(T*T)*0.3).astype(ml_dtypes.bfloat16).view(np.int16)
    kt = (rng.standard_normal(T*T)*0.3).astype(ml_dtypes.bfloat16).view(np.int16)
    # build + convert + sync OUTSIDE any timing (Sec.7.1's contamination trap)
    bo_i,_  = bo(len(instr), np.uint8, 1, flags=CACHE, fill=instr)
    bo_q,_  = bo(N, np.int16, 3, fill=q)
    bo_kt,_ = bo(N, np.int16, 4, fill=kt)
    bo_c,_  = bo(N, np.int16, 5, fill=np.zeros(T*T, np.int16))

    def once():
        h = kern(3, bo_i, len(instr), bo_q, bo_kt, bo_c, 0, 0)
        assert str(h.wait()) == str(pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED)

    once()  # warmup, untimed

    ts = []
    for _ in range(samples):
        t0 = time.perf_counter()
        once()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    hist = {}
    for t in ts:
        k = round(t*1e6); hist[k] = hist.get(k,0)+1
    med = ts[len(ts)//2]
    mmul = 2 * T*T*T / 1e6            # 2 GEMMs of 8*8*8 MACs each
    gop = mmul / (med*1e3)            # MMUL / ms = the record's GOP/s unit
    print(f"fused gate  {T}x{T} tile  2 GEMMs {mmul*1e6:.0f} MAC")
    print(f"  min {ts[0]*1e6:.0f}  med {med*1e6:.0f}  max {ts[-1]*1e6:.0f} us   "
          f"spread {ts[-1]/ts[0]:.2f}x  {gop:.2f} GOP/s  ({samples} samples)")
    print(f"  samples us: " + " ".join(f"{k}x{n}" for k,n in sorted(hist.items())[:12]))
    # The sustained-rate question this CANNOT answer (dispatch dominates a 1024-MAC
    # tile); state it so the record does not overclaim.
    print(f"  (NOTE) 1024 MAC in ~{med*1e6:.0f}us = dispatch-bound, NOT a sustained "
          f"rate; the 263 GOP/s question needs a MxN-tiled instruction stream, unbuilt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
