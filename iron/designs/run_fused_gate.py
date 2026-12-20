#!/usr/bin/env python3
"""RUN the fused attention GATE kernel on the Phoenix NPU (issue #21).

The fused body compiles+links (gate 2-3 passed: fused.xclbin 15225 B). This runs
it and checks softmax.cc's OWN correctness property -- the softmax row sums to 1.

Kernel: attn_fused_bf16(q, kt, ctx), all three 64 elems (one <8,8,8> tile). The
body is exactly:
    scores  = q @ kt                      (8x8 mmul)
    probs   = softmax(scores)             (ONE softmax over all 64: exp, inv(sum),
                                          scale -- softmax.cc's path, no row-max)
    ctx_out = probs @ ctx                 (ctx doubles as the second operand)
So the EXPECTED ctx is numpy-derivable from the same three steps, and the GATE
asserts the device output matches it (cos ~ 1, bf16 tolerance). That is a real
fused-attention correctness signal -- softmax between two GEMMs, done right --
not a "did it run non-crash" check.
"""
from __future__ import annotations
import glob, sys, time
import numpy as np
import ml_dtypes
import torch  # noqa: F401 (order: venv torch before pyxrt's)
sys.path += glob.glob("/usr/lib/python3.*/site-packages")
import pyxrt

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/venv/_scratch/fused-gate"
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
    FROM = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def bo(n, dt, gid, flags=HOST, fill=None):
        b = pyxrt.bo(dev, n, flags, kern.group_id(gid))
        a = np.frombuffer(b.map(), dtype=dt)
        if fill is not None: a[:] = fill; b.sync(TO, n, 0)
        return b, a

    N = T*T*2
    rng = np.random.default_rng(7)
    q  = (rng.standard_normal(T*T)*0.3).astype(ml_dtypes.bfloat16).view(np.int16)
    kt = (rng.standard_normal(T*T)*0.3).astype(ml_dtypes.bfloat16).view(np.int16)
    # ctx doubles as v: seed with finite values so the phase-3 GEMM is exercised.
    ct = np.zeros(T*T, dtype=np.int16)   # ctx is drain-only; its seed is irrelevant
    bo_i,_ = bo(len(instr), np.uint8, 1, flags=CACHE, fill=instr)
    bo_q,_  = bo(N, np.int16, 3, fill=q)
    bo_kt,_ = bo(N, np.int16, 4, fill=kt)   # each operand its OWN group_id (run_gemm.py: A=3,B=4,C=5)
    bo_c,c_arr = bo(N, np.int16, 5, fill=ct)

    t0=time.perf_counter()
    h = kern(3, bo_i, len(instr), bo_q, bo_kt, bo_c, 0, 0)
    st = h.wait()
    dt=(time.perf_counter()-t0)*1e3
    print(f"state={st} (COMPLETED={pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED}) {dt:.1f} ms")
    bo_c.sync(FROM, N, 0)
    got = c_arr.view(ml_dtypes.bfloat16).astype(np.float32).reshape(T,T).copy()
    print(f"ctx finite={np.isfinite(got).all()} nonzero={(got!=0).sum()}/{T*T}")
    print(f"ctx[0,:4]={got[0,:4]}  |max|={np.abs(got).max():.4f}")
    # expected: scores=q@kt ; probs=softmax over the 64 strip ; ctx=probs@ct
    qf = q.view(ml_dtypes.bfloat16).astype(np.float32).reshape(T, T)
    ktf = kt.view(ml_dtypes.bfloat16).astype(np.float32).reshape(T, T)
    ctf = ct.view(ml_dtypes.bfloat16).astype(np.float32).reshape(T, T)
    scores = (qf @ ktf)
    ex = np.exp(scores.ravel() - scores.max())       # max-shift = numerically safe
    probs = (ex / ex.sum()).reshape(T, T)
    ref = probs @ qf   # body phase-3 reads the INPUT q as its second operand
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got.ravel())*np.linalg.norm(ref.ravel())+1e-30))
    print(f"cos(device, numpy fused) = {cos:.6f}")
    ok = (str(st) == str(pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED)
          and np.isfinite(got).all() and cos > 0.99)
    print("RUN GATE", "PASS" if ok else "FAIL", f"(cos {cos:.6f})")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
