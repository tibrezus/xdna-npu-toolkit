#!/usr/bin/env python3
"""RUN the TILED fused attention design on the Phoenix NPU (issue #21).

The Sec.11 gate (run_fused_gate.py) proved ONE 8x8x8 tile does scores -> LUT
softmax -> ctx. This runs the TILED body (attn_fused_tile_bf16) over a grid of
units: each unit is 128 query rows x S=64 keys x HD=128, tiled in M into 16
m-tiles of 8 rows, driven from ONE instruction stream (one worker loop over the
units x 16 m-tiles; the runtime sequence is 3 DMA tasks per core with repeat
dims, see fused_tiled_gate.py).

Correctness signal: the device ctx is compared against the numpy reference of
the SAME three steps (scores = Q@K^T ; row-softmax over 64 keys ; ctx =
probs@V), in blocked layout (fused_tiled_layout.py is the one home for the
layout + reference). cos ~ 1 is what "the tiled body is the attention
arithmetic, tiled" means.

Usage: run_fused_tiled.py <dir with attn_tiled.xclbin/insts> [units]
"""
from __future__ import annotations
import glob
import os
import sys
import time

import numpy as np
import ml_dtypes

import torch  # noqa: F401  (order: venv torch before pyxrt's)
sys.path += glob.glob("/usr/lib/python3.*/site-packages")
import pyxrt  # noqa: E402

from fused_tiled_layout import (MTILES, Q_TILE, FUNNEL_ROWS, UNIT_ELEMS,  # noqa: E402
                                pack_q, pack_funnel_q, pack_kv, unpack_ctx,
                                unpack_funnel_ctx, reference, HD, S)


def bf16(x):
    return x.astype(ml_dtypes.bfloat16)


def _meta(out):
    """Arm metadata written by build_attention_gemms.sh (flat by default)."""
    def rd(name, default=None):
        p = os.path.join(out, name)
        if not os.path.exists(p):
            return default
        return open(p).read().strip()
    layout = rd("layout", "flat")
    return dict(layout=layout,
                units=int(rd("units", "0") or 0),
                cores=int(rd("cores", "0") or 0),
                ncols=int(rd("ncols", "0") or 0),
                ucol=int(rd("ucol", "0") or 0))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/venv/_scratch/fused-tiled"
    meta = _meta(out)
    units = meta["units"] or (int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    funnel = meta["layout"] == "funnel"

    dev = pyxrt.device(0)
    xcl = pyxrt.xclbin(f"{out}/attn_tiled.xclbin")
    dev.register_xclbin(xcl)
    ctx = pyxrt.hw_context(dev, xcl.get_uuid())
    kname = [k.get_name() for k in xcl.get_kernels()][0]
    kern = pyxrt.kernel(ctx, kname)

    with open(f"{out}/attn_tiled.insts.bin", "rb") as f:
        instr = np.frombuffer(f.read(), dtype=np.uint8)

    HOST = pyxrt.bo.flags.host_only
    CACHE = pyxrt.bo.flags.cacheable
    TO = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    FROM = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def bo(n, dt, gid, flags=HOST, fill=None):
        b = pyxrt.bo(dev, n, flags, kern.group_id(gid))
        a = np.frombuffer(b.map(), dtype=dt)
        if fill is not None:
            a[:] = fill
            b.sync(TO, n, 0)
        return b, a

    rng = np.random.default_rng(1234)
    qs, ks, vs = [], [], []
    Q_parts, KV_parts = [], []
    for _ in range(units):
        qf = bf16(rng.standard_normal((2 * S, HD)) * 0.3).astype(np.float32)
        kf = bf16(rng.standard_normal((S, HD)) * 0.3).astype(np.float32)
        vf = bf16(rng.standard_normal((S, HD)) * 0.3).astype(np.float32)
        qs.append(qf); ks.append(kf); vs.append(vf)
        q_packed = pack_funnel_q(qf) if funnel else pack_q(qf)
        Q_parts.append(q_packed.reshape(-1))
        KV_parts.append(pack_kv(kf, vf).reshape(-1))
    Q = np.concatenate(Q_parts).astype(ml_dtypes.bfloat16).view(np.int16)
    KV = np.concatenate(KV_parts).astype(ml_dtypes.bfloat16).view(np.int16)
    C = np.zeros(units * UNIT_ELEMS, dtype=np.int16)

    bo_i, _ = bo(len(instr), np.uint8, 1, flags=CACHE, fill=instr)
    bo_q, _ = bo(Q.nbytes, np.int16, 3, fill=Q)
    bo_kv, _ = bo(KV.nbytes, np.int16, 4, fill=KV)
    bo_c, c_arr = bo(C.nbytes, np.int16, 5, fill=C)

    t0 = time.perf_counter()
    h = kern(3, bo_i, len(instr), bo_q, bo_kv, bo_c, 0, 0)
    st = h.wait()
    dt = (time.perf_counter() - t0) * 1e3
    ok_state = str(st) == str(pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED)
    print(f"state={st}  {dt:.1f} ms  units={units}")

    bo_c.sync(FROM, C.nbytes, 0)
    got_all = c_arr.view(ml_dtypes.bfloat16).astype(np.float32)

    worst = 1.0
    for u in range(units):
        cu = got_all[u * UNIT_ELEMS:(u + 1) * UNIT_ELEMS]
        if funnel:
            got = unpack_ctx(unpack_funnel_ctx(cu.reshape(
                FUNNEL_ROWS, MTILES // FUNNEL_ROWS, Q_TILE)))
        else:
            got = unpack_ctx(cu.reshape(MTILES, -1))
        ref = reference(qs[u], ks[u], vs[u])
        num = float(np.dot(got.ravel(), ref.ravel()))
        den = float(np.linalg.norm(got.ravel()) * np.linalg.norm(ref.ravel())) + 1e-30
        cos = num / den
        worst = min(worst, cos)
        if units <= 8 or u % max(1, units // 8) == 0:
            print(f"  unit {u}: cos(device, numpy fused) = {cos:.6f}  "
                  f"finite={np.isfinite(got).all()} nonzero={(got != 0).sum()}/{got.size}")
    print(f"layout={meta['layout']} units={units} cores={meta['cores']} "
          f"ncols={meta['ncols']} ucol={meta['ucol']}")
    ok = ok_state and worst > 0.99 and np.isfinite(got_all).all()
    print("RUN GATE", "PASS" if ok else "FAIL", f"(worst cos {worst:.6f})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
