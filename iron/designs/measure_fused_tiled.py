#!/usr/bin/env python3
"""Sustained rate of the TILED fused attention body (issue #21).

The Sec.11 gate answered "does the fused body exist/run" at ONE 8x8 tile and was
DISPATCH-bound (148 us for 1024 MAC). The tiled body (attn_fused_tile_bf16: 8
query rows x S=64 keys x HD=128, tiled in M over 16 m-tiles, driven from ONE
instruction stream per core) is what makes the SUSTAINED-rate question askable:
is the ~263 GOP/s the 114 ms floor rests on reachable by a FUSED kernel?

Two modes (each is its own session -- the device allows only ~6 open hw_contexts
per process, and #156 forbids comparing ms across sessions anyway):

  units  (default) scan `units` per launch on ONE core, samples INTERLEAVED, and
         fit  t(U) = a + b*U.  a = launch/dispatch, b = sustained cost/unit; the
         SLOPE is the sustained rate, independent of the fixed dispatch a that a
         single-size measurement would fold in (Sec.7.6's trap).
  cores  scan N = 1..4 CORES (one per column, fixed units-per-core) and report
         aggregate + per-core sustained rate, the scaling efficiency, and the
         whole-forward price at that aggregate rate.

Constants are the record's: MMUL = 1 MAC in millions, GOP/s = MMUL/ms (Sec.7.3).
One attention unit = 128 rows x 64 keys x 128 hd x 2 GEMMs = 2.097152 MMUL, and
its one-pass DMA is 3 x 32 KB = 98304 B, so 512 units/layer x 28 layers =
1.409 GB/forward -- exactly Sec.7.4's traffic model (0.046875 B/MAC).
The per-row softmax adds one <8,8,8> row-sum mmul per m-tile (+0.39% of MACs);
the rate below charges the ATTENTION MACs only.

Discipline (#156): inputs converted + packed + synced OUTSIDE the timed region,
>=40 samples per arm, within-session SPREAD reported, per-sample HISTOGRAM
printed, no cross-session ms comparison.

Usage: measure_fused_tiled.py <dir> [--mode units|cores] [--samples N]
"""
from __future__ import annotations
import argparse
import glob
import os
import sys
import time

import numpy as np
import ml_dtypes

import torch  # noqa: F401  (venue torch before pyxrt's)
sys.path += glob.glob("/usr/lib/python3.*/site-packages")
import pyxrt  # noqa: E402

from fused_tiled_layout import (MTILES, UNIT_ELEMS,  # noqa: E402
                                pack_q, pack_kv, unpack_ctx, reference, HD, S)

UNITS_MMUL = 2.097152          # 128*64*128*2 MAC / 1e6
FORWARD_MMUL = 30.06           # Sec.7.4: 1073.7 MMUL/layer x 28 layers
BYTES_PER_UNIT = 3 * 32 * 1024  # Q, KV, C: 96 KB per unit
BYTES_PER_FORWARD = 512 * 28 * BYTES_PER_UNIT   # 1.409 GB (Sec.7.4)
DMA_GBPS = 12.7                # Sec.7.3: memcpy asymptote
TRAFFIC_MS = BYTES_PER_FORWARD / (DMA_GBPS * 1e6)   # 111 ms/forward
HOST_SPAN_MS = (394.0, 474.0)  # Sec.5 / Sec.6
FLOOR_GOP = 263.0              # Sec.7.4's floor rate (rb_s clean, 16 CORES)
FLOOR_MS = 114.0
FLOOR_CORES = 16               # rb_s was built --n-aie-cols 4 = 4 cols x 4 rows
FLOOR_PER_CORE_GOP = FLOOR_GOP / FLOOR_CORES   # 16.4 GOP/s per core


def _load(dir_u):
    dev = pyxrt.device(0)
    xcl = pyxrt.xclbin(os.path.join(dir_u, "attn_tiled.xclbin"))
    dev.register_xclbin(xcl)
    ctx = pyxrt.hw_context(dev, xcl.get_uuid())
    kname = [k.get_name() for k in xcl.get_kernels()][0]
    kern = pyxrt.kernel(ctx, kname)
    with open(os.path.join(dir_u, "attn_tiled.insts.bin"), "rb") as f:
        instr = np.frombuffer(f.read(), dtype=np.uint8)
    return dev, kern, instr


def bench_one(dir_u, U, rng):
    dev, kern, instr = _load(dir_u)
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

    qs, ks, vs, Qp, KVp = [], [], [], [], []
    for _ in range(U):
        qf = (rng.standard_normal((2 * S, HD)) * 0.3).astype(ml_dtypes.bfloat16).astype(np.float32)
        kf = (rng.standard_normal((S, HD)) * 0.3).astype(ml_dtypes.bfloat16).astype(np.float32)
        vf = (rng.standard_normal((S, HD)) * 0.3).astype(ml_dtypes.bfloat16).astype(np.float32)
        qs.append(qf); ks.append(kf); vs.append(vf)
        Qp.append(pack_q(qf).reshape(-1))
        KVp.append(pack_kv(kf, vf).reshape(-1))
    Q = np.concatenate(Qp).astype(ml_dtypes.bfloat16).view(np.int16)
    KV = np.concatenate(KVp).astype(ml_dtypes.bfloat16).view(np.int16)
    Cz = np.zeros(U * UNIT_ELEMS, dtype=np.int16)

    # build + pack + sync OUTSIDE any timed region
    bo_i, _ = bo(len(instr), np.uint8, 1, flags=CACHE, fill=instr)
    bo_q, _ = bo(Q.nbytes, np.int16, 3, fill=Q)
    bo_kv, _ = bo(KV.nbytes, np.int16, 4, fill=KV)
    bo_c, c_arr = bo(Cz.nbytes, np.int16, 5, fill=Cz)

    def once():
        h = kern(3, bo_i, len(instr), bo_q, bo_kv, bo_c, 0, 0)
        st = h.wait()
        assert str(st) == str(pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED), st

    once()                                   # warmup (untimed)
    bo_c.sync(FROM, Cz.nbytes, 0)            # correctness check (untimed)
    got_all = c_arr.view(ml_dtypes.bfloat16).astype(np.float32)
    cos = 1.0
    for u in range(min(U, 2)):
        got = unpack_ctx(got_all[u * UNIT_ELEMS:(u + 1) * UNIT_ELEMS].reshape(MTILES, -1))
        ref = reference(qs[u], ks[u], vs[u])
        num = float(np.dot(got.ravel(), ref.ravel()))
        den = float(np.linalg.norm(got.ravel()) * np.linalg.norm(ref.ravel())) + 1e-30
        cos = min(cos, num / den)

    ts = []

    def sample():
        t0 = time.perf_counter()
        once()
        ts.append(time.perf_counter() - t0)

    return dev, ts, sample, cos


def _hist(ts):
    h = {}
    for t in ts:
        k = round(t * 1e6)
        h[k] = h.get(k, 0) + 1
    return " ".join(f"{k}x{n}" for k, n in sorted(h.items(), key=lambda kv: -kv[1])[:5])


def mode_units(d, samples):
    Us = sorted(int(p[len("u"):]) for p in os.listdir(d)
                if p.startswith("u") and p[1:].isdigit()
                and os.path.exists(os.path.join(d, p, "attn_tiled.xclbin")))
    if not Us:
        print(f"no u<N>/attn_tiled.xclbin under {d}")
        return 1
    if len(Us) > 6:
        print(f"WARNING: {len(Us)} arms ({Us}) but the NPU driver allows only 6 open "
              f"hw_contexts per process -- build/point at <=6 arms "
              f"(build_fused_tiled builds 2 4 8 16 64 128).")
        return 1
    rng = np.random.default_rng(1234)
    arms, cos_min = {}, 1.0
    for U in Us:
        dev, ts, sample, cos = bench_one(os.path.join(d, f"u{U}"), U, rng)
        arms[U] = (dev, ts, sample)
        cos_min = min(cos_min, cos)
    for _ in range(samples):
        for U in Us:
            arms[U][2]()

    print(f"UNITS SCAN ({samples} samples/arm, interleaved, one session) "
          f"worst cos {cos_min:.6f}")
    print(f"{'units':>6} {'MMUL':>8} {'min_us':>9} {'med_us':>9} {'max_us':>9} "
          f"{'spread':>7} {'med_GOP/s':>10}  histogram_us (top5 buckets)")
    meds = {}
    for U in Us:
        ts = sorted(arms[U][1])
        med = ts[len(ts) // 2]
        meds[U] = med
        print(f"{U:>6} {U*UNITS_MMUL:>8.2f} {ts[0]*1e6:>9.0f} {med*1e6:>9.0f} "
              f"{ts[-1]*1e6:>9.0f} {ts[-1]/ts[0]:>7.2f} "
              f"{U*UNITS_MMUL/(med*1e3):>10.2f}  {_hist(ts)}")

    xs = np.array(Us, dtype=float)
    ys = np.array([meds[U] * 1e3 for U in Us])          # ms
    A = np.vstack([np.ones_like(xs), xs]).T
    (a, b), *_ = np.linalg.lstsq(A, ys, rcond=None)
    r2 = 1.0 - float(((ys - (a + b * xs)) ** 2).sum()) / (float(((ys - ys.mean()) ** 2).sum()) + 1e-30)
    rate = UNITS_MMUL / b
    print(f"\nFIT  t(ms) = {a*1e3:.1f} us + {b*1e3:.2f} us/unit   (R^2 {r2:.4f} over {len(Us)} arms)")
    print(f"  sustained (slope) rate : {rate:.1f} GOP/s on 1 core")
    print(f"  dispatch intercept     : {a*1e3:.1f} us/launch")
    print(f"  floor per-core rate    : {FLOOR_PER_CORE_GOP:.1f} GOP/s "
          f"({FLOOR_GOP:.0f} GOP/s over {FLOOR_CORES} cores) -> "
          f"{rate / FLOOR_PER_CORE_GOP:.2f}x per core")
    print(f"  16-core projection     : {rate * FLOOR_CORES:.0f} GOP/s")
    fwd = FORWARD_MMUL / (rate * FLOOR_CORES) * 1e3
    print(f"  forward at 16-core     : compute {fwd:.0f} ms, traffic floor "
          f"{TRAFFIC_MS:.0f} ms -> {max(fwd, TRAFFIC_MS):.0f} ms/forward")
    print(f"    vs 114 ms floor {FLOOR_MS:.0f}: "
          f"{'WINS' if max(fwd, TRAFFIC_MS) < FLOOR_MS else 'LOSES'} "
          f"({max(fwd, TRAFFIC_MS) / FLOOR_MS:.2f}x);  vs host "
          f"{HOST_SPAN_MS[0]:.0f}-{HOST_SPAN_MS[1]:.0f}: "
          f"{HOST_SPAN_MS[0] / max(fwd, TRAFFIC_MS):.1f}-{HOST_SPAN_MS[1] / max(fwd, TRAFFIC_MS):.1f}x faster")
    return 0


def mode_cores(d, samples):
    arms = sorted(int(p[len("c"):]) for p in os.listdir(d)
                  if p.startswith("c") and p[1:].isdigit()
                  and os.path.exists(os.path.join(d, p, "attn_tiled.xclbin")))
    if not arms:
        print(f"no c<N>/attn_tiled.xclbin under {d}")
        return 1
    rng = np.random.default_rng(4321)
    data, cos_min = {}, 1.0
    for nc in arms:
        # units per arm = (units baked into that design); recover it from the dir
        units = _units_of(os.path.join(d, f"c{nc}"))
        dev, ts, sample, cos = bench_one(os.path.join(d, f"c{nc}"), units, rng)
        data[nc] = (units, ts, sample, dev)
        cos_min = min(cos_min, cos)
    for _ in range(samples):
        for nc in arms:
            data[nc][2]()

    print(f"CORE SCAN ({samples} samples/arm, interleaved, one session) "
          f"worst cos {cos_min:.6f}")
    print(f"{'cores':>5} {'units':>6} {'MMUL':>8} {'med_us':>9} {'spread':>7} "
          f"{'agg_GOP/s':>10} {'per_core':>9}  histogram_us (top5 buckets)")
    base = None
    for nc in arms:
        units, ts0, _, _ = data[nc]
        ts = sorted(ts0)
        med = ts[len(ts) // 2]
        agg = units * UNITS_MMUL / (med * 1e3)
        if nc == 1:
            base = agg
        print(f"{nc:>5} {units:>6} {units*UNITS_MMUL:>8.2f} {med*1e6:>9.0f} "
              f"{ts[-1]/ts[0]:>7.2f} {agg:>10.2f} {agg/nc:>9.2f}  {_hist(ts)}")
    print(f"\nSCALING  (per-core rate vs the 1-core arm, and the forward price)")
    for nc in arms:
        units, ts0, _, _ = data[nc]
        ts = sorted(ts0)
        med = ts[len(ts) // 2]
        agg = units * UNITS_MMUL / (med * 1e3)
        fwd = FORWARD_MMUL / agg * 1e3
        eff = (agg / nc) / base if base else float("nan")
        print(f"  {nc} core(s): {agg:.1f} GOP/s  eff {eff:.2f}  "
              f"forward {fwd:.0f} ms  (vs host {HOST_SPAN_MS[0]:.0f}-{HOST_SPAN_MS[1]:.0f} "
              f"{'wins' if fwd < HOST_SPAN_MS[0] else 'loses'} "
              f"{HOST_SPAN_MS[0]/fwd:.2f}-{HOST_SPAN_MS[1]/fwd:.2f}x)  "
              f"DMA {agg*BYTES_PER_UNIT/(UNITS_MMUL*1e6):.2f} GB/s")
    best = max(arms)
    units, ts0, _, _ = data[best]
    ts = sorted(ts0)
    agg = units * UNITS_MMUL / (ts[len(ts)//2] * 1e3)
    proj16 = agg / best * FLOOR_CORES
    fwd16 = max(FORWARD_MMUL / proj16 * 1e3, TRAFFIC_MS)
    print(f"  16-core projection from the {best}-core arm: {proj16:.0f} GOP/s -> "
          f"compute {FORWARD_MMUL / proj16 * 1e3:.0f} ms, traffic {TRAFFIC_MS:.0f} ms "
          f"-> {fwd16:.0f} ms/forward")
    print(f"  (16 cores need the mem-tile funnel: this build is 1 core/column,")
    print(f"   {best} columns = {best} cores; a 2nd core in a column needs the shim's")
    print(f"   DMA channels the whole_array mem-tile path provides -- NOT built.)")
    print(f"  floor per-core rate: {FLOOR_PER_CORE_GOP:.1f} GOP/s "
          f"({FLOOR_GOP:.0f} over {FLOOR_CORES} cores)")
    print(f"  NOTE the per-core column is RAW (it includes the fixed launch")
    print(f"  intercept the units-scan fit separates out as `a`); the multi-core")
    print(f"  EFFICIENCY it shows is what the projection above uses.")
    return 0


def _units_of(dir_u):
    """the `units` a c<N> design was built with (build_fused_tiled writes it)."""
    with open(os.path.join(dir_u, "units")) as f:
        return int(f.read().strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="/venv/_scratch/fused-tiled")
    ap.add_argument("--mode", choices=["units", "cores"], default="units")
    ap.add_argument("--samples", type=int, default=40)
    a = ap.parse_args()
    return mode_units(a.dir, a.samples) if a.mode == "units" else mode_cores(a.dir, a.samples)


if __name__ == "__main__":
    raise SystemExit(main())
