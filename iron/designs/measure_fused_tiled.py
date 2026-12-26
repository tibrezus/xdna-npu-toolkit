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

Usage: measure_fused_tiled.py <dir> [--mode units|cores|wall] [--samples N]
  wall expects one arm directory and times the full host path (pack, upload,
  kernel submit/wait, read, decode) so kernel-only rate is never mistaken for
  end-to-end wall time.
"""
from __future__ import annotations
import argparse
import glob
import hashlib
import importlib.metadata as md
import os
import re
import subprocess
import sys
import time

import numpy as np
import ml_dtypes

import torch  # noqa: F401  (venue torch before pyxrt's)
sys.path += glob.glob("/usr/lib/python3.*/site-packages")
import pyxrt  # noqa: E402

from fused_tiled_layout import (MTILES, Q_TILE, FUNNEL_ROWS, UNIT_ELEMS,  # noqa: E402
                                pack_q, pack_funnel_q, pack_kv, unpack_ctx,
                                unpack_funnel_ctx, reference, HD, S)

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


def _read_meta(dir_u):
    def rd(name, default=None):
        p = os.path.join(dir_u, name)
        if not os.path.exists(p):
            return default
        return open(p).read().strip()
    layout = rd("layout", "flat")
    cores = int(rd("cores", "0") or 0)
    ncols = int(rd("ncols", "0") or 0)
    ucol = int(rd("ucol", "0") or 0)
    units = int(rd("units", "0") or 0)
    return dict(layout=layout, cores=cores, ncols=ncols, ucol=ucol, units=units)


def bench_one(dir_u, U, rng, meta=None):
    meta = meta or {"layout": "flat"}
    funnel = meta["layout"] == "funnel"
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
        q_packed = pack_funnel_q(qf) if funnel else pack_q(qf)
        Qp.append(q_packed.reshape(-1))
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
    for u in range(U):
        cu = got_all[u * UNIT_ELEMS:(u + 1) * UNIT_ELEMS]
        if funnel:
            got = unpack_ctx(unpack_funnel_ctx(cu.reshape(
                FUNNEL_ROWS, MTILES // FUNNEL_ROWS, Q_TILE)))
        else:
            got = unpack_ctx(cu.reshape(MTILES, -1))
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


def _scan_arms(d):
    arms = []
    for name in os.listdir(d):
        p = os.path.join(d, name)
        if not os.path.isdir(p) or not os.path.exists(os.path.join(p, "attn_tiled.xclbin")):
            continue
        meta = _read_meta(p)
        if not meta["cores"] and name.startswith("c") and name[1:].isdigit():
            meta["cores"] = int(name[1:])
        if not meta["cores"]:
            continue
        if not meta["units"]:
            try:
                meta["units"] = _units_of(p)
            except OSError:
                continue
        if not meta["ncols"]:
            meta["ncols"] = meta["cores"]
        if not meta["ucol"] and meta["ncols"]:
            meta["ucol"] = meta["units"] // max(1, meta["ncols"])
        arms.append((name, p, meta))
    arms.sort(key=lambda a: (a[2]["cores"], 0 if a[2]["layout"] == "flat" else 1, a[0]))
    return arms


def mode_cores(d, samples):
    arms = _scan_arms(d)
    if not arms:
        print(f"no arm directories with attn_tiled.xclbin under {d}")
        return 1
    if len(arms) > 6:
        print(f"WARNING: {len(arms)} arms > 6 open hw_contexts per process")
        return 1
    rng = np.random.default_rng(4321)
    data, cos_min = {}, 1.0
    for name, path, meta in arms:
        units = meta["units"]
        dev, ts, sample, cos = bench_one(path, units, rng, meta)
        data[name] = (units, ts, sample, dev, meta)
        cos_min = min(cos_min, cos)
    for _ in range(samples):
        for name, _, _ in arms:
            data[name][2]()

    print(f"CORE SCAN ({samples} samples/arm, interleaved, one session) "
          f"worst cos over ALL units {cos_min:.6f}")
    print(f"{'arm':>8} {'layout':>7} {'cores':>5} {'units':>5} {'MMUL':>8} "
          f"{'med_us':>9} {'spread':>7} {'agg_GOP/s':>10} {'per_core':>8} "
          f"{'fwd_ms':>7} {'DMA_GB/s':>8}  histogram_us (top5 buckets)")
    rows = {}
    for name, _, _ in arms:
        units, ts0, _, _, meta = data[name]
        ts = sorted(ts0)
        med = ts[len(ts) // 2]
        agg = units * UNITS_MMUL / (med * 1e3)
        rows[name] = (meta, units, med, agg)
        print(f"{name:>8} {meta['layout']:>7} {meta['cores']:>5} {units:>5} "
              f"{units*UNITS_MMUL:>8.2f} {med*1e6:>9.0f} "
              f"{ts[-1]/ts[0]:>7.2f} {agg:>10.2f} {agg/meta['cores']:>8.2f} "
              f"{FORWARD_MMUL/agg*1e3:>7.0f} "
              f"{agg*BYTES_PER_UNIT/(UNITS_MMUL*1e6):>8.2f}  {_hist(ts)}")

    flat = next((n for n, (m, _, _, _) in rows.items() if m["layout"] == "flat"
                 and m["cores"] == 4), None)
    funnel = sorted(((n, r) for n, r in rows.items() if r[0]["layout"] == "funnel"),
                    key=lambda x: x[1][0]["cores"])
    if flat and funnel:
        fm, fu, fmed, fagg = rows[flat]
        print("\nSAME-SESSION  flat 4-core (1 col x 1 core, 4 shims) vs "
              "funnel 4-core (1 col x 4 rows, mem-tile funnel)")
        for name, (m, units, med, agg) in funnel:
            if m["cores"] == 4:
                print(f"  {name} vs {flat}: med {med*1e6:.0f} vs {fmed*1e6:.0f} us "
                      f"({med/fmed:.2f}x), agg {agg:.1f} vs {fagg:.1f} GOP/s "
                      f"({agg/fagg:.2f}x), per-core {agg/4:.2f} vs {fagg/4:.2f}")
    if funnel:
        w4 = next(((n, r) for n, r in funnel if r[0]["cores"] == 4), None)
        w16 = next(((n, r) for n, r in funnel if r[0]["cores"] == 16), None)
        if w4:
            base_agg = w4[1][3]
            base_pc = base_agg / 4
            print("\nFUNNEL SCALING  (per-core rate vs the 4-row arm, and forward price)")
            for name, (m, units, med, agg) in funnel:
                fwd = FORWARD_MMUL / agg * 1e3
                eff = (agg / m["cores"]) / base_pc
                print(f"  {name}: {m['cores']} cores {agg:.1f} GOP/s  "
                      f"per-core {agg/m['cores']:.2f}  eff {eff:.2f}  "
                      f"forward {fwd:.0f} ms  (traffic floor {TRAFFIC_MS:.0f} ms -> "
                      f"{max(fwd, TRAFFIC_MS):.0f} ms; vs host "
                      f"{HOST_SPAN_MS[0]:.0f}-{HOST_SPAN_MS[1]:.0f} "
                      f"{'wins' if max(fwd, TRAFFIC_MS) < HOST_SPAN_MS[0] else 'loses'} "
                      f"{HOST_SPAN_MS[0]/max(fwd, TRAFFIC_MS):.2f}-"
                      f"{HOST_SPAN_MS[1]/max(fwd, TRAFFIC_MS):.2f}x)")
        if w16:
            m, units, med, agg = w16[1]
            fwd_c = FORWARD_MMUL / agg * 1e3
            fwd = max(fwd_c, TRAFFIC_MS)
            print(f"\nMEASURED 16-CORE: {agg:.1f} GOP/s (median {med*1e6:.0f} us, "
                  f"{units} units), compute {fwd_c:.0f} ms/forward, traffic "
                  f"{TRAFFIC_MS:.0f} ms -> {fwd:.0f} ms/forward")
            print(f"  Sec.12 projection (22.5 GOP/s x 16 = 361 GOP/s) -> "
                  f"{'MATCHED' if agg >= 361 * 0.95 else 'BELOW'} "
                  f"({agg/361:.2f}x of projection)")
            print(f"  vs 114 ms floor: {'WINS' if fwd < FLOOR_MS else 'LOSES'} "
                  f"({fwd/FLOOR_MS:.2f}x); vs host span "
                  f"{HOST_SPAN_MS[0]/fwd:.2f}-{HOST_SPAN_MS[1]/fwd:.2f}x faster")
    print(f"  floor per-core rate: {FLOOR_PER_CORE_GOP:.1f} GOP/s "
          f"({FLOOR_GOP:.0f} over {FLOOR_CORES} cores)")
    return 0


def _units_of(dir_u):
    """the `units` a c<N> design was built with (build_fused_tiled writes it)."""
    with open(os.path.join(dir_u, "units")) as f:
        return int(f.read().strip())


def _platform_env():
    """Best-effort environment record for wall measurements (power mode + toolchain)."""
    info = {}
    try:
        p = subprocess.run(["xrt-smi", "examine", "--report", "platform"],
                           capture_output=True, text=True, timeout=10)
        m = re.search(r"Power Mode\s*:\s*(\S+)", p.stdout)
        info["power_mode"] = m.group(1) if m else "unknown"
    except Exception as e:  # pragma: no cover - device-host metadata is best effort
        info["power_mode"] = f"unavailable({type(e).__name__})"
    for k, dist in (("mlir-aie", "mlir-aie"), ("llvm-aie", "llvm-aie"),
                    ("numpy", "numpy"), ("ml-dtypes", "ml-dtypes")):
        try:
            info[k] = md.version(dist)
        except Exception:
            info[k] = "unknown"
    return info


def _decode_wall(raw, units, funnel):
    """Raw int16 output -> row-major FP32 [units, 2*S, HD] (host decode)."""
    got = raw.view(ml_dtypes.bfloat16).astype(np.float32)
    out = np.empty((units, 2 * S, HD), dtype=np.float32)
    for u in range(units):
        cu = got[u * UNIT_ELEMS:(u + 1) * UNIT_ELEMS]
        if funnel:
            cu = unpack_funnel_ctx(cu.reshape(
                FUNNEL_ROWS, MTILES // FUNNEL_ROWS, Q_TILE))
        out[u] = unpack_ctx(cu.reshape(MTILES, -1))
    return out


def mode_wall(dir_u, samples):
    """End-to-end host wall split for ONE arm, timed from prepared FP32 arrays."""
    meta = _read_meta(dir_u)
    if not meta["units"]:
        try:
            meta["units"] = _units_of(dir_u)
        except OSError:
            meta["units"] = 1
    units = meta["units"]
    funnel = meta["layout"] == "funnel"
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

    rng = np.random.default_rng(4321)
    qs, ks, vs = [], [], []
    for _ in range(units):
        qf = (rng.standard_normal((2 * S, HD)) * 0.3).astype(ml_dtypes.bfloat16).astype(np.float32)
        kf = (rng.standard_normal((S, HD)) * 0.3).astype(ml_dtypes.bfloat16).astype(np.float32)
        vf = (rng.standard_normal((S, HD)) * 0.3).astype(ml_dtypes.bfloat16).astype(np.float32)
        qs.append(qf); ks.append(kf); vs.append(vf)

    def make_inputs():
        Q = np.concatenate([
            (pack_funnel_q(q) if funnel else pack_q(q)).reshape(-1)
            for q in qs]).astype(ml_dtypes.bfloat16).view(np.int16)
        KV = np.concatenate([
            pack_kv(k, v).reshape(-1) for k, v in zip(ks, vs)]
        ).astype(ml_dtypes.bfloat16).view(np.int16)
        return Q, KV

    Q0, KV0 = make_inputs()
    bo_i, _ = bo(len(instr), np.uint8, 1, flags=CACHE, fill=instr)
    bo_q, q_arr = bo(Q0.nbytes, np.int16, 3, fill=Q0)
    bo_kv, kv_arr = bo(KV0.nbytes, np.int16, 4, fill=KV0)
    bo_c, c_arr = bo(units * UNIT_ELEMS * 2, np.int16, 5,
                     fill=np.zeros(units * UNIT_ELEMS, dtype=np.int16))

    def launch():
        h = kern(3, bo_i, len(instr), bo_q, bo_kv, bo_c, 0, 0)
        st = h.wait()
        assert str(st) == str(pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED), st

    launch()
    bo_c.sync(FROM, c_arr.nbytes, 0)
    gate_raw = c_arr.copy()
    gate = _decode_wall(gate_raw, units, funnel)
    worst = 1.0
    for u in range(units):
        ref = reference(qs[u], ks[u], vs[u])
        num = float(np.dot(gate[u].ravel(), ref.ravel()))
        den = float(np.linalg.norm(gate[u]) * np.linalg.norm(ref)) + 1e-30
        worst = min(worst, num / den)
        assert np.isfinite(gate[u]).all()
    assert worst > 0.99, worst
    gate_digest = hashlib.sha256(gate_raw.tobytes()).hexdigest()

    ts = {k: [] for k in ("pack", "upload", "kernel", "read", "decode", "wall")}
    for _ in range(samples):
        t0 = time.perf_counter()
        Q, KV = make_inputs()
        t1 = time.perf_counter()
        q_arr[:] = Q
        kv_arr[:] = KV
        bo_q.sync(TO, Q.nbytes, 0)
        bo_kv.sync(TO, KV.nbytes, 0)
        t2 = time.perf_counter()
        launch()
        t3 = time.perf_counter()
        bo_c.sync(FROM, c_arr.nbytes, 0)
        raw = c_arr.copy()
        t4 = time.perf_counter()
        decoded = _decode_wall(raw, units, funnel)
        t5 = time.perf_counter()
        assert np.isfinite(decoded).all()
        assert hashlib.sha256(raw.tobytes()).hexdigest() == gate_digest
        for k, v in (("pack", t1 - t0), ("upload", t2 - t1),
                     ("kernel", t3 - t2), ("read", t4 - t3),
                     ("decode", t5 - t4), ("wall", t5 - t0)):
            ts[k].append(v)

    med = {k: sorted(v)[len(v) // 2] * 1e3 for k, v in ts.items()}
    print(f"WALL SCAN ({samples} samples, one session) layout={meta['layout']} "
          f"cores={meta['cores']} units={units} worst cos {worst:.6f}")
    print(f"  median ms: pack {med['pack']:.3f}  upload {med['upload']:.3f}  "
          f"kernel {med['kernel']:.3f}  read {med['read']:.3f}  "
          f"decode {med['decode']:.3f}  wall {med['wall']:.3f}  "
          f"(spread {max(ts['wall']) / min(ts['wall']):.2f}x)")
    print(f"  share: pack {100 * med['pack'] / med['wall']:.1f}%  "
          f"kernel {100 * med['kernel'] / med['wall']:.1f}%  "
          f"decode {100 * med['decode'] / med['wall']:.1f}%  "
          f"read {100 * med['read'] / med['wall']:.1f}%  "
          f"upload {100 * med['upload'] / med['wall']:.1f}%")
    env = _platform_env()
    print("  env " + " ".join(f"{k}={v}" for k, v in env.items()))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="/venv/_scratch/fused-tiled")
    ap.add_argument("--mode", choices=["units", "cores", "wall"], default="units")
    ap.add_argument("--samples", type=int, default=40)
    a = ap.parse_args()
    if a.mode == "wall":
        return mode_wall(a.dir, a.samples)
    return mode_units(a.dir, a.samples) if a.mode == "units" else mode_cores(a.dir, a.samples)


if __name__ == "__main__":
    raise SystemExit(main())
