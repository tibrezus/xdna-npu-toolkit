# Issue #21: the TILED fused attention design -- ONE instruction stream over the
# attention grid (whole_array's streaming shape: a compact runtime sequence whose
# DMA taps carry the repeat dims, a worker loop over the M-tiles, ping-pong FIFOs).
#
# One "unit" = one (b, kv-head) attention unit at Qwen3-0.6B shapes:
#   128 query rows (rep=2 x S=64) x S=64 keys x HD=128  ->  2.097 MMUL
# tiled across M into 16 m-tiles of 8 query rows. Frozen operands are the 8x8
# blocked layout the <8,8,8> mmul consumes (built in numpy by the harness):
#   Q  [units][16 m-tiles][1024]   : per m-tile 16 k-blocks of 8 rows x 8 hd
#   KV [units][16384]              : kt 128 blocks (16 kb x 8 keyb) | v 128 blocks
#   C  [units][16 m-tiles][1024]   : per m-tile 16 hd-blocks of 8 rows x 8 hd
# All three tensors are units x 16384 bf16 = 32 KB per unit, so DMA traffic is
# 96 KB/unit -- the attention traffic model (Sec.7.4: 50.3 MB/layer / 512 units).
#
# KV stays RESIDENT in L1 for the 16 m-tiles of its unit (depth-1 FIFO, 32 KB);
# Q and C stream per m-tile (2 KB, depth 2 = ping-pong). That is what makes the
# arithmetic intensity right: 96 KB / 2.097 MMUL = 0.046 B/MAC (a design that
# re-DMA'd KV per m-tile would pay 0.275 B/MAC and be DMA-bound).
# L1 budget per core: 32 + 2*2 + 2*2 = 40 KB (measured L1 limit ~60 KB, probe).
from ml_dtypes import bfloat16
import numpy as np
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU1

# One core per COLUMN: the shim tile has 2 input + 1 output DMA channels and this
# design needs all three (KV in, Q in, C out), so a second core in the SAME
# column would need the mem-tile (L2) funnel whole_array uses -- NOT built here.
# More columns = more shims = more cores, so the core-count scan needs the widest
# device. EVERY arm of a scan must use the SAME device geometry: the driver
# refuses a second hw_context once the partition geometry changes (err -19), so
# the scan uses NPU1() (4 cols) for 1..4 cores rather than Col1/Col2/Col3/4.
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern

MTILES = 16          # 8-query-row tiles per unit (128 rows)
Q_TILE = 1024        # 8 rows x 128 hd, in 16 blocked 8x8 groups
KV_TILE = 16384      # 128 kt blocks + 128 v blocks
UNIT_ELEMS = MTILES * Q_TILE   # 16384 elements per tensor per unit


def fused_tiled(dev, units, trace_size, n_cores=1):
    assert units % n_cores == 0, "units must divide over the cores"
    upc = units // n_cores        # units per core
    total = units * UNIT_ELEMS

    ty_q = np.ndarray[(Q_TILE,), np.dtype[bfloat16]]
    ty_kv = np.ndarray[(KV_TILE,), np.dtype[bfloat16]]
    ty_all = np.ndarray[(total,), np.dtype[bfloat16]]

    kern = Kernel("attn_fused_tile_bf16", "attn_tiled.a",
                  [ty_q, ty_kv, ty_q])

    workers, fifos = [], []
    for c in range(n_cores):
        f_kv = ObjectFifo(ty_kv, name=f"kv{c}", depth=1)
        f_q = ObjectFifo(ty_q, name=f"q{c}", depth=2)
        f_c = ObjectFifo(ty_q, name=f"c{c}", depth=2)

        def core_fn(of_kv, of_q, of_c, k):
            for _ in range_(upc):
                kv = of_kv.acquire(1)
                for _ in range_(MTILES):
                    q = of_q.acquire(1)
                    out = of_c.acquire(1)
                    k(q, kv, out)
                    of_q.release(1)
                    of_c.release(1)
                of_kv.release(1)

        workers.append(Worker(core_fn, fn_args=[f_kv.cons(), f_q.cons(),
                                                f_c.prod(), kern],
                              stack_size=0x4000))
        fifos.append((f_kv, f_q, f_c))

    rt = Runtime()
    with rt.sequence(ty_all, ty_all, ty_all) as (Q, KV, C):
        rt.start(*workers)
        for c, (f_kv, f_q, f_c) in enumerate(fifos):
            off = c * upc * UNIT_ELEMS
            # one tap per stream: dims 0,1 are 1; dim 2 repeats over the tiles,
            # dim 3 is the contiguous tile burst. The runtime emits ONE dma task
            # per stream (whole_array's compact-sequence trick).
            ktap = TensorAccessPattern((total,), off,
                                       [1, 1, upc, KV_TILE], [0, 0, KV_TILE, 1])
            qtap = TensorAccessPattern((total,), off,
                                       [1, 1, upc * MTILES, Q_TILE],
                                       [0, 0, Q_TILE, 1])
            rt.fill(f_kv.prod(), KV, tap=ktap)
            rt.fill(f_q.prod(), Q, tap=qtap)
            rt.drain(f_c.cons(), C, tap=qtap, wait=True)

    return Program(dev, rt).resolve_program()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("units", type=int, nargs="?", default=8)
    ap.add_argument("--cores", type=int, default=1, choices=[1, 2, 3, 4])
    a = ap.parse_args()
    print(fused_tiled(NPU1(), a.units, 0, n_cores=a.cores))
