#!/usr/bin/env python3
"""Measure unfused vs fused-epilogue bf16 GEMM kernels on the NPU (#176).

Discipline is #156's: conversions OUTSIDE the timed region, >=40 interleaved
samples in ONE session, the within-session SPREAD REPORTED (min/median/max +
histogram), no cross-session ms comparison. The three variants share one weight
matrix, one activation, one device, one process.

Also checks correctness: fused output vs host reference = activation(unfused
output) on the same input (bf16 math in float32 then cast), cosine + max abs diff.
"""
from __future__ import annotations
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import ml_dtypes


VARIANTS = ("unfused", "silu", "gelu")


def act(x: np.ndarray, variant: str) -> np.ndarray:
    xf = x.astype(np.float32)
    if variant == "unfused":
        return x
    if variant == "silu":
        sig = 1.0 / (1.0 + np.exp(-xf))
        return (xf * sig).astype(ml_dtypes.bfloat16)
    t = np.tanh(0.79788456 * (xf + 0.044715 * xf ** 3))
    return (0.5 * xf * (1.0 + t)).astype(ml_dtypes.bfloat16)


def cosine(a, b):
    a = np.asarray(a, np.float32).ravel()
    b = np.asarray(b, np.float32).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def summarize(samples_ms):
    s = sorted(samples_ms)
    return {"n": len(s), "min": s[0], "median": statistics.median(s),
            "mean": statistics.fmean(s), "max": s[-1],
            "p25": s[len(s) // 4], "p75": s[(3 * len(s)) // 4]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--shape", default="ffn1")
    ap.add_argument("--M", type=int, default=4096)
    ap.add_argument("--K", type=int, default=384)
    ap.add_argument("--N", type=int, default=1536)
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import glob
    # path setup stays INSIDE main(): importing this module must not touch
    # sys.path (the frozen-seam tests pin the seam's own insertion).
    import torch  # noqa: F401  (venv torch before pyxrt, as the stack does)
    sys.path += glob.glob("/usr/lib/python3.*/site-packages")  # pyxrt lives there
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "serve"))
    from fast_kernel import FastNpuKernel  # frozen runner (serve/)

    rng = np.random.default_rng(7)
    A = (rng.standard_normal((args.M, args.K)) * 0.5).astype(ml_dtypes.bfloat16)
    B = (rng.standard_normal((args.K, args.N)) * 0.05).astype(ml_dtypes.bfloat16)
    # reference on CPU: exact accumulation in fp32, then epilogue
    ref_f32 = A.astype(np.float32) @ B.astype(np.float32)

    kernels = {}
    for v in VARIANTS:
        d = args.root / v
        k = FastNpuKernel(str(d / f"{args.shape}.xclbin"),
                          str(d / f"{args.shape}.insts.bin"),
                          args.M, args.K, args.N,
                          dtype_in=ml_dtypes.bfloat16,
                          dtype_out=ml_dtypes.bfloat16, weight=B)
        kernels[v] = k
    # warmup + correctness (outside the timed region)
    outs = {}
    for v in VARIANTS:
        for _ in range(3):
            outs[v] = kernels[v].run(A)
    acc = {}
    for v in VARIANTS:
        expect = act(outs["unfused"].astype(np.float32).astype(ml_dtypes.bfloat16), v)
        got = outs[v]
        acc[v] = {"vs_activation_of_unfused_cos": cosine(got, expect),
                  "vs_unfused_max_abs_diff": float(np.max(np.abs(
                      got.astype(np.float32) - expect.astype(np.float32)))),
                  "vs_cpu_f32_cos": cosine(got, act(ref_f32, v))}

    # The engine's CURRENT ffn1 path is: NPU unfused GEMM -> host torch
    # activation (engine/npu_bert.py: torch.nn.functional.gelu). So the fair
    # "does fusion win" comparison is unfused GEMM + host activation vs the
    # fused GEMM. Both timings are in the same interleaved round-robin.
    host_outs = {}
    for v in ("silu", "gelu"):
        t = torch.from_numpy(outs["unfused"].astype(np.float32))
        host_outs[v] = (torch.nn.functional.silu(t) if v == "silu"
                        else torch.nn.functional.gelu(t)).numpy()
    for v in ("silu", "gelu"):
        ref = host_outs[v].astype(ml_dtypes.bfloat16)
        acc[v]["vs_torch_host_cos"] = cosine(outs[v], ref) if v in outs else None
    extra_acc = {v: dict(acc[v]) for v in VARIANTS}
    for v in VARIANTS:
        if v in host_outs:
            extra_acc[v]["vs_torch_host_cos"] = cosine(outs[v], host_outs[v])
    times = {v: [] for v in VARIANTS}
    path_times = {"silu_path": [], "gelu_path": []}
    for r in range(args.samples):
        order = VARIANTS if r % 2 == 0 else tuple(reversed(VARIANTS))
        for v in order:
            t0 = time.perf_counter()
            kernels[v].run(A)
            times[v].append((time.perf_counter() - t0) * 1000.0)
        # current-engine-style path: unfused GEMM + host activation (both timed)
        for v in ("silu", "gelu"):
            t0 = time.perf_counter()
            y = kernels["unfused"].run(A)
            t = torch.from_numpy(y.astype(np.float32))
            _ = (torch.nn.functional.silu(t) if v == "silu"
                 else torch.nn.functional.gelu(t))
            path_times[f"{v}_path"].append((time.perf_counter() - t0) * 1000.0)

    report = {
        "device": "XDNA1 (NPU1, 4 AIE columns, bf16)",
        "shape": {"name": args.shape, "M": args.M, "K": args.K, "N": args.N},
        "samples": args.samples,
        "discipline": ("conversions+allocations outside timed region; round-robin "
                       "interleaved order; one session; microsecond host timer; "
                       "spread reported not averaged"),
        "variants": {
            v: {"stats_ms": summarize(times[v]), "accuracy": extra_acc[v],
                "histogram_ms": [round(t, 4) for t in times[v]]}
            for v in VARIANTS
        },
        "engine_path": {
            name: {"stats_ms": summarize(path_times[name]),
                   "histogram_ms": [round(t, 4) for t in path_times[name]]}
            for name in path_times
        },
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    # compact readable summary
    base = report["variants"]["unfused"]["stats_ms"]
    for v in VARIANTS:
        st = report["variants"][v]["stats_ms"]
        a = extra_acc[v]
        print(f"{v:8s} min={st['min']:.3f} med={st['median']:.3f} "
              f"max={st['max']:.3f} ms  cos={a['vs_cpu_f32_cos']:.6f} "
              f"host_cos={a.get('vs_torch_host_cos', 0):.6f} "
              f"diff_vs_act={a['vs_unfused_max_abs_diff']:.4f}  "
              f"delta_med={st['median'] - base['median']:+.3f} ms "
              f"({(st['median'] / base['median'] - 1) * 100:+.1f}%)")
    for name, d in report["engine_path"].items():
        st = d["stats_ms"]
        fused = report["variants"][name.replace("_path", "")]["stats_ms"]
        print(f"{name:11s} min={st['min']:.3f} med={st['median']:.3f} "
              f"max={st['max']:.3f} ms  vs fused med "
              f"{fused['median'] - st['median']:+.3f} ms "
              f"({(fused['median'] / st['median'] - 1) * 100:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
