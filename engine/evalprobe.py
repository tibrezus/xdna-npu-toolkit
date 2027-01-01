"""Fixed-probe-set NPU-vs-CPU correctness for registered embedders (#222).

One measurement ritual for every registry add: embed the same deterministic
probe sentences through the NPU backend and the CPU backend, and compare.
The default bar (0.998) is the published family's measured floor on PROBES,
truncated down -- see the MIN_COS provenance comment below and the measured
table in engine/README.md. Run it inside the NPU container from a repo
checkout:

    python -m engine.evalprobe -m minilm,arctic-embed-s --json /tmp/eval.json

Exit 0 = every model at or above `--min-cos`; exit 1 = any model below (the
JSON report says which). The probe set is a module constant — stable across
runs, so two runs of this module are comparable; NPU wall times are NOT
(distributions, never cross-run comparisons — BENCHMARK.md's rule applies to
latency, this module reports correctness only).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

MIN_COS = 0.998
# Pass bar = the measured floor of the published bert384 family on PROBES,
# truncated DOWN (same discipline as the coverage floor): the #222 container
# run measured min_cos 0.998163 (paraphrase-minilm-l12) as the family floor
# across minilm/arctic-embed-s/multi-qa-minilm/paraphrase-minilm-l12, with the
# incumbent minilm control at 0.998195 -- i.e. the 0.999 aspiration does NOT
# hold on an adversarial probe set, and pretending otherwise would make the
# bar pass on the drift it exists to catch. The near-duplicate probe pair
# amplifies absolute bf16 rounding into cosine, which is exactly what makes
# the statistic sensitive. (The bench VERIFY_TEXTS set scores higher --
# ~0.9987-0.9995 -- because its texts are easy; both numbers are recorded in
# engine/README.md.) Tighter than the boot selftest bar (0.99): catches real
# regressions (mis-compiled kernel, broken mask) without failing the family.

# Deterministic, diverse, short enough for the compiled seq=64 geometry:
# questions, statements, code, numbers, non-English, near-duplicates (the
# near-pair probes that embeddings must NOT collapse).
PROBES = (
    "How do I return a borrowed book after the library closed?",
    "The library closed, so how can I give back a borrowed book?",
    "A chef is simmering tomato sauce on the stove.",
    "def quicksort(arr): return arr if len(arr) < 2 else ...",
    "Der Satz beschreibt das Wetter in München im Herbst.",
    "In 1969, a crewed spacecraft first landed on the Moon.",
    "Reset my password because the login email never arrives.",
    "The cat slept on the warm keyboard overnight.",
    "3.14159 rounds to about 3.14 for most back-of-envelope math.",
    "Теги: как настроить резервное копирование базы данных?",
)

SCHEMA = "xdna-embed-evalprobe/1"


def _l2(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.clip(n, 1e-12, None)  # zero vector -> zero unit vector


def eval_model(spec, probes: tuple[str, ...] = PROBES, make=None) -> dict:
    """`min_cos`/`mean_cos` between the npu and cpu backends for `spec`.

    `make(backend_name) -> backend` is injectable for tests; production
    resolves `engine.backends.make_backend`, so the comparison is the real
    two-backend contract (same tokenizer, same pooling, same batching).
    """
    if make is None:
        from .backends import make_backend

        def make(name):
            return make_backend(name, spec)
    npu = make("npu")
    cpu = make("cpu")
    texts = list(probes)
    a = np.asarray(npu.embed(texts), dtype=np.float32)
    b = np.asarray(cpu.embed(texts), dtype=np.float32)
    if a.shape != b.shape or a.ndim != 2:
        raise RuntimeError(
            f"{spec.alias}: backend shapes disagree npu={a.shape} cpu={b.shape}")
    cos = (_l2(a) * _l2(b)).sum(axis=1)
    return {
        "alias": spec.alias,
        "hf_id": spec.hf_id,
        "dim": int(spec.dim),
        "n": len(probes),
        "min_cos": float(cos.min()),
        "mean_cos": float(cos.mean()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m engine.evalprobe",
        description="NPU-vs-CPU cosine check for registered embedders (#222)")
    p.add_argument("-m", "--models", required=True,
                   help="comma-separated registry aliases (npu-capable)")
    p.add_argument("--min-cos", type=float, default=MIN_COS,
                   help=f"pass threshold for min cosine (default {MIN_COS})")
    p.add_argument("--json", dest="json_out", default=None,
                   help="also write the JSON report to this path")
    args = p.parse_args(argv)

    from . import models

    rows = []
    failed = 0
    for alias in args.models.split(","):
        alias = alias.strip()
        if not alias:
            continue
        spec = models.resolve(alias)
        if spec.npu is None:
            print(f"{alias}: SKIP (not registered for the NPU)")
            continue
        row = eval_model(spec)
        row["ok"] = row["min_cos"] >= args.min_cos
        failed += 0 if row["ok"] else 1
        print(f"{alias}: min_cos={row['min_cos']:.6f} "
              f"mean_cos={row['mean_cos']:.6f} dim={row['dim']} n={row['n']} "
              f"{'PASS' if row['ok'] else 'FAIL'}")
        rows.append(row)

    if args.json_out:
        from pathlib import Path

        with Path(args.json_out).open("w", encoding="utf-8") as f:
            json.dump({"schema": SCHEMA, "min_cos_threshold": args.min_cos,
                       "probes": len(PROBES), "results": rows}, f, indent=2)
            f.write("\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
