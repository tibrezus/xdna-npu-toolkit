#!/usr/bin/env python3
"""In-situ attention-lever measurement: the only reproducible home for Sec.5's
component split (issue #154 ran it ad-hoc; no committed artifact existed) AND
the harness for #158's host-fusion arms.

The frozen `serve/qwen_forward.py` forward (ADR-0001) is not edited and not
imported-as-forward: this file RECOMPILES the same body (its own copy of the
loop, importing rmsnorm/apply_rope/_rope_cos_sin/geometry from the frozen
module) with timer probes around the named attention terms. GEMMs go through
the REAL device backend (`qwen_backend.QwenBf16Backend`) -- a numpy stand-in
inflates the denominator and manufactured part of #158's earlier over-claim.

Arms (--arm):
  eager   the frozen block verbatim (baseline; also the Sec.5 split table)
  sdpa    torch.nn.functional.scaled_dot_product_attention (host fusion, #158)

Sampling discipline is #156's, not optional: best-of-N interleaved in ONE
session, weights/inputs prepared OUTSIDE the timed region, and ms figures are
NEVER compared across sessions -- the within-session spread at these shapes is
1.8-1.9x on device calls.

Run inside the NPU stack (needs /dev/accel and the venv volumes):
  ./containers/npu-stack/run.sh python iron/designs/bench_attention_lever.py
Weights resolve via serve/qwen_forward.py::find_weights (QWEN_WEIGHTS /
XDNA_HOME / HF cache); inside the stack the HF cache must be mounted to match.
"""
from __future__ import annotations
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

# pyxrt ships in the Arch SYSTEM site-packages, NOT the venv. This append MUST
# stay BELOW the torch import (engine/backends.py:58 pattern): the system dir
# carries Arch's slow torch build and would shadow the venv's if it came first
# -- the guard in tests/test_attention_adoption.py checks that ORDER and this
# file had it wrong on first write.
sys.path.append("/usr/lib/python3.14/site-packages")
sys.path.insert(0, "/repo/serve")

from qwen_forward import (  # noqa: E402
    NQ, NKV, HD, apply_rope, rmsnorm, load_model, find_weights, _rope_cos_sin,
)

B, S = 64, 64  # serve/bench_qwen.py's shapes
REP = NQ // NKV


def make_forward(arm: str, backend, split: dict[str, float], *,
                 cast: str = "bf16", mask_mode: str = "attn"):
    # cast/mask vary the SDPA call so Sec.8.1's four variants are ALL artifact-
    # runnable from THIS file (a record that cites a probe nobody can re-run is
    # not reproducible). "bf16" drops q,k to v's dtype; "fp32" widens v to q,k's
    # (measured: WORSE cos AND slower). "attn" passes the padding+causal mask
    # the real path needs; "causal" uses is_causal, which the real path CANNOT
    # use -- it is the variant the micro-bench used, kept ONLY to bound the win.
    """The frozen forward's body (same imports, same order), with the attention
    block selectable. `split` accumulates ms PER NAMED TERM so one run yields
    both the span and the Sec.5 table. arm='eager' keeps the frozen block
    verbatim: scores_mm / mask_add / softmax / cast / ctx_mm / permute / rep.
    """
    def fwd(model, ids, mask):
        Bx, Sx = ids.shape
        t = time.perf_counter
        cos, sin = _rope_cos_sin(Sx)
        h = model["embed"][torch.from_numpy(ids)]
        ext = torch.from_numpy(mask)[:, None, None, :].to(torch.bfloat16)
        causal = torch.triu(torch.full((Sx, Sx), -1e4, dtype=torch.bfloat16), diagonal=1)
        sqrt_hd = float(np.sqrt(HD))
        for ly in model["layers"]:
            h_in = rmsnorm(h, ly["in_ln"])
            q, k, v = ly["qkv"](h_in)
            q = q.reshape(Bx, Sx, NQ, HD)
            k = k.reshape(Bx, Sx, NKV, HD)
            v = v.reshape(Bx, Sx, NKV, HD)
            q = rmsnorm(q, ly["q_norm"])
            k = rmsnorm(k, ly["k_norm"])
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            q = q.permute(0, 2, 1,3)
            k = k.permute(0, 2, 1,3)
            v = v.permute(0, 2, 1,3)
            if arm == "eager":
                t0 = t()
                kk = k.repeat_interleave(REP, 1)
                vv = v.repeat_interleave(REP, 1)
                split["rep_permute"] += t() - t0
                t0 = t()
                scores = (q.float() @ kk.float().transpose(-2, -1)) / sqrt_hd
                split["scores_mm"] += t() - t0
                t0 = t()
                scores = scores + causal + (1.0 - ext) * -1e4
                split["mask_add"] += t() - t0
                t0 = t()
                attn = torch.softmax(scores, -1).to(torch.bfloat16)
                split["softmax"] += t() - t0
                t0 = t()
                ctx = (attn @ vv)
                split["ctx_mm"] += t() - t0
                t0 = t()
                ctx = ctx.permute(0, 2, 1, 3).reshape(Bx, Sx, NQ * HD)
                split["ctx_permute"] += t() - t0
            else:  # arm == "sdpa": host fusion (torch SDPA), #158
                # q,k reach this point float32 (apply_rope's float32 cos/sin LUT
                # promotes them -- #154's dtype no-op finding), v is bf16: SDPA
                # rejects the mix, so ONE cast direction is load-bearing.
                t0 = t()
                kk = k.repeat_interleave(REP, 1)
                vv = v.repeat_interleave(REP, 1)
                m = causal + (1.0 - ext) * -1e4
                if cast == "bf16":
                    qh, kh, vh = q.to(torch.bfloat16), kk.to(torch.bfloat16), vv
                else:                     # cast == "fp32": widen v to q,k's dtype
                    qh, kh, vh = q.float(), kk.float(), vv.float()
                if mask_mode == "attn":
                    # the fp32 cast direction costs MORE than the cast it names:
                    # `m` is bf16 (built from causal/ext) and SDPA requires the
                    # mask dtype to MATCH query's or be bool/float32, so fp32 must
                    # materialise the [B,NQ,S,S] mask at 2x BYTES (a RuntimeError
                    # the first fp32 run surfaced, not a guess).
                    mm = m.float() if cast == "fp32" else m
                    attn = F.scaled_dot_product_attention(
                        qh, kh, vh, attn_mask=mm, scale=1.0 / sqrt_hd)
                else:                     # mask_mode == "causal": the micro-bench's variant
                    attn = F.scaled_dot_product_attention(
                        qh, kh, vh, is_causal=True, scale=1.0 / sqrt_hd)
                # The DOWNSTREAM cast is LOAD-BEARING, not cosmetic: the frozen
                # forward's Linear wrapper does _t2n(x) -> .view(torch.int16), so an
                # fp32 `attn` silently DOUBLES the last dim and the next GEMM dies
                # with `no compiled qwen GEMM for K=4096 N=1024` (measured on the
                # first fp32 device run). The fp32 arm therefore casts the fused
                # OUTPUT back to bf16 so the frozen contract holds -- which is
                # exactly the extra cost Sec.8.3 attributes the fp32 variant to.
                if cast == "fp32":
                    attn = attn.to(torch.bfloat16)
                ctx = attn.permute(0, 2, 1, 3).reshape(Bx, Sx, NQ * HD)
                split["sdpa_fused"] += t() - t0
            h = h + ly["o"](ctx)
            h2 = rmsnorm(h, ly["post_ln"])
            gate, up = ly["gate_up"](h2)
            h = h + ly["down"](torch.nn.functional.silu(gate) * up)
        h = rmsnorm(h, model["final_ln"])
        sl = torch.from_numpy(mask).sum(1) - 1
        return F.normalize(h[torch.arange(Bx), sl].float(), dim=-1).numpy()
    return fwd


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("eager", "sdpa"), action="append", required=True)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--cast", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--mask", choices=("attn", "causal"), default="attn")
    a = ap.parse_args()
    from qwen_backend import QwenBf16Backend
    nb = QwenBf16Backend()
    model = load_model(a.weights or find_weights(), nb.run)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    enc = tok(["dogs and cats play together in the sunny park"] * B,
              padding="max_length", truncation=True, max_length=S,
              return_tensors="np")
    ids = enc["input_ids"].astype(np.int64)
    mask = enc["attention_mask"].astype(np.int64)
    out, res = {}, {}
    for arm in a.arm:
        split = dict.fromkeys(("rep_permute", "scores_mm", "mask_add", "softmax",
                               "ctx_mm", "ctx_permute", "sdpa_fused"), 0.0)
        fwd = make_forward(arm, nb.run, split, cast=a.cast, mask_mode=a.mask)
        fwd(model, ids, mask)  # warm the GEMM pools outside the timing
        best = None
        for _ in range(a.iters):
            for k in split:
                split[k] = 0.0
            t0 = time.perf_counter()
            o = fwd(model, ids, mask)
            total = (time.perf_counter() - t0) * 1000
            if best is None or total < best[0]:
                best = (total, {k: v * 1000 for k, v in split.items()}, o)
        out[arm], res[arm] = best[2], (best[0], best[1])
    print("arm           forward_ms  split_ms")
    for arm in a.arm:
        tot, sp = res[arm]
        print(f"{arm:9s} {tot:9.0f}  " + "  ".join(f"{k}={v:.0f}" for k, v in sp.items() if v))
    if len(a.arm) == 2:
        e, s_ = out["eager"], out["sdpa"]
        cs = [float(e[i] @ s_[i] / (np.linalg.norm(e[i]) * np.linalg.norm(s_[i]))) for i in (0, 16, 32, 48)]
        de = res["eager"][1]
        se = res["sdpa"][1]
        span_e = sum(de[k] for k in ("rep_permute", "scores_mm", "mask_add", "softmax", "ctx_mm", "ctx_permute"))
        print(f"span eager {span_e:.0f} ms  sdpa {se['sdpa_fused']:.0f} ms  ratio {span_e / se['sdpa_fused']:.2f}x")
        print(f"cos(eager,sdpa) {['%.5f' % c for c in cs]}  max|emb| {np.abs(e - s_).max():.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
