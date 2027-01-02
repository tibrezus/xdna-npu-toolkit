"""Compiled-family runtime: manifest GEMMs + the generic BERT encoder forward (#175).

`engine/compile.py` turns a HF encoder config into bf16 GEMM xclbins and a
`manifest.json`. This module is the other half of that contract: it reads the
manifest of a compiled family, runs the frozen `FastNpuKernel` for each (K, N)
shape, and supplies the BERT encoder forward through the #166 family seam
(`ModelSpec -> (tokenizer, forward)`).

Why a second BERT forward next to the frozen `serve/forward_bf16.py`: that file
is the published 384-dim measurement record (ADR-0001) and its fused QKV split
hardcodes 384, so it cannot serve a model compiled at any other hidden size --
and frozen code is not edited. This is the living generic forward; the
device-free equivalence test (`tests/test_compile.py::test_generic_forward_matches_the_frozen_forward`)
pins it to the same algebra at 384.

Everything that touches the device goes through `engine/backends.py`
(`open_npu_kernel` holds the frozen `fast_kernel` import -- ADR-0002's one
consumer site; `_resolve_weights` is the one weights-resolution home).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .compile import read_family_manifest
from .models import ModelSpec

EPS = 1e-12


def _bf16():
    from ml_dtypes import bfloat16
    return bfloat16


def _t2n(t):
    """torch bf16 -> numpy bf16, zero-copy (same boundary as the frozen forward)."""
    return t.view(torch.int16).numpy().view(_bf16())


def _n2t(a):
    """numpy bf16 -> torch bf16, zero-copy."""
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16)


def _ln(x, w, b):
    return F.layer_norm(x, (x.shape[-1],), w, b, EPS)


class ManifestGemms:
    """`(A, B) -> ndarray` over the four compiled GEMMs of one manifest.

    The backend callable contract is the frozen Bf16Linear's: A is [M, K] bf16
    numpy, B is [K, N] bf16 numpy (transposed weights), output [M, N] bf16.
    Kernels are built lazily per (K, N) through `backends.open_npu_kernel` and
    cached; a shape the family has no kernel for, or an M that is not the
    compiled row count, is a loud RuntimeError naming the gap.
    """

    def __init__(self, manifest: dict, kernel_factory=None):
        self._dir = manifest["dir"]
        self._family = manifest["family"]
        self.M = int(manifest["M"])
        self._files = {
            (int(s["K"]), int(s["N"])): (s["xclbin"], s["insts"])
            for s in manifest["shapes"]
        }
        self._loaded: dict = {}
        self._kernel_factory = kernel_factory

    def _factory(self):
        if self._kernel_factory is None:
            # module-attribute reach: monkeypatch.setattr(backends, ...) is the seam
            from . import backends
            self._kernel_factory = backends.open_npu_kernel
        return self._kernel_factory

    def __call__(self, A, B) -> np.ndarray:
        M, K = A.shape
        N = B.shape[1]
        if M != self.M:
            raise RuntimeError(
                f"compiled family '{self._family}' has M={self.M} rows; got {M} "
                f"(the batch padding must produce the compiled row count)")
        key = (K, N)
        if key not in self._files:
            raise RuntimeError(
                f"compiled family '{self._family}' has no GEMM kernel for "
                f"K={K} N={N} (available: {sorted(self._files)})")
        kern = self._loaded.get(key)
        if kern is None:
            xclbin, insts = self._files[key]
            kern = self._factory()(
                str(Path(self._dir) / xclbin), str(Path(self._dir) / insts),
                M, K, N, dtype_in=_bf16(), dtype_out=_bf16())
            self._loaded[key] = kern
        return kern.run(A, B)


class _Linear:
    """y = x @ W^T + b, GEMM on the NPU (bf16); same algebra as frozen Bf16Linear."""

    def __init__(self, W, b, gemms):
        self.WT = np.ascontiguousarray(W.astype(np.float32).astype(_bf16()).T)
        self.b = torch.from_numpy(np.ascontiguousarray(b.astype(np.float32))).bfloat16()
        self.out_dim = W.shape[0]
        self._gemms = gemms

    def __call__(self, x):
        lead = x.shape[:-1]
        A = _t2n(x.reshape(-1, x.shape[-1]))
        out = self._gemms(A, self.WT)
        return _n2t(out).reshape(*lead, -1) + self.b


class _QKV:
    """Fused QKV GEMM (hidden -> 3*hidden) with a generic hidden split."""

    def __init__(self, Wq, bq, Wk, bk, Wv, bv, gemms):
        W = np.concatenate([Wq, Wk, Wv], axis=0)
        b = np.concatenate([bq, bk, bv], axis=0)
        self.WT = np.ascontiguousarray(W.astype(np.float32).astype(_bf16()).T)
        self.b = torch.from_numpy(np.ascontiguousarray(b.astype(np.float32))).bfloat16()
        self.hidden = Wq.shape[1]
        self._gemms = gemms

    def __call__(self, x):
        lead = x.shape[:-1]
        A = _t2n(x.reshape(-1, x.shape[-1]))
        out = self._gemms(A, self.WT)
        t = _n2t(out).reshape(*lead, 3 * self.hidden) + self.b
        h = self.hidden
        return t[..., :h], t[..., h:2 * h], t[..., 2 * h:]


def _infer_n_layers(keys) -> int:
    """Count encoder layers from safetensors keys (same rule as the frozen builder)."""
    idx = [int(k.split(".")[2]) for k in keys
           if k.startswith("encoder.layer.")
           or k.startswith("encoder.layers.")]  # plural: CLIP text (#225)
    return max(idx) + 1 if idx else 0


def _strip_prefix(W: dict) -> dict:
    """Drop a wrapper prefix (`bert.` / `model.` / `text_model.`) when the
    checkpoint carries one. The anchor is the first embedding tensor the
    generic forward reads: word_embeddings (BERT) or token_embedding (CLIP
    text, #225 — CLIP has no word piece embeddings)."""
    for key in ("embeddings.word_embeddings.weight",
                "embeddings.token_embedding.weight",
                "embeddings.patch_embedding.weight"):  # CLIP vision (#233)
        if key in W:
            if any(k.endswith("." + key) for k in W):
                raise ValueError(
                    "checkpoint carries both a bare and a wrapped "
                    f"'{key}' -- two mixed layouts")
            return W
        for k in W:
            if k.endswith("." + key):
                prefix = k[: -len(key) - 1] + "."
                # strip the wrapper from the keys that carry it; heads outside
                # the wrapper (CLIP's text_projection.weight, #225) pass
                # through. A collision (same logical key bare AND wrapped)
                # means two mixed layouts -- refuse.
                stripped = {kk[len(prefix):] if kk.startswith(prefix) else kk: v
                            for kk, v in W.items()}
                if len(stripped) != len(W):
                    raise ValueError(
                        f"checkpoint mixes '{prefix}'-prefixed and bare keys; expected "
                        f"one BERT weight layout")
                return stripped
    raise ValueError(
        "checkpoint has neither 'embeddings.word_embeddings.weight' nor "
        "'embeddings.token_embedding.weight' -- not a BERT-class encoder "
        "(the compiled forward reads the BERT weight layout)")


_CLIP_KEY_MAP = [
    ("encoder.layers.", "encoder.layer."),
    ("self_attn.q_proj.", "attention.self.query."),
    ("self_attn.k_proj.", "attention.self.key."),
    ("self_attn.v_proj.", "attention.self.value."),
    ("self_attn.out_proj.", "attention.output.dense."),
    ("layer_norm1.", "attention.output.LayerNorm."),
    ("layer_norm2.", "output.LayerNorm."),
    ("mlp.fc1.", "intermediate.dense."),
    ("mlp.fc2.", "output.dense."),
    ("position_embedding.", "position_embeddings."),
    ("pre_layrnorm.", "embeddings.LayerNorm."),    # CLIP vision (#233) —
                                                   # the tower's pre-LayerNorm
                                                   # rides the embedding-LN slot
    ("post_layernorm.", "final_layer_norm."),      # CLIP vision (#233)
    ("visual_projection.", "text_projection."),    # CLIP vision (#233)
]


def _normalize_jina_layout(W: dict) -> dict:
    """Rename jina-v2 geglu FFN keys to the BERT layout (#227). Their GLU
    module is `mlp` (gated_layers / wo / layernorm) and `gated_layers` has
    NO bias — a zero bias is synthesized so the generic forward's `_Linear`
    contract holds. Plain BERT and CLIP checkpoints pass through untouched."""
    if "encoder.layer.0.mlp.gated_layers.weight" not in W:
        return W
    out = {}
    inter = W["encoder.layer.0.mlp.gated_layers.weight"].shape[0] // 2
    for k, v in W.items():
        k = (k.replace(".mlp.gated_layers.weight", ".intermediate.dense.weight")
              .replace(".mlp.gated_layers.bias", ".intermediate.dense.bias")
              .replace(".mlp.wo.weight", ".output.dense.weight")
              .replace(".mlp.wo.bias", ".output.dense.bias")
              .replace(".mlp.layernorm.weight", ".output.LayerNorm.weight")
              .replace(".mlp.layernorm.bias", ".output.LayerNorm.bias"))
        out[k] = v
        if k.endswith(".intermediate.dense.weight"):
            out[k[:-6] + "bias"] = np.zeros(2 * inter, v.dtype)
    return out


def _normalize_clip_layout(W: dict) -> dict:
    """Rename CLIP-text layer keys to the BERT layout the generic forward
    reads (#225). Applied when the checkpoint speaks CLIP (`encoder.layers.`
    + `self_attn.`); plain BERT checkpoints pass through untouched."""
    if "encoder.layers.0.self_attn.q_proj.weight" not in W:
        return W
    out = {}
    for k, v in W.items():
        for new, old in _CLIP_KEY_MAP:
            k = k.replace(new, old)
        out[k] = v
    return out


def _alibi_slopes(n_heads: int) -> "torch.Tensor":
    """ALiBi head slopes, the exact formula jina-v2's modeling ships (#227):
    powers of two geometric from 2^(-2^-(log2(n)-3)); non-power-of-2 head
    counts interpolate from the closest power of two."""
    import math

    def power2(n: int) -> list[float]:
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * start ** i for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = power2(n_heads)
    else:
        closest = 2 ** math.floor(math.log2(n_heads))
        slopes = (power2(closest)
                  + power2(2 * closest)[0::2][: n_heads - closest])
    return torch.tensor(slopes, dtype=torch.float32).bfloat16()


def _alibi_bias(cfg: dict, S: int, cache: dict) -> "torch.Tensor":
    """[1, n_heads, S, S] bf16 bias: -slope * |i - j| (bidirectional, #227)."""
    b = cache.get(S)
    if b is None:
        pos = torch.arange(S)
        dist = (pos[None, :] - pos[:, None]).abs().to(torch.bfloat16)
        # jina's modeling negates the slopes then multiplies the distance
        b = (-cfg["alibi_slopes"][:, None, None] * dist[None]).unsqueeze(0)
        cache[S] = b
    return b


def build_model(weights_dir, manifest: dict, entry: dict, gemms) -> dict:
    """Load a BERT-layout safetensors checkpoint into the generic model dict."""
    from safetensors import safe_open

    hidden = int(manifest["hidden"])
    n_heads = int(entry["n_heads"])
    if hidden % n_heads:
        raise ValueError(
            f"manifest n_heads={n_heads} does not divide hidden={hidden}")
    with safe_open(str(Path(weights_dir) / "model.safetensors"), framework="numpy") as f:
        W = {k: f.get_tensor(k) for k in f.keys()}
    W = _normalize_clip_layout(_normalize_jina_layout(_strip_prefix(W)))
    n_layers = _infer_n_layers(W.keys())
    if "embeddings.patch_embedding.weight" in W:
        emb_key = None                      # CLIP vision: conv patches (#233)
        w_hidden = W["embeddings.patch_embedding.weight"].shape[0]
    else:
        emb_key = ("embeddings.word_embeddings.weight"
                   if "embeddings.word_embeddings.weight" in W
                   else "embeddings.token_embedding.weight")
        w_hidden = W[emb_key].shape[1]
    if w_hidden != hidden:
        raise ValueError(
            f"weights hidden={w_hidden} != manifest hidden={hidden} "
            f"(family '{manifest['family']}')")
    if n_layers != int(entry["n_layers"]):
        raise ValueError(
            f"weights have {n_layers} encoder layers != manifest entry "
            f"n_layers={entry['n_layers']}")

    def arr(name):
        return torch.from_numpy(W[name].astype(np.float32)).bfloat16()

    def L(prefix):
        return _Linear(W[f"{prefix}.weight"], W[f"{prefix}.bias"], gemms)

    # CLIP text (#225): no token_type embeddings at all — the forward adds
    # zeros, so an absent tensor becomes zeros. Optional, not a second layout.
    tok_emb = W.get("embeddings.token_type_embeddings.weight")
    tok_t = (torch.from_numpy(tok_emb.astype(np.float32)).bfloat16()
             if tok_emb is not None
             else torch.zeros(1, hidden).bfloat16())

    return {
        "_cfg": dict(n_layers=n_layers, hidden=hidden, n_heads=n_heads,
                     head_dim=hidden // n_heads, pooling=entry["pooling"],
                     causal=bool(entry.get("causal", False)),
                     activation=entry.get("activation", "gelu"),
                     norm_order=entry.get("norm_order", "post"),
                     alibi=bool(entry.get("alibi", False)),
                     vision=bool(entry.get("vision", False)),
                     image_size=int(entry.get("image_size", 0)),
                     patch_size=int(entry.get("patch_size", 0)),
                     max_seq=int(entry.get("max_seq", manifest.get("max_seq", 64))),
                     M=int(manifest["M"]),
                     intermediate=int(manifest.get("intermediate", 0)),
                     alibi_slopes=_alibi_slopes(n_heads)
                     if bool(entry.get("alibi", False)) else None),
        **({} if emb_key is None else {"word_emb": arr(emb_key),
                                       "tok_emb": tok_t}),
        # (#227) ALiBi models (jina-v2) carry no position embeddings at all —
        # the forward adds zeros; the distance bias rides the scores instead.
        **({"pos_emb": arr("embeddings.position_embeddings.weight")}
           if "embeddings.position_embeddings.weight" in W else {}),
        # CLIP text (#225): no embedding LayerNorm at all — None means the
        # forward skips it (not zeros, which would kill the signal).
        **({"emb_ln_w": arr("embeddings.LayerNorm.weight"),
            "emb_ln_b": arr("embeddings.LayerNorm.bias")}
           if "embeddings.LayerNorm.weight" in W else {}),
        "layers": [{
            "qkv": _QKV(
                W[f"encoder.layer.{i}.attention.self.query.weight"],
                W[f"encoder.layer.{i}.attention.self.query.bias"],
                W[f"encoder.layer.{i}.attention.self.key.weight"],
                W[f"encoder.layer.{i}.attention.self.key.bias"],
                W[f"encoder.layer.{i}.attention.self.value.weight"],
                W[f"encoder.layer.{i}.attention.self.value.bias"], gemms),
            "o": L(f"encoder.layer.{i}.attention.output.dense"),
            "aln_w": arr(f"encoder.layer.{i}.attention.output.LayerNorm.weight"),
            "aln_b": arr(f"encoder.layer.{i}.attention.output.LayerNorm.bias"),
            "f1": L(f"encoder.layer.{i}.intermediate.dense"),
            "f2": L(f"encoder.layer.{i}.output.dense"),
            "oln_w": arr(f"encoder.layer.{i}.output.LayerNorm.weight"),
            "oln_b": arr(f"encoder.layer.{i}.output.LayerNorm.bias"),
        } for i in range(n_layers)],
        # CLIP text head (#225): the shared-space projection applied after
        # pooling; absent for plain BERT embedders.
        **({"proj_w": arr("text_projection.weight")}
           if "text_projection.weight" in W else {}),
        # CLIP text (#225): a final LayerNorm before pooling; absent in BERT.
        **({"final_ln_w": arr("final_layer_norm.weight"),
            "final_ln_b": arr("final_layer_norm.bias")}
           if "final_layer_norm.weight" in W else {}),
        # CLIP vision tower (#233): the patch-embed CONV becomes a GEMM over
        # unfolded patches (K = 3*patch^2) reusing an existing (K, N) xclbin;
        # cls_embedding is prepended as token 0.
        **({"cls_emb": arr("embeddings.class_embedding")}
           if "embeddings.class_embedding" in W else {}),
        **({"patch_w": torch.from_numpy(
                W["embeddings.patch_embedding.weight"].reshape(
                    W["embeddings.patch_embedding.weight"].shape[0], -1))}
           if "embeddings.patch_embedding.weight" in W else {}),
    }


def _vision_forward(model, cfg, images, n_layers, hidden, n_heads, head_dim,
                    pooling):
    """CLIP vision tower on the generic encoder (#233).

    `images` is fp32 [B, 3, H, W] (already CLIP-normalized). The patch-embed
    conv unfolds to [B*n_patch, 3*patch^2] rows and rides an existing (K, N)
    xclbin (K = 3*patch^2); rows pad to the compiled M (zeros — dropped).
    cls_embedding becomes token 0, learned position embeddings follow, the
    unused tail pads to the family seq so batch*seq fills M exactly, and the
    attention mask hides it. CLS pooling + final LayerNorm + projection give
    the image embedding (CLIP pooler_output @ visual_projection).
    """
    import torch.nn.functional as F
    B = images.shape[0]
    P = cfg["image_size"] // cfg["patch_size"]
    n_patch = P * P
    S = cfg["max_seq"]
    if S < n_patch + 1 or cfg["M"] % S:
        raise RuntimeError(
            f"vision entry: family seq {S} cannot hold {n_patch + 1} tokens")
    if B * S != cfg["M"]:
        raise RuntimeError(
            f"vision entry: batch {B} x seq {S} = {B * S} != compiled "
            f"M={cfg['M']}")

    t = torch.from_numpy(np.ascontiguousarray(images))
    patches = (t.reshape(B, 3, P, cfg["patch_size"], P, cfg["patch_size"])
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(B, n_patch, 3 * cfg["patch_size"] ** 2))
    rows = patches.reshape(B * n_patch, -1)
    # (#233) the patch projection runs on the HOST in fp32: measured on the
    # device, the whole_array kernel's bf16 accumulation over K=3072 on RAW
    # PIXEL inputs costs ~0.45% per row (cos 0.9955 vs the CPU bf16 reference),
    # which the 12-layer encoder amplifies to 0.88 final cosine. As
    # preprocessing (like the CLIP normalization itself) it is one
    # [B*49, 3072] x [3072, 768] fp32 matmul; the encoder — the compute —
    # stays on the NPU over LN'd activations, the regime the #224 family
    # measured at 0.9976+.
    proj = (rows @ model["patch_w"].t()).bfloat16()[:B * n_patch] \
        .reshape(B, n_patch, hidden)
    toks = torch.cat([model["cls_emb"].expand(B, 1, -1), proj], dim=1)
    if S > n_patch + 1:
        toks = torch.cat([toks,
                          torch.zeros(B, S - n_patch - 1, hidden).bfloat16()],
                         dim=1)
    pos = model.get("pos_emb")
    if pos is not None:
        if pos.shape[0] < S:
            pos = torch.cat([pos, torch.zeros(S - pos.shape[0], hidden)
                             .bfloat16()])
        toks = toks + pos[torch.arange(S)][None]
    if model.get("emb_ln_w") is not None:
        toks = _ln(toks, model["emb_ln_w"], model["emb_ln_b"])
    mask_t = torch.ones(B, S, dtype=torch.int64)
    mask_t[:, n_patch + 1:] = 0

    x = toks
    ext = mask_t[:, None, None, :].to(torch.bfloat16)
    sqrt_hd = float(np.sqrt(head_dim))
    pre_norm = cfg.get("norm_order") == "pre"

    def sp(t):
        return t.reshape(B, S, n_heads, head_dim).permute(0, 2, 1, 3)

    def _act(t):
        return (t * torch.sigmoid(1.702 * t)
                if cfg.get("activation") == "quickgelu"
                else torch.nn.functional.gelu(t))

    for ly in model["layers"]:
        if pre_norm:
            q, k, v = ly["qkv"](_ln(x, ly["aln_w"], ly["aln_b"]))
            q, k, v = sp(q), sp(k), sp(v)
            scores = (q @ k.transpose(-2, -1)) / sqrt_hd + (1.0 - ext) * -1e4
            attn = torch.softmax(scores.float(), -1).to(torch.bfloat16)
            ctx = (attn @ v).permute(0, 2, 1, 3).reshape(B, S, hidden)
            x = x + ly["o"](ctx)
            h = ly["f2"](_act(ly["f1"](_ln(x, ly["oln_w"], ly["oln_b"]))))
            x = x + h
            continue
        q, k, v = ly["qkv"](x)
        q, k, v = sp(q), sp(k), sp(v)
        scores = (q @ k.transpose(-2, -1)) / sqrt_hd + (1.0 - ext) * -1e4
        attn = torch.softmax(scores.float(), -1).to(torch.bfloat16)
        ctx = (attn @ v).permute(0, 2, 1, 3).reshape(B, S, hidden)
        ctx = ly["o"](ctx)
        x = _ln(x + ctx, ly["aln_w"], ly["aln_b"])
        h = ly["f2"](_act(ly["f1"](x)))
        x = _ln(x + h, ly["oln_w"], ly["oln_b"])
    if model.get("final_ln_w") is not None:
        x = _ln(x, model["final_ln_w"], model["final_ln_b"])
    pooled = x[:, 0]  # cls token (#233: CLIP vision pools the class token)
    if model.get("proj_w") is not None:
        pooled = pooled @ model["proj_w"].t()
    return F.normalize(pooled.float(), dim=1).numpy()


def forward(model: dict, ids, mask) -> np.ndarray:
    """BERT encoder forward: NPU GEMMs for every Linear, torch bf16 for glue.

    `ids`/`mask` are int64 [B, S]; returns L2-normalized float32 [B, hidden].
    Pooling: mean (masked), cls or last_token (`mask.sum - 1`).
    """
    cfg = model["_cfg"]
    n_layers, hidden = cfg["n_layers"], cfg["hidden"]
    n_heads, head_dim, pooling = cfg["n_heads"], cfg["head_dim"], cfg["pooling"]
    if cfg.get("vision"):
        # (#233) CLIP vision tower: ids IS the image batch [B, 3, H, W] fp32.
        return _vision_forward(model, cfg, ids, n_layers, hidden, n_heads,
                               head_dim, pooling)
    B, S = ids.shape
    ids_t = torch.from_numpy(ids)
    mask_t = torch.from_numpy(mask)
    x = model["word_emb"][ids_t] \
        + (model["pos_emb"][torch.arange(S)[None]]
           if model.get("pos_emb") is not None else 0) \
        + model["tok_emb"][torch.zeros_like(ids_t)]
    if model.get("emb_ln_w") is not None:
        x = _ln(x, model["emb_ln_w"], model["emb_ln_b"])
    ext = mask_t[:, None, None, :].to(torch.bfloat16)
    causal = torch.triu(torch.full((S, S), -1e4, dtype=torch.bfloat16),
                        diagonal=1) if cfg.get("causal") else None
    alibi = (_alibi_bias(cfg, S, model.setdefault("_alibi", {}))
             if cfg.get("alibi") else None)
    geglu = cfg.get("activation") == "geglu" and cfg.get("intermediate")

    def _ffn_mid(t):
        """f1 output -> f2 input: geglu splits gated/non-gated halves (#227)."""
        if geglu:
            a, b = t.split(cfg["intermediate"], dim=-1)
            return torch.nn.functional.gelu(a) * b
        return _act(t)
    def _act(t):
        return (t * torch.sigmoid(1.702 * t) if cfg.get("activation") == "quickgelu"
                else torch.nn.functional.gelu(t))
    sqrt_hd = float(np.sqrt(head_dim))
    assert len(model["layers"]) == n_layers, (len(model["layers"]), n_layers)
    pre_norm = cfg.get("norm_order") == "pre"

    def sp(t):
        return t.reshape(B, S, n_heads, head_dim).permute(0, 2, 1, 3)

    for ly in model["layers"]:
        if pre_norm:
            # CLIP text (#225): norm BEFORE the block, residual around it
            q, k, v = ly["qkv"](_ln(x, ly["aln_w"], ly["aln_b"]))
            q, k, v = sp(q), sp(k), sp(v)
            scores = (q @ k.transpose(-2, -1)) / sqrt_hd + (1.0 - ext) * -1e4
            if alibi is not None:
                scores = scores + alibi
            if causal is not None:
                scores = scores + causal
            attn = torch.softmax(scores.float(), -1).to(torch.bfloat16)
            ctx = (attn @ v).permute(0, 2, 1, 3).reshape(B, S, hidden)
            x = x + ly["o"](ctx)
            h = ly["f2"](_ffn_mid(ly["f1"](_ln(x, ly["oln_w"], ly["oln_b"]))))
            x = x + h
            continue
        q, k, v = ly["qkv"](x)
        def sp(t):
            return t.reshape(B, S, n_heads, head_dim).permute(0, 2, 1, 3)
        q, k, v = sp(q), sp(k), sp(v)
        scores = (q @ k.transpose(-2, -1)) / sqrt_hd + (1.0 - ext) * -1e4
        if alibi is not None:
            scores = scores + alibi
        if causal is not None:
            scores = scores + causal
        attn = torch.softmax(scores.float(), -1).to(torch.bfloat16)
        ctx = (attn @ v).permute(0, 2, 1, 3).reshape(B, S, hidden)
        ctx = ly["o"](ctx)
        x = _ln(x + ctx, ly["aln_w"], ly["aln_b"])
        h = ly["f2"](_ffn_mid(ly["f1"](x)))
        x = _ln(x + h, ly["oln_w"], ly["oln_b"])
    if model.get("final_ln_w") is not None:
        x = _ln(x, model["final_ln_w"], model["final_ln_b"])
    if pooling == "cls":
        pooled = x[:, 0]
    elif pooling == "last_token":
        seq_lens = mask_t.sum(1) - 1
        idx = torch.arange(B)
        pooled = x[idx, seq_lens]
    else:  # mean
        m = mask_t[:, :, None].to(torch.bfloat16)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1e-9)
    if model.get("proj_w") is not None:
        pooled = pooled @ model["proj_w"].t()
    return F.normalize(pooled.float(), dim=1).numpy()


def compiled_family(name: str):
    """Family factory for a compiled family (`ModelSpec -> (tokenizer, forward)`).

    Returns None when no manifest exists for `name` -- the caller
    (`engine/backends.py#_family_for`) raises the registry-bug RuntimeError.
    """
    manifest = read_family_manifest(name)
    if manifest is None:
        return None

    def family(spec: ModelSpec):
        from transformers import AutoTokenizer
        from . import backends
        entry = next((m for m in manifest["models"] if m["alias"] == spec.alias), None)
        if entry is None:
            raise RuntimeError(
                f"family '{name}' manifest has no entry for alias '{spec.alias}'")
        wdir = backends._resolve_weights(spec)
        tok = AutoTokenizer.from_pretrained(spec.hf_id)
        gemms = ManifestGemms(manifest)
        model = build_model(wdir, manifest, entry, gemms)

        def run_forward(ids, mask):
            return forward(model, ids, mask)
        return tok, run_forward
    return family
