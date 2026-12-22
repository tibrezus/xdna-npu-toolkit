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
    idx = [int(k.split(".")[2]) for k in keys if k.startswith("encoder.layer.")]
    return max(idx) + 1 if idx else 0


def _strip_prefix(W: dict) -> dict:
    """Drop a wrapper prefix (`bert.` / `model.`) when the checkpoint carries one."""
    key = "embeddings.word_embeddings.weight"
    if key in W:
        return W
    for k in W:
        if k.endswith("." + key):
            prefix = k[: -len(key)]
            if not all(kk.startswith(prefix) for kk in W):
                raise ValueError(
                    f"checkpoint mixes '{prefix}'-prefixed and bare keys; expected "
                    f"one BERT weight layout")
            return {kk[len(prefix):]: v for kk, v in W.items()}
    raise ValueError(
        f"checkpoint has no '{key}' tensor -- not a BERT-class encoder "
        f"(the compiled forward reads the BERT weight layout)")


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
    W = _strip_prefix(W)
    n_layers = _infer_n_layers(W.keys())
    w_hidden = W["embeddings.word_embeddings.weight"].shape[1]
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

    return {
        "_cfg": dict(n_layers=n_layers, hidden=hidden, n_heads=n_heads,
                     head_dim=hidden // n_heads, pooling=entry["pooling"]),
        "word_emb": arr("embeddings.word_embeddings.weight"),
        "pos_emb": arr("embeddings.position_embeddings.weight"),
        "tok_emb": arr("embeddings.token_type_embeddings.weight"),
        "emb_ln_w": arr("embeddings.LayerNorm.weight"),
        "emb_ln_b": arr("embeddings.LayerNorm.bias"),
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
    }


def forward(model: dict, ids, mask) -> np.ndarray:
    """BERT encoder forward: NPU GEMMs for every Linear, torch bf16 for glue.

    `ids`/`mask` are int64 [B, S]; returns L2-normalized float32 [B, hidden].
    Pooling: mean (masked), cls or last_token (`mask.sum - 1`).
    """
    cfg = model["_cfg"]
    n_layers, hidden = cfg["n_layers"], cfg["hidden"]
    n_heads, head_dim, pooling = cfg["n_heads"], cfg["head_dim"], cfg["pooling"]
    B, S = ids.shape
    ids_t = torch.from_numpy(ids)
    mask_t = torch.from_numpy(mask)
    x = model["word_emb"][ids_t] + model["pos_emb"][torch.arange(S)[None]] \
        + model["tok_emb"][torch.zeros_like(ids_t)]
    x = _ln(x, model["emb_ln_w"], model["emb_ln_b"])
    ext = mask_t[:, None, None, :].to(torch.bfloat16)
    sqrt_hd = float(np.sqrt(head_dim))
    assert len(model["layers"]) == n_layers, (len(model["layers"]), n_layers)
    for ly in model["layers"]:
        q, k, v = ly["qkv"](x)
        def sp(t):
            return t.reshape(B, S, n_heads, head_dim).permute(0, 2, 1, 3)
        q, k, v = sp(q), sp(k), sp(v)
        scores = (q @ k.transpose(-2, -1)) / sqrt_hd + (1.0 - ext) * -1e4
        attn = torch.softmax(scores.float(), -1).to(torch.bfloat16)
        ctx = (attn @ v).permute(0, 2, 1, 3).reshape(B, S, hidden)
        ctx = ly["o"](ctx)
        x = _ln(x + ctx, ly["aln_w"], ly["aln_b"])
        h = ly["f2"](torch.nn.functional.gelu(ly["f1"](x)))
        x = _ln(x + h, ly["oln_w"], ly["oln_b"])
    if pooling == "cls":
        pooled = x[:, 0]
    elif pooling == "last_token":
        seq_lens = mask_t.sum(1) - 1
        idx = torch.arange(B)
        pooled = x[idx, seq_lens]
    else:  # mean
        m = mask_t[:, :, None].to(torch.bfloat16)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1e-9)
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
