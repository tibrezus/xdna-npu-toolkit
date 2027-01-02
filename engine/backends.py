"""Backends for the embedding engine.

Three backends behind one interface (`embed(texts) -> np.ndarray [N, dim]`):

  CpuBackend   torch CPU bf16, ANY HuggingFace model. Correct per-model pooling
               (mean / last_token / cls). This is the speed winner on this
               Zen 4 box vs the NPU1 (see wiki: Benchmarks).
  NpuBackend   AMD XDNA1 NPU via IRON bf16 GEMMs. Dispatches to a model-specific
               adapter (minilm / qwen) that wraps the hand-written forward. Only
               works for registered, pre-compiled models — the NPU is not a
               universal JIT.
  make_backend()  factory: resolves "npu"/"cpu"/"auto" + a ModelSpec.

Honest defaults: `auto` picks NPU when the model is compiled for it AND the batch
is large enough to amortise the host/dispatch overhead; otherwise CPU. For pure
speed on this wall-powered machine, `--backend cpu` is usually fastest.
"""
from __future__ import annotations
import os
import sys
import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch.nn import functional as F

from . import models
from .models import ModelSpec
from . import npu_geometry
from .npu_geometry import (NPU_BATCH, NPU_COMPILED_M, check_npu_geometry,
                           HOST_KERNEL_TARGET)

# The frozen `serve/` measurement tree is reachable from engine ONLY through this
# module: importing it puts serve/ on sys.path (its docstring + ADR-0002 record
# why the shim exists and why the frozen import lines were not rewritten instead).
# No other engine file may touch sys.path for serve/.
from . import _frozen_seam  # noqa: F401  -- importing performs the coupling
# One home for "where is the NPU, and can we use it?": xdna_npu.ioctl, the same
# package that reports AIE columns and firmware to `xdna-npu doctor`. engine used
# to keep its own constant NPU_DEVICE_NODE = "/dev/accel/accel0" plus a duplicate
# re-declaration in engine/cli.py (whose comment said "mirror backends for cmd_info"),
# and a constant cannot answer either question: it claims availability for a node
# that is absent, and for a node that exists but is not world-accessible it claims
# availability and then fails deeper. find_device_node() globs /dev/accel/accel*
# and checks os.access R|W, so both cases are answered correctly. No import cycle:
# xdna_npu never imports engine, and xdna_npu.ioctl is stdlib-only (~13 ms measured). Placed here, above the system-site-packages block below, so it resolves from our own tree.
from xdna_npu import ioctl as _npu_ioctl
from xdna_npu.errors import StackNotReadyError


# IMPORTANT: pyxrt (the NPU/XRT runtime) ships in the Arch SYSTEM site-packages,
# not in our venv. We must NOT put that dir on PYTHONPATH before importing torch,
# because it contains Arch's slower `torch` build which would SHADOW our venv's
# fast `torch+cpu` (a ~5x slowdown measured). torch is already imported above
# (locked to the venv build), so appending the system dir NOW is safe: pyxrt
# resolves, but torch does not get re-resolved/replaced. This block must stay
# below the torch import — do not hoist it.
_PY = f"{sys.version_info.major}.{sys.version_info.minor}"
for _sp in (os.environ.get("XDNA_SYSTEM_SITE"), f"/usr/lib/python{_PY}/site-packages"):
    if _sp and Path(_sp).is_dir() and _sp not in sys.path:
        sys.path.append(_sp)

# Process-wide singleton NPU bf16 GEMM backend shared across all bert384 models
# (they use identical GEMM shapes, so identical kernels/contexts). Keeps the
# amdxdna serialises kernel execution (measured: 4 GEMMs enqueued together wait
# in the same time as 4 run one at a time), so sharing one backend across
# minilm+bge+e5 avoids re-paying device setup per model. Context count itself
# is not the constraint (24+ hw_contexts hold simultaneously; see
# iron/results/npu-capability-coverage.md).
_BF16_SINGLETON = None

# The NPU is a single serial resource: pooled device BOs + at most one in-flight
# batch. When multiple models share the singleton backend (or qwen uses its own),
# concurrent worker threads would race on the device. This lock serialises ALL
# NPU inference regardless of how many backends/workers exist.
_NPU_LOCK = threading.Lock()

# ─── device / env helpers ────────────────────────────────────────────────────


def npu_device_node() -> str | None:
    """The usable amdxdna device node, or None. Delegates to xdna_npu.ioctl.

    Reached through the module attribute (not a bound import) so the upstream
    function is the seam: stubbing xdna_npu.ioctl.find_device_node changes what
    engine sees, which is what makes this delegation real instead of a copy.
    """
    return _npu_ioctl.find_device_node()


def npu_available() -> bool:
    """True iff an accessible amdxdna node exists (best-effort: no ioctl call,
    no XRT import). Accessible means readable *and* writable -- the driver will
    refuse an unreadable node, so a node that merely exists is not usable.
    """
    return _npu_ioctl.find_device_node() is not None


def gpu_available() -> bool:
    """True iff a usable accelerator is visible to torch (torch.cuda.is_available()).

    On Ryzen AI laptops that is the integrated Radeon reached through torch's
    ROCm/HIP build -- #25's "use this hardware for AI" path. Do NOT name the
    arch tile here: it varies by product (gfx1100 for an 880M-class chip, gfx1103
    for a 780M), and #52/#53 showed a marketing-name lookup picks the wrong one
    on this box. xdna_npu/verdict.py reads the real value from rocminfo; trust
    that, because an override aimed at the wrong tile fails the compile outright.
    Gated by XDNA_DISABLE_GPU so a benchmark or A/B run can pin it off.
    """
    if os.environ.get("XDNA_DISABLE_GPU"):
        return False
    return bool(torch.cuda.is_available())


def gpu_name() -> str:
    """Accelerator name for `xdna-embed info` (empty when there is none)."""
    if not gpu_available():
        return ""
    try:
        return torch.cuda.get_device_name(0)
    except RuntimeError:
        # torch.cuda failures (incl. OutOfMemoryError) are RuntimeError
        # subclasses; the availability gate above makes anything else a bug.
        # Report-only: degrade to the generic word instead of a name (#101).
        return "accelerator"


# ─── pooling ─────────────────────────────────────────────────────────────────

def pool(last_hidden: torch.Tensor, mask: torch.Tensor, spec: ModelSpec) -> torch.Tensor:
    """Pool [B,S,H] hidden states -> [B,H] per spec.pooling."""
    if spec.pooling == "mean":
        m = mask[:, :, None].to(last_hidden.dtype)
        return (last_hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    if spec.pooling == "cls":
        return last_hidden[:, 0]
    if spec.pooling == "last_token":
        seq_lens = mask.sum(1) - 1            # last non-pad index
        idx = torch.arange(last_hidden.shape[0], device=last_hidden.device)
        return last_hidden[idx, seq_lens]
    raise ValueError(f"unknown pooling '{spec.pooling}'")


# ─── backend interface ───────────────────────────────────────────────────────

class EmbedBackend(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...
    def warmup(self) -> None: ...
    @property
    def dim(self) -> int: ...


# ─── torch backend (CPU bf16 + accelerator: one implementation, one device) ─

class TorchBackend:
    """torch bf16 forward, ANY HuggingFace model, device-parameterised.

    CPU (Zen 4 AVX-512 BF16) and the accelerator (#25's Radeon path via torch's
    ROCm/HIP build) differ only in where the tensors live, so they share one
    implementation and stay numerically comparable (measured cos 0.99997
    CPU-bf16 vs iGPU-bf16 on MiniLM at batch 64).
    """
    dtype = torch.bfloat16
    device = "cpu"                      # per-subclass; __init__ arg overrides

    def __init__(self, spec: ModelSpec, device: str | None = None, use_compile: bool = False):
        from .reranker import is_cross_encoder
        if is_cross_encoder(spec):
            # Same refusal as the NPU side: a reranker has no embedding
            # forward. CPU reranking goes through `cpu_scorer` (#223).
            raise RuntimeError(
                f"model '{spec.alias}' is a cross-encoder reranker, not an "
                f"embedder: use POST /v1/rerank or `xdna-embed rerank`.")
        from transformers import AutoTokenizer
        self.spec = spec
        self.device = device or self.device
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id)
        self._model = None
        self._use_compile = use_compile

    def _load(self):
        if self._model is None:
            from transformers import AutoModel
            t0 = time.time()
            self._model = AutoModel.from_pretrained(self.spec.hf_id).to(
                self.dtype).to(self.device)
            self._model.eval()
            if self._use_compile:
                # CUDA-graph replay collapses the ~160 kernel launches/embed this
                # forward otherwise pays (#50): 1.6-1.7x at batch>=8. It is opt-in
                # because the cold compile costs ~8 s, which a one-shot CLI call
                # would pay for nothing; and batch=1 sees no gain.
                self._model = torch.compile(self._model, mode="reduce-overhead")
            self._load_ms = (time.time() - t0) * 1000
        return self._model

    @property
    def dim(self) -> int:
        return self.spec.dim or self._load().config.hidden_size

    def warmup(self):
        self._load()
        self.embed(["warmup"])

    def embed(self, texts: list[str]) -> np.ndarray:
        m = self._load()
        enc = self.tok(
            texts, padding="max_length", truncation=True,
            max_length=self.spec.max_seq, return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = m(input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"]).last_hidden_state
        pooled = pool(out, enc["attention_mask"], self.spec).float()
        if self.spec.normalize:
            pooled = F.normalize(pooled, dim=-1)
        return pooled.cpu().numpy()


class CpuBackend(TorchBackend):
    """torch CPU bf16. The fair-precision winner against NPU1 on Zen 4 (#24)."""
    name = "cpu"


class GpuBackend(TorchBackend):
    """Accelerator backend: the integrated Radeon through torch's ROCm/HIP build
    (arch per product -- see gpu_available), or a discrete GPU through a CUDA
    build. #25: on this box the iGPU beats CPU bf16 for the same batched
    embeddings, and unlike the NPU it needs no per-shape compiled kernels, so it
    runs ANY HF model.
    """
    name = "gpu"
    device = "cuda"

    def __init__(self, spec: ModelSpec, use_compile: bool = False):
        if not gpu_available():
            raise StackNotReadyError(
                "no accelerator visible to torch (torch.cuda.is_available() is False). "
                "Needs a ROCm/HIP or CUDA torch build (Arch: python-pytorch with HIP); "
                "otherwise use --backend cpu.")
        # forward the option: this override exists only for the availability
        # gate, and swallowing a kwarg here would make --compile a silent no-op
        # on exactly the backend it is meant for.
        super().__init__(spec, use_compile=use_compile)

    def synchronize(self):
        """Device work is asynchronous: timing must cross this barrier."""
        torch.cuda.synchronize()


# ─── NPU backend (registry dispatch) ─────────────────────────────────────────

class NpuBackend:
    """AMD XDNA1 NPU via IRON bf16 GEMMs. Dispatches to a registered adapter."""

    name = "npu"

    def __init__(self, spec: ModelSpec):
        from .reranker import is_cross_encoder
        if is_cross_encoder(spec):
            # Plain RuntimeError (#101 category: registry fact). A reranker is
            # not an embedder -- its output is a relevance score, not a vector.
            raise RuntimeError(
                f"model '{spec.alias}' is a cross-encoder reranker, not an "
                f"embedder: use POST /v1/rerank or `xdna-embed rerank`.")
        if not npu_available():
            # StackNotReady: the machine lacks a usable node -- doctor/enable
            # is the remedy, which is the "environment" category (#101).
            raise StackNotReadyError(
                "no accessible NPU device node (globs /dev/accel/accelN and checks "
                "read+write). Run `xdna-npu doctor` and `xdna-npu enable` (needs root).")
        if spec.npu is None:
            # Plain RuntimeError (see check_npu_geometry): a model without
            # compiled kernels is a registry fact, not a broken machine.
            raise RuntimeError(
                f"model '{spec.alias}' has no compiled NPU kernels. The NPU is not "
                f"a universal JIT — see `xdna-embed compile {spec.alias}`. "
                f"Use --backend cpu for this model.")
        # Plain RuntimeError from _family_for: an adapter name with neither a
        # hand-written family nor a compiled manifest is a registry bug that
        # must propagate loudly, never be diagnosed as "environment" or
        # "device" by a degrade path (#101).
        _family_for(spec.npu)
        # Ordering is deliberate: this check only means anything once the model
        # *has* compiled kernels, so it comes after both guards above.
        check_npu_geometry(spec)
        self.spec = spec
        self._adapter = NpuModelAdapter(spec)

    @property
    def dim(self) -> int:
        return self.spec.dim

    def warmup(self):
        # The adapter loads lazily inside embed() (one load path, #166: the old
        # interface said "call load(), then embed()", and embed() loaded again).
        with torch.no_grad():
            self.embed(["warmup"] * 4)

    def embed(self, texts: list[str]) -> np.ndarray:
        # Serialise ALL NPU inference: the device has pooled BOs and can run one
        # batch at a time. Multiple model workers share the singleton backend.
        with _NPU_LOCK:
            return self._adapter.embed(self.spec, texts)


# ─── NPU adapters (one per compiled model family) ────────────────────────────

def embed_in_batches(tokenizer, forward, spec: ModelSpec,
                     texts: list[str], batch: int | None = None) -> np.ndarray:
    """Run a compiled-NPU forward over `texts` in batch-sized chunks.

    (#227) `batch` defaults to the (batch, seq) split THIS spec pads to:
    `NPU_COMPILED_M // spec.max_seq` — a seq-2048 model runs 2 texts per
    forward on the same M=4096 xclbins; the compile default seq (64) keeps
    the historical batch of 64. An explicit `batch` overrides.

    The whole loop lives here, once:

    - chunk `texts` into pieces of at most `batch`;
    - pad the last chunk with empty strings up to `batch` -- the xclbin has a
      fixed M rows (see NPU_COMPILED_M), so a short batch must be padded to the
      compiled shape rather than sent as-is;
    - encode with max_length=spec.max_seq, padding="max_length", truncating;
    - hand ids/mask to `forward`, then drop the padded rows so the caller sees
      only the rows it asked for;
    - accumulate into a float32 array sized for the caller.

    The seam is `forward(ids, mask) -> [batch, dim]`: all per-model state (the
    model object, its weights, the device callable) is closed over by the caller,
    so the driver does not know which model family it is running.

    That is also why the driver is a function of its own rather than a method:
    it becomes testable with a fake tokenizer and a fake forward -- no device,
    no XRT, no weights. The two near-identical copies it replaces (88 % by
    difflib) welded the loop to each adapter, so none of these edges could be
    tested at all.
    """
    out = np.zeros((len(texts), spec.dim), np.float32)
    if batch is None:
        check_npu_geometry(spec)
        batch = NPU_COMPILED_M // spec.max_seq
    i = 0
    while i < len(texts):
        chunk = list(texts[i:i + batch])
        if len(chunk) < batch:
            chunk += [""] * (batch - len(chunk))
        enc = tokenizer(chunk, padding="max_length", truncation=True,
                        max_length=spec.max_seq, return_tensors="np")
        ids = enc["input_ids"].astype(np.int64)
        mask = enc["attention_mask"].astype(np.int64)
        emb = forward(ids, mask)
        got = min(batch, len(texts) - i)
        out[i:i + got] = emb[:got]
        i += got
    return out


def _sync_frozen_bf16_paths(mod) -> None:
    """Map the production XDG/legacy root onto the frozen module's path globals.

    The frozen serve/ module computes its ROOTS at import from its own
    environment default; the production boundary now owns the XDG cache root
    (#207), so a lazy frozen import must be pointed at the SAME directory
    without editing the frozen file (ADR-0001/ADR-0003).
    """
    mod._XDNA_HOME = models.XDNA_HOME
    mod._GEMM_ROOT = models.gemms_root()
    mod.ROOTS = {
        M: str(Path(models.gemms_root()) / f"minilm-gemms-bf16-M{M}")
        for M in mod.ROOTS
    }


def _shared_bert384_backend():
    """Process-wide singleton Bf16Backend (shared kernels/contexts)."""
    global _BF16_SINGLETON
    if _BF16_SINGLETON is None:
        import bf16_backend
        from bf16_backend import Bf16Backend
        _sync_frozen_bf16_paths(bf16_backend)
        _BF16_SINGLETON = Bf16Backend()
    return _BF16_SINGLETON


def _resolve_weights(spec: ModelSpec):
    """spec.weights_dir -> env XDNA_WEIGHTS_<ALIAS> -> local cache -> HF download."""
    env_key = "XDNA_WEIGHTS_" + spec.alias.upper().replace("-", "_")
    local_cache = str(Path(models.XDNA_HOME) / "weights" / spec.alias)
    for cand in (spec.weights_dir, os.environ.get(env_key), local_cache):
        if cand and (Path(cand) / "model.safetensors").exists():
            return cand
    # fall back to HF cache (download if needed)
    from huggingface_hub import snapshot_download
    p = snapshot_download(repo_id=spec.hf_id, allow_patterns=[
        "config.json", "model.safetensors", "tokenizer.json",
        "tokenizer_config.json", "vocab.txt"])
    return p


def _resolve_qwen_weights(spec: ModelSpec) -> str:
    """QWEN_WEIGHTS -> XDG/legacy weights dir -> frozen HF-cache fallback (#207)."""
    env = os.environ.get("QWEN_WEIGHTS")
    if env and Path(env).expanduser().exists():
        return str(Path(env).expanduser())
    for base in (spec.weights_dir, str(Path(models.XDNA_HOME) / "weights" / spec.alias)):
        if base:
            local = Path(base) / "model.safetensors"
            if local.is_file():
                return str(local)
    from qwen_forward import find_weights
    return find_weights()


def _bert384_family(spec: ModelSpec):
    """Any 384-dim BERT sentence model (MiniLM / BGE-small / E5-small) on NPU.

    They share the SAME bf16 GEMM shapes (qkv 384->1152, o 384->384, ffn1
    384->1536, ffn2 1536->384) and one process-wide singleton Bf16Backend, so
    one set of compiled xclbins serves the whole family. The frozen imports
    live inside the function on purpose: engine/backends.py is the ONE
    consumer site of the ADR-0002 seam.
    """
    from forward_bf16 import build_bf16_model, forward_bf16
    from transformers import AutoTokenizer
    wdir = _resolve_weights(spec)
    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    run = _shared_bert384_backend().run
    model = build_bf16_model(wdir, run, pooling=spec.pooling)

    def forward(ids, mask):
        return forward_bf16(model, ids, mask, run)
    return tok, forward


class QwenShared:
    """Everything the two qwen families (embedding #176, reranker #223) share.

    One tokenizer/model/weights/backend set per process: the decoder weights
    differ per alias, so a shared object is keyed by the resolved weights path
    — the reranker and the embedder are DIFFERENT models and must not share a
    loaded model dict.
    """
    def __init__(self, tok, model, weights, meta, npu, forward):
        self.tok = tok
        self.model = model
        self.weights = weights
        self.meta = meta
        self.npu = npu
        self.forward = forward


_QWEN_SHARED: dict[str, "QwenShared"] = {}


def _shared_qwen(spec: ModelSpec) -> "QwenShared":
    """Lazy, weights-keyed qwen engine (the ONE frozen-import site).

    `meta` carries the frozen module's architecture constants so
    engine/reranker.py#hidden_last can run the same algebra without importing
    a frozen module itself (ADR-0002: every serve/ import stays in this file).
    """
    key = str(_resolve_qwen_weights(spec))
    shared = _QWEN_SHARED.get(key)
    if shared is not None:
        return shared
    import qwen_backend
    import qwen_forward
    from qwen_backend import QwenBf16Backend
    from transformers import AutoTokenizer
    qwen_backend.ROOT = os.environ.get(
        "XDNA_QWEN_ROOT") or str(
            Path(models.XDNA_HOME) / "iron" / "gemms" / "qwen-gemms-bf16")
    sp = _resolve_qwen_weights(spec)
    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    npu = QwenBf16Backend()
    raw = qwen_forward.load_weights(sp)
    # The frozen build_model reads bare `layers.0...` keys (the embedding
    # export's layout). Standard HF checkpoints (the reranker's) carry the
    # `model.` wrapper — strip it here, the one layout seam (#223).
    if "layers.0.self_attn.q_proj.weight" not in raw:
        if "model.layers.0.self_attn.q_proj.weight" not in raw:
            raise RuntimeError(
                f"{sp}: neither bare nor model.-prefixed qwen3 keys found")
        raw = {k[len("model."):] if k.startswith("model.") else k: v
               for k, v in raw.items()}
    model = qwen_forward.build_model(raw, npu.run)
    weights = raw
    meta = {"H": qwen_forward.H, "NL": qwen_forward.NL, "NQ": qwen_forward.NQ,
            "NKV": qwen_forward.NKV, "HD": qwen_forward.HD,
            "EPS": qwen_forward.EPS, "THETA": qwen_forward.THETA}
    shared = QwenShared(tok, model, weights, meta, npu, qwen_forward.forward)
    _QWEN_SHARED[key] = shared
    return shared


def qwen_rerank_engine(spec: ModelSpec):
    """`(tokenizer, model, meta, run)` for a cross-encoder reranker (#223).

    Shares `_shared_qwen` with the embedding family — same GEMM kernels, same
    serialization, different head (engine/reranker.py#yes_no_scores)."""
    s = _shared_qwen(spec)
    return s.tok, s.model, s.meta, s.npu.run


def _qwen_family(spec: ModelSpec):
    """Qwen3-Embedding-0.6B: decoder forward (RMSNorm/GQA/SwiGLU, last-token pool).

    Weight resolution is the frozen `qwen_forward.find_weights` (QWEN_WEIGHTS ->
    XDNA_HOME/weights/qwen3-0.6b -> HF cache), deliberately NOT re-implemented:
    the published Qwen numbers were computed over whatever that resolver picks
    (ADR-0002)."""
    s = _shared_qwen(spec)
    tok, npu, model, weights = s.tok, s.npu, s.model, s.weights

    def run_forward(ids, mask):
        return s.forward(model, ids, mask, npu.run, weights)
    return tok, run_forward


class _NpuFamily(Protocol):
    """The family seam (#166): a callable ModelSpec -> (tokenizer, forward).

    `forward(ids, mask) -> ndarray [batch, dim]`. That is ALL a model family
    supplies -- lazy load, padding, batching and the NPU lock live once in
    NpuModelAdapter below, not in every family."""
    def __call__(self, spec: ModelSpec): ...


_NPU_FAMILIES: dict[str, _NpuFamily] = {
    "bert384": _bert384_family,
    "qwen": _qwen_family,
}


def open_npu_kernel(xclbin_path: str, insts_path: str, M: int, K: int, N: int,
                    dtype_in, dtype_out):
    """Construct the frozen `FastNpuKernel` for a compiled GEMM (#175).

    The compiled-family runtime (engine/npu_bert.py) gets its kernel objects
    through this function instead of importing `fast_kernel` itself, so every
    import of a frozen serve/ module stays in this file (ADR-0002's one
    consumer site, pinned by tests/test_engine.py).
    """
    from fast_kernel import FastNpuKernel
    return FastNpuKernel(xclbin_path, insts_path, M, K, N,
                         dtype_in=dtype_in, dtype_out=dtype_out)


def _family_for(name: str) -> _NpuFamily:
    """Resolve an NPU adapter name to its family factory.

    Hand-written families in `_NPU_FAMILIES` first, then a compiled family
    whose manifest sits in the gemms root (engine/compile.py, #175). A name
    that resolves to neither is a registry bug (RuntimeError).
    """
    if name in _NPU_FAMILIES:
        return _NPU_FAMILIES[name]
    from .npu_bert import compiled_family
    family = compiled_family(name)
    if family is None:
        raise RuntimeError(f"NPU adapter '{name}' not implemented.")
    return family


def kernel_target_of(name: str) -> str:
    """The kernel target a family was built for (#179): a compiled-family
    manifest records it; the hand-written families' published xclbins are
    HOST_KERNEL_TARGET (AIE2 / XDNA 1)."""
    if name in _NPU_FAMILIES:
        return HOST_KERNEL_TARGET
    from .compile import read_family_manifest
    manifest = read_family_manifest(name)
    return manifest["target"] if manifest else HOST_KERNEL_TARGET


def require_kernel_target(target: str, what: str) -> None:
    """Refuse a family whose kernels were built for another NPU generation (#179).

    StackNotReadyError (machine/stack mismatch), never a device-path crash."""
    problem = npu_geometry.kernel_target_problem(
        target, npu_geometry.machine_generation())
    if problem:
        raise StackNotReadyError(f"{what}: {problem}")


class NpuModelAdapter:
    """The ONE adapter over any compiled NPU family.

    The pre-#166 pair (`_Bert384Adapter`, `_QwenAdapter`) each re-implemented
    the same orchestration (lazy load + `embed_in_batches`, with `spec` carried
    twice through the protocol) around a different forward. Now the family
    builds `(tokenizer, forward)` and this class owns the rest."""

    def __init__(self, spec: ModelSpec):
        self._spec = spec
        self._tok = None
        self._forward = None

    def _ensure(self):
        if self._forward is None:
            require_kernel_target(kernel_target_of(self._spec.npu), self._spec.alias)
            self._tok, self._forward = _family_for(self._spec.npu)(self._spec)
        return self._tok, self._forward

    def embed(self, spec: ModelSpec, texts: list[str]) -> np.ndarray:
        tok, forward = self._ensure()
        return embed_in_batches(tok, forward, spec, texts)


# ─── factory ─────────────────────────────────────────────────────────────────

# One home for the backend vocabulary: the CLI's -b choices, the bench sweep
# and the server's request validation all read this.
BACKENDS = ("cpu", "gpu", "npu", "auto")


def compile_requested() -> bool:
    """Env gate for torch.compile (CUDA-graph replay) on the device backends.

    Opt-in: the cold compile is ~8 s, so it is worth paying only for a long-lived
    server or a benchmark, never a one-shot embed. --compile on the CLI sets it
    for that process; the env var lets a deployment or a CI-benchmark harness
    pin it without a flag.
    """
    return bool(os.environ.get("XDNA_TORCH_COMPILE"))


def make_backend(backend: str, spec: ModelSpec, use_compile: bool | None = None) -> EmbedBackend:
    """Resolve 'npu' | 'cpu' | 'gpu' | 'auto' against a ModelSpec and build it.

    `use_compile` (torch.compile for the device backends) defaults to the env gate:
    None -> compile_requested(); an explicit bool overrides it. Named with a
    verb so it never shadows the builtin `compile`. The NPU backend
    ignores it -- its forward is hand-dispatched kernels, not an eager torch
    graph, so there is nothing for Inductor to capture.
    """
    if use_compile is None:
        use_compile = compile_requested()
    if backend == "cpu":
        return CpuBackend(spec)
    if backend == "npu":
        return NpuBackend(spec)
    if backend == "gpu":
        return GpuBackend(spec, use_compile=use_compile)
    if backend == "auto":
        # lazy: engine/auto.py imports this module (it drives Cpu/Gpu/NpuBackend
        # through the module attribute, so test stubs on backends.* stay the seam)
        from .auto import AutoBackend
        return AutoBackend(spec, use_compile=use_compile)
    raise ValueError(f"unknown backend '{backend}'")
