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

from .models import ModelSpec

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

# ─── one home for the compiled-NPU batch geometry ────────────────────────────

# THE SINGLE SOURCE for "how many texts go into one NPU forward". Everything
# else reads this: both adapters' padding loop, the server's batching default
# (engine/server.py) and the CLI's --max-batch default (engine/cli.py).
#
# It is a *fact about the published xclbins*, not a knob: the kernels under
# XDNA_HOME/iron/gemms were compiled at M=4096 rows (frozen provenance:
# serve/qwen_backend.py:8 "M=4096 (batch 64 x seq 64)", and bf16_backend.py:26
# ROOTS offers one directory per compiled M). Changing this number changes no
# kernel; it only changes how often the frozen backend's own guard fires --
# serve/qwen_backend.py:50 (`assert M == self.M`) and serve/bf16_backend.py:42-44
# (KeyError for an M with no compiled directory).
#
# What was wrong before: the value existed FOUR times (both adapters, the server
# default, the CLI default) with nothing relating them, so the CLI could coalesce
# a different batch than the adapters padded to; and nothing checked it against
# the registry, so a spec with max_seq != 64 would make every NPU call for it
# assert deep inside frozen device code, far from the cause.
NPU_COMPILED_M = 4096   # rows in every published bf16 xclbin, both families
NPU_MAX_SEQ = 64        # tokens padded per text; == ModelSpec.max_seq for all specs
NPU_BATCH = NPU_COMPILED_M // NPU_MAX_SEQ   # texts per forward


def check_npu_geometry(spec: ModelSpec) -> None:
    """Raise if `spec` cannot run on the compiled NPU kernels.

    Device-free by design: it compares the registry against the compiled geometry,
    so it runs in CI with no /dev/accel and no XRT stack -- which is exactly where
    the mismatch would otherwise go unnoticed until a device call asserted inside
    frozen backend code with no pointer back to the cause.
    """
    if spec.max_seq != NPU_MAX_SEQ:
        # Plain RuntimeError, deliberately NOT in the taxonomy (#101): a spec
        # that cannot run on the compiled kernels is a design/registry error
        # to fix (asserted device-free in CI), not a machine diagnosis -- a
        # degrade path must never classify it as "environment".
        raise RuntimeError(
            f"model '{spec.alias}' has max_seq={spec.max_seq} but the published "
            f"NPU kernels are compiled at M={NPU_COMPILED_M} with seq={NPU_MAX_SEQ} "
            f"(batch {NPU_BATCH}); a different seq length needs its own compiled "
            f"design. See iron/designs/ for the geometry, or `xdna-embed compile "
            f"{spec.alias}` for an ONNX export path.")
    if NPU_COMPILED_M % spec.max_seq:
        raise RuntimeError(
            f"compiled M={NPU_COMPILED_M} is not a multiple of {spec.alias} "
            f"max_seq={spec.max_seq}; a batch could not be padded to M.")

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
        if spec.npu not in _NPU_ADAPTERS:
            # Plain RuntimeError: an adapter name with no implementation is a
            # registry bug that must propagate loudly, never be diagnosed as
            # "environment" or "device" by a degrade path (#101).
            raise RuntimeError(f"NPU adapter '{spec.npu}' not implemented.")
        # Ordering is deliberate: this check only means anything once the model
        # *has* compiled kernels, so it comes after both guards above.
        check_npu_geometry(spec)
        self.spec = spec
        self._adapter = _NPU_ADAPTERS[spec.npu](spec)
        self._ready = False

    @property
    def dim(self) -> int:
        return self.spec.dim

    def warmup(self):
        self._adapter.load()
        self._ready = True
        with torch.no_grad():
            self.embed(["warmup"] * 4)

    def embed(self, texts: list[str]) -> np.ndarray:
        self._adapter.load()
        self._ready = True
        # Serialise ALL NPU inference: the device has pooled BOs and can run one
        # batch at a time. Multiple model workers share the singleton backend.
        with _NPU_LOCK:
            return self._adapter.embed(self.spec, texts)


# ─── NPU adapters (one per compiled model family) ────────────────────────────

class _NpuAdapter(Protocol):
    def __init__(self, spec: ModelSpec) -> None: ...
    def load(self) -> None: ...
    def embed(self, spec: ModelSpec, texts: list[str]) -> np.ndarray: ...


def embed_in_batches(tokenizer, forward, spec: ModelSpec,
                     texts: list[str], batch: int = NPU_BATCH) -> np.ndarray:
    """Run a compiled-NPU forward over `texts` in batch-sized chunks.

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


class _Bert384Adapter:
    """Any 384-dim BERT sentence model on NPU (MiniLM / BGE-small / E5-small).

    These all share the SAME bf16 GEMM shapes (qkv 384->1152, o 384->384,
    ffn1 384->1536, ffn2 1536->384), so one set of compiled xclbins serves
    the whole family. Layer count + pooling come from the ModelSpec / weights.
    The Bf16Backend is a process-wide SINGLETON, so minilm + bge + e5 can all be
    resident at once sharing one set of kernels and contexts. (The "4 contexts"
    figure is measured FALSE as a capacity claim -- 24+ hw_contexts hold at once;
    what is real is serialised execution. See
    iron/results/npu-capability-coverage.md.)

    The chunk/pad/encode loop itself is not here: it is
    ``embed_in_batches``, shared with ``_QwenAdapter``.
    """

    def __init__(self, spec):
        self._spec = spec
        self._model = self._tok = None

    @staticmethod
    def _shared_backend():
        """Process-wide singleton Bf16Backend (shared kernels/contexts)."""
        global _BF16_SINGLETON
        if _BF16_SINGLETON is None:
            from bf16_backend import Bf16Backend
            _BF16_SINGLETON = Bf16Backend()
        return _BF16_SINGLETON

    def _resolve_weights(self, spec):
        """spec.weights_dir -> env XDNA_WEIGHTS_<ALIAS> -> HF cache download."""
        env_key = "XDNA_WEIGHTS_" + spec.alias.upper().replace("-", "_")
        for cand in (spec.weights_dir, os.environ.get(env_key)):
            if cand and (Path(cand) / "model.safetensors").exists():
                return cand
        # fall back to HF cache (download if needed)
        from huggingface_hub import snapshot_download
        p = snapshot_download(repo_id=spec.hf_id, allow_patterns=[
            "config.json", "model.safetensors", "tokenizer.json",
            "tokenizer_config.json", "vocab.txt"])
        return p

    def load(self):
        if self._model is not None:
            return
        from forward_bf16 import build_bf16_model
        from transformers import AutoTokenizer
        wdir = self._resolve_weights(self._spec)
        self._tok = AutoTokenizer.from_pretrained(self._spec.hf_id)
        self._model = build_bf16_model(
            wdir, self._shared_backend().run, pooling=self._spec.pooling)

    def embed(self, spec, texts):
        from forward_bf16 import forward_bf16
        self.load()
        model, run = self._model, self._shared_backend().run
        return embed_in_batches(
            self._tok,
            lambda ids, mask: forward_bf16(model, ids, mask, run),
            spec, texts)


class _QwenAdapter:
    """Qwen3-Embedding-0.6B on NPU: decoder forward (RMSNorm/GQA/SwiGLU, last-token pool).

    Batch geometry comes from ``embed_in_batches``, shared with ``_Bert384Adapter``.
    """

    def __init__(self, spec):
        self._spec = spec
        self._model = self._weights = self._npu = self._spath = self._tok = None

    def _find_safetensors(self):
        if self._spath:
            return self._spath
        # single resolver, shared with the helper scripts: QWEN_WEIGHTS ->
        # XDNA_HOME/weights/qwen3-0.6b -> HF cache (HF_HOME-aware). The inline
        # glob of ~/.cache/... ignored both XDNA_HOME and HF_HOME, so the weights
        # were "not found" whenever either was relocated.
        from qwen_forward import find_weights
        self._spath = find_weights()
        return self._spath

    def load(self):
        if self._model is not None:
            return
        from qwen_backend import QwenBf16Backend
        from qwen_forward import load_model, load_weights
        from transformers import AutoTokenizer
        sp = self._find_safetensors()
        self._tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
        self._npu = QwenBf16Backend()
        self._model = load_model(sp, self._npu.run)
        self._weights = load_weights(sp)

    def embed(self, spec, texts):
        from qwen_forward import forward
        self.load()
        model, npu, weights = self._model, self._npu, self._weights
        return embed_in_batches(
            self._tok,
            lambda ids, mask: forward(model, ids, mask, npu.run, weights),
            spec, texts)


_NPU_ADAPTERS: dict[str, type[_NpuAdapter]] = {
    "bert384": _Bert384Adapter,
    "qwen": _QwenAdapter,
}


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
        return AutoBackend(spec, use_compile=use_compile)
    raise ValueError(f"unknown backend '{backend}'")


class AutoBackend:
    """Picks cpu / gpu / npu per (machine, model) by measuring them once.

    On warmup it times a probe batch on every backend this machine can run for
    this model, then caches the winner for the process lifetime. Measuring, not
    guessing, is the point: on XDNA 1 CPU bf16 beats the NPU (#24) and the iGPU
    beats CPU (#25) -- and which of those wins is a property of the machine,
    not of the code.

    Device backends are serial resources (amdxdna serialises kernel execution —
    four GEMMs enqueued together wait in the same time as the same four run
    one at a time, measured; a GPU holds model weights in VRAM), so candidates
    are built and released one at a time during calibration. Only backends
    within FAIL_SLOW_FRACTION
    of the fastest stay live; releasing the rest is what keeps an iGPU + NPU
    combination from exhausting either budget.
    """
    name = "auto"

    # A backend stays live only if it is within this factor of the best
    # measurement. Median-of-3 is stable enough that no wider margin is needed.
    FAIL_SLOW_FRACTION = 0.20

    def __init__(self, spec: ModelSpec, use_compile: bool = False):
        self.spec = spec
        self._use_compile = use_compile
        self._pool: dict[str, object] = {}     # backend name -> live instance
        self._choice = None                    # winner after calibration
        self._last_choice = None

    @property
    def dim(self) -> int:
        return self.spec.dim or self._cpu().dim

    def _cpu(self):
        eng = self._pool.get("cpu")
        if eng is None:
            eng = CpuBackend(self.spec)
            self._pool["cpu"] = eng
        return eng

    def _candidates(self) -> list[str]:
        """Backends this machine could run for this model, before measuring."""
        cands = ["cpu"]
        if gpu_available():
            cands.append("gpu")
        if self.spec.npu is not None and npu_available():
            cands.append("npu")
        return cands

    def warmup(self):
        self._choice = self._calibrate()

    def _calibrate(self) -> str:
        """Measure one candidate at a time; keep the ones worth keeping."""
        import statistics

        probe = [
            "the quick brown fox jumps over the lazy dog in the park",
            "machine learning models process text into dense vectors",
            "a cat sleeps quietly on the windowsill all afternoon",
        ]
        measured: list[tuple[str, float, object]] = []
        for name in self._candidates():
            if name == "cpu":
                eng = self._cpu()
            else:
                try:
                    eng = (GpuBackend(self.spec, use_compile=self._use_compile)
                           if name == "gpu" else NpuBackend(self.spec))
                # blind: third-party backend init fails in ANY way (torch
                # asserts, HF downloads, device refusals); "unavailable" is
                # the verdict and the reason+error go to stderr
                except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
                    sys.stderr.write(f"[auto] {name} unavailable ({e}); skipping\n")
                    continue
            try:
                eng.warmup()
                ts = []
                for _ in range(3):
                    t0 = time.monotonic()
                    eng.embed(probe)
                    sync = getattr(eng, "synchronize", None)
                    if sync is not None:
                        sync()
                    ts.append(time.monotonic() - t0)
                measured.append((name, statistics.median(ts), eng))
            # blind: measuring a candidate runs arbitrary model code; any
            # failure means "candidate unusable", the reason+error go to stderr
            except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
                sys.stderr.write(f"[auto] {name} probe failed ({e}); skipping\n")
        if not measured:
            return "cpu"
        best = min(t for _n, t, _e in measured)
        keep = [m for m in measured if m[1] <= max(best, 1e-12) / self.FAIL_SLOW_FRACTION]
        self._pool = {name: eng for name, _t, eng in keep}
        winner = min(keep, key=lambda m: m[1])[0]
        sys.stderr.write(
            "[auto] calibrated: "
            + " ".join(f"{name}={t*1000:.1f}ms" for name, t, _e in measured)
            + f" -> {winner} (pool: {','.join(sorted(self._pool))})\n")
        return winner

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._choice is None:      # not warmed (direct use); stay on cpu
            self._choice = "cpu"
        # Winner first, then the other live backends: a transient device failure
        # degrades to a correct answer instead of an error.
        order = [self._choice] + [n for n in sorted(self._pool) if n != self._choice]
        for name in order:
            eng = self._pool.get(name)
            if eng is None:
                continue
            try:
                out = eng.embed(texts)
            # blind: degrade-don't-raise contract -- a device/adapter
            # failure must fall back to a correct CPU answer, not kill the
            # request; reason+error go to stderr and _last_choice flips
            except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
                sys.stderr.write(f"[auto] {name} failed ({e}); falling back\n")
                self._pool.pop(name, None)
                self._choice = "cpu"
                continue
            self._last_choice = name
            return out
        self._last_choice = "cpu"
        return self._cpu().embed(texts)
