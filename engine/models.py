"""Model registry for the embedding engine.

A ModelSpec captures everything the engine needs to embed with a given model on
a given backend:

  - hf_id     HuggingFace id (for tokenizer + CPU weights)
  - dim       embedding dimensionality
  - max_seq   sequence length (NPU path is compiled for a FIXED seq*batch = M)
  - pooling   "mean" | "last_token" | "cls"
  - normalize L2-normalize the pooled vector (True for all sentence-embedders)
  - npu       name of the NPU adapter in backends._NPU_ADAPTERS, or None
              (None => CPU-only; the NPU can't run arbitrary uncompiled models)

Adding NPU support for a NEW model = `xdna-embed compile <hf-model>`
(engine/compile.py): it extracts the model's shapes, compiles its bf16 GEMM
xclbins and writes a family manifest that `resolve`/`list` read via
`engine/compile.py#compiled_specs` (#175). The static REGISTRY below holds the
published families only. This is the one place the engine differs from
llama.cpp: the NPU is not a universal JIT, it needs per-model-shape compiled
kernels.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

# Single source of truth for where compiled GEMMs + weights live. A legacy
# XDNA_HOME override wins; otherwise use the XDG cache base (XDG_CACHE_HOME,
# defaulting to ~/.cache) + xdna-npu (#207). All production NPU paths derive
# from it; XDNA_GEMM_ROOT remains a separate legacy override for the gemms tree.
def _default_xdna_home() -> str:
    legacy = os.environ.get("XDNA_HOME")
    if legacy:
        return legacy
    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    if not xdg or not Path(xdg).is_absolute():
        xdg = "~/.cache"          # XDG spec: relative/empty XDG_CACHE_HOME is ignored
    return str(Path(xdg) / "xdna-npu")


XDNA_HOME = os.path.expanduser(_default_xdna_home())  # noqa: PTH111  -- Path.expanduser() raises at import when home is undeterminable (no $HOME, uid absent from passwd: arbitrary-uid containers); os.path keeps the literal `~` and degrades like the frozen serve/ modules (pinned in tests/test_engine.py)


def _weights(alias: str) -> str:
    """Local weights dir for a model alias under XDNA_HOME."""
    return os.path.join(XDNA_HOME, "weights", alias)  # noqa: PTH118  -- XDNA_HOME is a str by the leaf above; the string join keeps _weights str-in/str-out (the frozen serve/ modules derive the same tree this way)


def gemms_root() -> str:
    """Where compiled bf16 GEMM families live: $XDNA_GEMM_ROOT, else
    `$XDNA_HOME/iron/gemms` (#175).

    XDNA_GEMM_ROOT is the same override the frozen `serve/bf16_backend.py#ROOTS`
    honours, so a scratch run or a container (where `$XDNA_HOME` is read-only)
    points both at one writable directory. Read at call time, not import time,
    so tests can redirect it with `monkeypatch.setenv`."""
    root = os.environ.get("XDNA_GEMM_ROOT")
    if root:
        return root
    return os.path.join(XDNA_HOME, "iron", "gemms")  # noqa: PTH118  -- str boundary like _weights above; Path(gemms_root()) is what callers use when they need path ops


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    hf_id: str
    dim: int
    max_seq: int
    pooling: str            # "mean" | "last_token" | "cls"
    normalize: bool
    npu: str | None         # adapter name, or None if not NPU-supported
    weights_dir: str | None = None   # local safetensors dir (else: HF cache)


# Registry. `npu` is set only for models with compiled xclbins on THIS machine.
REGISTRY: dict[str, ModelSpec] = {
    "minilm": ModelSpec(
        alias="minilm",
        hf_id="sentence-transformers/all-MiniLM-L6-v2",
        dim=384, max_seq=64, pooling="mean", normalize=True,
        npu="bert384", weights_dir=_weights("minilm"),
    ),
    "qwen3-0.6b": ModelSpec(
        alias="qwen3-0.6b",
        hf_id="Qwen/Qwen3-Embedding-0.6B",
        dim=1024, max_seq=64, pooling="last_token", normalize=True,
        npu="qwen", weights_dir=_weights("qwen3-0.6b"),
    ),
    # #223: the cross-encoder — SAME base model, SAME compiled kernels, but a
    # relevance-score head (dim 1) instead of an embedding. max_seq 512 x batch
    # 8 fills the compiled M=4096; `pooling="rerank"` is the marker every
    # embed path refuses (use POST /v1/rerank or `xdna-embed rerank`).
    "qwen3-reranker": ModelSpec(
        alias="qwen3-reranker",
        hf_id="Qwen/Qwen3-Reranker-0.6B",
        dim=1, max_seq=512, pooling="rerank", normalize=False,
        npu="qwen-rerank", weights_dir=_weights("qwen3-reranker"),
    ),
    # BERT-384 family: share MiniLM's compiled bf16 GEMM kernels (same shapes).
    "bge-small": ModelSpec(
        alias="bge-small", hf_id="BAAI/bge-small-en-v1.5",
        dim=384, max_seq=64, pooling="cls", normalize=True,
        npu="bert384", weights_dir=_weights("bge-small"),
    ),
    "e5-small": ModelSpec(
        alias="e5-small", hf_id="intfloat/e5-small-v2",
        dim=384, max_seq=64, pooling="mean", normalize=True,
        npu="bert384", weights_dir=_weights("e5-small"),
    ),
    # #176: three more 384/1536 12-layer BERT encoders -- identical GEMM shapes
    # to MiniLM, so they join the same compiled family with no new xclbins.
    "minilm-l12": ModelSpec(
        alias="minilm-l12", hf_id="sentence-transformers/all-MiniLM-L12-v2",
        dim=384, max_seq=64, pooling="mean", normalize=True,
        npu="bert384", weights_dir=_weights("minilm-l12"),
    ),
    "multilingual-e5-small": ModelSpec(
        alias="multilingual-e5-small", hf_id="intfloat/multilingual-e5-small",
        dim=384, max_seq=64, pooling="mean", normalize=True,
        npu="bert384", weights_dir=_weights("multilingual-e5-small"),
    ),
    "gte-small": ModelSpec(
        alias="gte-small", hf_id="thenlper/gte-small",
        dim=384, max_seq=64, pooling="mean", normalize=True,
        npu="bert384", weights_dir=_weights("gte-small"),
    ),
    # #222: zero-kernel registry adds -- the same 384/1536 shapes, so they join
    # the compiled family with no new xclbins. Each entry is checked against the
    # downloaded config.json at prepare time (engine/compile.py#
    # validate_registered_geometry): the registry is a claim, the config is the
    # evidence. Pooling follows each model card (arctic: CLS; the MiniLM
    # sentence-transformers: mean).
    "arctic-embed-s": ModelSpec(
        alias="arctic-embed-s", hf_id="Snowflake/snowflake-arctic-embed-s",
        dim=384, max_seq=64, pooling="cls", normalize=True,
        npu="bert384", weights_dir=_weights("arctic-embed-s"),
    ),
    "multi-qa-minilm": ModelSpec(
        alias="multi-qa-minilm",
        hf_id="sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
        dim=384, max_seq=64, pooling="mean", normalize=True,
        npu="bert384", weights_dir=_weights("multi-qa-minilm"),
    ),
    "paraphrase-minilm-l12": ModelSpec(
        alias="paraphrase-minilm-l12",
        hf_id="sentence-transformers/paraphrase-MiniLM-L12-v2",
        dim=384, max_seq=64, pooling="mean", normalize=True,
        npu="bert384", weights_dir=_weights("paraphrase-minilm-l12"),
    ),
    # #224: granite-embedding is CPU-only BY MEASURED DESIGN: it is a roberta
    # (position embeddings offset by padding_idx=2, BPE tokenizer), which the
    # generic BERT forward does not model -- registering it for the NPU would
    # compute wrong embeddings silently. Compile-path members of the
    # bert-768-3072 family (arctic-embed-m, bge-base) live in the family
    # manifest, not here; `xdna-embed compile` recreates them.
    "granite-embedding-125m": ModelSpec(
        alias="granite-embedding-125m",
        hf_id="ibm-granite/granite-embedding-125m-english",
        dim=768, max_seq=64, pooling="cls", normalize=True,
        npu=None,
    ),
}


def resolve(model: str) -> ModelSpec:
    """Resolve a `-m` argument to a ModelSpec.

    Precedence: a static REGISTRY alias, then a model registered by a compiled
    family manifest (`xdna-embed compile`, #175), else an arbitrary HuggingFace
    id (CPU-only, mean pooling, seq 512; `spec.npu is None` is what marks it).
    Returns the spec alone: the bool the tuple used to carry
    (`is_arbitrary_hf_id`) had no production reader (#166)."""
    if model in REGISTRY:
        return REGISTRY[model]
    # lazy: engine/compile.py imports ModelSpec from this module
    from .compile import compiled_specs
    compiled = compiled_specs()
    if model in compiled:
        return compiled[model]
    # arbitrary HF id -> CPU-only spec
    return ModelSpec(
        alias=model, hf_id=model, dim=0, max_seq=512,
        pooling="mean", normalize=True, npu=None,
    )


def all_specs() -> dict[str, ModelSpec]:
    """Static REGISTRY plus compiled-family manifests, static aliases winning.

    One view for `list`, `info`, and `GET /v1/models`; `resolve()` follows the
    same precedence (a static alias wins over a manifest entry with that name).
    """
    from .compile import compiled_specs
    specs = dict(REGISTRY)
    for alias, spec in compiled_specs().items():
        specs.setdefault(alias, spec)
    return specs
