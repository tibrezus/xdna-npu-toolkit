"""Cross-encoder reranking: Qwen3-Reranker-0.6B on the qwen GEMM family (#223).

`POST /v1/rerank` was a BI-ENCODER cosine rerank (#176) because "no
cross-encoder forward exists in the engine". This module adds the real thing:
`Qwen/Qwen3-Reranker-0.6B` is the SAME base model as the already-supported
Qwen3-Embedding-0.6B, so the 28-layer decoder runs on the SAME compiled bf16
GEMM kernels (one family, M=4096 = 8 pairs x 512 tokens). Only the head
differs: final RMSNorm, then the tied lm-head projection over the "yes"/"no"
token pair at the final position — a [B,1024]x[1024,V] matmul on CPU, for
which no compiled kernel exists and none is needed at this size.

Protocol (pinned by the model card, tests pin the exact strings): a chat-format
prompt ending in an empty `think` block; relevance = P("yes") over the
{"no","yes"} pair at the final position.

The decoder loop here is the second qwen forward next to the frozen
`serve/qwen_forward.py` — the same precedent as engine/npu_bert.py's generic
BERT forward (#175): the frozen forward pools+normalizes into an embedding and
cannot return last-position hidden states, and frozen code is not edited
(ADR-0001/0002). Equivalence with the frozen algebra is pinned device-free by
tests/test_reranker.py against an independent torch reference, plus a
batching-invariance pin (a padded row must score like the row alone).
"""
from __future__ import annotations

import numpy as np
import torch

# Runtime geometry: the compiled qwen kernels run exactly M=4096 rows
# (serve/qwen_backend.py asserts it). 8 pairs of 512 tokens fill one forward;
# larger jobs are chunked.
SEQ = 512
BATCH = 8
M = SEQ * BATCH

DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query")

_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided below. Note that the answer can only be "yes" or "no".')

DOC_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def prompt_head(instruction: str, query: str) -> str:
    """Everything up to (and including) the `<Document>: ` marker."""
    return (
        "<|im_start|>system\n"
        f"{_SYSTEM}<|im_end|>\n"
        "<|im_start|>user\n"
        f"<Instruct>: {instruction}\n"
        f"<Query>: {query}\n"
        "<Document>: "
    )


def full_prompt(instruction: str, query: str, document: str) -> str:
    """The complete prompt string (tests pin it verbatim against the card)."""
    return prompt_head(instruction, query) + document + DOC_TAIL


def _enc_ids(enc) -> list[int]:
    """Tokenizers return `list[int]` (HF `__call__` wraps in one more list) or
    a mapping — normalize to the flat id list."""
    ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return list(ids)


def pair_ids(tok, instruction: str, query: str, document: str,
             seq: int = SEQ) -> list[int]:
    """Token ids for one pair, the document truncated to fit `seq` exactly.

    The cut is token-level surgery around the document region (head + doc +
    tail), never a blind tail-truncate — the assistant/think tail MUST survive
    or the scored position would not be the one that predicts yes/no.
    """
    head = _enc_ids(tok(prompt_head(instruction, query),
                        add_special_tokens=False))
    tail = _enc_ids(tok(DOC_TAIL, add_special_tokens=False))
    doc = _enc_ids(tok(document, add_special_tokens=False))
    budget = seq - len(head) - len(tail)
    if budget <= 0:
        raise ValueError(
            f"instruction+query tokenize to {len(head)} tokens; the compiled "
            f"seq={seq} budget leaves no room for a document (tail needs "
            f"{len(tail)}). Shorten --instruction or the query.")
    return head + doc[:budget] + tail


def pad_batch(ids_rows: list[list[int]], seq: int,
              pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad to [B, seq]; right padding keeps `mask.sum-1` the last real
    token (the position the frozen forward and this module score)."""
    b = len(ids_rows)
    ids = np.full((b, seq), pad_id, dtype=np.int64)
    mask = np.zeros((b, seq), dtype=np.int64)
    for i, row in enumerate(ids_rows):
        n = min(len(row), seq)
        ids[i, :n] = row[:n]
        mask[i, :n] = 1
    return ids, mask


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Dtype-for-dtype mirror of the frozen `qwen_forward.rmsnorm`."""
    o = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()
    return o.to(x.dtype)


def _rope_cos_sin(seq: int, theta: float, head_dim: int):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq).float()
    freqs = torch.outer(pos, inv)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x, cos, sin):
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    rot = torch.cat([-x2, x1], -1)
    cos_full = torch.cat([cos, cos], -1)
    sin_full = torch.cat([sin, sin], -1)
    return x * cos_full + rot * sin_full


def hidden_last(model: dict, ids: np.ndarray, mask: np.ndarray, run,
                meta: dict) -> torch.Tensor:
    """Final-norm hidden state at each row's last real token: [B, H] bf16.

    Same algebra as the frozen decoder loop (RMSNorm, q/k-norm, RoPE, GQA,
    SwiGLU, causal + padding masks), stopping before the pooling the frozen
    forward exists for.
    """
    n_heads, n_kv, head_dim = meta["NQ"], meta["NKV"], meta["HD"]
    eps, theta = meta["EPS"], meta["THETA"]
    b, seq = ids.shape
    ids_t = torch.from_numpy(ids)
    mask_t = torch.from_numpy(mask)
    cos, sin = _rope_cos_sin(seq, theta, head_dim)
    h = model["embed"][ids_t]
    ext = mask_t[:, None, None, :].to(torch.bfloat16)
    causal = torch.triu(torch.full((seq, seq), -1e4, dtype=torch.bfloat16),
                        diagonal=1)
    sqrt_hd = float(np.sqrt(head_dim))
    for ly in model["layers"]:
        h_in = _rmsnorm(h, ly["in_ln"], eps)
        q, k, v = ly["qkv"](h_in)
        q = q.reshape(b, seq, n_heads, head_dim)
        k = k.reshape(b, seq, n_kv, head_dim)
        v = v.reshape(b, seq, n_kv, head_dim)
        q = _rmsnorm(q, ly["q_norm"], eps)
        k = _rmsnorm(k, ly["k_norm"], eps)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        k = k.repeat_interleave(n_heads // n_kv, 1)
        v = v.repeat_interleave(n_heads // n_kv, 1)
        scores = (q.float() @ k.float().transpose(-2, -1)) / sqrt_hd
        scores = scores + causal + (1.0 - ext) * -1e4
        attn = torch.softmax(scores, -1).to(torch.bfloat16)
        ctx = (attn @ v).permute(0, 2, 1, 3).reshape(b, seq, n_heads * head_dim)
        h = h + ly["o"](ctx)
        h2 = _rmsnorm(h, ly["post_ln"], eps)
        gate, up = ly["gate_up"](h2)
        mlp = ly["down"](torch.nn.functional.silu(gate) * up)
        h = h + mlp
    h = _rmsnorm(h, model["final_ln"], eps)
    last = mask_t.sum(1) - 1
    return h[torch.arange(b), last]


def yes_no_scores(model: dict, ids: np.ndarray, mask: np.ndarray, run,
                  meta: dict, yes_id: int, no_id: int) -> np.ndarray:
    """P("yes") over the {"no","yes"} pair at the final position: float32 [B].

    lm head = tied `embed_tokens` (Qwen3-0.6B: tie_word_embeddings=true); the
    projection runs on CPU bf16 — no compiled kernel for [1024, vocab], and
    none is needed at one position per pair.
    """
    h = hidden_last(model, ids, mask, run, meta)          # [B, H] bf16
    logits = (h @ model["embed"].T).float()               # [B, vocab]
    pair = logits[:, [no_id, yes_id]]
    p = torch.softmax(pair, dim=-1)[:, 1]
    return p.numpy().astype(np.float32)


class CrossEncoderScorer:
    """Score (query, documents) pairs; `engine` injects the backend engine.

    The NPU engine (`backends.qwen_rerank_engine`) shares the qwen GEMM
    singleton with the embedding family; scoring holds `backends._NPU_LOCK`
    for the whole chunked run so it serialises with every other NPU consumer
    the same way `NpuBackend.embed` does.
    """

    def __init__(self, spec, tok, model, run, meta, *, device: str = "npu"):
        self.spec = spec
        self.tok = tok
        self.model = model
        self.run = run
        self.meta = meta
        self.device = device
        self.yes_id = tok.convert_tokens_to_ids("yes")
        self.no_id = tok.convert_tokens_to_ids("no")
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None \
            else tok.eos_token_id

    @property
    def name(self) -> str:
        return self.device

    def score(self, query: str, documents: list[str],
              instruction: str = DEFAULT_INSTRUCTION,
              seq: int = SEQ, batch: int = BATCH) -> np.ndarray:
        rows = [pair_ids(self.tok, instruction, query, d, seq)
                for d in documents]
        out = np.empty(len(documents), dtype=np.float32)
        lock = None
        if self.device == "npu":
            from . import backends
            lock = backends._NPU_LOCK
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            # every forward fills the compiled M exactly (qwen_backend asserts
            # M): short tail chunks are padded with empty (fully masked-off)
            # rows whose outputs are discarded
            ids, mask = pad_batch(chunk + [[]] * (batch - len(chunk)),
                                  seq, self.pad_id)
            if lock is not None:
                with lock:
                    s = yes_no_scores(self.model, ids, mask, self.run,
                                      self.meta, self.yes_id, self.no_id)
            else:
                s = yes_no_scores(self.model, ids, mask, self.run,
                                  self.meta, self.yes_id, self.no_id)
            out[start:start + len(chunk)] = s[:len(chunk)]
        return out


def npu_scorer(spec):
    """The NPU cross-encoder for a registered reranker spec (#223).

    Resolution goes through `backends.qwen_rerank_engine` — the ONE frozen
    import site (ADR-0002), which shares the qwen GEMM singleton and the
    weight resolver with the embedding family.
    """
    from . import backends
    tok, model, meta, run = backends.qwen_rerank_engine(spec)
    return CrossEncoderScorer(spec, tok, model, run, meta, device="npu")


def cpu_scorer(spec):
    """Transformers fp32 reference: AutoModelForCausalLM logits at the last
    position, the same prompt + yes/no protocol. The correctness reference the
    measured table in engine/README.md is computed against."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, dtype=torch.float32)
    model.eval()

    def run(ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = model(input_ids=torch.from_numpy(ids),
                        attention_mask=torch.from_numpy(mask))
        last = torch.from_numpy(mask).sum(1) - 1
        h = out.logits[torch.arange(ids.shape[0]), last]
        return h.numpy()

    yes_id = tok.convert_tokens_to_ids("yes")
    no_id = tok.convert_tokens_to_ids("no")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None \
        else tok.eos_token_id

    def score(query: str, documents: list[str],
              instruction: str = DEFAULT_INSTRUCTION,
              seq: int = SEQ, batch: int = BATCH) -> np.ndarray:
        rows = [pair_ids(tok, instruction, query, d, seq) for d in documents]
        out = np.empty(len(documents), dtype=np.float32)
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            ids, mask = pad_batch(chunk, seq, pad_id)
            logits = run(ids, mask)
            pair = torch.from_numpy(logits[:, [no_id, yes_id]])
            out[start:start + len(chunk)] = torch.softmax(pair, -1)[:, 1].numpy()
        return out

    return score


def is_cross_encoder(spec) -> bool:
    """A registered reranker (not an embedder): `pooling == "rerank"`."""
    return getattr(spec, "pooling", None) == "rerank"
