"""The OpenAI-compatible embeddings contract, outside the HTTP handler (#167).

`xdna-embed server` used to inline the whole request contract in
`BaseHTTPRequestHandler.do_POST`: validation → 400/413, pool resolution → 503,
submit → 500, `dimensions` slicing, `base64`/`float` encoding, `usage`, and the
`xdna_meta` block. The only seam was a live socket, so every contract test paid
a server fixture; and the coalesced batch size the response reports rode a
private attribute on a `Future` (`fut._xdna_batch_size`).

This module is that contract: `handle_embeddings(body, pool, limits) ->
(status, payload)`. The HTTP handler is a thin adapter over it (`_send`), and
tests drive it with a fake pool — no socket, no port.

`POST /v1/rerank` (#176) is the second endpoint of the same contract module:
`handle_rerank(body, pool, limits)`. It is a BI-ENCODER rerank — the query and
every document go through the configured embedding backend in ONE submission
(`[query, *documents]`), and each document's `relevance_score` is the cosine of
its embedding with the query (no cross-encoder forward exists in the engine,
and none is faked). Both endpoints share `_execute` so the two blind catches
below have exactly one home each (tests/test_errors.py pins the inventory).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass

import numpy as np

from .backends import BACKENDS

DEFAULT_MAX_INPUT_ITEMS = 4096
DEFAULT_MAX_TEXT_CHARS = 32768


@dataclass(frozen=True)
class Limits:
    """Request-size caps (the CLI's --max-input-items / --max-text-chars)."""
    max_items: int = DEFAULT_MAX_INPUT_ITEMS
    max_chars: int = DEFAULT_MAX_TEXT_CHARS


@dataclass(frozen=True)
class EmbeddingsRequest:
    """A validated POST /v1/embeddings body."""
    texts: list[str]
    alias: str
    backend: str
    fmt: str          # "float" | "base64"
    dims: int | None  # dimensions slice, None = full vector


@dataclass(frozen=True)
class RerankRequest:
    """A validated POST /v1/rerank body."""
    query: str
    documents: list[str]
    alias: str
    backend: str
    top_n: int | None        # None = every document; larger values clamp
    return_documents: bool   # echo {"text": ...} per result


@dataclass(frozen=True)
class ApiProblem:
    """A request-level error in the OpenAI error shape (status, message, type).

    A VALUE, not an exception: nothing catches it (the contract returns
    `(status, payload)` everywhere), and the repo's taxonomy forbids a new
    exception class outside `xdna_npu/errors.py` (tests/test_errors.py)."""
    status: int
    message: str
    etype: str = "invalid_request_error"

    def response(self) -> tuple[int, dict]:
        return self.status, {"error": {"message": self.message,
                                       "type": self.etype, "code": self.status}}


def _model_and_backend(body: dict, default_alias: str,
                       default_backend: str) -> tuple[str, str] | ApiProblem:
    """The shared `model`/`backend` fields of every endpoint body."""
    alias = body.get("model") or default_alias
    backend = body.get("backend") or default_backend
    if backend not in BACKENDS:
        return ApiProblem(400, f"unknown backend '{backend}'")
    return alias, backend


def parse_request(body, limits: Limits, default_alias: str,
                  default_backend: str) -> EmbeddingsRequest | ApiProblem:
    """Validate a parsed JSON body -> EmbeddingsRequest, or an ApiProblem."""
    if not isinstance(body, dict):
        return ApiProblem(400, "request body must be a JSON object")
    inp = body.get("input")
    if inp is None:
        return ApiProblem(400, "missing required field: 'input'")
    if not isinstance(inp, (str, list)):
        return ApiProblem(400, "'input' must be a string or array of strings")
    texts = [inp] if isinstance(inp, str) else list(inp)
    if not texts:
        return ApiProblem(400, "'input' is empty")
    if len(texts) > limits.max_items:
        return ApiProblem(413, f"too many inputs: {len(texts)} > {limits.max_items}",
                          "request_too_large")
    for i, t in enumerate(texts):
        if not isinstance(t, str):
            return ApiProblem(400, f"input[{i}] is not a string")
        if len(t) > limits.max_chars:
            return ApiProblem(413,
                              f"input[{i}] too long: {len(t)} > {limits.max_chars} chars",
                              "request_too_large")
    mb = _model_and_backend(body, default_alias, default_backend)
    if isinstance(mb, ApiProblem):
        return mb
    alias, backend = mb
    fmt = body.get("encoding_format", "float")
    if fmt not in ("float", "base64"):
        return ApiProblem(400, "encoding_format must be 'float' or 'base64'")
    dims = body.get("dimensions")
    if not (isinstance(dims, int) and dims > 0):
        dims = None
    return EmbeddingsRequest(texts=texts, alias=alias, backend=backend,
                             fmt=fmt, dims=dims)


def parse_rerank_request(body, limits: Limits, default_alias: str,
                         default_backend: str) -> RerankRequest | ApiProblem:
    """Validate a parsed JSON body -> RerankRequest, or an ApiProblem.

    `documents` accepts plain strings or `{"text": string}` objects (the
    Cohere/Jina client shape); a document's full object is not echoed back,
    only its text."""
    if not isinstance(body, dict):
        return ApiProblem(400, "request body must be a JSON object")
    query = body.get("query")
    if query is None:
        return ApiProblem(400, "missing required field: 'query'")
    if not isinstance(query, str):
        return ApiProblem(400, "'query' must be a string")
    if not query:
        return ApiProblem(400, "'query' is empty")
    if len(query) > limits.max_chars:
        return ApiProblem(413,
                          f"'query' too long: {len(query)} > {limits.max_chars} chars",
                          "request_too_large")
    docs = body.get("documents")
    if docs is None:
        return ApiProblem(400, "missing required field: 'documents'")
    if not isinstance(docs, list):
        return ApiProblem(400, "'documents' must be an array of strings")
    if not docs:
        return ApiProblem(400, "'documents' is empty")
    if len(docs) > limits.max_items:
        return ApiProblem(413,
                          f"too many documents: {len(docs)} > {limits.max_items}",
                          "request_too_large")
    texts: list[str] = []
    for i, doc in enumerate(docs):
        if isinstance(doc, dict):
            text = doc.get("text")
            if not isinstance(text, str):
                return ApiProblem(400, f"documents[{i}] has no 'text' string")
        elif isinstance(doc, str):
            text = doc
        else:
            return ApiProblem(400, f"documents[{i}] is not a string")
        if len(text) > limits.max_chars:
            return ApiProblem(413,
                              f"documents[{i}] too long: {len(text)} > {limits.max_chars} chars",
                              "request_too_large")
        texts.append(text)
    mb = _model_and_backend(body, default_alias, default_backend)
    if isinstance(mb, ApiProblem):
        return mb
    alias, backend = mb
    top_n = body.get("top_n")
    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            return ApiProblem(400, "'top_n' must be a positive integer")
        top_n = min(top_n, len(texts))
    ret = body.get("return_documents", False)
    if not isinstance(ret, bool):
        return ApiProblem(400, "'return_documents' must be a boolean")
    return RerankRequest(query=query, documents=texts, alias=alias,
                         backend=backend, top_n=top_n, return_documents=ret)


def _approx_tokens(texts: list[str]) -> int:
    """The usage estimate both endpoints report (word-split x 1.3)."""
    return int(sum(len(t.split()) * 1.3 for t in texts))


def _shape(req: EmbeddingsRequest, outcome, spec, backend_name: str) -> dict:
    """The OpenAI response body for one successful embed."""
    vecs = outcome.vecs
    data = []
    for i, v in enumerate(vecs):
        vv = v[:req.dims] if req.dims is not None else v
        emb = (base64.b64encode(vv.astype("float32").tobytes()).decode()
               if req.fmt == "base64" else vv.tolist())
        data.append({"object": "embedding", "embedding": emb, "index": i})
    approx_tokens = _approx_tokens(req.texts)
    return {
        "object": "list", "data": data, "model": req.alias,
        "usage": {"prompt_tokens": approx_tokens,
                  "total_tokens": approx_tokens},
        "xdna_meta": {                        # extra, non-OpenAI; clients ignore
            "backend": backend_name,
            "batch_size": outcome.batch_size, "wall_ms": round(outcome.wall_ms, 2),
            "dim": int(spec.dim or vecs.shape[1]),
        },
    }


def _execute(pool, alias: str, backend: str, texts: list[str]):
    """Resolve the worker and submit one batch; `(worker, spec, outcome)` or an
    ApiProblem. Both endpoints run their inference through this one function so
    the two catch-alls of this module stay exactly two (they are the only
    `# blind:` sites in engine/embeddings.py, pinned by tests/test_errors.py)."""
    try:
        worker, spec = pool.get(alias, backend)
    # blind: model/backend load runs arbitrary HF/torch code; any
    # failure is a 503 whose body carries the reason verbatim
    except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
        return ApiProblem(
            503, f"cannot load model/backend '{alias}/{backend}': {e}",
            "service_unavailable")

    try:
        outcome = worker.submit(texts)
    # blind: inference runs arbitrary backend code; the 500 body
    # carries the reason verbatim (also the future transport from
    # the batch worker)
    except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
        return ApiProblem(500, f"inference failed: {e}",
                          "inference_error")
    return worker, spec, outcome


def handle_embeddings(body, pool, limits: Limits) -> tuple[int, dict]:
    """POST /v1/embeddings: validate → resolve the worker → submit → shape.

    Returns `(status, payload)`; every failure is an OpenAI error body. The HTTP
    adapter only serialises the result (`engine/server.py#make_handler`).
    """
    req = parse_request(body, limits, pool.default_alias, pool.default_backend)
    if isinstance(req, ApiProblem):
        return req.response()
    res = _execute(pool, req.alias, req.backend, req.texts)
    if isinstance(res, ApiProblem):
        return res.response()
    worker, spec, outcome = res
    backend_name = getattr(worker, "backend_name", None) or req.backend
    return 200, _shape(req, outcome, spec, backend_name)


def _cosine_scores(vecs, n_docs: int):
    """Query-vs-document cosine from one embedded batch `[query, *docs]`.

    Zero-norm vectors score 0.0 (a zero vector has no direction; the naive
    division would emit NaN, which is not valid JSON)."""
    q = np.asarray(vecs[0], dtype=np.float64)
    d = np.asarray(vecs[1:1 + n_docs], dtype=np.float64)
    denom = np.linalg.norm(d, axis=1) * float(np.linalg.norm(q))
    safe = np.where(denom > 0, denom, 1.0)
    return np.where(denom > 0, (d @ q) / safe, 0.0)


def handle_rerank(body, pool, limits: Limits) -> tuple[int, dict]:
    """POST /v1/rerank: validate → embed `[query, *documents]` in ONE
    submission → cosine scores → stable sort by score descending → `top_n`.

    Response: `{"object": "list", "model": alias, "results": [{"index",
    "relevance_score", "document"?: {"text"}}], "usage": {...}, "xdna_meta":
    {"backend", "batch_size", "wall_ms", "dim"}}`. Ties keep document order."""
    req = parse_rerank_request(body, limits, pool.default_alias,
                               pool.default_backend)
    if isinstance(req, ApiProblem):
        return req.response()
    res = _execute(pool, req.alias, req.backend, [req.query, *req.documents])
    if isinstance(res, ApiProblem):
        return res.response()
    worker, spec, outcome = res
    vecs = np.asarray(outcome.vecs)
    expected = 1 + len(req.documents)
    if vecs.ndim != 2 or vecs.shape[0] != expected:
        got = vecs.shape[0] if vecs.ndim == 2 else vecs.shape
        return ApiProblem(
            500, f"inference failed: expected {expected} vectors, got {got}",
            "inference_error").response()
    scores = _cosine_scores(vecs, len(req.documents))
    order = sorted(range(len(req.documents)),
                   key=lambda i: (-float(scores[i]), i))
    if req.top_n is not None:
        order = order[:req.top_n]
    results = []
    for i in order:
        item = {"index": i, "relevance_score": round(float(scores[i]), 6)}
        if req.return_documents:
            item["document"] = {"text": req.documents[i]}
        results.append(item)
    approx_tokens = _approx_tokens([req.query, *req.documents])
    backend_name = getattr(worker, "backend_name", None) or req.backend
    return 200, {
        "object": "list", "model": req.alias, "results": results,
        "usage": {"prompt_tokens": approx_tokens,
                  "total_tokens": approx_tokens},
        "xdna_meta": {
            "backend": backend_name, "batch_size": outcome.batch_size,
            "wall_ms": round(outcome.wall_ms, 2),
            "dim": int(spec.dim or vecs.shape[1]),
        },
    }
