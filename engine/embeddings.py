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
"""
from __future__ import annotations

import base64
from dataclasses import dataclass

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
    alias = body.get("model") or default_alias
    backend = body.get("backend") or default_backend
    if backend not in BACKENDS:
        return ApiProblem(400, f"unknown backend '{backend}'")
    fmt = body.get("encoding_format", "float")
    if fmt not in ("float", "base64"):
        return ApiProblem(400, "encoding_format must be 'float' or 'base64'")
    dims = body.get("dimensions")
    if not (isinstance(dims, int) and dims > 0):
        dims = None
    return EmbeddingsRequest(texts=texts, alias=alias, backend=backend,
                             fmt=fmt, dims=dims)


def _shape(req: EmbeddingsRequest, outcome, spec, backend_name: str) -> dict:
    """The OpenAI response body for one successful embed."""
    vecs = outcome.vecs
    data = []
    for i, v in enumerate(vecs):
        vv = v[:req.dims] if req.dims is not None else v
        emb = (base64.b64encode(vv.astype("float32").tobytes()).decode()
               if req.fmt == "base64" else vv.tolist())
        data.append({"object": "embedding", "embedding": emb, "index": i})
    approx_tokens = int(sum(len(t.split()) * 1.3 for t in req.texts))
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


def handle_embeddings(body, pool, limits: Limits) -> tuple[int, dict]:
    """POST /v1/embeddings: validate → resolve the worker → submit → shape.

    Returns `(status, payload)`; every failure is an OpenAI error body. The HTTP
    adapter only serialises the result (`engine/server.py#make_handler`).
    """
    req = parse_request(body, limits, pool.default_alias, pool.default_backend)
    if isinstance(req, ApiProblem):
        return req.response()

    try:
        worker, spec = pool.get(req.alias, req.backend)
    # blind: model/backend load runs arbitrary HF/torch code; any
    # failure is a 503 whose body carries the reason verbatim
    except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
        return ApiProblem(
            503, f"cannot load model/backend '{req.alias}/{req.backend}': {e}",
            "service_unavailable").response()

    try:
        outcome = worker.submit(req.texts)
    # blind: inference runs arbitrary backend code; the 500 body
    # carries the reason verbatim (also the future transport from
    # the batch worker)
    except Exception as e:  # noqa: BLE001 -- the `# blind:` block above states WHY the catch is broad; tests/test_blind_handlers.py pins that this handler RECORDS the reason rather than silencing it
        return ApiProblem(500, f"inference failed: {e}",
                          "inference_error").response()

    backend_name = getattr(worker, "backend_name", None) or req.backend
    return 200, _shape(req, outcome, spec, backend_name)
