"""#167: the OpenAI embeddings contract is a module, not the HTTP handler.

Device-free: a fake pool drives `handle_embeddings` directly (no socket, no
port) -- the contract used to be reachable only through `http_server`, and the
coalesced batch size rode a private attribute stashed on a `Future`.
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

from engine import server
from engine.embeddings import (ApiProblem, EmbeddingsRequest, Limits,
                               RerankRequest, handle_embeddings, handle_rerank,
                               parse_request, parse_rerank_request)
from engine.server import BatchOutcome

ROOT = Path(__file__).parent.parent


class FakeWorker:
    backend_name = "fake"

    def __init__(self, fail: bool = False, batch_size: int = 3):
        self.calls = []
        self.fail = fail
        self.batch_size = batch_size

    def submit(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("kernel exploded")
        return BatchOutcome(vecs=np.ones((len(texts), 384), np.float32),
                            wall_ms=1.25, batch_size=self.batch_size)


class FakePool:
    default_alias = "minilm"
    default_backend = "cpu"

    def __init__(self, worker=None, dim: int = 384, load_error=None):
        self.worker = worker or FakeWorker()
        self.dim = dim
        self.load_error = load_error
        self.gets = []

    def get(self, alias, backend):
        self.gets.append((alias, backend))
        if self.load_error:
            raise self.load_error

        class _Spec:
            dim = self.dim
        return self.worker, _Spec()


LIM = Limits(max_items=4, max_chars=16)


def test_handle_embeddings_200_shape():
    pool = FakePool()
    status, out = handle_embeddings(
        {"input": ["hello", "world"], "model": "minilm"}, pool, LIM)
    assert status == 200
    assert out["object"] == "list" and out["model"] == "minilm"
    assert [d["index"] for d in out["data"]] == [0, 1]
    assert out["usage"]["prompt_tokens"] == out["usage"]["total_tokens"] > 0
    assert out["xdna_meta"] == {"backend": "fake", "batch_size": 3,
                                "wall_ms": 1.25, "dim": 384}
    assert pool.gets == [("minilm", "cpu")], "defaults come from the pool"
    assert pool.worker.calls == [["hello", "world"]]


def test_handle_embeddings_base64_and_dimensions_slice():
    pool = FakePool()
    status, out = handle_embeddings(
        {"input": ["one"], "encoding_format": "base64", "dimensions": 8},
        pool, LIM)
    assert status == 200
    raw = base64.b64decode(out["data"][0]["embedding"])
    assert len(raw) == 8 * 4          # float32, truncated to `dimensions`


@pytest.mark.parametrize("body,expected", [
    ("nope", 400),                                  # non-dict body
    ({"model": "minilm"}, 400),                     # missing input
    ({"input": []}, 400),                           # empty input
    ({"input": [1, 2]}, 400),                       # non-string item
    ({"input": "x" * 17}, 413),                     # over the char cap
    ({"input": ["a"] * 5}, 413),                    # over the item cap
    ({"input": ["x"], "encoding_format": "msgpack"}, 400),
    ({"input": ["x"], "backend": "mps"}, 400),      # unknown backend
])
def test_parse_request_rejects_with_the_openai_error(body, expected):
    p = parse_request(body, LIM, "minilm", "cpu")
    assert isinstance(p, ApiProblem), p
    assert p.status == expected
    status, payload = p.response()
    assert status == expected
    assert payload["error"]["code"] == expected
    assert payload["error"]["message"]


def test_parse_request_accepts_and_defaults():
    req = parse_request({"input": "solo"}, LIM, "minilm", "cpu")
    assert isinstance(req, EmbeddingsRequest)
    assert req.texts == ["solo"] and req.alias == "minilm"
    assert req.backend == "cpu" and req.fmt == "float" and req.dims is None


def test_handle_embeddings_problem_returns_without_touching_the_pool():
    pool = FakePool()
    status, payload = handle_embeddings({"input": []}, pool, LIM)
    assert status == 400 and payload["error"]["code"] == 400
    assert pool.gets == [], "a rejected request must not load a backend"


def test_handle_embeddings_503_and_500_carry_the_reason():
    pool = FakePool(load_error=RuntimeError("no kernels"))
    status, payload = handle_embeddings({"input": ["x"]}, pool, LIM)
    assert status == 503 and "no kernels" in payload["error"]["message"]
    assert payload["error"]["type"] == "service_unavailable"

    pool = FakePool(worker=FakeWorker(fail=True))
    status, payload = handle_embeddings({"input": ["x"]}, pool, LIM)
    assert status == 500 and "kernel exploded" in payload["error"]["message"]
    assert payload["error"]["type"] == "inference_error"


class _Eng:
    name = "fake"

    def embed(self, texts):
        return np.ones((len(texts), 8), np.float32)


def test_batchworker_returns_an_explicit_outcome_not_a_future_attribute():
    m = server.Metrics()
    w = server.BatchWorker(_Eng(), m, max_batch=8, window_ms=1.0, name="t")
    try:
        out = w.submit(["a", "b"])
    finally:
        w.stop()
    assert isinstance(out, BatchOutcome)
    assert out.vecs.shape == (2, 8)
    assert out.batch_size == 2
    assert out.wall_ms >= 0
    assert w.backend_name == "fake"
    assert not hasattr(out, "_xdna_batch_size")


def test_pool_resolves_the_spec_once_per_key(monkeypatch):
    """EnginePool.get resolves `alias` ONCE per (alias, backend) and reports its
    live pairs through `running()` (the handler used to read `pool._workers`)."""
    calls = []

    def rec_resolve(alias):
        calls.append(alias)

        class _Spec:
            dim = 4
        return _Spec()

    class Eng:
        name = "fake"

        def warmup(self):
            pass

        def embed(self, texts):
            return np.ones((len(texts), 4), np.float32)

    monkeypatch.setattr(server, "resolve", rec_resolve)
    monkeypatch.setattr(server, "make_backend",
                        lambda backend, spec, use_compile=False: Eng())
    pool = server.EnginePool("minilm", "cpu", 8, 0.0)
    try:
        w1, s1 = pool.get("minilm", "cpu")
        w2, s2 = pool.get("minilm", "cpu")
        w3, _ = pool.get("minilm", "cpu")
        assert pool.running() == [("minilm", "cpu")]
    finally:
        pool.stop_all()
    assert w1 is w2 is w3 and s1 is s2
    assert calls == ["minilm"], f"resolve() called {len(calls)} times for one key"


def test_the_contract_lives_in_one_module_and_the_handler_is_an_adapter():
    """The validation strings live ONLY in engine/embeddings.py; do_POST calls
    handle_embeddings; and the server no longer stashes state on a Future or
    reads the pool's private `_workers` (NEGATIVE CONTROL: move a validation
    message back into server.py, or re-add `fut._xdna_batch_size`, and this
    goes RED)."""
    srv = (ROOT / "engine/server.py").read_text(encoding="utf-8")
    emb = (ROOT / "engine/embeddings.py").read_text(encoding="utf-8")
    for token in ("'input' is empty", "too many inputs",
                  "encoding_format must be", "missing required field"):
        assert token in emb, f"{token!r} is not in engine/embeddings.py"
        assert token not in srv, f"{token!r} is restated in engine/server.py"
    assert "handle_embeddings(body, pool, limits)" in srv
    assert "handle_rerank(body, pool, limits)" in srv
    for token in ("'query' is empty", "'documents' is empty",
                  "'top_n' must be a positive integer"):
        assert token in emb, f"{token!r} is not in engine/embeddings.py"
        assert token not in srv, f"{token!r} is restated in engine/server.py"
    assert "_xdna_batch_size" not in srv
    assert "pool._workers" not in srv
    assert "attr-defined" not in srv


# ─── POST /v1/rerank (#176) ─────────────────────────────────────────────────

class RerankWorker:
    """Returns caller-supplied vectors for one `[query, *docs]` submission."""
    backend_name = "fake"

    def __init__(self, vecs, fail: bool = False):
        self.vecs = np.asarray(vecs, np.float32)
        self.fail = fail
        self.calls = []

    def submit(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("kernel exploded")
        return BatchOutcome(vecs=self.vecs[:len(texts)], wall_ms=2.5,
                            batch_size=len(texts))


def _rerank_pool(vecs, **kw):
    w = RerankWorker(vecs, **kw)
    return FakePool(worker=w, dim=3), w


def test_handle_rerank_scores_sort_and_one_submission():
    vecs = [[1, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    pool, w = _rerank_pool(vecs)
    status, out = handle_rerank(
        {"query": "q", "documents": ["same", "orthogonal", "diagonal"],
         "model": "minilm"}, pool, LIM)
    assert status == 200
    assert out["object"] == "list" and out["model"] == "minilm"
    assert [r["index"] for r in out["results"]] == [0, 2, 1]
    scores = [r["relevance_score"] for r in out["results"]]
    assert scores[0] == 1.0 and scores[2] == 0.0
    assert abs(scores[1] - 0.707107) < 1e-6
    assert all("document" not in r for r in out["results"]), "opt-in echo"
    assert out["usage"]["prompt_tokens"] == out["usage"]["total_tokens"] > 0
    assert out["xdna_meta"]["scoring"] == "bi-encoder"
    out["xdna_meta"].pop("scoring")
    assert out["xdna_meta"] == {"backend": "fake", "batch_size": 4,
                                "wall_ms": 2.5, "dim": 3}
    assert w.calls == [["q", "same", "orthogonal", "diagonal"]], "ONE batch"
    assert pool.gets == [("minilm", "cpu")]


def test_handle_rerank_top_n_clamps_and_echoes_documents():
    vecs = [[1, 0, 0], [1, 0, 0], [0, 1, 0]]
    pool, _ = _rerank_pool(vecs)
    status, out = handle_rerank(
        {"query": "q", "documents": [{"text": "a", "id": 9}, "b"],
         "top_n": 1, "return_documents": True}, pool, LIM)
    assert status == 200 and len(out["results"]) == 1
    assert out["results"][0] == {"index": 0, "relevance_score": 1.0,
                                 "document": {"text": "a"}}
    status, out = handle_rerank(
        {"query": "q", "documents": ["a", "b"], "top_n": 99}, pool, LIM)
    assert status == 200 and len(out["results"]) == 2, "top_n clamps to len(documents)"


def test_handle_rerank_ties_keep_document_order_and_zero_norm_is_zero():
    pool, _ = _rerank_pool([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
    status, out = handle_rerank(
        {"query": "q", "documents": ["a", "b"]}, pool, LIM)
    assert status == 200
    assert [r["index"] for r in out["results"]] == [0, 1]
    pool, _ = _rerank_pool([[0, 0, 0], [1, 0, 0]])
    status, out = handle_rerank(
        {"query": "q", "documents": ["a"]}, pool, LIM)
    assert status == 200
    assert out["results"][0]["relevance_score"] == 0.0, "zero norm must not be NaN"


@pytest.mark.parametrize("body,expected", [
    ("nope", 400),                                          # non-dict body
    ({}, 400),                                              # missing query
    ({"query": 1, "documents": ["a"]}, 400),                # query not a string
    ({"query": "", "documents": ["a"]}, 400),               # empty query
    ({"query": "x" * 17, "documents": ["a"]}, 413),         # query over char cap
    ({"query": "q"}, 400),                                  # missing documents
    ({"query": "q", "documents": "a"}, 400),                # documents not a list
    ({"query": "q", "documents": []}, 400),                 # empty documents
    ({"query": "q", "documents": ["a"] * 5}, 413),          # over item cap
    ({"query": "q", "documents": [3]}, 400),                # non-string item
    ({"query": "q", "documents": [{"x": 1}]}, 400),         # dict without text
    ({"query": "q", "documents": ["x" * 17]}, 413),         # doc over char cap
    ({"query": "q", "documents": ["a"], "top_n": 0}, 400),
    ({"query": "q", "documents": ["a"], "top_n": True}, 400),   # bool is not int
    ({"query": "q", "documents": ["a"], "top_n": "2"}, 400),
    ({"query": "q", "documents": ["a"], "return_documents": "yes"}, 400),
    ({"query": "q", "documents": ["a"], "backend": "mps"}, 400),
])
def test_parse_rerank_request_rejects_with_the_openai_error(body, expected):
    p = parse_rerank_request(body, LIM, "minilm", "cpu")
    assert isinstance(p, ApiProblem), p
    assert p.status == expected
    status, payload = p.response()
    assert status == expected and payload["error"]["code"] == expected
    assert payload["error"]["message"]


def test_parse_rerank_request_accepts_and_defaults():
    req = parse_rerank_request(
        {"query": "q", "documents": ["a", {"text": "b"}]}, LIM, "minilm", "cpu")
    assert isinstance(req, RerankRequest)
    assert req.documents == ["a", "b"] and req.alias == "minilm"
    assert req.backend == "cpu" and req.top_n is None
    assert req.return_documents is False
    clamped = parse_rerank_request(
        {"query": "q", "documents": ["a", "b"], "top_n": 99}, LIM, "minilm", "cpu")
    assert clamped.top_n == 2, "top_n larger than len(documents) clamps"


def test_handle_rerank_problem_returns_without_touching_the_pool():
    pool = FakePool()
    status, payload = handle_rerank({"query": "q", "documents": []}, pool, LIM)
    assert status == 400 and payload["error"]["code"] == 400
    assert pool.gets == [], "a rejected request must not load a backend"


def test_handle_rerank_503_500_and_vector_count_mismatch():
    pool = FakePool(load_error=RuntimeError("no kernels"))
    status, payload = handle_rerank({"query": "q", "documents": ["a"]}, pool, LIM)
    assert status == 503 and "no kernels" in payload["error"]["message"]
    assert payload["error"]["type"] == "service_unavailable"

    pool, _ = _rerank_pool([[1, 0, 0]], fail=True)
    status, payload = handle_rerank({"query": "q", "documents": ["a"]}, pool, LIM)
    assert status == 500 and "kernel exploded" in payload["error"]["message"]
    assert payload["error"]["type"] == "inference_error"

    pool, _ = _rerank_pool([[1, 0, 0], [1, 0, 0]])
    status, payload = handle_rerank(
        {"query": "q", "documents": ["a", "b"]}, pool, LIM)
    assert status == 500 and "expected 3 vectors" in payload["error"]["message"]


def test_handle_embeddings_rejects_a_non_string_non_list_input():
    pool = FakePool()
    status, payload = handle_embeddings({"input": 42}, pool, LIM)
    assert status == 400 and "string or array" in payload["error"]["message"]
    assert pool.gets == []
