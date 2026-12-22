"""#178: the official `openai` python client round-trips our server (no network).

A real `openai.OpenAI(base_url=...)` call against a real HTTP server with the
fake backend — the client's request encoding, response validation and type
construction are exercised, nothing is stubbed on the client side.
`openai` is installed in the test job's pip step; a bare checkout without it
skips this file rather than failing.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

from engine import server

openai = pytest.importorskip("openai")


class _Eng:
    name = "fake"

    def warmup(self):
        self.embed(["warmup"])

    def embed(self, texts):
        return np.ones((len(texts), 384), np.float32) / np.sqrt(384)


@pytest.fixture
def openai_client(monkeypatch):
    monkeypatch.setattr(server, "make_backend", lambda *a, **k: _Eng())
    monkeypatch.setattr(server, "npu_available", lambda: False)
    monkeypatch.setattr(server, "gpu_available", lambda: False)
    pool = server.EnginePool("minilm", "cpu", max_batch=8, window_ms=0.0)
    httpd = server.ThreadingHTTPServer(
        ("127.0.0.1", 0), server.make_handler(pool, 4096, 32768))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    client = openai.OpenAI(
        base_url=f"http://127.0.0.1:{httpd.server_address[1]}/v1",
        api_key="xdna-test", max_retries=0, timeout=10)
    yield client
    client.close()
    httpd.shutdown()
    httpd.server_close()
    pool.stop_all()


def test_openai_client_embeddings_create_roundtrip(openai_client):
    r = openai_client.embeddings.create(model="minilm", input=["hello", "world"])
    assert r.model == "minilm"
    assert [d.index for d in r.data] == [0, 1]
    assert len(r.data[0].embedding) == 384
    assert r.usage.total_tokens > 0


def test_openai_client_single_string_and_dimensions(openai_client):
    r = openai_client.embeddings.create(model="minilm", input="solo", dimensions=8)
    assert len(r.data) == 1 and len(r.data[0].embedding) == 8
