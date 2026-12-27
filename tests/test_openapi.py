"""#209: OpenAPI 3.1 schema + real HTTP response validation (device-free)."""
from __future__ import annotations

import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import jsonschema
import numpy as np
import pytest
import yaml

from engine import server

ROOT = Path(__file__).resolve().parents[1]
OPENAPI = ROOT / "docs" / "openapi.yaml"


def _doc() -> dict:
    return yaml.safe_load(OPENAPI.read_text(encoding="utf-8"))


def _validator(doc: dict, component: str):
    wrapper = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$ref": f"#/components/schemas/{component}",
        "components": doc["components"],
    }
    return jsonschema.Draft202012Validator(wrapper)


def _validate(doc: dict, component: str, instance) -> None:
    errors = sorted(_validator(doc, component).iter_errors(instance),
                    key=lambda e: list(e.path))
    assert not errors, (component, instance, [e.message for e in errors])


class _Eng:
    name = "fake"

    def warmup(self):
        self.embed(["warmup"])

    def embed(self, texts):
        return np.ones((len(texts), 384), np.float32) / np.sqrt(384)


class _BoomPool:
    default_alias = "minilm"
    default_backend = "cpu"

    def get(self, alias, backend):
        raise RuntimeError("no kernels for model")


def _serve(pool):
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0),
                                       server.make_handler(pool, 64, 256))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10), httpd


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setattr(server, "make_backend", lambda *a, **k: _Eng())
    monkeypatch.setattr(server, "npu_available", lambda: False)
    monkeypatch.setattr(server, "gpu_available", lambda: False)
    pool = server.EnginePool("minilm", "cpu", max_batch=8, window_ms=0.0,
                             log=server.ServerLog(level="error"))
    conn, httpd = _serve(pool)
    yield conn, pool
    conn.close()
    httpd.shutdown()
    httpd.server_close()
    pool.stop_all()


def _get(conn, path):
    conn.request("GET", path)
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def _post(conn, path, body):
    conn.request("POST", path, json.dumps(body),
                 {"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def test_openapi_document_is_3_1_with_the_required_operations_and_refs():
    doc = _doc()
    assert doc["openapi"] == "3.1.0"
    assert doc["info"]["title"] == "xdna-embed API"
    for path in ("/v1/embeddings", "/v1/rerank", "/v1/models",
                 "/health", "/readyz", "/metrics"):
        assert path in doc["paths"], f"missing path {path}"
    for path, method, code in (
            ("/v1/embeddings", "post", "200"),
            ("/v1/rerank", "post", "200"),
            ("/v1/models", "get", "200"),
            ("/health", "get", "200"),
            ("/readyz", "get", "200")):
        op = doc["paths"][path][method]
        assert op["operationId"]
        assert code in op["responses"]
        assert "description" in op["responses"][code]
    expected_refs = {
        ("/v1/embeddings", "post", "200"): "EmbeddingResponse",
        ("/v1/embeddings", "post", "400"): "ErrorResponse",
        ("/v1/rerank", "post", "200"): "RerankResponse",
        ("/v1/rerank", "post", "503"): "ErrorResponse",
        ("/v1/models", "get", "200"): "ModelList",
        ("/health", "get", "200"): "HealthResponse",
        ("/health", "get", "503"): "DegradedResponse",
        ("/readyz", "get", "200"): "ReadyResponse",
        ("/readyz", "get", "503"): "DegradedResponse",
    }
    for (path, method, code), component in expected_refs.items():
        schema = doc["paths"][path][method]["responses"][code]["content"]
        schema = schema["application/json"]["schema"]
        assert schema.get("$ref") == f"#/components/schemas/{component}", (
            path, method, code, schema)
    schemas = doc["components"]["schemas"]
    for name, schema in schemas.items():
        jsonschema.Draft202012Validator.check_schema(schema)
        assert name

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "$ref":
                    assert v.startswith("#/components/schemas/"), v
                    assert v.rsplit("/", 1)[1] in schemas, v
                else:
                    walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(doc["paths"])
    walk(schemas)


def test_openapi_components_validate_real_server_responses(live):
    doc = _doc()
    conn, _pool = live
    status, body = _post(conn, "/v1/embeddings", {"model": "minilm", "input": "hello"})
    assert status == 200
    _validate(doc, "EmbeddingResponse", body)
    status, body = _post(conn, "/v1/embeddings", {"model": "minilm", "input": ["a", "b"]})
    assert status == 200
    _validate(doc, "EmbeddingResponse", body)
    status, body = _post(conn, "/v1/embeddings",
                         {"model": "minilm", "input": "hello",
                          "encoding_format": "base64", "dimensions": 4})
    assert status == 200
    _validate(doc, "EmbeddingResponse", body)

    status, body = _post(conn, "/v1/rerank",
                         {"model": "minilm", "query": "hello",
                          "documents": ["hello", "world"], "return_documents": True})
    assert status == 200
    _validate(doc, "RerankResponse", body)

    status, body = _get(conn, "/v1/models")
    assert status == 200
    _validate(doc, "ModelList", body)

    status, body = _get(conn, "/health")
    assert status == 200
    _validate(doc, "HealthResponse", body)
    status, body = _get(conn, "/health?deep=1")
    assert status == 200
    _validate(doc, "HealthResponse", body)
    status, body = _get(conn, "/readyz")
    assert status == 200
    _validate(doc, "ReadyResponse", body)

    status, body = _post(conn, "/v1/embeddings", {"model": "minilm"})
    assert status == 400
    _validate(doc, "ErrorResponse", body)
    status, body = _post(conn, "/v1/embeddings", {"input": "x" * 300})
    assert status == 413
    _validate(doc, "ErrorResponse", body)


def test_openapi_degraded_shapes_validate_against_real_503s():
    doc = _doc()
    conn, httpd = _serve(_BoomPool())
    try:
        status, body = _get(conn, "/readyz")
        assert status == 503
        assert body["status"] == "unready" and "no kernels" in body["error"]
        _validate(doc, "DegradedResponse", body)
        status, body = _get(conn, "/health?deep=1")
        assert status == 503
        assert body["status"] == "degraded" and "no kernels" in body["error"]
        _validate(doc, "DegradedResponse", body)
    finally:
        conn.close()
        httpd.shutdown()
        httpd.server_close()


def test_openapi_docs_links_exist():
    dep = (ROOT / "docs" / "deployment.md").read_text(encoding="utf-8")
    assert "openapi.yaml" in dep
    assert "OpenAPI 3.1" in dep
    engine_doc = (ROOT / "engine" / "README.md").read_text(encoding="utf-8")
    assert "docs/openapi.yaml" in engine_doc
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/openapi.yaml" in readme
