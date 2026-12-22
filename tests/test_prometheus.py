"""#178: Prometheus text exposition format on GET /metrics.

The parser below is a strict exposition-0.0.4 shape check (HELP/TYPE before a
sample, valid metric names, numeric values, no duplicate samples); it proves
the body scrape-parses without depending on prometheus_client.
"""
from __future__ import annotations

import json
import re
import threading
from http.client import HTTPConnection

import numpy as np
import pytest

from engine import server
from engine.prometheus import prometheus_text

NAME = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
VALUE = re.compile(r"^-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$")


def parse_exposition(text: str) -> dict[str, tuple[str, float]]:
    """Strict scrape parse -> {metric_name: (type, value)}."""
    assert text.endswith("\n"), "exposition must end with a newline"
    helps, types, samples = set(), {}, {}
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("# HELP "):
            _, _, rest = line.partition("# HELP ")
            name, _, help_text = rest.partition(" ")
            assert NAME.match(name), line
            assert help_text, "empty HELP text"
            helps.add(name)
        elif line.startswith("# TYPE "):
            _, _, rest = line.partition("# TYPE ")
            name, _, kind = rest.partition(" ")
            assert NAME.match(name) and kind in ("counter", "gauge", "histogram", "summary"), line
            assert name not in types, f"duplicate TYPE for {name}"
            types[name] = kind
        elif line.startswith("#"):
            raise AssertionError(f"unexpected comment line: {line!r}")
        else:
            name, _, value = line.partition(" ")
            assert "{" not in name, "no labels expected in these series"
            assert NAME.match(name), line
            assert VALUE.match(value), f"bad sample value in {line!r}"
            assert name not in samples, f"duplicate sample {name}"
            samples[name] = float(value)
    for name, _kind in samples.items():
        assert name in types, f"sample {name} has no TYPE"
        assert name in helps, f"sample {name} has no HELP"
    assert set(types) == set(samples), "every declared metric must have one sample"
    return {n: (types[n], v) for n, v in samples.items()}


def test_prometheus_text_carries_every_series_with_its_type():
    snap = {"requests": 3, "texts": 9, "errors": 1, "batches": 2,
            "avg_texts_per_batch": 4.5, "avg_inference_ms": 12.25,
            "total_inference_ms": 24.5}
    parsed = parse_exposition(prometheus_text(snap, loaded_workers=2))
    assert parsed["xdna_embed_requests_total"] == ("counter", 3.0)
    assert parsed["xdna_embed_texts_total"] == ("counter", 9.0)
    assert parsed["xdna_embed_errors_total"] == ("counter", 1.0)
    assert parsed["xdna_embed_batches_total"] == ("counter", 2.0)
    assert parsed["xdna_embed_avg_batch_size"] == ("gauge", 4.5)
    assert parsed["xdna_embed_avg_inference_ms"] == ("gauge", 12.25)
    assert parsed["xdna_embed_loaded_workers"] == ("gauge", 2.0)


def test_prometheus_text_and_json_report_the_same_numbers():
    snap = {"requests": 7, "texts": 11, "errors": 2, "batches": 5,
            "avg_texts_per_batch": 2.2, "avg_inference_ms": 3.5,
            "total_inference_ms": 17.5}
    text = prometheus_text(snap, loaded_workers=1)
    parsed = parse_exposition(text)
    assert parsed["xdna_embed_requests_total"][1] == snap["requests"]
    assert parsed["xdna_embed_texts_total"][1] == snap["texts"]
    assert parsed["xdna_embed_errors_total"][1] == snap["errors"]
    assert parsed["xdna_embed_batches_total"][1] == snap["batches"]
    assert parsed["xdna_embed_avg_batch_size"][1] == snap["avg_texts_per_batch"]
    assert parsed["xdna_embed_avg_inference_ms"][1] == snap["avg_inference_ms"]


class _Eng:
    name = "fake"

    def embed(self, texts):
        return np.zeros((len(texts), 4), np.float32)


@pytest.fixture
def srv(monkeypatch):
    monkeypatch.setattr(server, "make_backend",
                        lambda b, spec, **kw: _Eng())
    pool = server.EnginePool("minilm", "cpu", max_batch=4, window_ms=0.0)
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0),
                                       server.make_handler(pool, 64, 256))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
    yield conn, pool
    conn.close()
    httpd.shutdown()
    httpd.server_close()
    pool.stop_all()


def _get(conn, path, headers=None):
    conn.request("GET", path, headers=headers or {})
    r = conn.getresponse()
    return r.status, dict(r.getheaders()), r.read().decode()


def test_metrics_negotiates_prometheus_by_query_and_by_accept(srv):
    conn, pool = srv
    status, heads, body = _get(conn, "/metrics?format=prometheus")
    assert status == 200
    assert heads["Content-Type"].startswith("text/plain; version=0.0.4")
    parsed = parse_exposition(body)
    assert parsed["xdna_embed_requests_total"][1] == 0.0
    status, heads, body = _get(conn, "/metrics", {"Accept": "text/plain"})
    assert status == 200 and heads["Content-Type"].startswith("text/plain")
    parse_exposition(body)


def test_metrics_json_is_unchanged_and_both_formats_agree(srv):
    conn, pool = srv
    pool.metrics.observe(3, 9.0, ok=True)
    pool.metrics.observe(1, 2.0, ok=False)
    status, heads, body = _get(conn, "/metrics")
    assert status == 200 and heads["Content-Type"].startswith("application/json")
    snap = json.loads(body)
    _s, _h, text = _get(conn, "/metrics?format=prometheus")
    parsed = parse_exposition(text)
    assert parsed["xdna_embed_requests_total"][1] == snap["requests"] == 2
    assert parsed["xdna_embed_texts_total"][1] == snap["texts"] == 4
    assert parsed["xdna_embed_errors_total"][1] == snap["errors"] == 1
    assert parsed["xdna_embed_batches_total"][1] == snap["batches"] == 1
    assert parsed["xdna_embed_loaded_workers"][1] == len(snap["backends"])
