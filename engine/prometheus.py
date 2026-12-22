"""Prometheus text exposition format for the `xdna-embed server` metrics (#178).

`GET /metrics` keeps its JSON document (existing clients) and also answers
Prometheus text when asked (`?format=prometheus` or `Accept: text/plain`).
The text is rendered from the SAME `Metrics.snapshot()` dict the JSON body
uses, so the two formats cannot disagree about a number -- this module is a
formatter, not a second metrics store.

Exposed series (all unprefixed by any namespace beyond `xdna_embed_`):
  xdna_embed_requests_total   counter  requests observed (embeddings + rerank)
  xdna_embed_texts_total      counter  texts embedded
  xdna_embed_errors_total     counter  failed requests
  xdna_embed_batches_total    counter  successful embed batches
  xdna_embed_avg_batch_size   gauge    average texts per successful batch
  xdna_embed_avg_inference_ms gauge    average inference ms per successful batch
  xdna_embed_loaded_workers   gauge    (model, backend) workers currently loaded
"""
from __future__ import annotations


def _metric(name: str, kind: str, help_text: str, value) -> str:
    return (f"# HELP {name} {help_text}\n"
            f"# TYPE {name} {kind}\n"
            f"{name} {value}\n")


def prometheus_text(snapshot: dict, loaded_workers: int) -> str:
    """Render the snapshot + running worker count as Prometheus exposition text
    (version 0.0.4). Every series is labelled with its HELP and TYPE and ends
    with a newline."""
    s = snapshot
    return "".join([
        _metric("xdna_embed_requests_total", "counter",
                "Total /v1/embeddings and /v1/rerank requests observed.",
                int(s.get("requests", 0))),
        _metric("xdna_embed_texts_total", "counter",
                "Total texts embedded.",
                int(s.get("texts", 0))),
        _metric("xdna_embed_errors_total", "counter",
                "Failed requests.",
                int(s.get("errors", 0))),
        _metric("xdna_embed_batches_total", "counter",
                "Successful embed batches.",
                int(s.get("batches", 0))),
        _metric("xdna_embed_avg_batch_size", "gauge",
                "Average texts per successful batch.",
                float(s.get("avg_texts_per_batch", 0.0))),
        _metric("xdna_embed_avg_inference_ms", "gauge",
                "Average inference ms per successful batch.",
                float(s.get("avg_inference_ms", 0.0))),
        _metric("xdna_embed_loaded_workers", "gauge",
                "Loaded (model, backend) workers.",
                int(loaded_workers)),
    ])
