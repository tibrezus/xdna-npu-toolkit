# API reference

The HTTP contract is versioned in [openapi.yaml](openapi.yaml) (OpenAPI 3.1)
and validated against real server responses by `tests/test_openapi.py`.
Start the server with `xdna serve` (or `xdna-embed server`); it binds
`127.0.0.1:8080` by default.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/embeddings` | OpenAI-compatible embeddings (`model`, `input`, optional `encoding_format`, `dimensions`) |
| `POST` | `/v1/rerank` | Rerank (`query`, `documents`, optional `top_n`, `return_documents`). A registered cross-encoder (`qwen3-reranker`, #223) scores true relevance; embedder models fall back to bi-encoder cosine. `xdna_meta.scoring` says which ran |
| `GET` | `/v1/models` | Registered models with `npu`/`gpu`/`compiled` capability flags |
| `GET` | `/health` | Liveness: `{"status":"ok"}` |
| `GET` | `/health?deep=1` | Deep readiness probe (loads/warms default model, runs a probe embed) |
| `GET` | `/readyz` | Readiness: `{"status":"ready","model":...}`, or `503` with `error` |
| `GET` | `/metrics` | JSON metrics; `?format=prometheus` or `Accept: text/plain` returns Prometheus text 0.0.4 |

## Example

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"minilm","input":["a dog runs","a puppy sprints"]}'
```

Successful embedding responses include an extra `xdna_meta` object
(`backend`, `batch_size`, `wall_ms`, `dim`); OpenAI clients ignore unknown
fields. Errors use the OpenAI shape:
`{"error":{"message":"...","type":"...","code":400}}` with 400/413/500/503
statuses documented in the schema.

## Client compatibility

The official `openai` Python client works with `base_url=http://127.0.0.1:8080/v1`
(pinned by `tests/test_openai_client.py`). LangChain and llama-index use the
same OpenAI-compatible embeddings classes; rerank is Cohere/Jina-shaped
(`query` + `documents` → `results[].index/relevance_score`).

## Deployment and auth

Authentication is expected at a TLS-terminating reverse proxy (Caddy/nginx
examples in [deployment.md](deployment.md)); keep the server on localhost.
Systemd units, compose profiles and Prometheus/Grafana examples are in
[deployment.md](deployment.md) and `deploy/monitoring/`.
