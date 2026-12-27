# Deploying `xdna-embed server`

`xdna-embed server` is the hardened OpenAI-compatible embedding server in
`engine/server.py`. This page covers production presets: systemd units, compose
profiles, health/readiness, structured logging, OpenAPI, reverse-proxy TLS/auth
and monitoring.

## Health and readiness

| Endpoint | Meaning | Use |
|---|---|---|
| `GET /health` | **Liveness**: process answers `{"status":"ok"}`. No model load or device work. | process supervision / restart liveness |
| `GET /health?deep=1` (or `deep=true`) | **Deep readiness**: loads/warms the default model and runs a probe embed; `200` with `deep:true`, or `503` with the reason. | load-balancer readiness / post-deploy check |
| `GET /readyz` | **Readiness**: the same deep probe, with `{"status":"ready","model":...}` on 200 and `{"status":"unready","error":...}` on 503. | Kubernetes readinessProbe / systemd ExecStartPost |
| `GET /metrics` | JSON metrics; `?format=prometheus` or `Accept: text/plain` gives Prometheus exposition 0.0.4. | monitoring scrape |

The server still binds `127.0.0.1` by default; use `--host 0.0.0.0` only inside
a container/network namespace or behind a reverse proxy.

## Logging

`--log-level` selects `debug|info|warning|error` (default `info`).
`--log-format` selects `text` (default) or `json` (one JSON object per line,
with `ts`, `level`, `event`, plus event-specific fields such as `model`,
`backend`, `path`, `client`, `texts`/`ms`). Access logs, pool loads, worker
batches and failures all go through the same structured logger; debug batch
lines are emitted only at `debug`.

```bash
xdna-embed server -m minilm -b npu --log-level info --log-format json
```

## systemd (system and user)

Ready-to-edit units live in `deploy/systemd/`:

- `deploy/systemd/xdna-embed.service` — system unit; runs as the `xdna-embed`
  user, uses `CacheDirectory=xdna-embed` / `StateDirectory=xdna-embed`,
  `EnvironmentFile=-/etc/xdna-embed/env`, and hardening (`ProtectSystem=strict`,
  `NoNewPrivileges=yes`, `DeviceAllow=/dev/accel/accel0 rw`,
  `LimitMEMLOCK=infinity`).
- `deploy/systemd/xdna-embed.user.service` — user unit installed at
  `~/.config/systemd/user/xdna-embed.service`, with
  `EnvironmentFile=-%h/.config/xdna-embed/env` and `LimitMEMLOCK=infinity`.
- `deploy/systemd/xdna-embed.env.example` — copy to the matching env path; it
  lists the supported `XDNA_EMBED_*` values and the legacy cache overrides.

```bash
sudo useradd --system --home /var/lib/xdna-embed --shell /usr/sbin/nologin xdna-embed
sudo install -d -o xdna-embed -g xdna-embed /etc/xdna-embed /var/cache/xdna-embed /var/lib/xdna-embed
sudo install -m 0644 deploy/systemd/xdna-embed.env.example /etc/xdna-embed/env
sudo install -m 0644 deploy/systemd/xdna-embed.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now xdna-embed.service
curl -fsS http://127.0.0.1:8080/readyz
```

```bash
mkdir -p ~/.config/systemd/user ~/.config/xdna-embed
install -m 0644 deploy/systemd/xdna-embed.env.example ~/.config/xdna-embed/env
install -m 0644 deploy/systemd/xdna-embed.user.service ~/.config/systemd/user/xdna-embed.service
systemctl --user daemon-reload
systemctl --user enable --now xdna-embed.service
curl -fsS http://127.0.0.1:8080/readyz
```

`LimitMEMLOCK=infinity` (or the host-wide `memlock` drop-in from
`xdna-npu enable`) is required for the NPU DMA buffers. The service account
needs read/write access to `/dev/accel/accel0` on the host.

## Docker Compose profiles

[`containers/serve/docker-compose.yml`](../containers/serve/docker-compose.yml)
has named profiles:

```bash
# Embedding server (NPU) — prepare the cache once, then start the server
docker volume create xdna-npu-cache
docker run --rm -v xdna-npu-cache:/cache \
  ghcr.io/tibrezus/xdna-embed:0.1.0 xdna-embed prepare minilm
docker compose -f containers/serve/docker-compose.yml --profile embed up -d
curl -fsS http://127.0.0.1:8080/health?deep=1

# Diagnostics (CPU-only probe; add the device for live rows)
docker compose -f containers/serve/docker-compose.yml --profile diagnostics run --rm diagnostics

# CPU fallback (no NPU device; published image)
docker compose -f containers/serve/docker-compose.yml --profile cpu up -d xdna-embed-cpu

# GPU fallback (needs a ROCm/CUDA torch build; point XDNA_EMBED_GPU_IMAGE at it)
XDNA_EMBED_GPU_IMAGE=ghcr.io/tibrezus/xdna-embed:0.1.0 \
  docker compose -f containers/serve/docker-compose.yml --profile gpu up -d xdna-embed-gpu
```

All profiles use the published image pinned by version (override with
`XDNA_EMBED_IMAGE` / `XDNA_STACK_IMAGE`) and the `xdna-npu-cache:/cache` named
volume; no host source tree is mounted. The published CPU image does not bundle
ROCm/CUDA torch: build or pull a GPU-enabled `xdna-embed` image for the `gpu`
profile. Local/offline builds use `containers/npu-stack/Dockerfile` targets
`runtime` and `serve` (see `containers/npu-stack/README.md`).

## Reverse proxy (TLS and auth)

Keep the server on `127.0.0.1` (or the private container network) and terminate
TLS at the proxy. The server has no built-in authentication; add an API-key
check in the proxy if the endpoint is reachable beyond a trust boundary.

**Caddy** (automatic TLS + bearer token):

```caddyfile
embed.example.com {
    @authorized header Authorization "Bearer {$XDNA_API_KEY}"
    handle @authorized {
        reverse_proxy 127.0.0.1:8080
    }
    respond 401
}
```

**nginx** (TLS + shared-secret header):

```nginx
server {
    listen 443 ssl;
    server_name embed.example.com;
    ssl_certificate     /etc/ssl/certs/embed.example.com.crt;
    ssl_certificate_key /etc/ssl/private/embed.example.com.key;

    location / {
        if ($http_authorization != "Bearer REPLACE_WITH_KEY") {
            return 401;
        }
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

Only expose `/v1/embeddings`, `/v1/rerank`, `/v1/models` and (if needed)
`/health`/`/readyz`; keep `/metrics` on the private network for Prometheus.

## OpenAPI

The API contract is [docs/openapi.yaml](openapi.yaml) (OpenAPI 3.1):
`POST /v1/embeddings`, `POST /v1/rerank`, `GET /v1/models`, `GET /health`,
`GET /readyz` and `GET /metrics`, including error bodies. It is validated
against real server responses in `tests/test_openapi.py`.

## Monitoring

- `deploy/monitoring/prometheus.yml` — scrape config for
  `GET /metrics?format=prometheus`.
- `deploy/monitoring/grafana-dashboard.json` — panels for request/text/error
  rates, inference latency/batch size, loaded workers and batch totals, using
  the `xdna_embed_*` series documented in `engine/prometheus.py`.

```bash
promtool check config deploy/monitoring/prometheus.yml
```
