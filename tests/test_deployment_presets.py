"""#209: deployment presets — systemd, compose profiles, logging, readiness, monitoring."""
from __future__ import annotations

import configparser
import io
import json
import re
import shlex
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest
import yaml

from engine import cli, server
from engine.prometheus import prometheus_text
from xdna_npu import __version__

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_UNIT = ROOT / "deploy" / "systemd" / "xdna-embed.service"
USER_UNIT = ROOT / "deploy" / "systemd" / "xdna-embed.user.service"
ENV_EXAMPLE = ROOT / "deploy" / "systemd" / "xdna-embed.env.example"
COMPOSE = ROOT / "containers" / "serve" / "docker-compose.yml"
DEPLOY_DOC = ROOT / "docs" / "deployment.md"
PROM_CONFIG = ROOT / "deploy" / "monitoring" / "prometheus.yml"
DASHBOARD = ROOT / "deploy" / "monitoring" / "grafana-dashboard.json"


# ─── systemd units ───────────────────────────────────────────────────────────

def _unit_environment(text: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("Environment="):
            for token in shlex.split(line.split("=", 1)[1]):
                k, _, v = token.partition("=")
                env[k] = v
    return env


def _exec_args(unit_text: str, unit: Path) -> list[str]:
    env = _unit_environment(unit_text)
    line = next(ln for ln in unit_text.splitlines()
                if ln.startswith("ExecStart="))
    command = line.split("=", 1)[1]
    if unit == USER_UNIT:
        command = command.replace("%h", "/home/tester")
    for var, val in env.items():
        command = command.replace("${" + var + "}", val)
    assert "${" not in command, f"unsubstituted variable in ExecStart: {command}"
    return shlex.split(command)


def _assert_systemd_parses(unit: Path) -> str:
    text = unit.read_text(encoding="utf-8")
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.read_string(text)
    assert {"Unit", "Service", "Install"} <= set(parser.sections()), unit
    for directive in (
            "NoNewPrivileges=yes", "PrivateTmp=yes", "ProtectSystem=strict",
            "LimitMEMLOCK=infinity", "DevicePolicy=closed",
            "DeviceAllow=/dev/accel/accel0 rw", "RestrictAddressFamilies=",
            "KillSignal=SIGTERM", "Restart=on-failure"):
        assert directive in text, f"{unit.name} missing hardening {directive!r}"
    return text


def test_system_and_user_units_parse_and_exec_a_supported_server_command():
    for unit, expected_env_file in (
            (SYSTEM_UNIT, "EnvironmentFile=-/etc/xdna-embed/env"),
            (USER_UNIT, "EnvironmentFile=-%h/.config/xdna-embed/env")):
        text = _assert_systemd_parses(unit)
        assert expected_env_file in text
        tokens = _exec_args(text, unit)
        assert Path(tokens[0]).name == "xdna-embed", tokens
        args = cli.build_parser().parse_args(tokens[1:])
        assert args.cmd == "server"
        assert args.model == "minilm"
        assert args.backend == "npu"
        assert args.host == "127.0.0.1"
        assert args.port == 8080
        assert args.models == "minilm"
        assert args.log_level == "info"
        assert args.log_format == "json"
    system = SYSTEM_UNIT.read_text(encoding="utf-8")
    assert "User=xdna-embed" in system and "Group=xdna-embed" in system
    assert "CacheDirectory=xdna-embed" in system
    assert "StateDirectory=xdna-embed" in system
    assert "XDG_CACHE_HOME=/var/cache/xdna-embed" in system
    user = USER_UNIT.read_text(encoding="utf-8")
    user_keys = {ln.split("=", 1)[0] for ln in user.splitlines()
                 if "=" in ln and not ln.lstrip().startswith("#")}
    assert "User" not in user_keys and "Group" not in user_keys
    assert "XDG_CACHE_HOME=%h/.cache" in user
    assert "ReadWritePaths=%h/.cache %h/.config/xdna-embed" in user
    env = ENV_EXAMPLE.read_text(encoding="utf-8")
    for key in ("XDNA_EMBED_MODEL=minilm", "XDNA_EMBED_BACKEND=npu",
                "XDNA_EMBED_MODELS=minilm", "XDNA_EMBED_HOST=127.0.0.1",
                "XDNA_EMBED_PORT=8080", "XDNA_EMBED_LOG_LEVEL=info",
                "XDNA_EMBED_LOG_FORMAT=json"):
        assert key in env, f"env example missing {key!r}"
    assert "XDNA_HOME" in env and "XDNA_GEMM_ROOT" in env


# ─── compose profiles ────────────────────────────────────────────────────────

_DEFAULT_RE = re.compile(r"\$\{[A-Z0-9_]+:-([^}]*)\}")


def _resolve(value):
    if isinstance(value, str):
        return _DEFAULT_RE.sub(lambda m: m.group(1), value)
    if isinstance(value, list):
        return [_resolve(v) for v in value]
    return value


def _compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def test_compose_profiles_cover_embed_diagnostics_cpu_and_gpu_with_supported_flags():
    compose = _compose()
    services = compose["services"]
    expected = {
        "xdna-embed": "embed",
        "diagnostics": "diagnostics",
        "xdna-embed-cpu": "cpu",
        "xdna-embed-gpu": "gpu",
    }
    for name, profile in expected.items():
        assert name in services, f"missing compose service {name}"
        assert profile in services[name]["profiles"], name
    for name in ("xdna-embed", "xdna-embed-cpu", "xdna-embed-gpu"):
        svc = services[name]
        tokens = _resolve(svc["command"])
        assert tokens[0] == "xdna-embed", tokens
        args = cli.build_parser().parse_args(tokens[1:])
        assert args.cmd == "server"
        assert args.log_format == "json" and args.log_level == "info"
        assert args.models == "minilm"
        assert "/health?deep=1" in " ".join(svc["healthcheck"]["test"])
        assert any(":/cache" in v for v in svc["volumes"])
        assert svc["environment"]["XDG_CACHE_HOME"] == "/cache"
        assert "no-new-privileges:true" in svc["security_opt"]
        assert svc["ulimits"]["memlock"]["soft"] == -1
        assert any(p.startswith("127.0.0.1:") for p in svc["ports"])
        # no host source/repo mounts anywhere
        assert not any("/repo" in v or "source/NPU" in v for v in svc["volumes"])
    embed = services["xdna-embed"]
    assert cli.build_parser().parse_args(_resolve(embed["command"])[1:]).backend == "npu"
    assert any("/dev/accel/accel0" in d for d in embed["devices"])
    cpu = services["xdna-embed-cpu"]
    assert cli.build_parser().parse_args(_resolve(cpu["command"])[1:]).backend == "cpu"
    assert "devices" not in cpu
    gpu = services["xdna-embed-gpu"]
    assert cli.build_parser().parse_args(_resolve(gpu["command"])[1:]).backend == "gpu"
    assert any("/dev/kfd" in d for d in gpu["devices"])
    assert any("/dev/dri" in d for d in gpu["devices"])
    diag = services["diagnostics"]
    assert diag["command"] == ["xdna-npu", "probe", "--json"]
    assert any("/dev/accel/accel0" in d for d in diag["devices"])
    for name, expected_image in (
            ("xdna-embed", f"ghcr.io/tibrezus/xdna-embed:{__version__}"),
            ("xdna-embed-cpu", f"ghcr.io/tibrezus/xdna-embed:{__version__}"),
            ("xdna-embed-gpu", f"ghcr.io/tibrezus/xdna-embed:{__version__}"),
            ("diagnostics", f"ghcr.io/tibrezus/xdna-npu-stack:{__version__}")):
        image = _resolve(services[name]["image"])
        assert image == expected_image, (name, image)
        assert "latest" not in image
    assert "xdna-npu-cache" in compose["volumes"]
    assert "xdna-npu-cache:/cache" in services["xdna-embed"]["volumes"]


# ─── readiness, structured logging ───────────────────────────────────────────

class _Eng:
    name = "fake"

    def warmup(self):
        self.embed(["warmup"])

    def embed(self, texts):
        return np.ones((len(texts), 4), np.float32)


class _BoomPool:
    default_alias = "minilm"
    default_backend = "cpu"

    def get(self, alias, backend):
        raise RuntimeError("pool boom")


def _serve(pool):
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0),
                                       server.make_handler(pool, 64, 256))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
    return conn, httpd


def _json_get(conn, path):
    conn.request("GET", path)
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def test_readyz_is_readiness_and_health_stays_liveness(monkeypatch):
    monkeypatch.setattr(server, "make_backend", lambda *a, **k: _Eng())
    pool = server.EnginePool("minilm", "cpu", 4, 0.0,
                             log=server.ServerLog(level="error"))
    conn, httpd = _serve(pool)
    try:
        status, body = _json_get(conn, "/health")
        assert status == 200 and body == {"status": "ok"}
        status, body = _json_get(conn, "/readyz")
        assert status == 200
        assert body == {"status": "ready", "model": "minilm"}
        status, body = _json_get(conn, "/health?deep=1")
        assert status == 200 and body["status"] == "ok" and body["deep"] is True
    finally:
        conn.close()
        httpd.shutdown()
        httpd.server_close()
        pool.stop_all()
    conn, httpd = _serve(_BoomPool())
    try:
        status, body = _json_get(conn, "/readyz")
        assert status == 503
        assert body["status"] == "unready" and "pool boom" in body["error"]
    finally:
        conn.close()
        httpd.shutdown()
        httpd.server_close()


def test_server_log_formats_levels_and_validation():
    out = io.StringIO()
    text_log = server.ServerLog(level="debug", format="text", stream=out)
    text_log.log("debug", "batch.done", "ok", texts=2, ms=1.5)
    text_log.log("info", "server.start", "listening", host="127.0.0.1")
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("[debug] batch.done: ok")
    assert "ms=1.5 texts=2" in lines[0]
    assert lines[1].startswith("[info] server.start: listening")

    filtered = io.StringIO()
    quiet = server.ServerLog(level="warning", format="json", stream=filtered)
    quiet.log("info", "hidden")
    quiet.log("error", "batch.failed", "boom", worker="w")
    rows = [json.loads(ln) for ln in filtered.getvalue().splitlines()]
    assert len(rows) == 1
    assert rows[0]["level"] == "error" and rows[0]["event"] == "batch.failed"
    assert rows[0]["message"] == "boom" and rows[0]["worker"] == "w"
    assert rows[0]["ts"].endswith("Z")

    with pytest.raises(ValueError):
        server.ServerLog(level="verbose")
    with pytest.raises(ValueError):
        server.ServerLog(format="yaml")


def test_server_http_and_pool_events_are_structured_json(monkeypatch):
    buf = io.StringIO()
    log = server.ServerLog(level="info", format="json", stream=buf)
    monkeypatch.setattr(server, "make_backend", lambda *a, **k: _Eng())
    pool = server.EnginePool("minilm", "cpu", 4, 0.0, log=log)
    conn, httpd = _serve(pool)
    try:
        status, _ = _json_get(conn, "/v1/models")
        assert status == 200
        status, _ = _json_get(conn, "/readyz")
        assert status == 200
    finally:
        conn.close()
        httpd.shutdown()
        httpd.server_close()
        pool.stop_all()
    rows = [json.loads(ln) for ln in buf.getvalue().splitlines()]
    events = {r["event"] for r in rows}
    assert "http.request" in events and "pool.loaded" in events
    assert any(r["event"] == "pool.loaded" and r["model"] == "minilm"
               and r["backend"] == "cpu" for r in rows)
    assert any(r["event"] == "http.request" and r["client"] for r in rows)


def test_cli_server_logging_flags_are_supported_and_forwarded(monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "serve", lambda *a, **k: seen.update(k=k))

    def resolve(_alias):
        class _Spec:
            npu = "bert384"
        return _Spec()

    monkeypatch.setattr(cli, "resolve", resolve)
    cli.main(["server", "-m", "minilm", "-b", "npu",
              "--log-level", "debug", "--log-format", "json"])
    assert seen["k"]["log_level"] == "debug"
    assert seen["k"]["log_format"] == "json"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["server", "--log-level", "verbose"])
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["server", "--log-format", "xml"])


# ─── monitoring + reverse proxy documentation ────────────────────────────────

def test_prometheus_and_grafana_examples_reference_the_live_series():
    cfg = yaml.safe_load(PROM_CONFIG.read_text(encoding="utf-8"))
    job = cfg["scrape_configs"][0]
    assert job["job_name"] == "xdna-embed"
    assert job["metrics_path"] == "/metrics"
    assert job["params"]["format"] == ["prometheus"]
    assert job["static_configs"][0]["targets"] == ["127.0.0.1:8080"]
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    assert dash["title"] == "xdna-embed"
    assert dash["panels"] and all("targets" in p for p in dash["panels"])
    series = set(re.findall(r"^# HELP (\S+)",
                            prometheus_text({}, 0), re.M))
    assert series
    dashboard_text = DASHBOARD.read_text(encoding="utf-8")
    for metric in series:
        assert metric in dashboard_text, f"dashboard misses {metric}"
    doc = DEPLOY_DOC.read_text(encoding="utf-8")
    assert "deploy/monitoring/prometheus.yml" in doc
    assert "deploy/monitoring/grafana-dashboard.json" in doc


def test_deployment_doc_covers_proxy_tls_auth_and_localhost_bind():
    doc = DEPLOY_DOC.read_text(encoding="utf-8")
    for needle in ("Caddy", "nginx", "TLS", "Authorization", "401",
                   "127.0.0.1:8080", "/readyz", "/health?deep=1",
                   "--profile embed", "--profile diagnostics",
                   "--profile cpu", "--profile gpu",
                   "docs/openapi.yaml", "--log-format json"):
        assert needle in doc, f"docs/deployment.md missing {needle!r}"
    assert "default" in doc and "localhost" in doc.lower() or "127.0.0.1" in doc
