"""#178: `--models` warmup routing and the ready-made compose deployment."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from engine import cli, server

ROOT = Path(__file__).resolve().parents[1]


class _Pool:
    default_backend = "cpu"

    def __init__(self, fail=()):
        self.gets = []
        self.fail = set(fail)

    def get(self, alias, backend):
        self.gets.append((alias, backend))
        if alias in self.fail:
            raise RuntimeError(f"cannot load {alias}")
        return object(), object()


def test_warm_models_loads_every_extra_alias_on_the_pool_backend():
    pool = _Pool()
    warmed = server.warm_models(pool, "minilm", ["bge-small", "e5-small"])
    assert warmed == ["bge-small", "e5-small"]
    assert pool.gets == [("bge-small", "cpu"), ("e5-small", "cpu")]


def test_warm_models_skips_the_default_alias_and_empty_inputs():
    pool = _Pool()
    assert server.warm_models(pool, "minilm", None) == []
    assert server.warm_models(pool, "minilm", []) == []
    assert server.warm_models(pool, "minilm", ["minilm"]) == []
    assert pool.gets == []


def test_warm_models_fails_loudly_when_a_model_cannot_load():
    pool = _Pool(fail=["qwen3-0.6b"])
    with pytest.raises(RuntimeError, match="cannot load qwen3-0.6b"):
        server.warm_models(pool, "minilm", ["qwen3-0.6b"])


def test_cli_server_parses_models_and_passes_extra_models(capsys, monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "serve", lambda *a, **k: seen.update(k=k, a=a))

    def resolve(alias):
        class _Spec:
            npu = "bert384"
        return _Spec()

    monkeypatch.setattr(cli, "resolve", resolve)
    assert cli.main(["server", "-m", "minilm", "-b", "npu",
                     "--models", "bge-small, e5-small ,"]) in (0, None)
    assert seen["k"]["extra_models"] == ["bge-small", "e5-small"]


def test_compose_defines_a_healthchecked_npu_server():
    yaml = pytest.importorskip("yaml")
    from xdna_npu import __version__

    compose = yaml.safe_load(
        (ROOT / "containers/serve/docker-compose.yml").read_text(encoding="utf-8"))
    svc = compose["services"]["xdna-embed"]
    cmd = " ".join(svc["command"]) if isinstance(svc["command"], list) else svc["command"]
    assert "server" in cmd and "--models" in cmd
    m = re.search(r":-(ghcr\.io/tibrezus/xdna-embed:[^}]+)\}", svc["image"])
    assert m and m.group(1) == f"ghcr.io/tibrezus/xdna-embed:{__version__}", svc["image"]
    assert any("/dev/accel/accel0" in d for d in svc["devices"])
    assert svc["ulimits"]["memlock"]["soft"] == -1
    hc = svc["healthcheck"]["test"]
    assert "/health?deep=1" in " ".join(hc)
    assert "8080:8080" in " ".join(svc["ports"])
    assert svc["environment"]["XDG_CACHE_HOME"] == "/cache"
    assert "xdna-npu-cache:/cache" in svc["volumes"]
    assert not any("/repo" in v or "source/NPU" in v for v in svc["volumes"])
    assert "no-new-privileges:true" in svc["security_opt"]
