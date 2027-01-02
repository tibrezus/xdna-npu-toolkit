"""Hardware-independent tests for the embedding engine (`xdna-embed`).

Nothing here touches /dev/accel, the XRT runtime, or downloads weights: the
backends are fakes. What they protect is the machinery that every future
backend change touches — pooling, the backend factory, `auto`'s measured
choice, the compiled-kernel/weights contract, and the server's single-worker
micro-batcher.
"""
import importlib
import importlib.util
import os
import re
import sys
import json
import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection

import numpy as np
import pytest
import torch

from engine import backends, cli, models, npu_geometry, server
from engine.auto import AutoBackend
from engine.models import ModelSpec
from xdna_npu.errors import StackNotReadyError


# ─── fakes ──────────────────────────────────────────────────────────────────

class FakeBackend:
    """Records every batch it is asked to embed."""
    name = "fake"

    def __init__(self, spec, batch_log=None, sleep=0.0, fail=False):
        self.spec = spec
        self.batch_log = batch_log if batch_log is not None else []
        self.sleep = sleep
        self.fail = fail

    def embed(self, texts):
        if self.fail:
            raise RuntimeError("backend exploded")
        self.batch_log.append(len(texts))
        if self.sleep:
            time.sleep(self.sleep)
        return np.zeros((len(texts), self.spec.dim or 384), np.float32)

    def warmup(self):
        self.embed(["warmup"])

    @property
    def dim(self):
        return self.spec.dim or 384


def make_backend_fake(sleep=0.0, fail=False, log=None, seen=None):
    """Stand-in for backends.make_backend (factory: backend name, spec, **kw).

    `seen` records the kwargs the real factory is now called with, so the pool
    forwarding compile is asserted rather than assumed -- a pool that silently
    dropped the flag would report compiled benchmark numbers that never ran.
    """
    def factory(_backend, spec, **kw):
        if seen is not None:
            seen.append(kw)
        return FakeBackend(spec, batch_log=log, sleep=sleep, fail=fail)
    return factory


# ─── registry / paths ────────────────────────────────────────────────────────

def test_registry_invariants():
    for s in models.REGISTRY.values():
        if s.pooling == "rerank":
            # cross-encoder (#223): scores, not vectors
            assert s.dim == 1 and s.normalize is False, s.alias
        else:
            assert s.pooling in ("mean", "cls", "last_token"), s.alias
            assert s.normalize is True, s.alias
        assert s.dim > 0 and s.max_seq > 0, s.alias
        if s.npu:
            assert s.npu in backends._NPU_FAMILIES or s.npu == "qwen-rerank", \
                (s.alias, s.npu)


def test_bert384_family_declares_shared_kernels():
    """The whole point of the family: one compiled kernel set, so the spec must
    carry the adapter id that pins them."""
    fam = [s for s in models.REGISTRY.values() if s.npu == "bert384"]
    assert {"minilm", "bge-small", "e5-small"} <= {s.alias for s in fam}
    assert all(s.dim == 384 for s in fam)


def test_the_bert384_family_covers_the_extra_384_models():
    """#176: three more 384/1536 12-layer BERT encoders share the compiled
    MiniLM kernels -- the family is shape-defined, so no new xclbin exists."""
    for alias, hf, pooling in (
        ("minilm-l12", "sentence-transformers/all-MiniLM-L12-v2", "mean"),
        ("multilingual-e5-small", "intfloat/multilingual-e5-small", "mean"),
        ("gte-small", "thenlper/gte-small", "mean"),
    ):
        s = models.REGISTRY[alias]
        assert (s.hf_id, s.dim, s.max_seq, s.pooling, s.npu) == (
            hf, 384, 64, pooling, "bert384"), alias


def test_resolve_registered_vs_arbitrary():
    """#166: resolve() returns the ModelSpec alone -- `npu is None` is what
    marks an arbitrary HF id (the dropped bool had no production reader)."""
    spec = models.resolve("minilm")
    assert spec.npu == "bert384" and spec.alias == "minilm"
    spec = models.resolve("intfloat/multilingual-e5-small")
    assert spec.npu is None and spec.hf_id == spec.alias


def test_xdna_home_drives_weight_paths(monkeypatch, tmp_path):
    """XDNA_HOME is the single source of truth for compiled-kernel + weights
    locations (the toolkit must not hardcode a machine-specific tree)."""
    monkeypatch.setenv("XDNA_HOME", str(tmp_path))
    reloaded = importlib.reload(models)
    try:
        # XDNA_HOME is the os.path.expanduser str it always was (review round
        # of #96: the Path() rewrite RAISED at import time in arbitrary-uid
        # containers; _weights joins strings, nothing derives with `/`).
        assert reloaded.XDNA_HOME == str(tmp_path)
        assert reloaded.REGISTRY["minilm"].weights_dir == str(tmp_path / "weights" / "minilm")
    finally:
        monkeypatch.delenv("XDNA_HOME", raising=False)
        importlib.reload(models)


def test_xdna_home_stays_the_literal_default_when_home_is_undeterminable(monkeypatch):
    """Hazard pin for the os.path.expanduser leaf (#96 review round 2: the F1
    revert had no behavioural guard -- re-breaking it left 443 tests green).
    ruff's own autofix offers exactly this re-break (measured: `--select PTH
    --fix --diff --preview --unsafe-fixes` rewrites this line to
    `pathlib.Path(...).expanduser()`), and the pathlib form RAISES
    RuntimeError('Could not determine home directory.') at import when $HOME
    is unset and the uid is absent from passwd -- arbitrary-uid containers,
    the fleet's normal deployment shape. Reload re-runs the env read at
    import; the observable property: the LITERAL default survives and
    nothing raises, so every derived path degrades the way the frozen
    serve/ modules (os.path too) have always degraded."""
    monkeypatch.delenv("XDNA_HOME", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(os, "getuid", lambda: 99999999)  # uid absent from passwd
    reloaded = importlib.reload(models)
    try:
        assert reloaded.XDNA_HOME == "~/.cache/xdna-npu", reloaded.XDNA_HOME
    finally:
        importlib.reload(models)


def test_xdna_home_defaults_to_xdg_cache_with_legacy_override(monkeypatch, tmp_path):
    """#207: XDG cache is the default; a legacy XDNA_HOME still resolves to the
    old tree, and XDNA_GEMM_ROOT still overrides only the compiled kernels."""
    monkeypatch.delenv("XDNA_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("XDNA_GEMM_ROOT", raising=False)
    reloaded = importlib.reload(models)
    try:
        assert reloaded.XDNA_HOME == str(tmp_path / "xdg" / "xdna-npu")
        assert reloaded.REGISTRY["minilm"].weights_dir == str(
            tmp_path / "xdg" / "xdna-npu" / "weights" / "minilm")
        assert reloaded.gemms_root() == str(
            tmp_path / "xdg" / "xdna-npu" / "iron" / "gemms")
        monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path / "gemms"))
        assert reloaded.gemms_root() == str(tmp_path / "gemms")
    finally:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.delenv("XDNA_GEMM_ROOT", raising=False)
        importlib.reload(models)


def test_xdna_home_ignores_a_relative_xdg_cache_and_honours_legacy(monkeypatch, tmp_path):
    monkeypatch.delenv("XDNA_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", "relative-cache")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reloaded = importlib.reload(models)
    try:
        assert reloaded.XDNA_HOME == str(tmp_path / "home" / ".cache" / "xdna-npu")
        monkeypatch.setenv("XDNA_HOME", str(tmp_path / "legacy"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
        reloaded = importlib.reload(models)
        assert reloaded.XDNA_HOME == str(tmp_path / "legacy")
        assert reloaded.REGISTRY["minilm"].weights_dir == str(
            tmp_path / "legacy" / "weights" / "minilm")
    finally:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.delenv("HOME", raising=False)
        monkeypatch.delenv("XDNA_HOME", raising=False)
        importlib.reload(models)


def test_weights_resolution_precedence(monkeypatch, tmp_path):
    # #166: the bert384 resolver is a module-level helper (the adapters are one
    # NpuModelAdapter over per-family factories now); name stays `_resolve_weights`
    # so CONTEXT.md# and ADR-0002# keep citing one token.
    resolve_weights = backends._resolve_weights
    # 1. spec.weights_dir wins when the safetensors file is really there
    local = tmp_path / "local"
    (local).mkdir()
    (local / "model.safetensors").write_text("x")
    assert resolve_weights(ModelSpec(
        alias="minilm", hf_id="x", dim=384, max_seq=64, pooling="mean",
        normalize=True, npu="bert384", weights_dir=str(local))) == str(local)
    # 2. no local dir -> XDNA_WEIGHTS_<ALIAS>
    envdir = tmp_path / "env"
    envdir.mkdir()
    (envdir / "model.safetensors").write_text("x")
    monkeypatch.setenv("XDNA_WEIGHTS_MINILM", str(envdir))
    assert resolve_weights(_spec_without_weights("minilm")) == str(envdir)
    # 3. no local dir, no env -> HF cache (no network in tests)
    monkeypatch.delenv("XDNA_WEIGHTS_MINILM", raising=False)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: "HF-CACHE", raising=False)
    assert resolve_weights(_spec_without_weights("minilm")) == "HF-CACHE"


# ─── pooling ──────────────────────────────────────────────────────────────────

def _spec_without_weights(alias, npu="bert384"):
    s = models.REGISTRY[alias]
    return ModelSpec(alias=s.alias, hf_id=s.hf_id, dim=s.dim, max_seq=s.max_seq,
                     pooling=s.pooling, normalize=s.normalize, npu=npu)


def _spec(pooling):
    return ModelSpec(alias="t", hf_id="t", dim=2, max_seq=4, pooling=pooling,
                     normalize=False, npu=None)


def test_pool_mean_ignores_padding():
    hid = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [9.0, 9.0]]])
    mask = torch.tensor([[1, 1, 0]])
    out = backends.pool(hid, mask, _spec("mean"))
    assert torch.allclose(out, torch.tensor([[1.5, 1.5]]), atol=1e-6)


def test_pool_cls_is_position_zero():
    hid = torch.tensor([[[7.0, 8.0], [1.0, 1.0]]])
    assert torch.equal(backends.pool(hid, torch.tensor([[1, 1]]), _spec("cls")),
                       torch.tensor([[7.0, 8.0]]))


def test_pool_last_token_tracks_mask_length():
    hid = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
                        [[9.0, 9.0], [0.0, 0.0], [0.0, 0.0]]])
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    out = backends.pool(hid, mask, _spec("last_token"))
    assert torch.equal(out, torch.tensor([[3.0, 3.0], [9.0, 9.0]]))


def test_pool_rejects_unknown_pooling():
    with pytest.raises(ValueError):
        backends.pool(torch.zeros(1, 1, 2), torch.ones(1, 1, dtype=int),
                      ModelSpec(alias="t", hf_id="t", dim=2, max_seq=4,
                                pooling="max", normalize=False, npu=None))


# ─── backend factory ────────────────────────────────────────────────────────

def test_make_backend_dispatch(monkeypatch):
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "NpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "GpuBackend", lambda spec, **kw: FakeBackend(spec))
    for b in backends.BACKENDS:
        assert backends.make_backend(b, spec), b
    with pytest.raises(ValueError):
        backends.make_backend("mps", spec)


def test_make_backend_gpu_without_accelerator_is_loud(monkeypatch):
    """A machine whose torch has no accelerator must say so, not quietly run
    on CPU with CPU numbers under a `gpu` label."""
    monkeypatch.setenv("XDNA_DISABLE_GPU", "1")   # the same gate `info` reports
    with pytest.raises(RuntimeError, match="no accelerator visible to torch"):
        backends.make_backend("gpu", models.REGISTRY["minilm"])


def test_gpu_available_honors_the_disable_gate(monkeypatch):
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: True)
    assert backends.gpu_available() is True
    monkeypatch.setenv("XDNA_DISABLE_GPU", "1")
    assert backends.gpu_available() is False


def test_gpu_name_degrades_on_a_vanished_device(monkeypatch):
    """The #101 narrowing of gpu_name: torch.cuda failures are RuntimeError
    subclasses; a device that vanishes between the availability gate and the
    name query degrades to the generic word, and the narrow catch makes a
    non-torch bug propagate instead of hiding behind 'accelerator'."""
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backends.torch.cuda, "get_device_name",
                        lambda i: (_ for _ in ()).throw(RuntimeError("device vanished")))
    assert backends.gpu_name() == "accelerator"


def test_gpu_name_stops_hiding_programming_bugs(monkeypatch):
    """Pre-#101 the catch was `except Exception`, so a TypeError in a patched
    torch read as 'no name'. Under the narrow catch a non-RuntimeError
    propagates -- the falsifiable direction of the narrowing."""
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backends.torch.cuda, "get_device_name",
                        lambda i: (_ for _ in ()).throw(TypeError("wiring bug")))
    with pytest.raises(TypeError, match="wiring bug"):
        backends.gpu_name()


def test_info_reports_an_unreadable_memlock_limit(capsys, monkeypatch):
    """The #101 narrowing of `info`'s memlock read: (ImportError, OSError) are
    the reachable failures, and the line must state the gap instead of
    silently vanishing -- an info command that hides a field reads like a
    field that read fine."""
    monkeypatch.setattr("resource.getrlimit",
                        lambda *_a: (_ for _ in ()).throw(OSError("refused")))
    cli.cmd_info(None)
    # #165: the WARN arm of xdna_npu.validate#memlock_check (could not conclude)
    out = capsys.readouterr().out
    assert "memlock      : could not read" in out and "[WARN]" in out


def test_npu_backend_refuses_model_without_kernels(monkeypatch):
    """The NPU is not a universal JIT: an unregistered model must fail loudly
    with the CPU suggestion, never silently return CPU numbers. The device check
    is faked present so this test asserts the *kernel* contract and passes on a
    machine with no NPU (and on a CI runner that has one)."""
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    spec = models.resolve("some/org-random-model")
    with pytest.raises(RuntimeError, match="no compiled NPU kernels"):
        backends.NpuBackend(spec)


def test_npu_backend_reports_missing_device(monkeypatch):
    """The other half of the same contract: no device -> say so, and point at
    the diagnostic instead of at the model registry."""
    monkeypatch.setattr(backends, "npu_available", lambda: False)
    with pytest.raises(RuntimeError, match="xdna-npu doctor"):
        backends.NpuBackend(models.REGISTRY["minilm"])


def test_auto_picks_the_measured_winner(monkeypatch):
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend",
                        lambda spec, **kw: FakeBackend(spec, sleep=0.02))
    monkeypatch.setattr(backends, "NpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    auto = AutoBackend(spec)
    auto.warmup()
    assert auto._choice == "npu", "calibration should pick the faster backend"


def test_auto_falls_back_to_cpu_when_npu_breaks(monkeypatch, capsys):
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "npu_available", lambda: True)

    def boom(spec_arg):
        raise RuntimeError("Allocate AIE resource failed")
    monkeypatch.setattr(backends, "NpuBackend", boom)
    auto = AutoBackend(spec)
    auto.warmup()
    assert auto._choice == "cpu"
    assert "npu unavailable" in capsys.readouterr().err
    assert auto.embed(["hello"]).shape == (1, 384)


def test_auto_candidates_reflect_the_machine(monkeypatch):
    """Which backends are even considered is a property of the hardware:
    the NPU only when the model has compiled kernels, the accelerator only
    when torch sees one."""
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    spec = models.REGISTRY["minilm"]
    assert AutoBackend(spec)._candidates() == ["cpu", "gpu", "npu"]
    # unregistered model: no NPU kernels -> no npu candidate
    assert AutoBackend(models.resolve("some/org-x"))._candidates() == [
        "cpu", "gpu"]


def test_auto_picks_the_gpu_when_it_measures_fastest(monkeypatch):
    """#25's contract: auto must be able to choose the accelerator. On this
    box that is the expected outcome; a hardcoded cpu/npu choice cannot."""
    spec = models.REGISTRY["minilm"]
    calls = {"cpu": 0.05, "gpu": 0.0, "npu": 0.02}
    monkeypatch.setattr(backends, "CpuBackend",
                        lambda spec, **kw: FakeBackend(spec, sleep=calls["cpu"]))
    monkeypatch.setattr(backends, "GpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "NpuBackend", lambda spec, **kw: FakeBackend(spec, sleep=0.02))
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: True)
    auto = AutoBackend(spec)
    auto.warmup()
    assert auto._choice == "gpu", "the accelerator measured fastest -> it must win"
    assert auto.embed(["hello"]) is not None and auto.chosen == "gpu"


def test_auto_keeps_only_backends_worth_keeping(monkeypatch):
    """Device backends hold scarce resources (amdxdna serialises execution; a GPU
    holds weights in VRAM), so a backend that measured 10x slower must be
    released rather than kept resident as a fallback."""
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "NpuBackend", lambda spec, **kw: FakeBackend(spec, sleep=0.05))
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: False)
    auto = AutoBackend(spec)
    auto.warmup()
    assert "npu" not in auto._pool, f"10x-slower backend must not stay live: {auto._pool}"


def test_auto_drops_a_backend_that_fails_at_runtime(monkeypatch):
    """A device that fails mid-process (context wedge, OOM) is removed from the
    pool, so the next call does not re-pay the same failure."""
    spec = models.REGISTRY["minilm"]
    n = {"n": 0}

    class Flaky(FakeBackend):
        def embed(self, texts):
            n["n"] += 1
            raise RuntimeError("Allocate AIE resource failed")

    monkeypatch.setattr(backends, "CpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "GpuBackend", lambda spec, **kw: Flaky(spec))
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: True)
    auto = AutoBackend(spec)
    # force gpu to win calibration by measuring it as fast, then failing later
    monkeypatch.setattr(AutoBackend, "_calibrate", lambda self: "gpu")
    auto.warmup()
    auto._pool = {"gpu": Flaky(spec), "cpu": FakeBackend(spec)}
    assert auto.embed(["hello"]) is not None
    assert "gpu" not in auto._pool and auto.chosen == "cpu"


def test_auto_defaults_to_cpu_without_warmup(monkeypatch):
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend", lambda spec, **kw: FakeBackend(spec))
    assert AutoBackend(spec).embed(["hi"]) is not None


# ─── server: single worker + micro-batching ─────────────────────────────────

def test_batchworker_coalesces_concurrent_requests():
    log = []
    eng = FakeBackend(models.REGISTRY["minilm"], batch_log=log, sleep=0.02)
    w = server.BatchWorker(eng, server.Metrics(), max_batch=64, window_ms=50.0,
                           name="t")
    try:
        with ThreadPoolExecutor(max_workers=12) as ex:
            vecs = [ex.submit(w.submit, ["text"]) for _ in range(12)]
            got = [f.result().vecs for f in vecs]   # submit -> BatchOutcome (#167)
    finally:
        w.stop()
    assert len(log) < 12, f"expected coalescing, got {len(log)} embed() calls"
    assert sum(log) == 12, "every request's text must be embedded exactly once"
    assert all(len(v) == 1 for v in got), "results must split back per request"


def test_batchworker_window_is_milliseconds():
    """The coalesce window is expressed in ms against a monotonic clock in
    seconds; a missed conversion turns a 20 ms window into 20 s and silently
    turns every serial request into one giant batch (the units bug that made a
    single submit report 8009 ms)."""
    log = []
    eng = FakeBackend(models.REGISTRY["minilm"], batch_log=log)
    w = server.BatchWorker(eng, server.Metrics(), max_batch=8, window_ms=20.0,
                           name="t")
    try:
        futs = []
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs.append(ex.submit(w.submit, ["a"]))
            time.sleep(0.15)                       # 150 ms > 20 ms window
            futs.append(ex.submit(w.submit, ["b"]))
        for f in futs:
            f.result()
    finally:
        w.stop()
    assert log == [1, 1], f"window must expire between the submits: {log}"


def test_batchworker_batches_stay_within_max_batch():
    log = []
    eng = FakeBackend(models.REGISTRY["minilm"], batch_log=log, sleep=0.005)
    w = server.BatchWorker(eng, server.Metrics(), max_batch=4, window_ms=50.0,
                           name="t")
    try:
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda _: w.submit(["x"]), range(16)))
    finally:
        w.stop()
    assert log and max(log) <= 4, f"batches must respect max_batch: {log}"
    assert sum(log) == 16


def test_batchworker_propagates_backend_errors():
    eng = FakeBackend(models.REGISTRY["minilm"], fail=True)
    m = server.Metrics()
    w = server.BatchWorker(eng, m, max_batch=8, window_ms=1.0, name="t")
    try:
        with pytest.raises(RuntimeError, match="backend exploded"):
            w.submit(["x"])
    finally:
        w.stop()
    assert m.snapshot()["errors"] == 1


def test_metrics_observe_shape():
    m = server.Metrics()
    m.observe(4, 10.0, ok=True)
    m.observe(1, 2.0, ok=False)
    snap = m.snapshot()
    assert snap["requests"] == 2 and snap["texts"] == 5 and snap["errors"] == 1
    assert snap["batches"] == 1 and snap["avg_texts_per_batch"] == 4.0


# ─── server: HTTP surface against a fake engine ─────────────────────────────

@pytest.fixture
def http_server(monkeypatch):
    """Real HTTP server, fake backend — exercises routing + validation."""
    monkeypatch.setattr(server, "make_backend", make_backend_fake())
    # capability flags in /v1/models are faked so the assertions below hold
    # on machines with or without an NPU / accelerator.
    monkeypatch.setattr(server, "npu_available", lambda: False)
    monkeypatch.setattr(server, "gpu_available", lambda: True)
    pool = server.EnginePool("minilm", "cpu", max_batch=8, window_ms=0.0)
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0),
                                       server.make_handler(pool, 4096, 1024))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    yield conn
    conn.close()                          # else the keep-alive socket is reset in teardown
    httpd.shutdown()
    httpd.server_close()
    pool.stop_all()


def _post(conn, body):
    conn.request("POST", "/v1/embeddings", json.dumps(body),
                 {"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def test_embeddings_roundtrip(http_server):
    status, out = _post(http_server, {"model": "minilm", "input": "hello"})
    assert status == 200
    assert len(out["data"]) == 1 and out["data"][0]["index"] == 0
    assert out["model"] == "minilm" and out["xdna_meta"]["dim"] == 384


def test_embeddings_base64_and_dimensions(http_server):
    status, out = _post(http_server, {"input": ["one", "two"], "encoding_format": "base64",
                                      "dimensions": 8})
    assert status == 200 and len(out["data"]) == 2
    import base64
    vec = base64.b64decode(out["data"][0]["embedding"])
    assert len(vec) == 8 * 4  # float32, truncated to `dimensions`


@pytest.mark.parametrize("body,status", [
    ({"model": "minilm"}, 400),                 # missing input
    ({"input": []}, 400),                        # empty input
    ({"input": [1, 2]}, 400),                     # non-string item
    ({"input": "x" * 2000}, 413),                 # over the char cap
    ({"input": ["x"], "encoding_format": "msgpack"}, 400),
])
def test_request_validation(http_server, body, status):
    assert _post(http_server, body)[0] == status


def test_rerank_roundtrip(http_server):
    body = {"model": "minilm", "query": "hello",
            "documents": ["hello", "world"], "return_documents": True}
    http_server.request("POST", "/v1/rerank", json.dumps(body),
                        {"Content-Type": "application/json"})
    r = http_server.getresponse()
    out = json.loads(r.read())
    assert r.status == 200, out
    assert out["object"] == "list" and out["model"] == "minilm"
    assert sorted(x["index"] for x in out["results"]) == [0, 1]
    assert all("relevance_score" in x and "document" in x
               for x in out["results"])


def test_unknown_backend_rejected(http_server):
    assert _post(http_server, {"input": "x", "backend": "mps"})[0] == 400


def test_unloadable_model_returns_503(http_server, monkeypatch):
    monkeypatch.setattr(server, "make_backend",
                        lambda b, spec: (_ for _ in ()).throw(RuntimeError("no kernels")))
    assert _post(http_server, {"input": "x"})[0] == 503


def _write_compiled_family(root, alias="org/bert-base"):
    from engine.compile import geometry_from_config, write_manifest
    geom = geometry_from_config({
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12, "vocab_size": 30522,
        "max_position_embeddings": 512})
    write_manifest({
        "family": geom.family, "M": 4096, "batch": 64, "max_seq": 64,
        "hidden": geom.hidden, "intermediate": geom.intermediate,
        "shapes": [{"name": s.name, "K": s.K, "N": s.N,
                    "xclbin": f"{s.name}.xclbin", "insts": f"{s.name}.insts.bin",
                    "xclbin_bytes": 10, "insts_bytes": 4, "xclbin_sha256": "0" * 64}
                   for s in geom.shapes],
        "models": [geom.model_entry(alias, alias)],
    }, root / geom.family / "manifest.json")
    return geom


def test_models_endpoint(http_server):
    http_server.request("GET", "/v1/models")
    out = json.loads(http_server.getresponse().read())
    assert {m["id"] for m in out["data"]} >= {"minilm", "qwen3-0.6b"}
    assert all(m["npu"] is False for m in out["data"]), "NPU device faked absent"
    assert all(m["gpu"] is True for m in out["data"]), "accelerator faked present"


def test_models_endpoint_lists_a_compiled_family_model(http_server, monkeypatch, tmp_path):
    """GET /v1/models advertises compiled-family manifests too, not only REGISTRY."""
    monkeypatch.setenv("XDNA_GEMM_ROOT", str(tmp_path))
    _write_compiled_family(tmp_path)
    http_server.request("GET", "/v1/models")
    out = json.loads(http_server.getresponse().read())
    row = [m for m in out["data"] if m["id"] == "org/bert-base"]
    assert row, out
    assert row[0]["object"] == "model" and row[0]["dim"] == 768
    assert row[0]["pooling"] == "mean" and row[0]["npu"] is False


def test_health_and_metrics(http_server):
    http_server.request("GET", "/health")
    assert json.loads(http_server.getresponse().read())["status"] == "ok"
    http_server.request("GET", "/health?deep=1")
    assert json.loads(http_server.getresponse().read())["status"] == "ok"
    http_server.request("GET", "/metrics")
    assert "requests" in json.loads(http_server.getresponse().read())


def test_unknown_path_is_404(http_server):
    http_server.request("GET", "/nope")
    assert http_server.getresponse().status == 404


# ─── opt-in torch.compile wiring (#50) ───────────────────────────────────────
# CI cannot host a real Inductor compile, so these tests pin the WIRING: the
# flag/env reaches the constructor, reaches the model load, and is REPORTED.
# A silent no-op is the failure mode to prevent -- it would make a benchmark
# row claim a speedup that never happened.

def test_compile_env_gate_reads_the_var(monkeypatch):
    monkeypatch.delenv("XDNA_TORCH_COMPILE", raising=False)
    assert backends.compile_requested() is False
    monkeypatch.setenv("XDNA_TORCH_COMPILE", "1")
    assert backends.compile_requested() is True


def test_compile_defaults_off_and_an_explicit_bool_wins(monkeypatch):
    """None means "ask the environment"; an explicit bool always overrides it.
    Getting this backwards would make the env var silently fight a --no-compile
    intent, and the speedup claim on a bench row would be fiction."""
    seen = []
    monkeypatch.setattr(backends, "GpuBackend",
                        lambda spec, use_compile=False: (
                            seen.append(use_compile), FakeBackend(spec))[1])
    spec = models.REGISTRY["minilm"]

    monkeypatch.delenv("XDNA_TORCH_COMPILE", raising=False)
    backends.make_backend("gpu", spec)
    assert seen == [False]                       # default off with no env

    seen.clear()
    monkeypatch.setenv("XDNA_TORCH_COMPILE", "1")
    backends.make_backend("gpu", spec)
    assert seen == [True]                        # env gate drives the default

    seen.clear()
    backends.make_backend("gpu", spec, use_compile=False)
    assert seen == [False]                       # explicit False beats the env

    seen.clear()
    backends.make_backend("gpu", spec, use_compile=None)
    assert seen == [True]                        # None -> env again


def test_gpu_backend_forwards_compile_to_the_model_load(monkeypatch):
    """GpuBackend overrides __init__ for its availability gate; swallowing the
    kwarg there would make --compile a silent no-op on exactly the backend it
    targets. Assert the option reaches torch.compile with the reduce-overhead
    mode, which is what collapses the launches."""
    calls = []
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backends.torch, "compile",
                        lambda model, mode=None: calls.append(mode) or model)
    spec = models.REGISTRY["minilm"]
    import transformers

    class FakeModel:
        def __init__(self): self.config = None
        @classmethod
        def from_pretrained(cls, _id): return cls()
        def to(self, _arg): return self          # .to(dtype).to(device) chain
        def eval(self): return self

    monkeypatch.setattr(transformers, "AutoModel", FakeModel)
    eng = backends.GpuBackend(spec, use_compile=True)
    eng._load()                               # no HF download: the fake stands in
    assert calls == ["reduce-overhead"]


def _flag(subparser_flags, dest="use_compile"):
    """Find a declared CLI flag by dest, so a rename cannot pass unnoticed."""
    hits = [a for a in subparser_flags if a.dest == dest]
    return hits[0] if hits else None


def test_compile_flag_exists_on_embed_server_bench():
    p = cli.build_parser()
    subparsers = next(a for a in p._actions
                      if getattr(a, "choices", None) and "embed" in (a.choices or {}))
    for name in ("embed", "server", "bench"):
        assert _flag(subparsers.choices[name]._actions) is not None, name
    # default is None, not True: an unset flag means "ask the environment".
    assert p.parse_args(["embed", "hi"]).use_compile is None


def test_engine_pool_forwards_compile(monkeypatch):
    """A server is where --compile pays off; if the pool dropped the flag,
    /v1/models and any benchmark row from that server would describe a mode
    that never happened."""
    seen = []
    monkeypatch.setattr(server, "make_backend",
                        make_backend_fake(seen=seen))
    for uc, expect in ((True, True), (False, False), (None, False)):
        seen.clear()
        pool = server.EnginePool("minilm", "cpu", max_batch=8, window_ms=0.0,
                                use_compile=uc)
        pool.get("minilm", "cpu")
        assert seen[0] == {"use_compile": expect}, (uc, seen)
    # env gate reaches the pool when the caller passes nothing
    seen.clear()
    monkeypatch.setenv("XDNA_TORCH_COMPILE", "1")
    server.EnginePool("minilm", "cpu", max_batch=8, window_ms=0.0).get(
        "minilm", "cpu")
    assert seen[0] == {"use_compile": True}


def test_no_compile_flag_exists_and_wins_over_the_env_gate(monkeypatch):
    """--no-compile must be parseable AND must beat XDNA_TORCH_COMPILE.

    A deployment that pins the env var globally has no way to measure the eager
    path, or to bisect a regression where CUDA-graph replay is the suspect, unless
    the explicit False survives the env gate. BooleanOptionalAction is what
    declares both spellings in one action, so this asserts the spelling AND the
    precedence rather than trusting argparse defaults.
    """
    p = cli.build_parser()
    subparsers = next(a for a in p._actions
                      if getattr(a, "choices", None) and "embed" in (a.choices or {}))
    monkeypatch.setenv("XDNA_TORCH_COMPILE", "1")
    for name in ("embed", "server", "bench"):
        flags = subparsers.choices[name]._actions
        assert _flag(flags) is not None, name
        opts = {o for a in flags for o in a.option_strings}
        assert "--no-compile" in opts, f"{name} lacks --no-compile"
        assert p.parse_args([name, "--no-compile"]).use_compile is False, name
        # explicit False + env gate set -> the flag decides
        assert cli._compile_mode(p.parse_args([name, "--no-compile"])) is False, name
        assert cli._compile_mode(p.parse_args([name])) is True, f"{name} env gate"
        assert cli._compile_mode(p.parse_args([name, "--compile"])) is True, name


def test_models_endpoint_reports_compiled_mode(monkeypatch):
    """/v1/models must say which forward the server runs.

    A caller comparing two servers sees 2.7 ms vs 0.65 ms and cannot tell whether
    the difference is the mode, the batch or the machine unless the payload says.
    Asserted for all three tri-state inputs, because the pool collapses None ->
    eager and a payload that read the raw flag instead of pool.use_compile would
    report None.
    """
    monkeypatch.setattr(server, "make_backend", make_backend_fake())
    monkeypatch.setattr(server, "npu_available", lambda: False)
    monkeypatch.setattr(server, "gpu_available", lambda: True)
    for uc, expect in ((True, True), (False, False), (None, False)):
        pool = server.EnginePool("minilm", "cpu", max_batch=8, window_ms=0.0,
                                 use_compile=uc)
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0),
                                         server.make_handler(pool, 4096, 1024))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        conn.request("GET", "/v1/models")
        out = json.loads(conn.getresponse().read())
        conn.close()
        httpd.shutdown()
        httpd.server_close()
        pool.stop_all()
        assert all(m["compiled"] is expect for m in out["data"]), (uc, expect, out["data"][0])


def test_compile_flag_declares_only_the_positive_option():
    """`--compile` must be declared alone; `--no-compile` is DERIVED, not listed.

    BooleanOptionalAction synthesises the negative form from a single positive
    option. Writing both spellings works on Python 3.12 -- where it also
    synthesises a second negative, so the parser ends up advertising a bogus
    --no-no-compile -- but raises ValueError on 3.14, which the container and
    the Arch host both run, so `engine bench --help` dies at startup there.
    CI pins 3.12 and cannot see that break; this test can, on either version.
    """
    p = cli.build_parser()
    subparsers = next(a for a in p._actions
                      if getattr(a, "choices", None) and "embed" in (a.choices or {}))
    for name in ("embed", "server", "bench"):
        opts = [o for a in subparsers.choices[name]._actions
                if a.dest == "use_compile" for o in a.option_strings]
        assert opts.count("--compile") == 1, (name, opts)
        assert opts.count("--no-compile") == 1, (name, opts)
        assert "--no-no-compile" not in opts, (name, opts)
        # exactly one action carries the dest: two spellings hand-written means two
        assert len([a for a in subparsers.choices[name]._actions
                    if a.dest == "use_compile"]) == 1, name


# ─── qwen weights resolution (#70) ───────────────────────────────────────────
# serve/ is on sys.path for the engine; import the module that holds the resolver
# directly so the test does not need a device stack.
def test_qwen_weights_resolver_precedence(tmp_path, monkeypatch):
    """QWEN_WEIGHTS -> XDNA_HOME/weights/qwen3-0.6b -> HF cache (HF_HOME-aware).

    Three call sites used a hardcoded ~/.cache/huggingface glob, so the weights
    read as "not found" whenever XDNA_HOME or HF_HOME was relocated -- which is
    exactly what containers/npu-stack does. The resolver must honour both.
    """
    # Declared dependency, not an inherited one. A bare `import qwen_forward`
    # in a fresh interpreter fails ("No module named 'qwen_forward'" -- measured),
    # so this test resolves only because this module imports engine.backends at
    # line 20, which pulls the seam. Importing the seam here makes the need
    # visible at the use site instead of relying on module import order.
    from engine import _frozen_seam  # noqa: F401 -- side-effect import (performs the coupling)
    import qwen_forward as qf

    def touch(rel):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return str(p)

    env_file = touch("env/model.safetensors")
    local_file = touch("xdna/weights/qwen3-0.6b/model.safetensors")
    cache_file = touch("hf/hub/models--Qwen--Qwen3-Embedding-0.6B/"
                       "snapshots/abc123/model.safetensors")

    monkeypatch.setenv("QWEN_WEIGHTS", env_file)
    monkeypatch.setenv("XDNA_HOME", str(tmp_path / "xdna"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert qf.find_weights() == env_file, "explicit env must win"

    monkeypatch.delenv("QWEN_WEIGHTS")
    assert qf.find_weights() == local_file, "XDNA_HOME tree is next"

    monkeypatch.setenv("XDNA_HOME", str(tmp_path / "missing"))
    assert qf.find_weights() == cache_file, "falls through to HF_HOME cache"

    monkeypatch.setenv("XDNA_HOME", str(tmp_path / "missing"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
    with pytest.raises(RuntimeError, match="not found"):
        qf.find_weights()


# ─── compiled-NPU batch geometry (#81: one home for the fact) ───────────────

def test_compiled_m_has_one_home():
    """The batch/compiled-M fact may not be restated by any consumer (#81).

    Four literal 64s used to sit in four files with nothing relating them, so
    the CLI could coalesce a different batch than the adapters padded to.
    Guards, one per mechanism by which the fact could come back:

    1. textual: no consumer file may contain its own `= 64` assignment;
    2. structural: neither adapter carries a BATCH attribute any more -- the
       driver owns the loop, so a re-added attribute means a second loop;
    3. identity: the driver's batch DERIVES from the single source at call
       time (`NPU_COMPILED_M // spec.max_seq`, #227) -- the signature default
       is None, and None must mean the source-driven split, not a literal.

    `is` alone would NOT catch a restated literal: CPython caches small ints,
    so `x = 64` passes `x is b` against a computed 64. That is why guard 1 is
    textual.
    """
    b = npu_geometry.NPU_BATCH
    assert b == npu_geometry.NPU_COMPILED_M // npu_geometry.NPU_MAX_SEQ

    # consumers only: engine/npu_geometry.py is the single source (#166) and
    # legitimately writes `NPU_MAX_SEQ = 64`; the point is that no OTHER file
    # re-declares it (backends/server/cli import it).
    for path in ("engine/server.py", "engine/cli.py", "engine/backends.py"):
        code = "".join(ln for ln in open(path) if not ln.lstrip().startswith("#"))
        assert "= 64" not in code, f"{path} restates the batch literal"
    # and the source itself keeps exactly ONE such declaration
    src = open("engine/npu_geometry.py").read()
    decl = [ln for ln in src.splitlines()
            if not ln.lstrip().startswith("#") and "= 64" in ln]
    assert len(decl) == 1 and "NPU_MAX_SEQ" in decl[0], (
        f"single source must hold exactly one literal: {decl}")

    # the collapsed adapter and the family factories carry no batch constant
    assert not hasattr(backends.NpuModelAdapter, "BATCH"), (
        "adapter re-gains its own batch constant")
    for fam in (backends._bert384_family, backends._qwen_family):
        assert not hasattr(fam, "BATCH"), f"{fam.__name__} re-gains a batch constant"

    drv = inspect.signature(backends.embed_in_batches).parameters["batch"].default
    assert drv is None, "driver default must be None = derive from the source"
    assert server.DEFAULT_MAX_BATCH is b, "server default must read the source"

def test_npu_geometry_matches_measured_kernel_provenance():
    """The constants describe compiled artifacts, so they are pinned to the
    provenance recorded in the frozen backends (serve/qwen_backend.py:8,
    serve/bf16_backend.py:26 ROOTS), not to a preference. A change here means
    the kernels were recompiled at a different M -- that is a new design, and
    iron/designs/ must say so."""
    assert npu_geometry.NPU_COMPILED_M == 4096
    assert npu_geometry.NPU_MAX_SEQ == 64


def test_every_registered_npu_model_passes_geometry():
    """The whole point of #81: the registry is checked against the compiled
    geometry device-free, so a spec that cannot run is caught in CI rather than
    by an AssertionError inside frozen device code."""
    for s in models.REGISTRY.values():
        if s.npu:
            if s.pooling == "rerank":
                # cross-encoder geometry (#223): its own fill contract —
                # max_seq x 8 pairs must fill the compiled M exactly
                assert s.max_seq * 8 == npu_geometry.NPU_COMPILED_M, s.alias
                continue
            npu_geometry.check_npu_geometry(s)   # must not raise


def test_geometry_check_rejects_wrong_seq():
    # (#227) seq must DIVIDE the compiled M; 100 does not, 128 and 2048 do
    s = ModelSpec(alias="weird", hf_id="x", dim=384, max_seq=100,
                  pooling="mean", normalize=True, npu="bert384")
    with pytest.raises(RuntimeError, match="max_seq=100"):
        npu_geometry.check_npu_geometry(s)
    for seq in (128, 2048):
        npu_geometry.check_npu_geometry(
            ModelSpec(alias="split", hf_id="x", dim=384, max_seq=seq,
                      pooling="mean", normalize=True, npu="bert384"))


def test_npu_backend_checks_geometry_before_touching_a_kernel(monkeypatch):
    """Ordering matters: the cheap device-free check must fire before any NPU
    work, so a bad spec fails with the cause instead of a device error."""
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    s = ModelSpec(alias="weird", hf_id="x", dim=384, max_seq=100,
                  pooling="mean", normalize=True, npu="bert384")
    with pytest.raises(RuntimeError, match="does not.*divide"):
        backends.NpuBackend(s)


def test_geometry_check_passes_when_seq_matches(monkeypatch):
    """The other side of the same gate: a valid spec must get *past* the check,
    so the failure above is the geometry and not the gate itself."""
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    s = models.REGISTRY["minilm"]
    try:
        backends.NpuBackend(s)
    except RuntimeError as e:
        assert "compiled at M=4096" not in str(e), "valid spec blocked by the gate"


def test_geometry_gate_runs_after_the_kernels_guard(monkeypatch):
    """Ordering contract: an unregistered model (max_seq 512 from models.resolve)
    must still get the *kernels* diagnostic, not the geometry one -- the geometry
    complaint is meaningless for a model that has no kernels at all.
    Mutation probe: hoisting check_npu_geometry above the npu-is-None guard
    fails this test."""
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    spec = models.resolve("some/org-random-model")
    assert spec.max_seq != npu_geometry.NPU_MAX_SEQ, "test needs a seq-mismatched spec"
    with pytest.raises(RuntimeError, match="no compiled NPU kernels"):
        backends.NpuBackend(spec)


# ─── one home for device discovery (#82: engine consumes xdna_npu) ───────────

def test_engine_no_longer_hardcodes_a_device_node():
    """The two mirrored constants (backends.py's constant and cli.py's literal
    "mirror backends for cmd_info") are gone. A constant cannot answer "which
    node exists" or "is it usable", so it must not exist at all."""
    assert not hasattr(backends, "NPU_DEVICE_NODE")
    assert not hasattr(cli, "NPU_DEVICE_NODE")
    # no device path outside comments/docstrings, in either consumer
    for path in ("engine/backends.py", "engine/cli.py"):
        code = "".join(ln for ln in open(path) if not ln.lstrip().startswith("#"))
        assert '"/dev/accel/accel0"' not in code, f"hardcoded node in {path}"


def test_engine_delegates_discovery_to_xdna_npu(monkeypatch):
    """The seam is xdna_npu.ioctl.find_device_node: stubbing IT must change what
    engine reports. That is what makes it delegation rather than a copy -- and
    it only holds because engine reaches the function through the module."""
    import xdna_npu.ioctl as ioctl
    monkeypatch.setattr(ioctl, "find_device_node", lambda: "/dev/accel/accel3")
    assert backends.npu_device_node() == "/dev/accel/accel3"
    assert backends.npu_available() is True


def test_engine_reports_unusable_node_as_unavailable(monkeypatch):
    """The behaviour a constant could not express: a node that exists but is
    not read+writeable is NOT available (the driver would refuse it). The
    xdna_npu glob + os.access(R|W) semantics must survive into engine."""
    import xdna_npu.ioctl as ioctl
    monkeypatch.setattr(ioctl, "find_device_node", lambda: None)
    assert backends.npu_available() is False
    with pytest.raises(StackNotReadyError, match="no accessible NPU device node"):
        backends.NpuBackend(models.REGISTRY["minilm"])


def test_no_node_is_one_category_on_both_sides_of_the_boundary(monkeypatch):
    """Finding-7 pin (#101 review): 'no /dev/accel node' is ONE condition and
    must be ONE category everywhere. The engine gate (NpuBackend) and the
    ioctl query helpers must raise the SAME class -- stack-not-ready (run
    doctor/enable), not the device leaf (there is no driver to refuse
    anything). If one side drifts to NpuIoctlError/RuntimeError-different,
    a caller cannot branch on the category (#101's point)."""
    import xdna_npu.ioctl as ioctl
    monkeypatch.setattr(ioctl, "find_device_node", lambda: None)
    with pytest.raises(StackNotReadyError, match="no accessible"):
        ioctl.query_aie_metadata()
    with pytest.raises(StackNotReadyError, match="no accessible"):
        ioctl.query_firmware_version()
    with pytest.raises(StackNotReadyError, match="no accessible NPU device node"):
        backends.NpuBackend(models.REGISTRY["minilm"])


def test_backend_for_formats_diagnoses_and_propagates_bugs(monkeypatch, capsys):
    """_backend_for's boundary follows the taxonomy (#101): a taxonomy error
    (machine/device diagnosis) becomes the one-line `error:` + exit 1; a
    plain RuntimeError is a design/registry BUG (unknown adapter, bad
    geometry) and must propagate as the loud traceback it deserves -- the
    pre-#101 catch of bare RuntimeError formatted bugs as if they were
    diagnoses. Both directions pinned."""
    monkeypatch.setattr(cli, "make_backend",
                        lambda *a, **k: (_ for _ in ()).throw(
                            StackNotReadyError("no usable node")))
    with pytest.raises(SystemExit) as ei:
        cli._backend_for("cpu", models.REGISTRY["minilm"], use_compile=False)
    assert ei.value.code == 1
    assert "error: no usable node" in capsys.readouterr().err

    monkeypatch.setattr(cli, "make_backend",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("adapter 'nope' not implemented")))
    with pytest.raises(RuntimeError, match="adapter 'nope' not implemented"):
        cli._backend_for("cpu", models.REGISTRY["minilm"], use_compile=False)


def test_cmd_info_prints_the_discovered_node(capsys, monkeypatch, tmp_path):
    """Before #82 the line printed a constant regardless of what discovery found.
    The reported node and its perms must come from the same single result."""
    import xdna_npu.ioctl as ioctl
    real = tmp_path / "accel9"
    real.write_text("")          # stat-able stand-in for the device node
    monkeypatch.setattr(ioctl, "find_device_node", lambda: str(real))
    p = cli.build_parser()
    cli.cmd_info(p.parse_args(["info"]))
    out = capsys.readouterr().out
    assert str(real) in out, "reported node must be the discovered one"
    assert "perms" in out, "perms must come from the same node"


def test_cmd_info_without_a_device(capsys, monkeypatch):
    """Absence must be stated, not filled in with a guessed path."""
    import xdna_npu.ioctl as ioctl
    monkeypatch.setattr(ioctl, "find_device_node", lambda: None)
    p = cli.build_parser()
    cli.cmd_info(p.parse_args(["info"]))
    out = capsys.readouterr().out
    assert "none found" in out
    assert "/dev/accel/accel0" not in out, "no phantom path when nothing exists"


def test_cmd_info_survives_a_node_that_vanished(capsys, monkeypatch):
    """A node can disappear between discovery and the stat (driver/udev reload).
    `info` is a report: it must state the gap, not raise."""
    import xdna_npu.ioctl as ioctl
    monkeypatch.setattr(ioctl, "find_device_node",
                        lambda: "/proc/self/no-such-accel-node")
    p = cli.build_parser()
    cli.cmd_info(p.parse_args(["info"]))
    assert "unreadable" in capsys.readouterr().out


# ─── the NPU batching driver (#83: one loop, replaceable forward) ─────────────

class _FakeTok:
    """Records the chunks it was handed; pads to max_length like a real tokenizer."""
    def __init__(self):
        self.chunks = []

    def __call__(self, chunk, *, padding, truncation, max_length, return_tensors):
        assert padding == "max_length" and truncation and return_tensors == "np"
        self.chunks.append(list(chunk))
        n = len(chunk)
        ids = np.zeros((n, max_length), np.int64)
        mask = np.zeros((n, max_length), np.int64)
        for r, t in enumerate(chunk):
            ids[r, 0] = (len(t) % 7) + 1   # deterministic, text-dependent
            mask[r, :max(1, min(len(t), max_length))] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _FakeForward:
    """Stands in for a compiled-NPU forward: asserts the compiled shape and
    returns a value-identifiable matrix so slicing can be checked, not just size."""
    def __init__(self, batch):
        self.batch = batch
        self.shapes = []

    def __call__(self, ids, mask):
        self.shapes.append(ids.shape)
        assert ids.shape == (self.batch, 64), "forward must be handed the compiled M"
        assert ids.dtype == np.int64 and mask.dtype == np.int64
        # row r encodes r so a wrong slice is detectable by value
        return np.tile(np.arange(self.batch, dtype=np.float32)[:, None], (1, 4))


def _drv_spec(dim=4, max_seq=64):
    return ModelSpec(alias="fake", hf_id="x", dim=dim, max_seq=max_seq,
                     pooling="mean", normalize=True, npu="bert384")


def test_driver_pads_short_batch_to_compiled_m():
    """The core reason the loop exists: a short batch must be padded up to the
    compiled row count, because the xclbin is fixed at M rows."""
    tok, batch = _FakeTok(), 4
    fwd = _FakeForward(batch)
    out = backends.embed_in_batches(tok, fwd, _drv_spec(), ["a", "b"], batch=batch)
    assert fwd.shapes == [(4, 64)], f"forward got {fwd.shapes}"
    assert tok.chunks == [["a", "b", "", ""]], f"pad wrong: {tok.chunks}"
    assert out.shape == (2, 4), "caller sees only the rows it asked for"


def test_driver_chunks_across_boundaries():
    """Chunk boundaries: exactly batch, one over, and the tail."""
    batch = 4
    for n, expected_chunks in ((4, 1), (5, 2), (9, 3)):
        tok, fwd = _FakeTok(), _FakeForward(batch)
        out = backends.embed_in_batches(tok, fwd, _drv_spec(),
                                        [str(i) for i in range(n)], batch=batch)
        assert out.shape == (n, 4), (n, out.shape)
        assert len(tok.chunks) == expected_chunks, (n, tok.chunks)
        assert all(len(c) == batch for c in tok.chunks), \
            f"every chunk must be padded to {batch}: {[len(c) for c in tok.chunks]}"


def test_driver_slices_by_value_not_just_shape():
    """Row r of the fake forward carries the value r, so an off-by-one slice
    shows up as wrong numbers, not merely a wrong shape."""
    batch = 4
    fwd = _FakeForward(batch)
    texts = ["t0", "t1", "t2", "t3", "t4"]
    out = backends.embed_in_batches(_FakeTok(), fwd, _drv_spec(), texts, batch=batch)
    # first chunk: rows 0..3; second chunk is padded, only row 0 is real
    assert all(out[r, c] == r for r in range(4) for c in range(4)), out
    assert all(out[4, c] == 0 for c in range(4)), (
        f"tail row must be the padded chunk's row 0: {out[4]}")


def test_driver_honors_spec_max_seq_in_encoding():
    """max_length must come from the spec, not from NPU_MAX_SEQ. They agree
    today (check_npu_geometry enforces it), but the loop's contract is the
    spec, and the fake tokenizer records what it was asked."""
    seen = {}

    def tok(chunk, **kw):
        seen.update(kw)
        n, ml = len(chunk), kw["max_length"]
        return {"input_ids": np.ones((n, ml), np.int64),
                "attention_mask": np.ones((n, ml), np.int64)}

    spec = _drv_spec(dim=4, max_seq=64)
    backends.embed_in_batches(tok, _FakeForward(2), spec, ["x"], batch=2)
    assert seen["max_length"] == spec.max_seq == 64, seen
    assert seen["padding"] == "max_length" and seen["truncation"], seen


def test_driver_empty_input_never_calls_the_device():
    """Zero texts must not pay a device round trip (the old loop skipped the
    while-body, but nothing asserted the forward stayed untouched)."""
    fwd = _FakeForward(4)
    out = backends.embed_in_batches(_FakeTok(), fwd, _drv_spec(), [], batch=4)
    assert out.shape == (0, 4) and fwd.shapes == []


def test_the_family_seam_is_the_only_orchestration():
    """#166: the family seam is (tokenizer, forward) from a factory; the ONE
    NpuModelAdapter owns the load + embed_in_batches loop, and no family owns a
    loop of its own."""
    src = inspect.getsource(backends.NpuModelAdapter)
    assert "while i <" not in src, "NpuModelAdapter re-gains its own loop"
    assert "embed_in_batches" in src, "NpuModelAdapter must call the driver"
    for fam in (backends._bert384_family, backends._qwen_family):
        fsrc = inspect.getsource(fam)
        assert "while i <" not in fsrc, f"{fam.__name__} re-gains its own loop"
        assert "embed_in_batches" not in fsrc, f"{fam.__name__} must not drive batching"
        assert "return tok, forward" in fsrc or "return tok, run_forward" in fsrc, \
            f"{fam.__name__} must return (tokenizer, forward)"


def test_driver_matches_the_pre_refactor_loop_exactly():
    """The equivalence proof for #83, and it needs no hardware.

    The pre-refactor adapter loop, copied verbatim from git history (both
    adapters had the same one), run against the same fake tokenizer and forward
    as the driver. They must agree bit-for-bit on shape AND values for every
    text count - 0, 1, batch-1, batch, batch+1, 2*batch, and odd sizes -
    because the refactor changed WHO owns the loop, not what the loop does.
    """
    def old_loop(tok, model_forward, spec, texts, BATCH):
        # verbatim pre-#83 body (bert variant; qwen differed only in the call)
        out = np.zeros((len(texts), spec.dim), np.float32)
        i = 0
        while i < len(texts):
            chunk = list(texts[i:i + BATCH])
            if len(chunk) < BATCH:
                chunk += [""] * (BATCH - len(chunk))   # pad to compiled M
            enc = tok(chunk, padding="max_length", truncation=True,
                      max_length=spec.max_seq, return_tensors="np")
            ids = enc["input_ids"].astype(np.int64)
            mask = enc["attention_mask"].astype(np.int64)
            emb = model_forward(ids, mask)
            got = min(BATCH, len(texts) - i)
            out[i:i + got] = emb[:got]
            i += got
        return out

    spec = _drv_spec(dim=4, max_seq=64)
    for batch in (4, 8):
        for n in (0, 1, batch - 1, batch, batch + 1, 2 * batch, 2 * batch + 3):
            texts = [f"t{i}" for i in range(n)]
            f1, f2 = _FakeForward(batch), _FakeForward(batch)
            a = old_loop(_FakeTok(), f1, spec, texts, batch)
            b = backends.embed_in_batches(_FakeTok(), f2, spec, texts, batch=batch)
            assert a.shape == b.shape == (n, 4), (batch, n, a.shape, b.shape)
            assert np.array_equal(a, b), f"driver differs from the old loop at batch={batch} n={n}"
            assert f1.shapes == f2.shapes, "forward must see identical shapes"


# ─── the frozen serve/ seam (#85: one named mechanism, no hidden side effect) ─

def test_only_the_seam_touches_sys_path_for_serve():
    """engine/backends.py used to compute and insert the serve/ path itself, which
    made the coupling invisible at the use sites. Now exactly one module may do
    it, and every other engine file must go through it."""
    import pathlib
    engine = pathlib.Path(__file__).resolve().parent.parent / "engine"
    offenders = []
    for f in engine.glob("*.py"):
        if f.name == "_frozen_seam.py":
            continue
        for i, ln in enumerate(f.read_text().splitlines(), 1):
            if ln.lstrip().startswith("#"):
                continue
            code = ln.split("#")[0]
            if "sys.path" in code and "serve" in code:
                offenders.append(f"{f.name}:{i}: {code.strip()}")
            if re.search(r"\b_SERVE\b", code):
                offenders.append(f"{f.name}:{i}: _SERVE")
    assert not offenders, "sys.path surgery for serve/ outside the seam: " + \
        "; ".join(offenders)


def test_seam_is_idempotent_and_named():
    """Double import must not duplicate the path entry (the old shim guarded on
    `not in sys.path`; the seam keeps that and names the directory so the effect
    is assertable)."""
    from engine import _frozen_seam
    p = _frozen_seam.FROZEN_SERVE_DIR
    before = sys.path.count(p)
    importlib.reload(_frozen_seam)
    assert sys.path.count(p) == before == 1, sys.path.count(p)
    assert p.endswith(os.sep + "serve") or p.endswith("/serve"), p


def test_frozen_modules_resolve_through_the_seam():
    """The seam must make the frozen modules engine consumes *resolvable* (a
    find_spec hit inside the frozen dir) -- not importable here: bf16_backend and
    qwen_backend import pyxrt, which the CI/host python lacks. find_spec does not
    execute the module, so this stays device-free and XRT-free."""
    from engine import _frozen_seam
    for name in ("bf16_backend", "forward_bf16", "qwen_backend", "qwen_forward"):
        spec = importlib.util.find_spec(name)
        assert spec is not None, f"{name} not resolvable through the seam"
        assert spec.origin.startswith(_frozen_seam.FROZEN_SERVE_DIR), (
            name, spec.origin)


def test_backends_imports_the_seam_it_relies_on():
    """backends.py holds the frozen imports (bf16_backend, forward_bf16, ...),
    so IT must pull in the seam. Without that import the adapters raise
    ModuleNotFoundError only where the device stack exists, i.e. never in CI,
    so the pairing must be asserted rather than assumed.

    Mutation probe for this test: deleting the seam import from backends.py
    fails it (and nothing else -- the seam tests import the seam module
    themselves, which is exactly why this guard was added).
    """
    import pathlib
    src = (pathlib.Path(__file__).resolve().parent.parent / "engine" /
           "backends.py").read_text()
    assert "_frozen_seam" in src, "backends.py lost its seam import"
    for name in ("bf16_backend", "forward_bf16", "qwen_backend", "qwen_forward"):
        assert f"from {name} import" in src, f"expected frozen import of {name}"


# ─── #166: the NPU family seam (one adapter over (tokenizer, forward)) ───────

def test_one_npu_adapter_over_a_family_factory(monkeypatch):
    """The family seam is `(tokenizer, forward)`: a fake family drives the ONE
    NpuModelAdapter end-to-end with no device, and the family is built ONCE even
    when warmup() and embed() both run (the old interface said "call load(),
    then embed()" and embed() loaded again)."""
    spec = models.REGISTRY["minilm"]
    calls = []

    class FakeTok:
        def __call__(self, texts, **kw):
            return {"input_ids": np.zeros((len(texts), 4), np.int64),
                    "attention_mask": np.ones((len(texts), 4), np.int64)}

    def fake_family(s):
        calls.append(s.alias)
        return FakeTok(), lambda ids, mask: np.ones((len(ids), 384), np.float32)

    monkeypatch.setitem(backends._NPU_FAMILIES, "bert384", fake_family)
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    npu = backends.NpuBackend(spec)
    npu.warmup()                       # loads once
    out = npu.embed(["a", "b"])        # must NOT rebuild the family
    npu.embed(["c"])                   # nor on the next call
    assert out.shape == (2, 384)
    assert calls == ["minilm"], "the family must be built once per adapter"

    # the pre-#166 per-family adapter classes are gone: ONE adapter
    assert not hasattr(backends, "_Bert384Adapter")
    assert not hasattr(backends, "_QwenAdapter")
    assert not hasattr(backends, "_NpuAdapter")
    assert isinstance(npu._adapter, backends.NpuModelAdapter)


def test_the_fake_family_is_the_only_thing_a_new_model_supplies(monkeypatch):
    """Registering a new family is ONE function returning (tokenizer, forward);
    the adapter's embed path then runs through embed_in_batches (padded to the
    compiled batch, sliced back to the caller's rows)."""
    spec = models.REGISTRY["minilm"]
    seen = []

    class FakeTok:
        def __call__(self, texts, **kw):
            return {"input_ids": np.zeros((len(texts), 4), np.int64),
                    "attention_mask": np.ones((len(texts), 4), np.int64)}

    def fake_family(s):
        def forward(ids, mask):
            seen.append(ids.shape[0])
            return np.ones((ids.shape[0], 384), np.float32)
        return FakeTok(), forward

    monkeypatch.setitem(backends._NPU_FAMILIES, "bert384", fake_family)
    monkeypatch.setattr(backends, "npu_available", lambda: True)
    out = backends.NpuBackend(spec).embed(["only-one"])
    assert out.shape == (1, 384)
    assert seen == [npu_geometry.NPU_BATCH], (
        "the forward must be called once, padded to the compiled batch")


def test_auto_chosen_is_the_public_interface(monkeypatch):
    """#166: the CLI reports `auto-><backend>` through the public `chosen`
    property, not by reading a private `_last_choice`."""
    spec = models.REGISTRY["minilm"]
    monkeypatch.setattr(backends, "CpuBackend", lambda spec, **kw: FakeBackend(spec))
    monkeypatch.setattr(backends, "npu_available", lambda: False)
    monkeypatch.delenv("XDNA_DISABLE_GPU", raising=False)
    monkeypatch.setattr(backends.torch.cuda, "is_available", lambda: False)
    a = AutoBackend(spec)
    assert a.chosen == "cpu", "nothing calibrated yet -> cpu fallback"
    a.warmup()
    a.embed(["hi"])
    assert a.chosen == "cpu"
    assert not hasattr(a, "_last_choice"), "private attr must not be the interface"


def test_frozen_serve_imports_stay_in_backends_only():
    """ADR-0002 survives #166: the families moved (into functions) but every
    bare import of a frozen serve/ module in engine/ still sits in
    engine/backends.py -- the ONE consumer site -- and the sys.path shim is
    imported from engine/_frozen_seam.py in that same file only."""
    import ast
    from pathlib import Path
    frozen = {"bf16_backend", "forward_bf16", "qwen_backend", "qwen_forward",
              "fast_kernel"}
    importers, shim = {}, []
    for f in sorted(Path("engine").glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module in frozen:
                    importers.setdefault(f.name, []).append(node.module)
                for a in node.names:
                    if a.name == "_frozen_seam":
                        shim.append(f.name)
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in frozen:
                        importers.setdefault(f.name, []).append(a.name)
    assert set(importers) == {"backends.py"}, importers
    assert shim == ["backends.py"], shim


# ─── #207: production XDG boundary mapping into frozen serve/ ───────────────

def test_frozen_bf16_path_sync_maps_production_roots(monkeypatch):
    class M:
        _XDNA_HOME = "old"
        _GEMM_ROOT = "old"
        ROOTS = {4096: "old4096", 1024: "old1024"}
    monkeypatch.setattr(models, "XDNA_HOME", "/xdg/cache")
    monkeypatch.setattr(models, "gemms_root", lambda: "/xdg/gemms")
    m = M()
    backends._sync_frozen_bf16_paths(m)
    assert m._XDNA_HOME == "/xdg/cache" and m._GEMM_ROOT == "/xdg/gemms"
    assert m.ROOTS == {4096: "/xdg/gemms/minilm-gemms-bf16-M4096",
                       1024: "/xdg/gemms/minilm-gemms-bf16-M1024"}


def test_shared_bert384_backend_syncs_and_caches(monkeypatch):
    import sys
    import types
    fake = types.ModuleType("bf16_backend")
    fake.ROOTS = {4096: "old"}
    calls = []
    class B:
        def __init__(self):
            calls.append("built")
    fake.Bf16Backend = B
    monkeypatch.setitem(sys.modules, "bf16_backend", fake)
    monkeypatch.setattr(backends, "_BF16_SINGLETON", None)
    monkeypatch.setattr(models, "XDNA_HOME", "/xdg/cache")
    monkeypatch.setattr(models, "gemms_root", lambda: "/xdg/gemms")
    first = backends._shared_bert384_backend()
    second = backends._shared_bert384_backend()
    assert first is second and calls == ["built"]
    assert fake.ROOTS[4096] == "/xdg/gemms/minilm-gemms-bf16-M4096"


def test_resolve_qwen_weights_env_local_and_frozen_fallback(monkeypatch, tmp_path):
    spec = models.REGISTRY["qwen3-0.6b"]
    envf = tmp_path / "qwen.safetensors"
    envf.write_bytes(b"x")
    monkeypatch.setenv("QWEN_WEIGHTS", str(envf))
    assert backends._resolve_qwen_weights(spec) == str(envf)
    monkeypatch.delenv("QWEN_WEIGHTS")
    local = tmp_path / "local"
    local.mkdir()
    (local / "model.safetensors").write_bytes(b"x")
    spec2 = ModelSpec(alias="qwen3-0.6b", hf_id=spec.hf_id, dim=1024,
                      max_seq=64, pooling="last_token", normalize=True,
                      npu="qwen", weights_dir=str(local))
    assert backends._resolve_qwen_weights(spec2) == str(local / "model.safetensors")
    import sys
    import types
    fake = types.ModuleType("qwen_forward")
    fake.find_weights = lambda: "/frozen/hf/model.safetensors"
    monkeypatch.setitem(sys.modules, "qwen_forward", fake)
    spec3 = ModelSpec(alias="qwen3-0.6b", hf_id=spec.hf_id, dim=1024,
                      max_seq=64, pooling="last_token", normalize=True,
                      npu="qwen", weights_dir=None)
    monkeypatch.setattr(models, "XDNA_HOME", str(tmp_path / "empty"))
    assert backends._resolve_qwen_weights(spec3) == "/frozen/hf/model.safetensors"


def test_bert384_family_builds_from_resolved_weights(monkeypatch):
    import sys
    import types
    fake_forward = types.ModuleType("forward_bf16")
    fake_forward.build_bf16_model = lambda wdir, run, pooling: ("model", wdir, pooling)
    fake_forward.forward_bf16 = lambda model, ids, mask, run: ("forward", model, ids, mask)
    monkeypatch.setitem(sys.modules, "forward_bf16", fake_forward)
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda x: "tok")
    monkeypatch.setattr(backends, "_resolve_weights", lambda spec: "/w")
    class Run:
        run = staticmethod(lambda: None)
    monkeypatch.setattr(backends, "_shared_bert384_backend", lambda: Run())
    tok, fwd = backends._bert384_family(models.resolve("minilm"))
    assert tok == "tok" and fwd(1, 2) == ("forward", ("model", "/w", "mean"), 1, 2)


def test_qwen_family_builds_with_xdg_root_and_resolved_weights(monkeypatch, tmp_path):
    import sys
    import types
    qb = types.ModuleType("qwen_backend")
    qf = types.ModuleType("qwen_forward")
    class QwenBf16Backend:
        def run(self):
            return None
    qb.QwenBf16Backend = QwenBf16Backend
    qb.ROOT = "old"
    qf.forward = lambda model, ids, mask, run, weights: ("qwen", model, ids, mask)
    qf.load_model = lambda sp, run: ("model", sp)
    qf.load_weights = lambda sp: {"layers.0.self_attn.q_proj.weight": 1}
    qf.build_model = lambda raw, run: ("model", raw)
    # _shared_qwen reads the frozen architecture constants for reranker meta
    qf.H, qf.NL, qf.NQ, qf.NKV, qf.HD = 1024, 28, 16, 8, 128
    qf.EPS, qf.THETA = 1e-6, 1e6
    monkeypatch.setitem(sys.modules, "qwen_backend", qb)
    monkeypatch.setitem(sys.modules, "qwen_forward", qf)
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda x: "tok")
    monkeypatch.setattr(backends, "_resolve_qwen_weights", lambda spec: "/qw/model.safetensors")
    monkeypatch.setattr(models, "XDNA_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("XDNA_QWEN_ROOT", raising=False)
    s = backends._shared_qwen(models.resolve("qwen3-0.6b"))
    tok, fwd = backends._qwen_family(models.resolve("qwen3-0.6b"))
    assert tok == "tok"
    assert qb.ROOT == str(tmp_path / "xdg" / "iron" / "gemms" / "qwen-gemms-bf16")
    out = fwd(1, 2)
    assert out[0] == "qwen" and out[2:] == (1, 2)
    assert out[1] == ("model", {"layers.0.self_attn.q_proj.weight": 1})
    assert s.weights == {"layers.0.self_attn.q_proj.weight": 1}


def test_open_npu_kernel_delegates_to_fast_kernel(monkeypatch):
    import sys
    import types
    fk = types.ModuleType("fast_kernel")
    calls = []
    class K:
        def __init__(self, *a, **k):
            calls.append((a, k))
    fk.FastNpuKernel = K
    monkeypatch.setitem(sys.modules, "fast_kernel", fk)
    backends.open_npu_kernel("x", "i", 4096, 384, 384, "in", "out")
    assert calls and calls[0][0][:5] == ("x", "i", 4096, 384, 384)


def test_the_bert384_family_gains_the_three_zero_kernel_adds():
    """#222: arctic-embed-s / multi-qa-minilm / paraphrase-minilm-l12 share the
    same 384/1536 GEMM shapes -- registry entries only, no new xclbins. Each
    joins the family the way #176 did; prepare validates their configs."""
    for alias, hf, pooling in (
        ("arctic-embed-s", "Snowflake/snowflake-arctic-embed-s", "cls"),
        ("multi-qa-minilm", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
         "mean"),
        ("paraphrase-minilm-l12",
         "sentence-transformers/paraphrase-MiniLM-L12-v2", "mean"),
    ):
        s = models.REGISTRY[alias]
        assert (s.hf_id, s.dim, s.max_seq, s.pooling, s.npu) == (
            hf, 384, 64, pooling, "bert384"), alias


def test_granite_embedding_is_cpu_only_by_design():
    """#224: granite is a roberta — the padding_idx=2 position offset and the
    BPE tokenizer are not modeled by the generic BERT forward, so a NPU
    registration would compute wrong embeddings silently. It ships CPU-only."""
    s = models.REGISTRY["granite-embedding-125m"]
    assert (s.hf_id, s.dim, s.pooling, s.npu) == (
        "ibm-granite/granite-embedding-125m-english", 768, "cls", None)
    spec = models.resolve("granite-embedding-125m")
    assert spec.npu is None  # prepare reports cpu_only; embed uses the CPU path
