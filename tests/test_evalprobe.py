"""engine/evalprobe.py — the fixed-probe-set NPU-vs-CPU ritual (#222).

All tests inject `make`, so no test needs torch, weights, or the device:
the math and the report contract are what this module owns.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from engine import evalprobe, models


def test_probe_set_is_deterministic_and_usable():
    """The ritual's value is comparability across runs: the probe set must be
    non-trivial, unique, and a module constant (two imports agree)."""
    assert len(evalprobe.PROBES) >= 8
    assert len(set(evalprobe.PROBES)) == len(evalprobe.PROBES)
    assert all(p.strip() for p in evalprobe.PROBES)
    import importlib
    assert importlib.reload(evalprobe).PROBES == evalprobe.PROBES


def _fake_make(npu_matrix, cpu_matrix):
    class _B:
        def __init__(self, m):
            self._m = m

        def embed(self, texts):
            assert len(texts) == len(evalprobe.PROBES)
            return self._m

    def make(name):
        return _B(npu_matrix if name == "npu" else cpu_matrix)
    return make


def test_identical_backends_score_one():
    rng = np.random.default_rng(7)
    m = rng.normal(size=(len(evalprobe.PROBES), 384)).astype(np.float32)
    row = evalprobe.eval_model(models.REGISTRY["minilm"], make=_fake_make(m, m))
    assert row["min_cos"] == pytest.approx(1.0)
    assert row["mean_cos"] == pytest.approx(1.0)
    assert row["alias"] == "minilm" and row["dim"] == 384 and row["n"] == len(evalprobe.PROBES)


def test_orthogonal_backends_score_zero_and_fail_the_bar():
    n = len(evalprobe.PROBES)
    a = np.zeros((n, 4), np.float32)
    a[:, 0] = 1.0
    b = np.zeros((n, 4), np.float32)
    b[:, 1] = 1.0
    row = evalprobe.eval_model(models.REGISTRY["minilm"], make=_fake_make(a, b))
    assert row["min_cos"] == 0.0


def test_zero_vector_scores_zero_not_nan():
    n = len(evalprobe.PROBES)
    a = np.ones((n, 4), np.float32)
    b = np.zeros((n, 4), np.float32)
    row = evalprobe.eval_model(models.REGISTRY["minilm"], make=_fake_make(a, b))
    assert row["min_cos"] == 0.0 and not np.isnan(row["mean_cos"])


def test_disagreeing_backend_shapes_are_a_loud_error():
    n = len(evalprobe.PROBES)
    a = np.ones((n, 4), np.float32)
    b = np.ones((n + 1, 4), np.float32)
    with pytest.raises(RuntimeError, match="shapes disagree"):
        evalprobe.eval_model(models.REGISTRY["minilm"], make=_fake_make(a, b))


def test_main_exit_codes_json_and_skip(tmp_path, monkeypatch, capsys):
    good = {"alias": "minilm", "hf_id": "h", "dim": 384,
            "n": len(evalprobe.PROBES), "min_cos": 0.9995, "mean_cos": 0.9999}
    bad = dict(good, alias="arctic-embed-s", min_cos=0.99)
    monkeypatch.setattr(evalprobe, "eval_model",
                        lambda spec, probes=evalprobe.PROBES, make=None: good
                        if spec.alias == "minilm" else bad)
    out = tmp_path / "eval.json"
    rc = evalprobe.main(["-m", "minilm,arctic-embed-s,cpu-only-thing",
                         "--json", str(out)])
    assert rc == 1  # one model below the bar
    lines = capsys.readouterr().out.splitlines()
    assert "minilm: min_cos=0.999500" in lines[0] and "PASS" in lines[0]
    assert "arctic-embed-s" in lines[1] and "FAIL" in lines[1]
    assert any("cpu-only-thing: SKIP" in ln for ln in lines)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == evalprobe.SCHEMA
    assert report["min_cos_threshold"] == evalprobe.MIN_COS
    assert report["probes"] == len(evalprobe.PROBES)
    assert [r["alias"] for r in report["results"]] == ["minilm", "arctic-embed-s"]


def test_main_passes_when_all_models_clear_the_bar(monkeypatch):
    monkeypatch.setattr(evalprobe, "eval_model",
                        lambda spec, probes=evalprobe.PROBES, make=None: {
                            "alias": spec.alias, "hf_id": spec.hf_id,
                            "dim": 384, "n": len(evalprobe.PROBES),
                            "min_cos": 0.99995, "mean_cos": 0.99999})
    assert evalprobe.main(["-m", "minilm,arctic-embed-s"]) == 0


def test_main_threshold_flag_is_honoured(monkeypatch):
    monkeypatch.setattr(evalprobe, "eval_model",
                        lambda spec, probes=evalprobe.PROBES, make=None: {
                            "alias": spec.alias, "hf_id": spec.hf_id,
                            "dim": 384, "n": 10,
                            "min_cos": 0.999, "mean_cos": 0.999})
    assert evalprobe.main(["-m", "minilm", "--min-cos", "0.9995"]) == 1
    assert evalprobe.main(["-m", "minilm", "--min-cos", "0.998"]) == 0


def test_default_bar_is_the_measured_family_floor():
    """The bar is a measurement, not an aspiration (#222): the published
    family floor on PROBES was 0.998163 (paraphrase-minilm-l12, container
    run recorded in engine/README.md) -- truncated down to 0.998. If a future
    change raises MIN_COS, it must re-measure and update the table first."""
    assert evalprobe.MIN_COS == 0.998


def test_default_make_resolves_through_engine_backends(monkeypatch):
    """make=None is the production wiring: it must reach
    engine.backends.make_backend (the real two-backend contract), pinned here
    with a stub so no device is needed (#222)."""
    import engine.backends as backends

    seen = []

    def fake_make_backend(backend, spec, use_compile=None):
        seen.append(backend)
        m = np.ones((len(evalprobe.PROBES), 4), np.float32)
        return _fake_make(m, m)(backend)

    monkeypatch.setattr(backends, "make_backend", fake_make_backend)
    row = evalprobe.eval_model(models.REGISTRY["minilm"], make=None)
    assert seen == ["npu", "cpu"]
    assert row["min_cos"] == pytest.approx(1.0)


def test_main_skips_empty_model_segments(monkeypatch):
    monkeypatch.setattr(evalprobe, "eval_model", lambda spec, probes=evalprobe.PROBES, make=None: {
        "alias": spec.alias, "hf_id": spec.hf_id, "dim": 384, "n": 10,
        "min_cos": 0.9995, "mean_cos": 0.9999})
    assert evalprobe.main(["-m", "minilm,,,"]) == 0  # empty segments skipped


def test_dunder_main_entry_point_runs_main(monkeypatch, capsys):
    """`python -m engine.evalprobe` must reach main() and honour its exit."""
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["engine.evalprobe", "-m", "not-a-model"])
    with pytest.raises(SystemExit) as ei:
        runpy.run_module("engine.evalprobe", run_name="__main__")
    assert ei.value.code == 0
    assert "not-a-model: SKIP" in capsys.readouterr().out
