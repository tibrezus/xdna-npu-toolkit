"""#180: the machine-readable bench report (`xdna-embed bench --json --verify`).

Device-free: a fake backend returns fixed vectors and the timing loop runs
against it; the JSON schema is pinned to EXACT keys.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from engine import bench, cli as ecli
from engine.models import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
ROW_KEYS = {
    "tag", "batch", "ms_per_text", "ms_per_batch", "dim", "unavailable",
    "samples", "min_ms_per_batch", "median_ms_per_batch", "max_ms_per_batch",
    "compiled", "verify_cos_min", "verify_texts",
}


class FakeEng:
    name = "fake"

    def __init__(self, spec, vec=None):
        self.dim = spec.dim
        self._vec = vec

    def warmup(self):
        pass

    def embed(self, texts):
        v = np.ones((len(texts), self.dim), np.float32) / np.sqrt(self.dim)
        if self._vec == "b":
            v = np.zeros((len(texts), self.dim), np.float32)
            v[:, 0] = 1.0
        return v


def _factory(vec=None):
    return lambda b, spec, **kw: FakeEng(spec, vec=None if b == "cpu" else vec)


def test_measure_records_samples_and_spread():
    spec = REGISTRY["minilm"]
    rows = bench.measure(_factory(), "cpu", spec, [2])
    row = rows[0]
    assert row.batch == 2 and row.samples >= 3
    assert row.ms_per_batch == row.min_ms_per_batch
    assert row.min_ms_per_batch <= row.median_ms_per_batch <= row.max_ms_per_batch
    assert row.compiled is False and row.verify_cos_min is None
    compiled_rows = bench.measure(_factory(), "cpu", spec, [2], compiled=True)
    assert compiled_rows[0].compiled is True
    assert compiled_rows[0].tag.endswith("+compiled")


def test_measure_verify_computes_cos_against_cpu():
    spec = REGISTRY["minilm"]
    rows = bench.measure(_factory(), "gpu", spec, [2], verify=True)
    assert rows[0].verify_texts == len(bench.VERIFY_TEXTS) == 4
    assert abs(rows[0].verify_cos_min - 1.0) < 1e-6, "identical vectors -> cos 1"
    rows = bench.measure(_factory(vec="b"), "gpu", spec, [2], verify=True)
    # gpu returns the e1 axis, cpu the uniform unit vector: cos = 1/sqrt(dim)
    assert abs(rows[0].verify_cos_min - 1 / np.sqrt(spec.dim)) < 1e-6


def test_measure_verify_failure_becomes_the_unavailable_row(monkeypatch):
    """A CPU reference that cannot load is reported in the existing unavailable
    row (reason preserved) — no new catch-all site was added."""

    def factory(b, spec, **kw):
        if b == "cpu":
            raise RuntimeError("no cpu reference")
        return FakeEng(spec)

    rows = bench.measure(factory, "gpu", REGISTRY["minilm"], [2], verify=True)
    assert len(rows) == 1 and rows[0].tag == "gpu"
    assert "no cpu reference" in rows[0].unavailable


def test_cosine_edge_cases():
    assert bench.cosine([1, 0], [0, 1]) == 0.0
    assert bench.cosine([0, 0], [1, 0]) == 0.0
    assert abs(bench.cosine([1, 1], [2, 2]) - 1.0) < 1e-12


def test_report_schema_is_pinned_to_exact_keys():
    spec = REGISTRY["minilm"]
    rows = bench.measure(_factory(), "cpu", spec, [2], verify=True)
    doc = bench.report(spec, rows, "cpu", [2], compiled=False, verify=True)
    assert set(doc) == {"schema", "model", "request", "notes", "rows"}
    assert doc["schema"] == "xdna-embed-bench/1"
    assert set(doc["model"]) == {"alias", "hf_id", "dim", "pooling"}
    assert set(doc["request"]) == {"backend", "sizes", "compiled", "verify"}
    assert doc["model"]["alias"] == "minilm" and doc["model"]["dim"] == 384
    assert doc["request"] == {"backend": "cpu", "sizes": [2], "compiled": False,
                              "verify": True}
    assert any("ONE session" in n for n in doc["notes"])
    assert set(doc["rows"][0]) == ROW_KEYS
    assert json.loads(json.dumps(doc)) == doc, "JSON round-trips losslessly"


def test_bench_row_json_protocol_carries_the_new_fields_and_defaults_old():
    row = bench.BenchRow(tag="cpu", batch=2, ms_per_text=1.0, ms_per_batch=2.0,
                         dim=384, samples=5, min_ms_per_batch=2.0,
                         median_ms_per_batch=2.5, max_ms_per_batch=3.0,
                         compiled=True, verify_cos_min=0.999, verify_texts=4)
    back = bench.rows_from_json(bench.rows_to_json([row]))[0]
    assert back == row
    legacy = bench.rows_from_json('{"tag": "cpu", "batch": 1}')[0]
    assert legacy.samples == 0 and legacy.compiled is False
    assert legacy.verify_cos_min is None


def test_cli_bench_json_and_verify_emit_one_document(capsys, monkeypatch):
    monkeypatch.setattr(ecli, "make_backend", _factory())
    rc, out, err = _run(capsys, ["bench", "-m", "minilm", "-b", "cpu",
                                 "--sizes", "2", "--json", "--verify"])
    assert rc == 0
    assert out.startswith("{"), "stdout in JSON mode is the one document"
    assert "xdna-embed" not in err, "no banner on stderr in JSON mode"
    doc = json.loads(out)
    assert doc["schema"] == "xdna-embed-bench/1"
    assert doc["request"]["verify"] is True
    assert len(doc["rows"]) == 1 and doc["rows"][0]["verify_texts"] == 4
    assert abs(doc["rows"][0]["verify_cos_min"] - 1.0) < 1e-6
    assert "verify cpu: cos_min=" in err


def test_cli_bench_json_child_passes_verify_flag(monkeypatch):
    seen = []

    def fake_run(model, backend, sizes_csv, compiled=False, verify=False):
        seen.append(verify)
        return [bench.BenchRow(tag=backend, batch=1, ms_per_text=1.0,
                               ms_per_batch=1.0, dim=384)]

    monkeypatch.setattr(bench, "run_subprocess", fake_run)
    assert ecli.main(["bench", "-m", "minilm", "-b", "all", "--sizes", "1",
                      "--json", "--verify"]) in (0, None)
    assert seen and all(v is True for v in seen)


def test_run_subprocess_passes_the_verify_flag_to_the_child(monkeypatch):
    seen = []

    class Done:
        returncode = 0
        stdout = bench.rows_to_json([bench.BenchRow(tag="cpu", batch=1,
                                                    samples=1)]) + "\n"
        stderr = ""

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return Done()

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    bench.run_subprocess("minilm", "cpu", "1", verify=True)
    assert "--verify" in seen[0]
    bench.run_subprocess("minilm", "cpu", "1", verify=False)
    assert "--verify" not in seen[1]


def test_issue_template_names_the_report_command():
    tpl = (ROOT / ".github" / "ISSUE_TEMPLATE" / "benchmark-report.md").read_text(
        encoding="utf-8")
    assert "xdna-embed bench" in tpl and "--json --verify" in tpl
    assert "xdna-embed-bench/1" in tpl
    assert "cross-session" in tpl


def _run(capsys, argv):
    try:
        rc = ecli.main(argv)
    except SystemExit as e:  # argparse errors / --help
        rc = e.code
    cap = capsys.readouterr()
    return 0 if rc is None else rc, cap.out, cap.err
