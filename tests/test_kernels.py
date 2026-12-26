"""#21: the measured kernel library manifest.

Device-free: the manifest's evidence substrings are checked against the frozen
records, the generated docs must equal the generator output, and artifact
verification is exercised on synthetic build trees.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from xdna_npu.kernels import (
    ARTIFACTS,
    KERNELS,
    SCHEMA,
    check_evidence,
    manifest,
    manifest_json,
    render_library,
    verify_artifacts,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen_kernel_manifest as gen  # noqa: E402 -- needs the path insert above


def test_every_kernel_entry_matches_its_record_evidence():
    assert check_evidence(ROOT) == []


def test_kernel_entries_are_complete_and_unique():
    ids = [k.id for k in KERNELS]
    assert len(ids) == len(set(ids)) and ids
    for k in KERNELS:
        assert k.status in ("adopted", "measured", "measured-not-adopted")
        assert k.cos and k.rate and k.shape and k.dtype and k.kind
        assert k.record.startswith("iron/results/") and k.record.endswith(".md")
        assert k.evidence, k.id
        # cos fields carry a parseable cosine where a kernel was verified
        first = k.cos.split()[0]
        if first[0].isdigit():
            assert 0.0 <= float(first) <= 1.0, k.id


def test_check_evidence_reports_every_kind_of_drift(tmp_path, monkeypatch):
    import xdna_npu.kernels as km
    rec = tmp_path / "iron" / "results" / "r.md"
    rec.parent.mkdir(parents=True)
    rec.write_text("GOOD EVIDENCE\n", encoding="utf-8")

    def k(kid, **kw):
        base = dict(id=kid, kind="k", shape="s", dtype="bf16", rate="r",
                    cos="0.999", status="measured", record="iron/results/r.md",
                    evidence=("GOOD EVIDENCE",))
        base.update(kw)
        return km.KernelRecord(**base)

    monkeypatch.setattr(km, "KERNELS", (
        k("ok"),
        k("ok", status="weird"),
        k("empty", kind=" "),
        k("noev", evidence=()),
        k("missing", record="iron/results/nope.md"),
        k("mismatch", evidence=("NOT THERE",)),
    ))
    probs = km.check_evidence(tmp_path)
    text = "\n".join(probs)
    assert "duplicate kernel id ok" in text
    assert "status 'weird' not in" in text
    assert "empty ' '" in text
    assert "no evidence substring" in text
    assert "record missing: iron/results/nope.md" in text
    assert "evidence 'NOT THERE' not found" in text


def test_the_manifest_has_the_required_per_kernel_fields():
    doc = manifest()
    assert doc["schema"] == SCHEMA
    assert set(doc) == {"schema", "kernels", "artifacts", "published"}
    for row in doc["kernels"]:
        assert {"id", "kind", "shape", "dtype", "rate", "cos", "status",
                "record", "evidence"} <= set(row)
        assert isinstance(row["evidence"], list) and row["evidence"]
    assert json.loads(manifest_json()) == doc
    assert "reachable (HTTP 200" in doc["published"]["status"]
    assert "404" not in doc["published"]["status"]


def test_artifacts_are_pinned_and_verifiable(tmp_path):
    assert ARTIFACTS
    for a in ARTIFACTS:
        assert len(a.sha256) == 64 and int(a.sha256, 16) >= 0
        assert a.size_bytes > 1000 and a.path.endswith(".xclbin")
        assert a.family in a.path
    # matching tree
    for a in ARTIFACTS:
        f = tmp_path / a.path
        f.parent.mkdir(parents=True, exist_ok=True)
        data = b"x" * a.size_bytes
        f.write_bytes(data)
        a2 = type(a)(path=a.path, family=a.family, builder=a.builder,
                     size_bytes=a.size_bytes,
                     sha256=hashlib.sha256(data).hexdigest())
        assert not verify_artifacts(tmp_path, (a2,))
    # wrong bytes, wrong size, missing file
    a = ARTIFACTS[0]
    bad = tmp_path / "bad"
    (bad / a.path).parent.mkdir(parents=True, exist_ok=True)
    (bad / a.path).write_bytes(b"y" * a.size_bytes)
    probs = verify_artifacts(bad, (a,))
    assert any("sha256" in p for p in probs)
    (bad / a.path).write_bytes(b"short")
    probs = verify_artifacts(bad, (a,))
    assert any("size" in p for p in probs) and any("sha256" in p for p in probs)
    probs = verify_artifacts(bad / "nowhere", (a,))
    assert probs == [f"missing artifact: {a.path}"]


def test_generated_docs_equal_the_generator_output():
    assert (ROOT / "docs" / "kernel-library.md").read_text(encoding="utf-8") == render_library()
    assert (ROOT / "docs" / "kernel-manifest.json").read_text(encoding="utf-8") == manifest_json()
    md = render_library()
    for k in KERNELS:
        assert f"| `{k.id}` | {k.kind} |" in md, k.id
    for a in ARTIFACTS:
        assert f"`{a.path}`" in md and a.sha256 in md
    assert "reachable (HTTP 200" in md
    assert "not reachable (HTTP 404" not in md


def test_module_scope_states_the_measured_16_core_and_reachable_repo():
    import xdna_npu.kernels as km
    doc = km.__doc__ or ""
    assert "216.0 GOP/s" in doc
    assert "144.6 ms/1024 units" in doc
    assert "HTTP 200" in doc
    assert "NOT built" not in doc


def test_generator_check_mode_detects_drift_for_both_files(tmp_path, monkeypatch, capsys):
    assert gen.main(["--check"]) == 0
    assert "up to date" in capsys.readouterr().out
    md = tmp_path / "lib.md"
    js = tmp_path / "lib.json"
    md.write_text("drift\n", encoding="utf-8")
    js.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(gen, "OUT_MD", md)
    monkeypatch.setattr(gen, "OUT_JSON", js)
    assert gen.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert "is stale" in out
    assert gen.main([]) == 0                 # write mode repairs both
    assert md.read_text(encoding="utf-8") == render_library()
    assert js.read_text(encoding="utf-8") == manifest_json()
    assert gen.main(["--check"]) == 0
    # JSON-only drift must also fail check mode (md left fresh)
    md.write_text(render_library(), encoding="utf-8")
    js.write_text("{}\n", encoding="utf-8")
    capsys.readouterr()
    assert gen.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert str(js) in out and "stale" in out


def test_verify_dir_cli_reports_match_and_mismatch(tmp_path, capsys):
    for a in ARTIFACTS:
        f = tmp_path / a.path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * a.size_bytes)
    assert gen.main(["--verify-dir", str(tmp_path)]) == 1
    assert "sha256" in capsys.readouterr().out
    assert gen.main(["--verify-dir", str(tmp_path / "empty")]) == 1
    assert "missing artifact" in capsys.readouterr().out
    assert gen.main(["--verify-dir"]) == 2
