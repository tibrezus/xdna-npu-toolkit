"""#177: the capability matrix is generated from xdna_npu/capabilities.py and
checked against the frozen records (the #177 analogue of check_doc_citations).

Device-free: reads the frozen record files from the repo.
"""
from __future__ import annotations

import sys
from pathlib import Path

from xdna_npu.capabilities import CAPABILITIES, render_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen_capability_matrix as gen  # noqa: E402 -- needs the path insert above


def test_every_capability_cites_a_line_that_exists_in_its_record():
    for c in CAPABILITIES:
        text = (ROOT / c.record).read_text(encoding="utf-8")
        assert c.evidence in text, (
            f"{c.id}: evidence {c.evidence!r} is not in {c.record}")


def test_capability_ids_are_unique_and_columns_are_filled():
    ids = [c.id for c in CAPABILITIES]
    assert len(ids) == len(set(ids))
    for c in CAPABILITIES:
        assert c.family and c.outcome and c.record and c.evidence, c.id


def test_the_matrix_file_equals_the_generator_output():
    on_disk = (ROOT / "docs" / "capability-matrix.md").read_text(encoding="utf-8")
    assert on_disk == render_matrix(), (
        "docs/capability-matrix.md is stale; run scripts/gen_capability_matrix.py")


def test_every_capability_has_a_matrix_row():
    matrix = render_matrix()
    for c in CAPABILITIES:
        assert f"| `{c.id}` | {c.family} | {c.outcome} |" in matrix, c.id


def test_generator_check_mode_is_green_on_the_checked_in_file(capsys):
    assert gen.main(["--check"]) == 0
    assert "up to date" in capsys.readouterr().out


def test_generator_check_mode_fails_on_drift(tmp_path, monkeypatch, capsys):
    stale = tmp_path / "capability-matrix.md"
    stale.write_text("# drifted\n", encoding="utf-8")
    monkeypatch.setattr(gen, "OUT", stale)
    assert gen.main(["--check"]) == 1
    assert "is stale" in capsys.readouterr().out
    assert gen.main([]) == 0                  # write mode repairs it
    assert stale.read_text(encoding="utf-8") == render_matrix()
    assert gen.main(["--check"]) == 0
