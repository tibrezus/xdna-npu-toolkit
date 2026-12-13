"""The architecture map must stay true (#100).

CONTEXT.md and docs/adr/*.md are what a reader uses to find code. Their citations
were verified once (#87) and then drifted unnoticed: the four env-var cites in
CONTEXT.md all pointed elsewhere, and 8 of 13 module LOC rows were stale -- a
wrong line number in prose is not a test failure, which is the definition of
silent drift. scripts/check_doc_citations.py makes them falsifiable.

Run through pytest, not as its own CI step: the `test` job already runs
`pytest -q tests`, so the check lands in CI without a new step (AGENTS.md:
audit for an equivalent home before adding one).
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_doc_citations.py"


def run_checker(*docs: str) -> subprocess.CompletedProcess:
    """Always run the checker from the repo root with ABSOLUTE doc paths, so
    neither the test nor the script depends on the caller's CWD. (Review finding
    6: a CWD-relative path made this fail whenever pytest ran from elsewhere.)
    """
    return subprocess.run(
        [sys.executable, str(CHECKER), *docs],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=ROOT,
    )


def test_architecture_docs_citations_resolve():
    """Every `file:line` must still hold what the prose claims, and every
    `file#token` must exist IN CODE. The checker's own report is the failure
    output, so the fix is the location it names."""
    assert CHECKER.is_file(), f"{CHECKER} missing -- the check cannot be skipped"
    r = run_checker()
    out = (r.stdout + r.stderr).strip()
    assert r.returncode == 0, f"stale architecture docs:\n{out}"
    assert "; 0 stale" in out, out


def _tmp_doc(tmp_path: Path, body: str) -> Path:
    doc = tmp_path / "PROBE.md"
    doc.write_text(body)
    return doc


def test_checker_detects_a_stale_line_citation(tmp_path):
    """Falsifiability: a doc citing line 1 for a symbol that lives at line 506
    must fail, naming both the symbol and what the line holds."""
    doc = _tmp_doc(
        tmp_path,
        "`XDNA_TORCH_COMPILE` (`engine/backends.py:1`) is the gate.\n",
    )
    r = run_checker(str(doc))
    assert r.returncode != 0, r.stdout + r.stderr
    assert "XDNA_TORCH_COMPILE" in r.stdout, r.stdout


def test_checker_detects_a_token_that_exists_only_in_prose(tmp_path):
    """Review finding 3: the `#token` form is the edit-SURVIVING form, so it must
    still resolve in CODE. A token invented in a comment, or a name that occurs
    only inside a comment, must not certify the citation."""
    doc = _tmp_doc(
        tmp_path,
        "`engine/backends.py#slowdown` is mentioned nowhere in code.\n",
    )
    r = run_checker(str(doc))
    assert r.returncode != 0, r.stdout + r.stderr
    assert "slowdown" in r.stdout, r.stdout


def test_checker_rejects_a_path_that_does_not_exist(tmp_path):
    """Review finding 2: an unconditional basename fallback resolved
    `site-packages/serve/x.py` and `totally/bogus/backends.py` to real files,
    so the checker certified pseudo-paths. A directory-qualified citation must
    exist as written; only a BARE basename gets a unique-match lookup."""
    doc = _tmp_doc(
        tmp_path,
        "`totally/bogus/backends.py:1` and `site-packages/serve/x.py:8`\n",
    )
    r = run_checker(str(doc))
    assert r.returncode != 0, r.stdout + r.stderr
    assert r.stdout.count("no such file") >= 2, r.stdout


def test_checker_reports_an_ambiguous_basename(tmp_path):
    """Review finding 1 (BLOCKER): operator precedence in resolve() returned
    `(None, "ambiguous: ...")` AS the path, so a bare `cli.py` silently resolved
    to something arbitrary and `cli.py:1` crashed with FileNotFoundError. A
    basename matching two modules is an ERROR, and the message must name both
    candidates so the doc can be fixed."""
    doc = _tmp_doc(tmp_path, "`cli.py:1`\n")
    r = run_checker(str(doc))
    assert r.returncode != 0, r.stdout + r.stderr
    assert "ambiguous" in r.stdout, r.stdout
    assert "engine/cli.py" in r.stdout and "xdna_npu/cli.py" in r.stdout, r.stdout
    assert "FileNotFoundError" not in r.stdout + r.stderr, "checker crashed"


def test_checker_detects_a_stale_loc_row(tmp_path):
    """The module table's LOC column is a claim too: 6 of 13 rows were stale."""
    doc = _tmp_doc(tmp_path, "| `engine/backends.py` | 549 | surface |\n")
    r = run_checker(str(doc))
    assert r.returncode != 0, r.stdout + r.stderr
    assert "LOC claimed 549" in r.stdout, r.stdout


def test_a_corrected_citation_passes(tmp_path):
    """The other half of falsifiability: the checker must PASS a corrected
    citation, else it is just always-failing noise."""
    doc = _tmp_doc(
        tmp_path,
        "`XDNA_TORCH_COMPILE` (`engine/backends.py#compile_requested`) is it\n",
    )
    r = run_checker(str(doc))
    assert r.returncode == 0, r.stdout + r.stderr
