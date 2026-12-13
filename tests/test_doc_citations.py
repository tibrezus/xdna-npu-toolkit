"""The architecture map must stay true (#100).

CONTEXT.md and docs/adr/*.md are what a reader uses to find code. Their citations
were verified once (#87) and then drifted unnoticed: the four env-var cites in
CONTEXT.md all pointed elsewhere, and 8 of 13 module LOC rows were stale -- a
wrong line number in prose is not a test failure, which is the definition of
silent drift. scripts/check_doc_citations.py makes them falsifiable.

Deliberately run through pytest rather than as its own CI step: the `test` job
already runs `pytest -q tests`, so the check lands in CI without a new job
(AGENTS.md: audit for an equivalent home before adding one).
"""

import subprocess
import sys

CHECKER = "scripts/check_doc_citations.py"


def test_architecture_docs_citations_resolve():
    """Every `file:line` in the docs must still hold what the prose claims,
    and every `file#token` must exist. Failure output is the checker's own
    report, verbatim, so the fix is the reported location -- not a guess.
    """
    r = subprocess.run(
        [sys.executable, CHECKER],
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = (r.stdout + r.stderr).strip()
    assert r.returncode == 0, f"{CHECKER} reported stale docs:\n{out}"
    assert "resolve in" in out, out


def test_checker_detects_a_stale_citation():
    """The check must be falsifiable, not a pass-through. Feed it a doc that
    cites a line the named symbol is not on: it must exit non-zero and say
    which citation, and the same doc with a corrected `#token` cite must pass.

    Without this, a checker bug that always returns 0 would certify the docs
    forever -- the same "a test that cannot tell correct from broken" standard
    the mutation probes apply to production code.
    """
    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        doc = pathlib.Path(td) / "DOC.md"
        # `XDNA_TORCH_COMPILE` lives at engine/backends.py:506; cite line 1.
        # The repo-rooted path resolves from the checker's index even though
        # this doc lives in a tmpdir -- that is what makes the probe honest.
        doc.write_text(
            "`XDNA_TORCH_COMPILE` (`../../engine/backends.py:1`) is the gate.\n"
        )
        bad = subprocess.run(
            [sys.executable, CHECKER, str(doc)],
            capture_output=True, text=True, timeout=120,
        )
        assert bad.returncode != 0, bad.stdout + bad.stderr
        assert "XDNA_TORCH_COMPILE" in bad.stdout, bad.stdout

        doc.write_text(
            "`XDNA_TORCH_COMPILE` (`../../engine/backends.py#compile_requested`) "
            "is the gate.\n"
        )
        good = subprocess.run(
            [sys.executable, CHECKER, str(doc)],
            capture_output=True, text=True, timeout=120,
        )
        assert good.returncode == 0, good.stdout + good.stderr
