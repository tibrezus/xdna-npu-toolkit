"""Suite-wide safety fixtures.

`xdna_npu/enable.py` re-execs the process under sudo when `geteuid() != 0` -- the
single `os.execvp` call in `_ensure_root`, which RETURNS EARLY for root. Before
#102 the guard against that lived in
`tests/test_runner_enable.py` as a module-local autouse fixture, so it only
protected that one file. A test anywhere else that reached `enable()` while
`geteuid() == 0` (common on container-based CI runners) would call the real
`os.execvp`, replacing the pytest process with

    sudo -E python -m xdna_npu enable

which writes to /etc and then blocks on a sudo password prompt until the CI
job times out. The failure signature would have been "CI hung", never
"a test wrote to /etc", so the bug was invisible in its own symptom.

The guard therefore belongs in conftest.py, where it applies to every module.
"""

import os

import pytest


@pytest.fixture(autouse=True)
def _never_exec(monkeypatch):
    """Turn any re-exec attempt into a loud failure.

    Tests that simulate root depend on production's root gate to keep them
    from exec'ing; a broken gate must therefore FAIL the suite, not hang it.
    Covers every exec* variant, so a future move from execvp to e.g. execv
    cannot slip past the guard.
    """

    def boom(*args):
        raise AssertionError(f"production code attempted a re-exec: {args}")

    monkeypatch.setattr(os, "execvp", boom)
    monkeypatch.setattr(os, "execv", boom)
    monkeypatch.setattr(os, "execve", boom)
    # execvp / execv / execve are the ONLY exec* forms Python's os module has
    # (measured on 3.12: hasattr(os, "fexecv") / "fexecve" are both False -- fexecve
    # is a C library function, not exposed). Patching nonexistent names with
    # raising=False would INVENT them on `os`, which is what made the "every
    # exec form" test unfalsifiable for those two (#105 review finding 1).
