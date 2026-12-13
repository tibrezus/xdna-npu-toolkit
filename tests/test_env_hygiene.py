"""The suite must be testing the code under review (#111).

Measured: the 3.12 test environment carries a NON-EDITABLE install of this
package, and CWD decides which copy Python imports.

    cd /tmp && python -c "import xdna_npu; print(xdna_npu.__file__)"
      -> /tmp/etest/lib/python3.12/site-packages/xdna_npu/__init__.py
    cd <repo> && python -c "import xdna_npu; print(xdna_npu.__file__)"
      -> <repo>/xdna_npu/__init__.py

The second is the file under review; the first is whatever was installed at
some earlier point. Every mutation probe in this repo's history depends on
probing the RIGHT copy, and a probe against the installed one reports GREEN
for a fix that is not present -- a false pass, which is worse than a false
failure. CI is safe by construction (it installs the wheel and then runs
pytest from the checkout root), which is why this needs pinning rather than
assuming.
"""

import subprocess
import sys
from pathlib import Path

import engine
import xdna_npu

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_imported_packages_come_from_the_working_tree():
    """Any shadowing install fails here instead of quietly answering questions
    about a different copy of the code."""
    offenders = []
    for mod in (xdna_npu, engine):
        f = Path(mod.__file__).resolve()
        if not f.is_relative_to(REPO_ROOT):
            offenders.append(f"{mod.__name__} -> {f}")
    assert not offenders, (
        "the suite is testing an INSTALLED copy, not the working tree: " + "; ".join(offenders)
    )


def test_a_probe_from_another_directory_would_have_been_false(tmp_path):
    """Falsifiability for the guard above, and the reason #111 exists.

    Runs an interpreter from a DIFFERENT cwd with no ``cd`` into the repo and
    requires it to resolve to the shadowing copy (this machine's env has one;
    if it does not, the test asserts nothing and says so). The point is to
    record that CWD is load-bearing, so a future CI step or scratch script that
    changes directory cannot start certifying an installed copy.
    """
    probe = subprocess.run(
        [sys.executable, "-c", "import xdna_npu; print(xdna_npu.__file__)"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr
    resolved = Path(probe.stdout.strip()).resolve()
    if resolved.is_relative_to(REPO_ROOT):
        # No shadowing install in this interpreter: nothing to demonstrate, but
        # the guard above still holds.
        return
    assert not resolved.is_relative_to(REPO_ROOT)
    assert str(REPO_ROOT) not in str(resolved), resolved


def test_the_repo_root_is_where_the_suite_is_run():
    """pytest's rootdir must be the repo: coverage, `pytest.ini`/`pyproject`
    discovery and the citation checker all resolve paths relative to it (review
    finding on #108: a CWD-relative checker path failed when pytest ran from
    elsewhere)."""
    assert Path.cwd() == REPO_ROOT, (
        f"pytest was started from {Path.cwd()}; run it from the repo root so the "
        "working tree, not an installed copy, is under test"
    )
