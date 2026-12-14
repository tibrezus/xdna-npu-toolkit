"""The suite must be testing the code under review (#111).

Measured on the dev machine, the 3.12 test env carries a NON-EDITABLE install of
both packages, and CWD decides which copy imports:

    cd /tmp  && python -c "import xdna_npu; print(xdna_npu.__file__)"
      -> /tmp/etest/lib/python3.12/site-packages/xdna_npu/__init__.py
    cd <repo> && python -c "import xdna_npu; print(xdna_npu.__file__)"
      -> <repo>/xdna_npu/__init__.py

Every mutation probe in this repo's history is only valid if it probed the
SECOND. A probe that loads the first reports GREEN for a fix that is absent --
a false pass, worse than a false failure because it ends the investigation.

No `Path.is_relative_to` here: that API is 3.9+, and the suite must not use a
construct newer than the floor `pyproject.toml` declares (a claim #97 audits,
and which `tests/test_packaging.py` checks for the shipped packages) -- a
3.9-only call would contradict a 3.8 floor. The reason is stated WITHOUT the
version number on purpose: the declared floor moved to >=3.9 under #97, and
prose that restates it goes stale on the next change. Nor is "inside the repo
tree" the right predicate:
a repo-local `.venv/lib/.../site-packages/xdna_npu` IS inside the tree and IS
the wrong copy. The assertion is the EXACT expected path.
"""

import os
import subprocess
import sys
from pathlib import Path

import engine
import xdna_npu

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_imported_packages_come_from_the_working_tree():
    """Exact path, not "somewhere under the repo" -- a repo-local venv copy of
    the package would satisfy a prefix test and still be the wrong code."""
    offenders = []
    for mod in (xdna_npu, engine):
        expected = REPO_ROOT / mod.__name__ / "__init__.py"
        got = Path(mod.__file__).resolve()
        if got != expected:
            offenders.append(f"{mod.__name__}: got {got}, expected {expected}")
    assert not offenders, (
        "the suite is testing an INSTALLED copy, not the working tree -- "
        "any mutation probe in this run is certifying the wrong code:\n  "
        + "\n  ".join(offenders)
    )


def test_no_module_is_loaded_from_site_packages():
    """The #111 predicate as its OWN check, deliberately not appended to the
    exact-path test: the first review of this round measured the appended
    block to be DEAD CODE -- from a foreign cwd the exact-path assert fires
    first and the appended check is unreachable; from the repo root it can
    never fire. Split out, it fails from ITS OWN line and can be mutated
    (and shown to flip) independently.

    A repo-local `.venv/.../site-packages` copy is INSIDE the tree and still
    wrong -- the case that rules a prefix test out for the exact-path check
    above. If that check is ever relaxed, this is the one that must keep
    firing."""
    shadowed = [
        f"{mod.__name__}: {Path(mod.__file__).resolve()}"
        for mod in (xdna_npu, engine)
        if "site-packages" in Path(mod.__file__).resolve().parts
    ]
    assert not shadowed, (
        "loaded from a site-packages copy -- the installed shadow wins, so "
        "everything this run reports is about code that is not under review:\n  "
        + "\n  ".join(shadowed)
    )


def test_the_wrong_copy_is_reachable_so_the_guard_can_fire(tmp_path):
    """Falsifiability for the guard above -- it must be capable of failing.

    Builds a DECOY `xdna_npu` package and runs an interpreter the way a
    scratch script does (CWD outside the repo), which is when a shadowing
    copy wins. This does not depend on this machine's env having a stale
    install: the decoy IS the stale install, constructed deliberately.

    Measured, and the reason both halves are asserted: from the repo root
    the working tree wins (sys.path[0] == cwd), which is why CI is safe by
    construction; from any other CWD the shadow wins.
    """
    decoy = tmp_path / "shadow"
    (decoy / "xdna_npu").mkdir(parents=True)
    (decoy / "xdna_npu" / "__init__.py").write_text("MARKER = 'decoy'\n")
    cmd = [sys.executable, "-c", "import xdna_npu; print(xdna_npu.__file__)"]

    # (a) from the repo root: the working tree wins.
    here = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                          cwd=REPO_ROOT)
    assert here.returncode == 0, here.stderr
    assert Path(here.stdout.strip()).resolve() == REPO_ROOT / "xdna_npu" / "__init__.py", here.stdout

    # (b) from elsewhere with the decoy on PYTHONPATH: the decoy wins, and that
    # path is exactly what the guard above rejects. If import mechanics ever
    # changed so the local tree still won, this assertion fails -- because the
    # guard would then be passing vacuously.
    # Environment EXTENDED, not replaced. Measured on CI (action/checkout@main
    # installs a dynamically-linked Python under _tool/Python/<ver>/x64 and exports
    # its lib dir in LD_LIBRARY_PATH): a wiped environment makes the interpreter
    # die with "error while loading shared libraries: libpython3.12.so.1.0" and
    # exit 127, which is an artifact of the harness, not a property of imports.
    shadow = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                            cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(decoy)})
    assert shadow.returncode == 0, shadow.stderr
    got = Path(shadow.stdout.strip()).resolve()
    assert got == (decoy / "xdna_npu" / "__init__.py").resolve(), got
    assert got != REPO_ROOT / "xdna_npu" / "__init__.py", (
        "the decoy did not shadow -- the guard above can no longer fail, so it "
        "is vacuous and must be reported, not left silently green"
    )
