"""The suite's own safety harness (#102).

`enable.py` re-execs under sudo -- the single `os.execvp` call in `_ensure_root`.
Before #102 the guard against that was a module-local autouse fixture inside
`test_runner_enable.py`, so it protected only that file: a test in any OTHER
module that reached the root gate on a root runner called the real execvp,
replacing the pytest process with `sudo -E python -m xdna_npu enable`, which
writes to /etc and then blocks on a password prompt. The symptom is a hung
CI job, never a failing test.

Two rules this file had to learn the hard way:

* **Never call an exec* form in-process to test the guard.** Doing so IS the
  hazard: with the guard absent, the call replaces the pytest process, the run
  prints `collected N items`, reports no outcomes, and exits 0. A test
  cannot detect its own replacement, so the cross-module guarantee is checked
  in a CHILD process.
* A sentinel grep cannot prove replacement: pytest echoes the probe's SOURCE
  into any traceback AND the guard interpolates the exec args into its own
  message, so a sentinel string appears on both sides. rc and the guard's
  message are what discriminate.
"""

import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

from xdna_npu import enable

_PROBE = textwrap.dedent(
    """
    import os


    def test_probe_reaches_execvp():
        # Stands in for "a test that reached the root gate without knowing
        # about the exec hazard" -- precisely the case a module-local guard
        # cannot cover. /bin/echo stands in for `sudo`: harmless, same effect.
        os.execvp("/bin/echo", ["echo", "SENTINEL-CHILD-REPLACED"])
    """
)


def test_exec_guard_applies_to_every_test_module():
    """A test module ANYWHERE under tests/ that exec's must fail loudly.

    The probe has to live under tests/ for conftest.py to apply to it; it is
    named so the outer suite never collects it, and is deleted in a finally.
    Without the guard the child is replaced by /bin/echo: it prints the sentinel
    and exits 0 -- which is exactly how a hung CI job hides.
    """
    # Unique per process: a fixed name races under -n/xdist or two CI runs, and
    # "delete in finally" does not survive SIGKILL, which would leave a probe
    # file in tracked tests/ that the NEXT suite run then collects.
    target = pathlib.Path(__file__).with_name(f"_probe_exec_guard_{os.getpid()}.py")
    try:
        target.write_text(_PROBE)
        child = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             str(target)],
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        target.unlink(missing_ok=True)

    out = child.stdout + child.stderr
    # Pin the exit code, do not just require non-zero: an ImportError in conftest,
    # a bad path or a usage error ALSO exits non-zero (rc=4), and this test would
    # then "pass" while proving nothing about the guard (#105 review finding 3).
    # rc==1 is "collected, ran, FAILED"; rc==0 is "the child was REPLACED".
    assert child.returncode == 1, (
        f"expected a collected-and-failed child (rc=1); got rc={child.returncode}:\n{out}"
    )
    assert "production code attempted a re-exec" in out, out
    # A sentinel grep cannot work here: the guard interpolates the exec ARGS
    # into its own message, so any sentinel appears on both sides.


def test_exec_guard_covers_every_exec_form():
    """os.execv / os.execve / fexecv* replace the process just like execvp, so
    a guard patching only execvp would not survive a change of exec form in
    production. Checked on the PATCHED ATTRIBUTES rather than by calling them
    -- calling them here would make this test the hazard it is guarding.
    """
    guard = os.execvp
    assert getattr(guard, "__name__", "") != "execvp", (
        "os.execvp is unpatched -- conftest's autouse guard is not running"
    )
    # The three forms Python actually exposes. Deliberately NOT fexecv/fexecve:
    # they do not exist, and asserting about a name that only the guard itself
    # puts on `os` can never fail -- the test would certify code that was deleted.
    EXISTING = ("execv", "execve")
    unguarded = [n for n in EXISTING if getattr(os, n, guard) is not guard]
    assert not unguarded, f"exec forms the guard does not cover: {unguarded}"


def test_reaching_the_root_gate_from_another_module_is_loud(monkeypatch):
    """The realistic path: a test in THIS file drives enable()'s root gate, and
    the AssertionError from conftest's guard IS the pass condition.

    The guard-presence check runs FIRST on purpose. Without it this test would
    reach the real os.execvp when the guard is missing -- replacing the process,
    so pytest reports NOTHING and the run exits 0. Measured (probe, #102): a
    missing or non-autouse guard turned "1 failed" into a GREEN exit. A test
    that detects a hazard must never BE the hazard; failing fast on the
    unpatched attribute keeps the failure reportable.

    Both root-requiring entry points are driven, so each gate is proven:
    install_memlock_limits() gates first, and set_power_mode() checks for the
    binary BEFORE its gate -- hence xrt-smi is stubbed present, or that call
    would end at a RuntimeError and never reach the gate (it passed locally
    only because the dev machine has xrt-smi installed; recorded in #86).
    """
    assert getattr(os.execvp, "__name__", "") != "execvp", (
        "conftest's exec guard is not active -- refusing to call enable(), "
        "which would replace this process"
    )
    monkeypatch.setattr(enable.shutil, "which", lambda name: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    with pytest.raises(AssertionError, match="re-exec"):
        enable.install_memlock_limits()
    with pytest.raises(AssertionError, match="re-exec"):
        enable.set_power_mode("performance")
