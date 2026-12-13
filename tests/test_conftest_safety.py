"""The suite's own safety harness (#102).

These tests do not exercise enable.py's behaviour -- tests/test_runner_enable.py
owns that. They pin the guarantee that makes the suite safe to run at all: the
exec-guard in tests/conftest.py applies to EVERY test module, not only the file
that used to declare it. A guard that lives in one file is invisible to the next
file that needs it, and the symptom of its absence is a hung CI job, not a
failing test.
"""

import os

import pytest

from xdna_npu import enable


def test_exec_guard_covers_every_module(monkeypatch):
    """A test in a DIFFERENT file reaching enable()'s root gate must be stopped
    by conftest's autouse fixture. If the guard were module-local (the state
    before #102), this test would call the real os.execvp: on a root runner it
    replaces the pytest process and writes /etc/security/limits.d; otherwise
    it blocks on a sudo password prompt until CI times out."""
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(enable.shutil, "which", lambda name: "/usr/bin/xrt-smi")
    with pytest.raises(AssertionError, match="re-exec"):
        enable.install_memlock_limits()


def test_guard_covers_execv_not_just_execvp(monkeypatch):
    """The guard must survive a future move away from execvp: production code
    that re-execs via os.execv or os.execve has the same effect (it replaces the
    process), so it must fail the suite too rather than exec for real."""
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    for fn in ("execv", "execve"):
        with pytest.raises(AssertionError, match="re-exec"):
            getattr(os, fn)("/bin/true", [])
