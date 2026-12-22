"""Minimal, hardware-independent tests for the VitisAI probe."""

import os
import stat
import subprocess
import sys
import tempfile
from collections import namedtuple
from unittest import mock

import pytest

from xdna_npu import embed, stack
from xdna_npu.timeouts import PROBE_TIMEOUT

# sys.version_info is a NAMEDTUPLE (a tuple subclass) whose members pytest's
# own reporting hooks compare with >=. A SimpleNamespace stand-in satisfies
# .major/.minor but crashes the REPORTER (TypeError: '>=' not supported
# between SimpleNamespace and tuple) whenever the test it stands in for goes
# RED, replacing the real failure with a harness error.
_VersionInfo = namedtuple("_VersionInfo", "major minor micro releaselevel serial")


def _not_312():
    """Force the external-lookup arm: the test interpreter IS 3.12 and would
    short-circuit find_python312 before it probed anything."""
    return _VersionInfo(3, 14, 0, "final", 0)



def test_find_python312_consistent():
    p = stack.find_python312()
    if p is None:
        return
    r = subprocess.run([p, "--version"], capture_output=True, text=True, timeout=10)
    assert "3.12" in (r.stdout + r.stderr)


def test_site_packages_of_current():
    sp = stack.site_packages_of(sys.executable)
    assert sp and os.path.isdir(sp)


# ─── narrow-catch contracts (issue #101 taxonomy) ─────────────────────────────


def test_find_python312_resolved_probe_failure_still_degrades_to_uv(monkeypatch, tmp_path):
    """#101 taxonomy, both arms of the candidate catch, ON THE ARM THAT ACTUALLY
    RUNS. S607 added `if system_py:` -- which() -> None now SKIPS the probe,
    so the old shape of this test (which() -> None for every name) never
    executed run() at all and the try/except was untested: deleting the whole
    catch left every embed/timeout test green. Resolve python3.12 to a real
    path so the probe RUNS, then fail it as OSError (binary vanished between
    resolve and exec) and as TimeoutExpired (hung probe): both must degrade to
    the uv lookup, not raise, and not return the broken candidate.
    The uv arm IS reached and DOES answer: stubbing which("uv") to None as
    well would make the assertion `is None` and leave the whole fall-through
    unpinned (replacing `pass` with `return None` then stayed green). uv
    resolves and answers with a real base dir holding a 3.12, so the
    observable end state is THAT interpreter -- proof the degrade continued
    into the next lookup rather than aborting."""
    for exc in (FileNotFoundError("python3.12"),
                subprocess.TimeoutExpired(cmd=["/opt/py312", "--version"], timeout=5)):
        managed = tmp_path / "uvbase" / "cpython-3.12.9" / "bin" / "python3.12"
        managed.parent.mkdir(parents=True, exist_ok=True)
        managed.write_text("")            # only its PATH is globbed

        def run(cmd, *a, _exc=exc, **k):
            # Match the PROBE, not the binary's name: which() was staged to
            # "/opt/py312", so a name-based test would never raise and the
            # exception arm would go uncovered while the assertion still
            # passed (coverage caught this -- the test was passing for the
            # wrong reason, the same shape as the vacuity it replaced).
            if "--version" in cmd:
                raise _exc
            return subprocess.CompletedProcess(cmd, 0,
                                               stdout=str(tmp_path / "uvbase"),
                                               stderr="")

        monkeypatch.setattr(stack.sys, "version_info", _not_312())
        monkeypatch.setattr(embed.subprocess, "run", run)
        monkeypatch.setattr(stack.shutil, "which",
                            lambda n: "/opt/py312" if n == "python3.12" else "/usr/bin/uv")
        assert stack.find_python312() == str(managed), exc


def test_find_python312_probe_failure_does_not_swallow_an_unrelated_error(monkeypatch):
    """The catch is (OSError, SubprocessError), NOT Exception: a broken
    candidate surfaces as a bug rather than vanishing into the uv degrade
    (#101 -- narrowing is what makes the taxonomy observable)."""
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    def run(cmd, *a, **k):
        raise RuntimeError("unexpected")
    monkeypatch.setattr(embed.subprocess, "run", run)
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: "/opt/py312" if n == "python3.12" else None)
    with pytest.raises(RuntimeError):
        stack.find_python312()


def test_uv_probe_failure_falls_back_to_the_default_uv_dir(monkeypatch, tmp_path):
    """The uv arm's OWN narrow catch (#101: uv absent -> OSError, uv hung ->
    SubprocessError) had ZERO coverage -- `base = ""` -> `raise` left the
    whole suite green, and term-missing showed those lines never executed.
    With uv resolved and its probe failing, the code must fall back to the
    default uv search dir rather than raise or give up. Redirecting HOME keeps
    the assertion hermetic (os.path.expanduser -- the leaf the review round of
    #96 kept instead of Path.home(), which RAISES where expanduser keeps the
    literal `~` -- honours it): the fallback path is what is pinned, not
    whatever happens to sit in the developer's home directory."""
    default = tmp_path / "home" / ".local" / "share" / "uv" / "python"
    managed = default / "cpython-3.12.7" / "bin" / "python3.12"
    managed.parent.mkdir(parents=True, exist_ok=True)
    managed.write_text("")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: None if n == "python3.12" else "/usr/bin/uv")
    for exc in (FileNotFoundError("uv"),
                subprocess.TimeoutExpired(cmd=["/usr/bin/uv", "python", "dir"],
                                          timeout=PROBE_TIMEOUT)):
        def run(cmd, *a, _exc=exc, **k):
            raise _exc
        monkeypatch.setattr(embed.subprocess, "run", run)
        assert stack.find_python312() == str(managed), exc


def test_uv_arm_pins_the_rendered_dir_when_uv_python_dir_is_relative(monkeypatch, tmp_path):
    """`uv python dir` can print a RELATIVE dir (UV_PYTHON_INSTALL_DIR=. makes
    it print `.`; #96 review F9). After the pathlib pass the globbed candidate
    renders relative to the CWD WITHOUT the old `./` prefix (pathlib drops it;
    os.path.join kept it) -- safe either way because the old form's consumer
    resolved it against the same CWD, but the exact rendered string is what
    later feeds subprocess argv, so pin it verbatim."""
    managed = tmp_path / "cpython-3.12.1" / "bin" / "python3.12"
    managed.parent.mkdir(parents=True)
    managed.write_text("")                          # only its path is globbed
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: None if n == "python3.12" else "/usr/bin/uv")

    def run(cmd, *a, **k):
        return subprocess.CompletedProcess(cmd, 0, stdout=".", stderr="")

    monkeypatch.setattr(embed.subprocess, "run", run)
    assert stack.find_python312() == "cpython-3.12.1/bin/python3.12"


def test_uv_default_dir_survives_an_undeterminable_home(monkeypatch):
    """The embed analogue of the XDNA_HOME hazard pin (#96 review round 2):
    ruff's autofix offers Path.home() for the os.path.expanduser leaf below,
    and Path.home() RAISES RuntimeError in arbitrary-uid containers (no
    $HOME, uid absent from passwd) while every test stays green. Observable
    property: uv is present, its own dir probe fails (the documented
    degrade), and the fallback still reads the literal-~ search dir -- the
    glob matches nothing and the lookup answers None. No exception."""
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(os, "getuid", lambda: 99999999)  # uid absent from passwd
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: None if n == "python3.12" else "/usr/bin/uv")

    def run(cmd, *a, **k):
        raise FileNotFoundError("uv dir probe vanished")

    monkeypatch.setattr(embed.subprocess, "run", run)
    assert stack.find_python312() is None


def test_uv_probe_failure_does_not_swallow_an_unrelated_error(monkeypatch):
    """Same arm, other side of the narrowing: uv raising anything outside
    (OSError, SubprocessError) is a bug and must surface, not degrade."""
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: None if n == "python3.12" else "/usr/bin/uv")
    def run(cmd, *a, **k):
        raise RuntimeError("uv exploded")
    monkeypatch.setattr(embed.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        stack.find_python312()


def test_site_packages_of_degrades_on_a_hung_interpreter(monkeypatch):
    """An interpreter that hangs the site query (TimeoutExpired) reads as 'no
    site-packages' -- the caller then reports the stack as absent instead of
    crashing the probe (#101)."""
    def run(cmd, *a, **k):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)

    monkeypatch.setattr(embed.subprocess, "run", run)
    assert stack.site_packages_of("/some/python3.12") is None


# ─── S607 (#96): the resolved absolute path is what runs ───────────────────


def _executable(path, body):
    """A real, runnable shell script -- the decoy tests spawn REAL
    subprocesses (no stubs) so the assertion is which binary executed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


def test_find_python312_probes_and_returns_the_resolved_interpreter(monkeypatch, tmp_path):
    """PATH holds only a decoy python3.12; shutil.which (the one resolver
    seam) is staged to answer the REAL script that is OFF PATH.
    find_python312 must probe AND return that absolute path. The old code
    probed the bare name -- the decoy executes (marker drops, probe reads
    'Python 2.7.18') -- and then returned it bare, re-racing $PATH on every
    downstream invocation, so the validated interpreter and the invoked one
    could differ."""
    _executable(tmp_path / "python3.12",
                        f': > "{tmp_path / "decoy-ran"}"\necho "Python 2.7.18"\n')
    real = _executable(tmp_path / "real-bin" / "python3.12", 'echo "Python 3.12.7"\n')
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: str(real) if n == "python3.12" else None)
    # The env interpreter is 3.12 and would short-circuit; force the lookup.
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    found = stack.find_python312()                  # REAL subprocesses
    assert found == str(real)                       # resolved absolute, not the bare name
    assert not (tmp_path / "decoy-ran").exists()    # the decoy never executed


def test_find_python312_invokes_the_resolved_uv_not_a_path_decoy(monkeypatch, tmp_path):
    """The uv arm resolved `uv` with which() and then invoked the bare name
    anyway (S607): a decoy `uv` on PATH prints a bogus python dir and the
    real uv-managed interpreter is lost. The resolved absolute path must be
    what runs."""
    _executable(tmp_path / "uv",
                        f': > "{tmp_path / "decoy-ran"}"\necho "not-a-dir"\n')
    real_uv = _executable(tmp_path / "real-bin" / "uv", f'echo "{tmp_path / "uvroot"}"\n')
    managed = tmp_path / "uvroot" / "cpython-3.12.7-bin" / "bin" / "python3.12"
    managed.parent.mkdir(parents=True)
    managed.write_text("")                          # only its path is globbed
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: str(real_uv) if n == "uv" else None)
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    found = stack.find_python312()                  # REAL subprocesses
    assert found == str(managed)                    # the real uv's interpreter
    assert not (tmp_path / "decoy-ran").exists()    # the decoy never executed


def test_find_python312_uv_arm_returns_the_lowest_sorted_managed_python(monkeypatch, tmp_path):
    """PTH207/PTH118 conversion pin (#96 pathlib pass): the uv-managed lookup
    used sorted(glob.glob(...)) over STRINGS; Path.glob yields Paths in raw
    readdir order, so this pins the observable end state -- the LOWEST-sorted
    managed interpreter wins, returned as a str (the value feeds subprocess
    argv, and the sort must stay a string sort). THREE candidates, created in
    the order 3.12.9, 3.12.7, 3.12.8 (#96 review: two made the test cry wolf
    -- tmpfs readdir is newest-first, so the unsorted first hit was already
    the wanted 3.12.7 and dropping sorted() stayed green). No monotone
    readdir order returns 3.12.7 first: creation order starts at 3.12.9,
    newest-first starts at 3.12.8 -- dropping sorted() now fails with the
    wrong interpreter named."""
    real_uv = _executable(tmp_path / "real-bin" / "uv",
                          f'echo "{tmp_path / "uvroot"}"\n')
    managed9 = tmp_path / "uvroot" / "cpython-3.12.9" / "bin" / "python3.12"
    managed7 = tmp_path / "uvroot" / "cpython-3.12.7" / "bin" / "python3.12"
    managed8 = tmp_path / "uvroot" / "cpython-3.12.8" / "bin" / "python3.12"
    for managed in (managed9, managed7, managed8):
        managed.parent.mkdir(parents=True)
        managed.write_text("")                      # only its path is globbed
    monkeypatch.setattr(stack.shutil, "which",
                        lambda n: str(real_uv) if n == "uv" else None)
    monkeypatch.setattr(stack.sys, "version_info", _not_312())
    found = stack.find_python312()                  # REAL subprocesses
    assert found == str(managed7), found            # 3.12.7 sorts before 3.12.8/9
    assert isinstance(found, str), type(found)


def test_ep_env_shape():
    """#169: ep_env takes the SITE (not the interpreter) so it never re-probes
    site_packages_of -- both callers already hold the site from stack_facts()."""
    env = stack.ep_env("/site")
    assert "/site/voe/lib" in env["LD_LIBRARY_PATH"]
    assert env["DD_ROOT"] == "/site/ryzenai_dynamic_dispatch"


def _fake_site(tmp):
    site = os.path.join(tmp, "site")
    os.makedirs(os.path.join(site, "voe"))
    return site


def test_probe_timeout_handled(tmp_path):
    with mock.patch.object(stack, "site_packages_of", return_value=_fake_site(tmp_path)), \
         mock.patch.object(embed.subprocess, "run",
                           side_effect=subprocess.TimeoutExpired(cmd="x", timeout=240)):
        p = embed.probe_ep(python="python3.12")
    assert not p.session_initialized
    assert any("timed out" in m for m in p.messages)


def test_probe_parses_stub_and_cleans_tmp(tmp_path):
    """#143: the cleanup claim is pinned against the directories probe_ep ACTUALLY
    made, NOT against "did the whole shared /tmp stay unchanged?". The old form
    read `set(listdir(gettempdir())) - before`, which any concurrent process
    (a sibling pytest, an editor, this very test running twice in parallel) could
    make non-empty -- a flake with NO relation to the code under test -- and its
    `"xdna_tiny.onnx" not in listdir` half was vacuous: production NEVER creates
    that name, so it could not fail whatever the code did. Instrumenting
    tempfile.mkdtemp turns "nothing left behind" into an EXACT set comparison over
    paths this call owns."""
    site = _fake_site(tmp_path)
    stub = tmp_path / "stub.sh"
    stub.write_text("#!" + "/bin/sh\n"
                    "echo '__AVPS__ VitisAIExecutionProvider,CPUExecutionProvider'\n"
                    "echo '__SESS__ VitisAIExecutionProvider'\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    made: list[str] = []
    real_mkdtemp = tempfile.mkdtemp

    def _mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        made.append(path)
        return path

    with mock.patch.object(stack, "site_packages_of", return_value=site), \
            mock.patch.object(tempfile, "mkdtemp", _mkdtemp):
        p = embed.probe_ep(python=str(stub))
    assert p.vitisai_available and p.session_initialized
    assert made, (
        "probe_ep made no tempfile.mkdtemp directory: this test would assert over "
        "an EMPTY set and pass whatever the cleanup does (vacuous)"
    )
    assert all(not os.path.isdir(d) for d in made), (
        f"probe_ep left its temp dirs behind: {[d for d in made if os.path.isdir(d)]}"
    )


def test_no_dead_helpers_in_embed():
    """is_stack_installed had zero callers; status_line had one (its own module's
    __main__ demo, now inlined). A deleted helper must not silently return.
    Re-verified before deletion with a whole-repo search excluding build/ and
    .venv/ -- scripts/, install.sh and the frozen trees were checked too."""
    assert not hasattr(embed, "is_stack_installed")
    assert not hasattr(embed, "status_line")


def test_no_cross_module_private_imports():
    """An underscore means "not part of the interface". runner.py and cli.py used
    to import _find_python312 / _cpu_python_with_transformers across the package
    boundary -- three call sites contradicting the marker, one of them via a
    MULTILINE import list, which a line-by-line regex cannot see. So this uses
    the AST: every ImportFrom whose module is inside the package must not name
    a private symbol."""
    import ast
    import pathlib

    pkg = pathlib.Path(__file__).resolve().parent.parent / "xdna_npu"
    offenders = []
    for f in pkg.glob("*.py"):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for a in node.names:
                    if a.name.startswith("_") and not a.name.startswith("__"):
                        offenders.append(f"{f.name}:{node.lineno}: {a.name}")
    assert not offenders, "cross-module private import: " + "; ".join(offenders)


def test_embed_result_has_no_unpopulated_notes_field():
    """EmbedResult.notes was never appended to anywhere, and nothing read it
    (checked across production, tests and the frozen trees). A field that is
    always [] is interface noise: it invites callers to expect notes that
    never arrive. If a future change populates it, this test is the place to
    update -- with an actual writer."""
    from xdna_npu.runner import EmbedResult
    import dataclasses
    assert "notes" not in {fl.name for fl in dataclasses.fields(EmbedResult)}
