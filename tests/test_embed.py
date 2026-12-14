"""Minimal, hardware-independent tests for the VitisAI probe."""

import os
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

from xdna_npu import embed


def test_find_python312_consistent():
    p = embed.find_python312()
    if p is None:
        return
    r = subprocess.run([p, "--version"], capture_output=True, text=True, timeout=10)
    assert "3.12" in (r.stdout + r.stderr)


def test_site_packages_of_current():
    sp = embed.site_packages_of(sys.executable)
    assert sp and os.path.isdir(sp)


# ─── narrow-catch contracts (issue #101 taxonomy) ─────────────────────────────


def test_find_python312_degrades_on_a_missing_binary(monkeypatch):
    """python3.12 absent (OSError) or hung (TimeoutExpired) -> the uv lookup
    degrades and the function returns what it can. A crash here used to be
    impossible to distinguish from a bug: the narrow catch (OSError,
    SubprocessError) is what makes both arms 'candidate absent' by design."""
    for exc in (FileNotFoundError("python3.12"),
                subprocess.TimeoutExpired(cmd="python3.12", timeout=5)):
        def run(cmd, *a, _exc=exc, **k):
            raise _exc

        # The running interpreter is 3.12 in the test env and would short-
        # circuit the probe; force the external-lookup path. version_info is
        # not constructible, so a stand-in with the same .major/.minor reads.
        monkeypatch.setattr(embed.sys, "version_info", SimpleNamespace(major=3, minor=14))
        monkeypatch.setattr(embed.subprocess, "run", run)
        monkeypatch.setattr(embed.shutil, "which", lambda name: None)  # no uv either
        assert embed.find_python312() is None, exc


def test_site_packages_of_degrades_on_a_hung_interpreter(monkeypatch):
    """An interpreter that hangs the site query (TimeoutExpired) reads as 'no
    site-packages' -- the caller then reports the stack as absent instead of
    crashing the probe (#101)."""
    def run(cmd, *a, **k):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)

    monkeypatch.setattr(embed.subprocess, "run", run)
    assert embed.site_packages_of("/some/python3.12") is None


def test_ep_env_shape():
    env = embed.ep_env(sys.executable)
    assert "voe" + os.sep + "lib" in env["LD_LIBRARY_PATH"]
    assert "ryzenai_dynamic_dispatch" in env["DD_ROOT"]


def _fake_site(tmp):
    site = os.path.join(tmp, "site")
    os.makedirs(os.path.join(site, "voe"))
    return site


def test_probe_timeout_handled(tmp_path):
    with mock.patch.object(embed, "site_packages_of", return_value=_fake_site(tmp_path)), \
         mock.patch.object(embed.subprocess, "run",
                           side_effect=subprocess.TimeoutExpired(cmd="x", timeout=240)):
        p = embed.probe_ep(python="python3.12")
    assert not p.session_initialized
    assert any("timed out" in m for m in p.messages)


def test_probe_parses_stub_and_cleans_tmp(tmp_path):
    site = _fake_site(tmp_path)
    stub = tmp_path / "stub.sh"
    stub.write_text("#!/bin/sh\n"
                    "echo '__AVPS__ VitisAIExecutionProvider,CPUExecutionProvider'\n"
                    "echo '__SESS__ VitisAIExecutionProvider'\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    before = set(os.listdir(tempfile.gettempdir()))
    with mock.patch.object(embed, "site_packages_of", return_value=site):
        p = embed.probe_ep(python=str(stub))
    assert p.vitisai_available and p.session_initialized
    assert "xdna_tiny.onnx" not in os.listdir(tempfile.gettempdir())
    assert not (set(os.listdir(tempfile.gettempdir())) - before)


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
