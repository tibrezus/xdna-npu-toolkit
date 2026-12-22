"""#169: ONE fact set for "is the AMD VitisAI stack ready?" (device-free).

The two consumers keep two DIFFERENT gates on purpose (CONTEXT.md known
coupling #3): `embed.probe_ep` needs `voe` to attempt an EP session;
`runner.status()` / a compiled-model run need `ryzenai_dynamic_dispatch` +
the custom-op library. What #169 fixes: the FACTS behind the gates are one
computation (`stack.stack_facts`), the gates are named properties, and
`ep_env` takes the site its caller already probed instead of spawning
`site_packages_of` a second time.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from xdna_npu import embed, runner, stack

ROOT = Path(__file__).parent.parent


def _site(base, *, voe=False, dd=False, cop=False):
    sp = base / "sp"
    sp.mkdir(parents=True, exist_ok=True)
    if voe:
        (sp / "voe").mkdir(exist_ok=True)
    if dd:
        (sp / "ryzenai_dynamic_dispatch").mkdir(exist_ok=True)
    if cop:
        (sp / "voe" / "lib").mkdir(parents=True, exist_ok=True)
        (sp / "voe" / "lib" / "libcustom_op_library.so").write_text("")
    return sp


def test_stack_facts_probes_site_packages_once(monkeypatch, tmp_path):
    sp = _site(tmp_path, voe=True)
    calls = []
    monkeypatch.setattr(stack, "site_packages_of",
                        lambda py: calls.append(py) or str(sp))
    f = stack.stack_facts("/usr/bin/python3.12")
    assert calls == ["/usr/bin/python3.12"], f"site probed {len(calls)} times"
    assert f.python == "/usr/bin/python3.12" and f.site == str(sp)
    assert f.has_voe and not f.has_dynamic_dispatch and not f.has_custom_op_lib
    assert f.ep_probeable is True and f.installed is False


def test_the_two_gates_differ_on_purpose_and_read_one_fact_set(monkeypatch, tmp_path):
    """A `voe`-only site: probe_ep's gate (`ep_probeable`) says yes, status()'s
    gate (`installed`) says no. That difference is the design (CONTEXT #3), now
    expressed on ONE StackFacts value instead of two implementations."""
    voe_only = _site(tmp_path / "a", voe=True)
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(voe_only))
    f = stack.stack_facts("/usr/bin/python3.12")
    assert f.ep_probeable and not f.installed

    # dynamic dispatch WITHOUT the custom-op library: still not runnable
    dd_only = _site(tmp_path / "c", voe=True, dd=True)
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(dd_only))
    f_dd = stack.stack_facts("/usr/bin/python3.12")
    assert f_dd.ep_probeable and not f_dd.installed

    full = _site(tmp_path / "b", voe=True, dd=True, cop=True)
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(full))
    f2 = stack.stack_facts("/usr/bin/python3.12")
    assert f2.ep_probeable and f2.installed
    assert f2.custom_op_lib == str(full / "voe" / "lib" / "libcustom_op_library.so")


def test_no_site_means_no_facts(monkeypatch):
    monkeypatch.setattr(stack, "find_python312", lambda: None)
    f = stack.stack_facts()
    assert f.python is None and f.site is None
    assert f.ep_probeable is False and f.installed is False
    assert f.custom_op_lib is None


def test_ep_env_takes_the_site_not_the_interpreter():
    """#169: ep_env(site) -- calling it must NOT spawn site_packages_of."""
    env = stack.ep_env("/sp")
    assert env["DD_ROOT"] == "/sp/ryzenai_dynamic_dispatch"
    assert "/sp/voe/lib" in env["LD_LIBRARY_PATH"]


def test_probe_ep_spawns_site_packages_of_once(monkeypatch, tmp_path):
    """probe_ep + ep_env used to spawn site_packages_of TWICE (one subprocess
    each). Now: one probe, one env built from the probed site."""
    sp = _site(tmp_path, voe=True)
    calls = []
    monkeypatch.setattr(stack, "site_packages_of",
                        lambda py: calls.append(py) or str(sp))

    class Done:
        stdout = ""
        stderr = ""
        returncode = 0

    monkeypatch.setattr(embed.subprocess, "run", lambda *a, **k: Done())
    p = embed.probe_ep(python="/usr/bin/python3.12")
    assert calls == ["/usr/bin/python3.12"], f"site_packages_of spawned {len(calls)} times"
    assert not p.session_initialized          # no markers -> loud inconclusive


def test_probe_ep_gate_is_voe_only(monkeypatch, tmp_path):
    """A site without `voe` stops at the gate with the actionable message."""
    bare = _site(tmp_path)
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(bare))
    p = embed.probe_ep(python="/usr/bin/python3.12")
    assert p.messages and "embed-setup" in p.messages[0]


def test_runner_status_reads_the_shared_facts(monkeypatch, tmp_path):
    sp = _site(tmp_path, voe=True)
    calls = []
    monkeypatch.setattr(stack, "site_packages_of",
                        lambda py: calls.append(py) or str(sp))
    monkeypatch.setattr(stack, "find_python312", lambda: "/usr/bin/python3.12")
    st = runner.status()
    assert st["vitisai_stack_installed"] is False     # voe only: not runnable
    assert st["python3.12"] == "/usr/bin/python3.12"
    assert len(calls) == 1

    # dynamic dispatch WITHOUT the custom-op library is still NOT runnable
    dd_only = _site(tmp_path / "dd", voe=True, dd=True)
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(dd_only))
    assert runner.status()["vitisai_stack_installed"] is False

    # a full stack flips status()'s gate through the SAME facts
    full = _site(tmp_path / "full", voe=True, dd=True, cop=True)
    monkeypatch.setattr(stack, "site_packages_of", lambda py: str(full))
    st2 = runner.status()
    assert st2["vitisai_stack_installed"] is True
    assert st2["custom_op_lib"] == str(full / "voe" / "lib" / "libcustom_op_library.so")


def test_run_on_npu_spawns_site_packages_of_once(monkeypatch, tmp_path):
    """run_on_npu used to probe the site twice as well."""
    cfg = runner.EmbedConfig(model_name="m", device="phx", models_dir=str(tmp_path))
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / cfg.compiled_onnx).write_text("")
    calls = []
    monkeypatch.setattr(stack, "site_packages_of",
                        lambda py: calls.append(py) or str(tmp_path))
    monkeypatch.setattr(runner.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess([], 0, "x", ""))
    r = runner.run_on_npu("hi", cfg, python="/usr/bin/python3.12")
    assert calls == ["/usr/bin/python3.12"], f"site_packages_of spawned {len(calls)} times"
    assert r.error       # no __EMB__ marker -> loud error, not a silent empty vector


def test_cli_imports_amd_pkgs_normally_not_by_dunder_import():
    """#169: cmd_embed_setup reached AMD_PKGS through
    `__import__('xdna_npu.embed', fromlist=['AMD_PKGS']).AMD_PKGS` twice."""
    src = (ROOT / "xdna_npu/cli.py").read_text(encoding="utf-8")
    assert "__import__" not in src
    assert "from .embed import AMD_INDEX, AMD_PKGS, INSTALL_TIMEOUT, probe_ep" in src
    assert '["numpy<2"] + AMD_PKGS' in src
