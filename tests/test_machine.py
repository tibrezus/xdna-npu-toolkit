"""#165: the machine report -- one detection pass, one memlock criterion.

Device-free: the host facts are stubbed at the machine module boundary.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from xdna_npu import machine, validate
from xdna_npu.detect import NpuDevice
from xdna_npu.validate import Check, Status
from xdna_npu.verdict import Verdict

ROOT = Path(__file__).parent.parent


def _dev():
    return NpuDevice(pci_address="0000:c9:00.1", vendor_id=0x1022, device_id=0x1502,
                     driver="amdxdna", sysfs_path=None, device_node=None,
                     codename="Phoenix / Hawk Point", xdna_gen="XDNA 1",
                     aie_family="AIE-ML (AIE2)", aie_info=None,
                     firmware_loaded=None, firmware_files=[])


def test_machine_report_detects_once_and_carries_the_three_facts(monkeypatch):
    """The fact set: one detect, one validate, one assess (the CLI renders it)."""
    calls = []

    def counting_detect():
        calls.append(1)
        return _dev()

    monkeypatch.setattr(machine, "detect", counting_detect)
    monkeypatch.setattr(machine, "validate_stack",
                        lambda d: [Check("x", Status.PASS, "d")])
    monkeypatch.setattr(machine, "assess", lambda d: Verdict(True, "ok", "", ""))
    rep = machine.machine_report()
    assert len(calls) == 1
    assert rep.device.codename == "Phoenix / Hawk Point"
    assert rep.checks[0].name == "x" and rep.verdict.can_run_llm is True
    d = rep.to_dict()
    assert d["device"]["codename"] == "Phoenix / Hawk Point"
    assert d["checks"] == [{"name": "x", "status": "PASS", "detail": "d", "hint": ""}]
    assert d["verdict"] == {"can_run_llm": True, "summary": "ok", "detail": "",
                            "recommendation": ""}


def test_machine_report_failed_reflects_a_failing_check():
    rep = machine.MachineReport(device=_dev(),
                                checks=[Check("a", Status.FAIL, "d"),
                                        Check("b", Status.PASS, "d")])
    assert rep.failed is True
    assert machine.MachineReport(device=_dev(), checks=[]).failed is False


def test_the_memlock_read_has_one_home_in_production():
    """#165: the RLIMIT_MEMLOCK read exists ONCE. Before, `xdna-npu validate`
    passed at >=256 MiB while `xdna-embed info` demanded unlimited -- two
    criteria, two answers on the same machine. AST scan: the `getrlimit`
    attribute appears in exactly one production module (xdna_npu/validate.py),
    and the threshold is the single MEMLOCK_PASS_BYTES constant there.

    NEGATIVE CONTROL: re-add `resource.getrlimit(...)` to engine/cli.py (the old
    info block) and this goes RED."""
    hits = []
    for pkg in ("engine", "xdna_npu"):
        for f in (ROOT / pkg).rglob("*.py"):
            if "__pycache__" in f.parts:
                continue
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "getrlimit":
                    hits.append(str(f.relative_to(ROOT)))
    assert hits == ["xdna_npu/validate.py"], hits
    assert validate.MEMLOCK_PASS_BYTES == 256 * 1024 * 1024
    src = (ROOT / "xdna_npu/validate.py").read_text(encoding="utf-8")
    # the threshold is DERIVED from the constant in both the check and nowhere
    # restated as a magic number
    assert "if ml >= MEMLOCK_PASS_BYTES:" in src


@pytest.mark.parametrize("arm", ["unlimited", "big", "small", "unknown"])
def test_engine_info_and_validate_print_the_same_memlock_verdict(
        capsys, monkeypatch, arm):
    """The two CLIs read the same assessment: `xdna-embed info` must print the
    status word and detail `xdna_npu.validate.memlock_check` computes for the
    same RLIMIT_MEMLOCK. NEGATIVE CONTROL: give info its own criterion again and
    one of the arms disagrees."""
    import resource
    import xdna_npu.ioctl as ioctl
    from engine import cli as ecli

    if arm == "unknown":
        def refuse(*_a):
            raise OSError("refused")
        monkeypatch.setattr(resource, "getrlimit", refuse)
    else:
        val = {"unlimited": (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
               "big": (300 * 1024 * 1024, 300 * 1024 * 1024),
               "small": (64 * 1024 * 1024, 64 * 1024 * 1024)}[arm]
        monkeypatch.setattr(resource, "getrlimit", lambda res: val)

    monkeypatch.setattr(validate, "memlock_dropin_installed", lambda: False)
    chk = validate.memlock_check()
    monkeypatch.setattr(ioctl, "find_device_node", lambda: None)
    monkeypatch.setattr(ecli, "gpu_name", lambda: "")
    ecli.cmd_info(None)
    out = capsys.readouterr().out
    assert f"[{chk.status.value}]" in out, (arm, chk)
    assert chk.detail in out, (arm, chk)
    if arm == "small":
        assert chk.status is Status.FAIL
    elif arm == "unknown":
        assert chk.status is Status.WARN
    else:
        assert chk.status is Status.PASS
