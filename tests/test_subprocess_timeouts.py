"""Every subprocess launch is bounded, and a hang is a diagnosable outcome (#99).

A diagnostic tool that hangs is indistinguishable from a hung device: CI reports
"a hang", not a cause. For each of the six unbounded launches this pins:

  (a) the call carries a ``timeout`` kwarg with the EXACT named bound. The stub
      records kwargs, so "no timeout" (None) and "wrong constant" both fail;
  (b) a ``subprocess.TimeoutExpired`` surfaces as the module's own diagnosis --
      never a raw traceback and never a silent hang:
        enable.py   -> RuntimeError naming tool + bound (+ implication)
        validate.py -> None from _pacman_installed (cannot read as False) and
                       a WARN check, because "pacman timed out" != "no xrt"
        verdict.py  -> no raise, and NO guessed arch from a silent ROCm
        engine/cli  -> an "unavailable (no answer in 300 s)" bench row
        cli.py      -> printed failure naming pip + 600 s, exit 124
plus one AST guard: every ``subprocess`` launch in the two production packages
carries a timeout, so the invariant cannot silently regress (serve/ and iron/
are frozen measurement records, ADR-0001; tests may stay unbounded).

No device, no root, no real subprocess: every test stubs the launch.
"""
import argparse
import ast
import os
import pathlib
import subprocess

import pytest

from engine import cli as engine_cli
from xdna_npu import cli as npu_cli, embed, enable, validate, verdict
from xdna_npu.detect import NpuDevice
from xdna_npu.ioctl import PROBE_TIMEOUT


@pytest.fixture(autouse=True)
def _never_exec_and_no_raw_subprocess(monkeypatch):
    """Mirror test_runner_enable's exec guard (enable re-execs under sudo, and
    os.execvp replaces the pytest process), and forbid every subprocess API
    except ``run``: a regression from run to ``call`` must fail loudly here --
    call does NOT kill the child on timeout, which is the exact hang this
    issue fixes. (Tests below patch ``run`` per module; a forgotten patch
    would otherwise execute a real tool.)"""
    def boom_exec(*args):
        raise AssertionError(f"enable.py attempted a re-exec: {args}")

    def make_boom(name):
        def boom(*args, **kwargs):
            raise AssertionError(
                f"subprocess.{name} must not be used; only subprocess.run "
                "kills the child on timeout (#99)")
        return boom

    monkeypatch.setattr(os, "execvp", boom_exec)
    for name in ("call", "check_call", "check_output", "Popen"):
        monkeypatch.setattr(subprocess, name, make_boom(name))


class Recorder:
    """subprocess.run stand-in: records (cmd, kwargs), then raises
    TimeoutExpired or answers. `raise_on` selects which commands hang,
    `answer` is the stdout for the others (str, or cmd -> str)."""

    def __init__(self, raise_on=None, answer="", returncode=0):
        self.calls = []
        self._raise_on = raise_on or (lambda cmd: True)
        self._answer = answer
        self._rc = returncode

    def __call__(self, cmd, *args, **kwargs):
        self.calls.append((cmd, kwargs))
        if self._raise_on(cmd):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))
        out = self._answer(cmd) if callable(self._answer) else self._answer
        return subprocess.CompletedProcess(cmd, self._rc, stdout=out, stderr="")


def test_examine_timeout_names_tool_and_bound(monkeypatch):
    """`xrt-smi examine` hung -> RuntimeError naming tool + bound + implication
    (through enable()'s power_mode_error, since enable() catches Exception)."""
    monkeypatch.setattr(enable.shutil, "which", lambda n: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    rec = Recorder()
    monkeypatch.setattr(enable.subprocess, "run", rec)
    with pytest.raises(RuntimeError) as exc:
        enable.set_power_mode("performance")
    msg = str(exc.value)
    assert "xrt-smi examine did not answer within 15s" in msg, msg
    assert "amdxdna" in msg and "dmesg" in msg, msg      # the implication
    cmd, kw = rec.calls[0]
    assert cmd == ["/usr/bin/xrt-smi", "examine"]
    assert kw["timeout"] == PROBE_TIMEOUT == 15          # exact value, one home
    assert len(rec.calls) == 1                           # configure never launched


def test_configure_timeout_names_tool_and_bound(monkeypatch):
    """`xrt-smi configure` hung -> RuntimeError naming tool + its OWN bound
    (SET_STATE is a state write, deliberately not the probe bound), and the
    BDF fold: examine still feeds _parse_bdf, configure still gets -d <bdf>."""
    monkeypatch.setattr(enable.shutil, "which", lambda n: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    rec = Recorder(raise_on=lambda cmd: "configure" in cmd,
                   answer="Available devices: [0000:c8:00.1] amdnpu")
    monkeypatch.setattr(enable.subprocess, "run", rec)
    with pytest.raises(RuntimeError, match="configure did not answer within 30s"):
        enable.set_power_mode("performance")
    by_tool = {"examine": None, "configure": None}
    for cmd, kw in rec.calls:
        by_tool[cmd[1]] = kw
    assert by_tool["examine"]["timeout"] == PROBE_TIMEOUT == 15
    assert by_tool["configure"]["timeout"] == enable.XRT_SMI_CONFIGURE_TIMEOUT == 30
    configure_cmd = [c for c, _ in rec.calls if "configure" in c][0]
    assert configure_cmd[-2:] == ["-d", "0000:c8:00.1"], configure_cmd


def test_enable_reports_the_hang_not_a_traceback(monkeypatch):
    """`xdna-npu enable` must surface the timeout as power_mode_error -- the
    diagnosable outcome in the results dict -- and still report the memlock
    fix that DID succeed."""
    monkeypatch.setattr(enable.shutil, "which", lambda n: "/usr/bin/xrt-smi")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(enable, "install_memlock_limits",
                        lambda: ("/etc/security/limits.d/99-amd-npu.conf", ""))
    monkeypatch.setattr(enable.subprocess, "run", Recorder())
    res = enable.enable()
    assert "did not answer within 15s" in res["power_mode_error"], res
    assert "99-amd-npu.conf" in res["memlock"], res


def test_pacman_query_is_bounded_and_a_timeout_cannot_read_as_absent(monkeypatch):
    """The pacman probe carries the shared PROBE_TIMEOUT, and a hang returns
    None -- NOT False, which would make the doctor claim "xrt not installed"
    while the real cause is a locked package DB."""
    monkeypatch.setattr(validate.shutil, "which", lambda n: "/usr/bin/pacman")
    rec = Recorder()
    monkeypatch.setattr(validate.subprocess, "run", rec)
    assert validate._pacman_installed("xrt") is None
    cmd, kw = rec.calls[0]
    assert cmd == ["pacman", "-Q", "xrt"]
    assert kw["timeout"] == PROBE_TIMEOUT == 15


def _dev():
    return NpuDevice(pci_address="0000:c9:00.1", vendor_id=0x1022, device_id=0x1502,
                     driver="amdxdna", sysfs_path=None, device_node=None,
                     codename=None, xdna_gen=None, aie_family=None, aie_info=None,
                     firmware_loaded=None, firmware_files=[])


def _stack(monkeypatch, pacman):
    """validate_stack with everything pinned but the pacman probe: pacman's
    `which` decides whether the probe runs; xrt-smi is off PATH."""
    monkeypatch.setattr(validate.shutil, "which",
                        lambda n: "/usr/bin/pacman" if n == "pacman" else None)
    monkeypatch.setattr(validate, "_xrt_plugin_present", lambda: False)
    monkeypatch.setattr(validate.subprocess, "run", pacman)

    def run():
        return [c for c in validate.validate_stack(_dev())
                if c.name == "XRT userspace runtime"][0]
    return run


def test_stack_check_warns_not_fails_when_pacman_is_silent(monkeypatch):
    """pacman hung AND no xrt-smi on PATH -> WARN naming tool + bound, never
    the FAIL "xrt not installed" (that would misdiagnose a locked DB)."""
    check = _stack(monkeypatch, Recorder())()
    assert check.status is validate.Status.WARN
    assert "pacman -Q xrt did not answer within 15s" in check.detail, check.detail
    assert check.hint, "a could-not-conclude must stay actionable"


def test_xrt_absent_still_fails_and_installed_still_passes(monkeypatch):
    """The refactor must not move the two normal outcomes: pacman ANSWERING
    'not installed' (rc 1) with no CLI -> FAIL; answering 'installed' -> PASS
    with the unchanged detail line."""
    absent = _stack(monkeypatch,
                    Recorder(raise_on=lambda cmd: False, returncode=1))()
    assert absent.status is validate.Status.FAIL
    assert absent.detail == "xrt not installed"

    installed = _stack(monkeypatch,
                       Recorder(raise_on=lambda cmd: False))()
    assert installed.status is validate.Status.PASS
    assert installed.detail == "xrt / xrt-smi present"


ROCM = ("    Name:                    AMD Radeon 780M Graphics\n"
        "      Name:                    amdgcn-amd-amdhsa--gfx1103\n")
LSPCI = ("c8:00.0 VGA compatible controller [0300]: "
         "Advanced Micro Devices, Inc. [AMD/ATI] Phoenix1 (rev c2)\n")


def test_igpu_probes_carry_the_shared_probe_bound(monkeypatch):
    """Both hardware probes (lspci, rocminfo) are bounded, by the ONE home
    constant -- rocminfo used to carry its 15 inline, where it could drift."""
    rec = Recorder(raise_on=lambda cmd: False,
                   answer=lambda cmd: ROCM if "rocminfo" in cmd[0] else LSPCI)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    name, gfx = verdict._igpu()
    assert gfx == "gfx1103" and "Phoenix1" in name
    assert [kw["timeout"] for _, kw in rec.calls] == [PROBE_TIMEOUT, PROBE_TIMEOUT]
    assert [kw["timeout"] for _, kw in rec.calls] == [15, 15]


def test_rocminfo_timeout_does_not_yield_a_guessed_arch(monkeypatch):
    """The diagnosable outcome in verdict's degrade-don't-raise taxonomy: a
    SILENT rocminfo is not evidence about the ISA, so the marketing-name guess
    must NOT fire -- a guessed gfx1100 on a gfx1103 box exports an override
    that fails to compile. (rocminfo ABSENT may still guess: that case is
    pinned by test_verdict.py and stays green.)"""
    rec = Recorder(raise_on=lambda cmd: "rocminfo" in cmd[0],
                   answer=lambda cmd: ROCM if "rocminfo" in cmd[0] else LSPCI)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    name, gfx = verdict._igpu()
    assert "Phoenix1" in name                 # the name WAS read (and 'Phoenix'
    assert gfx is None                        # IS a guess trigger) -- still no guess
    assert [kw["timeout"] for _, kw in rec.calls] == [15, 15]


def test_silent_rocm_surfaces_in_the_recommendation(monkeypatch):
    """assess() then says where the arch question ended: 'not read from
    rocminfo' -- naming the tool -- and never recommends the guessed arch."""
    rec = Recorder(raise_on=lambda cmd: "rocminfo" in cmd[0],
                   answer=lambda cmd: ROCM if "rocminfo" in cmd[0] else LSPCI)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    from xdna_npu.ioctl import AieInfo
    dev = NpuDevice(
        pci_address="0000:c9:00.1", vendor_id=0x1002, device_id=0x1502,
        driver="amdxdna", sysfs_path=None, device_node="/dev/accel/accel0",
        codename="Phoenix", xdna_gen="XDNA 1", aie_family="AIE2",
        aie_info=AieInfo(cols=5, rows=8, col_size=16,
                         aie_version_major=2, aie_version_minor=0),
        firmware_loaded=None)
    v = verdict.assess(dev)
    assert "arch not read from rocminfo" in v.recommendation
    assert "gfx1100" not in v.recommendation


def test_lspci_timeout_degrades_without_raising(monkeypatch):
    """lspci hung -> no iGPU name (its existing degrade path), while rocminfo
    still answers: the arch question is independent of the name."""
    rec = Recorder(raise_on=lambda cmd: "lspci" in cmd[0], answer=ROCM)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    name, gfx = verdict._igpu()
    assert name is None and gfx == "gfx1103"
    assert [kw["timeout"] for _, kw in rec.calls] == [15, 15]


def test_bench_subprocess_timeout_becomes_an_unavailable_row(monkeypatch):
    """The re-exec'd bench worker hung -> one diagnosable row in the SAME
    shape as the other unavailable rows, naming the backend and the bound --
    a hung backend must not hang `bench -b all` with no output."""
    rec = Recorder()
    monkeypatch.setattr(engine_cli.subprocess, "run", rec)
    rows = engine_cli._bench_one_subprocess("minilm", "cpu", "1,8")
    assert len(rows) == 1, rows
    assert rows[0].startswith("cpu"), rows
    assert "unavailable" in rows[0] and "no answer in 300s" in rows[0], rows[0]
    assert "hung backend" in rows[0], rows[0]
    cmd, kw = rec.calls[0]
    assert kw["timeout"] == engine_cli.BENCH_SUBPROCESS_TIMEOUT == 300


def test_installer_timeout_is_reported_not_hung(monkeypatch, capsys):
    """pip hung on the wheel install -> printed failure naming pip + the 600 s
    bound and exit 124 (coreutils timeout convention); no hang, no traceback.
    Must use subprocess.run (kills the child), not .call (leaves it running)."""
    import shutil
    monkeypatch.setattr(shutil, "which", lambda n: None)   # no uv -> the pip path
    rec = Recorder()
    monkeypatch.setattr(npu_cli.subprocess, "run", rec)
    rc = npu_cli.cmd_embed_setup(argparse.Namespace(python="/py312"))
    assert rc == 124
    out = capsys.readouterr().out
    assert "pip did not finish within 600s" in out, out
    assert "embed-setup" in out, out            # the re-run path stays named
    cmd, kw = rec.calls[0]
    assert cmd[:3] == ["/py312", "-m", "pip"], cmd
    assert kw["timeout"] == embed.INSTALL_TIMEOUT == 600


def test_every_subprocess_launch_is_bounded():
    """AST guard over the two production packages: every subprocess launch
    carries a timeout kwarg. This is the permanent form of the invariant --
    on main it names the six unbounded sites; any new unbounded launch fails
    here with file:line. serve/ and iron/ are frozen (ADR-0001) and out of
    scope; tests/ intentionally keeps full control of its own launches."""
    root = pathlib.Path(__file__).resolve().parents[1]
    targets = sorted((root / "xdna_npu").glob("*.py")) + \
        sorted((root / "engine").glob("*.py"))
    assert len(targets) >= 10, "the scan must see both packages"
    offenders = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"run", "call", "check_call",
                                           "check_output", "Popen"}
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"
                    and not any(kw.arg == "timeout" for kw in node.keywords)):
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not offenders, f"subprocess launches without a timeout: {offenders}"
