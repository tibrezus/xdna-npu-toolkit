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
from __future__ import annotations  # PEP 604 union at line 726 breaks 3.9 collection (#138)
import ast
import os
import pathlib
import subprocess

import pytest

from engine import bench
from xdna_npu import cli as npu_cli, embed, enable, validate, verdict
from xdna_npu.detect import NpuDevice
from xdna_npu.timeouts import MODEL_RUN_TIMEOUT, PROBE_TIMEOUT


@pytest.fixture(autouse=True)
def _no_raw_subprocess(monkeypatch):
    """Forbid every subprocess API except ``run``.

    The exec guard is NOT re-declared here: #102 moved it to tests/conftest.py,
    autouse for every module, so patching os.execvp again in this file would be
    a second home for one hazard.

    ``call``/``check_call``/``check_output``/``Popen`` are banned because
    production keeps ONE launch API and the stubs below patch only ``run``:
    a launch through any other API would execute a real tool on this machine
    instead of hitting the stub. Not because ``call`` leaks children -- measured,
    CPython's ``call`` is ``with Popen(...) as p: p.wait(timeout)`` plus ``p.kill()``,
    so it kills and reaps on timeout exactly like ``run``.
    """
    def make_boom(name):
        def boom(*args, **kwargs):
            raise AssertionError(
                f"subprocess.{name} must not be used: production launches "
                "through subprocess.run, the one API these stubs intercept "
                "(call kills its child on timeout too -- measured; it is "
                "banned for stub coverage, not child cleanup)")
        return boom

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
    # The timeout diagnosis is a taxonomy member now (DeviceOperationError --
    # a wedged driver is the device failing to answer), so the boundary can
    # and must name the category's remedy (finding 3 + 2, #101 review).
    assert "xdna-npu validate" in res["power_mode_error"], res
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
    # S607 (#96): the gate resolved pacman via which(); the probe must invoke
    # THAT absolute path, not re-race $PATH on the bare name.
    assert cmd == ["/usr/bin/pacman", "-Q", "xrt"]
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
    the FAIL "xrt not installed" (that would misdiagnose a locked DB). The
    hint must make sense IN this branch: xrt-smi was just established absent
    from PATH, so "if `xrt-smi --version` works, ignore this" is
    self-contradictory (review finding 4)."""
    check = _stack(monkeypatch, Recorder())()
    assert check.status is validate.Status.WARN
    assert "pacman -Q xrt did not answer within 15s" in check.detail, check.detail
    assert check.hint, "a could-not-conclude must stay actionable"
    assert "xrt-smi" not in check.hint, check.hint   # no remedies via an absent tool
    assert "idle" in check.hint or "pacman" in check.hint, check.hint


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


def _stage_verdict_probes(monkeypatch):
    """Production resolves its probes via shutil.which and invokes the
    resolved absolute path (S607, #96); the stubs answer for whichever path
    is passed, so pin BOTH resolver seams to stand-ins. Without this, these
    tests were env-dependent: whether the lspci arm runs at all depended on
    the runner's REAL PATH (CI's runner resolves neither lspci nor rocminfo).
    Staging _ROCM_ROCMINFO onto the same path also pins the dedup to one
    rocminfo probe everywhere."""
    monkeypatch.setattr(verdict.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(verdict, "_ROCM_ROCMINFO", "/usr/bin/rocminfo")


def test_igpu_probes_carry_the_shared_probe_bound(monkeypatch):
    """Both hardware probes (lspci, rocminfo) are bounded, by the ONE home
    constant -- rocminfo used to carry its 15 inline, where it could drift."""
    rec = Recorder(raise_on=lambda cmd: False,
                   answer=lambda cmd: ROCM if "rocminfo" in cmd[0] else LSPCI)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    _stage_verdict_probes(monkeypatch)
    name, gfx, hung = verdict._igpu()
    assert gfx == "gfx1103" and "Phoenix1" in name and hung == set()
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
    _stage_verdict_probes(monkeypatch)
    name, gfx, hung = verdict._igpu()
    assert "Phoenix1" in name and hung == {"rocminfo"}   # the name WAS read (and
    assert gfx is None                                   # 'Phoenix' IS a guess trigger)
    assert [kw["timeout"] for _, kw in rec.calls] == [15, 15]


def test_silent_rocm_surfaces_in_the_recommendation(monkeypatch):
    """assess() then says where the arch question ended: the hang itself,
    naming rocminfo + the bound + the wedged-driver implication (#99 review:
    the old string carried no bound and no implication) -- and never the
    guessed arch."""
    rec = Recorder(raise_on=lambda cmd: "rocminfo" in cmd[0],
                   answer=lambda cmd: ROCM if "rocminfo" in cmd[0] else LSPCI)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    # Staged so the lspci arm RUNS on every machine. Without it the test
    # passes VACUOUSLY on a CI runner: which("lspci") -> None leaves `name`
    # None, the Phoenix1 guess branch below never fires, and the
    # `gfx1100 not in recommendation` assertion proves nothing -- it
    # passes for the wrong reason. The mutation (drop the guess suppression)
    # only bites when the guess is reachable.
    _stage_verdict_probes(monkeypatch)
    from xdna_npu.ioctl import AieInfo
    dev = NpuDevice(
        pci_address="0000:c9:00.1", vendor_id=0x1002, device_id=0x1502,
        driver="amdxdna", sysfs_path=None, device_node="/dev/accel/accel0",
        codename="Phoenix", xdna_gen="XDNA 1", aie_family="AIE2",
        aie_info=AieInfo(cols=5, rows=8, col_size=16,
                         aie_version_major=2, aie_version_minor=0),
        firmware_loaded=None)
    v = verdict.assess(dev)
    assert "rocminfo did not answer within 15s" in v.recommendation, v.recommendation
    assert "dmesg" in v.recommendation, v.recommendation     # the implication
    assert "gfx1100" not in v.recommendation


def test_lspci_timeout_degrades_without_raising(monkeypatch):
    """lspci hung -> no iGPU name (its existing degrade path), while rocminfo
    still answers: the arch question is independent of the name."""
    rec = Recorder(raise_on=lambda cmd: "lspci" in cmd[0], answer=ROCM)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    _stage_verdict_probes(monkeypatch)
    name, gfx, hung = verdict._igpu()
    assert name is None and gfx == "gfx1103" and hung == {"lspci"}
    assert [kw["timeout"] for _, kw in rec.calls] == [15, 15]


def test_lspci_timeout_is_not_silent_in_the_verdict(monkeypatch):
    """The old `except Exception: pass` swallowed a hung lspci entirely: no
    iGPU line, no explanation, no bound -- the user could not tell a probe
    was tried. The verdict must name the tool + bound where the user reads
    (#99 review finding 3), without touching the healthy 'Detected iGPU'
    shape."""
    rec = Recorder(raise_on=lambda cmd: "lspci" in cmd[0], answer=ROCM)
    monkeypatch.setattr(verdict.subprocess, "run", rec)
    _stage_verdict_probes(monkeypatch)
    from xdna_npu.ioctl import AieInfo
    dev = NpuDevice(
        pci_address="0000:c9:00.1", vendor_id=0x1002, device_id=0x1502,
        driver="amdxdna", sysfs_path=None, device_node="/dev/accel/accel0",
        codename="Phoenix", xdna_gen="XDNA 1", aie_family="AIE2",
        aie_info=AieInfo(cols=5, rows=8, col_size=16,
                         aie_version_major=2, aie_version_minor=0),
        firmware_loaded=None)
    v = verdict.assess(dev)
    assert "lspci did not answer within 15s" in v.detail, v.detail


def test_bench_subprocess_timeout_becomes_an_unavailable_row(monkeypatch):
    """The re-exec'd bench worker hung -> one diagnosable row in the SAME
    shape as the other unavailable rows, naming the backend and the bound --
    a hung backend must not hang `bench -b all` with no output."""
    rec = Recorder()
    # #168: the bench runner (and its bound) lives in engine/bench.py
    monkeypatch.setattr(bench.subprocess, "run", rec)
    rows = bench.run_subprocess("minilm", "cpu", "1,8")
    assert len(rows) == 1, rows
    line = bench.render_row(rows[0])
    assert rows[0].tag == "cpu" and line.startswith("cpu"), rows[0]
    assert "unavailable" in line and "no answer in 300s" in line, line
    assert "hung backend" in line, line
    cmd, kw = rec.calls[0]
    assert kw["timeout"] == bench.MODEL_RUN_TIMEOUT == 300        # one home:
    assert bench.MODEL_RUN_TIMEOUT is MODEL_RUN_TIMEOUT            # not a copy
    # The value being equal would pass any equality assert, so pin the
    # SOURCE too: the bench worker must use the imported name, not re-inline
    # 300 (the old local constant was exactly that duplication, review 6).
    src = pathlib.Path(bench.__file__).read_text(encoding="utf-8")
    assert "timeout=MODEL_RUN_TIMEOUT" in src, "bench bound is not the imported name"
    assert "timeout=300" not in src and "= 300" not in src, "300 re-inlined"


def test_installer_timeout_is_reported_not_hung(monkeypatch, capsys):
    """pip hung on the wheel install -> printed failure naming pip + the 600 s
    bound and exit 124 (coreutils timeout convention); no hang, no traceback.
    The launch goes through subprocess.run -- the package's one launch API,
    which is what the stub intercepts. (``call`` would also kill and reap the
    child on timeout -- measured -- so run-vs-call is API uniformity, not
    cleanup.) The index URL must be embed.AMD_INDEX, not an inline literal
    (one home for install facts, #94)."""
    import shutil
    monkeypatch.setattr(shutil, "which", lambda n: None)   # no uv -> the pip path
    rec = Recorder()
    monkeypatch.setattr(npu_cli.subprocess, "run", rec)
    rc = npu_cli.cmd_embed_setup(npu_cli.build_parser().parse_args(
        ["embed-setup", "--python", "/py312"]))
    assert rc == 124
    out = capsys.readouterr().out
    assert "pip did not finish within 600s" in out, out
    assert "embed-setup" in out, out            # the re-run path stays named
    cmd, kw = rec.calls[0]
    assert cmd[:3] == ["/py312", "-m", "pip"], cmd
    assert embed.AMD_INDEX in cmd, cmd          # the index URL is the named fact
    assert kw["timeout"] == embed.INSTALL_TIMEOUT == 600





def test_installer_names_uv_pip_when_uv_is_the_installer(monkeypatch, capsys):
    """The uv path used to print "pip" in the timeout diagnosis while the
    child was `uv pip install` -- a diagnosis naming the wrong tool. The uv
    path must name `uv pip` (review finding 6), with the same bound and the
    same AMD_INDEX home."""
    import shutil
    monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/uv" if n == "uv" else None)
    rec = Recorder()
    monkeypatch.setattr(npu_cli.subprocess, "run", rec)
    rc = npu_cli.cmd_embed_setup(npu_cli.build_parser().parse_args(
        ["embed-setup", "--python", "/py312"]))
    assert rc == 124
    out = capsys.readouterr().out
    assert "uv pip did not finish within 600s" in out, out
    cmd, kw = rec.calls[0]
    assert cmd[:3] == ["/usr/bin/uv", "pip", "install"], cmd
    assert embed.AMD_INDEX in cmd, cmd
    assert kw["timeout"] == embed.INSTALL_TIMEOUT == 600


# Launch APIs that take NO timeout parameter at all (measured on 3.12 and 3.14
# via inspect.signature), so the guard refuses them rather than bounding them.
UNBOUNDED_BY_CONSTRUCTION = {"system", "popen"}
SHELL_HELPERS = {"getoutput", "getstatusoutput"}


def _unbounded_launches(root: pathlib.Path) -> list[str]:
    """Every subprocess/os launch site under `root` without a usable bound.

    Shared by the real-tree CI gate (test_every_subprocess_launch_is_bounded)
    and the synthetic-tree discrimination tests: the synthetic tests prove
    this helper tells broken from correct (a guard that cannot fail is itself
    a defect), the real-tree test runs it as the gate.

    Rules, and their exact scope:

    * ``subprocess.run/call/check_call/check_output`` must carry a literal
      ``timeout=`` kwarg whose value is not ``None``. A named constant or a
      variable passes (static analysis cannot resolve it); a literal None
      does not. `**kwargs`-forwarded timeouts are undecatable and are
      reported.
    * ``subprocess.Popen`` is refused outright: it has NO ``timeout``
      parameter (a literal ``Popen(..., timeout=...)`` is a TypeError), so
      "carries timeout=" cannot be its rule -- production launches through
      ``subprocess.run`` (one launch API).
    * The same two rules apply through ``import subprocess as sp`` aliases
      and ``from subprocess import run`` imports.
    * ``os.system`` / ``os.popen`` and ``subprocess.getoutput`` /
      ``subprocess.getstatusoutput`` are refused outright: unbounded by
      construction -- measured on 3.12 AND 3.14 via inspect.signature, none of
      the four takes a timeout parameter (the get* forms are shell=True
      check_output wrappers), so "carries timeout=" cannot be their rule.
    * Both rules survive ALIASES in every direction: ``import subprocess as sp``,
      ``from subprocess import run [as r]``, ``import os as o``,
      ``from os import system [as sh]``, ``from subprocess import getoutput``.
    * Known static-analysis limits, deliberate not accidental: a launch reached
      through a dynamic attribute (``getattr(subprocess, "run")``), rebound to a
      name (``f = subprocess.run``), wrapped by ``functools.partial``, imported
      with ``from subprocess import *``, or built by ``__import__`` is unresolvable
      by AST and is NOT caught. The gate covers code that reads, which is what a
      reviewer can audit; the synthetic tests pin every form the guard DOES claim.
    * The scan is recursive (``rglob``): a subpackage is not an escape hatch.
    """
    bounded = {"run", "call", "check_call", "check_output"}
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_aliases: set[str] = set()
        os_aliases: set[str] = set()
        from_subprocess: dict[str, str] = {}      # local name -> real name
        from_os: set[str] = set()                 # `from os import system`
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "subprocess":
                        module_aliases.add(a.asname or "subprocess")
                    elif a.name == "os":
                        os_aliases.add(a.asname or "os")
            elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
                for a in node.names:
                    from_subprocess[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom) and node.module == "os":
                for a in node.names:
                    if a.name in UNBOUNDED_BY_CONSTRUCTION:
                        from_os.add(a.asname or a.name)
        rel = path.relative_to(root)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            # `subprocess.run(...)` / `sp.call(...)` / `os.system(...)`
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                mod, fn = node.func.value.id, node.func.attr
                if mod in module_aliases and fn == "Popen":
                    offenders.append(f"{rel}:{node.lineno} subprocess.Popen has no "
                                     "timeout= parameter; launch via subprocess.run")
                    continue
                if mod in module_aliases and fn in bounded:
                    _check_bound(node, fn, rel, offenders)
                elif mod in os_aliases and fn in UNBOUNDED_BY_CONSTRUCTION:
                    offenders.append(f"{rel}:{node.lineno} os.{fn} is unbounded by "
                                     "construction; launch via subprocess.run")
                elif mod in module_aliases and fn in SHELL_HELPERS:
                    offenders.append(f"{rel}:{node.lineno} subprocess.{fn} has no "
                                     "timeout parameter; launch via subprocess.run")
            # `run(...)` from `from subprocess import run [as r]`
            elif isinstance(node.func, ast.Name) and node.func.id in from_subprocess:
                real = from_subprocess[node.func.id]
                if real == "Popen":
                    offenders.append(f"{rel}:{node.lineno} subprocess.Popen has no "
                                     "timeout= parameter; launch via subprocess.run")
                elif real in bounded:
                    _check_bound(node, real, rel, offenders)
                elif real in SHELL_HELPERS:
                    offenders.append(f"{rel}:{node.lineno} subprocess.{real} has no "
                                     "timeout parameter; launch via subprocess.run")
            elif isinstance(node.func, ast.Name) and node.func.id in from_os:
                offenders.append(f"{rel}:{node.lineno} os.{node.func.id} is unbounded by "
                                 "construction; launch via subprocess.run")
    return offenders


def _check_bound(node: ast.Call, fn: str, rel: pathlib.Path,
                 offenders: list[str]) -> None:
    """Flag a bounded-API launch whose timeout kwarg is missing or literally None."""
    kw = next((k for k in node.keywords if k.arg == "timeout"), None)
    if kw is None:
        offenders.append(f"{rel}:{node.lineno} subprocess.{fn} without a timeout kwarg")
    elif isinstance(kw.value, ast.Constant) and kw.value.value is None:
        offenders.append(f"{rel}:{node.lineno} subprocess.{fn}(timeout=None) "
                         "-- None is not a bound")


def _partial_path_launches(root: pathlib.Path) -> list[str]:
    """Every production launch whose argv[0] is a PATH-RESOLVED NAME rather
    than an absolute path (#96, S607). Ruff's S607 inspects the literal it
    is handed and goes BLIND the moment argv[0] is indirect:

        probe = ["ldd", "-r", XRT_PLUGIN]      # ruff never sees "ldd"
        subprocess.run(probe, ...)             # <- the launch

    A rule cannot close a hole created by indirection, so this scan does.

    PER-SCOPE, NOT PER-MODULE. A flat module-wide name map is wrong twice
    over: two functions binding the same name cross-contaminate (a false
    positive on correct code), and two branches binding one name overwrite
    each other in walk order (a false negative that hides the hazard). Each
    function/class body is analysed as its own scope, and a name's LITERAL
    bindings within a scope are collected as a SET -- if ANY branch binds a
    bare name, that branch can launch it, so the launch is flagged.
    Forms recognised: list AND tuple literals, plain and ANNOTATED assignment
    (`probe: list[str] = [...]`), `args=` passed as a keyword, a name bound
    to a bare STRING used as argv[0] inside a list, aliasing (`b = a`)
    resolved to a fixed point (bounded loop, a cycle cannot spin), `from
    subprocess import run [as r]`, `import subprocess as sp`, and the
    `os.exec*` family -- whose argv[0] IS the escalation hazard in enable.py.

    Deliberate limits, same policy as the timeout gate: argv[0] built at
    RUNTIME (``shutil.which(...)`` result, an f-string, a concatenation, a
    call) is not statically a bare name and is NOT flagged -- flagging it
    would cry wolf on correct resolve-once code. Dynamic dispatch
    (``getattr``, ``functools.partial``, rebound names, ``*`` imports) is
    unresolvable by AST and unclaimed. The synthetic test pins every form
    this guard DOES claim."""
    launchers = {"run", "call", "check_call", "check_output", "Popen"}
    execs = {"execve", "execv", "execvp", "execvpe"}
    offenders: list[str] = []

    def collect(body: list[ast.stmt]) -> list[ast.stmt]:
        """Statements that bind names FOR the launches in this scope. Python
        has NO block scope: an if/try/for/while/match body shares the
        enclosing function's (or module's) names, so all of their statements
        belong here -- otherwise `probe = ["ldd", ...]` in one branch is
        masked by `probe = ["/usr/bin/xrt-smi", ...]` in another, and the
        masking depends on ast.walk VISIT ORDER, i.e. on nothing. A nested
        function/class is NOT collected: it starts a new scope, which is
        what keeps two functions binding one name from cross-contaminating."""
        out: list[ast.stmt] = []
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                out.append(stmt)        # the def itself is in this scope...
                continue                # ...its body is not
            out.append(stmt)
            for attr in ("body", "orelse", "finalbody"):
                out.extend(collect(getattr(stmt, attr, None) or []))
            for handler in getattr(stmt, "handlers", None) or []:
                out.extend(collect(handler.body))
            for case in getattr(stmt, "cases", None) or []:
                out.extend(collect(case.body))
        return out

    def scopes(body: list[ast.stmt]) -> list[list[ast.stmt]]:
        """One scope per function/class, recursively."""
        flat = collect(body)
        found = [flat]
        for stmt in flat:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                found.extend(scopes(stmt.body))
        return found

    def bare(name: str) -> bool:
        return bool(name) and not name.startswith("/")

    def _walk_scope(node: ast.AST):
        """Every node of THIS scope, without descending into a nested
        function/class BODY. `collect()` keeps a def in the scope list
        (its decorators and defaults are evaluated HERE) but not its body;
        a plain ast.walk would re-enter that body and attribute its launches
        and its name bindings to the ENCLOSING scope -- so an inner
        `x = ["/usr/bin/real"]; run(x)` was judged against the outer
        `x = ["ldd"]` and correct code was flagged (a FALSE POSITIVE, the
        class of defect that gets a gate ignored). A control that is only
        green because of such a leak is itself the defect, so the pairing
        is pinned in the synthetic test."""
        yield node
        skip_body = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef))
        for field, value in ast.iter_fields(node):
            if skip_body and field == "body":
                continue          # a def/class body is a separate scope
            if isinstance(value, list):
                for v in value:
                    if isinstance(v, ast.AST):
                        yield from _walk_scope(v)
            elif isinstance(value, ast.AST):
                yield from _walk_scope(value)

    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_aliases: set[str] = set()
        from_subprocess: dict[str, str] = {}
        os_aliases: set[str] = set()          # `import os`, `import os as o`
        from_os_exec: set[str] = set()        # `from os import execvp [as e]`
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "subprocess":
                        module_aliases.add(a.asname or "subprocess")
                    elif a.name == "os":
                        os_aliases.add(a.asname or "os")
            elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
                for a in node.names:
                    from_subprocess[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom) and node.module == "os":
                for a in node.names:
                    if a.name in execs:
                        from_os_exec.add(a.asname or a.name)

        for scope in scopes(tree.body):
            scope_root = ast.Module(body=scope, type_ignores=[])
            names: dict[str, set[str]] = {}     # name -> bare argv[0] literals
            aliases: dict[str, set[str]] = {}  # name -> every aliased source
            # SETS throughout: `probe` rebound in two branches, or aliased to
            # two different lists, must keep EVERY candidate. A single stored
            # value let a correct branch mask the bare one -- a FALSE NEGATIVE
            # of exactly the shape the scope fix was meant to remove.
            looped: dict[str, set[str]] = {}   # for-target -> its element literals
            # `scope` already excludes nested def/class BODIES (see collect):
            # a nested binding must not colour this scope's launches.
            for node in scope:
                if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                    src = node.iter
                    if isinstance(src, (ast.List, ast.Tuple)):
                        # UNION: two loops over the same target in one scope
                        # both bind it, and the last one must not mask the
                        # first (same single-value mistake as the alias map).
                        looped.setdefault(node.target.id, set()).update(
                            e.value for e in src.elts
                            if isinstance(e, ast.Constant)
                            and isinstance(e.value, str))
            for node in scope:
                # AnnAssign has `target` (singular); Assign has `targets`.
                if isinstance(node, ast.Assign):
                    targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    targets = [node.target.id]
                else:
                    targets = []
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and \
                        isinstance(node.value, (ast.List, ast.Tuple)):
                    elts = node.value.elts
                    if elts and isinstance(elts[0], ast.Constant) \
                            and isinstance(elts[0].value, str):
                        for t in targets:
                            names.setdefault(t, set()).add(elts[0].value)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)) and \
                        isinstance(node.value, ast.Name):
                    for t in targets:
                        aliases.setdefault(t, set()).add(node.value.id)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)) and \
                        isinstance(node.value, ast.Constant) \
                        and isinstance(node.value.value, str):
                    for t in targets:
                        names.setdefault(t, set()).add(node.value.value)
            # A name may be aliased to more than one list AND rebound; union
            # rather than "only if not already bound", or the first binding
            # wins and the aliased bare candidate disappears.
            for _ in range(len(aliases) + len(names) + 2):
                changed = False
                for t, srcs in aliases.items():
                    # COPY before comparing: setdefault returns the SAME object
                    # stored in names[t], so `merged |= ...` mutates it in
                    # place and `merged != names[t]` is then ALWAYS False --
                    # the loop silently becomes a single pass and a 2-hop
                    # chain written out of order (c = b before b = a) is missed.
                    merged = set(names.get(t, set()))
                    for src in srcs:
                        merged |= names.get(src, set())
                    if merged != names.get(t, set()):
                        names[t] = merged
                        changed = True
                if not changed:
                    break

            def argv0(node: ast.Call, is_exec: bool):
                """The list actually passed: positional argv or args= kwarg.
                os.exec* has a DIFFERENT signature -- its first positional IS
                the executable (a string), and argv follows -- so for that
                family the bare-name check runs on the string itself.
                execvp/execvpe resolve that string against $PATH; that is
                enable.py's hazard, where the race winner re-execs as ROOT."""
                if node.args:
                    return node.args[0]          # for os.exec* this IS the
                    # executable (a string); for subprocess it is the argv
                    # list. The value-extraction below handles both shapes,
                    # so an earlier branch here was dead code.
                # `run(args=probe)`: `args` IS run()'s parameter name, so it
                # may legally arrive as a keyword -- and then node.args is
                # EMPTY, so an early "no positional args" return would blind
                # the whole check to the form it exists for.
                for kw in node.keywords:
                    if kw.arg in ("args", "executable"):
                        return kw.value
                return None

            # Visit each CALL ONCE. `scope` holds compound statements AND
            # their inner statements, so walking every entry reports one
            # launch two or three times -- which inflates the "N offenders
            # on main" figure the docstring quotes (measured: 21 reported
            # for 5 distinct sites) and makes the count meaningless.
            for call in (c for c in _walk_scope(scope_root)
                         if isinstance(c, ast.Call)):
                    # The exec family may arrive as os.execvp(...), `import
                    # os as o` -> o.execvp(...), or `from os import execvp`
                    # -> execvp(...): a hardcoded "os." would hide the hazard
                    # behind the alias.
                    f0 = call.func
                    is_exec = (
                        (isinstance(f0, ast.Attribute)
                         and isinstance(f0.value, ast.Name)
                         and f0.value.id in (os_aliases or {"os"})
                         and f0.attr in execs)
                        or (isinstance(f0, ast.Name) and f0.id in from_os_exec))
                    f, first = call.func, argv0(call, is_exec)
                    if first is None:
                        continue
                    direct = (isinstance(f, ast.Attribute)
                              and isinstance(f.value, ast.Name)
                              and f.value.id in module_aliases
                              and f.attr in launchers)
                    indirect = (isinstance(f, ast.Name)
                                and f.id in from_subprocess
                                and from_subprocess[f.id] in launchers)
                    if not (direct or indirect or is_exec):
                        continue
                    value: str | None = None
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        value = first.value                # os.exec* argv[0]
                    elif (isinstance(first, (ast.List, ast.Tuple)) and first.elts
                            and isinstance(first.elts[0], ast.Constant)
                            and isinstance(first.elts[0].value, str)):
                        value = first.elts[0].value            # literal: ruff sees it
                    elif isinstance(first, (ast.List, ast.Tuple)) and first.elts \
                            and isinstance(first.elts[0], ast.Name) \
                            and first.elts[0].id in names:
                        # ANY binding may be the bare branch; picking an
                        # arbitrary element of a multi-binding name would let
                        # one correct branch mask another.
                        value = next((e for e in names[first.elts[0].id]
                                      if bare(e)), None)
                    elif isinstance(first, ast.Name) and first.id in names:
                        value = next((e for e in names[first.id]
                                      if bare(e)), None)  # whole-argv alias
                    elif (isinstance(first, (ast.List, ast.Tuple)) and first.elts
                          and isinstance(first.elts[0], ast.Name)
                          and first.elts[0].id in looped):
                        # `for cand in ("rocminfo", "/opt/rocm/...")` then
                        # `run([cand])`: verdict.py's original bug, where NO
                        # launch site ever shows a literal bare name -- neither
                        # ruff nor a name-to-argv map sees it, only the iteration
                        # tuple does. ANY bare element of the iterable can be
                        # launched, so ANY bare element flags the loop.
                        value = next((e for e in looped[first.elts[0].id]
                                      if bare(e)), None)
                    if value is not None and bare(value):
                        offenders.append(f"{path.relative_to(root)}:{call.lineno} "
                                         f"launches argv[0]={value!r} resolved from $PATH")
    # Report each launch ONCE. `scope` holds compound statements AND their
    # inner statements, so one launch is reached several times and a raw
    # count would mean nothing (measured: main reported 21, then 12, for
    # 5 distinct sites). The message already identifies file:line + argv[0],
    # so the duplicate is structural; dedupe on it rather than on node
    # identity, which would need `ast` header semantics (a nested def's
    # decorators belong to this scope, its body does not).
    seen: set[str] = set()
    return [o for o in offenders if o not in seen and not seen.add(o)]



def test_every_subprocess_launch_is_bounded():
    """CI gate over the two production packages: every subprocess launch
    carries a usable bound. This is the permanent form of the invariant --
    on main it names the six unbounded sites; any new unbounded launch fails
    here with file:line. serve/ and iron/ are frozen (ADR-0001) and out of
    scope; tests/ intentionally keeps full control of its own launches.
    The helper's discrimination is proven separately on a synthetic tree."""
    root = pathlib.Path(__file__).resolve().parents[1]
    n_xdna = sum(1 for _ in (root / "xdna_npu").rglob("*.py"))
    n_engine = sum(1 for _ in (root / "engine").rglob("*.py"))
    assert n_xdna >= 8 and n_engine >= 4, "the scan must see both packages"
    offenders = list(_unbounded_launches(root / "xdna_npu")) + \
        list(_unbounded_launches(root / "engine"))
    assert not offenders, f"subprocess launches without a usable bound: {offenders}"

# ─── S603 (#96 final stage): the untrusted-input review recorded PER SITE ──

def _s603_shaped_launches(root: pathlib.Path) -> list[tuple[str, int]]:
    """Every production launch shaped like ruff's S603 finding: a subprocess
    call whose argv is NOT entirely literal. MEASURED (not assumed): the rule
    does NOT flag every launch -- `subprocess.run(["/bin/true"], timeout=5)`
    with an all-constant argv produces NO finding, and a call with ANY
    non-Constant argv element does. That IS the rule's definition of "check
    for untrusted input": a literal argv cannot carry input at all, so a
    guard that demanded a leaf on EVERY launch would fight RUF100 the day an
    argv is literalised (RUF100 forbids the leaf; the pin would demand it --
    two guards with no consistent fix, the crying-wolf class the review
    policy bans). This scan mirrors ruff's OWN criterion so leaf-set equality
    is exact in both directions: dynamic-argv launch -> leaf required (ruff
    red without one); literal-argv launch -> leaf FORBIDDEN (RUF100 red with
    one). First-arg is the argv in both (run/call/check_call/check_output/
    Popen take argv positionally here; `args=` keyword is not used in
    production -- the S607 gate pins that shape separately). Dynamic dispatch
    (getattr/functools.partial) is unresolvable by AST and unclaimed, same
    limit as the sibling gates; the exec* family is ruff-S603's non-subject
    and this file's S607 gate's business -- one home per fact."""
    launchers = {"run", "call", "check_call", "check_output", "Popen"}
    out: list[tuple[str, int]] = []
    for pkg in ("xdna_npu", "engine"):
        for f in sorted((root / pkg).rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                if not (isinstance(fn, ast.Attribute) and fn.attr in launchers
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id == "subprocess"):
                    continue
                if not node.args:
                    continue
                argv = node.args[0]
                if isinstance(argv, (ast.List, ast.Tuple)):
                    literal = all(isinstance(e, ast.Constant) for e in argv.elts)
                else:
                    literal = isinstance(argv, ast.Constant)
                if not literal:
                    out.append((f.relative_to(root).as_posix(), node.lineno))
    return out


def test_every_production_s603_site_carries_a_provenance_leaf():
    """CI gate (#147, S603): ruff selects S603, so every production launch
    needs its review verdict. But the RULE alone only says "review this" -- it
    records NOTHING about what the review CONCLUDED. #127's pattern is the home
    for that verdict: an inline `# noqa: S603 -- <reason>` leaf whose reason
    NAMES the argv's PROVENANCE ("argv[0]=shutil.which('xrt-smi') absolute
    (S607 pass)", "argv[0]=sys.executable", "pkg is a module constant"), so the
    next reader sees a CHECKABLE claim, not a dismissal. A reason that cannot
    be checked is the false-noqa class #128 killed.

    Three ways this pin bites: (a) a launch with no leaf is a finding ruff
    flags at LINT time (the rule is selected) AND named here; (b) a leaf
    without a checkable reason goes RED here; (c) the COUNT is pinned, so a
    launch ADDED with a leaf but WITHOUT performing this review is caught.
    RUF100 (selected since #135) already kills a leaf whose finding is GONE.
    What makes the provenance claims REAL rather than prose is the S607 gate
    in this file (`test_every_production_launch_execs_an_absolute_argv0`),
    which AST-proves argv[0] is resolved ONCE -- including the indirection
    ruff cannot see -- so the leaves sit on top of an enforced fact."""
    root = pathlib.Path(__file__).resolve().parents[1]
    sites = _s603_shaped_launches(root)
    assert len(sites) >= 16, (
        f"the AST walk sees {len(sites)} production launches: the scan itself "
        "went stale -- check _subprocess_launch_lines before trusting the leaf "
        "comparison below"
    )

    leaf_lines: dict[tuple[str, int], str] = {}
    for path, _lineno in sites:
        f = root / path
        src = f.read_text(encoding="utf-8").splitlines()
        # ruff anchors S603 at the FIRST line of the call; the leaf rides that
        # same line. A launch spread over lines carries its noqa on the opening
        # line exactly where ruff points.
        line = src[_lineno - 1]
        if "# noqa: S603" in line:
            leaf_lines[(path, _lineno)] = line

    missing = [(p, n) for (p, n) in sites if (p, n) not in leaf_lines]
    assert not missing, (
        f"{len(missing)} production launch(es) WITHOUT a S603 leaf: {missing} -- "
        "each needs the review verdict inline (ruff would flag it at lint time "
        "too; this names WHICH launch and why the verdict is owed)"
    )

    unreasoned = [(p, n) for (p, n), line in leaf_lines.items()
                  if "--" not in line.split("noqa: S603", 1)[1]
                  or len(line.split("noqa: S603", 1)[1].split("--", 1)[1].strip()) < 10]
    assert not unreasoned, (
        f"{len(unreasoned)} S603 leaf(s) WITHOUT a checkable provenance reason: "
        f"{unreasoned} -- name where argv[0] and the argv ELEMENTS come from "
        "(which()-resolved absolute / sys.executable / a module constant / "
        "caller DATA that is never a path or binary); a bare or decorative "
        "noqa is the false-record class #128 killed for PTH"
    )
    # #147's measured surface: 16 production launches reviewed; #175 adds
    # engine/compile.py:261 (the compile toolchain launch -- argv[0] is
    # sys.executable or an IronToolchain.{clang,aiecc} path resolved once in
    # find_toolchain, other elements are literal flags/ints from the emitted
    # shape). #205 adds enable.current_power_mode (absolute xrt-smi + fixed
    # read-only argv) and onboarding.apply_setup (sys.executable or the
    # shutil.which('sudo') absolute + fixed `-m xdna_npu enable`). The count
    # is not decoration: a NEW launch carrying a boilerplate leaf WITHOUT the
    # per-site review is exactly what a count pin catches -- the reason's
    # CLAIM is enforced separately by the S607 gate.
    assert len(sites) == 19, (
        f"the production launch surface is {len(sites)}, not 19: {sorted(sites)}. "
        "A new launch needs a REAL review -- name where every argv element "
        "comes from, and if any reaches a binary/path from an untrusted caller, "
        "FIX the call rather than leafing it."
    )


def test_the_s603_leaf_pin_bites_on_an_unreviewed_launch(tmp_path):
    """#147 falsifiability, in-process: a launch added WITHOUT a leaf must be
    CAUGHT, and a reasoned leaf must clear it. A pin that cannot see the drift
    it exists for is this repo's dominant defect (13 prior instances), so the
    scan runs on a synthetic tree rather than trusting the production tree's
    current state. Controls matter too: a scan that flags CORRECT resolve-once
    code gets ignored within a week."""
    probe = tmp_path / "xdna_npu" / "probe_site.py"
    probe.parent.mkdir()
    # NON-literal argv in BOTH arms: ruff's S603 fires only when argv can
    # CARRY input (measured -- an all-Constant argv yields no finding and a
    # leaf there would be an RUF100 violation). A fixture built of literal
    # argv would test NOTHING because the rule itself would not fire.
    probe.write_text(
        "import subprocess\n"
        "def f(exe):\n"
        "    subprocess.run([exe, \"-r\"], timeout=5)\n"
        "def g(cli):\n"
        "    subprocess.run([cli, \"-r\"], timeout=5)  # noqa: S603 -- cli is "
        "shutil.which-resolved by the caller; argv is operator data\n",
        encoding="utf-8",
    )
    lines = _s603_shaped_launches(tmp_path)
    assert ("xdna_npu/probe_site.py", 3) in lines, lines
    assert ("xdna_npu/probe_site.py", 5) in lines, lines
    src = probe.read_text(encoding="utf-8").splitlines()
    # RUN the pin's OWN comparison on the synthetic tree, not just "the scan
    # sees the lines": a launch without a leaf must land in `missing` -- the
    # exact assertion the production guard makes -- and the reasoned leaf
    # must NOT.
    leaves = {(p, n) for (p, n) in lines
              if "# noqa: S603" in src[n - 1]}
    missing = [site for site in lines if site not in leaves]
    assert missing == [("xdna_npu/probe_site.py", 3)], (lines, leaves, missing)
    assert ("xdna_npu/probe_site.py", 5) in leaves, leaves
def test_every_production_launch_execs_an_absolute_argv0():
    """CI gate (#96, S607): no production launch hands a bare, $PATH-resolved
    name to subprocess -- the executable must be resolved ONCE and exec'd by
    absolute path, or a decoy earlier on PATH decides which binary runs (in
    enable.py's case, AS ROOT). Measured on clean main (c5b83f7 and c0331e5):
    this gate names SEVEN sites, ruff's S607 FIVE. Ruff DOES flag
    `os.execvp("sudo", ["sudo"])` -- the literal string is visible to it --
    so the two sites ONLY this gate sees are `validate.py`'s
    `probe = ["ldd", ...]` (argv[0] held in a VARIABLE) and verdict.py's
    `for cand in ("rocminfo", ...)` (a name reached only through an ITERABLE,
    which is why that bug survived review). This gate additionally covers the
    exec family behind an import ALIAS (`import os as o` -> `o.execvp(cmd,
    [cmd])`), where a bare name IS invisible to the rule. On this branch the
    gate is empty, and any new site fails here with file:line.

    Pairs with ruff's S607 in pyproject: the rule catches the literal form
    cheaply and is reviewer-visible; this gate catches the forms the rule
    is structurally blind to (argv[0] behind a variable, a keyword arg,
    an iterable, or the exec* family). Every form it claims is pinned in
    the synthetic test below, INCLUDING controls that must NOT be flagged."""
    root = pathlib.Path(__file__).resolve().parents[1]
    offenders = (list(_partial_path_launches(root / "xdna_npu"))
                 + list(_partial_path_launches(root / "engine")))
    assert not offenders, f"launches whose argv[0] comes from $PATH: {offenders}"


def test_partial_path_guard_catches_the_variable_form_ruff_misses(tmp_path):
    """The guard must bite where ruff does NOT, and must not cry wolf on
    resolve-once code. Both halves are load-bearing: a guard that flags
    correct code gets ignored within a week (this has happened repeatedly in
    this repo), and a guard that misses the variable form is decoration."""
    cases = [
        # (file, source, expected_offender) -- the forms the scan CLAIMS.
        ("literal.py",
         'import subprocess\nsubprocess.run(["lspci", "-nn"])\n', True),
        ("variable.py",
         'import subprocess\nprobe = ["ldd", "-r", "/x.so"]\n'
         'subprocess.run(probe, timeout=15)\n', True),
        ("alias.py",
         'import subprocess\nfirst = ["pacman"]\nsecond = first\n'
         'subprocess.check_call(second, timeout=15)\n', True),
        ("from_import.py",
         'from subprocess import run\np = ["uv"]\nrun(p, timeout=15)\n', True),
        ("pkg/deep.py",
         'import subprocess\nprobe = ["rocminfo"]\nsubprocess.run(probe)\n', True),
        ("branch_clobber.py",
         'import subprocess\nif True:\n    probe = ["ldd", "-r", "/x.so"]\n'
         'else:\n    probe = ["/usr/bin/xrt-smi", "--version"]\n'
         'subprocess.run(probe, timeout=15)\n', True),
        ("try_bare.py",
         'import subprocess\ntry:\n    probe = ["rocminfo"]\n'
         'except OSError:\n    probe = ["/opt/rocm/bin/rocminfo"]\n'
         'subprocess.run(probe)\n', True),
        ("annotated.py",
         'import subprocess\nprobe: list[str] = ["ldd", "-r", "/x.so"]\n'
         'subprocess.run(probe, timeout=15)\n', True),
        ("tuple_argv.py",
         'import subprocess\nprobe = ("ldd", "-r")\nsubprocess.run(probe, timeout=15)\n', True),
        ("args_kwarg.py",
         'import subprocess\nprobe = ["ldd"]\nsubprocess.run(args=probe, timeout=15)\n', True),
        ("string_var.py",
         'import subprocess\nexe = "ldd"\nsubprocess.run([exe, "-r"], timeout=15)\n', True),
        ("loop_iter.py",
         'import subprocess\nfor cand in ("rocminfo", "/opt/rocm/bin/rocminfo"):\n'
         '    subprocess.run([cand])\n', True),
        # os.execvp's argv[0] IS the hazard class (enable.py re-execs as ROOT):
        # the scan covers it, so it is a HAZARD case here, not a control.
        ("execvp_literal.py",
         'import os\nos.execvp("sudo", ["sudo"])\n', True),
        ("execvp_var.py",
         'import os\ncmd = "sudo"\nos.execvp(cmd, [cmd])\n', True),
        # the exec family behind an import alias: a hardcoded "os." would
        # hide the root-escalation hazard behind the alias, and an aliased
        # module is exactly the indirection this gate exists to cover.
        ("execvp_os_alias.py",
         'import os as o\ncmd = "sudo"\no.execvp(cmd, [cmd])\n', True),
        ("execvp_from_os.py",
         'from os import execvp\nexecvp("sudo", ["sudo"])\n', True),
        ("execvp_abs_control.py",
         'import os as o\no.execv("/usr/bin/sudo", ["sudo"])\n', False),
        # an alias to a DIFFERENT list, and one rebound twice: a single stored
        # value let the correct candidate win and the bare one disappear.
        ("alias_clobber.py",
         'import subprocess\nbad = ["ldd"]\nif True:\n    probe = ["/usr/bin/real"]\n'
         'else:\n    probe = bad\nsubprocess.run(probe)\n', True),
        # bare source FIRST, absolute SECOND: a single stored alias keeps only
        # the LAST source, so the bare candidate disappears and the launch
        # reads clean -- exactly the FALSE NEGATIVE the SET exists for.
        ("alias_two_sources.py",
         'import subprocess\na = ["rocminfo"]\nb = ["/usr/bin/x"]\nprobe = a\n'
         'probe = b\nsubprocess.run(probe)\n', True),
        # a 2-hop chain written OUT OF ORDER: c = b appears before b = a, so
        # resolution needs a real fixed point, not one pass.
        ("alias_multihop.py",
         'import subprocess\na = ["ldd"]\nif True:\n    c = b\nelse:\n    c = ["/x"]\n'
         'b = a\nsubprocess.run(c)\n', True),
        ("loop_two_targets.py",
         'import subprocess\nfor cand in ("rocminfo",):\n    pass\n'
         'for cand in ("/opt/rocm/bin/rocminfo",):\n    subprocess.run([cand])\n', True),
        # a cycle must TERMINATE, not spin
        ("alias_cycle.py",
         'import subprocess\na = b\nb = a\nsubprocess.run(a)\n', False),
        # controls -- CORRECT code, none may be flagged. A gate that cries
        # wolf on correct resolve-once code gets ignored within a week.
        ("abs_literal.py",
         'import subprocess\nsubprocess.run(["/opt/rocm/bin/rocminfo"])\n', False),
        ("resolved_var.py",
         'import shutil, subprocess\ncli = shutil.which("xrt-smi")\n'
         'subprocess.run([cli, "--version"])\n', False),
        ("which_into_list.py",
         'import shutil, subprocess\npy = shutil.which("python3.12")\n'
         'subprocess.run([py, "--version"])\n', False),
        ("runtime_value.py",
         'import os, subprocess\nexe = os.getenv("X")\nsubprocess.run([exe])\n', False),
        # a nested function is a NEW SCOPE: the outer bare name must not leak
        # in and flag the inner absolute launch, and an unused binding in one
        # function must not colour another function's launch (the module-flat
        # map got BOTH of these wrong -- a false negative AND a false positive).
        # a name bound in one function must not colour ANOTHER function's
        # launch -- and the launch must reference the SHARED name, or the
        # control proves nothing (the first draft's good() never touched x).
        ("other_fn.py",
         'import subprocess\ndef bad():\n    x = ["ldd"]\n'
         'def good():\n    x = ["/usr/bin/real"]\n'
         '    subprocess.run(x)\n', False),
        # the leak pairing: the INNER scope rebinds the name to an absolute
        # path, so its launch is correct and must not be judged against the
        # outer binding. Under a leaking walk this control went green by
        # accident -- it is here precisely to fail if scoping regresses.
        ("inner_rebind.py",
         'import subprocess\ndef outer():\n    x = ["ldd"]\n'
         '    def inner():\n        x = ["/usr/bin/real"]\n'
         '        subprocess.run(x)\n', False),
        # and the same leak the other way: an inner launch IS its own scope's
        # business and must be flagged from THERE, not missed.
        ("inner_launch.py",
         'import subprocess\ndef outer():\n    x = ["/usr/bin/a"]\n'
         '    def inner():\n        x = ["rocminfo"]\n'
         '        subprocess.run(x)\n', True),
    ]
    # `_bad`: the tuple slot is the case table's DATA SHAPE (rel, src,
    # expected-flagged); the loop body writes the fixture files and the
    # expectations are consumed by the comprehensions BELOW, so this loop
    # control really is unused -- ruff's B007 (the finding #150 selected
    # `B` to keep visible). The underscore is the convention, NOT a deletion:
    # the arity is load-bearing for the two comprehensions below.
    for rel, src, _bad in cases:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(src)
    flagged = {o.rsplit(":", 1)[0] for o in _partial_path_launches(tmp_path)}
    expect_bad = {rel for rel, _src, bad in cases if bad}
    expect_ok = {rel for rel, _src, bad in cases if not bad}
    assert flagged == expect_bad, _partial_path_launches(tmp_path)
    assert not (flagged & expect_ok), _partial_path_launches(tmp_path)


def test_guard_helper_distinguishes_broken_from_correct(tmp_path):
    """Every hole the review found in the old guard, exercised on a synthetic
    tree: an explicit ``timeout=None``; ``from subprocess import run``; an
    ``import subprocess as sp`` alias; a subpackage (the old ``glob`` let
    subpackages escape); ``Popen`` (the old guard demanded a ``timeout=``
    kwarg Popen does not accept -- a TypeError waiting to happen); and
    ``os.system`` (direct, aliased, and ``from os import``), and
    ``subprocess.getoutput`` / ``getstatusoutput`` (direct and ``from`` import).
    Plus the correct controls that must NOT be flagged."""
    cases = [
        ("none_timeout.py",
         "import subprocess\nsubprocess.run(['x'], timeout=None)\n", True),
        ("from_import.py",
         "from subprocess import run\nrun(['x'])\n", True),
        ("from_import_alias.py",
         "from subprocess import check_output as co\nco(['x'])\n", True),
        ("alias.py",
         "import subprocess as sp\nsp.call(['x'])\n", True),
        ("pkg/deep.py",
         "import subprocess\nsubprocess.check_output(['x'])\n", True),
        ("popen.py",
         "import subprocess\nsubprocess.Popen(['x'])\n", True),
        ("os_system.py",
         "import os\nos.system('x')\n", True),
        ("os_from_import.py",
         "from os import system\nsystem('x')\n", True),
        ("os_from_import_alias.py",
         "from os import popen as pipe\npipe('x')\n", True),
        ("os_alias.py",
         "import os as o\no.popen('x')\n", True),
        ("getoutput.py",
         "import subprocess\nsubprocess.getoutput('x')\n", True),
        ("getstatusoutput.py",
         "import subprocess\nsubprocess.getstatusoutput('x')\n", True),
        ("getoutput_from_import.py",
         "from subprocess import getoutput\ngetoutput('x')\n", True),
        ("bounded.py",
         "import subprocess\n"
         "subprocess.run(['x'], timeout=5)\n"
         "from subprocess import check_output\n"
         "check_output(['x'], timeout=1)\n", False),
        ("pkg/bounded_too.py",
         "import subprocess\nsubprocess.run(['x'], timeout=NAMED)\n", False),
        ("not_subprocess.py",
         "import queue\nqueue.Queue().get(timeout=1)\n", False),
    ]
    for rel, body, _bad in cases:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
    offenders = _unbounded_launches(tmp_path)
    flagged = {o.rsplit(":", 1)[0] for o in offenders}
    expect_bad = {rel for rel, _, bad in cases if bad}
    expect_ok = {rel for rel, _, bad in cases if not bad}
    assert flagged == expect_bad, offenders
    assert not (flagged & expect_ok), offenders
