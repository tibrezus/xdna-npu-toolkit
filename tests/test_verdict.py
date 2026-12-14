"""Arch detection for the iGPU fallback path (verdict._igpu).

The arch string is not cosmetic: the doctor prints it into the commands an
operator copies. A marketing-name lookup says `gfx1100` for a 780M, but this
box is `gfx1103`, and exporting PYTORCH_ROCM_ARCH=gfx1100 on it breaks the
compile. So the ISA must come from the tool that compiles for it.
"""

import subprocess

from xdna_npu import verdict

ROCMINFO = (
    "    Name:                    AMD Radeon 780M Graphics\n"
    "      Name:                    amdgcn-amd-amdhsa--gfx1103\n"
    "      Name:                    amdgcn-amd-amdhsa--gfx11-generic\n"
)
LSPCI = ("c8:00.0 VGA compatible controller [0300]: "
         "Advanced Micro Devices, Inc. [AMD/ATI] Phoenix1 (rev c2)\n")


class _Done:
    def __init__(self, out): self.stdout, self.stderr = out, ""


def fake_run(rocm=ROCMINFO, lspci=LSPCI):
    def run(cmd, **kw):
        if cmd[0].endswith("rocminfo"):
            return _Done(rocm)
        return _Done(lspci)
    return run


def test_arch_comes_from_rocminfo_not_from_the_model_name(monkeypatch):
    monkeypatch.setattr(verdict.subprocess, "run", fake_run())
    _stage_probes(monkeypatch)
    name, gfx, hung = verdict._igpu()
    assert gfx == "gfx1103"
    assert "Phoenix1" in name
    assert hung == set()   # both probes answered: nothing to diagnose


def test_name_guess_is_only_a_last_resort(monkeypatch):
    """No rocminfo on PATH (a CI runner): fall back to the guess, but never
    invent an arch when the model is also unknown."""
    def run(cmd, **kw):
        if cmd[0].endswith("rocminfo"):
            raise FileNotFoundError("rocminfo")
        return _Done(LSPCI)
    monkeypatch.setattr(verdict.subprocess, "run", run)
    _stage_probes(monkeypatch)
    assert verdict._igpu()[1] == "gfx1100"          # documented fallback
    monkeypatch.setattr(verdict.subprocess, "run",
                        lambda cmd, **kw: _Done("") if "lspci" in cmd[0] else (_ for _ in ()).throw(FileNotFoundError()))
    name, gfx, hung = verdict._igpu()
    assert name is None and gfx is None and hung == set()   # no evidence -> no arch


def test_recommendation_does_not_hardcode_an_arch(monkeypatch):
    """The hint must match the detected tile. It used to export gfx1100
    unconditionally, which is wrong on gfx1103 and unnecessary on any tile
    ROCm already lists."""
    monkeypatch.setattr(verdict.subprocess, "run", fake_run())
    from xdna_npu.ioctl import AieInfo
    dev = verdict.NpuDevice(
        pci_address="0000:c9:00.1", vendor_id=0x1002, device_id=0x1502,
        driver="amdxdna", sysfs_path=None, device_node="/dev/accel/accel0",
        codename="Phoenix", xdna_gen="XDNA 1", aie_family="AIE2",
        aie_info=AieInfo(cols=5, rows=8, col_size=16,
                         aie_version_major=2, aie_version_minor=0),
        firmware_loaded=None)
    v = verdict.assess(dev)
    # the detected arch must be the one quoted, and the wrong one must not be
    assert "gfx1103" in v.recommendation
    assert "gfx1100" not in v.recommendation


def test_hung_rocminfo_is_not_evidence_for_the_name_guess(monkeypatch):
    """The #101 narrowing keeps OSError and #99's TimeoutExpired arms apart,
    and they must NOT behave the same: a rocminfo that hangs past its bound
    is a wedged ROCm, so guessing gfx1100 from a marketing name would hand
    the user an arch whose override fails to compile -- the guess is
    suppressed (gfx None, hung named); only a rocminfo that is genuinely
    absent (OSError arm, pinned in the sibling test) falls through to the
    documented fallback."""
    def run(cmd, **kw):
        if cmd[0].endswith("rocminfo"):
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=15)
        return _Done(LSPCI)

    monkeypatch.setattr(verdict.subprocess, "run", run)
    _stage_probes(monkeypatch)
    name, gfx, hung = verdict._igpu()
    assert gfx is None                       # NOT the fallback -- a wedged
    assert "rocminfo" in hung                # ROCm is not evidence (ADR-0004)
    assert name is not None                  # lspci still answered


# ─── S607 (#96): $PATH must not decide which binary runs ────────────────────


def _executable(path, body):
    """A real, runnable shell script -- used by the decoy tests, which spawn
    REAL subprocesses (no stubs) so the assertion is which binary executed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


def _stage_probes(monkeypatch):
    """Production resolves its probes via shutil.which and invokes the
    resolved absolute path (S607, #96). The run-stubs below answer for
    lspci/rocminfo regardless of the runner's real PATH, so pin BOTH resolver
    seams to the stand-ins: CI's runner PATH resolves neither binary, and
    staging _ROCM_ROCMINFO onto the same path keeps the candidate dedup at
    one rocminfo probe on every machine."""
    monkeypatch.setattr(verdict.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(verdict, "_ROCM_ROCMINFO", "/usr/bin/rocminfo")


def test_rocminfo_prefers_the_pinned_absolute_install(monkeypatch, tmp_path):
    """A decoy `rocminfo` earlier on PATH must NOT decide the ISA: the pinned
    /opt/rocm install is probed first (S607 -- the exact hazard issue #96
    names for this module). The decoy reports a different arch and drops a
    marker file, so a code path that re-races $PATH (the old bare-name-first
    probe) executes the decoy and fails both assertions."""
    _executable(tmp_path / "rocminfo",
                        f'touch "{tmp_path / "decoy-ran"}"\n'
                        'echo "amdgcn-amd-amdhsa--gfx9999"\n')
    real = _executable(tmp_path / "real-rocm" / "rocminfo",
                       'echo "amdgcn-amd-amdhsa--gfx1103"\n')
    monkeypatch.setenv("PATH", str(tmp_path))     # the decoy is the only PATH hit
    monkeypatch.setattr(verdict, "_ROCM_ROCMINFO", str(real))
    name, gfx, hung = verdict._igpu()             # REAL subprocesses
    assert gfx == "gfx1103"                       # the pinned binary answered
    assert not (tmp_path / "decoy-ran").exists()  # the decoy never executed
    assert hung == set()                          # and was not mistaken for a hang


def test_lspci_runs_the_resolved_absolute_path_not_a_path_decoy(monkeypatch, tmp_path):
    """lspci has no pinned install to prefer, so the fix is resolve-ONCE: the
    code must invoke exactly what shutil.which answered (staged here as a real
    script OFF PATH -- the one mocked seam), never re-race $PATH. The decoy
    `lspci` on PATH names a controller of its own and drops a marker; the old
    bare-name invocation executes it and the verdict reads DECOY-GPU."""
    _executable(tmp_path / "lspci",
                        f'touch "{tmp_path / "decoy-ran"}"\n'
                        'echo "00:02.0 VGA compatible controller [0300]: AMD DECOY-GPU"\n')
    real = _executable(tmp_path / "real-bin" / "lspci", f'echo "{LSPCI.strip()}"\n')
    fake_rocm = _executable(tmp_path / "rocm" / "rocminfo",
                            'echo "amdgcn-amd-amdhsa--gfx1103"\n')
    monkeypatch.setenv("PATH", str(tmp_path))     # the decoy wins $PATH
    monkeypatch.setattr(verdict.shutil, "which",
                        lambda n: str(real) if n == "lspci" else None)
    monkeypatch.setattr(verdict, "_ROCM_ROCMINFO", str(fake_rocm))  # hermetic ISA
    name, gfx, hung = verdict._igpu()             # REAL subprocesses
    assert "Phoenix1" in name                     # the resolved binary answered
    assert gfx == "gfx1103"
    assert not (tmp_path / "decoy-ran").exists()  # the decoy never executed


def test_lspci_exec_failure_keeps_the_degrade(monkeypatch, tmp_path):
    """Resolve-once opens a new seam: which() answered, the binary is gone by
    exec time. That OSError must keep the documented name=None degrade
    (#101 -- 'missing binary' stays its own fact), not fail the verdict."""
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(verdict.shutil, "which",
                        lambda n: str(tmp_path / "gone"))
    monkeypatch.setattr(verdict, "_ROCM_ROCMINFO", str(tmp_path / "also-gone"))
    name, gfx, hung = verdict._igpu()
    assert name is None and gfx is None and hung == set()
