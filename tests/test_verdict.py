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
    name, gfx, hung = verdict._igpu()
    assert gfx is None                       # NOT the fallback -- a wedged
    assert "rocminfo" in hung                # ROCm is not evidence (ADR-0004)
    assert name is not None                  # lspci still answered
