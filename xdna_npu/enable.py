"""System-level enablement fixes that require root.

These are the two blockers we hit on a stock Arch install of a 7840HS:

  1. RLIMIT_MEMLOCK is ~8 MiB by default -> XRT mmap of DMA buffers fails
     with EAGAIN (Resource temporarily unavailable). Fix: a drop-in under
     /etc/security/limits.d granting the render group unlimited memlock.
  2. NPU clocks default to 'default' power mode. Fix: xrt-smi --pmode
     performance (runtime-only; resets on power cycle).

This module writes the files and shells out; it re-execs under sudo if not
already root (so `xdna-npu enable` Just Works).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .errors import DeviceOperationError, StackNotReadyError, XdnaToolkitError
from .timeouts import PROBE_TIMEOUT

# Where the fixes land. Named (they were literals inside function bodies) so
# tests can redirect the writes away from a real system and no test ever needs
# root or writes outside tmp_path (#86).
LIMITS_DIR = "/etc/security/limits.d"
LIMITS_DROPIN = f"{LIMITS_DIR}/99-amd-npu.conf"
PAM_SUDO = "/etc/pam.d/sudo"

# xrt-smi configure writes the power-mode state. Like `examine` it answers in
# ~1-3 s on this machine (7840HS, amdxdna 7.x); 30 s is ~10x headroom. It is
# NOT PROBE_TIMEOUT on purpose: configure writes driver state (SET_STATE class),
# so its failure mode is its own fact -- a wedged SET_STATE should be reported
# as "configure hung", not conflated with a silent probe. A longer bound only
# delays that diagnosis, it does not make a hung driver recover (#99).
XRT_SMI_CONFIGURE_TIMEOUT = 30

# xrt-smi examine prints the device BDF, e.g. [0000:c8:00.1]; configure needs
# it to target the NPU rather than whatever device xrt-smi would pick.
_BDF_RE = re.compile(r"\[([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])]")


# xrt-smi examine --report platform prints the current power mode as a line,
# e.g. `Power Mode : Default`. One home for the shape (same pattern as the
# frozen measurement helper iron/designs/measure_fused_tiled.py uses).
_POWER_MODE_RE = re.compile(r"Power Mode\s*:\s*(\S+)")
POWER_MODE_TARGET = "performance"


def _parse_bdf(text: str) -> str | None:
    """Pull the device BDF out of `xrt-smi examine` output, or None.

    The one home for the BDF shape: set_power_mode used to re-import `re` and
    re-inline this same pattern inside the function -- a second home for one
    fact that could drift from this one (#94 convention).
    """
    m = _BDF_RE.search(text)
    return m.group(1) if m else None


LIMITS_CONTENT = """# Allow accelerator (AMD Ryzen AI NPU / XRT) runtimes to pin DMA buffers.
# xrt/amdxdna mmap BOs at a high offset; the default 8MiB memlock -> EAGAIN.
# Installed by xdna-npu-toolkit.
@render   soft   memlock   unlimited
@render   hard   memlock   unlimited
@render   soft   nofile    1048576
@render   hard   nofile    1048576
"""


def _ensure_root(action: str) -> None:
    if os.geteuid() == 0:
        return
    print(f"[enable] {action} requires root; re-execing with sudo ...", file=sys.stderr)
    # S607 (#96): execvp resolves the bare `sudo` against $PATH at exec time --
    # the PATH-race winner would re-exec this package AS ROOT. Resolve once via
    # shutil.which and exec the absolute path. An absent sudo keeps execvp's
    # own outcome: the bare-name fallback fails its PATH search with
    # FileNotFoundError -- the #101 "binary absent" fact, not a new failure.
    sudo = shutil.which("sudo") or "sudo"
    # Preserve the calling user's environment/PATH where it matters.
    os.execvp(sudo, [sudo, "-E", sys.executable, "-m", "xdna_npu", "enable"])


def install_memlock_limits() -> tuple[str, str]:
    _ensure_root("installing memlock limits drop-in")
    Path(LIMITS_DIR).mkdir(parents=True, exist_ok=True)
    dropin = Path(LIMITS_DROPIN)
    dropin.write_text(LIMITS_CONTENT)
    dropin.chmod(0o644)
    # Make sure `sudo` itself honours limits.d on this Arch setup.
    pam_sudo = PAM_SUDO
    note = ""
    try:
        if "pam_limits.so" not in Path(pam_sudo).read_text():
            with Path(pam_sudo).open("a") as f:
                f.write("session    required   pam_limits.so\n")
            note = f"(also added pam_limits.so to {pam_sudo})"
    except OSError:
        pass
    return (LIMITS_DROPIN, note)


def set_power_mode(mode: str = "performance") -> str:
    """Set the NPU power mode via xrt-smi. Needs root (the SET_STATE ioctl is privileged)."""
    xrt_smi = shutil.which("xrt-smi")
    if not xrt_smi:
        raise StackNotReadyError("xrt-smi not found; install the `xrt` package")
    _ensure_root(f"setting NPU power mode to {mode}")
    # Find the device BDF (one home: _parse_bdf/_BDF_RE above).
    try:
        r = subprocess.run([xrt_smi, "examine"], capture_output=True, text=True,  # noqa: S603 -- argv[0]=shutil.which('xrt-smi') absolute (S607 pass) + fixed `examine`
                           timeout=PROBE_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        # DeviceOperationError, not plain RuntimeError: a wedged amdxdna is the
        # device/driver failing to answer -- the category `validate` diagnoses
        # and `enable`'s boundary may catch (a plain RuntimeError here would
        # escape enable() as a traceback, #109's own test pins the catch).
        raise DeviceOperationError(
            f"xrt-smi examine did not answer within {PROBE_TIMEOUT}s -- the "
            "amdxdna driver is not responding (wedged hw context? check "
            "`dmesg | grep amdxdna`)") from exc
    bdf = _parse_bdf(r.stdout)
    cmd = [xrt_smi, "configure", "--pmode", mode]
    if bdf:
        cmd += ["-d", bdf]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,  # noqa: S603 -- same absolute xrt_smi; args = fixed `configure --pmode` + the mode argument THIS function takes (caller-supplied power mode string, not a path/binary) + a BDF parsed from the probe's own stdout
                             timeout=XRT_SMI_CONFIGURE_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        # Same category: a wedged SET_STATE is the device refusing/failing the
        # operation, diagnosable -- not a design bug to crash on.
        raise DeviceOperationError(
            f"xrt-smi configure did not answer within {XRT_SMI_CONFIGURE_TIMEOUT}s "
            "-- SET_STATE is wedged (device busy? `dmesg | grep amdxdna`, or "
            "reboot)") from exc
    if res.returncode != 0:
        raise DeviceOperationError(
            f"xrt-smi configure failed: {res.stderr.strip() or res.stdout.strip()}")
    return mode


def current_power_mode(xrt_smi: str | None = None) -> str | None:
    """Read the NPU power mode from `xrt-smi examine --report platform`.

    Returns the token after `Power Mode :`, or None when xrt-smi is absent,
    fails, times out, or does not print the field. Read-only probe: bounded by
    PROBE_TIMEOUT like every inventory query (#99). The setup planner uses this
    to decide whether setting performance is actually needed, so a healthy
    machine is left untouched rather than reconfigured blindly.
    """
    cli = xrt_smi or shutil.which("xrt-smi")
    if not cli:
        return None
    try:
        r = subprocess.run(  # noqa: S603 -- argv[0]=shutil.which('xrt-smi') absolute (S607 pass) + fixed read-only `examine --report platform`
            [cli, "examine", "--report", "platform"], capture_output=True,
            text=True, timeout=PROBE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    m = _POWER_MODE_RE.search(r.stdout or "")
    return m.group(1) if m else None


def enable() -> dict:
    results: dict = {}
    # The taxonomy split, made observable (#101 test plan: "assert on the
    # category, not the message string"): a diagnosed failure names its
    # category's remedy, so `xdna-npu enable` prints the NEXT STEP -- install
    # (doctor) for machine-missing, driver state (validate/dmesg) for
    # device-refused -- instead of leaving the class distinction unprinted.
    # A remedy is a PREFIX + the commands that diagnose the category, modelled
    # separately (round-3 review MINOR): the old whole-string split on ", "
    # both stripped the "check driver state:" prefix from the output and
    # double-printed a command the message already named.
    remedies = {
        StackNotReadyError: ("run", ("xdna-npu doctor",)),
        DeviceOperationError: ("check driver state",
                               ("xdna-npu validate", "dmesg | grep amdxdna")),
    }

    def _diagnose(exc: Exception) -> str:
        for cls, (prefix, cmds) in remedies.items():
            if not isinstance(exc, cls):
                continue
            # Only the commands the message does not already carry are
            # appended: the timeout diagnoses in set_power_mode already name
            # `dmesg | grep amdxdna`, and appending the remedy verbatim
            # printed the same command twice -- one diagnosis reading as two
            # instructions. Nothing missing -> the message IS the diagnosis.
            already = str(exc)
            missing = [c for c in cmds if c not in already]
            if not missing:
                return already
            listed = ", ".join(f"`{c}`" for c in missing)
            return f"{already} (→ {prefix}: {listed})"
        return str(exc)

    try:
        path, note = install_memlock_limits()
        results["memlock"] = f"installed {path} {note}".strip()
    except OSError as exc:
        # install_memlock_limits only touches files (makedirs/open/write):
        # OSError is its entire reachable failure set -- no taxonomy error can
        # arise here, so catching the base would be dead breadth (#101 review).
        results["memlock_error"] = str(exc)
    try:
        results["power_mode"] = set_power_mode(POWER_MODE_TARGET)
    except (OSError, XdnaToolkitError) as exc:
        # Exactly set_power_mode's reachable set: taxonomy (missing xrt-smi,
        # refused/wedged configure -- incl. #109's timeout diagnoses) plus
        # OSError from subprocess.run itself. Anything else is a bug and must
        # propagate instead of degrading into a results key.
        results["power_mode_error"] = _diagnose(exc)
    results["note"] = (
        "Log out and back in (or start a new login shell) for the memlock "
        "limit to take effect for your user."
    )
    return results
