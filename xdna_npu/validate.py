"""Stack validation: kernel driver, device node permissions, XRT, plugin, memlock.

Each check returns a :class:`Check` so the UI can render pass/fail/warn and
give an actionable hint. Checks are independent -- one failure does not skip
the others.
"""

from __future__ import annotations

import os
import glob
import shutil
import subprocess
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

from .detect import NpuDevice
from .enable import LIMITS_DROPIN as MEMLOCK_DROPIN  # one home for the path is enable.py
from .timeouts import PROBE_TIMEOUT

PASS, FAIL, WARN, INFO = "PASS", "FAIL", "WARN", "INFO"


class Status(str, Enum):
    PASS = PASS
    FAIL = FAIL
    WARN = WARN
    INFO = INFO


@dataclass
class Check:
    name: str
    status: Status
    detail: str
    hint: str = ""


# XRT mmaps 64MiB+ DMA buffers; >= 256 MiB is enough for typical workloads.
MEMLOCK_PASS_BYTES = 256 * 1024 * 1024


def memlock_dropin_installed() -> bool:
    """Is the memlock drop-in on disk? A drop-in that exists while THIS
    session's limit is still low is the re-login case (#177): limits.d is read
    at login, so the file being present does not change the running shell."""
    return os.path.exists(MEMLOCK_DROPIN)  # noqa: PTH110  -- a system-path existence probe; Path.exists() would re-encode the same stat and the module's other probes use os.path


def memlock_limit() -> int:
    """Current RLIMIT_MEMLOCK (soft) in BYTES. Returns -1 if unlimited, -2 if unknown."""
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        return -1 if soft == resource.RLIM_INFINITY else int(soft)
    except (ImportError, OSError):
        # The only reachable failures: the stdlib module missing (ImportError)
        # or the syscall refusing (OSError). -2 is the "could not conclude"
        # contract -- validate renders it as a WARN, never a FAIL (#101).
        return -2


def memlock_check() -> Check:
    """The ONE memlock assessment (#165): `xdna-npu validate` appends it and
    `xdna-embed info` prints it.

    Before #165 the threshold had two homes with two answers: validate passed at
    >= 256 MiB while `xdna-embed info` called any finite limit a shortfall
    ("UNLIMITED needed"). The engine now reads this Check instead."""
    ml = memlock_limit()  # bytes, or -1 unlimited, -2 unknown
    if ml == -1:
        return Check("memlock (RLIMIT_MEMLOCK)", Status.PASS, "unlimited")
    if ml == -2:
        return Check("memlock (RLIMIT_MEMLOCK)", Status.WARN,
                     "could not read; XRT mmap may fail with EAGAIN")
    if ml >= MEMLOCK_PASS_BYTES:  # >=256 MiB: enough for typical workloads
        return Check("memlock (RLIMIT_MEMLOCK)", Status.PASS,
                     f"{ml // 1024 // 1024} MiB")
    if memlock_dropin_installed():
        hint = (f"{MEMLOCK_DROPIN} is installed but NOT active in this session — "
                "re-login (or start a new login shell) to apply it.")
    else:
        hint = ("Run `sudo xdna-npu enable` to install "
                "/etc/security/limits.d/99-amd-npu.conf, then re-login.")
    return Check("memlock (RLIMIT_MEMLOCK)", Status.FAIL,
                 f"{ml // 1024 // 1024} MiB ({ml} bytes) -- too low; "
                 "XRT mmap of DMA buffers fails with EAGAIN", hint)


def _pacman_installed(pkg: str) -> bool | None:
    """Is `pkg` installed, per `pacman -Q`? None = could not conclude.

    `pacman -Q` normally answers in well under a second, but it blocks on a
    locked/slow package DB. The None is the diagnosable outcome (#99): a hung
    query must NOT read as False -- "pacman timed out" and "xrt not installed"
    are different facts, and only the second may produce a FAIL.
    """
    # S607 (#96): the gate already resolved pacman via shutil.which -- invoke
    # THAT absolute path instead of re-racing $PATH on the bare name (a decoy
    # `pacman` earlier on PATH could answer "not installed" for any package).
    pacman = shutil.which("pacman")
    if pacman:
        try:
            return subprocess.run(  # noqa: S603 -- argv[0]=shutil.which('pacman') absolute (S607 decoy guard) + `-Q <pkg>` where pkg is a module constant
                [pacman, "-Q", pkg], capture_output=True, text=True,
                timeout=PROBE_TIMEOUT).returncode == 0
        except subprocess.TimeoutExpired:
            return None
    return False


XRT_PLUGIN = "/usr/lib/libxrt_driver_xdna.so.2"
# One of the remedies for an ABI-mismatched plugin needs no root: the mismatch
# is a user-space problem, so the repo ships a container-local stack. Named
# in the hint because it is the only remedy runnable on the spot.
NPU_STACK_SH = "containers/npu-stack/run.sh"


def _xrt_plugin_present() -> bool:
    return Path(XRT_PLUGIN).exists()


def _xrt_plugin_loadable(xrt_smi: str | None = None,
                         timeout: int = PROBE_TIMEOUT) -> tuple[bool, str, str]:
    """Does the installed XRT runtime actually accept the amdxdna plugin?

    The probe (`xrt-smi --version`, or `ldd -r` on the plugin when the CLI is
    absent) is a read-only inventory probe like pacman/lspci/rocminfo, so its
    default bound is the shared PROBE_TIMEOUT -- the previous inline 30 was a
    second home for the same fact (#99). `timeout` stays a parameter because
    the hang test passes a smaller one explicitly.

    Existence is not loadability (see #42): the amdxdna plugin is a separate
    package from the XRT core, and after an `xrt` upgrade the two can carry
    the same `.2` ABI filename tag while being built against different cores,
    so XRT dlopen-fails the plugin and *no* device can be opened even though
    every file is present. The only way to know is to ask XRT itself.

    Returns (loadable, detail, hint). Never raises: a missing tool or a hang
    is reported, not thrown.
    """
    cli = xrt_smi or shutil.which("xrt-smi")
    if cli:
        probe = [cli, "--version"]
    else:
        # No CLI: resolve the ABI question without starting any NPU worker.
        # `xrt-smi validate` would probe devices but also power the hardware on
        # (and can wedge the SMU on a cold chip), so it is never used here.
        # S607 (#96), the shape ruff CANNOT see: argv[0] hidden behind a
        # variable, so the rule never inspects it. `ldd` was resolved from
        # $PATH at exec time -- a decoy `ldd` could inject its own error text
        # into the ABI verdict the doctor prints. Resolve ONCE; absent ldd
        # keeps the existing "could not conclude" arm below (which() -> None
        # reaches it through the OSError the missing binary raises).
        ldd = shutil.which("ldd")
        probe = [ldd or "ldd", "-r", XRT_PLUGIN]
    try:
        r = subprocess.run(probe, capture_output=True,  # noqa: S603 -- argv[0]=shutil.which('ldd') or the literal fallback (which()->None arm), args = fixed `-r` + the pinned XRT_PLUGIN path constant
                           text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        # "could not conclude" must stay distinguishable from "concluded ok":
        # the exception name says whether the tool is missing or hung.
        return True, f"plugin load not probed ({type(e).__name__})", ""
    blob = (r.stderr or "") + (r.stdout or "")
    # Only fail when the refusal names the amdxdna plugin itself: other plugins
    # (FPGA, or an absent optional lib) must not colour this check.
    if not any(XRT_PLUGIN in ln for ln in blob.splitlines()):
        return True, "accepted by the XRT runtime", ""
    if "Failed to open library" in blob or "symbol lookup error" in blob \
            or "undefined symbol" in blob:
        sym = [ln.strip() for ln in blob.splitlines()
               if "undefined symbol" in ln or "symbol lookup error" in ln]
        core = _xrt_core_version(blob)
        plug = _xrt_plugin_version()
        # Either side can be unknown: with no xrt-smi there is no core banner
        # to read; without a versioned soname there is no plugin version. Neither
        # may print as a bare "?" mid-sentence -- the hint has to stay readable
        # enough to act on.
        if plug != "?" and core != "?":
            versions = f"core {core} vs plugin {plug}"
        elif plug != "?":
            versions = f"plugin {plug} (xrt core version not read)"
        elif core != "?":
            versions = f"core {core}, plugin version unknown"
        else:
            versions = "versions not resolved"
        return False, (f"XRT refuses to load {XRT_PLUGIN}: "
                       f"{sym[0] if sym else blob.strip().splitlines()[-1]}"), (
            "the amdxdna XRT plugin was built against a different xrt core "
            f"({versions}). Reinstall a matching pair, or rebuild the plugin "
            "against the installed xrt core -- or run device work inside the "
            f"container-local stack ({NPU_STACK_SH}), which owns a "
            "consistent core+plugin+boost set and needs no host changes: only "
            "the kernel module and /dev/accel stay host-side.")
    return True, "accepted by the XRT runtime", ""


def _xrt_core_version(blob: str) -> str:
    """XRT core version as the CLI reports it ('Version : 2.25.0')."""
    for ln in blob.splitlines():
        if "Version" in ln and ":" in ln:
            return ln.split(":", 1)[1].strip()
    return "?"


def _xrt_plugin_version() -> str:
    """amdxdna plugin version from its versioned soname (…so.2.21.75)."""
    try:
        for path in glob.glob(XRT_PLUGIN + ".*"):  # noqa: PTH207  -- pattern is the pinned XRT_PLUGIN literal + ".*" (no env lookup) and tests/test_validate.py stubs validate.glob.glob -- a Path.glob rewrite leaves that stub inert (the test silently reads the real filesystem); Path.glob also needs a parent/rest split
            # …/libxrt_driver_xdna.so.2.21.75 -> version is what follows ".so."
            tail = path.rsplit(".so.", 1)[-1]
            if tail[:1].isdigit():
                return tail
        return "?"
    except OSError:
        pass
    return "?"


def validate_stack(dev: NpuDevice) -> list[Check]:
    checks: list[Check] = []

    # 1. kernel driver bound
    if dev.driver == "amdxdna":
        checks.append(Check("kernel driver 'amdxdna' bound", Status.PASS,
                            f"PCI {dev.pci_address} -> amdxdna"))
    elif dev.driver:
        checks.append(Check("kernel driver 'amdxdna' bound", Status.FAIL,
                            f"PCI {dev.pci_address} bound to '{dev.driver}' instead",
                            "Install/boot a kernel with the amdxdna driver (>=6.11, best on 7.x)."))
    else:
        checks.append(Check("kernel driver 'amdxdna' bound", Status.FAIL,
                            "no AMD accelerator found on the PCI bus",
                            "This host does not expose an AMD XDNA NPU."))

    # 2. device node + permissions
    if dev.device_node and Path(dev.device_node).exists():
        if os.access(dev.device_node, os.R_OK | os.W_OK):
            checks.append(Check("device node accessible", Status.PASS,
                                f"{dev.device_node} (current user has r/w)"))
        else:
            checks.append(Check("device node accessible", Status.FAIL,
                                f"{dev.device_node} present but not r/w for current user",
                                "Add your user to the 'render' group, or fix udev permissions."))
    else:
        checks.append(Check("device node accessible", Status.FAIL,
                            "no /dev/accel/accelN node",
                            "Driver not loaded; check `journalctl -k | grep amdxdna`."))

    # 3. firmware loaded by driver
    if dev.firmware_loaded:
        checks.append(Check("NPU firmware loaded", Status.PASS,
                            f"firmware {dev.firmware_loaded}"))
    elif dev.firmware_files:
        checks.append(Check("NPU firmware loaded", Status.WARN,
                            "firmware files present but driver reports no version",
                            "Firmware may not have downloaded; run the linux-firmware update."))
    else:
        checks.append(Check("NPU firmware loaded", Status.FAIL,
                            "no /lib/firmware/amdnpu/<devid>_00/ and no loaded version",
                            "Install the `linux-firmware` package (provides amdnpu/*)."))

    # 4. XRT userspace runtime
    # pkg is True/False/None (None = the pacman probe timed out, #99): a
    # timeout with xrt-smi also absent is "could not conclude" (WARN), never
    # the FAIL that a false "not installed" would be.
    pkg = _pacman_installed("xrt")
    has_xrt_cli = bool(shutil.which("xrt-smi"))
    if pkg is None and not has_xrt_cli:
        checks.append(Check("XRT userspace runtime", Status.WARN,
                            f"pacman -Q xrt did not answer within {PROBE_TIMEOUT}s "
                            "(package DB locked?) and xrt-smi is not on PATH",
                            "The probe could not conclude -- a hung package DB is not "
                            "evidence that xrt is absent, so this is a WARN, not a "
                            "FAIL. Re-run `xdna-npu validate` once the package "
                            "manager is idle, or check `pacman -Q xrt` by hand."))
    elif pkg or has_xrt_cli:
        checks.append(Check("XRT userspace runtime", Status.PASS,
                            "xrt / xrt-smi present"))
    else:
        checks.append(Check("XRT userspace runtime", Status.FAIL,
                            "xrt not installed",
                            "Arch: `sudo pacman -S xrt xrt-plugin-amdxdna`."))

    # 5. amdxdna XRT plugin (the XRT <-> amdxdna driver shim)
    if _xrt_plugin_present():
        # existence alone is not enough: an ABI-mismatched plugin is present
        # and unusable (#42), and it is the reason no device can be opened.
        loadable, detail, hint = _xrt_plugin_loadable()
        if loadable:
            checks.append(Check("XRT amdxdna plugin", Status.PASS,
                                f"{XRT_PLUGIN} — {detail}"))
        else:
            checks.append(Check("XRT amdxdna plugin", Status.FAIL, detail, hint))
    else:
        checks.append(Check("XRT amdxdna plugin", Status.FAIL,
                            # Derived, not restated (#94): this was a second home
                            # for the plugin soname, so it kept saying ".so.2" even
                            # after an ABI bump changed the constant above.
                            f"{Path(XRT_PLUGIN).name} missing",
                            "Arch: `sudo pacman -S xrt-plugin-amdxdna`."))

    # 6. memlock limit -- the single most common NPU runtime blocker.
    #    One assessment (`memlock_check`, #165): the threshold is not restated here.
    checks.append(memlock_check())

    return checks
