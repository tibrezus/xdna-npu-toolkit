"""Hardware detection for the AMD XDNA NPU.

Combines three independent signals so the verdict is robust even when one
fails:

  1. PCI enumeration -- find the AMD processing-accelerator (class 0x118000)
     bound to the ``amdxdna`` driver, and read its vendor/device id.
  2. Live driver geometry -- the GET_INFO AIE-metadata ioctl (cols/rows,
     AIE generation). This is authoritative for *this* chip.
  3. Firmware artifacts -- /lib/firmware/amdnpu/<devid>_00/ plus the loaded
     version from the driver.

The PCI device-id table maps the NPU to its XDNA generation:

    0x1502  Phoenix / Hawk Point   XDNA 1   AIE-ML (AIE2)   5 cols  ~10 TOPS
    0x17f0  Strix Point             XDNA 2   AIE2P           8 cols  ~50 TOPS
    (others detected generically from live columns)
"""

from __future__ import annotations

import contextlib
import glob
import os
from pathlib import Path
from dataclasses import dataclass, field

from .ioctl import (
    DEV_ACCEL_BASE,
    AieInfo,
    FirmwareVersion,
    NpuIoctlError,
    find_device_node,
    query_aie_metadata,
    query_firmware_version,
)

AMD_VENDOR_ID = 0x1022
ACCEL_PCI_CLASS = 0x118000  # "Signal processing controller" / processing accelerator

# Sysfs / dev / firmware locations, named so the scan can be pointed at a fake
# tree in tests (#86: device-independent coverage) instead of monkeypatching
# os.listdir. They used to be literals inlined inside function bodies, which
# made detection untestable without a device.
_PCI_BASE = "/sys/bus/pci/devices"
_ACCEL_SYSFS_GLOB = "/sys/class/accel/accel*"
# node path built as <DEV_ACCEL_BASE>/<minor> -- imported from ioctl.py, which
# owns device discovery (#82), rather than restating the path here.
_FIRMWARE_BASE = "/lib/firmware/amdnpu"  # <base>/<devid>_00/

# device id -> (codename, xdna generation, aie family, nominal cols, nominal tops)
_DEVICE_TABLE = {
    0x1502: ("Phoenix / Hawk Point", "XDNA 1", "AIE-ML (AIE2)", 5, 10),
    0x17F0: ("Strix Point", "XDNA 2", "AIE2P", 8, 50),
}


@dataclass
class NpuDevice:
    pci_address: str | None          # e.g. 0000:c9:00.1
    vendor_id: int | None
    device_id: int | None
    driver: str | None               # amdxdna
    sysfs_path: str | None
    device_node: str | None          # /dev/accel/accel0
    codename: str | None
    xdna_gen: str | None
    aie_family: str | None
    aie_info: AieInfo | None         # live cols/rows from ioctl
    firmware_loaded: FirmwareVersion | None
    firmware_files: list[str] = field(default_factory=list)
    ioctl_error: str | None = None


def _read_sys(p: str) -> str | None:
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def _scan_amd_accel() -> list[tuple[str, dict]]:
    """All AMD processing-accelerators (class 0x118000) on the PCI bus."""
    base = _PCI_BASE
    out = []
    for addr in sorted(p.name for p in Path(base).iterdir()):
        cls = _read_sys(f"{base}/{addr}/class")
        if cls is None or int(cls, 16) != ACCEL_PCI_CLASS:
            continue
        ven = _read_sys(f"{base}/{addr}/vendor")
        if ven is None or int(ven, 16) != AMD_VENDOR_ID:
            continue
        drv = None
        drv_link = Path(f"{base}/{addr}/driver")
        if drv_link.is_symlink():
            drv = drv_link.readlink().name
        out.append((addr, {
            "vendor_id": int(ven, 16),
            "device_id": int(_read_sys(f"{base}/{addr}/device") or "0", 16),
            "driver": drv,
            "sysfs_path": f"{base}/{addr}",
        }))
    return out


def _find_accel_pci() -> tuple[str, dict] | None:
    """Find the AMD XDNA NPU on the PCI bus.

    Several AMD blocks share PCI class 0x118000 (e.g. the Sensor Fusion Hub on
    7840HS). The NPU is the one bound to the ``amdxdna`` driver, so prefer it;
    fall back to the first known XDNA device id if none is bound yet.
    """
    devs = _scan_amd_accel()
    for addr, info in devs:
        if info["driver"] == "amdxdna":
            return addr, info
    for addr, info in devs:
        if info["device_id"] in _DEVICE_TABLE:
            return addr, info
    return devs[0] if devs else None


def _find_device_node_for(sysfs: str) -> str | None:
    # /sys/class/accel/accel0 -> ../devices/.../<addr>/accel/accel0
    #
    # Both sides must be resolved before comparing. `sysfs` is the bus symlink
    # /sys/bus/pci/devices/<addr>; the class link resolves to the canonical
    # /sys/devices/pci0000:00/.../<addr>/accel/accel0, which does NOT contain
    # the symlink path, so a raw substring test never matches -- measured here,
    # where it returned None and detection fell back to a generic node lookup
    # (correct node by luck of there being one, wrong node with two accelerators).
    # #132: these two canonicalisers were os.path.realpath while the calls
    # below are pathlib; PTH has NO realpath rule (measured -- the family has
    # PTH100 abspath and PTH121 samefile), so nothing asked for the change and
    # nothing would stop the old form drifting back. Converted to Path(...).
    # resolve() for one spelling per function, after measuring equivalence on
    # 3.9 AND 3.12 (existing, symlinked, MISSING, `..`) and end-to-end on
    # THIS machine's live tree: 50/50 bus entries and /sys/class/accel/accel0
    # resolve identically and detect() still yields node=/dev/accel/accel0.
    sysfs_real = str(Path(sysfs).resolve())
    for link in sorted(glob.glob(_ACCEL_SYSFS_GLOB)):  # noqa: PTH207  -- tests patch the _ACCEL_SYSFS_GLOB constant (tests/test_detect.py), not glob.glob -- a Path.glob rewrite orphans that seam; the pattern is literal-led so the glob/pathlib dotfile difference is not in play (measured), and Path.glob needs a parent/rest split
        # Segment-boundary containment: a bare substring match would let an
        # address that merely PREFIXES another (0000:c8:00.1 vs 0000:c8:00.1x)
        # claim the wrong block's node. Both sysfs trees are directories, so
        # equality or a separator-terminated prefix is the exact relation.
        real = str(Path(link).resolve())
        if real == sysfs_real or real.startswith(sysfs_real + os.sep):
            minor = Path(link).name
            devpath = f"{DEV_ACCEL_BASE}/{minor}"
            if Path(devpath).exists():
                return devpath
    return None


def _firmware_files(device_id: int | None) -> list[str]:
    if device_id is None:
        return []
    devid = f"{device_id:04x}"
    d = Path(f"{_FIRMWARE_BASE}/{devid}_00")
    if not d.is_dir():
        return []
    # sorted(iterdir()) sorts by full-path string: one shared parent, so the
    # order is exactly the old sorted(listdir)-then-join order.
    return [str(p) for p in sorted(d.iterdir()) if p.is_file() or p.is_symlink()]


def detect() -> NpuDevice:
    found = _find_accel_pci()
    addr, pci = (None, {})
    if found:
        addr, pci = found

    node = None
    if pci.get("sysfs_path"):
        node = _find_device_node_for(pci["sysfs_path"])
    if not node:
        # one home for the fallback (ioctl.find_device_node: sorted glob +
        # os.access R|W). It used to be re-inlined here, so the two could drift
        # on what "usable" means.
        node = find_device_node()

    device_id = pci.get("device_id")
    codename = xdna_gen = aie_family = None
    if device_id in _DEVICE_TABLE:
        codename, xdna_gen, aie_family, _, _ = _DEVICE_TABLE[device_id]

    aie: AieInfo | None = None
    fw_loaded: FirmwareVersion | None = None
    ioctl_error = None
    if node:
        try:
            aie = query_aie_metadata(node)
        except NpuIoctlError as exc:
            ioctl_error = str(exc)
        # Best-effort: the live version only feeds status/validate display
        # (None -> "?"), unlike the geometry query above whose failure is
        # reported in ioctl_error.
        with contextlib.suppress(NpuIoctlError):
            fw_loaded = query_firmware_version(node)

    # Refine generation from live columns if PCI id was unknown.
    if aie and xdna_gen is None:
        if aie.cols >= 8:
            xdna_gen, codename, aie_family = "XDNA 2", "Strix-class", "AIE2P"
        else:
            xdna_gen, codename, aie_family = "XDNA 1", "Phoenix-class", "AIE-ML (AIE2)"

    return NpuDevice(
        pci_address=addr,
        vendor_id=pci.get("vendor_id"),
        device_id=pci.get("device_id"),
        driver=pci.get("driver"),
        sysfs_path=pci.get("sysfs_path"),
        device_node=node,
        codename=codename,
        xdna_gen=xdna_gen,
        aie_family=aie_family,
        aie_info=aie,
        firmware_loaded=fw_loaded,
        firmware_files=_firmware_files(device_id),
        ioctl_error=ioctl_error,
    )
