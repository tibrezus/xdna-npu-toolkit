"""Device-independent tests for xdna_npu.detect (#86).

A fake sysfs tree under tmp_path drives the scan: the code reads sysfs by path,
so real files with real contents exercise the real parsing, and no /sys or
/dev/accel access is needed. Nothing here requires a device, root, or XRT.

`_PCI_BASE`, `_ACCEL_SYSFS_GLOB`, `_FIRMWARE_BASE` (plus `DEV_ACCEL_BASE`,
module constants of `detect.py` (they used to be literals inlined inside function
bodies, which made the scan untestable); overriding them injects a hardware
state without monkeypatching os.listdir.
"""

import os


import pytest

from xdna_npu import detect
from xdna_npu import ioctl as ioctl_mod
from xdna_npu.ioctl import AieInfo, FirmwareVersion


def fake_pci(monkeypatch, tmp_path, entries, name="devices"):
    """Point the PCI scan at <base>/<addr>/{class,vendor,device,driver}.

    entries: addr -> (class_hex, vendor_hex, device_hex, driver|None).
    Pass a distinct `name` when a single test needs more than one tree, since
    tmp_path is shared within a test.

    The <addr> entry is a SYMLINK into a separate canonical tree, because in a
    real /sys the bus path /sys/bus/pci/devices/<addr> is a symlink and
    os.path.realpath() of it lands in /sys/devices/pci.../<addr>. Modelling it
    as a plain directory makes realpath a no-op there, so a production bug that
    compares an UNRESOLVED bus path against an already-resolved class link
    becomes undetectable -- which is how an earlier draft of this file passed
    on exactly that mutation.
    """
    base = tmp_path / "sys" / "bus" / "pci" / name
    canon_root = tmp_path / "sys" / "devices" / f"pci-{name}"
    base.mkdir(parents=True, exist_ok=True)
    for addr, (cls, ven, dev, drv) in entries.items():
        canon = canon_root / addr
        d = canon / "accel" if False else canon
        d.mkdir(parents=True, exist_ok=True)
        (d / "class").write_text(cls + "\n")
        (d / "vendor").write_text(ven + "\n")
        (d / "device").write_text(dev + "\n")
        if drv is not None:
            (d / "driver").symlink_to(f"../../../../drivers/{drv}")   # dangling is fine
        link = base / addr
        if not os.path.lexists(link):
            link.symlink_to(os.path.relpath(canon, base))
    monkeypatch.setattr(detect, "_PCI_BASE", str(base))
    return base


def fake_accel_sysfs(monkeypatch, tmp_path, minors, pci_base=None):
    """/sys/class/accel/<minor> -> the CANONICAL tree the bus symlink points at.

    Call with pci_base=<the base fake_pci returned> so both fixtures agree on
    one canonical address directory; the class link's realpath then contains
    the canonical path and NOT the bus symlink path, exactly as on a real host.
    """
    base = str(pci_base) if pci_base is not None else str(tmp_path / "sys" / "bus" / "pci" / "devices")
    linkdir = tmp_path / "sys" / "class" / "accel"
    linkdir.mkdir(parents=True, exist_ok=True)
    for minor, addr in minors.items():
        # realpath of the bus symlink, which is where the class link must live
        canon = os.path.realpath(os.path.join(str(base), addr))
        target = os.path.join(canon, "accel", minor)
        os.makedirs(target, exist_ok=True)
        (linkdir / minor).symlink_to(os.path.relpath(target, linkdir))
    monkeypatch.setattr(detect, "_ACCEL_SYSFS_GLOB", str(linkdir / "accel*"))
    return linkdir


def fake_dev_nodes(monkeypatch, tmp_path, names):
    """Create /dev/accel/<minor> stand-ins for the node lookups."""
    base = tmp_path / "dev" / "accel"
    base.mkdir(parents=True, exist_ok=True)
    for n in names:
        (base / n).write_text("")
    monkeypatch.setattr(detect, "DEV_ACCEL_BASE", str(base))
    monkeypatch.setattr(detect, "find_device_node",
                        lambda: str(base / sorted(names)[0]) if names else None)
    return base


def fake_firmware(monkeypatch, tmp_path, device_id, files=()):
    base = tmp_path / "lib" / "firmware" / "amdnpu"
    d = base / f"{device_id:04x}_00"
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        (d / f).write_text("")
    monkeypatch.setattr(detect, "_FIRMWARE_BASE", str(base))
    return d


def stub_live_queries(monkeypatch, cols=5, rows=16, fw=(1, 5, 5, 391)):
    """Replace the live ioctl queries: the geometry half of detection, no device."""
    aie = AieInfo(cols=cols, rows=rows, col_size=4096,
                  aie_version_major=1, aie_version_minor=5)
    monkeypatch.setattr(detect, "query_aie_metadata", lambda node=None: aie)
    monkeypatch.setattr(detect, "query_firmware_version",
                        lambda node=None: FirmwareVersion(*fw))
    return aie


NPU = ("0x118000", "0x1022", "0x1502", "amdxdna")


# ─── PCI enumeration ───────────────────────────────────────────────────────

def test_scan_requires_both_class_and_amd_vendor(monkeypatch, tmp_path):
    """Class 0x118000 is shared by several AMD blocks on a 7840HS (the Sensor
    Fusion Hub), and other vendors use the same class. Matching on either one
    alone returns the wrong device."""
    fake_pci(monkeypatch, tmp_path, {
        "0000:c8:00.1": NPU,
        "0000:c9:00.1": ("0x118000", "0x1022", "0x1502", "amdxdna"),
        "0000:00:00.0": ("0x100000", "0x1022", "0x1502", "amdxdna"),   # wrong class
        "0000:01:00.0": ("0x118000", "0x8086", "0x1502", "amdxdna"),   # wrong vendor
    })
    got = detect._scan_amd_accel()
    assert [a for a, _ in got] == ["0000:c8:00.1", "0000:c9:00.1"], got
    assert all(i["driver"] == "amdxdna" for _, i in got)
    assert all(i["vendor_id"] == detect.AMD_VENDOR_ID for _, i in got)
    assert all(i["device_id"] == 0x1502 for _, i in got)


def test_scan_reports_no_driver_instead_of_crashing(monkeypatch, tmp_path):
    """An accelerator with no driver bound reports driver=None rather than
    failing on the missing symlink -- the bound one still reports its name."""
    fake_pci(monkeypatch, tmp_path, {
        "0000:c8:00.1": NPU,
        "0000:c9:00.1": ("0x118000", "0x1022", "0x1502", None),
    })
    found = {a: i["driver"] for a, i in detect._scan_amd_accel()}
    assert found == {"0000:c8:00.1": "amdxdna", "0000:c9:00.1": None}, found


# ─── picking the NPU among several candidates ───────────────────────────────

def test_prefers_the_amdxdna_bound_device(monkeypatch, tmp_path):
    """The NPU is the block bound to amdxdna, not the first in sorted order."""
    fake_pci(monkeypatch, tmp_path, {
        "0000:a0:00.0": ("0x118000", "0x1022", "0x1502", None),       # sorts first
        "0000:a1:00.0": ("0x118000", "0x1022", "0x8888", None),
        "0000:a2:00.0": ("0x118000", "0x1022", "0x17F0", "amdxdna"),
    })
    addr, info = detect._find_accel_pci()
    assert addr == "0000:a2:00.0", addr
    assert info["device_id"] == 0x17F0 and info["driver"] == "amdxdna"


def test_falls_back_to_a_known_device_id_when_unbound(monkeypatch, tmp_path):
    """Fresh boot or after a module reload: no driver symlink yet. Matching a
    known XDNA device id keeps detection working instead of giving up.

    The UNKNOWN id sorts FIRST here, so returning devs[0] is a visible failure:
    putting the known id first would let a missing fallback pass by luck of
    ordering."""
    fake_pci(monkeypatch, tmp_path, {
        "0000:a0:00.0": ("0x118000", "0x1022", "0x1234", "other"),   # sorts first
        "0000:a1:00.0": ("0x118000", "0x1022", "0x1502", None),
    })
    addr, info = detect._find_accel_pci()
    assert addr == "0000:a1:00.0", addr        # the KNOWN id, not devs[0]
    assert info["device_id"] == 0x1502, info


def test_last_resort_first_candidate_then_none(monkeypatch, tmp_path):
    """Only unknown ids: take the first candidate so identity is still reported.
    No candidates at all: None (which detect() must then survive)."""
    fake_pci(monkeypatch, tmp_path, {
        "0000:b0:00.0": ("0x118000", "0x1022", "0x1234", "other")}, name="first")
    addr, _ = detect._find_accel_pci()
    assert addr == "0000:b0:00.0", addr

    fake_pci(monkeypatch, tmp_path, {}, name="empty")
    assert detect._find_accel_pci() is None


# ─── generation classification ──────────────────────────────────────────────

def test_generation_comes_from_the_device_id_table(monkeypatch, tmp_path):
    """0x1502 -> Phoenix / XDNA 1 / AIE-ML; 0x17f0 -> Strix / XDNA 2 / AIE2P.
    The table names the chip without a single ioctl, so `xdna-npu detect` works
    where the driver will not answer queries. Live columns must NOT override a
    known id (hence cols=99)."""
    for dev_id, codename, gen, fam in (
            (0x1502, "Phoenix / Hawk Point", "XDNA 1", "AIE-ML (AIE2)"),
            (0x17F0, "Strix Point", "XDNA 2", "AIE2P")):
        fake_pci(monkeypatch, tmp_path, {
            "0000:c8:00.1": ("0x118000", "0x1022", f"0x{dev_id:04x}", "amdxdna")},
            name=f"g{dev_id:x}")
        # Pin node discovery: detection queries geometry only when it has a node
        # to aim at, so on a host with no /dev/accel the cols=99 stub is never
        # reached and "the table wins" would be asserted against a None.
        fake_dev_nodes(monkeypatch, tmp_path, ["accel0"])
        stub_live_queries(monkeypatch, cols=99, rows=1)
        dev = detect.detect()
        assert dev.aie_info is not None, (dev_id, dev)
        assert (dev.xdna_gen, dev.aie_family, dev.codename) == (gen, fam, codename), dev
        assert dev.device_id == dev_id, dev


def test_generation_refined_from_live_columns_when_id_unknown(monkeypatch, tmp_path):
    """New silicon with an unmapped id is still classified: >= 8 AIE columns
    means XDNA 2. That is the reason columns are read live at all."""
    for cols, gen, fam in ((8, "XDNA 2", "AIE2P"), (5, "XDNA 1", "AIE-ML (AIE2)")):
        fake_pci(monkeypatch, tmp_path, {
            "0000:c8:00.1": ("0x118000", "0x1022", "0xdead", "amdxdna")},
            name=f"c{cols}")
        # A node must be present: detection queries geometry only when it has a
        # node to aim at, so without one aie_info stays None and the live-cols
        # branch is never reached. (This test passed locally only because the
        # dev machine really has /dev/accel/accel0.)
        fake_dev_nodes(monkeypatch, tmp_path, ["accel0"])
        stub_live_queries(monkeypatch, cols=cols, rows=16)
        dev = detect.detect()
        assert dev.aie_info is not None, (cols, dev)
        assert dev.xdna_gen == gen, (cols, dev.xdna_gen)
        assert dev.aie_family == fam, (cols, dev.aie_family)


# ─── device node ────────────────────────────────────────────────────────────

def test_sysfs_link_resolves_the_matching_node(monkeypatch, tmp_path):
    """/sys/class/accel/<minor> -> /dev/accel/<minor>. The sysfs path ties the
    PCI address to the node, so with two accelerators each gets its own node.
    accel1 (not accel0) is deliberate: a hardcoded /dev/accel/accel0 -- what
    engine used to carry before #82 -- would have missed it.
    The fallback is disabled (find_device_node -> None) so a pass can ONLY come
    from the sysfs route."""
    base = fake_pci(monkeypatch, tmp_path, {"0000:c8:00.1": NPU})
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel1": "0000:c8:00.1"}, pci_base=base)
    fake_dev_nodes(monkeypatch, tmp_path, ["accel1"])
    monkeypatch.setattr(detect, "find_device_node", lambda: None)
    stub_live_queries(monkeypatch)
    dev = detect.detect()
    assert dev.device_node == str(tmp_path / "dev" / "accel" / "accel1"), dev.device_node


def test_two_accelerators_do_not_share_a_node(monkeypatch, tmp_path):
    """Two blocks of the same class: the node must follow the *selected* one. A
    'first link wins' implementation would hand the NPU the hub's node."""
    base = fake_pci(monkeypatch, tmp_path, {
        "0000:c8:00.1": NPU,
        "0000:c9:00.1": ("0x118000", "0x1022", "0x1502", None),   # hub, unbound
    })
    # accel0 belongs to the hub, accel1 to the amdxdna-bound NPU
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel0": "0000:c9:00.1",
                                             "accel1": "0000:c8:00.1"}, pci_base=base)
    fake_dev_nodes(monkeypatch, tmp_path, ["accel0", "accel1"])
    monkeypatch.setattr(detect, "find_device_node", lambda: None)
    stub_live_queries(monkeypatch)
    dev = detect.detect()
    assert dev.device_node == str(tmp_path / "dev" / "accel" / "accel1"), dev.device_node


def test_a_prefixing_address_does_not_steal_another_blocks_node(monkeypatch, tmp_path):
    """Containment is checked on PATH SEGMENTS, not as a bare substring.

    Both addresses exist as canonical siblings, and the class link belongs to
    the LONGER one (0000:c8:00.10). Asking for the SHORTER address (0000:c8:00.1)
    resolves inside the same tree, so its path IS a substring of the longer
    block's link target -- a substring test would claim the wrong node. Sibling
    addresses are what make the prefix relation real; making the shorter one
    absent (an earlier draft) left realpath() a no-op and could not distinguish
    the two implementations."""
    base = fake_pci(monkeypatch, tmp_path, {
        "0000:c8:00.1": ("0x118000", "0x1022", "0x1502", None),    # no node for it
        "0000:c8:00.10": ("0x118000", "0x1022", "0x1502", None),
    }, name="pre")
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel1": "0000:c8:00.10"}, pci_base=base)
    fake_dev_nodes(monkeypatch, tmp_path, ["accel1"])
    assert detect._find_device_node_for(f"{base}/0000:c8:00.1") is None, \
        "the shorter address must not match the longer block's link"
    assert detect._find_device_node_for(f"{base}/0000:c8:00.10") == \
        str(tmp_path / "dev" / "accel" / "accel1")


def test_a_matching_link_without_a_node_is_not_reported_as_a_node(monkeypatch, tmp_path):
    """The class link can exist while /dev/accel/<minor> does not (the char
    device is created by a later udev action). Returning the path anyway gives
    callers a node that os.open() cannot open -- the guard is what lets the
    generic fallback, or a clean None, take over."""
    base = fake_pci(monkeypatch, tmp_path, {"0000:c8:00.1": NPU}, name="nope")
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel0": "0000:c8:00.1"}, pci_base=base)
    # deliberately NO node file under dev/accel
    (tmp_path / "dev" / "accel").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(detect, "DEV_ACCEL_BASE", str(tmp_path / "dev" / "accel"))
    monkeypatch.setattr(detect, "find_device_node", lambda: None)
    assert detect._find_device_node_for(f"{base}/0000:c8:00.1") is None


def test_node_falls_back_when_sysfs_does_not_match(monkeypatch, tmp_path):
    """PCI found but no sysfs link for it (driver bound late, udev race): the
    shared ioctl fallback supplies a node, so the tool still reports a device."""
    base = fake_pci(monkeypatch, tmp_path, {"0000:c8:00.1": NPU})
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel0": "0000:zz:00.0"}, pci_base=base)
    nd = fake_dev_nodes(monkeypatch, tmp_path, ["accel0"])
    stub_live_queries(monkeypatch)
    dev = detect.detect()
    assert dev.device_node == str(nd / "accel0"), dev.device_node


def test_sysfs_lookup_needs_the_exact_address(monkeypatch, tmp_path):
    """Containment on the realpath: an unrelated sysfs address must not pick up
    another accelerator's node."""
    base = fake_pci(monkeypatch, tmp_path, {"0000:c8:00.1": NPU})
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel0": "0000:c8:00.1"}, pci_base=base)
    fake_dev_nodes(monkeypatch, tmp_path, ["accel0"])
    hit = detect._find_device_node_for(f"{base}/0000:c8:00.1")
    assert hit == str(tmp_path / "dev" / "accel" / "accel0"), hit
    assert detect._find_device_node_for(f"{base}/9999:11:00.0") is None


def test_the_path_constants_are_the_drivers_real_locations():
    """The scan tests patch these constants, so nothing there pins their
    VALUES -- changing /lib/firmware/amdnpu to a wrong directory would keep
    every scan test green and break every real host. Asserted as absolutes;
    this test deliberately patches nothing.

    Each VALUE is justified by where the driver/kernel actually puts it, not
    by what this repo would like:
      - /dev/accel/accelN -- the accel character-device family the amdxdna
        driver uses (major 529 / "accel"), which is also what ls shows here.
      - /sys/bus/pci/devices -- the standard sysfs PCI device table; entries
        carry class/vendor/device, the three fields the scan reads.
      - /sys/class/accel/accelN -- the driver's sysfs class collection; its
        link basename IS the minor number, which is exactly what makes
        "/dev/accel/<basename>" a valid node path.
      - /lib/firmware/amdnpu/<devid>_00 -- the kernel's firmware-for-modules
        (FFM) directory under sysfs_prefix "amdnpu"; _firmware_files appends
        the lowercase 4-hex device id plus "_00" and lists the npu*.bin entries
        found there, so a wrong base or suffix lists nothing and the doctor
        reports no firmware artifacts on a host that has them."""
    assert ioctl_mod.DEV_ACCEL_BASE == "/dev/accel", ioctl_mod.DEV_ACCEL_BASE
    assert ioctl_mod.DEV_ACCEL_GLOB == "/dev/accel/accel*", ioctl_mod.DEV_ACCEL_GLOB
    assert detect._PCI_BASE == "/sys/bus/pci/devices", detect._PCI_BASE
    assert detect._ACCEL_SYSFS_GLOB == "/sys/class/accel/accel*", detect._ACCEL_SYSFS_GLOB
    assert detect._FIRMWARE_BASE == "/lib/firmware/amdnpu", detect._FIRMWARE_BASE


# ─── firmware artifacts ─────────────────────────────────────────────────────

def test_firmware_files_lists_the_mapped_directory(tmp_path, monkeypatch):
    """device_id -> <FIRMWARE_BASE>/<4-hex-lowercase>_00. A None id must not
    list a bogus path, and an id with no directory yields [] not an error."""
    assert detect._firmware_files(None) == []
    d = fake_firmware(monkeypatch, tmp_path, 0x1502, files=["b.bin", "a.bin"])
    assert detect._firmware_files(0x1502) == [str(d / "a.bin"), str(d / "b.bin")]
    assert detect._firmware_files(0x9999) == []


# ─── degradation paths ──────────────────────────────────────────────────────

def test_detect_degrades_without_a_device(monkeypatch, tmp_path):
    """The CI-runner-without-NPU path: nothing found, no exception, and every
    field says unknown."""
    fake_pci(monkeypatch, tmp_path, {})
    fake_accel_sysfs(monkeypatch, tmp_path, {})
    monkeypatch.setattr(detect, "find_device_node", lambda: None)
    dev = detect.detect()
    for f in ("pci_address", "device_node", "aie_info", "firmware_loaded",
              "codename", "xdna_gen", "ioctl_error"):
        assert getattr(dev, f) is None, (f, dev)
    assert dev.firmware_files == [] and dev.driver is None


def test_ioctl_failure_degrades_but_is_reported(monkeypatch, tmp_path):
    """A failing metadata query must not abort detection: the PCI identity,
    node and firmware version are still reported, and the failure lands in
    ioctl_error so `doctor` can show WHY geometry is missing (an unreadable
    node is a different problem from a missing NPU)."""
    fake_pci(monkeypatch, tmp_path, {"0000:c8:00.1": NPU})
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel0": "0000:c8:00.1"})
    fake_dev_nodes(monkeypatch, tmp_path, ["accel0"])

    def boom(node=None):
        raise detect.NpuIoctlError(
            "GET_INFO(param=1) on node failed: Permission denied (errno 13)")

    monkeypatch.setattr(detect, "query_aie_metadata", boom)
    monkeypatch.setattr(detect, "query_firmware_version",
                        lambda node=None: FirmwareVersion(1, 5, 5, 391))
    dev = detect.detect()
    assert dev.device_id == 0x1502, dev
    assert dev.xdna_gen == "XDNA 1", dev            # the table still classifies it
    assert dev.device_node is not None, dev
    assert dev.aie_info is None, dev
    assert "Permission denied" in (dev.ioctl_error or ""), dev.ioctl_error


def test_firmware_query_failure_degrades_silently(monkeypatch, tmp_path):
    """The live firmware version is best-effort: when its ioctl fails, the
    scan still completes and firmware_loaded degrades to None (status/validate
    then display "?"). Unlike the geometry failure above, this one is NOT
    reported in ioctl_error -- the version feeds display only, so there is
    nothing to diagnose -- which the ioctl_error assert pins on purpose.

    Behavior lock for #96 stage 2: the swallow is a `contextlib.suppress`
    (SIM105) and the S110/S112 gate bans the try/except/pass form, so this
    test is what keeps the degrade itself (not just the idiom) honest."""
    fake_pci(monkeypatch, tmp_path, {"0000:c8:00.1": NPU})
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel0": "0000:c8:00.1"})
    fake_dev_nodes(monkeypatch, tmp_path, ["accel0"])
    # Distinct cols/rows: with 8/8 a swapped tuple looks right, and
    #     an earlier revision of this assertion was probed and SURVIVED for
    #     exactly that reason.
    stub_live_queries(monkeypatch, cols=7, rows=9)   # geometry succeeds

    def boom(node=None):
        raise detect.NpuIoctlError(
            "GET_FIRMWARE_VERSION on node failed: Permission denied (errno 13)")

    monkeypatch.setattr(detect, "query_firmware_version", boom)
    dev = detect.detect()
    assert dev.firmware_loaded is None, dev
    # The geometry survives with its VALUES, not merely its presence: an
    # assertion on `is not None` passed even when the firmware failure corrupted
    # the tuple (gate NIT on this PR).
    assert dev.aie_info == AieInfo(cols=7, rows=9, col_size=4096,
                                   aie_version_major=1,
                                   aie_version_minor=5), dev
    assert dev.device_node is not None, dev
    assert dev.ioctl_error is None, dev.ioctl_error  # display-only: not reported


def test_firmware_query_rethrows_an_unrelated_error(monkeypatch, tmp_path):
    """The suppress at the firmware site names NpuIoctlError, and the SIM105
    rewrite REMOVED it from S110's view (a try/except/pass became a `with
    suppress(...)`), so widening it to Exception now trips no rule at all --
    the gate's probe: `suppress(Exception)` passed both ruff and the suite.
    Only a test that makes a DIFFERENT error escape that call site keeps the
    breadth honest: a real bug in query_firmware_version must not degrade into
    `firmware_loaded = None` and be reported as "version unknown"."""
    fake_pci(monkeypatch, tmp_path, {"0000:c8:00.1": NPU})
    fake_accel_sysfs(monkeypatch, tmp_path, {"accel0": "0000:c8:00.1"})
    fake_dev_nodes(monkeypatch, tmp_path, ["accel0"])
    stub_live_queries(monkeypatch, cols=8, rows=8)

    def broken(node=None):
        raise RuntimeError("bogus ctypes struct in query_firmware_version")

    monkeypatch.setattr(detect, "query_firmware_version", broken)
    with pytest.raises(RuntimeError, match="bogus ctypes struct"):
        detect.detect()
