"""#177: `xdna-npu probe` — live probes and recorded capability rows.

Device-free: fake NpuDevice values and pinned memlock results; no ioctl, no
device node, no host filesystem state.
"""
from __future__ import annotations

from xdna_npu import probe as probe_mod
from xdna_npu.capabilities import CAPABILITIES
from xdna_npu.detect import NpuDevice
from xdna_npu.ioctl import AieInfo, FirmwareVersion
from xdna_npu.probe import probe_report
from xdna_npu.validate import Check, Status


def _dev(**over):
    kw = dict(
        pci_address="0000:c9:00.1", vendor_id=0x1022, device_id=0x1502,
        driver="amdxdna", sysfs_path="/sys/devices/pci0000:c9/0000:c9:00.1",
        device_node="/dev/accel/accel0", codename="Phoenix / Hawk Point",
        xdna_gen="XDNA 1", aie_family="AIE-ML (AIE2)",
        aie_info=AieInfo(cols=5, rows=6, col_size=1024,
                         aie_version_major=1, aie_version_minor=1),
        firmware_loaded=FirmwareVersion(1, 5, 5, 391),
        firmware_files=[], ioctl_error=None,
    )
    kw.update(over)
    return NpuDevice(**kw)


def _pin_memlock(monkeypatch, status=Status.PASS, detail="unlimited", hint=""):
    monkeypatch.setattr(probe_mod, "memlock_check",
                        lambda: Check("memlock (RLIMIT_MEMLOCK)", status, detail, hint))


def _by_id(rep):
    return {p.id: p for p in rep.probes}


def test_healthy_device_live_probes_pass_and_recorded_verified_pass(monkeypatch):
    _pin_memlock(monkeypatch)
    rep = probe_report(_dev())
    rows = _by_id(rep)
    assert rep.failed is False
    for pid in ("device", "aie_array", "firmware", "memlock"):
        assert rows[pid].status == "pass" and rows[pid].source == "live", pid
    assert "5 cols x 6 rows" in rows["aie_array"].detail
    # recorded fact for the measured generation, verified ones pass
    for c in CAPABILITIES:
        row = rows[c.id]
        assert row.source == c.record
        assert row.detail == c.outcome
        if c.verified:
            assert row.status == "pass", c.id
            assert "iron/designs/" in row.reason
        else:
            assert row.status == "unavailable", c.id
            assert "not verified by a live run" in row.reason


def test_device_free_host_states_what_could_not_run_and_why(monkeypatch):
    _pin_memlock(monkeypatch, Status.FAIL, "64 MiB too low", "re-login")
    dev = _dev(device_node=None, driver=None, aie_info=None,
               firmware_loaded=None, xdna_gen=None,
               ioctl_error="ENODEV: no NPU found")
    rep = probe_report(dev)
    rows = _by_id(rep)
    for pid in ("device", "aie_array", "firmware"):
        assert rows[pid].status == "unavailable", pid
        assert "ENODEV" in rows[pid].reason, pid
    assert rows["memlock"].status == "fail" and rows["memlock"].reason == "re-login"
    assert rep.failed is True, "a live fail is the only failure"
    for c in CAPABILITIES:
        assert rows[c.id].status == "unavailable", c.id
        assert "no XDNA 1 device detected (found: none)" in rows[c.id].reason
    data = rep.to_dict()
    assert data["device"]["device_node"] is None
    assert [p["id"] for p in data["probes"]][:4] == [
        "device", "aie_array", "firmware", "memlock"]


def test_no_live_fail_with_unavailable_memlock_is_not_failed(monkeypatch):
    _pin_memlock(monkeypatch, Status.WARN, "could not read", "check limits")
    rep = probe_report(_dev(device_node=None, driver=None))
    rows = _by_id(rep)
    assert rows["memlock"].status == "unavailable"
    assert rep.failed is False


def test_recorded_rows_are_unavailable_on_a_different_generation(monkeypatch):
    _pin_memlock(monkeypatch)
    rep = probe_report(_dev(xdna_gen="XDNA 2", codename="Strix-class",
                            aie_family="AIE2P"))
    rows = _by_id(rep)
    for c in CAPABILITIES:
        assert rows[c.id].status == "unavailable", c.id
        assert "recorded on XDNA 1 only" in rows[c.id].reason
        assert "found: XDNA 2" in rows[c.id].reason


def test_probe_report_uses_the_given_device_and_does_not_detect_again(monkeypatch):
    _pin_memlock(monkeypatch)
    monkeypatch.setattr(probe_mod, "detect",
                        lambda: (_ for _ in ()).throw(AssertionError("detect called")))
    rep = probe_report(_dev())
    assert rep.device.xdna_gen == "XDNA 1"
