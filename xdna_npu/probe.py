"""`xdna-npu probe`: what works on THIS box, and why a probe could not run (#177).

Two kinds of rows, never blended:

* **live** — answered by this machine right now (device node / driver / AIE
  array / firmware from one `detect()`, memlock from `validate.memlock_check`).
  A row that could not run carries the reason (`ioctl_error`, the device-node
  absence, the memlock hint).
* **recorded** — the measured capability facts (`xdna_npu/capabilities.py`),
  shown only as what the frozen record says for the detected device
  generation. If this machine is not an XDNA 1 (or no device was detected) the
  row is `unavailable` with that reason; if it is, a verified fact is `pass`
  and the live re-run is named as a device-bound harness (`iron/designs/`).

Statuses: `pass`, `fail`, `unavailable`. `source` is `"live"` or the frozen
record path. `ProbeReport.failed` is true only for a live `fail` (a failing
memlock check), the same thing `validate` exits 1 on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .capabilities import CAPABILITIES
from .detect import NpuDevice, detect
from .machine import device_dict
from .validate import Status, memlock_check


@dataclass(frozen=True)
class ProbeResult:
    id: str
    status: str        # "pass" | "fail" | "unavailable"
    detail: str
    reason: str = ""   # why it could not run / what the live re-run needs
    source: str = "live"

    def to_dict(self) -> dict:
        return {"id": self.id, "status": self.status, "detail": self.detail,
                "reason": self.reason, "source": self.source}


@dataclass(frozen=True)
class ProbeReport:
    device: NpuDevice
    probes: list[ProbeResult] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(p.status == "fail" for p in self.probes)

    def to_dict(self) -> dict:
        return {"device": device_dict(self.device),
                "probes": [p.to_dict() for p in self.probes]}


def _live_probes(dev: NpuDevice) -> list[ProbeResult]:
    rows = []
    if dev.device_node and dev.driver:
        rows.append(ProbeResult(
            "device", "pass",
            f"{dev.device_node} ({dev.codename or 'unknown'}, {dev.xdna_gen or 'unknown'})"))
    else:
        rows.append(ProbeResult(
            "device", "unavailable", "no NPU device node with a bound driver",
            dev.ioctl_error or "no /dev/accel/accel* node"))
    if dev.aie_info:
        rows.append(ProbeResult(
            "aie_array", "pass",
            f"{dev.aie_info.cols} cols x {dev.aie_info.rows} rows, "
            f"AIE v{dev.aie_info.aie_version}"))
    else:
        rows.append(ProbeResult(
            "aie_array", "unavailable", "AIE metadata ioctl did not answer",
            dev.ioctl_error or "no device to query"))
    if dev.firmware_loaded:
        rows.append(ProbeResult("firmware", "pass", str(dev.firmware_loaded)))
    else:
        rows.append(ProbeResult(
            "firmware", "unavailable", "firmware version ioctl did not answer",
            dev.ioctl_error or "no device to query"))
    ml = memlock_check()
    if ml.status == Status.PASS:
        rows.append(ProbeResult("memlock", "pass", ml.detail, source="live"))
    elif ml.status == Status.FAIL:
        rows.append(ProbeResult("memlock", "fail", ml.detail, ml.hint))
    else:
        rows.append(ProbeResult("memlock", "unavailable", ml.detail, ml.hint))
    return rows


def _recorded_probes(dev: NpuDevice) -> list[ProbeResult]:
    rows = []
    for c in CAPABILITIES:
        family_matches = dev.xdna_gen == c.family and bool(dev.device_node)
        if not family_matches:
            reason = (
                f"no {c.family} device detected (found: {dev.xdna_gen or 'none'}); "
                f"recorded on {c.family} only")
            rows.append(ProbeResult(c.id, "unavailable", c.outcome, reason, c.record))
        elif c.verified:
            rows.append(ProbeResult(
                c.id, "pass", c.outcome,
                "recorded on this hardware; live re-run is a device-bound "
                "harness in iron/designs/", c.record))
        else:
            rows.append(ProbeResult(
                c.id, "unavailable", c.outcome,
                f"recorded on this hardware ({c.family}); not verified by a live run",
                c.record))
    return rows


def probe_report(dev: NpuDevice | None = None) -> ProbeReport:
    """Run the live probes once and attach the recorded capability rows."""
    dev = dev if dev is not None else detect()
    return ProbeReport(device=dev,
                       probes=_live_probes(dev) + _recorded_probes(dev))
