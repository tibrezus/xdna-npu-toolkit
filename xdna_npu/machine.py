"""One report of what THIS machine can do (issue #165).

The facts `xdna-npu doctor` renders used to be produced by composing three
side-effecting commands (`cmd_detect`, `cmd_validate`, `assess`), each calling
`detect()` again -- three live scans for one report -- and `doctor --json`
emitted two JSON documents plus a text verdict, because the rendering was fused
to the facts. This module owns the fact set: `machine_report()` detects ONCE
and returns one value; the CLI commands are renderers over it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .detect import NpuDevice, detect
from .validate import Check, Status, validate_stack
from .verdict import Verdict, assess


def device_dict(dev: NpuDevice) -> dict:
    """The JSON shape of a detected device (`detect --json`)."""
    return {
        "pci_address": dev.pci_address,
        "vendor_id": dev.vendor_id,
        "device_id": dev.device_id,
        "driver": dev.driver,
        "device_node": dev.device_node,
        "codename": dev.codename,
        "xdna_gen": dev.xdna_gen,
        "aie_family": dev.aie_family,
        "aie_cols": dev.aie_info.cols if dev.aie_info else None,
        "aie_rows": dev.aie_info.rows if dev.aie_info else None,
        "aie_version": dev.aie_info.aie_version if dev.aie_info else None,
        "firmware_loaded": str(dev.firmware_loaded) if dev.firmware_loaded else None,
        "ioctl_error": dev.ioctl_error,
    }


def check_dict(c: Check) -> dict:
    """The JSON shape of one stack check (`validate --json`)."""
    return {"name": c.name, "status": c.status.value, "detail": c.detail,
            "hint": c.hint}


def verdict_dict(v: Verdict) -> dict:
    """The JSON shape of the feasibility verdict (`doctor --json`)."""
    return {"can_run_llm": v.can_run_llm, "summary": v.summary,
            "detail": v.detail, "recommendation": v.recommendation}


@dataclass(frozen=True)
class MachineReport:
    """What this machine is and can do, from ONE detection pass."""
    device: NpuDevice
    checks: list[Check] = field(default_factory=list)
    verdict: Verdict | None = None

    @property
    def failed(self) -> bool:
        return any(c.status == Status.FAIL for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "device": device_dict(self.device),
            "checks": [check_dict(c) for c in self.checks],
            "verdict": verdict_dict(self.verdict) if self.verdict else None,
        }


def machine_report(dev: NpuDevice | None = None) -> MachineReport:
    """Detect once, then validate + assess the same device."""
    dev = dev if dev is not None else detect()
    return MachineReport(device=dev, checks=validate_stack(dev), verdict=assess(dev))
