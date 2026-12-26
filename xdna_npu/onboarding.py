"""Guided setup planning and execution for `xdna-npu setup` (#205).

`setup` composes the existing fact set (`machine_report`) and the existing
privileged fixes (`xdna-npu enable`) rather than duplicating either. It plans
from the validation checks, refuses to touch a machine it cannot safely fix,
asks before privilege escalation, then re-reads the machine to verify the
post-state. `--dry-run` is the plan without the prompt or the write.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

from .enable import POWER_MODE_TARGET, current_power_mode
from .machine import MachineReport, check_dict, machine_report, device_dict, verdict_dict
from .validate import MEMLOCK_DROPIN, Status, memlock_dropin_installed

# The generations this toolkit knows how to diagnose and enable. An unknown
# generation is a blocker, not a guess: setup must never mutate a box whose
# semantics it cannot name.
SUPPORTED_GENERATIONS = ("XDNA 1", "XDNA 2")

# `xdna-npu enable` is itself two bounded operations (xrt-smi examine 15 s +
# configure 30 s) plus Python startup; 60 s leaves room without turning a hung
# sudo/device into an unbounded parent. Single consumer -> local fact, same
# policy as timeouts.py's single-site exceptions.
ENABLE_APPLY_TIMEOUT = 60

_BACKTICK_RE = re.compile(r"`([^`]+)`")
_CHECK_IDS = {
    "kernel driver 'amdxdna' bound": "driver",
    "device node accessible": "device_node",
    "NPU firmware loaded": "firmware",
    "XRT userspace runtime": "xrt",
    "XRT amdxdna plugin": "xrt_plugin",
}


@dataclass(frozen=True)
class SetupAction:
    id: str
    description: str
    reason: str
    needs_root: bool
    automatic: bool = True
    command: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "reason": self.reason,
            "needs_root": self.needs_root,
            "automatic": self.automatic,
            "command": self.command,
        }


@dataclass(frozen=True)
class SetupBlocker:
    id: str
    detail: str
    hint: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "detail": self.detail, "hint": self.hint}


@dataclass(frozen=True)
class SetupPlan:
    report: MachineReport
    power_mode: str | None
    actions: tuple[SetupAction, ...] = ()
    blockers: tuple[SetupBlocker, ...] = ()

    @property
    def automatic_actions(self) -> tuple[SetupAction, ...]:
        return tuple(a for a in self.actions if a.automatic)

    @property
    def ready(self) -> bool:
        return not self.blockers

    @property
    def status(self) -> str:
        if self.blockers:
            return "blocked"
        if self.automatic_actions:
            return "needs_actions"
        if self.actions:
            return "manual_action_required"
        return "healthy"

    @property
    def next_command(self) -> str:
        for b in self.blockers:
            if "containers/npu-stack/run.sh" in b.hint or "container-local stack" in b.hint:
                return "./containers/npu-stack/run.sh"
        for b in self.blockers:
            for cmd in _BACKTICK_RE.findall(b.hint):
                if cmd.startswith(("sudo ", "xdna-", "pacman ", "journalctl", "dmesg", "./")) \
                        or " " in cmd:
                    return cmd
        return "xdna-npu doctor"

    def to_dict(self) -> dict:
        return {
            "device": device_dict(self.report.device),
            "checks": [check_dict(c) for c in self.report.checks],
            "verdict": verdict_dict(self.report.verdict) if self.report.verdict else None,
            "power_mode": self.power_mode,
            "actions": [a.to_dict() for a in self.actions],
            "blockers": [b.to_dict() for b in self.blockers],
            "status": self.status,
            "ready": self.ready,
            "next_command": self.next_command,
        }


@dataclass(frozen=True)
class SetupResult:
    ok: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    error: str = ""
    before: SetupPlan | None = None
    after: SetupPlan | None = None
    notes: tuple[str, ...] = ()
    next_command: str = "xdna-npu doctor"

    def to_dict(self) -> dict:
        doc = {
            "ok": self.ok,
            "exit_code": self.exit_code,
            "error": self.error,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "notes": list(self.notes),
            "next_command": self.next_command,
            "before": self.before.to_dict() if self.before else None,
            "after": self.after.to_dict() if self.after else None,
        }
        return doc


def _check_blocker_id(name: str) -> str:
    if name in _CHECK_IDS:
        return _CHECK_IDS[name]
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "check"


def build_setup_plan(report: MachineReport, power_mode: str | None) -> SetupPlan:
    """Pure plan from one machine report + one power-mode reading."""
    blockers: list[SetupBlocker] = []
    actions: list[SetupAction] = []
    dev = report.device

    if dev.xdna_gen is not None and dev.xdna_gen not in SUPPORTED_GENERATIONS:
        blockers.append(SetupBlocker(
            "unsupported_generation",
            f"NPU generation {dev.xdna_gen!r} is not supported by setup",
            "This toolkit's setup path covers XDNA 1 and XDNA 2; run "
            "`xdna-npu doctor` for a diagnosis without changing anything."))
    elif dev.xdna_gen is None and dev.driver:
        blockers.append(SetupBlocker(
            "unknown_generation",
            "could not determine the NPU generation",
            "Run `xdna-npu doctor` to inspect the device before applying fixes."))

    if dev.ioctl_error:
        blockers.append(SetupBlocker(
            "ioctl",
            f"live device metadata query failed: {dev.ioctl_error}",
            "Check device-node permissions and `dmesg | grep amdxdna`."))

    for check in report.checks:
        if check.status == Status.FAIL:
            name = check.name
            if name == "memlock (RLIMIT_MEMLOCK)":
                if memlock_dropin_installed():
                    actions.append(SetupAction(
                        "relogin",
                        "Re-login to activate the memlock limits drop-in",
                        check.detail,
                        needs_root=False,
                        automatic=False,
                        command="log out and back in, then run `xdna-npu doctor`"))
                else:
                    actions.append(SetupAction(
                        "memlock_dropin",
                        f"Install the memlock limits drop-in ({MEMLOCK_DROPIN})",
                        check.detail,
                        needs_root=True))
            else:
                b = SetupBlocker(_check_blocker_id(name), check.detail, check.hint)
                if b not in blockers:
                    blockers.append(b)
        elif check.status == Status.WARN and check.name == "NPU firmware loaded":
            blockers.append(SetupBlocker("firmware_warning", check.detail, check.hint))

    # Power mode is only meaningful once the stack is healthy enough to query
    # and use the device. Do not append a write action to a blocked plan.
    if not blockers:
        if power_mode is None:
            actions.append(SetupAction(
                "power_mode",
                f"Set NPU power mode to {POWER_MODE_TARGET}",
                "the current power mode could not be read; setting performance is the safe default",
                needs_root=True))
        elif power_mode.lower() != POWER_MODE_TARGET:
            actions.append(SetupAction(
                "power_mode",
                f"Set NPU power mode to {POWER_MODE_TARGET}",
                f"current power mode is {power_mode!r}, target is {POWER_MODE_TARGET!r}",
                needs_root=True))

    return SetupPlan(report=report, power_mode=power_mode,
                     actions=tuple(actions), blockers=tuple(blockers))


def setup_plan() -> SetupPlan:
    """Detect, validate, read power mode, and return the plan (read-only)."""
    report = machine_report()
    return build_setup_plan(report, current_power_mode())


def _privileged_command() -> tuple[list[str] | None, str]:
    """Return (argv, error). argv runs the existing `enable` command."""
    cmd = [sys.executable, "-m", "xdna_npu", "enable"]
    if os.geteuid() == 0:
        return cmd, ""
    sudo = shutil.which("sudo")
    if not sudo:
        return None, "sudo not found; run `sudo xdna-npu enable` manually"
    return [sudo, "-E", *cmd], ""


def _verify_after_apply(before: SetupPlan, after: SetupPlan) -> tuple[bool, list[str]]:
    """Check the re-read machine against the actions that were requested."""
    notes: list[str] = []
    problems: list[str] = []
    pending_relogin = any(a.id == "relogin" for a in after.actions)
    if pending_relogin:
        notes.append("Memlock drop-in is installed; log out and back in for it to take effect.")
    if after.blockers:
        problems.extend(f"{b.id}: {b.detail}" for b in after.blockers)
    remaining_auto = after.automatic_actions
    if remaining_auto:
        problems.extend(f"{a.id} still needed: {a.reason}" for a in remaining_auto)
    for check in after.report.checks:
        if check.status != Status.FAIL:
            continue
        if pending_relogin and check.name == "memlock (RLIMIT_MEMLOCK)":
            continue
        problems.append(f"{check.name}: {check.detail}")
    if before.automatic_actions and after.power_mode is not None \
            and after.power_mode.lower() != POWER_MODE_TARGET:
        problems.append(f"power mode is still {after.power_mode!r}")
    return not problems, notes + problems


def apply_setup(plan: SetupPlan) -> SetupResult:
    """Apply the plan's automatic actions, then verify from a fresh detection."""
    if plan.blockers:
        detail = "; ".join(f"{b.id}: {b.detail}" for b in plan.blockers)
        return SetupResult(False, 1, error=f"blocked: {detail}",
                           before=plan, next_command=plan.next_command)
    automatic = plan.automatic_actions
    if not automatic:
        notes = tuple(a.command for a in plan.actions if a.command)
        return SetupResult(True, 0, before=plan, after=plan, notes=notes,
                           next_command=plan.next_command)
    cmd, err = _privileged_command()
    if cmd is None:
        return SetupResult(False, 1, error=err, before=plan,
                           next_command=plan.next_command)
    try:
        proc = subprocess.run(  # noqa: S603 -- argv[0]=sys.executable or shutil.which('sudo') absolute (S607 pass); remaining argv is the fixed `-m xdna_npu enable` module command, no caller data
            cmd, capture_output=True, text=True, timeout=ENABLE_APPLY_TIMEOUT)
    except subprocess.TimeoutExpired:
        return SetupResult(
            False, 1,
            error=f"privileged enable did not finish within {ENABLE_APPLY_TIMEOUT}s",
            before=plan, next_command=plan.next_command)
    except OSError as exc:
        return SetupResult(False, 1,
                           error=f"could not run privileged enable: {exc}",
                           before=plan, next_command=plan.next_command)
    stdout, stderr = proc.stdout or "", proc.stderr or ""
    if proc.returncode != 0:
        msg = stderr.strip() or stdout.strip() or f"enable exited {proc.returncode}"
        return SetupResult(False, proc.returncode or 1,
                           stdout=stdout, stderr=stderr,
                           error=f"privileged enable failed: {msg}",
                           before=plan, next_command=plan.next_command)
    after = setup_plan()
    ok, notes = _verify_after_apply(plan, after)
    return SetupResult(ok, 0 if ok else 1, stdout=stdout, stderr=stderr,
                       before=plan, after=after, notes=tuple(notes),
                       next_command=after.next_command)
