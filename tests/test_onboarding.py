"""Device-free tests for the guided `xdna-npu setup` planner/executor (#205)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from xdna_npu import cli, onboarding
from xdna_npu.detect import NpuDevice
from xdna_npu.ioctl import AieInfo, FirmwareVersion
from xdna_npu.machine import MachineReport
from xdna_npu.validate import Check, Status
from xdna_npu.verdict import Verdict


def _dev(**over):
    kw = dict(
        pci_address="0000:c9:00.1", vendor_id=0x1022, device_id=0x1502,
        driver="amdxdna", sysfs_path="/sys/devices/pci0000:c9/0000:c9:00.1",
        device_node="/dev/accel/accel0", codename="Phoenix / Hawk Point",
        xdna_gen="XDNA 1", aie_family="AIE-ML (AIE2)",
        aie_info=AieInfo(cols=5, rows=10, col_size=1024,
                         aie_version_major=2, aie_version_minor=0),
        firmware_loaded=FirmwareVersion(1, 0, 0, 1), firmware_files=[],
        ioctl_error=None)
    kw.update(over)
    return NpuDevice(**kw)


def _pass_checks():
    return [
        Check("kernel driver 'amdxdna' bound", Status.PASS, "ok"),
        Check("device node accessible", Status.PASS, "ok"),
        Check("NPU firmware loaded", Status.PASS, "ok"),
        Check("XRT userspace runtime", Status.PASS, "ok"),
        Check("XRT amdxdna plugin", Status.PASS, "ok"),
        Check("memlock (RLIMIT_MEMLOCK)", Status.PASS, "unlimited"),
    ]


def _report(checks=None, **dev_over):
    return MachineReport(
        device=_dev(**dev_over),
        checks=list(checks if checks is not None else _pass_checks()),
        verdict=Verdict(True, "ok", "detail", "reco"))


def _memlock_fail():
    checks = _pass_checks()
    checks[-1] = Check("memlock (RLIMIT_MEMLOCK)", Status.FAIL, "8 MiB",
                       "Run `sudo xdna-npu enable`")
    return checks


def _plugin_fail(hint=""):
    checks = _pass_checks()
    checks[4] = Check("XRT amdxdna plugin", Status.FAIL, "refuses to load", hint)
    return checks


class _Run:
    def __init__(self, rc=0, out="", err="", exc=None):
        self.calls = []
        self.rc, self.out, self.err, self.exc = rc, out, err, exc

    def __call__(self, cmd, *a, **k):
        self.calls.append((cmd, k))
        if self.exc is not None:
            raise self.exc
        return subprocess.CompletedProcess(cmd, self.rc, stdout=self.out, stderr=self.err)


def test_healthy_performance_plan_is_empty():
    plan = onboarding.build_setup_plan(_report(), "Performance")
    assert plan.status == "healthy" and plan.ready
    assert plan.actions == () and plan.blockers == ()
    assert plan.next_command == "xdna-npu doctor"


def test_missing_memlock_dropin_is_an_automatic_root_action(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    assert plan.status == "needs_actions"
    assert [a.id for a in plan.actions] == ["memlock_dropin"]
    action = plan.actions[0]
    assert action.needs_root and action.automatic
    assert onboarding.MEMLOCK_DROPIN in action.description


def test_installed_dropin_turns_memlock_into_a_manual_relogin(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: True)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    assert plan.status == "manual_action_required"
    assert plan.automatic_actions == ()
    action = plan.actions[0]
    assert action.id == "relogin" and not action.needs_root and not action.automatic
    assert "log out and back in" in action.command


@pytest.mark.parametrize("mode", ["Default", None])
def test_non_performance_or_unread_power_mode_is_a_root_action(mode):
    plan = onboarding.build_setup_plan(_report(), mode)
    assert [a.id for a in plan.actions] == ["power_mode"]
    assert plan.actions[0].needs_root
    assert "performance" in plan.actions[0].description
    if mode is None:
        assert "could not be read" in plan.actions[0].reason
    else:
        assert repr(mode) in plan.actions[0].reason


def test_unsupported_generation_blocks_without_actions():
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
        plan = onboarding.build_setup_plan(
            _report(_memlock_fail(), xdna_gen="XDNA 9"), "Default")
        assert plan.status == "blocked"
        assert "unsupported_generation" in [b.id for b in plan.blockers]
        # blocked plans do not gain a power-mode write action
        assert "power_mode" not in [a.id for a in plan.actions]
    finally:
        monkeypatch.undo()


def test_unknown_generation_and_ioctl_error_are_blockers():
    rep = _report(checks=_pass_checks(), xdna_gen=None, ioctl_error="EACCES")
    plan = onboarding.build_setup_plan(rep, "Default")
    ids = [b.id for b in plan.blockers]
    assert "unknown_generation" in ids and "ioctl" in ids
    assert "power_mode" not in [a.id for a in plan.actions]


def test_plugin_abi_mismatch_routes_to_the_container_command():
    hint = ("the amdxdna XRT plugin was built against a different xrt core. "
            "run device work inside the container-local stack "
            "(containers/npu-stack/run.sh)")
    plan = onboarding.build_setup_plan(_report(_plugin_fail(hint)), "Performance")
    assert [b.id for b in plan.blockers] == ["xrt_plugin"]
    assert plan.next_command == "./containers/npu-stack/run.sh"


def test_blocker_hint_command_is_extracted_for_next_step():
    hint = "Arch: `sudo pacman -S xrt xrt-plugin-amdxdna`."
    checks = _pass_checks()
    checks[3] = Check("XRT userspace runtime", Status.FAIL, "xrt not installed", hint)
    plan = onboarding.build_setup_plan(_report(checks), "Performance")
    assert plan.next_command == "sudo pacman -S xrt xrt-plugin-amdxdna"


def test_firmware_warning_and_other_check_ids_are_blockers():
    checks = _pass_checks()
    checks[2] = Check("NPU firmware loaded", Status.WARN, "no version", "update firmware")
    checks[1] = Check("device node accessible", Status.FAIL, "denied", "add render group")
    checks.append(Check("Some New Check", Status.FAIL, "new failure"))
    plan = onboarding.build_setup_plan(_report(checks), "Performance")
    ids = [b.id for b in plan.blockers]
    assert "firmware_warning" in ids
    assert "device_node" in ids
    assert "some_new_check" in ids
    assert plan.next_command == "xdna-npu doctor"


def test_setup_plan_reads_machine_and_power_mode(monkeypatch):
    rep = _report()
    monkeypatch.setattr(onboarding, "machine_report", lambda: rep)
    monkeypatch.setattr(onboarding, "current_power_mode", lambda: "Default")
    plan = onboarding.setup_plan()
    assert plan.report is rep and plan.power_mode == "Default"
    assert [a.id for a in plan.actions] == ["power_mode"]


def test_apply_blocked_plan_never_launches_even_a_privileged_tool(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("subprocess.run must not be called")
    monkeypatch.setattr(onboarding.subprocess, "run", boom)
    plan = onboarding.build_setup_plan(_report(_plugin_fail("container-local stack")), "Performance")
    res = onboarding.apply_setup(plan)
    assert not res.ok and res.exit_code == 1
    assert "blocked:" in res.error and "xrt_plugin" in res.error
    assert res.next_command == "./containers/npu-stack/run.sh"


def test_apply_manual_only_plan_returns_notes_without_subprocess(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: True)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    res = onboarding.apply_setup(plan)
    assert res.ok and res.exit_code == 0
    assert res.notes == ("log out and back in, then run `xdna-npu doctor`",)


def test_apply_root_invokes_the_existing_enable_module(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    after = onboarding.build_setup_plan(_report(), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    rec = _Run(out="enable output")
    monkeypatch.setattr(onboarding.subprocess, "run", rec)
    monkeypatch.setattr(onboarding, "setup_plan", lambda: after)
    res = onboarding.apply_setup(before)
    assert res.ok and res.exit_code == 0
    cmd, kw = rec.calls[0]
    assert cmd == [sys.executable, "-m", "xdna_npu", "enable"]
    assert kw["timeout"] == onboarding.ENABLE_APPLY_TIMEOUT == 60
    assert kw["capture_output"] and kw["text"]
    assert res.stdout == "enable output" and res.after is after


def test_apply_nonroot_uses_resolved_absolute_sudo(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    after = onboarding.build_setup_plan(_report(), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(onboarding.shutil, "which", lambda n: "/usr/bin/sudo")
    rec = _Run()
    monkeypatch.setattr(onboarding.subprocess, "run", rec)
    monkeypatch.setattr(onboarding, "setup_plan", lambda: after)
    res = onboarding.apply_setup(before)
    assert res.ok
    cmd, _ = rec.calls[0]
    assert cmd == ["/usr/bin/sudo", "-E", sys.executable, "-m", "xdna_npu", "enable"]


def test_apply_missing_sudo_reports_an_actionable_error(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(onboarding.shutil, "which", lambda n: None)

    def boom(*a, **k):
        raise AssertionError("no launch when sudo is absent")
    monkeypatch.setattr(onboarding.subprocess, "run", boom)
    res = onboarding.apply_setup(before)
    assert not res.ok and res.exit_code == 1
    assert "sudo not found" in res.error and "sudo xdna-npu enable" in res.error


def test_apply_timeout_is_a_diagnosis(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(onboarding.subprocess, "run",
                        _Run(exc=subprocess.TimeoutExpired(cmd=["x"], timeout=60)))
    res = onboarding.apply_setup(before)
    assert not res.ok and "did not finish within 60s" in res.error


def test_apply_oserror_is_a_diagnosis(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(onboarding.subprocess, "run",
                        _Run(exc=OSError("exec format error")))
    res = onboarding.apply_setup(before)
    assert not res.ok and "could not run privileged enable: exec format error" in res.error


@pytest.mark.parametrize("rc,out,err,needle", [
    (1, "", "permission denied", "permission denied"),
    (2, "only stdout", "", "only stdout"),
    (3, "", "", "enable exited 3"),
])
def test_apply_nonzero_enable_reports_its_message(monkeypatch, rc, out, err, needle):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(onboarding.subprocess, "run", _Run(rc=rc, out=out, err=err))
    res = onboarding.apply_setup(before)
    assert not res.ok and res.exit_code == rc
    assert needle in res.error


def test_apply_verifies_post_state_and_reports_remaining_action(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(onboarding.subprocess, "run", _Run())
    # enable claimed success but the fresh detection still sees the same FAIL
    monkeypatch.setattr(onboarding, "setup_plan", lambda: before)
    res = onboarding.apply_setup(before)
    assert not res.ok and res.exit_code == 1
    assert any("memlock_dropin still needed" in n for n in res.notes)


def test_apply_accepts_pending_relogin_after_dropin_lands(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    after_checks = _memlock_fail()
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: True)
    after = onboarding.build_setup_plan(_report(after_checks), "Performance")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(onboarding.subprocess, "run", _Run())
    monkeypatch.setattr(onboarding, "setup_plan", lambda: after)
    res = onboarding.apply_setup(before)
    assert res.ok and res.exit_code == 0
    assert any("log out and back in" in n for n in res.notes)


def test_apply_verification_rejects_still_default_power_and_new_blocker(monkeypatch):
    before = onboarding.build_setup_plan(_report(), "Default")
    after_checks = _plugin_fail("container-local stack")
    after = onboarding.build_setup_plan(_report(after_checks), "Default")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(onboarding.subprocess, "run", _Run())
    monkeypatch.setattr(onboarding, "setup_plan", lambda: after)
    res = onboarding.apply_setup(before)
    assert not res.ok
    joined = " | ".join(res.notes)
    assert "power mode is still" in joined and "xrt_plugin:" in joined


def test_plan_to_dict_is_json_serializable(monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    doc = plan.to_dict()
    assert doc["status"] == "needs_actions"
    assert doc["actions"][0]["id"] == "memlock_dropin"
    assert doc["blockers"] == []
    assert doc["next_command"] == "xdna-npu doctor"
    json.dumps(doc)


def run_main(capsys, argv):
    try:
        rc = cli.main(argv)
    except SystemExit as e:
        rc = e.code
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_cli_setup_dry_run_json_is_deterministic_and_makes_no_change(capsys, monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    monkeypatch.setattr(cli, "apply_setup", lambda p: (_ for _ in ()).throw(
        AssertionError("apply_setup must not be called on --dry-run")))
    rc, out, err = run_main(capsys, ["setup", "--dry-run", "--json"])
    assert rc == 0
    doc = json.loads(out)
    assert doc["dry_run"] is True and doc["applied"] is False
    assert doc["status"] == "needs_actions"
    assert doc["actions"][0]["needs_root"] is True
    assert err == ""


def test_cli_setup_json_without_yes_is_plan_only(capsys, monkeypatch):
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    monkeypatch.setattr(cli, "apply_setup", lambda p: (_ for _ in ()).throw(
        AssertionError("apply_setup must not be called without --yes")))
    rc, out, _ = run_main(capsys, ["setup", "--json"])
    doc = json.loads(out)
    assert rc == 0 and doc["dry_run"] is False and doc["applied"] is False


def test_cli_setup_json_blocked_returns_one(capsys, monkeypatch):
    plan = onboarding.build_setup_plan(_report(_plugin_fail("container-local stack")), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    rc, out, _ = run_main(capsys, ["setup", "--dry-run", "--json"])
    doc = json.loads(out)
    assert rc == 1 and doc["status"] == "blocked"
    assert doc["next_command"] == "./containers/npu-stack/run.sh"


def test_cli_setup_json_yes_applies_and_prints_one_document(capsys, monkeypatch):
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    after = onboarding.build_setup_plan(_report(), "Performance")
    res = onboarding.SetupResult(True, 0, stdout="enable out", before=before,
                                 after=after, next_command="xdna-npu doctor")
    monkeypatch.setattr(cli, "setup_plan", lambda: before)
    called = []
    monkeypatch.setattr(cli, "apply_setup", lambda p: (called.append(p), res)[1])
    rc, out, _ = run_main(capsys, ["setup", "--json", "--yes"])
    doc = json.loads(out)
    assert rc == 0 and called == [before]
    assert doc["applied"] is True and doc["after"]["status"] == "healthy"


def test_cli_setup_text_dry_run_shows_plan_and_next_command(capsys, monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    rc, out, _ = run_main(capsys, ["setup", "--dry-run"])
    assert rc == 0
    assert "Setup plan" in out and "memlock_dropin" in out
    assert "Next command    : xdna-npu doctor" in out


def test_cli_setup_text_blocked_does_not_prompt(capsys, monkeypatch):
    plan = onboarding.build_setup_plan(_report(_plugin_fail("container-local stack")), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(
        AssertionError("no prompt when blocked")))
    rc, out, _ = run_main(capsys, ["setup"])
    assert rc == 1 and "xrt_plugin" in out


def test_cli_setup_text_healthy_returns_zero_without_apply(capsys, monkeypatch):
    plan = onboarding.build_setup_plan(_report(), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    monkeypatch.setattr(cli, "apply_setup", lambda p: (_ for _ in ()).throw(
        AssertionError("healthy plan must not apply")))
    rc, out, _ = run_main(capsys, ["setup"])
    assert rc == 0 and "Status          : healthy" in out


def test_cli_setup_text_manual_action_prints_command(capsys, monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: True)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    rc, out, _ = run_main(capsys, ["setup"])
    assert rc == 0 and "relogin" in out and "manual" in out
    assert "log out and back in" in out


def test_cli_setup_declined_prompt_changes_nothing(capsys, monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    monkeypatch.setattr(cli, "apply_setup", lambda p: (_ for _ in ()).throw(
        AssertionError("declined plan must not apply")))
    rc, out, _ = run_main(capsys, ["setup"])
    assert rc == 1 and "Aborted; nothing was changed." in out


def test_cli_setup_eof_prompt_is_declined(capsys, monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    plan = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    monkeypatch.setattr(cli, "setup_plan", lambda: plan)
    monkeypatch.setattr("builtins.input", lambda prompt: (_ for _ in ()).throw(EOFError))
    rc, out, _ = run_main(capsys, ["setup"])
    assert rc == 1 and "Aborted" in out


def test_cli_setup_confirmed_prompt_applies_and_renders_result(capsys, monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    after = onboarding.build_setup_plan(_report(), "Performance")
    res = onboarding.SetupResult(
        True, 0, stdout="enable out", stderr="enable err", before=before,
        after=after, notes=("done note",), next_command="xdna-npu doctor")
    monkeypatch.setattr(cli, "setup_plan", lambda: before)
    called = []
    monkeypatch.setattr(cli, "apply_setup", lambda p: (called.append(p), res)[1])
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    rc, out, _ = run_main(capsys, ["setup"])
    assert rc == 0 and called == [before]
    assert "enable out" in out and "enable err" in out and "done note" in out
    assert "Next command    : xdna-npu doctor" in out


def test_cli_setup_yes_skips_prompt_and_renders_error(capsys, monkeypatch):
    monkeypatch.setattr(onboarding, "memlock_dropin_installed", lambda: False)
    before = onboarding.build_setup_plan(_report(_memlock_fail()), "Performance")
    res = onboarding.SetupResult(False, 1, error="boom", before=before,
                                 next_command="xdna-npu doctor")
    monkeypatch.setattr(cli, "setup_plan", lambda: before)
    monkeypatch.setattr(cli, "apply_setup", lambda p: res)
    monkeypatch.setattr("builtins.input", lambda prompt: (_ for _ in ()).throw(
        AssertionError("--yes must not prompt")))
    rc, out, _ = run_main(capsys, ["setup", "--yes"])
    assert rc == 1 and "✗ boom" in out
