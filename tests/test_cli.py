"""Device-free tests for the xdna-npu command layer (xdna_npu.cli) (#104).

Every subcommand wires an already-tested worker function (detect, validate,
enable, verdict, runner, embed, export_model) through a thin wrapper whose
argument plumbing, output shape and exit codes were previously unpinned --
cli.py sat at 0 % coverage while being the only `xdna-npu` surface users run.

Here the workers are stubbed at the cli module boundary (they were imported
into that namespace by `from .detect import detect` and friends), so no test
touches a device, root, XRT, torch, or the network. Assertions pin three
things per subcommand: what is passed through to the worker (the plumbing),
what is printed (the operator-visible shape), and what is returned (the exit
code a shell sees).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from xdna_npu import cli, embed as embed_mod, machine, probe as probe_mod, runner as runner_mod
from xdna_npu.detect import NpuDevice
from xdna_npu.embed import EpProbe, AMD_PKGS
from xdna_npu.errors import StackNotReadyError
from xdna_npu.ioctl import AieInfo, FirmwareVersion
from xdna_npu.runner import EmbedConfig, EmbedResult
from xdna_npu.validate import Check, Status
from xdna_npu.verdict import Verdict


# --- helpers -------------------------------------------------------------------

def run_main(capsys, argv):
    """Run cli.main, mapping argparse's SystemExit onto the shell-visible code."""
    try:
        rc = cli.main(argv)
    except SystemExit as e:  # argparse --help (0) / usage errors (2)
        rc = e.code
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def recorder(ret=None):
    """Stub that records every call as (args, kwargs) and returns ret."""
    calls = []

    def stub(*a, **k):
        calls.append((a, k))
        return ret

    return stub, calls


def fake_dev(**over):
    kw = dict(
        pci_address="0000:c9:00.1",
        vendor_id=0x1022,
        device_id=0x1502,
        driver="amdxdna",
        sysfs_path="/sys/devices/pci0000:c9/0000:c9:00.1",
        device_node="/dev/accel/accel0",
        codename="Phoenix / Hawk Point",
        xdna_gen="XDNA 1",
        aie_family="AIE-ML (AIE2)",
        aie_info=AieInfo(cols=5, rows=10, col_size=1024, aie_version_major=2, aie_version_minor=0),
        firmware_loaded=FirmwareVersion(1, 0, 0, 1),
        firmware_files=["amdxdna_fw_1502.bin"],
        ioctl_error=None,
    )
    kw.update(over)
    return NpuDevice(**kw)


def ok_probe(**over):
    kw = dict(vitisai_available=True, session_initialized=True,
              providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
              compile_supported=True, messages=[], deployment_only=False)
    kw.update(over)
    return EpProbe(**kw)


def ok_result(**over):
    kw = dict(text="hello world", device="CPU", embedding=[0.1, 0.2, 0.3], dim=3, ms=1.5)
    kw.update(over)
    return EmbedResult(**kw)


# --- `probe` (#177) -------------------------------------------------------------

def _probe_report(failed: bool = False):
    from xdna_npu.probe import ProbeReport, ProbeResult
    statuses = [("device", "pass", "ok"),
                ("memlock", "fail" if failed else "pass", "detail")]
    rows = [ProbeResult(pid, st, det, "" if st == "pass" else "why") for pid, st, det in statuses]
    return ProbeReport(device=fake_dev(), probes=rows)


def test_probe_json_prints_one_document_and_maps_exit_code(capsys, monkeypatch):
    monkeypatch.setattr(cli, "probe_report", lambda: _probe_report())
    rc, out, _ = run_main(capsys, ["probe", "--json"])
    assert rc == 0
    data = json.loads(out)
    assert [p["id"] for p in data["probes"]] == ["device", "memlock"]
    assert data["device"]["xdna_gen"] == "XDNA 1"
    monkeypatch.setattr(cli, "probe_report", lambda: _probe_report(failed=True))
    rc, _, _ = run_main(capsys, ["probe", "--json"])
    assert rc == 1


def test_probe_text_renders_status_detail_and_reason(capsys, monkeypatch):
    monkeypatch.setattr(cli, "probe_report", lambda: _probe_report(failed=True))
    rc, out, _ = run_main(capsys, ["probe"])
    assert rc == 1
    assert "Capability probe" in out
    assert "[pass] device" in out and "[fail] memlock" in out
    assert "→ why" in out


def test_probe_defaults_to_probe_report(capsys, monkeypatch):
    monkeypatch.setattr(probe_mod, "detect", lambda: fake_dev())
    monkeypatch.setattr(probe_mod, "memlock_check",
                        lambda: Check("memlock (RLIMIT_MEMLOCK)", Status.PASS, "unlimited"))
    rc, out, _ = run_main(capsys, ["probe", "--json"])
    assert rc == 0
    data = json.loads(out)
    ids = [p["id"] for p in data["probes"]]
    assert ids[:4] == ["device", "aie_array", "firmware", "memlock"]
    assert all(p["source"] != "live" or p["status"] != "fail" for p in data["probes"])


# --- parser surface -------------------------------------------------------------

SUBCOMMANDS = ["doctor", "detect", "validate", "setup", "enable", "embed-check", "embed-setup",
               "embed-status", "embed-export", "embed-run", "probe", "status", "diagnostics"]


def test_help_lists_every_subcommand(capsys):
    rc, out, _ = run_main(capsys, ["--help"])
    assert rc == 0
    for name in SUBCOMMANDS:
        assert name in out


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_subcommand_help_renders_usage(capsys, name):
    rc, out, _ = run_main(capsys, [name, "--help"])
    assert rc == 0
    assert f"usage: xdna-npu {name}" in out


def test_no_args_is_a_defined_usage_error(capsys):
    rc, _, err = run_main(capsys, [])
    assert rc == 2
    assert "required" in err


def test_unknown_subcommand_is_a_usage_error(capsys):
    rc, _, err = run_main(capsys, ["frobnicate"])
    assert rc == 2
    assert "invalid choice" in err


def test_version_flag(capsys):
    from xdna_npu import __version__
    rc, out, _ = run_main(capsys, ["--version"])
    assert rc == 0
    assert out.strip() == f"xdna-npu {__version__}"


# --- detect ---------------------------------------------------------------------

def test_detect_passes_through_device_fields_and_exits_zero(capsys, monkeypatch):
    stub, calls = recorder(fake_dev())
    monkeypatch.setattr(cli, "detect", stub)
    rc, out, _ = run_main(capsys, ["detect"])
    assert rc == 0
    assert calls == [((), {})]  # worker called exactly once, with no arguments
    assert "PCI address     : 0000:c9:00.1" in out
    assert "Vendor:Device   : 0x1022:0x1502" in out
    assert "Codename        : Phoenix / Hawk Point" in out
    assert "XDNA generation : XDNA 1" in out
    assert "AIE array (live): 5 cols x 10 rows" in out
    assert "Firmware (live) : 1.0.0.1" in out


def test_detect_surfaces_ioctl_errors(capsys, monkeypatch):
    monkeypatch.setattr(cli, "detect", lambda: fake_dev(ioctl_error="EPERM"))
    rc, out, _ = run_main(capsys, ["detect"])
    assert rc == 0
    assert "ioctl error     : EPERM" in out


def test_detect_json_output_shape(capsys, monkeypatch):
    monkeypatch.setattr(cli, "detect", lambda: fake_dev())
    rc, out, _ = run_main(capsys, ["detect", "--json"])
    assert rc == 0
    doc = json.loads(out)
    assert doc == {
        "pci_address": "0000:c9:00.1",
        "vendor_id": 0x1022,
        "device_id": 0x1502,
        "driver": "amdxdna",
        "device_node": "/dev/accel/accel0",
        "codename": "Phoenix / Hawk Point",
        "xdna_gen": "XDNA 1",
        "aie_family": "AIE-ML (AIE2)",
        "aie_cols": 5,
        "aie_rows": 10,
        "aie_version": "2.0",
        "firmware_loaded": "1.0.0.1",
        "ioctl_error": None,
    }


# --- validate -------------------------------------------------------------------

def test_validate_feeds_detects_device_to_the_worker(capsys, monkeypatch):
    dev = fake_dev()
    monkeypatch.setattr(cli, "detect", lambda: dev)
    stub, calls = recorder([])
    monkeypatch.setattr(cli, "validate_stack", stub)
    rc, _, _ = run_main(capsys, ["validate"])
    assert rc == 0
    assert calls == [((dev,), {})]  # the very object detect() returned


def test_validate_exit_code_counts_failures_and_prints_hints(capsys, monkeypatch):
    checks = [
        Check(name="driver", status=Status.PASS, detail="amdxdna loaded"),
        Check(name="memlock", status=Status.FAIL, detail="too low", hint="run xdna-npu enable"),
        Check(name="fw", status=Status.WARN, detail="old"),
    ]
    monkeypatch.setattr(cli, "detect", lambda: fake_dev())
    monkeypatch.setattr(cli, "validate_stack", lambda dev: checks)
    rc, out, _ = run_main(capsys, ["validate"])
    assert rc == 1
    assert "[PASS]" in out and "[FAIL]" in out and "[WARN]" in out
    assert "→ run xdna-npu enable" in out


def test_validate_json_output_shape(capsys, monkeypatch):
    checks = [Check(name="xrt", status=Status.INFO, detail="not needed", hint="")]
    monkeypatch.setattr(cli, "detect", lambda: fake_dev())
    monkeypatch.setattr(cli, "validate_stack", lambda dev: checks)
    rc, out, _ = run_main(capsys, ["validate", "--json"])
    assert rc == 0
    assert json.loads(out) == [
        {"name": "xrt", "status": "INFO", "detail": "not needed", "hint": ""},
    ]


# --- doctor ---------------------------------------------------------------------

def test_doctor_reports_verdict_and_failing_validate_exit_code(capsys, monkeypatch):
    # #165: doctor's facts come from machine_report() -- stub the MACHINE module
    # boundary (one detection pass), not the three command workers it used to
    # compose.
    dev = fake_dev()
    monkeypatch.setattr(machine, "detect", lambda: dev)
    monkeypatch.setattr(
        machine, "validate_stack", lambda d: [Check(name="memlock", status=Status.FAIL, detail="low")])
    vstub, vcalls = recorder(
        Verdict(can_run_llm=False, summary="not feasible", detail="no memlock",
                recommendation="line one\nline two"))
    monkeypatch.setattr(machine, "assess", vstub)
    rc, out, _ = run_main(capsys, ["doctor"])
    assert rc == 1  # a failed check must fail doctor
    assert vcalls == [((dev,), {})]
    assert "not feasible" in out
    assert "line one" in out and "line two" in out


def test_doctor_success_exits_zero(capsys, monkeypatch):
    monkeypatch.setattr(machine, "detect", lambda: fake_dev())
    monkeypatch.setattr(machine, "validate_stack", lambda d: [])
    monkeypatch.setattr(
        machine, "assess",
        lambda dev: Verdict(can_run_llm=True, summary="good to go", detail="", recommendation=""))
    rc, out, _ = run_main(capsys, ["doctor"])
    assert rc == 0
    assert "good to go" in out


def test_doctor_detects_the_device_once(capsys, monkeypatch):
    """#165: doctor used to compose cmd_detect + cmd_validate + a third detect()
    -- three live scans for one report. The fact set now comes from ONE
    machine_report(). NEGATIVE CONTROL: a doctor that calls the command workers
    again would count >= 2. Stubbing BOTH cli.detect and machine.detect means a
    command-composing doctor shows up in the same counter."""
    calls = []
    dev = fake_dev()

    def counting_detect():
        calls.append(1)
        return dev

    monkeypatch.setattr(machine, "detect", counting_detect)
    monkeypatch.setattr(cli, "detect", counting_detect)
    monkeypatch.setattr(machine, "validate_stack", lambda d: [])
    monkeypatch.setattr(machine, "assess",
                        lambda d: Verdict(True, "ok", "", ""))
    rc, _, _ = run_main(capsys, ["doctor"])
    assert rc == 0
    assert len(calls) == 1, f"doctor scanned the device {len(calls)} times"


def test_doctor_json_is_one_document(capsys, monkeypatch):
    """#165: --json used to print detect-JSON + validate-JSON + a TEXT verdict
    (three formats). It is now ONE JSON document carrying device, checks and
    verdict -- and the exit code still reflects a failed check."""
    monkeypatch.setattr(machine, "detect", lambda: fake_dev())
    monkeypatch.setattr(machine, "validate_stack",
                        lambda d: [Check(name="xrt", status=Status.FAIL, detail="bad", hint="fix")])
    monkeypatch.setattr(machine, "assess",
                        lambda d: Verdict(False, "not feasible", "detail", "rec"))
    rc, out, _ = run_main(capsys, ["doctor", "--json"])
    assert rc == 1                     # a FAIL check still fails doctor
    doc = json.loads(out)              # ONE document (the old mixed output raises here)
    assert set(doc) == {"device", "checks", "verdict"}
    assert doc["device"]["codename"] == "Phoenix / Hawk Point"
    assert doc["checks"] == [{"name": "xrt", "status": "FAIL", "detail": "bad", "hint": "fix"}]
    assert doc["verdict"]["can_run_llm"] is False
    assert doc["verdict"]["summary"] == "not feasible"


# --- enable ---------------------------------------------------------------------

def test_enable_marks_error_keys_and_succeeds_overall(capsys, monkeypatch):
    stub, calls = recorder({"memlock": "installed /etc limits", "power_mode_error": "boom"})
    monkeypatch.setattr(cli, "enable", stub)
    rc, out, _ = run_main(capsys, ["enable"])
    assert rc == 0  # partial failure is reported, not fatal
    assert calls == [((), {})]
    assert "✓ memlock: installed /etc limits" in out
    assert "✗ power_mode_error: boom" in out


# --- embed-check ----------------------------------------------------------------

def test_embed_check_passes_python_flag_through(capsys, monkeypatch):
    stub, calls = recorder(ok_probe())
    monkeypatch.setattr(cli, "probe_ep", stub)
    rc, out, _ = run_main(capsys, ["embed-check", "--python", "/opt/py312"])
    assert rc == 0
    assert calls == [(("/opt/py312",), {})]
    assert "VitisAIExecutionProvider" in out


def test_embed_check_defaults_to_no_explicit_python(capsys, monkeypatch):
    stub, calls = recorder(ok_probe())
    monkeypatch.setattr(cli, "probe_ep", stub)
    rc, _, _ = run_main(capsys, ["embed-check"])
    assert rc == 0
    assert calls == [((None,), {})]


def test_embed_check_failure_exits_one_with_install_hint(capsys, monkeypatch):
    probe = ok_probe(session_initialized=False, vitisai_available=False,
                     providers=["CPUExecutionProvider"], compile_supported=False,
                     messages=["wheel missing"])
    monkeypatch.setattr(cli, "probe_ep", lambda py: probe)
    rc, out, _ = run_main(capsys, ["embed-check"])
    assert rc == 1
    assert "xdna-npu embed-setup" in out  # the recovery hint must survive failure
    assert "wheel missing" in out


# --- embed-setup ----------------------------------------------------------------

def run_recorder(ret):
    """Recorder for subprocess.run (#99 moved the launch off .call, which is
    unstubbed by the suite): appends (args, kwargs) and answers with a
    CompletedProcess whose returncode is `ret` -- cmd_embed_setup reads
    `.returncode` off the result."""
    calls = []

    def stub(*a, **k):
        calls.append((a, k))
        return subprocess.CompletedProcess(a[0] if a else [], ret)

    return stub, calls


def test_embed_setup_without_py312_fails_with_hint_and_installs_nothing(capsys, monkeypatch):
    monkeypatch.setattr(embed_mod, "find_python312", lambda: None)
    run, calls = run_recorder(0)
    monkeypatch.setattr(cli.subprocess, "run", run)
    rc, out, _ = run_main(capsys, ["embed-setup"])
    assert rc == 1
    assert "No CPython 3.12 found" in out
    assert calls == []  # never reached for pip


@pytest.mark.parametrize(("uv_path", "head"), [
    (None, ["/opt/py312", "-m", "pip", "install"]),
    ("/usr/bin/uv", ["/usr/bin/uv", "pip", "install"]),
])
def test_embed_setup_wires_the_amd_index_and_packages(capsys, monkeypatch, uv_path, head):
    import shutil
    monkeypatch.setattr(embed_mod, "find_python312", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda name: uv_path if name == "uv" else None)
    run, calls = run_recorder(0)
    monkeypatch.setattr(cli.subprocess, "run", run)
    probe, pcalls = recorder(ok_probe())
    monkeypatch.setattr(cli, "probe_ep", probe)
    rc, out, _ = run_main(capsys, ["embed-setup", "--python", "/opt/py312"])
    assert rc == 0
    (cmd,), _ = calls[0]
    assert cmd[:len(head)] == head
    assert "--extra-index-url" in cmd and embed_mod.AMD_INDEX in cmd
    # Pinning the uv branch's distinguishing flags. Without these the test
    # passed while `--index-strategy unsafe-best-match` was deleted (review
    # finding 1: PR probe #16 reported red but actually stayed green) -- and
    # that flag is not decoration: uv resolves against the AMD index only with
    # the unsafe-best-match strategy, so dropping it silently changes which
    # wheel gets installed.
    # Branch-specific: --index-strategy and --python are uv-only (the pip form
    # selects the interpreter by invoking `<py> -m pip`). Asserting them on both
    # would be wrong; asserting neither is what let the flag vanish.
    if uv_path:
        i = cmd.index("--index-strategy")
        assert cmd[i + 1] == "unsafe-best-match", cmd
        assert cmd[cmd.index("--python") + 1] == "/opt/py312", cmd
    else:
        assert "--index-strategy" not in cmd and "--python" not in cmd, cmd
    assert cmd[-len(AMD_PKGS) - 1:] == ["numpy<2"] + AMD_PKGS
    assert pcalls == [(("/opt/py312",), {})]  # the EP probe uses the same interpreter


def test_embed_setup_propagates_pip_failure_code(capsys, monkeypatch):
    import shutil
    monkeypatch.setattr(embed_mod, "find_python312", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    run, calls = run_recorder(42)
    monkeypatch.setattr(cli.subprocess, "run", run)
    probe, pcalls = recorder(ok_probe())
    monkeypatch.setattr(cli, "probe_ep", probe)
    rc, out, _ = run_main(capsys, ["embed-setup", "--python", "/opt/py312"])
    assert rc == 42  # pip's exit code must reach the shell
    # A failure must STOP the command. probe_ep is stubbed and asserted
    # UNCALLED so that a regression dropping `return rc` -- which would fall
    # through into a real EP probe on the developer's and CI's machines -- is
    # caught here instead of hanging on a subprocess (review finding 3).
    assert pcalls == [], pcalls
    assert "install failed" in out


# --- embed-status ---------------------------------------------------------------

def test_embed_status_ready_exits_zero(capsys, monkeypatch):
    stub, calls = recorder({"python3.12": "/opt/py312", "vitisai_stack_installed": True,
                            "custom_op_lib": "/lib/libXDNN.so", "note": "ready"})
    monkeypatch.setattr(cli, "runner_status", stub)
    rc, out, _ = run_main(capsys, ["embed-status"])
    assert rc == 0
    assert calls == [((), {})]
    assert "✓ AMD stack installed     : True" in out
    assert "Python 3.12               : /opt/py312" in out


def test_embed_status_not_ready_exits_one_and_shows_notfound(capsys, monkeypatch):
    monkeypatch.setattr(cli, "runner_status",
                        lambda: {"python3.12": None, "vitisai_stack_installed": False,
                                 "custom_op_lib": None, "note": "nope"})
    rc, out, _ = run_main(capsys, ["embed-status"])
    assert rc == 1
    assert "(not found)" in out


# --- embed-export ---------------------------------------------------------------

def test_embed_export_pins_model_out_and_python(capsys, monkeypatch):
    stub, calls = recorder("/somewhere/model.onnx")
    monkeypatch.setattr(cli, "export_to_onnx", stub)
    rc, out, _ = run_main(capsys,
                          ["embed-export", "org/mini", "--out", "/tmp/out", "--python", "/p/py"])
    assert rc == 0
    assert calls == [(("org/mini", "/tmp/out"), {"python": "/p/py"})]
    assert "✓ exported -> /somewhere/model.onnx" in out


def test_embed_export_defaults_out_to_cwd_model_name(capsys, monkeypatch):
    stub, calls = recorder("x.onnx")
    monkeypatch.setattr(cli, "export_to_onnx", stub)
    rc, _, _ = run_main(capsys, ["embed-export", "org/mini", "--python", "/p/py"])
    assert rc == 0
    assert calls[0][0][1] == "./mini"  # os.path.join(".", basename of the HF id)


def test_embed_export_default_python_comes_from_runner(capsys, monkeypatch):
    monkeypatch.setattr(runner_mod, "cpu_python_with_transformers", lambda: "/found/py")
    stub, calls = recorder("x.onnx")
    monkeypatch.setattr(cli, "export_to_onnx", stub)
    rc, _, _ = run_main(capsys, ["embed-export", "org/mini"])
    assert rc == 0
    assert calls == [(("org/mini", "./mini"), {"python": "/found/py"})]


def test_embed_export_failure_exits_one_with_reason(capsys, monkeypatch):
    """Re-pinned under #101: the stub raises the class export_to_onnx really
    raises (StackNotReadyError, the export-stack diagnosis). The user-visible
    contract is unchanged -- rc 1, the reason on the red line. A plain
    RuntimeError is no longer reachable here and is covered by the
    propagates-loudly test below."""
    def boom(model, out, python=None):
        raise StackNotReadyError("disk full")

    monkeypatch.setattr(cli, "export_to_onnx", boom)
    rc, out, _ = run_main(capsys, ["embed-export", "org/mini", "--python", "/p/py"])
    assert rc == 1
    assert "disk full" in out


def test_embed_export_boundary_catches_the_reachable_failures(capsys, monkeypatch):
    """The boundary catch is (XdnaToolkitError, OSError, SubprocessError):
    an unwritable out dir (OSError) and a hung export (TimeoutExpired) each
    render as the red line with rc 1, exactly like the taxonomy case."""
    for exc in (OSError("read-only fs"),
                subprocess.TimeoutExpired(cmd="python", timeout=600)):
        def boom(model, out, python=None, _exc=exc):
            raise _exc

        monkeypatch.setattr(cli, "export_to_onnx", boom)
        rc, out, _ = run_main(capsys, ["embed-export", "org/mini", "--python", "/p/py"])
        assert rc == 1, exc
        assert str(exc) in out, (exc, out)


def test_embed_export_stops_hiding_programming_bugs(capsys, monkeypatch):
    """Pre-#101 the boundary swallowed every exception, so a bug in the
    export path printed as if it were a machine diagnosis. A plain
    RuntimeError is NOT one of the reachable failure classes and must
    propagate -- the falsifiable direction of the narrowing."""
    def boom(model, out, python=None):
        raise RuntimeError("export wiring bug")

    monkeypatch.setattr(cli, "export_to_onnx", boom)
    with pytest.raises(RuntimeError, match="export wiring bug"):
        run_main(capsys, ["embed-export", "org/mini", "--python", "/p/py"])


# --- embed-run ------------------------------------------------------------------

def test_embed_run_cpu_mode_pins_the_worker_call(capsys, monkeypatch):
    stub, calls = recorder(ok_result())
    monkeypatch.setattr(cli, "run_on_cpu", stub)
    rc, out, _ = run_main(capsys, ["embed-run", "hello world", "--cpu", "--model", "m.onnx",
                                   "--tokenizer", "tok", "--python", "/p/py"])
    assert rc == 0
    assert calls == [(("hello world", "m.onnx"), {"tokenizer_dir": "tok", "python": "/p/py"})]
    assert "device : CPU" in out
    assert "dim    : 3" in out
    assert "time   : 1.50 ms" in out
    assert "vector : [+0.1000, +0.2000, +0.3000, ...] (3-d)" in out


def test_embed_run_cpu_defaults_tokenizer_and_python_to_none(capsys, monkeypatch):
    stub, calls = recorder(ok_result())
    monkeypatch.setattr(cli, "run_on_cpu", stub)
    rc, _, _ = run_main(capsys, ["embed-run", "hi", "--cpu", "--model", "m.onnx"])
    assert rc == 0
    assert calls == [(("hi", "m.onnx"), {"tokenizer_dir": None, "python": None})]


def test_embed_run_cpu_requires_model(capsys, monkeypatch):
    stub, calls = recorder(ok_result())
    monkeypatch.setattr(cli, "run_on_cpu", stub)
    rc, out, _ = run_main(capsys, ["embed-run", "hi", "--cpu"])
    assert rc == 2
    assert "--model <onnx> is required for CPU mode" in out
    assert calls == []


def test_embed_run_worker_error_exits_one(capsys, monkeypatch):
    monkeypatch.setattr(cli, "run_on_cpu",
                        lambda *a, **k: ok_result(embedding=None, error="onnx boom"))
    rc, out, _ = run_main(capsys, ["embed-run", "hi", "--cpu", "--model", "m.onnx"])
    assert rc == 1
    assert "✗ error: onnx boom" in out
    assert "vector :" not in out  # no vector line after a failed run


def test_embed_run_npu_mode_pins_config_and_device_flag(capsys, monkeypatch):
    stub, calls = recorder(ok_result(device="NPU"))
    monkeypatch.setattr(cli, "run_on_npu", stub)
    rc, out, _ = run_main(capsys, ["embed-run", "hi", "--model", "mini-phx",
                                   "--device", "stx", "--python", "/p/py"])
    assert rc == 0
    (args, kwargs) = calls[0]
    # args[0] is the TEXT being embedded: the whole point of the subcommand.
    # Only args[1] (the config) was pinned before, so `run_on_npu("", cfg)` --
    # embedding nothing -- passed (review finding 2).
    assert args[0] == "hi", args
    cfg = args[1]
    assert isinstance(cfg, EmbedConfig)
    assert cfg.model_name == "mini-phx"
    assert cfg.device == "stx"
    assert kwargs == {"python": "/p/py"}
    assert "device : NPU" in out


def test_embed_run_npu_mode_defaults_device_to_phx(capsys, monkeypatch):
    stub, calls = recorder(ok_result(device="NPU"))
    monkeypatch.setattr(cli, "run_on_npu", stub)
    rc, _, _ = run_main(capsys, ["embed-run", "hi", "--model", "mini-phx"])
    assert rc == 0
    assert calls[0][0][0] == "hi", calls
    assert calls[0][0][1].device == "phx"


def test_embed_run_npu_requires_model_and_hints_model_location(capsys, monkeypatch):
    stub, calls = recorder(ok_result(device="NPU"))
    monkeypatch.setattr(cli, "run_on_npu", stub)
    monkeypatch.delenv("XDNA_MODELS_DIR", raising=False)
    rc, out, _ = run_main(capsys, ["embed-run", "hi"])
    assert rc == 2
    assert "--model <name> is required for NPU mode" in out
    # The hint names the directory the run will ACTUALLY use (resolved), not a
    # hardcoded string: with no override that is the previous default, spelled
    # out here as the real-value pin (the production AST guard in
    # test_single_source.py keeps it a literal in runner.py alone).
    assert (f"Place it under {Path.home() / '.local' / 'share' / 'ryzen-ai-models'}"
            "/<name>/" in out)
    assert calls == []


def test_embed_config_env_override_resolves_at_construction(monkeypatch):
    # expanduser form, matching engine's XDNA_HOME (engine/models.py); reading
    # the env at construction (not import) is what makes this test able to
    # setenv after import and see the value.
    monkeypatch.setenv("XDNA_MODELS_DIR", "~/custom-models")
    assert EmbedConfig(model_name="m").models_dir == Path("~/custom-models").expanduser()


def test_embed_config_default_is_the_previous_path(monkeypatch):
    # No behaviour change for existing users: without any override the resolved
    # directory is exactly the pre-#103 frozen default. The literal lives here
    # (not imported from runner.default_models_dir, which would be circular).
    monkeypatch.delenv("XDNA_MODELS_DIR", raising=False)
    assert EmbedConfig(model_name="m").models_dir == (
        Path.home() / ".local" / "share" / "ryzen-ai-models")


def test_embed_run_models_dir_precedence_flag_over_env_over_default(capsys, monkeypatch):
    stub, calls = recorder(ok_result(device="NPU"))
    monkeypatch.setattr(cli, "run_on_npu", stub)
    monkeypatch.setenv("XDNA_MODELS_DIR", "/env/models")
    rc, _, _ = run_main(capsys, ["embed-run", "hi", "--model", "m",
                                 "--models-dir", "/flag/models"])
    assert calls[-1][0][1].models_dir == Path("/flag/models")   # flag beats env
    rc, _, _ = run_main(capsys, ["embed-run", "hi", "--model", "m"])
    assert calls[-1][0][1].models_dir == Path("/env/models")    # env beats default
    monkeypatch.delenv("XDNA_MODELS_DIR")
    rc, _, _ = run_main(capsys, ["embed-run", "hi", "--model", "m"])
    assert calls[-1][0][1].models_dir == (
        Path.home() / ".local" / "share" / "ryzen-ai-models")   # default


def test_embed_run_missing_model_hint_names_resolved_dir(capsys, monkeypatch):
    # The diagnosis must follow the override: a user whose models live
    # elsewhere gets told THAT directory, not the fixed default.
    monkeypatch.setenv("XDNA_MODELS_DIR", "/env/models")
    rc, out, _ = run_main(capsys, ["embed-run", "hi"])
    assert rc == 2
    assert "Place it under /env/models/<name>/" in out
    rc, out, _ = run_main(capsys, ["embed-run", "hi", "--models-dir", "/flag/models"])
    assert rc == 2
    assert "Place it under /flag/models/<name>/" in out


def test_embed_run_help_derives_the_models_dir(capsys, monkeypatch):
    # Rendered at a width that FORCES wrapping (COLUMNS=40 splits
    # `ryzen-ai-models` mid-token), so the test cannot pass by nobody ever
    # wrapping: an earlier version set COLUMNS=200 and thereby proved nothing.
    # Comparison is on the help with ALL whitespace removed, because argparse's
    # wrap inserts a newline inside the path ("ryzen-ai-\nmodels"), which
    # " ".join() reconstructs wrongly as "ryzen-ai- models".
    monkeypatch.setenv("COLUMNS", "40")
    home = str(Path.home() / ".local" / "share" / "ryzen-ai-models")
    rc, out, _ = run_main(capsys, ["embed-run", "--help"])
    assert rc == 0
    compact = "".join(out.split())
    # BOTH help strings must derive from the resolved dir -- `--models-dir`
    # AND `--model`. Pinning only the first left the second free to hardcode
    # the path (round-3 gate: mutating cli.py's --model help to a literal
    # "/hardcoded/models/" stayed GREEN).
    assert f"default:{home};" in compact, compact
    assert f"under{home}/;" in compact, compact
    assert "--models-dir" in compact
    assert "XDNA_MODELS_DIR" in compact
    # And the wrap really happened: the path is NOT contiguous in the raw
    # help, which is why the comparisons above are whitespace-free.
    assert home not in out, out


# --- status ---------------------------------------------------------------------

def test_status_one_liner_is_machine_readable(capsys, monkeypatch):
    dev = fake_dev()
    monkeypatch.setattr(cli, "detect", lambda: dev)
    seen = []
    def assess(d):
        seen.append(d)
        return Verdict(can_run_llm=True, summary="", detail="", recommendation="")
    monkeypatch.setattr(cli, "assess", assess)
    rc, out, _ = run_main(capsys, ["status"])
    # assess must receive THE detected device, not a fresh detect() call or None:
    # `lambda d:` accepted assess(None), which would print llm_capable=yes off
    # an unrelated object (review finding 2).
    assert seen == [dev], seen
    assert rc == 0
    assert out == "npu=/dev/accel/accel0 gen=XDNA 1 cols=5 fw=1.0.0.1 llm_capable=yes\n"


def test_status_degrades_gracefully_without_device(capsys, monkeypatch):
    dev = fake_dev(device_node=None, xdna_gen=None, aie_info=None, firmware_loaded=None)
    monkeypatch.setattr(cli, "detect", lambda: dev)
    monkeypatch.setattr(cli, "assess",
                        lambda d: Verdict(can_run_llm=False, summary="", detail="", recommendation=""))
    rc, out, _ = run_main(capsys, ["status"])
    assert rc == 0
    assert out == "npu=none gen=? cols=? fw=? llm_capable=no\n"


# --- module entry ---------------------------------------------------------------

def test_python_dash_m_xdna_npu_help_smoke():
    """`python -m xdna_npu --help` exits 0 (the packaging entry, no device)."""
    proc = subprocess.run([sys.executable, "-m", "xdna_npu", "--help"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0
    assert "xdna-npu" in proc.stdout


def test_embed_config_blank_override_falls_through(monkeypatch):
    """Blank is NOT a value. `--models-dir ""` (what a shell variable that
    happens to be empty hands over) and XDNA_MODELS_DIR="   " used to become
    Path('.') / Path('   '): the model lookup then silently searched CWD and
    failed with "model not found" naming a directory nobody chose."""
    monkeypatch.delenv("XDNA_MODELS_DIR", raising=False)
    assert EmbedConfig(model_name="m", models_dir="").models_dir == (
        Path.home() / ".local" / "share" / "ryzen-ai-models")
    assert EmbedConfig(model_name="m", models_dir="   ").models_dir == (
        Path.home() / ".local" / "share" / "ryzen-ai-models")
    monkeypatch.setenv("XDNA_MODELS_DIR", "  ")
    assert EmbedConfig(model_name="m").models_dir == (
        Path.home() / ".local" / "share" / "ryzen-ai-models")
    # ...and a blank flag must not SHADOW a real env value either.
    monkeypatch.setenv("XDNA_MODELS_DIR", "/env/models")
    assert EmbedConfig(model_name="m", models_dir="").models_dir == Path("/env/models")


def test_embed_config_flag_and_env_share_expanduser(monkeypatch):
    """The flag and the env var must name the SAME directory for the same
    text. Asymmetric tilting made `--models-dir ~/m` create a literal `~`
    directory while `XDNA_MODELS_DIR=~/m` resolved to $HOME/m."""
    home_tilde = Path("~/custom-models").expanduser()
    monkeypatch.setenv("XDNA_MODELS_DIR", "~/custom-models")
    assert EmbedConfig(model_name="m").models_dir == home_tilde
    assert EmbedConfig(model_name="m", models_dir="~/custom-models").models_dir == (
        home_tilde)


def test_embed_run_blank_models_dir_falls_through(capsys, monkeypatch):
    # The flag is the shell-facing surface; a `--models-dir "$MODELS"` with
    # MODELS unset must behave exactly like the flag being absent.
    stub, calls = recorder(ok_result(device="NPU"))
    monkeypatch.setattr(cli, "run_on_npu", stub)
    monkeypatch.delenv("XDNA_MODELS_DIR", raising=False)
    rc, _, _ = run_main(capsys, ["embed-run", "hi", "--model", "m",
                                 "--models-dir", ""])
    assert rc == 0
    assert calls[-1][0][1].models_dir == (
        Path.home() / ".local" / "share" / "ryzen-ai-models")


def test_embed_run_blank_model_and_device_fall_back(capsys, monkeypatch):
    """A whitespace-only value is not a value. `--model "   "` passed the
    `if not args.model` guard and reached run_on_npu with model_name="   ",
    i.e. a model path ending in a directory nobody typed, and rc=0;
    `--device "   "` slipped through `args.device or "phx"` and asked for a
    device named three spaces (#118 gate: the same blank-is-not-a-value
    defect class the models-dir fix closed, on its two sibling arguments)."""
    stub, calls = recorder(ok_result(device="NPU"))
    monkeypatch.setattr(cli, "run_on_npu", stub)
    rc, out, _ = run_main(capsys, ["embed-run", "hi", "--model", "   "])
    assert rc == 2 and "--model <name> is required for NPU mode" in out, out
    assert calls == []

    rc, _, _ = run_main(capsys, ["embed-run", "hi", "--model", "m",
                                 "--device", "   "])
    assert rc == 0
    assert calls[-1][0][1].device == "phx", calls[-1][0][1]


def test_embed_config_blank_path_object_or_padded_string(monkeypatch):
    """The blank rule must hold for every spelling of the value: a Path built
    from whitespace (not a str, so the str check skipped it) and a padded
    string (the env path strips, so the flag has to strip too, or the two
    sources name different directories for the same text)."""
    monkeypatch.delenv("XDNA_MODELS_DIR", raising=False)
    default = Path.home() / ".local" / "share" / "ryzen-ai-models"
    assert EmbedConfig(model_name="m",
                       models_dir=Path("   ")).models_dir == default
    assert EmbedConfig(model_name="m",
                       models_dir=" ~/x ").models_dir == Path.home() / "x"
